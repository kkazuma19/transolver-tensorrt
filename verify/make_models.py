# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""Models for the engine check of ``run_verify.sh``: random-weight official Transolver models exported with
``python/export_official.py``, and one synthetic graph of ``tests/conftest.py``; each with an input and its
single-precision reference output. CPU only (PyTorch, ONNX); no GPU is used.

Per case, in ``<out>/<case>/``:
  model.onnx    the FP16 graph (unfused; ``run_verify.sh`` fuses it with ``python/fuse.py``)
  inputs.npz    one array per ONNX input, in the input's dtype (features FP16, positions FP32)
  ref_f32.npy   the reference output in FP32: for an official model the official forward in FP32 on the same
                (FP16-rounded) inputs; for the synthetic graph the ONNX reference evaluator on the FP32 graph
                with the FP16 weights
  case.json     the configuration
and one line per case in ``<out>/cases.tsv``: name, head size, slices, heads, points, layers, source.

usage: python verify/make_models.py <out dir> [--cases car,airfrans,...] [--official-src <dir>]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

# name: (variant, official constructor arguments, points N). The official configurations of ShapeNet-Car,
# AirfRANS and Elasticity (thuml/Transolver 75e0f67: Car-Design-ShapeNetCar/main.py,
# Airfoil-Design-AirfRANS/main.py, scripts/Transolver_Elas.sh) at their mesh sizes, and two width-64
# irregular-mesh models for head sizes 16 (128 slices) and 8.
OFFICIAL = {
    "car": (
        "shapenet-car",
        dict(n_hidden=256, n_layers=8, space_dim=7, fun_dim=0, n_head=8, mlp_ratio=2, out_dim=4,
             slice_num=32, unified_pos=0),
        32186,
    ),
    "airfrans": (
        "airfrans",
        dict(n_hidden=256, n_layers=8, space_dim=7, fun_dim=0, n_head=8, mlp_ratio=2, out_dim=4,
             slice_num=32, unified_pos=1),
        180414,
    ),
    "elasticity": (
        "irregular",
        dict(n_hidden=128, n_layers=8, space_dim=2, fun_dim=0, n_head=8, mlp_ratio=1, out_dim=1,
             slice_num=64, unified_pos=0, ref=8),
        972,
    ),
    "irregular-dh16-g128": (
        "irregular",
        dict(n_hidden=64, n_layers=6, space_dim=2, fun_dim=3, n_head=4, mlp_ratio=2, out_dim=1,
             slice_num=128, unified_pos=1, ref=8),
        53032,
    ),
    "irregular-dh8-g64": (
        "irregular",
        dict(n_hidden=64, n_layers=6, space_dim=2, fun_dim=3, n_head=8, mlp_ratio=2, out_dim=4,
             slice_num=64, unified_pos=0),
        32186,
    ),
}  # fmt: skip
# the synthetic graph of tests/conftest.py (Physics-Attention layers only, no layer norm), head size 8. Input
# standard deviation 0.5: at 1.0 the second residual layer reaches an output rms of 10, and the FP16 error is
# set by that growth (NumPy FP16 evaluation on the host, unfused: 2.0e-2 at 1.0, 9.2e-4 at 0.5).
SYNTHETIC = {
    "synthetic-dh8-g32": dict(N=32186, H=8, G=32, layers=2, dh=8, seed=0, input_std=0.5),
}
CASES = [*OFFICIAL, *SYNTHETIC]


def _perturbed(cls, kw, seed=0):
    """An official model with random weights: every parameter moved away from the official initialisation,
    the slice temperatures drawn from [0.3, 0.8]."""
    import torch

    torch.manual_seed(seed)
    m = cls(**kw)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("temperature"):
                p.copy_(0.3 + 0.5 * torch.rand(p.shape, generator=g))
            else:
                p.add_(0.05 * torch.randn(p.shape, generator=g))
    return m.eval()


def _official_case(name, classes, out: Path) -> dict:
    import onnx
    import torch

    import export_official as eo

    variant, kw, N = OFFICIAL[name]
    m = _perturbed(classes[variant], kw)
    sd = out / "state_dict.pt"
    torch.save(m.state_dict(), sd)
    cmd = [sys.executable, "-u", str(REPO / "python" / "export_official.py"), str(sd)]
    cmd += [str(out / "model.onnx"), "--variant", variant, "--n", str(N)]
    cmd += ["--unified-pos", str(kw["unified_pos"])]
    if "ref" in kw:
        cmd += ["--ref", str(kw["ref"])]
    print("$", " ".join(cmd[2:]), flush=True)
    subprocess.run(cmd, check=True)

    # inputs: features FP16 (rounded, then fed to the official forward in FP32), positions FP32
    g = torch.Generator().manual_seed(3)
    d = len(eo.VARIANTS[variant]["grid"])
    lo, hi = (torch.tensor(r, dtype=torch.float32) for r in zip(*eo.VARIANTS[variant]["grid"]))
    pos = lo + (hi - lo) * torch.rand(N, d, generator=g)
    if variant == "irregular":
        fx = torch.randn(N, kw["fun_dim"], generator=g).half().float() if kw["fun_dim"] else None
        if kw["unified_pos"]:
            ours = {"pos": pos[None], **({"fx": fx[None]} if fx is not None else {})}
        else:
            pos = pos.half().float()  # an input feature here, so FP16
            ours = {"x": (torch.cat([pos, fx], -1) if fx is not None else pos)[None]}
        call = lambda: m(pos[None], None if fx is None else fx[None])  # noqa: E731
    else:
        x = torch.randn(N, kw["space_dim"], generator=g).half().float()
        data = types.SimpleNamespace(x=x, pos=pos)
        ours = {"x": x[None], **({"pos": pos[None]} if kw["unified_pos"] else {})}
        call = (
            (lambda: m((data, None))[None])
            if variant == "shapenet-car"
            else (lambda: m(data)[None])
        )
    with torch.no_grad():
        ref = call().numpy().astype(np.float32)
    graph = onnx.load(str(out / "model.onnx"), load_external_data=False)
    names = [i.name for i in graph.graph.input]
    assert sorted(names) == sorted(ours), (names, list(ours))
    dts = {
        i.name: onnx.helper.tensor_dtype_to_np_dtype(i.type.tensor_type.elem_type)
        for i in graph.graph.input
    }
    np.savez(out / "inputs.npz", **{k: v.numpy().astype(dts[k]) for k, v in ours.items()})
    H, C = kw["n_head"], kw["n_hidden"]
    return dict(
        name=name, source=f"official {variant}", variant=variant, official_args=kw, N=N,
        heads=H, dim_head=C // H, slices=kw["slice_num"], layers=kw["n_layers"], ref=ref,
    )  # fmt: skip


def _to_fp32(model):
    """The same graph in FP32 with the FP16 values of its weights: FP16 initializers, Casts to FP16 and FP16
    inputs and outputs become FP32."""
    import onnx
    from onnx import TensorProto, numpy_helper

    m = onnx.ModelProto()
    m.CopyFrom(model)
    g = m.graph
    for i, t in enumerate(g.initializer):
        if t.data_type == TensorProto.FLOAT16:
            g.initializer[i].CopyFrom(
                numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float32), t.name)
            )
    for nd in g.node:
        for a in nd.attribute:
            if nd.op_type == "Cast" and a.name == "to" and a.i == TensorProto.FLOAT16:
                a.i = TensorProto.FLOAT
    for v in [*g.input, *g.output]:
        if v.type.tensor_type.elem_type == TensorProto.FLOAT16:
            v.type.tensor_type.elem_type = TensorProto.FLOAT
    del g.value_info[:]
    return m


def _synthetic_case(name, out: Path) -> dict:
    import onnx
    from onnx.reference import ReferenceEvaluator

    sys.path.insert(0, str(REPO / "tests"))
    from conftest import transolver_graph

    p = SYNTHETIC[name]
    model = transolver_graph(
        N=p["N"],
        H=p["H"],
        G=p["G"],
        layers=p["layers"],
        dtype=np.float16,
        seed=p["seed"],
        dh=p["dh"],
    )
    onnx.save(model, str(out / "model.onnx"))
    C = p["H"] * p["dh"]
    z = (p["input_std"] * np.random.default_rng(3).standard_normal((1, p["N"], C))).astype(
        np.float16
    )
    np.savez(out / "inputs.npz", z=z)
    (ref,) = ReferenceEvaluator(_to_fp32(model)).run(None, {"z": z.astype(np.float32)})
    print(f"{out / 'model.onnx'}: synthetic graph of tests/conftest.py, {p}", flush=True)
    return dict(
        name=name, source="synthetic (tests/conftest.py)", params=p, N=p["N"], heads=p["H"],
        dim_head=p["dh"], slices=p["G"], layers=p["layers"], ref=ref.astype(np.float32),
    )  # fmt: skip


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--cases", default=",".join(CASES), help=f"comma-separated, of {CASES}")
    ap.add_argument(
        "--official-src", help="a clone of thuml/Transolver at the pinned commit (else downloaded)"
    )
    a = ap.parse_args(argv)

    import torch

    import official_code

    names = [c for c in a.cases.split(",") if c]
    unknown = sorted(set(names) - set(CASES))
    if unknown:
        raise SystemExit(f"unknown cases {unknown}; known: {CASES}")
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    classes = None
    if any(n in OFFICIAL for n in names):
        if a.official_src:
            os.environ[official_code.ENV] = a.official_src
        src = official_code.source_dir(root / "thuml_transolver")
        classes = official_code.load_classes(src)
        torch.Tensor.cuda = lambda self, *args, **kw: (
            self
        )  # the official unified-pos grid calls .cuda()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    rows = []
    for n in names:
        out = root / n
        out.mkdir(parents=True, exist_ok=True)
        info = _official_case(n, classes, out) if n in OFFICIAL else _synthetic_case(n, out)
        ref = info.pop("ref")
        np.save(out / "ref_f32.npy", ref)
        rms = float(np.sqrt((ref.astype(np.float64) ** 2).mean()))
        info.update(ref_shape=list(ref.shape), ref_rms=rms, ref_finite=bool(np.isfinite(ref).all()))
        (out / "case.json").write_text(json.dumps(info, indent=1) + "\n")
        print(f"{n}: reference {tuple(ref.shape)} rms {rms:.4e}", flush=True)
        rows.append(
            f"{n}\t{info['dim_head']}\t{info['slices']}\t{info['heads']}\t{info['N']}\t"
            f"{info['layers']}\t{info['source']}"
        )
    (root / "cases.tsv").write_text("\n".join(rows) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
