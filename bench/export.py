# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""Export the models that ``measure.py`` times: ONNX (standard and fused), inputs, FP32 references, manifest.

Reproduces the inputs of every energy, time and memory number in the README's Results and in the note's
six-layer and published-size tables (configurations: the README's model table and the note's configuration
table). Runs on a host or on the Jetson (CPU PyTorch and ONNX; ``env/requirements-*.txt``). The official model
files are downloaded at the pinned commit and checked by sha256 (``python/official_code.py``;
``TRANSOLVER_OFFICIAL_SRC=<a clone at that commit>`` uses a local copy).

    python -u bench/export.py static  --size {car,af,el,six} --out <dir> [--points N ...]
    python -u bench/export.py dynamic --size {af,six} --out <dir> [--max N ...]
    python -u bench/export.py store   --size {car,af,el,six} --out <dir> [--points N ...]

**Models** (``SIZES``): random weights, the official initialisation after ``torch.manual_seed(0)``, of the official
Transolver classes at commit 75e0f67, mapped by ``python/export_official.py``:

| size | official class | layers | width / heads (head size) | slices | MLP ratio | inputs |
|---|---|---|---|---|---|---|
| ``car`` | ShapeNet-Car ``Model`` | 8 | 256 / 8 (32) | 32 | 2 | x (N, 7) |
| ``af`` | AirfRANS ``Transolver``, unified positions, reference grid 8 | 8 | 256 / 8 (32) | 32 | 2 | x (N, 7), pos (N, 2) |
| ``el`` | irregular-mesh ``Model`` (Elasticity) | 8 | 128 / 8 (16) | 64 | 1 | x (N, 2) |
| ``six`` | AirfRANS ``Transolver``, unified positions, reference grid 8 | 6 | 64 / 8 (8) | 64 | 1 | x (N, 8), pos (N, 2) |

**static**: per N, ``<size>_std_st_n<N>`` (``export_official.export_onnx``: FP16 storage, the N-wide slice sums in
FP32 as a product with a column of ones, the attention among the slice tokens in FP32) and ``<size>_fus_st_n<N>``
(``fuse.fuse_model`` of the same graph: the two plugins per layer, nothing else changed).
**dynamic**: one export with a dynamic point axis (``dynamic_n``), standard and fused; rows
``<size>_{std,fus}_<tag>_n<N>`` at the three AirfRANS mesh sizes 155,727 / 180,414 / 210,412 (the smallest, a
middle and the largest mesh), with the optimization profile min / opt / max = those meshes (tag ``dyn``) or with
max 10^6 (tag ``dyn1000000``, also a row at 10^6).
**store**: ``<size>_rec_st_n<N>`` (the recompute rewrite, the fused graph above) and ``<size>_sto_st_n<N>``
(``fuse_model(store=True)``: pass 1 writes every slice weight, pass 2 reads them; the store library
``plugin/build_store.sh``).

Inputs: ``export_official.example_inputs`` (seed 0; features FP16, positions FP32), one set per (size, N), shared
by every row at that N. Reference: the mapped model in FP32 on the CPU on the FP16-rounded inputs, for N <=
``REF_MAX_N``; above it (10^6 points) the rows have none and ``check_large.py`` checks them after the run.

Each manifest row records what ``measure.py`` and ``report.py`` need: the ONNX and its sha256, inputs, files,
reference, profile, the typed I/O bytes (inputs, and the FP16 output), the bytes of the graph's weights
(initialisers and constants it consumes), the bytes of the standard static graph's constant column of ones
(FP32, heads x N per layer, left out of the engine memory), the sizes, the number of plugin layers, the pair, and
the kernel-test shape (``v1``) a plugin row needs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

SEED = 0
REF_MAX_N = 300_000
MESH = {
    "min": 155_727,
    "opt": 180_414,
    "max": 210_412,
}  # AirfRANS: smallest, a middle and the largest mesh
GRID = (10_000, 30_000, 100_000, 300_000, 1_000_000)
SIZES = {
    "car": dict(variant="shapenet-car", points=(32_186,),
                kw=dict(n_hidden=256, n_layers=8, space_dim=7, fun_dim=0, n_head=8, mlp_ratio=2, out_dim=4,
                        slice_num=32, unified_pos=0)),
    "af": dict(variant="airfrans", points=(10_000, 30_000, 100_000, MESH["opt"], 300_000, 1_000_000),
               kw=dict(n_hidden=256, n_layers=8, space_dim=7, fun_dim=0, n_head=8, mlp_ratio=2, out_dim=4,
                       slice_num=32, unified_pos=1)),
    "el": dict(variant="irregular", points=(972, *GRID),
               kw=dict(space_dim=2, n_layers=8, n_hidden=128, dropout=0.0, n_head=8, Time_Input=False,
                       mlp_ratio=1, fun_dim=0, out_dim=1, slice_num=64, ref=8, unified_pos=0)),
    "six": dict(variant="airfrans", points=(10_000, 30_000, 100_000, *MESH.values(), 1_000_000),
                kw=dict(n_hidden=64, n_layers=6, space_dim=8, fun_dim=0, n_head=8, mlp_ratio=1, out_dim=4,
                        slice_num=64, unified_pos=1)),
}  # fmt: skip
STORE_POINTS = {"car": (32_186,), "af": (MESH["opt"],), "el": (100_000,), "six": (MESH["opt"],)}
DYNAMIC_MAX = {"af": (MESH["max"],), "six": (MESH["max"], 1_000_000)}


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def initialiser_bytes(onnx_path: Path) -> int:
    """Bytes of the typed ONNX initialisers and Constant tensors that the graph consumes, each source counted once
    (an Identity of an initialiser is an alias, not a copy; dead Constants are not weights)."""
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(onnx_path))
    src = {i.name: numpy_helper.to_array(i).nbytes for i in m.graph.initializer}
    for n in m.graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    src[n.output[0]] = numpy_helper.to_array(a.t).nbytes
    alias = {n.output[0]: n.input[0] for n in m.graph.node if n.op_type == "Identity"}

    def root(name):
        seen = set()
        while name in alias and name not in seen:
            seen.add(name)
            name = alias[name]
        return name

    used = {root(i) for n in m.graph.node if n.op_type != "Identity" for i in n.input}
    used |= {root(o.name) for o in m.graph.output}
    return int(sum(b for k, b in src.items() if k in used))


def ones_bytes(onnx_path: Path, n_points: int) -> int:
    """Bytes of the FP32 all-ones constants with a dimension of size N (initialisers and Constant nodes): the
    constant-folded column of ones of a static standard export. 0 for a fused or a dynamic graph."""
    import numpy as np
    import onnx
    from onnx import numpy_helper

    g = onnx.load(str(onnx_path)).graph
    ts = list(g.initializer) + [
        a.t for nd in g.node if nd.op_type == "Constant" for a in nd.attribute if a.name == "value"
    ]
    tot = 0
    for t in ts:
        if t.data_type == 1 and n_points in t.dims:
            a = numpy_helper.to_array(t)
            if np.all(a == 1.0):
                tot += a.nbytes
    return tot


def plugin_nodes(model) -> dict:
    out = {}
    for nd in model.graph.node:
        if nd.op_type.startswith("Transolver"):
            out[nd.op_type] = out.get(nd.op_type, 0) + 1
    return out


def mapped_model(size: str, src_cache: Path):
    """The official model of ``size`` (official initialisation after ``torch.manual_seed(SEED)``), mapped to the
    export module, FP32 on the CPU."""
    import torch

    import export_official as eo
    import official_code

    s = SIZES[size]
    cls = official_code.load_classes(official_code.source_dir(src_cache))[s["variant"]]
    torch.manual_seed(SEED)
    off = cls(**s["kw"]).eval()
    return eo.from_official(off, s["variant"])


class Export:
    """One export dir: its manifest (rows merged by config) and the shared input / reference files."""

    def __init__(self, out: Path, size: str):
        import torch

        import export_official as eo

        self.out, self.size, self.eo, self.torch = out, size, eo, torch
        out.mkdir(parents=True, exist_ok=True)
        self.man_path = out / "manifest.json"
        self.man = json.loads(self.man_path.read_text()) if self.man_path.exists() else {"rows": []}
        torch.set_num_threads(8)
        self.model = mapped_model(size, out.parent / "official_75e0f67")
        self.cfg = self.model.cfg
        self.net = {
            k: self.cfg[k] for k in ("dim", "layers", "heads", "dim_head", "slices", "out_dim")
        }

    def inputs(self, n: int) -> tuple[dict, dict, dict, str | None, int]:
        """(shapes, dtypes, files, reference file or None, typed I/O bytes) at N points; written once."""
        import numpy as np

        torch = self.torch
        args = self.eo.example_inputs(self.model, n, dtype=torch.float16, seed=SEED)
        shapes, dts, files = {}, {}, {}
        for nm, a in zip(self.model.input_names, args):
            f = f"{self.size}_n{n}_{nm}.bin"
            if not (self.out / f).exists():
                a.numpy().tofile(self.out / f)
            shapes[nm], files[nm] = list(a.shape), f
            dts[nm] = "float16" if a.dtype == torch.float16 else "float32"
        ref = None
        if n <= REF_MAX_N:
            ref = f"ref_{self.size}_n{n}.bin"
            if not (self.out / ref).exists():
                with torch.no_grad():
                    y = self.model(*[a.float() if a.dtype == torch.float16 else a for a in args])
                y.numpy().astype(np.float32).tofile(self.out / ref)
        io = sum(int(np.prod(shapes[k])) * (2 if dts[k] == "float16" else 4) for k in shapes)
        io += n * self.cfg["out_dim"] * 2  # the FP16 output
        return shapes, dts, files, ref, io

    def row(self, config, onnx_name, form, shape, n, inp, *, profile=None, pair=None, twin=None,
            plugins=0, v1_kind=None) -> dict:  # fmt: skip
        shapes, dts, files, ref, io = inp
        p = self.out / onnx_name
        ones = ones_bytes(p, n) if (form == "standard" and shape == "st") else 0
        if ones:  # the column of ones per layer: heads x N FP32
            want = self.net["heads"] * n * self.net["layers"] * 4
            if ones != want:
                raise SystemExit(f"{config}: ones column {ones} B, expected {want} B")
        r = {
            "config": config, "size": self.size, "form": form, "shape": shape, "N": n,
            "onnx": onnx_name, "onnx_sha256": sha256(p), "inputs": shapes, "dtypes": dts, "files": files,
            "ref": ref, "profile": profile, "io_bytes": io, "weights_bytes": initialiser_bytes(p),
            "ones_bytes": ones, "net": self.net, "plugins": plugins, "pair": pair, "static_twin": twin,
            "v1": [v1_kind, n, self.net["slices"], self.net["dim_head"]] if v1_kind else None,
            "official": {"commit": self.eo.OFFICIAL_COMMIT, "kw": SIZES[self.size]["kw"], "seed": SEED},
        }  # fmt: skip
        rows = [x for x in self.man["rows"] if x["config"] != config]
        self.man["rows"] = [*rows, r]
        return r

    def fuse(self, std_path: Path, out_path: Path, store: bool = False) -> None:
        import onnx

        import fuse

        fm, nl = fuse.fuse_model(onnx.load(str(std_path)), store=store)
        L = self.net["layers"]
        want = ({"TransolverSliceAggStore": L, "TransolverDesliceStored": L} if store
                else {"TransolverSliceAgg": L, "TransolverDeslice": L})  # fmt: skip
        if nl != L or plugin_nodes(fm) != want:
            raise SystemExit(
                f"{out_path.name}: fused {nl}/{L} layers, plugin nodes {plugin_nodes(fm)}"
            )
        onnx.save(fm, str(out_path))

    def export_std(self, path: Path, n: int, dynamic: bool = False) -> None:
        info = self.eo.export_onnx(self.model, path, n, fp16=True, dynamic_n=dynamic)
        if info["plugin"]:
            raise SystemExit(f"{self.size}: the plugins cannot run this size: {info['plugin']}")

    def save(self) -> None:
        files = ("python/export_official.py", "python/fuse.py", "plugin/transolver_slice_plugin.cu",
                 "plugin/transolver_slice_store.cu", "bench/export.py")  # fmt: skip
        self.man["code_sha256"] = {f: sha256(REPO / f) for f in files}
        self.man["rows"].sort(key=lambda r: (r["shape"], r["N"], r["config"]))
        self.man_path.write_text(json.dumps(self.man, indent=1))


def static(size: str, out: Path, points: tuple) -> None:
    ex = Export(out, size)
    for n in points:
        std, fus = f"{size}_std_st_n{n}", f"{size}_fus_st_n{n}"
        ex.export_std(out / f"{std}.onnx", n)
        ex.fuse(out / f"{std}.onnx", out / f"{fus}.onnx")
        inp = ex.inputs(n)
        ex.row(std, f"{std}.onnx", "standard", "st", n, inp)
        ex.row(fus, f"{fus}.onnx", "fused", "st", n, inp, pair=std, plugins=2 * ex.net["layers"],
               v1_kind="recompute")  # fmt: skip
        ex.save()
        print(f"{size} N {n}: {std}, {fus}; reference {'yes' if inp[3] else 'none'}", flush=True)


def dynamic(size: str, out: Path, maxima: tuple) -> None:
    ex = Export(out, size)
    std_p, fus_p = out / f"{size}_std_dyn.onnx", out / f"{size}_fus_dyn.onnx"
    ex.export_std(
        std_p, MESH["opt"], dynamic=True
    )  # traced at a point count no model dimension equals
    ex.fuse(std_p, fus_p)
    inps = {n: ex.inputs(n) for n in sorted({*MESH.values(), *maxima})}
    for nmax in maxima:
        tag = "dyn" if nmax == MESH["max"] else f"dyn{nmax}"  # dyn: to 210,412; dyn1000000: to 10^6
        prof = {
            k: inps[n][0] for k, n in (("min", MESH["min"]), ("opt", MESH["opt"]), ("max", nmax))
        }
        for n in sorted({*MESH.values(), nmax}):
            std, fus = f"{size}_std_{tag}_n{n}", f"{size}_fus_{tag}_n{n}"
            ex.row(
                std,
                std_p.name,
                "standard",
                tag,
                n,
                inps[n],
                profile=prof,
                twin=f"{size}_std_st_n{n}",
            )
            ex.row(fus, fus_p.name, "fused", tag, n, inps[n], profile=prof, pair=std,
                   twin=f"{size}_fus_st_n{n}", plugins=2 * ex.net["layers"], v1_kind="recompute")  # fmt: skip
    ex.save()
    print(f"{size} dynamic: profiles to {maxima}", flush=True)


def store(size: str, out: Path, points: tuple) -> None:
    ex = Export(out, size)
    L = ex.net["layers"]
    for n in points:
        std, rec, sto = f"{size}_std_st_n{n}", f"{size}_rec_st_n{n}", f"{size}_sto_st_n{n}"
        ex.export_std(out / f"{std}.onnx", n)
        ex.fuse(out / f"{std}.onnx", out / f"{rec}.onnx")
        ex.fuse(out / f"{std}.onnx", out / f"{sto}.onnx", store=True)
        inp = ex.inputs(n)
        ex.row(rec, f"{rec}.onnx", "recompute", "st", n, inp, plugins=2 * L, v1_kind="recompute")
        ex.row(sto, f"{sto}.onnx", "store", "st", n, inp, pair=rec, plugins=2 * L, v1_kind="store")
        ex.save()
        print(f"{size} N {n}: {rec}, {sto}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("static", "dynamic", "store"):
        p = sub.add_parser(name)
        p.add_argument("--size", choices=tuple(SIZES) if name != "dynamic" else tuple(DYNAMIC_MAX),
                       required=True)  # fmt: skip
        p.add_argument("--out", type=Path, required=True)
        if name == "dynamic":
            p.add_argument(
                "--max", type=int, nargs="+", help="profile maxima (default: the note's)"
            )
        else:
            p.add_argument(
                "--points", type=int, nargs="+", help="point counts (default: the note's)"
            )
    a = ap.parse_args()
    if a.cmd == "static":
        static(a.size, a.out, tuple(a.points or SIZES[a.size]["points"]))
    elif a.cmd == "dynamic":
        dynamic(a.size, a.out, tuple(a.max or DYNAMIC_MAX[a.size]))
    else:
        store(a.size, a.out, tuple(a.points or STORE_POINTS[a.size]))


if __name__ == "__main__":
    main()
