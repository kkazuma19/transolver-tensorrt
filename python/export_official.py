# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""Export an official Transolver model (github.com/thuml/Transolver) to the ONNX pattern ``fuse.py`` expects.

The official irregular-mesh model keeps ``in_project_x``, ``in_project_fx``, ``to_q``, ``to_k`` and ``to_v`` as
separate layers and sums the slice tokens in the layer dtype. ``fuse.find_layers`` expects one merged input
projection, one ``to_qkv`` and FP32 slice sums (see the README). This module maps the official parameters into
``TransolverExport``, a module written from the equations below, which computes the same function and exports
in that pattern. No line of the official code is copied.

Per layer, with C = H dh, z (B, N, C):

    [x, f]  = in_project(LN_1(z))                       (B, N, 2C) -> two (B, H, N, dh)
    w       = softmax_g((x W_s + b_s) / tau_h)          (B, H, N, G)
    tok     = (w^T f) / (sum_n w + 1e-5)                (B, H, G, dh)  in FP32, cast to the layer dtype
    q, k, v = tok W_qkv                                  (B, H, G, dh) each
    tok'    = softmax(q k^T dh^-1/2) v                   in FP32, cast to the layer dtype
    z       = z + to_out(merge_heads(w tok'))
    z       = z + MLP(LN_2(z))

with the input z_0 = preprocess(features) + placeholder and the output head mlp2(LN_3(z)). The sum over the
N points, sum_n w, is the last column of the same FP32 MatMul w^T [f, 1] (no separate reduction). In FP32
every cast is the identity and the graph equals the official forward to FP32 rounding.

Supported official models (thuml/Transolver at 75e0f67, MIT; the variant names of ``VARIANTS``):

- ``shapenet-car``: ``Car-Design-ShapeNetCar/models/Transolver.py`` ``Model``; inputs ``x`` (B, N, c) and, with
  ``unified_pos``, ``pos`` (B, N, 3); features = [x, |pos - grid|] on a ref^3 grid.
- ``airfrans``: ``Airfoil-Design-AirfRANS/models/Transolver.py`` ``Transolver``; inputs ``x`` and, with
  ``unified_pos``, ``pos`` (B, N, 2); features = [x, |pos - grid|] on a ref^2 grid. Its ``mlp_new`` layers are
  not used by the official forward and are dropped.
- ``irregular``: ``PDE-Solving-StandardBenchmark/model/Transolver_Irregular_Mesh.py`` ``Model`` (elasticity);
  without ``unified_pos`` the one input ``x`` is the official ``cat(x, fx)``; with ``unified_pos`` the inputs are
  ``pos`` (B, N, 2) and, if the model has function inputs, ``fx``; features = [|pos - grid|, fx]. Models with
  ``Time_Input`` are refused.

The structured-mesh models (``Transolver_Structured_Mesh_2D`` / ``_3D``, whose input projections are
convolutions) and other activations than the official ones are refused with a message.

The plugins support head sizes 8, 16 and 32 with the slice counts of ``fuse.PLUGIN_SIZES`` (``plugin_support``).
The export works for any head size and prints when the result cannot use the plugins; the official
ShapeNet-Car and AirfRANS configurations (256 wide, 8 heads, 32 slices) have head size 32, Elasticity (128 wide,
8 heads, 64 slices) head size 16.

Usage (CLI): ``python python/export_official.py ckpt out.onnx --variant shapenet-car --n 32186``; see ``--help``.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from fuse import PLUGIN_MAX_HEADS, PLUGIN_SIZES  # noqa: F401 (re-exported)

OFFICIAL_COMMIT = "75e0f67643806a81cd1d3f6adc88dd8c02416fe7"

# Per variant: the unified-pos reference grid (one (lo, hi) range per space axis), whether the grid distances
# come before the remaining inputs (``irregular``) or after them, and the official parameters that are not
# used by the official forward.
VARIANTS = {
    "shapenet-car": dict(
        grid=((-1.5, 1.5), (0.0, 2.0), (-4.0, 4.0)),
        dist_first=False,
        unused=("mlp_new",),
        unused_required=False,
        source="Car-Design-ShapeNetCar/models/Transolver.py (Model)",
        name="UniPDE_3D",
    ),
    "airfrans": dict(
        grid=((-2.0, 4.0), (-1.5, 1.5)),
        dist_first=False,
        unused=("mlp_new",),
        unused_required=True,
        source="Airfoil-Design-AirfRANS/models/Transolver.py (Transolver)",
        name="Transolver",
    ),
    "irregular": dict(
        grid=((0.0, 1.0), (0.0, 1.0)),
        dist_first=True,
        unused=("mlp_new",),
        unused_required=False,
        source="PDE-Solving-StandardBenchmark/model/Transolver_Irregular_Mesh.py (Model)",
        name="Transolver_1D",
    ),
}
# ``name``: the ``__name__`` attribute the official class sets on its instances. The ShapeNet-Car and the
# irregular-mesh models have the same parameters; for an instance, this attribute tells them apart.
# The official ACTIVATION table, by name (``leaky_relu`` there is an instance and cannot be built)
ACTS = ("gelu", "tanh", "sigmoid", "relu", "softplus", "ELU", "silu")
_ACT_CLASS = {
    "GELU": "gelu",
    "Tanh": "tanh",
    "Sigmoid": "sigmoid",
    "ReLU": "relu",
    "Softplus": "softplus",
    "ELU": "ELU",
    "SiLU": "silu",
}


class UnsupportedModel(ValueError):
    """The official model is a variant this exporter does not map."""


def plugin_support(heads: int, dim_head: int, slices: int) -> list[str]:
    """Why an engine of this size cannot use the fused plugins ([] = it can)."""
    why = []
    if dim_head not in PLUGIN_SIZES:
        why.append(
            f"head size {dim_head} (the plugins support head sizes "
            f"{', '.join(map(str, PLUGIN_SIZES))})"
        )
    elif slices not in PLUGIN_SIZES[dim_head]:
        why.append(
            f"{slices} slices at head size {dim_head} (supported: "
            f"{', '.join(map(str, PLUGIN_SIZES[dim_head]))})"
        )
    if heads > PLUGIN_MAX_HEADS:
        why.append(f"{heads} heads (supported: at most {PLUGIN_MAX_HEADS})")
    return why


def unified_grid(variant: str, ref: int) -> np.ndarray:
    """The reference points (ref^d, d) float32: the tensor grid of ``ref`` equally spaced values per axis over
    the variant's ranges, the first axis varying slowest."""
    axes = [np.linspace(lo, hi, ref) for lo, hi in VARIANTS[variant]["grid"]]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    return pts.reshape(-1, len(axes)).astype(np.float32)


def _act(name):
    from torch import nn

    if name not in ACTS:
        raise UnsupportedModel(
            f"activation {name!r} is not supported (the official ones that build: {', '.join(ACTS)})"
        )
    return {
        "gelu": nn.GELU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
        "relu": nn.ReLU,
        "softplus": nn.Softplus,
        "ELU": nn.ELU,
        "silu": nn.SiLU,
    }[name]()


def _modules():
    import torch
    from torch import nn

    class PhysicsAttention(nn.Module):
        """Physics-Attention for irregular meshes, in the export pattern (module docstring). z (B, N, C)."""

        def __init__(self, dim: int, heads: int, slices: int):
            super().__init__()
            self.h, self.dh = heads, dim // heads
            self.scale = self.dh**-0.5
            self.temperature = nn.Parameter(torch.ones(1, heads, 1, 1))
            self.in_project = nn.Linear(dim, 2 * dim)  # [in_project_x, in_project_fx]
            self.in_project_slice = nn.Linear(self.dh, slices)
            self.to_qkv = nn.Linear(self.dh, 3 * self.dh, bias=False)  # [to_q, to_k, to_v]
            self.to_out = nn.Linear(dim, dim)

        def forward(self, z):
            b, n, _ = z.shape
            xf = self.in_project(z).view(b, n, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
            x, f = xf[0], xf[1]  # (B, H, N, dh)
            w = torch.softmax(self.in_project_slice(x) / self.temperature, dim=-1)  # (B, H, N, G)
            w32, f32 = w.float(), f.float()
            s = w32.transpose(-1, -2) @ torch.cat([f32, torch.ones_like(f32[..., :1])], -1)
            tok = (s[..., :-1] / (s[..., -1:] + 1e-5)).to(w.dtype)  # (B, H, G, dh)
            q, k, v = self.to_qkv(tok).chunk(3, dim=-1)
            q, k, v = q.float(), k.float(), v.float()
            a = torch.softmax((q @ k.transpose(-1, -2)) * self.scale, dim=-1)  # (B, H, G, G)
            tokp = (a @ v).to(w.dtype)
            y = (w @ tokp).transpose(1, 2).reshape(b, n, self.h * self.dh)
            return self.to_out(y)

    class Block(nn.Module):
        def __init__(self, dim, heads, slices, hidden, act):
            super().__init__()
            self.ln_1 = nn.LayerNorm(dim)
            self.attn = PhysicsAttention(dim, heads, slices)
            self.ln_2 = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(nn.Linear(dim, hidden), _act(act), nn.Linear(hidden, dim))

        def forward(self, z):
            z = z + self.attn(self.ln_1(z))
            return z + self.mlp(self.ln_2(z))

    class TransolverExport(nn.Module):
        """An official irregular-mesh Transolver in the export pattern. forward(*inputs) -> (B, N, out_dim);
        the inputs are ``input_names`` (module docstring). Positions stay FP32: the unified-pos distances
        |pos - grid| are computed in FP32 and cast to the layers' dtype."""

        def __init__(self, cfg: dict):
            super().__init__()
            self.cfg = dict(cfg)
            C, L = cfg["dim"], cfg["layers"]
            self.preprocess = nn.Sequential(
                nn.Linear(cfg["c_in"], 2 * C), _act(cfg["act"]), nn.Linear(2 * C, C)
            )
            self.placeholder = nn.Parameter(torch.zeros(C))
            self.blocks = nn.ModuleList(
                Block(C, cfg["heads"], cfg["slices"], cfg["mlp_hidden"], cfg["act"])
                for _ in range(L)
            )
            self.ln_3 = nn.LayerNorm(C)
            self.mlp2 = nn.Linear(C, cfg["out_dim"])
            # a plain attribute, so that .half() leaves it in FP32
            self.grid32 = (
                torch.from_numpy(unified_grid(cfg["variant"], cfg["ref"]))
                if cfg["unified_pos"]
                else None
            )

        @property
        def input_names(self) -> list[str]:
            c = self.cfg
            if not c["unified_pos"]:
                return ["x"]
            if VARIANTS[c["variant"]]["dist_first"]:
                return ["pos", "fx"] if c["c_rest"] else ["pos"]
            return ["x", "pos"] if c["c_rest"] else ["pos"]

        def forward(self, *inputs):
            c = self.cfg
            a = dict(zip(self.input_names, inputs))
            dt = self.placeholder.dtype
            if c["unified_pos"]:
                d = a["pos"].float()[:, :, None, :] - self.grid32.to(a["pos"].device)[None, None]
                dist = (d * d).sum(-1).sqrt().to(dt)  # (B, N, ref^d)
                rest = a.get("fx" if VARIANTS[c["variant"]]["dist_first"] else "x")
                if rest is None:
                    feat = dist
                elif VARIANTS[c["variant"]]["dist_first"]:
                    feat = torch.cat([dist, rest], -1)
                else:
                    feat = torch.cat([rest, dist], -1)
            else:
                feat = a["x"]
            z = self.preprocess(feat) + self.placeholder
            for blk in self.blocks:
                z = blk(z)
            return self.mlp2(self.ln_3(z))

    return TransolverExport


def _official_settings(model) -> dict:
    """unified_pos, ref and act read from an official module instance; refuses the unsupported classes."""
    blocks = getattr(model, "blocks", None)
    if blocks is None or not len(blocks):
        raise UnsupportedModel(
            f"{type(model).__name__}: no `blocks`; not an official Transolver model"
        )
    for b in blocks:
        attn = getattr(b, "Attn", None)
        name = type(attn).__name__
        if name != "Physics_Attention_Irregular_Mesh":
            raise UnsupportedModel(
                f"Physics-Attention class {name!r} is not supported: only the irregular-mesh "
                "Physics_Attention_Irregular_Mesh (ShapeNet-Car, AirfRANS, Transolver_Irregular_Mesh) is "
                "mapped. The structured-mesh models project their inputs with convolutions."
            )
    if getattr(model, "Time_Input", False):
        raise UnsupportedModel("Time_Input models (time embedding `time_fc`) are not supported")
    act_mod = model.preprocess.linear_pre[1]
    act = _ACT_CLASS.get(type(act_mod).__name__)
    if act is None:
        raise UnsupportedModel(f"activation {type(act_mod).__name__} is not supported")
    return dict(unified_pos=bool(model.unified_pos), ref=int(model.ref), act=act)


def from_official(official, variant: str, *, unified_pos=None, ref=None, act=None):
    """An official model instance or its state dict -> (TransolverExport in FP32, eval mode).

    For a state dict, ``unified_pos`` must be given (as the official ``unified_pos`` argument), ``ref``
    defaults to 8 and ``act`` to ``"gelu"`` (the official defaults). For an instance they are read from it.
    Every official parameter is mapped or, for the variant's unused layers, dropped; anything else is refused.
    """
    import torch

    if variant not in VARIANTS:
        raise UnsupportedModel(f"unknown variant {variant!r}; supported: {', '.join(VARIANTS)}")
    V = VARIANTS[variant]
    if isinstance(official, torch.nn.Module):
        st = _official_settings(official)
        for k, v in dict(unified_pos=unified_pos, ref=ref, act=act).items():
            if v is not None and v != st[k]:
                raise ValueError(f"{k}={v!r} given, but the model has {k}={st[k]!r}")
        sd = official.state_dict()
    else:
        if unified_pos is None:
            raise ValueError("unified_pos must be given for a state dict (the official argument)")
        st = dict(
            unified_pos=bool(unified_pos), ref=8 if ref is None else int(ref), act=act or "gelu"
        )
        sd = official
    sd = {k: v for k, v in sd.items()}
    if any(k.startswith("time_fc.") for k in sd):
        raise UnsupportedModel("Time_Input models (time embedding `time_fc`) are not supported")
    w_ipx = [v for k, v in sd.items() if k.endswith(".Attn.in_project_x.weight")]
    if not w_ipx:
        raise UnsupportedModel(
            "no `blocks.<i>.Attn.in_project_x`: not an official Transolver state dict"
        )
    if any(v.dim() != 2 for v in w_ipx):
        raise UnsupportedModel(
            "the input projections are convolutions (structured-mesh Transolver_Structured_Mesh_2D/_3D): "
            "not supported; only the irregular-mesh Physics-Attention is mapped"
        )
    if any(".linears." in k for k in sd):
        raise UnsupportedModel("MLPs with hidden residual layers (`linears`) are not supported")
    unused = [k for k in sd if any(f".{u}." in k for u in V["unused"])]
    if V["unused_required"] and not unused:
        raise UnsupportedModel(
            f"variant {variant!r} ({V['source']}) has `mlp_new` layers in every block; this model has none. "
            "Is it the ShapeNet-Car or the standard-benchmark model?"
        )
    if not V["unused_required"] and unused:
        raise UnsupportedModel(
            f"this model has `mlp_new` layers, as the official AirfRANS model; use --variant airfrans "
            f"(not {variant!r})"
        )
    name = getattr(official, "__name__", None) if isinstance(official, torch.nn.Module) else None
    by_name = {W["name"]: v for v, W in VARIANTS.items()}
    if name in by_name and name != V["name"]:
        raise UnsupportedModel(
            f"this is the official {name} model ({VARIANTS[by_name[name]]['source']}); use --variant "
            f"{by_name[name]} (not {variant!r})"
        )
    for k in unused:
        sd.pop(k)

    layers = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    a0 = "blocks.0.Attn."
    C = sd["placeholder"].numel()
    H = sd[a0 + "temperature"].shape[1]
    G, dh = sd[a0 + "in_project_slice.weight"].shape
    if H * dh != C or sd[a0 + "in_project_x.weight"].shape != (C, C):
        raise UnsupportedModel(
            f"inner width heads x dim_head = {H} x {dh} differs from the width {C}; the official blocks set "
            "dim_head = width // heads"
        )
    c_in = sd["preprocess.linear_pre.0.weight"].shape[1]
    d = len(V["grid"])
    c_rest = c_in - st["ref"] ** d if st["unified_pos"] else c_in
    if c_rest < 0:
        raise ValueError(
            f"unified_pos with ref {st['ref']}: {st['ref']}^{d} grid distances exceed the {c_in} "
            "preprocess inputs; check unified_pos and ref"
        )
    last = f"blocks.{layers - 1}."
    cfg = dict(
        variant=variant,
        dim=C,
        layers=layers,
        heads=H,
        dim_head=dh,
        slices=G,
        mlp_hidden=sd["blocks.0.mlp.linear_pre.0.weight"].shape[0],
        c_in=c_in,
        c_rest=c_rest,
        out_dim=sd[last + "mlp2.weight"].shape[0],
        unified_pos=st["unified_pos"],
        ref=st["ref"],
        act=st["act"],
    )

    used = set()

    def take(k):
        used.add(k)
        return sd[k]

    out = {"placeholder": take("placeholder")}
    for p in ("weight", "bias"):
        out[f"preprocess.0.{p}"] = take(f"preprocess.linear_pre.0.{p}")
        out[f"preprocess.2.{p}"] = take(f"preprocess.linear_post.{p}")
        out[f"ln_3.{p}"] = take(f"{last}ln_3.{p}")
        out[f"mlp2.{p}"] = take(f"{last}mlp2.{p}")
    for i in range(layers):
        s, a = f"blocks.{i}.", f"blocks.{i}.Attn."
        out[s + "attn.temperature"] = take(a + "temperature")
        for p in ("weight", "bias"):
            out[f"{s}ln_1.{p}"] = take(f"{s}ln_1.{p}")
            out[f"{s}ln_2.{p}"] = take(f"{s}ln_2.{p}")
            out[f"{s}attn.in_project.{p}"] = torch.cat(
                [take(f"{a}in_project_x.{p}"), take(f"{a}in_project_fx.{p}")], 0
            )
            out[f"{s}attn.in_project_slice.{p}"] = take(f"{a}in_project_slice.{p}")
            out[f"{s}attn.to_out.{p}"] = take(f"{a}to_out.0.{p}")
            out[f"{s}mlp.0.{p}"] = take(f"{s}mlp.linear_pre.0.{p}")
            out[f"{s}mlp.2.{p}"] = take(f"{s}mlp.linear_post.{p}")
        out[s + "attn.to_qkv.weight"] = torch.cat(
            [take(f"{a}to_q.weight"), take(f"{a}to_k.weight"), take(f"{a}to_v.weight")], 0
        )
    left = sorted(set(sd) - used)
    if left:
        raise UnsupportedModel(f"official parameters not mapped (unknown variant?): {left[:8]}")
    m = _modules()(cfg)
    m.load_state_dict({k: v.detach().float() for k, v in out.items()}, strict=True)
    return m.eval()


def example_inputs(model, n_points: int, batch: int = 1, dtype=None, seed: int = 0) -> tuple:
    """Random inputs of the export's shapes: features in ``dtype`` (the model's by default), positions FP32
    within the unified-pos grid's box."""
    import torch

    c = model.cfg
    dt = dtype or model.placeholder.dtype
    g = torch.Generator().manual_seed(seed)
    out = []
    for nm in model.input_names:
        if nm == "pos":
            lo, hi = (
                torch.tensor(r, dtype=torch.float32) for r in zip(*VARIANTS[c["variant"]]["grid"])
            )
            out.append(lo + (hi - lo) * torch.rand(batch, n_points, len(lo), generator=g))
        else:
            width = c["c_rest"] if c["unified_pos"] else c["c_in"]
            out.append(torch.randn(batch, n_points, width, generator=g).to(dt))
    return tuple(out)


def _inline_shared_initializers(model) -> int:
    """Replace each ``Identity`` of an initializer by a copy of the initializer under the output's name.

    The exporter stores parameters with equal values once and reads the others through ``Identity`` nodes
    (an untrained official model has temperature 0.5 and zero biases in every layer); ``fuse.find_layers``
    needs the slice weight, bias and temperature of every layer as initializers. Returns the count."""
    from onnx import numpy_helper

    g = model.graph
    inits = {i.name: i for i in g.initializer}
    keep, n = [], 0
    for nd in g.node:
        if nd.op_type == "Identity" and nd.input[0] in inits:
            t = numpy_helper.from_array(numpy_helper.to_array(inits[nd.input[0]]), nd.output[0])
            g.initializer.append(t)
            n += 1
        else:
            keep.append(nd)
    del g.node[:]
    g.node.extend(keep)
    return n


def export_onnx(
    model,
    path,
    n_points: int,
    *,
    fp16: bool = True,
    batch: int = 1,
    device="cpu",
    opset=17,
    dynamic_n: bool = False,
):
    """Write the ONNX of ``model`` (from ``from_official``) for a static (batch, n_points); FP16 layers and
    FP32 positions by default. Checks that ``fuse.find_layers`` finds every layer of an FP16 export, and prints
    whether the plugins can run it. Returns a summary dict.

    ``dynamic_n``: the point axis (axis 1 of every input and of ``y``) is exported as the dynamic dimension
    ``n_points``; the batch stays static. The graph is traced at ``n_points`` and holds no constant of that
    size (the reshape targets are computed from the input's shape, and the ones column of the FP32 slice sums is
    made at run time), so one ONNX serves every N, and TensorRT needs an optimization profile (``--minShapes``,
    ``--optShapes``, ``--maxShapes``). The plugins read N from the run-time shape; ``fuse.py`` rewrites the graph
    as it does a static one."""
    import copy

    import onnx
    import torch

    c = model.cfg
    m = copy.deepcopy(model).to(device).eval()
    if fp16:
        m = m.half()
    args = tuple(a.to(device) for a in example_inputs(m, n_points, batch))
    with torch.no_grad():
        torch.onnx.export(
            m, args, str(path), opset_version=opset, dynamo=False,
            input_names=m.input_names, output_names=["y"],
            dynamic_axes={k: {1: "n_points"} for k in (*m.input_names, "y")} if dynamic_n else None,
        )  # fmt: skip
    graph = onnx.load(str(path))
    if _inline_shared_initializers(graph):
        onnx.save(graph, str(path))
    if dynamic_n:
        _check_dynamic_n(graph, n_points, batch)
    found = None
    if fp16:
        import fuse

        # the pattern only: sizes the plugins cannot run are reported below, not refused
        found = len(fuse.find_layers(graph, check_sizes=False))
        if found != c["layers"]:
            raise RuntimeError(f"fuse.find_layers found {found} of {c['layers']} layers")
    why = plugin_support(c["heads"], c["dim_head"], c["slices"])
    info = dict(
        cfg=c,
        path=str(path),
        n_points=n_points,
        batch=batch,
        fp16=fp16,
        dynamic_n=dynamic_n,
        layers_found=found,
        plugin=why,
    )
    print(
        f"{path}: {c['variant']} Transolver, {c['layers']} layers, width {c['dim']}, {c['heads']} heads of "
        f"size {c['dim_head']}, {c['slices']} slices; inputs {m.input_names}, "
        f"N {'dynamic (traced at ' + str(n_points) + ')' if dynamic_n else n_points}, "
        f"{'FP16' if fp16 else 'FP32'}"
        + (f"; fuse.py finds {found}/{c['layers']} layers" if fp16 else "")
    )
    if why:
        print(
            f"NOTE: the fused plugins cannot run this model yet: {'; '.join(why)}. fuse.py would "
            "rewrite the graph, but TensorRT cannot run the plugin nodes at this size; build this "
            "unfused graph with TensorRT's standard kernels instead."
        )
    elif not fp16:
        print(
            "NOTE: FP32 export (for checks); the plugins take FP16 graphs, export without --fp32 for them."
        )
    else:
        print("the fused plugins support this size: python python/fuse.py <this onnx> <fused onnx>")
    return info


def _check_dynamic_n(graph, n_points: int, batch: int) -> None:
    """A ``dynamic_n`` export: axis 1 of every input and output is the symbol ``n_points`` and the other axes
    are static; no initializer or ``Constant`` has a dimension of the traced size, and no integer constant
    (a reshape target) holds it. Raises RuntimeError otherwise: such a graph would run at the traced N only.
    Trace at an ``n_points`` that no model dimension equals (width, slices, grid size, ...)."""
    from onnx import numpy_helper

    g = graph.graph
    for v in (*g.input, *g.output):
        dims = v.type.tensor_type.shape.dim
        if dims[1].dim_param != "n_points" or any(
            not d.HasField("dim_value") for i, d in enumerate(dims) if i != 1
        ):
            raise RuntimeError(f"dynamic_n: {v.name} is not (static, n_points, static...)")
    consts = [(i.name, i) for i in g.initializer]
    for nd in g.node:
        if nd.op_type == "Constant":
            consts += [(nd.output[0], a.t) for a in nd.attribute if a.name == "value"]
    for name, t in consts:
        a = numpy_helper.to_array(t)
        if n_points in a.shape or (
            a.dtype.kind in "iu" and a.size <= 8 and n_points in a.ravel().tolist()
        ):
            raise RuntimeError(
                f"dynamic_n: constant {name} (shape {list(a.shape)}) holds the traced N {n_points}; "
                "trace at a point count that differs from every model dimension"
            )


def _load(path, trust_pickle: bool, official_dir, member=None):
    import pickle

    import torch

    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, AttributeError) as e:
        # a whole pickled module (the official ShapeNet-Car / AirfRANS train.py) or a list of them (the
        # official AirfRANS main.py); a missing or unreadable file is reported as such, not caught here
        if not trust_pickle:
            raise SystemExit(
                f"{path} is not a plain state dict ({type(e).__name__}); the official ShapeNet-Car and "
                "AirfRANS scripts save the whole module (AirfRANS main.py a list of them). Re-run with --trust-pickle (it runs code from the file: "
                "only for files you trust) and --official-dir <the official experiment directory>, for "
                "example Transolver/Car-Design-ShapeNetCar, so that its classes can be imported."
            ) from None
        if official_dir:
            sys.path.insert(0, str(official_dir))
        obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, (list, tuple)):
        if member is None and len(obj) != 1:
            raise SystemExit(
                f"{path} holds a list of {len(obj)} models (as the official AirfRANS main.py saves); "
                "choose one with --member <i>"
            )
        i = 0 if member is None else member
        if not -len(obj) <= i < len(obj):
            raise SystemExit(f"{path} holds {len(obj)} models; --member {i} is out of range")
        obj = obj[i]
    elif member is not None:
        raise SystemExit(f"{path} holds one model, not a list; --member does not apply")
    if isinstance(obj, dict):
        for k in ("state_dict", "model"):
            if k in obj and isinstance(obj[k], dict):
                obj = obj[k]
    return obj


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "ckpt", help="official checkpoint: a state dict, or a whole module with --trust-pickle"
    )
    ap.add_argument("dst", help="output ONNX")
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument(
        "--n",
        type=int,
        required=True,
        help="mesh points N of the engine (static), or the N to trace at with --dynamic-n",
    )
    ap.add_argument(
        "--dynamic-n",
        action="store_true",
        help="export the point axis as a dynamic dimension (one ONNX for every N; TensorRT then needs "
        "--minShapes / --optShapes / --maxShapes)",
    )
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--unified-pos", type=int, choices=(0, 1), help="required for a state dict")
    ap.add_argument("--ref", type=int, help="unified-pos grid size (official default 8)")
    ap.add_argument(
        "--act", choices=ACTS, help="activation of a state dict (official default gelu)"
    )
    ap.add_argument(
        "--fp32", action="store_true", help="FP32 graph (for checks; the plugins need FP16)"
    )
    ap.add_argument("--trust-pickle", action="store_true")
    ap.add_argument(
        "--official-dir", help="directory to import the official classes from (whole modules)"
    )
    ap.add_argument(
        "--member",
        type=int,
        help="index of the model in a saved list (the official AirfRANS main.py saves one list per run)",
    )
    a = ap.parse_args(argv)
    obj = _load(a.ckpt, a.trust_pickle, a.official_dir, a.member)
    try:
        model = from_official(obj, a.variant, unified_pos=a.unified_pos, ref=a.ref, act=a.act)
    except (UnsupportedModel, ValueError) as e:
        print(f"{a.ckpt}: {e}", file=sys.stderr)
        return 2
    export_onnx(model, a.dst, a.n, fp16=not a.fp32, batch=a.batch, dynamic_n=a.dynamic_n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
