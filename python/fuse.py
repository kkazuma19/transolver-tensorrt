# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""ONNX graph rewrite: each Transolver layer's slice steps become the two fused plugin nodes.

Per layer, the ops from the input projection's output ``P`` (B, N, 2C) to the de-sliced (B, N, C) tensor that
feeds the output projection ``to_out`` are replaced by ``TransolverSliceAgg`` and ``TransolverDeslice``
(``plugin/transolver_slice_plugin.cu``). The attention among the G slice tokens and every other op are kept as
they are, so the rewritten graph differs from the input only in the slice steps. The per-node slice weights
(B, H, N, G) no longer exist as a tensor.

Expected graph (one per layer; see ``find_layers`` and the README): the input projection ``in_project`` writes
``P = [x, f]`` (2C wide), which is reshaped to (B, N, 2, H, dh), transposed and split with ``Gather``;
``/in_project_slice/MatMul`` + ``Add`` + ``Div`` (by the temperature tau) + ``Softmax`` give the slice weights;
the slice tokens, (w^T f) / (sum_n w + 1e-5) with the 1e-5 the plugins hard-code (``SLICE_EPS``), reach the
``/to_qkv`` MatMul through a ``Cast`` to FP16; the de-slice is a ``MatMul`` of the
slice weights with the attended tokens, followed by ``Transpose`` and ``Reshape``.

Shapes follow the ONNX: P (1, N, 2C) fp16 with C = H dh; Ws (dh, G); bs (G,); tau (1, H, 1, 1). The sizes the
plugins run are ``PLUGIN_SIZES`` (head size -> slice counts) with at most ``PLUGIN_MAX_HEADS`` heads.

Usage: ``python python/fuse.py in.onnx out.onnx``

``--store`` (``fuse_model(..., store=True)``) writes the store variant instead, an ablation of the recompute
design: ``TransolverSliceAggStore`` (P, Ws, bs, tau -> tok, w) writes the slice weights w (B, H, N, G) and
``TransolverDesliceStored`` (w, tok' -> y) reads them (``plugin/transolver_slice_store.cu``, a separate library).
Without it the rewrite is unchanged.
"""

from __future__ import annotations

import argparse
import copy
import re

import numpy as np


def _maps(g):
    prod, cons = {}, {}
    for n in g.node:
        for o in n.output:
            prod[o] = n
        for i in n.input:
            cons.setdefault(i, []).append(n)
    return prod, cons


# head size -> supported slice counts G; must match tslice_supported() in plugin/transolver_slice_plugin.cu
PLUGIN_SIZES = {
    8: (8, 16, 32, 64, 128, 256),
    16: (16, 32, 64, 128),
    32: (16, 32, 64),
}
PLUGIN_MAX_HEADS = 8  # heads x 32 <= 256 threads per block
# the constant of the slice-token denominator, sum_n w + eps; hard-coded in both plugin libraries
SLICE_EPS = 1e-5


def plugin_sizes_text() -> str:
    """The supported set in words, for error messages."""
    return "; ".join(
        f"head size {dh} with G in {', '.join(map(str, gs))}" for dh, gs in PLUGIN_SIZES.items()
    )


def _need(cond, msg):
    """A pattern or shape error (ValueError, so that ``python -O`` keeps the check)."""
    if not cond:
        raise ValueError(msg)


def _const(g, prod, inits, name):
    """The value of a tensor held as an initializer or produced by a ``Constant`` node, else None."""
    from onnx import numpy_helper

    if name in inits:
        return numpy_helper.to_array(inits[name])
    p = prod.get(name)
    if p is not None and p.op_type == "Constant":
        for a in p.attribute:
            if a.name == "value":
                return numpy_helper.to_array(a.t)
    return None


def _initializer(prod, inits, name):
    """``name``, or the initializer it is the ``Identity`` of (left unchanged otherwise)."""
    p = prod.get(name)
    if name not in inits and p is not None and p.op_type == "Identity" and p.input[0] in inits:
        return p.input[0]
    return name


def find_layers(model, check_sizes: bool = True) -> list[dict]:
    """Per Transolver layer: P, Ws, bs, tau, the token tensor fed to to_qkv (tok), the attended tokens fed back
    (tokp), and the de-sliced tensor fed to to_out (y). Ws, bs and tau are initializers; one fed through
    ``Identity`` of an initializer is read as that initializer. Checks the expected pattern (module docstring),
    the layout the plugins assume (P reshaped to (B, N, 2, H, dh) or (B, N, 2, H, -1) where the target is a
    constant, the softmax over the last axis, transposed by
    perm [2, 0, 3, 1, 4], x the Gather of index 0 on axis 0, tau of shape (1, H, 1, 1), the slice tokens a
    ``Div`` by ``Add`` of the constant ``SLICE_EPS`` in the tensor's dtype) and, with
    ``check_sizes``, the sizes they support (``PLUGIN_SIZES``, at most ``PLUGIN_MAX_HEADS`` heads); raises
    ValueError otherwise."""
    g = model.graph
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 13)
    prod, cons = _maps(g)
    inits = {i.name: i for i in g.initializer}
    dims = {i.name: list(i.dims) for i in g.initializer}
    out = []
    for n in g.node:
        if n.op_type != "MatMul" or not re.search(r"/in_project_slice(_\d+)?/MatMul$", n.name):
            continue
        gather = prod[n.input[0]]
        tr = prod[gather.input[0]]
        rs = prod[tr.input[0]]
        _need(
            (gather.op_type, tr.op_type, rs.op_type) == ("Gather", "Transpose", "Reshape"),
            f"{n.name}: expected Reshape -> Transpose -> Gather in front of in_project_slice",
        )
        perm = [list(a.ints) for a in tr.attribute if a.name == "perm"]
        _need(
            perm == [[2, 0, 3, 1, 4]],
            f"{n.name}: the transpose after the input projection has perm {perm}; the plugins assume "
            "[2, 0, 3, 1, 4] (B, N, 2, H, dh) -> (2, B, H, N, dh)",
        )
        idx = _const(g, prod, inits, gather.input[1])
        axis = [a.i for a in gather.attribute if a.name == "axis"] or [0]
        _need(
            idx is not None and idx.size == 1 and int(idx) == 0 and axis == [0],
            f"{n.name}: x must be index 0 of axis 0 of the transposed projection (x = P[..., :C]); got "
            f"index {None if idx is None else idx.tolist()} on axis {axis[0]}",
        )
        P = rs.input[0]
        Ws = n.input[1]
        (add,) = cons[n.output[0]]
        bs = [i for i in add.input if i != n.output[0]][0]
        (div,) = cons[add.output[0]]
        tau = div.input[1]
        (sm,) = cons[div.output[0]]
        _need(
            (add.op_type, div.op_type, sm.op_type) == ("Add", "Div", "Softmax"),
            f"{n.name}: expected Add -> Div -> Softmax after in_project_slice",
        )
        sm_axis = ([a.i for a in sm.attribute if a.name == "axis"] or [-1 if opset >= 13 else 1])[0]
        _need(
            sm_axis in (-1, 3),
            f"{n.name}: the softmax must be over the slices (axis -1 of (B, H, N, G)); got axis {sm_axis}",
        )
        # an exporter that stores equal parameters once feeds the other layers through Identity: read through it
        Ws, bs, tau = (_initializer(prod, inits, t) for t in (Ws, bs, tau))
        _need(
            Ws in inits and bs in inits and tau in inits,
            f"{n.name}: the slice weight, bias and temperature must be initializers (or the Identity of one)",
        )
        _need(
            len(dims[tau]) == 4 and dims[tau][0] == dims[tau][2] == dims[tau][3] == 1,
            f"{n.name}: the temperature must have shape (1, H, 1, 1); got {dims[tau]}",
        )
        _need(len(dims[Ws]) == 2, f"{n.name}: the slice weight must be 2-D (dh, G); got {dims[Ws]}")
        dh, G = dims[Ws]
        H = dims[tau][1]
        tgt = _const(g, prod, inits, rs.input[1])
        _need(
            tgt is None or (tgt.size == 5 and list(tgt[-3:]) in ([2, H, dh], [2, H, -1])),
            f"{n.name}: the input projection must be reshaped to (B, N, 2, H, dh) = (.., .., 2, {H}, {dh}); "
            f"got {None if tgt is None else tgt.tolist()}",
        )
        _need(
            not check_sizes or (G in PLUGIN_SIZES.get(dh, ()) and H <= PLUGIN_MAX_HEADS),
            f"{n.name}: the plugins support {plugin_sizes_text()}, and at most {PLUGIN_MAX_HEADS} heads; "
            f"got head size {dh}, G {G}, {H} heads",
        )
        # the de-slice MatMul: Softmax output x attended tokens (fp16)
        ds = [c for c in cons[sm.output[0]] if c.op_type == "MatMul"]
        _need(len(ds) == 1, f"{n.name}: expected one de-slice MatMul on the slice weights")
        ds = ds[0]
        tokp = ds.input[1]
        t3 = cons[ds.output[0]][0]
        r1 = cons[t3.output[0]][0]
        _need(
            (t3.op_type, r1.op_type) == ("Transpose", "Reshape"),
            f"{n.name}: expected Transpose -> Reshape after the de-slice MatMul",
        )
        y = r1.output[0]
        # tok: the Cast to fp16 in front of to_qkv, reached from the aggregation MatMul
        to_qkv = [
            c
            for c in g.node
            if c.op_type == "MatMul" and "/to_qkv" in c.name and _dep(prod, c.input[0], sm)
        ]
        _need(len(to_qkv) == 1, f"{n.name}: expected one /to_qkv MatMul fed by the slice tokens")
        tok = to_qkv[0].input[0]
        _need(
            prod[tok].op_type == "Cast",
            f"{n.name}: the slice tokens must reach to_qkv through a Cast",
        )
        # the normaliser: tok = num / (den + eps), with the eps the plugins hard-code
        tdiv = prod.get(prod[tok].input[0])
        tadd = prod.get(tdiv.input[1]) if tdiv is not None and tdiv.op_type == "Div" else None
        _need(
            tadd is not None and tadd.op_type == "Add",
            f"{n.name}: expected the slice tokens as a Div by an Add (sum_n w + {SLICE_EPS:g}) in front of "
            "the Cast to to_qkv",
        )
        eps = [e for e in (_const(g, prod, inits, i) for i in tadd.input) if e is not None]
        _need(
            len(eps) == 1
            and eps[0].size == 1
            and eps[0].dtype.kind == "f"
            and eps[0].reshape(()) == np.asarray(SLICE_EPS, eps[0].dtype),
            f"{n.name}: the plugins add {SLICE_EPS:g} to the slice-token denominator; the graph adds "
            f"{', '.join(f'{float(e.flat[0]):g} ({e.dtype})' for e in eps) if eps else 'no constant'}",
        )
        out.append(dict(P=P, Ws=Ws, bs=bs, tau=tau, tok=tok, tokp=tokp, y=y, name=n.name))
    return out


def _dep(prod, t, node, depth=12):
    """True if tensor t is computed from `node` within `depth` producers."""
    frontier = [t]
    for _ in range(depth):
        nxt = []
        for x in frontier:
            p = prod.get(x)
            if p is None:
                continue
            if p is node:
                return True
            nxt.extend(p.input)
        frontier = nxt
    return False


def _prune(g, keep_outputs):
    """Drop nodes whose outputs reach no graph output (dead after the surgery)."""
    prod, _ = _maps(g)
    live, stack = set(), list(keep_outputs)
    while stack:
        t = stack.pop()
        p = prod.get(t)
        if p is None or id(p) in live:
            continue
        live.add(id(p))
        stack.extend(p.input)
    kept = [n for n in g.node if id(n) in live]
    del g.node[:]
    g.node.extend(kept)
    used = {i for n in g.node for i in n.input}
    inits = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(inits)
    vi = [
        v for v in g.value_info if v.name in used or v.name in {o for n in g.node for o in n.output}
    ]
    del g.value_info[:]
    g.value_info.extend(vi)


def fuse_model(model, check_sizes: bool = True, store: bool = False):
    """(a copy of the graph with each layer's slice steps replaced by the two plugin nodes, number of layers).
    ``check_sizes=False`` rewrites sizes the plugins cannot run (for host checks with the NumPy reference).
    ``store=True``: the store-variant nodes (module docstring); the slice weights of layer k become the tensor
    ``/transolver_slice_w_<k>``. The store kernels need G >= 16 (checked with ``check_sizes``)."""
    from onnx import helper

    m = copy.deepcopy(model)
    g = m.graph
    layers = find_layers(m, check_sizes)
    prod, _ = _maps(g)
    new_nodes = []
    for k, L in enumerate(layers):
        # rename the producers' outputs away so the plugins can take over the tensor names
        for t in (L["tok"], L["y"]):
            p = prod[t]
            p.output[list(p.output).index(t)] = t + "__unfused"
        if store:
            G = next(list(i.dims) for i in g.initializer if i.name == L["Ws"])[1]
            _need(
                not check_sizes or G >= 16,
                f"{L['name']}: the store variant needs G >= 16; got G {G}",
            )
            w = f"/transolver_slice_w_{k}"
            new_nodes.append(
                (
                    L["tok"],
                    helper.make_node(
                        "TransolverSliceAggStore",
                        [L["P"], L["Ws"], L["bs"], L["tau"]],
                        [L["tok"], w],
                        name=f"/transolver_slice_agg_store_{k}",
                        plugin_version="1",
                        plugin_namespace="",
                    ),
                )
            )
            new_nodes.append(
                (
                    L["y"],
                    helper.make_node(
                        "TransolverDesliceStored",
                        [w, L["tokp"]],
                        [L["y"]],
                        name=f"/transolver_deslice_stored_{k}",
                        plugin_version="1",
                        plugin_namespace="",
                    ),
                )
            )
            continue
        new_nodes.append(
            (
                L["tok"],
                helper.make_node(
                    "TransolverSliceAgg",
                    [L["P"], L["Ws"], L["bs"], L["tau"]],
                    [L["tok"]],
                    name=f"/transolver_slice_agg_{k}",
                    plugin_version="1",
                    plugin_namespace="",
                ),
            )
        )
        new_nodes.append(
            (
                L["y"],
                helper.make_node(
                    "TransolverDeslice",
                    [L["P"], L["tokp"], L["Ws"], L["bs"], L["tau"]],
                    [L["y"]],
                    name=f"/transolver_deslice_{k}",
                    plugin_version="1",
                    plugin_namespace="",
                ),
            )
        )
    # insert each plugin node right after its inputs' producers (topological order): append, then re-sort
    for _, nd in new_nodes:
        g.node.append(nd)
    _toposort(g)
    _prune(g, [o.name for o in g.output])
    return m, len(layers)


def _toposort(g):
    have = {i.name for i in g.input} | {i.name for i in g.initializer} | {""}
    nodes, out = list(g.node), []
    while nodes:
        rest = []
        for n in nodes:
            if all(i in have for i in n.input):
                out.append(n)
                have.update(n.output)
            else:
                rest.append(n)
        if len(rest) == len(nodes):
            raise ValueError(f"toposort: cycle or missing input at {rest[0].name}")
        nodes = rest
    del g.node[:]
    g.node.extend(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", help="input ONNX (FP16 Transolver graph)")
    ap.add_argument("dst", help="output ONNX with the slice steps replaced by the plugin nodes")
    ap.add_argument(
        "--store",
        action="store_true",
        help="the store variant (slice weights written in pass 1 and read in pass 2), for the ablation",
    )
    a = ap.parse_args(argv)
    import onnx

    try:
        fused, n = fuse_model(onnx.load(a.src), store=a.store)
    except ValueError as e:
        print(f"{a.src}: {e}; nothing written")
        return 2
    if n == 0:
        print(
            f"{a.src}: no Transolver layer found (no /in_project_slice/MatMul node); nothing written"
        )
        return 1
    onnx.save(fused, a.dst)
    print(f"{a.src} -> {a.dst}: {n} layers fused" + (" (store variant)" if a.store else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
