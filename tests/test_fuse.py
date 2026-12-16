# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""Host tests of the graph rewrite: the pattern is found, the plugin nodes replace the slice steps, and the
rewritten graph computes the same function (plugins evaluated by the NumPy reference)."""

import numpy as np
import onnx
import pytest
from onnx import numpy_helper
from onnx.reference import ReferenceEvaluator

import fuse
from conftest import transolver_graph
from reference import reference_ops


def test_find_layers_names_the_tensors():
    m = transolver_graph(layers=2)
    layers = fuse.find_layers(m)
    assert len(layers) == 2
    for k, L in enumerate(layers):
        p = f"/blocks.{k}/attn"
        assert L == dict(
            P=f"{p}/P", Ws=f"{p}/Ws", bs=f"{p}/bs", tau=f"{p}/tau", tok=f"{p}/tok",
            tokp=f"{p}/tokp", y=f"{p}/y", name=f"{p}/in_project_slice/MatMul",
        )  # fmt: skip


def test_fuse_replaces_only_the_slice_steps():
    m = transolver_graph(layers=3)
    fm, n = fuse.fuse_model(m)
    assert n == 3
    ops = [nd.op_type for nd in fm.graph.node]
    assert ops.count("TransolverSliceAgg") == 3 and ops.count("TransolverDeslice") == 3
    names = {nd.name for nd in fm.graph.node}
    assert {f"/transolver_slice_agg_{k}" for k in range(3)} <= names
    assert {f"/transolver_deslice_{k}" for k in range(3)} <= names
    assert not any("in_project_slice" in nd.name for nd in fm.graph.node)
    # the token attention (one Softmax per layer) and the projections stay
    assert ops.count("Softmax") == 3
    for k in range(3):
        for s in ("in_project/MatMul", "to_qkv/MatMul", "to_out/MatMul"):
            assert f"/blocks.{k}/attn/{s}" in names
    agg = [nd for nd in fm.graph.node if nd.op_type == "TransolverSliceAgg"][0]
    attrs = {a.name: a.s for a in agg.attribute}
    assert attrs == {"plugin_version": b"1", "plugin_namespace": b""}
    # the per-node slice weights are gone; the input graph is not modified
    assert not any(o.endswith("/w") for nd in fm.graph.node for o in nd.output)
    assert sum(nd.op_type == "Softmax" for nd in m.graph.node) == 6
    # graph stays topologically ordered and every input is defined
    have = {i.name for i in fm.graph.input} | {i.name for i in fm.graph.initializer} | {""}
    for nd in fm.graph.node:
        assert all(i in have for i in nd.input), nd.name
        have.update(nd.output)
    used = {i for nd in fm.graph.node for i in nd.input}
    assert {i.name for i in fm.graph.initializer} <= used


@pytest.mark.parametrize("dtype,tol", [(np.float32, 1e-5), (np.float16, 2e-2)])
@pytest.mark.parametrize("dh,G", [(8, 8), (8, 16), (8, 64), (16, 32), (16, 64), (32, 32), (32, 64)])
def test_fused_graph_computes_the_same_function(dtype, tol, dh, G):
    m = transolver_graph(
        N=53, H=2, G=G, layers=2, dtype=dtype, seed=G if dh == 8 else G + dh, dh=dh
    )
    fm, _ = fuse.fuse_model(m)
    z = np.random.default_rng(1).standard_normal((1, 53, 2 * dh)).astype(dtype)
    (ref,) = ReferenceEvaluator(m).run(None, {"z": z})
    (got,) = ReferenceEvaluator(fm, new_ops=reference_ops()).run(None, {"z": z})
    assert got.dtype == ref.dtype
    ref, got = ref.astype(np.float64), got.astype(np.float64)
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < tol


def test_find_layers_rejects_other_patterns():
    m = transolver_graph(layers=1)
    sm = [nd for nd in m.graph.node if nd.name.endswith("/attn/Softmax")][0]
    sm.op_type = "Sigmoid"
    with pytest.raises(ValueError, match="Add -> Div -> Softmax"):
        fuse.find_layers(m)


@pytest.mark.parametrize(
    "kw,msg",
    [
        (dict(dh=4), "head size 4"),
        (dict(dh=64), "head size 64"),
        (dict(G=12), "G 12"),
        (dict(H=9), "9 heads"),
        (dict(dh=16, G=8), "head size 16, G 8,"),
        (dict(dh=16, G=256), "head size 16, G 256,"),
        (dict(dh=32, G=8), "head size 32, G 8,"),
        (dict(dh=32, G=128), "head size 32, G 128,"),
        (dict(dh=32, H=9), "9 heads"),
    ],
)
def test_find_layers_rejects_unsupported_shapes(kw, msg):
    m = transolver_graph(layers=1, **kw)
    with pytest.raises(ValueError, match=msg):
        fuse.find_layers(m)
    assert len(fuse.find_layers(m, check_sizes=False)) == 1


def test_supported_sizes():
    """Every size in PLUGIN_SIZES is accepted, at the largest head count."""
    assert fuse.PLUGIN_SIZES == {
        8: (8, 16, 32, 64, 128, 256),
        16: (16, 32, 64, 128),
        32: (16, 32, 64),
    }
    for dh, gs in fuse.PLUGIN_SIZES.items():
        for G in gs:
            assert len(fuse.find_layers(transolver_graph(N=5, layers=1, H=8, G=G, dh=dh))) == 1


def test_supported_sizes_match_the_plugin_library():
    """PLUGIN_SIZES is the set tslice_supported() accepts and tslice_launch_dh dispatches."""
    import re
    from pathlib import Path

    src = (Path(__file__).parents[1] / "plugin" / "transolver_slice_plugin.cu").read_text()
    body = src[src.index('extern "C" int tslice_supported') :]
    body = body[: body.index("\n}\n")]
    cu = {
        int(dh): tuple(int(g) for g in re.findall(r"G == (\d+)", gs))
        for dh, gs in re.findall(r"case (\d+): return ([^;]+);", body)
    }
    assert cu == fuse.PLUGIN_SIZES
    # every (dh, G) beyond dh 8 has a launch case, each case label launches its own kernel, no other case exists
    launch = src[src.index('extern "C" int tslice_launch_dh') :]
    launch = launch[: launch.index("\n}\n")]
    pairs = re.findall(r"case (\d+): launch_g_dh<(\d+), (\d+)>", launch)
    assert pairs and all(int(k) == 1000 * int(d) + int(g) for k, g, d in pairs)
    assert len(pairs) == len(re.findall(r"case \d+:", launch))
    cases = {(int(d), int(g)) for _, g, d in pairs}
    assert len(cases) == len(pairs)
    assert cases == {(dh, G) for dh, gs in fuse.PLUGIN_SIZES.items() if dh != 8 for G in gs}


def test_find_layers_rejects_other_layouts():
    # x and f swapped: x is index 1 of the transposed projection, which the plugins would read as f
    m = transolver_graph(layers=1)
    for nd in m.graph.node:
        if nd.op_type == "Gather":
            nd.input[1] = {"i0": "i1", "i1": "i0"}[nd.input[1]]
    with pytest.raises(ValueError, match="index 0"):
        fuse.find_layers(m)
    # heads and dh in another order
    m = transolver_graph(layers=1)
    tr = [nd for nd in m.graph.node if nd.name.endswith("/attn/Transpose")][0]
    tr.attribute[0].ints[:] = [2, 0, 1, 3, 4]
    with pytest.raises(ValueError, match="perm"):
        fuse.find_layers(m)


def test_find_layers_reads_a_constant_node_index():
    """The exporters write the Gather index as a Constant node (the synthetic graph as an initializer)."""
    from onnx import helper, numpy_helper

    m = transolver_graph(layers=1)
    ga = [nd for nd in m.graph.node if nd.name.endswith("/attn/Gather")][0]
    c = helper.make_node(
        "Constant", [], ["idx0"], value=numpy_helper.from_array(np.array(0, np.int64))
    )
    ga.input[1] = "idx0"
    m.graph.node.insert(0, c)
    assert len(fuse.find_layers(m)) == 1
    m.graph.node[0].attribute[0].t.CopyFrom(numpy_helper.from_array(np.array(1, np.int64)))
    with pytest.raises(ValueError, match="index 0"):
        fuse.find_layers(m)


def test_cli(tmp_path, capsys):
    src, dst = tmp_path / "in.onnx", tmp_path / "out.onnx"
    onnx.save(transolver_graph(layers=2), src)
    assert fuse.main([str(src), str(dst)]) == 0
    assert "2 layers fused" in capsys.readouterr().out
    fm = onnx.load(dst)
    assert sum(nd.op_type == "TransolverDeslice" for nd in fm.graph.node) == 2
    # weights are carried over unchanged
    w0 = {i.name: numpy_helper.to_array(i) for i in onnx.load(src).graph.initializer}
    for i in fm.graph.initializer:
        np.testing.assert_array_equal(numpy_helper.to_array(i), w0[i.name])


def test_cli_refuses_a_graph_without_layers(tmp_path):
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    g = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "g", [x], [y])
    src = tmp_path / "in.onnx"
    onnx.save(helper.make_model(g), src)
    assert fuse.main([str(src), str(tmp_path / "out.onnx")]) == 1
    assert not (tmp_path / "out.onnx").exists()


def test_cli_refuses_an_unsupported_size(tmp_path, capsys):
    src, dst = tmp_path / "in.onnx", tmp_path / "out.onnx"
    onnx.save(transolver_graph(layers=1, dh=4), src)
    assert fuse.main([str(src), str(dst)]) == 2
    assert "head size 4" in capsys.readouterr().out
    assert not dst.exists()


def test_find_layers_checks_tau_and_the_reshape_target():
    from onnx import numpy_helper

    m = transolver_graph(layers=1, H=2)
    tau = [i for i in m.graph.initializer if i.name.endswith("/tau")][0]
    tau.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tau).reshape(2, 1, 1), tau.name))
    with pytest.raises(ValueError, match=r"shape \(1, H, 1, 1\)"):
        fuse.find_layers(m)
    # heads and head size exchanged in the reshape target: same element count, a different layout
    m = transolver_graph(layers=1, N=11, H=2, dh=8)
    t = [i for i in m.graph.initializer if i.name == "shape5"][0]
    t.CopyFrom(numpy_helper.from_array(np.array([1, 11, 2, 8, 2], np.int64), "shape5"))
    with pytest.raises(ValueError, match="reshaped to"):
        fuse.find_layers(m, check_sizes=False)
    # a -1 for the head size is the same layout and is accepted
    t.CopyFrom(numpy_helper.from_array(np.array([1, 11, 2, 2, -1], np.int64), "shape5"))
    assert len(fuse.find_layers(m)) == 1


@pytest.mark.parametrize("axis,ok", [(None, True), (-1, True), (3, True), (2, False), (1, False)])
def test_find_layers_checks_the_softmax_axis(axis, ok):
    from onnx import helper

    m = transolver_graph(layers=1)
    sm = [nd for nd in m.graph.node if nd.name.endswith("/attn/Softmax")][0]
    del sm.attribute[:]
    if axis is not None:
        sm.attribute.append(helper.make_attribute("axis", axis))
    if ok:
        assert len(fuse.find_layers(m)) == 1
    else:
        with pytest.raises(ValueError, match="over the slices"):
            fuse.find_layers(m)
    # before opset 13 the default axis is 1
    if axis is None:
        m.opset_import[0].version = 12
        with pytest.raises(ValueError, match="got axis 1"):
            fuse.find_layers(m)


def test_identity_shared_parameters_are_read_through():
    """An exporter that stores equal parameters once feeds the other layers through Identity."""
    from onnx import helper

    m = transolver_graph(N=29, H=2, G=16, layers=2, dtype=np.float32, seed=3)
    for k, nm in enumerate(("Ws", "bs", "tau")):
        name = f"/blocks.1/attn/{nm}"
        for nd in m.graph.node:
            for j, i in enumerate(nd.input):
                if i == name:
                    nd.input[j] = name + "_id"
        m.graph.node.insert(0, helper.make_node("Identity", [name], [name + "_id"], name=f"id{k}"))
    layers = fuse.find_layers(m)
    assert [L["Ws"] for L in layers] == ["/blocks.0/attn/Ws", "/blocks.1/attn/Ws"]
    fm, n = fuse.fuse_model(m)
    assert n == 2 and not any(nd.op_type == "Identity" for nd in fm.graph.node)
    z = np.random.default_rng(2).standard_normal((1, 29, 16)).astype(np.float32)
    (ref,) = ReferenceEvaluator(m).run(None, {"z": z})
    (got,) = ReferenceEvaluator(fm, new_ops=reference_ops()).run(None, {"z": z})
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 1e-5


@pytest.mark.parametrize(
    "eps,ok",
    [
        (np.float32(1e-5), True),
        (np.float16(1e-5), True),  # 1e-5 rounded to FP16 is still the plugins' 1e-5
        (np.float32(1e-6), False),
        (np.float32(2e-5), False),
        (np.float32(0.0), False),
    ],
)
def test_find_layers_checks_the_slice_token_eps(eps, ok):
    """The plugins hard-code the 1e-5 of tok = (w^T f) / (sum_n w + 1e-5); another constant is refused."""
    from onnx import numpy_helper

    m = transolver_graph(layers=2)
    e = [i for i in m.graph.initializer if i.name == "eps"][0]
    e.CopyFrom(numpy_helper.from_array(np.array(eps), "eps"))
    if ok:
        assert len(fuse.find_layers(m)) == 2
    else:
        with pytest.raises(ValueError, match="1e-05 to the slice-token denominator"):
            fuse.find_layers(m)
        with pytest.raises(ValueError, match="slice-token denominator"):
            fuse.find_layers(m, check_sizes=False)  # not a size check: kept without it


def test_find_layers_reads_the_eps_from_a_constant_node():
    from onnx import helper, numpy_helper

    for value, ok in ((1e-5, True), (1e-6, False)):
        m = transolver_graph(layers=1)
        t = numpy_helper.from_array(np.array(value, np.float32), "eps_c")
        m.graph.node.insert(0, helper.make_node("Constant", [], ["eps_c"], name="eps_c", value=t))
        add = [nd for nd in m.graph.node if nd.name == "/blocks.0/attn/Add"][0]
        add.input[1] = "eps_c"
        if ok:
            assert len(fuse.find_layers(m)) == 1
        else:
            with pytest.raises(ValueError, match=r"the graph adds 1e-06 \(float32\)"):
                fuse.find_layers(m)


def test_find_layers_refuses_a_slice_token_normaliser_without_eps():
    m = transolver_graph(layers=1)
    add = [nd for nd in m.graph.node if nd.name == "/blocks.0/attn/Add"][0]
    add.op_type, add.input[1] = "Identity", add.input[0]
    del add.input[1:]
    with pytest.raises(ValueError, match="Div by an Add"):
        fuse.find_layers(m)
