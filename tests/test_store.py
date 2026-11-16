# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""Host tests of the store variant (``fuse.py --store``, ``plugin/transolver_slice_store.cu``): the rewrite
emits the two store nodes with the slice weights as a tensor between them, the rewritten graph computes the
same function (NumPy reference), and the default (recompute) rewrite is not changed by the option."""

import re
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx.reference import ReferenceEvaluator

import fuse
import reference as R
from conftest import transolver_graph

PLUGIN = Path(__file__).resolve().parents[1] / "plugin"


def test_store_rewrite_structure():
    m = transolver_graph(layers=3)
    fm, n = fuse.fuse_model(m, store=True)
    assert n == 3
    ops = [nd.op_type for nd in fm.graph.node]
    assert ops.count("TransolverSliceAggStore") == 3 and ops.count("TransolverDesliceStored") == 3
    assert "TransolverSliceAgg" not in ops and "TransolverDeslice" not in ops
    assert ops.count("Softmax") == 3  # the token attention stays; the slice softmax is in pass 1
    for k in range(3):
        (agg,) = [nd for nd in fm.graph.node if nd.name == f"/transolver_slice_agg_store_{k}"]
        (des,) = [nd for nd in fm.graph.node if nd.name == f"/transolver_deslice_stored_{k}"]
        p = f"/blocks.{k}/attn"
        assert list(agg.input) == [f"{p}/P", f"{p}/Ws", f"{p}/bs", f"{p}/tau"]
        assert list(agg.output) == [f"{p}/tok", f"/transolver_slice_w_{k}"]
        # pass 2 reads the stored weights and the attended tokens only: not P, not the slice parameters
        assert list(des.input) == [f"/transolver_slice_w_{k}", f"{p}/tokp"]
        assert list(des.output) == [f"{p}/y"]
        assert {a.name: a.s for a in agg.attribute} == {
            "plugin_version": b"1",
            "plugin_namespace": b"",
        }
    have = {i.name for i in fm.graph.input} | {i.name for i in fm.graph.initializer} | {""}
    for nd in fm.graph.node:
        assert all(i in have for i in nd.input), nd.name
        have.update(nd.output)


def test_default_rewrite_is_not_changed_by_the_option():
    for kw in (dict(), dict(dh=16, G=32), dict(dh=32, G=64, H=2)):
        m = transolver_graph(layers=2, **kw)
        a, _ = fuse.fuse_model(m)
        b, _ = fuse.fuse_model(m, store=False)
        assert a.SerializeToString() == b.SerializeToString()
        ops = {nd.op_type for nd in a.graph.node}
        assert {"TransolverSliceAgg", "TransolverDeslice"} <= ops
        assert not {"TransolverSliceAggStore", "TransolverDesliceStored"} & ops


@pytest.mark.parametrize("dtype,tol", [(np.float32, 1e-5), (np.float16, 2e-2)])
@pytest.mark.parametrize("dh,G", [(8, 16), (8, 64), (16, 32), (16, 64), (32, 32), (32, 64)])
def test_store_graph_computes_the_same_function(dtype, tol, dh, G):
    m = transolver_graph(N=45, H=2, G=G, layers=2, dtype=dtype, dh=dh)
    rng = np.random.default_rng(1)
    z = rng.standard_normal((1, 45, 2 * dh)).astype(dtype)
    (y0,) = ReferenceEvaluator(m).run(None, {"z": z})
    fs, _ = fuse.fuse_model(m, store=True)
    fr, _ = fuse.fuse_model(m)
    (ys,) = ReferenceEvaluator(fs, new_ops=R.store_reference_ops()).run(None, {"z": z})
    (yr,) = ReferenceEvaluator(fr, new_ops=R.reference_ops()).run(None, {"z": z})
    assert ys.dtype == dtype and ys.shape == y0.shape
    y0, ys, yr = (a.astype(np.float64) for a in (y0, ys, yr))
    assert np.linalg.norm(ys - y0) / np.linalg.norm(y0) < tol
    # against the recompute rewrite the only difference is the rounding of the stored weights
    assert np.linalg.norm(ys - yr) / np.linalg.norm(yr) < (1e-6 if dtype == np.float32 else 5e-3)


@pytest.mark.parametrize("dh", [8, 16, 32])
def test_store_reference_splits_the_recompute_reference(dh):
    rng = np.random.default_rng(2)
    B, N, H, G = 1, 29, 3, 16
    C = H * dh
    P = rng.standard_normal((B, N, 2 * C))
    Ws, bs = rng.standard_normal((dh, G)) * 0.5, rng.standard_normal(G) * 0.2
    tau = (0.4 + 0.1 * np.arange(H)).reshape(1, H, 1, 1)
    tokp = rng.standard_normal((B, H, G, dh))
    tok, w = R.ref_slice_agg_store(P, Ws, bs, tau)
    assert w.shape == (B, H, N, G) and w.dtype == P.dtype
    np.testing.assert_allclose(w.sum(-1), 1.0, atol=1e-12)
    np.testing.assert_array_equal(tok, R.ref_slice_agg(P, Ws, bs, tau))
    # in float64 nothing is rounded: pass 2 from the stored weights is the recompute de-slice
    np.testing.assert_allclose(
        R.ref_deslice_stored(w, tokp), R.ref_deslice(P, tokp, Ws, bs, tau), rtol=0, atol=1e-13
    )
    # float16 storage: w is rounded once
    P16 = P.astype(np.float16)
    _, w16 = R.ref_slice_agg_store(P16, Ws.astype(np.float16), bs.astype(np.float16), tau)
    assert w16.dtype == np.float16 and np.abs(w16.astype(np.float64).sum(-1) - 1).max() < 5e-3


def test_store_refuses_sizes_without_a_store_kernel():
    m = transolver_graph(G=8)  # dh 8, G 8: shipped (CUDA-core kernel), no store kernel
    assert fuse.fuse_model(m)[1] == 2
    with pytest.raises(ValueError, match="store variant needs G >= 16"):
        fuse.fuse_model(m, store=True)
    assert fuse.fuse_model(m, store=True, check_sizes=False)[1] == 2


def test_store_names_and_sizes_match_the_store_library():
    src = (PLUGIN / "transolver_slice_store.cu").read_text()
    for name in ("TransolverSliceAggStore", "TransolverDesliceStored"):
        assert f'"{name}"' in src
        assert name in {c.__name__ for c in R.store_reference_ops()}
    # the launch table: every shipped size with G >= 16, nothing else
    cases = {
        (int(c) // 1000, int(c) % 1000, int(g), int(d))
        for c, g, d in re.findall(r"case (\d+): launch_store<(\d+), (\d+)>", src)
    }
    assert all(dh == d and G == g for dh, G, g, d in cases)
    want = {(dh, G) for dh, gs in fuse.PLUGIN_SIZES.items() for G in gs if G >= 16}
    assert {(dh, G) for dh, G, _, _ in cases} == want
    # the shipped source is included, not copied: its kernels and plugins stay in one file
    assert '#include "transolver_slice_plugin.cu"' in src
    assert "REGISTER_TENSORRT_PLUGIN(AggStoreCreator)" in src


def test_store_cli(tmp_path, capsys):
    src, dst = tmp_path / "a.onnx", tmp_path / "b.onnx"
    onnx.save(transolver_graph(layers=2), str(src))
    assert fuse.main([str(src), str(dst), "--store"]) == 0
    assert "2 layers fused (store variant)" in capsys.readouterr().out
    ops = [nd.op_type for nd in onnx.load(str(dst)).graph.node]
    assert ops.count("TransolverSliceAggStore") == 2
    assert fuse.main([str(src), str(dst)]) == 0
    assert "(store variant)" not in capsys.readouterr().out
