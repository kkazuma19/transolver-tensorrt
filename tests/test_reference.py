# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""Host tests of the NumPy reference of the plugins, and of the bound's per-node counts."""

import numpy as np
import pytest

import bound
from reference import ref_deslice, ref_slice_agg


def _inputs(B=2, N=29, H=3, G=16, seed=0, dh=8):
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((B, N, 2 * H * dh))
    Ws = rng.standard_normal((dh, G)) * 0.7
    bs = rng.standard_normal(G) * 0.3
    tau = (0.3 + 0.1 * np.arange(H)).reshape(1, H, 1, 1)
    tokp = rng.standard_normal((B, H, G, dh))
    return P, Ws, bs, tau, tokp


def _loops(P, Ws, bs, tau, tokp):
    """The definitions, node by node."""
    B, N, C2 = P.shape
    H, (dh, G) = tau.shape[1], Ws.shape
    C = C2 // 2
    num, den = np.zeros((B, H, G, dh)), np.zeros((B, H, G))
    y = np.zeros((B, N, C))
    for b in range(B):
        for n in range(N):
            for h in range(H):
                x = P[b, n, h * dh : (h + 1) * dh]
                f = P[b, n, C + h * dh : C + (h + 1) * dh]
                lg = (x @ Ws + bs) / tau[0, h, 0, 0]
                w = np.exp(lg - lg.max())
                w /= w.sum()
                num[b, h] += w[:, None] * f[None]
                den[b, h] += w
                y[b, n, h * dh : (h + 1) * dh] = w @ tokp[b, h]
    return num / (den[..., None] + 1e-5), y


@pytest.mark.parametrize("dh,G", [(8, 8), (8, 64), (16, 32), (16, 64), (32, 32), (32, 64)])
def test_reference_matches_the_definition(dh, G):
    P, Ws, bs, tau, tokp = _inputs(G=G, seed=G if dh == 8 else G + dh, dh=dh)
    assert P.shape == (2, 29, 2 * 3 * dh) and tokp.shape == (2, 3, G, dh)
    tok, y = _loops(P, Ws, bs, tau, tokp)
    np.testing.assert_allclose(ref_slice_agg(P, Ws, bs, tau), tok, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ref_deslice(P, tokp, Ws, bs, tau), y, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dh", [8, 16, 32])
def test_reference_shapes_and_partition_of_unity(dh):
    P, Ws, bs, tau, tokp = _inputs(B=1, N=11, H=2, G=32, dh=dh)
    assert ref_slice_agg(P, Ws, bs, tau).shape == (1, 2, 32, dh)
    # the slice weights of a node sum to 1, so a token constant over slices is returned unchanged
    const = np.broadcast_to(np.arange(float(dh)), (1, 2, 32, dh))
    np.testing.assert_allclose(
        ref_deslice(P, const, Ws, bs, tau), np.tile(np.arange(float(dh)), (1, 11, 2))
    )


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_reference_ops_keep_the_input_dtype(dtype):
    from reference import reference_ops

    P, Ws, bs, tau, tokp = (a.astype(dtype) for a in _inputs(B=1, N=11, H=2, G=16))
    agg, des = (c.__new__(c) for c in reference_ops())
    (tok,) = agg._run(P, Ws, bs, tau)
    (y,) = des._run(P, tokp, Ws, bs, tau)
    assert tok.dtype == dtype and y.dtype == dtype


def test_op_names_match_the_plugin_library():
    """The op types fuse.py writes are the names the C++ plugins and creators register."""
    import re
    from pathlib import Path

    from reference import reference_ops

    src = (Path(__file__).parents[1] / "plugin" / "transolver_slice_plugin.cu").read_text()
    assert set(re.findall(r'\? "(\w+)" : "(\w+)"', src)) == {
        ("TransolverSliceAgg", "TransolverDeslice")
    }
    assert 'kVersion = "1"' in src and 'kNamespace = ""' in src
    agg, des = reference_ops()
    assert (agg.__name__, des.__name__) == ("TransolverSliceAgg", "TransolverDeslice")
    import fuse
    from conftest import transolver_graph

    fm, _ = fuse.fuse_model(transolver_graph(layers=1))
    ops = {nd.op_type for nd in fm.graph.node}
    assert {"TransolverSliceAgg", "TransolverDeslice"} <= ops
    for nd in fm.graph.node:
        if nd.op_type.startswith("Transolver"):
            assert {a.name: a.s for a in nd.attribute} == {
                "plugin_version": b"1",
                "plugin_namespace": b"",
            }


def test_bound_counts():
    # Transolver's default attention: 8 heads of 8, 64 slices
    c = bound.slice_counts(8, 8, 64)
    assert c["bytes"] == 512 and c["fma"] == 16_896 and c["exp"] == 1_024
    r = bound.roofline(32_186, 6, 8, 8, 64)
    s = r["s"]
    assert s["floor_tc"] == s["exp"] > s["dram"] > s["fma_tc"]
    assert s["floor_fp32"] == max(s["dram"], s["fma_fp32"], s["exp"])
    assert r["bytes_total"] == 32_186 * 6 * 512
