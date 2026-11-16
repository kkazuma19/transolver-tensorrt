# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""NumPy reference of the two fused plugins, in float64.

    TransolverSliceAgg(P, Ws, bs, tau) -> tok (B, H, G, dh)
        tok[h, g, :] = sum_n w[n, h, g] f[n, h, :] / (sum_n w[n, h, g] + 1e-5)
    TransolverDeslice(P, tokp, Ws, bs, tau) -> y (B, N, C)
        y[n, h dh + d] = sum_g w[n, h, g] tokp[h, g, d]

with w[n, h, :] = softmax_g((x[n, h, :] Ws + bs) / tau_h), x = P[..., :C], f = P[..., C:], C = H dh.
Shapes: P (B, N, 2C); Ws (dh, G); bs (G,); tau (1, H, 1, 1); tokp (B, H, G, dh).

The store variant (``plugin/transolver_slice_store.cu``, ``fuse.py --store``) splits the same function at the
slice weights, which pass 1 rounds to the input dtype and writes:

    TransolverSliceAggStore(P, Ws, bs, tau) -> tok (B, H, G, dh), w (B, H, N, G)
    TransolverDesliceStored(w, tokp) -> y (B, N, C)        y = w @ tokp with heads merged

``store_reference_ops()`` wraps these two the same way (pass both lists as ``new_ops`` for a store graph).

``reference_ops()`` wraps both as ``onnx.reference`` OpRun classes, so a rewritten graph can be evaluated on the
host with ``onnx.reference.ReferenceEvaluator(model, new_ops=reference_ops())``.
"""

from __future__ import annotations

import numpy as np


def _weights(P, Ws, bs, tau):
    """w (B, H, N, G) = softmax_g((x Ws + bs) / tau_h), x = P[..., :C] split into heads; float64."""
    B, N, C2 = P.shape
    H = tau.shape[1]
    dh = C2 // (2 * H)
    x = P[..., : C2 // 2].reshape(B, N, H, dh).transpose(0, 2, 1, 3).astype(np.float64)
    lg = (x @ Ws.astype(np.float64) + bs.astype(np.float64)) / tau.astype(np.float64)
    lg -= lg.max(-1, keepdims=True)
    e = np.exp(lg)
    return e / e.sum(-1, keepdims=True), H, dh


def ref_slice_agg(P, Ws, bs, tau):
    """tok (B, H, G, dh) = w^T f / (sum_n w + 1e-5), the normalised slice tokens."""
    w, H, dh = _weights(P, Ws, bs, tau)
    B, N, C2 = P.shape
    f = P[..., C2 // 2 :].reshape(B, N, H, dh).transpose(0, 2, 1, 3).astype(np.float64)
    num = np.swapaxes(w, -1, -2) @ f
    return num / (w.sum(2)[..., None] + 1e-5)


def ref_deslice(P, tokp, Ws, bs, tau):
    """y (B, N, C) = (w @ tok') with heads merged."""
    w, H, dh = _weights(P, Ws, bs, tau)
    y = w @ tokp.astype(np.float64)  # (B, H, N, dh)
    B, _, N, _ = y.shape
    return y.transpose(0, 2, 1, 3).reshape(B, N, H * dh)


def ref_slice_agg_store(P, Ws, bs, tau):
    """(tok, w): tok as ``ref_slice_agg``; w (B, H, N, G) the slice weights rounded to P's dtype, as stored."""
    w, _, _ = _weights(P, Ws, bs, tau)
    return ref_slice_agg(P, Ws, bs, tau), w.astype(P.dtype)


def ref_deslice_stored(w, tokp):
    """y (B, N, C) = (w @ tok') with heads merged, from the stored weights w (B, H, N, G)."""
    y = w.astype(np.float64) @ tokp.astype(np.float64)  # (B, H, N, dh)
    B, H, N, dh = y.shape
    return y.transpose(0, 2, 1, 3).reshape(B, N, H * dh)


def reference_ops():
    """onnx.reference OpRun classes for TransolverSliceAgg / TransolverDeslice (FP64 inside, the input dtype out)."""
    from onnx.reference.op_run import OpRun

    class TransolverSliceAgg(OpRun):
        op_domain = ""

        def _run(self, P, Ws, bs, tau, plugin_version=None, plugin_namespace=None):
            return (ref_slice_agg(P, Ws, bs, tau).astype(P.dtype),)

    class TransolverDeslice(OpRun):
        op_domain = ""

        def _run(self, P, tokp, Ws, bs, tau, plugin_version=None, plugin_namespace=None):
            return (ref_deslice(P, tokp, Ws, bs, tau).astype(P.dtype),)

    return [TransolverSliceAgg, TransolverDeslice]


def store_reference_ops():
    """onnx.reference OpRun classes for TransolverSliceAggStore / TransolverDesliceStored (FP64 inside; tok, w
    and y in the input dtype)."""
    from onnx.reference.op_run import OpRun

    class TransolverSliceAggStore(OpRun):
        op_domain = ""

        def _run(self, P, Ws, bs, tau, plugin_version=None, plugin_namespace=None):
            tok, w = ref_slice_agg_store(P, Ws, bs, tau)
            return tok.astype(P.dtype), w

    class TransolverDesliceStored(OpRun):
        op_domain = ""

        def _run(self, w, tokp, plugin_version=None, plugin_namespace=None):
            return (ref_deslice_stored(w, tokp).astype(w.dtype),)

    return [TransolverSliceAggStore, TransolverDesliceStored]
