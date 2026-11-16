# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""Puts python/ on the import path and builds a small synthetic Transolver graph for the tests."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def transolver_graph(N=37, H=2, G=16, layers=2, dtype=np.float16, seed=0, dh=8):
    """A tiny Transolver stack (Physics-Attention only, residual) in ONNX, in the pattern ``fuse.find_layers``
    expects: z (1, N, C) -> per layer z + to_out(PhysicsAttention(z)), C = H * dh.

    The slice tokens are summed in FP32 (w^T [f, 1], the normaliser as the last column) and cast back to the
    layer dtype in front of ``to_qkv``; the attention among the G tokens runs in FP32."""
    from onnx import TensorProto, helper, numpy_helper

    C = H * dh
    DT = TensorProto.FLOAT16 if dtype == np.float16 else TensorProto.FLOAT
    rng = np.random.default_rng(seed)
    inits, nodes = [], []

    def init(name, a):
        inits.append(numpy_helper.from_array(np.asarray(a), name))
        return name

    def node(op, ins, outs, name, **kw):
        nodes.append(helper.make_node(op, ins, outs, name=name, **kw))
        return outs[0]

    init("shape5", np.array([1, N, 2, H, dh], np.int64))
    init("shape3", np.array([1, N, C], np.int64))
    init("i0", np.array(0, np.int64))
    init("i1", np.array(1, np.int64))
    init("s0", np.array([0], np.int64))
    init("sdh", np.array([dh], np.int64))
    init("send", np.array([dh + 1], np.int64))
    init("ax", np.array([-1], np.int64))
    init("split3", np.array([dh, dh, dh], np.int64))
    init("eps", np.array(1e-5, np.float32))
    init("scale", np.array(dh**-0.5, np.float32))
    init("ones", np.ones((1, H, N, 1), np.float32))
    z = "z"
    for k in range(layers):
        p = f"/blocks.{k}/attn"

        def w(name, shape, s):
            # scaled with the head size so that every width keeps the activations of dh 8 (factor 1 there)
            a = rng.standard_normal(shape) * s * (8 / dh) ** 0.5
            return init(f"{p}/{name}", a.astype(dtype))

        P0 = node("MatMul", [z, w("Win", (C, 2 * C), 0.4)], [f"{p}/P0"], f"{p}/in_project/MatMul")
        P = node("Add", [P0, w("bin", (2 * C,), 0.1)], [f"{p}/P"], f"{p}/in_project/Add")
        r = node("Reshape", [P, "shape5"], [f"{p}/r"], f"{p}/Reshape")
        xf = node("Transpose", [r], [f"{p}/xf"], f"{p}/Transpose", perm=[2, 0, 3, 1, 4])
        x = node("Gather", [xf, "i0"], [f"{p}/x"], f"{p}/Gather", axis=0)
        f = node("Gather", [xf, "i1"], [f"{p}/f"], f"{p}/Gather_1", axis=0)
        a = node("MatMul", [x, w("Ws", (dh, G), 0.7)], [f"{p}/a"], f"{p}/in_project_slice/MatMul")
        b = node("Add", [a, w("bs", (G,), 0.3)], [f"{p}/b"], f"{p}/in_project_slice/Add")
        tau = init(f"{p}/tau", (0.3 + 0.2 * np.arange(H)).reshape(1, H, 1, 1).astype(dtype))
        c = node("Div", [b, tau], [f"{p}/c"], f"{p}/Div")
        sm = node("Softmax", [c], [f"{p}/w"], f"{p}/Softmax", axis=-1)
        w32 = node("Cast", [sm], [f"{p}/w32"], f"{p}/Cast", to=TensorProto.FLOAT)
        f32 = node("Cast", [f], [f"{p}/f32"], f"{p}/Cast_1", to=TensorProto.FLOAT)
        fa = node("Concat", [f32, "ones"], [f"{p}/fa"], f"{p}/Concat", axis=-1)
        wT = node("Transpose", [w32], [f"{p}/wT"], f"{p}/Transpose_1", perm=[0, 1, 3, 2])
        t1 = node("MatMul", [wT, fa], [f"{p}/t1"], f"{p}/MatMul")
        num = node("Slice", [t1, "s0", "sdh", "ax"], [f"{p}/num"], f"{p}/Slice")
        den = node("Slice", [t1, "sdh", "send", "ax"], [f"{p}/den"], f"{p}/Slice_1")
        den = node("Add", [den, "eps"], [f"{p}/den1"], f"{p}/Add")
        t32 = node("Div", [num, den], [f"{p}/tok32"], f"{p}/Div_1")
        tok = node("Cast", [t32], [f"{p}/tok"], f"{p}/Cast_2", to=DT)
        qkv = node(
            "MatMul", [tok, w("Wqkv", (dh, 3 * dh), 0.5)], [f"{p}/qkv"], f"{p}/to_qkv/MatMul"
        )
        nodes.append(
            helper.make_node(
                "Split", [qkv, "split3"], [f"{p}/q", f"{p}/k", f"{p}/v"], name=f"{p}/Split", axis=-1
            )
        )
        q, kk, v = (
            node("Cast", [f"{p}/{t}"], [f"{p}/{t}32"], f"{p}/Cast_{t}", to=TensorProto.FLOAT)
            for t in "qkv"
        )
        kT = node("Transpose", [kk], [f"{p}/kT"], f"{p}/Transpose_2", perm=[0, 1, 3, 2])
        s = node("MatMul", [q, kT], [f"{p}/s"], f"{p}/MatMul_1")
        s = node("Mul", [s, "scale"], [f"{p}/s1"], f"{p}/Mul")
        s = node("Softmax", [s], [f"{p}/s2"], f"{p}/Softmax_1", axis=-1)
        o = node("MatMul", [s, v], [f"{p}/o32"], f"{p}/MatMul_2")
        tokp = node("Cast", [o], [f"{p}/tokp"], f"{p}/Cast_3", to=DT)
        yd = node("MatMul", [sm, tokp], [f"{p}/yd"], f"{p}/MatMul_3")
        yt = node("Transpose", [yd], [f"{p}/yt"], f"{p}/Transpose_3", perm=[0, 2, 1, 3])
        y = node("Reshape", [yt, "shape3"], [f"{p}/y"], f"{p}/Reshape_1")
        o = node("MatMul", [y, w("Wout", (C, C), 0.4)], [f"{p}/out"], f"{p}/to_out/MatMul")
        z = node("Add", [z, o], [f"/blocks.{k}/z"], f"/blocks.{k}/Add")
    g = helper.make_graph(
        nodes,
        "transolver_synthetic",
        [helper.make_tensor_value_info("z", DT, [1, N, C])],
        [helper.make_tensor_value_info(z, DT, [1, N, C])],
        initializer=inits,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], producer_name="tests")
    m.ir_version = 8
    return m
