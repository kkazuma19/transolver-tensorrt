# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""Build a strongly typed TensorRT engine from an ONNX graph with the plugin library loaded, run it once on the
given inputs and save its output. No timing beyond the build time; no energy.

usage: python verify/engine_check.py <libtransolver_slice.so> <model.onnx> <inputs.npz> <out.npy> [<plan>]

Needs only TensorRT's Python bindings and NumPy (the JetPack system packages); device memory and copies go
through ``libcudart`` by ctypes, so no CUDA Python package is needed. The network is strongly typed, so the
precision of every tensor is the one of the ONNX graph (FP16 layers, the FP32 parts the export writes);
builder optimisation level 3, as in the measurements.
"""

import ctypes
import sys
import time

import numpy as np
import tensorrt as trt

CUDART = "/usr/local/cuda/lib64/libcudart.so"


def main(argv) -> int:
    if len(argv) not in (4, 5):
        print(__doc__, file=sys.stderr)
        return 2
    lib, onnx_path, inputs, out = argv[:4]
    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
    cr = ctypes.CDLL(CUDART)
    log = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(log, "")
    b = trt.Builder(log)
    net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    p = trt.OnnxParser(net, log)
    if not p.parse_from_file(onnx_path):
        for i in range(p.num_errors):
            print(p.get_error(i), file=sys.stderr)
        return 1
    cfg = b.create_builder_config()
    cfg.builder_optimization_level = 3
    t0 = time.time()
    plan = b.build_serialized_network(net, cfg)
    if plan is None:
        print("engine build failed", file=sys.stderr)
        return 1
    print(f"built in {time.time() - t0:.1f} s, plan {plan.nbytes} bytes", flush=True)
    if len(argv) == 5:
        with open(argv[4], "wb") as f:
            f.write(plan)
    eng = trt.Runtime(log).deserialize_cuda_engine(plan)
    ctx = eng.create_execution_context()
    feed = dict(np.load(inputs))
    names = [eng.get_tensor_name(i) for i in range(eng.num_io_tensors)]
    host, dev = {}, {}
    for n in names:
        shp = tuple(eng.get_tensor_shape(n))
        dt = np.dtype(trt.nptype(eng.get_tensor_dtype(n)))
        if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
            a = feed.pop(n)
            if a.shape != shp or a.dtype != dt:
                print(f"input {n}: given {a.shape} {a.dtype}, engine {shp} {dt}", file=sys.stderr)
                return 1
            host[n] = np.ascontiguousarray(a)
        else:
            host[n] = np.empty(shp, dt)
        ptr = ctypes.c_void_p()
        assert cr.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(host[n].nbytes)) == 0
        dev[n] = ptr
        assert ctx.set_tensor_address(n, ptr.value)
    if feed:
        print(f"inputs not in the engine: {sorted(feed)}", file=sys.stderr)
        return 1
    inp = [n for n in names if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
    outs = [n for n in names if n not in inp]
    if len(outs) != 1:
        # one output is saved and compared; a second one would go unjudged, so it is an error
        print(f"expected one output, the engine has {outs}", file=sys.stderr)
        return 1
    for n in inp:
        a = host[n]
        src = a.ctypes.data_as(ctypes.c_void_p)
        assert cr.cudaMemcpy(dev[n], src, ctypes.c_size_t(a.nbytes), 1) == 0
    st = ctypes.c_void_p()
    assert cr.cudaStreamCreate(ctypes.byref(st)) == 0
    assert ctx.execute_async_v3(st.value)
    assert cr.cudaStreamSynchronize(st) == 0
    for n in outs:
        a = host[n]
        dst = a.ctypes.data_as(ctypes.c_void_p)
        assert cr.cudaMemcpy(dst, dev[n], ctypes.c_size_t(a.nbytes), 2) == 0
        rms = float(np.sqrt((a.astype(np.float64) ** 2).mean()))
        print(n, a.shape, a.dtype, "finite", bool(np.isfinite(a).all()), "rms", rms, flush=True)
    for ptr in dev.values():
        cr.cudaFree(ptr)
    np.save(out, host[outs[0]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
