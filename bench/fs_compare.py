# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""Transolver's slice steps alone in a PyTorch process on the Jetson: FlashSlice's Triton kernels against ours.

Reproduces: the note's FlashSlice table (energy and time per call, GPU memory, the errors in its caption) and the
FlashSlice paragraph (the per-call launch overhead, "lower in every round", "the round ranges do not overlap").
The table's rows marked (c) are ``--modes graph`` cells, the other rows ``eager`` cells; GPU memory comes from the
eager cells.

Run ON the Jetson, in a Python with CUDA PyTorch, Triton and FlashSlice v0.3.0 (github.com/Shizheng-Wen/flashslice,
commit bcb26a73, an unmodified checkout installed with ``pip install -e``; the note used PyTorch 2.14.1+cu132 and
Triton 3.8.0), and our kernels built as a plain shared library (``session.sh`` part ``build``:
``libtslice_kernels.so``, the plugin source compiled with ``-DTSLICE_NO_PLUGIN``):

    python -u bench/fs_compare.py verify --out <new dir> --lib <libtslice_kernels.so> [--sets six published]
    python -u bench/fs_compare.py run --out <new dir> --lib <libtslice_kernels.so> [--sets ...] [--modes eager graph]
    python -u bench/fs_compare.py report --run <run dir> [...] --verify <verify dir> --mode-id <id> --out <json>

**Workload (one call).** For each of L layers, the two slice steps of Physics-Attention on one input P (1, N, 2C)
FP16 random normal, C = H dh, x = P[..., :C], f = P[..., C:], with the layer's own slice projection (Ws (dh, G),
bs (G,), temperatures tau_h; the scales of ``plugin/test_kernels.cu``):
    w = softmax_g((x Ws + bs) / tau_h),  tok = (w^T f) / (sum_n w + 1e-5),  y = w tok
The attention among the G slice tokens is not part of the workload. All L layers read the same P buffer.

| side | kernels | storage | dot products | softmax, sums over N |
|---|---|---|---|---|
| ``fs_ieee`` | FlashSlice ``fused_slice`` + ``fused_deslice`` (``stats=`` reused, as its own layer calls them) | FP16 | ``ieee``: FP16 operands promoted, FP32 | FP32 |
| ``fs_bf16`` | the same | bfloat16 | ``bf16``: bfloat16 tensor-core dots | FP32 |
| ``ours`` | ``tslice_launch_dh`` of ``libtslice_kernels.so`` (the code the plugins run) through ctypes | FP16 | FP16 tensor-core operands, FP32 accumulation | FP32 |

FlashSlice has no FP16 dot mode: ``fs_ieee`` is its nearest mode to our numerics, ``fs_bf16`` its fast 16-bit
mode. At head size 8 FlashSlice uses its G-blocked kernels, not its tuned single-tile kernels; the result records
the route (``single_tile``). FlashSlice selects its tile table for Ada GPUs on this GPU (sm_87); it was not tuned
for the module. Any ``FLASHSLICE_*`` environment variable (routing, dot mode, tile table) makes the script refuse.

**Modes.** ``eager``: every kernel called from Python (2 L calls per prediction, each paying the launcher's host
time). ``graph``: the L layers captured once in a CUDA graph (after the first call compiled every Triton kernel
and a warm-up on a side stream), then replayed once per prediction; as the TensorRT engines run (``trtexec
--useCudaGraph``). Both end each prediction with ``torch.cuda.synchronize()``. In graph mode the replayed outputs
(poisoned with NaN before the first replay, so that a replay that ran nothing cannot pass) must match the eager
outputs within 1e-3 and be finite, and the replay must launch as many kernels as the eager path (torch.profiler);
a capture that raises is recorded and gives no energy (the profiler's kernel time is kept).

**Windows** (as ``measure.py``): one child process per window, the parent holds no CUDA context and samples
tegrastats at 100 ms; 15 s idle before and after the sweep; 3 rounds over every (side, mode, shape) in an order
shuffled per round (``random.Random(round)``); an over-current window is re-run once and flagged throttled
otherwise; the MemAvailable drop, the GPU and memory clocks every 0.5 s, the nvpmodel state at both ends. The
child sets up, compiles, then runs predictions back to back: a 2 s warm-up and ``--seconds`` (10) timed. Energy
per prediction = mean VDD_IN over [timed start, timed end - 1 s] (the child's own timestamps: a PyTorch child
needs longer to start than trtexec, so the window cannot be the fixed [launch + 4 s, exit - 1 s]) x timed
seconds / predictions. After the energy window, graph-mode children also record the GPU time per prediction by
CUDA events and the kernel time by the profiler.

**Verification** (``verify``, every shape, 10^6 included): layer 0's tok and y against an FP64 computation on the
same dtype-rounded inputs (y from the side's own tok), relative L2, chunked over N. A side has a number at a shape
only if its outputs are finite and the larger error is within its gate: ``ours`` and ``fs_ieee`` 1e-3, ``fs_bf16``
1e-2 (bfloat16 storage and dots, about 2e-3 by design).

**report**: per (side, mode, shape), over the counted rounds (no error, not throttled, finite first output, at
least 50 power samples, graph checks passed): the median and range over rounds of J and ms, the GPU memory
(``torch.cuda.max_memory_allocated``), the clocks. Against ``ours`` in the same mode: the ratios, and "ours below"
/ "FlashSlice below" only where both cells counted every round and the two round ranges do not overlap; no time
statement where a window held fewer than 10 predictions. Per side, the share of eager energy the graph mode
removes, 1 - J_graph / J_eager. The table puts, per shape, the graph cells where ``ours`` and every FlashSlice mode
that passed its gate have a graph-mode energy, else the eager cells (``table``). Every run must be in the nvpmodel
mode ``--mode-id`` names, applied and held.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import random
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import orin  # noqa: E402

SIDES = ("fs_ieee", "fs_bf16", "ours")
MODES = ("eager", "graph")
# name -> (N, H, dh, G, L): the six-layer model (8 heads of 8, 64 slices; one shape with 128) and the published sizes
SHAPES = {
    "six": {
        **{f"six_n{n}": (n, 8, 8, 64, 6) for n in (10_000, 30_000, 32_186, 100_000, 180_414, 300_000, 1_000_000)},
        "six_g128_n53032": (53_032, 8, 8, 128, 6),
    },
    "published": {
        "car_af_n32186": (32_186, 8, 32, 32, 8),
        "car_af_n180414": (180_414, 8, 32, 32, 8),
        "el_n972": (972, 8, 16, 64, 8),
        "el_n100000": (100_000, 8, 16, 64, 8),
    },
}  # fmt: skip
ALL_SHAPES = {k: v for s in SHAPES.values() for k, v in s.items()}
WARMUP_S, IDLE_S = 2.0, 15
GATE = {"ours": 1e-3, "fs_ieee": 1e-3, "fs_bf16": 1e-2}
GRAPH_TOL = 1e-3
EVENT_REPS, PROF_REPS = 20, 5
MIN_SAMPLES = 50  # VDD_IN samples (100 ms) per energy window, at least
SIDE_INFO = {
    "fs_ieee": "FlashSlice v0.3.0, PyTorch + Triton; FP16 storage, ieee (FP32) dots, FP32 softmax and sums",
    "fs_bf16": "FlashSlice v0.3.0, PyTorch + Triton; bfloat16 storage and tensor-core dots, FP32 softmax and sums",
    "ours": "transolver-tensorrt kernels via ctypes in PyTorch (no TensorRT, no Triton); FP16 storage, FP16 "
    "tensor-core operands with FP32 accumulation, FP32 softmax and sums",
}
FS_COMMIT = "bcb26a73b4d62fc71a55212340ca16b59581cdad"  # FlashSlice v0.3.0
GPU_FREQ = "/sys/class/devfreq/17000000.gpu/cur_freq"
EMC_FREQ = "/sys/class/devfreq/bwmgr/cur_freq"  # the live memory (EMC) clock


def refuse_fs_env() -> None:
    import os

    bad = {k: v for k, v in os.environ.items() if k.startswith("FLASHSLICE_")}
    if bad:
        raise SystemExit(
            f"FLASHSLICE_* set: {bad}; unset them (the comparison is FlashSlice's default routing)"
        )


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- the workload (child) ---------------------------
def make_inputs(shape, torch):
    """P (1, N, 2C) FP16 and, per layer, Ws (dh, G), bs (G,), tau (H,) FP16-rounded; CPU generator, seed 0."""
    N, H, dh, G, L = shape
    g = torch.Generator().manual_seed(0)
    P = torch.randn(1, N, 2 * H * dh, generator=g).half()
    layers = []
    for _ in range(L):
        Ws = (0.7 * torch.randn(dh, G, generator=g)).half()
        bs = (0.3 * torch.randn(G, generator=g)).half()
        tau = (0.3 + 0.1 * torch.arange(H)).half()
        layers.append((Ws, bs, tau))
    return P, layers


class Ours:
    """Our kernels through ctypes, launched on PyTorch's current stream (the default stream, or the capture stream
    while a graph is captured), in PyTorch's CUDA context. Buffers are torch tensors; nothing is copied."""

    def __init__(self, lib_path, shape, P, layers, torch):
        N, H, dh, G, L = shape
        self.t, self.shape = torch, shape
        lib = ctypes.CDLL(str(lib_path))
        vp, ci = ctypes.c_void_p, ctypes.c_int
        lib.tslice_launch_dh.argtypes = [ci, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp]
        lib.tslice_launch_dh.restype = ci
        lib.tslice_workspace_dh.argtypes = [ci, ci, ci, ci, ci]
        lib.tslice_workspace_dh.restype = ctypes.c_size_t
        lib.tslice_supported.argtypes = [ci, ci]
        lib.tslice_supported.restype = ci
        if not lib.tslice_supported(dh, G):
            raise RuntimeError(f"ours: dh {dh} G {G} is not a supported size")
        self.lib = lib
        self.P = P.cuda()
        self.layers = [(w.cuda().contiguous(), b.cuda(), t.reshape(1, H, 1, 1).cuda().contiguous())
                       for w, b, t in layers]  # fmt: skip
        self.part = torch.empty(
            lib.tslice_workspace_dh(1, N, H, G, dh) // 4 + 1, dtype=torch.float32, device="cuda"
        )
        self.tok = torch.empty(1, H, G, dh, dtype=torch.float16, device="cuda")
        self.y = torch.empty(1, N, H * dh, dtype=torch.float16, device="cuda")

    def layer(self, k):
        N, H, dh, G, _ = self.shape
        Ws, bs, tau = self.layers[k]
        st = ctypes.c_void_p(self.t.cuda.current_stream().cuda_stream)
        a = (self.P.data_ptr(), None, Ws.data_ptr(), bs.data_ptr(), tau.data_ptr())
        rc = self.lib.tslice_launch_dh(
            1, *a, self.tok.data_ptr(), self.part.data_ptr(), 1, N, H, G, dh, st
        )
        rc |= self.lib.tslice_launch_dh(0, a[0], self.tok.data_ptr(), *a[2:], self.y.data_ptr(), None,
                                        1, N, H, G, dh, st)  # fmt: skip
        if rc:
            raise RuntimeError(f"ours: tslice_launch_dh returned {rc}")
        return self.tok, self.y


class Flash:
    """FlashSlice's kernels as its own Physics-Attention layer calls them: ``fused_slice(..., return_stats=True)``,
    the normalisation outside, the tied ``fused_deslice(..., stats=stats)``."""

    def __init__(self, mode, shape, P, layers, torch):
        import flashslice
        import triton
        from flashslice.kernels import fused_deslice, fused_slice, set_dot_mode, single_tile_dims
        from flashslice.kernels import slice_ops as so

        N, H, dh, G, L = shape
        dt = torch.float16 if mode == "ieee" else torch.bfloat16
        set_dot_mode(mode)
        self.fs, self.fd, self.dt = fused_slice, fused_deslice, dt
        C = H * dh
        # the same values as P's two halves, as two contiguous (B, N, H, D) tensors (FlashSlice's layout)
        self.x = P[..., :C].reshape(1, N, H, dh).to(dt).contiguous().cuda()
        self.f = P[..., C:].reshape(1, N, H, dh).to(dt).contiguous().cuda()
        # weight (G, D) = Ws^T, bias (G,), tau (H,) FP32 (FlashSlice's model keeps the temperature in FP32)
        self.layers = [
            (w.t().to(dt).contiguous().cuda(), b.to(dt).cuda(), t.float().cuda())
            for w, b, t in layers
        ]
        # the route FlashSlice takes for this shape and dot mode
        self.single_tile = not so._use_blocked(dh, G, dh, so._dot_mode(self.x), self.x.device)
        self.single_tile_dims = bool(single_tile_dims(dh, G))
        src = Path(flashslice.__file__).resolve().parents[1]

        def git(*c):
            return subprocess.run(
                ["git", "-C", str(src), *c], capture_output=True, text=True
            ).stdout.strip()

        self.versions = {"flashslice": getattr(flashslice, "__version__", None), "triton": triton.__version__,
                         "flashslice_path": str(src), "flashslice_commit": git("rev-parse", "HEAD"),
                         "flashslice_dirty": bool(git("status", "--porcelain"))}  # fmt: skip

    def layer(self, k):
        W, b, tau = self.layers[k]
        z, s, st = self.fs(self.x, self.f, W, b, tau, return_stats=True)
        tok = (z / (s + 1e-5)[..., None]).to(self.dt)
        y = self.fd(self.x, W, b, tau, tok, stats=st)
        return tok, y


def make_side(side, shape, lib, torch):
    P, layers = make_inputs(shape, torch)
    if side == "ours":
        return Ours(lib, shape, P, layers, torch)
    return Flash(side[3:], shape, P, layers, torch)


def self_mem() -> dict:
    out = {}
    for line in open("/proc/self/status"):
        k = line.split(":")[0]
        if k in ("VmHWM", "VmRSS", "RssAnon"):
            out[k + "_mib"] = int(line.split()[1]) / 1024
    return out


def _rel(a, b) -> float:
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


def profile_ms(fn, torch) -> dict:
    """GPU activity per prediction from torch.profiler (CUDA activity), ``PROF_REPS`` predictions."""
    try:
        from torch.autograd import DeviceType
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(PROF_REPS):
                fn()
                torch.cuda.synchronize()
        ev = [e for e in prof.events() if e.device_type == DeviceType.CUDA]
        if not ev:
            return {"kernel_ms": None, "why": "no CUDA activity recorded (CUPTI unavailable?)"}
        dur = [(e.time_range.end - e.time_range.start) / 1e3 for e in ev]  # us -> ms
        kern = [d for e, d in zip(ev, dur) if not re.match(r"(?i)mem(set|cpy)", e.name)]
        return {"kernel_ms": sum(kern) / PROF_REPS, "kernels_per_prediction": len(kern) / PROF_REPS}
    except Exception as e:  # noqa: BLE001  (a reading, not a gate)
        return {"kernel_ms": None, "why": f"{type(e).__name__}: {str(e)[:200]}"}


def worker(a) -> None:
    """One window in ``a.mode``; prints one JSON line ``RESULT {...}``."""
    import torch

    shape = tuple(a.shape)
    L = shape[4]
    t_launch = time.time()
    rec = {"mode": a.mode}
    with torch.no_grad():
        side = make_side(a.side, shape, a.lib, torch)

        def eager():
            out = None
            for k in range(L):
                out = side.layer(k)
            return out

        t0 = time.time()
        tok, y = eager()  # the first call: Triton compiles here (cached on disk afterwards)
        torch.cuda.synchronize()
        first_s = time.time() - t0
        finite = bool(torch.isfinite(tok.float()).all() and torch.isfinite(y.float()).all())
        run = eager
        if a.mode == "graph":
            e_tok, e_y = tok.clone(), y.clone()
            try:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        eager()
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    g_tok, g_y = eager()
                # our kernels write into persistent buffers that the warm-up already filled with the eager result,
                # so a replay that ran nothing would equal eager bit for bit: poison the outputs first
                g_tok.fill_(float("nan"))
                g_y.fill_(float("nan"))
                torch.cuda.synchronize()
                g.replay()
                torch.cuda.synchronize()
                ok_f = bool(
                    torch.isfinite(g_tok.float()).all() and torch.isfinite(g_y.float()).all()
                )
                gt, gy = _rel(g_tok, e_tok), _rel(g_y, e_y)
                rec["graph_vs_eager"] = {"tok_rel_l2": gt, "y_rel_l2": gy, "finite": ok_f,
                                         "pass": ok_f and max(gt, gy) <= GRAPH_TOL}  # fmt: skip
                run = g.replay
            except Exception as e:  # noqa: BLE001  (a capture failure is a result: no graph-mode energy)
                rec["capture_error"] = f"{type(e).__name__}: {str(e).strip()[:300]}"
                rec["profile"] = profile_ms(eager, torch)
                print("RESULT " + json.dumps({"side": a.side, "shape": list(shape), "t_launch": t_launch, **rec,
                                              "finite_first_output": finite, "first_call_s": first_s}), flush=True)  # fmt: skip
                return
        del tok, y

        def predict():
            run()
            torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        t_warm = time.time()
        n_warm = 0
        while time.time() - t_warm < WARMUP_S or n_warm < 3:
            predict()
            n_warm += 1
        lat = []
        t_start = time.time()
        print(f"TIMED_START {t_start:.6f}", flush=True)
        while True:
            c0 = time.perf_counter()
            predict()
            lat.append(time.perf_counter() - c0)
            if time.time() - t_start >= a.seconds:
                break
        t_end = time.time()
        if (
            a.mode == "graph"
        ):  # after the energy window: GPU time by events, kernel counts by the profiler
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev = []
            for _ in range(EVENT_REPS):
                e0.record()
                run()
                e1.record()
                e1.synchronize()
                ev.append(e0.elapsed_time(e1))
            rec["event_ms"] = statistics.median(ev)
            rec["profile"] = profile_ms(eager, torch)
            rec["profile_graph"] = profile_ms(run, torch)
            kg = rec["profile_graph"].get("kernels_per_prediction")
            ke = rec["profile"].get("kernels_per_prediction")
            rec["graph_kernels_match"] = None if kg is None or ke is None else kg == ke
    lat_ms = sorted(1e3 * x for x in lat)
    res = {
        "side": a.side, "shape": list(shape), "t_launch": t_launch, "t_warm": t_warm, "t_start": t_start,
        "t_end": t_end, "first_call_s": first_s, "warm_predictions": n_warm, "predictions": len(lat),
        "timed_s": t_end - t_start, "qps": len(lat) / (t_end - t_start),
        "median_ms": statistics.median(lat_ms), "p95_ms": lat_ms[int(0.95 * (len(lat_ms) - 1))],
        "finite_first_output": finite, "single_tile": getattr(side, "single_tile", None),
        "versions": getattr(side, "versions", None), "device": torch.cuda.get_device_name(),
        "torch_max_allocated_mib": torch.cuda.max_memory_allocated() / 2**20, **self_mem(),
        "torch": torch.__version__, **rec,
    }  # fmt: skip
    print("RESULT " + json.dumps(res), flush=True)


# ---------------------------------------------------------------- the sweep (parent) ------------------------------
class Sampler(threading.Thread):
    """MemAvailable every 50 ms (its minimum) and the GPU / memory clocks every 0.5 s."""

    def __init__(self, mem_fn):
        super().__init__(daemon=True)
        self.mem_fn, self.low, self.gpu, self.emc = mem_fn, float("inf"), [], []
        self._stop_ev = threading.Event()

    @staticmethod
    def _mhz(path):
        try:
            return int(Path(path).read_text()) / 1e6
        except (OSError, ValueError):
            return None

    def run(self):
        k = 0
        while not self._stop_ev.is_set():
            self.low = min(self.low, self.mem_fn())
            if k % 10 == 0:
                self.gpu.append((time.time(), self._mhz(GPU_FREQ)))
                self.emc.append((time.time(), self._mhz(EMC_FREQ)))
            k += 1
            time.sleep(0.05)

    def stop(self):
        self._stop_ev.set()
        self.join()


def jobs_of(sets, sides, modes, only) -> list:
    return [(s, m, n, sh) for st in sets for n, sh in SHAPES[st].items() for s in sides for m in modes
            if not only or re.search(only, f"{s}/{m}/{n}")]  # fmt: skip


def run(a) -> None:
    refuse_fs_env()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists (use a new dir)")
    if a.host_smoke:
        ps = {"applied": None, "mode": None, "note": "host smoke: no power rail; NOT a measurement"}
    else:
        ps = orin.power_state()
        print(f"power state: {ps}", flush=True)
        if not ps["applied"]:
            raise SystemExit(f"nvpmodel mode not in force: {ps['mismatch']}")
    out.mkdir(parents=True)
    jobs = jobs_of(a.sets, a.sides, a.modes, a.only)
    mem_fn = (lambda: float("nan")) if a.host_smoke else orin.mem_available_mib
    res = {
        "harness_sha256": sha256(__file__), "lib": str(a.lib), "lib_sha256": sha256(a.lib), "argv": sys.argv,
        "host_smoke": a.host_smoke, "power_state": ps, "date": time.ctime(), "python": sys.executable,
        "protocol": {"rounds": a.rounds, "seconds": a.seconds, "warmup_s": WARMUP_S, "idle_s": IDLE_S,
                     "order": "random.Random(round).shuffle per round", "modes": a.modes, "graph_tol": GRAPH_TOL,
                     "energy_window": "VDD_IN mean over [timed start, timed end - 1 s] (child timestamps)",
                     "energy": "power x timed_s / predictions",
                     "oc_rule": "a window whose over-current counters moved is re-run once, else flagged throttled",
                     "min_vdd_samples": MIN_SAMPLES, "gates": GATE, "side_info": SIDE_INFO},
        "jobs": [[s, m, n, list(sh)] for s, m, n, sh in jobs], "rows": [],
    }  # fmt: skip
    save = lambda: (out / "fs.json").write_text(json.dumps(res, indent=1))  # noqa: E731
    save()
    ts = None
    if not a.host_smoke:
        ts = orin.Tegrastats(100)
        ts.start()
        time.sleep(3)

    def idle(label):
        if ts is None:
            return None
        oc0, t0 = orin.oc_counts(), time.time()
        time.sleep(IDLE_S)
        res[f"{label}_w"] = p = ts.mean_w("VDD_IN", t0, time.time())
        res[f"{label}_oc_events"] = orin.oc_delta(oc0, orin.oc_counts())
        return p

    try:
        p_idle = idle("idle")
        for k in range(a.rounds):
            random.Random(k).shuffle(jobs)
            for side, mode, name, shape in jobs:
                res["rows"].append(
                    _window(a, k, side, mode, name, shape, ts, mem_fn, p_idle, out, res)
                )
                save()
        idle("idle_after")
        if ts is not None:
            pe = res["power_state_end"] = orin.power_state()
            res["mode_held"] = bool(pe["applied"] and pe["mode"] == ps["mode"])
    finally:
        if ts:
            ts.stop()
        save()
    print(f"DONE {len(res['rows'])} rows, mode held: {res.get('mode_held')}", flush=True)


def _window(a, k, side, mode, name, shape, ts, mem_fn, p_idle, out, res) -> dict:
    for attempt in range(2):
        oc0 = orin.oc_counts() if ts else {}
        base = mem_fn()
        sm = Sampler(mem_fn)
        sm.start()
        t0 = time.time()
        cmd = [sys.executable, "-u", __file__, "worker", "--side", side, "--mode", mode, "--lib", str(a.lib),
               "--seconds", str(a.seconds), "--shape", *map(str, shape)]  # fmt: skip
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        except subprocess.TimeoutExpired as e:
            dec = lambda s: s.decode() if isinstance(s, bytes) else (s or "")  # noqa: E731
            proc = subprocess.CompletedProcess(cmd, "timeout", dec(e.stdout), dec(e.stderr))
        t1 = time.time()
        sm.stop()
        if proc.returncode == "timeout":
            break
        n_ev = orin.oc_delta(oc0, orin.oc_counts()) if ts else 0
        if proc.returncode or not n_ev:
            break
        print(f"WARNING over-current in {side}/{mode}/{name} round {k}: {n_ev}; re-run", flush=True)
    row = {"round": k, "side": side, "mode": mode, "config": name, "shape": list(shape), "attempt": attempt,
           "returncode": proc.returncode, "launch_to_exit_s": t1 - t0}  # fmt: skip
    m = re.search(r"^RESULT (.*)$", proc.stdout, re.M)
    w = json.loads(m.group(1)) if m else None
    if proc.returncode or not w or "capture_error" in w:
        rc = proc.returncode
        if w and "capture_error" in w:
            row["error"] = f"capture failed: {w['capture_error']}"
            row["profile"] = w.get("profile")
        else:
            why = (
                "timeout (1800 s)"
                if rc == "timeout"
                else "killed (OOM?)"
                if rc in (-9, 137)
                else f"exited {rc}"
            )
            row["error"] = (
                why + ": " + (proc.stderr.strip().splitlines() or ["no stderr"])[-1][-400:]
            )
        (out / f"fail_r{k}_{side}_{mode}_{name}.log").write_text(
            proc.stdout[-4000:] + "\n---\n" + proc.stderr[-8000:]
        )
        print(f"r{k} {side}/{mode}/{name}: {row['error']}", flush=True)
        return row
    row |= w
    win = (w["t_start"], w["t_end"] - 1.0)
    p = ts.mean_w("VDD_IN", *win) if ts else float("nan")
    n_vdd = sum(1 for t, r_ in ts.samples if win[0] <= t <= win[1] and "VDD_IN" in r_) if ts else 0
    res.setdefault("device", w.get("device"))
    if res["device"] != w.get("device"):
        raise SystemExit(f"child ran on {w.get('device')}, the run's device is {res['device']}")
    inwin = lambda xs: [v for t, v in xs if win[0] <= t <= win[1] and v is not None]  # noqa: E731
    gpu, emc = inwin(sm.gpu), inwin(sm.emc)
    row |= {"power_w": p, "energy_mj_total": 1e3 * p / w["qps"],
            "energy_mj_above_idle": 1e3 * (p - p_idle) / w["qps"] if p_idle is not None else None,
            "mem_avail_drop_mib": base - sm.low, "oc_events": n_ev, "throttled": n_ev > 0,
            "gpu_mhz": [min(gpu), max(gpu)] if gpu else None, "emc_mhz": [min(emc), max(emc)] if emc else None,
            "energy_window_s": win[1] - win[0], "vdd_samples": n_vdd}  # fmt: skip
    print(f"r{k} {side:8s} {mode:5s} {name:16s} {w['median_ms']:9.3f} ms  {row['energy_mj_total']:10.2f} mJ  "
          f"{p:6.2f} W  gpu mem {w['torch_max_allocated_mib']:8.1f} MiB  n {w['predictions']}", flush=True)  # fmt: skip
    return row


# ---------------------------------------------------------------- verification ------------------------------------
def reference(shape, P, layer, tok_side, torch, chunk=1 << 14):
    """FP64, layer 0: tok (1, H, G, dh), and a function y_side -> (squared error, squared reference) of y = w tok_side."""
    N, H, dh, G, _ = shape
    C = H * dh
    Ws, bs, tau = (t.double().cuda() for t in layer)
    tau = tau.reshape(1, H, 1, 1)
    num = torch.zeros(1, H, G, dh, dtype=torch.float64, device="cuda")
    den = torch.zeros(1, H, G, dtype=torch.float64, device="cuda")

    def w_of(n0, n1):
        x = P[:, n0:n1, :C].cuda().double().reshape(1, n1 - n0, H, dh).permute(0, 2, 1, 3)
        return torch.softmax((x @ Ws + bs) / tau, dim=-1)

    for n0 in range(0, N, chunk):
        n1 = min(N, n0 + chunk)
        w = w_of(n0, n1)
        f = P[:, n0:n1, C:].cuda().double().reshape(1, n1 - n0, H, dh).permute(0, 2, 1, 3)
        num += w.transpose(-1, -2) @ f
        den += w.sum(2)
    tok_ref = num / (den[..., None] + 1e-5)

    def y_err(y_side):
        e2 = r2 = 0.0
        t64 = tok_side.double().reshape(1, H, G, dh)
        for n0 in range(0, N, chunk):
            n1 = min(N, n0 + chunk)
            yr = (w_of(n0, n1) @ t64).permute(0, 2, 1, 3).reshape(1, n1 - n0, C)
            ys = y_side.reshape(1, N, C)[:, n0:n1].double()
            e2 += float(((ys - yr) ** 2).sum())
            r2 += float((yr**2).sum())
        return e2, r2

    return tok_ref, y_err


def verify(a) -> None:
    refuse_fs_env()
    import torch

    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists (use a new dir)")
    out.mkdir(parents=True)
    rows = []
    for side, _, name, shape in jobs_of(a.sets, a.sides, ("eager",), a.only):
        row = {"side": side, "config": name, "shape": list(shape)}
        try:
            with torch.no_grad():
                P, layers = make_inputs(shape, torch)
                s = make_side(side, shape, a.lib, torch)
                tok, y = s.layer(0)
                torch.cuda.synchronize()
                dt = getattr(s, "dt", torch.float16)
                Pd = P.to(dt)  # the reference reads the inputs as the side stores them
                lay = tuple(t.to(dt) if i < 2 else (t.float() if side.startswith("fs_") else t)
                            for i, t in enumerate(layers[0]))  # fmt: skip
                tok_ref, y_err = reference(shape, Pd, lay, tok, torch)
                e_tok = float((tok.double() - tok_ref).norm() / tok_ref.norm())
                e2, r2 = y_err(y)
                row |= {"tok_rel_l2": e_tok, "y_rel_l2": (e2 / r2) ** 0.5,
                        "finite": bool(torch.isfinite(tok.float()).all() and torch.isfinite(y.float()).all()),
                        "single_tile": getattr(s, "single_tile", None), "versions": getattr(s, "versions", None)}  # fmt: skip
                row["status"] = "ok"
                row["gate_tol"] = GATE[side]
                row["gate_pass"] = bool(
                    row["finite"] and max(row["tok_rel_l2"], row["y_rel_l2"]) <= GATE[side]
                )
                del s, tok, y, P, Pd
        except Exception as e:  # noqa: BLE001  (a side that cannot run a shape is a result)
            row["status"] = (
                f"error: {type(e).__name__}: {str(e).strip().splitlines()[0][:300] if str(e) else ''}"
            )
        torch.cuda.empty_cache()
        rows.append(row)
        print(row, flush=True)
        (out / "verify.json").write_text(json.dumps({"harness_sha256": sha256(__file__), "lib_sha256": sha256(a.lib),
                                                     "device": torch.cuda.get_device_name(), "gates": GATE,
                                                     "torch": torch.__version__, "rows": rows}, indent=1))  # fmt: skip


# ---------------------------------------------------------------- report ------------------------------------------
def counted(r: dict, smoke: bool = False) -> bool:
    """A window that counts (module docstring)."""
    if "error" in r or r.get("throttled") or not r.get("finite_first_output"):
        return False
    if r.get("mode") == "graph" and not (
        (r.get("graph_vs_eager") or {}).get("pass") and r.get("graph_kernels_match") is not False
    ):
        return False
    return smoke or (r["power_w"] == r["power_w"] and r.get("vdd_samples", 0) >= MIN_SAMPLES)


def cells(runs: list[dict], ver: dict) -> dict:
    """Per (side, mode, shape) over the counted rounds of all given runs (each run a ``fs.json``)."""
    by = {}
    for fs in runs:
        for r in fs["rows"]:
            by.setdefault((r["side"], r.get("mode", "eager"), r["config"]), []).append(
                (r, fs.get("host_smoke"))
            )
    res = {}
    for (side, mode, name), rr in sorted(by.items()):
        rows = [r for r, _ in rr]
        good = [r for r, sm in rr if counted(r, bool(sm))]
        v = ver.get((side, name))
        c = {"side": side, "mode": mode, "config": name, "shape": rows[0]["shape"], "side_info": SIDE_INFO[side],
             "rounds": len(rows), "rounds_counted": len(good), "errors": [r["error"] for r in rows if "error" in r][:3],
             "verify": v, "throttled_rounds": sum(bool(r.get("throttled")) for r in rows),
             "versions": next((r.get("versions") for r in rows if r.get("versions")), None)}  # fmt: skip
        ok = bool(good)
        if v is None or not v.get("gate_pass"):
            ok = False
            c["no_number"] = (
                f"correctness gate not passed or not run ({v.get('status') if v else 'no verify row'})"
            )
        vers = c["versions"] or {}
        if side.startswith("fs_") and (
            vers.get("flashslice_commit") != FS_COMMIT or vers.get("flashslice_dirty")
        ):
            ok = False
            c["no_number"] = f"FlashSlice not v0.3.0 {FS_COMMIT[:8]} clean: {vers}"
        if ok:
            J = [r["energy_mj_total"] / 1e3 for r in good]
            ms = [r["median_ms"] for r in good]
            gm = [r["gpu_mhz"] for r in good if r.get("gpu_mhz")]
            em = [r["emc_mhz"] for r in good if r.get("emc_mhz")]
            c |= {"J": statistics.median(J), "J_range": [min(J), max(J)], "ms": statistics.median(ms),
                  "ms_range": [min(ms), max(ms)], "W": statistics.median(r["power_w"] for r in good),
                  "all_rounds_counted": len(good) == len(rows),
                  "gpu_mem_mib": statistics.median(r["torch_max_allocated_mib"] for r in good),
                  "predictions_min": min(r["predictions"] for r in good),
                  "under_10_predictions": min(r["predictions"] for r in good) < 10,
                  "gpu_mhz": [min(x[0] for x in gm), max(x[1] for x in gm)] if gm else None,
                  "emc_mhz": [min(x[0] for x in em), max(x[1] for x in em)] if em else None,
                  "single_tile": good[0].get("single_tile")}  # fmt: skip
            if mode == "graph":
                c["event_ms"] = statistics.median(r["event_ms"] for r in good)
        km = [(r.get("profile") or {}).get("kernel_ms") for r in rows]
        km = [x for x in km if x is not None]
        c["kernel_ms"] = statistics.median(km) if km and v and v.get("gate_pass") else None
        res[f"{side}/{mode}/{name}"] = c
    return res


def compare(res: dict) -> dict:
    """Every FlashSlice cell against ``ours`` in the same mode and shape; the graph-mode saving per side."""
    out = {}
    for k, f in res.items():
        side, mode, name = k.split("/")
        o = res.get(f"ours/{mode}/{name}", {})
        if side != "ours" and "J" in f and "J" in o:
            p = {"J_ratio_fs_over_ours": f["J"] / o["J"], "ms_ratio_fs_over_ours": f["ms"] / o["ms"],
                 "gpu_mem_ratio_fs_over_ours": f["gpu_mem_mib"] / o["gpu_mem_mib"]}  # fmt: skip
            if f["all_rounds_counted"] and o["all_rounds_counted"]:
                jf, jo = f["J_range"], o["J_range"]
                p |= {"ours_below": jo[1] < jf[0], "fs_below": jf[1] < jo[0],
                      "J_ranges_overlap": not (jo[1] < jf[0] or jf[1] < jo[0])}  # fmt: skip
                if not (f["under_10_predictions"] or o["under_10_predictions"]):
                    mf, mo = f["ms_range"], o["ms_range"]
                    p |= {"ours_faster": mo[1] < mf[0], "fs_faster": mf[1] < mo[0]}
            else:
                p["below"] = "not stated: a round was not counted on one side"
            out[k] = p
        if mode == "graph":
            e = res.get(f"{side}/eager/{name}", {})
            if "J" in f and "J" in e:
                out.setdefault(k, {})["graph_saving_of_eager_J"] = 1 - f["J"] / e["J"]
    return out


def table(res: dict) -> str:
    """The note's FlashSlice table: per shape the graph cells where both modes ran, i.e. where ``ours`` and every
    FlashSlice mode that passed its correctness gate at that shape have a graph-mode energy; otherwise the eager
    cells (marked "eager, graph incomplete" when graph mode was run but a capture or check failed, so that no
    FlashSlice mode's eager number stands beside another mode's graph number). GPU memory from the eager cells."""
    lines = ["| shape | N | mode | J ours | J bf16 (ratio) | J IEEE (ratio) | ms ours | ms bf16 | "
             "GPU MiB ours | GPU MiB FlashSlice |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for name in ALL_SHAPES:
        gated = [s for s in ("fs_ieee", "fs_bf16")
                 if any((res.get(f"{s}/{m}/{name}", {}).get("verify") or {}).get("gate_pass") for m in MODES)]  # fmt: skip
        graph_run = any(f"{s}/graph/{name}" in res for s in SIDES)
        full = "J" in res.get(f"ours/graph/{name}", {}) and all(
            "J" in res.get(f"{s}/graph/{name}", {}) for s in gated
        )
        mode = "graph" if full else "eager"
        o = res.get(f"ours/{mode}/{name}")
        if o is None:
            continue
        label = mode if full or not graph_run else "eager, graph incomplete"

        def j(side):
            c = res.get(f"{side}/{mode}/{name}", {})
            return (
                f"{c['J']:.4g} ({c['J'] / o['J']:.3g})"
                if "J" in c and "J" in o
                else c.get("no_number", "")
            )

        b = res.get(f"fs_bf16/{mode}/{name}", {})
        oe, be = res.get(f"ours/eager/{name}", {}), res.get(f"fs_bf16/eager/{name}", {})
        n, H, dh, G, L = ALL_SHAPES[name]
        lines.append(f"| {L} layers, {H} x {dh}, {G} slices | {n:,} | {label} | {o.get('J', float('nan')):.4g} | "
                     f"{j('fs_bf16')} | {j('fs_ieee')} | {o.get('ms', float('nan')):.4g} | "
                     f"{b.get('ms', float('nan')):.4g} | {oe.get('gpu_mem_mib', float('nan')):.4g} | "
                     f"{be.get('gpu_mem_mib', float('nan')):.4g} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def report(a) -> dict:
    runs = [json.loads((Path(d) / "fs.json").read_text()) for d in a.run]
    vj = json.loads((Path(a.verify) / "verify.json").read_text())
    for fs in runs:  # the check must be of this library, harness and device
        for k in ("lib_sha256", "harness_sha256", "device"):
            if vj.get(k) is None or vj.get(k) != fs.get(k):
                raise SystemExit(f"verify and run differ in {k}: {vj.get(k)} != {fs.get(k)}")
        if not fs.get("host_smoke") and not fs.get("mode_held"):
            raise SystemExit(
                "a run's power mode was not held to the end of its sweep: no number may be used"
            )
        ps = fs.get("power_state") or {}
        if not fs.get("host_smoke") and (
            ps.get("mode") != a.mode_id or ps.get("applied") is not True
        ):
            raise SystemExit(
                f"a run was measured in mode {ps.get('mode')} (applied {ps.get('applied')}); "
                f"--mode-id is {a.mode_id}"
            )
    ver = {(r["side"], r["config"]): r for r in vj["rows"]}
    res = cells(runs, ver)
    doc = {"cells": res, "compare": compare(res), "power_state": [fs.get("power_state") for fs in runs],
           "idle_w": [fs.get("idle_w") for fs in runs], "table": table(res),
           "errors_vs_fp64": {f"{r['side']}/{r['config']}": max(r.get("tok_rel_l2", float("nan")),
                                                               r.get("y_rel_l2", float("nan")))
                              for r in vj["rows"]}}  # fmt: skip
    if any(fs.get("host_smoke") for fs in runs):
        doc["invalid"] = "host smoke: not a measurement"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, indent=1))
    print(doc["table"])
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--lib", required=True, help="libtslice_kernels.so (session.sh part build)")
        p.add_argument("--sets", nargs="+", default=list(SHAPES), choices=tuple(SHAPES))
        p.add_argument("--sides", nargs="+", default=list(SIDES), choices=SIDES)
        p.add_argument("--only", default=None, help="regex on <side>/<mode>/<shape>")
        if name == "run":
            p.add_argument("--modes", nargs="+", default=["eager"], choices=MODES)
            p.add_argument("--rounds", type=int, default=3)
            p.add_argument("--seconds", type=float, default=10.0)
            p.add_argument("--host-smoke", action="store_true",
                           help="no tegrastats, no power-mode check: a code check, never a result")  # fmt: skip
    p = sub.add_parser("worker")
    p.add_argument("--side", required=True, choices=SIDES)
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--lib", required=True)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--shape", type=int, nargs=5, required=True, metavar=("N", "H", "DH", "G", "L"))
    p = sub.add_parser("report")
    p.add_argument("--run", nargs="+", required=True)
    p.add_argument("--verify", required=True)
    p.add_argument(
        "--mode-id", type=int, required=True, help="nvpmodel mode ID every run must be in"
    )
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"run": run, "verify": verify, "worker": worker, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
