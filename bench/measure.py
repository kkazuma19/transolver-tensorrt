# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""Build, verify and time TensorRT engines on the Jetson: energy, time and execution-context memory per prediction.

Reproduces (through ``report.py``): the README tables "Energy and time per prediction" and "Peak memory"; in the
note, the energy and engine-memory columns of the six-layer table and of the published-size table, the
dynamic / static column, the store-against-recompute paragraph and the 25 W energies. ``profile`` gives the
per-layer GPU times behind the note's slice-step shares (``report.py shares``).

Run ON the Jetson, from ``session.sh`` (Python >= 3.10 with NumPy; no PyTorch, no TensorRT bindings: everything
goes through ``trtexec``). The plugin library is loaded by putting a directory first on ``PATH`` whose
``trtexec`` is a shim that sets ``LD_PRELOAD`` (``session.sh`` part ``build``); the standard engines are built
and run through the same shim, so both kinds run in the same process environment.

    python -u bench/measure.py run --onnx <export dir> --out <new dir> [--only <regex>] [--builds 3]
        [--rounds 3] [--seconds 10]
    python -u bench/measure.py profile --onnx <export dir> --run <run dir> --only <regex> --out <new dir>
    python -u bench/measure.py v1-shapes <export dir>...

**run.** For every manifest row matching ``--only`` (an export dir of ``export.py``):

1. *Build* ``--builds`` engines (default 3), each from the same ONNX with
   ``trtexec --onnx=<onnx> --saveEngine=<config>_b<i>.engine --stronglyTyped [--minShapes --optShapes --maxShapes]
   --skipInference --builderOptimizationLevel=3 --profilingVerbosity=detailed --exportLayerInfo=<layers.json>``
   (the precision of every tensor comes from the FP16 ONNX itself; dynamic rows carry their optimization profile).
   The build log's activation, weight and scratch memory, the layer dump (plugin layers counted) and the engine's
   sha256 are recorded. A failed build (for example out of memory in the autotuner) is recorded and is a result.
2. *Verify* each engine once against the FP32 reference of the export, if the row has one: one inference with
   ``--exportOutput``; valid if every output is finite and the relative L2 error is at most 1e-2. Rows without a
   reference (10^6 points; see ``check_large.py``) have ``valid: None``.
3. *Time* every built engine: 15 s of idle power first; then ``--rounds`` rounds (default 3), each over every
   engine in an order shuffled by ``random.Random(round)``; per engine one window
   ``trtexec --loadEngine=<engine> [--shapes] --loadInputs=... --noDataTransfers --duration=10 --warmUp=2000
   --iterations=1 --useCudaGraph`` (predictions back to back from inputs in device memory, as a captured CUDA
   graph; without ``--useCudaGraph`` if trtexec refuses the capture, recorded per window), then 15 s of idle
   after the sweep.
   - Energy per prediction = mean VDD_IN over [launch + 4 s, exit - 1 s] (tegrastats, 100 ms) / predictions per
     second (trtexec's throughput). It includes the module's idle power; ``energy_mj_above_idle`` subtracts the
     idle power measured before the sweep.
   - Time = trtexec's median GPU compute time per prediction; memory = trtexec's execution-context device memory;
     also the GPU clock in the middle of the window and the drop of MemAvailable during the window (50 ms samples).
   - Over-current: a window during which an over-current counter rose is re-run once; if it rises again the row
     is recorded with ``throttled: true`` and is not counted by the report.
4. The nvpmodel mode must be applied at the start (else nothing runs) and still applied, and the same, at the end
   (``mode_held``; the report refuses a run that was not held).

Everything goes to ``<out>/measure.json`` after every step (a killed run leaves what finished), with the build logs,
layer dumps and engines beside it. The out dir must be new.

**profile.** Per-layer GPU time of build 0 of the matching engines of a finished run:
``trtexec --loadEngine --loadInputs --noDataTransfers --warmUp=2000 --duration=10 --dumpProfile
--separateProfileRun --exportProfile --exportLayerInfo`` (the profiled run is separate from the timed run, and no
energy is read). ``report.py shares`` splits the profiles into the slice steps and the rest.

**v1-shapes.** The (kind, N, slices, head size) of every plugin row of the given export dirs, one per line, for
the kernel tests that ``report.py`` requires before it reports a plugin engine (``session.sh`` part ``v1``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import orin  # noqa: E402

TOL = 1e-2  # relative L2 error of an engine's output against the FP32 reference
WARMUP_MS, IDLE_S = 2000, 15
WIN_START_S, WIN_END_S = 4.0, 1.0  # the energy window: [launch + 4 s, exit - 1 s]
BUILDER_OPT_LEVEL = 3


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shp(d: dict) -> str:
    """{"x": [1, 10, 7]} -> "x:1x10x7" (trtexec's shape syntax)."""
    return ",".join(f"{k}:{'x'.join(map(str, v))}" for k, v in d.items())


def build_args(row: dict) -> list[str]:
    """Precision and shape flags of a build: strongly typed; a dynamic row's optimization profile."""
    args = ["--stronglyTyped"]
    prof = row.get("profile")
    if prof:
        args += [
            f"--minShapes={shp(prof['min'])}",
            f"--optShapes={shp(prof['opt'])}",
            f"--maxShapes={shp(prof['max'])}",
        ]
    return args


def run_args(row: dict, onnx_dir: Path) -> list[str]:
    """A dynamic row's run-time shapes (its dynamic inputs only) and every input loaded from its file."""
    prof = row.get("profile")
    args = [f"--shapes={shp({k: row['inputs'][k] for k in prof['min']})}"] if prof else []
    return args + [
        "--loadInputs=" + ",".join(f"{k}:{onnx_dir / v}" for k, v in row["files"].items())
    ]


def layer_stats(path: Path) -> dict:
    """From trtexec's --exportLayerInfo: the layer count and the plugin layers (type and version)."""
    try:
        layers = json.loads(path.read_text())["Layers"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    layers = [
        x for x in layers if isinstance(x, dict) and x.get("LayerType") not in ("signal", "wait")
    ]
    return {
        "n_layers": len(layers),
        "plugins": [
            f"{x.get('PluginType')} v{x.get('PluginVersion')}"
            for x in layers
            if str(x.get("LayerType", "")).startswith("Plugin")
        ],
    }


def read_trtexec_output(path: Path):
    """trtexec --exportOutput JSON -> float64 array of the first output (trtexec writes bare nan / inf)."""
    import numpy as np

    text = re.sub(r"(?<![\w.])-?nan\b", "NaN", path.read_text())
    text = re.sub(r"(?<![\w.])(-?)inf\b", r"\1Infinity", text)
    return np.asarray(json.loads(text)[0]["values"], np.float64)


def compare(got, ref, tol: float = TOL) -> dict:
    """The verification rule: every output finite and relative L2 error <= tol."""
    import numpy as np

    if got.size != ref.size:
        return {"ok": False, "error": f"size {got.size} != {ref.size}"}
    n_bad = int((~np.isfinite(got)).sum())
    if n_bad:
        return {"ok": False, "valid": False, "tol": tol, "nonfinite": n_bad, "of": int(got.size),
                "error": "non-finite output"}  # fmt: skip
    err = np.abs(got - ref)
    rel_l2 = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
    return {
        "ok": True,
        "valid": rel_l2 <= tol,
        "tol": tol,
        "max_abs_err": float(err.max()),
        "rel_max": float(err.max() / np.abs(ref).max()),
        "rel_l2": rel_l2,
    }


def verify(eng: Path, row: dict, onnx_dir: Path, out: Path) -> dict:
    """Run the engine once on the exported inputs and compare its output with the FP32 reference."""
    import numpy as np

    js = out / f"{eng.stem}_out.json"
    cmd = ["trtexec", f"--loadEngine={eng}", *run_args(row, onnx_dir), "--iterations=1",
           "--duration=0", "--warmUp=0", f"--exportOutput={js}"]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode or not js.exists():
        return {"ok": False, "error": (r.stdout + r.stderr)[-800:]}
    got = read_trtexec_output(js)
    js.unlink()  # tens of MB of text
    ref = np.fromfile(onnx_dir / row["ref"], np.float32).astype(np.float64)
    return compare(got, ref)


def provenance() -> dict:
    v = subprocess.run(["trtexec", "--help"], capture_output=True, text=True).stdout
    m = re.search(r"TensorRT v(\d+)", v)
    model = None
    try:
        model = Path("/proc/device-tree/model").read_text().strip("\x00\n ")
    except OSError:
        pass
    try:
        jp = Path("/etc/nv_tegra_release").read_text().splitlines()[:1]
    except OSError:
        jp = None
    return {
        "code_sha256": {Path(f).name: sha256(Path(f)) for f in (__file__, orin.__file__)},
        "tensorrt": m.group(1) if m else None,
        "jetpack": jp,
        "device": model,
    }


# ---------------------------------------------------------------- run ------------------------------------------
def run(
    onnx_dir: Path, out: Path, rounds: int, seconds: int, only: str | None, builds: int
) -> None:
    ps = orin.power_state()
    print(f"power state: {ps}", flush=True)
    if not ps["applied"]:
        raise SystemExit(f"nvpmodel mode not in force: {ps['mismatch']}")
    res_path = out / "measure.json"
    if res_path.exists():
        raise SystemExit(f"{res_path} exists: every run writes a new dir")
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((onnx_dir / "manifest.json").read_text())
    rows = [r for r in meta["rows"] if not only or re.search(only, r["config"])]
    res = {
        "onnx_dir": str(onnx_dir),
        "only": only,
        "builds": {},
        "verify": {},
        "rows": [],
        "phases": [],
        "power_state": ps,
        "manifest_code_sha256": meta.get("code_sha256"),
        "protocol": {
            "build": [
                "trtexec",
                "--onnx=<onnx>",
                "--saveEngine=<engine>",
                "--stronglyTyped",
                "[--minShapes --optShapes --maxShapes]",
                "--skipInference",
                f"--builderOptimizationLevel={BUILDER_OPT_LEVEL}",
                "--profilingVerbosity=detailed",
                "--exportLayerInfo=<layers.json>",
            ],
            "run": [
                "trtexec",
                "--loadEngine=<engine>",
                "[--shapes]",
                "--loadInputs=<files>",
                "--noDataTransfers",
                f"--duration={seconds}",
                f"--warmUp={WARMUP_MS}",
                "--iterations=1",
                "--useCudaGraph",
            ],
            "builds": builds,
            "rounds": rounds,
            "order": "random.Random(round).shuffle per round",
            "energy_window": f"VDD_IN mean over [launch + {WIN_START_S} s, exit - {WIN_END_S} s] / qps",
            "idle": f"{IDLE_S} s before and {IDLE_S} s after the sweep, no CUDA context",
            "mem_drop": "MemAvailable just before launch minus its minimum during the window (50 ms samples)",
            "oc_rule": "a window whose over-current counters moved is re-run once, else flagged throttled",
            "validity": f"rel L2 against the FP32 reference <= {TOL}, every output finite; no reference: None",
        },  # fmt: skip
        **provenance(),
    }

    def save():
        res_path.write_text(json.dumps(res, indent=1))

    save()
    try:
        _run(onnx_dir, out, rows, res, save, ps, rounds, seconds, builds)
    except BaseException as e:  # recorded, so that the report can say why the run stopped
        res["stopped"] = repr(e)[-500:]
        save()
        raise


def _run(onnx_dir, out, rows, res, save, ps, rounds, seconds, builds) -> None:
    jobs = []
    for row in rows:  # build and verify first (not timed, not in a power window)
        for bi in range(builds):
            eng = out / f"{row['config']}_b{bi}.engine"
            lay = out / f"{eng.stem}_layers.json"
            onnx = onnx_dir / row["onnx"]
            cmd = ["trtexec", f"--onnx={onnx}", f"--saveEngine={eng}", *build_args(row), "--skipInference",
                   f"--builderOptimizationLevel={BUILDER_OPT_LEVEL}", "--profilingVerbosity=detailed",
                   f"--exportLayerInfo={lay}"]  # fmt: skip
            t0 = time.time()
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
                log, rc = r.stdout + r.stderr, r.returncode
            except subprocess.TimeoutExpired as e:
                log, rc = f"TIMEOUT after {e.timeout} s", -1
            (out / f"{eng.stem}_build.log").write_text(log)
            ok = rc == 0 and eng.exists()
            res["builds"][eng.name] = {
                "ok": ok, "config": row["config"], "build": bi, "onnx_sha256": sha256(onnx),
                "returncode": rc, "build_s": time.time() - t0, "cmd": cmd, **orin.build_stats(log),
                **layer_stats(lay), "engine_sha256": sha256(eng) if eng.exists() else None,
                "error": None if ok else log[-1500:],
            }  # fmt: skip
            print(
                f"build {eng.name}: {'ok' if ok else 'FAILED'} in {time.time() - t0:.0f} s",
                flush=True,
            )
            save()
            if not eng.exists():
                continue
            if row.get("ref"):
                v = res["verify"][eng.name] = verify(eng, row, onnx_dir, out)
                print(f"verify {eng.name}: {v}", flush=True)
                save()
            jobs.append((row, eng, run_args(row, onnx_dir)))
    ts = orin.Tegrastats()
    ts.start()
    try:
        time.sleep(3)
        p_idle = _idle(ts, res, "idle")
        for k in range(rounds):
            random.Random(k).shuffle(jobs)
            for row, eng, rargs in jobs:
                _window(k, row, eng, rargs, res, ts, p_idle, seconds, out)
                save()
        _idle(ts, res, "idle_after")
    finally:
        ts.stop()
    pe = res["power_state_end"] = orin.power_state()
    res["mode_held"] = bool(pe["applied"] and pe["mode"] == ps["mode"])
    if not res["mode_held"]:
        res["invalid"] = f"power mode not held to the end: {pe['mismatch']} mode {pe['mode']}"
        print(f"INVALID: {res['invalid']}", flush=True)
    save()


def _idle(ts, res: dict, label: str) -> float:
    orin.mark(res["phases"], f"{label}_start")
    oc0, t0 = orin.oc_counts(), time.time()
    time.sleep(IDLE_S)
    t1 = time.time()
    orin.mark(res["phases"], f"{label}_end")
    res[f"{label}_w"] = p = ts.mean_w("VDD_IN", t0, t1)
    res[f"{label}_oc_events"] = orin.oc_delta(oc0, orin.oc_counts())
    return p


def _window(k, row, eng, rargs, res, ts, p_idle, seconds, out) -> None:
    """One timed window of one engine in round k (module docstring, step 3)."""
    for _attempt in range(2):
        oc0 = orin.oc_counts()
        base = orin.mem_available_mib()
        ms = orin.MemSampler()
        ms.start()
        orin.mark(res["phases"], f"r{k}_{eng.stem}_start")
        t0 = time.time()
        cmd = ["trtexec", f"--loadEngine={eng}", *rargs, "--noDataTransfers", f"--duration={seconds}",
               f"--warmUp={WARMUP_MS}", "--iterations=1"]  # fmt: skip
        graph = "--useCudaGraph"
        proc = subprocess.Popen(
            [*cmd, graph], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        time.sleep(seconds / 2 + 2)
        f_mid = orin.gpu_freq_mhz()
        log, _ = proc.communicate(timeout=900)
        if proc.returncode or "GPU Compute Time" not in log:  # e.g. graph capture refused
            graph = None
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            log = proc.stdout + proc.stderr
        t1 = time.time()
        low = ms.stop()
        orin.mark(res["phases"], f"r{k}_{eng.stem}_end")
        n_ev = orin.oc_delta(oc0, orin.oc_counts())
        if proc.returncode or not n_ev:
            break
        print(f"WARNING over-current in {eng.stem} round {k}: {n_ev}; re-run", flush=True)
    if proc.returncode:
        (out / f"{eng.stem}_run_fail.log").write_text(log)
        res["rows"].append(
            {"round": k, "config": row["config"], "engine": eng.stem, "error": log[-1500:]}
        )
        print(f"r{k} {eng.stem}: RUN FAILED", flush=True)
        return
    p = ts.mean_w("VDD_IN", t0 + WIN_START_S, t1 - WIN_END_S)
    r = {
        "round": k, "config": row["config"], "engine": eng.stem, "N": row["N"],
        **ts.window(t0 + WIN_START_S, t1 - WIN_END_S), **orin.parse_trtexec(log), "window_s": t1 - t0,
        "valid": res["verify"].get(eng.name, {}).get("valid"), "cuda_graph": bool(graph),
        "gpu_mhz_mid": f_mid, "power_w": p, "mem_avail_drop_mib": base - low, "oc_events": n_ev,
        "throttled": n_ev > 0,
    }  # fmt: skip
    r["energy_mj_total"] = 1e3 * p / r["qps"]
    r["energy_mj_above_idle"] = 1e3 * (p - p_idle) / r["qps"]
    res["rows"].append(r)
    print(
        f"r{k} {eng.stem:32s} gpu {r['gpu_median_ms']:9.3f} ms  {f_mid:5.0f} MHz  P {p:5.2f} W"
        f"  E {r['energy_mj_total']:9.3f} mJ  ctx {r['context_mem_mib']} MiB"
        + ("" if graph else "  (no graph)")
        + ("  THROTTLED" if n_ev else ""),
        flush=True,
    )


# ---------------------------------------------------------------- profile, v1-shapes ----------------------------
def profile(onnx_dir: Path, run_dir: Path, only: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = {r["config"]: r for r in json.loads((onnx_dir / "manifest.json").read_text())["rows"]}
    for eng in sorted(run_dir.glob("*_b0.engine")):
        cfg = eng.name.removesuffix("_b0.engine")
        if cfg not in rows or not re.search(only, cfg):
            continue
        cmd = ["trtexec", f"--loadEngine={eng}", *run_args(rows[cfg], onnx_dir), "--noDataTransfers",
               f"--warmUp={WARMUP_MS}", "--duration=10", "--dumpProfile", "--separateProfileRun",
               f"--exportProfile={out / (cfg + '_profile.json')}",
               f"--exportLayerInfo={out / (cfg + '_layers.json')}"]  # fmt: skip
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        (out / f"{cfg}_profile.log").write_text(p.stdout + p.stderr)
        print(cfg, "profile EXIT", p.returncode, flush=True)


def v1_shapes(onnx_dirs: list[Path]) -> list[str]:
    """``kind:N:G:dh`` of every plugin row (kind ``recompute`` = test_kernels, ``store`` = test_kernels_store)."""
    out = []
    for d in onnx_dirs:
        for r in json.loads((d / "manifest.json").read_text())["rows"]:
            if r.get("v1"):
                s = ":".join(map(str, r["v1"]))
                if s not in out:
                    out.append(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("run", help="build, verify, then timed rounds in random order")
    m.add_argument("--onnx", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--rounds", type=int, default=3)
    m.add_argument("--seconds", type=int, default=10)
    m.add_argument("--only", default=None, help="regex on config names")
    m.add_argument("--builds", type=int, default=3, help="independent builds per engine")
    p = sub.add_parser("profile", help="per-layer GPU time of build 0 of a finished run's engines")
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--only", default=".")
    p.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("v1-shapes", help="kind:N:G:dh of every plugin row")
    v.add_argument("onnx", type=Path, nargs="+")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.onnx, a.out, a.rounds, a.seconds, a.only, a.builds)
    elif a.cmd == "profile":
        profile(a.onnx, a.run, a.only, a.out)
    else:
        print("\n".join(v1_shapes(a.onnx)))


if __name__ == "__main__":
    main()
