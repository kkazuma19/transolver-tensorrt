# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""Readings of the Jetson module that the timing scripts here use (standard library only).

Used by ``measure.py`` and ``fs_compare.py``; reproduces nothing by itself.

- ``power_state``: whether the selected ``nvpmodel`` mode is really in force (not only named);
- ``oc_counts`` / ``oc_delta``: the over-current event counters (``soctherm_oc`` hwmon);
- ``Tegrastats``: the board's rails (``VDD_IN`` and the others) and temperatures, sampled by ``tegrastats``;
- ``gpu_freq_mhz``, ``mem_available_mib``, ``MemSampler``: the GPU clock and ``MemAvailable``;
- ``parse_trtexec``: throughput, GPU time and execution-context memory from a ``trtexec`` log;
- ``mark``: wall-clock phase marks, printed and kept, so that an observer's log can be aligned afterwards.

Power mode. On JetPack 7.2.1 the ``nvpmodel`` service can fail at boot when another service initialises the GPU
first; ``nvpmodel -q`` then still names the mode, but none of its settings apply (we saw the GPU at 1,020 MHz in
both the 15 W and the 25 W mode). ``power_state()["applied"]`` is False when the service failed, when the GPU's
clock cap is above the mode's ``MAX_FREQ``, or when a power-gating mask differs from the mode's. A mode whose
``MAX_FREQ`` is -1 in ``/etc/nvpmodel.conf`` (MAXN_SUPER) can never read as applied: measure in a mode with a
finite cap.

Over-current. The module lowers its clocks when an input rail reaches its current limit, which slows inference and
lowers its power, so a number measured across such an event is not the device's cost. The counters are read around
every timing window; a window during which they rose is re-run once and otherwise flagged ``throttled`` and not
counted.
"""

from __future__ import annotations

import re
import statistics
import subprocess
import threading
import time
from pathlib import Path

GPU_DEVFREQ = "/sys/devices/platform/bus@0/17000000.gpu/devfreq/17000000.gpu"
GPU_SYSFS = "/sys/devices/platform/gpu.0"


# ---------------------------------------------------------------- memory, over-current, clocks ------------------
def mem_available_mib(meminfo: str = "/proc/meminfo") -> float:
    for line in open(meminfo):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024
    return float("nan")


def oc_counts(hwmon_root: str = "/sys/class/hwmon") -> dict[str, int]:
    """The over-current event counters, e.g. {"oc1": 0, "oc2": 0, "oc3": 7628}; empty off a Jetson."""
    for d in sorted(Path(hwmon_root).glob("hwmon*")):
        try:
            if (d / "name").read_text().strip() != "soctherm_oc":
                continue
        except OSError:
            continue
        return {f.name.split("_")[0]: int(f.read_text()) for f in sorted(d.glob("oc*_event_cnt"))}
    return {}


def oc_delta(before: dict[str, int], after: dict[str, int]) -> int:
    """Over-current events between two ``oc_counts`` snapshots (summed over the counters)."""
    return sum(after.get(k, 0) - v for k, v in before.items())


def gpu_freq_mhz(path: str = GPU_DEVFREQ + "/cur_freq") -> float:
    try:
        return int(Path(path).read_text()) / 1e6
    except OSError:
        return float("nan")


class MemSampler(threading.Thread):
    """The minimum of ``mem_fn()`` (MemAvailable, MiB) at ``dt`` while running; memory is unified on the Orin."""

    def __init__(self, mem_fn=mem_available_mib, dt: float = 0.05):
        super().__init__(daemon=True)
        self.fn, self.dt, self.min, self._halt = mem_fn, dt, float("inf"), threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            self.min = min(self.min, self.fn())
            time.sleep(self.dt)

    def stop(self) -> float:
        self._halt.set()
        self.join()
        return self.min


# ---------------------------------------------------------------- power mode ------------------------------------
def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def mode_params(conf_text: str, mode: int) -> dict[str, int]:
    """GPU MAX_FREQ and the TPC / FBP power-gating masks of POWER_MODEL ``mode`` in nvpmodel.conf."""
    keys = {
        ("GPU", "MAX_FREQ"): "gpu_max_freq",
        ("TPC_POWER_GATING", "TPC_PG_MASK"): "tpc_pg_mask",
        ("FBP_POWER_GATING", "FBP_PG_MASK"): "fbp_pg_mask",
    }
    out, inside = {}, False
    for line in conf_text.splitlines():
        m = re.match(r"<\s*POWER_MODEL\s+ID=(\d+)", line.strip())
        if m:
            inside = int(m.group(1)) == mode
            continue
        f = line.split()
        if inside and len(f) == 3 and (f[0], f[1]) in keys:
            out[keys[(f[0], f[1])]] = int(f[2])
    return out


def power_state(
    conf: str = "/etc/nvpmodel.conf",
    status: str = "/var/lib/nvpmodel/status",
    devfreq: str = GPU_DEVFREQ,
    gpu: str = GPU_SYSFS,
    service_failed: bool | None = None,
) -> dict:
    """The nvpmodel mode, its settings and the real ones, and ``applied`` (module docstring)."""
    st = _read(Path(status)) or ""
    m = re.search(r"pmode:(\d+)", st)
    mode = int(m.group(1)) if m else None
    want = mode_params(_read(Path(conf)) or "", mode) if mode is not None else {}
    real = {
        "gpu_max_freq": _read(Path(devfreq) / "max_freq"),
        "tpc_pg_mask": _read(Path(gpu) / "tpc_pg_mask"),
        "fbp_pg_mask": _read(Path(gpu) / "fbp_pg_mask"),
    }
    real = {k: int(v, 0) for k, v in real.items() if v is not None}
    if service_failed is None:
        r = subprocess.run(
            ["systemctl", "is-failed", "nvpmodel.service"], capture_output=True, text=True
        )
        service_failed = r.stdout.strip() == "failed"
    bad = []
    if service_failed:
        bad.append("nvpmodel.service failed")
    if mode is None:
        bad.append("no nvpmodel status")
    for k, v in want.items():
        r = real.get(k)
        if r is None or (r > v if k == "gpu_max_freq" else r != v):
            bad.append(f"{k}: real {r} != mode {v}")
    return {
        "mode": mode,
        "want": want,
        "real": real,
        "governor": _read(Path(devfreq) / "governor"),
        "applied": not bad,
        "mismatch": bad,
    }


# ---------------------------------------------------------------- phase marks and rails -------------------------
def mark(log: list, phase: str) -> None:
    t = time.time()
    log.append({"t": t, "phase": phase})
    print(
        f"[{time.strftime('%H:%M:%S', time.localtime(t))}.{int(t % 1 * 1000):03d}] {phase}",
        flush=True,
    )


def parse_tegrastats_line(line: str) -> tuple[dict, dict]:
    """(rails in mW, temperatures in degrees C) of one tegrastats line."""
    rails = {k: int(v) for k, v in re.findall(r"(\w+) (\d+)mW/\d+mW", line)}
    temps = {k: float(v) for k, v in re.findall(r"(\w+)@(-?[\d.]+)C", line)}
    return rails, temps


class Tegrastats(threading.Thread):
    """Samples every rail tegrastats prints ("NAME 1234mW/1200mW") and every temperature ("name@45.2C") at
    ``interval_ms`` (100 ms), each with the wall-clock time at which its line was read."""

    def __init__(self, interval_ms: int = 100, cmd: list | None = None):
        super().__init__(daemon=True)
        self.p = subprocess.Popen(
            cmd or ["tegrastats", "--interval", str(interval_ms)], stdout=subprocess.PIPE, text=True
        )
        self.samples: list[tuple[float, dict]] = []
        self.temps: list[tuple[float, dict]] = []

    def run(self) -> None:
        for line in self.p.stdout:
            rails, temps = parse_tegrastats_line(line)
            now = time.time()
            if rails:
                self.samples.append((now, rails))
            if temps:
                self.temps.append((now, temps))

    def mean_w(self, rail: str, t0: float, t1: float) -> float:
        """Mean power (W) of ``rail`` over the samples read in [t0, t1]; NaN if none."""
        v = [r[rail] for t, r in self.samples if t0 <= t <= t1 and rail in r]
        return statistics.fmean(v) / 1e3 if v else float("nan")

    def window(self, t0: float, t1: float) -> dict:
        vdd = [r["VDD_IN"] for t, r in self.samples if t0 <= t <= t1 and "VDD_IN" in r]
        tw = [x for t, x in self.temps if t0 <= t <= t1]
        keys = sorted({k for x in tw for k in x})
        return {
            "vdd_in_mw_samples": vdd,
            "temps_c_mean": {k: statistics.fmean(x[k] for x in tw if k in x) for k in keys},
            "temps_c_max": {k: max(x[k] for x in tw if k in x) for k in keys},
        }

    def stop(self) -> None:
        self.p.terminate()


# ---------------------------------------------------------------- trtexec ---------------------------------------
def parse_trtexec(log: str) -> dict:
    """Throughput (predictions per second), GPU time per prediction (median, P95), host latency (median) and the
    execution context's device memory (MiB) from a ``trtexec`` log; NaN where a line is missing."""

    def num(pat):
        m = re.search(pat, log)
        return float(m.group(1)) if m else float("nan")

    gpu = re.search(
        r"GPU Compute Time: min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms, "
        r"median = ([\d.]+) ms, percentile\(90%\) = ([\d.]+) ms, percentile\(95%\) = "
        r"([\d.]+) ms",
        log,
    )
    return {
        "qps": num(r"Throughput: ([\d.]+) qps"),
        "gpu_median_ms": float(gpu.group(4)) if gpu else float("nan"),
        "gpu_p95_ms": float(gpu.group(6)) if gpu else float("nan"),
        "latency_median_ms": num(
            r"Latency: min = [\d.]+ ms, max = [\d.]+ ms, mean = [\d.]+ ms, median = ([\d.]+) ms"
        ),
        "context_mem_mib": num(r"device memory size:? ([\d.]+) MiB"),
    }


def build_stats(log: str) -> dict:
    """Activation, weight and scratch memory (bytes) from a ``trtexec`` build log; None where missing."""

    def b(pat):
        m = re.search(pat, log)
        return int(m.group(1)) if m else None

    return {
        "activation_bytes": b(r"Total Activation Memory: (\d+) bytes"),
        "weights_bytes": b(r"Total Weights Memory: (\d+) bytes"),
        "scratch_bytes": b(r"Max Scratch Memory: (\d+) bytes"),
    }
