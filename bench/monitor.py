# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""The clocks and the process memory in every timing window of ``measure.py``: an observer process beside the
measurement, and a reader that joins the two by wall-clock time.

Reproduces: the README's "Peak memory" column "process MiB" (RssAnon, the largest value in each timed window,
median and range over the nine windows of a configuration), and the clock statement of the README and of the
note's Setup (GPU at 612 MHz and memory at 2,133 MHz in every timed window, 15 W; footnote (a) of the README,
where the GPU read 306 MHz in a few samples). Nothing in the measuring process, its windows or its engines is
changed by the observer.

On the Jetson, any Python >= 3.10 (standard library only, no CUDA; ``session.sh`` starts it with ``-S`` and at
``nice 10``):

    python -u -S bench/monitor.py monitor --out <new dir> [--dt 0.1] [--mem-dt 0.5] [--rollup-dt 2]

records until SIGTERM / SIGINT (or until ``<dir>/STOP`` exists), into files it creates and never truncates:

- ``clocks.csv`` every ``--dt`` s: GPU devfreq ``cur_freq``, the memory (EMC) clock as ``bwmgr`` devfreq
  ``cur_freq`` (the clock framework's live rate; devfreq's ``trans_stat`` and ``target_freq`` of ``bwmgr`` do not
  follow the EMC clock and are never read as its rate), the two CPU policies' ``scaling_cur_freq``, and
  ``/proc/meminfo`` MemAvailable / MemFree / CmaFree;
- ``procs.csv`` every ``--mem-dt`` s, one line per live process whose comm is ``trtexec`` (the ``PATH`` shim's
  bash has that comm before its ``exec``, too): ``/proc/<pid>/status`` VmRSS, VmHWM, RssAnon, RssFile, RssShmem,
  VmSize; every ``--rollup-dt`` s per process (and on its first sample) ``/proc/<pid>/smaps_rollup`` Rss and
  Anonymous. On JetPack 7.2.1 the status counters also carry the process's GPU (nvmap) pages, which have no CPU
  mapping: RssAnon is the process's anonymous memory, CPU and GPU alike;
- ``procs_meta.jsonl`` on a process's first and second sample (the second catches the shim's ``exec``): pid,
  start time, command line, ``CUDA_MODULE_LOADING``, ``LD_PRELOAD``;
- ``static_start.json`` / ``static_stop.json``: devfreq ranges, governors, the nvmap page-pool parameters,
  meminfo; at stop also the observer's own CPU time (about 5 % of one core in our sessions).

Anywhere (host or Jetson):

    python -u bench/monitor.py join --mon <dir> [<dir> ...] --runs <run dir> [...] --out <new dir>

pairs every timed row of each run's ``measure.json`` with its window, from the run's own phase marks and
``window_s`` (energy window [start + 4 s, start + window_s - 1 s], as ``measure.py``'s), and writes
``windows.csv`` / ``windows.json`` (one line per window) and ``summary.json`` (per engine: windows, throttled and
re-run windows, the EMC and GPU clock values seen in the energy windows and whether every window had one EMC rate
and the GPU at its maximum, the memory ranges). An over-current re-run marks the same window names again, and the
row is paired with the last attempt.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import resource
import signal
import statistics
import time
from pathlib import Path

GPU_DEVFREQ = "/sys/class/devfreq/17000000.gpu"
EMC_DEVFREQ = "/sys/class/devfreq/bwmgr"
CPU_POLICIES = (
    "/sys/devices/system/cpu/cpufreq/policy0",
    "/sys/devices/system/cpu/cpufreq/policy4",
)
NVMAP_PARAMS = "/sys/module/nvmap/parameters"
PROC_NAME = "trtexec"
WIN_START_S, WIN_END_S = 4.0, 1.0  # measure.py's energy window: [t0 + 4 s, t1 - 1 s]
STATUS_KEYS = ("VmRSS", "VmHWM", "RssAnon", "RssFile", "RssShmem", "VmSize")
CLOCK_COLS = ["t_wall", "gpu_hz", "emc_hz", "cpu0_khz", "cpu4_khz", "memavail_kib", "memfree_kib",
              "cmafree_kib"]  # fmt: skip
PROC_COLS = ["t_wall", "pid", "starttime", *(k.lower() + "_kib" for k in STATUS_KEYS),
             "smaps_rss_kib", "smaps_anon_kib"]  # fmt: skip


# ---------------------------------------------------------------- readers ---------------------------------------
def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _readint(path: str) -> int | None:
    v = _read(path)
    try:
        return int(v) if v is not None else None
    except ValueError:
        return None


def meminfo() -> dict:
    """/proc/meminfo in KiB."""
    out = {}
    for line in (_read("/proc/meminfo") or "").splitlines():
        m = re.match(r"(\w+):\s+(\d+)", line)
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


def status_kib(pid: int) -> dict | None:
    """The VmRSS / VmHWM / Rss* / VmSize lines of /proc/<pid>/status, KiB; None if gone."""
    txt = _read(f"/proc/{pid}/status")
    if txt is None:
        return None
    out = {}
    for line in txt.splitlines():
        k, _, v = line.partition(":")
        if k in STATUS_KEYS:
            out[k] = int(v.split()[0])
    return out


def rollup_kib(pid: int) -> tuple[int | None, int | None]:
    """(Rss, Anonymous) of /proc/<pid>/smaps_rollup: pages mapped in the CPU page tables."""
    txt = _read(f"/proc/{pid}/smaps_rollup") or ""
    m = re.search(r"^Rss:\s+(\d+) kB", txt, re.M)
    a = re.search(r"^Anonymous:\s+(\d+) kB", txt, re.M)
    return (int(m.group(1)) if m else None, int(a.group(1)) if a else None)


def starttime(pid: int) -> int | None:
    """Field 22 of /proc/<pid>/stat (clock ticks after boot): with the pid, a unique process key."""
    txt = _read(f"/proc/{pid}/stat")
    if not txt:
        return None
    try:
        return int(txt.rsplit(")", 1)[1].split()[19])
    except (IndexError, ValueError):
        return None


def find_pids(name: str = PROC_NAME) -> list[int]:
    return sorted(
        int(d) for d in os.listdir("/proc") if d.isdigit() and _read(f"/proc/{d}/comm") == name
    )


def proc_meta(pid: int, st: int | None, t_first: float) -> dict:
    cmd = (_read(f"/proc/{pid}/cmdline") or "").replace("\0", " ").strip()
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            env = dict(kv.split(b"=", 1) for kv in f.read().split(b"\0") if b"=" in kv)
        lazy = env.get(b"CUDA_MODULE_LOADING", b"<unset: driver default>").decode()
        pre = env.get(b"LD_PRELOAD", b"").decode()
    except OSError:
        lazy, pre = None, None
    return {"pid": pid, "starttime": st, "t_first": t_first, "t_read": time.time(),
            "cmdline": cmd, "cuda_module_loading": lazy, "ld_preload": pre}  # fmt: skip


def static_state() -> dict:
    keys = ("governor", "min_freq", "max_freq", "available_frequencies")
    return {
        "t_wall": time.time(),
        "gpu": {k: _read(f"{GPU_DEVFREQ}/{k}") for k in keys},
        "emc": {k: _read(f"{EMC_DEVFREQ}/{k}") for k in keys},
        "cpu": {Path(p).name: {k: _read(f"{p}/{k}") for k in ("scaling_governor", "scaling_min_freq",
                                                               "scaling_max_freq")}
                for p in CPU_POLICIES},
        "nvmap_params": {f: _read(f"{NVMAP_PARAMS}/{f}") for f in sorted(os.listdir(NVMAP_PARAMS))}
        if os.path.isdir(NVMAP_PARAMS) else None,
        "page_size": os.sysconf("SC_PAGE_SIZE"),
        "meminfo_kib": {k: v for k, v in meminfo().items()
                        if k in ("MemTotal", "MemFree", "MemAvailable", "Cached", "CmaTotal", "CmaFree")},
    }  # fmt: skip


# ---------------------------------------------------------------- monitor ---------------------------------------
def monitor(out: Path, dt: float, mem_dt: float, rollup_dt: float) -> None:
    """Observer only: reads sysfs and /proc, starts no CUDA context and no child process."""
    out.mkdir(parents=True, exist_ok=True)
    stop = {"go": True}
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, lambda *_: stop.update(go=False))
    with open(out / "static_start.json", "x") as f:  # "x": an existing log is refused
        f.write(json.dumps(static_state(), indent=1))
    ck = open(out / "clocks.csv", "x", newline="")
    pc = open(out / "procs.csv", "x", newline="")
    meta = open(out / "procs_meta.jsonl", "x")
    cw, pw = csv.writer(ck), csv.writer(pc)
    cw.writerow(CLOCK_COLS)
    pw.writerow(PROC_COLS)
    seen: dict[tuple, list] = {}  # (pid, starttime) -> [t_first, n_samples, t_last_rollup]
    t_mem, ticks = 0.0, 0
    stopfile = out / "STOP"
    while stop["go"] and not stopfile.exists():
        t = time.time()
        ticks += 1
        mi = meminfo()
        cw.writerow([f"{t:.3f}", _readint(f"{GPU_DEVFREQ}/cur_freq"), _readint(f"{EMC_DEVFREQ}/cur_freq"),
                     _readint(f"{CPU_POLICIES[0]}/scaling_cur_freq"),
                     _readint(f"{CPU_POLICIES[1]}/scaling_cur_freq"),
                     mi.get("MemAvailable"), mi.get("MemFree"), mi.get("CmaFree")])  # fmt: skip
        if t - t_mem >= mem_dt:
            t_mem = t
            for pid in find_pids():
                s = status_kib(pid)
                if s is None:
                    continue
                key = (pid, starttime(pid))
                rec = seen.setdefault(key, [t, 0, None])
                rec[1] += 1
                if rec[1] <= 2:  # first and second sample: the second sees the shim's exec
                    meta.write(json.dumps(proc_meta(pid, key[1], rec[0])) + "\n")
                    meta.flush()
                roll = (None, None)
                if rec[2] is None or t - rec[2] >= rollup_dt:
                    roll = rollup_kib(pid)
                    rec[2] = t
                pw.writerow([f"{t:.3f}", pid, key[1], *(s.get(k) for k in STATUS_KEYS), *roll])
            pc.flush()
        ck.flush()
        time.sleep(max(0.0, dt - (time.time() - t)))
    ru = resource.getrusage(resource.RUSAGE_SELF)
    st = static_state()
    st["self"] = {"ticks": ticks, "ru_utime_s": ru.ru_utime, "ru_stime_s": ru.ru_stime,
                  "ru_maxrss_kib": ru.ru_maxrss}  # fmt: skip
    with open(out / "static_stop.json", "x") as f:
        f.write(json.dumps(st, indent=1))
    for f in (ck, pc, meta):
        f.close()


# ---------------------------------------------------------------- join ------------------------------------------
def _num(x: str):
    if x in ("", "None", None):
        return None
    return float(x)


def load_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def load_monitors(mons: list[Path]) -> dict:
    """Several observer dirs (one per session invocation), concatenated in time order."""
    clocks, procs, metas, static = [], [], [], []
    for d in mons:
        clocks += load_csv(d / "clocks.csv")
        procs += load_csv(d / "procs.csv")
        metas += [json.loads(x) for x in (d / "procs_meta.jsonl").read_text().splitlines() if x]
        st = {"dir": str(d), "start": json.loads((d / "static_start.json").read_text())}
        if (d / "static_stop.json").exists():
            st["stop"] = json.loads((d / "static_stop.json").read_text())
        static.append(st)
    clocks.sort(key=lambda c: c["t_wall"])
    procs.sort(key=lambda p: p["t_wall"])
    last: dict = {}  # the latest metadata per process (the second read sees the shim's exec)
    for m in sorted(metas, key=lambda m: m["t_read"]):
        last[(m["pid"], m["starttime"])] = m
    return {"clocks": clocks, "procs": procs, "metas": list(last.values()), "static": static}


def windows_of(run: dict) -> list[dict]:
    """Every timed row of one ``measure.json`` with its window. A row's marks are r<round>_<engine>_start / _end;
    an over-current re-run marks the same names again and only its last attempt appends a row, so each row pairs
    with the LAST marked window of its key."""
    open_: dict[str, float] = {}
    ends: dict[str, list] = {}
    for p in run.get("phases", []):
        ph = p["phase"]
        if ph.endswith("_start"):
            open_[ph[: -len("_start")]] = p["t"]
        elif ph.endswith("_end"):
            key = ph[: -len("_end")]
            if key in open_:
                ends.setdefault(key, []).append((open_.pop(key), p["t"]))
    seen: set[str] = set()
    out = []
    for r in run.get("rows", []):
        if "error" in r:
            continue
        key = f"r{r['round']}_{r['engine']}"
        se = ends.get(key, [])
        if not se or key in seen:
            raise SystemExit(f"row {key}: {len(se)} marked windows, row seen before: {key in seen}")
        seen.add(key)
        out.append({"row": r, "t_start": se[-1][0], "t_end": se[-1][1], "attempts": len(se)})
    return sorted(out, key=lambda w: w["t_start"])


def _counts(vals: list) -> dict:
    out: dict = {}
    for v in vals:
        out[v] = out.get(v, 0) + 1
    return {str(k): n for k, n in sorted(out.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))}


def _mhz(v):
    return None if v is None else round(v / 1e6)


def _mib(v):
    return None if v is None else v / 1024


def window_record(w: dict, mon: dict) -> dict:
    """Clocks and memory of one window. Memory in MiB. The process samples of a window are those of the trtexec
    processes that started in it; the clocks are those of its energy window."""
    clocks, procs, metas = mon["clocks"], mon["procs"], mon["metas"]
    r, t0, t1 = w["row"], w["t_start"], w["t_end"]
    e0, e1 = t0 + WIN_START_S, t0 + r["window_s"] - WIN_END_S
    ck_e = [c for c in clocks if e0 <= c["t_wall"] <= e1]
    ck_all = [c for c in clocks if t0 <= c["t_wall"] <= t1]
    keys = {(m["pid"], m["starttime"]) for m in metas if t0 - 0.5 <= m["t_first"] <= t1}
    ps = [p for p in procs if (p["pid"], p["starttime"]) in keys and t0 <= p["t_wall"] <= t1 + 0.5]

    def mx(rows, k):
        v = [p[k] for p in rows if p.get(k) is not None]
        return max(v) / 1024 if v else None

    avail = [c["memavail_kib"] for c in ck_all if c.get("memavail_kib") is not None]
    metas_w = [m for m in metas if (m["pid"], m["starttime"]) in keys]
    return {
        "run": w["run"], "round": r["round"], "engine": r["engine"], "config": r["config"], "N": r.get("N"),
        "t_start": t0, "t_end": t1, "window_s": r["window_s"], "attempts": w["attempts"],
        "throttled": r.get("throttled"), "energy_mj_total": r.get("energy_mj_total"),
        "gpu_median_ms": r.get("gpu_median_ms"), "power_w": r.get("power_w"),
        "gpu_mhz_mid_bench": r.get("gpu_mhz_mid"), "n_clock_samples": len(ck_e),
        "emc_mhz": _counts([_mhz(c["emc_hz"]) for c in ck_e]),
        "gpu_mhz": _counts([_mhz(c["gpu_hz"]) for c in ck_e]),
        "emc_mhz_launch_to_exit": _counts([_mhz(c["emc_hz"]) for c in ck_all]),
        "n_procs": len(keys), "cmdline": [m["cmdline"][:200] for m in metas_w],
        "ld_preload": sorted({m["ld_preload"] or "" for m in metas_w}),
        "n_proc_samples": len(ps),
        "vmrss_max_mib": mx(ps, "vmrss_kib"), "vmhwm_max_mib": mx(ps, "vmhwm_kib"),
        "rssanon_max_mib": mx(ps, "rssanon_kib"), "rssfile_max_mib": mx(ps, "rssfile_kib"),
        "smaps_rss_max_mib": mx(ps, "smaps_rss_kib"),
        "context_mem_mib_bench": r.get("context_mem_mib"),
        "mem_avail_drop_mib_bench": r.get("mem_avail_drop_mib"),
        "memavail_min_mib": _mib(min(avail)) if avail else None,
    }  # fmt: skip


def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _rng(xs):
    xs = [x for x in xs if x is not None]
    return [min(xs), max(xs)] if xs else None


def summarize(recs: list[dict], gpu_max_mhz: str | None) -> dict:
    by: dict[tuple, list] = {}
    for x in recs:
        by.setdefault((x["run"], re.sub(r"_b\d+$", "", x["engine"])), []).append(x)
    eng = {}
    for (run, cfg), xs in sorted(by.items()):
        emc: dict = {}
        gpu: dict = {}
        for x in xs:
            for k, n in x["emc_mhz"].items():
                emc[k] = emc.get(k, 0) + n
            for k, n in x["gpu_mhz"].items():
                gpu[k] = gpu.get(k, 0) + n
        eng[f"{run}/{cfg}"] = {
            "config": cfg, "windows": len(xs), "throttled_windows": sum(bool(x["throttled"]) for x in xs),
            "rerun_windows": sum(x["attempts"] > 1 for x in xs),
            "min_clock_samples_per_window": min(x["n_clock_samples"] for x in xs),
            "emc_mhz_samples": emc, "gpu_mhz_samples": gpu,
            "every_window_one_emc_rate": all(len(x["emc_mhz"]) == 1 for x in xs),
            "every_window_gpu_at_max": all(set(x["gpu_mhz"]) == {gpu_max_mhz} for x in xs),
            "energy_mj_median_of_windows": _med([x["energy_mj_total"] for x in xs]),
            "rssanon_max_mib": _rng([x["rssanon_max_mib"] for x in xs]),
            "vmrss_max_mib": _rng([x["vmrss_max_mib"] for x in xs]),
            "context_mem_mib_bench": _rng([x["context_mem_mib_bench"] for x in xs]),
            "ld_preload": sorted({v for x in xs for v in x["ld_preload"]}),
        }  # fmt: skip
    all_emc = sorted({k for v in eng.values() for k in v["emc_mhz_samples"]})
    return {"engines": eng, "emc_mhz_values_seen": all_emc, "windows": len(recs)}


def join(mons: list[Path], runs: list[Path], out: Path) -> dict:
    if out.exists():
        raise SystemExit(f"{out} exists: join writes a new dir")
    mon = load_monitors(mons)
    st0 = mon["static"][0]["start"]
    gpu_max = _mhz(_num(st0["gpu"]["max_freq"]))
    recs, info = [], {}
    for d in runs:
        run = json.loads((d / "measure.json").read_text())
        name = d.name if d.parent.name in ("", ".") else f"{d.parent.name}/{d.name}"
        info[name] = {k: run.get(k) for k in ("idle_w", "idle_after_w", "mode_held")}
        for w in windows_of(run):
            w["run"] = name
            recs.append(window_record(w, mon))
    out.mkdir(parents=True, exist_ok=False)
    (out / "windows.json").write_text(json.dumps(recs, indent=1))
    cols = list(recs[0]) if recs else []
    with open(out / "windows.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for x in recs:
            w.writerow([json.dumps(x.get(c)) if isinstance(x.get(c), (dict, list)) else x.get(c)
                        for c in cols])  # fmt: skip
    summ = summarize(recs, None if gpu_max is None else str(gpu_max))
    summ |= {"runs": info, "gpu_max_mhz": gpu_max, "static": mon["static"]}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    for k, v in summ["engines"].items():
        print(f"{k:58s} win {v['windows']:2d} thr {v['throttled_windows']} re {v['rerun_windows']} "
              f"EMC {v['emc_mhz_samples']} GPU {v['gpu_mhz_samples']} RssAnon {v['rssanon_max_mib']}",
              flush=True)  # fmt: skip
    return summ


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("monitor", help="Jetson: observe clocks and trtexec memory until stopped")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--dt", type=float, default=0.1)
    m.add_argument("--mem-dt", type=float, default=0.5)
    m.add_argument("--rollup-dt", type=float, default=2.0)
    j = sub.add_parser("join", help="pair the observer's samples with the timed windows")
    j.add_argument("--mon", type=Path, nargs="+", required=True)
    j.add_argument("--runs", type=Path, nargs="+", required=True)
    j.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "monitor":
        monitor(a.out, a.dt, a.mem_dt, a.rollup_dt)
    else:
        join(a.mon, a.runs, a.out)


if __name__ == "__main__":
    main()
