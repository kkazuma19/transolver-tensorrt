# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""Read the timed runs of ``measure.py`` (and the observer's join) into the energy, time and memory tables.

Reproduces:
- ``energy``: the README's "Energy and time per prediction" and "Peak memory" tables (static, dynamic and
  out-of-memory rows); in the note, the six-layer table (energy, engine memory, dynamic / static), the
  published-size table, the store-against-recompute paragraph, the 25 W energies of the two table notes, and the
  energy lower bound 1 - J_fused / J_standard of the Introduction. Figures 1 and 2 of the note plot the same
  numbers (``pairs.csv``).
- ``shares``: the note's slice-step shares of the standard engines' GPU time (Introduction), from the per-layer
  profiles of ``measure.py profile``.

    python -u bench/report.py energy --run <run dir>=<export dir> [...] --v1 <v1.log> --mode-id <id>
        [--join <join dir> ...] --out <dir>
    python -u bench/report.py shares --out <json> <profile stem>...

**Counted windows.** A timed row counts if it has no error, was not throttled, saw no over-current event, and its
engine verified (``valid`` True). A row of a configuration that has no reference (``valid`` None because the
export wrote no reference, at 10^6 points) counts and the configuration is listed as ``unverified`` (see
``check_large.py``); a row whose engine has a reference but whose check did not run to its end (``valid`` None for
any other reason) does not count.

**Per configuration** (one run dir per configuration; a configuration in two run dirs, or an engine built from
another ONNX than the export's, stops the report):
- energy J and time ms: per build the median over its counted rounds, then the median over builds, with the range
  of the build medians (the README's brackets); power W likewise;
- engine memory (MiB) = the median execution-context memory over the counted rounds + the typed inputs and output
  + the graph's weights, minus the standard static graph's constant column of ones (which TensorRT does not keep);
  per build the same with that build's median context memory (the range);
- process memory (MiB): RssAnon, the largest value in each timed window (``monitor.py join``), median and range
  over the windows;
- the clocks of the observer's join: the GPU and memory clock values seen in the energy windows;
- no number for a configuration whose verification failed (any build) or did not run to its end for some build
  (undetermined: the engine ran but its check errored), for a plugin configuration without a
  passing kernel test at its shape (``--v1``: the log ``session.sh`` part ``v1`` writes), or whose builds do not
  hold the expected number of plugin layers; build errors, run errors and the run's exit status are given instead
  (a run killed by the kernel, exit 137, reads "killed (OOM?)"; out of memory is a result).
**Every run** must have been measured in the nvpmodel mode ``--mode-id`` names, applied at the start, held to the
end, and not marked invalid; a run that did not finish (no ``mode_held``, non-zero exit) gives no number and is
listed.

**Pairs.** Fused against standard (same shape and N): the ratios standard / fused of J, ms, engine memory and
process memory; "fused below" only where the fused build range lies wholly below the standard one (energy), or the
per-build engine memory and RssAnon ranges both do (memory); the energy lower bound 1 - J_fused / J_standard with
the range [1 - fused_hi / standard_lo, 1 - fused_lo / standard_hi]. Store against recompute: J ratio, and the
context-memory difference. Dynamic against static (``static_twin``, same form and N, possibly another run): J and
ms ratios.

``<out>/report.json`` holds everything; ``<out>/tables.md`` the tables in the README's layout; ``<out>/pairs.csv``
one line per pair.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

ENG_RX = r"_b\d+(\.engine)?$"
PLUGIN_FORMS = ("fused", "store", "recompute")
V1_TOL = 1e-3


# ---------------------------------------------------------------- inputs -----------------------------------------
def v1_records(log: Path | None) -> dict:
    """Kernel tests from the session's log. A shape starts at ``-- <kind> N <N> G <G> dh <dh>`` (kind ``recompute``:
    ``test_kernels``; ``store``: ``test_kernels_store``) and ends at its ``exit <rc>`` line; the tests print
    ``PASS`` / ``FAIL: largest rel_l2 <e>`` and exit 0 / 3. A shape with no result line is not recorded (no kernel
    test, no number); a result line that disagrees with the exit code is a failure."""
    if not log:
        return {}
    res, key = {}, None
    for line in Path(log).read_text().splitlines():
        m = re.match(r"-- (recompute|store) N (\d+) G (\d+) dh (\d+)", line)
        if m:
            key = (m.group(1), *map(int, m.groups()[1:]))
            continue
        if key is None:
            continue
        m = re.match(r"(PASS|FAIL): largest rel_l2 ([^,\s]+)", line)
        if m:
            res[key] = {"pass": m.group(1) == "PASS", "rel_l2": float(m.group(2))}
        m = re.match(r"exit (\d+)", line)
        if m:
            if key in res and int(m.group(1)) != (0 if res[key]["pass"] else 3):
                res[key]["pass"] = False
            key = None
    return res


def bench_exit(run_dir: Path) -> dict:
    """The ``EXIT <rc>`` line ``session.sh`` appends to ``<run>.log``; rc 137 (SIGKILL: the kernel's out-of-memory
    killer, typically) reads "killed (OOM?)", and then ``measure.json`` holds only what finished."""
    log = run_dir.parent / f"{run_dir.name}.log"
    rcs = re.findall(r"^EXIT (\d+)", log.read_text(), re.M) if log.exists() else []
    if not rcs:
        return {"exit": None, "status": "no EXIT line (still running, or no session log)"}
    rc = int(rcs[-1])
    return {
        "exit": rc,
        "status": "ok" if rc == 0 else "killed (OOM?)" if rc == 137 else f"exited {rc}",
    }


def counted(r: dict, has_ref: bool) -> bool:
    """A timed row that counts (module docstring): no error, not throttled, no over-current event, verified; a row
    without a verification counts only when its configuration has no reference."""
    if "error" in r or r.get("throttled") or r.get("oc_events"):
        return False
    v = r.get("valid")
    return v is True or (v is None and not has_ref)


def cost(rows: list[dict]) -> dict | None:
    """J (energy per prediction), ms and W of one configuration from its counted rows: per build (engine) the
    median over rounds, then the median over builds and the range of the build medians."""
    per: dict[str, list] = {}
    for r in rows:
        per.setdefault(r["engine"], []).append(r)
    if not per:
        return None
    bm = {
        e: {"J": statistics.median(x["energy_mj_total"] for x in v) / 1e3,
            "ms": statistics.median(x["gpu_median_ms"] for x in v),
            "W": statistics.median(x["power_w"] for x in v),
            "ctx_mib": statistics.median(x["context_mem_mib"] for x in v), "rounds": len(v)}
        for e, v in sorted(per.items())
    }  # fmt: skip
    J = [b["J"] for b in bm.values()]
    return {
        "J": statistics.median(J),
        "J_range": [min(J), max(J)],
        "ms": statistics.median(b["ms"] for b in bm.values()),
        "ms_range": [min(b["ms"] for b in bm.values()), max(b["ms"] for b in bm.values())],
        "W": statistics.median(b["W"] for b in bm.values()),
        "ctx_mib": statistics.median(x["context_mem_mib"] for v in per.values() for x in v),
        "builds": bm,
    }


def check_mode(run_dir: Path, run: dict, mode_id: int) -> None:
    ps = run.get("power_state") or {}
    if (
        ps.get("mode") != mode_id
        or ps.get("applied") is not True
        or run.get("mode_held") is not True
        or run.get("invalid")
    ):
        raise SystemExit(
            f"{run_dir}: measured in mode {ps.get('mode')} (applied {ps.get('applied')}, held "
            f"{run.get('mode_held')}, invalid {run.get('invalid')!r}); --mode-id is {mode_id}"
        )


def load_joins(joins: list[Path]) -> tuple[dict, dict]:
    """(config -> its windows of windows.csv, config -> its summary.json engine entry)."""
    win, clk = {}, {}
    for j in joins:
        with open(j / "windows.csv") as fh:
            for w in csv.DictReader(fh):
                win.setdefault(w["config"], []).append(w)
        for e in json.loads((j / "summary.json").read_text())["engines"].values():
            clk[e["config"]] = e
    return win, clk


# ---------------------------------------------------------------- energy -----------------------------------------
def _new() -> dict:
    return {"builds": 0, "build_errors": [], "verify": [], "run_errors": [], "plugins": [],
            "rows": [], "runs": []}  # fmt: skip


def energy(pairs_in: list[str], v1log: Path | None, joins: list[Path], mode_id: int) -> dict:
    """Module docstring. ``pairs_in``: ``<run dir>=<export dir>`` strings."""
    v1 = v1_records(v1log)
    man, status, exits, seen, asked = {}, {}, {}, {}, set()
    for s in pairs_in:
        rd, _, od = s.partition("=")
        if not od:
            raise SystemExit(f"--run {s}: give <run dir>=<export dir>")
        rd, od = Path(rd), Path(od)
        m = {r["config"]: r for r in json.loads((od / "manifest.json").read_text())["rows"]}
        for c, r in m.items():
            if c in man and man[c]["onnx_sha256"] != r["onnx_sha256"]:
                raise SystemExit(f"{c}: two exports with different ONNX ({od})")
            man[c] = r
        run = (
            json.loads((rd / "measure.json").read_text()) if (rd / "measure.json").exists() else {}
        )
        exits[str(rd)] = e = bench_exit(rd)
        e["only"] = run.get("only")
        only_f = rd.parent / f"{rd.name}.only"
        if e["only"] is None and only_f.exists():  # a run that wrote nothing: what it was asked for
            e["only"] = only_f.read_text().strip()
        asked |= {c for c in m if e["only"] and re.search(e["only"], c)}
        if run and run.get("mode_held") is None and e["exit"] not in (0, None):
            # the run did not finish (killed, or stopped by an exception): its rows give no number
            if (run.get("power_state") or {}).get("mode") != mode_id:
                raise SystemExit(
                    f"{rd}: started in mode {(run.get('power_state') or {}).get('mode')}"
                )
            e["partial"] = {"builds": len(run.get("builds", {})), "rows": len(run.get("rows", []))}
            run = {}
        if run:
            check_mode(rd, run, mode_id)
            e |= {"idle_w": run.get("idle_w"), "idle_after_w": run.get("idle_after_w")}
        for eng, b in run.get("builds", {}).items():
            cfg = re.sub(ENG_RX, "", eng)
            if seen.setdefault(cfg, rd) != rd:
                raise SystemExit(
                    f"{cfg}: builds in two run dirs ({seen[cfg]}, {rd}); report one of them"
                )
            st = status.setdefault(cfg, _new())
            st["builds"] += 1
            st["runs"] = [str(rd)]
            if cfg in m and b.get("onnx_sha256") != m[cfg]["onnx_sha256"]:
                raise SystemExit(
                    f"{eng}: built from ONNX {b.get('onnx_sha256')}, export has {m[cfg]['onnx_sha256']}"
                )
            if not b.get("ok"):
                st["build_errors"].append(str(b.get("error"))[-300:])
            else:
                st["plugins"].append(len(b.get("plugins") or []))
        for eng, v in run.get("verify", {}).items():
            status.setdefault(re.sub(ENG_RX, "", eng), _new())["verify"].append(v.get("valid"))
        for r in run.get("rows", []):
            st = status.setdefault(r["config"], _new())
            if "error" in r:
                st["run_errors"].append(str(r["error"])[-300:])
            elif r["config"] in m and counted(r, bool(m[r["config"]].get("ref"))):
                st["rows"].append(r)
    win, clk = load_joins(joins)
    res = {}
    for cfg in sorted((asked | set(status)) & set(man)):
        row, st = man[cfg], status.get(cfg, _new())
        if not row.get("ref"):
            v2 = "unverified (no reference)"
        elif not st["verify"]:
            v2 = "not run"
        else:
            vs = st["verify"]
            v2 = (
                "FAIL"
                if any(v is False for v in vs)
                else "pass"
                if all(v is True for v in vs)
                else ("undetermined (a check did not run to its end)")
            )
        plugin = row["form"] in PLUGIN_FORMS
        k1 = v1.get(tuple(row["v1"])) if plugin and row.get("v1") else None
        r = {"config": cfg, "size": row["size"], "form": row["form"], "shape": row["shape"], "N": row["N"],
             "verification": v2, "kernel_test": k1 if plugin else "n/a (standard kernels)",
             "builds": st["builds"], "build_errors": st["build_errors"], "run_errors": st["run_errors"][:3],
             "runs": [{"run": k, **e} for k, e in exits.items()
                      if k in st["runs"] or (e["only"] and re.search(e["only"], cfg))]}  # fmt: skip
        r["plugins_ok"] = bool(st["plugins"]) and all(p == row["plugins"] for p in st["plugins"])
        kt_ok = not plugin or (k1 is not None and k1["pass"])
        c = cost(st["rows"])
        if c and v2 in ("pass", "unverified (no reference)") and kt_ok and r["plugins_ok"]:
            r |= {k: c[k] for k in ("J", "J_range", "ms", "ms_range", "W", "ctx_mib")}
            r["build_J"] = {e: b["J"] for e, b in c["builds"].items()}
            r["unverified"] = not row.get("ref")
            fixed = (row["io_bytes"] + row["weights_bytes"] - row["ones_bytes"]) / 2**20
            r |= {"io_mib": row["io_bytes"] / 2**20, "weights_mib": row["weights_bytes"] / 2**20,
                  "ones_mib": row["ones_bytes"] / 2**20, "engine_mib": c["ctx_mib"] + fixed}  # fmt: skip
            per = [b["ctx_mib"] + fixed for b in c["builds"].values()]
            r["engine_mib_range"] = [min(per), max(per)]
        elif (
            st["builds"] and not st["plugins"]
        ):  # no build succeeded (out of memory while building, ...)
            r["no_number"] = "every build failed: " + (
                st["build_errors"][-1][-120:] if st["build_errors"] else ""
            )
        elif v2 == "FAIL":
            r["no_number"] = "verification failed"
        elif v2.startswith("undetermined"):
            r["no_number"] = "verification undetermined: a build's check did not run to its end"
        elif plugin and k1 is None:
            r["no_number"] = "no kernel test at this shape"
        elif not kt_ok:
            r["no_number"] = "kernel test failed at this shape"
        elif st["plugins"] and not r["plugins_ok"]:
            r["no_number"] = "plugin layers not as exported"
        elif st["run_errors"] and not st["rows"]:
            r["no_number"] = "every run failed: " + st["run_errors"][-1][-120:]
        else:
            r["no_number"] = "no counted window"
        vals = [
            float(w["rssanon_max_mib"])
            for w in win.get(cfg, [])
            if w.get("rssanon_max_mib") not in (None, "")
        ]
        if vals:
            r["rssanon_mib"] = statistics.median(vals)
            r["rssanon_range"] = [min(vals), max(vals)]
            r["rssanon_windows"] = len(vals)
        if cfg in clk:
            r["clocks"] = {k: clk[cfg].get(k) for k in ("emc_mhz_samples", "gpu_mhz_samples", "every_window_one_emc_rate",
                                                       "every_window_gpu_at_max", "throttled_windows")}  # fmt: skip
        res[cfg] = r
    return {"configs": res, "pairs": pairs(res, man), "runs": exits, "mode_id": mode_id,
            "kernel_tests": {" ".join(map(str, k)): v for k, v in v1.items()},
            "unverified": sorted(c for c, r in res.items() if r.get("unverified"))}  # fmt: skip


def _below(a: list | None, b: list | None) -> bool | None:
    return None if not a or not b else a[1] < b[0]


def pairs(res: dict, man: dict) -> dict:
    """Fused / standard, store / recompute and dynamic / static pairs (module docstring)."""
    out = {}
    for cfg, r in res.items():
        o = res.get(man[cfg].get("pair") or "")
        if o is not None:
            p = {
                "this": cfg,
                "other": o["config"],
                "N": r["N"],
                "shape": r["shape"],
                "size": r["size"],
            }
            if "J" in r and "J" in o:
                p |= {"J_ratio": o["J"] / r["J"], "ms_ratio": o["ms"] / r["ms"],
                      "this_below_energy": _below(r["J_range"], o["J_range"])}  # fmt: skip
                if r["form"] == "fused":
                    p["bound"] = 1 - r["J"] / o["J"]
                    p["bound_range"] = [
                        1 - r["J_range"][1] / o["J_range"][0],
                        1 - r["J_range"][0] / o["J_range"][1],
                    ]
                if r["form"] == "store":
                    p["ctx_store_minus_recompute_mib"] = r["ctx_mib"] - o["ctx_mib"]
            if "engine_mib" in r and "engine_mib" in o:
                p["engine_mib_ratio"] = o["engine_mib"] / r["engine_mib"]
                p["this_below_engine_mib"] = _below(r["engine_mib_range"], o["engine_mib_range"])
            if "rssanon_mib" in r and "rssanon_mib" in o:
                p["rssanon_ratio"] = o["rssanon_mib"] / r["rssanon_mib"]
                p["this_below_rssanon"] = _below(r["rssanon_range"], o["rssanon_range"])
            if (
                p.get("this_below_engine_mib") is not None
                and p.get("this_below_rssanon") is not None
            ):
                p["this_below_memory"] = p["this_below_engine_mib"] and p["this_below_rssanon"]
            out[f"{cfg}|{o['config']}"] = p
        t = res.get(man[cfg].get("static_twin") or "")
        if t is not None and "J" in r and "J" in t:
            out[f"{cfg}|{t['config']}"] = {"this": cfg, "other": t["config"], "N": r["N"], "shape": r["shape"],
                                           "size": r["size"], "dynamic_over_static_J": r["J"] / t["J"],
                                           "dynamic_over_static_ms": r["ms"] / t["ms"]}  # fmt: skip
    return out


# ---------------------------------------------------------------- tables -----------------------------------------
def _f(x, nd=4) -> str:
    """A number with ``nd`` significant digits and thousands separators (the README's style)."""
    if x is None:
        return ""
    if x == 0:
        return "0"
    s = f"{x:.{nd}g}"
    if "e" in s:
        s = f"{x:.0f}"
    if "." in s:
        a, b = s.split(".")
        return f"{int(a):,}.{b}" if abs(float(a)) >= 1000 else s
    return f"{int(float(s)):,}"


def _cell(r: dict | None, key: str, rng: str | None = None, nd: int = 4) -> str:
    if r is None:
        return ""
    if key not in r:
        return r.get("no_number") or ("; ".join(r.get("build_errors", [])[:1])[:60] or "no number")
    s = _f(r[key], nd)
    if rng and r.get(rng):
        s += f" [{_f(r[rng][0], nd)}–{_f(r[rng][1], nd)}]"
    if r.get("unverified"):
        s += " (unverified)"
    return s


def tables(rep: dict) -> str:
    """The README's two tables (energy and time; peak memory) over every fused / standard pair."""
    res, prs = rep["configs"], rep["pairs"]
    fp = [p for p in prs.values() if res[p["this"]]["form"] == "fused"
          and res[p["other"]]["form"] == "standard"]  # fmt: skip
    fp.sort(key=lambda p: (p["size"], p["shape"] != "st", p["N"]))
    lines = ["**Energy and time per prediction**", "",
             "| size | points | shape | J, standard | J, fused | ratio | ms, standard | ms, fused | ratio |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for p in fp:
        f, s = res[p["this"]], res[p["other"]]
        lines.append(f"| {p['size']} | {p['N']:,} | {p['shape']} | {_cell(s, 'J', 'J_range')} | "
                     f"{_cell(f, 'J', 'J_range')} | {_f(p.get('J_ratio'), 3)} | {_cell(s, 'ms', 'ms_range')} | "
                     f"{_cell(f, 'ms', 'ms_range')} | {_f(p.get('ms_ratio'), 3)} |")  # fmt: skip
    lines += ["", "**Peak memory**", "",
              "| size | points | shape | engine MiB, standard | engine MiB, fused | ratio | process MiB, standard | "
              "process MiB, fused | ratio |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for p in fp:
        f, s = res[p["this"]], res[p["other"]]
        lines.append(f"| {p['size']} | {p['N']:,} | {p['shape']} | {_cell(s, 'engine_mib', nd=3)} | "
                     f"{_cell(f, 'engine_mib', nd=3)} | {_f(p.get('engine_mib_ratio'), 3)} | "
                     f"{_cell(s, 'rssanon_mib', 'rssanon_range', 3)} | {_cell(f, 'rssanon_mib', 'rssanon_range', 3)} | "
                     f"{_f(p.get('rssanon_ratio'), 3)} |")  # fmt: skip
    other = [
        p for p in prs.values() if res[p["this"]]["form"] == "store" or "dynamic_over_static_J" in p
    ]
    if other:
        lines += ["", "**Store against recompute; dynamic against static**", "",
                  "| this | other | J this / J other | ms this / ms other |", "|---|---|---|---|"]  # fmt: skip
        for p in other:
            j = p.get("dynamic_over_static_J") or (1 / p["J_ratio"] if p.get("J_ratio") else None)
            m = p.get("dynamic_over_static_ms") or (
                1 / p["ms_ratio"] if p.get("ms_ratio") else None
            )
            lines.append(f"| {p['this']} | {p['other']} | {_f(j, 4)} | {_f(m, 4)} |")
    if rep.get("unverified"):
        lines += [
            "",
            f"Unverified (no FP32 reference in the export; see check_large.py): {', '.join(rep['unverified'])}",
        ]
    return "\n".join(lines) + "\n"


def write_energy(rep: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    (out / "tables.md").write_text(tables(rep))
    keys = sorted(
        {k for p in rep["pairs"].values() for k in p if not isinstance(p[k], (list, dict))}
    )
    with open(out / "pairs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for p in rep["pairs"].values():
            w.writerow([p.get(k) for k in keys])
    print(tables(rep))


# ---------------------------------------------------------------- shares -----------------------------------------
REST_SCOPE = re.compile(r"/preprocess|/ln_|/mlp|/in_project(_\d+)?/|/to_out")


def _scopes(layer: dict) -> list[str]:
    return re.findall(r"ONNX Layer: ([^\]\x1f]+)", layer.get("Metadata", ""))


def classify(name: str, ms: float, layer: dict, marks: set[int], before_ln1: bool) -> str:
    """One of plugin / slice / rest / token_attn / undecided; first match wins:
    1. plugin layers (``/transolver_slice*``, ``/transolver_deslice*``)                      -> plugin (slice steps)
    2. no inputs and 0 ms (constant layers of a plugin engine)                                 -> rest
    3. before the first ln_1 layer (input features, preprocess), or an ONNX scope of preprocess, ln_*, mlp*,
       the in_project Linear or to_out                                                       -> rest
    4. scope in_project_slice                                                                  -> slice
    5. scoped, and an input or output carries the point axis (N, or N x heads when flattened) -> slice
       (in_project split, softmax over slices, sum_n w normalise, w^T f, de-slice)
    6. scoped, no point axis                                                                   -> token_attn (rest:
       to_qkv, the attention among the slice tokens, the division of w^T f by sum_n w + eps)
    7. no scope                                                                                -> undecided (rest)"""
    sc = _scopes(layer)
    dims = [t["Dimensions"] for t in layer.get("Inputs", []) + layer.get("Outputs", [])]
    if re.match(r"/transolver_(slice|deslice)", name):
        return "plugin"
    if not layer.get("Inputs") and ms == 0.0:
        return "rest"
    if before_ln1 or any(REST_SCOPE.search(s) for s in sc):
        return "rest"
    if any("/in_project_slice" in s for s in sc):
        return "slice"
    if sc and any(m in d for d in dims for m in marks):
        return "slice"
    if sc:
        return "token_attn"
    return "undecided"


def split(stem: str) -> dict:
    """GPU time of one profile (``<stem>_profile.json`` and ``<stem>_layers.json`` of ``measure.py profile``) split
    into the slice steps and the rest. N is the first profiled layer's first input ([1, N, C]); the head count
    comes from the in_project split ([1, N, 2, H, D])."""
    prof = json.loads(Path(stem + "_profile.json").read_text())[1:]
    lay = {x["Name"]: x for x in json.loads(Path(stem + "_layers.json").read_text())["Layers"]}
    n = int(lay[prof[0]["name"]]["Inputs"][0]["Dimensions"][1])
    heads = next((int(t["Dimensions"][3]) for x in lay.values() for t in x.get("Inputs", [])
                  if len(t["Dimensions"]) == 5 and t["Dimensions"][1] == n and t["Dimensions"][2] == 2), None)  # fmt: skip
    marks = {n} | ({n * heads} if heads else set())
    acc = dict.fromkeys(("plugin", "slice", "rest", "token_attn", "undecided"), 0.0)
    undecided, seen_ln1 = [], False
    for p in prof:
        x = lay.get(p["name"], {})
        seen_ln1 |= any("/ln_1" in s for s in _scopes(x))
        cls = classify(p["name"], p["averageMs"], x, marks, not seen_ln1)
        acc[cls] += p["averageMs"]
        if cls == "undecided":
            undecided.append({"name": p["name"], "ms": p["averageMs"]})
    slice_ms = acc["plugin"] + acc["slice"]
    rest_ms = acc["rest"] + acc["token_attn"] + acc["undecided"]
    return {"N": n, "heads": heads, "slice_ms": slice_ms, "plugin_ms": acc["plugin"], "rest_ms": rest_ms,
            "token_attn_ms": acc["token_attn"], "undecided_ms": acc["undecided"], "total_ms": slice_ms + rest_ms,
            "share": slice_ms / (slice_ms + rest_ms), "undecided": undecided}  # fmt: skip


def shares(out: Path, stems: list[str]) -> dict:
    res = {}
    for stem in stems:
        r = res[Path(stem).name] = split(stem)
        print(f"{Path(stem).name:26s} N {r['N']:7d}  slice steps {r['slice_ms']:8.2f} ms  rest {r['rest_ms']:8.2f} ms"
              f"  share {100 * r['share']:5.1f} %  undecided {len(r['undecided'])}")  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("energy")
    e.add_argument("--run", action="append", required=True, metavar="RUN_DIR=EXPORT_DIR")
    e.add_argument("--v1", type=Path, default=None, help="the session's kernel-test log")
    e.add_argument("--join", type=Path, nargs="*", default=[])
    e.add_argument(
        "--mode-id", type=int, required=True, help="nvpmodel mode ID every run must be in"
    )
    e.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("shares")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("stems", nargs="+")
    a = ap.parse_args()
    if a.cmd == "energy":
        write_energy(energy(a.run, a.v1, a.join, a.mode_id), a.out)
    else:
        shares(a.out, a.stems)


if __name__ == "__main__":
    main()
