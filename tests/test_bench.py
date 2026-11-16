# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""Host tests of bench/: the readings and reports on synthetic records (the device steps run on the Jetson)."""

import json
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

BENCH = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(BENCH))

import check_large  # noqa: E402
import export as bench_export  # noqa: E402
import fs_compare  # noqa: E402
import measure  # noqa: E402
import monitor  # noqa: E402
import orin  # noqa: E402
import report  # noqa: E402

TRTEXEC_LOG = """
[I] Created execution context with device memory size: 135.25 MiB
[I] Throughput: 8.61 qps
[I] Latency: min = 115.9 ms, max = 117.0 ms, mean = 116.3 ms, median = 116.2 ms, percentile(90%) = 116.8 ms
[I] GPU Compute Time: min = 115.8 ms, max = 116.9 ms, mean = 116.2 ms, median = 116.1 ms, percentile(90%) = 116.7 ms, percentile(95%) = 116.8 ms, percentile(99%) = 116.9 ms
"""  # noqa: E501


# ---------------------------------------------------------------- orin.py -------------------------------------------
def test_parse_trtexec_and_build_stats():
    r = orin.parse_trtexec(TRTEXEC_LOG)
    assert r["qps"] == 8.61 and r["gpu_median_ms"] == 116.1 and r["gpu_p95_ms"] == 116.8
    assert r["latency_median_ms"] == 116.2 and r["context_mem_mib"] == 135.25
    assert np.isnan(orin.parse_trtexec("nothing")["qps"])
    b = orin.build_stats("Total Activation Memory: 1024 bytes\nTotal Weights Memory: 7 bytes")
    assert b == {"activation_bytes": 1024, "weights_bytes": 7, "scratch_bytes": None}


def test_tegrastats_line():
    rails, temps = orin.parse_tegrastats_line(
        "RAM 3000/7620MB cpu@45.5C gpu@44.1C VDD_IN 5048mW/4800mW VDD_CPU_GPU_CV 1200mW/1100mW"
    )
    assert rails == {"VDD_IN": 5048, "VDD_CPU_GPU_CV": 1200}
    assert temps == {"cpu": 45.5, "gpu": 44.1}


def test_oc_counts(tmp_path):
    (tmp_path / "hwmon0").mkdir()
    (tmp_path / "hwmon0" / "name").write_text("ina3221\n")
    d = tmp_path / "hwmon1"
    d.mkdir()
    (d / "name").write_text("soctherm_oc\n")
    for k, v in (("oc1", 0), ("oc3", 7628)):
        (d / f"{k}_event_cnt").write_text(f"{v}\n")
    c = orin.oc_counts(str(tmp_path))
    assert c == {"oc1": 0, "oc3": 7628}
    assert orin.oc_delta(c, {"oc1": 0, "oc3": 7630}) == 2
    assert orin.oc_counts(str(tmp_path / "none")) == {}


CONF = """< POWER_MODEL ID=0 NAME=15W >
GPU MAX_FREQ 612000000
TPC_POWER_GATING TPC_PG_MASK 0
FBP_POWER_GATING FBP_PG_MASK 0
< POWER_MODEL ID=2 NAME=MAXN_SUPER >
GPU MAX_FREQ -1
"""


def _sysfs(tmp_path, mode, max_freq, tpc="0"):
    (tmp_path / "conf").write_text(CONF)
    (tmp_path / "status").write_text(f"pmode:{mode:04d}\n")
    dev, gpu = tmp_path / "devfreq", tmp_path / "gpu"
    dev.mkdir(exist_ok=True)
    gpu.mkdir(exist_ok=True)
    (dev / "max_freq").write_text(f"{max_freq}\n")
    (gpu / "tpc_pg_mask").write_text(f"{tpc}\n")
    (gpu / "fbp_pg_mask").write_text("0\n")
    return dict(
        conf=str(tmp_path / "conf"), status=str(tmp_path / "status"), devfreq=str(dev), gpu=str(gpu)
    )


def test_power_state(tmp_path):
    ps = orin.power_state(**_sysfs(tmp_path, 0, 612000000), service_failed=False)
    assert ps["mode"] == 0 and ps["applied"] and not ps["mismatch"]
    # the mode is named but its clock cap is not in force (a failed nvpmodel service at boot)
    ps = orin.power_state(**_sysfs(tmp_path, 0, 1020000000), service_failed=False)
    assert not ps["applied"] and "gpu_max_freq" in ps["mismatch"][0]
    assert not orin.power_state(**_sysfs(tmp_path, 0, 612000000, tpc="1"), service_failed=False)[
        "applied"
    ]
    assert not orin.power_state(**_sysfs(tmp_path, 0, 612000000), service_failed=True)["applied"]
    # MAXN_SUPER's MAX_FREQ -1 can never be met
    assert not orin.power_state(**_sysfs(tmp_path, 2, 1020000000), service_failed=False)["applied"]


# ---------------------------------------------------------------- measure.py ----------------------------------------
STATIC = {"config": "six_fus_st_n100", "inputs": {"x": [1, 100, 8], "pos": [1, 100, 2]},
          "files": {"x": "six_n100_x.bin", "pos": "six_n100_pos.bin"}, "profile": None}  # fmt: skip


def test_build_and_run_args(tmp_path):
    assert measure.build_args(STATIC) == ["--stronglyTyped"]
    assert measure.run_args(STATIC, tmp_path) == [
        f"--loadInputs=x:{tmp_path / 'six_n100_x.bin'},pos:{tmp_path / 'six_n100_pos.bin'}"
    ]
    prof = {
        k: {"x": [1, n, 8], "pos": [1, n, 2]} for k, n in (("min", 50), ("opt", 100), ("max", 200))
    }
    dyn = dict(STATIC, profile=prof)
    assert measure.build_args(dyn) == ["--stronglyTyped", "--minShapes=x:1x50x8,pos:1x50x2",
                                       "--optShapes=x:1x100x8,pos:1x100x2", "--maxShapes=x:1x200x8,pos:1x200x2"]  # fmt: skip
    assert measure.run_args(dyn, tmp_path)[0] == "--shapes=x:1x100x8,pos:1x100x2"


def test_verification_rule(tmp_path):
    ref = np.linspace(1, 2, 1000)
    assert measure.compare(ref * (1 + 1e-3), ref)["valid"] is True
    assert measure.compare(ref * 1.02, ref)["valid"] is False
    bad = ref.copy()
    bad[3] = np.inf
    v = measure.compare(bad, ref)
    assert v["valid"] is False and v["nonfinite"] == 1
    assert measure.compare(ref[:10], ref)["ok"] is False
    js = tmp_path / "o.json"
    js.write_text('[{"name": "y", "values": [1.0, nan, -inf, 2]}]')
    got = measure.read_trtexec_output(js)
    assert np.isnan(got[1]) and got[2] == -np.inf and got[3] == 2


def test_v1_shapes(tmp_path):
    rows = [{"config": "a", "v1": ["recompute", 100, 64, 8]}, {"config": "b", "v1": None},
            {"config": "c", "v1": ["recompute", 100, 64, 8]}, {"config": "d", "v1": ["store", 100, 64, 8]}]  # fmt: skip
    (tmp_path / "manifest.json").write_text(json.dumps({"rows": rows}))
    assert measure.v1_shapes([tmp_path]) == ["recompute:100:64:8", "store:100:64:8"]


# ---------------------------------------------------------------- report.py -----------------------------------------
V1_LOG = """-- recompute N 100 G 64 dh 8 12:00:00 [15W]
tok rel_l2 2.1e-04
PASS: largest rel_l2 2.9e-04, time 1.0 ms
exit 0
-- recompute N 200 G 64 dh 8 12:00:01 [15W]
PASS: largest rel_l2 2.9e-04
exit 3
-- store N 100 G 64 dh 8 12:00:02 [15W]
FAIL: largest rel_l2 2.0e-03
exit 3
-- recompute N 1000000 G 64 dh 8 12:00:03 [15W]
exit 137
"""


def test_v1_records(tmp_path):
    p = tmp_path / "v1.log"
    p.write_text(V1_LOG)
    v = report.v1_records(p)
    assert v[("recompute", 100, 64, 8)] == {"pass": True, "rel_l2": 2.9e-4}
    assert v[("recompute", 200, 64, 8)]["pass"] is False  # PASS line but exit 3: they disagree
    assert v[("store", 100, 64, 8)]["pass"] is False
    assert ("recompute", 1000000, 64, 8) not in v  # killed: no result line, no record


def test_counted_rows_without_reference_only_when_the_export_has_none():
    assert report.counted({"valid": True}, True)
    assert not report.counted({"valid": False}, True)
    assert not report.counted({"valid": True, "throttled": True}, True)
    assert not report.counted({"valid": True, "oc_events": 2}, True)
    assert not report.counted({"error": "x"}, False)
    assert report.counted({"valid": None}, False)  # no reference (10^6 points): unverified, counted
    assert not report.counted(
        {"valid": None}, True
    )  # a reference whose check did not run: not counted


def _row(cfg, b, k, J, ms=10.0, ctx=50.0, **kw):
    return {"round": k, "config": cfg, "engine": f"{cfg}_b{b}", "N": 100, "energy_mj_total": 1e3 * J,
            "gpu_median_ms": ms, "power_w": 5.0, "context_mem_mib": ctx, "valid": True, "throttled": False,
            "oc_events": 0, "window_s": 12.0, **kw}  # fmt: skip


def test_cost_is_median_of_build_medians():
    rows = [
        _row("c", b, k, J)
        for b, Js in enumerate(([1, 2, 9], [3, 3, 3], [4, 5, 6]))
        for k, J in enumerate(Js)
    ]
    c = report.cost(rows)
    assert c["builds"]["c_b0"]["J"] == 2 and c["builds"]["c_b2"]["J"] == 5
    assert c["J"] == 3 and c["J_range"] == [2, 5]
    assert report.cost([]) is None


MAN_ROW = {"size": "six", "shape": "st", "N": 100, "inputs": {"x": [1, 100, 8]}, "dtypes": {"x": "float16"},
           "files": {"x": "x.bin"}, "ref": "ref.bin", "profile": None, "io_bytes": 2 * 2**20,
           "weights_bytes": 3 * 2**20, "net": {"layers": 2, "heads": 8, "dim_head": 8, "slices": 64}}  # fmt: skip


def _session(tmp_path, *, mode=0, held=True, std_J=(4.0, 4.1, 4.2), fus_J=(1.0, 1.01, 1.02), fus_valid=True,
             throttle=False, fus_plugins=4, v1=True, name="s"):  # fmt: skip
    """One export dir and one run dir: a standard / fused pair, 3 builds x 3 rounds each."""
    ex = tmp_path / "onnx"
    ex.mkdir(parents=True, exist_ok=True)
    rows = [dict(MAN_ROW, config="six_std_st_n100", form="standard", onnx="s.onnx", onnx_sha256="S",
                 ones_bytes=2**20, plugins=0, pair=None, v1=None),
            dict(MAN_ROW, config="six_fus_st_n100", form="fused", onnx="f.onnx", onnx_sha256="F", ones_bytes=0,
                 plugins=4, pair="six_std_st_n100", v1=["recompute", 100, 64, 8])]  # fmt: skip
    (ex / "manifest.json").write_text(json.dumps({"rows": rows}))
    rd = tmp_path / "runs" / name
    rd.mkdir(parents=True)
    run = {"only": "^six_", "power_state": {"mode": mode, "applied": True}, "mode_held": held, "builds": {},
           "verify": {}, "rows": [], "phases": []}  # fmt: skip
    for cfg, sha, Js, ctx, valid, plug in (("six_std_st_n100", "S", std_J, 100.0, True, 0),
                                           ("six_fus_st_n100", "F", fus_J, 20.0, fus_valid, fus_plugins)):  # fmt: skip
        for b, J in enumerate(Js):
            eng = f"{cfg}_b{b}.engine"
            run["builds"][eng] = {
                "ok": True,
                "config": cfg,
                "onnx_sha256": sha,
                "plugins": ["p"] * plug,
            }
            run["verify"][eng] = {"ok": True, "valid": valid}
            for k in range(3):
                r = _row(cfg, b, k, J + 0.001 * k, ctx=ctx + b, valid=valid)
                if throttle and k == 0:
                    r |= {"throttled": True, "oc_events": 1, "energy_mj_total": 1.0}
                run["rows"].append(r)
    (rd / "measure.json").write_text(json.dumps(run))
    (rd.parent / f"{name}.log").write_text("...\nEXIT 0 now\n")
    log = tmp_path / "v1.log"
    log.write_text(V1_LOG if v1 else "")
    return f"{rd}={ex}", log


def test_energy_report_pair(tmp_path):
    spec, log = _session(tmp_path, throttle=True)
    rep = report.energy([spec], log, [], 0)
    s, f = rep["configs"]["six_std_st_n100"], rep["configs"]["six_fus_st_n100"]
    # per build the median of the two counted rounds (the throttled round 0 is out), then the median of builds
    assert s["J"] == pytest.approx(4.1015) and s["J_range"] == pytest.approx([4.0015, 4.2015])
    # engine memory: median context + I/O + weights - the column of ones (1 MiB)
    assert s["engine_mib"] == pytest.approx(101 + 2 + 3 - 1) and s[
        "engine_mib_range"
    ] == pytest.approx([104, 106])
    assert f["engine_mib"] == pytest.approx(21 + 5)
    p = rep["pairs"]["six_fus_st_n100|six_std_st_n100"]
    assert p["J_ratio"] == pytest.approx(s["J"] / f["J"]) and p["this_below_energy"] is True
    assert p["bound"] == pytest.approx(1 - f["J"] / s["J"])
    lo, hi = 1 - f["J_range"][1] / s["J_range"][0], 1 - f["J_range"][0] / s["J_range"][1]
    assert p["bound_range"] == pytest.approx([lo, hi])
    assert p["this_below_engine_mib"] is True
    assert rep["unverified"] == []
    t = report.tables(rep)
    assert "| six | 100 | st |" in t and "Peak memory" in t


def test_energy_report_refuses_and_withholds(tmp_path):
    spec, log = _session(tmp_path / "a", mode=1)
    with pytest.raises(SystemExit, match="mode 1"):
        report.energy([spec], log, [], 0)
    spec, log = _session(tmp_path / "b", held=False)
    with pytest.raises(SystemExit):
        report.energy([spec], log, [], 0)
    spec, log = _session(tmp_path / "c", fus_valid=False)
    f = report.energy([spec], log, [], 0)["configs"]["six_fus_st_n100"]
    assert "J" not in f and f["verification"] == "FAIL"
    spec, log = _session(tmp_path / "d", v1=False)
    f = report.energy([spec], log, [], 0)["configs"]["six_fus_st_n100"]
    assert "J" not in f and f["no_number"] == "no kernel test at this shape"
    spec, log = _session(tmp_path / "e", fus_plugins=3)
    f = report.energy([spec], log, [], 0)["configs"]["six_fus_st_n100"]
    assert "J" not in f and f["no_number"] == "plugin layers not as exported"
    # every fused build ran out of memory: no engine, no rows; the reason is the build error
    spec, log = _session(tmp_path / "f")
    rd = Path(spec.split("=")[0])
    run = json.loads((rd / "measure.json").read_text())
    for k, b in run["builds"].items():
        if "_fus_" in k:
            b |= {"ok": False, "plugins": [], "error": "Error Code 2: out of memory"}
    run["rows"] = [r for r in run["rows"] if "_fus_" not in r["config"]]
    run["verify"] = {k: v for k, v in run["verify"].items() if "_fus_" not in k}
    (rd / "measure.json").write_text(json.dumps(run))
    rep = report.energy([spec], log, [], 0)
    f = rep["configs"]["six_fus_st_n100"]
    assert f["no_number"].startswith("every build failed") and "out of memory" in f["no_number"]
    assert "every build failed" in report.tables(rep)


def test_energy_report_unverified_rows(tmp_path):
    spec, log = _session(tmp_path)
    ex = Path(spec.split("=")[1])
    man = json.loads((ex / "manifest.json").read_text())
    man["rows"][0]["ref"] = None  # the standard row has no reference
    (ex / "manifest.json").write_text(json.dumps(man))
    rd = Path(spec.split("=")[0])
    run = json.loads((rd / "measure.json").read_text())
    for r in run["rows"]:
        r["valid"] = (
            None  # nothing was verified: the fused row has a reference, the standard row none
        )
    run["verify"] = {}
    (rd / "measure.json").write_text(json.dumps(run))
    rep = report.energy([spec], log, [], 0)
    assert "J" in rep["configs"]["six_std_st_n100"] and rep["unverified"] == ["six_std_st_n100"]
    assert "J" not in rep["configs"]["six_fus_st_n100"]


def test_energy_report_killed_run(tmp_path):
    spec, log = _session(tmp_path)
    rd = Path(spec.split("=")[0])
    run = json.loads((rd / "measure.json").read_text())
    run.pop("mode_held")
    (rd / "measure.json").write_text(json.dumps(run))
    (rd.parent / "s.log").write_text("EXIT 137 now\n")
    rep = report.energy([spec], log, [], 0)
    assert all("J" not in c for c in rep["configs"].values())
    assert rep["runs"][str(rd)]["status"] == "killed (OOM?)" and "partial" in rep["runs"][str(rd)]


def test_energy_report_refuses_a_config_in_two_runs(tmp_path):
    spec, log = _session(tmp_path, name="s1")
    spec2, _ = _session(tmp_path, name="s2")
    with pytest.raises(SystemExit, match="two run dirs"):
        report.energy([spec, spec2], log, [], 0)


def _layer(name, scopes, dims_in, dims_out=()):
    md = "".join(f"[ONNX Layer: {s}]" for s in scopes)
    return {"Name": name, "Metadata": md, "Inputs": [{"Dimensions": d} for d in dims_in],
            "Outputs": [{"Dimensions": d} for d in dims_out]}  # fmt: skip


def test_shares_split(tmp_path):
    N, H = 1000, 8
    layers = [
        _layer("pre", ["/preprocess/Linear"], [[1, N, 8]]),
        _layer("ln", ["/blocks.0/ln_1/LayerNorm"], [[1, N, 64]]),
        _layer("inproj", ["/blocks.0/attn/in_project/MatMul"], [[1, N, 64]]),
        _layer("split", ["/blocks.0/attn/Reshape"], [[1, N, 2, H, 8]]),
        _layer("logits", ["/blocks.0/attn/in_project_slice/MatMul"], [[1, H, N, 8]]),
        _layer("tokattn", ["/blocks.0/attn/to_qkv/MatMul"], [[1, H, 64, 8]]),
        _layer("noscope", [], [[1, 4]]),
        _layer("/transolver_slice_0", [], [[1, N, 128]]),
    ]
    ms = (1, 1, 2, 3, 4, 5, 6, 7)
    prof = [{"count": 1}] + [{"name": x["Name"], "averageMs": t} for x, t in zip(layers, ms)]
    (tmp_path / "e_profile.json").write_text(json.dumps(prof))
    (tmp_path / "e_layers.json").write_text(json.dumps({"Layers": layers}))
    r = report.split(str(tmp_path / "e"))
    assert r["N"] == N and r["heads"] == H
    assert r["slice_ms"] == 3 + 4 + 7 and r["plugin_ms"] == 7
    assert r["token_attn_ms"] == 5 and r["undecided_ms"] == 6
    assert r["rest_ms"] == 1 + 1 + 2 + 5 + 6 and r["share"] == pytest.approx(14 / 29)


# ---------------------------------------------------------------- monitor.py ----------------------------------------
def test_windows_pair_with_the_last_attempt():
    run = {"phases": [{"t": 1, "phase": "r0_e_b0_start"}, {"t": 12, "phase": "r0_e_b0_end"},
                      {"t": 13, "phase": "r0_e_b0_start"}, {"t": 25, "phase": "r0_e_b0_end"}],
           "rows": [{"round": 0, "engine": "e_b0"}, {"round": 1, "engine": "e_b0", "error": "x"}]}  # fmt: skip
    (w,) = monitor.windows_of(run)
    assert (w["t_start"], w["t_end"], w["attempts"]) == (13, 25, 2)
    run["rows"].append({"round": 2, "engine": "e_b0"})
    with pytest.raises(SystemExit):
        monitor.windows_of(run)


def test_join(tmp_path):
    mon = tmp_path / "mon"
    mon.mkdir()
    (mon / "static_start.json").write_text(json.dumps({"gpu": {"max_freq": "612000000"}}))
    with open(mon / "clocks.csv", "w") as f:
        f.write(",".join(monitor.CLOCK_COLS) + "\n")
        for t in np.arange(100, 130, 0.5):
            gpu = 306000000 if abs(t - 110) < 0.01 else 612000000
            f.write(f"{t:.3f},{gpu},2133000000,1000,1000,5000000,100,0\n")
    with open(mon / "procs.csv", "w") as f:
        f.write(",".join(monitor.PROC_COLS) + "\n")
        for t, anon in ((101, 300 * 1024), (106, 420 * 1024), (111, 410 * 1024), (125, 999 * 1024)):
            pid = 7 if t < 120 else 8
            f.write(f"{t},{pid},55,0,0,{anon},0,0,0,,\n")
    (mon / "procs_meta.jsonl").write_text(
        json.dumps({"pid": 7, "starttime": 55, "t_first": 101, "t_read": 101.5, "cmdline": "trtexec",
                    "cuda_module_loading": "LAZY", "ld_preload": "lib.so"}) + "\n"
    )  # fmt: skip
    rd = tmp_path / "runs" / "r"
    rd.mkdir(parents=True)
    run = {"phases": [{"t": 100.6, "phase": "r0_c_b0_start"}, {"t": 112.8, "phase": "r0_c_b0_end"}],
           "rows": [_row("c", 0, 0, 1.0, window_s=12.2)], "mode_held": True}  # fmt: skip
    (rd / "measure.json").write_text(json.dumps(run))
    summ = monitor.join([mon], [rd], tmp_path / "join")
    e = summ["engines"]["runs/r/c"]
    # energy window [104.6, 111.8]: 14 samples at 0.5 s, one of them at 306 MHz
    assert e["windows"] == 1 and e["emc_mhz_samples"] == {"2133": 14}
    assert e["gpu_mhz_samples"] == {"306": 1, "612": 13} and e["every_window_gpu_at_max"] is False
    assert e["rssanon_max_mib"] == [420, 420]  # the later process (pid 8) is not this window's
    win, _ = report.load_joins([tmp_path / "join"])
    assert float(win["c"][0]["rssanon_max_mib"]) == 420


# ---------------------------------------------------------------- check_large.py ------------------------------------
def test_check_large_report(tmp_path):
    refs, outs = tmp_path / "refs", tmp_path / "outs"
    refs.mkdir()
    outs.mkdir()
    ref = np.linspace(1, 2, 400).astype(np.float32)
    ref.tofile(refs / "ref_six_n1000000.bin")
    sha = check_large.sha256(refs / "ref_six_n1000000.bin")
    cfgs = {c: {"N": 1000000, "ref": "ref_six_n1000000.bin", "ref_sha256": sha}
            for c in ("six_std_st_n1000000", "six_fus_st_n1000000")}  # fmt: skip
    (refs / "references.json").write_text(json.dumps({"configs": cfgs}))

    def out(name, y):
        vals = ", ".join("nan" if np.isnan(v) else repr(float(v)) for v in y)
        (outs / f"{name}.json").write_text(f'[{{"name": "y", "values": [{vals}]}}]')

    cfgs["el_fus_st_n1000000"] = dict(cfgs["six_std_st_n1000000"])
    cfgs["af_std_st_n1000000"] = dict(cfgs["six_std_st_n1000000"])
    (refs / "references.json").write_text(json.dumps({"configs": cfgs}))
    builds = {c: [f"{c}_b{b}" for b in range(3)] for c in cfgs}
    builds["af_std_st_n1000000"] = []  # every build failed: no engine
    (outs / "expected.json").write_text(json.dumps({"run": "r", "builds": builds}))
    for b in range(3):
        out(f"six_std_st_n1000000_b{b}", ref * (1 + 1e-3))
        out(f"six_fus_st_n1000000_b{b}", ref * (1 + 2e-3) if b < 2 else np.r_[np.nan, ref[1:]])
        if b < 2:  # build 2's engine gave no output (it did not load)
            out(f"el_fus_st_n1000000_b{b}", ref * (1 + 1e-3))
    doc = check_large.report(refs, [outs], tmp_path / "c.json")
    c = doc["configs"]
    assert c["six_std_st_n1000000"]["state"] == "verified" and c["six_std_st_n1000000"]["verified"]
    assert c["six_fus_st_n1000000"]["state"] == "failed"  # one build has a non-finite output
    assert c["el_fus_st_n1000000"]["state"] == "undetermined (no output: el_fus_st_n1000000_b2)"
    assert not c["el_fus_st_n1000000"]["verified"]
    assert c["af_std_st_n1000000"]["state"] == "undetermined (no engine was built)"
    pair = doc["fused_vs_standard"]["six_fus_st_n1000000"]
    assert pair["rel_l2_fused_vs_standard_range"] is not None
    (outs / "expected.json").unlink()
    with pytest.raises(SystemExit, match="expected.json"):
        check_large.report(refs, [outs], tmp_path / "c2.json")


# ---------------------------------------------------------------- fs_compare.py -------------------------------------
def _fs_row(side, mode, name, k, J, ms=5.0, **kw):
    r = {"round": k, "side": side, "mode": mode, "config": name, "shape": [32186, 8, 32, 32, 8],
         "energy_mj_total": 1e3 * J, "median_ms": ms, "power_w": 6.0, "vdd_samples": 85,
         "finite_first_output": True, "predictions": 100, "torch_max_allocated_mib": 10.0,
         "gpu_mhz": [612, 612], "emc_mhz": [2133, 2133],
         "versions": {"flashslice_commit": fs_compare.FS_COMMIT, "flashslice_dirty": False}}  # fmt: skip
    if mode == "graph":
        r |= {"graph_vs_eager": {"pass": True}, "graph_kernels_match": True, "event_ms": ms}
    return r | kw


def test_flashslice_cells_and_compare():
    n = "car_af_n32186"
    rows = []
    for k in range(3):
        rows += [_fs_row("ours", "eager", n, k, 0.20 + 0.001 * k), _fs_row("fs_bf16", "eager", n, k, 0.25 + 0.001 * k),
                 _fs_row("ours", "graph", n, k, 0.19 + 0.001 * k), _fs_row("fs_bf16", "graph", n, k, 0.21 + 0.001 * k),
                 _fs_row("fs_ieee", "graph", n, k, 0.5, graph_vs_eager={"pass": False})]  # fmt: skip
    ver = {(s, n): {"gate_pass": True} for s in ("ours", "fs_bf16", "fs_ieee")}
    res = fs_compare.cells([{"rows": rows}], ver)
    assert res[f"ours/graph/{n}"]["J"] == pytest.approx(0.191)
    assert "J" not in res[f"fs_ieee/graph/{n}"]  # the replay did not match eager: no window counts
    cmp = fs_compare.compare(res)
    p = cmp[f"fs_bf16/graph/{n}"]
    assert p["J_ratio_fs_over_ours"] == pytest.approx(0.211 / 0.191) and p["ours_below"] is True
    assert p["graph_saving_of_eager_J"] == pytest.approx(1 - 0.211 / 0.251)
    # fs_ieee passed its gate but has no graph number (its replay did not match): the row stays eager
    assert "| 8 layers, 8 x 32, 32 slices | 32,186 | eager, graph incomplete |" in fs_compare.table(
        res
    )
    ver[("fs_bf16", n)] = {"gate_pass": False, "status": "ok"}
    assert "no_number" in fs_compare.cells([{"rows": rows}], ver)[f"fs_bf16/eager/{n}"]


# ---------------------------------------------------------------- export.py -----------------------------------------
def test_initialiser_and_ones_bytes(tmp_path):
    ones = numpy_helper.from_array(np.ones((1, 2, 100, 1), np.float32), "ones")
    w = numpy_helper.from_array(np.zeros((4, 4), np.float16), "w")
    dead = numpy_helper.from_array(np.zeros((1000,), np.float32), "dead")
    nodes = [helper.make_node("Identity", ["w"], ["w2"]), helper.make_node("MatMul", ["x", "w2"], ["a"]),
             helper.make_node("Mul", ["a", "ones"], ["y"])]  # fmt: skip
    g = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [4, 4])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)], [ones, w, dead])  # fmt: skip
    p = tmp_path / "m.onnx"
    onnx.save(helper.make_model(g), str(p))
    assert (
        bench_export.initialiser_bytes(p) == 800 + 32
    )  # the dead initialiser is not counted, w once
    assert bench_export.ones_bytes(p, 100) == 800 and bench_export.ones_bytes(p, 7) == 0


def test_export_static_six(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    sys.path.insert(0, str(BENCH.parent / "python"))
    import official_code

    try:
        src = official_code.source_dir(tmp_path / "official_75e0f67")
    except official_code.OfficialCodeUnavailable as e:
        pytest.skip(str(e))
    monkeypatch.setenv(official_code.ENV, str(src))
    bench_export.static("six", tmp_path / "six", (2000,))
    man = json.loads((tmp_path / "six" / "manifest.json").read_text())
    rows = {r["config"]: r for r in man["rows"]}
    s, f = rows["six_std_st_n2000"], rows["six_fus_st_n2000"]
    assert s["net"] == {
        "dim": 64,
        "layers": 6,
        "heads": 8,
        "dim_head": 8,
        "slices": 64,
        "out_dim": 4,
    }
    assert s["ones_bytes"] == 8 * 2000 * 6 * 4 and f["ones_bytes"] == 0
    assert f["pair"] == s["config"] and f["plugins"] == 12 and f["v1"] == ["recompute", 2000, 64, 8]
    assert s["inputs"] == {"x": [1, 2000, 8], "pos": [1, 2000, 2]}
    assert s["dtypes"] == {"x": "float16", "pos": "float32"}
    assert s["io_bytes"] == 2000 * 8 * 2 + 2000 * 2 * 4 + 2000 * 4 * 2
    ref = np.fromfile(tmp_path / "six" / s["ref"], np.float32)
    assert ref.size == 2000 * 4 and np.isfinite(ref).all()
    assert s["onnx_sha256"] == bench_export.sha256(tmp_path / "six" / s["onnx"])


# ---------------------------------------------------------------- measure.py -> report.py, stand-in trtexec ---------
FAKE_TRTEXEC = r"""#!/bin/bash
# a stand-in for trtexec: a build writes an engine file, a layer dump (two plugin layers for a fused graph) and the
# build log's memory line; --exportOutput copies $FAKE_OUT; a timed run prints the lines measure.py reads
for a in "$@"; do
  case $a in
    --onnx=*) onnx=${a#--onnx=} ;;
    --saveEngine=*) eng=${a#--saveEngine=} ;;
    --exportLayerInfo=*) lay=${a#--exportLayerInfo=} ;;
    --exportOutput=*) out=${a#--exportOutput=} ;;
    --loadEngine=*) load=${a#--loadEngine=} ;;
  esac
done
if [ -n "${eng:-}" ]; then
  echo engine > "$eng"
  p=""
  if [[ $onnx == *f.onnx ]]; then
    q='{"LayerType": "PluginV3", "PluginType": "TransolverSliceAgg", "PluginVersion": "1"},'; p="$q$q"
  fi
  echo "{\"Layers\": [$p {\"LayerType\": \"MatMul\"}]}" > "$lay"
  echo "Total Activation Memory: 1024 bytes"; exit 0
fi
if [ -n "${out:-}" ]; then cp "$FAKE_OUT" "$out"; exit 0; fi
if [[ $load == *fus* ]]; then ms=2.5; qps=400; else ms=10.0; qps=100; fi
echo "[I] Created execution context with device memory size: 20.5 MiB"
echo "[I] Throughput: $qps qps"
echo "[I] GPU Compute Time: min = $ms ms, max = $ms ms, mean = $ms ms, median = $ms ms, percentile(90%) = $ms ms, percentile(95%) = $ms ms"
"""  # noqa: E501


class FakeTegrastats:
    samples: list = []

    def start(self):
        pass

    def stop(self):
        pass

    def mean_w(self, rail, t0, t1):
        return 5.0

    def window(self, t0, t1):
        return {}


def test_measure_run_and_report_with_a_stand_in_trtexec(tmp_path, monkeypatch):
    import os

    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "trtexec").write_text(FAKE_TRTEXEC)
    (bindir / "trtexec").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")
    ex = tmp_path / "onnx"
    ex.mkdir()
    ref = np.linspace(1, 2, 8).astype(np.float32)
    ref.tofile(ex / "ref.bin")
    out_json = tmp_path / "out.json"
    out_json.write_text(json.dumps([{"name": "y", "values": [float(v) * 1.001 for v in ref]}]))
    monkeypatch.setenv("FAKE_OUT", str(out_json))
    for f in ("s.onnx", "f.onnx", "x.bin"):
        (ex / f).write_bytes(f.encode())
    rows = [dict(MAN_ROW, config="six_std_st_n100", form="standard", onnx="s.onnx",
                 onnx_sha256=measure.sha256(ex / "s.onnx"), ones_bytes=0, plugins=0, pair=None, v1=None),
            dict(MAN_ROW, config="six_fus_st_n100", form="fused", onnx="f.onnx",
                 onnx_sha256=measure.sha256(ex / "f.onnx"), ones_bytes=0, plugins=2, pair="six_std_st_n100",
                 v1=["recompute", 100, 64, 8])]  # fmt: skip
    (ex / "manifest.json").write_text(json.dumps({"rows": rows}))
    monkeypatch.setattr(orin, "power_state", lambda: {"mode": 0, "applied": True, "mismatch": []})
    monkeypatch.setattr(orin, "Tegrastats", FakeTegrastats)
    monkeypatch.setattr(orin, "oc_counts", lambda: {})
    monkeypatch.setattr(orin, "gpu_freq_mhz", lambda: 612.0)
    monkeypatch.setattr(measure, "IDLE_S", 0)
    rd = tmp_path / "runs" / "r"
    measure.run(ex, rd, rounds=2, seconds=0, only="^six_", builds=2)
    run = json.loads((rd / "measure.json").read_text())
    assert run["mode_held"] is True and len(run["builds"]) == 4 and len(run["rows"]) == 8
    assert all(v["valid"] for v in run["verify"].values())
    assert run["builds"]["six_fus_st_n100_b0.engine"]["plugins"] == ["TransolverSliceAgg v1"] * 2
    assert {r["round"] for r in run["rows"]} == {0, 1} and all(r["cuda_graph"] for r in run["rows"])
    (rd.parent / "r.log").write_text("EXIT 0\n")
    log = tmp_path / "v1.log"
    log.write_text(V1_LOG)
    rep = report.energy([f"{rd}={ex}"], log, [], 0)
    s, f = rep["configs"]["six_std_st_n100"], rep["configs"]["six_fus_st_n100"]
    assert s["J"] == pytest.approx(5.0 / 100) and f["J"] == pytest.approx(5.0 / 400)  # W / qps
    assert s["ms"] == 10.0 and f["ms"] == 2.5 and s["engine_mib"] == pytest.approx(20.5 + 5)
    assert rep["pairs"]["six_fus_st_n100|six_std_st_n100"]["J_ratio"] == pytest.approx(4.0)


def test_energy_report_a_check_that_errored_is_undetermined(tmp_path):
    spec, log = _session(tmp_path)
    rd = Path(spec.split("=")[0])
    run = json.loads((rd / "measure.json").read_text())
    run["verify"]["six_fus_st_n100_b1.engine"] = {
        "ok": False,
        "error": "trtexec exited 1",
    }  # no "valid"
    for r in run["rows"]:
        if r["engine"] == "six_fus_st_n100_b1":
            r["valid"] = None
    (rd / "measure.json").write_text(json.dumps(run))
    f = report.energy([spec], log, [], 0)["configs"]["six_fus_st_n100"]
    assert f["verification"].startswith("undetermined") and "J" not in f
    assert f["no_number"].startswith("verification undetermined")


def _fs_doc(tmp_path, mode=0, applied=True):
    d = tmp_path / "fsrun"
    d.mkdir(parents=True, exist_ok=True)
    ident = {"lib_sha256": "L", "harness_sha256": "H", "device": "Orin"}
    rows = [_fs_row("ours", "eager", "el_n972", k, 0.01) for k in range(3)]
    fs = {
        **ident,
        "rows": rows,
        "mode_held": True,
        "power_state": {"mode": mode, "applied": applied},
    }
    (d / "fs.json").write_text(json.dumps(fs))
    v = tmp_path / "fsver"
    v.mkdir(parents=True, exist_ok=True)
    (v / "verify.json").write_text(json.dumps({**ident, "rows": [{"side": "ours", "config": "el_n972",
                                                                   "gate_pass": True}]}))  # fmt: skip
    import argparse

    return argparse.Namespace(
        run=[str(d)], verify=str(v), mode_id=0, out=str(tmp_path / "fs_report.json")
    )


def test_fs_compare_report_checks_the_mode(tmp_path):
    assert "ours/eager/el_n972" in fs_compare.report(_fs_doc(tmp_path / "a"))["cells"]
    with pytest.raises(SystemExit, match="mode 1"):
        fs_compare.report(_fs_doc(tmp_path / "b", mode=1))
    with pytest.raises(SystemExit, match="applied False"):
        fs_compare.report(_fs_doc(tmp_path / "c", applied=False))


def test_fs_compare_table_uses_eager_when_a_flashslice_capture_failed():
    n = "car_af_n32186"
    rows = []
    for k in range(3):
        rows += [_fs_row("ours", "eager", n, k, 0.20), _fs_row("fs_bf16", "eager", n, k, 0.25),
                 _fs_row("fs_ieee", "eager", n, k, 0.50), _fs_row("ours", "graph", n, k, 0.19),
                 _fs_row("fs_ieee", "graph", n, k, 0.48),
                 {"round": k, "side": "fs_bf16", "mode": "graph", "config": n, "shape": [32186, 8, 32, 32, 8],
                  "error": "capture failed: RuntimeError"}]  # fmt: skip
    ver = {(s, n): {"gate_pass": True} for s in ("ours", "fs_bf16", "fs_ieee")}
    res = fs_compare.cells([{"rows": rows}], ver)
    t = fs_compare.table(res)
    assert "| 32,186 | eager, graph incomplete | 0.2 | 0.25 (1.25) | 0.5 (2.5) |" in t
    ver[("fs_bf16", n)] = {
        "gate_pass": False,
        "status": "ok",
    }  # a mode that fails its gate does not hold it back
    t = fs_compare.table(fs_compare.cells([{"rows": rows}], ver))
    assert "| 32,186 | graph | 0.19 |" in t
