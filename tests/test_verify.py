# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""Host checks of the verification helpers in verify/ (the device steps themselves run on the Jetson)."""

import subprocess
import sys
from pathlib import Path

import numpy as np
from onnx import TensorProto
from onnx.reference import ReferenceEvaluator

from conftest import transolver_graph

VERIFY = Path(__file__).resolve().parents[1] / "verify"
sys.path.insert(0, str(VERIFY))

import make_models  # noqa: E402


def test_to_fp32_is_the_fp16_graph_in_fp32():
    m16 = transolver_graph(N=37, H=2, G=16, layers=2, dtype=np.float16)
    m32 = make_models._to_fp32(m16)
    assert all(t.data_type != TensorProto.FLOAT16 for t in m32.graph.initializer)
    assert m32.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    z = (0.5 * np.random.default_rng(0).standard_normal((1, 37, 16))).astype(np.float16)
    (y32,) = ReferenceEvaluator(m32).run(None, {"z": z.astype(np.float32)})
    (y16,) = ReferenceEvaluator(m16).run(None, {"z": z})
    assert y32.dtype == np.float32
    err = np.linalg.norm(y16.astype(np.float64) - y32) / np.linalg.norm(y32)
    assert 0 < err < 1e-2, err
    # the source graph is left as it was
    assert m16.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT16


def test_cases_table_is_consistent():
    assert len(set(make_models.CASES)) == len(make_models.CASES)
    for _, (variant, kw, n) in make_models.OFFICIAL.items():
        assert variant in ("shapenet-car", "airfrans", "irregular") and n > 0
        assert kw["n_hidden"] % kw["n_head"] == 0


def _compare(tmp_path, y, ref, tol="1e-2"):
    np.save(tmp_path / "y.npy", y)
    np.save(tmp_path / "r.npy", ref)
    res = tmp_path / "res.tsv"
    p = subprocess.run(
        [sys.executable, str(VERIFY / "compare.py"), "lab", str(tmp_path / "y.npy")]
        + [str(tmp_path / "r.npy"), tol, str(res)],
        capture_output=True,
        text=True,
    )
    return p.returncode, res.read_text().splitlines()[-1].split("\t")


def test_compare_pass_fail_and_nonfinite(tmp_path):
    ref = np.linspace(1, 2, 12, dtype=np.float32).reshape(1, 3, 4)
    rc, row = _compare(tmp_path, (ref * (1 + 1e-3)).astype(np.float16), ref)
    assert rc == 0 and row[1] == "PASS"
    rc, row = _compare(tmp_path, (ref * 1.1).astype(np.float16), ref)
    assert rc == 1 and row[1] == "FAIL"
    bad = ref.astype(np.float16)
    bad[0, 0, 0] = np.inf
    rc, row = _compare(tmp_path, bad, ref, tol="1e9")
    assert rc == 1 and row[1] == "FAIL" and row[3].strip() == "False"


# ---- run_verify.sh on the host: the real script, compare.py and check_env.sh in a copy of the layout, with
# stand-ins for what needs the device (plugin/build.sh, test_kernels, fuse.py, make_models.py, engine_check.py).
# A case's name says how its stand-ins behave.

REPO = VERIFY.parent
_BUILD = r"""#!/bin/bash
OUT=${1:-.}; mkdir -p "$OUT"; touch "$OUT/libtransolver_slice.so"
cat > "$OUT/test_kernels" <<'EOT'
#!/bin/bash
if [ -n "${KERNEL_NAN:-}" ]; then
  echo "tok rel_l2 nan max_abs nan"; echo "y rel_l2 5.000e-03, max_abs 1"
  echo "FAIL: largest rel_l2 nan, tolerance 1.0e-03"; exit 3
fi
echo "tok rel_l2 2.000e-04 max_abs 1"; echo "y rel_l2 3.000e-04 max_abs 1"
echo "PASS: largest rel_l2 3.000e-04, tolerance 1.0e-03"
EOT
chmod +x "$OUT/test_kernels"; echo BUILD OK
"""
_FUSE = """import os, shutil, sys
PLUGIN_SIZES = {} if os.environ.get("NO_SIZES") else {8: [32, 64]}
if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    name = open(src).read()
    if name == "fusefail":
        sys.exit(1)
    shutil.copy(src, dst)
    print(f"{src} -> {dst}: {1 if name == 'partial' else 2} layers fused")
"""
_MAKE = """import os, sys
import numpy as np
out = sys.argv[1]
rows = []
for name in os.environ["FAKECASES"].split(","):
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "model.onnx"), "w").write(name)
    if name != "noref":
        np.save(os.path.join(d, "ref_f32.npy"), np.ones((1, 10, 4), np.float32))
    rows.append(f"{name}\\t8\\t32\\t8\\t10\\t2\\tfake")
open(os.path.join(out, "cases.tsv"), "w").write("\\n".join(rows) + "\\n")
"""
_ENGINE = """import sys
import numpy as np
lib, onnx_path, inputs, out = sys.argv[1:5]
name = open(onnx_path).read()
y = np.ones((1, 10, 4), np.float16)
if name == "enginefail":
    sys.exit(1)
if name == "nooutput":
    sys.exit(0)
if name == "nan":
    y[0, 0, 0] = np.nan
if name == "big":
    y *= 1.5
np.save(out, y)
"""


def _run_verify(tmp_path, cases, compare=None, env=None, out="out", args=("--quick",)):
    """Run run_verify.sh in a stand-in layout -> (exit status, rows of results.tsv, stdout)."""
    import os
    import shutil

    root = tmp_path / "repo"
    if not root.exists():
        for d in ("verify", "env", "plugin", "python"):
            (root / d).mkdir(parents=True)
        shutil.copy(VERIFY / "run_verify.sh", root / "verify")
        shutil.copy(REPO / "env" / "check_env.sh", root / "env")
        (root / "plugin" / "build.sh").write_text(_BUILD)
        (root / "python" / "fuse.py").write_text(_FUSE)
        (root / "verify" / "make_models.py").write_text(_MAKE)
        (root / "verify" / "engine_check.py").write_text(_ENGINE)
    if compare is None:
        shutil.copy(VERIFY / "compare.py", root / "verify" / "compare.py")
    else:
        (root / "verify" / "compare.py").write_text(compare)
    e = dict(os.environ, PYTHON=sys.executable, FAKECASES=cases, **(env or {}))
    p = subprocess.run(
        ["bash", str(root / "verify" / "run_verify.sh"), "--out", str(tmp_path / out), *args],
        capture_output=True,
        text=True,
        env=e,
    )
    rows = [r.split("\t") for r in (tmp_path / out / "results.tsv").read_text().splitlines()]
    return p.returncode, rows, p.stdout


def _engines(rows):
    return [(r[1].split(":")[0], r[4], r[2]) for r in rows if r[0] == "engine vs FP32"]


def test_run_verify_passes_on_good_cases(tmp_path):
    rc, rows, out = _run_verify(tmp_path, "good,good2")
    # 1 build + 2 sizes x 2 N (--quick) + 1 models + 2 x (fuse + 2 engines)
    assert rc == 0 and len(rows) == 12 and all(r[4] == "PASS" for r in rows), out
    assert "12 of 12 checks passed" in out and "VERIFY PASS (a part of the checks: --quick)" in out
    assert [r[2] for r in rows if r[0] == "fuse"] == ["2 of 2", "2 of 2"]
    assert [r[2] for r in rows if r[0] == "kernels"] == ["3.000e-04"] * 4


def test_run_verify_fails_on_each_failing_step(tmp_path):
    for case in ("nan", "big", "enginefail", "nooutput", "noref"):
        rc, rows, out = _run_verify(tmp_path, f"good,{case}", out=f"out_{case}")
        assert rc == 1 and "VERIFY FAIL (2 failed)" in out, (case, out)
        assert _engines(rows)[:2] == [
            ("standard engine, good", "PASS", "0.000e+00"),
            ("fused engine, good", "PASS", "0.000e+00"),
        ]
        assert [(lab, r) for lab, r, _ in _engines(rows)[2:]] == [
            (f"standard engine, {case}", "FAIL"),
            (f"fused engine, {case}", "FAIL"),
        ], case


def test_run_verify_a_comparison_that_leaves_no_row_is_a_fail(tmp_path):
    """The engine ran and left no output, or the comparison crashed: its row is a FAIL under its own label,
    as the first case (no row written before it) and after a passing one (whose row must not stand in)."""
    for cases in ("nooutput,good", "good,nooutput"):
        rc, rows, out = _run_verify(tmp_path, cases, out="out_" + cases.replace(",", "_"))
        assert rc == 1 and "VERIFY FAIL (2 failed)" in out, out
        got = {lab: (r, v) for lab, r, v in _engines(rows)}
        assert len(got) == 4
        assert got["standard engine, nooutput"] == got["fused engine, nooutput"] == ("FAIL", "none")
        assert got["standard engine, good"][0] == got["fused engine, good"][0] == "PASS"


def test_run_verify_failing_compare(tmp_path):
    # compare.py exits 1 without a row; crashes; writes a PASS row and still exits 1; exits 0 without a row
    pass_row = "open(sys.argv[5], 'a').write(sys.argv[1] + '\\tPASS\\t1.000e-04\\tTrue\\n')"
    for i, body in enumerate(
        ("sys.exit(1)", "raise RuntimeError('x')", pass_row + "; sys.exit(1)", "sys.exit(0)")
    ):
        rc, rows, out = _run_verify(
            tmp_path, "good,good2", compare="import sys\n" + body + "\n", out=f"o{i}"
        )
        assert rc == 1 and "VERIFY FAIL (4 failed)" in out, (body, out)
        assert [r for _, r, _ in _engines(rows)] == ["FAIL"] * 4, body
        assert len(rows) == 12
    # a reused --out with the rows of a passing run in it: still a failure
    rc, rows, _ = _run_verify(tmp_path, "good,good2", out="reuse")
    assert rc == 0
    rc, rows, _ = _run_verify(
        tmp_path, "good,good2", compare="import sys\nsys.exit(1)\n", out="reuse"
    )
    assert rc == 1 and [r for _, r, _ in _engines(rows)] == ["FAIL"] * 4


def test_run_verify_partial_fusion_and_failed_fuse(tmp_path):
    for case, value in (("partial", "1 of 2"), ("fusefail", "0 of 2")):
        rc, rows, out = _run_verify(tmp_path, f"{case},good", out=f"out_{case}")
        fuse_rows = [(r[1].split(":")[0], r[2], r[4]) for r in rows if r[0] == "fuse"]
        assert rc == 1 and fuse_rows == [(case, value, "FAIL"), ("good", "2 of 2", "PASS")], out
        assert [lab for lab, _, _ in _engines(rows)] == [
            "standard engine, good",
            "fused engine, good",
        ]


def test_run_verify_kernel_nan_and_no_size_list(tmp_path):
    rc, rows, out = _run_verify(tmp_path, "good", env={"KERNEL_NAN": "1"}, out="nan")
    k = [r for r in rows if r[0] == "kernels"]
    assert rc == 1 and len(k) == 4 and all(r[4] == "FAIL" and r[2] == "nan" for r in k), out
    rc, rows, out = _run_verify(tmp_path, "good", env={"NO_SIZES": "1"}, out="nosizes")
    k = [r for r in rows if r[0] == "kernels"]
    assert rc == 1 and len(k) == 1 and k[0][4] == "FAIL" and "not read" in k[0][1], out
