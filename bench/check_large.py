# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""Check the engines at 10^6 points against the FP32 model, after they were timed.

Reproduces: the note's statement that every engine build up to 10^6 points agrees with the FP32 model (at most
3.8 x 10^-3), i.e. the 10^6-point rows of the six-layer and published-size tables that carry no dagger: the
six-layer static standard and fused engines, the Elasticity-size fused engine and the AirfRANS-size standard
engine. (The README's 10^6 rows predate this check and are marked unverified there.)

``export.py`` writes no reference above 300,000 points, so ``measure.py`` times these engines without a check
(``valid: None``). This script checks them afterwards, on the very input files the engines read:

    # host (a GPU helps: the 10^6-point FP32 forward of the published sizes is slow on a CPU)
    python -u bench/check_large.py reference --onnx <export dir> --out <new dir> [--device cuda] [--only <regex>]
    # Jetson (session.sh part check-large; the plugin shim on PATH)
    python -u bench/check_large.py run --onnx <export dir> --run <run dir> --refs <reference dir> --out <new dir>
    # anywhere
    python -u bench/check_large.py report --refs <reference dir> --outputs <out dir> [...] --out <json>

**reference**: for every row of the export without a reference, the mapped model (``export.py``'s, same seed) in
FP32 on ``--device`` with TF32 off, on the row's input files read as the engine reads them (FP16 features, FP32
positions). Rows of one size at one N share the inputs and so the reference. Before it is written, the same model
is run on the inputs of the largest N that has a reference in the export, and must match that reference to 1e-5
(the same weights). **run**: writes ``expected.json``, every successful build of the run's configurations that
have a reference, then runs each of those engines once with ``trtexec --exportOutput`` (no timing). **report**:
per expected build, the relative L2 error against the reference and whether every output is finite. A
configuration is ``verified`` only if every expected build has an output and passes (<= 1e-2, the tolerance of
``measure.py``); ``failed`` if an output fails; ``undetermined`` if a build has no output (its engine did not load
or ran out of memory) or no engine was built. For a fused / standard pair at the same N, the relative L2 between
every fused and every standard build's output is given as well (it decides nothing).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure  # noqa: E402

SAME_WEIGHTS_TOL = 1e-5


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel_l2(a, b) -> float:
    import numpy as np

    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _inputs(row: dict, onnx_dir: Path, torch):
    import numpy as np

    out = []
    for nm, dt in row["dtypes"].items():
        a = np.fromfile(onnx_dir / row["files"][nm], np.float16 if dt == "float16" else np.float32)
        out.append(torch.from_numpy(a.reshape(row["inputs"][nm]).astype(np.float32)))
    return out


def reference(onnx_dir: Path, out: Path, device: str, only: str | None) -> None:
    import re

    import numpy as np
    import torch

    import export as EX

    if out.exists():
        raise SystemExit(f"{out} exists (use a new dir)")
    out.mkdir(parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    dev = torch.device(device)
    rows = json.loads((onnx_dir / "manifest.json").read_text())["rows"]
    todo = [r for r in rows if not r.get("ref") and (not only or re.search(only, r["config"]))]
    man, done = {"device": device, "torch": torch.__version__, "configs": {}}, {}
    for r in todo:
        key = (r["size"], r["N"])
        if key not in done:
            m = EX.mapped_model(r["size"], onnx_dir.parent / "official_75e0f67")
            # the same weights: against the export's reference at its largest referenced N of this size
            refd = [x for x in rows if x["size"] == r["size"] and x.get("ref")]
            same = None
            if refd:
                x = max(refd, key=lambda x: x["N"])
                with torch.no_grad():
                    y = m(*_inputs(x, onnx_dir, torch)).numpy()
                same = rel_l2(y, np.fromfile(onnx_dir / x["ref"], np.float32))
                assert same < SAME_WEIGHTS_TOL, (r["config"], same)
            md = m.to(dev)
            with torch.no_grad():
                y = md(*[a.to(dev) for a in _inputs(r, onnx_dir, torch)]).float().cpu().numpy()
            assert np.isfinite(y).all(), r["config"]
            f = f"ref_{r['size']}_n{r['N']}.bin"
            y.astype(np.float32).tofile(out / f)
            done[key] = {"ref": f, "ref_sha256": sha256(out / f), "same_weights_rel_l2": same}
            del md, m
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        man["configs"][r["config"]] = {"N": r["N"], "onnx_sha256": r["onnx_sha256"], **done[key]}
        print(r["config"], man["configs"][r["config"]], flush=True)
    (out / "references.json").write_text(json.dumps(man, indent=1))


def run(onnx_dir: Path, run_dir: Path, refs: Path, out: Path) -> None:
    if out.exists():
        raise SystemExit(f"{out} exists (use a new dir)")
    out.mkdir(parents=True)
    rows = {r["config"]: r for r in json.loads((onnx_dir / "manifest.json").read_text())["rows"]}
    want = json.loads((refs / "references.json").read_text())["configs"]
    builds = json.loads((run_dir / "measure.json").read_text())["builds"]
    # the builds the report must find an output for: every successful build of a checked configuration (a
    # configuration whose builds all failed is listed with none)
    expected: dict[str, list] = {}
    for eng, b in sorted(builds.items()):
        if b["config"] in want:
            expected.setdefault(b["config"], [])
            if b.get("ok"):
                expected[b["config"]].append(Path(eng).stem)
    (out / "expected.json").write_text(
        json.dumps({"run": str(run_dir), "builds": expected}, indent=1)
    )
    for cfg, stems in expected.items():
        for stem in stems:
            e = run_dir / f"{stem}.engine"
            js = out / f"{stem}.json"
            cmd = ["trtexec", f"--loadEngine={e}", *measure.run_args(rows[cfg], onnx_dir),
                   "--iterations=1", "--duration=0", "--warmUp=0", f"--exportOutput={js}"]  # fmt: skip
            p = subprocess.run(
                cmd, capture_output=True, text=True, timeout=1800, stdin=subprocess.DEVNULL
            )
            (out / f"{stem}.log").write_text(p.stdout + p.stderr + f"\nexit {p.returncode}\n")
            print(stem, "exit", p.returncode, flush=True)


def report(refs: Path, outputs: list[Path], out: Path) -> dict:
    """Per configuration of the runs' ``expected.json``: ``verified`` if every expected build has an output that
    passes; ``failed`` if an output fails (size, non-finite, rel L2); otherwise ``undetermined`` (a build without
    an output, or no build at all)."""
    import numpy as np

    man = json.loads((refs / "references.json").read_text())["configs"]
    expected: dict[str, tuple] = {}
    for d in outputs:
        p = d / "expected.json"
        if not p.exists():
            raise SystemExit(f"{d}: no expected.json (written by check_large.py run)")
        for cfg, stems in json.loads(p.read_text())["builds"].items():
            if cfg in expected:
                raise SystemExit(f"{cfg}: expected in two output dirs ({expected[cfg][0]}, {d})")
            expected[cfg] = (d, stems)
    res, ys = {}, {}
    for cfg, (d, stems) in sorted(expected.items()):
        if cfg not in man:
            raise SystemExit(f"{cfg}: no reference in {refs}")
        c = man[cfg]
        if sha256(refs / c["ref"]) != c["ref_sha256"]:
            raise SystemExit(f"{c['ref']}: not the reference written by 'reference'")
        ref = np.fromfile(refs / c["ref"], np.float32).astype(np.float64)
        b = {}
        for stem in stems:
            j = d / f"{stem}.json"
            if not j.exists():
                b[stem] = {"output": False, "pass": None}
                continue
            y = measure.read_trtexec_output(j)
            e = {"output": True, "size_ok": y.size == ref.size, "pass": False}
            if e["size_ok"]:
                bad = int((~np.isfinite(y)).sum())
                e |= {"nonfinite": bad, "rel_l2": rel_l2(y, ref) if not bad else None}
                e["pass"] = bool(bad == 0 and e["rel_l2"] <= measure.TOL)
                ys[(cfg, stem)] = y
            b[stem] = e
        missing = [s for s, e in b.items() if not e["output"]]
        if any(e["pass"] is False for e in b.values()):
            state = "failed"
        elif not stems:
            state = "undetermined (no engine was built)"
        elif missing:
            state = f"undetermined (no output: {', '.join(missing)})"
        else:
            state = "verified"
        errs = [e["rel_l2"] for e in b.values() if e.get("rel_l2") is not None]
        res[cfg] = {"N": c["N"], "builds": b, "state": state, "verified": state == "verified",
                    "rel_l2_range": [min(errs), max(errs)] if errs else None}  # fmt: skip
    cross = {}
    for cfg in res:
        if "_fus_" in cfg and cfg.replace("_fus_", "_std_") in res:
            s = cfg.replace("_fus_", "_std_")
            fu = {k[1]: v for k, v in ys.items() if k[0] == cfg}
            st = {k[1]: v for k, v in ys.items() if k[0] == s}
            v = [rel_l2(fu[a], st[b]) for a in fu for b in st]
            cross[cfg] = {
                "standard": s,
                "rel_l2_fused_vs_standard_range": [min(v), max(v)] if v else None,
            }
    doc = {"configs": res, "fused_vs_standard": cross, "tol": measure.TOL}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1))
    for k, v in res.items():
        print(f"{k:28s} {v['state']}  rel L2 {v['rel_l2_range']}  builds {len(v['builds'])}")
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--onnx", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--device", default="cpu")
    r.add_argument("--only", default=None, help="regex on config names")
    u = sub.add_parser("run")
    u.add_argument("--onnx", type=Path, required=True)
    u.add_argument("--run", type=Path, required=True)
    u.add_argument("--refs", type=Path, required=True)
    u.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("report")
    p.add_argument("--refs", type=Path, required=True)
    p.add_argument("--outputs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "reference":
        reference(a.onnx, a.out, a.device, a.only)
    elif a.cmd == "run":
        run(a.onnx, a.run, a.refs, a.out)
    else:
        report(a.refs, a.outputs, a.out)


if __name__ == "__main__":
    main()
