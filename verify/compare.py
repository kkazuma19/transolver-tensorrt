# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""Compare an engine output with the FP32 reference: relative L2 error ||y - ref|| / ||ref|| (in FP64) and
whether every output is finite. Prints one line and appends ``<label> PASS|FAIL <rel L2> <finite>`` to the
results file; exits 0 on PASS, 1 on FAIL.

usage: python verify/compare.py <label> <out.npy> <ref_f32.npy> <tol> <results file>
"""

import sys

import numpy as np


def main(argv) -> int:
    label, out, ref, tol, results = argv
    tol = float(tol)
    y = np.load(out)
    r = np.load(ref).astype(np.float64)
    finite = bool(np.isfinite(y).all())
    if y.size != r.size:
        err, why = float("nan"), f"size {y.size} != reference {r.size}"
    else:
        y = y.astype(np.float64).reshape(r.shape)
        err, why = float(np.linalg.norm(y - r) / np.linalg.norm(r)), ""
    ok = finite and np.isfinite(err) and err <= tol
    verdict = "PASS" if ok else "FAIL"
    print(
        f"{label}: rel L2 vs FP32 {err:.3e} (tolerance {tol:.0e}), all finite {finite} -> {verdict}"
        + (f" ({why})" if why else ""),
        flush=True,
    )
    with open(results, "a") as f:
        f.write(f"{label}\t{verdict}\t{err:.3e}\t{finite}\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
