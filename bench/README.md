# bench

The scripts that measure energy, time and memory of the engines on the Jetson, and read the measurements into the
tables of the README's [Results](../README.md#results-on-jetson-orin-nano-super-15-w) and of the note.

## What reproduces what

| script | where | reproduces |
|---|---|---|
| `export.py` | host or Jetson | the models of every table: ONNX (standard and fused), inputs, FP32 references, manifest (the README's model table; the note's configuration table) |
| `session.sh` | Jetson | the session: builds the libraries, runs the kernel tests, the timed runs, the profiles, the 10^6 checks and the FlashSlice comparison, with the observer beside them |
| `measure.py` | Jetson | builds, verifies and times the engines (3 builds x 3 rounds); per-layer profiles |
| `monitor.py` | Jetson (observer); anywhere (join) | the clocks in every timed window (GPU 612 MHz, memory 2,133 MHz at 15 W) and the process memory (RssAnon) |
| `report.py energy` | anywhere | README: "Energy and time per prediction" and "Peak memory". Note: the six-layer table (energy, engine memory, dynamic / static), the published-size table, the store-against-recompute paragraph, the 25 W energies in the notes of both tables, the energy bound 1 - J_fused / J_standard of the Introduction; `pairs.csv` holds what figures 1 and 2 plot |
| `report.py shares` | anywhere | the note's share of the standard engines' GPU time spent in the slice steps (Introduction) |
| `check_large.py` | host (references), Jetson (outputs), anywhere (report) | the check of the 10^6-point engines against the FP32 model (the note's six-layer and published-size tables) |
| `fs_compare.py` | Jetson (FlashSlice environment); anywhere (report) | the note's FlashSlice table and paragraph |
| `orin.py` | Jetson | readings of the module used by the scripts above (power mode, over-current counters, rails, clocks) |

## Requirements

- Host: the repository's host environment (`env/requirements-host.txt`). A CUDA GPU helps only for
  `check_large.py reference` (the 10^6-point FP32 forwards of the published sizes).
- Jetson: as for [the verification](../README.md#verification-on-the-jetson) (JetPack 7.2.1, TensorRT 10.16.2,
  `nvcc`, the venv of `env/requirements-jetson.txt`); `measure.py` needs NumPy only, `monitor.py` the standard
  library. `tegrastats` and `nvpmodel` from JetPack.
- FlashSlice comparison: a second Python on the Jetson with CUDA PyTorch and Triton (we used PyTorch
  2.14.1+cu132, Triton 3.8.0) and FlashSlice v0.3.0 (github.com/Shizheng-Wen/flashslice, commit `bcb26a73`), an
  unmodified checkout installed with `pip install -e`.

## The protocol

- **Engines.** `trtexec --stronglyTyped --builderOptimizationLevel=3`, batch 1, from the FP16 ONNX of `export.py`;
  the standard engine from the exported graph, the fused engine from the same graph rewritten by `python/fuse.py`.
  Every engine is built three times.
- **Verification.** Each build runs once against the FP32 reference of the export: every output finite and relative
  L2 error at most 10^-2. At 10^6 points the export has no reference; `check_large.py` checks those builds after the
  run. The kernels alone: `test_kernels` (and `test_kernels_store`) at the shape of every plugin engine, relative L2
  error at most 10^-3 against FP64; `report.py` gives no number for a plugin engine without that test.
- **Timing.** 15 s idle; three rounds, each over every engine in a shuffled order; per engine one 10 s window
  (25 s for the six-layer engines at 10^6) of back-to-back predictions from inputs in device memory as a captured
  CUDA graph (`trtexec --noDataTransfers --useCudaGraph --warmUp=2000 --duration=10`); 15 s idle after.
- **Energy per prediction** = the mean of the module's input rail VDD_IN (tegrastats, 100 ms) over [launch + 4 s,
  exit - 1 s] of the window, divided by the predictions per second. It includes the idle power (about 4.7 W at 15 W).
- **Over-current.** A window during which an over-current counter rose is re-run once and, if it rises again,
  flagged and not counted.
- **Power mode.** The mode must be in force (not only named by `nvpmodel -q`: `orin.power_state`) at the start and
  the end of every run; the report refuses runs that were not.
- **Reported value.** Per build the median over its counted rounds; the value is the median over builds, the
  brackets the range of the build medians.
- **Memory.** Engine memory = TensorRT's execution-context memory (median over the counted windows) + the typed
  inputs and output + the graph's weights, minus the standard static graph's constant column of ones (FP32, heads x
  points per layer), which TensorRT does not keep. Process memory = the largest RssAnon of the `trtexec` process in
  each window (`monitor.py`), median and range over the nine windows.
- **Clocks.** The observer reads the GPU and memory clocks every 100 ms; `report.py` lists the values seen in the
  energy windows per engine.

## Step by step

On a host (or the Jetson), the exports; the defaults are the note's point counts:

```bash
python -u bench/export.py static  --size car --out exports/onnx/car
python -u bench/export.py static  --size af  --out exports/onnx/af
python -u bench/export.py dynamic --size af  --out exports/onnx/af     # the dynamic rows, in the same dir
python -u bench/export.py static  --size el  --out exports/onnx/el
python -u bench/export.py static  --size six --out exports/onnx/six
python -u bench/export.py dynamic --size six --out exports/onnx/six
for s in car af el six; do python -u bench/export.py store --size $s --out exports/onnx/store; done
# the 10^6 references (GPU recommended)
for d in af el six; do python -u bench/check_large.py reference --onnx exports/onnx/$d --out exports/refs/$d --device cuda; done
```

Copy `exports/` to the Jetson as `~/ttrt_bench/` (`onnx/` and `refs/`), then, in the repository on the Jetson, in
the 15 W mode:

```bash
export PYTHON=~/ttrt_verify/venv/bin/python FS_PYTHON=<the FlashSlice Python>
bash bench/session.sh build v1
bash bench/session.sh car af el afdyn six sixsmall store       # about 10 h
bash bench/session.sh af1m el1m six1m checklarge profile
bash bench/session.sh fsverify fs
# 25 W: switch by hand (sudo nvpmodel -m <id of 25W>; reboot if asked), then
MODE=25W bash bench/session.sh w25
```

`session.sh` refuses to start outside `MODE` (default 15W) and never switches the mode. Each part writes a new
directory; a part whose output exists stops the session (use a new `WORK`). Then, anywhere, with the session's
`runs/`, `mon_*`, `v1.log`, `prof/`, `check/` and `fs/` copied back:

```bash
W=~/ttrt_bench
python -u bench/monitor.py join --mon $W/mon_* --runs $W/runs/15W/* --out $W/join_15W
python -u bench/report.py energy --mode-id 0 --v1 $W/v1.log --join $W/join_15W --out $W/report_15W \
  --run $W/runs/15W/car=$W/onnx/car --run $W/runs/15W/af=$W/onnx/af --run $W/runs/15W/afdyn=$W/onnx/af \
  --run $W/runs/15W/af1m_fus=$W/onnx/af --run $W/runs/15W/af1m_std=$W/onnx/af ...   # every run with its export
python -u bench/report.py shares --out $W/shares.json $(ls $W/prof/15W/*_std_st_n*_profile.json | sed 's/_profile\.json$//')
python -u bench/check_large.py report --refs $W/refs/six --outputs $W/check/15W/six1m_* --out $W/check_six.json
python -u bench/fs_compare.py report --run $W/fs/run_15W --verify $W/fs/verify --mode-id 0 --out $W/fs_report.json
```

`--mode-id` is the nvpmodel mode ID that `MODE` names on the module (`/etc/nvpmodel.conf`; on ours 15W is 0, 25W is
1). The tables are in `report_15W/tables.md` (the README's layout), everything else in `report.json`; a
configuration without a number carries the reason (verification failed, no kernel test, build error, out of
memory, run killed). Out of memory is a result: the 10^6 parts run each engine on its own, so that one failure
leaves the others.

## Differences from the scripts that produced the published numbers

The numbers in the README and in the note were measured with this project's earlier scripts; `bench/` holds their
measurement and report parts with the same build, run, window, over-current, verification and selection rules.
What differs:

- **Six-layer model.** The note's six-layer engines were exported from an earlier, independent Transolver
  implementation of ours, with its own random weights. Here the six-layer model is the official AirfRANS
  `Transolver` at the six-layer sizes (`export.py` `SIZES["six"]`) with the official initialization after
  `torch.manual_seed(0)`, exported by `export_official.py`. So:
  - **The weights differ.** Energy, time and memory do not depend on the weight values; the verification errors
    and the FP32 references do, so the six-layer errors a reader gets are not the note's.
  - **The graphs differ only in where the softmax scale of the slice-token attention is applied.** The note's graph
    multiplies q (64 x 8 per head) and k by the square root of the scale before their product; this graph
    multiplies the 64 x 64 scores by the scale after it. Both are in FP32. Everywhere else the two graphs are the
    same operator for operator, in the same data types and shapes along the point axis (515 nodes here, 539 in the
    note's graph, the difference being those scale operators and their constants).
  - **Measured on the module with these scripts** (2026-11-16, 15 W, `session.sh build v1 six`, three builds and
    three rounds, both engines verified): at 180,414 points the standard engine used 3.986 J and the fused engine
    0.9976 J per prediction, 0.53 % and 0.61 % above the note's values and within the 1.2 % between two runs of the
    same graph; the ratio, 3.996, is the note's 4.00, and the engine memory, 848 and 207 MiB, is the note's.

  The published sizes are exported exactly as measured: `export.py` gives byte-identical ONNX, inputs and
  references to the measured ones (checked for ShapeNet-Car at 32,186, Elasticity at 972 and the dynamic
  AirfRANS-size pair).
- **Rows without a reference.** The earlier reader counted every timed row whose verification was missing as
  verified. `report.py` counts a row without a verification only when its export has no reference (10^6 points),
  and lists those configurations as unverified. A build whose check did not run to its end (the engine ran, the
  comparison errored) makes its configuration's verification "undetermined" and gives it no number; the earlier
  reader called that a failed verification.
- **10^6 checks.** `check_large.py` reads, per configuration, the list of builds the timed run produced: verified
  only if every build has an output that passes, failed if one fails, undetermined if a build has no output.
  `session.sh checklarge` checks every 10^6 run that exists, also the dynamic six-layer engines that the note did not
  check, and engines that ran out of memory in the note but may run on another module.
- **10^6 references** come from the export module in FP32 for all sizes (earlier: the official module's FP32 forward
  for the published sizes); the two agree to about 3 x 10^-6 of the output's largest value.
- **FlashSlice**: the eager and the graph-mode comparison, run in two sessions for the note, are one script and one
  run here (eager at every shape, graph at the three published-size shapes). The PyTorch side that kept the slice
  weights as a tensor is left out (it is in no table).
- Left out as not needed for any table: resuming a run into an existing directory, reusing engines across runs,
  the page-pool analysis of the memory observer.
