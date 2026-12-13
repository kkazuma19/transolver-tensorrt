# transolver-tensorrt

Fused TensorRT plugins for the slice steps of Transolver's Physics-Attention, for inference on NVIDIA Jetson.

This is an unofficial implementation. Transolver is the work of Wu et al. [1]; the dataflow of these kernels
follows FlashSlice [2], which applies the tiling of FlashAttention [3] to Transolver's slice steps. What this
repository adds is a version that runs inside a TensorRT engine, in half precision, on an embedded GPU, together
with measurements of its energy, time and memory on the module.

> Status: research code, tested on one device (Jetson Orin Nano Super, mainly in its 15 W mode) with one TensorRT version.
> See [Limitations](#limitations).

## What it does

In every Transolver layer, each mesh point is softly assigned to G learned slices, the points are summed into one
token per slice, the tokens attend to each other, and the result is spread back to the points. With TensorRT's
standard kernels the slice weights, a tensor of size heads × points × slices, are written to device memory and
read back several times. TensorRT's built-in fused attention [4] covers the pattern softmax(QKᵀ)V, and the slice
steps (a softmax over the slices, then sums over the points) are not that pattern: in our measurements TensorRT
ran them as separate kernels at head sizes 8 and 16 alike.

Two plugins replace these steps in each layer:

| plugin | computes |
|---|---|
| `TransolverSliceAgg` | slice weights `w = softmax_g((x W_s + b_s) / tau)` and the slice tokens `tok[g] = sum_n w[n,g] f[n] / (sum_n w[n,g] + 1e-5)` |
| `TransolverDeslice` | the same slice weights again, and the output `y[n] = sum_g w[n,g] tok'[g]` |

The slice weights are computed tile by tile on chip and never stored; the second plugin recomputes them. The
attention among the G slice tokens, and every other operation of the model, stay as TensorRT builds them, so the
fused and the standard engine differ only in these steps. Inputs and outputs are FP16; the softmax and the
accumulators of every sum over points are FP32. On the tensor-core path the slice weights enter the weighted sums
rounded to FP16, as in TensorRT's standard engine.

## Results on Jetson Orin Nano Super (15 W)

**Models.** The three irregular-mesh configurations of the official Transolver training scripts (commit 75e0f67),
built from the official model files with random weights (the official initialization after
`torch.manual_seed(0)`) and exported with `python/export_official.py`:

| size | official model | layers | width / heads (head size) | slices | MLP ratio | inputs |
|---|---|---|---|---|---|---|
| ShapeNet-Car | ShapeNet-Car `Model` | 8 | 256 / 8 (32) | 32 | 2 | `x` (N, 7) |
| AirfRANS | AirfRANS `Transolver`, unified positions (reference grid 8) | 8 | 256 / 8 (32) | 32 | 2 | `x` (N, 7), `pos` (N, 2) |
| Elasticity | irregular-mesh `Model` | 8 | 128 / 8 (16) | 64 | 1 | `x` (N, 2) |

Each configuration was built twice from the same ONNX graph, as an FP16 engine with TensorRT's standard kernels and
as an FP16 engine with the two plugins (`python/fuse.py`), so the two engines differ only in the slice steps.
"Static" rows are engines built for one point count. "Dynamic" rows are one engine per form whose optimization
profile spans 155,727 to 210,412 points (optimum 180,414), timed at those three sizes; the dynamic point axis is
`export_official.py --dynamic-n` (see [Limitations](#limitations)).

**Measurement.** 15 W mode (GPU at 612 MHz and memory at 2,133 MHz in every timed window, except where noted),
TensorRT 10.16.2.10, batch 1, predictions back to back. Energy per prediction is the mean power on the module's
input rail (VDD_IN, so idle power included) times the timed seconds, divided by the number of predictions. Time is
TensorRT's GPU time per prediction. Each engine was built three times and each build timed in three rounds; a
value is the median over builds of the median over rounds, and the brackets give the range of the three build
medians. **n = 1:** one random-weight model per configuration, measured on 2026-11-15 in two sessions (the static
rows in one, the dynamic rows in the other). Ratios are standard over fused: above 1, the fused engine
uses less.

**Checks.** At every point count, `test_kernels` passed against the double-precision reference (relative L2 error
2.66 × 10^-4 to 2.95 × 10^-4). Every build of every engine up to 300,000 points had finite outputs within a relative
L2 error of 10^-2 of the single-precision model. The 10^6-point engines that ran were checked against a
single-precision reference computed on a host, with relative L2 errors of at most 3.8 × 10^-3. The engines were built
as `bench/` builds them: strongly typed, at builder optimization level 3, with the sums over the N points in FP32 in
the standard engines; built with TensorRT's own precision choice instead, the standard engine used 1.43 times the
energy at the ShapeNet-Car size and failed the 10^-2 check for the six-layer model of the note.

**Energy and time per prediction**

| size | points | shape | J, standard | J, fused | ratio | ms, standard | ms, fused | ratio |
|---|---|---|---|---|---|---|---|---|
| ShapeNet-Car | 32,186 | static | 1.511 [1.509–1.514] | 1.036 [1.034–1.039] | 1.46 | 116.1 [116.0–116.3] | 77.59 [77.57–80.77] | 1.50 |
| AirfRANS | 10,000 | static | 0.4753 [0.4749–0.4753] | 0.3447 [0.3393–0.3555] | 1.38 | 37.22 [37.20–37.24] | 27.83 [26.85–28.20] | 1.34 |
| AirfRANS | 30,000 | static | 1.402 [1.402–1.409] | 0.9582 [0.9561–0.9932] | 1.46 | 110.5 [110.5–112.3] | 74.23 [71.64–74.58] | 1.49 |
| AirfRANS | 100,000 | static | 4.584 [4.583–4.614] | 3.150 [3.148–3.150] | 1.46 | 347.7 [347.4–357.5] | 232.3 [232.3–232.7] | 1.50 |
| AirfRANS | 180,414 | static | 8.378 [8.374–8.379] | 5.684 [5.683–5.684] | 1.47 | 639.1 [639.1–639.3] | 419.1 [419.1–419.2] | 1.52 |
| AirfRANS | 300,000 | static | 13.86 [13.85–13.87] | 9.420 [9.416–9.427] | 1.47 | 1,066 [1,066–1,066] | 699.4 [699.2–699.6] | 1.52 |
| AirfRANS | 10^6 | static | 50.49 [49.92–50.50] (a) | out of memory while building (b) | | 3,565 [3,552–3,575] (a) | | |
| AirfRANS | 155,727 | dynamic | 7.703 [7.700–7.731] | 5.075 [5.070–5.095] | 1.52 | 597.1 [597.0–597.5] | 376.7 [376.6–376.9] | 1.59 |
| AirfRANS | 180,414 | dynamic | 8.351 [8.339–8.351] | 5.694 [5.680–5.707] | 1.47 | 632.6 [632.5–632.6] | 419.3 [419.0–419.3] | 1.51 |
| AirfRANS | 210,412 | dynamic | 10.40 [10.39–10.41] | 6.861 [6.851–6.869] | 1.52 | 802.2 [802.0–802.3] | 508.6 [508.6–508.9] | 1.58 |
| Elasticity | 972 | static | 0.03588 [0.03568–0.03601] | 0.02030 [0.02024–0.02038] | 1.77 | 3.549 [3.533–3.563] | 2.702 [2.701–2.703] | 1.31 |
| Elasticity | 10,000 | static | 0.3477 [0.3475–0.3478] | 0.1473 [0.1467–0.1478] | 2.36 | 27.37 [27.36–27.50] | 12.77 [12.76–12.94] | 2.14 |
| Elasticity | 30,000 | static | 1.028 [1.027–1.031] | 0.4107 [0.4092–0.4132] | 2.50 | 79.67 [79.66–79.71] | 33.32 [33.30–33.33] | 2.39 |
| Elasticity | 100,000 | static | 3.392 [3.381–3.402] | 1.336 [1.331–1.346] | 2.54 | 261.0 [260.7–261.2] | 107.4 [105.2–107.9] | 2.43 |
| Elasticity | 300,000 | static | 10.23 [10.22–10.28] | 3.969 [3.957–3.970] | 2.58 | 795.9 [792.0–796.1] | 312.6 [312.5–314.9] | 2.55 |
| Elasticity | 10^6 | static | out of memory at run time (c) | 13.17 [13.16–13.18] (a) | | | 1,045 [1,044–1,045] (a) | |

**Peak memory**

Engine memory is TensorRT's execution context plus the engine's input and output tensors and the graph's weights.
It does not count a constant column of ones (FP32, heads × points per layer) that the standard static export
carries among its weights. It was the same in the three builds of every engine. Process memory is the anonymous
resident memory (`RssAnon`) of the process running the engine, its largest value in each timed window, as the
median and range over the nine windows.

| size | points | shape | engine MiB, standard | engine MiB, fused | ratio | process MiB, standard | process MiB, fused | ratio |
|---|---|---|---|---|---|---|---|---|
| ShapeNet-Car | 32,186 | static | 135 | 181 | 0.74 | 419 [417–420] | 475 [473–476] | 0.88 |
| AirfRANS | 10,000 | static | 52 | 61 | 0.85 | 337 [334–341] | 354 [345–359] | 0.95 |
| AirfRANS | 30,000 | static | 116 | 169 | 0.68 | 402 [401–407] | 463 [375–467] | 0.87 |
| AirfRANS | 100,000 | static | 369 | 547 | 0.67 | 568 [565–655] | 754 [753–842] | 0.75 |
| AirfRANS | 180,414 | static | 660 | 982 | 0.67 | 856 [853–860] | 1,187 [1,186–1,191] | 0.72 |
| AirfRANS | 300,000 | static | 1,092 | 1,627 | 0.67 | 1,285 [1,281–1,290] | 1,831 [1,827–1,835] | 0.70 |
| AirfRANS | 10^6 | static | 3,622 (a) | out of memory while building (b) | | 3,918 [3,913–3,920] (a) | | |
| AirfRANS | 155,727 | dynamic | 766 | 1,142 | 0.67 | 963 [961–969] | 1,348 [1,346–1,350] | 0.71 |
| AirfRANS | 180,414 | dynamic | 767 | 1,143 | 0.67 | 963 [962–967] | 1,349 [1,348–1,349] | 0.71 |
| AirfRANS | 210,412 | dynamic | 768 | 1,144 | 0.67 | 964 [962–965] | 1,349 [1,347–1,353] | 0.71 |
| Elasticity | 972 | static | 6.6 | 3.8 | 1.76 | 212 [210–214] | 219 [217–222] | 0.97 |
| Elasticity | 10,000 | static | 55 | 26 | 2.14 | 261 [258–266] | 242 [240–242] | 1.08 |
| Elasticity | 30,000 | static | 164 | 75 | 2.19 | 456 [453–458] | 290 [288–295] | 1.57 |
| Elasticity | 100,000 | static | 568 | 222 | 2.55 | 861 [857–863] | 438 [436–440] | 1.96 |
| Elasticity | 300,000 | static | 1,701 | 665 | 2.56 | 1,992 [1,905–1,993] | 879 [875–880] | 2.27 |
| Elasticity | 10^6 | static | out of memory at run time (c) | 2,220 (a) | | | 2,517 [2,516–2,518] (a) | |

(a) Checked against a single-precision reference computed on a host (see Checks). In the AirfRANS-size standard row the GPU clock read
306 MHz in a few samples of two of the nine windows.
(b) All three builds failed: TensorRT's autotuner ran out of memory on the region that holds the first layer's
input projection, and the build found no implementation for it.
(c) The engine built, but all three attempts failed to create the execution context (5,664,000,000 bytes
requested).

**What the tables show.**

- The fused engine used less energy and less time at every configuration that ran: 1.38 to 1.52 times less energy
  at the ShapeNet-Car / AirfRANS size and 1.77 to 2.58 times less at the Elasticity size.
- **At the ShapeNet-Car / AirfRANS size the fused engine uses more peak memory than the standard one**: 1.18 to
  1.49 times the standard engine memory, and 1.05 to 1.43 times its process memory. The plugin nodes split
  TensorRT's graph into regions, and the tensors kept between those regions outweigh the slice weights that the
  fusion removes, which at 8 heads × 32 slices are small against the width of 256.
- At the Elasticity size (8 heads × 64 slices against a width of 128) the fused engine needs 2.14 to 2.56 times
  less engine memory from 10,000 points on, and 1.08 to 2.27 times less process memory. At its native 972 points
  the process memory of the two engines is about the same.
- Two configurations ran out of memory, one in each direction. At 10^6 points and the AirfRANS size the fused
  engine could not be built, while the standard engine ran. At 10^6 points and the Elasticity size the standard
  engine could not run, while the fused engine did.

## Quick start

```bash
# On the Jetson: build the plugin library and run the kernel test
bash plugin/build.sh build/
./build/test_kernels                 # default N 32186, H 8, G 64; or: ./build/test_kernels <N> <H> <G> [reps] [dh]

# Rewrite a Transolver ONNX graph so that its slice steps use the plugins
python python/fuse.py model.onnx model_fused.onnx

# Build and time an engine with the plugins loaded
LD_PRELOAD=$PWD/build/libtransolver_slice.so \
  trtexec --onnx=model_fused.onnx --fp16 --saveEngine=model_fused.plan
```

This is a quick check. With `--fp16`, TensorRT chooses the precisions itself, and an engine built that way failed the
10^-2 check for the six-layer model of the note (see Checks). The engines in
[Results](#results-on-jetson-orin-nano-super-15-w) were built as `bench/` builds them: from an FP16 export, with
`--stronglyTyped --builderOptimizationLevel=3` in place of `--fp16`.

`test_kernels` prints the relative L2 and maximum errors of both kernels against a double-precision CPU reference,
and the time per call. It prints `PASS` and exits 0 when both relative L2 errors are at most 10^-3, and exits 3
otherwise. The kernels reach about 3 × 10^-4 at N ≥ 32; at smaller N the token error can exceed 10^-3.

The graph rewrite matches one pattern per layer and checks it (`find_layers` in `python/fuse.py`); a graph that
does not match, or whose sizes the plugins cannot run, is refused with a message and nothing is written. It
expects Transolver's Physics-Attention [1] exported to ONNX with FP16 tensors, in this form:

- the two input projections `in_project_x` and `in_project_fx` stored as one linear layer whose output `P` is
  (B, N, 2C), reshaped to (B, N, 2, H, dh), transposed with perm [2, 0, 3, 1, 4] and split with `Gather`,
  x being index 0 (the first C channels) and f index 1;
- the slice logits as a node named `.../in_project_slice/MatMul`, followed by `Add` (bias), `Div` (by the
  temperature, shape (1, H, 1, 1)) and `Softmax`, with the weight, bias and temperature stored as initializers
  (or as the `Identity` of one, as exporters write parameters that several layers share);
- the slice tokens computed in FP32 and cast back to FP16 (`Cast`) in front of the MatMul of the token
  projections, whose node name contains `/to_qkv` (`to_q`, `to_k` and `to_v` stored as one layer), as a `Div`
  by `Add` of a constant 1e-5 (the plugins' constant; a graph with another constant is refused);
- the de-slice as one `MatMul` of the slice weights with the attended tokens, followed by `Transpose` and
  `Reshape`.

The official code [1] keeps `in_project_x`, `in_project_fx`, `to_q`, `to_k` and `to_v` as separate layers and
sums the slice tokens in the layer dtype, so a direct export of it does not have this form;
`python/export_official.py` produces it (see [Exporting from the official Transolver code](#exporting-from-the-official-transolver-code)). The tests build a small synthetic graph of this form
(`tests/conftest.py`).

## Repository layout

| path | contents |
|---|---|
| `plugin/transolver_slice_plugin.cu` | the two TensorRT `IPluginV3` plugins and their CUDA kernels |
| `plugin/test_kernels.cu` | standalone kernel test against a CPU reference |
| `plugin/build.sh` | builds the plugin library and the test with `nvcc` on the device |
| `plugin/transolver_slice_store.cu`, `test_kernels_store.cu`, `build_store.sh` | the store variant, an ablation: pass 1 writes the slice weights and pass 2 reads them (`fuse.py --store`); a separate library, the files above are not changed by it; untuned: it reuses the recompute kernels' thread layout and chunk sizes, and its weight stores are scattered 2-byte writes; on the module it used more energy than the recompute kernels in every configuration measured (see the note) |
| `python/fuse.py` | ONNX graph rewrite: replaces each layer's slice steps with the two plugin nodes |
| `python/export_official.py` | exports a model of the official Transolver code to the ONNX form `fuse.py` expects |
| `python/reference.py` | NumPy reference of both plugins, used by the tests |
| `python/bound.py` | minimum memory traffic and arithmetic of the fused steps, and the roofline time |
| `python/official_code.py` | the official Transolver model files at the pinned commit: download, sha256 check, import |
| `tests/` | host tests of the graph rewrite (on a small synthetic Transolver graph), the export from the official code, the reference, the bound and the verification helpers |
| `env/` | pinned requirements for the host and the Jetson, and `check_env.sh`, which compares the Jetson with the tested setup |
| `verify/` | `run_verify.sh`, the one-command check of kernels and engines on the Jetson, and its helpers |
| `bench/` | the scripts that measure energy, time and memory on the module and read them into the Results tables (`bench/README.md`) |

## Requirements

Tested on one setup; other versions may work, but are untested.

| | tested with |
|---|---|
| device | Jetson Orin Nano Super developer kit (Orin, sm_87), 15 W mode |
| JetPack / L4T | 7.2.1 / R39.2.1 (Ubuntu 24.04) |
| CUDA | 13.2 (`nvcc` 13.2.86, from JetPack) |
| TensorRT | 10.16.2.10 (C++ headers and Python bindings from JetPack) |
| Python on the Jetson | JetPack's Python 3.12.3 with its NumPy 1.26.4 and TensorRT bindings, plus ONNX 1.23.2 and PyTorch 2.8.0 (CPU build) in a venv: `env/requirements-jetson.txt` |
| Python on a host | 3.12 with ONNX 1.23.2, NumPy 2.4.6, PyTorch 2.8.0 (CPU build), pytest 9.1.1, ruff 0.16.10: `env/requirements-host.txt` |

The graph rewrite needs only ONNX and NumPy; PyTorch is needed for the export from the official code and for the
verification. The export tests and the verification download the official model files from GitHub at a pinned
commit and check them by sha256; the tests skip when offline, and `TRANSOLVER_OFFICIAL_SRC=<a clone at that
commit>` uses a local copy instead.

We provide no container. NVIDIA's L4T TensorRT images (`nvcr.io/nvidia/l4t-tensorrt`, newest r10.3.0, and
`nvcr.io/nvidia/l4t-jetpack`, newest r36.4.0) stop at JetPack 6, and we found no official image for JetPack 7.2
with TensorRT 10.16 (registry checked 2026-11-15). The venv over JetPack's own Python below gives the tested
versions.

## Verification on the Jetson

```bash
# once: a venv over JetPack's Python (which has no ensurepip, hence --without-pip and the system pip)
/usr/bin/python3 -m venv --without-pip --system-site-packages ~/ttrt_verify/venv
~/ttrt_verify/venv/bin/python -m pip install -r env/requirements-jetson.txt

PYTHON=~/ttrt_verify/venv/bin/python bash env/check_env.sh      # versions and power mode against the tested ones
PYTHON=~/ttrt_verify/venv/bin/python bash verify/run_verify.sh  # everything below; --quick for a short run
```

`check_env.sh` prints the L4T and JetPack releases, CUDA, TensorRT (package and headers), the GPU (Orin, sm_87,
read from the device tree), the `nvpmodel` mode and the versions of Python, NumPy, ONNX, PyTorch and TensorRT's
bindings, and warns on every difference from the tested setup; it never stops the run.

`run_verify.sh` checks, in order:

1. the environment (`check_env.sh`);
2. the build of the plugin library and the kernel test (`plugin/build.sh`);
3. the kernels alone: `test_kernels` at every supported head size and slice count (the Limitations below), with
   8 heads, at N = 972, 32,186, 53,032 and 180,414, against the double-precision CPU reference. A size passes if
   the relative L2 errors of both kernels are at most 10^-3;
4. the models: random-weight models of the official Transolver code exported with `python/export_official.py`
   (the official ShapeNet-Car configuration at 32,186 points, the official AirfRANS configuration at 180,414,
   the official Elasticity configuration at 972, and two six-layer models of width 64 with 4 heads of 16 and
   128 slices and with 8 heads of 8 and 64 slices), and one synthetic graph of `tests/conftest.py` (8 heads of 8,
   32 slices, two layers, 32,186 points). The FP32 reference of an exported model is the output of the official
   forward in FP32 on the same inputs; that of the synthetic graph is the same graph evaluated in FP32
   (`verify/make_models.py`, on the CPU). The inputs of the synthetic graph have standard deviation 0.5: the
   graph has no layer norm, and at 1.0 its output reaches an rms of 10, where the unfused FP16 graph alone
   exceeds 10^-2 against FP32 (2.0 × 10^-2 by NumPy on the host). The kernels (step 3)
   and the exported models, which have layer norms, are checked at unit-variance inputs;
5. the rewrite of each model with `python/fuse.py`, which must fuse every layer of the model;
6. a standard FP16 engine (TensorRT's own kernels) and a fused FP16 engine of each model, run once. An engine
   passes if it has one output, every value of it is finite and its relative L2 error against the FP32
   reference is at most 10^-2. An engine or a comparison that does not run to its end is a failure.

It prints a PASS/FAIL table and exits with status 1 if any check failed. Results, models and the log go to
`verify_out/<date-time>/` (`--out` to choose); `--lock <file>` serialises runs on a module that is shared with
measurement sessions (after a power loss, remove a stale lock file by hand). Nothing is timed for a claim and no
energy is measured; that is `bench/`.

On the tested setup the full run takes about 30 minutes and passed all 72 checks (one run, 2026-11-16, random
weights, on the code of this release): the 52 kernel checks (13 sizes at 4 point counts) gave 2.0 × 10^-4 to
3.3 × 10^-4, and the twelve engines 6.6 × 10^-4 to 3.3 × 10^-3, the fused engine of each exported model within
11 % of its standard engine.

## Verifying your own trained model

This repository ships no trained weights. Its own verification above uses random weights drawn from fixed seeds,
which checks the kernels and the engines but says nothing about a particular trained model. For a model you
trained with the official Transolver code, the
same check takes four steps; the example is the official Elasticity model (a state dict, 972 points).

1. Export the checkpoint and rewrite the graph (on a host or on the Jetson; variants and options in the next
   section). The export prints the names of the ONNX inputs and whether the plugins support the model's sizes.

   ```bash
   python python/export_official.py elas.pt model.onnx --variant irregular --n 972 --unified-pos 0
   python python/fuse.py model.onnx fused.onnx
   ```

2. Save one of your own inputs and the FP32 output of your model on it, in the same Python session that holds
   the official model. `inputs.npz` has one array per ONNX input, under the input's name and in its dtype:
   features in FP16, positions (`pos`, where the model uses unified positions) in FP32. Feed the model the
   FP16-rounded features, so that the reference and the engines see the same numbers.

   ```python
   import numpy as np, torch

   x16 = x.half()  # x: (1, N, 2) float32, normalised as in training
   np.savez("inputs.npz", x=x16.numpy())
   with torch.no_grad():
       ref = model(x16.float(), None)  # the official forward in FP32; here Model.forward(x, fx)
   np.save("ref_f32.npy", ref.float().numpy())
   ```

3. On the Jetson, build the plugin library and both FP16 engines, and run each once on that input:

   ```bash
   bash plugin/build.sh build/
   python verify/engine_check.py build/libtransolver_slice.so model.onnx inputs.npz y_standard.npy
   python verify/engine_check.py build/libtransolver_slice.so fused.onnx inputs.npz y_fused.npy
   ```

4. Compare both outputs with the FP32 reference:

   ```bash
   python verify/compare.py "standard engine" y_standard.npy ref_f32.npy 1e-2 results.tsv
   python verify/compare.py "fused engine" y_fused.npy ref_f32.npy 1e-2 results.tsv
   ```

   Each call prints the relative L2 error and whether every output is finite, appends a line to `results.tsv`
   and exits 1 on a failure. 10^-2 is the tolerance of our own check; what matters for your model is how the
   fused engine compares with the standard one on your data, so repeat steps 2 to 4 over several validation
   cases (`engine_check.py` builds the engine anew at every call, one to two minutes each on the module). A
   standard engine that already fails points at the model in FP16, not at the plugins.

## Exporting from the official Transolver code

`python/export_official.py` maps the parameters of a model of the official code (github.com/thuml/Transolver,
commit 75e0f67) into a module written from Transolver's equations, which computes the same function in the form
above: `in_project_x` and `in_project_fx` become one `in_project` (2C wide), and `to_q`, `to_k` and `to_v` one
`to_qkv`; the slice tokens are summed in FP32 (the normaliser as the last column of the same MatMul) and cast to
FP16 before `to_qkv`; the attention among the slice tokens runs in FP32; the preprocess MLP, the placeholder,
the layer norms, the MLPs and the output head are mapped one to one. Where the model uses unified positions, the
distances to the reference grid are computed in FP32 from FP32 positions.

```bash
# a state dict (the official standard-benchmark scripts save these)
python python/export_official.py elas.pt elas.onnx --variant irregular --n 972 --unified-pos 0

# a whole pickled module (the official ShapeNet-Car and AirfRANS train.py save these), or the list of them that
# the official AirfRANS main.py saves (pick one with --member <i>); this runs code from the file, so use it only
# for files you trust
python python/export_official.py model_200.pth car.onnx --variant shapenet-car --n 32186 \
  --trust-pickle --official-dir Transolver/Car-Design-ShapeNetCar
```

From Python: `m = export_official.from_official(model_or_state_dict, "airfrans")`, then
`export_official.export_onnx(m, "airfrans.onnx", n_points=180414)`. The export checks that `fuse.find_layers`
finds every layer of the FP16 graph, and prints whether the plugins can run the model. `--fp32` writes an FP32
graph for checks. Shapes are static by default: one export per mesh size.

`--dynamic-n` (`export_onnx(..., dynamic_n=True)`) exports the point axis as a dynamic dimension, so one ONNX
serves every N. `--n` is then the size the graph is traced at; use a point count that no model dimension equals
(the export refuses otherwise). `fuse.py` rewrites the dynamic graph as it does a static one, and the plugins
read N from the run-time shape. TensorRT needs an optimization profile for it:

```bash
python python/export_official.py airfrans.pth af_dyn.onnx --variant airfrans --n 180414 --dynamic-n ...
python python/fuse.py af_dyn.onnx af_dyn_fused.onnx
LD_PRELOAD=$PWD/build/libtransolver_slice.so trtexec --onnx=af_dyn_fused.onnx --stronglyTyped \
  --minShapes=x:1x155727x7,pos:1x155727x2 --optShapes=x:1x180414x7,pos:1x180414x2 \
  --maxShapes=x:1x210412x7,pos:1x210412x2 --saveEngine=af_dyn_fused.plan
```

The plugins' workspace is sized at the profile's largest N. The host tests check that the dynamic graph is fused
in every layer and equals the static graph at two point counts, bit for bit, in the onnx reference evaluator
(not TensorRT). On the module, the dynamic engines passed the same FP32 check at the three AirfRANS mesh
sizes ([Results](#results-on-jetson-orin-nano-super-15-w)).

| `--variant` | official model | inputs of the ONNX |
|---|---|---|
| `shapenet-car` | `Car-Design-ShapeNetCar/models/Transolver.py`, `Model` | `x` (B, N, c); with `unified_pos` also `pos` (B, N, 3) |
| `airfrans` | `Airfoil-Design-AirfRANS/models/Transolver.py`, `Transolver` | `x`; with `unified_pos` also `pos` (B, N, 2) |
| `irregular` | `PDE-Solving-StandardBenchmark/model/Transolver_Irregular_Mesh.py`, `Model` | `x` = the official `cat(x, fx)`; with `unified_pos`: `pos` (B, N, 2) and, if the model has function inputs, `fx` |

The AirfRANS model's `mlp_new` layers are not used by its forward and are dropped. Refused with a message: the
structured-mesh models (`Transolver_Structured_Mesh_2D` and `_3D`, whose input projections are convolutions),
`Time_Input` models, MLPs with hidden residual layers, activations other than the official ones, a variant that
does not match the parameters, and any parameter the mapping does not know. The ShapeNet-Car model and the
standard-benchmark irregular-mesh model have the same parameters; give the variant of the code that trained the
model. For a model instance the official `__name__` attribute tells them apart, and a mismatch is refused; for a
state dict it cannot be checked.

The tests (`tests/test_export_official.py`) run the official files as published, fetched from GitHub at commit
75e0f67 and checked by sha256. On random weights of every variant, with and without `unified_pos`, at head sizes
8, 16 and 32, the FP32 export run by the ONNX reference evaluator matches the official forward within 10^-5 of the
output's largest value, and in FP16 `fuse.py` finds every layer and the fused graph computes the same function
as the unfused one. On the official configurations below (random weights, 2,000 points) the FP32 error, the
largest error relative to the output's largest value, is 1.2 × 10^-6 to 2.8 × 10^-6. Tested with PyTorch 2.8;
the export uses PyTorch's TorchScript-based ONNX exporter (`dynamo=False`), which PyTorch has deprecated.

**Head size.** The plugins support head sizes 8, 16 and 32 (slice counts under Limitations), which covers the
official irregular-mesh configurations below as well as models with head size 8, such as the six-layer, width-64,
eight-head model of the verification above.
On the module, `test_kernels` passes at head sizes 16 and 32 for every supported slice count at N 972, 32,186 and
180,414 with 8 heads (relative L2 error 2.6 × 10^-4 to 2.9 × 10^-4 against the double-precision reference). Two
engines with random weights, one build each, were compared with the single-precision model by relative L2 error:
the official ShapeNet-Car configuration (8 layers, 8 heads of 32, 32 slices, 32,186 points) gives 2.5 × 10^-3
with the plugins and 2.7 × 10^-3 with the standard kernels, and a six-layer model with 4 heads of 16 and 128
slices at 53,032 points gives 3.5 × 10^-3 and 3.7 × 10^-3. All outputs are finite, and a second build of each
fused engine gives a bitwise equal output.
The export works for every head size and prints a note when the plugins cannot run the result, and `fuse.py`
refuses such a graph; it can be built unfused with TensorRT's standard kernels.

| official configuration (commit 75e0f67) | model | width / heads | head size | slices | export |
|---|---|---|---|---|---|
| ShapeNet-Car (`Car-Design-ShapeNetCar/main.py`) | irregular mesh | 256 / 8 | 32 | 32 | yes; plugins yes |
| AirfRANS (`Airfoil-Design-AirfRANS/main.py`, `unified_pos` 1) | irregular mesh | 256 / 8 | 32 | 32 | yes; plugins yes |
| Elasticity (`scripts/Transolver_Elas.sh`) | irregular mesh | 128 / 8 | 16 | 64 | yes; plugins yes |
| Airfoil, Darcy, Pipe, Plasticity (`scripts/*.sh`) | structured 2-D | 128 / 8 | 16 | 64 | refused |
| Navier-Stokes (`scripts/Transolver_NS.sh`) | structured 2-D | 256 / 8 | 32 | 32 | refused |

## Limitations

- Head size 8 with G in {8, 16, 32, 64, 128, 256}; head size 16 with G in {16, 32, 64, 128}; head size 32 with
  G in {16, 32, 64}; at most 8 heads (heads × 32 ≤ 256) at every head size. Head sizes 16 and 32 always use the
  tensor-core kernels.
- `fuse.py` rewrites only the form described above. For checkpoints of the official code,
  `python/export_official.py` is the route to that form; it covers the irregular-mesh models only.
- Tested and measured on one module (Jetson Orin Nano Super) in its 15 W mode, with one TensorRT version
  (10.16.2.10, JetPack 7.2.1). One session in the 25 W mode gave the six-layer and Elasticity-size factors (see the
  note); at the ShapeNet-Car and AirfRANS sizes the module's over-current counter rose in every timed window, with
  both kernel sets, so there is no 25 W number at those sizes.
- Batch 1. The plugins take the batch size as a static engine dimension, but every check and measurement here
  used one prediction at a time; larger batches are untested.
- Inference only. The plugins have no backward pass; train with the official PyTorch code and export.
- Point axis. By default the export and the engines are static: one engine per point count. A dynamic point axis
  (`export_official.py --dynamic-n`) is also available. With it,
  one engine per form at the AirfRANS size, with a profile from 155,727 to 210,412 points, passed the same checks
  at the three sizes, and the fused engine used 1.47 to 1.52 times less energy than the standard dynamic engine
  ([Results](#results-on-jetson-orin-nano-super-15-w)). TensorRT sizes a dynamic engine's memory for the profile's
  largest point count: the fused engine's execution context was 1,130 MiB at all three sizes.
- Untuned kernels. Chunk sizes and launch layout are fixed constants in `plugin/transolver_slice_plugin.cu`, not
  tuned per configuration or per device. `python/bound.py` computes the minimum memory traffic, arithmetic and
  time of the fused steps from the module's peak rates (its tensor-core rate is an assumption), to compare a
  measured time against. At the ShapeNet-Car / AirfRANS size, the tensors that TensorRT keeps between the plugin
  nodes' graph regions make the fused engine larger in memory than the standard one, and at 10^6 points it could
  not be built (Results).

## Citation

If you use this code, please cite the note that describes it ([CITATION.cff](CITATION.cff) has the same
entry); for the code itself, give the release tag (v1.0.1).

```bibtex
@misc{kobayashi2026transolvertensorrt,
  title  = {Fused Transolver slice steps as TensorRT plugins: energy and memory on a Jetson Orin Nano},
  author = {Kobayashi, Kazuma and Yoo, Jason and Lee, Jiwoon and Alam, Syed Bahauddin},
  year   = {2026},
  note   = {arXiv preprint, identifier to follow. Code: https://github.com/kkazuma19/transolver-tensorrt, tag v1.0.1}
}
```

## References

1. H. Wu, H. Luo, H. Wang, J. Wang, M. Long. Transolver: A fast transformer solver for PDEs on general
   geometries. ICML 2024.
2. S. Wen, S. Mishra. Does Transolver really need a Transformer? arXiv:2609.32525, 2026. Code:
   https://github.com/Shizheng-Wen/flashslice
3. T. Dao, D. Fu, S. Ermon, A. Rudra, C. Ré. FlashAttention: Fast and memory-efficient exact attention with
   IO-awareness. NeurIPS 2022.
4. NVIDIA. TensorRT documentation, "Working with transformers".

## License

Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam. Licensed under the MIT License; see
[LICENSE](LICENSE). Each source file carries the copyright line and `SPDX-License-Identifier: MIT`.

No file copies code from Transolver, FlashSlice or FlashAttention. The CUDA kernels were written independently and
share FlashSlice's dataflow (FlashSlice itself is written in Triton). The graph rewrite contains none of
Transolver's code: it only reads ONNX models exported from Transolver models. The export
(`python/export_official.py`) is written from Transolver's equations and reads the official parameter names; it
copies none of the official code. The export tests download the official model files (MIT License, Copyright (c)
2024 THUML @ Tsinghua University) at test time and run them; they are not stored in this repository. The
Transolver reference implementation is released under its own license by its authors.
