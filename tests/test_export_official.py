# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""Equivalence of ``export_official`` with the official Transolver code (thuml/Transolver, MIT).

The official model files are fetched at test time from a pinned commit and checked by sha256 (or read from a
local clone at that commit named by ``TRANSOLVER_OFFICIAL_SRC``); the tests skip when neither is available.
They are imported as published. If ``timm`` or ``einops`` is not installed, two stand-ins are put in front of
the import: ``trunc_normal_`` (initialisation only; the tests perturb every parameter) and ``rearrange`` for
the one pattern the forward uses, 'b h n d -> b n (h d)'. ``.cuda()`` in the official unified-pos grid is made
the identity so that the forward runs on the CPU.

Checks, on small random-weight models of every supported variant, with and without unified_pos, at head
sizes 8 and 32:
- the FP32 export, run by the ONNX reference evaluator, matches the official forward within 1e-5;
- in FP16, ``fuse.find_layers`` finds every layer, and the fused graph (plugins by the NumPy reference)
  computes the same function as the unfused FP16 graph;
- the structured-mesh model, Time_Input, a wrong variant and unknown parameters are refused.
"""

import types

import numpy as np
import onnx
import pytest

torch = pytest.importorskip("torch")
from onnx.reference import ReferenceEvaluator  # noqa: E402

import export_official as eo  # noqa: E402
import fuse  # noqa: E402
import official_code  # noqa: E402
from reference import reference_ops  # noqa: E402


@pytest.fixture(scope="session")
def official_src(tmp_path_factory):
    try:
        return official_code.source_dir(tmp_path_factory.mktemp("thuml_transolver"))
    except official_code.OfficialCodeUnavailable as e:
        pytest.skip(str(e))


@pytest.fixture(scope="session")
def official(official_src):
    """The official classes: {variant: class}, plus the structured-mesh 2-D model."""
    return official_code.load_classes(official_src)


@pytest.fixture(autouse=True)
def _cpu_cuda(monkeypatch):
    """The official get_grid calls .cuda(); run it on the CPU."""
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)


# (width, heads, slices): head sizes 8, 16 and 32 that the plugins run, and head size 32 with 8 slices, which
# they do not (G 8 is supported at head size 8 only)
SIZES = [(32, 4, 16), (32, 2, 16), (64, 2, 32), (64, 2, 8)]
SUPPORTED = {(32, 4, 16), (32, 2, 16), (64, 2, 32)}


def _official_model(official, variant, unified, size, seed=0):
    C, H, G = size
    kw = dict(n_layers=2, n_hidden=C, n_head=H, slice_num=G, mlp_ratio=2, out_dim=4, ref=4)
    if variant == "shapenet-car":
        kw.update(space_dim=7, fun_dim=7 if unified else 0, unified_pos=int(unified))
    elif variant == "airfrans":
        kw.update(space_dim=7, fun_dim=0, unified_pos=int(unified))
    else:
        kw.update(space_dim=2, fun_dim=3, unified_pos=int(unified))
    torch.manual_seed(seed)
    m = official[variant](**kw)
    g = torch.Generator().manual_seed(seed + 1)
    # move every parameter away from its initialisation, so a swapped mapping shows
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("temperature"):
                p.copy_(0.3 + 0.5 * torch.rand(p.shape, generator=g))
            else:
                p.add_(0.2 * torch.randn(p.shape, generator=g))
    return m.eval()


def _inputs(variant, unified, N=41, seed=3):
    """(official call, our inputs in input_names order)."""
    g = torch.Generator().manual_seed(seed)
    if variant in ("shapenet-car", "airfrans"):
        d = 3 if variant == "shapenet-car" else 2
        lo, hi = (torch.tensor(r) for r in zip(*eo.VARIANTS[variant]["grid"]))
        x = torch.randn(N, 7, generator=g)
        pos = lo + (hi - lo) * torch.rand(N, d, generator=g)
        data = types.SimpleNamespace(x=x, pos=pos)
        call = (
            (lambda m: m((data, None))[None])
            if variant == "shapenet-car"
            else (lambda m: m(data)[None])
        )
        ours = (x[None], pos[None]) if unified else (x[None],)
        return call, ours
    pos = torch.rand(1, N, 2, generator=g)
    fx = torch.randn(1, N, 3, generator=g)
    call = lambda m: m(pos, fx)  # noqa: E731
    ours = (pos, fx) if unified else (torch.cat([pos, fx], -1),)
    return call, ours


def _run(path, names, args):
    return ReferenceEvaluator(str(path)).run(None, dict(zip(names, [a.numpy() for a in args])))[0]


CASES = [
    (v, u, s)
    for v in ("shapenet-car", "airfrans", "irregular")
    for u in (False, True)
    for s in SIZES
]


@pytest.mark.parametrize("variant,unified,size", CASES)
def test_fp32_export_matches_the_official_forward(official, tmp_path, variant, unified, size):
    off = _official_model(official, variant, unified, size)
    call, ours = _inputs(variant, unified)
    with torch.no_grad():
        ref = call(off).numpy()
    m = eo.from_official(off, variant)
    assert m.cfg["dim_head"] == size[0] // size[1] and m.cfg["layers"] == 2
    with torch.no_grad():
        np.testing.assert_allclose(m(*ours).numpy(), ref, rtol=0, atol=1e-5 * np.abs(ref).max())
    path = tmp_path / "m32.onnx"
    info = eo.export_onnx(m, path, n_points=ours[0].shape[1], fp16=False)
    assert (info["plugin"] == []) == (size in SUPPORTED) and len(info["plugin"]) <= 1
    got = _run(path, m.input_names, ours)
    assert got.shape == ref.shape
    err = np.abs(got - ref).max() / np.abs(ref).max()
    assert err < 1e-5, err
    # the state dict path gives the same module
    m2 = eo.from_official(off.state_dict(), variant, unified_pos=unified, ref=4)
    for (k, a), (k2, b) in zip(m.state_dict().items(), m2.state_dict().items()):
        assert k == k2 and torch.equal(a, b), k


@pytest.mark.parametrize("variant,unified,size", CASES)
def test_fp16_export_is_found_and_fused(official, tmp_path, variant, unified, size):
    off = _official_model(official, variant, unified, size)
    _, ours = _inputs(variant, unified)
    m = eo.from_official(off, variant)
    path = tmp_path / "m16.onnx"
    info = eo.export_onnx(m, path, n_points=ours[0].shape[1], fp16=True)
    assert info["layers_found"] == 2
    model = onnx.load(str(path))
    for L in fuse.find_layers(
        model, check_sizes=False
    ):  # the plugin's inputs: Ws (dh, G), tau (1, H, 1, 1)
        inits = {i.name: i for i in model.graph.initializer}
        assert list(inits[L["Ws"]].dims) == [size[0] // size[1], size[2]]
        assert list(inits[L["tau"]].dims) == [1, size[1], 1, 1]
    if size in SUPPORTED:
        assert fuse.fuse_model(model)[1] == 2
    else:  # the rewrite refuses sizes the plugins cannot run; the host check rewrites them anyway
        with pytest.raises(ValueError, match="got head size 32, G 8"):
            fuse.fuse_model(model)
    fm, n = fuse.fuse_model(model, check_sizes=False)
    assert n == 2
    args16 = tuple(
        a if nm == "pos" else a.half() for nm, a in zip(m.input_names, ours)
    )  # positions stay FP32
    feeds = dict(zip(m.input_names, [a.numpy() for a in args16]))
    (y16,) = ReferenceEvaluator(model).run(None, feeds)
    (yf,) = ReferenceEvaluator(fm, new_ops=reference_ops()).run(None, feeds)
    assert y16.dtype == np.float16 and yf.dtype == np.float16
    y16, yf = y16.astype(np.float64), yf.astype(np.float64)
    assert np.linalg.norm(yf - y16) / np.linalg.norm(y16) < 2e-2
    with torch.no_grad():
        y32 = m(*ours).numpy().astype(np.float64)
    assert np.linalg.norm(y16 - y32) / np.linalg.norm(y32) < 3e-2


def test_plugin_support_messages(capsys, tmp_path, official):
    # the official configurations: ShapeNet-Car / AirfRANS (8 heads of 32, 32 slices), Elasticity (8 of 16, 64)
    assert eo.plugin_support(8, 8, 64) == []
    assert eo.plugin_support(8, 32, 32) == []
    assert eo.plugin_support(8, 16, 64) == []
    assert eo.plugin_support(8, 32, 128) == ["128 slices at head size 32 (supported: 16, 32, 64)"]
    assert eo.plugin_support(8, 64, 32) == [
        "head size 64 (the plugins support head sizes 8, 16, 32)"
    ]
    assert len(eo.plugin_support(16, 16, 48)) == 2  # slices and heads
    assert len(eo.plugin_support(16, 4, 48)) == 2  # head size and heads
    off = _official_model(official, "shapenet-car", False, (64, 2, 8))
    eo.export_onnx(eo.from_official(off, "shapenet-car"), tmp_path / "a.onnx", 16)
    out = capsys.readouterr().out
    assert "cannot run this model yet" in out and "8 slices at head size 32" in out
    off = _official_model(official, "shapenet-car", False, (64, 2, 32))
    eo.export_onnx(eo.from_official(off, "shapenet-car"), tmp_path / "b.onnx", 16)
    assert "plugins support this size" in capsys.readouterr().out


def test_refuses_unsupported_models(official):
    st = official["structured-2d"](n_layers=1, n_hidden=32, n_head=4, slice_num=8, H=6, W=5)
    with pytest.raises(eo.UnsupportedModel, match="irregular-mesh"):
        eo.from_official(st, "irregular")
    with pytest.raises(eo.UnsupportedModel, match="convolutions"):
        eo.from_official(st.state_dict(), "irregular", unified_pos=False)
    tm = official["irregular"](n_layers=1, n_hidden=32, n_head=4, slice_num=8, Time_Input=True)
    with pytest.raises(eo.UnsupportedModel, match="Time_Input"):
        eo.from_official(tm, "irregular")
    af = _official_model(official, "airfrans", False, SIZES[0])
    with pytest.raises(eo.UnsupportedModel, match="--variant airfrans"):
        eo.from_official(af, "shapenet-car")
    car = _official_model(official, "shapenet-car", False, SIZES[0])
    with pytest.raises(eo.UnsupportedModel, match="mlp_new"):
        eo.from_official(car, "airfrans")
    sd = dict(car.state_dict())
    sd["blocks.0.Attn.extra"] = torch.zeros(1)
    with pytest.raises(eo.UnsupportedModel, match="not mapped"):
        eo.from_official(sd, "shapenet-car", unified_pos=False)
    with pytest.raises(ValueError, match="unified_pos must be given"):
        eo.from_official(car.state_dict(), "shapenet-car")
    with pytest.raises(eo.UnsupportedModel, match="activation"):
        eo.from_official(car.state_dict(), "shapenet-car", unified_pos=False, act="leaky_relu")


def test_cli(official, tmp_path, capsys):
    car = _official_model(official, "shapenet-car", False, SIZES[0])
    ck = tmp_path / "sd.pt"
    torch.save(car.state_dict(), ck)
    dst = tmp_path / "car.onnx"
    rc = eo.main(
        [str(ck), str(dst), "--variant", "shapenet-car", "--n", "20", "--unified-pos", "0"]
    )
    assert rc == 0 and dst.exists()
    out = capsys.readouterr().out
    assert "fuse.py finds 2/2 layers" in out and "plugins support this size" in out
    whole = tmp_path / "whole.pt"
    torch.save(car, whole)
    with pytest.raises(SystemExit, match="--trust-pickle"):
        eo.main([str(whole), str(dst), "--variant", "shapenet-car", "--n", "20"])


def test_untrained_official_model_exports(official, tmp_path):
    """At the official initialisation every layer has temperature 0.5 and zero biases; the exporter stores
    such equal parameters once, and the export puts a copy back for every layer."""
    torch.manual_seed(0)
    off = official["shapenet-car"](
        n_layers=3, n_hidden=32, n_head=4, slice_num=16, space_dim=7, fun_dim=0, out_dim=4
    ).eval()
    m = eo.from_official(off, "shapenet-car")
    info = eo.export_onnx(m, tmp_path / "u16.onnx", 20, fp16=True)
    assert info["layers_found"] == 3
    model = onnx.load(str(tmp_path / "u16.onnx"))
    assert not any(nd.op_type == "Identity" for nd in model.graph.node)
    eo.export_onnx(m, tmp_path / "u32.onnx", 20, fp16=False)
    x = torch.randn(20, 7)
    with torch.no_grad():
        ref = off((types.SimpleNamespace(x=x, pos=None), None)).numpy()
    got = _run(tmp_path / "u32.onnx", ["x"], (x[None],))[0]
    assert np.abs(got - ref).max() / np.abs(ref).max() < 1e-5


def test_cli_reads_a_saved_list_of_models(official, tmp_path, capsys):
    """The official AirfRANS main.py saves a list of models; --member picks one."""
    m1 = _official_model(official, "airfrans", False, SIZES[0], seed=0)
    m2 = _official_model(official, "airfrans", False, SIZES[0], seed=5)
    args = ["--variant", "airfrans", "--n", "20", "--unified-pos", "0", "--fp32"]
    one, two = tmp_path / "one.pt", tmp_path / "two.pt"
    torch.save([m1.state_dict()], one)
    torch.save([m1.state_dict(), m2.state_dict()], two)
    assert eo.main([str(one), str(tmp_path / "a.onnx"), *args]) == 0
    with pytest.raises(SystemExit, match="list of 2 models.*--member"):
        eo.main([str(two), str(tmp_path / "b.onnx"), *args])
    with pytest.raises(SystemExit, match="out of range"):
        eo.main([str(two), str(tmp_path / "b.onnx"), *args, "--member", "2"])
    assert eo.main([str(two), str(tmp_path / "b.onnx"), *args, "--member", "1"]) == 0
    _, ours = _inputs("airfrans", False, N=20)
    with torch.no_grad():
        ref = [eo.from_official(m, "airfrans")(*ours).numpy() for m in (m1, m2)]
    got_a = _run(tmp_path / "a.onnx", ["x"], ours)
    got_b = _run(tmp_path / "b.onnx", ["x"], ours)
    np.testing.assert_allclose(got_a, ref[0], rtol=0, atol=1e-5 * np.abs(ref[0]).max())
    np.testing.assert_allclose(got_b, ref[1], rtol=0, atol=1e-5 * np.abs(ref[1]).max())
    assert np.abs(ref[0] - ref[1]).max() > 1e-2  # the two members differ


def test_member_on_a_single_model_and_a_missing_file(official, tmp_path):
    car = _official_model(official, "shapenet-car", False, SIZES[0])
    ck = tmp_path / "sd.pt"
    torch.save(car.state_dict(), ck)
    args = ["--variant", "shapenet-car", "--n", "20", "--unified-pos", "0"]
    with pytest.raises(SystemExit, match="not a list"):
        eo.main([str(ck), str(tmp_path / "c.onnx"), *args, "--member", "0"])
    # a missing file is reported as missing, not as "not a plain state dict"
    with pytest.raises(FileNotFoundError):
        eo.main([str(tmp_path / "absent.pt"), str(tmp_path / "d.onnx"), *args])


def test_instance_variant_by_official_name(official):
    """A ShapeNet-Car instance has the irregular-mesh model's parameters; its __name__ tells them apart."""
    car = _official_model(official, "shapenet-car", True, SIZES[0])
    assert car.__name__ == "UniPDE_3D"
    with pytest.raises(eo.UnsupportedModel, match="--variant shapenet-car"):
        eo.from_official(car, "irregular")
    irr = official["irregular"](
        n_layers=1, n_hidden=32, n_head=4, slice_num=8, unified_pos=1, ref=4
    )
    assert irr.__name__ == "Transolver_1D"
    with pytest.raises(eo.UnsupportedModel, match="--variant irregular"):
        eo.from_official(irr, "shapenet-car")
    # the state dicts cannot be told apart, and are accepted as given
    eo.from_official(car.state_dict(), "shapenet-car", unified_pos=True, ref=4)


def test_cli_reads_a_saved_list_of_whole_modules(official, tmp_path):
    """The official AirfRANS main.py form: torch.save([model, ...]) of whole modules."""
    m1 = _official_model(official, "airfrans", False, SIZES[0], seed=0)
    m2 = _official_model(official, "airfrans", False, SIZES[0], seed=5)
    ck = tmp_path / "models.pt"
    torch.save([m1, m2], ck)
    args = ["--variant", "airfrans", "--n", "20", "--fp32"]
    with pytest.raises(SystemExit, match="--trust-pickle"):
        eo.main([str(ck), str(tmp_path / "a.onnx"), *args, "--member", "1"])
    with pytest.raises(SystemExit, match="list of 2 models.*--member"):
        eo.main([str(ck), str(tmp_path / "a.onnx"), *args, "--trust-pickle"])
    assert (
        eo.main([str(ck), str(tmp_path / "a.onnx"), *args, "--trust-pickle", "--member", "1"]) == 0
    )
    _, ours = _inputs("airfrans", False, N=20)
    with torch.no_grad():
        ref = [eo.from_official(m, "airfrans")(*ours).numpy() for m in (m1, m2)]
    got = _run(tmp_path / "a.onnx", ["x"], ours)
    np.testing.assert_allclose(got, ref[1], rtol=0, atol=1e-5 * np.abs(ref[1]).max())
    assert np.abs(got - ref[0]).max() > 1e-2  # member 1, not member 0


# ---- dynamic N (export_onnx(dynamic_n=True)): one ONNX for every point count ---------------------------------
DYN_CASES = [
    (v, u, s)
    for v in ("shapenet-car", "airfrans", "irregular")
    for u in (False, True)
    for s in [(32, 4, 16), (64, 2, 32)]
]
DYN_TRACE_N = 53  # differs from every model dimension and from the two N checked


def _n_dims(model):
    """Names of the tensors with a dimension that is not a fixed number (inputs, outputs, value_info)."""
    g = model.graph
    return {
        v.name
        for v in (*g.input, *g.output, *g.value_info)
        if any(not d.HasField("dim_value") for d in v.type.tensor_type.shape.dim)
    }


@pytest.mark.parametrize("variant,unified,size", DYN_CASES)
def test_dynamic_n_fuses_every_layer_and_matches_static(official, tmp_path, variant, unified, size):
    """The dynamic graph, traced at one N, is fused in every layer and, at two other N, gives the output of
    the static graph exported at that N: unfused against unfused and fused against fused (plugins by the NumPy
    reference), bit for bit."""
    off = _official_model(official, variant, unified, size)
    m = eo.from_official(off, variant)
    pd = tmp_path / "dyn.onnx"
    info = eo.export_onnx(m, pd, n_points=DYN_TRACE_N, fp16=True, dynamic_n=True)
    assert info["dynamic_n"] and info["layers_found"] == 2
    dyn = onnx.load(str(pd))
    for v in (*dyn.graph.input, *dyn.graph.output):
        d = v.type.tensor_type.shape.dim
        assert d[0].dim_value == 1 and d[1].dim_param == "n_points", v.name
    fdyn, n = fuse.fuse_model(dyn, check_sizes=False)
    assert n == 2
    ops = [nd.op_type for nd in fdyn.graph.node]
    assert ops.count("TransolverSliceAgg") == 2 and ops.count("TransolverDeslice") == 2
    # the slice softmax, the FP32 slice sums and the run-time ones column are gone from the fused graph: one
    # Softmax per layer is left (the attention among the slice tokens), and nothing makes a constant from a shape
    assert ops.count("Softmax") == 2 and "ConstantOfShape" not in ops
    # each plugin reads P, the input projection's output, as in the static graph
    stat_layers = None
    for N in (41, 97):
        _, ours = _inputs(variant, unified, N=N)
        args16 = tuple(a if nm == "pos" else a.half() for nm, a in zip(m.input_names, ours))
        feeds = dict(zip(m.input_names, [a.numpy() for a in args16]))
        ps = tmp_path / f"static_{N}.onnx"
        eo.export_onnx(m, ps, n_points=N, fp16=True)
        stat = onnx.load(str(ps))
        assert not {i.name for i in stat.graph.input} & _n_dims(stat)  # the static graph is static
        fstat, ns = fuse.fuse_model(stat, check_sizes=False)
        assert ns == 2
        stat_layers = [
            {k: L[k] for k in ("Ws", "bs", "tau")}
            for L in fuse.find_layers(stat, check_sizes=False)
        ]
        (y_s,) = ReferenceEvaluator(stat).run(None, feeds)
        (y_d,) = ReferenceEvaluator(dyn).run(None, feeds)
        (yf_s,) = ReferenceEvaluator(fstat, new_ops=reference_ops()).run(None, feeds)
        (yf_d,) = ReferenceEvaluator(fdyn, new_ops=reference_ops()).run(None, feeds)
        assert y_d.shape == y_s.shape == (1, N, 4) and y_d.dtype == np.float16
        np.testing.assert_array_equal(y_d, y_s)
        np.testing.assert_array_equal(yf_d, yf_s)
        assert np.isfinite(yf_d.astype(np.float64)).all()
    # the same slice parameters reach the plugins in both graphs
    dyn_inits = {i.name: onnx.numpy_helper.to_array(i) for i in dyn.graph.initializer}
    stat_inits = {i.name: onnx.numpy_helper.to_array(i) for i in stat.graph.initializer}
    for Ld, Ls in zip(fuse.find_layers(dyn, check_sizes=False), stat_layers):
        for k in ("Ws", "bs", "tau"):
            np.testing.assert_array_equal(dyn_inits[Ld[k]], stat_inits[Ls[k]])


def test_dynamic_n_graph_holds_no_constant_of_the_traced_size(official, tmp_path):
    """The static export carries N in its reshape targets and an N-sized ones constant; the dynamic one does
    not, and its typed constants do not grow with the traced N."""
    off = _official_model(official, "airfrans", True, (32, 4, 16))
    m = eo.from_official(off, "airfrans")

    def const_shapes(path):
        """Shapes of every initializer and Constant node, and the values of the small integer ones."""
        g = onnx.load(str(path)).graph
        ts = list(g.initializer) + [
            a.t
            for nd in g.node
            if nd.op_type == "Constant"
            for a in nd.attribute
            if a.name == "value"
        ]
        arrs = [onnx.numpy_helper.to_array(t) for t in ts]
        ints = [v for a in arrs if a.dtype.kind in "iu" and a.size <= 8 for v in a.ravel().tolist()]
        return [a.shape for a in arrs], ints

    sizes = {}
    for N in (53, 211):
        p = tmp_path / f"d{N}.onnx"
        eo.export_onnx(m, p, n_points=N, fp16=True, dynamic_n=True)
        shapes, ints = const_shapes(p)
        sizes[N] = sum(int(np.prod(s)) for s in shapes)
        assert all(N not in s for s in shapes) and N not in ints
    assert sizes[53] == sizes[211]
    p = tmp_path / "s211.onnx"
    eo.export_onnx(m, p, n_points=211, fp16=True)
    shapes, ints = const_shapes(p)
    # what the dynamic export avoids: the (1, H, N, 1) FP32 ones column and N in the reshape targets
    assert (1, 4, 211, 1) in shapes and 211 in ints


def test_dynamic_n_refuses_a_traced_size_equal_to_a_model_dimension(official, tmp_path):
    off = _official_model(official, "shapenet-car", False, (32, 4, 16))
    m = eo.from_official(off, "shapenet-car")
    with pytest.raises(RuntimeError, match="holds the traced N 32"):
        eo.export_onnx(m, tmp_path / "bad.onnx", n_points=32, fp16=True, dynamic_n=True)


def test_dynamic_n_cli(official, tmp_path, capsys):
    off = _official_model(official, "irregular", False, (32, 4, 16))
    ck = tmp_path / "sd.pt"
    torch.save(off.state_dict(), ck)
    dst = tmp_path / "cli.onnx"
    rc = eo.main([str(ck), str(dst), "--variant", "irregular", "--n", "53", "--unified-pos", "0",
                  "--ref", "4", "--dynamic-n"])  # fmt: skip
    assert rc == 0 and "N dynamic (traced at 53)" in capsys.readouterr().out
    g = onnx.load(str(dst)).graph
    assert g.input[0].type.tensor_type.shape.dim[1].dim_param == "n_points"
