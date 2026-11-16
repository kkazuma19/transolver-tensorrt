# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""The official Transolver model files (github.com/thuml/Transolver, MIT) at the commit ``export_official`` maps,
fetched at run time and checked by sha256; used by the export tests and by ``verify/make_models.py``.

No line of the official code is stored here: ``fetch`` downloads the files as published, ``load_classes``
imports them. If ``timm`` or ``einops`` is not installed, two stand-ins are put in front of the import:
``trunc_normal_`` (initialisation only) and ``rearrange`` for the one pattern the forward uses,
'b h n d -> b n (h d)'.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import os
import sys
import types
import urllib.error
import urllib.request
from pathlib import Path

from export_official import OFFICIAL_COMMIT

FILES = {
    "Car-Design-ShapeNetCar/models/Transolver.py": (
        "9dbea9edae30b0d8484a458b4bdb9b33427e9fda815c8011d64f19fb50e14ffa"
    ),
    "Airfoil-Design-AirfRANS/models/Transolver.py": (
        "1d0c1b932411ac408d8d00ca047d7f875c3176e7b001db802d30c065a7416d74"
    ),
    "PDE-Solving-StandardBenchmark/model/Transolver_Irregular_Mesh.py": (
        "5259759f7ecc6a954c8442ac8359990b9f242f1437c452c69e5e0f03549b5311"
    ),
    "PDE-Solving-StandardBenchmark/model/Transolver_Structured_Mesh_2D.py": (
        "d4b0db8a52c26ba6433f45a232947b380dfbaa4a31eac413a5e03fbef151acfc"
    ),
    "PDE-Solving-StandardBenchmark/model/Physics_Attention.py": (
        "4fc710f6f96788fb59cb19fab8d64873d3d16e9e182f12a544d451c74c548cc7"
    ),
    "PDE-Solving-StandardBenchmark/model/Embedding.py": (
        "1371e3c234d2d29be783ee817ecc7e65e8e0b36024b95b6c3c256b2054a9720d"
    ),
}
URL = "https://raw.githubusercontent.com/thuml/Transolver/{commit}/{path}"
ENV = "TRANSOLVER_OFFICIAL_SRC"


class OfficialCodeUnavailable(OSError):
    """The official files could not be downloaded (offline)."""


def source_dir(dst: Path) -> Path:
    """The official files, checked: ``$TRANSOLVER_OFFICIAL_SRC`` (a clone at ``OFFICIAL_COMMIT``) if set, else
    downloaded into ``dst``. Raises ``OfficialCodeUnavailable`` when offline, ``AssertionError`` on a file whose
    sha256 is not the one at the pinned commit."""
    env = os.environ.get(ENV)
    if env:
        root = Path(env)
    else:
        root = Path(dst)
        for rel in FILES:
            out = root / rel
            if out.is_file() and hashlib.sha256(out.read_bytes()).hexdigest() == FILES[rel]:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            url = URL.format(commit=OFFICIAL_COMMIT, path=rel)
            try:
                with urllib.request.urlopen(url, timeout=20) as r:
                    out.write_bytes(r.read())
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                raise OfficialCodeUnavailable(
                    f"official Transolver code not available offline ({e})"
                ) from e
    for rel, sha in FILES.items():
        got = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        assert got == sha, f"{rel}: sha256 {got} is not the file at {OFFICIAL_COMMIT[:7]}"
    return root


@contextlib.contextmanager
def import_env(extra_path=None):
    """Stand-ins for timm / einops if missing, and an optional sys.path entry, for one import."""
    import torch

    added = {}
    try:
        importlib.import_module("timm.models.layers")
    except ImportError:
        timm, layers = types.ModuleType("timm"), types.ModuleType("timm.models.layers")
        models = types.ModuleType("timm.models")
        layers.trunc_normal_ = lambda t, std=1.0: torch.nn.init.trunc_normal_(t, std=std)
        timm.models, models.layers = models, layers
        added.update({"timm": timm, "timm.models": models, "timm.models.layers": layers})
    try:
        importlib.import_module("einops")
    except ImportError:
        ein = types.ModuleType("einops")

        def rearrange(t, pattern):
            assert pattern == "b h n d -> b n (h d)", pattern
            b, h, n, d = t.shape
            return t.permute(0, 2, 1, 3).reshape(b, n, h * d)

        ein.rearrange, ein.repeat = rearrange, None
        added["einops"] = ein
    for k, v in added.items():
        sys.modules.setdefault(k, v)
    if extra_path:
        sys.path.insert(0, str(extra_path))
    try:
        yield
    finally:
        if extra_path:
            sys.path.remove(str(extra_path))
        for k in added:
            sys.modules.pop(k, None)


def load_classes(root: Path) -> dict:
    """The official classes: {variant: class} for the three ``export_official`` variants, plus
    ``structured-2d`` (the structured-mesh 2-D model, which the export refuses)."""
    root = Path(root)
    out = {}
    for variant, rel, cls in (
        ("shapenet-car", "Car-Design-ShapeNetCar/models/Transolver.py", "Model"),
        ("airfrans", "Airfoil-Design-AirfRANS/models/Transolver.py", "Transolver"),
    ):
        spec = importlib.util.spec_from_file_location(
            f"thuml_{variant.replace('-', '_')}", root / rel
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod  # so that a whole module can be pickled (test_cli)
        with import_env():
            spec.loader.exec_module(mod)
        out[variant] = getattr(mod, cls)
    with import_env(root / "PDE-Solving-StandardBenchmark"):
        irr = importlib.import_module("model.Transolver_Irregular_Mesh")
        st2 = importlib.import_module("model.Transolver_Structured_Mesh_2D")
    for k in [k for k in sys.modules if k == "model" or k.startswith("model.")]:
        sys.modules.pop(k)
    out["irregular"], out["structured-2d"] = irr.Model, st2.Model
    return out
