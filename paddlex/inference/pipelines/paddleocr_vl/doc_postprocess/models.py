# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Model bundle discovery, validation, and instance-scoped loading."""

import hashlib
import json
import os
import pathlib
import shutil
import tarfile
import tempfile
import threading

from filelock import FileLock, Timeout
from requests import RequestException

from .....utils.cache import CACHE_DIR
from .....utils.download import download
from .portable_trees import load_portable_package

ENV_VAR = "PADDLEX_DOC_POSTPROCESS_MODELS"
ALT_ENV_VAR = "PADDLEOCR_DOC_POSTPROCESS_MODELS"
DEFAULT_DIR = pathlib.Path(CACHE_DIR) / "doc_postprocess" / "models"
BUNDLE_NAME = "PaddleOCR-VL-1.8-doc-postprocess-models"
BUNDLE_URL = (
    "https://paddle-model-ecology.bj.bcebos.com/paddlex/PaddleX3.0/doc_postprocess/"
    f"{BUNDLE_NAME}.tar.gz"
)
BUNDLE_SHA256 = "ee04367b724cae6bff928ea6cedcfd2516931132942646aaf336be004b182192"

# family directory -> (model file stem pattern, auxiliary files required)
HEADING_FAMILIES = ("headings", "parents", "spans", "graph")

FAMILIES = {
    "headings": ("fold-{}", ()),
    "parents": ("parent-fold-{}", ()),
    "spans": ("span-fold-{}", ()),
    "graph": ("graph-fold-{}", ()),
    "tables": ("fold-{}", ("manifest.json",)),
    "paragraph-runtime": ("fold-{}", ("manifest.json",)),
    "graphic": ("fold-{}", ("manifest.json",)),
}


class ModelBundleError(RuntimeError):
    """The post-processing model bundle is missing or incomplete."""


def configured_models_dir(models_dir=None):
    """Return the configured local bundle directory, if any."""
    path = models_dir or os.environ.get(ENV_VAR) or os.environ.get(ALT_ENV_VAR)
    return pathlib.Path(path).expanduser() if path else None


def find_models_dir(models_dir=None):
    """Resolve the model bundle directory (it may not exist yet)."""
    return configured_models_dir(models_dir) or DEFAULT_DIR


def read_bundle(root):
    """Read bundle settings from ``bundle.json``, with defaults."""
    settings = {"default_fold": 0}
    path = pathlib.Path(root) / "bundle.json"
    if path.is_file():
        settings.update(json.loads(path.read_text(encoding="utf-8")))
    return settings


def _has_model_stem(directory, stem):
    sf = directory / f"{stem}.safetensors"
    js = directory / f"{stem}.json"
    jb = directory / f"{stem}.joblib"
    return (sf.is_file() and js.is_file()) or jb.is_file()


def problems(root):
    """Return missing file descriptions for a bundle (empty when usable)."""
    root = pathlib.Path(root)
    if not root.is_dir():
        return [f"model directory {root} does not exist"]
    try:
        fold = read_bundle(root)["default_fold"]
    except (OSError, TypeError, ValueError) as error:
        return [f"invalid bundle.json in {root}: {error}"]
    missing = []
    for family, (_, required) in FAMILIES.items():
        directory = root / family
        for name in required:
            if not (directory / name).is_file():
                missing.append(f"{family}/{name}")
    # Runtime routes headings jointly: `final` is used only when all heading families have it.
    all_heading_final = all(
        _has_model_stem(root / family, FAMILIES[family][0].format("final"))
        for family in HEADING_FAMILIES
    )
    if not all_heading_final:
        for family in HEADING_FAMILIES:
            stem = FAMILIES[family][0].format(fold)
            if not _has_model_stem(root / family, stem):
                missing.append(f"{family}/{stem}(.safetensors|.joblib)")
    for family in FAMILIES:
        if family in HEADING_FAMILIES:
            continue
        stem_pattern = FAMILIES[family][0]
        directory = root / family
        candidates = [stem_pattern.format("final"), stem_pattern.format(fold)]
        if not any(_has_model_stem(directory, stem) for stem in candidates):
            missing.append(f"{family}/{candidates[1]}(.safetensors|.joblib)")
    return missing


def check(root):
    """Raise ``ModelBundleError`` unless ``root`` is a usable bundle."""
    missing = problems(root)
    if missing:
        raise ModelBundleError(
            "The PaddleOCR-VL document post-processing models are not available: "
            + "; ".join(missing)
            + f". Set `doc_postprocess_models_dir` or the {ENV_VAR} environment variable "
            "to a model bundle directory, or disable the feature with use_doc_postprocess=False."
        )
    return pathlib.Path(root)


def _extract_official_bundle(archive, destination):
    with tarfile.open(archive, "r:gz") as package:
        for entry in package:
            name = pathlib.PurePosixPath(entry.name)
            if (
                name.is_absolute()
                or not name.parts
                or name.parts[0] != BUNDLE_NAME
                or ".." in name.parts
                or not (entry.isdir() or entry.isfile())
            ):
                raise ModelBundleError(
                    f"Unexpected entry in the official bundle: {name}"
                )
            path = destination.joinpath(*name.parts)
            if entry.isdir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with package.extractfile(entry) as source, path.open("xb") as target:
                    shutil.copyfileobj(source, target)


def download_official_bundle():
    """Install the official VL-1.8 portable bundle into the PaddleX cache."""
    root = DEFAULT_DIR
    try:
        root.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(root.parent / ".models.lock"), timeout=60):
            if not problems(root):
                return root
            # Preserve incomplete or user-managed content already at the default path.
            if root.exists() or root.is_symlink():
                root = root.with_name(f"models-{BUNDLE_SHA256[:12]}")
                if root.exists() or root.is_symlink():
                    return check(root)
            with tempfile.TemporaryDirectory(dir=root.parent) as workdir:
                temporary = pathlib.Path(workdir)
                archive = temporary / f"{BUNDLE_NAME}.tar.gz"
                download(BUNDLE_URL, str(archive), print_progress=False)
                digest = hashlib.sha256()
                with archive.open("rb") as stream:
                    for data in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(data)
                if digest.hexdigest() != BUNDLE_SHA256:
                    raise ModelBundleError("SHA-256 mismatch for the official bundle")
                _extract_official_bundle(archive, temporary)
                check(temporary / BUNDLE_NAME).rename(root)
            return root
    except (OSError, RequestException, Timeout, ValueError, tarfile.TarError) as error:
        raise ModelBundleError(
            f"Unable to install the official VL-1.8 post-processing bundle: {error}"
        ) from error


class ModelStore:
    """Instance-scoped model bundle cache (supports ``.safetensors`` and ``.joblib``)."""

    def __init__(self, root, device="cpu"):
        self.root = pathlib.Path(root).resolve()
        self.device = device
        self._lock = threading.RLock()
        self._cache = {}

    def resolve_model_path(self, path):
        """Given a path (typically ending in ``.joblib`` or stem), pick ``.safetensors`` first."""
        p = pathlib.Path(path)
        stem = p.with_suffix("") if p.suffix in (".joblib", ".safetensors") else p
        sf = stem.with_suffix(".safetensors")
        if sf.is_file() and stem.with_suffix(".json").is_file():
            return sf
        jb = stem.with_suffix(".joblib")
        if jb.is_file():
            return jb
        return p

    def load(self, path):
        resolved = self.resolve_model_path(path)
        key = str(resolved)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                return cached
            if resolved.suffix == ".safetensors":
                # Portable .safetensors tree packages run in pure NumPy on CPU.
                package = load_portable_package(resolved)
            else:
                import joblib

                package = joblib.load(resolved)
                if self.device == "cuda":
                    from .engine import gpu_trees

                    package = gpu_trees.convert_package(package)
            self._cache[key] = package
            return package
