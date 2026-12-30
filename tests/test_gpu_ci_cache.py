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


"""Check private worker caches without downloading fixtures or requiring a GPU."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "cache", Path(__file__).resolve().parents[1] / "tools/gpu_ci_cache.py"
)
cache = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cache)


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    root = tmp_path / "snapshot"
    root.mkdir()
    monkeypatch.setattr(cache, "_CACHE", root)
    monkeypatch.setattr(cache, "_DATASETS", tmp_path / "datasets")
    assets = {
        "official_models/UVDoc_grid_v1": {"files": {"model/data": [3, "sha"]}},
        "fonts/demo.ttf": {"bytes": 3},
        "home/.paddleocr/models/demo.pdparams": {"bytes": 3},
        "home/.paddlets/weights/TimesNet.pdparams.tar": {"bytes": 3},
        "home/.paddlets/weights/best_accuracy.pdparams": {"bytes": 3},
        "datasets/demo": {
            "url": "https://example.org/demo.tar",
            "files": {"train.txt": [3, "sha"], "inputs/1.jpg": [3, "sha"]},
        },
    }
    for key, entry in assets.items():
        for leaf in entry.get("files", [""]):
            source = root / key / leaf
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(b"abc")
    (root / "manifest.json").write_text(json.dumps({"format": 1, "assets": assets}))
    return root


def test_private_cache_directories(snapshot, tmp_path):
    for card in ("0", "1"):
        home = tmp_path / card
        pdx = tmp_path / f"cache-{card}"
        env = {"HOME": str(home), "PADDLE_PDX_CACHE_HOME": str(pdx)}
        cache.seed(env)
        cache.seed(env)
        model = pdx / "official_models/UVDoc_grid_v1"
        assert (model / "model/data").samefile(
            snapshot / "official_models/UVDoc_grid_v1/model/data"
        )
        assert (home / ".paddleocr/models/demo.pdparams").samefile(
            snapshot / "home/.paddleocr/models/demo.pdparams"
        )
        assert (pdx / "fonts/demo.ttf").samefile(snapshot / "fonts/demo.ttf")
        assert not (model / "scratch").exists()
        (model / "scratch").touch()
        (pdx / "official_models/new").mkdir()
    assert not (snapshot / "official_models/UVDoc_grid_v1/scratch").exists()
    assert not (snapshot / "official_models/new").exists()


def test_paddlets_unpack_target_is_private(snapshot, tmp_path):
    weights = Path(".paddlets/weights")
    archive = weights / "TimesNet.pdparams.tar"
    output = weights / "best_accuracy.pdparams"
    for card in ("0", "1"):
        home = tmp_path / card
        cache.seed({"HOME": str(home)})
        assert (home / archive).samefile(snapshot / "home" / archive)
        assert not (home / output).exists()
        (home / output).write_bytes(card.encode())
    assert (snapshot / "home" / output).read_bytes() == b"abc"
    assert (tmp_path / "0" / output).read_bytes() == b"0"


def test_partial_model_is_a_miss(snapshot, tmp_path):
    (snapshot / "official_models/UVDoc_grid_v1/model/data").write_bytes(b"a")
    cache.seed({"HOME": str(tmp_path)})
    assert not (tmp_path / ".paddlex/official_models/UVDoc_grid_v1").exists()


def test_private_assets_take_precedence(snapshot, tmp_path):
    root = tmp_path / ".paddlex"
    local = root / "fonts/demo.ttf"
    local.parent.mkdir(parents=True)
    local.write_bytes(b"own")
    model = root / "official_models/UVDoc_grid_v1"
    model.mkdir(parents=True)
    cache.seed({"HOME": str(tmp_path)})
    assert local.read_bytes() == b"own"
    assert not (model / "model/data").exists()


def test_absent_snapshot_is_a_noop(monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "_CACHE", tmp_path / "missing")
    cache.seed({"HOME": str(tmp_path)})
    assert not list(tmp_path.iterdir())


def test_sample_preserves_pinned_digest(snapshot):
    path = snapshot / "samples/demo.png"
    path.parent.mkdir()
    path.write_bytes(b"abc")
    sha = hashlib.sha256(b"abc").hexdigest()
    assert cache.sample("demo.png", sha) == path
    assert cache.sample("missing", sha) is None
    assert cache.sample("demo.png", "different") is None
    assert cache.sample("../fonts/demo.ttf", sha) is None


def test_private_dataset_and_exact_source(snapshot, tmp_path):
    target = cache._DATASETS / "ocr/demo"
    config = tmp_path / "config.yaml"
    config.write_text(f"Global:\n  dataset_dir: {target}/\n")
    assert not cache._dataset(config, "https://example.org/other/demo.tar")
    assert not target.exists()
    assert cache._dataset(config, "https://example.org/demo.tar")
    assert (target / "inputs/1.jpg").read_bytes() == b"abc"
    (target / "train.txt").write_bytes(b"cropped")
    assert (snapshot / "datasets/demo/train.txt").read_bytes() == b"abc"


def test_dataset_miss_defers_to_original_driver(snapshot, monkeypatch):
    args = [
        "--download_dataset",
        "--config_path",
        "changed.yaml",
        "--dataset_url",
        "https://example.org/changed.tar",
    ]
    calls = []
    monkeypatch.setattr(sys, "argv", ["gpu_ci_cache.py", *args])
    monkeypatch.setattr(cache.os, "execv", lambda cmd, argv: calls.append(argv))
    cache.main()
    assert calls == [[sys.executable, "ci/tools.py", *args]]
