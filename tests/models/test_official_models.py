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

from pathlib import Path

import pytest

from paddlex.inference.utils import official_models as models


@pytest.mark.parametrize(
    "hoster,owner",
    [
        (models._BosModelHoster, None),
        (models._HuggingFaceModelHoster, "PaddlePaddle"),
        (models._ModelScopeModelHoster, "PaddlePaddle"),
        (models._AIStudioModelHoster, "PaddleX"),
    ],
)
@pytest.mark.parametrize(
    "formats,package",
    [(None, "UVDoc_grid_v1"), (("onnx",), "UVDoc_grid_v1_onnx")],
)
def test_uvdoc_package_sources(tmp_path, monkeypatch, hoster, owner, formats, package):
    manager = models._ModelManager()
    manager._save_dir = tmp_path
    manager._hosters = [hoster(tmp_path)]
    monkeypatch.setattr(models, "FILE_LOCK_DIR", tmp_path)
    for old in ("UVDoc", "UVDoc_onnx"):
        (tmp_path / old).mkdir()
    downloads = []

    def snapshot(repo_id, local_dir, **kwargs):
        downloads.append(repo_id)
        Path(local_dir).mkdir()

    def extract(url, parent, name, **kwargs):
        downloads.append(url)
        (parent / name).mkdir()

    monkeypatch.setattr(models.hf_hub, "snapshot_download", snapshot)
    monkeypatch.setattr(models.modelscope, "snapshot_download", snapshot)
    monkeypatch.setattr(models, "aistudio_download", snapshot)
    monkeypatch.setattr(models, "download_and_extract", extract)

    for _ in range(2):
        assert (
            manager.get_model_path("UVDoc", model_formats=formats) == tmp_path / package
        )
    if owner:
        assert downloads == [f"{owner}/{package}"]
    else:
        assert downloads == [f"{hoster.base_url}/{hoster.version}/{package}_infer.tar"]


@pytest.mark.parametrize(
    "name,formats,package",
    [
        ("UVDoc", ("paddle",), "UVDoc_grid_v1"),
        ("UVDoc_onnx", None, "UVDoc_grid_v1_onnx"),
        ("UVDoc", ("paddle", "onnx", "om"), "UVDoc_grid_v1_onnx"),
        ("UVDoc", ("safetensors", "paddle_dyn"), "UVDoc_safetensors"),
        ("UVDoc", ("safetensors",), "UVDoc_safetensors"),
        ("PP-OCRv5_mobile_det", None, "PP-OCRv5_mobile_det"),
        ("PP-OCRv5_mobile_det", ("onnx",), "PP-OCRv5_mobile_det_onnx"),
    ],
)
def test_official_model_cache(tmp_path, name, formats, package):
    manager = models._ModelManager()
    manager._save_dir = tmp_path
    manager._hosters = []
    for cached in ("UVDoc", "UVDoc_onnx", package):
        (tmp_path / cached).mkdir()
    assert manager.get_model_path(name, model_formats=formats) == tmp_path / package


@pytest.mark.parametrize("paddle_cached", [False, True])
def test_uvdoc_hpi_with_onnx_cache(tmp_path, monkeypatch, paddle_cached):
    from paddlex.inference.models import _resolve_local_model_dir
    from paddlex.inference.models.engines.hpi import HPIEngine

    onnx_dir = tmp_path / "UVDoc_grid_v1_onnx"
    onnx_dir.mkdir()
    paddle_dir = tmp_path / "UVDoc_grid_v1"
    if paddle_cached:
        paddle_dir.mkdir()
    hoster = models._BosModelHoster(tmp_path)
    monkeypatch.setattr(models.official_models, "_save_dir", tmp_path)
    monkeypatch.setattr(models.official_models, "_hosters", [hoster])
    monkeypatch.setattr(models, "FILE_LOCK_DIR", tmp_path)
    downloads = []

    def download(name, path):
        downloads.append(name)
        path.mkdir()

    monkeypatch.setattr(hoster, "_download", download)

    def resolve(**config):
        return _resolve_local_model_dir(
            inference_engine=HPIEngine(),
            engine_config=config,
            model_name="UVDoc",
            model_dir=None,
            model_dir_resolved=None,
        )

    assert resolve(auto_config=True) == paddle_dir
    assert resolve(auto_config=False, backend="onnxruntime") == onnx_dir
    assert downloads == ([] if paddle_cached else ["UVDoc_grid_v1"])


@pytest.mark.parametrize(
    "fmt,package", [("paddle", "UVDoc_grid_v1"), ("onnx", "UVDoc_grid_v1_onnx")]
)
def test_uvdoc_hoster_fallback(tmp_path, monkeypatch, fmt, package):
    manager = models._ModelManager()
    manager._save_dir = tmp_path
    bos = models._BosModelHoster(tmp_path)
    ms = models._ModelScopeModelHoster(tmp_path)
    manager._hosters = [bos, ms]
    monkeypatch.setattr(models, "FILE_LOCK_DIR", tmp_path)
    attempts = []

    def missing(name, path):
        attempts.append(("bos", name))
        response = models.requests.Response()
        response.status_code = 404
        raise models.requests.HTTPError(response=response)

    def download(name, path):
        attempts.append(("modelscope", name))
        path.mkdir()

    monkeypatch.setattr(bos, "_download", missing)
    monkeypatch.setattr(ms, "_download", download)
    assert manager.get_model_path("UVDoc", model_formats=(fmt,)) == tmp_path / package
    assert attempts == [("bos", package), ("modelscope", package)]
