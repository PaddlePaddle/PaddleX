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
from unittest.mock import Mock

import pytest

from paddlex.inference.models.common.tokenizer import (
    BertTokenizer,
    tokenizer_utils_base,
)
from paddlex.inference.utils import official_models


@pytest.mark.parametrize("skip_check", [False, True])
def test_retired_source_uses_default_order(monkeypatch, skip_check):
    monkeypatch.setattr(official_models, "MODEL_SOURCE", "aistudio")
    monkeypatch.setattr(official_models, "DISABLE_MODEL_SOURCE_CHECK", skip_check)
    head = Mock(return_value=Mock(ok=True))
    monkeypatch.setattr(official_models.requests, "head", head)

    hosters = official_models._ModelManager()._get_hosters()

    assert [host.alias for host in hosters] == ["huggingface", "modelscope", "bos"]
    checked_urls = [call.args[0] for call in head.call_args_list]
    assert checked_urls == (
        [] if skip_check else [host.healthcheck_url for host in hosters]
    )


@pytest.mark.parametrize(
    "endpoint, status_code, expected",
    [
        ("https://huggingface.co", 200, True),
        ("https://huggingface.co/", 404, False),
        ("https://huggingface.co", 403, False),
        ("https://huggingface.co", 503, False),
        ("https://hub.example.com/hf", 200, True),
        ("https://hub.example.com/hf", 308, True),
        ("https://hub.example.com/hf", 401, True),
        ("https://hub.example.com/hf", 403, True),
        ("https://hub.example.com/hf", 404, True),
        ("https://hub.example.com/hf", 405, True),
        ("https://hub.example.com/hf", 407, False),
        ("https://hub.example.com/hf", 500, False),
        ("https://hub.example.com/hf", 502, False),
        ("https://hub.example.com/hf", 503, False),
    ],
)
def test_huggingface_hoster_healthcheck_statuses(
    monkeypatch, endpoint, status_code, expected
):
    monkeypatch.setattr(
        official_models._HuggingFaceModelHoster, "healthcheck_url", endpoint
    )
    response = Mock(ok=status_code < 400, status_code=status_code)
    monkeypatch.setattr(official_models.requests, "head", Mock(return_value=response))

    assert official_models._HuggingFaceModelHoster.is_available() is expected


def test_huggingface_custom_endpoint_unreachable_returns_false(monkeypatch):
    monkeypatch.setattr(
        official_models._HuggingFaceModelHoster,
        "healthcheck_url",
        "https://hub.example.com/hf",
    )
    monkeypatch.setattr(
        official_models.requests,
        "head",
        Mock(side_effect=ConnectionError("timed out")),
    )

    assert official_models._HuggingFaceModelHoster.is_available() is False


def test_custom_subpath_hf_endpoint_stays_primary_hoster_on_404(monkeypatch):
    custom_endpoint = "https://hub.example.com/hf"
    monkeypatch.setattr(official_models, "MODEL_SOURCE", "huggingface")
    monkeypatch.setattr(official_models, "DISABLE_MODEL_SOURCE_CHECK", False)
    monkeypatch.setattr(
        official_models._HuggingFaceModelHoster, "healthcheck_url", custom_endpoint
    )

    def fake_head(url, timeout):
        if url == custom_endpoint:
            return Mock(ok=False, status_code=404)
        return Mock(ok=True, status_code=200)

    monkeypatch.setattr(official_models.requests, "head", fake_head)

    hosters = official_models._ModelManager()._get_hosters()
    assert [host.alias for host in hosters] == ["huggingface", "modelscope", "bos"]


@pytest.mark.parametrize(
    "source, expected",
    [
        ("huggingface", ["huggingface", "modelscope", "bos"]),
        ("modelscope", ["modelscope", "huggingface", "bos"]),
        ("bos", ["bos"]),
    ],
)
def test_download_falls_back_to_bos(monkeypatch, tmp_path, source, expected):
    monkeypatch.setattr(official_models, "MODEL_SOURCE", source)
    monkeypatch.setattr(official_models, "DISABLE_MODEL_SOURCE_CHECK", True)
    monkeypatch.setattr(official_models, "FILE_LOCK_DIR", tmp_path)
    manager = official_models._ModelManager()
    manager._save_dir = tmp_path
    attempts = []

    def get_model(host, model_name):
        attempts.append(host.alias)
        if host.alias != "bos":
            raise ConnectionError("unavailable")
        return tmp_path / model_name

    monkeypatch.setattr(official_models._BaseModelHoster, "get_model", get_model)
    model_name = "PP-OCRv5_mobile_det"
    assert manager.get_model_path(model_name) == tmp_path / model_name
    assert attempts == expected


def test_retired_tokenizer_option_keeps_local_files(monkeypatch, tmp_path):
    (tmp_path / "vocab.txt").write_text("[UNK]\n[PAD]\n[CLS]\n[SEP]\n[MASK]\nhello\n")
    download = Mock()
    monkeypatch.setattr(tokenizer_utils_base, "download", download)

    tokenizer = BertTokenizer.from_pretrained(tmp_path, from_aistudio=True)

    download.assert_not_called()
    assert tokenizer.convert_tokens_to_ids("hello") == 5
    assert "from_aistudio" not in tokenizer.init_kwargs


@pytest.mark.parametrize(
    "hoster,owner",
    [
        (official_models._BosModelHoster, None),
        (official_models._HuggingFaceModelHoster, "PaddlePaddle"),
        (official_models._ModelScopeModelHoster, "PaddlePaddle"),
    ],
)
@pytest.mark.parametrize(
    "formats,package",
    [(None, "UVDoc_grid_v1"), (("onnx",), "UVDoc_grid_v1_onnx")],
)
def test_uvdoc_package_sources(tmp_path, monkeypatch, hoster, owner, formats, package):
    manager = official_models._ModelManager()
    manager._save_dir = tmp_path
    manager._hosters = [hoster(tmp_path)]
    monkeypatch.setattr(official_models, "FILE_LOCK_DIR", tmp_path)
    for old in ("UVDoc", "UVDoc_onnx"):
        (tmp_path / old).mkdir()
    downloads = []

    def snapshot(repo_id, local_dir, **kwargs):
        downloads.append(repo_id)
        Path(local_dir).mkdir()

    def extract(url, parent, name, **kwargs):
        downloads.append(url)
        (parent / name).mkdir()

    monkeypatch.setattr(official_models.hf_hub, "snapshot_download", snapshot)
    monkeypatch.setattr(official_models.modelscope, "snapshot_download", snapshot)
    monkeypatch.setattr(official_models, "download_and_extract", extract)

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
    manager = official_models._ModelManager()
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
    hoster = official_models._BosModelHoster(tmp_path)
    monkeypatch.setattr(official_models.official_models, "_save_dir", tmp_path)
    monkeypatch.setattr(official_models.official_models, "_hosters", [hoster])
    monkeypatch.setattr(official_models, "FILE_LOCK_DIR", tmp_path)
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
    manager = official_models._ModelManager()
    manager._save_dir = tmp_path
    bos = official_models._BosModelHoster(tmp_path)
    ms = official_models._ModelScopeModelHoster(tmp_path)
    manager._hosters = [bos, ms]
    monkeypatch.setattr(official_models, "FILE_LOCK_DIR", tmp_path)
    attempts = []

    def missing(name, path):
        attempts.append(("bos", name))
        response = official_models.requests.Response()
        response.status_code = 404
        raise official_models.requests.HTTPError(response=response)

    def download(name, path):
        attempts.append(("modelscope", name))
        path.mkdir()

    monkeypatch.setattr(bos, "_download", missing)
    monkeypatch.setattr(ms, "_download", download)
    assert manager.get_model_path("UVDoc", model_formats=(fmt,)) == tmp_path / package
    assert attempts == [("bos", package), ("modelscope", package)]
