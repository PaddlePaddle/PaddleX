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
