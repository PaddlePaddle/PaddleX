# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import sys
from unittest.mock import MagicMock, patch

import pytest

from paddlex.paddlex_cli import _parse_pipeline_config, args_cfg, pipeline_predict


def test_parse_pipeline_config_valid_yaml():
    cfg = _parse_pipeline_config(
        "{pipeline_name: OCR, SubModules: {TextDetection: {model_name: PP-OCRv5_server_det}}}"
    )
    assert cfg["pipeline_name"] == "OCR"
    assert cfg["SubModules"]["TextDetection"]["model_name"] == "PP-OCRv5_server_det"


@pytest.mark.parametrize(
    "raw",
    [
        "[1, 2, 3]",
        "just-a-string",
        "{SubModules: {}}",
        "{pipeline_name: [unclosed",
    ],
)
def test_parse_pipeline_config_invalid(raw):
    with pytest.raises(argparse.ArgumentTypeError):
        _parse_pipeline_config(raw)


def test_args_cfg_rejects_pipeline_and_pipeline_config_together(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "paddlex",
            "--serve",
            "--pipeline",
            "OCR",
            "--pipeline_config",
            "{pipeline_name: OCR}",
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        args_cfg()
    assert exc_info.value.code == 2


def test_args_cfg_accepts_inline_pipeline_config_for_serve(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "paddlex",
            "--serve",
            "--pipeline_config",
            "{pipeline_name: OCR}",
        ],
    )
    parser, _ = args_cfg()
    args = parser.parse_args()
    assert args.serve is True
    assert args.pipeline is None
    assert args.pipeline_config == {"pipeline_name": "OCR"}


def test_pipeline_predict_forwards_inline_config():
    cfg = {"pipeline_name": "OCR"}
    mock_pipeline = MagicMock()
    mock_pipeline.predict.return_value = []
    with patch(
        "paddlex.paddlex_cli.create_pipeline", return_value=mock_pipeline
    ) as mock_create:
        pipeline_predict(
            None,
            "img.jpg",
            None,
            "cpu",
            None,
            None,
            None,
            pipeline_config=cfg,
        )
    mock_create.assert_called_once_with(
        pipeline=None,
        config=cfg,
        engine=None,
        device="cpu",
        use_hpip=None,
        hpi_config=None,
    )
