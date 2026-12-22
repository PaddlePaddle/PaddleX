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

import numpy as np
import pytest

from paddlex.inference.models.predictors import GenAIClientPredictor
from paddlex.inference.pipelines.paddleocr_vl.pipeline import _PaddleOCRVLPipeline


@pytest.mark.parametrize(
    "backend,prompt,kwargs,expected",
    [
        (None, "ocr", {}, (112896, 1003520)),
        ("vllm-server", "ocr", {}, (112896, 1003520)),
        ("vllm-server", "spotting", {}, (112896, 1605632)),
        ("llama-cpp-server", "ocr", {}, (None, None)),
        ("llama-cpp-server", "spotting", {}, (None, None)),
        ("llama-cpp-server", "ocr", {"min_pixels": 112896}, (112896, None)),
        (
            "fastdeploy-server",
            "ocr",
            {"vlm_extra_args": {"ocr_max_pixels": 500000}},
            (None, 500000),
        ),
    ],
)
def test_pixel_limits_sent_to_recognizer(
    monkeypatch, backend, prompt, kwargs, expected
):
    model = Mock(spec=GenAIClientPredictor) if backend else Mock()
    if backend:
        model.genai_client.backend = backend
    model.predict = Mock(return_value=[{"result": "x"}])
    monkeypatch.setattr(_PaddleOCRVLPipeline, "create_model", Mock(return_value=model))
    pipeline = _PaddleOCRVLPipeline(
        {
            "pipeline_name": "PaddleOCR-VL-1.8",
            "use_layout_detection": False,
            "use_doc_preprocessor": False,
        }
    )
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    image[8:35, 12:50] = 0
    result = next(pipeline.predict(image, prompt_label=prompt, **kwargs))
    assert "error" not in result
    sent = model.predict.call_args.kwargs
    assert (sent["min_pixels"], sent["max_pixels"]) == expected
