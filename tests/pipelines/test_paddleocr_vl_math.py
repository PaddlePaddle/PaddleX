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

from paddlex.inference import load_pipeline_config
from paddlex.inference.pipelines.paddleocr_vl.pipeline import _PaddleOCRVLPipeline


@pytest.mark.parametrize(
    "label,recognized,expected",
    [
        ("text", r"Pay $5 for \( x \), then $2.", "Pay $5 for $x$, then $2."),
        ("text", r"\(a\) and \( b \).", "$a$ and $b$."),
        ("text", r"$5 and $x$ stay as is.", "$5 and $x$ stay as is."),
        ("display_formula", "\\[\n x + y \n\\]", "$$x + y$$"),
        ("display_formula", r"\[\[ x \]\]", "$$x$$"),
        ("formula_number", r"\( (1) \)", "(1)"),
        ("text", r"\( \$5 \) and \[unfinished", r"$\$5$ and \[unfinished"),
    ],
)
def test_math_delimiters(monkeypatch, label, recognized, expected):
    model = Mock()
    model.predict.return_value = [{"result": recognized}]
    monkeypatch.setattr(_PaddleOCRVLPipeline, "create_model", Mock(return_value=model))
    box = {"cls_id": 0, "coordinate": [0, 0, 64, 32], "score": 1.0, "label": label}
    detector = Mock(return_value=[{"boxes": [box]}])
    config = load_pipeline_config("PaddleOCR-VL-1.8")
    config.update(use_queues=False, merge_layout_blocks=False)
    pipeline = _PaddleOCRVLPipeline(config, layout_detector=detector)

    image = np.full((32, 64, 3), 255, dtype=np.uint8)
    image[7:22, 12:52] = 0
    result = next(pipeline.predict(image))
    assert result["parsing_res_list"][0].content == expected
    if label != "formula_number":
        assert result.markdown["markdown_texts"].strip() == expected
