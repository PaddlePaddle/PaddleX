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

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from paddlex.inference.pipelines.layout_parsing.pipeline_v2 import (
    _LayoutParsingPipelineV2,
)
from paddlex.inference.pipelines.layout_parsing.utils import remove_overlap_blocks


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("outer_text", ["", "Credit"])
def test_nested_custom_blocks_keep_caption_once(reverse, outer_text):
    pipeline = object.__new__(_LayoutParsingPipelineV2)
    recognize = Mock(return_value=[{"rec_text": "Caption", "rec_score": 1.0}])
    pipeline.general_ocr_pipeline = SimpleNamespace(
        text_rec_model=recognize, text_rec_score_thresh=0.5
    )
    boxes = [
        {"label": "picture", "coordinate": [0, 0, 100, 100]},
        {"label": "headline", "coordinate": [20, 20, 80, 40]},
    ]
    if reverse:
        boxes.reverse()
    poly = np.array([[25, 25], [75, 25], [75, 35], [25, 35]])
    ocr = {
        "rec_boxes": np.array([[25, 25, 75, 35]]),
        "rec_labels": ["text"],
        "rec_texts": ["Caption"],
        "rec_scores": [1.0],
        "dt_polys": [poly],
        "rec_polys": [poly],
    }
    if outer_text:
        ocr["rec_boxes"] = np.vstack([ocr["rec_boxes"], [25, 65, 75, 75]])
        ocr["rec_texts"].append(outer_text)
        ocr["rec_labels"].append("text")
        ocr["rec_scores"].append(1.0)
        ocr["dt_polys"].append(poly + [0, 40])
        ocr["rec_polys"].append(poly + [0, 40])

    blocks = pipeline.get_layout_parsing_res(
        np.zeros((100, 100, 3), dtype=np.uint8),
        {"boxes": []},
        {"boxes": boxes},
        ocr,
        [],
        [],
        [],
        [],
    )

    assert len(blocks) == 2
    assert {b.label: b.content.strip() for b in blocks} == {
        "picture": outer_text,
        "headline": "Caption",
    }
    recognize.assert_not_called()


@pytest.mark.parametrize(
    "outer,inner,coordinate,kept",
    [
        ("image", "text", [20, 20, 80, 40], "text"),
        ("picture", "picture", [20, 20, 80, 40], "picture"),
        ("picture", "headline", [20, 20, 110, 40], "picture"),
        ("picture", "headline", [0, 0, 100, 100], "headline"),
    ],
)
def test_overlap_filter_keeps_existing_label_rules(outer, inner, coordinate, kept):
    boxes = [
        {"label": outer, "coordinate": [0, 0, 100, 100]},
        {"label": inner, "coordinate": coordinate},
    ]
    result = remove_overlap_blocks({"boxes": boxes})
    assert [box["label"] for box in result["boxes"]] == [kept]
