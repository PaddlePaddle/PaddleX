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

import numpy as np
import pytest

from paddlex.inference.pipelines.layout_parsing.layout_objects import LayoutBlock


@pytest.mark.parametrize(
    "columns,expected",
    [
        ([(200, "一"), (200, "二"), (8, ""), (200, "三")], "一二三"),
        ([(200, "一"), (200, "二"), (8, "丶"), (200, "三")], "一二三"),
        (
            [
                (100, "一"),
                (40, "ル"),
                (100, "二"),
                (45, "ビ"),
                (100, "三"),
                (100, "四"),
            ],
            "一二三四",
        ),
        (
            [(250, "题"), (100, "一"), (112, "二"), (118, "三"), (125, "四")],
            "题一二三四",
        ),
        ([(200, "题"), (60, "一")], "题一"),
    ],
    ids=["empty_speck", "speck_with_text", "ruby", "wide_column", "two_columns"],
)
def test_vertical_columns_are_kept(columns, expected):
    # Lay the (width, text) columns out from right to left with a 20 px gap.
    right, boxes = 2000, []
    for width, _ in columns:
        boxes.append(np.array([right - width, 100, right, 2000]))
        right -= width + 20

    block = LayoutBlock(label="text", bbox=[right, 100, 2000, 2000])
    block.update_text_content(
        image=None,
        ocr_rec_res={
            "boxes": boxes,
            "rec_texts": [text for _, text in columns],
            "rec_labels": ["text"] * len(columns),
        },
        text_rec_model=None,
    )

    assert block.direction == "vertical"
    assert block.content == expected
