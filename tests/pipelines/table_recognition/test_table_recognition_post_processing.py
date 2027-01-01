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

import re

import numpy as np
import pytest

from paddlex.inference.pipelines.table_recognition.table_recognition_post_processing import (
    get_table_recognition_res,
)


@pytest.mark.parametrize(
    "page_has_text, coincident, use_cells, expected",
    [
        (False, False, True, ["first", "second"]),
        (True, True, True, ["first", "second"]),
        (True, False, False, ["page", ""]),
        (False, False, False, ["", ""]),
    ],
)
def test_table_ocr_source(page_has_text, coincident, use_cells, expected):
    # The wider crop clips to the same page coordinates as the second cell.
    spans = [(0, 42), (0, 40)] if coincident else [(0, 20), (20, 40)]
    structure = {
        "bbox": [[x, 0, end, 0, end, 10, x, 10] for x, end in spans],
        "structure": "<html> <body> <table> <tr> <td></td> <td></td> </tr> </table> </body> </html>".split(),
    }
    ocr = {
        "doc_preprocessor_res": {"output_img": np.zeros((20, 50, 3), dtype=np.uint8)},
        "rec_boxes": np.array([[11, 1, 29, 9]] if page_has_text else []),
        "rec_polys": [[[11, 1], [29, 1], [29, 9], [11, 9]]] if page_has_text else [],
        "rec_texts": ["page"] if page_has_text else [],
        "rec_scores": [1.0] if page_has_text else [],
    }
    result = get_table_recognition_res(
        [10, 0, 50, 20],
        structure,
        ocr,
        ["first", "second"] if use_cells else [],
        use_cells,
    )

    assert re.findall(r"<td>(.*?)</td>", result["pred_html"]) == expected
    assert result["table_ocr_pred"]["rec_texts"] == ocr["rec_texts"]
