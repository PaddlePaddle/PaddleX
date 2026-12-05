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

"""Cell-level re-splitting of OCR boxes must follow the table crop, wherever
the table sits on the page (PaddleX #5268).

The models are replaced by stubs. The cells are fixed boxes relative to the
table image, and the text recognizer reports the color painted in the region
it is given, so a split at wrong coordinates shows up in the recognized text.
"""

import types

import numpy as np
import pytest

from paddlex.inference.pipelines.table_recognition.pipeline_v2 import (
    _TableRecognitionPipelineV2,
)

LEFT_TEXT = "KX417"
RIGHT_TEXT = "02.06.2030"
NOTE_TEXT = "note"

# Geometry relative to the table image: one row with two cells.
CELLS = [[10, 10, 270, 60], [280, 10, 540, 60]]
# A text line that the OCR detector merges across both cells.
MERGED_LINE = [12, 12, 538, 58]
# The same line sticking out of the table on the left / top side.
MERGED_LINE_OUTSIDE_LEFT = [-4, 12, 538, 58]
MERGED_LINE_OUTSIDE_TOP = [12, -4, 538, 46]
# A line inside the table but outside every cell.
NOTE_LINE = [300, 80, 400, 95]

TABLE_HTML = [
    "<html>",
    "<body>",
    "<table>",
    "<tr>",
    "<td></td>",
    "<td></td>",
    "</tr>",
    "</table>",
    "</body>",
    "</html>",
]
EXPECTED_HTML = (
    "<html><body><table><tr>"
    "<td>KX417</td><td>02.06.2030</td>"
    "</tr></table></body></html>"
)

BLUE = (255, 0, 0)  # BGR
RED = (0, 0, 255)

PAGE_SHAPE = (1400, 1000, 3)


class _StubModel:
    def __init__(self, result):
        self._result = result

    def __call__(self, *args, **kwargs):
        return [self._result]


class _ColorRecognizer:
    """Report the color painted in the region it is given."""

    def __call__(self, crop):
        assert crop.shape[0] > 0 and crop.shape[1] > 0, "empty crop"
        pixels = crop.reshape(-1, 3)
        blue = np.mean((pixels[:, 0] > 128) & (pixels[:, 2] < 128))
        red = np.mean((pixels[:, 2] > 128) & (pixels[:, 0] < 128))
        if blue >= 0.75:
            return [{"rec_text": LEFT_TEXT}]
        if red >= 0.75:
            return [{"rec_text": RIGHT_TEXT}]
        return [{"rec_text": ""}]


def _pipeline():
    pipeline = _TableRecognitionPipelineV2.__new__(_TableRecognitionPipelineV2)
    pipeline.table_cls_model = _StubModel(
        {"label_names": ["wired_table"], "scores": [0.99]}
    )
    pipeline.wired_table_rec_model = _StubModel(
        {"structure": TABLE_HTML, "bbox": [_points(cell) for cell in CELLS]}
    )
    pipeline.wired_table_cells_detection_model = _StubModel(
        {"boxes": [{"score": 0.95, "coordinate": list(cell)} for cell in CELLS]}
    )
    pipeline.general_ocr_pipeline = types.SimpleNamespace(
        text_rec_model=_ColorRecognizer()
    )
    pipeline.cells_split_ocr = True
    return pipeline


def _points(box):
    x1, y1, x2, y2 = box
    return [x1, y1, x2, y1, x2, y2, x1, y2]


def _scene(table_box, lines):
    """Build the inputs of ``predict_single_table_recognition_res`` the way
    ``predict`` does: the table image is the page cropped at the table box,
    and the OCR boxes are given in page coordinates. ``lines`` holds boxes
    relative to the table box, each with its text."""
    page = np.zeros(PAGE_SHAPE, dtype=np.uint8)
    x0, y0 = int(table_box[0]), int(table_box[1])
    for cell, color in zip(CELLS, (BLUE, RED)):
        page[y0 + cell[1] : y0 + cell[3], x0 + cell[0] : x0 + cell[2]] = color
    table_img = page[y0 : int(table_box[3]), x0 : int(table_box[2])].copy()
    page_lines = [
        [x1 + table_box[0], y1 + table_box[1], x2 + table_box[0], y2 + table_box[1]]
        for x1, y1, x2, y2, _ in lines
    ]
    ocr_res = {
        "rec_boxes": np.array(page_lines, dtype=np.float64).reshape(-1, 4),
        "rec_texts": [text for *_, text in lines],
        "rec_scores": [0.9] * len(lines),
        "rec_polys": [np.zeros((4, 2)) for _ in lines],
        "doc_preprocessor_res": {"output_img": page},
    }
    return table_img, ocr_res


@pytest.mark.parametrize(
    "table_box",
    [
        [0, 0, 550, 200],
        [400, 700, 950, 900],
        [400, 0, 950, 200],
        [0, 700, 550, 900],
        [12.5, 30.25, 562.5, 230.25],
    ],
)
def test_merged_line_is_split_wherever_the_table_sits(table_box):
    table_img, ocr_res = _scene(
        table_box, [MERGED_LINE + [LEFT_TEXT + " " + RIGHT_TEXT]]
    )
    res = _pipeline().predict_single_table_recognition_res(
        table_img, ocr_res, table_box
    )
    assert res["pred_html"] == EXPECTED_HTML


@pytest.mark.parametrize(
    "line", [MERGED_LINE_OUTSIDE_LEFT, MERGED_LINE_OUTSIDE_TOP], ids=["left", "top"]
)
def test_merged_line_crossing_the_table_border(line):
    table_box = [400, 700, 950, 900]
    table_img, ocr_res = _scene(table_box, [line + [LEFT_TEXT + " " + RIGHT_TEXT]])
    res = _pipeline().predict_single_table_recognition_res(
        table_img, ocr_res, table_box
    )
    assert res["pred_html"] == EXPECTED_HTML


def test_split_boxes_are_reported_in_page_coordinates():
    table_box = [400, 700, 950, 900]
    table_img, ocr_res = _scene(
        table_box,
        [MERGED_LINE + [LEFT_TEXT + " " + RIGHT_TEXT], NOTE_LINE + [NOTE_TEXT]],
    )
    res = _pipeline().predict_single_table_recognition_res(
        table_img, ocr_res, table_box
    )
    table_ocr_pred = res["table_ocr_pred"]
    assert table_ocr_pred["rec_texts"] == [LEFT_TEXT, "", RIGHT_TEXT, NOTE_TEXT]
    np.testing.assert_allclose(
        np.array(table_ocr_pred["rec_boxes"]),
        [
            [412, 712, 670, 758],
            [670, 712, 680, 758],
            [680, 712, 938, 758],
            [700, 780, 800, 795],
        ],
    )
    assert res["pred_html"] == EXPECTED_HTML


def test_table_without_ocr_boxes():
    table_box = [400, 700, 950, 900]
    table_img, ocr_res = _scene(table_box, [])
    res = _pipeline().predict_single_table_recognition_res(
        table_img, ocr_res, table_box
    )
    assert res["pred_html"] == " ".join(TABLE_HTML)
    assert res["table_ocr_pred"]["rec_boxes"] == []
