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

from paddlex.inference.pipelines.table_recognition.pipeline_v2 import (
    _TableRecognitionPipelineV2,
)
from paddlex.inference.pipelines.table_recognition.result import (
    SingleTableRecognitionResult,
)

LABELS = ["wired_table", "wireless_table"]


def _predict(table_type):
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    structure = {
        "bbox": [[0, 0, 99, 0, 99, 49, 0, 49]],
        "structure": "<html> <body> <table> <tr> <td></td> </tr> </table> </body> </html>".split(),
    }
    cells = {"boxes": [{"coordinate": [0.0, 0.0, 99.0, 49.0], "score": 0.9}]}
    pipeline = object.__new__(_TableRecognitionPipelineV2)
    pipeline.cells_split_ocr = True
    pipeline.table_cls_model = lambda *args, **kwargs: [
        {"label_names": LABELS, "scores": [label == table_type for label in LABELS]}
    ]
    for kind in ("wired", "wireless"):
        setattr(pipeline, f"{kind}_table_rec_model", lambda *a, **k: [structure])
        setattr(
            pipeline, f"{kind}_table_cells_detection_model", lambda *a, **k: [cells]
        )
    polygon = np.array([[10, 10], [80, 10], [80, 40], [10, 40]])
    ocr = {
        "rec_boxes": np.array([[10, 10, 80, 40]]),
        "rec_polys": [polygon],
        "dt_polys": [polygon],
        "rec_texts": ["text"],
        "rec_scores": [0.9],
        "doc_preprocessor_res": {"output_img": image},
    }
    return pipeline.predict_single_table_recognition_res(image, ocr, [0, 0, 99, 49])


@pytest.mark.parametrize("table_type", LABELS)
def test_result_has_the_selected_branch(table_type):
    result = _predict(table_type)

    assert result["table_type"] == table_type
    assert result.json["res"]["table_type"] == table_type
    assert result.str["res"]["table_type"] == table_type
    assert "text" in result.json["res"]["pred_html"]


def test_results_without_a_classifier_are_unchanged():
    # The first version of the pipeline has no table classifier.
    result = SingleTableRecognitionResult(
        {"cell_box_list": [], "pred_html": "", "table_ocr_pred": {}}
    )

    assert set(result.json["res"]) == {"cell_box_list", "pred_html", "table_ocr_pred"}
