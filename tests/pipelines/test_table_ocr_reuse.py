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

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from paddlex.inference.pipelines.layout_parsing.pipeline_v2 import (
    _LayoutParsingPipelineV2,
)


def test_layout_parsing_v2_reuses_general_ocr_for_table_recognition():
    ocr_pipeline = MagicMock(name="general_ocr")
    table_inner = SimpleNamespace(general_ocr_pipeline=None)
    table_wrapper = SimpleNamespace(_pipeline=table_inner)

    def fake_create_pipeline(cfg, *args, **kwargs):
        name = cfg.get("pipeline_name")
        if name == "OCR":
            return ocr_pipeline
        if name == "table_recognition_v2":
            return table_wrapper
        return MagicMock()

    config = {
        "pipeline_name": "PP-StructureV3",
        "use_doc_preprocessor": False,
        "use_region_detection": False,
        "use_seal_recognition": False,
        "use_table_recognition": True,
        "use_formula_recognition": False,
        "use_chart_recognition": False,
        "SubModules": {
            "LayoutDetection": {"model_name": "PP-DocLayout_plus-L"},
        },
        "SubPipelines": {
            "GeneralOCR": {"pipeline_name": "OCR"},
            "TableRecognition": {
                "pipeline_name": "table_recognition_v2",
                "use_ocr_model": False,
            },
        },
    }

    with (
        patch(
            "paddlex.inference.pipelines.layout_parsing.pipeline_v2.ImageBatchSampler",
            return_value=MagicMock(),
        ),
        patch(
            "paddlex.inference.pipelines.layout_parsing.pipeline_v2.ReadImage",
            return_value=MagicMock(),
        ),
        patch.object(
            _LayoutParsingPipelineV2, "create_model", return_value=MagicMock()
        ),
        patch.object(
            _LayoutParsingPipelineV2,
            "create_pipeline",
            side_effect=fake_create_pipeline,
        ),
    ):
        pipeline = _LayoutParsingPipelineV2(config=config)

    assert pipeline.general_ocr_pipeline is ocr_pipeline
    assert table_inner.general_ocr_pipeline is ocr_pipeline
