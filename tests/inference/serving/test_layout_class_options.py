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

import json

import numpy as np
import pytest

from paddlex.inference.models.layout_analysis.processors import LayoutAnalysisProcess
from paddlex.utils.deps import is_extra_available

if not is_extra_available("serving"):
    pytest.skip("PaddleX serving extra is required", allow_module_level=True)

from pydantic import ValidationError

from paddlex.inference.serving.schemas import (
    formula_recognition,
    layout_parsing,
    paddleocr_vl,
    pp_chatocrv3_doc,
    pp_chatocrv4_doc,
    pp_doctranslation,
    pp_structurev3,
    seal_recognition,
)

THRESHOLD_ONLY = [
    formula_recognition.InferRequest,
    layout_parsing.InferRequest,
    seal_recognition.InferRequest,
]
ALL_MAPS = [
    paddleocr_vl.InferRequest,
    pp_chatocrv3_doc.AnalyzeImagesRequest,
    pp_chatocrv4_doc.AnalyzeImagesRequest,
    pp_doctranslation.AnalyzeImagesRequest,
    pp_structurev3.InferRequest,
]
REQUESTS = THRESHOLD_ONLY + ALL_MAPS


def _schema_id(request_type):
    return request_type.__module__.rsplit(".", 1)[-1]


def _from_json(request_type, **options):
    request = request_type.model_validate_json(json.dumps({"file": "page", **options}))
    # HPS serializes and validates the request model again at the worker boundary.
    return request_type.model_validate_json(request.model_dump_json(exclude_none=True))


def _boxes(request, rows):
    postprocess = LayoutAnalysisProcess(
        labels=["title", "image", "text", "number"], scale_size=[100, 100]
    )
    (boxes,) = postprocess(
        [{"boxes": np.asarray(rows, dtype=np.float32)}],
        [{"ori_img_size": (100, 100)}],
        threshold=request.layoutThreshold,
        layout_unclip_ratio=request.layoutUnclipRatio,
        layout_merge_bboxes_mode=request.layoutMergeBboxesMode,
        layout_shape_mode="rect",
        filter_overlap_boxes=False,
    )
    return [(box["cls_id"], box["coordinate"]) for box in boxes]


@pytest.mark.parametrize("request_type", REQUESTS, ids=_schema_id)
def test_class_thresholds_survive_json(request_type):
    request = _from_json(request_type, layoutThreshold={"0": 0, "3": 0.7})
    rows = [
        [0, 0.2, 10, 10, 20, 20],
        [2, 0.8, 30, 30, 40, 40],
        [3, 0.6, 60, 60, 70, 70],
    ]
    assert _boxes(request, rows) == [(0, [10, 10, 20, 20]), (2, [30, 30, 40, 40])]


@pytest.mark.parametrize("request_type", ALL_MAPS, ids=_schema_id)
@pytest.mark.parametrize(
    "ratio, expanded",
    [(2, [35, 35, 55, 55]), (1.4, [38, 38, 52, 52]), ([2, 1], [35, 40, 55, 50])],
)
def test_class_ratios_survive_json(request_type, ratio, expanded):
    request = _from_json(request_type, layoutUnclipRatio={"3": ratio})
    rows = [[2, 0.9, 10, 10, 20, 20], [3, 0.9, 40, 40, 50, 50]]
    assert _boxes(request, rows) == [(2, [10, 10, 20, 20]), (3, expanded)]


@pytest.mark.parametrize("request_type", ALL_MAPS, ids=_schema_id)
@pytest.mark.parametrize("mode", ["large", "small", "union"])
def test_class_merge_modes_survive_json(request_type, mode):
    request = _from_json(request_type, layoutMergeBboxesMode={"3": mode})
    rows = [
        [2, 0.95, 65, 65, 95, 95],
        [2, 0.85, 70, 70, 90, 90],
        [3, 0.95, 20, 20, 50, 50],
        [3, 0.85, 25, 25, 45, 45],
    ]
    assert sorted(_boxes(request, rows)) == sorted(
        [(2, [65, 65, 95, 95]), (2, [70, 70, 90, 90])]
        + ([(3, [20, 20, 50, 50])] if mode != "small" else [])
        + ([(3, [25, 25, 45, 45])] if mode != "large" else [])
    )


@pytest.mark.parametrize("request_type", REQUESTS, ids=_schema_id)
@pytest.mark.parametrize(
    "threshold, ratio, mode",
    [(None, None, None), (0.0, 1.2, "large"), (0.5, [2, 1], "union")],
)
def test_existing_global_and_null_options(request_type, threshold, ratio, mode):
    request = _from_json(
        request_type,
        layoutThreshold=threshold,
        layoutUnclipRatio=ratio,
        layoutMergeBboxesMode=mode,
    )
    assert request.layoutThreshold == threshold
    assert request.layoutUnclipRatio == (
        tuple(ratio) if isinstance(ratio, list) else ratio
    )
    assert request.layoutMergeBboxesMode == mode


def test_omission_empty_and_native_integer_maps():
    request_type = pp_structurev3.InferRequest
    assert request_type(file="page").layoutThreshold is None
    assert request_type(file="page").layoutUnclipRatio is None
    assert request_type(file="page").layoutMergeBboxesMode is None
    request = _from_json(
        request_type, layoutThreshold={}, layoutUnclipRatio={}, layoutMergeBboxesMode={}
    )
    assert (
        request.layoutThreshold,
        request.layoutUnclipRatio,
        request.layoutMergeBboxesMode,
    ) == ({}, {}, {})
    request = request_type(
        file="page",
        layoutThreshold={3: 0.0},
        layoutUnclipRatio={3: (2.0, 1.0)},
        layoutMergeBboxesMode={3: "large"},
    )
    assert request.layoutThreshold == {3: 0.0}
    assert request.layoutUnclipRatio == {3: (2.0, 1.0)}
    assert request.layoutMergeBboxesMode == {3: "large"}


@pytest.mark.parametrize(
    "options",
    [
        {"layoutThreshold": {"text": 0.3}},
        {"layoutThreshold": {"3": 0.3, "03": 0.8}},
        {"layoutThreshold": {"3.5": 0.3}},
        {"layoutThreshold": {"-1": 0.3}},
        {"layoutThreshold": {"3": "0.3"}},
        {"layoutThreshold": {"3": 1.1}},
        {"layoutUnclipRatio": {"3": [2]}},
        {"layoutUnclipRatio": {"3": 0}},
        {"layoutMergeBboxesMode": {"3": "unknown"}},
    ],
)
def test_reject_invalid_class_map_entries(options):
    with pytest.raises(ValidationError):
        _from_json(pp_structurev3.InferRequest, **options)


@pytest.mark.parametrize("request_type", THRESHOLD_ONLY, ids=_schema_id)
@pytest.mark.parametrize(
    "options",
    [{"layoutUnclipRatio": {"3": 2}}, {"layoutMergeBboxesMode": {"3": "large"}}],
)
def test_legacy_scalar_only_fields_do_not_gain_map_support(request_type, options):
    with pytest.raises(ValidationError):
        _from_json(request_type, **options)
