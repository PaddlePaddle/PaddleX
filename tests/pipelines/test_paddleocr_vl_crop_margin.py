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

import sys
from unittest.mock import Mock

import numpy as np
import pytest

from paddlex import create_pipeline, paddlex_cli
from paddlex.inference import load_pipeline_config
from paddlex.inference.pipelines.paddleocr_vl.pipeline import _PaddleOCRVLPipeline
from paddlex.utils import deps


@pytest.fixture
def recognizer(monkeypatch):
    model = Mock()
    model.predict.return_value = [{"result": "x"}]
    monkeypatch.setattr(_PaddleOCRVLPipeline, "create_model", Mock(return_value=model))
    return model


def _check_formula(pipeline, recognizer, expected, **kwargs):
    image = np.full((32, 64, 3), 255, dtype=np.uint8)
    image[7:22, 12:52] = 0
    result = next(pipeline.predict(image, prompt_label="formula", **kwargs))
    entry = recognizer.predict.call_args.args[0][0]
    assert entry["query"] == "Formula Recognition:"
    np.testing.assert_array_equal(
        entry["image"], image[7:22, 12:52] if expected else image
    )
    assert result["model_settings"]["use_crop_margin"] is expected


@pytest.mark.parametrize(
    "name,default",
    [
        ("PaddleOCR-VL", True),
        ("PaddleOCR-VL-1.5", True),
        ("PaddleOCR-VL-1.6", True),
        ("PaddleOCR-VL-1.8", False),
    ],
)
@pytest.mark.parametrize("legacy_config", [False, True])
def test_formula_crop_defaults_and_request_override(
    recognizer, name, default, legacy_config
):
    config = load_pipeline_config(name)
    config["use_layout_detection"] = False
    if legacy_config:
        config.pop("use_crop_margin", None)
    pipeline = _PaddleOCRVLPipeline(config)
    _check_formula(pipeline, recognizer, default)
    _check_formula(pipeline, recognizer, not default, use_crop_margin=not default)
    _check_formula(pipeline, recognizer, default, use_crop_margin=None)


@pytest.mark.parametrize("enabled", [False, True])
def test_formula_crop_config_and_explicit_override(recognizer, enabled):
    config = {
        "pipeline_name": "PaddleOCR-VL-1.8" if enabled else "PaddleOCR-VL-1.6",
        "use_layout_detection": False,
        "use_doc_preprocessor": False,
        "use_crop_margin": enabled,
    }
    pipeline = _PaddleOCRVLPipeline(config)
    _check_formula(pipeline, recognizer, enabled)
    _check_formula(pipeline, recognizer, not enabled, use_crop_margin=not enabled)


@pytest.mark.parametrize(
    "name,enabled", [("PaddleOCR-VL-1.6", False), ("PaddleOCR-VL-1.8", True)]
)
def test_create_pipeline_overrides_formula_crop_default(
    monkeypatch, recognizer, name, enabled
):
    # The stub recognizer does not need the full OCR extra.
    monkeypatch.setattr(deps, "require_extra", Mock())
    pipeline = create_pipeline(name, device="cpu", use_crop_margin=enabled)
    _check_formula(pipeline, recognizer, enabled, use_layout_detection=False)
    _check_formula(
        pipeline,
        recognizer,
        not enabled,
        use_layout_detection=False,
        use_crop_margin=not enabled,
    )
    _check_formula(pipeline, recognizer, enabled, use_layout_detection=False)


@pytest.mark.parametrize("enabled", [None, False, True])
def test_cli_forwards_crop_margin(monkeypatch, enabled):
    argv = ["paddlex", "--pipeline", "PaddleOCR-VL-1.8", "--input", "page.png"]
    if enabled is not None:
        argv.extend(["--use_crop_margin", str(enabled)])
    monkeypatch.setattr(sys, "argv", argv)
    predict = Mock()
    monkeypatch.setattr(paddlex_cli, "pipeline_predict", predict)
    paddlex_cli.main()
    assert predict.call_args.kwargs["use_crop_margin"] is enabled


@pytest.mark.parametrize("enabled", [False, True])
def test_only_formula_images_are_trimmed_in_parallel_layout_prep(recognizer, enabled):
    config = load_pipeline_config("PaddleOCR-VL-1.8")
    config.update(
        layout_prep_cpu_workers=2, use_queues=False, merge_layout_blocks=False
    )
    image = np.full((32, 64, 3), 255, dtype=np.uint8)
    image[7:22, 12:52] = 0
    box = {"cls_id": 0, "coordinate": [0, 0, 64, 32], "score": 1.0}
    detector = Mock(
        return_value=[
            {"boxes": [dict(box, label=label)]}
            for label in ("display_formula", "formula_number")
        ]
    )
    recognizer.predict.return_value = [{"result": "x"}, {"result": "1"}]
    pipeline = _PaddleOCRVLPipeline(config, layout_detector=detector)
    results = list(pipeline.predict([image, image], use_crop_margin=enabled))
    formula, number = recognizer.predict.call_args.args[0]
    np.testing.assert_array_equal(
        formula["image"], image[7:22, 12:52] if enabled else image
    )
    np.testing.assert_array_equal(number["image"], image)
    assert results[0]["parsing_res_list"][0].bbox == [0, 0, 64, 32]


@pytest.mark.parametrize("workers", [1, 2])
def test_extreme_layout_crops_keep_content_and_boxes(recognizer, workers):
    config = load_pipeline_config("PaddleOCR-VL-1.8")
    config.update(
        layout_prep_cpu_workers=workers, use_queues=False, merge_layout_blocks=False
    )
    sizes = [(2207, 11), (11, 2207), (2200, 11), (64, 32)]
    images = [np.full((h, w, 3), i, dtype=np.uint8) for i, (w, h) in enumerate(sizes)]
    for image in images:
        image[1:-1, 1:-1] = 255
    boxes = [[0, 0, w, h] for w, h in sizes]
    detector = Mock(
        return_value=[
            {"boxes": [dict(cls_id=22, coordinate=box, score=1.0, label="text")]}
            for box in boxes
        ]
    )
    recognizer.predict.return_value = [{"result": str(i)} for i in range(len(images))]
    pipeline = _PaddleOCRVLPipeline(config, layout_detector=detector)
    results = list(pipeline.predict(images))

    crops = [entry["image"] for entry in recognizer.predict.call_args.args[0]]
    assert [crop.shape[:2] for crop in crops] == [
        (12, 2207),
        (2207, 12),
        (11, 2200),
        (32, 64),
    ]
    assert np.all(crops[0][-1] == 255)
    assert np.all(crops[1][:, -1] == 255)
    for i, (w, h) in enumerate(sizes):
        np.testing.assert_array_equal(crops[i][:h, :w], images[i])
        block = results[i]["parsing_res_list"][0]
        assert block.bbox == boxes[i]
        assert block.content == str(i)


def test_extreme_formula_crop_after_margin_removal(recognizer):
    config = load_pipeline_config("PaddleOCR-VL-1.8")
    config.update(use_layout_detection=False, use_crop_margin=True)
    pipeline = _PaddleOCRVLPipeline(config)
    image = np.full((32, 2209, 3), 255, dtype=np.uint8)
    image[5:9, 1:-1] = 0
    next(pipeline.predict(image, prompt_label="formula"))
    crop = recognizer.predict.call_args.args[0][0]["image"]
    assert crop.shape == (12, 2207, 3)
    assert np.all(crop[:4] == 0)
    assert np.all(crop[4:] == 255)


def test_extreme_spotting_crop_keeps_normalized_coordinates(recognizer):
    config = load_pipeline_config("PaddleOCR-VL-1.8")
    config.update(use_layout_detection=False)
    pipeline = _PaddleOCRVLPipeline(config)
    image = np.zeros((11, 2207, 3), dtype=np.uint8)
    image[:, :10] = 255
    next(pipeline.predict(image, prompt_label="spotting"))
    crop = recognizer.predict.call_args.args[0][0]["image"]
    assert crop.shape == (12, 2207, 3)
    np.testing.assert_array_equal(crop[-1], image[-1])
