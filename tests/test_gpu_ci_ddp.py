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

"""Check distributed placement against a small PaddleTest catalog."""

import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = runpy.run_path(str(ROOT / "tools/prepare_gpu_ci.py"))
CONFIG = "paddlex/configs/modules/"
MODELS = (
    "image_classification/PP-LCNet_x0_25",
    "image_classification/ResNet18",
    "semantic_segmentation/PP-LiteSeg-T",
    "semantic_segmentation/OCRNet_HRNet-W48",
    "object_detection/PicoDet-S",
    "instance_segmentation/Mask-RT-DETR-L",
    "layout_detection/PicoDet_layout_1x",
    "text_detection/PP-OCRv4_mobile_det",
    "text_recognition/PP-OCRv4_mobile_rec",
    "table_structure_recognition/SLANet",
    "ts_classification/TimesNet_cls",
    "ts_forecast/TiDE",
    "ts_forecast/DLinear",
    "ts_anomaly_detection/AutoEncoder_ad",
)


@pytest.fixture
def catalog(tmp_path):
    (tmp_path / "pr_list.txt").write_text(
        "".join(f"config_path:{CONFIG}{model}.yaml\n" for model in MODELS)
    )
    (tmp_path / "black_list.txt").write_text("Predict:TiDE\n")
    return tmp_path


def test_broad_pr_keeps_all_models_and_only_reserves_distributed_phases(catalog):
    modules = set(ADAPTER["CONSUMERS"])
    expected = ADAPTER["expected_cases"](catalog, "", (modules, None, set()))
    assert expected == {f"{module}/dataset" for module in modules} | {
        f"{model}/{phase}"
        for model in MODELS
        for phase in ("train", "evaluate", "predict", "export")
        if (model, phase) != ("ts_forecast/TiDE", "predict")
    }
    paths = ["paddlex/modules/base/trainer.py"]
    assert ADAPTER["distributed_phases"](paths, modules, expected) == {
        "image_classification/PP-LCNet_x0_25/train",
        "object_detection/PicoDet-S/train",
        "semantic_segmentation/PP-LiteSeg-T/train",
        "semantic_segmentation/PP-LiteSeg-T/evaluate",
        "text_detection/PP-OCRv4_mobile_det/train",
        "text_detection/PP-OCRv4_mobile_det/evaluate",
    }


@pytest.mark.parametrize(
    "paths, phases",
    [
        (
            [
                "paddlex/modules/table_recognition/trainer.py",
                "tests/modules/layout_analysis/test_data.py",
            ],
            {
                "table_structure_recognition/SLANet/train",
                "table_structure_recognition/SLANet/evaluate",
                "layout_detection/PicoDet_layout_1x/train",
            },
        ),
        (
            [CONFIG + "semantic_segmentation/OCRNet_HRNet-W48.yaml"],
            {
                "semantic_segmentation/OCRNet_HRNet-W48/train",
                "semantic_segmentation/OCRNet_HRNet-W48/evaluate",
            },
        ),
        (
            [
                "paddlex/modules/image_classification/trainer.py",
                CONFIG + "image_classification/ResNet18.yaml",
            ],
            {
                "image_classification/PP-LCNet_x0_25/train",
                "image_classification/ResNet18/train",
            },
        ),
        ([CONFIG + "ts_forecast/TiDE.yaml"], set()),
    ],
)
def test_targeted_pr_only_reserves_affected_launchers(catalog, paths, phases):
    selection = ADAPTER["select_cases"](paths, "")
    modules, pipelines, _ = selection
    expected = ADAPTER["expected_cases"](catalog, "", selection)
    assert {f"pipeline/{name}" for name in pipelines} <= expected
    assert ADAPTER["distributed_phases"](paths, modules, expected) == phases


@pytest.mark.parametrize("block", [None, "All", "Train", "Evaluate"])
def test_unavailable_representative_keeps_original_device_policy(catalog, block):
    if block is None:
        (catalog / "pr_list.txt").write_text(
            f"config_path:{CONFIG}semantic_segmentation/OCRNet_HRNet-W48.yaml\n"
        )
    else:
        (catalog / "black_list.txt").write_text(f"{block}:PP-LiteSeg-T\n")
    paths = ["paddlex/modules/semantic_segmentation/trainer.py"]
    selection = ADAPTER["select_cases"](paths, "")
    expected = ADAPTER["expected_cases"](catalog, "", selection)
    # Another model keeps the module selectable even if the representative is missing.
    assert "semantic_segmentation/OCRNet_HRNet-W48/train" in expected
    assert ADAPTER["distributed_phases"](paths, selection[0], expected) is None


def test_specific_launcher_overrides_suite_default(catalog):
    paths = [
        "paddlex/repo_apis/PaddleDetection_api/instance_seg/runner.py",
        "tests/repo_apis/PaddleOCR_api/table_rec/test_runner.py",
    ]
    modules = set(ADAPTER["CONSUMERS"])
    expected = ADAPTER["expected_cases"](catalog, "", (modules, None, set()))
    phases = ADAPTER["distributed_phases"](paths, modules, expected)
    assert "instance_segmentation/Mask-RT-DETR-L/train" in phases
    assert "table_structure_recognition/SLANet/train" in phases
    assert "object_detection/PicoDet-S/train" not in phases
    assert "text_detection/PP-OCRv4_mobile_det/train" not in phases


def test_unknown_module_in_live_catalog_keeps_full_driver(catalog):
    with (catalog / "pr_list.txt").open("a") as f:
        f.write(f"config_path:{CONFIG}new_suite/Model.yaml\n")
    paths = ["paddlex/repo_apis/base/runner.py"]
    assert ADAPTER["prepare_training"]("original", catalog, paths, None) == "original"
    assert not (catalog / "gpu_ddp").exists()


@pytest.mark.parametrize("paths", [[], [CONFIG + "image_classification/Unknown.yaml"]])
def test_missing_diff_or_unlisted_config_keeps_full_driver(catalog, paths):
    selection = ADAPTER["select_cases"](paths, "")
    assert (
        ADAPTER["prepare_training"]("original", catalog, paths, selection) == "original"
    )
    assert not (catalog / "gpu_ddp").exists()


@pytest.mark.parametrize("config", ["new_module/model.yaml", "nested/other/model.yaml"])
def test_unknown_config_does_not_reduce_distributed_coverage_on_broad_pr(
    catalog, config
):
    modules = set(ADAPTER["CONSUMERS"])
    expected = ADAPTER["expected_cases"](catalog, "", (modules, None, set()))
    paths = ["paddlex/engine.py", CONFIG + config]
    assert ADAPTER["distributed_phases"](paths, modules, expected) is None
