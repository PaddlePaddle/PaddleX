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


"""Exercise the actual worker shell and selection without installing Paddle."""

import os
import runpy
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = runpy.run_path(str(ROOT / "tools/prepare_gpu_ci.py"))

DRIVER = r"""
BASE_PATH=$PWD
get_device_list() { echo "$DEVICE_ID"; }
func_parser_value() { echo "$1"; }
check_pipeline() { echo "PIPE $1 $CUDA_VISIBLE_DEVICES $FIRST_ID"; }
train() {
    mode=train
    device_info=$(get_device_list)
    echo "TRAIN $module_name $CUDA_VISIBLE_DEVICES $device_info $FIRST_ID"
    if [[ "$FAIL" == "$DEVICE_ID" ]]; then exit 17; fi
}
echo INSTALL
IFS=$' '
black_list_file=black_list.txt
for name in $MODULES; do
    lines=("$name")
    line_num=0
    module_name=$(func_parser_value "${lines[line_num]}")
    train
done
if [[ $LOCAL_RUN_WO_PIPLINE == 1 ]];then
    exit 0
fi
for pipeline_name in $PIPELINES; do
    check_pipeline $pipeline_name "" "" $input
done
"""


def configure(tmp_path, monkeypatch, pr="5313", scope="", devices="0,1"):
    monkeypatch.setenv("AGILE_PULL_ID", pr)
    monkeypatch.setenv("TEST_RANGE", scope)
    monkeypatch.setenv("DEVICE_ID", devices)
    (tmp_path / "black_list.txt").write_text("Pipeline:PP-StructureV3\n")
    (tmp_path / "pipeline_config.txt").write_text("ocr: PP-StructureV3: demo\n")
    driver = tmp_path / "ci_run.sh"
    driver.write_text(DRIVER)
    ADAPTER["prepare"](driver)
    return driver


@pytest.mark.parametrize("fail", ["", "0", "1"])
def test_workers(tmp_path, monkeypatch, fail):
    driver = configure(tmp_path, monkeypatch)
    (tmp_path / "tools").symlink_to(ROOT / "tools", target_is_directory=True)
    p = subprocess.run(
        ["bash", str(driver)],
        cwd=tmp_path,
        env=dict(
            os.environ,
            MODULES="image_classification semantic_segmentation text_detection ts_forecast",
            PIPELINES="PP-StructureV3 OCR",
            FAIL=fail,
        ),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert p.returncode == (17 if fail else 0), p.stdout
    assert p.stdout.count("INSTALL") == 1
    if not fail:
        assert sorted(
            line
            for line in p.stdout.splitlines()
            if "|TRAIN " in line or "|PIPE " in line
        ) == [
            "GPU0|TRAIN text_detection 0 0 0",
            "GPU0|TRAIN ts_forecast 0 0 0",
            "GPU1|PIPE OCR 1 0",
            "GPU1|PIPE PP-StructureV3 1 0",
            "GPU1|TRAIN image_classification 1 1 0",
            "GPU1|TRAIN semantic_segmentation 1 1 0",
        ]


@pytest.mark.parametrize(
    "modules,pipelines",
    [
        ("text_detection", "OCR"),
        ("image_classification", "OCR"),
        ("image_classification text_detection", ""),
    ],
)
def test_empty_worker_fails(tmp_path, monkeypatch, modules, pipelines):
    driver = configure(tmp_path, monkeypatch)
    (tmp_path / "tools").symlink_to(ROOT / "tools", target_is_directory=True)
    p = subprocess.run(
        ["bash", str(driver)],
        cwd=tmp_path,
        env=dict(os.environ, MODULES=modules, PIPELINES=pipelines, FAIL=""),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert p.returncode == 1


@pytest.mark.parametrize(
    "pr,scope,devices",
    [
        ("", "", "0,1"),
        ("123", "pipeline", "0,1"),
        ("123", "inference", "0,1"),
        ("123", "", "0"),
    ],
)
def test_keep_serial_driver(tmp_path, monkeypatch, pr, scope, devices):
    assert configure(tmp_path, monkeypatch, pr, scope, devices).read_text() == DRIVER
    assert not (tmp_path / "gpu_suite.sh").exists()


def test_reject_driver_drift(tmp_path):
    for script in (DRIVER.replace("black_list_file", "other"), DRIVER + DRIVER):
        with pytest.raises(ValueError, match="Unexpected PaddleTest"):
            ADAPTER["prepare_parallel"](script, tmp_path)
