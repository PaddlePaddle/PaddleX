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
BASE_PATH=$PWD/ci
# Shorten only the supervisor poll. Keep the real delays in the slow
# sibling test so it still requires the worker process group to be stopped.
sleep() {
    if [[ "$1" == 1 ]]; then command sleep 0.03; else command sleep "$@"; fi
}
get_device_list() { echo "$DEVICE_ID"; }
func_parser_value() { echo "$1"; }
check_pipeline() {
    echo "PIPE $1 $CUDA_VISIBLE_DEVICES $FIRST_ID"
    if [[ "$FAIL" == "$1" ]]; then exit 19; fi
}
run_command() {
    echo "PREDICT $2 $CUDA_VISIBLE_DEVICES $FIRST_ID"
    if [[ "$FAIL" == "$2" ]]; then exit 17; fi
}
train() {
    mode=train
    device_info=$(get_device_list)
    if [[ $TEST_RANGE == inference ]]; then
        offcial_model_predict_cmd=predict
        run_command ${offcial_model_predict_cmd} ${module_name}
        return
    fi
    echo "TRAIN $module_name $CUDA_VISIBLE_DEVICES $device_info $FIRST_ID"
    if [[ "$FAIL" == "$DEVICE_ID" ]]; then exit 17; fi
}
pip() { echo "INSTALL $*"; [[ $SETUP_FAIL != base ]]; }
paddlex() { echo "SUITES $*"; }
python() { echo "CHECK $*"; [[ $SETUP_FAIL != env ]]; }
PYTHON_PATH=python
MODE=$1
install_pdx_cmd='pip install -e ".[base]"'
eval $install_pdx_cmd || exit 11
install_deps_cmd="paddlex --install -y"
if [[ $TEST_RANGE != "pipeline" || -z $CI_DEBUG ]];then
    eval ${install_deps_cmd}
fi
pip freeze > all_packages.txt
cmd="${PYTHON_PATH} ${BASE_PATH}/tools.py --check_env"
eval $cmd || exit 12
IFS=$' '
black_list_file=black_list.txt
echo "SOURCE ${PADDLE_PDX_MODEL_SOURCE:-unset}"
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
    monkeypatch.setitem(
        ADAPTER["prepare"].__globals__, "needs_distributed", lambda base: False
    )
    tmp_path = tmp_path / "ci"
    tmp_path.mkdir()
    (tmp_path / "black_list.txt").write_text("Pipeline:PP-StructureV3\n")
    (tmp_path / "pipeline_config.txt").write_text("ocr: PP-StructureV3: demo\n")
    driver = tmp_path / "ci_run.sh"
    driver.write_text(DRIVER)
    ADAPTER["prepare"](driver)
    return driver


def run_workers(tmp_path, monkeypatch, scope, modules, pipelines, fail=""):
    driver = configure(tmp_path, monkeypatch, scope=scope)
    (tmp_path / "tools").symlink_to(ROOT / "tools", target_is_directory=True)
    return subprocess.run(
        ["bash", str(driver)],
        cwd=tmp_path,
        env=dict(os.environ, MODULES=modules, PIPELINES=pipelines, FAIL=fail),
        capture_output=True,
        text=True,
        timeout=15,
    )


@pytest.mark.parametrize("fail", ["", "0", "1"])
def test_workers(tmp_path, monkeypatch, fail):
    monkeypatch.delenv("PADDLE_PDX_MODEL_SOURCE", raising=False)
    p = run_workers(
        tmp_path,
        monkeypatch,
        "",
        "image_classification semantic_segmentation text_detection ts_forecast",
        "PP-StructureV3 OCR",
        fail,
    )
    assert p.returncode == (17 if fail else 0), p.stdout
    assert p.stdout.count("INSTALL") == 1
    assert p.stdout.count("SUITES --install -y") == 1
    if not fail:
        assert p.stdout.count("|SOURCE unset") == 2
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
    p = run_workers(tmp_path, monkeypatch, "", modules, pipelines)
    assert p.returncode == 1


@pytest.mark.parametrize(
    "pr,scope,devices",
    [
        ("", "", "0,1"),
        ("", "pipeline", "0,1"),
        ("", "inference", "0,1"),
        ("123", "pipeline", "0"),
        ("123", "inference", "0"),
        ("123", "unknown", "0,1"),
        ("123", "", "0"),
    ],
)
def test_keep_serial_driver(tmp_path, monkeypatch, pr, scope, devices):
    assert configure(tmp_path, monkeypatch, pr, scope, devices).read_text() == DRIVER
    assert not (tmp_path / "ci/gpu_suite.sh").exists()


@pytest.mark.parametrize("scope", ["", "pipeline", "inference"])
def test_parallel_scope_reaches_console(tmp_path, monkeypatch, capsys, scope):
    configure(tmp_path, monkeypatch, scope=scope)
    lines = capsys.readouterr().out.splitlines()
    reporter = runpy.run_path(str(ROOT / "tools/report_gpu_ci.py"))
    report = reporter["ContainerReport"]("PaddleTest")
    for line in lines:
        report.feed(line)
    assert capsys.readouterr().out.splitlines() == ["GPU scope: two single-GPU workers"]


@pytest.mark.parametrize("scope", ["pipeline", "inference"])
@pytest.mark.parametrize("source", [None, "modelscope"])
def test_prediction_workers(tmp_path, monkeypatch, scope, source):
    if source:
        monkeypatch.setenv("PADDLE_PDX_MODEL_SOURCE", source)
    else:
        monkeypatch.delenv("PADDLE_PDX_MODEL_SOURCE", raising=False)
    docs = "OCR PP-StructureV3 layout_parsing table_recognition seal_recognition formula_recognition doc_preprocessor"
    others = "image_classification future_pipeline"
    modules = "text_recognition image_classification"
    p = run_workers(tmp_path, monkeypatch, scope, modules, f"{docs} {others}")
    assert p.returncode == 0, p.stdout
    assert p.stdout.count("INSTALL") == 1
    assert p.stdout.count(f"|SOURCE {source or 'bos'}") == 2
    assert "INSTALL install -e .[base]" in p.stdout
    assert "SUITES" not in p.stdout
    assert p.stdout.count("GPU setup: training suites skipped") == 1
    assert p.stdout.count("tools.py --check_env") == 1
    assert "|TRAIN " not in p.stdout
    expected = [f"GPU1|PIPE {case} 1 0" for case in others.split()]
    lane = 0 if scope == "pipeline" else 1
    expected.extend(f"GPU{lane}|PIPE {case} {lane} 0" for case in docs.split())
    if scope == "inference":
        expected.extend(f"GPU0|PREDICT {case} 0 0" for case in modules.split())
    assert sorted(
        line
        for line in p.stdout.splitlines()
        if "|PIPE " in line or "|PREDICT " in line
    ) == sorted(expected)


@pytest.mark.parametrize(
    "scope,modules,pipelines,fail,status",
    [
        ("inference", "", "OCR", "", 1),
        ("inference", "det", "", "", 1),
        ("pipeline", "det", "OCR", "", 1),
        ("pipeline", "det", "other", "", 1),
        ("inference", "det", "OCR", "det", 17),
        ("inference", "det", "OCR", "OCR", 19),
        ("pipeline", "det", "OCR other", "OCR", 19),
        ("pipeline", "det", "OCR other", "other", 19),
    ],
)
def test_prediction_worker_failure(
    tmp_path, monkeypatch, scope, modules, pipelines, fail, status
):
    p = run_workers(tmp_path, monkeypatch, scope, modules, pipelines, fail)
    assert p.returncode == status, p.stdout


@pytest.mark.parametrize("fail,status", [("base", 11), ("env", 12)])
def test_prediction_setup_failure(tmp_path, monkeypatch, fail, status):
    monkeypatch.setenv("SETUP_FAIL", fail)
    p = run_workers(tmp_path, monkeypatch, "inference", "det", "OCR")
    assert p.returncode == status
    assert "GPU0|" not in p.stdout and "GPU1|" not in p.stdout


@pytest.mark.parametrize(
    "marker", ["[base]", "eval ${install_deps_cmd}", "--check_env", "pip freeze"]
)
def test_prediction_setup_drift(tmp_path, marker):
    with pytest.raises(ValueError, match="prediction setup"):
        ADAPTER["prepare_parallel"](
            DRIVER.replace(marker, "changed"), tmp_path, "pipeline"
        )


def test_reject_prediction_driver_drift(tmp_path):
    with pytest.raises(ValueError, match="Unexpected PaddleTest"):
        ADAPTER["prepare_parallel"](
            DRIVER.replace("offcial_model_predict_cmd", "new_command"),
            tmp_path,
            "inference",
        )


def test_reject_driver_drift(tmp_path):
    for script in (DRIVER.replace("black_list_file", "other"), DRIVER + DRIVER):
        with pytest.raises(ValueError, match="Unexpected PaddleTest"):
            ADAPTER["prepare_parallel"](script, tmp_path)


@pytest.mark.parametrize(
    "paths,expected",
    [
        (["paddlex/repo_apis/base/runner.py"], True),
        (["paddlex/repo_apis/PaddleClas_api/cls/runner.py", "setup.py"], True),
        (["paddlex/modules/base/trainer.py"], True),
        (["paddlex/utils/device.py"], True),
        (["tools/launch_worker.py"], True),
        (["tests/test_distributed.py"], True),
        (["tools/report_gpu_ci.py", ".github/workflows/gpu_v100_ci.yml"], False),
        ([], True),
    ],
)
def test_distributed_selection(paths, expected, monkeypatch):
    def diff(args):
        assert "--no-renames" in args and "-z" in args
        return b"\0".join(os.fsencode(p) for p in paths)

    monkeypatch.setattr(subprocess, "check_output", diff)
    assert ADAPTER["needs_distributed"]("a" * 40) is expected


def test_missing_diff_preserves_distributed(monkeypatch):
    def fail(args):
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(subprocess, "check_output", fail)
    for base in (None, "", "b" * 40):
        assert ADAPTER["needs_distributed"](base)


def test_moved_marker_fails(tmp_path):
    marker = "device_info=$(get_device_list)"
    with pytest.raises(ValueError, match="Unexpected PaddleTest"):
        ADAPTER["prepare_parallel"](DRIVER.replace(marker, "") + marker, tmp_path)


@pytest.mark.parametrize("fail", ["0", "1"])
def test_stop_slow_sibling(tmp_path, monkeypatch, fail):
    driver = configure(tmp_path, monkeypatch)
    (tmp_path / "tools").symlink_to(ROOT / "tools", target_is_directory=True)
    suite = driver.parent / "gpu_suite.sh"
    suite.write_text(
        """
echo "HOME $HOME $PADDLE_HOME"
if [[ "$DEVICE_ID" == "$FAIL" ]]; then sleep 0.25; exit 17; fi
sleep 12
echo "slow worker finished"
"""
    )
    p = subprocess.run(
        ["bash", str(driver)],
        cwd=tmp_path,
        env=dict(os.environ, FAIL=fail),
        capture_output=True,
        text=True,
        timeout=6,
    )
    assert p.returncode == 17
    assert "slow worker finished" not in p.stdout
    for i in ("0", "1"):
        assert f"home-{i}/.cache/paddle" in p.stdout


def test_explicit_suite_keeps_installer(tmp_path, monkeypatch):
    driver = configure(tmp_path, monkeypatch, scope="pipeline")
    (tmp_path / "tools").symlink_to(ROOT / "tools", target_is_directory=True)
    p = subprocess.run(
        ["bash", str(driver), "PaddleX"],
        cwd=tmp_path,
        env=dict(os.environ, PIPELINES="OCR other"),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert p.returncode == 0, p.stdout
    assert "SUITES --install -y" in p.stdout
    assert "training suites skipped" not in p.stdout
