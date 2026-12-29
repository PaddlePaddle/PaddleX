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
import re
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
function run_models(){
    config_files=$1
    for config_path in $config_files;do
        model_name=$config_path
        if [[ $model_name == PP-YOLOE_plus-* ]];then
            epochs_iters=5
        elif [[ $model_name == SOLOv2 ]];then
            epochs_iters=10
        fi
        echo "EPOCHS $module_name $model_name -o Train.epochs_iters=${epochs_iters}"
        train
    done
}
train() {
    mode=train
    device_info=$(get_device_list)
    if [[ $TEST_RANGE == inference ]]; then
        offcial_model_predict_cmd=predict
        run_command ${offcial_model_predict_cmd} ${module_name}
        return
    fi
    if [[ -f "$BASE_PATH/gpu_expected" ]]; then
        check_dataset_cmd=dataset
        run_command ${check_dataset_cmd} ${module_name}
        for mode in train evaluate predict export; do
            run_mode_cmd=$mode
            run_command ${run_mode_cmd} ${module_name}
        done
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
    lines=("$name" "${EPOCHS:-2}")
    line_num=0
    module_name=$(func_parser_value "${lines[line_num]}")
    line_num=1
    epochs_iters=$(func_parser_value "${lines[line_num]}")
    run_models "${MODELS:-Example}"
done
if [[ $LOCAL_RUN_WO_PIPLINE == 1 ]];then
    exit 0
fi
for pipeline_name in $PIPELINES; do
    check_pipeline $pipeline_name "" "" $input
done
"""


def configure(
    tmp_path,
    monkeypatch,
    pr="5313",
    scope="",
    devices="0,1",
    paths=("tools/prepare_gpu_ci.py",),
):

    monkeypatch.setenv("AGILE_PULL_ID", pr)
    monkeypatch.setenv("TEST_RANGE", scope)
    monkeypatch.setenv("DEVICE_ID", devices)
    monkeypatch.setitem(
        ADAPTER["prepare"].__globals__, "changed_paths", lambda base: paths
    )
    tmp_path = tmp_path / "ci"
    tmp_path.mkdir()
    (tmp_path / "black_list.txt").write_text("Pipeline:PP-StructureV3\n")
    (tmp_path / "pipeline_config.txt").write_text("ocr: PP-StructureV3: demo\n")
    (tmp_path / "pr_list.txt").write_text(
        "config_path:paddlex/configs/modules/table_structure_recognition/Example.yaml\n"
    )
    driver = tmp_path / "ci_run.sh"
    driver.write_text(DRIVER)
    ADAPTER["prepare"](driver)
    return driver


def run_workers(tmp_path, monkeypatch, scope, modules, pipelines, fail="", **kwargs):
    driver = configure(tmp_path, monkeypatch, scope=scope, **kwargs)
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
        assert p.stdout.count("|SOURCE bos") == 2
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
    expected = DRIVER if scope else ADAPTER["isolate_model_epochs"](DRIVER)
    assert configure(tmp_path, monkeypatch, pr, scope, devices).read_text() == expected
    assert not (tmp_path / "ci/gpu_suite.sh").exists()


@pytest.mark.parametrize(
    "pr,paths,default",
    [
        ("", [], 2),  # manual and nightly
        ("1", ["paddlex/modules/base/trainer.py"], 3),  # distributed
        ("1", ["tools/prepare_gpu_ci.py"], 2),  # parallel
    ],
)
def test_model_epoch_overrides(tmp_path, monkeypatch, pr, paths, default):
    models = "PicoDet-S PP-YOLOE_plus-S RT-DETR-L YOLOX-T SOLOv2 Other"
    monkeypatch.setenv("MODELS", models)
    monkeypatch.setenv("EPOCHS", str(default))
    result = run_workers(
        tmp_path,
        monkeypatch,
        "",
        "object_detection image_classification",
        "OCR",
        pr=pr,
        paths=paths,
    )
    assert result.returncode == 0, result.stdout
    epochs = re.findall(
        r"^(?:GPU[01]\|)?EPOCHS object_detection (\S+) -o Train\.epochs_iters=(\d+)$",
        result.stdout,
        re.MULTILINE,
    )
    assert epochs == list(
        zip(
            models.split(),
            [str(default), "5", str(default), str(default), "10", str(default)],
        )
    )


def test_epoch_adapter_rejects_drift():
    isolate = ADAPTER["isolate_model_epochs"]
    fixed = isolate(DRIVER)
    assert isolate(fixed) == fixed
    loop = "    for config_path in $config_files;do"
    option = "-o Train.epochs_iters=${epochs_iters}"
    for script in (
        DRIVER.replace(loop, ""),
        DRIVER + loop + "\n",
        DRIVER.replace(loop, "") + loop + "\n",
        DRIVER.replace("Train.epochs_iters", "Train.steps"),
        DRIVER.replace(option, "") + option,
        DRIVER.replace("epochs_iters=$(func_parser_value", "steps=$(func_parser_value"),
        DRIVER.replace(loop, "    module_epochs_iters=3\n" + loop),
    ):
        with pytest.raises(ValueError, match="Unexpected PaddleTest epoch setup"):
            isolate(script)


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


@pytest.mark.parametrize("baked", [True, False])
def test_training_setup(tmp_path, monkeypatch, baked):
    if baked:
        monkeypatch.setenv("PDX_CI_BAKED_SUITES", "1")
    else:
        monkeypatch.delenv("PDX_CI_BAKED_SUITES", raising=False)
    monkeypatch.delenv("PADDLE_PDX_MODEL_SOURCE", raising=False)
    result = run_workers(
        tmp_path, monkeypatch, "", "image_classification text_detection", "OCR"
    )
    assert result.returncode == 0, result.stderr
    assert ("INSTALL install --no-deps -e .[base]" in result.stdout) == baked
    assert ("SUITES --install -y" in result.stdout) != baked
    assert "--check_env" in result.stdout
    assert "SOURCE bos" in result.stdout


@pytest.mark.parametrize(
    "marker", ["[base]", "eval ${install_deps_cmd}", "--check_env", "pip freeze"]
)
def test_baked_setup_rejects_drift(marker):
    with pytest.raises(ValueError, match="suite installation"):
        ADAPTER["prepare_environment"](
            DRIVER.replace(marker, "changed"), baked=True, cached=False
        )


def test_cached_dataset_command_preserves_arguments():
    prepare = ADAPTER["prepare_environment"]
    cmd = "python ${BASE_PATH}/tools.py --download_dataset --config_path test --dataset_url url"
    assert prepare(cmd, baked=False, cached=True) == cmd.replace(
        "${BASE_PATH}/tools.py", "tools/gpu_ci_cache.py"
    )
    assert prepare(cmd, baked=False, cached=False) == cmd
    with pytest.raises(ValueError, match="dataset downloader"):
        prepare(cmd + cmd, baked=False, cached=True)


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
    assert ADAPTER["needs_distributed"](ADAPTER["changed_paths"]("a" * 40)) is expected


def test_missing_diff_preserves_distributed(monkeypatch):
    def fail(args):
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(subprocess, "check_output", fail)
    for base in (None, "", "b" * 40):
        assert ADAPTER["needs_distributed"](ADAPTER["changed_paths"](base))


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


TABLE = "table_structure_recognition"
TABLE_MODEL = f"paddlex/inference/models/{TABLE}/processors.py"
TABLE_PIPELINE = "paddlex/inference/pipelines/table_recognition/pipeline.py"
TABLE_TRAIN = "paddlex/modules/table_recognition/trainer.py"
TABLE_CASES = {"layout_parsing", "table_recognition", "PP-StructureV3"}


@pytest.mark.parametrize(
    "scope,paths,phases",
    [
        ("", [TABLE_TRAIN], {"dataset", "train", "evaluate", "predict", "export"}),
        ("inference", [TABLE_MODEL, f"tests/models/test_{TABLE}_res.py"], {"predict"}),
        (
            "pipeline",
            [TABLE_PIPELINE, "tests/pipelines/table_recognition/test_a.py"],
            set(),
        ),
    ],
)
def test_selected_driver(tmp_path, monkeypatch, scope, paths, phases):
    result = run_workers(
        tmp_path,
        monkeypatch,
        scope,
        f"other {TABLE}",
        "OCR layout_parsing table_recognition PP-StructureV3",
        paths=paths,
    )
    assert result.returncode == 0, result.stdout
    assert "PIPE OCR" not in result.stdout
    if not scope:
        assert f"TRAIN {TABLE}  0,1" in result.stdout
        assert f"EPOCHS {TABLE} Example -o Train.epochs_iters=2" in result.stdout
    cases = {"pipeline/" + name for name in TABLE_CASES}
    cases.update(f"{TABLE}/Example/{phase}" for phase in phases - {"dataset"})
    if "dataset" in phases:
        cases.add(f"{TABLE}/dataset")
    for file in ("gpu_completed", "gpu_expected"):
        assert sorted((tmp_path / "ci" / file).read_text().splitlines()) == sorted(
            cases
        )


def test_config_and_module_union():
    config = "paddlex/configs/modules/text_detection/Example.yaml"
    modules, pipelines, configs = ADAPTER["select_cases"]([TABLE_TRAIN, config], "")
    assert modules == {TABLE, "text_detection"}
    assert pipelines == TABLE_CASES | {"OCR", "seal_recognition"}
    assert configs == {config}
    assert ADAPTER["select_cases"](
        ["paddlex/configs/pipelines/ts_forecast.yaml"], "pipeline"
    ) == (set(), {"PP-StructureV3", "ts_forecast"}, set())


def test_union_of_modules_and_consumers():
    modules, pipelines, _ = ADAPTER["select_cases"](
        [
            TABLE_MODEL,
            "paddlex/inference/models/image_classification/predictor.py",
            "tests/models/ts_forecasting/test_result.py",
            "docs/change.md",
        ],
        "inference",
    )
    assert modules == {TABLE, "image_classification", "ts_forecast"}
    assert pipelines == TABLE_CASES | {
        "image_classification",
        "image_multilabel_classification",
        "pedestrian_attribute_recognition",
        "vehicle_attribute_recognition",
        "formula_recognition",
        "OCR",
        "seal_recognition",
        "ts_forecast",
    }


@pytest.mark.parametrize(
    "path",
    [
        "paddlex/inference/models/common/ops.py",
        "paddlex/inference/models/new_module/predictor.py",
        "paddlex/inference/utils/official_models.py",
        "paddlex/modules/base/utils/pdparams2safetensors/inference_meta.py",
        "deploy/new_tool.py",
    ],
)
def test_representative_cases_are_additive(path):
    expected = {"text_recognition", "ts_classification"}
    pipelines = {"OCR", "image_classification", "PP-StructureV3"}
    select = ADAPTER["select_cases"]
    assert select([path], "inference") == (expected, pipelines, set())
    for paths in ([TABLE_MODEL, path], [path, TABLE_MODEL]):
        assert select(paths, "inference") == (
            expected | {TABLE},
            pipelines | TABLE_CASES,
            set(),
        )
    assert select([TABLE_TRAIN, path], "") is None


def test_flat_tests_do_not_widen_coverage():
    select = ADAPTER["select_cases"]
    for scope, source in [
        ("inference", TABLE_MODEL),
        ("pipeline", TABLE_PIPELINE),
        ("", TABLE_TRAIN),
    ]:
        assert select(
            [source, "tests/models/test_new.py", "tests/test_extra.py"], scope
        ) == select([source], scope)


def test_shared_detection_predictors():
    modules, pipelines, _ = ADAPTER["select_cases"](
        ["paddlex/inference/models/object_detection/processors.py"], "inference"
    )
    assert modules == {"object_detection", "layout_detection", "instance_segmentation"}
    assert {
        "small_object_detection",
        "instance_segmentation",
        "table_recognition",
        "PP-StructureV3",
    } <= pipelines


@pytest.mark.parametrize(
    "relative",
    [
        "base.py",
        "_parallel.py",
        "__init__.py",
        "components/common/crop_image_regions.py",
        "components/faisser.py",
    ],
)
def test_shared_pipeline_code_keeps_entire_catalog(relative):
    path = "paddlex/inference/pipelines/" + relative
    select = ADAPTER["select_cases"]
    assert select([path], "pipeline") is None
    assert select([TABLE_PIPELINE, path], "pipeline") is None
    assert select([path, TABLE_MODEL], "inference") is None


def test_shared_pipeline_driver_includes_future_cases(tmp_path, monkeypatch):
    cases = {"PP-StructureV3", "OCR", "image_classification", "ts_forecast", "future"}
    result = run_workers(
        tmp_path,
        monkeypatch,
        "pipeline",
        "text_recognition",
        " ".join(sorted(cases)),
        paths=["paddlex/inference/pipelines/base.py"],
    )
    assert result.returncode == 0, result.stdout
    assert sorted(re.findall(r"GPU[01]\|PIPE (\S+)", result.stdout)) == sorted(cases)
    assert "|TRAIN " not in result.stdout and "|PREDICT " not in result.stdout


def test_shared_document_model_consumers():
    modules, pipelines, _ = ADAPTER["select_cases"](
        ["paddlex/inference/models/doc_vlm/modeling/GOT_ocr_2_0.py"], "inference"
    )
    assert modules == {TABLE, "text_recognition", "ts_classification"}
    assert pipelines == TABLE_CASES | {
        "formula_recognition",
        "OCR",
        "image_classification",
    }


def test_shared_translation_result_consumers():
    modules, pipelines, _ = ADAPTER["select_cases"](
        ["paddlex/inference/pipelines/pp_doctranslation/result.py"], "pipeline"
    )
    assert not modules
    assert pipelines == TABLE_CASES | {"OCR", "image_classification"}


@pytest.mark.parametrize(
    "path",
    [
        "setup.py",
        "paddlex/version.py",
        "paddlex/utils/result_saver.py",
        "paddlex/utils/flags.py",
    ],
)
def test_training_smoke_keeps_consumers(path):
    modules, pipelines, _ = ADAPTER["select_cases"]([path], "")
    assert modules == {"text_recognition", "ts_classification"}
    assert {
        "OCR",
        "image_classification",
        "ts_classification",
        "PP-StructureV3",
    } <= pipelines
    assert ADAPTER["select_cases"](["setup.py", TABLE_MODEL], "") is None


@pytest.mark.parametrize(
    "relative,expected",
    [
        ("common/reader/video_reader.py", {"video_classification"}),
        ("common/batch_sampler/det_3d_batch_sampler.py", {"3d_bev_detection"}),
        (
            "common/result/base_ts_result.py",
            {"ts_forecast", "ts_classification", "ts_anomaly_detection"},
        ),
        (
            "utils/io/readers.py",
            {"video_classification", "ts_classification", "3d_bev_detection"},
        ),
    ],
)
def test_shared_input_keeps_specialized_consumers(relative, expected):
    modules, pipelines, _ = ADAPTER["select_cases"](
        [TABLE_MODEL, f"paddlex/inference/{relative}"], "inference"
    )
    assert modules == {TABLE, "text_recognition", "ts_classification"}
    assert expected | TABLE_CASES <= pipelines


@pytest.mark.parametrize(
    "name", ["pedestrian_attribute_recognition", "vehicle_attribute_recognition"]
)
def test_attribute_config_only_runs_its_own_pipeline(name):
    modules, pipelines, _ = ADAPTER["select_cases"](
        [f"paddlex/configs/pipelines/{name}.yaml"], "pipeline"
    )
    assert not modules
    assert pipelines == {name, "PP-StructureV3"}


def test_mixed_document_pipeline_configs():
    select = ADAPTER["select_cases"]
    config = "paddlex/configs/pipelines/"
    paths = [config + "PP-StructureV3.yaml", config + "table_recognition.yaml"]
    assert select(paths, "pipeline") == (set(), TABLE_CASES, set())
    paths = [config + "doc_preprocessor.yaml", config + "image_classification.yaml"]
    expected = TABLE_CASES | {
        "image_classification",
        "OCR",
        "seal_recognition",
        "formula_recognition",
    }
    assert select(paths, "pipeline") == (set(), expected, set())
    model = "paddlex/inference/models/semantic_segmentation/predictor.py"
    modules, pipelines, _ = select([*paths, model], "inference")
    assert modules == {"semantic_segmentation"}
    assert pipelines == expected | modules


def test_unknown_pipeline_and_mixed_domains():
    select = ADAPTER["select_cases"]
    paths = [TABLE_PIPELINE, "paddlex/inference/pipelines/new/pipeline.py"]
    assert select(paths, "pipeline") == (
        set(),
        TABLE_CASES | {"image_classification", "OCR"},
        set(),
    )
    assert select([], "inference") is None
    assert select(["paddlex/configs/pipelines/not_in_suite.yaml"], "pipeline") is None


@pytest.mark.parametrize(
    "path",
    [
        "paddlex/inference/models/image_classification/modeling/hgnetv2.py",
        "tools/prepare_gpu_ci.py",
        "setup.py",
        "paddlex/repo_apis/base/runner.py",
        "paddlex/modules/image_classification/launch.py",
        "paddlex/modules/base/evaluator.py",
    ],
)
def test_mixed_or_shared_paths_do_not_narrow(path):
    assert ADAPTER["select_cases"]([TABLE_MODEL, path], "inference") is None
    if path != "setup.py":
        assert ADAPTER["select_cases"]([TABLE_TRAIN, path], "") is None


@pytest.mark.parametrize(
    "pr,paths",
    [
        ("", [TABLE_TRAIN]),
        ("1", ["paddlex/configs/modules/table_structure_recognition/Unknown.yaml"]),
        ("1", ["paddlex/modules/ts_forecast/trainer.py"]),
    ],
)
def test_manual_or_missing_catalog_uses_full_driver(tmp_path, monkeypatch, pr, paths):
    driver = configure(tmp_path, monkeypatch, pr=pr, paths=paths)
    assert driver.read_text() == ADAPTER["isolate_model_epochs"](DRIVER)
    assert not (driver.parent / "gpu_expected").exists()


def test_empty_predictions_or_changed_driver(tmp_path):
    (tmp_path / "pr_list.txt").write_text(
        f"config_path:paddlex/configs/modules/{TABLE}/Example.yaml\n"
    )
    blocklist = tmp_path / "black_list.txt"
    selection = ADAPTER["select_cases"]([TABLE_MODEL], "inference")
    blocklist.write_text("Predict:Example\n")
    assert ADAPTER["restrict_cases"](DRIVER, tmp_path, "inference", selection) == DRIVER
    blocklist.write_text("")
    with pytest.raises(ValueError, match="Unexpected PaddleTest"):
        ADAPTER["restrict_cases"](
            DRIVER.replace("check_pipeline", "other"), tmp_path, "inference", selection
        )


@pytest.mark.parametrize("phase", ["Train", "Evaluate", "Predict", "Export", "All"])
def test_training_manifest_respects_blocked_phases(tmp_path, phase):
    (tmp_path / "pr_list.txt").write_text(
        "".join(
            f"config_path:paddlex/configs/modules/{TABLE}/{name}.yaml\n"
            for name in ("A", "B")
        )
    )
    (tmp_path / "black_list.txt").write_text(f"{phase}:A\n")
    selection = ADAPTER["select_cases"]([TABLE_TRAIN], "")
    ADAPTER["restrict_cases"](DRIVER, tmp_path, "", selection)
    actual = set((tmp_path / "gpu_expected").read_text().splitlines())
    expected = {f"pipeline/{p}" for p in TABLE_CASES} | {f"{TABLE}/dataset"}
    phases = {"train", "evaluate", "predict", "export"}
    expected.update(f"{TABLE}/B/{item}" for item in phases)
    if phase != "All":
        expected.update(f"{TABLE}/A/{item}" for item in phases - {phase.lower()})
    assert actual == expected


def test_one_module_without_training_keeps_full_suite(tmp_path):
    (tmp_path / "pr_list.txt").write_text(
        f"config_path:paddlex/configs/modules/{TABLE}/Example.yaml\n"
        "config_path:paddlex/configs/modules/text_recognition/Other.yaml\n"
    )
    (tmp_path / "black_list.txt").write_text("Train:Example\n")
    selection = ADAPTER["select_cases"](
        [TABLE_TRAIN, "paddlex/modules/text_recognition/trainer.py"], ""
    )
    assert ADAPTER["restrict_cases"](DRIVER, tmp_path, "", selection) == DRIVER
    assert not (tmp_path / "gpu_expected").exists()


def test_install_smoke_missing_catalog_falls_back_to_parallel(tmp_path, monkeypatch):
    driver = configure(tmp_path, monkeypatch, paths=["setup.py"])
    assert not (driver.parent / "gpu_expected").exists()
    assert "parallel_gpu_ci.sh" in driver.read_text()


# Keep the same preparation and phase boundaries as the upstream driver.
# A successful tail must read the dataset list and weights left by training.
HYBRID_DRIVER = (
    DRIVER[: DRIVER.index("get_device_list()")]
    + r"""
func_parser_value() { echo "$1"; }
get_device_list() {
    if [[ $mode == predict || $suite_name == PaddleTS ]]; then echo gpu:0
    else echo gpu:$DEVICE_ID; fi
}
prepare_dataset() {
    train_data_file="$BASE_PATH/$module_name.txt"
    check_dataset_cmd=dataset
    run_command ${check_dataset_cmd} ${module_name}
    touch "$train_data_file"
}
run_command() {
    echo "CASE $1 $module_name $model_name $device_info"
    [[ $FAIL != "$1" ]] || exit 17
}
run_models() {
    for model_name in SLANet Other; do
        model_output_path=${MODULE_OUTPUT_PATH}/${module_name}_output/${model_name}
        for mode in train evaluate export predict; do
            [[ $FAIL == missing && $mode == evaluate ]] && continue
            device_info=$(get_device_list)
            [[ -f "$train_data_file" ]] || exit 18
            if [[ $mode == train ]]; then
                mkdir -p "$model_output_path" && touch "$model_output_path/best" || exit 19
            fi
            [[ -f "$model_output_path/best" ]] || exit 20
            run_mode_cmd=$mode
            run_command ${run_mode_cmd} ${module_name}
        done
        if [[ ! -z $check_flag ]];then exit 21; fi
        echo "CHECK $model_name"
        rm "$model_output_path/best" || exit 22
    done
}
prepare_and_run() {
    if [[ -z $TEST_RANGE ]]; then
            prepare_dataset
    fi
    run_models
}
check_pipeline() { echo "PIPE $1"; }
IFS=$' '
black_list_file=black_list.txt
for name in $MODULES; do
    lines=("$name")
    line_num=0
    module_name=$(func_parser_value "${lines[line_num]}")
    if [[ $module_name == ts_* ]]; then suite_name=PaddleTS; else suite_name=PaddleOCR; fi
    prepare_and_run
done
if [[ $LOCAL_RUN_WO_PIPLINE == 1 ]];then exit 0; fi
for pipeline_name in $PIPELINES; do
    check_pipeline $pipeline_name "" "" $input
done
"""
)


@pytest.mark.parametrize("fail", ["", "train", "missing", "predict"])
def test_distributed_barrier(tmp_path, fail):
    ci = tmp_path / "ci"
    ci.mkdir()
    (tmp_path / "tools").symlink_to(ROOT / "tools", target_is_directory=True)
    (ci / "black_list.txt").write_text("")
    modules = [TABLE, "ts_classification"]
    (ci / "pr_list.txt").write_text(
        "".join(
            f"config_path:paddlex/configs/modules/{module}/{name}.yaml\n"
            for module in modules
            for name in ("SLANet", "Other")
        )
    )
    paths = [TABLE_TRAIN, "paddlex/modules/ts_classification/trainer.py"]
    selection = ADAPTER["select_cases"](paths, "")
    script = ADAPTER["prepare_training"](HYBRID_DRIVER, ci, paths, selection)
    p = subprocess.run(
        ["bash"],
        input=script,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
        env=dict(
            os.environ,
            MODULES=" ".join(modules),
            PIPELINES=" ".join(selection[1]),
            TEST_RANGE="",
            DEVICE_ID="0,1",
            FAIL=fail,
        ),
    )
    if fail in ("train", "missing"):
        assert p.returncode == (17 if fail == "train" else 1), p.stdout
        assert (
            "DDP exit " in p.stdout
            and "GPU0|" not in p.stdout
            and "GPU1|" not in p.stdout
        )
        if fail == "missing":
            assert "ERROR: incomplete distributed training barrier" in p.stdout
        return
    assert p.returncode == (17 if fail else 0), p.stdout
    before, after = p.stdout.split("DDP exit 0")
    assert "GPU0|" not in before and "GPU1|" not in before
    assert f"DDP|CASE train {TABLE} SLANet gpu:0,1" in before
    assert f"DDP|CASE evaluate {TABLE} SLANet gpu:0,1" in before
    assert "|CHECK " not in before
    if not fail:
        assert after.count("|CHECK ") == 4
        assert re.search(r"GPU([01])\|CASE train ts_classification Other gpu:\1", after)
        assert "CASE predict ts_classification Other gpu:0" in after
        assert (
            sorted((ci / "gpu_completed").read_text().splitlines())
            == (ci / "gpu_expected").read_text().splitlines()
        )
