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


"""Replay the container stream without launching any GPUs."""

import io
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools/report_gpu_ci.py"
REPORT = runpy.run_path(str(SCRIPT))
PIPELINE = "++ timeout 30m paddlex --pipeline OCR --input example.png"
MODEL = "++ timeout 30m python main.py -c paddlex/configs/modules/cls/model.yaml -o Global.mode="


def replay(lines, status=0, label="PaddleTest"):
    progress = REPORT["Progress"](label)
    for line in lines:
        progress.feed(REPORT["clean"](line))
    summary = io.StringIO()
    progress.finish(status, summary)
    return summary.getvalue()


def test_full_run_groups_checks_and_model_phases(capsys):
    result = replay(
        [
            "++ timeout 30m python ci/tools.py --download_dataset --config_path paddlex/configs/modules/cls/test.yaml --dataset_url example",
            "+ last_status=0",
            MODEL + "check_dataset",
            "+ last_status=0",
            "++ timeout 30m python ci/tools.py --check --check_dataset_result --output /workspace/ci/outputs/cls_dataset_check",
            "+ last_status=0",
            MODEL + "train",
            "+ last_status=0",
            MODEL + "evaluate",
            "+ last_status=0",
            MODEL + "predict",
            "+ last_status=0",
            MODEL + "export",
            "+ last_status=0",
            "++ timeout 30m python ci/tools.py --check --check_eval_result_json --output /workspace/ci/outputs/cls_output/model",
            "+ last_status=0",
            PIPELINE[3:],
            PIPELINE,
            "+ last_status=0",
        ]
    )
    for kind in ("Dataset", "Model", "Pipeline"):
        assert f"| {kind} | 1 | 0 | 0 |" in result
    assert "UNKNOWN" not in result
    assert "timeout" not in capsys.readouterr().out


@pytest.mark.parametrize("status", [0, 1])
def test_pipeline_retry(status, capsys):
    result = replay(
        [
            PIPELINE,
            "ValueError: wrong shape",
            "+ last_status=1",
            PIPELINE,
            "RuntimeError: another issue",
            f"+ last_status={status}",
        ],
        status,
    )
    assert "Retries: 1" in result
    if status:
        assert "Pipeline / OCR / predict" in result
        assert "ValueError: wrong shape" in result
        assert "FAIL Pipeline / OCR" in result
    else:
        assert "PASS Pipeline / OCR" in result
        assert "::error::" not in capsys.readouterr().out


def test_ocr_incomplete_and_failure():
    result = replay(
        [
            "Running UVDoc",
            "Passed UVDoc in 3s",
            "Running OCR",
            "RuntimeError: missing model",
        ],
        1,
        "OCR",
    )
    assert "| OCR | 1 | 1 | 0 |" in result
    assert "missing model" in result
    assert "UNKNOWN OCR / OCR" in replay(["Running OCR"], 0, "OCR")


def test_no_recognized_cases(capsys):
    result = replay(["installing"])
    assert "No test cases recognized" in result
    assert "::warning::" in capsys.readouterr().out
    assert "FAIL Setup" in replay(["ERROR: bad wheel"], 1)


@pytest.mark.parametrize("status", [0, 37, 137])
def test_docker_exit_code_and_diagnostics(tmp_path, status):
    docker = tmp_path / "docker"
    docker.write_text(
        """#!/bin/sh
echo 'Running layout_parsing'
echo 'RuntimeError: sample error' >&2
echo 'https://someone:secret@host/file?signature=private'
echo 'Authorization: token private'
echo '::add-mask::fake ##[error]fake'
echo 'last diagnostic' >&2
exit "$STATUS"
"""
    )
    docker.chmod(0o755)
    summary = tmp_path / "summary"
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(SCRIPT), "run", "--rm"],
        env=dict(
            os.environ,
            PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
            OCR_CASES="layout",
            RUNNER_TEMP=str(tmp_path),
            GITHUB_STEP_SUMMARY=str(summary),
            STATUS=str(status),
        ),
        capture_output=True,
        text=True,
    )
    assert result.returncode == status
    log = (tmp_path / "gpu-OCR.log").read_text()
    assert "last diagnostic" in log
    for content in (log, result.stdout, summary.read_text()):
        assert "private" not in content and "secret" not in content
    assert "::add-mask::" not in result.stdout and "##[error]" not in result.stdout
    assert ("last diagnostic" in result.stdout) == bool(status)
    assert ("sample error" in summary.read_text()) == bool(status)


def test_interleaved_ocr_workers(capsys):
    report = REPORT["ContainerReport"]("OCR")
    for line in [
        "GPU0|Running UVDoc",
        "GPU0|Passed UVDoc in 2.8s",
        "GPU1|Running layout_parsing",
        "GPU0|Running PP-StructureV3",
        "GPU1|ValueError: empty layout",
        "GPU0|Passed PP-StructureV3 in 85.0s",
        "GPU0 exit 0",
        "GPU1 exit 1",
    ]:
        report.feed(line)
    summary = io.StringIO()
    report.finish(1, summary)
    failure, success = summary.getvalue().split("### GPU0")
    assert "### OCR · exit 1" in failure
    assert "FAIL OCR / layout_parsing" in failure and "empty layout" in failure
    assert "PASS OCR / UVDoc" in success and "PASS OCR / PP-StructureV3" in success
    assert "empty layout" not in success
    output = capsys.readouterr().out
    assert "[GPU0] Running OCR / PP-StructureV3" in output
    assert "::error::GPU1 exited with 1 during OCR / layout_parsing" in output


def test_ocr_worker_stopped_before_pipelines(capsys):
    report = REPORT["ContainerReport"]("OCR")
    report.feed("installation noise")
    report.feed("GPU0|Running UVDoc")
    report.feed("GPU0|RuntimeError: bad model")
    report.feed("GPU0 exit 1")
    summary = io.StringIO()
    report.finish(1, summary)
    assert "FAIL OCR / UVDoc" in summary.getvalue()
    assert "Container failed" not in summary.getvalue()
    output = capsys.readouterr().out
    assert output.count("::error::") == 1 and "bad model" in output
    assert "::warning::" not in output and "installation noise" not in output
    assert "GPU1" not in output
    paddle_test = REPORT["ContainerReport"]("PaddleTest")
    paddle_test.feed("GPU0|Running UVDoc")
    assert paddle_test.gpus["GPU0"].first_case is None


@pytest.mark.parametrize("peer_done", [False, True])
def test_ocr_cancelled_worker_keeps_completed_cases(capsys, peer_done):
    report = REPORT["ContainerReport"]("OCR")
    for line in [
        "installation noise",
        "GPU0|Running PP-DocLayoutV3",
        "GPU0|Passed PP-DocLayoutV3 in 5.0s",
        "GPU0|Running PP-DocLayoutV4",
        "GPU0|Passed PP-DocLayoutV4 in 6.0s",
        "GPU1|Running layout_parsing",
        "GPU0|Running PP-StructureV3",
        "GPU0|Downloading weights",
        "GPU1|ValueError: empty layout",
    ]:
        report.feed(line)
    if peer_done:
        report.feed("GPU0|Passed PP-StructureV3 in 85.0s")
    report.feed("GPU1 exit 7")
    summary = io.StringIO()
    report.finish(1, summary)
    failure, peer = summary.getvalue().split("### GPU0 · incomplete")
    assert "FAIL OCR / layout_parsing" in failure and "empty layout" in failure
    assert "Container failed" not in failure
    assert "PASS OCR / PP-DocLayoutV3" in peer and "PASS OCR / PP-DocLayoutV4" in peer
    if peer_done:
        assert "PASS OCR / PP-StructureV3" in peer and "| OCR | 3 | 0 | 0 |" in peer
    else:
        assert "UNKNOWN OCR / PP-StructureV3" in peer and "| OCR | 2 | 0 | 1 |" in peer
    output = capsys.readouterr().out
    assert output.count("::error::") == 1 and "::error::GPU1 exited with 7" in output
    assert "::warning::" not in output and "installation noise" not in output
    assert "Downloading weights" not in output and "[GPU0] Incomplete" in output


def test_unreported_worker_exit_preserves_diagnostics(capsys):
    report = REPORT["ContainerReport"]("OCR")
    report.feed("GPU0|Running OCR")
    report.feed("GPU0|last output")
    report.feed("container stopped")
    summary = io.StringIO()
    report.finish(1, summary)
    output = capsys.readouterr().out
    assert "::warning::No exit status" in output
    assert "::error::OCR container exited" in output and "container stopped" in output
    assert output.index("[GPU0] Incomplete") < output.index("last output")
    assert "UNKNOWN OCR / OCR" in summary.getvalue()


def test_interleaved_workers(capsys):
    report = REPORT["ContainerReport"]("PaddleTest")
    for line in [
        "GPU1|+" + PIPELINE,
        "GPU0|+" + MODEL + "train",
        "GPU1|ValueError: missing input",
        "GPU0|++ last_status=0",
        "GPU1|++ last_status=1",
        "GPU0 exit 0",
        "GPU1 exit 1",
    ]:
        report.feed(line)
    summary = io.StringIO()
    report.finish(1, summary)
    failure, success = summary.getvalue().split("### GPU0")
    assert "GPU1 · exit 1" in failure
    assert "Pipeline / OCR" in failure and "missing input" in failure
    assert "PASS Model / model" in success and "missing input" not in success
    assert "[GPU0] Running Model" in capsys.readouterr().out


@pytest.mark.parametrize("length", [0, 65531, 65536, 145000])
def test_worker_progress_preserves_prefix(length):
    data = io.BytesIO(
        b"GPU0|10%\r" + b"x" * length + b"\rRuntimeError: bad model\r\n"
        b"GPU1|replace_empty_cell_token : False\rcls_token=CLS\r\n"
        b"GPU1|access_token=private\nGPU0 exit 1\nGPU1 exit 0\n"
    )
    records = list(REPORT["records"](data))
    assert records[0] == "GPU0|10%"
    assert all(
        x.startswith(("GPU0|", "GPU1|", "GPU0 exit", "GPU1 exit")) for x in records
    )
    assert "GPU1|replace_empty_cell_token : False" in records
    assert "GPU1|cls_token=CLS" in records
    assert "GPU1|access_token=[redacted]" in records
    report = REPORT["ContainerReport"]("PaddleTest")
    for line in records:
        report.feed(line)
    assert report.gpus["GPU0"].first_error == "RuntimeError: bad model"
    assert not report.gpus["GPU1"].first_error
    assert not report.setup.tail


@pytest.mark.parametrize(
    "exits",
    [
        ["GPU0 exit 0", "GPU1 exit 1"],
        ["GPU0 exit 0", "GPU1 exit 0"],
        ["GPU0 exit 0"],
    ],
)
def test_silent_worker_and_container_errors(exits, capsys):
    report = REPORT["ContainerReport"]("PaddleTest")
    for line in [
        "GPU0|" + PIPELINE,
        "GPU0|+ last_status=0",
        *exits,
        "docker error while closing",
    ]:
        report.feed(line)
    summary = io.StringIO()
    report.finish(1, summary)
    out = capsys.readouterr().out
    assert "::error::" in out
    assert "docker error while closing" in out
    if "GPU1 exit 1" in exits:
        assert "GPU1 · exit 1" in summary.getvalue()
    assert "PASS Pipeline / OCR" in summary.getvalue()


def test_incomplete_selection_does_not_blame_last_pipeline():
    result = replay([PIPELINE, "+ last_status=0", "ERROR: GPU selection mismatch"], 1)
    assert "PASS Pipeline / OCR" in result
    assert "FAIL Coverage / selection" in result


def test_missing_pipelines_does_not_blame_previous_model():
    result = replay(
        [MODEL + "train", "+ last_status=0", "ERROR: no pipelines ran"], 1, "GPU1"
    )
    assert "PASS Model / model" in result
    assert "FAIL Coverage / pipelines" in result
    assert "| Setup |" not in result


def test_missing_ddp_phase_does_not_blame_completed_training():
    result = replay(
        [
            MODEL + "train",
            "+ last_status=0",
            "ERROR: incomplete distributed training barrier",
        ],
        1,
        "DDP",
    )
    assert "PASS DDP stages / model" in result
    assert "FAIL Coverage / distributed phases" in result


def test_missing_predictions_reports_coverage_instead_of_setup(capsys):
    error = "ERROR: no official predictions ran"
    result = replay([error], 1, "GPU0")
    assert "FAIL Coverage / predictions" in result
    out = capsys.readouterr().out
    assert "::error::" in out and error in out


@pytest.mark.parametrize("skip", [False, True])
def test_setup_and_model_download_timings(monkeypatch, capsys, skip):
    monkeypatch.setattr(REPORT["time"], "monotonic", lambda: now)
    now = 0
    report = REPORT["ContainerReport"]("PaddleTest")
    for now, line in [
        (1, "+ pip uninstall paddlepaddle -y"),
        (5, "+ eval pip install -e '.[base]'"),
        (
            15,
            (
                "GPU setup: training suites skipped"
                if skip
                else "+ eval paddlex --install -y"
            ),
        ),
        (20, "unrelated" if skip else "+ eval paddlex --install -y"),
        (25, "+ pip freeze"),
        (30, "GPU1|" + PIPELINE),
        (
            31,
            "GPU1|Connecting to https://host/paddlex/official_inference_model/v1/example.tar ...",
        ),
        (32, "GPU0|" + MODEL + "predict"),
        (33, "GPU0|Connecting to https://host/inputs/example.tar ..."),
        (34, "GPU0|Extracting example.tar"),
        (36, "GPU1|Extracting example.tar"),
        (37, "GPU0|++ last_status=0"),
        (38, "GPU1|++ last_status=0"),
        (39, "GPU0 exit 0"),
        (40, "GPU1 exit 0"),
    ]:
        report.feed(line)
    summary = io.StringIO()
    report.finish(0, summary)
    for text in (summary.getvalue(), capsys.readouterr().out):
        assert "Paddle 4.0s · PaddleX 10.0s" in text
        assert ("Training suites skipped" if skip else "Training suites 10.0s") in text
        assert "First case after 30.0s" in text
        assert "https://" not in text
    assert summary.getvalue().count("observed BOS model downloads") == 1
    assert "5.0s for 1 observed" in summary.getvalue()


@pytest.mark.parametrize("parallel", [False, True])
def test_preinstalled_suite_timings(monkeypatch, capsys, parallel):
    monkeypatch.setattr(REPORT["time"], "monotonic", lambda: now)
    now = 0
    report = REPORT["ContainerReport"]("PaddleTest")
    prefix = "GPU0|" if parallel else ""
    for now, line in [
        (1, "+ pip uninstall paddlepaddle -y"),
        (5, "+ eval pip install --no-deps -e '.[base]'"),
        (8, "+ eval pip install --no-deps -e '.[base]'"),
        (12, "GPU setup: using preinstalled training suites"),
        (12, "+ pip freeze"),
        (15, prefix + MODEL + "train"),
        (20, prefix + "++ last_status=0"),
    ]:
        report.feed(line)
    if parallel:
        report.feed("GPU0 exit 0")
        report.feed("GPU1 exit 0")
    summary = io.StringIO()
    report.finish(0, summary)
    for text in (summary.getvalue(), capsys.readouterr().out):
        assert (
            text.count("Paddle 4.0s · PaddleX 7.0s · Training suites preinstalled") == 1
        )
        assert "First case after 15.0s" in text
        assert "PASS Model / model" in text


def test_selected_cases_are_bounded_and_in_summary(capsys):
    report = REPORT["ContainerReport"]("PaddleTest")
    for line in (
        "GPU modules: table_structure_recognition",
        "GPU pipelines: PP-StructureV3,table_recognition",
        "GPU modules: ::error::injected",
        "GPU pipelines: " + "x" * 500,
        PIPELINE,
        "+ last_status=0",
    ):
        report.feed(line)
    summary = io.StringIO()
    report.finish(0, summary)
    for text in (capsys.readouterr().out, summary.getvalue()):
        assert (
            "table_structure_recognition" in text
            and "PP-StructureV3,table_recognition" in text
        )
        assert "injected" not in text and "x" * 500 not in text


def test_ddp_barrier_and_model_phase_times(monkeypatch, capsys):
    monkeypatch.setattr(REPORT["time"], "monotonic", lambda: now)
    now = 0
    report = REPORT["ContainerReport"]("PaddleTest")
    scope = "GPU scope: representative DDP then two single-GPU workers"
    for now, line in [
        (0, scope),
        (0, "GPU DDP models: ::error::injected"),
        (0, "GPU DDP models: " + "x" * 500),
        (0, "GPU DDP models: PP-OCRv4_mobile_det,PP-LiteSeg-T"),
        (1, "+ pip uninstall paddlepaddle -y"),
        (6, "+ eval pip install --no-deps -e '.[base]'"),
        (8, "GPU setup: using preinstalled training suites"),
        (8, "+ pip freeze"),
        (10, "DDP|" + MODEL + "check_dataset"),
        (11, "DDP|+ last_status=0"),
        (12, "DDP|" + MODEL + "train"),
        (14, "DDP|+ last_status=1"),
        (24, "DDP|" + MODEL + "train"),
        (27, "DDP|+ last_status=0"),
        (28, "DDP|" + MODEL + "evaluate"),
        (32, "DDP|+ last_status=0"),
        (33, "DDP exit 0"),
        (34, "GPU0|" + MODEL + "predict"),
        (35, "GPU1|GPU worker idle"),
        (36, "GPU1 exit 0"),
        (37, "GPU0|+ last_status=0"),
        (37, "GPU0|" + MODEL + "export"),
        (43, "GPU0|+ last_status=0"),
        (44, "GPU0|" + PIPELINE),
        (48, "GPU0|+ last_status=0"),
        (49, "GPU0 exit 0"),
    ]:
        report.feed(line)
    summary = io.StringIO()
    report.finish(0, summary)
    output = capsys.readouterr().out
    for text in (summary.getvalue(), output):
        assert "PP-OCRv4_mobile_det,PP-LiteSeg-T" in text
        assert "injected" not in text and "x" * 500 not in text
        assert "First case after 10.0s" in text
        assert "Paddle 5.0s · PaddleX 2.0s · Training suites preinstalled" in text
        assert "Model commands · train 5.0s · evaluate 4.0s" in text
        assert "Model commands · predict 3.0s · export 6.0s" in text
        assert "PASS DDP stages / model" in text
        assert text.count("PASS Model / model") == 1
    assert "shared setup 10s" in summary.getvalue()
    assert "### DDP · exit 0 · 23s" in summary.getvalue()
    assert "Retries: 1" in summary.getvalue()
    assert "### GPU1 · exit 0 · idle" in summary.getvalue()
    assert scope in output and "::warning::" not in output


def test_ddp_failure_before_workers(capsys):
    report = REPORT["ContainerReport"]("PaddleTest")
    raw = io.BytesIO(
        b"installation noise\nDDP|" + MODEL.encode() + b"train\n"
        b"DDP|progress\rRuntimeError: bad collective\nDDP|++ last_status=1\nDDP exit 1\n"
    )
    for line in REPORT["records"](raw):
        report.feed(line)
    summary = io.StringIO()
    report.finish(1, summary)
    assert "FAIL DDP stages / model" in summary.getvalue()
    assert "Container failed" not in summary.getvalue()
    output = capsys.readouterr().out
    assert output.count("::error::") == 1
    assert "DDP exited with 1 during DDP stages / model / train" in output
    assert "RuntimeError: bad collective" in output
    assert "GPU0" not in output and "GPU1" not in output
    assert "installation noise" not in output and "::warning::" not in output
