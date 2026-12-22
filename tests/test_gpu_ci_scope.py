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


"""Exercise the actual CI scope step with a temporary Git checkout."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/gpu_v100_ci.yml"
PIPELINE = "paddlex/inference/pipelines/ocr/pipeline.py"
MODEL = "paddlex/inference/models/image_unwarping/predictor.py"
TRAIN = "paddlex/modules/image_classification/model_list.py"


def run_scope(tmp_path, paths, *, original=(), event="pull_request", base="HEAD^"):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    def commit(files):
        for name in files:
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("example", encoding="utf-8")
        git("add", "-A")
        git("commit", "-qm", "test=document_fix", "--allow-empty")

    git("init", "-q")
    git("config", "user.name", "CI")
    git("config", "user.email", "ci@example.org")
    git("config", "commit.gpgsign", "false")
    commit(original)
    for name in original:
        (tmp_path / name).unlink()
    commit(paths)

    steps = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["CI_GPU"][
        "steps"
    ]
    step = next(s for s in steps if s.get("id") == "scope")
    script = tmp_path / "scope.py"
    script.write_text(step["run"], encoding="utf-8")
    output, summary = tmp_path / "output", tmp_path / "summary"
    subprocess.run(
        [sys.executable, "-I", "-S", str(script)],
        cwd=tmp_path,
        env=dict(
            os.environ,
            CI_BASE_SHA=base,
            GITHUB_EVENT_NAME=event,
            GITHUB_OUTPUT=str(output),
            GITHUB_STEP_SUMMARY=str(summary),
        ),
        check=True,
    )
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert (values["TEST_RANGE"] or "full") in summary.read_text()
    return values


@pytest.mark.parametrize(
    "paths, expected",
    [
        ([PIPELINE, "tests/pipelines/test_ocr.py"], "pipeline"),
        (["paddlex/configs/pipelines/OCR.yaml"], "pipeline"),
        (["tests/inference/pipelines/test_ocr.py"], "pipeline"),
        (["tests/models/test_image_unwarping.py"], "inference"),
        ([MODEL, "tests/models/test_image_unwarping.py"], "inference"),
        (
            [
                "paddlex/inference/serving/basic_serving/_app.py",
                "tests/inference/serving/test_app_pipeline_wrapper.py",
            ],
            "inference",
        ),
        (
            [
                "paddlex/inference/common/result/converter/word_converter.py",
                "tests/inference/common/result/converter/test_word_converter.py",
            ],
            "inference",
        ),
        ([PIPELINE, MODEL], "inference"),
        ([MODEL, "tests/pipelines/test_ocr.py", TRAIN], ""),
        ([PIPELINE, "tests/unknown/test_feature.py"], ""),
        ([MODEL, "paddlex/inference/utils/official_models.py"], ""),
        (["tests/models/test_official_models.py"], ""),
        ([PIPELINE, "paddlex/utils/deps.py"], ""),
        (["paddlex/inference/models/runners/paddle_static/runner.py"], ""),
        ([".github/workflows/gpu_v100_ci.yml"], ""),
        (["requirements.txt"], ""),
        (["paddlex/inference/pipelines_extra/file.py"], ""),
        ([], ""),
    ],
)
def test_scope(tmp_path, paths, expected):
    assert run_scope(tmp_path, paths)["TEST_RANGE"] == expected


def test_rename_keeps_old_scope(tmp_path):
    assert run_scope(tmp_path, [PIPELINE], original=[TRAIN])["TEST_RANGE"] == ""


def test_deleted_model(tmp_path):
    assert run_scope(tmp_path, [], original=[MODEL])["TEST_RANGE"] == "inference"


def test_manual_regression(tmp_path):
    result = run_scope(tmp_path, ["README.md"], event="workflow_dispatch")
    assert result["TEST_RANGE"] == ""
    assert result["WITHOUT_MD_NUM"] != "0"


def test_paths_and_doc_counts(tmp_path):
    paths = ["docs/guide.md", "mkdocs.yml", "tests/models/test a\nTEST_RANGE=.py"]
    assert run_scope(tmp_path, paths) == {
        "TEST_RANGE": "inference",
        "MD_NUM": "1",
        "WITHOUT_MD_NUM": "1",
    }


def test_bad_base_fails(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        run_scope(tmp_path, [PIPELINE], base="does-not-exist")
    assert not (tmp_path / "output").exists()
