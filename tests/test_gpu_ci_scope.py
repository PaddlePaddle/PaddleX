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


"""Exercise the workflow selector with path lists and real Git checkouts."""

import hashlib
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/gpu_v100_ci.yml"
JOBS = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
SCOPE = next(step["run"] for step in JOBS["plan"]["steps"] if step.get("id") == "scope")
WRAPPER = "paddlex/inference/serving/basic_serving/_app.py"
WRAPPER_TEST = "tests/inference/serving/test_app_pipeline_wrapper.py"
PIPELINE = "paddlex/inference/pipelines/ocr/pipeline.py"
MODEL = "paddlex/inference/models/image_unwarping/predictor.py"
TRAIN = "paddlex/modules/image_classification/model_list.py"
LAYOUT = "paddlex/inference/pipelines/layout_parsing/"
SCHEMAS = "paddlex/inference/serving/schemas/"
SCHEMA_TEST = "tests/inference/serving/test_schema_options.py"
WORD = "paddlex/inference/common/result/converter/word_converter.py"
WORD_TEST = "tests/common/test_word_formula.py"
CI_TEST = "tests/test_gpu_ci_scope.py"
METADATA = "paddlex/modules/base/utils/pdparams2safetensors/inference_meta.py"
NIGHTLY = ".github/workflows/nightly_gpu.yml"
NIGHTLY_STATUS = ".github/workflows/nightly_gpu_status.yml"
NIGHTLY_TEST = "tests/test_nightly_gpu.py"


def write_files(root, files):
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("example", encoding="utf-8")


def run_scope(tmp_path, paths, *, original=(), event="pull_request", base="HEAD^"):
    """Keep real Git and isolated Python for integration and diff edge cases."""

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    def commit(files):
        write_files(tmp_path, files)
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

    return select(tmp_path, base, event)


def select(root, base, event, *, diff=None):
    script = root / "scope.py"
    script.write_text(SCOPE, encoding="utf-8")
    output, summary = root / "output", root / "summary"
    env = {
        "CI_BASE_SHA": base,
        "GITHUB_EVENT_NAME": event,
        "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": str(summary),
    }
    if diff is None:
        subprocess.run(
            [sys.executable, "-I", "-S", str(script)],
            cwd=root,
            env={**os.environ, **env},
            check=True,
        )
    else:
        # Only substitute the file list. Run the same workflow code, including
        # real file-existence checks and both GitHub output files.
        with pytest.MonkeyPatch.context() as patch:
            patch.chdir(root)
            for name, value in env.items():
                patch.setenv(name, value)
            patch.setattr(subprocess, "check_output", lambda args: diff)
            runpy.run_path(str(script), run_name="__main__")
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    expected = (
        (values["TEST_RANGE"] or "full") if values["GPU"] == "true" else "skipped"
    )
    if values["OCR_CASES"] not in ("", "verify"):
        expected = f"targeted ({values['OCR_CASES']})"
    assert f"GPU — {expected}" in summary.read_text()
    return values


def select_paths(tmp_path, paths):
    write_files(tmp_path, paths)
    diff = b"".join(os.fsencode(p) + b"\0" for p in sorted(paths))
    return select(tmp_path, "HEAD^", "pull_request", diff=diff)


@pytest.mark.parametrize(
    "paths",
    [
        ["docs/guide.md"],
        [WRAPPER, WRAPPER_TEST],
        [PIPELINE, MODEL],
        ["paddlex/inference/serving/name_mappings.py"],
        [TRAIN],
        [],
    ],
)
def test_path_selection_matches_checkout(tmp_path, paths):
    checkout, listed = tmp_path / "checkout", tmp_path / "listed"
    checkout.mkdir()
    listed.mkdir()
    assert select_paths(listed, paths) == run_scope(checkout, paths)
    assert (listed / "summary").read_bytes() == (checkout / "summary").read_bytes()


@pytest.mark.parametrize(
    "paths, expected",
    [
        ([PIPELINE, "tests/pipelines/test_ocr.py"], "pipeline"),
        (
            [
                "paddlex/inference/pipelines/paddleocr_vl/utils.py",
                "tests/pipelines/test_vl_utils.py",
            ],
            "pipeline",
        ),
        ([LAYOUT + "utils.py", "tests/test_layout_unknown.py"], "pipeline"),
        ([CI_TEST, PIPELINE], ""),
        (["paddlex/configs/pipelines/OCR.yaml"], "pipeline"),
        (["paddlex/utils/pipeline_arguments.py"], "pipeline"),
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
        ([PIPELINE, "tests/unknown/test_feature.py"], "pipeline"),
        ([MODEL, "paddlex/inference/utils/official_models.py"], "inference"),
        (["tests/models/test_official_models.py"], "inference"),
        ([PIPELINE, "paddlex/utils/deps.py"], ""),
        (["paddlex/inference/models/runners/paddle_static/runner.py"], "inference"),
        ([".github/workflows/gpu_v100_ci.yml"], ""),
        (["requirements.txt"], ""),
        (["paddlex/inference/pipelines_extra/file.py"], "inference"),
        ([], ""),
    ],
)
def test_scope(tmp_path, paths, expected):
    assert select_paths(tmp_path, paths)["TEST_RANGE"] == expected


def test_rename_keeps_old_scope(tmp_path):
    assert run_scope(tmp_path, [PIPELINE], original=[TRAIN])["TEST_RANGE"] == ""


def test_deleted_model(tmp_path):
    assert run_scope(tmp_path, [], original=[MODEL])["TEST_RANGE"] == "inference"


def test_manual_regression(tmp_path):
    result = run_scope(tmp_path, ["README.md"], event="workflow_dispatch")
    assert result["TEST_RANGE"] == ""
    assert result["PROFILE"] == "cold"
    assert result["GPU"] == "true" and result["SUITE"] == "all"


@pytest.mark.parametrize(
    "paths, profile",
    [
        ([TRAIN], "training"),
        (["tools/run_ocr_gpu_ci.py"], "training"),
        ([PIPELINE], "paddle"),
        ([MODEL], "paddle"),
        ([TRAIN, "setup.py"], "cold"),
        (["paddlex/repo_manager/meta.py"], "cold"),
        (["paddlex/repo_apis/PaddleClas_api/runner.py"], "cold"),
        (["paddlex/ops/voxelize/voxelize.cc"], "cold"),
        (["paddlex/utils/download.py"], "cold"),
        (["paddlex/utils/env.py"], "cold"),
        (["paddlex/utils/flags.py"], "cold"),
        (["paddlex/utils/import_guard.py"], "cold"),
        (["paddlex/configs/modules/ts_forecast/DLinear.yaml"], "cold"),
        ([MODEL, "deploy/requirements-gpu.txt"], "cold"),
        (["paddlex/inference/utils/official_models.py"], "cold"),
        ([], "cold"),
    ],
)
def test_environment_profile(tmp_path, paths, profile):
    assert select_paths(tmp_path, paths)["PROFILE"] == profile


def test_unusual_paths(tmp_path):
    paths = ["docs/guide.md", "mkdocs.yml", "tests/models/test a\nTEST_RANGE=.py"]
    assert run_scope(tmp_path, paths) == {
        "OCR_CASES": "",
        "PROFILE": "paddle",
        "TEST_RANGE": "inference",
        "SUITE": "all",
        "GPU": "true",
    }


def test_bad_base_fails(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        run_scope(tmp_path, [PIPELINE], base="does-not-exist")
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    "paths,suite,gpu",
    [
        (["docs/guide.md", "mkdocs.yml"], "docs", "false"),
        (["tests/test_docs_github_links.py"], "docs", "false"),
        ([WRAPPER, WRAPPER_TEST], "serving", "false"),
        ([WRAPPER_TEST], "serving", "false"),
        ([WRAPPER, WRAPPER_TEST, "README.md"], "serving", "false"),
        ([WRAPPER, WRAPPER_TEST, "tools/check_docs_github_links.py"], "all", "true"),
        (["paddlex/inference/serving/name_mappings.py"], "all", "true"),
        (["paddlex/inference/models/layout_analysis/result.py"], "all", "true"),
        (["paddlex/inference/models/object_detection/result.py"], "all", "true"),
        ([WRAPPER], "all", "true"),
        ([WRAPPER_TEST, MODEL], "all", "true"),
        ([PIPELINE, "README.md"], "all", "true"),
        ([WRAPPER, WRAPPER_TEST, "setup.py"], "all", "true"),
        (["tests/new/test_something.py"], "all", "true"),
        ([], "all", "true"),
    ],
)
def test_cpu_selection(tmp_path, paths, suite, gpu):
    result = select_paths(tmp_path, paths)
    assert (result["SUITE"], result["GPU"]) == (suite, gpu)


@pytest.mark.parametrize(
    "paths,required",
    [
        ([WRAPPER, WRAPPER_TEST], [WRAPPER_TEST]),
        ([WORD, WORD_TEST, "README.md"], [WORD_TEST]),
        (
            [
                "paddlex/inference/common/result/converter/latex_converter.py",
                WORD_TEST,
                "tests/inference/common/result/converter/test_equations.py",
            ],
            [WORD_TEST, "tests/inference/common/result/converter/test_equations.py"],
        ),
        (
            [
                SCHEMAS + "ocr.py",
                SCHEMAS + "table_recognition.py",
                SCHEMA_TEST,
                "tests/inference/serving/test_ocr.py",
            ],
            ["tests/inference/serving/test_ocr.py", SCHEMA_TEST],
        ),
        (
            [SCHEMAS + "pp_structurev3.py", SCHEMAS + "shared/ocr.py", SCHEMA_TEST],
            [SCHEMA_TEST],
        ),
        (
            [CI_TEST, "tests/test_parallel_gpu_ci.py"],
            [CI_TEST, "tests/test_parallel_gpu_ci.py"],
        ),
        (["tests/test_gpu_ci_ddp.py"], ["tests/test_gpu_ci_ddp.py"]),
    ],
)
def test_cpu_exemptions_require_changed_tests(tmp_path, paths, required):
    result = select_paths(tmp_path, paths)
    assert result["GPU"] == "false" and not result["OCR_CASES"]
    assert result["SUITE"] == ("serving" if WRAPPER in paths else "all")
    assert result["REQUIRED_TESTS"].split() == required
    assert all(name in (tmp_path / "summary").read_text() for name in required)


@pytest.mark.parametrize(
    "paths",
    [
        [WORD],
        [SCHEMAS + "pp_structurev3.py"],
        [SCHEMAS + "ocr.py", WORD_TEST],
        [SCHEMAS + "ocr.py", SCHEMA_TEST, WORD, WORD_TEST],
        [SCHEMAS + "ocr.py", SCHEMA_TEST, "tests/inference/serving/helpers.py"],
        [SCHEMAS + "future/ocr.py", SCHEMA_TEST],
        [SCHEMAS + "ocr.py", "tests/inference/serving/test_bad\nGPU=false.py"],
        [SCHEMAS + "ocr.py", "tests/inference/serving/test_bad name.py"],
        [SCHEMA_TEST],
        [WORD_TEST],
        [WORD, SCHEMA_TEST],
        [WORD, WORD_TEST, "paddlex/inference/common/result/converter/MML2OMML.XSL"],
        [WORD, WORD_TEST, "tests/common/nested/test_extra.py"],
        [SCHEMAS + "shared/ocr.py", SCHEMA_TEST, MODEL],
        [WORD, WORD_TEST, "tools/check_docs_github_links.py"],
        [WORD, WORD_TEST, TRAIN],
        [CI_TEST, "tools/prepare_gpu_ci.py"],
        [CI_TEST, "tests/test_unknown.py"],
    ],
)
def test_outside_cpu_exemptions_keeps_gpu(tmp_path, paths):
    result = select_paths(tmp_path, paths)
    assert result["GPU"] == "true"
    assert all(p in paths for p in result.get("REQUIRED_TESTS", "").split())


@pytest.mark.parametrize(
    "current,original",
    [
        ([WORD], [WORD_TEST]),
        ([WORD, WORD_TEST], [WORD_TEST]),
        ([SCHEMA_TEST], [SCHEMAS + "shared/ocr.py"]),
        ([], [CI_TEST]),
    ],
)
def test_missing_or_unchanged_files_keep_gpu(tmp_path, current, original):
    assert run_scope(tmp_path, current, original=original)["GPU"] == "true"


def test_symlink_cannot_replace_paired_test(tmp_path):
    write_files(tmp_path, [WORD])
    test = tmp_path / WORD_TEST
    test.parent.mkdir(parents=True)
    test.symlink_to(tmp_path / WORD)
    diff = os.fsencode(WORD + "\0" + WORD_TEST + "\0")
    result = select(tmp_path, "HEAD^", "pull_request", diff=diff)
    assert result["GPU"] == "true"


@pytest.mark.parametrize("paths", [[CI_TEST], [WORD, WORD_TEST]])
def test_manual_run_with_cpu_changes_keeps_full_regression(tmp_path, paths):
    result = run_scope(tmp_path, paths, event="workflow_dispatch")
    assert result["GPU"] == "true" and not result["TEST_RANGE"]


@pytest.mark.parametrize(
    "case,success", [(None, False), ("<skipped/>", False), ("", True)]
)
def test_required_test_must_run(tmp_path, case, success):
    unit = JOBS["unit"]
    assert unit["env"]["REQUIRED_TESTS"] == "${{ needs.plan.outputs.required_tests }}"
    assert (
        JOBS["plan"]["outputs"]["required_tests"]
        == "${{ steps.scope.outputs.REQUIRED_TESTS }}"
    )
    script = (
        unit["steps"][-1]["run"].split("python - <<'PYTEST'\n")[1].split("\nPYTEST")[0]
    )
    other = "tests/common/test_tables.py"
    report = f'<testsuite><testcase file="{other}"/>'
    if case is not None:
        report += f'<testcase file="{WORD_TEST}">{case}</testcase>'
    (tmp_path / "unit.xml").write_text(report + "</testsuite>")
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script],
        env=dict(
            os.environ, RUNNER_TEMP=str(tmp_path), REQUIRED_TESTS=f"{other} {WORD_TEST}"
        ),
        capture_output=True,
        text=True,
    )
    assert (proc.returncode == 0) == success, proc.stderr
    if not success:
        assert WORD_TEST in proc.stderr


def test_unchanged_wrapper_test_keeps_gpu(tmp_path):
    # Both commits contain the same regression test. Only _app.py changes.
    result = run_scope(tmp_path, [WRAPPER, WRAPPER_TEST], original=[WRAPPER_TEST])
    assert result == {
        "OCR_CASES": "",
        "PROFILE": "paddle",
        "TEST_RANGE": "inference",
        "SUITE": "all",
        "GPU": "true",
    }


def test_moved_wrapper_test_keeps_gpu(tmp_path):
    result = run_scope(
        tmp_path,
        [WRAPPER, "tests/inference/serving/test_app.py"],
        original=[WRAPPER_TEST],
    )
    assert result["SUITE"] == "all" and result["GPU"] == "true"


def test_deleting_wrapper_test_keeps_gpu(tmp_path):
    result = run_scope(tmp_path, [WRAPPER], original=[WRAPPER_TEST])
    assert result["GPU"] == "true"


@pytest.mark.parametrize(
    "paths, groups",
    [
        (
            [MODEL, "tests/models/test_image_unwarping.py", "docs/a.md"],
            "doc_preprocessor",
        ),
        (["paddlex/configs/pipelines/doc_preprocessor.yaml"], "doc_preprocessor"),
        (["paddlex/configs/pipelines/PP-StructureV3.yaml"], "layout"),
        (
            [LAYOUT + "utils.py", "tests/pipelines/layout_parsing/test_overlap.py"],
            "layout",
        ),
        (
            [
                LAYOUT + "pipeline_v2.py",
                "tests/inference/pipelines/layout_parsing/test_block_crop.py",
            ],
            "layout",
        ),
        ([LAYOUT + "utils.py", "tests/test_layout_unknown.py"], "layout"),
        (["paddlex/inference/pipelines/layout_parsing/utils.py"], "layout"),
        (["paddlex/inference/pipelines/layout_parsing/merge_table.py"], "layout"),
        ([PIPELINE, "tests/pipelines/test_ocr.py"], "ocr"),
        (["paddlex/inference/models/text_recognition/processors.py"], "ocr"),
        (
            [
                "paddlex/inference/models/layout_analysis/result.py",
                "tests/models/test_layout_analysis_v4.py",
            ],
            "layout",
        ),
        (
            [
                MODEL,
                PIPELINE,
                "paddlex/inference/pipelines/layout_parsing/merge_table.py",
            ],
            "doc_preprocessor,layout,ocr",
        ),
        ([MODEL, "paddlex/inference/utils/official_models.py"], "doc_preprocessor,ocr"),
        ([MODEL, "paddlex/inference/models/image_classification/predictor.py"], ""),
        ([PIPELINE, "tests/pipelines/test_unknown.py"], "ocr"),
        ([PIPELINE, TRAIN], ""),
        (["paddlex/inference/pipelines/ocr_extra/a.py"], ""),
        (["tools/run_ocr_gpu_ci.py"], "verify"),
        ([".github/workflows/gpu_v100_ci.yml"], ""),
    ],
)
def test_targeted_selection(tmp_path, paths, groups):
    result = select_paths(tmp_path, paths)
    assert result["OCR_CASES"] == groups
    assert result["GPU"] == "true" and result["SUITE"] == "all"


def test_mixed_ocr_and_inference_metadata(tmp_path):
    tests = {
        "tests/models/test_image_unwarping.py",
        "tests/models/test_official_models.py",
        "tests/test_extra_shapes.py",
    }
    result = select_paths(
        tmp_path,
        [
            MODEL,
            METADATA,
            "paddlex/inference/models/__init__.py",
            "paddlex/inference/models/engines/hpi.py",
            "paddlex/inference/utils/official_models.py",
            "README.md",
            *tests,
        ],
    )
    assert result["TEST_RANGE"] == "inference"
    assert result["OCR_CASES"] == "doc_preprocessor,ocr"
    assert result["REQUIRED_TESTS"].split() == sorted(
        tests | {"tests/models/test_inference_metadata.py"}
    )


@pytest.mark.parametrize(
    "risk",
    [
        "paddlex/modules/base/weight_converter.py",
        METADATA.replace("inference_meta", "convert"),
        "paddlex/inference/utils/launch.py",
        "tests/test_distributed.py",
        "paddlex/repo_apis/base/runner.py",
        "paddlex/utils/device.py",
        "install_pdx.py",
        "paddlex/__init__.py",
        "paddlex/__main__.py",
        "paddlex/version.py",
        "paddlex/engine.py",
        "paddlex/repo_manager/repo.py",
        "paddlex/utils/result_saver.py",
        "paddlex/utils/config.py",
        "tools/parallel_gpu_ci.sh",
        "requirements.txt",
    ],
)
@pytest.mark.parametrize("other_paths", [[], [MODEL, METADATA, "tests/test_shapes.py"]])
def test_risk_requires_full_scope(tmp_path, risk, other_paths):
    result = select_paths(tmp_path, [risk, *other_paths])
    assert result["GPU"] == "true" and result["SUITE"] == "all"
    assert not result["TEST_RANGE"] and not result["OCR_CASES"]


@pytest.mark.parametrize(
    "paths",
    [
        [METADATA],
        [
            "paddlex/inference/models/engines/hpi.py",
            "tests/models/test_image_unwarping.py",
        ],
        ["tools/unknown.py"],
        [MODEL, METADATA, "paddlex/inference/common/reader/ts_reader.py"],
        [MODEL, "paddlex/inference/utils/io/readers.py"],
        [MODEL, "paddlex/inference/models/semantic_segmentation/result.py"],
    ],
)
def test_cross_domain_inference_uses_paddletest(tmp_path, paths):
    result = select_paths(tmp_path, paths)
    assert result["GPU"] == "true" and result["TEST_RANGE"] == "inference"
    assert not result["OCR_CASES"]


@pytest.mark.parametrize(
    "path,scope",
    [
        ("paddlex/inference/pipelines/base.py", "pipeline"),
        ("paddlex/inference/pipelines/_parallel.py", "pipeline"),
        (
            "paddlex/inference/pipelines/components/common/crop_image_regions.py",
            "pipeline",
        ),
        ("paddlex/inference/pipelines/pp_doctranslation/result.py", "pipeline"),
        ("paddlex/inference/models/doc_vlm/modeling/GOT_ocr_2_0.py", "inference"),
        (
            "paddlex/modules/instance_segmentation/dataset_checker/dataset_src/split_dataset.py",
            "",
        ),
    ],
)
def test_shared_document_paths_do_not_use_ocr_shortcut(tmp_path, path, scope):
    result = select_paths(tmp_path, [PIPELINE, path])
    assert result["GPU"] == "true" and result["SUITE"] == "all"
    assert result["TEST_RANGE"] == scope and not result["OCR_CASES"]


def test_nightly_requires_collected_tests(tmp_path):
    result = run_scope(
        tmp_path, [NIGHTLY, NIGHTLY_STATUS, NIGHTLY_TEST], original=[NIGHTLY_TEST]
    )
    assert result["GPU"] == "false" and result["SUITE"] == "all"
    assert result["REQUIRED_TESTS"] == NIGHTLY_TEST


@pytest.mark.parametrize(
    "paths", [[NIGHTLY], [NIGHTLY_TEST, NIGHTLY, ".github/workflows/gpu_v100_ci.yml"]]
)
def test_missing_nightly_test_or_changed_gpu_logic_keeps_full(tmp_path, paths):
    result = select_paths(tmp_path, paths)
    assert result["GPU"] == "true" and not result["TEST_RANGE"]


def test_removed_and_unsafe_test_names_are_never_forwarded(tmp_path):
    paths = [
        MODEL,
        "tests/test_valid.py",
        "tests/bad name/test_input.py",
        "tests/test_a\nGPU=false.py",
    ]
    result = run_scope(tmp_path, paths, original=["tests/test_old.py"])
    assert result["REQUIRED_TESTS"] == "tests/test_valid.py"
    assert result["GPU"] == "true" and not result["OCR_CASES"]


def test_targeted_rename_includes_both_sides(tmp_path):
    assert (
        run_scope(tmp_path, [PIPELINE], original=[MODEL])["OCR_CASES"]
        == "doc_preprocessor,ocr"
    )


def test_manual_run_never_narrows(tmp_path):
    assert not run_scope(tmp_path, [MODEL], event="workflow_dispatch")["OCR_CASES"]


def test_gpu_job_dependencies():
    gpu, required = JOBS["CI_GPU"], JOBS["required"]
    assert set(gpu["needs"]) == {"plan", "quality", "unit"}
    assert gpu["if"] == "success() && needs.plan.outputs.gpu == 'true'"
    assert gpu["name"] != required["name"] == "CI_GPU"
    assert required["if"] == "always()"
    assert set(required["needs"]) == {*gpu["needs"], "CI_GPU"}
    assert all(
        "self-hosted" not in JOBS[job]["runs-on"] for job in (*gpu["needs"], "required")
    )


@pytest.mark.parametrize(
    "plan,quality,unit,needed,gpu,success",
    [
        ("success", "success", "success", "true", "success", True),
        ("success", "success", "success", "false", "skipped", True),
        ("failure", "skipped", "skipped", "", "skipped", False),
        ("success", "failure", "success", "true", "skipped", False),
        ("success", "success", "failure", "false", "skipped", False),
        ("success", "success", "cancelled", "true", "skipped", False),
        ("success", "success", "success", "true", "skipped", False),
        ("success", "success", "success", "true", "failure", False),
        ("success", "success", "success", "true", "cancelled", False),
        ("success", "success", "success", "", "skipped", False),
    ],
)
def test_required_result(plan, quality, unit, needed, gpu, success):
    step = JOBS["required"]["steps"][-1]
    result = subprocess.run(
        ["bash", "-ec", step["run"]],
        env=dict(
            os.environ,
            PLAN=plan,
            QUALITY=quality,
            UNIT=unit,
            GPU_REQUIRED=needed,
            GPU_RESULT=gpu,
        ),
    )
    assert (result.returncode == 0) == success


def test_paddletest_adapter():
    prepare = runpy.run_path(str(WORKFLOW.parents[2] / "tools/prepare_gpu_ci.py"))[
        "prepare_driver"
    ]
    driver = """pip install "$PADDLE_INSTALL_VERSION"
    pip install pre-commit==4.3.0 || exit 1
    if [[ -n $CI_BASE_SHA ]]; then
        pre-commit run --show-diff-on-failure --from-ref "$CI_BASE_SHA" --to-ref HEAD
    else
        pre-commit run --show-diff-on-failure --all-files
    fi
    pre-commit
    bash model_tests.sh
"""
    updated = prepare(driver)
    assert "pip install pre-commit" not in updated
    assert "pre-commit run" not in updated
    assert not any(line.strip() == "pre-commit" for line in updated.splitlines())
    assert 'pip install "$PADDLE_INSTALL_VERSION"' in updated
    assert updated.endswith("    bash model_tests.sh\n")
    assert prepare(updated) == updated
    subprocess.run(["bash", "-n"], input=updated, text=True, check=True)
    for command in (
        "pre-commit run && run_training",
        "pip3 install pre-commit==4.3.0",
        "python -m pip install pre-commit",
        "python3.11 -m pre-commit run",
    ):
        with pytest.raises(ValueError, match="Unrecognized PaddleTest"):
            prepare(command)


@pytest.mark.parametrize(
    "groups, expected",
    [
        ("", ["paddletest"]),
        ("layout", ["layout"]),
        ("doc_preprocessor,ocr", ["doc_preprocessor,ocr"]),
        ("verify", ["verify", "paddletest"]),
    ],
)
def test_gpu_container_dispatch(tmp_path, groups, expected):
    step = next(
        step for step in JOBS["CI_GPU"]["steps"] if step["name"] == "Run CI unittest"
    )
    assert step["env"]["OCR_CASES"] == "${{ needs.plan.outputs.ocr_cases }}"
    assert step["env"]["PDX_CI_PROFILE"] == "${{ needs.plan.outputs.profile }}"
    assert "needs.plan.outputs.ocr_cases" not in step["run"]
    assert "--mount" not in step["run"]
    assert "export PADDLE_PDX_MODEL_SOURCE=bos" in step["run"]
    reporter = WORKFLOW.parents[2] / "tools/report_gpu_ci.py"
    digest = hashlib.sha256(reporter.read_bytes()).hexdigest()
    assert f'echo "{digest}  $reporter" | sha256sum --check -' in step["run"]
    assert 'python3 -I -S "$reporter" run --rm' in step["run"]
    # Run the workflow loop. Stub Docker and record the program selected by
    # each container. Only forward variables passed with -e.
    script = step["run"][step["run"].index("suites=(") :]
    # Skip the image-specific setup before the in-container dispatch.
    script = (
        script[: script.index("set -ex")]
        + script[script.index('if [[ -n "$OCR_CASES" ]]') :]
    )
    for key in ("run_id", "event.pull_request.number", "base_ref"):
        script = script.replace("${{ github." + key + " }}", "test")
    stub = r"""
    python3() { shift 3; docker "$@"; }
    docker() (
        unset OCR_CASES PDX_CI_PROFILE
        while (( $# > 1 )); do
            if [[ "$1" == -e && ( "$2" == OCR_CASES=* || "$2" == PDX_CI_PROFILE=* ) ]]; then
                export "$2"
            fi
            shift
        done
        : "${OCR_CASES?missing Docker variable}"
        : "${PDX_CI_PROFILE?missing profile}"
        if [[ -n "$OCR_CASES" ]]; then
            [[ "$PDX_CI_PROFILE" == paddle ]] || exit 21
        else
            [[ "$PDX_CI_PROFILE" == training ]] || exit 22
        fi
        python() { :; }
        timeout() { echo "${@: -1}"; return "$STATUS"; }
        bash() { if [[ $1 == ci/ci_run.sh ]]; then echo paddletest; fi; }
        export -f python timeout bash
        command bash -ec "$1"
    )
    """

    def run(status):
        return subprocess.run(
            ["bash", "-ec", stub + script],
            cwd=tmp_path,
            env=dict(
                os.environ,
                OCR_CASES=groups,
                PDX_CI_PROFILE="training",
                STATUS=str(status),
            ),
            text=True,
            capture_output=True,
        )

    success = run(0)
    assert success.returncode == 0, success.stderr
    assert success.stdout.splitlines() == expected
    if groups:
        failure = run(1)
        assert failure.returncode != 0
        assert "paddletest" not in failure.stdout


def test_paddletest_enables_structure_with_or_without_upstream_exclusion(tmp_path):
    configure = runpy.run_path(str(WORKFLOW.parents[2] / "tools/prepare_gpu_ci.py"))[
        "configure_structure"
    ]
    blocklist = tmp_path / "black_list.txt"
    config = tmp_path / "pipeline_config.txt"
    entry = "Pipeline:PP-StructureV3\n"
    other = "Pipeline:doc_preprocessor\nPipeline:PP-StructureV3-other\n"
    blocklist.write_text(entry + other)
    config.write_text("ocr: layout_parsing: demo.png\n")
    with pytest.raises(ValueError, match="Missing PaddleTest input"):
        configure(tmp_path)
    config.write_text("ocr: PP-StructureV3: demo.png\n")
    for _ in range(2):
        configure(tmp_path)
        assert blocklist.read_text() == other


@pytest.mark.parametrize(
    "actual,success",
    [("a\nb\n", True), ("b\n", False), ("a\na\nb\n", False), ("", False)],
)
def test_selected_gpu_inventory(tmp_path, actual, success):
    step = next(
        step for step in JOBS["CI_GPU"]["steps"] if step["name"] == "Run CI unittest"
    )
    check = step["run"].split("bash ci/ci_run.sh\n")[1].split("'")[0]
    ci = tmp_path / "ci"
    ci.mkdir()
    (ci / "gpu_expected").write_text("a\nb\n")
    (ci / "gpu_completed").write_text(actual)
    result = subprocess.run(["bash", "-ec", check], cwd=tmp_path)
    assert (result.returncode == 0) == success
