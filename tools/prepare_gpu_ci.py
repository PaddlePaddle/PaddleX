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

"""Adapt the downloaded PaddleTest driver inside the disposable GPU container."""

import os
import re
import subprocess
import sys
from pathlib import Path


def prepare_driver(script):
    # PaddleTest currently has no switch for its embedded pre-commit block.
    # Only replace its standalone install and invocation lines. Never strip a
    # range of shell code that might include future setup or model commands.
    lines = []
    for line in script.splitlines(keepends=True):
        command = line.strip()
        if re.fullmatch(r"pip install pre-commit==[\d.]+ \|\| exit 1", command):
            continue
        if command in {
            "pre-commit",
            "pre-commit run --show-diff-on-failure --all-files",
            'pre-commit run --show-diff-on-failure --from-ref "$CI_BASE_SHA" --to-ref HEAD',
        }:
            line = line.replace(command, 'echo "pre-commit already ran on CPU"')
        elif re.match(
            r"^(?:python[\d.]*\s+-m\s+)?(?:pip[\d.]*\s+install\s+)?pre-commit\b",
            command,
        ):
            raise ValueError(f"Unrecognized PaddleTest pre-commit command: {command}")
        lines.append(line)
    return "".join(lines)


def configure_structure(ci):
    """Enable default PP-StructureV3 in every PaddleTest run."""
    # PaddleTest silently skips pipelines without an input.
    config = (ci / "pipeline_config.txt").read_text(encoding="utf-8")
    if not re.search(r"^ocr: PP-StructureV3: \S+", config, re.MULTILINE):
        raise ValueError("Missing PaddleTest input for PP-StructureV3")
    blocklist = ci / "black_list.txt"
    lines = blocklist.read_text(encoding="utf-8").splitlines(keepends=True)
    blocklist.write_text(
        "".join(line for line in lines if line.strip() != "Pipeline:PP-StructureV3"),
        encoding="utf-8",
    )


def prepare_prediction_setup(setup):
    """Keep PaddleTest's editable base install and environment check."""
    # The upstream condition runs the training repo installer even for a
    # pipeline PR. CI_DEBUG also disables real tests, so never use it here.
    guard = 'if [[ $TEST_RANGE != "pipeline" || -z $CI_DEBUG ]];then'
    installer = guard + "\n    eval ${install_deps_cmd}"
    markers = (
        """install_pdx_cmd='pip install -e ".[base]"'""",
        "eval $install_pdx_cmd",
        installer,
        "pip freeze > all_packages.txt",
        'cmd="${PYTHON_PATH} ${BASE_PATH}/tools.py --check_env"',
    )
    offset = 0
    for marker in markers:
        if setup.count(marker) != 1 or marker not in setup[offset:]:
            raise ValueError(f"Unexpected PaddleTest prediction setup: {marker}")
        offset = setup.index(marker) + len(marker)
    # Preserve the original installer and retries for explicit suite requests.
    return setup.replace(
        installer,
        "if [[ -z $MODE ]]; then\n"
        '    echo "GPU setup: training suites skipped"\n'
        + installer.replace("if ", "elif ", 1),
    )


def prepare_parallel(script, ci, scope=""):
    """Split only after installation and environment checks, inside the GPU container."""
    boundary = "IFS=$' '\nblack_list_file="
    module = 'module_name=$(func_parser_value "${lines[line_num]}")'
    train = "device_info=$(get_device_list)"
    # Match PaddleTest's spelling. Count actual calls after the predict blacklist.
    predict = "run_command ${offcial_model_predict_cmd} ${module_name}"
    pipeline = 'check_pipeline $pipeline_name "" "" $input'
    if script.count(boundary) != 1:
        raise ValueError("Unexpected PaddleTest driver layout: setup boundary")
    setup, suite = script.split(boundary)
    early_exit = "if [[ $LOCAL_RUN_WO_PIPLINE == 1 ]];then"
    for section, markers in (
        (setup, (train, predict) if scope == "inference" else (train,)),
        (suite, (module, pipeline, early_exit)),
    ):
        for marker in markers:
            if section.count(marker) != 1 or script.count(marker) != 1:
                raise ValueError(f"Unexpected PaddleTest driver layout: {marker}")
    if scope in ("inference", "pipeline"):
        setup = prepare_prediction_setup(setup)
    # Leave batch sizes, dataset sizes, epochs, blacklists and all model checks
    # unchanged. Each module (including the dataset it rewrites) has one owner.
    if scope == "inference":
        setup = setup.replace(
            predict, predict + "\n                ((predict_count+=1))"
        )
    elif not scope:
        setup = setup.replace(
            train,
            train
            + '\n            if [[ "$mode" == train ]]; then ((train_count+=1)); fi',
        )
    suite = (boundary + suite).replace(
        module, module + '\n            owns_module "$module_name" || continue'
    )
    # Check model work before PaddleTest's early exit. For pipeline-only
    # changes both workers must reach the pipeline loop and own a case.
    if scope == "pipeline":
        suite = suite.replace(
            pipeline, 'owns_pipeline "$pipeline_name" || continue\n    ' + pipeline
        )
    else:
        if scope == "inference":
            guard = '(( DEVICE_ID == 1 || predict_count > 0 )) || { echo "ERROR: no official predictions ran"; exit 1; }'
        else:
            guard = (
                '(( train_count > 0 )) || { echo "ERROR: no training ran"; exit 1; }'
            )
        suite = suite.replace(early_exit, guard + "\n" + early_exit)
    suite = suite.replace(pipeline, pipeline + "\n    ((pipeline_count+=1))")
    suite += (
        '\n(( pipeline_count > 0 )) || { echo "ERROR: no pipelines ran"; exit 1; }\n'
    )
    (ci / "gpu_suite.sh").write_text(suite, encoding="utf-8")
    return setup + 'source "$BASE_PATH/../tools/parallel_gpu_ci.sh"\n'


def needs_distributed(base):
    # Check the merge commit against its first parent, including both paths
    # of renames. Retain distributed coverage if the comparison is unavailable.
    if not base or not re.fullmatch(r"[a-f0-9]{40}", base):
        return True
    try:
        diff = subprocess.check_output(
            ["git", "diff", "--name-only", "--no-renames", "-z", base, "HEAD", "--"]
        )
    except (OSError, subprocess.CalledProcessError):
        return True
    paths = [os.fsdecode(p) for p in diff.split(b"\0") if p]
    return not paths or any(
        path.startswith(
            (
                "paddlex/repo_apis/",
                "paddlex/modules/",
                "paddlex/configs/modules/",
                "tests/repo_apis/",
                "tests/modules/",
            )
        )
        or path in {"main.py", "paddlex/engine.py", "paddlex/utils/device.py"}
        or (
            path.endswith(".py")
            and any(word in path for word in ("distributed", "launch"))
        )
        for path in paths
    )


def prepare(driver):
    configure_structure(driver.parent)
    script = prepare_driver(driver.read_text(encoding="utf-8"))
    # Manual dispatch keeps the original distributed regression path.
    scope = os.environ.get("TEST_RANGE", "")
    if os.environ.get("AGILE_PULL_ID") and os.environ.get("DEVICE_ID") == "0,1":
        if not scope and needs_distributed(os.environ.get("CI_BASE_SHA")):
            print("GPU scope: distributed training regression")
        elif scope in ("", "inference", "pipeline"):
            # The console reporter matches this line exactly. The plan shows the scope.
            print("GPU scope: two single-GPU workers")
            script = prepare_parallel(script, driver.parent, scope)
    driver.write_text(script, encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
