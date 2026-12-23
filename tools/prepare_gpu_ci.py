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


def prepare_parallel(script, ci):
    """Split only after installation and environment checks, inside the GPU container."""
    boundary = "IFS=$' '\nblack_list_file="
    module = 'module_name=$(func_parser_value "${lines[line_num]}")'
    train = "device_info=$(get_device_list)"
    pipeline = 'check_pipeline $pipeline_name "" "" $input'
    if script.count(boundary) != 1:
        raise ValueError("Unexpected PaddleTest driver layout: setup boundary")
    setup, suite = script.split(boundary)
    early_exit = "if [[ $LOCAL_RUN_WO_PIPLINE == 1 ]];then"
    for section, markers in (
        (setup, (train,)),
        (suite, (module, pipeline, early_exit)),
    ):
        for marker in markers:
            if section.count(marker) != 1 or script.count(marker) != 1:
                raise ValueError(f"Unexpected PaddleTest driver layout: {marker}")
    # Leave batch sizes, dataset sizes, epochs, blacklists and all model checks
    # unchanged. Each module (including the dataset it rewrites) has one owner.
    setup = setup.replace(
        train,
        train + '\n            if [[ "$mode" == train ]]; then ((train_count+=1)); fi',
    )
    suite = (boundary + suite).replace(
        module, module + '\n            owns_module "$module_name" || continue'
    )
    suite = suite.replace(pipeline, pipeline + "\n    ((pipeline_count+=1))")
    # The upstream early exit for model-only runs must validate its work too.
    suite = suite.replace(
        early_exit,
        '(( train_count > 0 )) || { echo "ERROR: no training ran"; exit 1; }\nif [[ $LOCAL_RUN_WO_PIPLINE == 1 ]];then',
    )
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
    if (
        os.environ.get("AGILE_PULL_ID")
        and not os.environ.get("TEST_RANGE")
        and os.environ.get("DEVICE_ID") == "0,1"
    ):
        if needs_distributed(os.environ.get("CI_BASE_SHA")):
            print("GPU scope: distributed training regression")
        else:
            print("GPU scope: two single-GPU workers")
            script = prepare_parallel(script, driver.parent)
    driver.write_text(script, encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
