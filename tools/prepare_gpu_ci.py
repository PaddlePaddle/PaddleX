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

import argparse
import re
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


def configure_structure(ci, *, already_tested):
    """Run the default PP-StructureV3 once, even if PaddleTest excludes it."""
    blocklist = ci / "black_list.txt"
    entry = "Pipeline:PP-StructureV3"
    lines = blocklist.read_text(encoding="utf-8").splitlines()
    if already_tested:
        # The verification run has just exercised all targeted cases.
        if entry not in lines:
            lines.append(entry)
    else:
        # PaddleTest silently skips pipelines without an input.
        config = (ci / "pipeline_config.txt").read_text(encoding="utf-8")
        if not re.search(r"^ocr: PP-StructureV3: \S+", config, re.MULTILINE):
            raise ValueError("Missing PaddleTest input for PP-StructureV3")
        lines = [line for line in lines if line != entry]
    blocklist.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("driver", type=Path)
    parser.add_argument("--ocr-cases", choices=("", "verify"), default="")
    args = parser.parse_args()
    driver = args.driver
    configure_structure(driver.parent, already_tested=args.ocr_cases == "verify")
    driver.write_text(
        prepare_driver(driver.read_text(encoding="utf-8")), encoding="utf-8"
    )
