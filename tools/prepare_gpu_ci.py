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

import re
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


if __name__ == "__main__":
    driver = Path(sys.argv[1])
    driver.write_text(
        prepare_driver(driver.read_text(encoding="utf-8")), encoding="utf-8"
    )
