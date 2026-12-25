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

"""Fetch missing MambaVision weights from the pinned AI Studio Git LFS release."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

REPO = "https://git.aistudio.baidu.com/MambaVision/MambaVision-CINN.git"
ASSETS = json.loads(Path(__file__).with_name("asset_manifest.json").read_text())


def verify(path, spec):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if (
        path.stat().st_size != spec["size_bytes"]
        or digest.hexdigest() != spec["sha256"]
    ):
        raise ValueError(
            f"Size or SHA-256 mismatch for {path}. Check for a Git LFS pointer."
        )
    print(f"{path.name}: SHA-256 OK", flush=True)
    return digest.hexdigest()


def prepare(model, target):
    models = ASSETS["models"]
    if model != "all" and model not in models:
        raise ValueError(f"Unknown model: {model}")
    selected = models.values() if model == "all" else [models[model]]
    pending = {}
    for spec in selected:
        path = target / spec["weight_file"]
        if path.exists():
            verify(path, spec)
        else:
            pending[path.name] = spec
    if not pending:
        return

    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        # Only touch a new checkout. A failed transfer cannot corrupt cached weights.
        def git(*args):
            subprocess.run(
                ["git", *args],
                cwd=tmp,
                check=True,
                env=dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_LFS_SKIP_SMUDGE="1"),
            )

        git("clone", "--no-checkout", REPO, ".")
        git("lfs", "install", "--local")
        git("checkout", "--detach", ASSETS["revision"])
        include = ",".join(f"weights/{name}" for name in pending)
        git("lfs", "pull", "--include=" + include, "--exclude=", "origin")
        for name, spec in pending.items():
            source = Path(tmp) / "weights" / name
            verify(source, spec)
            os.link(source, target / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    try:
        prepare(args.model, args.target)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
