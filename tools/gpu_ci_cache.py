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


"""Expose a trusted read-only snapshot inside a disposable CI worker.

The publisher verifies SHA-256 before the host pins a snapshot for a job.
Do not publish from a worker. A missing entry uses the regular downloader.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

_CACHE = Path("/ci-cache")
_DATASETS = Path("/paddle/dataset/paddlex")


def _assets():
    try:
        manifest = json.loads((_CACHE / "manifest.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if manifest["format"] != 1:
        raise ValueError("Unsupported GPU asset manifest")
    return manifest["assets"]


def _regular(path, size):
    return not path.is_symlink() and path.is_file() and path.stat().st_size == size


def _complete(path, entry):
    # Recheck sizes before exposing the directory. PaddleX treats the mere
    # presence of an official model directory as a complete download.
    files = entry.get("files")
    return (
        bool(files)
        and path.is_dir()
        and not path.is_symlink()
        and all(
            not Path(name).is_absolute()
            and ".." not in Path(name).parts
            and _regular(path / name, size)
            for name, (size, _) in files.items()
        )
    )


def _link(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() and not destination.is_symlink():
        destination.symlink_to(source)


def seed(env):
    """Create local writable directories and link immutable leaf files only."""
    home = Path(env["HOME"])
    pdx = Path(env.get("PADDLE_PDX_CACHE_HOME", home / ".paddlex"))
    for key, entry in _assets().items():
        path = Path(key)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Invalid GPU asset path")
        source = _CACHE / path
        if path.parent == Path("official_models"):
            target = pdx / path
            if (
                not target.exists()
                and not target.is_symlink()
                and _complete(source, entry)
            ):
                for name in entry["files"]:
                    _link(source / name, target / name)
        elif path.parent == Path("fonts") and _regular(source, entry["bytes"]):
            _link(source, pdx / path)
        elif path.parts[0] == "home":
            # PaddleTS fetches tarballs and unpacks each one beside its
            # archive as best_accuracy.pdparams. Never link that output.
            suffix = (
                ".pdparams.tar"
                if path.parent == Path("home/.paddlets/weights")
                else ".pdparams"
            )
            if source.name.endswith(suffix) and _regular(source, entry["bytes"]):
                _link(source, home / path.relative_to("home"))


def sample(name, sha256):
    """Reuse a fixture only when it matches the case's pinned input."""
    if Path(name).name != name:
        return None
    source = _CACHE / "samples" / name
    if source.is_file() and hashlib.sha256(source.read_bytes()).hexdigest() == sha256:
        return source
    return None


def _dataset(config_path, url):
    # PaddleTest renames and truncates training lists. Keep even the first
    # copy private and let its normal dataset and result checks run unchanged.
    name = Path(url).stem
    key = f"datasets/{name}"
    entry = _assets().get(key)
    if not entry or entry["url"] != url or not _complete(_CACHE / key, entry):
        return False

    from yaml import safe_load

    config = safe_load(Path(config_path).read_text(encoding="utf-8"))
    target = Path(config["Global"]["dataset_dir"])
    if (
        target.name != name
        or target.resolve().parent.parent != _DATASETS.resolve()
        or target.exists()
    ):
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        local = Path(work) / name
        for path in entry["files"]:
            dest = local / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_CACHE / key / path, dest)
        local.rename(target)
    print(f"Using private copy of cached dataset {name}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download_dataset", action="store_true")
    parser.add_argument("--config_path")
    parser.add_argument("--dataset_url")
    args = parser.parse_args()
    if args.download_dataset:
        if not _dataset(args.config_path, args.dataset_url):
            os.execv(sys.executable, [sys.executable, "ci/tools.py", *sys.argv[1:]])
    else:
        seed(os.environ)


if __name__ == "__main__":
    main()
