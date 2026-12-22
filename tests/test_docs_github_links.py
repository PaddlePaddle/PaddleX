# Copyright (c) 2024 PaddlePaddle Authors. All Rights Reserved.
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

import importlib.util
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_tool(name):
    spec = importlib.util.spec_from_file_location(
        name, REPO_ROOT / "tools" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_check_docs_github_links_rejects_moving_source_refs(tmp_path):
    checker = _load_tool("check_docs_github_links")
    doc_path = tmp_path / "doc.md"
    doc_path.write_text(
        "[config](https://github.com/PaddlePaddle/PaddleX/blob/develop/paddlex/config.yaml)\n",
        encoding="utf-8",
    )

    violations = checker.find_forbidden_links(
        tmp_path,
        repo_slug="PaddlePaddle/PaddleX",
        forbidden_refs={"develop", "main", "master"},
    )

    assert len(violations) == 1
    assert violations[0].path == doc_path
    assert violations[0].ref == "develop"
    assert violations[0].line_number == 1


def test_check_docs_github_links_allows_versioned_and_placeholder_refs(tmp_path):
    checker = _load_tool("check_docs_github_links")
    doc_path = tmp_path / "doc.md"
    doc_path.write_text(
        "\n".join(
            [
                "[release](https://github.com/PaddlePaddle/PaddleX/blob/release/3.5/paddlex/config.yaml)",
                "[placeholder](https://github.com/PaddlePaddle/PaddleX/blob/{{PADDLEX_GITHUB_REF}}/paddlex/config.yaml)",
            ]
        ),
        encoding="utf-8",
    )

    violations = checker.find_forbidden_links(
        tmp_path,
        repo_slug="PaddlePaddle/PaddleX",
        forbidden_refs={"develop", "main", "master"},
    )

    assert violations == []


def test_resolve_doc_github_refs_replaces_placeholders(tmp_path):
    resolver = _load_tool("resolve_doc_github_refs")
    doc_path = tmp_path / "doc.md"
    doc_path.write_text(
        "[config](https://github.com/PaddlePaddle/PaddleX/blob/{{PADDLEX_GITHUB_REF}}/paddlex/config.yaml)\n",
        encoding="utf-8",
    )

    changed = resolver.resolve_placeholders(
        tmp_path,
        placeholder="{{PADDLEX_GITHUB_REF}}",
        source_ref="release/3.5",
    )

    assert changed == [doc_path]
    assert (
        doc_path.read_text(encoding="utf-8")
        == "[config](https://github.com/PaddlePaddle/PaddleX/blob/release/3.5/paddlex/config.yaml)\n"
    )


def test_internal_links(tmp_path):
    checker = _load_tool("check_docs_github_links")
    (tmp_path / "with space.md").touch()
    (tmp_path / "directory.md").mkdir()
    absolute = "/" + (tmp_path / "exists.md").as_posix().lstrip("/")
    (tmp_path / "exists.md").touch()
    path = tmp_path / "guide.md"
    path.write_text(
        "[anchor](#section) [local](with%20space.md?ref=v1#name) "
        "[external](https://example.org/abc) [bad](missing.md#name) "
        f"[absolute](/abs/path.md) [exists](<{absolute}>)\n"
        "\n```md\n[example](other.md)\n```\n",
        encoding="utf-8",
    )
    assert list(checker.find_broken_internal_links(tmp_path)) == [
        (path, "missing.md#name"),
        (path, "/abs/path.md"),
        (path, absolute),
    ]
    args = [
        "--root",
        str(tmp_path),
        "--repo-slug",
        "org/repo",
        "--forbidden-ref",
        "main",
    ]
    assert checker.main(args) == 0
    assert checker.main([*args, "--internal"]) == 1


def test_release_link_check_without_site_packages(tmp_path):
    (tmp_path / "guide.md").write_text("[local](missing.md)", encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(REPO_ROOT / "tools/check_docs_github_links.py"),
            "--root",
            str(tmp_path),
            "--repo-slug",
            "PaddlePaddle/PaddleX",
            "--forbidden-ref",
            "develop",
        ],
        check=True,
    )
