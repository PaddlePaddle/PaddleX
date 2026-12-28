#!/usr/bin/env python3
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

import argparse
import re
from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote, urlsplit


class Violation(NamedTuple):
    path: Path
    line_number: int
    ref: str
    url: str


def _compile_link_pattern(repo_slug):
    escaped_repo = re.escape(repo_slug)
    return re.compile(
        rf"https://github\.com/{escaped_repo}/(?:blob|tree)/(?P<ref>[^/\s)\]\"'<>]+)"
        rf"(?P<rest>/[^\s)\]\"'<>]*)?"
    )


def find_forbidden_links(root, repo_slug, forbidden_refs):
    root = Path(root)
    forbidden_refs = set(forbidden_refs)
    link_pattern = _compile_link_pattern(repo_slug)
    violations = []

    for path in sorted(root.rglob("*.md")):
        if not path.is_file():
            continue
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), 1
        ):
            for match in link_pattern.finditer(line):
                ref = match.group("ref")
                if ref in forbidden_refs:
                    violations.append(
                        Violation(
                            path=path,
                            line_number=line_number,
                            ref=ref,
                            url=match.group(0),
                        )
                    )
    return violations


def find_broken_internal_links(root):
    # Keep the release workflow's GitHub-only check free of parser dependencies.
    from bs4 import BeautifulSoup
    from markdown import markdown

    for path in sorted(Path(root).rglob("*.md")):
        if not path.is_file():
            continue
        html = markdown(path.read_text(encoding="utf-8"), extensions=["fenced_code"])
        for anchor in BeautifulSoup(html, "html.parser").find_all("a", href=True):
            href = anchor["href"]
            parsed = urlsplit(href)
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            target = unquote(parsed.path)
            if target.startswith("/") or not (path.parent / target).exists():
                yield path, href


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Reject docs links that point to moving GitHub source refs."
    )
    parser.add_argument("--root", default="docs", help="Directory to scan.")
    parser.add_argument(
        "--repo-slug", required=True, help="Example: PaddlePaddle/PaddleX"
    )
    parser.add_argument(
        "--forbidden-ref",
        action="append",
        required=True,
        help="Moving source ref to reject. Can be passed multiple times.",
    )
    parser.add_argument(
        "--internal", action="store_true", help="Also verify local Markdown links."
    )
    args = parser.parse_args(argv)

    violations = find_forbidden_links(
        args.root,
        repo_slug=args.repo_slug,
        forbidden_refs=set(args.forbidden_ref),
    )
    broken = list(find_broken_internal_links(args.root)) if args.internal else []
    for path, href in broken:
        print(f"{path}: missing local link target {href!r}")
    if violations:
        for violation in violations:
            print(
                f"{violation.path}:{violation.line_number}: "
                f"forbidden GitHub ref '{violation.ref}' in {violation.url}"
            )
        return 1
    return int(bool(broken))


if __name__ == "__main__":
    raise SystemExit(main())
