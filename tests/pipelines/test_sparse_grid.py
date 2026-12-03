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
import __future__
import ast
import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest


def _module():
    path = (
        Path(__file__).resolve().parents[2]
        / "paddlex/inference/pipelines/paddleocr_vl/sparse_grid.py"
    )
    spec = importlib.util.spec_from_file_location("sparse_grid", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


grid = _module()


def sample_table(rows=22, cols=12):
    """A public test fixture: only four printed rows, with an intentionally long empty interval."""
    width, height, margin = 163, 62, 35
    image = np.full(
        (margin * 2 + rows * height, margin * 2 + cols * width, 3), 255, np.uint8
    )
    for i in range(rows + 1):
        cv2.line(
            image,
            (margin, margin + height * i),
            (margin + width * cols, margin + height * i),
            (0, 0, 0),
            3,
        )
    for j in range(cols + 1):
        cv2.line(
            image,
            (margin + j * width, margin),
            (margin + j * width, margin + height * rows),
            (0, 0, 0),
            3,
        )
    for j in range(cols):
        for i, value in (
            (0, 100 + j),
            (1, 610 + j),
            (rows - 2, 870 + j),
            (rows - 1, 300 + j),
        ):
            cv2.putText(
                image,
                str(value),
                (margin + j * width + 14, margin + i * height + 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 0),
                2,
            )
    return image


def test_faint_print_prevents_classifying_a_flat_band_as_empty():
    image = sample_table(11, 5)
    assert not grid._faint_ink_on_flat_paper(image, 165, 525)
    cv2.putText(
        image, "123.45", (400, 370), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (247, 247, 247), 2
    )
    assert grid._faint_ink_on_flat_paper(image, 165, 525)
    assert grid.propose(image, 5) is None


def test_verified_ink_cannot_turn_into_a_blank_cell_despite_matching_spans():
    plan = grid.Plan(1, 1, 3, 2, 15, 40, 85, ((0, 1, True), (1, 1, True)))
    html = (
        "<table><tr><td>one</td><td>two</td></tr><tr><td>A</td><td></td></tr></table>"
    )
    assert grid.restore(html, plan) is None
    assert (
        grid.restore(html.replace("<td></td>", "<td>B</td>"), plan).count("<tr>") == 5
    )


def test_optional_retry_failure_preserves_other_results(monkeypatch):
    image = sample_table(11, 5)
    blocks = [
        {"img": image, "_grid_allowed": True},
        {"img": image, "_grid_allowed": True},
    ]
    first = "<fcel>11<nl>" + ("<ecel><ecel><nl>" * 12)
    results = [
        {"result": first, "_table_finish": "length"},
        {"result": "ordinary", "_table_finish": "stop"},
    ]
    plan = grid.Plan(1, 1, 3, 2, 15, 40, 85)
    monkeypatch.setattr(grid, "propose", lambda *args: (image, plan))

    def timeout(*a, **kw):
        raise TimeoutError("second read")

    grid.repair(
        blocks,
        results,
        SimpleNamespace(predict=timeout),
        {},
        lambda _: "<table><tr><td>A</td><td>B</td></tr></table>",
        None,
        None,
    )
    assert [r["result"] for r in results] == [first, "ordinary"]
    assert not any("_grid_html" in b for b in blocks)


@pytest.fixture(scope="module")
def decode_spots():
    # Exercise the production decoder without requiring the rest of the inference stack.
    path = Path(grid.__file__).with_name("utils.py")
    items = [
        node
        for node in ast.parse(path.read_text(encoding="utf8")).body
        if (
            isinstance(node, ast.Assign)
            and any(
                getattr(t, "id", "")
                in {"ANNOT_TEXT_RE", "LOC_ITEM_RE", "LOC_BLOCK_RE", "LOC_TOKEN_RE"}
                for t in node.targets
            )
        )
        or (
            isinstance(node, ast.FunctionDef)
            and node.name == "post_process_for_spotting"
        )
    ]
    scope = {"re": re}
    exec(
        compile(
            ast.Module(body=items, type_ignores=[]),
            str(path),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        scope,
    )
    return scope["post_process_for_spotting"]


@pytest.mark.parametrize(
    "case", ["valid", "tagged", "in_band", "unlocated", "outside", "point"]
)
def test_spotting_must_account_for_all_text_and_geometry(case, decode_spots):
    im = sample_table(11, 5)
    plan = grid.Plan(1, 1, 2, 1, 15, 40, 85, (), 0, 60, 95)
    html = "<table><tr><td>A</td></tr><tr><td></td></tr><tr><td></td></tr><tr><td>B</td></tr></table>"

    def loc(top, bot):
        return "".join(f"<|LOC_{v}|>" for v in (100, top, 150, top, 150, bot, 100, bot))

    coords = loc(750, 850)
    raw = {
        "valid": "B" + coords,
        "tagged": "<|TEXT_START|>B<|TEXT_END|><|LOC_BEGIN|>" + coords + "<|LOC_END|>",
        "in_band": "123.45" + loc(350, 400) + "\nB" + coords,
        "unlocated": "B" + coords + "\n123.45",
        "outside": "B" + loc(1050, 1150),
        "point": "B" + "<|LOC_850|>" * 8,
    }[case]
    pred = lambda *a, **kw: [{"result": raw, "_table_finish": "stop"}]
    assert grid._check_band(im, plan, html, pred, {}, lambda x: x, decode_spots) is (
        case in ("valid", "tagged")
    )


def test_formula_and_figure_paths_keep_the_original():
    assert grid._has_math_delimiters(r"rate \(x\)")
    table = {
        "label": "table",
        "box": [0, 0, 300, 200],
        "quad": [[0, 0], [300, 0], [300, 200], [0, 200]],
    }
    assert grid.allowed(table, [table])
    assert not grid.allowed(table, [table, {"label": "seal", "box": [12, 12, 33, 44]}])
