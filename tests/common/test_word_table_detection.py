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

import importlib.util
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("bs4")
docx = pytest.importorskip("docx")


@pytest.fixture(scope="module")
def word_converter():
    # Load the standalone converter without initializing PaddleX or its model sources.
    root = Path(__file__).resolve().parents[2]
    path = root / "paddlex/inference/common/result/converter/word_converter.py"
    spec = importlib.util.spec_from_file_location("word_converter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("label", "content", "expected"),
    [
        (
            "table",
            "Key\tValue\n<table_name>\tusers",
            [["Key", "Value"], ["<table_name>", "users"]],
        ),
        ("chart", "<table-id>|42", [["<table-id>", "42"]]),
        ("table", "a\tb\nc\td", [["a", "b"], ["c", "d"]]),
        ("table", "<table><tr><td>X</td></tr></table>", [["X"]]),
        (
            "table",
            '<html><table class="data"><tr><th>City</th></tr>'
            "<tr><td>Paris</td></tr></table></html>",
            [["City"], ["Paris"]],
        ),
    ],
)
def test_word_table_format_detection(word_converter, label, content, expected):
    block = SimpleNamespace(label=label, content=content, image=None)
    blocks, _ = word_converter.build_word_blocks([block])
    doc = word_converter.WordConverter.convert(blocks, abs_image_paths={})
    output = BytesIO()
    doc.save(output)
    output.seek(0)
    tables = docx.Document(output).tables
    assert len(tables) == 1
    assert [[cell.text for cell in row.cells] for row in tables[0].rows] == expected
