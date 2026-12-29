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


from io import BytesIO

import pytest

pytest.importorskip("docx")
pytest.importorskip("bs4")

from paddlex.inference.common.result.converter import word_converter as wc  # isort:skip


def _export(cells_html):
    """Export one HTML table row through WordConverter and read the DOCX back."""
    html = (
        "<table><tr>" + "".join(f"<td>{c}</td>" for c in cells_html) + "</tr></table>"
    )
    doc = wc.WordConverter.convert(
        [{"type": "table", "content": html, "bbox": [10, 10, 400, 100]}],
        abs_image_paths={},
        original_image_width=1000,
    )
    out = BytesIO()
    doc.save(out)
    out.seek(0)
    from docx import Document

    return [cell.text for cell in Document(out).tables[0].rows[0].cells]


@pytest.mark.parametrize(
    "cell_html,expected",
    [
        # Spaces next to an inline tag are kept
        ("New <strong>York</strong> City", "New York City"),
        ("New <b>York</b> City", "New York City"),
        ("New <strong>York</strong> City ", "New York City"),
        # Source line breaks around inline tags collapse to one space
        ("\n    New <strong>York</strong> City\n  ", "New York City"),
        ("New <strong>York</strong>\n  City", "New York City"),
        ("New\n  <strong>York</strong> City", "New York City"),
        ("New <strong> York </strong> City", "New York City"),
        # Nested inline tags
        ("a <strong>b <em>c</em> d</strong> e", "a b c d e"),
        ("<b>New <em> York </em> City</b>", "New York City"),
        ("a  <b>b</b>  c", "a b c"),
        # A comment is not cell text
        ("a <!-- note --><b>b</b>", "a b"),
        # Inline tags without text or with only blanks do not duplicate the separator
        ("<span></span>word", "word"),
        ("word<span></span>", "word"),
        ("a <span></span> b", "a b"),
        ("a <span> </span> b", "a b"),
        # A non-breaking space is a separator too
        ("New&nbsp;<strong>York</strong> City", "New\xa0York City"),
        # Unicode whitespace-only segments must not hide cell edges
        ("&nbsp;<b>&nbsp;York</b>", "York"),
        ("<b>York&nbsp;</b>&nbsp;", "York"),
        ("&nbsp;<b>&nbsp;</b>", ""),
        ("a&nbsp;<b>b</b>&nbsp;c", "a\xa0b\xa0c"),
        # A whole-cell tag keeps its text without edge whitespace
        ("\n  <b>York</b>\n", "York"),
        # No space in the source: nothing is added
        ("inter<strong>mix</strong>ed", "intermixed"),
        ("<b>inter</b>mixed", "intermixed"),
    ],
)
def test_table_cell_keeps_spaces_around_inline_tags(cell_html, expected):
    assert _export([cell_html]) == [expected]


def test_dollar_signs_across_an_inline_tag_stay_text():
    # Each piece is checked for a formula on its own, as before the change, so
    # two prices do not pair up into one formula across the tag.
    assert _export(["price $<b>5</b> and $6"]) == ["price $5 and $6"]


def test_nested_formula_keeps_original_tag_boundary(monkeypatch):
    from lxml import etree

    calls = []

    def convert(latex, display=False):
        calls.append((latex, display))
        return etree.Element(
            "{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath"
        )

    monkeypatch.setattr(wc, "_latex_to_omml", convert)
    assert _export(["<b>$x<em>+</em>y$</b>"]) == [""]
    assert calls == [("x+y", False)]
    calls.clear()
    assert _export(["price $<b>5</b> and $6"]) == ["price $5 and $6"]
    assert calls == []


def test_hidden_style_and_script_are_not_cell_text():
    assert _export(
        ["<span>hello<style>secret</style><script>code</script> world</span>"]
    ) == ["hello world"]
    assert _export(["<span>hello <em>visible</em> world</span>"]) == [
        "hello visible world"
    ]


def test_spaces_are_kept_per_cell_not_joined_across_cells():
    cells = ["New <strong>York</strong> City", "inter<strong>mix</strong>ed", ""]
    assert _export(cells) == ["New York City", "intermixed", ""]


IMG = '<img src="imgs/x.jpg"/>'


@pytest.mark.parametrize(
    "cell_html,expected",
    [
        # Spaces next to a cell image are kept, line breaks become one space
        ("a " + IMG + " b", "a  b"),
        ("a\n  " + IMG + "\n  b", "a  b"),
        ("\n  " + IMG + " a", " a"),
        ("a\n  " + IMG + "\n  ", "a "),
        # No blank in the source: nothing is added
        ("a" + IMG + "b", "ab"),
        # An image nested in another tag is not written; its blanks still collapse
        ("<b>a\n  " + IMG + "\n  b</b>", "a b"),
    ],
)
def test_blanks_next_to_a_cell_image(cell_html, expected):
    # The image path is not registered, so only the text runs are written.
    assert _export([cell_html]) == [expected]


def test_registered_cell_image_is_written_between_the_text_runs(tmp_path):
    from docx.oxml.ns import qn

    image = tmp_path / "x.jpg"
    image.write_bytes(_tiny_png())
    content = "<table><tr><td>New\n  " + IMG + "\n  York</td></tr></table>"
    doc = wc.WordConverter.convert(
        [{"type": "table", "content": content, "bbox": [10, 10, 400, 100]}],
        abs_image_paths={"imgs/x.jpg": str(image)},
        original_image_width=1000,
    )
    runs = doc.tables[0].cell(0, 0).paragraphs[0].runs
    assert [r.text for r in runs] == ["New ", "", " York"]
    assert len(runs[1]._element.findall(qn("w:drawing"))) == 1


def _tiny_png():
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (8, 8), (255, 255, 255)).save(out, format="PNG")
    return out.getvalue()


def test_plain_text_table_cells_are_still_trimmed():
    doc = wc.WordConverter.convert(
        [{"type": "table", "content": " a \t b \nc\t d", "bbox": [10, 10, 400, 100]}],
        abs_image_paths={},
        original_image_width=1000,
    )
    table = doc.tables[0]
    assert [[c.text for c in r.cells] for r in table.rows] == [["a", "b"], ["c", "d"]]


def _doc_translation_word(tmp_path, md_line, where="table"):
    """Export one Markdown line through the PP-DocTranslation Word export."""
    from paddlex.utils.deps import is_dep_available

    if not is_dep_available("opencv-contrib-python"):
        pytest.skip("importing the PP-DocTranslation result needs opencv-contrib")
    from paddlex.inference.pipelines.pp_doctranslation.result import MarkdownResult

    html = (
        '<div style="text-align: center">' + md_line + "</div>"
        if where == "centered-div"
        else md_line
    )
    result = MarkdownResult(
        {"input_path": str(tmp_path / "page.png"), "markdown_texts": html}
    )
    result.save_to_word(str(tmp_path))
    from docx import Document

    doc = Document(str(tmp_path / "page.docx"))
    return [[c.text for c in r.cells] for r in doc.tables[0].rows]


@pytest.mark.parametrize("where", ["table", "centered-div"])
@pytest.mark.parametrize(
    "cell_html,expected",
    [
        ("New <strong>York</strong> City", "New York City"),
        ("inter<strong>mix</strong>ed", "intermixed"),
        # The Markdown text is exported line by line, so no line break here
        ("  <b>York</b>  ", "York"),
        ("&nbsp;<b>&nbsp;York</b>", "York"),
        ("<b>York&nbsp;</b>&nbsp;", "York"),
        ('a <img src="imgs/x.jpg"/> b', "a  b"),
    ],
)
def test_doc_translation_word_table_cell(tmp_path, cell_html, expected, where):
    if where == "centered-div" and "<img" in cell_html:
        pytest.skip("centered divs containing an image take the image branch")
    html = (
        "<table><tr><td>"
        + cell_html
        + "</td><td>inter<strong>mix</strong>ed</td></tr></table>"
    )
    assert _doc_translation_word(tmp_path, html, where) == [[expected, "intermixed"]]
