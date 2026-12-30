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


import pytest
from bs4 import BeautifulSoup

from paddlex.inference.pipelines.layout_parsing import merge_table
from paddlex.inference.pipelines.paddleocr_vl.doc_postprocess.engine import fast_html


@pytest.mark.parametrize(
    "header",
    [
        "",
        "<tr><th>Item</th><th>Cost</th></tr>",
        "<thead><tr><td>Item</td><td>Cost</td></tr></thead>",
    ],
)
@pytest.mark.parametrize("cached", [False, True])
def test_repeated_first_item_survives_table_merge(header, cached):
    item = "<tr><td>Tea</td><td>2</td></tr>"

    def table(last):
        html = (
            f"<table>{header}<tbody>{item}"
            f"<tr><td>{last}</td><td>3</td></tr></tbody></table>"
        )
        return fast_html.parse(html) if cached else BeautifulSoup(html, "html.parser")

    first, second = table("Coffee"), table("Cake")
    if cached:
        skip, _ = merge_table.detect_table_headers(first, second)
        merged = str(fast_html.append_rows(first, second, skip))
    else:
        merged = merge_table.perform_table_merge(first, second)

    rows = BeautifulSoup(merged, "html.parser").find_all("tr")
    expected = ["Tea", "Coffee", "Tea", "Cake"]
    if header:
        expected.insert(0, "Item")
    assert [row.find(["td", "th"]).get_text() for row in rows] == expected


def test_row_heading_is_not_a_column_header():
    html = "<table><tr><th scope='row'>Tea</th><td>2</td></tr></table>"
    first = BeautifulSoup(html, "html.parser")
    second = BeautifulSoup(html, "html.parser")
    assert merge_table.detect_table_headers(first, second) == (0, False)


def test_matching_headers_stop_at_limit_or_first_difference():
    def table(unit):
        return BeautifulSoup(
            f"<table><thead><tr><td>Price</td></tr><tr><td>{unit}</td></tr>"
            "</thead></table>",
            "html.parser",
        )

    first = table("USD")
    assert merge_table.detect_table_headers(first, table("USD")) == (2, True)
    assert merge_table.detect_table_headers(first, table("EUR")) == (1, True)
    assert merge_table.detect_table_headers(first, table("USD"), 1) == (1, True)
    assert merge_table.detect_table_headers(first, table("USD"), 0) == (0, False)
