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

from paddlex.inference.pipelines.layout_parsing.pipeline_v2 import (
    _LayoutParsingPipelineV2,
)


@pytest.mark.parametrize(
    "left,right,expected",
    [("one", "paragraph", "one paragraph"), ("跨页", "段落", "跨页段落")],
)
def test_layout_uses_translation_markdown_result(left, right, expected):
    pipeline = _LayoutParsingPipelineV2({}, device="cpu", initial_predictor=False)
    result = pipeline.concatenate_markdown_pages(
        [
            {"markdown_texts": left, "page_continuation_flags": (True, False)},
            {"markdown_texts": right, "page_continuation_flags": (False, True)},
            {"markdown_texts": "next", "page_continuation_flags": (True, True)},
        ]
    )
    assert result.markdown["markdown_texts"].strip() == f"{expected}\n\nnext"
