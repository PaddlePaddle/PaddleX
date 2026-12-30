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

"""Table structure cell boxes must be scaled back the way each model normalises them."""

import numpy as np
import pytest

from paddlex.inference.models.table_structure_recognition.processors import (
    TableLabelDecode,
)

# A wide table (width, height), padded to the model's square input.
ORI_SIZE = [551, 132]
PADDING_SIZE = [512, 512]
# The bottom-right cell of the table, as a normalised quadrilateral.
CELL = [0.737, 0.476, 0.969, 0.508, 0.971, 0.953, 0.751, 0.949]


def _decode(model_name):
    decoder = TableLabelDecode(model_name, dict_character=["<tr>", "</tr>", "<td>"])
    td_idx = decoder.dict["<td></td>"]
    end_idx = decoder.dict[decoder.end_str]
    # One "<td></td>" cell, then the end token.
    structure_probs = np.zeros((1, 2, len(decoder.character)), dtype=np.float32)
    structure_probs[0, 0, td_idx] = 1.0
    structure_probs[0, 1, end_idx] = 1.0
    bbox_preds = np.zeros((1, 2, 8), dtype=np.float32)
    bbox_preds[0, 0] = CELL
    (result,) = decoder(
        pred=[bbox_preds, structure_probs],
        img_size=[PADDING_SIZE],
        ori_img_size=[ORI_SIZE],
    )
    return result["bbox"][0]


@pytest.mark.parametrize("model_name", ["SLANet", "SLANeXt_wired", "SLANeXt_wireless"])
def test_per_axis_models_scale_by_the_original_image_size(model_name):
    # These models normalise x by the image's width and y by its height.
    width, height = ORI_SIZE
    expected = [v * (width if i % 2 == 0 else height) for i, v in enumerate(CELL)]
    bbox = _decode(model_name)
    np.testing.assert_allclose(bbox, expected, atol=1)
    assert all(y <= height for y in bbox[1::2])


def test_slanet_plus_scales_by_the_padded_square():
    # SLANet_plus normalises both axes by the padded square, whose side maps to the
    # image's longest side.
    longest = max(ORI_SIZE)
    expected = [v * longest for v in CELL]
    np.testing.assert_allclose(_decode("SLANet_plus"), expected, atol=1)
