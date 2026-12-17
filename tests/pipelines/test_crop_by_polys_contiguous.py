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

"""CropByPolys gives the same crops for a non-contiguous page (e.g. ``bgr[:, :, ::-1]``)
as for the same pixels in C-contiguous memory, and hands OpenCV a contiguous page."""

import numpy as np
import pytest

from paddlex.inference.pipelines.components.common import crop_image_regions as cir
from paddlex.inference.pipelines.components.common.crop_image_regions import CropByPolys


def _page_and_quads(seed=0, h=900, w=700, n=40):
    rng = np.random.default_rng(seed)
    page = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    quads = []
    for _ in range(n):
        x0, y0 = int(rng.integers(0, w - 120)), int(rng.integers(0, h - 40))
        bw, bh = int(rng.integers(40, 120)), int(rng.integers(12, 40))
        quads.append(
            np.array(
                [[x0, y0], [x0 + bw, y0], [x0 + bw, y0 + bh], [x0, y0 + bh]],
                dtype=np.float32,
            )
        )
    return page, quads


@pytest.mark.parametrize("det_box_type", ["quad", "poly"])
def test_non_contiguous_page_gives_identical_crops(det_box_type):
    page, quads = _page_and_quads()
    # same pixels as page, negative channel stride
    view = np.ascontiguousarray(page[:, :, ::-1])[:, :, ::-1]
    assert not view.flags["C_CONTIGUOUS"] and np.array_equal(view, page)
    op = CropByPolys(det_box_type=det_box_type)
    a = op(page, quads)
    b = op(view, quads)
    assert len(a) == len(b) == len(quads)
    for x, y in zip(a, b):
        assert x.dtype == y.dtype and np.array_equal(x, y)


def test_opencv_receives_a_contiguous_page(monkeypatch):
    page, quads = _page_and_quads(n=5)
    view = np.ascontiguousarray(page[:, :, ::-1])[:, :, ::-1]
    seen = []
    real = cir.cv2.warpPerspective

    def spy(src, *args, **kwargs):
        seen.append(src.flags["C_CONTIGUOUS"])
        return real(src, *args, **kwargs)

    monkeypatch.setattr(cir.cv2, "warpPerspective", spy)
    CropByPolys(det_box_type="quad")(view, quads)
    assert seen and all(seen)
