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

from typing import List

import numpy as np

from ....utils.deps import class_requires_deps, is_dep_available
from ...utils.benchmark import benchmark

if is_dep_available("opencv-contrib-python"):
    import cv2

_REMAP_LIMIT = 32767


def _validate_image(image):
    """Validate the BGR input without copying strided image views."""
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("UVDoc expects a non-empty HWC image with 3 channels")
    if image.dtype != np.uint8:
        raise TypeError(f"UVDoc expects a uint8 BGR image, got {image.dtype}")
    if max(image.shape[:2]) >= _REMAP_LIMIT:
        raise ValueError("cv2.remap requires image height and width below 32767")


def _axis(source, target):
    """Compute align_corners indices and weights, including singleton axes."""
    ratio = np.float32((source - 1) / max(target - 1, 1))
    position = np.arange(target, dtype=np.float32) * ratio
    lo = position.astype(np.int32)
    return lo, np.minimum(lo + 1, source - 1), position - lo.astype(np.float32)


@benchmark.timeit
class GridPreprocess:
    """Gather only the four neighbors of each fixed-size UVDoc input pixel."""

    def __call__(self, imgs: List[np.ndarray]) -> np.ndarray:
        batch = np.empty((len(imgs), 3, 712, 488), dtype=np.float32)
        for i, image in enumerate(imgs):
            self._resize(image, batch[i])
        return batch

    def _resize(self, image, result):
        _validate_image(image)
        left, right, x = _axis(image.shape[1], 488)
        top, bottom, y = _axis(image.shape[0], 712)
        y = y[:, None]

        def pixels(rows, cols):
            chw = image[rows[:, None], cols].transpose(2, 0, 1)
            return np.multiply(chw, np.float32(1.0 / 255), order="C")

        # Match Paddle's vertical weighting and accumulation order.
        np.multiply(pixels(bottom, left) * y, 1 - x, out=result)
        result += pixels(top, left) * (1 - y) * (1 - x)
        result += pixels(top, right) * (1 - y) * x
        result += pixels(bottom, right) * y * x


@benchmark.timeit
@class_requires_deps("opencv-contrib-python")
class GridPostProcess:
    """Expand the grid horizontally once and remap bounded strips into RGB."""

    def __init__(self, stripe_height=64):
        if type(stripe_height) is not int or not 1 <= stripe_height < _REMAP_LIMIT:
            raise ValueError("stripe_height must be an integer in [1, 32767)")
        self.stripe_height = stripe_height

    def __call__(self, imgs: List[np.ndarray], predictions) -> List[np.ndarray]:
        grids = predictions[0]
        expected = (len(imgs), 2, 45, 31)
        if grids.shape != expected:
            raise ValueError(
                f"Received UVDoc output shape {grids.shape}, expected {expected}. "
                "Please update the UVDoc model weights."
            )
        return [self._remap(image, grid) for image, grid in zip(imgs, grids)]

    def _remap(self, image, grid):
        _validate_image(image)
        image = np.ascontiguousarray(image)
        h, w = image.shape[:2]
        left, right, x = _axis(31, w)
        top, bottom, y = _axis(45, h)
        grid = np.asarray(grid, dtype=np.float32)
        horizontal = grid[:, :, left] * (1 - x) + grid[:, :, right] * x
        horizontal = np.ascontiguousarray(horizontal)
        horizontal[0] = (horizontal[0] + 1) * np.float32((w - 1) / 2)
        horizontal[1] = (horizontal[1] + 1) * np.float32((h - 1) / 2)

        result = np.empty_like(image)
        bgr = np.empty((min(h, self.stripe_height), w, 3), dtype=np.uint8)
        for start in range(0, h, self.stripe_height):
            stop = min(start + self.stripe_height, h)
            rows = slice(start, stop)
            weight = y[None, rows, None]
            map_x, map_y = np.ascontiguousarray(
                horizontal[:, top[rows], :] * (1 - weight)
                + horizontal[:, bottom[rows], :] * weight
            )
            stripe = bgr[: stop - start]
            cv2.remap(
                image,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                dst=stripe,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            cv2.cvtColor(stripe, cv2.COLOR_BGR2RGB, dst=result[rows])
        return result
