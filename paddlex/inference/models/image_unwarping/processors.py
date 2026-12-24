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

from typing import List, Tuple, Union

import numpy as np

from ....utils.deps import is_dep_available
from ...utils.benchmark import benchmark

if is_dep_available("opencv-contrib-python"):
    import cv2


@benchmark.timeit
class DocTrPostProcess:
    """
    Post-processing class for cropping regions from images (though currently only performs scaling and color channel adjustments).

    Attributes:
        scale (np.float32): A scaling factor to be applied to the image pixel values.
            Defaults to 255.0 if not provided.

    Methods:
        __call__(imgs: List[Union[np.ndarray, Tuple[np.ndarray, ...]]]) -> List[np.ndarray]:
            Call method to process a list of images.
        doctr(pred: Union[np.ndarray, Tuple[np.ndarray, ...]]) -> np.ndarray:
            Method to process a single image or a tuple/list containing an image.
    """

    def __init__(self, scale: Union[str, float, None] = None):
        """
        Initializes the DocTrPostProcess class with a scaling factor.

        Args:
            scale (Union[str, float, None]): A scaling factor for the image pixel values.
                If a string is provided, it will be converted to a float. Defaults to 255.0.
        """
        super().__init__()
        self.scale = (
            np.float32(scale) if isinstance(scale, (str, float)) else np.float32(255.0)
        )

    def __call__(
        self, imgs: List[Union[np.ndarray, Tuple[np.ndarray, ...]]]
    ) -> List[np.ndarray]:
        """
        Processes a list of images using the `doctr` method.

        Args:
            imgs (List[Union[np.ndarray, Tuple[np.ndarray, ...]]]): A list of images to process.
                Each image can be a numpy array or a tuple containing a numpy array.

        Returns:
            List[np.ndarray]: A list of processed images.
        """
        return [self.doctr(img) for img in imgs]

    def doctr(self, pred: Union[np.ndarray, Tuple[np.ndarray, ...]]) -> np.ndarray:
        """
        Processes a single image.

        Args:
            pred (Union[np.ndarray, Tuple[np.ndarray, ...]]): The image to process, which can be
                a numpy array or a tuple containing a numpy array. Only the first element is used if it's a tuple.

        Returns:
            np.ndarray: The processed image.

        Raises:
            AssertionError: If the input is not a numpy array.
        """
        if isinstance(pred, tuple):
            im = pred[0]
        else:
            im = pred
        assert isinstance(
            im, np.ndarray
        ), "Invalid input 'im' in DocTrPostProcess. Expected a numpy array."
        im = im.squeeze(0)
        im = im.transpose(1, 2, 0)
        im *= self.scale
        im = im[:, :, ::-1]
        im = im.astype("uint8", copy=False)
        return im


@benchmark.timeit
class CzurDocDewarpPreProcess:
    """Prepare RGB input for CZUR Doc. The model applies ImageNet normalization."""

    def __call__(self, imgs: List[np.ndarray]) -> np.ndarray:
        batch = np.empty((len(imgs), 3, 512, 512), dtype=np.float32)
        for i, img in enumerate(imgs):
            if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
                raise ValueError("CzurDoc-Dewarp expects uint8 HWC BGR images")
            small = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
            batch[i] = small[:, :, ::-1].transpose(2, 0, 1)
        batch /= 255.0
        return batch


@benchmark.timeit
class CzurDocDewarpPostProcess:
    """Expand CZUR Doc inverse displacements and sample each full-resolution page."""

    def __call__(self, imgs: List[np.ndarray], uv: np.ndarray) -> List[np.ndarray]:
        expected = (len(imgs), 128, 128, 2)
        if uv.shape != expected or not np.isfinite(uv).all():
            raise ValueError(f"Expected finite CZUR UV predictions of shape {expected}")
        return [self._dewarp(img, grid) for img, grid in zip(imgs, uv)]

    @staticmethod
    def _centers(size):
        # Pixel centers in normalized coordinates with align_corners=False.
        return (np.arange(size, dtype=np.float32) + 0.5) * 2 / size - 1

    def _dewarp(self, bgr, uv):
        h, w = bgr.shape[:2]
        # Smooth and expand the displacement only. Interpolating absolute UV
        # would collapse the outer half cells even for an identity transform.
        delta = uv.astype(np.float32)
        delta[..., 0] -= self._centers(uv.shape[1])
        delta[..., 1] -= self._centers(uv.shape[0])[:, None]
        delta = cv2.GaussianBlur(delta, (3, 3), 0, borderType=cv2.BORDER_REPLICATE)
        xy = cv2.resize(delta, (w, h), interpolation=cv2.INTER_LINEAR)
        xy[..., 0] += self._centers(w)
        xy[..., 1] += self._centers(h)[:, None]
        for axis, size in enumerate((w, h)):
            xy[..., axis] = (xy[..., axis].astype(np.float64) + 1) * (size / 2) - 0.5

        # Test visibility before remap rounds the coordinates to 1/32 pixels.
        tolerance = max(h, w) * 2e-7
        x, y = xy[..., 0], xy[..., 1]
        outside = (
            (x < -tolerance)
            | (x > w - 1 + tolerance)
            | (y < -tolerance)
            | (y > h - 1 + tolerance)
        )
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb /= 255.0
        if max(h, w) < 32767:
            result = cv2.remap(rgb, xy, None, cv2.INTER_LINEAR)
        else:
            result = self._remap_large(rgb, xy)
        result[outside] = 1.0
        result *= 255.0
        return np.rint(result, out=result).astype(np.uint8)

    @staticmethod
    def _remap_large(rgb, xy):
        """Use bounded chunks for pages exceeding OpenCV remap's int16 limit."""
        h, w = rgb.shape[:2]
        result = np.empty_like(rgb)
        coords = xy.reshape(-1, 2)
        pixels = result.reshape(-1, 3)
        chunk = 128 * 2048
        for start in range(0, len(coords), chunk):
            part = slice(start, start + chunk)
            # Match OpenCV's quantized bilinear weights. Outside pixels are
            # overwritten with white by the caller after sampling.
            fixed = np.rint(coords[part] * 32).astype(np.int64)
            x, y = (fixed // 32).T
            fx, fy = ((fixed % 32).astype(np.float32) / 32).T[..., None]
            x0, x1 = x.clip(0, w - 1), (x + 1).clip(0, w - 1)
            y0, y1 = y.clip(0, h - 1), (y + 1).clip(0, h - 1)
            pixels[part] = (
                rgb[y0, x0] * ((1 - fx) * (1 - fy))
                + rgb[y0, x1] * (fx * (1 - fy))
                + rgb[y1, x0] * ((1 - fx) * fy)
                + rgb[y1, x1] * (fx * fy)
            )
        return result
