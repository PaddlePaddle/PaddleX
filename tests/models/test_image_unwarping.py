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

import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from paddlex.inference.models.engines.paddle import _inject_trt_info
from paddlex.inference.models.hpi.hpi_info import get_hpi_info
from paddlex.inference.models.image_unwarping import _build_grid_runner
from paddlex.inference.models.image_unwarping.predictor import WarpRunnerPredictor
from paddlex.inference.models.image_unwarping.processors import (
    GridPostProcess,
    GridPreprocess,
)


def test_preprocess_align_corners():
    # Bilinear interpolation of these corners yields x, y and x*y.
    image = np.array(
        [[[0, 0, 0], [255, 0, 0]], [[0, 255, 0], [255, 255, 255]]], dtype=np.uint8
    )
    result = GridPreprocess()([image])
    assert result.shape == (1, 3, 712, 488)
    assert result.dtype == np.float32
    x, y = np.meshgrid(np.linspace(0, 1, 488), np.linspace(0, 1, 712))
    np.testing.assert_allclose(result[0], np.stack([x, y, x * y]), atol=2e-7)


def test_preprocess_sliced_image(monkeypatch):
    image = np.arange(17 * 29 * 3, dtype=np.uint8).reshape(17, 29, 3)
    view = image[::-1, ::2]
    preprocess = GridPreprocess()
    expected = preprocess([view.copy()])
    contiguous = np.ascontiguousarray

    def check_copy(array, *args, **kwargs):
        assert array is not view
        return contiguous(array, *args, **kwargs)

    monkeypatch.setattr(np, "ascontiguousarray", check_copy)
    np.testing.assert_array_equal(preprocess([view]), expected)


def test_postprocess_sliced_image():
    rng = np.random.default_rng(42)
    view = rng.integers(256, size=(79, 43, 3), dtype=np.uint8)[::-1, ::2, ::-1]
    grid = rng.uniform(-1, 1, (1, 2, 45, 31)).astype(np.float32)
    remap = GridPostProcess()
    np.testing.assert_array_equal(
        remap([view], [grid])[0], remap([view.copy()], [grid])[0]
    )


@pytest.mark.parametrize("shape", [(0, 7, 3), (3, 0, 3), (2, 3), (2, 3, 1), (2, 3, 4)])
def test_invalid_image_shape(shape):
    with pytest.raises(ValueError, match="non-empty HWC"):
        GridPreprocess()([np.empty(shape, dtype=np.uint8)])


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_invalid_image_dtype(dtype):
    image = np.zeros((7, 9, 3), dtype=dtype)
    with pytest.raises(TypeError, match="uint8"):
        GridPreprocess()([image])
    with pytest.raises(TypeError, match="uint8"):
        GridPostProcess()([image], [np.zeros((1, 2, 45, 31), np.float32)])


def test_grid_trt_profiles():
    def builder(*, model_config, **kwargs):
        return model_config

    config = {"Global": {"model_name": "UVDoc"}}
    result = _build_grid_runner(
        model_name="UVDoc", model_config=config, default_builder=builder
    )
    assert "Hpi" not in config
    expected = {"image": [[1, 3, 712, 488], [1, 3, 712, 488], [8, 3, 712, 488]]}
    assert _inject_trt_info(result, {})["trt_dynamic_shapes"] == expected
    assert get_hpi_info(result).backend_configs.tensorrt.dynamic_shapes == expected
    custom = {"Hpi": {"backend_configs": {}}}
    assert (
        _build_grid_runner(
            model_name="UVDoc", model_config=custom, default_builder=builder
        )
        == custom
    )


@pytest.mark.parametrize("config", [None, {}, {"Global": {"model_name": "OtherModel"}}])
def test_grid_runner_preserves_other_model_config(config):
    result = _build_grid_runner(
        model_name="OtherModel", model_config=config, default_builder=dict
    )
    assert result["model_name"] == "OtherModel"
    assert result["model_config"] is config


def test_single_pixel():
    image = np.array([[[0, 127, 255]]], dtype=np.uint8)
    expected = np.broadcast_to(image[0, 0] / 255, (712, 488, 3))
    np.testing.assert_allclose(
        GridPreprocess()([image])[0].transpose(1, 2, 0), expected, atol=2e-7
    )
    grid = np.zeros((1, 2, 45, 31), dtype=np.float32)
    np.testing.assert_array_equal(
        GridPostProcess()([image], [grid])[0], image[..., ::-1]
    )


@pytest.mark.parametrize("stripe_height", [1, 64, 200])
def test_stripes_match_full_remap(stripe_height):
    # Quarter steps are exactly representable by OpenCV's interpolation table.
    h, w = 177, 121
    rng = np.random.default_rng(42)
    image = rng.integers(256, size=(h, w, 3), dtype=np.uint8)
    grid = rng.integers(-40, 41, size=(45, 31, 2)).astype(np.float32) / 32
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    full_grid = cv2.remap(grid, x / 4, y / 4, cv2.INTER_LINEAR)
    coords = (full_grid + 1) * np.array([w - 1, h - 1], dtype=np.float32) / 2
    expected = cv2.remap(image, coords, None, cv2.INTER_LINEAR)
    result = GridPostProcess(stripe_height)([image], [grid.transpose(2, 0, 1)[None]])[0]
    np.testing.assert_array_equal(result, expected[..., ::-1])


def test_zero_padding_and_rgb():
    image = np.full((45, 31, 3), [7, 39, 95], dtype=np.uint8)
    grid = np.zeros((1, 2, 45, 31), dtype=np.float32)
    grid[:, 0, :, 0] = -2
    result = GridPostProcess()([image], [grid])[0]
    np.testing.assert_array_equal(result[:, 0], 0)
    np.testing.assert_array_equal(result[:, 1:], image[:, 1:, ::-1])


@pytest.mark.parametrize("shape", [(32767, 1, 3), (1, 32768, 3)])
def test_remap_size_limit(shape):
    image = np.empty(shape, dtype=np.uint8)
    grid = np.zeros((1, 2, 45, 31), dtype=np.float32)
    with pytest.raises(ValueError, match="32767"):
        GridPreprocess()([image])
    with pytest.raises(ValueError, match="32767"):
        GridPostProcess()([image], [grid])


@pytest.mark.parametrize("height", [0, 32767, 1.5, True])
def test_invalid_stripe_height(height):
    with pytest.raises(ValueError, match="stripe_height"):
        GridPostProcess(height)


@pytest.mark.parametrize(
    "shape", [(1, 3, 712, 488), (1, 45, 31, 2), (2, 45, 31), (2, 2, 45, 31)]
)
def test_invalid_output_shape(shape):
    image = np.zeros((8, 9, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="update the UVDoc model weights") as exc:
        GridPostProcess()([image], [np.empty(shape, dtype=np.float32)])
    assert str(shape) in str(exc.value)
    assert "(1, 2, 45, 31)" in str(exc.value)


def test_predictor_batches_mixed_sizes():
    inputs = []

    def runner(*, x):
        (batch,) = x
        inputs.append(batch)
        return [np.full((len(batch), 2, 45, 31), -1, dtype=np.float32)]

    predictor = WarpRunnerPredictor(model_name="UVDoc", runner=runner, stripe_height=3)
    images = [
        np.full((h, w, 3), [h, 10, w], dtype=np.uint8)
        for h, w in [(11, 6), (2, 10), (5, 8)]
    ]
    results = list(predictor(images, batch_size=2))
    assert [x.shape for x in inputs] == [(2, 3, 712, 488), (1, 3, 712, 488)]
    assert all(x.dtype == np.float32 and x.flags.c_contiguous for x in inputs)
    assert len(results) == len(images)
    pixels = np.concatenate([batch[:, :, 0, 0] for batch in inputs])
    for result, image, pixel in zip(results, images, pixels):
        np.testing.assert_allclose(pixel, image[0, 0] / 255)
        np.testing.assert_array_equal(result["input_img"], image)
        np.testing.assert_array_equal(result["doctr_img"], image[..., ::-1])


@pytest.mark.parametrize("batch_size", [1, 2])
def test_dynamic_grid(batch_size):
    paddle = pytest.importorskip("paddle")
    from paddlex.inference.models.image_unwarping.modeling import UVDocNet
    from paddlex.inference.models.image_unwarping.modeling._config import UVDocConfig
    from paddlex.inference.models.runners import PaddleDynamicRunner

    model = UVDocNet(UVDocConfig())
    model.eval()
    runner = PaddleDynamicRunner(model)

    def predict(*, x):
        assert x[0].shape == (batch_size, 3, 712, 488)
        (grid,) = runner(x=x)
        assert grid.shape == (batch_size, 2, 45, 31)
        return [grid]

    predictor = WarpRunnerPredictor(model_name="UVDoc", runner=predict)
    images = [np.zeros((h, w, 3), np.uint8) for h, w in [(45, 31), (73, 54)]]
    with paddle.no_grad():
        results = list(predictor(images[:batch_size], batch_size=batch_size))
    assert len(results) == batch_size
    for result, image in zip(results, images):
        assert result["doctr_img"].shape == image.shape
        assert result["doctr_img"].dtype == np.uint8


def test_grid_benchmark():
    # Benchmark decorators read the flags at import time.
    code = """
import numpy as np
from paddlex.inference.models.image_unwarping.predictor import WarpRunnerPredictor
from paddlex.inference.models.runners import InferenceRunner
from paddlex.inference.utils.benchmark import benchmark

class GridRunner(InferenceRunner):
    def __call__(self, x):
        return [np.zeros((len(x[0]), 2, 45, 31), np.float32)]

    def close(self):
        pass

predictor = WarpRunnerPredictor(model_name="UVDoc", runner=GridRunner())
for size in (1, 2):
    list(predictor(np.zeros((70, 50, 3), np.uint8), batch_size=size))
    details, _, _ = benchmark.gather(size)
    times = {row[3]: row[4] for row in details}
    assert all(times[name] >= 0 for name in ("GridPreprocess", "RunnerInfer", "GridPostProcess"))
"""
    subprocess.run(
        [sys.executable, "-c", code],
        env=dict(
            os.environ,
            PADDLE_PDX_INFER_BENCHMARK="True",
            PADDLE_PDX_INFER_BENCHMARK_ITERS="2",
        ),
        check=True,
    )
