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

from types import SimpleNamespace

import numpy as np
import pytest

from paddlex.inference.models import create_predictor
from paddlex.inference.models.engines.hpi import HPIEngine, HPIRunner
from paddlex.inference.models.engines.paddle import (
    PaddleStaticEngine,
    PaddleStaticRunner,
)
from paddlex.inference.models.layout_analysis.predictor import (
    LayoutAnalysisRunnerPredictor,
)
from paddlex.inference.utils import official_models
from paddlex.modules.base.weight_converter import WeightConverter


def _write_paddle_model(model, model_dir):
    (model_dir / "inference.json").touch()
    (model_dir / "inference.pdiparams").touch()
    config = SimpleNamespace(
        Global=SimpleNamespace(model=model),
        Pdparams2safetensors={
            "input_path": model_dir / "model.pdparams",
            "output_dir": model_dir,
        },
    )
    WeightConverter(config)._save_inference_yml()


@pytest.mark.parametrize("model", ["PP-OCRv5_mobile_det", "UVDoc", "PP-DocLayoutV3"])
def test_official_model_hpi_metadata(monkeypatch, tmp_path, model):
    """Resolve an official model and read the converter's inference.yml offline."""
    host = official_models._BosModelHoster(tmp_path)
    manager = official_models.official_models
    monkeypatch.setattr(official_models, "FILE_LOCK_DIR", tmp_path)
    monkeypatch.setattr(manager, "_save_dir", tmp_path)
    monkeypatch.setattr(manager, "_hosters", [host])

    def stage_model(package, model_dir):
        # Auto-configured HPI prefers the Paddle package, including versioned ones.
        assert package.startswith(model)
        assert not package.endswith(("_onnx", "_safetensors"))
        model_dir.mkdir()
        _write_paddle_model(model, model_dir)

    def capture_config(self, *, model_dir, model_file_prefix, config):
        # Stop at the native runtime boundary, after HPIConfig validation.
        self._model_dir = model_dir
        self._model_file_prefix = model_file_prefix
        self._config = config

    monkeypatch.setattr(host, "_download", stage_model)
    monkeypatch.setattr(HPIEngine, "ensure_environment", lambda self: None)
    monkeypatch.setattr(HPIRunner, "__init__", capture_config)
    runner = create_predictor(model, device="cpu", engine="hpi").runner

    assert runner.model_dir == manager.get_model_path(model, model_formats=("paddle",))
    assert runner.config.pdx_model_name == model
    backends = runner.config.hpi_info.backend_configs
    shapes = backends.paddle_infer.trt_dynamic_shapes
    assert shapes and shapes == backends.tensorrt.dynamic_shapes
    assert any(len(opt) == 4 for _, opt, _ in shapes.values())
    for low, opt, high in shapes.values():
        assert len(low) == len(opt) == len(high) > 0
        assert all(0 < a <= b <= c for a, b, c in zip(low, opt, high))


@pytest.mark.parametrize(
    "config, error",
    [
        ({"hpi": {}, "cpu_threads": 2}, "cannot mix"),
        (
            {"paddle_static": {"cpu_threads": "bad"}},
            "Invalid paddle_static engine_config",
        ),
    ],
)
def test_invalid_engine_config_rejected_before_runtime(tmp_path, config, error):
    _write_paddle_model("PP-DocLayoutV3", tmp_path)
    with pytest.raises(ValueError, match=error):
        create_predictor(
            "PP-DocLayoutV3", model_dir=tmp_path, device="cpu", engine_config=config
        )


def test_layout_predictor_with_bucketed_engine_config(monkeypatch, tmp_path):
    """Resolve paddle to paddle_static and exercise layout preprocessing and reading order."""
    _write_paddle_model("PP-DocLayoutV3", tmp_path)
    page = np.zeros((40, 80, 3), dtype=np.uint8)

    def capture_config(self, *, config, **kwargs):
        assert config["cpu_threads"] == 2
        assert config["device_type"] == "cpu"
        assert config.get("device_id") is None
        self._config = config

    def infer(self, inputs):
        size, image, scale = inputs
        assert image.shape == tuple(self._config["trt_dynamic_shapes"]["image"][1])
        np.testing.assert_array_equal(size, [image.shape[-2:]])
        np.testing.assert_allclose(scale, size / page.shape[:2])
        # The last column encodes reading order, opposite to detection order.
        boxes = np.array(
            [[0, 0.9, 2, 3, 16, 17, 1], [1, 0.8, 31, 4, 51, 20, 0]], dtype=np.float32
        )
        return [boxes, np.array([2], dtype=np.int32)]

    monkeypatch.setattr(PaddleStaticEngine, "ensure_environment", lambda self: None)
    monkeypatch.setattr(PaddleStaticRunner, "__init__", capture_config)
    monkeypatch.setattr(PaddleStaticRunner, "__call__", infer)
    predictor = create_predictor(
        "PP-DocLayoutV3",
        model_dir=tmp_path,
        device="cpu",
        engine="paddle",
        engine_config={
            "hpi": {"backend": "paddle"},
            "paddle_static": {"cpu_threads": "2", "device_type": "gpu", "device_id": 4},
        },
    )
    assert isinstance(predictor, LayoutAnalysisRunnerPredictor)
    boxes = next(predictor(page))["boxes"]
    assert [box["cls_id"] for box in boxes] == [1, 0]
    assert [box["order"] for box in boxes] == [1, 2]
