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

import pytest

from paddlex.inference.models import create_predictor
from paddlex.inference.models.engines.hpi import HPIEngine, HPIRunner
from paddlex.inference.utils import official_models
from paddlex.modules.base.weight_converter import WeightConverter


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
        (model_dir / "inference.json").touch()
        (model_dir / "inference.pdiparams").touch()
        config = SimpleNamespace(
            Global=SimpleNamespace(model=model),
            Pdparams2safetensors={
                "input_path": tmp_path / "model.pdparams",
                "output_dir": model_dir,
            },
        )
        WeightConverter(config)._save_inference_yml()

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
