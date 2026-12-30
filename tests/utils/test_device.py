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
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from paddlex.modules.base.evaluator import BaseEvaluator
from paddlex.modules.base.exportor import BaseExportor
from paddlex.modules.base.trainer import BaseTrainer
from paddlex.utils import deps, device


@pytest.fixture
def paddle_import(monkeypatch):
    # Exercise the dependency guard even in the CPU suite without Paddle.
    monkeypatch.setattr(deps, "is_dep_available", lambda dep: dep == "paddlepaddle")
    load = Mock()
    monkeypatch.setattr(device, "import_paddle", load)
    return load


@pytest.mark.parametrize("stage", [BaseTrainer, BaseEvaluator, BaseExportor])
def test_gpu_launcher_does_not_import_paddle(stage, paddle_import):
    config = SimpleNamespace(device="gpu:0,1", model="PP-LiteSeg-T")
    launcher = SimpleNamespace(global_config=config)
    assert stage.get_device(launcher) == "gpu:0,1"
    assert stage.get_device(launcher, using_device_number=1) == "gpu:0"
    paddle_import.assert_not_called()


@pytest.mark.parametrize("rocm", [False, True])
def test_dcu_checks_rocm_before_setting_workspace(paddle_import, rocm):
    paddle_import.return_value.is_compiled_with_rocm.return_value = rocm
    with patch.dict(os.environ, clear=True):
        device.set_env_for_device("dcu:0")
        assert os.getenv("FLAGS_conv_workspace_size_limit") == (
            "2000" if rocm else None
        )
    paddle_import.assert_called_once_with()


@pytest.mark.parametrize(
    "target, flag",
    [("npu:0", "FLAGS_npu_jit_compile"), ("xpu:0", "FLAGS_use_stride_kernel")],
)
def test_custom_device_flags_without_paddle_import(paddle_import, target, flag):
    with patch.dict(os.environ, clear=True):
        device.set_env_for_device(target)
        assert os.environ[flag] == "0"
    paddle_import.assert_not_called()
