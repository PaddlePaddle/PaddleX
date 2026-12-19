# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_misc():
    device = types.ModuleType("paddlex.utils.device")
    device.get_default_device = lambda: "cpu"
    device.parse_device = lambda d: (d.split(":")[0], None)
    env = types.ModuleType("paddlex.utils.env")
    env.get_device_type = lambda: "cpu"
    guard = types.ModuleType("paddlex.utils.import_guard")
    amp = types.SimpleNamespace(is_float16_supported=lambda: True)
    guard.import_paddle_module = lambda name: amp
    for name in ["paddlex", "paddlex.utils", "paddlex.inference", "paddlex.inference.utils"]:
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["paddlex.utils.device"] = device
    sys.modules["paddlex.utils.env"] = env
    sys.modules["paddlex.utils.import_guard"] = guard
    path = REPO_ROOT / "paddlex" / "inference" / "utils" / "misc.py"
    spec = importlib.util.spec_from_file_location("paddlex.inference.utils.misc", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestIsFloat16Available(unittest.TestCase):
    def test_cpu_is_not_float16_available(self):
        misc = load_misc()
        self.assertFalse(misc.is_float16_available("cpu"))
        self.assertTrue(misc.is_float16_available("gpu:0"))


if __name__ == "__main__":
    unittest.main()
