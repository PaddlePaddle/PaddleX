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
import os
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
path = REPO_ROOT / "paddlex" / "utils" / "flags.py"
spec = importlib.util.spec_from_file_location("paddlex_flags", path)
flags = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flags)


class TestGetFlagFromEnvVar(unittest.TestCase):
    def test_int_flag_keeps_int_type(self):
        with mock.patch.dict(os.environ, {"X_ITERS": "1"}):
            value = flags.get_flag_from_env_var("X_ITERS", 0, int)
        self.assertEqual(value, 1)
        self.assertIsInstance(value, int)
        self.assertNotIsInstance(value, bool)

    def test_int_default_zero_stays_zero(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            value = flags.get_flag_from_env_var("X_ITERS", 0, int)
        self.assertEqual(value, 0)
        self.assertNotIsInstance(value, bool)

    def test_bool_flag_false_string(self):
        with mock.patch.dict(os.environ, {"X_FLAG": "false"}):
            self.assertFalse(flags.get_flag_from_env_var("X_FLAG", False))


if __name__ == "__main__":
    unittest.main()
