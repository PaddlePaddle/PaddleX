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

REPO_ROOT = Path(__file__).resolve().parents[1]
for name in ["chardet", "ruamel", "ruamel.yaml", "yaml", "filelock"]:
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["filelock"].FileLock = object
path = REPO_ROOT / "paddlex" / "utils" / "file_interface.py"
spec = importlib.util.spec_from_file_location("paddlex_file_interface", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TestCheckDictKeys(unittest.TestCase):
    def test_keys_after_nested_dict_are_checked(self):
        standard = {"nested": {"a": 1}, "name": "x"}
        self.assertTrue(module.check_dict_keys({"nested": {"a": 2}, "name": "y"}, standard))
        self.assertFalse(module.check_dict_keys({"nested": {"a": 2}}, standard))
        self.assertFalse(
            module.check_dict_keys({"nested": {"a": 2}, "name": "y", "extra": 1}, standard)
        )


if __name__ == "__main__":
    unittest.main()
