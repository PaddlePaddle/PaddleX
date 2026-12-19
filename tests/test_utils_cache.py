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
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]


def load_cache_module(tmp_path, monkeypatch):
    monkeypatch.setenv("PADDLE_PDX_CACHE_HOME", str(tmp_path))
    filelock_module = ModuleType("filelock")

    class FakeFileLock:
        def __init__(self, path):
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    filelock_module.FileLock = FakeFileLock
    monkeypatch.setitem(sys.modules, "filelock", filelock_module)
    spec = importlib.util.spec_from_file_location(
        "paddlex_cache_under_test", ROOT / "paddlex" / "utils" / "cache.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_persist_distinguishes_int_and_str_arguments(tmp_path, monkeypatch):
    cache = load_cache_module(tmp_path, monkeypatch)
    calls = []

    @cache.persist()
    def describe(value):
        calls.append(value)
        return type(value).__name__

    assert describe(1) == "int"
    assert describe("1") == "str"
    assert describe(1) == "int"
    assert calls == [1, "1"]
