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
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]


def load_config_module():
    for name in ("paddlex", "paddlex.utils"):
        package = ModuleType(name)
        package.__path__ = []
        sys.modules.setdefault(name, package)
    logging_module = ModuleType("paddlex.utils.logging")
    logging_module.warning = Mock()
    logging_module.info = Mock()
    logging_module.advertise = Mock()
    sys.modules["paddlex.utils.logging"] = logging_module
    file_interface = ModuleType("paddlex.utils.file_interface")
    file_interface.custom_open = open
    sys.modules["paddlex.utils.file_interface"] = file_interface
    spec = importlib.util.spec_from_file_location(
        "paddlex.utils.config", ROOT / "paddlex" / "utils" / "config.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


config_module = load_config_module()


def test_override_config_list_index_from_docstring_example():
    config = {"VALID": {"transforms": [{"ResizeImage": {"resize_short": 256}}]}}
    config_module.override_config(
        config, ["VALID.transforms.0.ResizeImage.resize_short=300"]
    )
    assert config["VALID"]["transforms"][0]["ResizeImage"]["resize_short"] == 300


def test_override_config_value_may_contain_equals_sign():
    config = {"path": "old"}
    config_module.override_config(config, ["path=a=b"])
    assert config["path"] == "a=b"


def test_override_config_string_value_is_not_turned_into_none():
    config = {"name": "old", "empty": "old"}
    config_module.override_config(config, ["name=one", "empty="])
    assert config["name"] == "one"
    assert config["empty"] == ""


def test_override_config_bool_and_none_values():
    config = {"flag": False, "value": 1}
    config_module.override_config(config, ["flag=True", "value=None"])
    assert config["flag"] is True
    assert config["value"] is None
