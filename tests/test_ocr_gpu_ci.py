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


import importlib.util
import subprocess
from pathlib import Path

import numpy as np
import pytest
import requests

spec = importlib.util.spec_from_file_location(
    "ocr_ci", Path(__file__).resolve().parents[1] / "tools/run_ocr_gpu_ci.py"
)
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


def test_gpu_case_inventory():
    assert ci.select_cases("verify") == [
        case for case in ci.CASES if case != "PP-StructureV3"
    ]
    assert ci.select_cases("doc_preprocessor,layout,ocr") == list(ci.CASES)
    for group in ci.GROUPS:
        cases = ci.select_cases(group)
        assert set(cases).intersection(ci.MODELS)
        assert set(cases).intersection(ci.PIPELINES)
        assert cases.count("PP-StructureV3") == 1
        assert all(ci.CASES[case][0] in ci.SAMPLES for case in cases)
    assert ci.select_cases("doc_preprocessor")[:2] == ["UVDoc", "OCR"]
    assert "doc_preprocessor" in ci.select_cases("doc_preprocessor")
    assert ci.select_cases("doc_preprocessor,ocr").count("layout_parsing") == 1


def test_layout_exercises_table_postprocessing():
    assert ci.select_cases("layout").count("table_recognition") == 1
    assert ci.select_cases("layout,ocr").count("table_recognition") == 1
    assert ci.PIPELINES["table_recognition"] == (
        "table_recognition.jpg",
        "table_res_list",
    )
    with pytest.raises(ValueError, match="empty table_res_list"):
        ci.check_result("table_recognition", {"table_res_list": []})


def test_incomplete_selection_fails(monkeypatch):
    with pytest.raises(KeyError):
        ci.select_cases("")
    with pytest.raises(KeyError):
        ci.select_cases("ocr,unknown")
    for cases in [(), ("UVDoc",), ("OCR",), ("UVDoc", "OCR", "missing")]:
        monkeypatch.setitem(ci.GROUPS, "bad", cases)
        with pytest.raises(ValueError):
            ci.select_cases("bad")


def test_doc_preprocessor_shape_and_ocr_unwarping():
    image = np.zeros((96, 128, 3), dtype=np.uint8)
    ci.check_result("UVDoc", {"input_img": image, "doctr_img": image})
    for shape in [(1, 2, 8, 8), (8, 8, 2), (128, 96, 3)]:
        with pytest.raises(ValueError, match="UVDoc"):
            ci.check_result("UVDoc", {"input_img": image, "doctr_img": np.zeros(shape)})
    with pytest.raises(ValueError, match="skipped"):
        ci.check_result(
            "OCR",
            {
                "rec_texts": ["ABC"],
                "doc_preprocessor_res": {
                    "model_settings": {"use_doc_unwarping": False}
                },
            },
        )
    with pytest.raises(RuntimeError, match="failed"):
        ci.check_result("OCR", {"error": "failed"})
    with pytest.raises(ValueError, match="empty"):
        ci.check_result("layout_parsing", {"parsing_res_list": []})


def test_download_retries_transient_failures_only(tmp_path, monkeypatch):
    name = "general_ocr_001.png"
    attempts = []

    def get(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise requests.Timeout()
        response = requests.Response()
        response.status_code = 200
        response._content = b"abc"
        return response

    monkeypatch.setattr(ci.requests, "get", get)
    monkeypatch.setattr(ci.time, "sleep", lambda _: None)
    with pytest.raises(ValueError, match="checksum"):
        ci.sample(tmp_path, name)
    assert len(attempts) == 2 and not list(tmp_path.iterdir())
    monkeypatch.setitem(ci.SAMPLES, name, ci.hashlib.sha256(b"abc").hexdigest())
    assert ci.sample(tmp_path, name).read_bytes() == b"abc"
    assert ci.sample(tmp_path, name).read_bytes() == b"abc"
    assert len(attempts) == 3


def test_model_failure_stops_before_pipelines(monkeypatch):
    calls = []

    def fail(argv, check):
        assert check
        calls.append(argv[-2])
        raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(ci, "sample", lambda root, name: root / name)
    monkeypatch.setattr(ci.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        ci.main("doc_preprocessor")
    assert calls == ["UVDoc"]


def test_structure_uses_pipeline_defaults(monkeypatch):
    import sys
    from types import SimpleNamespace

    def create_pipeline(name, *, device):
        assert name == "PP-StructureV3" and device == "gpu:0"
        return SimpleNamespace(
            predict=lambda path: iter([{"parsing_res_list": ["text"]}])
        )

    monkeypatch.setitem(
        sys.modules, "paddle", SimpleNamespace(set_device=lambda device: None)
    )
    monkeypatch.setitem(
        sys.modules,
        "paddlex",
        SimpleNamespace(create_model=None, create_pipeline=create_pipeline),
    )
    ci.run_case("PP-StructureV3", "demo_paper.png")
