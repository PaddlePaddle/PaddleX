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


import asyncio
import importlib.util
import itertools
import json
import os
import signal
import subprocess
from contextlib import suppress
from pathlib import Path

import numpy as np
import pytest
import requests

spec = importlib.util.spec_from_file_location(
    "ocr_ci", Path(__file__).resolve().parents[1] / "tools/run_ocr_gpu_ci.py"
)
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


@pytest.fixture(autouse=True)
def snapshot(tmp_path, monkeypatch):
    # Never read a real worker's mounted snapshot, even when running in CI.
    root = tmp_path / "snapshot"
    monkeypatch.setattr(ci, "_CACHE_MANIFEST", root / "manifest.json")
    monkeypatch.setattr(ci.gpu_ci_cache, "_CACHE", root)
    return root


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


def test_snapshot_sample_and_both_worker_caches(snapshot, tmp_path, monkeypatch):
    name = "demo_paper.png"
    sample = snapshot / "samples" / name
    sample.parent.mkdir(parents=True)
    sample.write_bytes(b"example")
    monkeypatch.setitem(ci.SAMPLES, name, ci.hashlib.sha256(b"example").hexdigest())
    monkeypatch.delattr(ci.requests, "get")
    font = snapshot / "fonts/demo.ttf"
    font.parent.mkdir()
    font.write_bytes(b"abc")
    assets = {"fonts/demo.ttf": {"bytes": 3}}
    (snapshot / "manifest.json").write_text(json.dumps({"format": 1, "assets": assets}))
    seen = set()

    async def run_cases(card, cases, samples, env):
        assert samples == {name: sample}
        cache = Path(env["PADDLE_PDX_CACHE_HOME"])
        assert cache == tmp_path / f"gpu{card}" / ".paddlex"
        assert (cache / "fonts/demo.ttf").samefile(font)
        seen.add(card)

    monkeypatch.setattr(ci, "run_cases", run_cases)
    asyncio.run(ci.run_parallel(tmp_path, ["PP-StructureV3", "layout_parsing"]))
    assert seen == {0, 1}


def test_model_failure_stops_before_pipelines(monkeypatch):
    monkeypatch.delenv("DEVICE_ID", raising=False)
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


def test_pipeline_split_preserves_every_selection():
    groups = list(ci.GROUPS)
    for size in range(1, len(groups) + 1):
        for names in itertools.combinations(groups, size):
            cases = ci.select_cases(",".join(names))
            first, second = ci.split_pipelines(cases)
            assert "PP-StructureV3" in first and "layout_parsing" in second
            assert sorted(first + second) == sorted(set(cases) & ci.PIPELINES.keys())
    first, second = ci.split_pipelines(ci.select_cases("verify"))
    assert second == ["layout_parsing", "table_recognition"]
    assert sorted(first + second) == sorted(ci.PIPELINES.keys() - {"PP-StructureV3"})


@pytest.mark.parametrize("failure", ["", "PP-DocLayoutV3", "layout_parsing"])
def test_two_gpu_execution(tmp_path, monkeypatch, capsys, failure):
    # Use real subprocesses and a rendezvous to prove that the two pipelines
    # overlap and that a failed worker stops its peer before the next case.
    script = tmp_path / "worker.py"
    script.write_text(
        """
import os
import sys
import time
from pathlib import Path

_, flag, case, path = sys.argv
root = Path(__file__).parent
card = os.environ["CUDA_VISIBLE_DEVICES"]
assert flag == "--case" and card == os.environ["DEVICE_ID"]
assert Path(path).is_file()
home = Path.home()
assert home.name == "gpu" + card
for var in ("TMPDIR", "XDG_CACHE_HOME", "PADDLE_HOME", "PADDLE_PDX_CACHE_HOME"):
    assert home in Path(os.environ[var]).parents
(root / case).write_text(card)
if case in ("PP-StructureV3", "layout_parsing"):
    assert (root / "PP-DocLayoutV4.done").exists()
    peer = "layout_parsing" if card == "0" else "PP-StructureV3"
    deadline = time.monotonic() + 10
    while not (root / peer).exists():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    if case == "PP-StructureV3" and os.environ["FAIL_CASE"]:
        time.sleep(10)
if case == os.environ["FAIL_CASE"]:
    sys.exit(7)
(root / (case + ".done")).touch()
""",
        encoding="utf-8",
    )
    samples = []

    def download(root, name):
        samples.append(name)
        path = root / name
        path.touch()
        return path

    monkeypatch.setattr(ci, "sample", download)
    monkeypatch.setattr(ci, "__file__", str(script))
    monkeypatch.setenv("DEVICE_ID", "0,1")
    monkeypatch.setenv("FAIL_CASE", failure)
    parent = dict(os.environ)
    if failure:
        with pytest.raises(subprocess.CalledProcessError) as exc:
            ci.main("layout")
        assert exc.value.returncode == 7
    else:
        ci.main("layout")
    assert dict(os.environ) == parent
    assert samples == ["demo_paper.png", "table_recognition.jpg"]
    output = capsys.readouterr().out
    if failure == "PP-DocLayoutV3":
        assert "GPU0 exit 7" in output and "GPU1|" not in output
        assert not (tmp_path / "PP-DocLayoutV4").exists()
        assert not any((tmp_path / case).exists() for case in ci.PIPELINES)
    elif failure:
        assert "GPU1 exit 7" in output and "GPU0 exit 0" not in output
        assert not (tmp_path / "PP-StructureV3.done").exists()
        assert not (tmp_path / "table_recognition").exists()
    else:
        assert "GPU0 exit 0" in output and "GPU1 exit 0" in output
        for case in ci.select_cases("layout"):
            card = (tmp_path / case).read_text()
            assert card == (
                "1" if case in ("layout_parsing", "table_recognition") else "0"
            )
            assert output.count(f"GPU{card}|Passed {case} in ") == 1


def test_parallel_failure_awaits_peer_cleanup(tmp_path, monkeypatch):
    async def check():
        started = asyncio.Event()
        cleaned = asyncio.Event()

        async def run_cases(card, cases, samples, env):
            if not cases:
                return
            if card == 1:
                await started.wait()
                raise subprocess.CalledProcessError(7, cases)
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                cleaned.set()

        monkeypatch.setattr(ci, "run_cases", run_cases)
        monkeypatch.setattr(ci, "sample", lambda root, name: root / name)
        with pytest.raises(subprocess.CalledProcessError) as exc:
            await ci.run_parallel(tmp_path, ["PP-StructureV3", "layout_parsing"])
        assert exc.value.returncode == 7
        # Check before asyncio.run shuts down the event loop and cancels tasks.
        assert cleaned.is_set()

    asyncio.run(asyncio.wait_for(check(), timeout=5))


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
def test_cancel_case_with_orphan_holding_stdout(tmp_path, monkeypatch):
    script = tmp_path / "worker.py"
    script.write_text(
        """
import subprocess
import sys
from pathlib import Path

child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
Path(__file__).with_suffix(".pid").write_text(str(child.pid))
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(ci, "__file__", str(script))
    spawn = asyncio.create_subprocess_exec
    proc = None

    async def capture(*args, **kwargs):
        nonlocal proc
        proc = await spawn(*args, **kwargs)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", capture)

    async def check():
        samples = {"demo_paper.png": tmp_path / "demo_paper.png"}
        task = asyncio.create_task(ci.run_cases(0, ["PP-StructureV3"], samples, {}))
        while proc is None or proc.returncode is None:
            await asyncio.sleep(0.01)
        assert proc.returncode == 0 and not proc.stdout.at_eof()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert proc.stdout.at_eof()

    async def exercise():
        try:
            await asyncio.wait_for(check(), timeout=5)
        finally:
            # Keep a broken implementation from leaking a sleeping process.
            pid = script.with_suffix(".pid")
            if pid.exists() and not proc.stdout.at_eof():
                with suppress(ProcessLookupError):
                    os.kill(int(pid.read_text()), signal.SIGKILL)

    asyncio.run(exercise())
