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

import io
import locale
import os
import sys

import pytest

from paddlex.repo_apis.PaddleClas_api.cls.runner import ClsRunner
from paddlex.utils.errors import CalledProcessError


@pytest.mark.parametrize("terminal_buffer", [True, False])
@pytest.mark.parametrize("exit_code", [0, 3])
@pytest.mark.parametrize(
    "shape", ["empty", "single-cr", "newline", "crlf", "tail", "tail-only"]
)
def test_runner_preserves_final_stdout_stderr(
    tmp_path, monkeypatch, capsys, terminal_buffer, exit_code, shape
):
    if locale.getpreferredencoding(False).lower().replace("-", "") != "utf8":
        pytest.skip("Fixture emits UTF-8")
    expected_out = {
        "empty": "",
        "single-cr": "\r",
        "newline": "out\r指标\n",
        "crlf": "out\r\n指标\r\n",
        "tail": "out\r指标\n尾巴",
        "tail-only": "尾巴",
    }[shape]
    expected_err = {
        "empty": "",
        "single-cr": "\r",
        "newline": "err\r错误\n",
        "crlf": "err\r\n错误\r\n",
        "tail": "err\r错误\n末尾",
        "tail-only": "末尾",
    }[shape]
    if not terminal_buffer:
        out = io.StringIO()
        err = io.StringIO()
        monkeypatch.setattr(sys, "stdout", out)
        monkeypatch.setattr(sys, "stderr", err)
    runner = ClsRunner(str(tmp_path))
    log = tmp_path / "run.log"
    code = (
        "import sys; "
        f"sys.stdout.buffer.write({expected_out.encode('utf-8')!r}); sys.stdout.flush(); "
        f"sys.stderr.buffer.write({expected_err.encode('utf-8')!r}); sys.stderr.flush(); "
        f"sys.exit({exit_code})"
    )
    options = dict(echo=False, capture_output=True, log_path=str(log))
    if exit_code:
        with pytest.raises(CalledProcessError) as exc:
            runner.run_cmd([sys.executable, "-c", code], **options)
        cp = exc.value
        assert cp.returncode == exit_code
    else:
        cp = runner.run_cmd([sys.executable, "-c", code], **options)
        assert cp.returncode == 0
    assert (cp.output if exit_code else cp.stdout) == expected_out
    assert cp.stderr == expected_err
    raw = log.read_bytes().decode("utf-8")
    if sys.platform == "win32":
        raw = raw.replace("\r\n", "\n")
    assert len(raw) == len(expected_out) + len(expected_err)
    if shape in ("tail", "tail-only"):
        assert "尾巴" in raw and "末尾" in raw
        if terminal_buffer:
            captured = capsys.readouterr()
            assert captured.out.endswith("尾巴")
            assert captured.err.endswith("末尾")
        else:
            assert out.getvalue().endswith("尾巴")
            assert err.getvalue().endswith("末尾")


def test_classifier_evaluate_parses_last_metric_without_newline(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "eval.py").write_text(
        'import sys\nsys.stdout.write("[Eval][Epoch 0][Avg] top1: 0.75, top5: 0.90")\n',
        encoding="utf-8",
    )
    runner = ClsRunner(str(tmp_path))
    result = runner.evaluate("unused", [], None, None)
    assert result.metrics == {"val.top1": 0.75, "val.top5": 0.90}


def test_runner_drains_both_long_streams_without_final_newline(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    runner = ClsRunner(str(tmp_path))
    script = (
        "import sys, threading; "
        "a=threading.Thread(target=lambda: sys.stdout.write('o' * 131072)); "
        "b=threading.Thread(target=lambda: sys.stderr.write('e' * 131072)); "
        "a.start(); b.start(); a.join(); b.join()"
    )
    result = runner.run_cmd(
        [sys.executable, "-c", script], echo=False, capture_output=True
    )
    assert result.stdout == "o" * 131072
    assert result.stderr == "e" * 131072


@pytest.mark.parametrize(
    "stream, sibling", [("stdout", "stderr"), ("stderr", "stdout")]
)
def test_invalid_tail_drains_sibling_and_reaps_child(
    tmp_path, monkeypatch, stream, sibling
):
    if locale.getpreferredencoding(False).lower().replace("-", "") != "utf8":
        pytest.skip("Fixture emits malformed UTF-8")
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    finished = tmp_path / "finished"
    pid_file = tmp_path / "pid"
    runner = ClsRunner(str(tmp_path))
    script = (
        "import os, sys; from pathlib import Path; "
        f"Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        f"os.write(sys.{stream}.fileno(), b'\\xe4'); "
        f"os.close(sys.{stream}.fileno()); "
        f"sys.{sibling}.buffer.write(b'x' * 131072); "
        f"sys.{sibling}.flush(); "
        f"Path({str(finished)!r}).touch()"
    )
    with pytest.raises(UnicodeDecodeError):
        runner.run_cmd([sys.executable, "-c", script], echo=False, capture_output=True)
    assert finished.is_file()
    if os.name == "posix":
        # The runner must have joined and reaped the child, not just allowed
        # it to finish writing.
        with pytest.raises(ChildProcessError):
            os.waitpid(int(pid_file.read_text()), os.WNOHANG)
