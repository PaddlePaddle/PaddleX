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
import sys
from unittest.mock import Mock

import pytest

from paddlex import paddlex_cli
from paddlex.utils import interactive_get_pipeline as interactive_mod


@pytest.fixture
def pipeline_env(tmp_path, monkeypatch):
    src_config = tmp_path / "src" / "OCR.yaml"
    src_config.parent.mkdir(parents=True, exist_ok=True)
    src_config.write_text("pipeline_name: OCR\n", encoding="utf-8")
    logger = Mock()
    monkeypatch.setattr(
        interactive_mod, "get_pipeline_path", lambda pipeline: src_config
    )
    monkeypatch.setattr(interactive_mod, "logging", logger)
    return tmp_path, logger


def _configure_unavailable_stdin(monkeypatch, mode):
    if mode == "eof":
        monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    elif mode == "lost_stdin":
        monkeypatch.setattr(sys, "stdin", None)
    elif mode == "closed_stdin":
        closed = io.StringIO("")
        closed.close()
        monkeypatch.setattr(sys, "stdin", closed)
    elif mode == "os_error":
        monkeypatch.setattr("builtins.input", Mock(side_effect=OSError("bad fd")))
    else:
        raise ValueError(f"Unknown mode: {mode}")


def test_save_to_directory_path(pipeline_env):
    tmp_path, _ = pipeline_env
    out_dir = tmp_path / "out"
    interactive_mod.interactive_get_pipeline("OCR", str(out_dir))
    saved = out_dir / "OCR.yaml"
    assert saved.exists()
    assert saved.read_text(encoding="utf-8") == "pipeline_name: OCR\n"


def test_save_to_explicit_yaml_file_path(pipeline_env):
    tmp_path, _ = pipeline_env
    out_file = tmp_path / "nested" / "custom.yaml"
    interactive_mod.interactive_get_pipeline("OCR", str(out_file))
    assert out_file.exists()
    assert out_file.read_text(encoding="utf-8") == "pipeline_name: OCR\n"


def test_existing_file_overwrite_true_skips_prompt(pipeline_env, monkeypatch):
    tmp_path, _ = pipeline_env
    out_file = tmp_path / "OCR.yaml"
    out_file.write_text("old: true\n", encoding="utf-8")
    monkeypatch.setattr(
        "builtins.input", Mock(side_effect=AssertionError("input not expected"))
    )
    interactive_mod.interactive_get_pipeline("OCR", str(out_file), overwrite=True)
    assert out_file.read_text(encoding="utf-8") == "pipeline_name: OCR\n"


@pytest.mark.parametrize("response", ["y", "Y", "yes", " YES "])
def test_existing_file_interactive_accepts_y_and_yes(
    pipeline_env, monkeypatch, response
):
    tmp_path, _ = pipeline_env
    out_file = tmp_path / "OCR.yaml"
    out_file.write_text("old: true\n", encoding="utf-8")
    monkeypatch.setattr("builtins.input", lambda: response)
    interactive_mod.interactive_get_pipeline("OCR", str(out_file))
    assert out_file.read_text(encoding="utf-8") == "pipeline_name: OCR\n"


@pytest.mark.parametrize("response", ["n", "no", "", "   "])
def test_existing_file_interactive_rejects_n_and_empty(
    pipeline_env, monkeypatch, response
):
    tmp_path, _ = pipeline_env
    out_file = tmp_path / "OCR.yaml"
    out_file.write_text("old: true\n", encoding="utf-8")
    monkeypatch.setattr("builtins.input", lambda: response)
    interactive_mod.interactive_get_pipeline("OCR", str(out_file))
    assert out_file.read_text(encoding="utf-8") == "old: true\n"


@pytest.mark.parametrize("mode", ["eof", "lost_stdin", "closed_stdin", "os_error"])
def test_existing_file_unavailable_stdin_skips_without_crashing(
    pipeline_env, monkeypatch, mode
):
    tmp_path, logger = pipeline_env
    out_file = tmp_path / "OCR.yaml"
    out_file.write_text("old: true\n", encoding="utf-8")
    _configure_unavailable_stdin(monkeypatch, mode)
    interactive_mod.interactive_get_pipeline("OCR", str(out_file))
    assert out_file.read_text(encoding="utf-8") == "old: true\n"
    logger.warning.assert_called()
    warning_msg = logger.warning.call_args.args[0]
    assert "-y" in warning_msg
    assert "--yes" in warning_msg


def test_save_path_none_overwrite_true_uses_cwd_without_prompt(
    pipeline_env, monkeypatch
):
    tmp_path, _ = pipeline_env
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    existing = work_dir / "OCR.yaml"
    existing.write_text("old: true\n", encoding="utf-8")
    monkeypatch.chdir(work_dir)
    monkeypatch.setattr(
        "builtins.input", Mock(side_effect=AssertionError("input not expected"))
    )
    interactive_mod.interactive_get_pipeline("OCR", None, overwrite=True)
    assert existing.read_text(encoding="utf-8") == "pipeline_name: OCR\n"


def test_save_path_none_interactive_strips_user_input(pipeline_env, monkeypatch):
    tmp_path, _ = pipeline_env
    custom_dir = tmp_path / "custom_dir"
    monkeypatch.setattr("builtins.input", lambda: f"  {custom_dir}  ")
    interactive_mod.interactive_get_pipeline("OCR", None)
    saved = custom_dir / "OCR.yaml"
    assert saved.exists()
    assert saved.read_text(encoding="utf-8") == "pipeline_name: OCR\n"


def test_save_path_none_whitespace_input_falls_back_to_cwd(pipeline_env, monkeypatch):
    tmp_path, _ = pipeline_env
    work_dir = tmp_path / "work_blank"
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)
    monkeypatch.setattr("builtins.input", lambda: "   ")
    interactive_mod.interactive_get_pipeline("OCR", None)
    saved = work_dir / "OCR.yaml"
    assert saved.exists()
    assert saved.read_text(encoding="utf-8") == "pipeline_name: OCR\n"


@pytest.mark.parametrize("mode", ["eof", "lost_stdin", "closed_stdin", "os_error"])
def test_save_path_none_unavailable_stdin_falls_back_to_cwd(
    pipeline_env, monkeypatch, mode
):
    tmp_path, _ = pipeline_env
    work_dir = tmp_path / f"work_{mode}"
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)
    _configure_unavailable_stdin(monkeypatch, mode)
    interactive_mod.interactive_get_pipeline("OCR", None)
    saved = work_dir / "OCR.yaml"
    assert saved.exists()
    assert saved.read_text(encoding="utf-8") == "pipeline_name: OCR\n"


@pytest.mark.parametrize("mode", ["eof", "lost_stdin", "closed_stdin", "os_error"])
def test_save_path_none_unavailable_stdin_does_not_overwrite_existing_file(
    pipeline_env, monkeypatch, mode
):
    tmp_path, logger = pipeline_env
    work_dir = tmp_path / f"work_existing_{mode}"
    work_dir.mkdir()
    existing = work_dir / "OCR.yaml"
    existing.write_text("old: true\n", encoding="utf-8")
    monkeypatch.chdir(work_dir)
    _configure_unavailable_stdin(monkeypatch, mode)
    interactive_mod.interactive_get_pipeline("OCR", None)
    assert existing.read_text(encoding="utf-8") == "old: true\n"
    logger.warning.assert_called()


@pytest.mark.parametrize(
    "extra_args,expected_overwrite",
    [([], False), (["-y"], True), (["--yes"], True)],
)
def test_cli_passes_overwrite_flag(monkeypatch, extra_args, expected_overwrite):
    argv = [
        "paddlex",
        "--get_pipeline_config",
        "OCR",
        "--save_path",
        "/tmp/out",
        *extra_args,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    interactive_mock = Mock()
    monkeypatch.setattr(paddlex_cli, "interactive_get_pipeline", interactive_mock)
    paddlex_cli.main()
    interactive_mock.assert_called_once_with(
        "OCR", "/tmp/out", overwrite=expected_overwrite
    )


@pytest.mark.parametrize(
    "extra_args,expected_update_repos",
    [([], False), (["-y"], True), (["--yes"], True)],
)
def test_cli_passes_yes_to_install_update_repos(
    monkeypatch, extra_args, expected_update_repos
):
    argv = ["paddlex", "--install", "PaddleOCR", *extra_args]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        paddlex_cli, "get_all_supported_repo_names", lambda: ["PaddleOCR"]
    )
    setup_mock = Mock()
    monkeypatch.setattr(paddlex_cli, "setup", setup_mock)
    paddlex_cli.main()
    assert setup_mock.call_args.kwargs["update_repos"] is expected_update_repos
