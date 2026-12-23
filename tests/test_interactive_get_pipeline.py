# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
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
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_pkg(name):
    pkg = types.ModuleType(name)
    pkg.__path__ = []
    return pkg


def _load_interactive_module(get_pipeline_path_fn, logger):
    paddlex_pkg = _make_pkg("paddlex")
    inference_pkg = _make_pkg("paddlex.inference")
    inference_utils_pkg = _make_pkg("paddlex.inference.utils")
    get_pipeline_path_mod = types.ModuleType(
        "paddlex.inference.utils.get_pipeline_path"
    )
    get_pipeline_path_mod.get_pipeline_path = get_pipeline_path_fn
    utils_pkg = _make_pkg("paddlex.utils")
    utils_pkg.logging = logger

    stubs = {
        "paddlex": paddlex_pkg,
        "paddlex.inference": inference_pkg,
        "paddlex.inference.utils": inference_utils_pkg,
        "paddlex.inference.utils.get_pipeline_path": get_pipeline_path_mod,
        "paddlex.utils": utils_pkg,
    }
    module_path = REPO_ROOT / "paddlex" / "utils" / "interactive_get_pipeline.py"
    with patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location(
            "paddlex.utils.interactive_get_pipeline", module_path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def _load_cli_module(interactive_mock):
    paddlex_pkg = _make_pkg("paddlex")
    paddlex_pkg.create_pipeline = MagicMock()

    constants_mod = types.ModuleType("paddlex.constants")
    constants_mod.MODEL_FILE_PREFIX = "inference"

    inference_pkg = _make_pkg("paddlex.inference")
    models_pkg = _make_pkg("paddlex.inference.models")
    models_utils_pkg = _make_pkg("paddlex.inference.models.utils")
    model_paths_mod = types.ModuleType("paddlex.inference.models.utils.model_paths")
    model_paths_mod.get_model_paths = MagicMock()

    pipelines_mod = types.ModuleType("paddlex.inference.pipelines")
    pipelines_mod.load_pipeline_config = MagicMock()

    repo_manager_mod = types.ModuleType("paddlex.repo_manager")
    repo_manager_mod.get_all_supported_repo_names = MagicMock(return_value=[])
    repo_manager_mod.setup = MagicMock()

    utils_pkg = _make_pkg("paddlex.utils")
    utils_pkg.logging = MagicMock()

    deps_mod = types.ModuleType("paddlex.utils.deps")
    for attr in (
        "get_dep_version",
        "get_genai_dep_specs",
        "get_genai_fastdeploy_spec",
        "get_paddle2onnx_dep_specs",
        "get_serving_dep_specs",
        "is_dep_available",
        "is_paddle2onnx_plugin_available",
    ):
        setattr(deps_mod, attr, MagicMock())

    env_mod = types.ModuleType("paddlex.utils.env")
    for attr in (
        "get_gpu_compute_capability",
        "get_paddle_cuda_version",
        "is_cuda_available",
    ):
        setattr(env_mod, attr, MagicMock())

    install_mod = types.ModuleType("paddlex.utils.install")
    install_mod.install_packages = MagicMock()
    install_mod.uninstall_packages = MagicMock()

    interactive_mod = types.ModuleType("paddlex.utils.interactive_get_pipeline")
    interactive_mod.interactive_get_pipeline = interactive_mock

    pipeline_args_mod = types.ModuleType("paddlex.utils.pipeline_arguments")
    pipeline_args_mod.PIPELINE_ARGUMENTS = {}

    stubs = {
        "paddlex": paddlex_pkg,
        "paddlex.constants": constants_mod,
        "paddlex.inference": inference_pkg,
        "paddlex.inference.models": models_pkg,
        "paddlex.inference.models.utils": models_utils_pkg,
        "paddlex.inference.models.utils.model_paths": model_paths_mod,
        "paddlex.inference.pipelines": pipelines_mod,
        "paddlex.repo_manager": repo_manager_mod,
        "paddlex.utils": utils_pkg,
        "paddlex.utils.deps": deps_mod,
        "paddlex.utils.env": env_mod,
        "paddlex.utils.install": install_mod,
        "paddlex.utils.interactive_get_pipeline": interactive_mod,
        "paddlex.utils.pipeline_arguments": pipeline_args_mod,
    }
    module_path = REPO_ROOT / "paddlex" / "paddlex_cli.py"
    with patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location(
            "paddlex.paddlex_cli", module_path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class TestInteractiveGetPipeline(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.src_config = self.root / "src" / "OCR.yaml"
        self.src_config.parent.mkdir(parents=True, exist_ok=True)
        self.src_config.write_text("pipeline_name: OCR\n", encoding="utf-8")
        self.logger = MagicMock()
        self.mod = _load_interactive_module(
            lambda pipeline: self.src_config, self.logger
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_save_to_directory_path(self):
        out_dir = self.root / "out"
        self.mod.interactive_get_pipeline("OCR", str(out_dir))
        saved = out_dir / "OCR.yaml"
        self.assertTrue(saved.exists())
        self.assertEqual(saved.read_text(encoding="utf-8"), "pipeline_name: OCR\n")

    def test_save_to_explicit_yaml_file_path(self):
        out_file = self.root / "nested" / "custom.yaml"
        self.mod.interactive_get_pipeline("OCR", str(out_file))
        self.assertTrue(out_file.exists())
        self.assertEqual(out_file.read_text(encoding="utf-8"), "pipeline_name: OCR\n")

    def test_existing_file_overwrite_true_skips_prompt(self):
        out_file = self.root / "OCR.yaml"
        out_file.write_text("old: true\n", encoding="utf-8")
        with patch("builtins.input", side_effect=AssertionError("input not expected")):
            self.mod.interactive_get_pipeline("OCR", str(out_file), overwrite=True)
        self.assertEqual(out_file.read_text(encoding="utf-8"), "pipeline_name: OCR\n")

    def test_existing_file_interactive_accepts_y_and_yes(self):
        for response in ("y", "Y", "yes", " YES "):
            with self.subTest(response=response):
                out_file = self.root / "OCR.yaml"
                out_file.write_text("old: true\n", encoding="utf-8")
                with patch("builtins.input", return_value=response):
                    self.mod.interactive_get_pipeline("OCR", str(out_file))
                self.assertEqual(
                    out_file.read_text(encoding="utf-8"), "pipeline_name: OCR\n"
                )

    def test_existing_file_interactive_rejects_n_and_empty(self):
        for response in ("n", "no", ""):
            with self.subTest(response=response):
                out_file = self.root / "OCR.yaml"
                out_file.write_text("old: true\n", encoding="utf-8")
                with patch("builtins.input", return_value=response):
                    self.mod.interactive_get_pipeline("OCR", str(out_file))
                self.assertEqual(out_file.read_text(encoding="utf-8"), "old: true\n")

    def test_existing_file_eof_skips_without_crashing(self):
        out_file = self.root / "OCR.yaml"
        out_file.write_text("old: true\n", encoding="utf-8")
        with patch("builtins.input", side_effect=EOFError):
            self.mod.interactive_get_pipeline("OCR", str(out_file))
        self.assertEqual(out_file.read_text(encoding="utf-8"), "old: true\n")
        self.logger.warning.assert_called()
        warning_msg = self.logger.warning.call_args[0][0]
        self.assertIn("-y", warning_msg)
        self.assertIn("--yes", warning_msg)

    def test_save_path_none_overwrite_true_uses_cwd_without_prompt(self):
        work_dir = self.root / "work"
        work_dir.mkdir()
        existing = work_dir / "OCR.yaml"
        existing.write_text("old: true\n", encoding="utf-8")
        old_cwd = os.getcwd()
        try:
            os.chdir(work_dir)
            with patch(
                "builtins.input", side_effect=AssertionError("input not expected")
            ):
                self.mod.interactive_get_pipeline("OCR", None, overwrite=True)
        finally:
            os.chdir(old_cwd)
        self.assertEqual(existing.read_text(encoding="utf-8"), "pipeline_name: OCR\n")

    def test_save_path_none_interactive_uses_user_input(self):
        custom_dir = self.root / "custom_dir"
        with patch("builtins.input", return_value=str(custom_dir)):
            self.mod.interactive_get_pipeline("OCR", None)
        saved = custom_dir / "OCR.yaml"
        self.assertTrue(saved.exists())
        self.assertEqual(saved.read_text(encoding="utf-8"), "pipeline_name: OCR\n")

    def test_save_path_none_eof_falls_back_to_cwd(self):
        work_dir = self.root / "work_eof"
        work_dir.mkdir()
        old_cwd = os.getcwd()
        try:
            os.chdir(work_dir)
            with patch("builtins.input", side_effect=EOFError):
                self.mod.interactive_get_pipeline("OCR", None)
        finally:
            os.chdir(old_cwd)
        saved = work_dir / "OCR.yaml"
        self.assertTrue(saved.exists())
        self.assertEqual(saved.read_text(encoding="utf-8"), "pipeline_name: OCR\n")

    def test_save_path_none_eof_does_not_overwrite_existing_file(self):
        work_dir = self.root / "work_eof_existing"
        work_dir.mkdir()
        existing = work_dir / "OCR.yaml"
        existing.write_text("old: true\n", encoding="utf-8")
        old_cwd = os.getcwd()
        try:
            os.chdir(work_dir)
            with patch("builtins.input", side_effect=EOFError):
                self.mod.interactive_get_pipeline("OCR", None)
        finally:
            os.chdir(old_cwd)
        self.assertEqual(existing.read_text(encoding="utf-8"), "old: true\n")

    def test_cli_passes_overwrite_flag(self):
        cases = [
            (
                ["paddlex", "--get_pipeline_config", "OCR", "--save_path", "/tmp/out"],
                False,
            ),
            (
                [
                    "paddlex",
                    "--get_pipeline_config",
                    "OCR",
                    "--save_path",
                    "/tmp/out",
                    "-y",
                ],
                True,
            ),
            (
                [
                    "paddlex",
                    "--get_pipeline_config",
                    "OCR",
                    "--save_path",
                    "/tmp/out",
                    "--yes",
                ],
                True,
            ),
        ]
        for argv, expected_overwrite in cases:
            with self.subTest(argv=argv):
                interactive_mock = MagicMock()
                cli = _load_cli_module(interactive_mock)
                with patch.object(sys, "argv", argv):
                    cli.main()
                interactive_mock.assert_called_once_with(
                    "OCR", "/tmp/out", overwrite=expected_overwrite
                )


if __name__ == "__main__":
    unittest.main()
