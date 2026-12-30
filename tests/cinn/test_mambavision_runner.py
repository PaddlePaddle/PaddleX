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

"""Offline checks for the MambaVision CINN entry point."""

import os
import json
import subprocess
import tempfile
import unittest
from pathlib import Path


class TestMambaVisionRunner(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.runner = Path(__file__).resolve().with_name("run_mambavision.sh")
        (self.root / "space").mkdir()
        self.env = {
            "PATH": os.environ["PATH"],
            "MV_DEVICE": "gpu:2",
            "MV_DATASET": str(self.root / "data"),
            "MV_OUTPUT": str(self.root / "out"),
            "MV_SPACE_DIR": "space",
            "MV_WEIGHTS_DIR": "cache",
            "LC_ALL": "C",
        }

    def rejected(self, message, model="MambaVision_T", stage="all", **env):
        result = subprocess.run(
            ["bash", self.runner, model, stage],
            cwd=self.root,
            env={**self.env, **env},
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(message, result.stdout + result.stderr)

    def test_unknown_model_or_stage(self):
        self.rejected("Missing benchmark case", model="MambaVision_unknown")
        self.rejected("Expected a MambaVision", model="../MambaVision_T")
        self.rejected("Expected weights", stage="unknown")

    def test_invalid_run_settings(self):
        self.rejected("physical GPU", MV_DEVICE="gpu:2,3")
        self.rejected("absolute", MV_OUTPUT="out")
        self.rejected("positive integer", MV_STEPS="0")

    def test_existing_results_are_preserved(self):
        for stage in ("train", "infer"):
            log = self.root / f"out/MambaVision_T/scripts/{stage}_log/dy.log"
            log.parent.mkdir(parents=True)
            log.write_text("prior run")
            self.rejected("fresh MV_OUTPUT", stage=stage)
            self.assertEqual(log.read_text(), "prior run")

    def test_bad_cached_weight_is_preserved(self):
        target = self.root / "cache/mambavision_tiny_1k.pdparams"
        target.parent.mkdir()
        target.write_bytes(b"partial")
        self.rejected("SHA-256", stage="weights")
        self.assertEqual(target.read_bytes(), b"partial")

    def test_unknown_weight_cannot_start_download(self):
        self.rejected("Unknown model", model="MambaVision_not_a_model", stage="weights")
        self.assertFalse((self.root / "cache").exists())

    def direct_case(self, mode="dynamic"):
        root = self.runner.parents[2]
        folder = root / "train_benchmark/image_classification/MambaVision_T"
        script = next(folder.glob(f"*_N1C1_{mode}.sh"))
        result = subprocess.run(
            ["bash", script],
            cwd=root,
            env={
                **self.env,
                "MV_WEIGHTS_DIR": str(self.root / "cache"),
                "TRAIN_LOG_DIR": str(self.root / "raw"),
                "MV_PAIR_START": "1",
            },
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertNotEqual(result.returncode, 0)
        return result.stderr

    def test_direct_case_preserves_existing_results_before_loading_weights(self):
        model = self.root / "out/MambaVision_T"
        logs = model / "scripts/train_log"
        for target in (
            logs / "dy.log",
            logs / "dy.json",
            logs / "comparison.json",
            self.root
            / "raw/PaddleX_image_classification_MambaVision_T_bs32_fp32_DP_N1C1_dynamic_log",
            model / "train/dy/latest.pdparams",
        ):
            with self.subTest(target=target.name):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("prior run")
                error = self.direct_case()
                self.assertTrue(target.is_file())
                self.assertEqual(target.read_text(), "prior run")
                self.assertIn("Refusing to overwrite", error)
                target.unlink()

    def test_direct_case_checks_weight_and_preserves_other_mode(self):
        other = self.root / "out/MambaVision_T/scripts/train_log/dy.log"
        other.parent.mkdir(parents=True)
        other.write_text("previous dynamic baseline")
        target = self.root / "cache/mambavision_tiny_1k.pdparams"
        target.parent.mkdir()
        target.write_bytes(b"wrong weight")
        error = self.direct_case("dynamicTostatic")
        self.assertIn("SHA-256", error)
        self.assertEqual(target.read_bytes(), b"wrong weight")
        self.assertEqual(other.read_text(), "previous dynamic baseline")
        self.assertFalse((self.root / "out/MambaVision_T/train/cinn").exists())

    def test_one_executable_pair_matches_each_registered_model(self):
        root = self.runner.parents[2]
        cases = root / "train_benchmark" / "image_classification"
        self.assertFalse((root / "train_benchmark").is_symlink())
        module = root / "paddlex/configs/modules/image_classification"
        models = {p.stem for p in module.glob("MambaVision_*.yaml")}
        self.assertEqual(len(models), 11)
        entries = json.loads(
            (self.runner.parent / "mambavision/asset_manifest.json").read_text()
        )["models"]
        self.assertEqual(set(entries), models)
        for model, settings in entries.items():
            with self.subTest(model=model):
                folder = cases / model
                self.assertEqual(len(list(folder.glob("*.sh"))), 2)
                for mode in ("dynamic", "dynamicTostatic"):
                    script = (
                        folder
                        / f"{model}_bs{settings['batch_size']}_fp32_DP_N1C1_{mode}.sh"
                    )
                    self.assertTrue(os.access(script, os.X_OK), script)
                    subprocess.run(["bash", "-n", script], check=True)
