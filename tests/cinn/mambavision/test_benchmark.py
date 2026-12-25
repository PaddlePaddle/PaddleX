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

"""Checks for the paired training logs and the inference timing window."""

import unittest
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def script_path(monkeypatch):
    here = Path(__file__).resolve().parent
    monkeypatch.syspath_prepend(str(here))
    monkeypatch.syspath_prepend(
        str(here.parents[2] / "train_benchmark/image_classification")
    )


class TestBenchmark(unittest.TestCase):
    def test_log_requires_all_steps_and_actual_cinn_compilation(self):
        from mambavision_benchmark import training_losses

        lines = [
            f"[Train][Epoch 1/1][Iter: {i}/2]lr: 0.1, loss: 4.0, step_loss: {x}, ips: 8.0"
            for i, x in enumerate([5.0, 3.0])
        ]
        dy = "\n".join(lines)
        compiled = "backend: CINN\nCompiling subgraph with CINN backend ...\n" + dy
        self.assertEqual(training_losses(dy, 2, False), [5.0, 3.0])
        self.assertEqual(training_losses(compiled, 2, True), [5.0, 3.0])
        for bad in (
            dy,
            "backend: CINN\n" + dy,
            compiled.replace("5.0,", "nan,"),
            compiled.replace("1/2]", "0/2]"),
            compiled.replace(lines[1], ""),
            compiled.replace("step_loss:", "loss:"),
        ):
            with self.subTest(log=bad), self.assertRaises(ValueError):
                training_losses(bad, 2, True)
        for static in (
            compiled,
            "Successfully to apply @to_static with specs: ..., backend: None\n" + dy,
        ):
            with self.assertRaises(ValueError):
                training_losses(static, 2, False)

    def test_pair_comparison_rejects_changed_inputs_or_incomplete_logs(self):
        from mambavision_benchmark import compare_training

        run = {
            "model": "MambaVision_T",
            "input": "a",
            "weight": "b",
            "batch_size": 4,
            "seed": 1234,
            "loss": [1.0, 0.75],
        }
        self.assertAlmostEqual(
            compare_training(run, dict(run, loss=[1.0, 0.70]))["max_abs_diff"], 0.05
        )
        for change in (
            {"loss": [1.0]},
            {"batch_size": 2},
            {"input": "diff"},
            {"weight": "diff"},
            {"seed": 7},
            {"model": "MambaVision_B"},
        ):
            with self.assertRaises(ValueError):
                compare_training(run, dict(run, **change))

    def test_exactly_50_warmups_followed_by_all_100_images(self):
        from infer import collect

        visits = []

        def run(index):
            visits.append(index)
            return float(len(visits)), np.full((1, 1000), len(visits), dtype="float32")

        warmup, timed, logits = collect(run)
        self.assertEqual(visits, list(range(50)) + list(range(100)))
        self.assertEqual(warmup, list(range(1, 51)))
        self.assertEqual(timed, list(range(51, 151)))
        self.assertEqual(logits.shape, (100, 1000))
        self.assertEqual(logits[0, 0], 51)
        self.assertEqual(logits[-1, 0], 150)

    def test_invalid_forward_aborts_the_run(self):
        from infer import collect

        with self.assertRaises(ValueError):
            collect(lambda i: (1.5, np.zeros((1, 500), dtype="float32")))
        with self.assertRaises(ValueError):
            collect(lambda i: (0.0, np.zeros((1, 1000), dtype="float32")))
        with self.assertRaises(ValueError):
            collect(lambda i: (1.0, np.full((1, 1000), np.nan, dtype="float32")))
