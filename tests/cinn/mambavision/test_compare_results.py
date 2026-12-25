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

"""Offline contract for the 1,000-step MambaVision result comparison."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "compare_results.py"


def run(source, target, *, archive=False, model="MambaVision_T"):
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--archive" if archive else "--runs",
            str(source),
            "--model",
            model,
            "--output",
            str(target),
        ],
        capture_output=True,
        text=True,
        timeout=45,
    )


@pytest.fixture
def checker(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    import compare_results

    return compare_results


def test_compilation_evidence_is_required_only_for_cinn(checker, tmp_path):
    plain = "CUDA_VISIBLE_DEVICES=3\n"
    compiled = plain + "Compiling subgraph with CINN backend\n"
    for mode, good, bad in (("dy", plain, compiled), ("cinn", compiled, plain)):
        log = tmp_path / f"{mode}.log"
        log.write_text(good)
        assert checker.read_log(tmp_path, mode)[1:] == ("3", int(mode == "cinn"))
        log.write_text(bad)
        with pytest.raises(ValueError, match="compilation"):
            checker.read_log(tmp_path, mode)


def test_training_requires_ordered_raw_step_losses(checker):
    def line(i):
        return (
            f"[Train][Epoch 1/1][Iter: {i}/3] step_loss: {i}, "
            f"batch_cost: {i + 1}s, reader_cost: 0, "
            "max_mem_reserved: 2 MB, max_mem_allocated: 1 MB"
        )

    lines = [line(i) for i in range(3)]
    stats, _ = checker.training_metrics("\n".join(lines), 10, steps=3, warmup=1)
    assert stats["samples_s"] == 4
    for invalid in (lines[1:], lines[::-1], lines + [lines[-1]]):
        with pytest.raises(ValueError, match="complete training rows"):
            checker.training_metrics("\n".join(invalid), 10, steps=3, warmup=1)


def test_inference_rejects_empty_windows_and_wrong_inputs(checker):
    data = dict(warmup_ms=[100.0], latency_ms=[4.0, 2.0, 99.0])
    assert checker.inference_metrics(data, 1, 3)["median_ms"] == 4
    for times in ([], [1, 0, 2], [1, np.nan, 2]):
        with pytest.raises(ValueError, match="latency_ms"):
            checker.inference_metrics(dict(data, latency_ms=times), 1, 3)
    a = dict(
        mode="dy",
        model="MambaVision_T",
        weight="abc",
        device="3",
        image_files=["a", "b"],
        labels=[1, 2],
        inputs=["one", "two"],
    )
    for change in (dict(inputs=["two", "one"]), dict(weight="def"), dict(device="2")):
        with pytest.raises(ValueError, match="Different inference"):
            checker.validate_pair(a, dict(a, mode="cinn", **change))


def test_top5_set_and_order_have_different_meanings(checker):
    dy = np.zeros((1, 1000), np.float32)
    dy[0, :5] = [5, 4, 3, 2, 1]
    cinn = dy.copy()
    cinn[0, 2:4] = [2, 3]
    scores, _ = checker.compare_outputs(dy, cinn, [0])
    assert scores["top1_agreement"] == scores["top5_set_agreement"] == 1
    assert scores["top5_order_agreement"] == 0
    cinn[0, 1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        checker.compare_outputs(dy, cinn, [0])


@pytest.fixture
def space():
    if not os.getenv("MV_SPACE_DIR"):
        pytest.skip("set MV_SPACE_DIR to the AI Studio 56907 checkout")
    return Path(os.environ["MV_SPACE_DIR"]).resolve() / "scripts"


@pytest.fixture
def runs(space, tmp_path):
    target = tmp_path / "MambaVision_T/scripts"
    for part in ("train_log", "infer_log"):
        folder = target / part
        folder.mkdir(parents=True)
        for item in (space / part).iterdir():
            if item.is_file():
                shutil.copyfile(item, folder / item.name.removesuffix(".txt"))
    return tmp_path


def test_reference_archive_and_fresh_layout_agree(space, runs):
    for source, archive in [(space, True), (runs, False)]:
        out = runs / ("archived" if archive else "fresh")
        result = run(source, out, archive=archive)
        assert result.returncode == 0, result.stderr
        summary = json.loads((out / "status.json").read_text())
        assert summary["evidence"] == "verified"
        assert summary["convergence"] == "not_assessed"
        row = json.loads((out / "comparison.json").read_text())["MambaVision_T"]
        assert row["dy_train_median_ms"] == pytest.approx(243.505)
        assert row["dy_infer_median_ms"] == pytest.approx(31.0133195)
        assert row["infer_median_gain_pct"] == pytest.approx(99.958720, abs=1e-6)
        assert row["dy_train_samples_s"] == pytest.approx(131.263747)
        assert row["dy_train_peak_mib"] == pytest.approx(5071.62)
        assert row["cinn_infer_peak_mib"] == pytest.approx(129.651611)
        assert row["cinn_top1"] == row["dy_top1"] == 0.82
        assert row["cinn_top5"] == row["dy_top5"] == 0.92
        assert row["top5_set_matches"] == 100
        assert row["infer_shared_gpu_observed"] is (False if archive else None)
        assert run(source, out, archive=archive).returncode != 0


@pytest.mark.parametrize(
    "file,old,new",
    [
        (
            "train_log/dy.log",
            "Global.model=MambaVision_T",
            "Global.model=MambaVision_B",
        ),
        ("infer_log/cinn.log", "MambaVision_T --worker", "MambaVision_B --worker"),
        ("infer_log/cinn.log", "--worker cinn", "--worker dy"),
        ("infer_log/cinn.log", "forward 150/150", "forward 149/150"),
        (
            "infer_log/cinn.log",
            '"mean_ms": 15.495288979999998',
            '"mean_ms": 22.37516934',
        ),
        ("train_log/dy.log", "Iter: 501/1000", "Iter: 500/1000"),
        ("train_log/dy.log", "train with paddle 3.4.0", "train with paddle 3.3.0"),
        ("train_log/dy.log", "Global.device=gpu:2", "Global.device=gpu:3"),
        ("train_log/dy.log", "step_loss: 1.21766329", "step_loss: 1.21766320"),
        ("train_log/cinn.log", "Compiling subgraph with CINN backend", "removed"),
        ("infer_log/dy.log", "forward 1/150", "Compiling subgraph with CINN backend"),
        ("train_log/cinn.json", '"weight": "', '"weight": "0'),
        ("infer_log/cinn.json", '"inputs": [', '"inputs": ["other",'),
        ("infer_log/cinn.json", '"latency_ms": [', '"latency_ms": [0,'),
        ("infer_log/cinn.json", '"timed_allocated_mib": ', '"timed_allocated_mib": -'),
    ],
)
def test_inconsistent_runs_fail_without_status(runs, file, old, new):
    path = runs / "MambaVision_T/scripts" / file
    before = path.read_text()
    assert old in before
    path.write_text(before.replace(old, new))
    out = runs / "invalid"
    result = run(runs, out)
    assert result.returncode != 0 and "MambaVision_T" in result.stderr
    assert not (out / "status.json").exists()


def test_nonfinite_and_mismatched_logits(runs):
    path = runs / "MambaVision_T/scripts/infer_log/cinn.npy"
    logits = np.load(path, allow_pickle=False)
    for value in (np.nan, np.inf):
        logits[0, 0] = value
        np.save(path, logits)
        result = run(runs, runs / "out")
        assert result.returncode != 0 and "finite 1000-class logit" in result.stderr
    np.save(path, logits[1:])
    assert run(runs, runs / "out").returncode != 0
