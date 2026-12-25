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

"""Recompute the paired MambaVision benchmark from raw logs and logits, offline."""

import argparse
import csv
import hashlib
import json
import math
import re
import shlex
from pathlib import Path

import numpy as np

from mambavision_metrics import (
    compare_outputs,
    inference_metrics,
    training_metrics,
    validate_pair,
)

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


RULES = load(HERE / "acceptance.json")
ASSETS = load(HERE / "asset_manifest.json")
MODES = ("dy", "cinn")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_log(folder, mode):
    path = folder / f"{mode}.log"
    if not path.exists():
        path = path.with_suffix(".log.txt")
    text = path.read_text(encoding="utf-8")
    devices = set(re.findall(r"^CUDA_VISIBLE_DEVICES=(\d+)$", text, re.MULTILINE))
    require(len(devices) == 1, f"Expected one physical GPU in {path}")
    count = text.count(RULES["compilation_marker"])
    require((count > 0) == (mode == "cinn"), f"Wrong compilation evidence in {path}")
    require("fall back to dy2static" not in text, f"Backend fallback in {path}")
    if mode == "dy":
        require(
            "backend: CINN" not in text
            and "Successfully to apply @to_static" not in text,
            f"Static execution in dynamic baseline {path}",
        )
    return text, devices.pop(), count


def train_run(log, meta, mode, asset):
    steps = RULES["training_steps"]
    batch = asset["batch_size"]
    enabled = mode == "cinn"
    require(meta["input"] == asset["training_list_sha256"], "Wrong training manifest")
    require(
        meta["batch_size"] == batch and meta["seed"] == RULES["seed"],
        "Wrong batch or seed",
    )
    if enabled:
        require("backend: CINN" in log, "CINN training backend not selected")
    for setting in (
        f"Train.dy2st={enabled}",
        f"Train.use_cinn={enabled}",
        f"Train.batch_size={batch}",
        f"Benchmark.seed={meta['seed']}",
        "Benchmark.shuffle=False",
        "Benchmark.num_workers=0",
        "print_step_loss : True",
        "scan_impl : parallel",
        "name : AdamW",
        "learning_rate : 0.0001",
        "weight_decay : 0.01",
    ):
        require(
            re.search(re.escape(setting) + r"(?=\s|$)", log),
            f"Missing setting {setting}",
        )
    stats, rows = training_metrics(log, batch, steps, RULES["warmup"])
    require(
        [r["loss"] for r in rows] == meta["loss"], "Raw and recorded step losses differ"
    )
    start = RULES["warmup"]
    window = rows[start : start + RULES["timing_window"]]
    require(len(window) == RULES["timing_window"], "Incomplete training timing window")
    median = 1000 * float(np.median([r["batch_s"] for r in window]))
    return stats, median, np.asarray(meta["loss"], dtype=np.float64)


def infer_run(meta, asset):
    size = asset["resolution"]
    require(meta["input_shape"] == [1, 3, size, size], "Wrong inference shape")
    lines = "".join(
        f"{f} {label}\n"
        for f, label in zip(meta["image_files"], meta["labels"], strict=True)
    )
    require(
        hashlib.sha256(lines.encode()).hexdigest() == ASSETS["inference_list_sha256"],
        "Wrong inference images or labels",
    )
    n = RULES["inference_images"]
    require(
        len(meta["inputs"]) == len(set(meta["inputs"])) == n, "Invalid input hashes"
    )
    require(
        all(re.fullmatch("[0-9a-f]{64}", h) for h in meta["inputs"]),
        "Invalid input hash",
    )
    return inference_metrics(meta, RULES["warmup"], n)


def check_inference_log(log, name, mode, times):
    # Both the archived infer100.py and the in-tree infer.py log the worker
    # command first and the timing summary after the last forward pass.
    lines = log.strip().splitlines()
    require(
        shlex.split(lines[0])[-3:] == [name, "--worker", mode],
        "Inference command does not match model and mode",
    )
    total = times["warmup"] + times["timed"]
    require(
        re.search(rf"^forward {total}/{total},", log, re.MULTILINE),
        "Incomplete inference log",
    )
    recorded = json.loads(lines[-1])
    require(
        all(
            math.isclose(recorded[key], value, rel_tol=1e-10, abs_tol=1e-12)
            for key, value in times.items()
        ),
        "Inference log and timing samples differ",
    )


def gain(dynamic_ms, cinn_ms):
    return 100 * (dynamic_ms / cinn_ms - 1)


def compare(name, train, infer, shared):
    asset = ASSETS["models"][name]
    row = dict(
        model=name,
        batch_size=asset["batch_size"],
        resolution=asset["resolution"],
        infer_shared_gpu_observed=shared,
        weight_sha256=asset["sha256"],
    )
    devices, records, logits, losses = set(), [], [], []
    versions = set()
    for mode in MODES:
        for task, folder in (("train", train), ("infer", infer)):
            log, device, count = read_log(folder, mode)
            devices.add(device)
            row[f"{mode}_{task}_compilations"] = count
            meta = load(folder / f"{mode}.json")
            require(
                meta["model"] == name
                and meta["weight"] == asset["sha256"]
                and meta["weight_file"] == asset["weight_file"],
                f"Wrong model or weight in {mode}/{task}",
            )
            if task == "train":
                command = shlex.split(log.partition("\n")[0])
                require(f"Global.model={name}" in command, "Wrong training model")
                require(
                    f"Global.device=gpu:{device}" in command,
                    "Training command and physical GPU differ",
                )
                version = re.search(r"train with paddle (\S+) and device", log)
                require(version, "Missing Paddle version in training log")
                versions.add(version.group(1))
                stats, median, loss = train_run(log, meta, mode, asset)
                row[f"{mode}_train_samples_s"] = stats["samples_s"]
                row[f"{mode}_train_median_ms"] = median
                row[f"{mode}_train_first_ms"] = stats["first_step_s"] * 1000
                row[f"{mode}_train_peak_mib"] = stats["max_allocated_mib"]
                row[f"{mode}_first100_loss"] = float(loss[:100].mean())
                row[f"{mode}_last100_loss"] = float(loss[-100:].mean())
                losses.append(loss)
            else:
                require(
                    meta["device"] == device and meta["mode"] == mode,
                    "Wrong inference device or mode",
                )
                times = infer_run(meta, asset)
                check_inference_log(log, name, mode, times)
                versions.add(meta["paddle"])
                peaks = [
                    meta[f"{phase}_allocated_mib"] for phase in ("warmup", "timed")
                ]
                require(
                    np.isfinite(peaks).all() and min(peaks) > 0,
                    "Invalid inference memory",
                )
                row[f"{mode}_infer_peak_mib"] = max(peaks)
                row[f"{mode}_infer_first_ms"] = times["first_ms"]
                row[f"{mode}_infer_mean_ms"] = times["mean_ms"]
                row[f"{mode}_infer_median_ms"] = times["median_ms"]
                records.append(meta)
                logits.append(np.load(folder / f"{mode}.npy", allow_pickle=False))

    require(len(devices) == 1, "The four runs used different GPUs")
    row["gpu"] = devices.pop()
    validate_pair(*records)
    require(len(versions) == 1, "Different Paddle versions")
    row["paddle"] = versions.pop()
    scores, pairs = compare_outputs(*logits, records[0]["labels"])
    diff = np.abs(losses[0] - losses[1])
    recorded = load(train / "comparison.json")
    require(
        recorded["steps"] == len(diff)
        and recorded["max_abs_diff"] == diff.max()
        and np.isclose(recorded["mean_abs_diff"], diff.mean(), rtol=1e-12, atol=1e-12),
        "Training summary differs from raw logs",
    )
    recorded = load(infer / "comparison.json")
    require(
        all(
            np.isclose(recorded[k], v, rtol=1e-12, atol=1e-12)
            for k, v in scores.items()
        ),
        "Inference summary differs from raw logits",
    )
    row.update(
        first20_loss_max_abs=float(diff[:20].max()),
        last100_loss_mae=float(diff[-100:].mean()),
        loss_max_abs=float(diff.max()),
        **scores,
        top1_matches=sum(p["same_top1"] for p in pairs),
        top5_set_matches=sum(p["same_top5_set"] for p in pairs),
        top5_order_matches=sum(p["same_top5_order"] for p in pairs),
        train_gain_pct=100
        * (row["cinn_train_samples_s"] / row["dy_train_samples_s"] - 1),
        infer_gain_pct=gain(row["dy_infer_mean_ms"], row["cinn_infer_mean_ms"]),
    )
    for task in ("train", "infer"):
        row[f"{task}_median_gain_pct"] = gain(
            *(row[f"{m}_{task}_median_ms"] for m in MODES)
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="Published scripts/ directory")
    source.add_argument(
        "--runs", type=Path, help="MV_OUTPUT containing fresh model directories"
    )
    parser.add_argument(
        "--model", default="MambaVision_T", choices=["all", *ASSETS["models"]]
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New directory for comparison files"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    names = list(ASSETS["models"]) if args.model == "all" else [args.model]
    results = {}
    if args.archive:
        shared = set((args.archive / "shared_inference.txt").read_text().splitlines())
    for name in names:
        if args.archive:
            sub = "" if name == "MambaVision_T" else name
            train, infer = (
                args.archive / folder / sub for folder in ("train_log", "infer_log")
            )
            observed = name in shared
        else:
            run = args.runs / name / "scripts"
            train, infer, observed = run / "train_log", run / "infer_log", None
        try:
            results[name] = compare(name, train, infer, observed)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            parser.error(f"{name}: {exc}")
    status = dict(
        evidence="verified",
        convergence=RULES["convergence"],
        accuracy_thresholds=RULES["accuracy_thresholds"],
        models=len(names),
        step_losses=2 * len(names) * RULES["training_steps"],
        paired_predictions=len(names) * RULES["inference_images"],
        **{
            key: sum(r[key] for r in results.values())
            for key in ("top1_matches", "top5_set_matches", "top5_order_matches")
        },
    )
    body = json.dumps(results, indent=2, allow_nan=False)
    args.output.mkdir(parents=True)
    with (args.output / "comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[names[0]]))
        writer.writeheader()
        writer.writerows(results.values())
    (args.output / "comparison.json").write_text(body + "\n")
    (args.output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status))


if __name__ == "__main__":
    main()
