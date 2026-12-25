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

"""Measure one backend per fresh process from the PaddleX root."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from mambavision_metrics import inference_metrics, validate_pair, compare_outputs


def collect(forward):
    warmup, timed, outputs = [], [], []
    for i in range(150):
        elapsed, out = forward(i if i < 50 else i - 50)
        if not np.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid timing")
        if out.shape != (1, 1000) or not np.isfinite(out).all():
            raise ValueError("Expected finite 1000-class logits")
        if i < 50:
            warmup.append(elapsed)
        else:
            timed.append(elapsed)
            outputs.append(out.copy())
    return warmup, timed, np.concatenate(outputs)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def worker(model_name, mode, data, weight, destination, device):
    if mode == "cinn":
        configure_cinn()
    import paddle
    from ppcls.arch import build_model
    from ppcls.data import create_operators, transform
    from ppcls.utils.config import get_config

    if paddle.device.cuda.device_count() != 1:
        raise ValueError("Expected exactly one visible GPU")
    paddle.set_device("gpu:0")
    paddle.seed(1234)
    cfg = get_config(f"paddlex/repo_apis/PaddleClas_api/configs/{model_name}.yaml")
    model = build_model(cfg, mode="eval")
    missing, unexpected = model.set_state_dict(paddle.load(weight))
    if missing or unexpected:
        raise ValueError(f"Checkpoint mismatch: {missing=}, {unexpected=}")
    model.eval()
    ops = create_operators(cfg["Infer"]["transforms"])
    lines = (data / "val.txt").read_text().splitlines()
    if len(lines) != 100:
        raise ValueError("Expected the 100-image inference manifest")
    images, labels, hashes, arrays = [], [], [], []
    shape = [1] + list(cfg["Global"]["image_shape"])
    for line in lines:
        name, label = line.rsplit(maxsplit=1)
        x = np.ascontiguousarray(
            transform((data / name).read_bytes(), ops)[None], dtype="float32"
        )
        if list(x.shape) != shape or not np.isfinite(x).all():
            raise ValueError(f"Invalid input: {name}")
        images.append(name)
        labels.append(int(label))
        hashes.append(hashlib.sha256(x.tobytes()).hexdigest())
        arrays.append(x)
    if len(set(images)) != 100 or len(set(hashes)) != 100:
        raise ValueError("Expected 100 distinct inference inputs")
    if mode == "cinn":
        if not paddle.is_compiled_with_cinn():
            raise RuntimeError("Paddle lacks CINN support")
        print("backend: CINN", flush=True)
        model = paddle.jit.to_static(
            model,
            input_spec=[paddle.static.InputSpec(shape, "float32")],
            full_graph=True,
            backend="CINN",
        )
    cuda = paddle.device.cuda
    cuda.synchronize()
    load_peak = cuda.max_memory_allocated()
    cuda.reset_max_memory_allocated()
    cuda.reset_max_memory_reserved()
    calls = 0
    peak = {}

    def forward(index):
        nonlocal calls
        if calls == 50:
            peak.update(
                warmup_allocated_mib=cuda.max_memory_allocated() / 2**20,
                warmup_reserved_mib=cuda.max_memory_reserved() / 2**20,
            )
            cuda.reset_max_memory_allocated()
            cuda.reset_max_memory_reserved()
        tensor = paddle.to_tensor(arrays[index])
        cuda.synchronize()
        start = perf_counter_ns()
        logits = model(tensor)
        cuda.synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6
        calls += 1
        if calls in (1, 50, 150):
            print(f"forward {calls}/150, {elapsed:.4f} ms", flush=True)
        return elapsed, logits.numpy()

    with paddle.no_grad():
        warmup, times, logits = collect(forward)
    peak.update(
        timed_allocated_mib=cuda.max_memory_allocated() / 2**20,
        timed_reserved_mib=cuda.max_memory_reserved() / 2**20,
        model_load_peak_mib=load_peak / 2**20,
    )
    record = dict(
        model=model_name,
        mode=mode,
        device=device,
        paddle=paddle.__version__,
        weight=file_hash(weight),
        weight_file=Path(weight).name,
        input_shape=shape,
        image_files=images,
        labels=labels,
        inputs=hashes,
        warmup_ms=warmup,
        latency_ms=times,
        **peak,
    )
    print(json.dumps(inference_metrics(record)), flush=True)
    np.save(destination / f"{mode}.npy", logits)
    dump(destination / f"{mode}.json", record)


def run(name, worker_mode):
    device = os.environ["MV_DEVICE"].removeprefix("gpu:")
    if not device.isdigit() or os.environ.get("CUDA_VISIBLE_DEVICES") != device:
        raise ValueError(
            "MV_DEVICE and CUDA_VISIBLE_DEVICES must select the same single GPU"
        )
    _, data, root, weight = paths(name)
    destination = root / "scripts/infer_log"
    if worker_mode:
        return worker(name, worker_mode, data, weight, destination, device)
    destination.mkdir(parents=True, exist_ok=False)
    results, predictions = [], []
    for mode in ["dy", "cinn"]:
        cmd = [sys.executable, str(Path(__file__).resolve()), name, "--worker", mode]
        log = run_logged(cmd, destination / f"{mode}.log")
        if mode == "cinn":
            require_compilation(log)
        elif "Compiling subgraph with CINN backend" in log:
            raise ValueError("Dynamic baseline unexpectedly compiled")
        record = json.loads((destination / f"{mode}.json").read_text())
        inference_metrics(record)
        results.append(record)
        predictions.append(np.load(destination / f"{mode}.npy"))
    validate_pair(*results)
    metrics, _ = compare_outputs(*predictions, results[0]["labels"])
    dump(destination / "comparison.json", metrics)
    print(name, metrics, flush=True)


if __name__ == "__main__":
    sys.path.insert(
        0, str(Path("train_benchmark/image_classification").resolve(strict=True))
    )
    sys.path.insert(
        0, str(Path(os.environ["PADDLE_PDX_PADDLECLAS_PATH"]).resolve(strict=True))
    )
    from mambavision_benchmark import (
        configure_cinn,
        file_hash,
        paths,
        require_compilation,
        run_logged,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--worker", choices=("dy", "cinn"))
    args = parser.parse_args()
    run(args.model, args.worker)
