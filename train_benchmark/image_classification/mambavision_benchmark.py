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

"""Run one PaddleX MambaVision case. Invoke from the PaddleX repository root."""

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import yaml


def configure_cinn():
    # Avoid very large scan fusions on Paddle 3.4. Allow tuning on other targets.
    os.environ.setdefault("FLAGS_deny_cinn_ops", "concat;slice;split;split_with_num")
    os.environ.setdefault("GLOG_minloglevel", "0")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_compilation(log):
    if "Compiling subgraph with CINN backend" not in log:
        raise ValueError(
            "No CINN compilation trace. Check Paddle build and compiler logs."
        )


def training_losses(log, steps, cinn):
    """Do not accept a fallback to plain dy2static, averaged loss or missing steps."""
    if cinn:
        require_compilation(log)
        if "backend: CINN" not in log or "fall back to dy2static" in log:
            raise ValueError("PaddleClas did not select the CINN backend")
    elif any(
        marker in log
        for marker in (
            "Compiling subgraph with CINN backend",
            "backend: CINN",
            "Successfully to apply @to_static",
        )
    ):
        raise ValueError("Unexpected static execution in the dynamic baseline")
    rows = re.findall(
        r"\[Train\]\[Epoch 1/1\]\[Iter: (\d+)/(\d+)\].*?\bstep_loss: ([^,\s]+)", log
    )
    if [(int(i), int(n)) for i, n, _ in rows] != [(i, steps) for i in range(steps)]:
        raise ValueError(
            f"Expected {steps} consecutive step_loss values, got {len(rows)}. "
            "Apply the PaddleClas step-loss patch in tests/cinn/README.md and set log_interval=1."
        )
    values = [float(value) for _, _, value in rows]
    if not all(map(math.isfinite, values)):
        raise ValueError("Training produced a non-finite loss")
    return values


def compare_training(dy, cinn):
    for key in ("model", "input", "weight", "batch_size", "seed"):
        if dy[key] != cinn[key]:
            raise ValueError(f"Training inputs differ: {key}")
    if not dy["loss"] or len(dy["loss"]) != len(cinn["loss"]):
        raise ValueError("Training step counts differ or are empty")
    diff = [abs(x - y) for x, y in zip(dy["loss"], cinn["loss"])]
    return {
        "steps": len(diff),
        "max_abs_diff": max(diff),
        "mean_abs_diff": sum(diff) / len(diff),
    }


def run_logged(cmd, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    print(shlex.join(cmd), flush=True)
    with log.open("x") as stream:
        print(shlex.join(cmd), file=stream, flush=True)
        for name in (
            "FLAGS_deny_cinn_ops",
            "FLAGS_cinn_parallel_compile_thread",
            "CUDA_VISIBLE_DEVICES",
        ):
            if name in os.environ:
                print(f"{name}={os.environ[name]}", file=stream, flush=True)
        result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
    text = log.read_text(errors="replace")
    if result.returncode:
        print(text[-3500:], file=sys.stderr)
        raise SystemExit(f"Exit {result.returncode}, see {log}")
    return text


def output_dir(model):
    if not model.startswith("MambaVision_") or Path(model).name != model:
        raise ValueError(f"Invalid MambaVision model name: {model}")
    return Path(os.getenv("MV_OUTPUT", "output/mambavision")).resolve() / model


def paths(model):
    entry = Path("paddlex/configs/modules/image_classification") / f"{model}.yaml"
    module = yaml.safe_load(entry.read_text())
    data = Path(os.getenv("MV_DATASET", module["Global"]["dataset_dir"])).resolve()
    output = output_dir(model)
    weight = module["Train"]["pretrain_weight_path"]
    if os.getenv("MV_WEIGHTS_DIR"):
        path = Path(os.environ["MV_WEIGHTS_DIR"]) / Path(weight).name
        weight = str(path.resolve(strict=True))
    elif weight.startswith(("https://", "http://")):
        from paddle.utils.download import get_weights_path_from_url

        weight = get_weights_path_from_url(weight)
    return entry, data, output, weight


def train(args):
    root = output_dir(args.model)
    cinn = args.mode == "dynamicTostatic"
    tag = "cinn" if cinn else "dy"
    if cinn:
        configure_cinn()
    logs = root / "scripts/train_log"
    summary = logs / f"{tag}.json"
    archived_log = logs / f"{tag}.log"
    comparison = logs / "comparison.json"
    work = root / "train" / tag
    # A case may be launched directly, without the paired shell runner.
    for target in (work, args.log, archived_log, summary, comparison):
        if os.path.lexists(target):
            raise FileExistsError(
                f"Refusing to overwrite {target}. Choose a fresh output directory."
            )

    entry, data, _, weight = paths(args.model)
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / "tests/cinn/mambavision")
    )
    from weights import ASSETS, verify

    weight_hash = verify(Path(weight), ASSETS["models"][args.model])
    steps = int(os.getenv("MV_STEPS", "50"))
    batch = args.batch_size
    if steps < 1 or batch < 1:
        raise ValueError("MV_STEPS and batch size must be positive")
    seed = 1234
    base = Path("paddlex/repo_apis/PaddleClas_api/configs") / entry.name
    cfg = yaml.safe_load(base.read_text())
    cfg["Global"].update(
        iter_per_epoch=steps,
        print_step_loss=True,
        to_static=cinn,
        use_cinn=cinn,
        seed=seed,
    )
    cfg["DataLoader"]["Train"]["sampler"]["drop_last"] = True
    basic = work / "benchmark.yaml"
    options = {
        "Global.mode": "train",
        "Global.model": args.model,
        "Global.device": os.getenv("MV_DEVICE", "gpu:0"),
        "Global.output": work,
        "Global.dataset_dir": data,
        "Train.basic_config_path": basic,
        "Train.pretrain_weight_path": weight,
        "Train.batch_size": batch,
        "Train.epochs_iters": 1,
        "Train.log_interval": 1,
        "Train.save_interval": 2,
        "Train.num_classes": 1000,
        "Train.uniform_output_enabled": False,
        "Train.dy2st": cinn,
        "Train.use_cinn": cinn,
        "Benchmark.shuffle": False,
        "Benchmark.do_eval": False,
        "Benchmark.seed": seed,
        "Benchmark.num_workers": 0,
        "Benchmark.print_mem_info": True,
        "Benchmark.shared_memory": False,
        "Benchmark.dali": False,
    }
    cmd = [sys.executable, "main.py", "-c", str(entry)]
    for key, value in options.items():
        cmd.extend(["-o", f"{key}={value}"])
    with (data / "train.txt").open("rb") as stream:
        records = list(itertools.islice(stream, batch * steps))
    if len(records) < batch * steps:
        raise ValueError(
            "Not enough training images. Reduce MV_STEPS or MV_BATCH_SIZE."
        )
    work.mkdir(parents=True, exist_ok=False)
    logs.mkdir(parents=True, exist_ok=True)
    basic.write_text(yaml.safe_dump(cfg, sort_keys=False))
    text = run_logged(cmd, args.log)
    losses = training_losses(text, steps, cinn)
    with args.log.open("rb") as source, archived_log.open("xb") as target:
        shutil.copyfileobj(source, target)
    record = {
        "model": args.model,
        "batch_size": batch,
        "seed": seed,
        "weight": weight_hash,
        "weight_file": Path(weight).name,
        "input": hashlib.sha256(b"".join(records)).hexdigest(),
        "FLAGS_deny_cinn_ops": os.getenv("FLAGS_deny_cinn_ops", ""),
        "loss": losses,
    }
    with summary.open("x") as stream:
        print(json.dumps(record, indent=2), file=stream)
    print(f"{args.model} {tag}: {steps} steps, first={losses[0]}, last={losses[-1]}")
    if all((logs / f"{mode}.json").exists() for mode in ("dy", "cinn")):
        result = compare_training(
            *(
                json.loads((logs / f"{mode}.json").read_text())
                for mode in ("dy", "cinn")
            )
        )
        with comparison.open("x") as stream:
            print(json.dumps(result, indent=2), file=stream)
        print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("mode", choices=("dynamic", "dynamicTostatic"))
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--log", type=Path, required=True)
    train(parser.parse_args())
