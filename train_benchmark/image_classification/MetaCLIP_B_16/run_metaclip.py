"""Run the MetaCLIP B/16 PaddleX benchmark and deployment checks."""

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

CONFIG = "paddlex/configs/modules/image_classification/MetaCLIP_B_16.yaml"


def options(args, basic):
    device = "cpu" if args.gpu is None else f"gpu:{args.gpu}"
    if args.mode == "predict":
        # Predict uses the index visible within the masked process.
        device = "gpu:0"
    values = {
        "Global.mode": "train" if args.mode in ("dynamic", "cinn") else args.mode,
        "Global.device": device,
        "Global.output": args.output / "output",
    }
    if args.dataset:
        values["Global.dataset_dir"] = args.dataset
    if args.mode in ("dynamic", "cinn"):
        values.update({
            "Train.num_classes": 10, "Train.batch_size": 4,
            "Train.epochs_iters": 1, "Train.warmup_steps": 0,
            "Train.pretrain_weight_path": args.weight, "Train.dy2st": str(args.mode == "cinn"),
            "Train.amp": "OFF", "Train.log_interval": 1, "Train.uniform_output_enabled": "False",
            "Benchmark.do_eval": "False", "Benchmark.seed": 1234, "Benchmark.num_workers": 0,
        })
    elif args.mode in ("evaluate", "export"):
        prefix = args.mode.capitalize()
        values[f"{prefix}.basic_config_path"] = basic
        values[f"{prefix}.weight_path"] = args.weight
    else:
        values.update({
            "Predict.model_dir": args.model, "Predict.input": args.image,
            "Predict.batch_size": 1, "Predict.kernel_option.enable_new_ir": "True",
            "Predict.kernel_option.enable_cinn": str(args.enable_cinn),
        })
    cmd = [sys.executable, "-u", "main.py", "-c", CONFIG]
    for key, value in values.items():
        cmd.extend(["-o", f"{key}={value}"])
    return cmd


def write_config(args, basic):
    import yaml

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if cfg["Arch"]["name"] != "MetaCLIP_B_16" or cfg["Arch"]["class_num"] != 10:
        raise ValueError("Expected the generated 10-class MetaCLIP training config")
    cfg["Global"].update(to_static=False, log_ranks="0", checkpoints=None,
                         output_dir=str(args.output / "output"), use_visualdl=False)
    cfg.pop("AMP", None)
    cfg["DataLoader"]["Eval"]["sampler"].update(
        batch_size=32, drop_last=False, shuffle=False
    )
    basic.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def checked_log(args, log):
    if re.search(r"corrupted size|invalid chunk size|double free|malloc_consolidate", log, re.I):
        raise ValueError("Allocator error in console.log")
    if args.mode in ("dynamic", "cinn"):
        rows = re.findall(r"^RAW_STEP step=(\d+) loss=(\S+)", log, re.M)
        marker = "SMOKE_FLAGS: 1 to_static: True" if args.mode == "cinn" else (
            "SMOKE_FLAGS: None to_static: False"
        )
        if marker not in log or ("Compiling subgraph with CINN backend" in log) != (args.mode == "cinn"):
            raise ValueError("Training backend does not match requested mode")
        if [int(step) for step, _ in rows] != list(range(1, 501)) or not all(
            math.isfinite(float(loss)) for _, loss in rows
        ):
            raise ValueError("Expected 500 consecutive finite RAW_STEP records")
        if not (args.output / "output/latest.pdparams").stat().st_size:
            raise ValueError("Missing trained weights")
        name = "dy.log" if args.mode == "dynamic" else "cinn.log"
        (args.output / name).write_text(
            "".join(f"RAW_STEP step={i} loss={loss}\n" for i, loss in rows), encoding="ascii"
        )
        print("LOSS_400_500_MEAN", math.fsum(float(loss) for _, loss in rows[399:]) / 101)
    elif args.mode == "evaluate":
        lines = re.findall(r"\[Eval\]\[Epoch 0\]\[Avg\].*top1:.*top5:.*", log)
        if not lines:
            raise ValueError("Missing Top-1 and Top-5")
        print(lines[-1])
    elif args.mode == "export":
        for ext in ("json", "pdiparams", "yml"):
            if not (args.output / f"output/inference.{ext}").stat().st_size:
                raise ValueError(f"Missing export artifact: inference.{ext}")
    elif "'class_ids':" not in log:
        raise ValueError("Missing classification output")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dynamic", "cinn", "evaluate", "export", "predict"))
    for field in ("paddlex", "output", "dataset", "weight", "config", "model", "image"):
        parser.add_argument(f"--{field}", type=lambda s: Path(s).resolve(),
                            required=field in ("paddlex", "output"))
    parser.add_argument("--gpu", type=int, help="Physical NVIDIA GPU index")
    parser.add_argument("--enable-cinn", action="store_true", help="Predict only")
    parser.add_argument("--print-command", action="store_true", help="Do not run or create files")
    args = parser.parse_args()
    mode = args.mode
    train = mode in ("dynamic", "cinn")
    if mode != "export" and (args.gpu is None or args.gpu < 0):
        parser.error("Supply a nonnegative --gpu for this mode")
    if args.enable_cinn and mode != "predict":
        parser.error("--enable-cinn applies to predict only")
    required = {
        "dynamic": ("dataset", "weight"), "cinn": ("dataset", "weight"),
        "evaluate": ("dataset", "weight", "config"), "export": ("weight", "config"),
        "predict": ("model", "image"),
    }
    for field in required[mode]:
        if not getattr(args, field):
            parser.error(f"{mode} requires --{field}")
    if not (args.paddlex / "main.py").is_file() or not (args.paddlex / CONFIG).is_file():
        parser.error("PaddleX checkout or MetaCLIP entry config is missing")
    for field in ("weight", "config", "image"):
        path = getattr(args, field)
        if path and not path.is_file():
            parser.error(f"File not found: {path}")
    if train or mode == "evaluate":
        name, count = ("train.txt", 2000) if train else ("val.txt", 10000)
        listing = args.dataset / name
        if not listing.is_file() or len(listing.read_text().splitlines()) != count:
            parser.error(f"{listing} must list exactly {count} images")
        if not (args.dataset / "label.txt").is_file():
            parser.error("Missing label.txt")
    if mode == "predict":
        for name in ("inference.json", "inference.pdiparams", "inference.yml"):
            if not (args.model / name).is_file():
                parser.error(f"Missing inference file: {name}")
    basic = args.output / "eval_export_config.yaml"
    cmd = options(args, basic)
    print(json.dumps(cmd), flush=True)
    if args.print_command:
        return
    args.output.mkdir(parents=True, exist_ok=False)
    if mode in ("evaluate", "export"):
        write_config(args, basic)
    env = os.environ.copy()
    for key in ("FLAGS_use_cinn", "FLAGS_prim_enable_dynamic", "GLOG_vmodule",
                "GLOG_v", "INFER_BENCHMARK", "PADDLE_PDX_DEBUG", "METACLIP_SMOKE_LOG"):
        env.pop(key, None)
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",
               CUDA_VISIBLE_DEVICES="" if args.gpu is None else str(args.gpu),
               FLAGS_json_format_model="1", FLAGS_enable_pir_api="1",
               PADDLE_PDX_DISABLE_DEVICE_FALLBACK="1", PADDLE_PDX_DRY_RUN="0",
               PADDLE_PDX_EAGER_INIT="1", PADDLE_PDX_DISABLE_CINN_MODEL_WL="0",
               NVIDIA_TF32_OVERRIDE="0")
    if train:
        env["METACLIP_SMOKE_LOG"] = "1"
    log = args.output / "console.log"
    with log.open("w", encoding="utf-8") as stream:
        rc = subprocess.run(cmd, cwd=args.paddlex, env=env, stdout=stream,
                            stderr=subprocess.STDOUT).returncode
    (args.output / "exit.json").write_text(json.dumps({"returncode": rc}), encoding="ascii")
    if rc:
        raise SystemExit(f"{mode} failed with {rc}; see {log}")
    checked_log(args, log.read_text(encoding="utf-8", errors="replace"))
    print("METACLIP_OK", mode, args.output)


if __name__ == "__main__":
    main()
