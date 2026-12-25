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

"""CPU-side checks and statistics for paired MambaVision runs."""

import math
import re

import numpy as np


TRAIN_LINE = re.compile(
    r"\[Train\]\[Epoch 1/1\]\[Iter: (\d+)/(\d+)\].*?\bstep_loss: ([^, ]+), "
    r"batch_cost: ([0-9.eE+-]+)s, reader_cost: ([0-9.eE+-]+), .*?"
    r"max_mem_reserved: ([0-9.]+) MB, max_mem_allocated: ([0-9.]+) MB"
)


def training_metrics(log, batch, steps=1000, warmup=50):
    matches = TRAIN_LINE.findall(log)
    if not 0 <= warmup < steps or batch <= 0:
        raise ValueError("Empty timing window or invalid batch size")
    if [(int(m[0]), int(m[1])) for m in matches] != [(i, steps) for i in range(steps)]:
        raise ValueError(
            f"Expected {steps} complete training rows in order, found {len(matches)}"
        )
    rows = []
    for i, _, value, cost, reader, reserved, allocated in matches:
        stats = list(map(float, (value, cost, reader, reserved, allocated)))
        if (
            not all(map(math.isfinite, stats))
            or min(stats[1], *stats[3:]) <= 0
            or stats[2] < 0
        ):
            raise ValueError(f"Invalid training metrics for step {i}")
        rows.append(
            dict(
                step=int(i),
                loss=stats[0],
                batch_s=stats[1],
                reader_s=stats[2],
                reserved_mib=stats[3],
                allocated_mib=stats[4],
            )
        )
    kept = rows[warmup:]
    elapsed = math.fsum(x["batch_s"] for x in kept)
    read = math.fsum(x["reader_s"] for x in kept)
    return (
        dict(
            steps=steps,
            warmup=warmup,
            timed_steps=len(kept),
            first_step_s=rows[0]["batch_s"],
            timed_s=elapsed,
            mean_ms=1000 * elapsed / len(kept),
            samples_s=batch * len(kept) / elapsed,
            reader_pct=100 * read / elapsed,
            max_allocated_mib=max(x["allocated_mib"] for x in rows),
            max_reserved_mib=max(x["reserved_mib"] for x in rows),
        ),
        rows,
    )


def inference_metrics(raw, warmup=50, timed=100):
    for key, size in (("warmup_ms", warmup), ("latency_ms", timed)):
        values = np.asarray(raw[key], dtype=np.float64)
        if (
            size <= 0
            or values.shape != (size,)
            or not np.isfinite(values).all()
            or np.any(values <= 0)
        ):
            raise ValueError(f"Missing/invalid {key} samples")
    times = np.asarray(raw["latency_ms"], dtype=np.float64)
    return dict(
        warmup=warmup,
        timed=timed,
        first_ms=raw["warmup_ms"][0],
        mean_ms=float(times.mean()),
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        samples_s=1000 / float(times.mean()),
    )


def validate_pair(dy, cinn):
    if dy["mode"] != "dy" or cinn["mode"] != "cinn":
        raise ValueError("Wrong backend tags")
    for name in ("model", "weight", "image_files", "labels", "inputs", "device"):
        if dy[name] != cinn[name]:
            raise ValueError(f"Different inference inputs or devices: {name}")


def compare_outputs(dy, cinn, labels):
    labels = np.asarray(labels)
    if (
        labels.ndim != 1
        or not len(labels)
        or labels.dtype.kind not in "iu"
        or (labels < 0).any()
        or (labels >= 1000).any()
    ):
        raise ValueError("Invalid ImageNet labels")
    for array in (dy, cinn):
        if array.shape != (len(labels), 1000) or not np.isfinite(array).all():
            raise ValueError("Expected one finite 1000-class logit vector per image")
    a, b = dy.astype("float64"), cinn.astype("float64")
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    if (norm == 0).any():
        raise ValueError("Cosine similarity is undefined for a zero vector")
    cos = np.clip((a * b).sum(axis=1) / norm, -1, 1)
    diff = np.abs(a - b)
    da, db = (np.argsort(-arr, axis=1, kind="stable")[:, :5] for arr in (a, b))
    top1 = da[:, 0] == db[:, 0]
    same_set = np.all(np.sort(da, axis=1) == np.sort(db, axis=1), axis=1)
    same_order = np.all(da == db, axis=1)
    results = dict(
        count=len(labels),
        top1_agreement=float(top1.mean()),
        top5_set_agreement=float(same_set.mean()),
        top5_order_agreement=float(same_order.mean()),
        dy_top1=float((da[:, 0] == labels).mean()),
        cinn_top1=float((db[:, 0] == labels).mean()),
        dy_top5=float((da == labels[:, None]).any(axis=1).mean()),
        cinn_top5=float((db == labels[:, None]).any(axis=1).mean()),
        logits_max_abs=float(diff.max()),
        logits_mean_abs=float(diff.mean()),
        cosine_mean=float(cos.mean()),
        cosine_min=float(cos.min()),
    )
    rows = [
        dict(
            index=i,
            label=int(labels[i]),
            dy_top5=" ".join(map(str, da[i])),
            cinn_top5=" ".join(map(str, db[i])),
            same_top1=bool(top1[i]),
            same_top5_set=bool(same_set[i]),
            same_top5_order=bool(same_order[i]),
            max_abs_diff=float(diff[i].max()),
            mean_abs_diff=float(diff[i].mean()),
            cosine=float(cos[i]),
        )
        for i in range(len(labels))
    ]
    return results, rows
