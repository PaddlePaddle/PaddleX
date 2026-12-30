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


"""Report GPU progress from the isolated container. Only Docker decides test status."""

import io
import os
import re
import subprocess
import sys
import time
from collections import Counter, deque
from pathlib import Path


WORKER_PREFIXES = ("DDP|", "GPU0|", "GPU1|")
MODEL_PHASES = ("train", "evaluate", "predict", "export")
COVERAGE_ERRORS = {
    "ERROR: incomplete distributed training barrier": "distributed phases",
    "ERROR: GPU selection mismatch": "selection",
    "ERROR: no training ran": "training",
    "ERROR: no official predictions ran": "predictions",
    "ERROR: no pipelines ran": "pipelines",
}
SUITE_MESSAGES = {
    "GPU setup: training suites skipped": "skipped",
    "GPU setup: using preinstalled training suites": "preinstalled",
}


def clean(line):
    line = re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", line)
    line = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", line)
    line = re.sub(r"(https?://)[^/\s]+@", r"\1***@", line)
    line = re.sub(r"(https?://[^\s?]+)\?\S+", r"\1?***", line)
    line = re.sub(r"\b(?:gh[pousr]_[\w-]+|github_pat_[\w-]+)", "***", line)
    # Do not confuse model settings (e.g. replace_empty_cell_token) with
    # credentials. Keep exception and configuration names for diagnosis.
    return re.sub(
        r"""(?i)(\b(?:authorization|token)|(?:password|secret|api[_-]?key|(?:hf|access|auth|github|private|refresh|bearer|security)[_-]token))(["']?\s*[:=]\s*).*""",
        r"\1\2[redacted]",
        line,
    )


def records(raw):
    """Separate LF-framed workers before interpreting progress or masking secrets."""
    with io.TextIOWrapper(
        raw, encoding="utf-8", errors="replace", newline="\n"
    ) as stream:
        prefix = None
        for part in iter(lambda: stream.readline(65536), ""):
            if prefix is None:
                prefix = (
                    part[: part.index("|") + 1]
                    if part.startswith(WORKER_PREFIXES)
                    else ""
                )
                part = part[len(prefix) :]
            for segment in part.rstrip("\n").split("\r"):
                if segment:
                    yield prefix + clean(segment)
            if part.endswith("\n"):
                prefix = None


def command(line):
    # Use only the actual shell invocation, not its echo, eval or progress bar.
    # Dataset checks and model artifact checks belong to their parent case.
    if not re.match(r"^\+{2,} timeout 30m ", line):
        return
    pipeline = re.search(r"paddlex --pipeline ([\w.-]+) ", line)
    if pipeline:
        return "Pipeline", pipeline[1], "predict"
    config = re.search(r"modules/([\w.-]+)/([\w.-]+)\.yaml ", line)
    mode = re.search(r"Global.mode=(\w+)", line)
    if config and mode:
        if mode[1] == "check_dataset":
            return "Dataset", config[1], mode[1]
        return "Model", config[2], mode[1]
    if config and "--download_dataset " in line:
        return "Dataset", config[1], "download"
    check = re.search(
        r"--check --(\w+) --output \S*/outputs/(?:gpu[01]/)?([\w.-]+)_dataset_check",
        line,
    )
    if check:
        return "Dataset", check[2], check[1]
    check = re.search(
        r"--check --(\w+) --output \S*/outputs/(?:gpu[01]/)?[\w.-]+_output/([\w.-]+)",
        line,
    )
    if check:
        return "Model", check[2], check[1]


def print_tail(tail, error):
    # Do not interpret arbitrary container output as runner commands.
    for line in ([error] if error and error not in tail else []) + list(tail):
        print("  | " + line.replace("::", ": :").replace("##[", "# #["))


class Progress:
    def __init__(self, label, *, ocr=False):
        self.label = label
        self.ocr = ocr or label == "OCR"
        self.prefix = f"[{label}] " if label + "|" in WORKER_PREFIXES else ""
        self.idle = False
        self.start = self.since = time.monotonic()
        self.end = self.first_case = self.download = None
        self.downloads = 0
        self.download_time = 0.0
        self.case = ("Setup", label)
        self.phase = "install"
        self.phase_start = None
        self.phase_times = Counter()
        self.counts = Counter()
        self.durations = Counter()
        self.tail = deque(maxlen=80)
        self.rows = []
        self.first_error = ""
        self.retries = self.failures = 0
        self.complete = False

    def finish_case(self, status):
        kind, name = self.case
        elapsed = (self.end or time.monotonic()) - self.since
        if self.prefix and kind == "Setup" and status == "PASS":
            return
        self.durations[kind] += elapsed
        self.counts[kind, status] += 1
        attempts = f" · {self.failures} failed attempts" if self.failures else ""
        row = f"{status} {kind} / {name} · {elapsed:.1f}s{attempts}"
        print(self.prefix + row, flush=True)
        if len(self.rows) < 500:
            self.rows.append(row)
        if self.failures:
            self.retries += self.failures - (status == "FAIL")
        self.failures = 0
        self.first_error = ""

    def stop_phase(self):
        # Measure actual model commands, including failed attempts. Sleep
        # between retries and the artifact checks stay in the case total.
        if self.phase_start is not None:
            self.phase_times[self.phase] += (
                self.end or time.monotonic()
            ) - self.phase_start
            self.phase_start = None

    def feed(self, line):
        if not line.strip():
            return
        self.tail.append(line[:800])
        if line == "GPU worker idle":
            self.idle = True
        event = command(line)
        target = self.ocr and re.fullmatch(r"Running ([\w.-]+)", line)
        if target:
            event = ("OCR", target[1], "predict")
        if line in COVERAGE_ERRORS:
            event = ("Coverage", COVERAGE_ERRORS[line], "check")
        # Measure completed BOS model transfers only. Inputs and extraction
        # are part of case time, but not part of download time.
        if line.startswith("Connecting to "):
            model = re.fullmatch(
                r"Connecting to https://[^/]+/paddlex/official_inference_model/[^/]+/([^/ ]+\.tar) \.\.\.",
                line,
            )
            self.download = (model[1], time.monotonic()) if model else None
        elif self.download and line == "Extracting " + self.download[0]:
            self.downloads += 1
            self.download_time += time.monotonic() - self.download[1]
            self.download = None
        if event:
            self.stop_phase()
            if event[0] == "Model":
                if event[2] in MODEL_PHASES:
                    self.phase_start = time.monotonic()
                if self.label == "DDP":
                    # The worker will finish the rest of this model later.
                    event = ("DDP stages", event[1], event[2])
            self.download = None
            if self.first_case is None:
                self.first_case = time.monotonic()
            if self.case != event[:2]:
                # PaddleTest is sequential and stops on exhausted retries.
                self.finish_case(
                    "PASS" if self.complete or self.case[0] == "Setup" else "UNKNOWN"
                )
                self.case = event[:2]
                self.since = time.monotonic()
                print(
                    f"{self.prefix}Running {self.case[0]} / {self.case[1]}", flush=True
                )
            if self.phase != event[2]:
                self.first_error = ""
            self.phase = event[2]
            self.complete = False
        elif self.case[0] == "OCR":
            if line.startswith(f"Passed {self.case[1]} in "):
                self.complete = True
        elif self.case[0] != "Setup":
            result = re.fullmatch(r"\++ last_status=(\d+)", line)
            if result:
                self.stop_phase()
                self.complete = int(result[1]) == 0
                if not self.complete:
                    self.failures += 1
                    print(
                        f"{self.prefix}Attempt failed: {self.case[1]} / {self.phase} (exit {result[1]})",
                        flush=True,
                    )
        if not self.first_error and re.match(
            r"^(?:[\w.]*Error|[\w.]*Exception|ERROR|FATAL):", line
        ):
            self.first_error = line[:500]

    def finish(self, status, summary):
        if self.idle and status == 0 and self.first_case is None:
            print(self.prefix + "Idle", flush=True)
            print(f"### {self.label} · exit 0 · idle\n", file=summary)
            return
        self.stop_phase()
        error = self.first_error
        failed = " / ".join((*self.case, self.phase))
        self.finish_case("FAIL" if status else "PASS" if self.complete else "UNKNOWN")
        result = "incomplete" if status is None else f"exit {status}"
        print(
            f"### {self.label} · {result} · {(self.end or time.monotonic()) - self.start:.0f}s\n",
            file=summary,
        )
        if self.phase_times:
            timings = "Model commands · " + " · ".join(
                f"{mode} {self.phase_times[mode]:.1f}s"
                for mode in MODEL_PHASES
                if mode in self.phase_times
            )
            print(self.prefix + timings, flush=True)
            print(timings + "\n", file=summary)
        if self.downloads:
            print(
                f"Case times include {self.download_time:.1f}s for {self.downloads} "
                "observed BOS model downloads.\n",
                file=summary,
            )
        if status:
            print(f"**Failed** — {failed}\n", file=summary)
            if error:
                print(f"    {error}\n", file=summary)
            print(f"::error::{self.label} exited with {status} during {failed}")
            print_tail(self.tail, error)
        if not (self.durations.keys() - {"Setup"}):
            print("No test cases recognized. Check the diagnostic log.\n", file=summary)
            print("::warning::No GPU test cases recognized. Check the diagnostic log.")
        print(
            "| Stage | Passed | Failed | Unknown | Time |\n|---|---:|---:|---:|---:|",
            file=summary,
        )
        for kind, duration in self.durations.items():
            counts = " | ".join(
                str(self.counts[kind, key]) for key in ("PASS", "FAIL", "UNKNOWN")
            )
            print(f"| {kind} | {counts} | {duration:.0f}s |", file=summary)
        print(
            f"\nRetries: {self.retries}\n\n<details><summary>Case timings</summary>\n",
            file=summary,
        )
        for row in self.rows:
            print(f"    {row}", file=summary)
        print("\n</details>\n", file=summary)


class ContainerReport:
    """Keep independent case and error state when two workers interleave."""

    def __init__(self, label):
        self.setup = Progress(label)
        self.gpus = {}
        self.exits = {}
        self.stages = {}
        self.suite_status = None
        self.selection = {}

    def setup_timings(self):
        # Use PaddleTest's shell trace. Count retries in the original phase.
        stages = self.stages
        parts = []
        for name, end in (
            ("Paddle", "PaddleX"),
            ("PaddleX", "Training suites"),
            ("Training suites", "Freeze"),
        ):
            if name in stages and end in stages:
                if name == "Training suites" and self.suite_status:
                    parts.append(f"{name} {self.suite_status}")
                else:
                    parts.append(f"{name} {stages[end] - stages[name]:.1f}s")
        workers = self.gpus.values() if self.gpus else (self.setup,)
        starts = [p.first_case for p in workers if p.first_case is not None]
        if starts:
            parts.append(f"First case after {min(starts) - self.setup.start:.1f}s")
        return " · ".join(parts)

    def worker(self, key):
        if key not in self.gpus:
            self.gpus[key] = Progress(key, ocr=self.setup.ocr)
        return self.gpus[key]

    def feed(self, line):
        if line.startswith(WORKER_PREFIXES):
            key, _, payload = line.partition("|")
            self.worker(key).feed(payload)
            return
        end = re.fullmatch(r"(DDP|GPU[01]) exit ([0-9]{1,3})", line)
        if end:
            self.exits[end[1]] = int(end[2])
            self.worker(end[1]).end = time.monotonic()
            print(line, flush=True)
            return
        if line in (
            "GPU selection unavailable in PaddleTest. Keeping the original scope.",
            "GPU scope: distributed training regression",
            "GPU scope: representative DDP then two single-GPU workers",
            "GPU scope: two single-GPU workers",
        ):
            print(line, flush=True)
        if not self.gpus and self.setup.label == "PaddleTest":
            selected = re.fullmatch(
                r"GPU (modules|pipelines|DDP models): ([A-Za-z0-9_.,-]{1,400})", line
            )
            if selected and selected[1] not in self.selection:
                self.selection[selected[1]] = selected[2]
                print(line, flush=True)
            if line == "+ pip uninstall paddlepaddle -y":
                self.stages.setdefault("Paddle", time.monotonic())
            elif line.startswith(
                ("+ eval pip install -e ", "+ eval pip install --no-deps -e ")
            ):
                self.stages.setdefault("PaddleX", time.monotonic())
            elif line.startswith("+ eval paddlex --install "):
                self.stages.setdefault("Training suites", time.monotonic())
            elif line in SUITE_MESSAGES:
                self.stages.setdefault("Training suites", time.monotonic())
                self.suite_status = SUITE_MESSAGES[line]
            elif line == "+ pip freeze":
                self.stages.setdefault("Freeze", time.monotonic())
        self.setup.feed(line)

    def finish(self, status, summary):
        for kind, names in self.selection.items():
            print(f"Selected {kind} — `{names}`\n", file=summary)
        if self.gpus:
            setup = min(p.start for p in self.gpus.values()) - self.setup.start
            print(
                f"### {self.setup.label} · exit {status} · shared setup {setup:.0f}s\n",
                file=summary,
            )
        else:
            # Distributed training stays in the parent process.
            self.setup.finish(status, summary)
        timings = self.setup_timings()
        if timings:
            print(timings, flush=True)
            print(timings + "\n", file=summary)
        if not self.gpus:
            return
        missing = ({"GPU0", "GPU1"} | self.gpus.keys()) - self.exits.keys()
        # A failed worker can stop its peer or fail before that peer starts.
        # Keep the container diagnostics for failures with no worker output.
        reported_failure = any(
            code and self.gpus[key].tail for key, code in self.exits.items()
        )
        if missing and not reported_failure:
            print(f"::warning::No exit status for {', '.join(sorted(missing))}.")
        if status and not reported_failure:
            print("**Container failed** — see the runner output.\n", file=summary)
            print(f"::error::{self.setup.label} container exited with {status}")
            print_tail(self.setup.tail, self.setup.first_error)
        for key in sorted(self.gpus, key=lambda k: not self.exits.get(k)):
            progress = self.gpus[key]
            if key in missing:
                print(f"[{key}] Incomplete")
                if not reported_failure or progress.first_error:
                    print_tail(progress.tail, progress.first_error)
            # None preserves completed cases and marks an interrupted case UNKNOWN.
            progress.finish(self.exits.get(key), summary)


def main(args):
    label = "OCR" if os.environ.get("OCR_CASES") else "PaddleTest"
    progress = ContainerReport(label)
    print(f"Preparing {label} environment", flush=True)
    path = Path(os.environ["RUNNER_TEMP"]) / f"gpu-{label}.log"
    with path.open("w", encoding="utf-8") as log, subprocess.Popen(
        ["docker", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as proc:
        size = 0
        for line in records(proc.stdout):
            if size < 128 * 1024 * 1024:
                print(line, file=log)
                size += len(line.encode()) + 1
                if size >= 128 * 1024 * 1024:
                    print("[diagnostic log truncated]", file=log)
            progress.feed(line)
        status = proc.wait()
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
        progress.finish(status, summary)
    return status if status >= 0 else 128 - status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
