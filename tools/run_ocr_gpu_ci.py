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


"""Run only the selected OCR regressions inside the isolated GPU job."""

import asyncio
import hashlib
import importlib.util
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests


def _load_cache():
    # Resolve the sibling for both direct execution and loading by file path.
    spec = importlib.util.spec_from_file_location(
        "gpu_ci_cache", Path(__file__).with_name("gpu_ci_cache.py")
    )
    cache = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cache)
    return cache


gpu_ci_cache = _load_cache()
_CACHE_MANIFEST = Path("/ci-cache/manifest.json")

# Use the same inputs as PaddleTest. A partial response must never become a fixture.
SAMPLES = {
    "img_rot180_demo.jpg": "c5a77e031470e13878ff4f28a06ca843fd455d95c20b1b49b486681e346209ed",
    "general_ocr_001.png": "3ac37804e4e292f68c8960d553485147516cdc2e4154afeec6ca742a70e71dca",
    "general_ocr_rec_001.png": "5362ba97741413494c507237b5096ef09ed575a501c4d9e68bfeffe17528a6ad",
    "demo_paper.png": "58146179ae09e84a1a05fec88eed4587c25fe26e3456924e4e4261b90316e4e6",
    "table_recognition.jpg": "acd113bb3a89b488941ee0962776a28e45897fa2802cd306ec3bb68d9043115c",
    "seal_text_det.png": "be29cb91999450742958c62ead08f93825b92e5fa4290c063cc7991259da6c24",
    "general_formula_recognition.png": "6e323b62c91b5265ad9979303528d590b5905212937ff64884b82d9668916226",
}
MODELS = {
    "UVDoc": ("general_ocr_001.png", "doctr_img"),
    "PP-OCRv4_mobile_det": ("general_ocr_001.png", "dt_polys"),
    "PP-OCRv4_mobile_rec": ("general_ocr_rec_001.png", "rec_text"),
    "PP-DocLayoutV3": ("demo_paper.png", "boxes"),
    "PP-DocLayoutV4": ("demo_paper.png", "boxes"),
}
PIPELINES = {
    "OCR": ("general_ocr_001.png", "rec_texts"),
    "doc_preprocessor": ("img_rot180_demo.jpg", "output_img"),
    "layout_parsing": ("demo_paper.png", "parsing_res_list"),
    "PP-StructureV3": ("demo_paper.png", "parsing_res_list"),
    "table_recognition": ("table_recognition.jpg", "table_res_list"),
    "seal_recognition": ("seal_text_det.png", "seal_res_list"),
    "formula_recognition": ("general_formula_recognition.png", "formula_res_list"),
}
CASES = {**MODELS, **PIPELINES}
OCR_CONSUMERS = (
    "OCR",
    "layout_parsing",
    "PP-StructureV3",
    "table_recognition",
    "seal_recognition",
)
GROUPS = {
    "doc_preprocessor": (
        "UVDoc",
        "doc_preprocessor",
        *OCR_CONSUMERS,
        "formula_recognition",
    ),
    "ocr": ("PP-OCRv4_mobile_det", "PP-OCRv4_mobile_rec", *OCR_CONSUMERS),
    "layout": (
        "PP-DocLayoutV3",
        "PP-DocLayoutV4",
        "layout_parsing",
        "PP-StructureV3",
        # The paper sample need not contain a table. Exercise the shared
        # layout postprocessing on a dedicated table image too.
        "table_recognition",
    ),
}


def select_cases(groups):
    names = GROUPS if groups == "verify" else groups.split(",")
    selected = {case for name in names for case in GROUPS[name]}
    if groups == "verify":
        # A clean PaddleTest container runs the default pipeline in this job.
        selected.remove("PP-StructureV3")
    if (
        not selected.intersection(MODELS)
        or not selected.intersection(PIPELINES)
        or selected.difference(CASES)
    ):
        raise ValueError(f"Invalid GPU selection: {groups}")
    # Always check model contracts before loading any downstream pipelines.
    return [case for case in CASES if case in selected]


def sample(root, name):
    path = root / name
    if path.exists():
        return path
    if _CACHE_MANIFEST.is_file():
        cached = gpu_ci_cache.sample(name, SAMPLES[name])
        if cached is not None:
            return cached
    prefix = "" if name == "general_formula_recognition.png" else "imgs/"
    url = (
        f"https://paddle-model-ecology.bj.bcebos.com/paddlex/{prefix}demo_image/{name}"
    )
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=(5, 45))
            if response.status_code in (408, 429, 500, 502, 503, 504):
                raise requests.ConnectionError(f"HTTP {response.status_code}: {url}")
            response.raise_for_status()
            data = response.content
            break
        except (
            requests.ConnectionError,
            requests.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    if hashlib.sha256(data).hexdigest() != SAMPLES[name]:
        raise ValueError(f"Unexpected sample checksum: {name}")
    partial = path.with_suffix(".part")
    partial.write_bytes(data)
    partial.replace(path)
    return path


def check_result(case, result):
    if "error" in result:
        raise RuntimeError(f"{case}: {result['error']}")
    _, key = CASES[case]
    value = result[key]
    if case == "UVDoc":
        expected = result["input_img"].shape
        if value.shape != expected or len(expected) != 3 or expected[-1] != 3:
            raise ValueError(f"UVDoc expected RGB image {expected}, got {value.shape}")
    elif case == "doc_preprocessor":
        settings = result["model_settings"]
        if not (
            settings["use_doc_orientation_classify"] and settings["use_doc_unwarping"]
        ):
            raise ValueError("Document preprocessing was disabled")
        if value.shape != result["rot_img"].shape or not value.size:
            raise ValueError(f"Unexpected preprocessed image shape: {value.shape}")
    elif not len(value):
        raise ValueError(f"{case} returned empty {key}")
    if (
        case == "OCR"
        and not result["doc_preprocessor_res"]["model_settings"]["use_doc_unwarping"]
    ):
        raise ValueError("OCR skipped document unwarping")


def run_case(case, path):
    import paddle
    from paddlex import create_model, create_pipeline

    paddle.set_device("gpu:0")
    if case in MODELS:
        predictor = create_model(case, device="gpu:0")
    else:
        predictor = create_pipeline(case, device="gpu:0")
    options = {"use_doc_unwarping": True} if case == "OCR" else {}
    (result,) = predictor.predict(path, **options)
    check_result(case, result)


def split_pipelines(cases):
    # Keep the two expensive document pipelines on different devices.
    first = {"OCR", "doc_preprocessor", "PP-StructureV3"}
    if "PP-StructureV3" not in cases:
        # In verify mode PaddleTest runs PP-StructureV3 separately.
        first.update(("seal_recognition", "formula_recognition"))
    pipelines = [case for case in cases if case in PIPELINES]
    return [c for c in pipelines if c in first], [
        c for c in pipelines if c not in first
    ]


def worker_env(root, card):
    # Each process sees one logical GPU and reuses only its worker's weights.
    home = root / f"gpu{card}"
    tmp = home / "tmp"
    tmp.mkdir(parents=True)
    return dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(card),
        DEVICE_ID=str(card),
        HOME=str(home),
        TMPDIR=str(tmp),
        XDG_CACHE_HOME=str(home / ".cache"),
        PADDLE_HOME=str(home / ".paddle"),
        PADDLE_PDX_CACHE_HOME=str(home / ".paddlex"),
    )


async def run_cases(card, cases, samples, env):
    prefix = f"GPU{card}|"
    for case in cases:
        start = time.monotonic()
        print(f"{prefix}Running {case}", flush=True)
        path = samples[CASES[case][0]]
        # Keep one process per case so device memory is released between cases.
        argv = [sys.executable, __file__, "--case", case, str(path)]
        proc = await asyncio.create_subprocess_exec(
            *argv,
            env=env,
            start_new_session=os.name == "posix",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            # Download progress can contain many carriage returns before a newline.
            limit=8 * 1024 * 1024,
        )
        try:
            async for line in proc.stdout:
                print(prefix + line.decode(errors="replace").rstrip("\n"), flush=True)
            status = await proc.wait()
        except BaseException:
            # A descendant can still hold stdout after the case process exits.
            # Kill its entire session's process group before draining the pipe.
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                elif proc.returncode is None:
                    proc.kill()
            except ProcessLookupError:
                pass
            await proc.communicate()
            raise
        if status:
            print(
                f"GPU{card} exit {status if status > 0 else 128 - status}", flush=True
            )
            raise subprocess.CalledProcessError(status, argv)
        print(f"{prefix}Passed {case} in {time.monotonic() - start:.1f}s", flush=True)


async def run_parallel(root, cases):
    # Download and verify each shared fixture once before either worker reads it.
    names = dict.fromkeys(CASES[c][0] for c in cases)
    samples = {name: sample(root, name) for name in names}
    envs = [worker_env(root, card) for card in range(2)]
    if _CACHE_MANIFEST.is_file():
        for env in envs:
            gpu_ci_cache.seed(env)
    models = [case for case in cases if case in MODELS]
    await run_cases(0, models, samples, envs[0])

    async def worker(card, pipelines):
        await run_cases(card, pipelines, samples, envs[card])
        print(f"GPU{card} exit 0", flush=True)

    workers = [
        asyncio.create_task(worker(card, group))
        for card, group in enumerate(split_pipelines(cases))
    ]
    try:
        await asyncio.gather(*workers)
    except BaseException:
        # gather propagates the first failure while its sibling keeps running.
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        raise


def main(groups):
    cases = select_cases(groups)
    print("GPU cases:", ", ".join(cases), flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        if os.environ.get("DEVICE_ID") == "0,1":
            asyncio.run(run_parallel(Path(tmp), cases))
            return
        for case in cases:
            start = time.monotonic()
            print(f"Running {case}", flush=True)
            path = sample(Path(tmp), CASES[case][0])
            # Release GPU memory between cases. Never retry a failed inference.
            subprocess.run(
                [sys.executable, __file__, "--case", case, str(path)], check=True
            )
            print(f"Passed {case} in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--case":
        run_case(*sys.argv[2:])
    else:
        main(sys.argv[1])
