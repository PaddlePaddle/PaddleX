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

import hashlib
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests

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
OCR_CONSUMERS = ("OCR", "layout_parsing", "table_recognition", "seal_recognition")
GROUPS = {
    "uvdoc": ("UVDoc", "doc_preprocessor", *OCR_CONSUMERS, "formula_recognition"),
    "ocr": ("PP-OCRv4_mobile_det", "PP-OCRv4_mobile_rec", *OCR_CONSUMERS),
    "layout": ("PP-DocLayoutV3", "PP-DocLayoutV4", "layout_parsing", "PP-StructureV3"),
}


def select_cases(groups):
    names = GROUPS if groups == "verify" else groups.split(",")
    selected = {case for name in names for case in GROUPS[name]}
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
    elif case == "PP-StructureV3":
        from paddlex.inference.pipelines import load_pipeline_config

        # Exercise the v2 layout parser without unrelated specialist models.
        config = load_pipeline_config(case)
        config.update(
            use_table_recognition=False,
            use_formula_recognition=False,
            use_region_detection=False,
        )
        predictor = create_pipeline(config=config, device="gpu:0")
    else:
        predictor = create_pipeline(case, device="gpu:0")
    options = {"use_doc_unwarping": True} if case == "OCR" else {}
    (result,) = predictor.predict(path, **options)
    check_result(case, result)


def main(groups):
    cases = select_cases(groups)
    print("GPU cases:", ", ".join(cases), flush=True)
    with tempfile.TemporaryDirectory() as tmp:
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
