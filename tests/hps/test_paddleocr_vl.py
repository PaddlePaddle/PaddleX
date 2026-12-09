# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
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

import ast
import json
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Tuple
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "deploy/hps/sdk/pipelines/PaddleOCR-VL-1.8/server"


@pytest.mark.parametrize(
    "height,width,expected",
    [(2000, 1000, (1080, 540)), (1000, 2000, (960, 1920)), (20, 30, (20, 30))],
)
def test_hps_image_respects_rectangular_limits(height, width, expected):
    path = (
        ROOT
        / "deploy/hps/server_env/paddlex-hps-server/src/paddlex_hps_server/app_common.py"
    )
    function = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "postprocess_image"
    )
    scope = dict(
        os=os,
        cv2=cv2,
        np=np,
        Optional=Optional,
        Tuple=Tuple,
        Storage=object,
        utils=SimpleNamespace(
            image_array_to_bytes=lambda image, ext: image.shape[:2],
            base64_encode=lambda value: value,
        ),
    )
    # Run the image helper without importing the serving runtime.
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope
    )
    assert (
        scope["postprocess_image"](
            np.zeros((height, width, 3), dtype=np.uint8),
            "log",
            "page.jpg",
            max_img_size=(1080, 1920),
        )
        == expected
    )


def test_bls_detector_batches_and_preserves_per_class_options(monkeypatch):
    class Tensor(SimpleNamespace):
        def __init__(self, name, data):
            super().__init__(name=name, data=data)

        def as_numpy(self):
            return self.data

    backend = SimpleNamespace(
        Tensor=Tensor,
        get_input_tensor_by_name=lambda request, name: request[name],
        InferenceResponse=lambda output_tensors: output_tensors[0],
    )
    monkeypatch.setitem(sys.modules, "triton_python_backend_utils", backend)
    monkeypatch.setitem(
        sys.modules,
        "paddlex.inference.common.batch_sampler",
        SimpleNamespace(ImageBatchSampler=Mock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "paddlex.inference.models.object_detection.result",
        SimpleNamespace(DetResult=dict),
    )
    monkeypatch.setitem(sys.modules, "paddlex.inference", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "paddlex.inference.models", SimpleNamespace())
    sys.modules["paddlex.inference"].load_pipeline_config = Mock()
    sys.modules["paddlex.inference.models"].create_predictor = Mock()
    monkeypatch.setitem(
        sys.modules,
        "paddlex.inference.pipelines.paddleocr_vl.pipeline",
        SimpleNamespace(_layout_detection_options=Mock()),
    )
    monkeypatch.setitem(sys.modules, "paddlex_hps_server", SimpleNamespace(env=Mock()))

    layout = runpy.run_path(str(SERVER / "shared_mods/paddleocr_vl_hps_layout.py"))
    monkeypatch.setitem(
        sys.modules, "paddleocr_vl_hps_layout", SimpleNamespace(**layout)
    )
    namespace = runpy.run_path(
        str(SERVER / "profiles/a800/model_repo/layout-detector/1/model.py")
    )
    model = namespace["TritonPythonModel"]()
    model.predictor = Mock(
        side_effect=lambda images, **options: (
            {"boxes": [], "page_id": np.int64(image[0, 0, 0])} for image in images
        )
    )

    def request(values, thresholds):
        images = np.array([np.full((2, 3, 3), x, dtype=np.uint8) for x in values])
        options = [
            [layout["encode_layout_options"]({"threshold": {3: value, "4": 0.5}})]
            for value in thresholds
        ]
        return {
            "IMAGE": Tensor("IMAGE", images),
            "OPTIONS": Tensor("OPTIONS", np.array(options)),
        }

    output = model.execute([request([1, 2], [0.3, 0.7]), request([4], [0.3])])
    assert [
        [json.loads(row[0])["page_id"] for row in tensor.data] for tensor in output
    ] == [
        [1, 2],
        [4],
    ]
    assert [call.kwargs["threshold"] for call in model.predictor.call_args_list] == [
        {3: 0.3, "4": 0.5},
        {3: 0.7, "4": 0.5},
    ]
    assert [len(call.args[0]) for call in model.predictor.call_args_list] == [2, 1]
