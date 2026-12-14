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
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Tuple
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import ImageFont

ROOT = Path(__file__).resolve().parents[2]
SDK = ROOT / "deploy/hps/sdk"
SERVER = SDK / "pipelines/PaddleOCR-VL/server"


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


def test_vl_sdks_package_shared_split_layout_profile(tmp_path):
    versions = (
        "PaddleOCR-VL",
        "PaddleOCR-VL-1.5",
        "PaddleOCR-VL-1.6",
        "PaddleOCR-VL-1.8",
    )
    shutil.copytree(SDK / "pipelines", tmp_path / "pipelines")
    shutil.copytree(SDK / "common", tmp_path / "common")
    shutil.copyfile(
        ROOT / "paddlex/inference/serving/name_mappings.py",
        tmp_path / "_name_mappings.py",
    )
    subprocess.run(
        [sys.executable, str(SDK / "scripts/assemble.py"), "--no-client", *versions],
        cwd=tmp_path,
        check=True,
    )
    for version in versions:
        name = f"paddlex_hps_{version}_sdk"
        with tarfile.open(tmp_path / "output" / f"{name}.tar.gz") as archive:
            files = set(archive.getnames())
        server = f"{name}/server"
        profile = f"{server}/profiles/split-layout/model_repo"
        assert f"{server}/shared_mods/paddleocr_vl_hps_layout.py" in files
        assert f"{profile}/layout-detector/1/model.py" in files
        assert f"{profile}/layout-detector/config.pbtxt" in files
        assert f"{profile}/layout-parsing/config.pbtxt" in files
        assert (f"{server}/profiles/a800/vllm_config.yaml" in files) == (
            version == "PaddleOCR-VL-1.8"
        )
        assert f"{server}/model_repo/layout-detector/1/model.py" not in files


@pytest.fixture
def bls_detector(monkeypatch):
    class Tensor(SimpleNamespace):
        def __init__(self, name, data):
            super().__init__(name=name, data=data)

        def as_numpy(self):
            return self.data

    backend = SimpleNamespace(
        Tensor=Tensor,
        get_input_tensor_by_name=lambda request, name: request[name],
        InferenceResponse=lambda output_tensors, error=None: SimpleNamespace(
            output_tensors=output_tensors, error=error
        ),
        TritonError=RuntimeError,
    )
    monkeypatch.setitem(sys.modules, "triton_python_backend_utils", backend)
    monkeypatch.setitem(
        sys.modules,
        "paddlex.inference.common.batch_sampler",
        SimpleNamespace(ImageBatchSampler=Mock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "paddlex.inference.models.layout_analysis.result",
        SimpleNamespace(LayoutAnalysisResult=dict),
    )
    monkeypatch.setitem(sys.modules, "paddlex.inference", SimpleNamespace())
    layout_config = {"model_name": "PP-DocLayoutV4", "engine": "paddle_static"}
    pipeline_config = {"SubModules": {"LayoutDetection": layout_config}}
    create_pipeline = Mock()
    sys.modules["paddlex.inference"].load_pipeline_config = Mock(
        return_value=pipeline_config
    )
    sys.modules["paddlex.inference"].create_pipeline = create_pipeline
    monkeypatch.setitem(
        sys.modules,
        "paddlex.inference.pipelines.paddleocr_vl.pipeline",
        SimpleNamespace(
            _layout_detection_options=Mock(return_value={"threshold": 0.5})
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "paddlex_hps_server",
        SimpleNamespace(
            env=SimpleNamespace(PIPELINE_CONFIG_PATH="pipeline.yaml", USE_HPIP="0")
        ),
    )

    layout = runpy.run_path(str(SERVER / "shared_mods/paddleocr_vl_hps_layout.py"))
    monkeypatch.setitem(
        sys.modules, "paddleocr_vl_hps_layout", SimpleNamespace(**layout)
    )
    namespace = runpy.run_path(
        str(SERVER / "profiles/split-layout/model_repo/layout-detector/1/model.py")
    )
    model = namespace["TritonPythonModel"]()
    model.initialize({"model_instance_device_id": "2"})
    create_pipeline.assert_called_once_with(
        config=pipeline_config, device="gpu:2", use_hpip=False, initial_predictor=False
    )
    create_pipeline.return_value.create_model.assert_called_once_with(
        layout_config, threshold=0.5
    )
    model.predictor.side_effect = lambda images, **options: (
        {"boxes": [], "page_id": np.int64(image[0, 0, 0])} for image in images
    )

    def request(values, options):
        images = np.array([np.full((2, 3, 3), x, dtype=np.uint8) for x in values])
        encoded_options = [
            [
                (
                    value
                    if isinstance(value, bytes)
                    else layout["encode_layout_options"](value)
                )
            ]
            for value in options
        ]
        return {
            "IMAGE": Tensor("IMAGE", images),
            "OPTIONS": Tensor("OPTIONS", np.array(encoded_options, dtype=object)),
        }

    return model, request


def _response_pages(response):
    return [json.loads(row[0])["page_id"] for row in response.output_tensors[0].data]


def test_bls_detector_batches_equivalent_per_class_options(bls_detector):
    model, request = bls_detector
    first = {"threshold": {3: 0.3, "3": 0.5}}
    second = {"threshold": {3: 0.7, "3": 0.5}}
    reordered = {"threshold": {"3": 0.5, 3: 0.3}}
    outputs = model.execute(
        [request([1, 2], [first, second]), request([4], [reordered])]
    )
    assert [_response_pages(response) for response in outputs] == [
        [1, 2],
        [4],
    ]
    assert [call.kwargs["threshold"] for call in model.predictor.call_args_list] == [
        first["threshold"],
        second["threshold"],
    ]
    assert [len(call.args[0]) for call in model.predictor.call_args_list] == [2, 1]


@pytest.mark.parametrize(
    "error_args,expected_error",
    [(("invalid page",), "invalid page"), ((), "ValueError")],
)
def test_bls_detector_isolates_failed_requests(
    bls_detector, error_args, expected_error
):
    model, request = bls_detector

    def predict(images, **options):
        for image in images:
            value = int(image[0, 0, 0])
            if value == 0:
                raise ValueError(*error_args)
            yield {"boxes": [], "page_id": value}

    model.predictor.side_effect = predict
    options = {"threshold": 0.4}
    outputs = model.execute(
        [
            request([1], [options]),
            request([0], [options]),
            request([2], [b"invalid JSON"]),
            request([3], [options]),
            request([4], [{"threshold": 0.7}]),
        ]
    )
    assert [_response_pages(outputs[i]) for i in (0, 3, 4)] == [[1], [3], [4]]
    assert str(outputs[1].error) == expected_error
    assert isinstance(outputs[2].error, RuntimeError)
    assert [len(call.args[0]) for call in model.predictor.call_args_list] == [
        3,
        1,
        1,
        1,
        1,
    ]


@pytest.fixture
def layout_renderers(monkeypatch):
    class Result(dict):
        @property
        def img(self):
            return self._to_img()

    # Load the real renderers without the rest of the inference runtime.
    monkeypatch.setitem(
        sys.modules,
        "paddlex.inference.common.result",
        SimpleNamespace(BaseCVResult=Result, JsonMixin=object),
    )
    monkeypatch.setitem(
        sys.modules,
        "paddlex.utils.deps",
        SimpleNamespace(
            function_requires_deps=lambda *_: lambda fn: fn,
            is_dep_available=lambda _: True,
        ),
    )
    monkeypatch.setitem(
        sys.modules, "paddlex.utils.fonts", SimpleNamespace(PINGFANG_FONT=Mock())
    )
    colormap = runpy.run_path(str(ROOT / "paddlex/inference/utils/color_map.py"))
    monkeypatch.setitem(
        sys.modules, "paddlex.inference.utils.color_map", SimpleNamespace(**colormap)
    )
    font = ImageFont.load_default()
    monkeypatch.setattr(ImageFont, "truetype", lambda *args, **kwargs: font)

    classes = []
    for model, name in (
        ("layout_analysis", "LayoutAnalysisResult"),
        ("object_detection", "DetResult"),
    ):
        module = f"paddlex.inference.models.{model}.result"
        scope = runpy.run_path(
            str(ROOT / f"paddlex/inference/models/{model}/result.py"), run_name=module
        )
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**scope))
        classes.append(scope[name])
    return classes


@pytest.mark.parametrize("geometry", ["quad", "polygon_points"])
def test_bls_layout_visualization_matches_original(
    monkeypatch, bls_detector, layout_renderers, geometry
):
    model, _ = bls_detector
    layout_result, det_result = layout_renderers
    image = np.full((480, 640, 3), 255, dtype=np.uint8)
    result = {
        "input_img": image,
        "boxes": [
            {
                "cls_id": 0,
                "label": "text",
                "score": 0.95,
                "coordinate": [84, 88, 368, 310],
                geometry: [[108, 88], [368, 102], [343, 287], [84, 310]],
                "order": 7,
            }
        ],
    }
    model.predictor.side_effect = None
    model.predictor.return_value = [layout_result(result)]

    def inference_request(inputs, **kwargs):
        response = model.execute([{tensor.name: tensor for tensor in inputs}])[0]
        response.has_error = lambda: response.error is not None
        return SimpleNamespace(exec=lambda: response)

    backend = sys.modules["triton_python_backend_utils"]
    monkeypatch.setattr(backend, "InferenceRequest", inference_request, raising=False)
    monkeypatch.setattr(
        backend,
        "get_output_tensor_by_name",
        lambda response, name: next(
            t for t in response.output_tensors if t.name == name
        ),
        raising=False,
    )
    adapter = runpy.run_path(str(SERVER / "shared_mods/paddleocr_vl_hps_layout.py"))
    returned = next(adapter["TritonLayoutDetector"]("layout-detector")([image]))
    expected = np.asarray(layout_result(result).img["res"])
    assert not np.array_equal(expected, np.asarray(det_result(result).img["res"]))
    actual = np.asarray(returned.img["res"])
    np.testing.assert_array_equal(actual, expected)
    # The reading-order annotation sits to the right of the box.
    assert np.any(actual[:, 370:] != 255)


def _load_layout_parser(
    monkeypatch, resolve_child_engine=None, remote_legacy_config=False
):
    class BaseTritonPythonModel:
        @property
        def pipeline_creation_kwargs(self):
            return {}

    monkeypatch.setitem(
        sys.modules,
        "paddlex.inference.pipelines.base",
        SimpleNamespace(
            BasePipeline=SimpleNamespace(_resolve_child_engine=resolve_child_engine)
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "paddlex.inference.models.common.genai",
        SimpleNamespace(uses_server_backend=Mock(return_value=remote_legacy_config)),
    )
    monkeypatch.setitem(
        sys.modules,
        "paddlex_hps_server",
        SimpleNamespace(
            BaseTritonPythonModel=BaseTritonPythonModel,
            app_common=Mock(),
            logging=Mock(),
            protocol=Mock(),
            schemas=Mock(),
            utils=Mock(),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "paddlex_hps_server.storage",
        SimpleNamespace(SupportsGetURL=object, create_storage=Mock()),
    )
    detector = Mock()
    monkeypatch.setitem(
        sys.modules,
        "paddleocr_vl_hps_layout",
        SimpleNamespace(TritonLayoutDetector=detector),
    )
    namespace = runpy.run_path(str(SERVER / "model_repo/layout-parsing/1/model.py"))
    return namespace["TritonPythonModel"](), detector


def test_layout_parser_groups_requests_by_crop_margin(monkeypatch):
    class Request(SimpleNamespace):
        def __getattr__(self, name):
            return None

    model, _ = _load_layout_parser(monkeypatch)
    model._preprocess = lambda request, log_id: ([log_id], None, False)
    model._postprocess = lambda images, info, visualize, preds, *args: preds[0]
    model.pipeline = Mock(
        side_effect=lambda images, use_crop_margin, **kwargs: [use_crop_margin]
        * len(images)
    )
    options = [False, True, None, False]
    requests = [Request(useCropMargin=value) for value in options]
    assert model.run_batch(requests, list(range(len(requests))), "batch") == options
    assert model.pipeline.call_count == 3


@pytest.mark.parametrize(
    "engine,remote_legacy_config,accepted",
    [
        (None, True, True),
        ("genai_client", False, True),
        (None, False, False),
        ("paddle_dynamic", True, False),
    ],
)
def test_split_layout_uses_the_resolved_vlm_engine(
    monkeypatch, engine, remote_legacy_config, accepted
):
    vlm_config = {}
    if remote_legacy_config:
        vlm_config["genai_config"] = {
            "backend": "sglang-server",
            "server_url": "http://localhost:8080/v1",
        }
    resolve_child_engine = Mock(return_value=(engine, False))
    model, detector = _load_layout_parser(
        monkeypatch, resolve_child_engine, remote_legacy_config
    )
    model.pipeline_config = {
        "engine": "paddle_dynamic",
        "SubModules": {"VLRecognition": vlm_config},
    }
    model.triton_model_config = {}
    assert model.pipeline_creation_kwargs == {}
    resolve_child_engine.assert_not_called()
    model.triton_model_config = {
        "parameters": {"layout_detector_model": {"string_value": "layout-detector"}}
    }
    if accepted:
        assert model.pipeline_creation_kwargs == {
            "layout_detector": detector.return_value,
            "max_num_pages_per_vlm_batch": 1,
        }
        detector.assert_called_once_with("layout-detector")
    else:
        with pytest.raises(ValueError, match="requires a remote VLM backend"):
            model.pipeline_creation_kwargs
        detector.assert_not_called()
    resolve_child_engine.assert_called_once_with(
        vlm_config, "paddle_dynamic", allow_genai=True
    )
