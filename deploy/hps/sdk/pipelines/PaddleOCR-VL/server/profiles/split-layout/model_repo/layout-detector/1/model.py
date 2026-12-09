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

import json
from collections import defaultdict
from itertools import chain

import numpy as np
import triton_python_backend_utils as pb_utils
from paddleocr_vl_hps_layout import decode_layout_options

from paddlex.inference import create_pipeline, load_pipeline_config
from paddlex.inference.pipelines.paddleocr_vl.pipeline import _layout_detection_options
from paddlex_hps_server import env


def _encode_numpy(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"Cannot serialize layout result value {type(value).__name__}")


class TritonPythonModel:
    def initialize(self, args):
        config = load_pipeline_config(env.PIPELINE_CONFIG_PATH)
        layout = config["SubModules"]["LayoutDetection"]
        # Resolve the configured layout engine without starting the other models.
        pipeline = create_pipeline(
            config=config,
            device=f"gpu:{args['model_instance_device_id']}",
            use_hpip=env.USE_HPIP == "1",
            initial_predictor=False,
        )
        self.predictor = pipeline.create_model(
            layout, **_layout_detection_options(layout)
        )

    def _detect(self, pages, options):
        results = list(self.predictor([entry[0] for entry in pages], **options))
        if len(results) != len(pages):
            raise RuntimeError("Layout detector returned an unexpected page count")
        for (_, output, index), result in zip(pages, results):
            # The calling pipeline already has the original image.
            fields = {k: v for k, v in result.items() if k != "input_img"}
            output[index, 0] = json.dumps(fields, default=_encode_numpy).encode("utf-8")

    def execute(self, requests):
        outputs = [None] * len(requests)
        errors = {}
        by_options = defaultdict(lambda: defaultdict(list))
        for request_id, request in enumerate(requests):
            try:
                images = pb_utils.get_input_tensor_by_name(request, "IMAGE").as_numpy()
                options = pb_utils.get_input_tensor_by_name(
                    request, "OPTIONS"
                ).as_numpy()
                if options.shape != (len(images), 1):
                    raise ValueError("Each layout image requires one options entry")
                output = np.empty(options.shape, dtype=object)
                for index, image in enumerate(images):
                    by_options[options[index, 0]][request_id].append(
                        (image, output, index)
                    )
                outputs[request_id] = output
            except Exception as exc:
                errors[request_id] = exc

        for encoded_options, group in by_options.items():
            active = {
                request_id: pages
                for request_id, pages in group.items()
                if request_id not in errors
            }
            if not active:
                continue
            try:
                options = decode_layout_options(encoded_options)
            except Exception as exc:
                errors.update(dict.fromkeys(active, exc))
                continue
            try:
                self._detect(list(chain.from_iterable(active.values())), options)
            except Exception as exc:
                if len(active) == 1:
                    errors[next(iter(active))] = exc
                    continue
                # A failed shared batch may contain a single bad request.
                for request_id, pages in active.items():
                    try:
                        self._detect(pages, options)
                    except Exception as request_error:
                        errors[request_id] = request_error
        return [
            (
                pb_utils.InferenceResponse(
                    output_tensors=[],
                    error=pb_utils.TritonError(
                        str(errors[index]) or type(errors[index]).__name__
                    ),
                )
                if index in errors
                else pb_utils.InferenceResponse(
                    output_tensors=[pb_utils.Tensor("RESULT", output)]
                )
            )
            for index, output in enumerate(outputs)
        ]
