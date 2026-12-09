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

    def execute(self, requests):
        outputs = []
        by_options = defaultdict(list)
        for request in requests:
            images = pb_utils.get_input_tensor_by_name(request, "IMAGE").as_numpy()
            options = pb_utils.get_input_tensor_by_name(request, "OPTIONS").as_numpy()
            output = np.empty(options.shape, dtype=object)
            outputs.append(output)
            for index, image in enumerate(images):
                by_options[options[index, 0]].append((image, output, index))

        for encoded_options, group in by_options.items():
            options = decode_layout_options(encoded_options)
            results = list(self.predictor([entry[0] for entry in group], **options))
            if len(results) != len(group):
                raise RuntimeError("Layout detector returned an unexpected page count")
            for (_, output, index), result in zip(group, results):
                # The calling pipeline already has the original image.
                fields = {k: v for k, v in result.items() if k != "input_img"}
                output[index, 0] = json.dumps(fields, default=_encode_numpy).encode(
                    "utf-8"
                )
        return [
            pb_utils.InferenceResponse(
                output_tensors=[pb_utils.Tensor("RESULT", output)]
            )
            for output in outputs
        ]
