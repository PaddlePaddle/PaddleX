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

import numpy as np
import triton_python_backend_utils as pb_utils

from paddlex.inference.common.batch_sampler import ImageBatchSampler
from paddlex.inference.models.layout_analysis.result import LayoutAnalysisResult


def encode_layout_options(options):
    options = options.copy()
    per_category = {}
    for name in ("threshold", "layout_unclip_ratio", "layout_merge_bboxes_mode"):
        if isinstance(options.get(name), dict):
            # Keep category IDs as values so JSON preserves their types.
            per_category[name] = sorted(
                options.pop(name).items(), key=lambda item: repr(item[0])
            )
    return json.dumps([options, per_category], sort_keys=True).encode("utf-8")


def decode_layout_options(encoded):
    options, per_category = json.loads(encoded)
    options.update({name: dict(items) for name, items in per_category.items()})
    return options


class TritonLayoutDetector:
    """Send individual pages to the shared GPU detector for dynamic batching."""

    def __init__(self, model_name):
        self.model_name = model_name
        self.batch_sampler = ImageBatchSampler(batch_size=1)

    def __call__(self, images, **options):
        encoded_options = encode_layout_options(options)
        for image in images:
            request = pb_utils.InferenceRequest(
                model_name=self.model_name,
                requested_output_names=["RESULT"],
                inputs=[
                    pb_utils.Tensor("IMAGE", np.ascontiguousarray(image[None, ...])),
                    pb_utils.Tensor(
                        "OPTIONS", np.array([[encoded_options]], dtype=object)
                    ),
                ],
            )
            response = request.exec()
            if response.has_error():
                raise RuntimeError(response.error().message())
            output = pb_utils.get_output_tensor_by_name(response, "RESULT")
            result = json.loads(output.as_numpy()[0, 0])
            result["input_img"] = image
            yield LayoutAnalysisResult(result)
