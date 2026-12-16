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


from .paddleocr_vl_09b import get_config as _get_base_config

__all__ = ["get_config"]


def get_config(backend):
    config = _get_base_config(backend)
    if backend == "vllm":
        import torch

        # Most layout crops are unique, so the OCR serving defaults skip these caches.
        config.update({"no-enable-prefix-caching": True, "mm-processor-cache-gb": 0})
        if torch.version.cuda is not None:
            config.update(
                {
                    "kv-cache-memory-bytes": 4 << 30,
                    "max-num-batched-tokens": 32768,
                    "api-server-count": 1,
                }
            )
    return config
