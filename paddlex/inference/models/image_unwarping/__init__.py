# Copyright (c) 2024 PaddlePaddle Authors. All Rights Reserved.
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

from ....modules.image_unwarping.model_list import CZUR_DOC_DEWARP_MODELS, UVDOC_MODELS
from ....utils.device import TemporaryDeviceChanger
from ....utils.import_guard import import_paddle
from ..bindings import create_binding_registration, register_predictor_binding_map
from ..runners import (
    PaddleDynamicRunner,
    create_pretrained_dynamic_runner_builder,
    resolve_paddle_runner_device,
)
from .predictor import (
    WARP_TRANSFORMERS_MODELS,
    CzurDocDewarpRunnerPredictor,
    WarpRunnerPredictor,
    WarpTransformersPredictor,
)


def _load_uvdocnet():
    from .modeling import UVDocNet

    return UVDocNet


def _build_czur_doc_dewarp_runner(*, model_dir, engine_config, **kwargs):
    paddle = import_paddle()
    from .modeling import CzurDocDewarpNet

    with TemporaryDeviceChanger(resolve_paddle_runner_device(engine_config)):
        model = CzurDocDewarpNet.from_safetensors(model_dir / "model.safetensors")

    def infer_fn(model, inputs):
        with paddle.no_grad():
            return model(paddle.to_tensor(inputs[0]))

    return PaddleDynamicRunner(model, config=engine_config, infer_fn=infer_fn)


register_predictor_binding_map(
    WarpRunnerPredictor,
    {
        "paddle_static": UVDOC_MODELS,
        "paddle_dynamic": create_binding_registration(
            UVDOC_MODELS,
            runner_builder=create_pretrained_dynamic_runner_builder(
                _load_uvdocnet,
                use_safetensors=True,
                convert_from_hf=True,
            ),
        ),
        "hpi": UVDOC_MODELS,
        "onnxruntime": UVDOC_MODELS,
    },
)
register_predictor_binding_map(
    CzurDocDewarpRunnerPredictor,
    {
        "paddle_static": CZUR_DOC_DEWARP_MODELS,
        "paddle_dynamic": create_binding_registration(
            CZUR_DOC_DEWARP_MODELS,
            runner_builder=_build_czur_doc_dewarp_runner,
        ),
    },
)
register_predictor_binding_map(
    WarpTransformersPredictor,
    {"transformers": WARP_TRANSFORMERS_MODELS},
)

# Backward compatibility
WarpPredictor = WarpRunnerPredictor
