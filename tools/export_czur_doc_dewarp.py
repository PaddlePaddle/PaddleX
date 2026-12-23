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

"""Prepare PaddleX dynamic and static models from CZUR-Research/czur_doc_dewarp."""

import argparse
import shutil
from pathlib import Path

import paddle

from paddlex.inference.models.image_unwarping.modeling import CzurDocDewarpNet
from paddlex.utils.device import TemporaryDeviceChanger


def export(weights: Path, output_dir: Path) -> None:
    with TemporaryDeviceChanger("cpu"):
        model = CzurDocDewarpNet.from_safetensors(weights)
        output_dir.mkdir(parents=True, exist_ok=True)
        spec = paddle.static.InputSpec(
            [None, 3, model.input_size, model.input_size], dtype="float32", name="rgb"
        )
        paddle.jit.save(model, str(output_dir / "inference"), input_spec=[spec])

    # Keep the original Safetensors intact for paddle_dynamic. Paddle Inference
    # only needs the geometry graph and its parameters.
    target = output_dir / "model.safetensors"
    if weights.resolve() != target.resolve():
        shutil.copyfile(weights, target)
    (output_dir / "inference.yml").write_text(
        "Global:\n  model_name: CzurDoc-Dewarp\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        help="Local model.safetensors. Defaults to downloading from Hugging Face.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("output/CzurDoc-Dewarp")
    )
    args = parser.parse_args()
    weights = args.weights
    if weights is None:
        from huggingface_hub import hf_hub_download

        weights = Path(
            hf_hub_download(
                repo_id="CZUR-Research/czur_doc_dewarp", filename="model.safetensors"
            )
        )
    export(weights, args.output_dir)
    print(f"Saved CzurDoc-Dewarp to {args.output_dir}")
