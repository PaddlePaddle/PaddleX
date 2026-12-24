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

"""Set CZUR_DOC_DEWARP_WEIGHTS to the Hugging Face model.safetensors to test both engines."""

import os
from pathlib import Path

import numpy as np
import pytest

from paddlex import create_model, create_pipeline
from paddlex.inference import load_pipeline_config
from paddlex.inference.models.bindings import get_predictor_cls, get_supported_engines
from paddlex.inference.models.image_unwarping.predictor import (
    CzurDocDewarpRunnerPredictor,
    WarpRunnerPredictor,
)
from paddlex.inference.models.image_unwarping.processors import CzurDocDewarpPostProcess
from paddlex.inference.models.image_unwarping.result import DocTrResult
from paddlex.inference.models.utils.model_paths import (
    resolve_paddle_engine_from_model_files,
)
from paddlex.inference.utils import official_models as downloads

MODEL_NAME = "CzurDoc-Dewarp"


def _identity():
    centers = (np.arange(128, dtype=np.float32) + 0.5) / 64 - 1
    return np.stack(np.meshgrid(centers, centers), axis=-1)


def test_bindings_are_independent():
    assert set(get_supported_engines(MODEL_NAME)) == {"paddle_dynamic", "paddle_static"}
    for engine in get_supported_engines(MODEL_NAME):
        assert get_predictor_cls(MODEL_NAME, engine) is CzurDocDewarpRunnerPredictor
        assert get_predictor_cls("UVDoc", engine) is WarpRunnerPredictor
    assert set(get_supported_engines("UVDoc")) == {
        "paddle_static",
        "paddle_dynamic",
        "transformers",
        "hpi",
        "onnxruntime",
    }


def test_safetensors_and_static_precedence(tmp_path):
    (tmp_path / "model.safetensors").touch()
    assert resolve_paddle_engine_from_model_files(tmp_path) == "paddle_dynamic"
    (tmp_path / "inference.json").touch()
    (tmp_path / "inference.pdiparams").touch()
    assert resolve_paddle_engine_from_model_files(tmp_path) == "paddle_static"


@pytest.fixture
def model_cache(tmp_path, monkeypatch):
    manager = downloads._ModelManager()
    manager._save_dir = tmp_path / "models"
    monkeypatch.setattr(downloads, "FILE_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(
        manager, "_get_hosters", lambda: pytest.fail("Unexpected host discovery")
    )
    calls = []

    def download(*, repo_id, filename, local_dir, endpoint, force_download):
        assert repo_id == "CZUR-Research/czur_doc_dewarp"
        assert endpoint == downloads.HUGGING_FACE_ENDPOINT
        local_dir.mkdir(parents=True, exist_ok=True)
        path = local_dir / filename
        calls.append((filename, force_download))
        path.write_bytes(b"downloaded")
        return str(path)

    monkeypatch.setattr(downloads.hf_hub, "hf_hub_download", download)
    return manager, calls


def test_auto_download_selects_engine_files_and_reuses_cache(model_cache):
    manager, calls = model_cache
    assert MODEL_NAME in manager
    static = manager[MODEL_NAME]
    assert static.name == MODEL_NAME
    assert calls == [
        ("inference.yml", False),
        ("inference.json", False),
        ("inference.pdiparams", False),
    ]
    assert resolve_paddle_engine_from_model_files(static) == "paddle_static"

    calls.clear()
    dynamic = manager.get_model_path(
        MODEL_NAME, model_formats=("safetensors", "paddle_dyn")
    )
    assert dynamic.name == f"{MODEL_NAME}_safetensors"
    assert calls == [("inference.yml", False), ("model.safetensors", False)]
    assert resolve_paddle_engine_from_model_files(dynamic) == "paddle_dynamic"

    calls.clear()
    assert manager.get_model_path(MODEL_NAME, model_formats=("paddle",)) == static
    assert manager.get_model_path(MODEL_NAME, model_formats=("safetensors",)) == dynamic
    assert not calls


def test_incomplete_download_recovers_only_missing_files(model_cache):
    manager, calls = model_cache
    cache = manager[MODEL_NAME]
    (cache / "inference.json").unlink()
    (cache / "inference.pdiparams").write_bytes(b"")
    calls.clear()
    assert manager[MODEL_NAME] == cache
    assert calls == [("inference.json", False), ("inference.pdiparams", True)]
    assert (cache / "inference.pdiparams").read_bytes() == b"downloaded"


def test_mixed_batch_preserves_originals_and_returns_rgb(tmp_path):
    cv2 = pytest.importorskip("cv2")
    bgr = np.full((47, 83, 3), [7, 80, 231], dtype=np.uint8)
    page = np.random.default_rng(17).integers(0, 256, (513, 257, 3), dtype=np.uint8)
    path = str(tmp_path / "page.png")
    assert cv2.imwrite(path, page)

    def run(x):
        (batch,) = x
        assert batch.shape == (2, 3, 512, 512)
        assert batch.dtype == np.float32
        np.testing.assert_allclose(batch[0, :, 0, 0], np.array([231, 80, 7]) / 255)
        expected = cv2.resize(page, (512, 512), interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(
            batch[1], expected[..., ::-1].transpose(2, 0, 1).astype(np.float32) / 255
        )
        return [np.stack([_identity(), _identity()])]

    predictor = CzurDocDewarpRunnerPredictor(
        model_name=MODEL_NAME, runner=run, batch_size=2
    )
    results = list(predictor([bgr, path]))
    assert len(results) == 2
    assert [r["input_path"] for r in results] == [None, path]
    for res, src in zip(results, [bgr, page]):
        assert isinstance(res, DocTrResult)
        assert res["page_index"] is None
        np.testing.assert_array_equal(res["input_img"], src)
        np.testing.assert_array_equal(res["doctr_img"], src[..., ::-1])


def test_displacement_smoothing_and_white_fill():
    page = np.broadcast_to(
        np.arange(128, dtype=np.uint8)[None, :, None], (128, 128, 3)
    ).copy()
    uv = _identity()
    uv[64, 64, 0] += 8 / 64
    uv[:, -2:, 0] += 2 / 64
    saved = uv.copy()
    (out,) = CzurDocDewarpPostProcess()([page], uv[None])
    # A 3x3 binomial kernel spreads the 8-pixel displacement to its neighbors.
    assert out[64, 64, 0] == 66
    assert out[64, 63, 0] == 64
    assert out[64, 62, 0] == 62
    assert (out[:, -1] == 255).all()
    np.testing.assert_array_equal(uv, saved)


@pytest.mark.parametrize("shape", [(1, 1), (9, 32769), (32767, 2)])
def test_identity_on_extreme_aspect_ratios(shape):
    page = np.random.default_rng(4).integers(0, 256, (*shape, 3), dtype=np.uint8)
    (out,) = CzurDocDewarpPostProcess()([page], _identity()[None])
    np.testing.assert_array_equal(out, page[..., ::-1])


@pytest.mark.parametrize(
    "uv", [np.zeros((1, 2, 128, 128)), np.full((1, 128, 128, 2), np.nan)]
)
def test_invalid_uv(uv):
    with pytest.raises(ValueError, match="finite CZUR UV"):
        CzurDocDewarpPostProcess()([np.zeros((32, 48, 3), dtype=np.uint8)], uv)


def test_rejects_unrelated_weights(tmp_path):
    pytest.importorskip("paddle")
    safetensors = pytest.importorskip("safetensors.numpy")
    from paddlex.inference.models.image_unwarping.modeling import CzurDocDewarpNet

    weights = tmp_path / "model.safetensors"
    safetensors.save_file(
        {"cls_head.bias": np.zeros(7, dtype=np.float32)}, str(weights)
    )
    with pytest.raises(ValueError, match="No CzurDoc-Dewarp geometry"):
        CzurDocDewarpNet.from_safetensors(weights)


@pytest.mark.skipif(
    not os.getenv("CZUR_DOC_DEWARP_WEIGHTS"),
    reason="Requires the CZUR Doc Dewarp model.safetensors",
)
def test_hugging_face_export_and_inference(tmp_path):
    pytest.importorskip("paddle")
    from safetensors import safe_open

    from tools.export_czur_doc_dewarp import export

    source = Path(os.environ["CZUR_DOC_DEWARP_WEIGHTS"])
    export(source, tmp_path)
    assert (tmp_path / "model.safetensors").is_file()
    dynamic = create_model(
        MODEL_NAME, model_dir=str(tmp_path), engine="paddle_dynamic", device="cpu"
    )
    static = create_model(MODEL_NAME, model_dir=str(tmp_path), device="cpu")
    assert len(static.runner.predictor.get_output_names()) == 1
    with safe_open(str(source), framework="np") as weights:
        state = dynamic.runner._model.state_dict()
        assert {"geometry." + key for key in state} == set(weights.keys())
        for name in ("identity_pix_128", "input_mean", "input_std"):
            np.testing.assert_array_equal(
                state[name].numpy(), weights.get_tensor("geometry." + name)
            )
        # A square projection must be transposed even though its shape does not change.
        name = "decoder_blocks.0.attn.proj.weight"
        np.testing.assert_array_equal(
            state[name].numpy(), weights.get_tensor("geometry." + name).T
        )

    rng = np.random.default_rng(42)
    images = [
        rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        for h, w in [(427, 319), (272, 512)]
    ]
    for pages in [images, images[:1]]:
        inputs = [dynamic.preprocess(pages)]
        (dynamic_uv,) = dynamic.runner(x=inputs)
        (static_uv,) = static.runner(x=inputs)
        assert static_uv.shape == (len(pages), 128, 128, 2)
        np.testing.assert_allclose(dynamic_uv, static_uv, atol=1e-5, rtol=0)

    # A pipeline must get the original BGR channel order back from doctr_img.
    config = load_pipeline_config("doc_preprocessor")
    config.update(use_doc_orientation_classify=False, batch_size=2)
    config["SubModules"]["DocUnwarping"].update(
        model_name=MODEL_NAME, model_dir=str(tmp_path), batch_size=2
    )
    pipeline = create_pipeline(config=config, device="cpu")
    standalone = list(static.predict(images, batch_size=2))
    processed = list(pipeline.predict(images))
    assert len(processed) == len(standalone) == len(images)
    for page, result in zip(processed, standalone):
        np.testing.assert_array_equal(
            page["output_img"], result["doctr_img"][..., ::-1]
        )
    pipeline.close()
    dynamic.close()
    static.close()
