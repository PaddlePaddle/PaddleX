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

"""Check the module YAML, suite registration and the actual ClsTrainer config."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3] / "paddlex"
MODULE = ROOT / "configs/modules/image_classification"
SUITE = ROOT / "repo_apis/PaddleClas_api/configs"
# Crop, short edge and weight filename from the PaddleClas MambaVision models.
VARIANTS = {
    "MambaVision_T": (224, 224, "tiny_1k"),
    "MambaVision_T2": (224, 229, "tiny2_1k"),
    "MambaVision_S": (224, 241, "small_1k"),
    "MambaVision_B": (224, 224, "base_1k"),
    "MambaVision_B_21K": (224, 224, "base_21k"),
    "MambaVision_L": (224, 224, "large_1k"),
    "MambaVision_L_21K": (224, 224, "large_21k"),
    "MambaVision_L2": (224, 224, "large2_1k"),
    "MambaVision_L2_512_21K": (512, 551, "L2_21k_240m_512"),
    "MambaVision_L3_256_21K": (256, 256, "L3_21k_740m_256"),
    "MambaVision_L3_512_21K": (512, 551, "L3_21k_740m_512"),
}


class TestMambaVision(unittest.TestCase):
    def test_preprocessing_and_weights(self):
        for name, (crop, resize, weight) in VARIANTS.items():
            with self.subTest(model=name):
                entry = MODULE / f"{name}.yaml"
                self.assertTrue(entry.is_file(), entry)
                module = yaml.safe_load(entry.read_text())
                cfg = yaml.safe_load((SUITE / entry.name).read_text())
                self.assertEqual(module["Global"]["model"], name)
                self.assertEqual(cfg["Arch"]["name"], name)
                self.assertEqual(cfg["Arch"]["class_num"], 1000)
                self.assertEqual(module["Train"]["num_classes"], 1000)
                self.assertGreaterEqual(module["Train"]["batch_size"], 2)
                self.assertEqual(
                    module["Train"]["batch_size"],
                    cfg["DataLoader"]["Train"]["sampler"]["batch_size"],
                )
                self.assertEqual(cfg["Global"]["image_shape"], [3, crop, crop])
                self.assertEqual(cfg["Arch"]["scan_impl"], "parallel")
                train = cfg["DataLoader"]["Train"]["dataset"]["transform_ops"]
                self.assertEqual(train[1]["RandCropImage"]["size"], crop)
                val = cfg["DataLoader"]["Eval"]["dataset"]["transform_ops"]
                self.assertEqual(val[1]["ResizeImage"]["resize_short"], resize)
                self.assertEqual(val[2]["CropImage"]["size"], crop)
                self.assertEqual(cfg["Infer"]["transforms"][:-1], val)
                url = module["Train"]["pretrain_weight_path"]
                self.assertEqual(Path(url).name, f"mambavision_{weight}.pdparams")
                self.assertEqual(module["Export"]["weight_path"], url)

    def test_l3_512_predict_disables_unstable_add_norm_fusion(self):
        # Repeated FP32 predictions on A40 vary by >0.5 with this pass on Paddle 3.4.
        cfg = yaml.safe_load((MODULE / "MambaVision_L3_512_21K.yaml").read_text())
        self.assertIn(
            "add_norm_fuse_pass", cfg["Predict"]["kernel_option"].get("delete_pass", [])
        )

    def test_paddlex_dispatch(self):
        from paddlex.inference.models.bindings import get_predictor_cls
        from paddlex.inference.models.image_classification import ClasRunnerPredictor
        from paddlex.modules.base import BaseEvaluator, BaseExportor, BaseTrainer
        from paddlex.repo_apis.base.register import get_registered_model_info
        from paddlex.repo_apis.PaddleClas_api.cls import ClsModel

        for name in VARIANTS:
            with self.subTest(model=name):
                model = get_registered_model_info(name)
                self.assertEqual(model["suite"], "Cls")
                self.assertEqual(Path(model["config_path"]), SUITE / f"{name}.yaml")
                for api in ("train", "evaluate", "predict", "export"):
                    self.assertIn(api, model["supported_apis"])
                    self.assertTrue(callable(getattr(ClsModel, api)))
                self.assertIs(
                    get_predictor_cls(name, "paddle_static"), ClasRunnerPredictor
                )
                for registry in (BaseTrainer, BaseEvaluator, BaseExportor):
                    self.assertTrue(registry.get(name))


@unittest.skipUnless(
    find_spec("paddleclas"), "requires the optional PaddleClas package"
)
class TestClassificationTrainer(unittest.TestCase):
    def test_cinn_switch_and_legacy_default(self):
        from paddlex.modules import build_trainer
        from paddlex.repo_apis.PaddleClas_api.cls import ClsModel
        from paddlex.utils.config import get_config

        with tempfile.TemporaryDirectory() as output:
            for name, enabled in (
                ("MambaVision_T", True),
                ("MambaVision_T", False),
                ("ResNet50", None),
            ):
                with self.subTest(name=name, enabled=enabled):
                    cfg = get_config(str(MODULE / f"{name}.yaml"), show=False)
                    cfg.Global.output = output
                    cfg.Global.device = "gpu:0"
                    if enabled is not None:
                        cfg.Train.use_cinn = enabled
                        cfg.Train.dy2st = enabled
                    trainer = build_trainer(cfg)
                    self.assertIsInstance(trainer.pdx_model, ClsModel)
                    # An explicit False must also override a backend configured as True.
                    trainer.pdx_config["Global"]["use_cinn"] = not enabled
                    trainer.update_config()
                    self.assertIs(
                        trainer.pdx_config["Global"]["use_cinn"],
                        True if enabled is None else enabled,
                    )
                    self.assertIs(trainer.get_train_kwargs()["dy2st"], bool(enabled))

    def test_benchmark_logs_on_local_process_ranks(self):
        from paddlex.repo_apis.PaddleClas_api.cls import ClsConfig

        config = ClsConfig("MambaVision_T")
        for device, expected in (("gpu:3", "0"), ("gpu:2,3", "0,1"), ("cpu", "0")):
            with self.subTest(device=device):
                config.update_log_ranks(device)
                self.assertEqual(str(config["Global"]["log_ranks"]), expected)

    def test_benchmark_shuffle_updates_sampler_and_legacy_loader(self):
        from paddlex.repo_apis.PaddleClas_api.cls import ClsConfig

        config = ClsConfig("MambaVision_T")
        train, val = (config["DataLoader"][k] for k in ("Train", "Eval"))
        # Older classification configurations can specify shuffle on the loader.
        del val["sampler"]
        val["loader"]["shuffle"] = True
        for enabled in (False, True):
            config.update_shuffle(enabled)
            self.assertIs(config["DataLoader"]["Train"]["sampler"]["shuffle"], enabled)
            self.assertIs(config["DataLoader"]["Eval"]["loader"]["shuffle"], enabled)
            self.assertNotIn("shuffle", config["DataLoader"]["Train"]["loader"])
