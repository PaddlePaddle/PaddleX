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

"""Adapt the downloaded PaddleTest driver inside the disposable GPU container."""

import os
import re
import subprocess
import sys
from pathlib import Path


def prepare_driver(script):
    # PaddleTest currently has no switch for its embedded pre-commit block.
    # Only replace its standalone install and invocation lines. Never strip a
    # range of shell code that might include future setup or model commands.
    lines = []
    for line in script.splitlines(keepends=True):
        command = line.strip()
        if re.fullmatch(r"pip install pre-commit==[\d.]+ \|\| exit 1", command):
            continue
        if command in {
            "pre-commit",
            "pre-commit run --show-diff-on-failure --all-files",
            'pre-commit run --show-diff-on-failure --from-ref "$CI_BASE_SHA" --to-ref HEAD',
        }:
            line = line.replace(command, 'echo "pre-commit already ran on CPU"')
        elif re.match(
            r"^(?:python[\d.]*\s+-m\s+)?(?:pip[\d.]*\s+install\s+)?pre-commit\b",
            command,
        ):
            raise ValueError(f"Unrecognized PaddleTest pre-commit command: {command}")
        lines.append(line)
    return "".join(lines)


def isolate_model_epochs(script):
    """Keep PaddleTest's per-model overrides local to each loop iteration."""
    # config.txt supplies one default per module. PP-YOLOE and SOLOv2 assign
    # epochs_iters in run_models, so the next model would inherit that value.
    header = "function run_models(){\n    config_files=$1\n"
    loop = "    for config_path in $config_files;do\n"
    fixed = (
        header
        + '    local module_epochs_iters="$epochs_iters"\n'
        + loop
        + '        local epochs_iters="$module_epochs_iters"\n'
    )
    option = "-o Train.epochs_iters=${epochs_iters}"
    default = 'epochs_iters=$(func_parser_value "${lines[line_num]}")'
    body, _, suite = script.partition(header)[2].partition("\n}")
    if (
        any(script.count(marker) != 1 for marker in (header, loop, option, default))
        or option not in body
        or default not in suite
    ):
        raise ValueError("Unexpected PaddleTest epoch setup")
    if fixed in script and script.count("module_epochs_iters") == 2:
        return script
    if header + loop not in script or "module_epochs_iters" in script:
        raise ValueError("Unexpected PaddleTest epoch setup in run_models")
    return script.replace(header + loop, fixed)


def configure_structure(ci):
    """Enable default PP-StructureV3 in every PaddleTest run."""
    # PaddleTest silently skips pipelines without an input.
    config = (ci / "pipeline_config.txt").read_text(encoding="utf-8")
    if not re.search(r"^ocr: PP-StructureV3: \S+", config, re.MULTILINE):
        raise ValueError("Missing PaddleTest input for PP-StructureV3")
    blocklist = ci / "black_list.txt"
    lines = blocklist.read_text(encoding="utf-8").splitlines(keepends=True)
    blocklist.write_text(
        "".join(line for line in lines if line.strip() != "Pipeline:PP-StructureV3"),
        encoding="utf-8",
    )


def prepare_suite_setup(setup, *, baked=False):
    """Keep PaddleTest's editable base install and environment check."""
    # The upstream condition runs the training repo installer even for a
    # pipeline PR. CI_DEBUG also disables real tests, so never use it here.
    guard = 'if [[ $TEST_RANGE != "pipeline" || -z $CI_DEBUG ]];then'
    installer = guard + "\n    eval ${install_deps_cmd}"
    markers = (
        """install_pdx_cmd='pip install -e ".[base]"'""",
        "eval $install_pdx_cmd",
        installer,
        "pip freeze > all_packages.txt",
        'cmd="${PYTHON_PATH} ${BASE_PATH}/tools.py --check_env"',
    )
    mode = "suite installation" if baked else "prediction setup"
    offset = 0
    for marker in markers:
        if setup.count(marker) != 1 or marker not in setup[offset:]:
            raise ValueError(f"Unexpected PaddleTest {mode}: {marker}")
        offset = setup.index(marker) + len(marker)
    message = "training suites skipped"
    if baked:
        # Retain the editable PR installation without undoing the training
        # suites' final dependency resolution (in particular NumPy).
        editable = markers[0]
        setup = setup.replace(editable, editable.replace(" -e ", " --no-deps -e "))
        message = "using preinstalled training suites"
    # Preserve the original installer and retries for explicit suite requests.
    return setup.replace(
        installer,
        "if [[ -z $MODE ]]; then\n"
        f'    echo "GPU setup: {message}"\n' + installer.replace("if ", "elif ", 1),
    )


def replace_once(text, marker, replacement):
    if text.count(marker) != 1:
        raise ValueError(f"Unexpected PaddleTest driver layout: {marker}")
    return text.replace(marker, replacement)


def prepare_parallel(script, ci, scope="", *, hybrid=False):
    """Split only after installation and environment checks, inside the GPU container."""
    boundary = "IFS=$' '\nblack_list_file="
    module = 'module_name=$(func_parser_value "${lines[line_num]}")'
    train = "device_info=$(get_device_list)"
    # Match PaddleTest's spelling. Count actual calls after the predict blacklist.
    predict = "run_command ${offcial_model_predict_cmd} ${module_name}"
    pipeline = 'check_pipeline $pipeline_name "" "" $input'
    if script.count(boundary) != 1:
        raise ValueError("Unexpected PaddleTest driver layout: setup boundary")
    setup, suite = script.split(boundary)
    early_exit = "if [[ $LOCAL_RUN_WO_PIPLINE == 1 ]];then"
    for section, markers in (
        (setup, (train, predict) if scope == "inference" else (train,)),
        (suite, (module, pipeline, early_exit)),
    ):
        for marker in markers:
            if section.count(marker) != 1 or script.count(marker) != 1:
                raise ValueError(f"Unexpected PaddleTest driver layout: {marker}")
    if scope in ("inference", "pipeline"):
        setup = prepare_suite_setup(setup)
    # Leave batch sizes, dataset sizes, epochs, blacklists and all model checks
    # unchanged. Each module (including the dataset it rewrites) has one owner.
    if scope == "inference":
        setup = setup.replace(
            predict, predict + "\n                ((predict_count+=1))"
        )
    elif hybrid:
        # Re-enter the same driver after the barrier. Reuse the checked dataset
        # and the exact training output directory, including for artifact checks.
        setup = replace_once(
            setup, "\n            prepare_dataset\n", "\n            prepare_once\n"
        )
        output = "model_output_path=${MODULE_OUTPUT_PATH}/${module_name}_output/${model_name}"
        setup = replace_once(
            setup,
            output,
            output.replace("${MODULE_OUTPUT_PATH}", "${BASE_PATH}/outputs"),
        )
        setup = setup.replace(train, train + "\n            assign_phase || continue")
        checks = "if [[ ! -z $check_flag ]];then"
        setup = replace_once(
            setup, checks, "if [[ $lane == DDP ]]; then continue; fi\n        " + checks
        )
    elif not scope:
        setup = setup.replace(
            train,
            train
            + '\n            if [[ "$mode" == train ]]; then ((train_count+=1)); fi',
        )
    suite = (boundary + suite).replace(
        module, module + '\n            owns_module "$module_name" || continue'
    )
    # Check model work before PaddleTest's early exit. For pipeline-only
    # changes both workers must reach the pipeline loop and own a case.
    if hybrid:
        suite = suite.replace(
            early_exit, "if [[ $lane == DDP ]]; then exit 0; fi\n" + early_exit
        )
        suite = suite.replace(
            pipeline, 'claim "pipeline-$pipeline_name" || continue\n    ' + pipeline
        )
    elif scope == "pipeline":
        suite = suite.replace(
            pipeline, 'owns_pipeline "$pipeline_name" || continue\n    ' + pipeline
        )
    else:
        if scope == "inference":
            guard = '(( DEVICE_ID == 1 || predict_count > 0 )) || { echo "ERROR: no official predictions ran"; exit 1; }'
        else:
            guard = (
                '(( train_count > 0 )) || { echo "ERROR: no training ran"; exit 1; }'
            )
        suite = suite.replace(early_exit, guard + "\n" + early_exit)
    suite = suite.replace(pipeline, pipeline + "\n    ((pipeline_count+=1))")
    if hybrid:
        suite += '\nif (( !module_count && !pipeline_count )); then echo "GPU worker idle"; fi\n'
    else:
        suite += '\n(( pipeline_count > 0 )) || { echo "ERROR: no pipelines ran"; exit 1; }\n'
    (ci / "gpu_suite.sh").write_text(suite, encoding="utf-8")
    return (
        setup
        + f'hybrid={int(hybrid)}\nsource "$BASE_PATH/../tools/parallel_gpu_ci.sh"\n'
    )


# Use PaddleTest module IDs. Keep all the PR models in each selected module
# and include downstream pipelines, even when their directory names differ.
_TABLE = {"table_recognition", "layout_parsing"}
_OCR = _TABLE | {"OCR", "seal_recognition"}
_ATTRIBUTES = {"pedestrian_attribute_recognition", "vehicle_attribute_recognition"}
CONSUMERS = {
    "text_detection": _OCR,
    "text_recognition": _OCR,
    "table_structure_recognition": _TABLE,
    # MLClasPredictor inherits ClasRunnerPredictor. Document orientation
    # and table classification also use the image classification models.
    "image_classification": _OCR
    | _ATTRIBUTES
    | {
        "image_classification",
        "image_multilabel_classification",
        "formula_recognition",
    },
    "object_detection": _ATTRIBUTES | {"object_detection", "small_object_detection"},
    "instance_segmentation": {"instance_segmentation"},
    "layout_detection": _TABLE | {"formula_recognition", "seal_recognition"},
    "semantic_segmentation": {"semantic_segmentation"},
    "ts_forecast": {"ts_forecast"},
    "ts_classification": {"ts_classification"},
    "ts_anomaly_detection": {"ts_anomaly_detection"},
}
PIPELINES = {
    "ocr": _OCR,
    "layout_parsing": _TABLE,
    "doc_preprocessor": _OCR | {"formula_recognition"},
    "table_recognition": _TABLE,
    "formula_recognition": {"formula_recognition", "layout_parsing"},
    "seal_recognition": {"seal_recognition", "layout_parsing"},
    "image_classification": {"image_classification"},
    "image_multilabel_classification": {"image_multilabel_classification"},
    "attribute_recognition": _ATTRIBUTES,
    "object_detection": {"object_detection", "small_object_detection"},
    "small_object_detection": {"small_object_detection"},
    "instance_segmentation": {"instance_segmentation"},
    "anomaly_detection": {"anomaly_detection"},
    "video_classification": {"video_classification"},
    "m_3d_bev_detection": {"3d_bev_detection"},
    "semantic_segmentation": {"semantic_segmentation"},
    "ts_forecasting": {"ts_forecast"},
    "ts_anomaly_detection": {"ts_anomaly_detection"},
    "ts_classification": {"ts_classification"},
}

# Exercise image, document and time-series inference without training repos.
_SMOKE_MODELS = {"text_recognition", "ts_classification"}
_SMOKE_PIPELINES = {"image_classification", "OCR"}


# These affect the training entry point, including non-prediction result saving.
_TRAIN_SMOKE = {
    "setup.py",
    "paddlex/version.py",
    "requirements.txt",
    "pyproject.toml",
    "paddlex/utils/result_saver.py",
    "paddlex/utils/config.py",
    "paddlex/utils/flags.py",
    "paddlex/utils/lazy_loader.py",
    "paddlex/utils/misc.py",
}


def common_consumers(path):
    """Cover modality-specific readers, batch samplers and result classes."""
    if path.startswith("paddlex/inference/utils/io/"):
        return {"video_classification", "3d_bev_detection", "ts_classification"}
    if not path.startswith("paddlex/inference/common/"):
        return set()
    stem = Path(path).stem
    if stem.startswith(("video_", "base_video_")):
        return {"video_classification"}
    if stem.startswith("det_3d_"):
        return {"3d_bev_detection"}
    if stem.startswith(("ts_", "base_ts_")):
        return {"ts_forecast", "ts_classification", "ts_anomaly_detection"}
    return set()


def training_module(name):
    return {
        "table_recognition": "table_structure_recognition",
        "layout_analysis": "layout_detection",
    }.get(name, name)


def select_cases(paths, scope):
    """Union affected cases within the hosted plan, preserving broad risk gates."""
    if not paths or scope not in ("", "inference", "pipeline"):
        return
    modules, pipelines, configs = set(), {"PP-StructureV3"}, set()
    smoke = False
    for path in paths:
        if path.endswith(".md") or path == "mkdocs.yml":
            continue
        if "distributed" in path or "launch" in path:
            return
        if scope and (
            needs_distributed([path])
            or path in _TRAIN_SMOKE
            or path.startswith(
                (
                    ".github/workflows/",
                    ".ci/",
                    "tools/prepare_gpu_ci.",
                    "tools/parallel_gpu_ci.",
                    "tools/run_ocr_gpu_ci.",
                    "tools/report_gpu_ci.",
                )
            )
        ):
            return
        # The hosted job enforces collection of ordinary changed test files.
        # Keep nested module tests as signals for their own module.
        if re.fullmatch(
            r"tests/(?:[A-Za-z0-9_]+/)*test_[A-Za-z0-9_]+\.py", path
        ) and not re.match(
            r"tests/(?:modules/|repo_apis/|(?:inference/)?(?:models|pipelines)/[^/]+/)",
            path,
        ):
            continue
        if not scope:
            config = re.fullmatch(r"paddlex/configs/modules/([^/]+)/[^/]+\.yaml", path)
            source = re.fullmatch(r"(?:paddlex|tests)/modules/([^/]+)/.+\.py", path)
            if config:
                configs.add(path)
                module = config[1]
            elif source:
                module = training_module(source[1])
            elif path in _TRAIN_SMOKE:
                # Keep installation, dataset, training, eval, predict and export.
                modules.update(_SMOKE_MODELS)
                pipelines.update(_SMOKE_PIPELINES)
                continue
            else:
                return
        else:
            config = re.fullmatch(r"paddlex/configs/pipelines/([^/]+)\.yaml", path)
            if config:
                name = config[1]
                if name == "PP-StructureV3" or name in _ATTRIBUTES:
                    pipelines.add(name)
                elif name == "doc_preprocessor":
                    # PaddleTest blocks the standalone case. Use its consumers.
                    pipelines.update(PIPELINES[name])
                else:
                    source = {
                        "ts_forecast": "ts_forecasting",
                        "OCR": "ocr",
                        "3d_bev_detection": "m_3d_bev_detection",
                    }.get(name, name)
                    if name not in PIPELINES.get(source, ()):
                        # A new config may have an upstream case we don't know yet.
                        return
                    pipelines.update(PIPELINES[source])
                continue
            # The pipeline base, parallel dispatch and common components
            # span multiple groups. Leave PaddleTest's pipeline loop intact
            # so it also exercises newly enabled pipelines.
            if re.fullmatch(
                r"(?:paddlex/inference|tests(?:/inference)?)/pipelines/(?:[^/]+\.py|components/.+)",
                path,
            ):
                return
            entry = re.fullmatch(
                r"(paddlex/inference|tests(?:/inference)?)/(models|pipelines)/([^/]+)/(.+\.py)",
                path,
            )
            if not entry:
                pipelines.update(common_consumers(path))
                smoke = True
                continue
            _, kind, name, file = entry.groups()
            if kind == "pipelines":
                if name in PIPELINES:
                    pipelines.update(PIPELINES[name])
                else:
                    if name == "pp_doctranslation":
                        # Layout parsing imports the translation MarkdownResult.
                        pipelines.update(PIPELINES["layout_parsing"])
                    smoke = True
                continue
            # Classification backbones also feed detection, OCR and tables.
            if scope != "inference" or (
                name == "image_classification" and file.startswith("modeling/")
            ):
                return
            module = {
                "ts_forecasting": "ts_forecast",
                "layout_analysis": "layout_detection",
            }.get(name, name)
            if module not in CONSUMERS:
                # Some predictors are only exercised by a pipeline in PaddleTest.
                pipelines.update(PIPELINES.get(name, ()))
                if name == "image_unwarping":
                    pipelines.update(PIPELINES["doc_preprocessor"])
                elif name == "doc_vlm":
                    # SLANeXt and PP-FormulaNet share the GOT-OCR2 encoder.
                    modules.add("table_structure_recognition")
                    pipelines.update(PIPELINES["formula_recognition"])
                smoke = True
                continue

        if module not in CONSUMERS:
            return
        modules.add(module)
        if module == "object_detection":
            # Both predictors import detection transforms and postprocessing.
            modules.update({"instance_segmentation", "layout_detection"})

    for module in modules:
        pipelines.update(CONSUMERS[module])
    if scope and (
        smoke or (not modules and (scope == "inference" or len(pipelines) == 1))
    ):
        pipelines.update(_SMOKE_PIPELINES)
        if scope == "inference":
            modules.update(_SMOKE_MODELS)
    if modules or (scope == "pipeline" and len(pipelines) > 1):
        return modules, pipelines, configs


def expected_cases(ci, scope, selection):
    """Use the live PR catalog and phase exclusions, including for full PRs."""
    modules, pipelines, configs = selection
    blocked = set((ci / "black_list.txt").read_text().splitlines())
    expected = {"pipeline/" + name for name in pipelines or ()}
    predictions, training, included = set(), set(), set()
    for line in (ci / "pr_list.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        item = re.fullmatch(
            r"config_path:(paddlex/configs/modules/([^/]+)/([^/]+)\.yaml)", line
        )
        if not item:
            raise ValueError("Unexpected PaddleTest pr_list.txt format")
        path, module, model = item.groups()
        if "All:" + model in blocked:
            continue
        if module not in modules:
            if pipelines is None:  # A new training module needs a device policy.
                return
            continue
        included.add(path)
        if "Predict:" + model not in blocked:
            predictions.add(module)
            expected.add(f"{module}/{model}/predict")
        if not scope:
            expected.add(f"{module}/dataset")
            for phase in ("train", "evaluate", "export"):
                if f"{phase.capitalize()}:{model}" in blocked:
                    continue
                expected.add(f"{module}/{model}/{phase}")
                if phase == "train":
                    training.add(module)

    # An unlisted config cannot be covered by a different model in its module.
    if (
        configs - included
        or predictions != modules
        or (not scope and training != modules)
    ):
        return
    return expected


def restrict_cases(script, ci, scope, selection, *, expected=None):
    """Filter at the two PaddleTest loops and require actual completed cases."""
    modules, pipelines, _ = selection
    if expected is None:
        expected = expected_cases(ci, scope, selection)
    if not expected:
        print("GPU selection unavailable in PaddleTest. Keeping the original scope.")
        return script

    def record(text, marker, case):
        return replace_once(
            text,
            marker,
            marker + f'\n    echo "{case}" >> "$BASE_PATH/gpu_completed" || exit 1',
        )

    if modules and pipelines is not None:
        module = 'module_name=$(func_parser_value "${lines[line_num]}")'
        allowed = "|".join(sorted(modules))
        script = replace_once(
            script,
            module,
            module
            + f'\n            case "$module_name" in {allowed}) ;; *) continue ;; esac',
        )
    if modules:
        if not scope:
            script = record(
                script,
                "run_command ${check_dataset_cmd} ${module_name}",
                "$module_name/dataset",
            )
            script = record(
                script,
                "run_command ${run_mode_cmd} ${module_name}",
                "$module_name/$model_name/$mode",
            )
        else:
            script = record(
                script,
                "run_command ${offcial_model_predict_cmd} ${module_name}",
                "$module_name/$model_name/predict",
            )

    if pipelines is not None:
        call = 'check_pipeline $pipeline_name "" "" $input'
        allowed = "|".join(sorted(pipelines))
        script = replace_once(
            script,
            call,
            f'case "$pipeline_name" in {allowed}) ;; *) continue ;; esac\n    ' + call,
        )
        script = record(script, call, "pipeline/$pipeline_name")
    (ci / "gpu_expected").write_text("\n".join(sorted(expected)) + "\n")
    (ci / "gpu_completed").write_text("")
    for kind, names in (("modules", modules), ("pipelines", pipelines)):
        if names:
            print(f"GPU {kind}: {','.join(sorted(names))}")
    return script


def changed_paths(base):
    # Check the merge commit against its first parent, including both paths
    # of renames. Retain distributed coverage if the comparison is unavailable.
    if not base or not re.fullmatch(r"[a-f0-9]{40}", base):
        return []
    try:
        diff = subprocess.check_output(
            ["git", "diff", "--name-only", "--no-renames", "-z", base, "HEAD", "--"]
        )
    except (OSError, subprocess.CalledProcessError):
        return []
    return [os.fsdecode(p) for p in diff.split(b"\0") if p]


def needs_distributed(paths):
    return not paths or any(
        path.startswith(
            (
                "paddlex/repo_apis/",
                "paddlex/modules/",
                "paddlex/configs/modules/",
                "tests/repo_apis/",
                "tests/modules/",
            )
        )
        or path in {"main.py", "paddlex/engine.py", "paddlex/utils/device.py"}
        or (
            path.endswith(".py")
            and any(word in path for word in ("distributed", "launch"))
        )
        for path in paths
        if path != "paddlex/modules/base/utils/pdparams2safetensors/inference_meta.py"
    )


# Use one representative per suite on broad PRs. A module-specific change also
# exercises that module's launcher, even if another module represents the suite.
_DDP_SUITES = (
    {"image_classification": "PP-LCNet_x0_25"},
    {"semantic_segmentation": "PP-LiteSeg-T"},
    {
        "object_detection": "PicoDet-S",
        "instance_segmentation": "Mask-RT-DETR-L",
        "layout_detection": "PicoDet_layout_1x",
    },
    {
        "text_detection": "PP-OCRv4_mobile_det",
        "text_recognition": "PP-OCRv4_mobile_rec",
        "table_structure_recognition": "SLANet",
    },
)
_DDP_EVAL = {
    "text_detection",
    "text_recognition",
    "table_structure_recognition",
    "semantic_segmentation",
}
_LAUNCHERS = {
    "PaddleDetection_api/instance_seg": "instance_segmentation",
    "PaddleDetection_api/object_det": "object_detection",
    "PaddleOCR_api/text_rec": "text_recognition",
    "PaddleOCR_api/text_det": "text_detection",
    "PaddleOCR_api/table_rec": "table_structure_recognition",
}


def distributed_phases(paths, modules, expected):
    """Return exclusive phases, or None to keep the original distributed run."""
    supported = {module for suite in _DDP_SUITES for module in suite}
    if (
        modules
        - supported
        - {"ts_classification", "ts_forecast", "ts_anomaly_detection"}
    ):
        return
    affected = set()
    models = set()
    for path in paths:
        config = re.fullmatch(r"paddlex/configs/modules/([^/]+)/([^/]+)\.yaml", path)
        if config:
            module, model = config.groups()
            if f"{module}/{model}/train" not in expected:
                return
            if module in supported:
                models.add((module, model))
        elif path.startswith("paddlex/configs/modules/"):
            return
        source = re.match(r"(?:tests|paddlex)/modules/([^/]+)/", path)
        if source:
            affected.add(training_module(source[1]))
        launcher = re.match(r"(?:tests|paddlex)/repo_apis/([^/]+/[^/]+)/", path)
        if launcher and launcher[1] in _LAUNCHERS:
            affected.add(_LAUNCHERS[launcher[1]])

    for suite in _DDP_SUITES:
        active = [module for module in suite if module in modules]
        if not active:
            continue
        targets = affected.intersection(active)
        if not targets and not any(module in suite for module, _ in models):
            targets = {active[0]}
        models.update((module, suite[module]) for module in targets)

    phases = set()
    for module, model in models:
        phases.add(f"{module}/{model}/train")
        if module in _DDP_EVAL:
            phases.add(f"{module}/{model}/evaluate")
    if phases <= expected:
        return phases


def prepare_training(script, ci, paths, selection):
    """Partition a PR without changing the model or pipeline selection."""
    if not paths:
        print("GPU scope: distributed training regression")
        return script
    # None for pipelines leaves PaddleTest's full live pipeline loop untouched.
    cases = selection or (set(CONSUMERS), None, set())
    expected = expected_cases(ci, "", cases)
    if not expected:
        print("GPU selection unavailable in PaddleTest. Keeping the original scope.")
        if needs_distributed(paths):
            print("GPU scope: distributed training regression")
            return script
        print("GPU scope: two single-GPU workers")
        return prepare_parallel(script, ci)
    phases = distributed_phases(paths, cases[0], expected)
    script = restrict_cases(script, ci, "", cases, expected=expected)
    if phases is None:
        print("GPU scope: distributed training regression")
        return script
    (ci / "gpu_ddp").write_text("".join(f"{item}\n" for item in sorted(phases)))
    if phases:
        print("GPU scope: representative DDP then two single-GPU workers")
        print("GPU DDP models: " + ",".join(sorted({p.split("/")[1] for p in phases})))
    else:
        print("GPU scope: two single-GPU workers")
    return prepare_parallel(script, ci, hybrid=True)


def prepare_environment(script, *, baked, cached):
    """Reuse verified assets without removing the driver's environment checks."""
    if baked:
        script = prepare_suite_setup(script, baked=True)
    if cached:
        download = "${BASE_PATH}/tools.py --download_dataset "
        if script.count(download) != 1:
            raise ValueError("Unexpected PaddleTest dataset downloader")
        script = script.replace(download, "tools/gpu_ci_cache.py --download_dataset ")
    return script


def prepare(driver):
    configure_structure(driver.parent)
    script = prepare_driver(driver.read_text(encoding="utf-8"))
    # Manual dispatch keeps the original distributed regression path.
    scope = os.environ.get("TEST_RANGE", "")
    if not scope:
        script = isolate_model_epochs(script)
        if os.environ.get("AGILE_PULL_ID"):
            script = prepare_environment(
                script,
                baked=os.environ.get("PDX_CI_BAKED_SUITES") == "1",
                cached=Path("/ci-cache/manifest.json").is_file(),
            )
    if os.environ.get("AGILE_PULL_ID") and os.environ.get("DEVICE_ID") == "0,1":
        paths = changed_paths(os.environ.get("CI_BASE_SHA"))
        selection = select_cases(paths, scope)
        if not scope and (selection or needs_distributed(paths)):
            script = prepare_training(script, driver.parent, paths, selection)
        elif scope in ("", "inference", "pipeline"):
            if selection:
                script = restrict_cases(script, driver.parent, scope, selection)
            # The console reporter matches this line exactly. The plan shows the scope.
            print("GPU scope: two single-GPU workers")
            script = prepare_parallel(script, driver.parent, scope)
    driver.write_text(script, encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
