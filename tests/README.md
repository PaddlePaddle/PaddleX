# Placing tests for PaddleX GPU CI

The hosted selector in [gpu_v100_ci.yml](../.github/workflows/gpu_v100_ci.yml)
chooses the CPU suite and the broad GPU scope. Keep tests next to related
tests under the directory that mirrors the code.

| Code | Preferred test directory |
| --- | --- |
| `paddlex/modules/<module>/` | `tests/modules/<module>/` |
| `paddlex/inference/models/<model>/` | `tests/inference/models/<model>/` or `tests/models/<model>/` |
| `paddlex/inference/pipelines/<pipeline>/` | `tests/inference/pipelines/<pipeline>/` or `tests/pipelines/<pipeline>/` |

For example, place table recognition regressions under
`tests/pipelines/table_recognition/`. An ordinary flat test such as
`tests/test_table_shapes.py` can accompany the source without expanding
GPU coverage to unrelated training modules. CI checks the pytest report
for at least one executed test in each required file. Use simple Python
module names. A deleted test cannot satisfy a CPU-only exemption.

## Reviewing a selected run

Read **Select tests** for the scope and required CPU tests. The GPU job
lists the actual modules and pipelines selected from the downloaded
PaddleTest catalog. Both selectors compare the merge commit with its
first parent and consider both paths of a rename.

| Change | GPU coverage |
| --- | --- |
| OCR, document preprocessing or layout | Union of the matching OCR groups. Model lookup and HPI metadata changes can accompany these groups with the metadata CPU test and extra OCR coverage. |
| Known models or pipelines | Affected modules and downstream pipelines, including shared detection consumers. |
| Shared inference or unrecognized low-risk code | Representative text recognition and time-series predictions, image classification, OCR and PP-StructureV3. Mapped consumers stay in the selection. |
| Shared pipeline base, parallel scheduler or components | All active PaddleTest pipelines, with official predictions for mixed inference changes. |
| Pipeline-only changes outside the map | Representative pipelines including PP-StructureV3. Unknown pipeline configurations keep the broader suite. |
| Known training modules | Dataset checks and every available PR model phase for those modules, with distributed checks for the affected launchers. |
| Package metadata (including `paddlex/version.py`) or selected training helpers | Representative text recognition and time-series training with evaluation, prediction, export and downstream pipelines. |
| Package initialization, CLI and installation entry points, training infrastructure, launchers, mixed training and inference, or GPU execution logic | Broad regression. Manual and nightly dispatches retain full distributed coverage. |

The [PaddleTest adapter](../tools/prepare_gpu_ci.py) keeps broad inference
coverage for shared classification backbones. A changed model configuration
must appear in the downloaded PR list to narrow training. Selected runs
compare completed model phases and downstream pipelines with the expected
list. Training selection respects PaddleTest's per-phase exclusions and
requires at least one trainable model and one prediction per module.
Missing or duplicate cases fail CI. Smoke cases check common
execution paths. They cannot guarantee coverage of a model absent from
PaddleTest, so include focused regression tests with new functionality.

Each training model starts with the module's default epoch count. PaddleTest
can still override that value for individual models, such as PP-YOLOE.

For PRs requiring distributed training, the [GPU workers](../tools/parallel_gpu_ci.sh)
reserve both devices for one representative per selected multi-GPU suite.
Broad changes use PP-LCNet_x0_25, PicoDet-S, PP-LiteSeg-T and
PP-OCRv4_mobile_det. Changes to a specific module, launcher or listed YAML
select its own representative or model. PaddleSeg and PaddleOCR also run
distributed evaluation for those models. PaddleTS stays on one device.

Only after the distributed phases pass do two single-GPU workers claim
whole modules and individual pipelines. They reuse the checked datasets
and trained weights and run the remaining phases and artifact checks once.
The step summary lists the distributed phases separately. Manual and nightly
runs retain the original device matrix. Missing diffs or unavailable
representatives also retain the original distributed execution.

The [OCR runner](../tools/run_ocr_gpu_ci.py) checks all selected models
before starting downstream pipelines. With two GPUs, it runs layout parsing
and PP-StructureV3 on separate devices. The workers share verified sample
images and keep independent model caches. Each case runs in a fresh process.
During CI self-tests, the full PaddleTest suite runs PP-StructureV3 once.

When adding a mapping, check shared imports and pipeline configurations,
add positive and fallback tests in [test_gpu_ci_scope.py](test_gpu_ci_scope.py)
and [test_parallel_gpu_ci.py](test_parallel_gpu_ci.py), and compare the
selected commands with the full suite on the same source.

## Nightly GPU status

The scheduled workflow dispatches a distributed regression on `develop`
when the GPU queue is idle. A full dispatch on that branch publishes
**Nightly / GPU Regression** on its tested commit. The status links to the
GPU run. A later schedule can repair a missing result for the current
commit without repeating a successful regression. Scheduling and reporting
changes alone require [the nightly tests](test_nightly_gpu.py) on CPU.

### GPU environment

The reviewed runner selects a fixed image for each disposable container.
Ordinary prediction jobs can reuse Paddle. Training jobs can also reuse the
suite sources, packages and compiled operators after the image validates
the installation inputs against the checkout. The editable install still
uses the code under test. Dispatches, dependency, installer, suite API and
native operator changes take the cold path. Module YAML changes also bypass
the snapshot so a new weight URL with the same filename gets exercised.
Keep the cold path working on runners without accelerated images.

PRs can consume a host-verified read-only asset snapshot at `/ci-cache`.
Each worker uses writable local directories and private copies of mutable
datasets. Missing assets use the normal downloader. The GPU workflow sets
BOS as the preferred model source for every scope, including dispatches.
