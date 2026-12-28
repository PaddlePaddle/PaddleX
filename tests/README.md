# Placing tests for PaddleX GPU CI

The hosted selector in [gpu_v100_ci.yml](../.github/workflows/gpu_v100_ci.yml)
chooses the CPU suite and the broad GPU scope. Keep tests next to related
tests under the directory that mirrors the code.

| Code | Preferred test directory |
| --- | --- |
| `paddlex/modules/<module>/` | `tests/modules/<module>/` |
| `paddlex/inference/models/<model>/` | `tests/inference/models/<model>/` or `tests/models/<model>/` |
| `paddlex/inference/pipelines/<pipeline>/` | `tests/inference/pipelines/<pipeline>/` or `tests/pipelines/<pipeline>/` |

For example, place a table recognition pipeline regression under
`tests/pipelines/table_recognition/`. A flat file such as
`tests/pipelines/test_table_recognition_shapes.py` can also match when
the same PR changes the corresponding source directory. A root-level test
without a recognized mapping can trigger the full suite.

## Reviewing a selected run

The GPU job lists the modules and pipelines it selected. The
[PaddleTest adapter](../tools/prepare_gpu_ci.py) uses the merge commit's
first parent and checks both paths of a rename. It combines known changes
within the selected scope. Unmapped code, shared backbones and mixed
training and inference changes keep the broader scope. The separate OCR
runner retains its own selection rules.

For a training change, the adapter keeps the module's PR models and the
original device settings. A changed model configuration must be in the
downloaded PaddleTest PR list to narrow the run. Selected runs check
completed model phases and downstream pipelines against the expected list.
A missing or duplicate case fails CI.

When adding a mapping, check shared imports and pipeline configurations,
add positive and fallback tests in [test_parallel_gpu_ci.py](test_parallel_gpu_ci.py),
and compare the selected commands with the full suite on the same source.
Manual and nightly dispatches retain the full distributed regression.
