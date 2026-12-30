#!/usr/bin/env bash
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

# AI Studio model 56907 provides the benchmark weights and reference logs.
set -euo pipefail

model=${1:?Usage: run_mambavision.sh MODEL [weights|train|infer|all]}
stage=${2:-all}
case "$stage" in
    weights|train|infer|all) ;;
    *) echo "Expected weights, train, infer or all" >&2; exit 2 ;;
esac
if [[ ! "$model" =~ ^MambaVision_[a-zA-Z0-9_]+$ && ! ( "$model" == all && "$stage" == weights ) ]]; then
    echo "Expected a MambaVision model name or 'all weights'" >&2; exit 2
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cases=train_benchmark/image_classification
if [[ "$stage" != weights ]]; then
    [[ "${MV_DEVICE:-}" =~ ^gpu:[0-9]+$ ]] || {
        echo "Choose one physical GPU, e.g. MV_DEVICE=gpu:2" >&2; exit 2; }
    [[ "${MV_OUTPUT:-}" == /* && "${MV_DATASET:-}" == /* ]] || {
        echo "Set absolute MV_OUTPUT and MV_DATASET paths" >&2; exit 2; }
    [[ -d "$root/$cases/$model" ]] || {
        echo "Missing benchmark case for $model" >&2; exit 2; }
    if [[ "$stage" != infer && -d "$MV_OUTPUT/$model/scripts/train_log" ]] ||
       [[ "$stage" != train && -d "$MV_OUTPUT/$model/scripts/infer_log" ]]; then
        echo "Choose a fresh MV_OUTPUT for this stage" >&2; exit 2
    fi
    if [[ "$stage" != infer && ! "${MV_STEPS:-1000}" =~ ^[1-9][0-9]*$ ]]; then
        echo "MV_STEPS must be a positive integer" >&2; exit 2
    fi
    export MV_DEVICE MV_OUTPUT MV_DATASET
fi

# A pre-downloaded model space can be used without a network connection.
if [[ -z "${MV_WEIGHTS_DIR:-}" ]]; then
    if [[ -n "${MV_SPACE_DIR:-}" ]]; then
        MV_WEIGHTS_DIR="$MV_SPACE_DIR/weights"
    else
        MV_WEIGHTS_DIR="$HOME/.cache/paddlex/mambavision"
    fi
fi
MV_WEIGHTS_DIR=$(realpath -m "$MV_WEIGHTS_DIR")
export MV_WEIGHTS_DIR
cd "$root"
utils=tests/cinn/mambavision
if [[ "$stage" != weights ]]; then
    (cd "$MV_DATASET" && sha256sum --check "$root/$utils/lists.sha256")
fi
python "$utils/weights.py" "$model" "$MV_WEIGHTS_DIR"
if [[ "$stage" == weights ]]; then exit 0; fi

export MODEL_REPO_ROOT="$root" PROFILING_TIMER_ONLY=no
export PADDLE_PDX_PADDLECLAS_PATH="${PADDLE_PDX_PADDLECLAS_PATH:-$root/paddlex/repo_manager/repos/PaddleClas}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${MV_DEVICE#gpu:}"
export PYTHONDONTWRITEBYTECODE=1
unset MV_BATCH_SIZE
export MV_STEPS="${MV_STEPS:-1000}" GLOG_minloglevel=0
export FLAGS_cinn_parallel_compile_thread="${FLAGS_cinn_parallel_compile_thread:-6}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TRAIN_LOG_DIR="$MV_OUTPUT/benchmark_logs" LOG_PATH_INDEX_DIR="$MV_OUTPUT/benchmark_logs"
if [[ "$stage" != infer ]]; then
    mkdir -p "$TRAIN_LOG_DIR"
    for mode in dynamicTostatic dynamic; do
        files=("$cases/$model/${model}"_bs*_fp32_DP_N1C1_"$mode".sh)
        [[ ${#files[@]} == 1 && -f "${files[0]}" ]] || {
            echo "Expected one $mode case for $model" >&2; exit 2; }
        bash "${files[0]}"
    done
fi
if [[ "$stage" != train ]]; then
    python "$utils/infer.py" "$model"
fi
