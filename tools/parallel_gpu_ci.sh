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

# Sourced by the prepared PaddleTest driver after its single shared install.
# Keep module-level dataset preparation and all consumers on the same card.
set +x
bash -n "$BASE_PATH/gpu_suite.sh" || exit 1

owns_module() {
    case "${TEST_RANGE:-}" in
        pipeline) return 1 ;;
        inference) [[ $DEVICE_ID == 0 ]]; return ;;
    esac
    case "$1" in
        image_classification|semantic_segmentation) [[ $DEVICE_ID == 1 ]] ;;
        *) [[ $DEVICE_ID == 0 ]] ;;
    esac
}

# Pipeline-only PRs keep the document models on one card so their
# weights are downloaded once. New pipelines run on the other card.
owns_pipeline() {
    # A selected set can consist entirely of document pipelines. Give
    # PP-StructureV3 its own worker and keep the remaining cases together.
    if [[ -f "$BASE_PATH/gpu_expected" ]]; then
        if [[ $1 == PP-StructureV3 ]]; then
            [[ $DEVICE_ID == 0 ]]
        else
            [[ $DEVICE_ID == 1 ]]
        fi
        return
    fi
    case "$1" in
        OCR|PP-StructureV3|layout_parsing|table_recognition|seal_recognition|formula_recognition|doc_preprocessor)
            [[ $DEVICE_ID == 0 ]] ;;
        *) [[ $DEVICE_ID == 1 ]] ;;
    esac
}

run_suite() (
    # PaddleX's single-device training launcher sets CUDA_VISIBLE_DEVICES
    # again from Global.device. In-process prediction uses logical GPU 0.
    export CUDA_VISIBLE_DEVICES="$1" DEVICE_ID="$1"
    FIRST_ID=0
    LOCAL_RUN_WO_PIPLINE=$((1 - $1))
    # Both pipeline workers need to reach the pipeline loop. In inference
    # mode GPU 0 runs official predictions while GPU 1 runs all pipelines.
    if [[ ${TEST_RANGE:-} == pipeline ]]; then LOCAL_RUN_WO_PIPLINE=0; fi
    export PADDLE_PDX_MODEL_SOURCE="${PADDLE_PDX_MODEL_SOURCE:-bos}"
    MODULE_OUTPUT_PATH="$BASE_PATH/outputs/gpu$1"
    # Framework-specific downloaders also write directly under HOME.
    export HOME="$BASE_PATH/home-$1"
    export XDG_CACHE_HOME="$HOME/.cache"
    export PADDLE_HOME="$XDG_CACHE_HOME/paddle"
    export PADDLE_PDX_CACHE_HOME="$BASE_PATH/cache-$1"
    export TMPDIR="$BASE_PATH/tmp-$1"
    mkdir -p "$MODULE_OUTPUT_PATH" "$TMPDIR" "$XDG_CACHE_HOME" || exit 1
    if [[ -f /ci-cache/manifest.json ]]; then
        python "$BASE_PATH/../tools/gpu_ci_cache.py" || exit 1
    fi
    train_count=0
    predict_count=0
    pipeline_count=0
    set -x
    source "$BASE_PATH/gpu_suite.sh"
)

worker() {
    # Keep both sides of the pipe in this worker’s process group.
    set +m
    local status
    run_suite "$1" 2>&1 | while IFS= read -r line || [[ -n $line ]]; do
        printf 'GPU%s|%s\n' "$1" "$line"
    done
    local codes=("${PIPESTATUS[@]}")
    status=${codes[0]}
    if (( status == 0 )); then status=${codes[1]}; fi
    echo "GPU$1 exit $status"
    return "$status"
}

# Each worker owns a process group, including the log forwarder. Stop the
# sibling if one worker exhausts its retries. Keep the first failure code.
set -m
worker 0 &
first=$!
worker 1 &
second=$!
while kill -0 "$first" 2>/dev/null && kill -0 "$second" 2>/dev/null; do
    sleep 1
done
if kill -0 "$first" 2>/dev/null; then
    finished=$second
    other=$first
else
    finished=$first
    other=$second
fi
wait "$finished"
status=$?
if (( status != 0 )); then
    if kill -0 "$other" 2>/dev/null; then
        kill -TERM -- "-$other" 2>/dev/null || true
    fi
    exit "$status"
fi
wait "$other"
exit $?
