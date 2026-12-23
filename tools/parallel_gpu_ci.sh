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
    case "$1" in
        image_classification|semantic_segmentation) [[ $DEVICE_ID == 1 ]] ;;
        *) [[ $DEVICE_ID == 0 ]] ;;
    esac
}

run_suite() (
    # PaddleX's single-device training launcher sets CUDA_VISIBLE_DEVICES
    # again from Global.device. In-process prediction uses logical GPU 0.
    export CUDA_VISIBLE_DEVICES="$1" DEVICE_ID="$1"
    FIRST_ID=0
    LOCAL_RUN_WO_PIPLINE=$((1 - $1))
    MODULE_OUTPUT_PATH="$BASE_PATH/outputs/gpu$1"
    export PADDLE_PDX_CACHE_HOME="$BASE_PATH/cache-$1"
    export TMPDIR="$BASE_PATH/tmp-$1"
    mkdir -p "$MODULE_OUTPUT_PATH" "$TMPDIR" || exit 1
    train_count=0
    pipeline_count=0
    set -x
    source "$BASE_PATH/gpu_suite.sh"
)

worker() {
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

worker 0 &
first=$!
worker 1 &
second=$!
wait "$first"
a=$?
wait "$second"
b=$?
if (( a != 0 )); then exit "$a"; fi
exit "$b"
