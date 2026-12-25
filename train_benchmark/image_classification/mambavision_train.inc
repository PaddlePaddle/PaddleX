# Sourced by the per-model cases and by train_benchmark.sh.
export fp_item=fp32 run_mode=DP device_num=N1C1
export batch_size="${MV_BATCH_SIZE:-$batch_size}"
export model_name="${model_item}_bs${batch_size}_${fp_item}_${run_mode}"
export job_name="PaddleX_image_classification_${model_name}_${device_num}_${model_type}"
export skip_steps=10 keyword="ips:" convergence_key="step_loss:" speed_unit="samples/s"
# The official analyzer needs >10 measured points after warm-up and trimming.
export is_large_model=False
if (( ${MV_STEPS:-50} <= 20 )); then export skip_steps=0; fi
if (( ${MV_STEPS:-50} <= 10 )); then export is_large_model=True; fi
export log_file="${TRAIN_LOG_DIR:-$PWD}/${job_name}_log"
export speed_log_file="${LOG_PATH_INDEX_DIR:-$PWD}/${job_name}_speed"
export distributed_train_logs="${MODEL_REPO_ROOT:-$PWD}/output/${job_name}/distributed_train_logs"
# The benchmark dispatcher sets CUDA_VISIBLE_DEVICES=0 for N1C1.
export MV_DEVICE="${MV_DEVICE:-gpu:${CUDA_VISIBLE_DEVICES:-0}}"
if [[ "$MV_DEVICE" == gpu:* ]]; then export CUDA_VISIBLE_DEVICES="${MV_DEVICE#gpu:}"; fi
python "$(dirname "${BASH_SOURCE[0]}")/mambavision_benchmark.py" "$model_item" "$model_type" \
    --batch-size "$batch_size" --log "$log_file" || exit $?
