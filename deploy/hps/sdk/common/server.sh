#!/usr/bin/env bash

set -e

export LANG='C.UTF-8'
export PADDLEX_HPS_LOGGING_LEVEL='INFO'

export PADDLEX_HPS_PIPELINE_CONFIG_PATH="${PADDLEX_HPS_PIPELINE_CONFIG_PATH:-$(realpath pipeline_config.yaml)}"

shm_default_bytes=$((100 * 1024 * 1024))
shm_growth_bytes=$((10 * 1024 * 1024))

case "${PADDLEX_HPS_PROFILE:-}" in
    "") profile_dir="" ;;
    split-layout|a800)
        profile_dir="profiles/${PADDLEX_HPS_PROFILE}"
        if [ ! -d profiles/split-layout/model_repo ] || [ ! -d "${profile_dir}/model_repo" ]; then
            echo "HPS profile ${PADDLEX_HPS_PROFILE} is unavailable in this SDK" >&2
            exit 2
        fi
        export PADDLEX_HPS_DEVICE_TYPE=cpu
        export PADDLE_PDX_CPU_NUM_THREADS="${PADDLE_PDX_CPU_NUM_THREADS:-4}"
        export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
        export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
        export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
        if [ "${PADDLEX_HPS_PROFILE}" = a800 ]; then
            shm_default_bytes=$((32 * 1024 * 1024))
            shm_growth_bytes=$((8 * 1024 * 1024))
        fi
        ;;
    *)
        echo "Unknown HPS profile: ${PADDLEX_HPS_PROFILE}" >&2
        exit 2
        ;;
esac

readonly MODEL_REPO_DIR=/paddlex/var/paddlex_model_repo

rm -rf "${MODEL_REPO_DIR}"

cp -r model_repo "${MODEL_REPO_DIR}"

if [ -n "${profile_dir}" ]; then
    cp -r profiles/split-layout/model_repo/. "${MODEL_REPO_DIR}"
    if [ "${profile_dir}" != profiles/split-layout ]; then
        cp -r "${profile_dir}/model_repo/." "${MODEL_REPO_DIR}"
    fi
fi

find "${MODEL_REPO_DIR}" -mindepth 1 -maxdepth 1 -type d -print0 | while IFS= read -r -d '' dir_; do
    if [ ! -f "${dir_}/config.pbtxt" ]; then
        if [ "${PADDLEX_HPS_DEVICE_TYPE:-gpu}" = 'gpu' ]; then
            cp -f "${dir_}/config_gpu.pbtxt" "${dir_}/config.pbtxt"
        else
            cp -f "${dir_}/config_cpu.pbtxt" "${dir_}/config.pbtxt"
        fi
    fi
done

if [ -d shared_mods ]; then
    export PYTHONPATH="$(realpath shared_mods):${PYTHONPATH}"
fi

exec tritonserver --model-repository="${MODEL_REPO_DIR}" \
    --backend-config="python,shm-default-byte-size=${shm_default_bytes},shm-growth-byte-size=${shm_growth_bytes}" \
    --log-info=1 --log-warning=1 --log-error=1
