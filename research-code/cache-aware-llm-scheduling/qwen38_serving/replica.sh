#!/usr/bin/env bash
set -eo pipefail
pair=$1
shift
source /usr/local/Ascend/cann/set_env.sh
source /vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash
export PYTHONPATH="$STUDY_CODE:$STUDY_OVERLAY:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONHASHSEED=37
status=$(npu-smi info)
printf '%s\n' "$status"
"$STUDY_PYTHON" "$STUDY_CODE/idle.py" "$pair" <<< "$status"
export ASCEND_RT_VISIBLE_DEVICES="$pair"
exec taskset -c "$STUDY_CPUS" "$STUDY_PYTHON" "$@"
