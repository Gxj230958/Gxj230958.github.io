#!/usr/bin/env bash
set -eo pipefail
code=$(cd "$(dirname "$0")" && pwd)
repo=$(dirname "$code")
task=$1
shift
source /usr/local/Ascend/cann/set_env.sh
export PYTHONHASHSEED=37 TORCH_DEVICE_BACKEND_AUTOLOAD=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export STUDY_CODE="$code" STUDY_PYTHON="$repo/.venv/bin/python"
model=${QWEN_MODEL_DIR:-}
traces=${MOONCAKE_TRACE_DIR:-}
if [[ "$task" == checkpoint-report ]]; then
    exec "$STUDY_PYTHON" "$code/checkpoint_report.py" "$@"
fi
if [[ "$task" == report ]]; then
    exec "$STUDY_PYTHON" "$code/report.py" "$@"
fi
STUDY_OVERLAY=$(mktemp -d)
export STUDY_OVERLAY
trap 'rm -r -- "$STUDY_OVERLAY"' EXIT
bash "$code/prepare.sh" "$STUDY_OVERLAY"
if [[ "$task" == check || "$task" == checkpoint-check ]]; then
    pair=$1
    shift
    export STUDY_CPUS=$("$STUDY_PYTHON" -c 'import os; print(",".join(map(str,sorted(os.sched_getaffinity(0))[:8])))')
    script=check_engine.py
    if [[ "$task" == checkpoint-check ]]; then script=hot_check.py; fi
    bash "$code/replica.sh" "$pair" "$code/$script" "$model" "$@"
elif [[ "$task" == check-cluster ]]; then
    "$STUDY_PYTHON" "$code/check_cluster.py" --model "$model" "$@"
elif [[ "$task" == checkpoint-fairness ]]; then
    "$STUDY_PYTHON" "$code/checkpoint_fairness.py" --model "$model" "$@"
elif [[ "$task" == checkpoints ]]; then
    "$STUDY_PYTHON" "$code/checkpoint_trial.py" --model "$model" --traces "$traces" "$@"
elif [[ "$task" == study || "$task" == pilot ]]; then
    "$STUDY_PYTHON" "$code/$task.py" --model "$model" --traces "$traces" "$@"
else
    echo "Expected check, check-cluster, pilot, study or report" >&2
    exit 2
fi
