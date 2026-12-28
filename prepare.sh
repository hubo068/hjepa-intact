#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
trap 'echo $? > "logs/$RUN.exit"' EXIT
python -V
python -m pip freeze > "logs/$RUN.packages"
PYTHONPATH="$PWD/src:$PWD/runtime/traj04:$PWD/runtime/v04" python -m unittest discover -v -s src
if [ ! -f artifacts/v01/audit.json ]; then python src/audit.py; fi
gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2<500 && $3<5 && !found {print $1;found=1}')
test -n "$gpu" || { echo "No free GPU"; exit 2; }
export CUDA_VISIBLE_DEVICES=$gpu
echo "Feature GPU $gpu"
if [ "$(find artifacts/v01 -name 'review_*.json' | wc -l)" -lt 3 ]; then
    python src/audit.py replay > "logs/$RUN.replay" 2>&1 &
    review=$!
fi
env -u LD_LIBRARY_PATH python -X faulthandler src/features.py
if [[ -n ${review:-} ]]; then wait "$review"; fi
echo "Preparation completed"
