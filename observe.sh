#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
trap 'echo $? > "logs/$RUN.exit"' EXIT
BASE=${BASE:-train_20261226_183620}
sha256sum -c "logs/$BASE.models.sha256"
test -s "runs/$BASE/comparison.json"
PYTHONPATH="$PWD/src:$PWD/runtime/traj04:$PWD/runtime/v04" python -m unittest discover -s src -v
gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2<500 && $3<5 && !found {print $1;found=1}')
test -n "$gpu" || { echo "No idle GPU"; exit 2; }
export CUDA_VISIBLE_DEVICES=$gpu
echo "Selected GPU $gpu"
python src/observe.py "$RUN" "$BASE"
sha256sum runs/"$RUN"/*/best.pt > "logs/$RUN.models.sha256"
echo "Observation experiment finished"
