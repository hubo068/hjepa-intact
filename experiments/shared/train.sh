#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
trap 'echo $? > "logs/$RUN.exit"' EXIT
select_gpu() {
    local gpu
    gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2<500 && $3<5 && !found {print $1;found=1}')
    test -n "$gpu" || { echo "No idle GPU"; exit 2; }
    export CUDA_VISIBLE_DEVICES=$gpu
    echo "Selected GPU $gpu"
}
PYTHONPATH="$PWD/src:$PWD/runtime/traj04:$PWD/runtime/v04" python -m unittest discover -s src -v
select_gpu
python src/train.py overfit "$RUN"
echo "Waiting for complete DINO cache"
for _ in $(seq 1 180); do
    if test -f cache/dino_s16_rgb224_v1/complete.json; then break; fi
    sleep 10
done
test -f cache/dino_s16_rgb224_v1/complete.json
select_gpu
python src/train.py full "$RUN"
sha256sum runs/"$RUN"/*/best.pt > "logs/$RUN.models.sha256"
echo "Training finished"
