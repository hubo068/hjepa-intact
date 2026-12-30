#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
export PYTHONPATH="$PWD/src:$PWD/runtime/traj04:$PWD/runtime/v04" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
trap 'echo $? > logs/v055f_fit.exit' EXIT
date
python -B src/pilot68.py lock
CUDA_VISIBLE_DEVICES=0 python -B -u src/pilot68.py -1
jobs=()
for gpu in 0 1 2 3;do
    CUDA_VISIBLE_DEVICES="$gpu" python -B -u src/pilot68.py "$gpu" >"logs/v055f_fit$gpu.log" 2>&1 &
    jobs+=("$!")
done
for pid in "${jobs[@]}";do wait "$pid";done
python -B src/pilot68.py verify
date
echo FIT_OK
