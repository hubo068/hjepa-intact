#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
export PYTHONPATH="$PWD/src:$PWD/runtime/traj04:$PWD/runtime/v04"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
trap 'echo $? > logs/v055h_all.exit' EXIT
for try in {1..1680};do
    if test -s logs/v055g_pipeline.exit;then break;fi
    sleep 10
done
test "$(cat logs/v055g_pipeline.exit)" = 0
date
CUDA_VISIBLE_DEVICES=0 python -B -u src/feedback69.py screen
pids=()
for g in 0 1 2 3;do
    bash src/launch70.sh "$g" a >"logs/v055h_rank${g}_a.log" 2>&1 &
    pids+=("$!")
done
ok=1
for p in "${pids[@]}";do wait "$p" || ok=0;done
[[ "$ok" = 1 ]]
python -B src/clock70.py score
date
echo TIMING_OK
