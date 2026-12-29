#!/usr/bin/env bash
# Wait only for these known training/completion files. No queueing on busy GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
export PYTHONPATH="$PWD/src:$PWD/runtime/traj04:$PWD/runtime/v04"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
trap 'echo $? > logs/v055d_screen.exit' EXIT
for i in {1..360}; do
    if [[ -e logs/v055c_fit.exit ]];then break;fi
    sleep 5
done
test "$(cat logs/v055c_fit.exit)" = 0
for name in iso0 rank1 iso2 rank3;do test "$(cat logs/v055c_$name.exit)" = 0;done
python -B src/plan66.py lock
date
pids=()
for g in 0 1 2 3; do
    bash src/launch66.sh "$g" a >"logs/v055d_rank${g}_a.log" 2>&1 &
    pids+=("$!")
done
ok=1
for pid in "${pids[@]}";do wait "$pid" || ok=0;done
[[ "$ok" = 1 ]]
python -B src/audit66.py final
date
echo SCREEN_COMPLETE
