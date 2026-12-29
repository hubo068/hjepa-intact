#!/usr/bin/env bash
# Extra runs use a previously observed panel. Do not pool with the primary screen.
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
export PYTHONPATH="$PWD/src:$PWD/runtime/traj04:$PWD/runtime/v04"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
trap 'echo $? > logs/v055d_regression.exit' EXIT
if test ! -f logs/v055d_regression.json; then python -B src/regress66.py lock; fi
pids=()
for gpu in 0 1 2 3;do
    (
        for i in {1..1440};do
            if test -e "logs/v055d_rank${gpu}_a.exit";then break;fi
            sleep 5
        done
        test "$(cat logs/v055d_rank${gpu}_a.exit)" = 0
        sleep 5
        bash src/regress66.sh "$gpu" a
    ) >"logs/v055d_reg${gpu}_a.log" 2>&1 &
    pids+=("$!")
done
ok=1
for pid in "${pids[@]}";do wait "$pid" || ok=0;done
[[ "$ok" = 1 ]]
python -B src/regress66.py score
date
