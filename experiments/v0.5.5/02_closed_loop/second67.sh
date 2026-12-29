#!/usr/bin/env bash
# Only after the primary panel and the engineering regressions release the GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
export PYTHONPATH="$PWD/src:$PWD/runtime/traj04:$PWD/runtime/v04"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
trap 'echo $? > logs/v055e_run.exit' EXIT
test -s logs/v055e_plan.json
for name in screen regression; do
    for try in {1..720}; do
        if test -s "logs/v055d_${name}.exit";then break;fi
        sleep 10
    done
    test "$(cat "logs/v055d_${name}.exit")" = 0
done
date
pids=()
for rank in 0 1 2 3; do
    bash src/launch67.sh "$rank" a >"logs/v055e_rank${rank}_a.log" 2>&1 &
    pids+=("$!")
done
ok=1
for pid in "${pids[@]}";do wait "$pid" || ok=0;done
[[ "$ok" = 1 ]]
python -B src/assess67.py score
date
echo V055E_COMPLETE
