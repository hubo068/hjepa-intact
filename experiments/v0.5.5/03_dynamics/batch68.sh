#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
export PYTHONPATH="$PWD/src:$PWD/runtime/traj04:$PWD/runtime/v04"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
name="${1:?stage}"
[[ "$name" =~ ^(pilot|main|extra)$ ]]
test ! -e "logs/v055f_${name}_all.exit"
trap 'echo $? > "logs/v055f_${name}_all.exit"' EXIT
date
if test "$name" = pilot;then
    test "$(cat logs/v055f_fit.exit)" = 0
    python -B src/schedule68.py lock
fi
pids=()
for g in 0 1 2 3;do
    bash src/launch68.sh "$g" "$name" a >"logs/v055f_${name}_rank${g}_a.log" 2>&1 &
    pids+=("$!")
done
ok=1
for p in "${pids[@]}";do wait "$p" || ok=0;done
[[ "$ok" = 1 ]]
date
echo COMPLETE
