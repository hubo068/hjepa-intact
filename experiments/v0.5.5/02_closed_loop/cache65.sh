#!/usr/bin/env bash
# Prepare observed trajectories only as their main simulator runs finish.
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
export PYTHONPATH="$PWD/src:$PWD/runtime/traj04:$PWD/runtime/v04"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export CUDA_VISIBLE_DEVICES="${1:?GPU}"
shift
for tag in "$@"; do
    [[ "$tag" =~ ^(train0[0-6]|dev)$ ]]
    path="logs/v055c_${tag}_sort.exit"
    for t in {1..360}; do
        test ! -e "$path" || break
        sleep 5
    done
    [[ "$(cat "$path")" == 0 ]]
    if test ! -e "cache/v055c/$tag.json"; then
        date
        python -B -u src/extract65.py "$tag"
    fi
done
date
echo CACHE_READY
