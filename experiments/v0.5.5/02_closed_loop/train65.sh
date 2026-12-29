#!/usr/bin/env bash
# Run after fit65.py lock. The only accepted data are fixed before this stage.
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
export PYTHONPATH="$PWD/src:$PWD/runtime/traj04:$PWD/runtime/v04"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
trap 'echo $? > logs/v055c_fit.exit' EXIT
for t in {1..360}; do
    if [[ -e cache/v055c/dev.json ]] && [[ $(find cache/v055c -name 'train??.json'|wc -l) == 7 ]];then break;fi
    sleep 5
done
for g in 0 1 2 3; do
    grep -q CACHE_READY "logs/v055c_cache$g.log"
done
date
if test ! -e runs/v055c_calibration.json; then
    python -B src/calibrate65.py 00 01 02 03 04 05 06 --output runs/v055c_calibration.json \
        --cache cache/v055c_calibration >logs/v055c_calibration.log
fi
pids=()
for g in 0 1 2; do
    CUDA_VISIBLE_DEVICES="$g" python -B -u src/fit65.py "$g" >>"logs/v055c_fit$g.log" 2>&1 &
    pids+=("$!")
done
ok=1
for pid in "${pids[@]}"; do wait "$pid" || ok=0; done
[[ "$ok" = 1 ]]
python -B src/fit65.py summary
date
echo FIT_COMPLETE
