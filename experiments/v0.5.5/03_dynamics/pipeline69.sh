#!/usr/bin/env bash
# pilot and assessment are write-once. An interrupted fit can resume completed models.
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
export PYTHONPATH="$PWD/src:$PWD/runtime/traj04:$PWD/runtime/v04"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
trap 'echo $? > logs/v055g_pipeline.exit' EXIT
date
for try in {1..480};do
    if test -s logs/v055f_pilot_all.exit;then break;fi
    sleep 10
done
test "$(cat logs/v055f_pilot_all.exit)" = 0
if ! test -e runs/v055f_pilot/results.json;then python -B -u src/select68.py final;fi
pids=()
for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="$gpu" python -B -u src/extract68.py "$gpu" >>"logs/v055g_features$gpu.log" 2>&1 &
    pids+=("$!")
done
ok=1
for p in "${pids[@]}";do wait "$p" || ok=0;done
[[ "$ok" = 1 ]]
date
if ! test -s logs/v055g_fit.json;then python -B src/train69.py lock;fi
pids=()
for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="$gpu" python -B -u src/train69.py "$gpu" >>"logs/v055g_train$gpu.log" 2>&1 &
    pids+=("$!")
done
ok=1
for p in "${pids[@]}";do wait "$p" || ok=0;done
[[ "$ok" = 1 ]]
date
if ! test -e runs/v055g_fit/summary.json;then python -B src/train69.py verify;fi
if ! test -e logs/v055g_screen.json;then python -B src/screen69.py lock;fi
date
test ! -e logs/v055f_main_all.log
bash src/batch68.sh main >logs/v055f_main_all.log 2>&1 &
p=$!
python -B -u src/score69.py >logs/v055g_audit.log 2>&1 &
a=$!
wait "$p"
wait "$a"
date
echo MAIN_OK
