#!/usr/bin/env bash
# Post-run evaluation. Source from project root, after starting lane50 and reserve50.
set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
export PYTHONPATH="$PWD/src:$PWD/runtime/v04:$PWD/runtime/traj04"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
wait_for_runs() {
  local logfile="$1" pattern="$2"
  for i in $(seq 1 460); do
    if grep -q 'Traceback' "$logfile"; then tail -18 "$logfile"; return 1; fi
    if grep -q "$pattern" "$logfile"; then return 0; fi
    sleep 15
  done
  return 1
}
check_hashes() {
  sha256sum --quiet -c logs/v050_paired100.sha256
  sha256sum --quiet -c logs/v050_settled.sha256
  sha256sum --quiet -c logs/v050_audit.sha256
}
trap 'echo $? > logs/v050_evaluate.exit' EXIT
check_hashes
date
wait_for_runs logs/v050_paired100.queue 'COMPLETE 400'
echo START_PRIMARY
date
python src/scale50.py --arms 4 --audit
python src/factorial50.py
python src/diagnose50.py
python src/pairsplot50.py
echo AUDITED_PRIMARY
date
wait_for_runs logs/v050_settled.queue 'COMPLETE MATCHED 100'
check_hashes
python src/matched50.py
echo AUDITED_MATCHED
date
for i in $(seq 1 90); do
  gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2<1100 && $3<5 && !found {print $1;found=1}')
  if [[ -n "$gpu" ]]; then break; fi
  sleep 6
done
test -n "$gpu"
echo "Replaying measurements on GPU $gpu"
export CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu"
python src/replay50.py
check_hashes
date
echo FINISHED_AUDIT
