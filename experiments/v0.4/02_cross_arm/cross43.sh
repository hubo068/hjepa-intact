#!/bin/bash
# Usage from A10 project root: bash src/cross43.sh RUN MODE [METHOD] [paired-run]
set -euo pipefail
cd "$(dirname "$0")/.."
export RUN=${1:?new run name} CROSS43=${2:?tilt, relay, fastrelay, boundedrelay, miss or fastmiss} METHOD43=${3:-geometry}
[[ "$RUN" =~ ^[a-zA-Z0-9_-]+$ ]] && [[ ! -e runs/$RUN && ! -e logs/$RUN.log ]] || { echo "Use a fresh run ID"; exit 2; }
case "$CROSS43" in tilt|relay|fastrelay|boundedrelay|miss|fastmiss) ;; *) echo "Unknown mode"; exit 2;; esac
case "$METHOD43" in geometry|endpoint|intact) ;; *) echo "Unknown method"; exit 2;; esac
unset BATCH43 TARGETS43
if [[ -n "${4:-}" ]]; then
    [[ "$4" =~ ^[a-zA-Z0-9_-]+$ && "$CROSS43" == tilt ]] || exit 2
    export TARGETS43=$4
    test -f "runs/$TARGETS43/targets.json"
fi
export CAMERA_CHECK=1 SEED43=43
sha256sum src/{actor43,control43,run43,moves43,worker43,grasp04,scene_isaac04,sort04}.py >"logs/$RUN.sha256"
bash src/grasp04.sh > "logs/$RUN.log" 2>&1
source src/env.sh
python src/audit_cross43.py "runs/$RUN"
if [[ "$CROSS43" == tilt && "$METHOD43" == geometry && -z "${TARGETS43:-}" ]]; then
    python src/freeze43.py "runs/$RUN"
fi
