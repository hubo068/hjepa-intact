#!/usr/bin/env bash
# One Isaac process per take. Policies receive their original job configuration.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 3 && "$1" == 3 && "$2" == /* && "$3" == /* ]]
gpu="$1"
out="$(realpath -e "$2")"
schedule="$(realpath -e "$3")"
[[ -d "$out" && "$out" == "$(realpath -e "${HJ_TASK_DIR:?}")" && -f "$schedule" ]]
test ! -e "$out/hl_complete.json"
test ! -e "$out/hl_sim.log"
source src/env.sh
export PROJECT="$PWD" GPU43="$gpu" HL_SCHEDULE="$schedule" HJ_TASK_DIR="$out"
export TMPDIR="$out/isaac_tmp"
mkdir "$TMPDIR"
ulimit -c 0
(
    nvidia-smi -i "$gpu" --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, -v gpu="$gpu" '{print}
            $1==gpu && $2~/^ *[0-9]+ *$/ && $3~/^ *[0-9]+ *$/ && $2+0<1100 && $3+0<5 {ok=1}
            END{exit !(NR==1 && ok)}'
    base="$PROJECT/runtime/isaac04"
    cd "$base/sim"
    unset PYTHONPATH CUDA_VISIBLE_DEVICES MUJOCO_GL MUJOCO_EGL_DEVICE_ID PYOPENGL_PLATFORM
    export HOME="$base/home" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y OMNI_KIT_ALLOW_ROOT=1
    export LD_LIBRARY_PATH="$base/compat:$base/py/lib" CUDA_CACHE_PATH="$HOME/.nv/ComputeCache"
    export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
    export PATH="$base/labenv/bin:/usr/local/bin:/usr/bin:/bin" PYTHONNOUSERSITE=1 XDG_CACHE_HOME="$HOME/.cache"
    "$base/labenv/bin/python" -B -u "$PROJECT/src/shift50_record.py" --device "cuda:$gpu" --viz none \
        "--kit_args=--allow-root --/renderer/multiGpu/enabled=false --/renderer/activeGpu=$gpu"
) >"$out/hl_sim.log" 2>&1
# A native shutdown can terminate Python before it propagates an exception.
test -s "$out/hl_complete.json"
