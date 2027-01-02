#!/usr/bin/env bash
# Round VIII protocol: no allocation, compute or rendering on GPU 3.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$#" == 2 ]]
export STAGE68="${2:?schedule}"
[[ "${HJ_RUN_ID:?frozen workflow}" == "$STAGE68" && "${HJ_TASK_ID:?workflow stage}" == evaluate ]]
script=probe123.py
visible=0,1,2
case "$STAGE68" in
    v056_roots123) visible=0,1; [[ "$1" =~ ^[01]$ ]] ;;
    v056_dev123|v056_pair124|v06_dev127|v06_pair127) [[ "$1" =~ ^[012]$ ]] ;;
    v06_mtdev128) script=mt128probe.py; export MT128_STAGE=dev ;;
    v06_mtpair128) script=mt128probe.py; export MT128_STAGE=pair ;;
    *) exit 2 ;;
esac

export PROJECT="$PWD" RANK66="${1:?rank}" RUN="${2}_rank${1}_a" GPU43="$1"
[[ "$RANK66" =~ ^[0-2]$ ]]
test ! -e "logs/$RUN.launcher"
source src/env.sh
gpu="$GPU43"
nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$1<1100 && $2<5 {ok=1} END{exit !ok}'
ulimit -c 0
export PYTHONPATH="$PWD/src:$PWD/runtime/traj04:$PWD/runtime/v04"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export TMPDIR="$PWD/cache/${RUN}_tmp" HOME="$PROJECT/runtime/isaac04/home"
export XDG_CACHE_HOME="$HOME/.cache" CUDA_CACHE_PATH="$HOME/.nv/ComputeCache"
mkdir -p "$TMPDIR"

trap 'echo $? > "$PROJECT/logs/$RUN.exit"' EXIT
(
    base=$PROJECT/runtime/isaac04
    cd "$base/sim"
    export CUDA_VISIBLE_DEVICES="$visible"
    unset PYTHONPATH MUJOCO_GL MUJOCO_EGL_DEVICE_ID PYOPENGL_PLATFORM
    export HOME="$base/home" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y OMNI_KIT_ALLOW_ROOT=1
    export LD_LIBRARY_PATH="$base/compat:$base/py/lib"
    export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
    export PATH="$base/labenv/bin:/usr/local/bin:/usr/bin:/bin" PYTHONNOUSERSITE=1 XDG_CACHE_HOME="$base/home/.cache"
    "$base/labenv/bin/python" -B -u "$PROJECT/src/$script" --device "cuda:$gpu" --viz none \
        "--kit_args=--allow-root --/renderer/multiGpu/enabled=false --/renderer/activeGpu=$gpu"
) >"logs/$RUN.launcher" 2>&1
echo "finished $RUN"
