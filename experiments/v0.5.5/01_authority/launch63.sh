#!/usr/bin/env bash
# Run from the project root: GPU43=0 bash src/launch63.sh v055b_xyz
set -euo pipefail
cd "$(dirname "$0")/.."
export PROJECT="$PWD" RUN="${1:?run tag}"
[[ "$RUN" =~ ^v055b_(xyz|rot|fifth|pose)(_[A-Za-z0-9_-]+)?$ ]]
source src/env.sh
gpu="${GPU43:-}"
if [[ -z "$gpu" ]]; then
    gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
          awk -F, '$2<500 && $3<5 && !found {print $1;found=1}')
fi
[[ "$gpu" =~ ^[0-3]$ ]]
nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$1<1100 && $2<5 {ok=1} END{exit !ok}'
ulimit -c 0
export PYTHONPATH="$PWD/src:$PWD/runtime/traj04:$PWD/runtime/v04"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export TMPDIR="$PWD/cache/${RUN}_tmp" HOME="$PROJECT/runtime/isaac04/home"
export XDG_CACHE_HOME="$HOME/.cache" CUDA_CACHE_PATH="$HOME/.nv/ComputeCache"
mkdir -p "$TMPDIR"
python -B src/release63.py prepare "$RUN"
trap 'echo $? > "$PROJECT/logs/$RUN.exit"' EXIT
(
    base=$PROJECT/runtime/isaac04
    cd "$base/sim"
    unset PYTHONPATH CUDA_VISIBLE_DEVICES MUJOCO_GL MUJOCO_EGL_DEVICE_ID PYOPENGL_PLATFORM
    export HOME="$base/home" OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y OMNI_KIT_ALLOW_ROOT=1
    export LD_LIBRARY_PATH="$base/compat:$base/py/lib"
    export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
    export PATH="$base/labenv/bin:/usr/local/bin:/usr/bin:/bin" PYTHONNOUSERSITE=1 XDG_CACHE_HOME="$base/home/.cache"
    "$base/labenv/bin/python" -B -u "$PROJECT/src/probe63.py" --device "cuda:$gpu" --viz none \
        "--kit_args=--allow-root --/renderer/multiGpu/enabled=false --/renderer/activeGpu=$gpu"
) >"logs/$RUN.launcher" 2>&1
python -B src/release63.py audit "$RUN"
