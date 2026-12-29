#!/usr/bin/env bash
# Run from project root with an unused identifier. No changes to standard launches.
set -euo pipefail
gpu=$1
[[ "$gpu" == 0 || "$gpu" == 1 ]]
export RUN="v054c_slip_g${gpu}_${2:-a}"
[[ "$RUN" =~ ^v054c_slip_g[01]_[a-z0-9]+$ ]]
test ! -e "logs/$RUN.exit"
mkdir "runs/$RUN"
source src/v04env.sh
nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$1<1100 && $2<5 {ok=1} END{exit !ok}'
export PROJECT=$PWD
base=$PWD/runtime/isaac04
trap 'echo $? > "$PROJECT/logs/$RUN.exit"' EXIT
cd "$base/sim"
ulimit -c 0
unset PYTHONPATH CUDA_VISIBLE_DEVICES MUJOCO_GL MUJOCO_EGL_DEVICE_ID PYOPENGL_PLATFORM
export HOME=$base/home OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y OMNI_KIT_ALLOW_ROOT=1 LD_LIBRARY_PATH=$base/compat:$base/py/lib VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json PATH=$base/labenv/bin:/usr/local/bin:/usr/bin:/bin PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$base/home/.cache
"$base/labenv/bin/python" -u "$PROJECT/src/slip59.py" --device cuda:$gpu --viz none "--kit_args=--allow-root --/renderer/multiGpu/enabled=false --/renderer/activeGpu=$gpu"
