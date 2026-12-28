set -euo pipefail
cd "$(dirname "$0")/.."
source src/env.sh
trap 'echo $? > "logs/$RUN.exit"' EXIT
export PYTHONPATH="$PWD/src:$PWD/runtime/traj04:$PWD/runtime/v04"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
function choose_gpu {
    local gpu
    gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2<500 && $3<5 && !found {print $1;found=1}')
    test -n "$gpu" || { echo "No idle GPU"; exit 2; }
    export CUDA_VISIBLE_DEVICES=$gpu MUJOCO_EGL_DEVICE_ID=$gpu
    echo "GPU $gpu"
}
