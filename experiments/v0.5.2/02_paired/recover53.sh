source src/v04env.sh
if [ -n "${GPU43:-}" ]; then
    [[ "$GPU43" =~ ^[0-3]$ ]]
    nvidia-smi -i "$GPU43" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$1<1100 && $2<5 {ok=1} END{exit !ok}'
    export CUDA_VISIBLE_DEVICES=$GPU43
    echo "GPU $GPU43"
else
    choose_gpu
fi
gpu=$CUDA_VISIBLE_DEVICES
ulimit -c 0
export PROJECT=$PWD
test -s "logs/${STUDY_TAG}_start.json"
base=$PWD/runtime/isaac04
trap 'echo $? > "$PROJECT/logs/$RUN.exit"' EXIT
cd "$base/sim"
unset PYTHONPATH CUDA_VISIBLE_DEVICES MUJOCO_GL MUJOCO_EGL_DEVICE_ID PYOPENGL_PLATFORM
export HOME=$base/home OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y OMNI_KIT_ALLOW_ROOT=1 LD_LIBRARY_PATH=$base/compat:$base/py/lib VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json PATH=$base/labenv/bin:/usr/local/bin:/usr/bin:/bin PYTHONNOUSERSITE=1 XDG_CACHE_HOME=$base/home/.cache
"$base/labenv/bin/python" -u "$PROJECT/src/recoverprobe53.py" --device cuda:$gpu --viz none "--kit_args=--allow-root --/renderer/multiGpu/enabled=false --/renderer/activeGpu=$gpu"
