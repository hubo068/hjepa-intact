# Source from the A10 project directory
export PATH=/root/anaconda3/envs/egm/bin:$PATH
export LD_LIBRARY_PATH=/root/anaconda3/envs/egm/lib:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export TORCH_HOME="$PWD/cache/torch"
export HF_HUB_OFFLINE=1
export HF_HOME="$PWD/cache/hf"
