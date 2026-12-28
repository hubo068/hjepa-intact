#!/bin/bash
# Run from project after bootstrapping runtime/isaac04. Use project-local files only.
set -euo pipefail
cd runtime/isaac04
unset LD_LIBRARY_PATH PYTHONPATH
export PATH=/opt/rh/devtoolset-8/root/usr/bin:$PATH
export CXXFLAGS="-std=c++14 -O1 -g0"
export LD_LIBRARY_PATH="$PWD/compat:$PWD/py/lib"
export UV_CACHE_DIR="$PWD/uvcache" UV_HTTP_TIMEOUT=180 UV_CONCURRENT_DOWNLOADS=5
export HOME="$PWD/home" UV_NO_MODIFY_PATH=1
: "${OMNI_KIT_ACCEPT_EULA:?project authorization required}"
: "${ACCEPT_EULA:?project authorization required}"
py="$PWD/labenv/bin/python"
arena=sim/3rd/isaaclabarena
lab="$arena/submodules/IsaacLab/source"
sha256sum -c pkgs/sort.sha256
while read -r url; do
    f=$(basename "$url" |cut -d'#' -f1 |sed 's/%2B/+/')
    echo "${url##*sha256=}  pkgs/$f" | sha256sum -c -
done <pkgs/cu128.txt
"$py" - "$arena/pyproject.toml" <<'PY'
import tomllib,sys
with open(sys.argv[1],"rb") as f:
    cfg=tomllib.load(f)["tool"]["uv"]
for key in ("override","constraint"):
    with open(f"pkgs/{key}.txt","w") as f:
        for line in cfg[key+"-dependencies"]:
            print(line,file=f)
PY
parts=(-e sim -e "$arena")
for part in isaaclab isaaclab_{assets,physx,newton,ov,ovphysx,tasks,teleop} 'isaaclab_rl[rsl-rl]' 'isaaclab_visualizers[kit]'; do
    parts+=(-e "$lab/$part")
done
tools/bin/uv pip install --python "$py" --python-platform x86_64-manylinux_2_35 \
    --index-url https://pypi.org/simple --extra-index-url https://pypi.nvidia.com \
    --index-strategy unsafe-best-match --prerelease=if-necessary \
    --overrides pkgs/override.txt --constraint pkgs/constraint.txt \
    "isaacsim[all,extscache]==6.0.1.0" pkgs/torch*+cu128-cp312*.whl \
    "${parts[@]}" "gymnasium>=1.2.0" "h5py>=3.15.0" prettytable tqdm packaging psutil \
    trimesh einops "matplotlib>=3.10.3" "hydra-core>=1.3.2,<1.4" "omegaconf>=2.3,<2.4" \
    pyyaml filelock pillow pyarrow lazy_loader rich "pin-pink==3.3.0" "rsl-rl-lib==5.0.1"
tools/bin/uv pip freeze --python "$py" >pkgs/installed.txt
site=$PWD/labenv/lib/python3.12/site-packages
prefix=$site/cmeel.prefix
test -e "$prefix/lib/libeigenpy.so"
# Upstream install.sh preloads EigenPy before Kit.
printf "import ctypes, sys; ctypes.CDLL(r'%s/lib/libeigenpy.so', mode=ctypes.RTLD_GLOBAL); sys.path.insert(0,r'%s/lib/python3.12/site-packages'); import eigenpy\n" "$prefix" "$prefix" >"$site/maniparena_eigenpy_bootstrap.pth"
"$py" -c 'import torch,eigenpy,isaaclab;print(torch.__version__,torch.version.cuda,torch.cuda.is_available(),isaaclab.__file__)'
