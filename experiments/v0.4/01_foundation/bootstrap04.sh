#!/bin/bash
# A10-only bootstrap on a fresh project prefix. Never touches host libraries or other conda environments.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OMNI_KIT_ACCEPT_EULA:?project authorization required}"
: "${ACCEPT_EULA:?project authorization required}"
src=$PWD/src
egm=/root/anaconda3/envs/egm
r=$PWD/runtime/isaac04
test ! -e "$r" || { echo "Use existing runtime, or prepare a fresh project directory."; exit 2; }
mkdir -p "$r"/{home,pkgs,sim,compat,base}
export HOME=$r/home PIP_CACHE_DIR=$r/pipcache UV_CACHE_DIR=$r/uvcache UV_PYTHON_INSTALL_DIR=$r/standalone
export UV_NO_MODIFY_PATH=1
unset PYTHONPATH LD_LIBRARY_PATH
"$egm/bin/python" -m pip install --target "$r/tools" --only-binary=:all: --index-url https://pypi.org/simple uv==0.14.0 patchelf==0.19.3.0
"$egm/bin/python" -m pip install --target runtime/traj04 --only-binary=:all: --no-deps --index-url https://pypi.org/simple osqp==1.0.4
cd "$r"
function checked_get {
    local url=$1 path=$2 sha=$3
    curl -fsSL --retry 3 "$url" -o "$path"
    echo "$sha  $path" | sha256sum -c -
}
ubuntu=ubuntu-base-22.04.5-base-amd64.tar.gz
checked_get "https://cdimage.ubuntu.com/ubuntu-base/releases/22.04/release/$ubuntu" "pkgs/$ubuntu" 242cd8898b33ea806ef5f13b1076ed7c76f9f989d18384452f7166692438ff1a
tar xf "pkgs/$ubuntu" -C base --no-same-owner usr/lib/x86_64-linux-gnu
lib=$PWD/base/usr/lib/x86_64-linux-gnu
tools/bin/uv python install 3.12.16 --no-bin
cp -a standalone/cpython-3.12.16-linux-x86_64-gnu py
tools/bin/patchelf --set-interpreter "$lib/ld-linux-x86-64.so.2" --force-rpath --set-rpath "$PWD/py/lib:$lib" py/bin/python3.12
cp -L "$egm/lib/libvulkan.so.1" py/lib/
cp -L "$egm/lib/libstdc++.so.6" "$egm/lib/libgcc_s.so.1" compat/
ln -s "$lib/librt.so.1" compat/librt.so.1
tools/bin/uv venv --python "$PWD/py/bin/python3.12" labenv
rev=8b1b53ddeec188da527e8004b0ecc9745b6469fb
arena=4ae48634957e559008666621945b0bb1b5315519
lab=af1bab4dc173ba69b08fab779c14ead61d13fd33
echo "064cdef0de1a07d9eda41c4cf34a093b1eb97dc216f0e10ddb7cabef5eb017e9  ../../third_party/maniparena-sim-8b1b53d.tar.gz" | sha256sum -c -
tar xf ../../third_party/maniparena-sim-8b1b53d.tar.gz -C sim --strip-components=1 --no-same-owner
checked_get "https://codeload.github.com/isaac-sim/IsaacLab-Arena/tar.gz/$arena" "pkgs/$arena.tar.gz" da9659c95e2778c4494b04876407d66c6bb9e43eae869f4be4b139f59e370ba1
checked_get "https://codeload.github.com/isaac-sim/IsaacLab/tar.gz/$lab" "pkgs/$lab.tar.gz" af73f4a99ec686fb6b46e289bab4e3d6643a68c8b4f03bfeaf96a5f5549ecd45
tar xf "pkgs/$arena.tar.gz" -C sim/3rd/isaaclabarena --strip-components=1 --no-same-owner
tar xf "pkgs/$lab.tar.gz" -C sim/3rd/isaaclabarena/submodules/IsaacLab --strip-components=1 --no-same-owner
for a in bimanual_robot/bimanual_robot_H.usd green_booth/green_booth.usd objects/brick/brick_{base,yellow,green,red}.usd objects/paper/paper_{base,yellow,green,pink}.usd; do
    dest=sim/assets/$a
    hash=$(sed -n 's/^oid sha256://p' "$dest")
    checked_get "https://media.githubusercontent.com/media/maniparena/maniparena-sim/$rev/assets/$a" "$dest" "$hash"
    echo "$hash  $dest" >>pkgs/sort.sha256
done
for pair in torch-2.11.0:d252cf975fb18c94a85336323ad425f473df56dab35a44b00399bd70c7a3b997 torchvision-0.26.0:ccf26b4b659cfce6f2208cb8326071d51c70219a34856dfdf468d1e19af52c0d torchaudio-2.11.0:78b86a17f164bdaabdcee93fdfde2587fc43b9ebf15cd61dcf730b4f8615176b; do
    name=${pair%:*}
    hash=${pair#*:}
    url=https://download-r2.pytorch.org/whl/cu128/$name%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl
    echo "$url#sha256=$hash" >>pkgs/cu128.txt
    checked_get "$url" "pkgs/$name+cu128-cp312-cp312-manylinux_2_28_x86_64.whl" "$hash"
done
cd ../..
bash "$src/stack04.sh"
