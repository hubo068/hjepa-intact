# Run only in the isolated H-JEPA+INTACT tree on A10. Requires successful committed full episodes.
set -euo pipefail
cd /data/hubo/H-JEPA+INTACT
source src/env.sh
export PYTHONPATH="$PWD/src:$PWD/runtime/traj04:$PWD/runtime/v04" PYOPENGL_PLATFORM=egl MUJOCO_GL=egl
test -s logs/v051_resume_plan.json
for ((iter=0;iter<520;iter++)); do
    test ! -s logs/v051_resume.exit || break
    sleep 5
done
test "$(cat logs/v051_resume.exit)" = 0
python -B -m unittest -v test_condition51 test_bridge51 test_train52 test_cache52 test_score51
python -u src/audit51.py bounded
for ((iter=0;iter<36;iter++)); do
   if nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$1>=1100||$2>=5 {fail=1} END{exit fail}'; then break;fi
   sleep 5
done
test ! -e runs/v051_probe
python -u src/study51.py v051_probe
python -u src/audit51.py picks
TRAIN52=v052_fit RUN=v052_shadow python -u src/shadow51.py
echo ALL_CONFIRMED
