# Wait for all demonstration jobs, then train, replay and release to the live simulators.
set -euo pipefail
for ((i=0;i<720;i++)); do
    test ! -s logs/v052p_stop
    test ! -s logs/v052p_demo.json || break
    sleep 5
done
test -s logs/v052p_demo.json
export CUDA_VISIBLE_DEVICES=0
python -B -m unittest test_space53 test_cache53 test_audit53 test_score51 test_bridge51
python -B -u src/cache53.py --tag v052p --out cache/v052p --batch 32
python -B -u src/train53.py
python -B -u src/check53.py
echo READY
