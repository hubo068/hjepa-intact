# Derived products only. Verify the complete sequence before aggregating.
set -euo pipefail
test "$PWD" = /data/hubo/H-JEPA+INTACT
for ((iter=0;iter<720;iter++)); do
    test ! -s logs/v051_sequence2.exit || break
    sleep 5
done
test "$(cat logs/v051_sequence2.exit)" = 0
grep -q ALL_CONFIRMED logs/v051_sequence2.log
python -u src/motion51.py
python -u src/strata51.py
python -u src/replay52.py
python -u src/evidence51.py
python -u src/film51.py
python -u src/case52.py
python -u src/viewer51.py
sha256sum --quiet -c logs/v051_v052_evidence.sha256
python -u src/export51.py
