set -euo pipefail
for ((i=0;i<1250;i++)); do
    test ! -s logs/v052far_run.exit || break
    sleep 3
done
test "$(cat logs/v052far_run.exit)" = 0
python -B -u src/farreport53.py
python -B -u src/farcase53.py
python -B -u src/packfar53.py
sha256sum --quiet -c logs/v052far_evidence.sha256
python -B -u src/verifyfar53.py .
echo CONFIRMED
