# Post-hoc audit only, no policy feedback.
set -euo pipefail
for ((i=0;i<1200;i++)); do
    if test -s logs/v052p_resume.exit; then test "$(cat logs/v052p_resume.exit)" = 0; fi
    test ! -s logs/v052p_main_done.json || break
    sleep 4
done
test -s logs/v052p_main_done.json
test "$(cat logs/v052p_fit.exit)" = 0
python -u src/audit53.py --tag v052p
python -u src/hold53.py
python -u src/film53.py
python -u src/viewer53.py
echo PRIMARY_AUDITED
for ((i=0;i<360;i++)); do
    test ! -s logs/v052p_resume.exit || break
    sleep 4
done
test "$(cat logs/v052p_resume.exit)" = 0
python -u src/reference53.py
python -u src/package53.py
sha256sum --quiet -c logs/v052p_evidence.sha256
python -u src/verify53.py .
echo REVIEW_CONFIRMED
