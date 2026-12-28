set -euo pipefail
for ((j=0;j<1600;j++));do
    if compgen -G 'logs/v053_active?.error' >/dev/null;then exit 2;fi
    if test -s logs/v053_resume.exit; then break;fi
    sleep 3
done
test "$(cat logs/v053_resume.exit)" = 0
python -B -u src/audit54.py
python -B -u src/extra54.py
python -B -u src/report54.py
python -B -u src/film54.py
python -B -u src/pack54.py
python -B -u src/verify54.py .
sha256sum --quiet -c logs/v053_evidence.sha256
echo CONFIRMED
