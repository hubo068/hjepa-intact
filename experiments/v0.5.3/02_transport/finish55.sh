source src/v04env.sh
for ((t=0;t<2400;t++));do
    if compgen -G "logs/v53w_lane?.error" >/dev/null; then echo "Simulator stopped";exit 2;fi
    if test -f logs/v53w_run.exit;then break;fi
    sleep 5
done
test "$(cat logs/v53w_run.exit)" = 0
python -B src/audit55.py --split test
python -B src/checkrec55.py
python -B src/mechanism55.py
python -B src/report55.py
echo "PRIMARY_REPORT_READY"
for ((t=0;t<800;t++));do
    if compgen -G "logs/v53c_lane?.error" >/dev/null;then echo "Second panel stopped";exit 2;fi
    if test -s logs/v53c_run.exit;then break;fi
    sleep 5
done
test "$(cat logs/v53c_run.exit)" = 0
python -B src/audit55c.py
python -B src/pack55.py
sha256sum --quiet -c logs/v53b_evidence.sha256
echo "CONFIRMED"
