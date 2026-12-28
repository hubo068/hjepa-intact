set -euo pipefail
for ((j=0;j<900;j++));do
    if compgen -G 'logs/v053_active?.error' >/dev/null;then exit 2;fi
    n=0
    for i in {0..7};do
        f=logs/v053_demo_Geo_${i}.exit
        if test -s "$f";then test "$(cat "$f")" = 0;n=$((n+1));fi
    done
    if test "$n" = 8; then break;fi
    sleep 3
done
test "$n" = 8
date -Is
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
python -B -u src/cache54.py
python -B -u src/train54.py
python -B -u src/check54.py
date -Is
