#!/bin/bash
set -euo pipefail
source src/env.sh
i=$1
[[ $i =~ ^[0123]$ ]]
for part in a b; do
    for j in {1..60}; do
        if nvidia-smi -i "$i" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$1<1100 && $2<5 {ok=1} END{exit !ok}'; then break; fi
        sleep 4
    done
    sleep $((i*6))
    date
    python src/protocol45.py "$i" "$i" "v045_split${part}" "$part"
    d=v045_split${part}_${i}
    test -s "runs/$d/brick_xyz.npy"
    if grep -q 'Out of GPU memory' "logs/$d.log"; then exit 42; fi
done
date
