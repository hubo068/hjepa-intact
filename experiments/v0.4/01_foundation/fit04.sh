#!/bin/bash
source src/v04env.sh
export INDEX=${INDEX:-extract04_20261226_214940}
for _ in $(seq 1 180); do
    if test -f logs/"$INDEX".exit; then break; fi
    sleep 5
done
test "$(cat logs/"$INDEX".exit)" = 0
sha256sum -c logs/train_20261226_183620.models.sha256
choose_gpu
python src/fit04.py
sha256sum runs/"$RUN"/*/best.pt > "logs/$RUN.models.sha256"
