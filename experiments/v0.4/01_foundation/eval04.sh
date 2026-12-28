#!/bin/bash
source src/v04env.sh
export GOAL=${GOAL:-fit04_20261226_215243}
test "$(cat logs/"$GOAL".exit)" = 0
sha256sum -c "logs/$GOAL.models.sha256"
choose_gpu
python src/eval04.py
