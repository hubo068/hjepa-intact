#!/bin/bash
source src/v04env.sh
choose_gpu
python src/adapt04.py
sha256sum runs/"$RUN"/tracker.pt > "logs/$RUN.models.sha256"
