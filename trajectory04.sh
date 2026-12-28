#!/bin/bash
source src/v04env.sh
sha256sum -c logs/fit04_20261226_215243.models.sha256
sha256sum -c logs/adapt04_20261226_220043.models.sha256
echo "edeb4fd0b152b7103dc3b5dc5165968192c5953f9da138545db31b71832776e3  artifacts/v01/split.json" | sha256sum -c -
python -m unittest discover -s src -v
choose_gpu
ulimit -c 0
export PYTHONFAULTHANDLER=1
for mode in qp5 endpoint raw5; do
    for seed in {500..509}; do
        if [[ ! -f "runs/$RUN/${mode}_$seed.json" ]]; then
            python src/trajectory04.py "$mode" "$seed"
        fi
    done
done
python src/analyse_traj04.py "runs/$RUN"
python src/audit_qp04.py "runs/$RUN"
