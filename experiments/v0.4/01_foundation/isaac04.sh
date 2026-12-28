#!/bin/bash
source src/v04env.sh
ulimit -c 0
export PYTHONFAULTHANDLER=1
sha256sum -c logs/fit04_20261226_215243.models.sha256
(cd runtime/isaac04 && sha256sum -c pkgs/sort.sha256)
choose_gpu
python src/official04.py
python src/audit_official04.py "runs/$RUN"
python src/diagnose_isaac04.py "runs/$RUN"
