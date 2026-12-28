#!/bin/bash
source src/v04env.sh
ulimit -c 0
export PYTHONFAULTHANDLER=1
(cd runtime/isaac04 && sha256sum -c pkgs/sort.sha256)
choose_gpu
python src/sort04.py
python src/audit_official04.py "runs/$RUN"
python src/test_scene_isaac04.py --runs "runs/$RUN" --output "runs/$RUN/detection.json"
