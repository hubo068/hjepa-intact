#!/bin/bash
source src/v04env.sh
sha256sum -c logs/fit04_20261226_215243.models.sha256
sha256sum -c logs/adapt04_20261226_220043.models.sha256
python -m unittest discover -s src -v
choose_gpu
python src/verify04.py
