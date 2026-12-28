#!/bin/bash
source src/v04env.sh
choose_gpu
python -m unittest -v test_bridge04
python src/physics04.py
