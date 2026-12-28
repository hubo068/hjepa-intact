#!/bin/bash
source src/v04env.sh
python -m unittest -v test_scene04 test_phase04
python src/extract04.py
