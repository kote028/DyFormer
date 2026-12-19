#!/bin/bash
set -euo pipefail
python vision_data.py
python audit_vision.py
python sweep.py vision
python bench.py 'cifar*'
python diagnose.py
python vision_report.py
