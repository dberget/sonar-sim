#!/bin/bash
# Requires the matching sunflower replay cache and results from VISIBLE.md.
set -eu
cd "$(dirname "$0")"
export SONAR_FORWARD=1 SONAR_LAYOUT=original468 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
jobs=()
for mode in now A B; do
    SONAR_VIEW=$mode python sonar_frames.py "$mode" &
    jobs+=("$!")
done
for pid in "${jobs[@]}"; do wait "$pid"; done
jobs=()
for i in 0 1 2 3; do
    (python sonar_images.py "$i" 4 && python sonar_gain.py "$i") &
    jobs+=("$!")
done
for pid in "${jobs[@]}"; do wait "$pid"; done
python visible_report.py
python sonar_gain.py
python original_lakes.py
python compare_original.py
