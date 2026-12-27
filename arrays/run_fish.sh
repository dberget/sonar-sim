#!/bin/bash
set -eu
cd "$(dirname "$0")"
export SONAR_FORWARD=1 SONAR_VIEW=A VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
for layout in regular146 chirp sunflower; do
    SONAR_LAYOUT=$layout python fish_motion.py
done
SONAR_LAYOUT=chirp python suppress.py
python fish_videos.py
