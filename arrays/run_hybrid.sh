#!/bin/bash
set -eu
cd "$(dirname "$0")"
export SONAR_FORWARD=1 SONAR_VIEW=A VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
jobs=()
if [[ ${1:-} != fresh ]]; then
for mode in j146 j180 narrow chirp regular180; do
    SONAR_LAYOUT=$mode python hybrid_replay.py screen &
    jobs+=("$!")
done
for pid in "${jobs[@]}"; do wait "$pid"; done
fi
python hybrid_summary.py
winner=$(cat results/hybrid/selected.txt)
jobs=()
for mode in "$winner" regular146; do
    for i in 0 1 2; do
        SONAR_LAYOUT=$mode python hybrid_replay.py fresh "$i" 3 &
        jobs+=("$!")
    done
done
for pid in "${jobs[@]}"; do wait "$pid"; done
python hybrid_summary.py fresh
python hybrid_view.py
for mode in regular146 chirp sunflower; do
    SONAR_LAYOUT=$mode python hybrid_motion.py
done
python hybrid_videos.py
SONAR_LAYOUT=chirp python truth_context.py
python truth_videos.py
