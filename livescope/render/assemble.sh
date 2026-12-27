#!/bin/bash
# Puts captions and the closing card on the rendered frames. assemble.sh <work folder with spin.y4m, cap0-4.png, card.png> <out.mp4>
set -euo pipefail; cd "$1"; IN=(); F="[0]format=yuv420p[v0]"; n=0
for w in "0.4 2.7" "4.8 6.2" "7.0 8.4" "9.7 11.9" "12.3 15.0"; do set -- $w "$2"; IN+=(-loop 1 -framerate 30 -t 16 -i cap$n.png)
  F+=";[$((n+1))]format=rgba,fade=in:st=$1:d=0.35:alpha=1,fade=out:st=$2:d=0.35:alpha=1[c$n];[v$n][c$n]overlay=shortest=1[v$((n+1))]"; set -- x "$3"; n=$((n+1)); done
F+=";[v5]settb=1/30,fps=30,format=yuv420p[a];[6]settb=1/30,fps=30,format=yuv420p[b];[a][b]xfade=transition=fade:duration=0.5:offset=15.4[o]"
ffmpeg -y -v error -i spin.y4m "${IN[@]}" -loop 1 -framerate 30 -t 4.5 -i card.png -filter_complex "$F" -map "[o]" -c:v libx264 -crf 17 -preset slow -pix_fmt yuv420p -color_primaries bt709 -color_trc bt709 -colorspace bt709 -movflags +faststart "$2"
