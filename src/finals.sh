#!/bin/sh
# Render every final view at 4K, skipping those already done. Usage: finals.sh WORKDIR OUTDIR [WIDTH]
# WORKDIR holds airport.blend, sky.exr and dusk.exr. Safe to stop and run again.
S=$(cd "$(dirname "$0")" && pwd); W=$1; O=$2; PX=${3:-3840}; mkdir -p "$O"
one() {  # view samples exposure mist look [dusk]
  [ -f "$O/$1.png" ] && return
  sky=$W/sky.exr; [ -n "$6" ] && sky=$W/dusk.exr
  if [ ! -f "$W/r_$1.done" ]; then
    python "$S/render.py" "$W/airport.blend" "$W/r_$1.part" $1 $PX $2 ${6:+"$sky"} 2>&1 | grep -E "$1:|Error|Traceback"
    [ -s "$W/r_$1.part.exr" ] || { echo "$1: Error, no image was written"; return; }
    mv "$W/r_$1.part.exr" "$W/r_$1.exr"; mv "$W/r_$1.part.json" "$W/r_$1.json"; touch "$W/r_$1.done"
  fi
  python "$S/mist.py" "$W/r_$1" "$O/$1.png" "$sky" "$W" $3 $4 "$5" 2>&1 | grep -E "$1:|Error|Traceback"
}
one edge      40 -.1  .9 "High Contrast"
one hall     112 1.45 .8 "Medium High Contrast"
one sunward   40 -.75 .55 "High Contrast"
one dusk      48 1.7  .5 "Medium High Contrast" dusk
one gates     40 0    .8 "High Contrast"
one halo      40 0    .8 "High Contrast"
one canyon    40 0    .8 "High Contrast"
one ring      40 0    .8 "High Contrast"
one night     48 1.9  .5 "Medium High Contrast" dusk
one concourse 112 1.6 .8 "Medium High Contrast"
echo "finals: all views done"
