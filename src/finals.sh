#!/bin/sh
# Render every final view at 4K, skipping those already done. Usage: finals.sh WORKDIR OUTDIR [WIDTH]
# WORKDIR holds airport.blend, sky.exr and dusk.exr. Safe to stop and run again:
# each view is rendered in short passes that are kept as they finish, then averaged.
S=$(cd "$(dirname "$0")" && pwd); W=$1; O=$2; PX=${3:-3840}; mkdir -p "$O"
one() {  # view passes samples exposure mist look [dusk]
  [ -f "$O/$1.png" ] && return
  sky=$W/sky.exr; [ -n "$7" ] && sky=$W/dusk.exr
  for n in $(seq "$2"); do
    f=$W/r_$1; [ "$n" -gt 1 ] && f=$f.$n
    [ -s "$f.exr" ] && continue
    SEED=$n python "$S/render.py" "$W/airport.blend" "$W/part_$1" $1 $PX $3 ${7:+"$sky"} 2>&1 | grep -E "$1:|Error|Traceback"
    [ -s "$W/part_$1.exr" ] || { echo "$1: Error, no image was written"; return; }
    mv "$W/part_$1.json" "$W/r_$1.json"; mv "$W/part_$1.exr" "$f.exr"
  done
  python "$S/mist.py" "$W/r_$1" "$O/$1.png" "$sky" "$W" $4 $5 "$6" 2>&1 | grep -E "$1:|Error|Traceback"
}
one hall      3 28 1.45 .8 "Medium High Contrast"
one sunward   2 20 -.75 .55 "High Contrast"
one night     2 24 1.9  .5 "Medium High Contrast" dusk
one gates     2 20 0    .8 "High Contrast"
one halo      2 20 0    .8 "High Contrast"
one concourse 3 28 1.4  .8 "Medium High Contrast"
one dusk      2 24 1.7  .5 "Medium High Contrast" dusk
one canyon    2 20 0    .8 "High Contrast"
one ring      2 20 0    .8 "High Contrast"
one edge      2 20 -.1  .9 "High Contrast"
echo "finals: all views done"
