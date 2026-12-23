#!/bin/sh
# Render every final view at 4K, skipping those already done. Usage: finals.sh WORKDIR OUTDIR [WIDTH]
# WORKDIR holds airport.blend, sky.exr and dusk.exr. Safe to stop and run again.
S=$(cd "$(dirname "$0")" && pwd); W=$1; O=$2; PX=${3:-3840}; mkdir -p "$O"
one() {  # view samples exposure mist look [dusk]
  [ -f "$O/$1.png" ] && return
  sky=$W/sky.exr; [ -n "$6" ] && sky=$W/dusk.exr
  [ -f "$W/r_$1.done" ] || { python "$S/render.py" "$W/airport.blend" "$W/r_$1" $1 $PX $2 ${6:+"$sky"} 2>&1 | grep -E "$1:|Error|Traceback|Killed" && touch "$W/r_$1.done"; }
  python "$S/mist.py" "$W/r_$1" "$O/$1.png" "$sky" "$W" $3 $4 "$5" 2>&1 | grep -E "$1:|Error|Traceback"
}
one edge      64 -.1  .9 "High Contrast"
one sunward   64 -.75 .55 "High Contrast"
one gates     64 0    .8 "High Contrast"
one canyon    64 0    .8 "High Contrast"
one hall     144 1.45 .8 "Medium High Contrast"
one halo      64 0    .8 "High Contrast"
one dusk      72 1.7  .5 "Medium High Contrast" dusk
one ring      56 0    .8 "High Contrast"
one night     72 1.9  .5 "Medium High Contrast" dusk
one concourse 144 1.6 .8 "Medium High Contrast"
echo "finals: all views done"
