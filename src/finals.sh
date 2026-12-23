#!/bin/sh
# Render every final view at 4K. Usage: finals.sh WORKDIR OUTDIR [WIDTH] [PASSES]
# WORKDIR holds airport.blend, sky.exr and dusk.exr. Safe to stop and run again: finished passes are kept.
# Run it later with more PASSES to refine every view; the passes are averaged.
S=$(cd "$(dirname "$0")" && pwd); W=$1; O=$2; PX=${3:-3840}; P=${4:-1}; mkdir -p "$O"
one() {  # view samples exposure mist look [dusk|pale]
  [ -f "$O/$1.png" ] && [ "$(cat "$W/r_$1.passes" 2>/dev/null || echo 0)" -ge "$P" ] && return
  sky=$W/sky.exr; dusk=; pale=; [ "$6" = pale ] && pale=pale; [ "$6" = dusk ] && dusk=y && sky=$W/dusk.exr
  for n in $(seq "$P"); do
    f=$W/r_$1; [ "$n" -gt 1 ] && f=$f.$n
    [ -s "$f.exr" ] && continue
    SEED=$n python "$S/render.py" "$W/airport.blend" "$W/part_$1" $1 $PX $2 ${dusk:+"$sky"} 2>&1 | grep -E "$1:|Error|Traceback"
    [ -s "$W/part_$1.exr" ] || { echo "$1: Error, no image was written"; return; }
    mv "$W/part_$1.json" "$W/r_$1.json"; mv "$W/part_$1.exr" "$f.exr"
  done
  python "$S/mist.py" "$W/r_$1" "$O/$1.png" "$sky" "$W" $3 $4 "$5" $pale 2>&1 | grep -E "$1:|Error|Traceback" && echo "$P" > "$W/r_$1.passes"
}
one hall      28 1.2  .8 "Medium High Contrast"
one night     24 1.9  .5 "Medium High Contrast" dusk
one sunward   24 -.45 .35 "High Contrast" pale
one gates     24 0    .8 "High Contrast"
one halo      24 0    .8 "High Contrast"
one edge      24 -.1  .9 "High Contrast"
one dusk      24 1.7  .5 "Medium High Contrast" dusk
one canyon    24 0    .8 "High Contrast"
one ring      24 0    .8 "High Contrast"
one concourse 28 1.4  .8 "Medium High Contrast"
echo "finals: all views done, $P pass(es)"
