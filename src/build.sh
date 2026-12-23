#!/bin/sh
# Rebuild the whole scene. Usage: build.sh WORKDIR SKY.exr [FOREST_DENSITY]
set -e
S=$(cd "$(dirname "$0")" && pwd); cd "$1"
[ -f site.blend ] && [ site.blend -nt "$S/landform.py" ] || python "$S/landform.py" site.blend "$2"
python "$S/terminal.py" site.blend a.blend
python "$S/airside.py" a.blend a.blend
python "$S/nature.py" a.blend a.blend mountains.npz "${3:-0.5}"
python "$S/hall.py" a.blend a.blend
python "$S/dam.py" a.blend a.blend
python "$S/halo.py" a.blend a.blend
python "$S/aircraft.py" a.blend a.blend
python "$S/life.py" a.blend a.blend
python "$S/arms.py" a.blend a.blend
python "$S/shore.py" a.blend airport.blend
rm -f a.blend ./*.blend1
