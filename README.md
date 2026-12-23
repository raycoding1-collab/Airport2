# Cloudwater (云水)

A 3D model of an imagined airport on a circular dam, made entirely by the scripts in `src/`.
[DESIGN.md](DESIGN.md) explains the idea, the numbers and the sources.

![The plateau at sunrise](renders/edge.jpg)

## Build it

Needs Python 3.13 with the packages below and about 15 GB of memory. No GPU required.

```sh
pip install bpy==5.2.6 numpy scipy numba pillow OpenEXR zstandard
mkdir -p work
python src/sky.py "$PWD/work/sky"  8192 13  60 .60 1    # morning sky, writes work/sky.exr
python src/sky.py "$PWD/work/dusk" 8192 0.4 60 .58 1    # dusk sky
src/build.sh "$PWD/work" "$PWD/work/sky.exr" 1.0        # writes work/airport.blend
src/finals.sh "$PWD/work" "$PWD/work/out" 3840          # all 4K views, resumable
python src/slim.py work/airport.blend cloudwater.blend .3 work/dusk.exr   # compact copy, about 93 MB
```

Use a forest density of `0.4` instead of `1.0` for quick tests. `work/airport.blend` opens in Blender 5.2.

One quick view: `python src/preview.py work/airport.blend view.png edge 960 16`.
View names are listed in `src/preview.py`.

## Browser version

```sh
mkdir -p site/img
python src/web_export.py "$PWD/site" "$PWD/work" "$PWD/work/sky.exr" "$PWD/work/dusk.exr"
python src/tree_sprites.py trees.png && python src/people_sprites.py people.png
```

Save the two sprite sheets as `site/trees.webp` and `site/people.webp`, copy `viewer/*` into `site/`, run
`python src/gallery.py work/out site` to add the renders, and serve `site/` with any web server.

## Files

| File | Makes |
|---|---|
| `sky.py` | Atmosphere and clouds |
| `landform.py` | Peaks, gorge, terraces, lake, ring runway |
| `terminal.py` | Roof surface, tiles, arms |
| `airside.py` | Aprons, taxiways, facades, floors |
| `nature.py` | Forests |
| `hall.py` | Forest terraces, columns, roof beams, the fall |
| `dam.py`, `flow.py` | Dam, spillways, foam, viaduct and trains |
| `halo.py` | The Halo and its water veil |
| `arms.py`, `shore.py` | Stream gardens in the arms, lake promenade |
| `plants.py` | Ferns, hostas, azaleas, grasses and trailing plants |
| `aircraft.py`, `life.py` | Aircraft, people, vehicles, lamps, markings |
| `render.py`, `mist.py`, `finals.sh` | Final images |
| `slim.py` | Compact scene file: stores points and rebuilds the surfaces with Geometry Nodes |
| `web_export.py`, `viewer/` | Browser version |
