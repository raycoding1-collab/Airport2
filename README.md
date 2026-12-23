# Cloudwater (云水)

A 3D model of an imagined airport on a circular dam, made entirely by the scripts in `src/`.
[DESIGN.md](DESIGN.md) explains the idea, the numbers and the sources.

![The plateau at sunrise](renders/edge.jpg)

## Views

All ten are 3840 × 2160. Select one to see it full size.

| | |
|---|---|
| [![Sunbeams through the eastern gap](renders/sunward.jpg)](renders/sunward.jpg) Sunbeams through the eastern gap | [![The hall, beneath the fall](renders/hall.jpg)](renders/hall.jpg) The hall, beneath the fall |
| [![Between two arms](renders/canyon.jpg)](renders/canyon.jpg) Between two arms | [![Level with the Halo](renders/halo.jpg)](renders/halo.jpg) Level with the Halo |
| [![Blue hour](renders/dusk.jpg)](renders/dusk.jpg) Blue hour | [![A garden arm](renders/concourse.jpg)](renders/concourse.jpg) A garden arm |
| [![The runway on the crest](renders/ring.jpg)](renders/ring.jpg) The runway on the crest | [![Gates on the lake](renders/gates.jpg)](renders/gates.jpg) Gates on the lake |

[![The dam by lamplight](renders/night.jpg)](renders/night.jpg)
The dam by lamplight

## Open the model

Open `cloudwater.blend` in Blender 5.2 or newer. Older versions cannot rebuild its surfaces.

- Each 4K view has its own camera, named `View edge`, `View hall` and so on. Select one and press Ctrl+Numpad 0 to look
  through it, then F12 to render it at 4K.
- Trees, garden plants and people are hidden in the viewport so it stays responsive. They appear in renders. To show them, turn
  on the screen icon of the `Instances` modifier on objects such as `Forest`.
- Rendering a view needs about 9 GB of memory.
- The 4K images get their mist, sunbeams and brightness afterwards from `src/mist.py`, so a plain render looks clearer, and
  darker indoors. To match them, set Exposure under Render > Color Management to 1.2 for the hall or 1.4 for the garden arm.
- For dusk, hide `Sun` from renders, choose `dusk.exr` as the image in the World's Environment Texture, and set Exposure to 1.7
  (1.9 for the lamplit dam). The images also use six times the Emission Strength on the `Arcade light` material.
- Trees and hanging plants have fewer leaves than in the 4K images, to keep the file under GitHub's size limit.

## Build it

Needs Python 3.13 with the packages below and about 15 GB of memory. No GPU required.

```sh
pip install bpy==5.2.6 numpy scipy numba pillow OpenEXR zstandard
mkdir -p work
python src/sky.py "$PWD/work/sky"  8192 13  60 .60 1    # morning sky, writes work/sky.exr
python src/sky.py "$PWD/work/dusk" 8192 0.4 60 .58 1    # dusk sky
src/build.sh "$PWD/work" "$PWD/work/sky.exr" 1.0        # writes work/airport.blend
src/finals.sh "$PWD/work" "$PWD/work/out" 3840          # all 4K views, resumable
python src/slim.py work/airport.blend cloudwater.blend .3 work/dusk.exr   # compact copy, about 95 MB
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
