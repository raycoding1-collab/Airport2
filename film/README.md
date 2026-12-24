# The Cloudwater film

`cloudwater.mp4` is rendered from `cloudwater.blend` in this repository; every frame, sound and title is made by these scripts.

Path tracing all of the film's roughly 1,700 frames on a four-core machine would take days, and still be noisy. So Blender renders a
key frame every 3 to 8 frames, closer together where the camera moves fast, and the frames between are built from their depth: each pixel is a point in the world,
moved with whatever it belongs to (water, train, aircraft, walker) and seen from the new camera.
Reflections in the lake and the river are followed to the thing they show, so they move like a mirror image and not like paint.

| File | Does |
|---|---|
| `shots.py` | the twelve shots: length, camera path, light, grade, what moves |
| `motion.py` | how water, trains, aircraft and people move, for Blender and for the frame builder |
| `server.py` | keeps the scene open and renders queued key frames |
| `build.py` | queues key frames, then builds and encodes a shot |
| `warp.py` | carries key-frame pixels to a new camera and blends them |
| `fog.py`, `blur.py`, `finish.py` | mist and rainbows, motion blur, glow and grade |
| `sound.py` | the soundtrack, from noise and sine waves |
| `assemble.py` | joins the shots, adds titles and sound, encodes the film |

## Making it again

Needs Python 3.13 with `bpy`, `numpy`, `scipy`, `numba`, `OpenEXR` and `Pillow`, plus `ffmpeg` and the Montserrat and Noto Serif CJK fonts.
`WORK` is an empty folder with about 25 GB free that holds `sky.exr` and `dusk.exr` from `src/sky.py`.

```
python finish.py luts WORK
python server.py ../cloudwater.blend WORK &        # stop it with: touch WORK/stop
python build.py jobs WORK gorge                    # and each other shot; finished keys are skipped
python build.py make WORK gorge WORK/shots/gorge.mp4
python assemble.py WORK cloudwater.mp4 2560 20     # width and quality: lower is better and larger
```

`motion.save_folk(WORK)` and `motion.save_planes(WORK)`, run once inside the server, give the builder the crowd and the aircraft shapes.
Add a scale such as `.25` after the shot name for a quick test.
