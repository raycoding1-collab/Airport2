# Cloudwater (云水) International Airport

A futuristic Chinese hub in a misty karst basin, designed as one rotating system.
Aircraft, water and people all circulate in the same direction around one centre.

## The idea: three loops

1. **Air loop: a circular, banked runway.** About 3 km across, 10 km around, with the
   terminal, lake and forest inside it. Based on NLR's "Endless Runway" study.
2. **Water loop: the waterfall is the building's cooling plant and battery.** The roof
   collects rain and funnels it through a central oculus. It falls through the hall as a
   vortex, cools the air, reaches the lake below, and is pumped back to roof-ring
   reservoirs when there is surplus solar power.
   Storage check: 100,000 m3 raised 60 m = 58.9 GJ = about 16.4 MWh before losses.
3. **People loop: arrive below, rise through the garden, fan out.** Rail station under the
   vortex, forest terraces around it, then six curved arms to the gates.

**Form:** a six-armed pinwheel. The arms sweep the way traffic flows on the ring, so
aircraft park at an angle and leave forwards, with no pushback. Overlapping dragon-scale
roof panels in a golden-angle pattern: solar glass, clear glass or planted.
Garden canyons with waterfalls sit between the arms.

## Research findings

| Precedent | Used for | Facts found |
|---|---|---|
| NLR Endless Runway (EU, 2012-14) | Air loop | Sources give 3 km or 3.5 km diameter, 10 km length. Banked, steeper towards the outside. High wind limits use to two opposite points. Build cost estimated 10-70% higher. Bank angle not found: ours is a design choice. |
| Jewel Changi Rain Vortex | Water loop | About 40 m fall, about 10,000 US gal/min at high flow, 11-12 m oculus, gridshell about 200 x 150 m. |
| Beijing Daxing | Terminal plan | Central hub with five wings, eight C-shaped columns, about 600 m from centre to far end, 350,000 m2 roof. |
| MAD Changchun T3, Lishui | Garden terminal | Feather-like roofs, garden courts between fingers. |

Sources: [CORDIS final report](https://cordis.europa.eu/project/id/308292/reporting),
[Dezeen on Jewel](https://www.dezeen.com/2019/03/12/moshe-safdie-worlds-tallest-indoor-waterfall-changi-airport/),
[Buro Happold](https://www.burohappold.com/projects/jewel-changi-airport/),
[Arup on Daxing](https://www.arup.com/projects/beijing-daxing-international-airport/),
[MAD Lishui](https://www.dezeen.com/2026/02/10/mad-lishui-airport/)

## Production facts

- Machine: 4 CPU cores, 15 GB RAM, no GPU. Blender 5.2.6 LTS as the `bpy` Python module.
- Benchmark: 6,000 instanced trees, 960x540 at 32 samples took 17.8 s, or 0.93 M samples/s.
  At that rate a 3840x2160 frame at 128 samples takes about 19 minutes; real scenes will be slower.
- People: Blender's human base meshes bundle on download.blender.org (check its licence first).
- Paid GPU rendering is not used unless the user agrees to it.

## Build plan

- [x] 1. Sky: `src/sky.py` works at 1536 px. Still to do: final 8K render, crisper cloud detail, warmer light
- [x] 2. Terrain: `src/landform.py` (karst, basin, lake, ring runway banked 0-17.6 deg). Cliff greenery and valley mist come with step 5
- [x] 3. Terminal: `src/terminal.py`, `src/airside.py`. Works. To refine: eave edges, more pearl-to-solar contrast
- [ ] 4. Water: central fall done in `src/hall.py`. Still to do: canyon falls from the arm eaves, mist at the pool and over the lake
- [ ] 5. Nature: `src/nature.py` forest and terrace trees done. Still to do: greener cliffs, shrubs and trailing plants on terrace walls, ground cover, valley mist
- [ ] 6. Life: `src/aircraft.py` has both aircraft, jet bridges and traffic. Still to do: people, service vehicles, stand markings
- [ ] 7. Low-resolution camera and lighting tests, then refine
- [ ] 8. Final 4K stills: aerial hero, vortex hall, water canyon, gates, ring landing, dusk
- [ ] 9. Export .blend and GLB, build the interactive viewer, publish privately

## How to work on it

Run in order, each reading the previous file (whole chain about 15 s):

    python src/sky.py OUT 1536                      # sky, about 15 s; only when the light changes
    python src/landform.py site.blend OUT.exr
    python src/terminal.py site.blend a1.blend
    python src/airside.py a1.blend a2.blend
    python src/nature.py a2.blend a3.blend 0.5      # last value is forest density; use 1.0 for finals
    python src/hall.py a3.blend a4.blend
    python src/aircraft.py a4.blend a5.blend
    python src/preview.py a5.blend view.png hero|ring|plan|roof|hall|gates 720 14

- Terminal roof method: one height field, a smooth union of the hub and six spiral arms, so
  there are no seams. Scales and roof beams share the same golden-angle points.
- The sun is at azimuth 60, elevation 9. The hall camera at 245 degrees looks into it, through the fall.
- Hall view to improve: plain floor needs stone pattern and reflections, walls need planting,
  scene needs people and walkways, and the space needs mist for light shafts.
