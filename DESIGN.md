# Cloudwater (云水): design notes

An airport on the crest of a circular dam, above a misty gorge in karst country.
Aircraft, water and people all turn the same way around one centre.

This is a design concept. No aviation, dam or structural engineer has checked it.

## The idea: one machine, three loops

**1. Air.** The runway is a banked ring on top of the dam. A plane can touch down at the point
that faces the wind, roll out along the curve, and leave by a curved exit without crossing
another runway. Stands sit at an angle on the trailing side of each arm, so aircraft leave
forwards with no pushback.

**2. Water.** The lake inside the ring is the upper half of a pumped-storage battery and the river
in the gorge is the lower half. Spare power pumps water up. When the grid needs it back, water drops
through turbines and a share goes over the spillways. If the falls are running, the airport is
supplying power.

Above the hall hangs the Halo, a ring of gardens on six leaning masts. A veil of water runs down
the twisted cables beneath it. Its shape is that of a cooling tower without walls: straight lines
that together make a curved, narrow-waisted surface. The water lands on the glass funnel in the
roof, passes the oculus and falls through the hall to a pool.

**3. People.** Trains cross the gorge on a viaduct and enter through a stone portal in the dam,
bound for a station below the hall. Passengers rise beside the waterfall, pass between forest terraces and take one
of six curved arms to the gate. A stream from the hall runs down the middle of every arm, between tree
islands planted with ferns, hostas and azaleas, in a stone channel that doubles as a bench. Planters
trail from both balconies. Glazed bridges slide out from the arms to the
front left door of each aircraft. A promenade follows the lake's outer shore.

**One pattern.** The roof tiles and the roof beams use the same golden-angle points, the spacing of
seeds in a sunflower. Tiles are solar, clear glass, pearl or planted; the planted ones carry
sedum, grasses and flowers along the eaves. At the end of each arm
the roof sweeps down to a point, the glass wall stops beneath it, and the stone deck tapers into
the lake.

## Numbers

Measured from the model:

| | |
|---|---|
| Runway centreline | 1,500 m radius, 9.4 km round, 140 m wide |
| Runway bank | 0° at the inner edge to 17.6° at the outer edge |
| River to dam crest | 128 m (-90 m to +38 m) |
| Spillways | 91 of 180 bays, each dropping about 85 m |
| Lake at -6 m | 1.44 km² of open water, 2.59 million m³ in its top 2 m |
| Water terraces | 1.63 km² under water |
| Halo and veil | Halo at 204 m; veil 141 m tall, 37 m radius at the waist |
| Fall inside the hall | 57 m through a 34 m wide oculus |
| Roof | 0.51 km² of ground covered, about 26,300 tiles |
| In the scene | about 516,000 trees, 5,850 people, 39 aircraft, 29 stands |

Calculated:

- **Bank angle:** `atan(v² / (g R))` with v = 70 m/s and R = 1,570 m gives 17.6°.
- **Storage:** lowering the lake by 2 m releases 2.59 million m³, allowing for shallow edges. Dropped an
  average of 83 m, that is 586 MWh, or about 470 MWh after an assumed 80% round-trip efficiency.

Not worked out: turbine size, water lost to evaporation and spray, how spray affects aircraft,
noise, dam foundations, evacuation, and approach procedures for a curved runway. The station,
turbine hall and pumps are part of the idea but are not modelled.

## Precedents

| Precedent | Used for | What was found |
|---|---|---|
| Endless Runway study (EU, 2012-14) | Air loop | Ring of 3 to 3.5 km diameter, about 10 km long, banked more steeply towards the outside. High wind limits it to two opposite landing points. Build cost put at 10 to 70% more. |
| Jewel Changi | Fall through the hall | About 40 m fall through an 11 to 12 m oculus in a gridshell roof. |
| Beijing Daxing | Plan | Central hub with radiating arms, about 600 m from centre to the far end. |
| MAD's Changchun T3 and Lishui | Garden terminal | Feather-like roofs with garden courts between the fingers. |

Sources: [CORDIS report on the Endless Runway](https://cordis.europa.eu/project/id/308292/reporting),
[Dezeen on Jewel](https://www.dezeen.com/2019/03/12/moshe-safdie-worlds-tallest-indoor-waterfall-changi-airport/),
[Buro Happold on Jewel](https://www.burohappold.com/projects/jewel-changi-airport/),
[Arup on Daxing](https://www.arup.com/projects/beijing-daxing-international-airport/),
[Dezeen on Lishui](https://www.dezeen.com/2026/02/10/mad-lishui-airport/)

## Light

The sun sits 13° up at azimuth 60°, behind a gap left in the peaks, so its first light reaches the
Halo through the mist. Sky, clouds and mist are computed, not photographs. `mist.py` marches rays
through the fog after rendering and lets the terrain cast shadows into it, which makes the sunbeams.
After dark, lamps hidden behind carved stone surrounds light the 180 arches at the top of the dam.
