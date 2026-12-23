"""Quick look at a saved scene, without rebuilding it.

Usage: python preview.py SCENE.blend OUT.png VIEW [WIDTH] [SAMPLES]
"""
import os, sys, time
import bpy
from landform import camera

VIEWS = {   # location, target, lens
    'edge': ((2420, -980, 430), (0, 40, 10), 28),           # side-lit: dam, plateau, Halo
    'sunward': ((-1120, -2380, 210), (-40, 0, 60), 30),     # into the sunrise gap, over the viaduct
    'hall': ((-47, -101, 7.5), (0, 0, 15), 17),             # aisle, looking through the fall
    'gates': ((-318, -560, 24), (-130, -330, 13), 24),      # apron and glass front
    'concourse': ((301.6, -283.6, 3.1), (221, -245, 6.5), 20),       # inside an arm, under its skylight
    'canyon': ((372, -196, -2.5), (70, -24, 74), 18),       # on the lake between two arms, looking up
    'dusk': ((-760, -900, 300), (30, 60, 45), 27),          # blue hour over the terminal
    'ring': ((-1180, -1105, 47), (-560, -1405, 24), 24),    # runway with an arrival
    'halo': ((-265, -330, 262), (10, 20, 120), 24),         # level with the Halo deck
    'night': ((2420, -980, 430), (0, 40, 10), 28),          # the first view again, lamps lit
    'foot': ((1720, -770, -40), (1480, -600, -70), 30),     # check: where the falls land
    'plan': ((0, -10, 5200), (0, 0, 0), 35),
}

if __name__ == '__main__':
    src, out, view = sys.argv[1:4]
    w, spp = (int(sys.argv[k]) if len(sys.argv) > k else d for k, d in ((4, 800), (5, 16)))
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(src))
    s = bpy.context.scene
    camera(*VIEWS[view])
    s.render.engine = 'CYCLES'; s.cycles.samples = spp; s.cycles.use_denoising = True; s.cycles.max_bounces = 5
    s.render.resolution_x, s.render.resolution_y = w, w * 9 // 16
    s.view_settings.view_transform = 'AgX'; s.view_settings.exposure = 1.6 if view == 'hall' else -.6
    s.render.filepath = os.path.abspath(out)
    t = time.time(); bpy.ops.render.render(write_still=True); print(f'{view}: {time.time() - t:.1f}s')
