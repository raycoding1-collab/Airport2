"""Quick look at a saved scene, without rebuilding it.

Usage: python preview.py SCENE.blend OUT.png VIEW [WIDTH] [SAMPLES]
"""
import os, sys, time
import bpy
from landform import camera

VIEWS = {   # location, target, lens
    'edge': ((2420, -980, 430), (0, 40, 10), 28),
    'sunward': ((-1120, -2380, 210), (-40, 0, 60), 30),
    'hero': ((-900, -2050, 560), (60, 60, 10), 25),
    'ring': ((-1720, -900, 70), (-900, 900, 60), 24),
    'plan': ((0, -10, 5200), (0, 0, 0), 35),
    'gates': ((-318, -560, 24), (-130, -330, 13), 24),
    'hall': ((-47, -101, 7.5), (0, 0, 15), 17),
    'roof': ((-560, -900, 560), (40, 20, 0), 27),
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
