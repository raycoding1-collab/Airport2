"""Keeps the scene loaded and renders whatever job files appear, so a test costs only its own render time.

Usage: python server.py SCENE.blend WORKDIR        (jobs go in WORKDIR/jobs/*.json, or *.py to run a snippet)
A job is a JSON object: out, loc, target or rot, lens or tan, w, h, spp, and optionally t (film seconds), dusk, border.
"""
import glob, io, json, math, os, sys, time, traceback, contextlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'src')]
import bpy
from mathutils import Matrix, Vector

SRC, WORK = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
bpy.ops.wm.open_mainfile(filepath=SRC)
s = bpy.context.scene; vl = bpy.context.view_layer; cy = s.cycles
cam = bpy.data.objects.new('Film', bpy.data.cameras.new('Film')); s.collection.objects.link(cam); s.camera = cam
cam.data.clip_end = 60000; cam.data.clip_start = .05
s.render.engine = 'CYCLES'; s.render.use_persistent_data = True
cy.max_bounces = 8; cy.transparent_max_bounces = 24; cy.sample_clamp_indirect = 8; cy.use_adaptive_sampling = False
cy.caustics_reflective = cy.caustics_refractive = False
cy.use_denoising = True; cy.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; cy.denoising_prefilter = 'FAST'
vl.use_pass_z = True
im = s.render.image_settings; im.media_type = 'MULTI_LAYER_IMAGE'; im.file_format = 'OPEN_EXR_MULTILAYER'; im.color_depth = '16'; im.exr_codec = 'ZIP'
state = {'dusk': False}; state['lamp'] = bpy.data.materials['Arcade light'].node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value


GLOW = dict(dusk=9., arcade=30.)                                  # at dusk the building's own light carries the picture: how far it is turned up
state['own'] = {m.name: (n.inputs['Emission Strength'], n.inputs['Emission Strength'].default_value) for m in bpy.data.materials if m.node_tree and m.name != 'Arcade light'
                for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED' and n.inputs['Emission Strength'].default_value > 0}


def set_dusk(on):
    if on == state['dusk']: return
    state['dusk'] = on
    for q, v in state['own'].values(): q.default_value = v * (GLOW['dusk'] if on else 1)
    bpy.data.objects['Sun'].hide_render = on
    next(n for n in s.world.node_tree.nodes if n.type == 'TEX_ENVIRONMENT').image = bpy.data.images['dusk.exr' if on else 'sky.exr']


def set_lamps(k):
    """Share of the dam's arch lamps' light, so they can be switched on in the film. Applied to the current day or dusk level."""
    g = bpy.data.materials['Arcade light'].node_tree.nodes['Principled BSDF'].inputs['Emission Strength']
    v = state['lamp'] * (GLOW['arcade'] if state['dusk'] else 1) * k
    if g.default_value != v: g.default_value = v


def place(j):
    m = Matrix(j['rot']) if 'rot' in j else (Vector(j['target']) - Vector(j['loc'])).to_track_quat('-Z', 'Y').to_matrix()
    cam.matrix_world = Matrix.Translation(Vector(j['loc'])) @ m.to_4x4()
    cam.data.lens = j['lens'] if 'lens' in j else .5 * cam.data.sensor_width / j['tan']


def render(j):
    t0 = time.time()
    if 'shot' in j:                                              # a moment of the film: camera, movers and light come from shots.py
        import importlib, motion, shots
        importlib.reload(shots); sh = shots.BY[j['shot']]; v = shots.view(sh, j['t']); j = {**v, 'dusk': bool(j.get('dusk', sh.get('dusk') is True)), 'h': j['w'] * v['h'] // v['w'], **j}
        motion.pose(j['t'], sh, j.get('people', True))
    set_dusk(bool(j.get('dusk'))); set_lamps(j.get('lamps', 1)); place(j); t1 = time.time() - t0
    w, h = j['w'], j.get('h', j['w'] * 9 // 16); s.render.resolution_x, s.render.resolution_y = w, h
    b = j.get('border'); s.render.use_border = s.render.use_crop_to_border = bool(b)
    if b: s.render.border_min_x, s.render.border_max_x, s.render.border_min_y, s.render.border_max_y = b
    cy.samples = j.get('spp', 8); cy.seed = j.get('seed', 0); cy.use_denoising = j.get('denoise', True)
    keep = {k: getattr(cy, k) for k in j.get('cycles', {})}
    for k, v in j.get('cycles', {}).items(): setattr(cy, k, v)
    vl.update(); out = j['out']; part = out + '.part.exr'; s.render.filepath = part
    bpy.ops.render.render(write_still=True)
    for k, v in keep.items(): setattr(cy, k, v)
    json.dump(dict(j, h=h, loc=list(cam.matrix_world.translation), rot=[list(r[:3]) for r in cam.matrix_world][:3], tan=.5 * cam.data.sensor_width / cam.data.lens, dusk=bool(j.get('dusk')), view=os.path.basename(out)), open(out + '.json', 'w'))
    os.replace(part, out + '.exr'); state['pose'] = round(t1, 1); return time.time() - t0


if __name__ == '__main__':
    os.makedirs(WORK + '/jobs', exist_ok=True); space = dict(globals()); print('ready', flush=True)     # snippets get their own names
    while not os.path.exists(WORK + '/stop'):
        jobs = sorted(glob.glob(WORK + '/jobs/*.json') + glob.glob(WORK + '/jobs/*.py'))
        if not jobs: time.sleep(.2); continue
        p = jobs[0]; txt = open(p).read()
        try:
            if p.endswith('.py'):
                buf = io.StringIO(); t = time.time()
                with contextlib.redirect_stdout(buf): exec(compile(txt, p, 'exec'), space)
                msg = f'{buf.getvalue()}ran in {time.time() - t:.1f}s'
            else:
                j = json.loads(txt); msg = f'{render(j):.1f}s {j["out"]} {j["w"]} spp{j.get("spp", 8)} pose {state.get("pose")}s'
        except Exception:
            msg = 'ERROR ' + traceback.format_exc()
        open(p + '.done', 'w').write(msg); os.remove(p); print(os.path.basename(p), msg, flush=True)
