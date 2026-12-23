"""Path-trace one view to linear EXR with depth, ready for mist.py.

Usage: python render.py SCENE.blend OUT_BASENAME VIEW [WIDTH] [SAMPLES] [DUSK_SKY.exr]
"""
import json, os, sys, time
import bpy
from landform import camera
from preview import VIEWS


def main():
    src, out, view = sys.argv[1:4]
    w, spp = (int(sys.argv[k]) if len(sys.argv) > k else d for k, d in ((4, 960), (5, 16)))
    h, dusk = w * 9 // 16, len(sys.argv) > 6
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(src))
    s = bpy.context.scene; c = camera(*VIEWS[view])
    s.render.engine = 'CYCLES'; cy = s.cycles
    if dusk:                                                    # sun down: only sky and the building's own light
        bpy.data.objects['Sun'].hide_render = True
        glow = bpy.data.materials['Arcade light'].node_tree.nodes['Principled BSDF'].inputs['Emission Strength']
        glow.default_value *= 14
        next(n for n in s.world.node_tree.nodes if n.type == 'TEX_ENVIRONMENT').image = bpy.data.images.load(os.path.abspath(sys.argv[6]))
    cy.seed = int(os.environ.get('SEED', 0)); cy.samples = spp; cy.use_adaptive_sampling = spp > 40; cy.adaptive_threshold = .015
    cy.use_denoising = True; cy.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    cy.max_bounces = 8; cy.transparent_max_bounces = 24; cy.sample_clamp_indirect = 8
    cy.caustics_reflective = cy.caustics_refractive = False
    s.render.resolution_x, s.render.resolution_y = w, h
    s.render.use_persistent_data = False
    bpy.context.view_layer.use_pass_z = True
    im = s.render.image_settings
    if hasattr(im, 'media_type'):
        im.media_type = 'MULTI_LAYER_IMAGE'
    im.file_format = 'OPEN_EXR_MULTILAYER'; im.color_depth = '32'
    s.render.filepath = os.path.abspath(out) + '.exr'
    bpy.context.view_layer.update()
    m = c.matrix_world
    json.dump(dict(view=view, dusk=dusk, w=w, h=h, loc=list(m.translation), rot=[list(r[:3]) for r in m][:3],
                   tan=.5 * c.data.sensor_width / c.data.lens), open(out + '.json', 'w'))
    t = time.time(); bpy.ops.render.render(write_still=True); print(f'{view}: rendered {w}x{h} at {spp} spp in {time.time() - t:.0f}s')


if __name__ == '__main__':
    main()
