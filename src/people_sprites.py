"""Photograph the fourteen traveller models in a row for the browser viewer.

Usage: python people_sprites.py OUT.png
"""
import math, os, sys
import bpy
from life import crowd_models

bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene; col = crowd_models()
w = bpy.data.worlds.new('w'); s.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (1, 1, 1, 1); w.node_tree.nodes['Background'].inputs[1].default_value = 1.6
ld = bpy.data.lights.new('k', 'SUN'); ld.energy = 2.0; lo = bpy.data.objects.new('k', ld); s.collection.objects.link(lo); lo.rotation_euler = (.7, .5, 0)
for i, p in enumerate(sorted(col.objects, key=lambda o: o.name)):
    a = bpy.data.objects.new('p', p.data); a.location = (i, 0, 0); a.rotation_euler = (0, 0, .9 * i); s.collection.objects.link(a)
c = bpy.data.objects.new('c', bpy.data.cameras.new('c')); s.collection.objects.link(c); s.camera = c
c.data.type = 'ORTHO'; c.data.ortho_scale = 14; c.location = (6.5, -50, 1); c.rotation_euler = (math.pi / 2, 0, 0)
s.render.engine = 'CYCLES'; s.cycles.samples = 24; s.cycles.use_denoising = True; s.render.film_transparent = True
s.render.resolution_x, s.render.resolution_y = 1792, 256
s.view_settings.view_transform = 'Standard'; s.render.image_settings.file_format = 'PNG'; s.render.image_settings.color_mode = 'RGBA'
s.render.filepath = os.path.abspath(sys.argv[1]); bpy.ops.render.render(write_still=True)
