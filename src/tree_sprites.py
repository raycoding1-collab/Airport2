"""Photograph the four tree models from the side and from above for the browser viewer.

Usage: python tree_sprites.py OUT.png
"""
import math, os, sys
import bpy
from mathutils import Vector
from nature import species

bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene; col = species(); trees = sorted(col.objects, key=lambda o: o.name)
w = bpy.data.worlds.new('w'); s.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (1, 1, 1, 1); w.node_tree.nodes['Background'].inputs[1].default_value = 1.4
ld = bpy.data.lights.new('k', 'SUN'); ld.energy = 2.2; lo = bpy.data.objects.new('k', ld); s.collection.objects.link(lo); lo.rotation_euler = (.6, .3, 0)
for i, t in enumerate(trees):
    a = bpy.data.objects.new('side', t.data); a.location = (i * 20, 0, 0); s.collection.objects.link(a)
    b = bpy.data.objects.new('top', t.data); b.location = (i * 20, 0, -20 + 9); b.rotation_euler = (math.pi / 2, 0, 0); s.collection.objects.link(b)
c = bpy.data.objects.new('c', bpy.data.cameras.new('c')); s.collection.objects.link(c); s.camera = c
c.data.type = 'ORTHO'; c.data.ortho_scale = 80; c.location = (30, -200, 0); c.rotation_euler = (math.pi / 2, 0, 0); c.data.clip_end = 500
s.render.engine = 'CYCLES'; s.cycles.samples = 32; s.cycles.use_denoising = True; s.render.film_transparent = True
s.render.resolution_x, s.render.resolution_y = 2048, 1024
s.view_settings.view_transform = 'Standard'; s.render.image_settings.file_format = 'PNG'; s.render.image_settings.color_mode = 'RGBA'
s.render.filepath = os.path.abspath(sys.argv[1]); bpy.ops.render.render(write_still=True)
