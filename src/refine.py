"""Bring a scene built before the arm gardens up to date without rebuilding it.

Usage: python refine.py IN.blend OUT.blend
"""
import os, sys, time
import bpy
import arms, nature

t = time.time(); bpy.ops.wm.open_mainfile(filepath=os.path.abspath(sys.argv[1]))
old = {o.name.split('.')[0]: o for o in bpy.data.collections['Trees'].objects}
new = nature.species(); vine = bpy.data.materials.get('Vine')
for o in list(new.objects):
    old[o.name.split('.')[0]].data = o.data; bpy.data.objects.remove(o)
bpy.data.collections.remove(new)
if vine:
    vine.user_remap(nature.leaf_material('Vine fine', (.030, .075, .014), (.075, .13, .025))); vine.name = 'Vine old'; bpy.data.materials['Vine fine'].name = 'Vine'
n, moved = arms.build()
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(sys.argv[2]), compress=False)
print(f'refine: finer leaves, {n} arm trees, {moved} people moved, {time.time() - t:.1f}s')
