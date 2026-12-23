"""Save a compact copy of the scene for sharing.

Large surfaces are regular grids and leaves are separate quads, so the file keeps only their points; a small
Geometry Nodes modifier joins them up again when Blender opens it. Positions are rounded, some leaves are dropped,
the skies are packed inside, and a camera is added for every view.

Usage: python slim.py IN.blend OUT.blend [LEAF_SHARE] [EXTRA_SKY.exr]
"""
import os, sys, tempfile, time
import bpy
import numpy as np
from mathutils import Vector
from landform import R_RING, W_RING, warped
from preview import VIEWS

LEAVES = ('Vines', 'Roof garden', 'Roof flowers')
STEPS = {'Mountains': 16, 'Terraced gardens': 64, 'Dam': 128, 'Dam falls': 128}      # positions are rounded to 1/256 m, or to these


def read(coll, name, shape, kind=np.float32):
    a = np.empty(int(np.prod(shape)), kind); coll.foreach_get(name, a)
    return a.reshape(shape)


def as_grid(faces, n):
    """Find the grid behind a quad mesh: index table, which cells are filled, whether faces run backwards."""
    a = np.sort(faces[0]); ny = int(a[2] - a[0]); nx = n // ny if ny > 1 else 0
    if ny < 2 or nx * ny != n or nx < 2:
        return None
    x, y = faces // ny, faces % ny; wx, wy = np.ptp(x, 1) > 1, np.ptp(y, 1) > 1        # cells that close a ring
    x0, y0 = np.where(wx, nx - 1, x.min(1)), np.where(wy, ny - 1, y.min(1))
    want = np.stack([x0 * ny + y0, (x0 + 1) % nx * ny + y0, (x0 + 1) % nx * ny + (y0 + 1) % ny, x0 * ny + (y0 + 1) % ny], -1)
    if (np.sort(want, 1) != np.sort(faces, 1)).any():
        return None
    table = np.arange(n).reshape(nx, ny)
    if wx.any(): table = np.concatenate([table, table[:1]], 0)
    if wy.any(): table = np.concatenate([table, table[:, :1]], 1)
    keep = np.zeros((table.shape[0] - 1, table.shape[1] - 1), bool); keep[x0, y0] = True
    k = int(np.where(want[0] == faces[0, 0])[0][0])
    return table, keep, want[0, (k + 1) % 4] != faces[0, 1]


def whole(ob, v):
    """Mountains and terrace water are part of a larger grid: the place of each of their points in it."""
    if ob.name == 'Terrace water':
        i, a = np.rint((np.hypot(v[:, 0], v[:, 1]) - 800) / 1.8).astype(int), np.rint(np.arctan2(v[:, 1], v[:, 0]) / (2 * np.pi) * 4800).astype(int) % 4800
        return i * 4800 + a, len(np.arange(800, R_RING - W_RING / 2 + 6, 1.8)) * 4800
    for res in (2300, 1500, 1000, 700, 400) if ob.name == 'Mountains' else ():
        i = np.arange(res * res).reshape(res, res); xs = warped(11000, 3500, res); x, y = np.meshgrid(xs, xs, indexing='ij')
        f = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
        used = np.unique(f[(np.hypot(x, y).ravel()[f] > R_RING + 30).all(1)])
        if len(used) == len(v): return used, res * res
    return None


def rebuild(ob, shape, some, flip, smooth, flow, mat):
    """The modifier: a grid of the right size, moved onto the stored points, with unused cells removed."""
    g = bpy.data.node_groups.new('Rebuild ' + ob.name, 'GeometryNodeTree'); N, L = g.nodes.new, g.links.new
    g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    src, index = N('NodeGroupInput').outputs[0], N('GeometryNodeInputIndex').outputs[0]

    def stored(field, kind, at):
        s = N('GeometryNodeSampleIndex'); s.data_type = kind; s.domain = 'POINT'
        L(src, s.inputs['Geometry']); L(field, s.inputs['Value']); L(at, s.inputs['Index'])
        return s.outputs[0]

    def named(name, kind):
        a = N('GeometryNodeInputNamedAttribute'); a.data_type = kind; a.inputs[0].default_value = name
        return a.outputs[0]

    def step(kind, geo, **kw):
        n = N(kind)
        for k, v in kw.items(): setattr(n, k, v)
        L(geo, n.inputs[0])
        return n

    grid = N('GeometryNodeMeshGrid'); grid.inputs['Vertices X'].default_value, grid.inputs['Vertices Y'].default_value = shape
    n = step('GeometryNodeSetPosition', grid.outputs[0]); L(stored(N('GeometryNodeInputPosition').outputs[0], 'FLOAT_VECTOR', index), n.inputs['Position'])
    if flow:
        d = N('GeometryNodeFieldOnDomain'); d.data_type = 'FLOAT_VECTOR'; d.domain = 'POINT'; L(stored(named('flow', 'FLOAT_VECTOR'), 'FLOAT_VECTOR', index), d.inputs[0])
        n = step('GeometryNodeStoreNamedAttribute', n.outputs[0], data_type='FLOAT2', domain='CORNER'); n.inputs['Name'].default_value = 'flow'; L(d.outputs[0], n.inputs['Value'])
    if some:                                                    # cell number to the number of its first corner
        row, at = N('FunctionNodeIntegerMath'), N('FunctionNodeIntegerMath'); row.operation = 'DIVIDE_FLOOR'; at.operation = 'ADD'
        L(index, row.inputs[0]); row.inputs[1].default_value = shape[1] - 1; L(index, at.inputs[0]); L(row.outputs[0], at.inputs[1])
        n = step('GeometryNodeDeleteGeometry', n.outputs[0], domain='FACE'); L(stored(named('skip', 'BOOLEAN'), 'BOOLEAN', at.outputs[0]), n.inputs['Selection'])
    if flip: n = step('GeometryNodeFlipFaces', n.outputs[0])
    n = step('GeometryNodeSetShadeSmooth', n.outputs[0]); n.inputs['Shade Smooth'].default_value = smooth
    n = step('GeometryNodeSetMaterial', n.outputs[0]); n.inputs['Material'].default_value = mat
    L(n.outputs[0], N('NodeGroupOutput').inputs[0])
    ob.modifiers.new('Rebuild', 'NODES').node_group = g


def points_only(ob, pos, keep, flip, smooth, flow=None):
    old, name = ob.data, ob.data.name; me = bpy.data.meshes.new(name + ' points'); shape = pos.shape[:2]
    me.vertices.add(shape[0] * shape[1]); me.vertices.foreach_set('co', pos.astype(np.float32).ravel())
    if flow is not None:
        me.attributes.new('flow', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', np.c_[flow.reshape(-1, 2), np.zeros(shape[0] * shape[1])].astype(np.float32).ravel())
    if not keep.all():
        skip = np.zeros(shape, bool); skip[:-1, :-1] = ~keep; me.attributes.new('skip', 'BOOLEAN', 'POINT').data.foreach_set('value', skip.ravel())
    mat = old.materials[0]; me.materials.append(mat); ob.data = me; bpy.data.meshes.remove(old)
    rebuild(ob, shape, not keep.all(), flip, smooth, flow is not None, mat)


def check(ob, faces, middle):
    """The rebuilt surface must have the same faces in the same places."""
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()); me = ev.to_mesh(); c = read(me.polygons, 'center', (len(me.polygons), 3))
    good = len(me.polygons) == faces and np.allclose(c.mean(0), middle[0], atol=.05) and np.allclose(c.std(0), middle[1], atol=.05) and len(me.materials) > 0
    ev.to_mesh_clear()
    return good


def thin_trees(col, share, g):
    """Garden trees keep a share of their leaves. Each leaf is three faces, stored a third of the list apart; the unused species goes."""
    used = {int(k) for ob in bpy.data.objects for m in ob.modifiers if m.name == 'Instances' and any(getattr(n.inputs[0], 'default_value', None) == col for n in m.node_group.nodes if n.type == 'COLLECTION_INFO')
            for k in np.unique(read(ob.data.attributes['kind'].data, 'value', len(ob.data.vertices), np.int32))}
    for i, ob in enumerate(sorted(col.objects, key=lambda o: o.name)):
        old = ob.data; f = len(old.polygons); v, l, mi = read(old.vertices, 'co', (len(old.vertices), 3)), read(old.loops, 'vertex_index', (f, 4), np.int32), read(old.polygons, 'material_index', f, np.int32)
        wood, leaf = l[mi == 0], l[mi == 1].reshape(3, -1, 4); leaf = leaf[:, g.random(leaf.shape[1]) < (share if i in used else 0)].reshape(-1, 4)
        l = np.concatenate([wood, leaf]); u, j = np.unique(l, return_inverse=True); me = bpy.data.meshes.new(old.name); me.from_pydata(np.round(v[u] * 512) / 512, [], j.reshape(-1, 4)); me.update()
        for m in old.materials: me.materials.append(m)
        me.polygons.foreach_set('material_index', np.r_[np.zeros(len(wood), np.int32), np.ones(len(leaf), np.int32)]); ob.data = me; bpy.data.meshes.remove(old)
        print(f'slim: {ob.name}, {len(leaf) // 3:,} leaves', '' if i in used else '(not planted anywhere)')


def small_sky(path):
    """The same picture in half precision with DWA compression: about 5 MB instead of 400."""
    import OpenEXR
    with OpenEXR.File(path) as f:
        c = f.channels(); a = next(iter(c.values())).pixels if len(c) == 1 else np.stack([c[k].pixels for k in 'RGB'], -1)
    from scipy.ndimage import gaussian_filter
    a = gaussian_filter(a[..., :3], (2.5, 2.5, 0), mode=('nearest', 'wrap', 'nearest'))    # hides the clouds' fine dither
    new = os.path.join(tempfile.mkdtemp(), os.path.basename(path))
    OpenEXR.File({'compression': OpenEXR.DWAB_COMPRESSION, 'type': OpenEXR.scanlineimage}, {'RGB': a[..., :3].astype(np.float16)}).write(new)
    return new


def main(src, out, share=.3, sky=None):
    t = time.time(); bpy.ops.wm.open_mainfile(filepath=os.path.abspath(src)); g = np.random.default_rng(1)
    for ob in [o for o in bpy.data.objects if o.type == 'MESH' and not o.modifiers and o.data.users == 1 and len(o.data.polygons) > 5000 and o.name in bpy.context.scene.objects]:
        me = ob.data; n, f = len(me.vertices), len(me.polygons)
        if len(me.loops) != 4 * f or read(me.polygons, 'material_index', f, np.int32).any(): continue
        v, l = read(me.vertices, 'co', (n, 3)), read(me.loops, 'vertex_index', (f, 4), np.int32)
        at, k = None, STEPS.get(ob.name, 256); v = np.round(v * k) / k; smooth = bool(read(me.polygons, 'use_smooth', f, bool).mean() > .5); flow = None
        if 'flow' in me.uv_layers:
            flow = np.empty((n, 2), np.float32); flow[l.ravel()] = read(me.uv_layers['flow'].data, 'uv', (4 * f, 2)); flow = np.round(flow * 256) / 256
        if n == 4 * f and flow is None:                         # leaves: each quad is every other cell of a long two-point strip
            if ob.name in LEAVES: l = l[g.random(f) < share]
            keep = np.zeros((2 * len(l) - 1, 1), bool); keep[::2] = True; table, back, l0 = l[:, [0, 3, 1, 2]].reshape(-1, 2), False, l
        else:
            found = as_grid(l, n); l0 = l; at = None if found else whole(ob, v)
            if at:
                found = as_grid(at[0][l], at[1]); full = np.zeros((at[1], 3)); full[at[0]] = v
            if found is None: continue
            table, keep, back = found
        c = v[l0].mean(1); v = full if at else v; points_only(ob, v[table], keep, back, smooth, None if flow is None else flow[table])
        if not check(ob, len(l0), (c.mean(0), c.std(0))): raise SystemExit(f'slim: {ob.name} did not rebuild correctly')
        print(f'slim: {ob.name}, {len(l0):,} faces kept as {table.size:,} points')
    if 'Garden trees' in bpy.data.collections: thin_trees(bpy.data.collections['Garden trees'], .7, g)
    for me in bpy.data.meshes:                                  # rounded numbers compress well
        for a in ('size', 'turn'):
            if a in me.attributes: q = me.attributes[a].data; q.foreach_set('value', np.round(read(q, 'value', len(q)) * 128) / 128)
        if len(me.vertices):
            v = read(me.vertices, 'co', (len(me.vertices), 3)); k = min(STEPS.get(me.name.removesuffix(' points'), 256), 256) if np.ptp(v, axis=0).max() > 100 else 1024
            me.vertices.foreach_set('co', (np.round(v * k) / k).ravel()); me.update()
    for ob in bpy.data.objects:                                 # half a million trees would stall the viewport; renders still show them
        for m in ob.modifiers:
            if m.name == 'Instances': m.show_viewport = False
    for name, (eye, target, lens) in VIEWS.items():
        cam = bpy.data.cameras.new(name); cam.lens, cam.clip_start, cam.clip_end = lens, .1, 40000
        ob = bpy.data.objects.new('View ' + name, cam); ob.location = eye; ob.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat('-Z', 'Y').to_euler()
        bpy.context.scene.collection.objects.link(ob)
        if name == 'edge': bpy.context.scene.camera = ob
    for im in bpy.data.images:
        if im.filepath.endswith('.exr'): im.filepath = small_sky(bpy.path.abspath(im.filepath)); im.reload()
    if sky: bpy.data.images.load(small_sky(os.path.abspath(sky))).use_fake_user = True
    sc = bpy.context.scene; sc.render.engine = 'CYCLES'; cy = sc.cycles                 # so F12 renders as render.py does
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 3840, 2160, 100
    cy.samples, cy.use_adaptive_sampling, cy.use_denoising, cy.denoising_input_passes = 24, False, True, 'RGB_ALBEDO_NORMAL'
    cy.max_bounces, cy.transparent_max_bounces, cy.sample_clamp_indirect = 8, 24, 8
    cy.caustics_reflective = cy.caustics_refractive = False
    bpy.data.orphans_purge(do_recursive=True); bpy.ops.file.pack_all(); out = os.path.abspath(out)
    try:
        import zstandard as z                                   # Blender's own format, with a longer memory than Blender uses
        bpy.ops.wm.save_as_mainfile(filepath=out + '.raw', compress=False, copy=True)
        with open(out + '.raw', 'rb') as a, open(out, 'wb') as b:
            z.ZstdCompressor(compression_params=z.ZstdCompressionParameters.from_level(17, window_log=27, enable_ldm=True, threads=2)).copy_stream(a, b)
        os.remove(out + '.raw')
    except ImportError:
        bpy.ops.wm.save_as_mainfile(filepath=out, compress=True, copy=True)
    print(f'slim: {os.path.getsize(out) / 1e6:.0f} MB in {time.time() - t:.0f}s')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], *([float(sys.argv[3])] if len(sys.argv) > 3 else []), **({'sky': sys.argv[4]} if len(sys.argv) > 4 else {}))
