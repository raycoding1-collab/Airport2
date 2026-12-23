"""Site: karst mountains, basin, lake and the banked circular runway. Units are metres.

Usage: python landform.py OUT.blend [SKY.exr]
"""
import os, sys, math, time
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

R_RING, W_RING = 1500.0, 140.0     # runway centreline radius and width
V_REF = 70.0                       # m/s at the outer edge, about 136 kt
BANK_MAX = math.atan(V_REF ** 2 / (9.81 * (R_RING + W_RING / 2)))   # side force is zero here
LAKE_Z = -6.0


def fbm(x, y, scale, octaves=5, seed=0, ridged=False):
    rng = np.random.default_rng(seed)
    out, amp, tot = np.zeros_like(x), 1.0, 0.0
    for _ in range(octaves):
        g = rng.random((256, 256))
        n = map_coordinates(g, [(x / scale) % 256, (y / scale) % 256], order=1, mode='grid-wrap')
        out += amp * (1 - np.abs(2 * n - 1) if ridged else n)
        tot += amp; amp *= .5; scale /= 2.03
    return out / tot


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def ring_profile(s):
    """Height across the runway, s = 0 inner edge to 1 outer edge: flat, then steeper."""
    return W_RING * math.tan(BANK_MAX) * np.clip(s, 0, 1) ** 2 / 2


def karst(x, y):
    """Slender, fluted limestone towers: tall peaks, each with a skirt of smaller ones."""
    rng = np.random.default_rng(7)
    n = 620
    ang, rad = rng.random(n) * 2 * math.pi, 2350 + 8300 * rng.random(n) ** .75
    px, py = rad * np.cos(ang), rad * np.sin(ang)
    keep = fbm(px, py, 2300, 2, 3) > .40 + .10 * smooth(4200, 2400, rad)
    px, py, rad = px[keep], py[keep], rad[keep]
    n = len(px)
    size = np.clip(rng.lognormal(math.log(165), .38, n), 85, 420) * (1 + .5 * smooth(3500, 9500, rad))
    high = size * rng.uniform(1.5, 3.3, n) * (.60 + .55 * smooth(2300, 5200, rad))
    k = 4                                                       # satellites around each peak
    a, d = rng.random((n, k)) * 2 * math.pi, rng.uniform(.7, 1.7, (n, k)) * size[:, None]
    px = np.r_[px, (px[:, None] + d * np.cos(a)).ravel()]
    py = np.r_[py, (py[:, None] + d * np.sin(a)).ravel()]
    f = rng.uniform(.35, .75, (n, k))
    high = np.r_[high, (high[:, None] * f * rng.uniform(.5, 1.0, (n, k))).ravel()]
    size = np.r_[size, (size[:, None] * f).ravel()]
    far = np.hypot(px, py) > 2150                               # keep the approach clear
    px, py, high, size = px[far], py[far], high[far], size[far]
    wx = x + 190 * (fbm(x, y, 380, 4, 11) - .5) + 60 * (fbm(x, y, 85, 4, 12) - .5)
    wy = y + 190 * (fbm(x, y, 380, 4, 13) - .5) + 60 * (fbm(x, y, 85, 4, 14) - .5)
    d, i = cKDTree(np.c_[px, py]).query(np.c_[wx.ravel(), wy.ravel()], k=8, workers=-1)
    q = d / size[i]
    h = high[i] * np.where(q < 1, (1 - np.clip(q, 0, 1) ** 1.9) ** .85, 0) + .16 * high[i] * np.exp(-q * q * .8)
    h = (h ** 5).sum(1) ** .2                                   # soft union of towers
    return h.reshape(x.shape)


def height(x, y):
    r = np.hypot(x, y)
    hills = 60 * (fbm(x, y, 900, 5, 21) - .42) * smooth(1700, 2600, r)
    k = karst(x, y)
    cracks = 58 * (fbm(x, y, 120, 5, 22, True) - .55) * np.clip(k / 160, 0, 1)
    z = hills + k + cracks
    z += 5 * (fbm(x, y, 260, 4, 23) - 1.0) * smooth(980, 1080, r) * (1 - smooth(1330, 1400, r))
    a = np.arctan2(y, x)                                        # inner moat lake, shoreline with six bays
    shore = 890 + 55 * np.sin(6 * a + r / 170) + 40 * (fbm(x, y, 300, 3, 24) - .5)
    z -= 14 * (1 - smooth(shore - 45, shore + 12, r))
    s = (r - (R_RING - W_RING / 2)) / W_RING                    # embankment under the runway
    top = float(ring_profile(1.0))
    bank = np.where(s < 1, ring_profile(s), top * (1 - smooth(0, 115, r - R_RING - W_RING / 2)))
    m = smooth(-60, -8, r - (R_RING - W_RING / 2)) * (1 - smooth(100, 230, r - (R_RING + W_RING / 2)))
    return z * (1 - m) + (bank - .6) * m


def grid(xs, ys):
    x, y = np.meshgrid(xs, ys, indexing='ij')
    v = np.stack([x, y, height(x, y)], -1).reshape(-1, 3)
    i = np.arange(len(xs) * len(ys)).reshape(len(xs), len(ys))
    return v, np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)


def warped(extent, fine, n):
    """Grid lines dense over the airport and spreading towards the horizon."""
    t = np.linspace(-1, 1, n)
    return np.sign(t) * (fine * np.abs(t) + (extent - fine) * np.abs(t) ** 3.2)


def sweep(r0, r1, zf, nr, na):
    r, a = np.linspace(r0, r1, nr), np.linspace(0, 2 * math.pi, na, endpoint=False)
    rr, aa = np.meshgrid(r, a, indexing='ij')
    v = np.stack([rr * np.cos(aa), rr * np.sin(aa), np.broadcast_to(zf(rr), rr.shape)], -1).reshape(-1, 3)
    i = np.arange(nr * na).reshape(nr, na); j = np.roll(i, -1, 1)
    return v, np.stack([i[:-1], i[1:], j[1:], j[:-1]], -1).reshape(-1, 4)


def add_mesh(name, v, f, mat, smooth_shade=True):
    import bpy
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v)); me.vertices.foreach_set('co', np.asarray(v, np.float32).ravel())
    k = f.shape[1]
    me.loops.add(f.size); me.loops.foreach_set('vertex_index', f.astype(np.int32).ravel())
    me.polygons.add(len(f)); me.polygons.foreach_set('loop_start', np.arange(0, f.size, k, dtype=np.int32))
    me.update(calc_edges=True); me.validate()
    if smooth_shade:
        me.shade_smooth()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def principled(name, color, rough=.8, **kw):
    import bpy
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*color, 1); b.inputs['Roughness'].default_value = rough
    for k, val in kw.items():
        b.inputs[k.replace('_', ' ')].default_value = val
    return m, m.node_tree, b


def arch_glass(name, tint, reflect=1.0):
    """Clear architectural glass: Fresnel reflection over straight-through light, so daylight gets in."""
    import bpy
    m = bpy.data.materials.new(name); m.use_nodes = True
    t = m.node_tree; N, L = t.nodes.new, t.links.new
    clear, gloss = N('ShaderNodeBsdfTransparent'), N('ShaderNodeBsdfGlossy')
    fr, mix, k = N('ShaderNodeFresnel'), N('ShaderNodeMixShader'), N('ShaderNodeMath')
    clear.inputs[0].default_value = (*tint, 1); gloss.inputs['Roughness'].default_value = .02
    fr.inputs[0].default_value = 1.6; k.operation = 'MULTIPLY'; k.inputs[1].default_value = reflect
    L(fr.outputs[0], k.inputs[0]); L(k.outputs[0], mix.inputs[0])
    L(clear.outputs[0], mix.inputs[1]); L(gloss.outputs[0], mix.inputs[2])
    L(mix.outputs[0], t.nodes['Material Output'].inputs[0])
    return m


def ground_material():
    """Forest on gentle slopes, pale streaked limestone on cliffs."""
    m, t, b = principled('Ground', (.05, .08, .03), .95)
    N, L = t.nodes.new, t.links.new
    geo, sep = N('ShaderNodeNewGeometry'), N('ShaderNodeSeparateXYZ')
    L(geo.outputs['Normal'], sep.inputs[0])

    def noise(scale, detail):
        n = N('ShaderNodeTexNoise'); n.inputs['Scale'].default_value = scale; n.inputs['Detail'].default_value = detail
        L(geo.outputs['Position'], n.inputs['Vector']); return n.outputs[0]

    def ramp(fac, *stops):
        n = N('ShaderNodeValToRGB'); e = n.color_ramp.elements
        for k, (p, c) in enumerate(stops):
            q = e[k] if k < 2 else e.new(p)
            q.position, q.color = p, (*c, 1)
        L(fac, n.inputs[0]); return n.outputs[0]

    green = ramp(noise(.045, 9), (.3, (.012, .030, .008)), (.55, (.034, .068, .016)), (.75, (.085, .115, .028)))
    rock = ramp(noise(.02, 12), (.32, (.10, .095, .08)), (.6, (.30, .28, .24)), (.8, (.42, .39, .33)))
    add = N('ShaderNodeMath'); add.operation = 'MULTIPLY_ADD'
    L(noise(.03, 8), add.inputs[0]); add.inputs[1].default_value = .55; L(sep.outputs['Z'], add.inputs[2])
    cliff = ramp(add.outputs[0], (.70, (1, 1, 1)), (.86, (0, 0, 0)))
    mix = N('ShaderNodeMix'); mix.data_type = 'RGBA'
    L(cliff, mix.inputs[0]); L(green, mix.inputs[6]); L(rock, mix.inputs[7])
    L(mix.outputs[2], b.inputs['Base Color'])
    bump = N('ShaderNodeBump'); bump.inputs['Strength'].default_value = .9; bump.inputs['Distance'].default_value = 7
    L(noise(.11, 10), bump.inputs['Height']); L(bump.outputs[0], b.inputs['Normal'])
    return m


def build():
    xs = warped(11000, 3300, 1500)
    v, f = grid(xs, xs)
    add_mesh('Terrain', v, f, ground_material())
    water, t, b = principled('Water', (.012, .045, .042), .03, IOR=1.33)
    n, bump = t.nodes.new('ShaderNodeTexNoise'), t.nodes.new('ShaderNodeBump')
    n.inputs['Scale'].default_value = .12; n.inputs['Detail'].default_value = 6
    bump.inputs['Strength'].default_value = .12; bump.inputs['Distance'].default_value = .6
    geo = t.nodes.new('ShaderNodeNewGeometry')
    t.links.new(geo.outputs['Position'], n.inputs['Vector'])
    t.links.new(n.outputs[0], bump.inputs['Height']); t.links.new(bump.outputs[0], b.inputs['Normal'])
    add_mesh('Lake', *sweep(1.0, 985, lambda r: r * 0 + LAKE_Z, 24, 256), water)
    a, b2 = R_RING - W_RING / 2, R_RING + W_RING / 2
    asphalt = principled('Runway', (.055, .057, .062), .72)[0]
    paint = principled('Runway paint', (.80, .80, .77), .55)[0]
    prof = lambda r: ring_profile((r - a) / W_RING)
    add_mesh('Ring runway', *sweep(a, b2, prof, 40, 2048), asphalt)
    for r in (a + 4, a + 48, a + 92, b2 - 5):
        add_mesh('Edge line', *sweep(r, r + 1.4, lambda q: prof(q) + .06, 2, 2048), paint)
    for r in (a + 26, a + 70, a + 115):
        v, f = sweep(r, r + 1.1, lambda q: prof(q) + .06, 2, 1440)
        add_mesh('Lane dash', v, f[(np.arange(len(f)) % 8) < 4], paint)


def light(sky, elev=9.0, azim=60.0):
    import bpy
    from mathutils import Vector
    s = bpy.context.scene
    w = bpy.data.worlds.new('Sky'); s.world = w; w.use_nodes = True
    e = w.node_tree.nodes.new('ShaderNodeTexEnvironment'); e.image = bpy.data.images.load(sky)
    w.node_tree.links.new(e.outputs[0], w.node_tree.nodes['Background'].inputs[0])
    ld = bpy.data.lights.new('Sun', 'SUN'); ld.energy = 15.3; ld.angle = math.radians(.53); ld.color = (1, .68, .40)
    lo = bpy.data.objects.new('Sun', ld); s.collection.objects.link(lo)
    el, az = math.radians(elev), math.radians(azim)
    to_sun = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    lo.rotation_euler = to_sun.to_track_quat('Z', 'Y').to_euler()


def camera(loc, target, lens=28):
    import bpy
    from mathutils import Vector
    c = bpy.data.objects.new('Cam', bpy.data.cameras.new('Cam')); bpy.context.scene.collection.objects.link(c)
    c.location = loc; c.data.lens = lens; c.data.clip_end = 60000
    c.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.scene.camera = c
    return c


if __name__ == '__main__':
    import bpy
    t = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    build()
    print(f'bank {math.degrees(BANK_MAX):.1f} deg, outer edge {float(ring_profile(1.0)):.1f} m, built {time.time() - t:.1f}s')
    if len(sys.argv) > 2:
        light(os.path.abspath(sys.argv[2]))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(sys.argv[1]), compress=True)
