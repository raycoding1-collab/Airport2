"""Site: a circular plateau above a karst gorge, with a lake, water terraces and the banked runway. Metres.

Usage: python landform.py OUT.blend /full/path/SKY.exr [MOUNTAIN_RESOLUTION]
Also writes mountains.npz beside OUT.blend, which nature.py plants.
"""
import os, sys, math, time
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

R_RING, W_RING = 1500.0, 140.0     # runway centreline radius and width
V_REF = 70.0                       # m/s at the outer edge, about 136 kt
BANK_MAX = math.atan(V_REF ** 2 / (9.81 * (R_RING + W_RING / 2)))   # side force is zero here
LAKE_Z = -6.0
RING_Z = 16.0                      # the runway sits on the crest of a circular dam
LOW_Z = -90.0                      # river and lower reservoir in the gorge outside
SUN_EL, SUN_AZ = 13.0, 60.0         # degrees; the peaks open towards the sunrise
STEP = 1.7                         # height of one water terrace
ARMS, R_TAXI1 = 6, 762.0


def fbm(x, y, scale, octaves=5, seed=0, ridged=False):
    x, y = np.broadcast_arrays(np.asarray(x, float), y)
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


def noise3(p, scale, octaves=4, seed=0):
    rng = np.random.default_rng(seed); q = np.asarray(p, float) / scale
    out, amp, tot = np.zeros(len(q)), 1.0, 0.0
    for _ in range(octaves):
        out += amp * map_coordinates(rng.random((48, 48, 48)), (q % 48).T, order=1, mode='grid-wrap')
        tot += amp; amp *= .5; q = q * 2.03
    return out / tot


def exit_curve(k, n=140):
    """Taxiway leaving the runway along its tangent and curling down to the taxi ring: plan, side vector, height."""
    a1 = k * 2 * math.pi / ARMS + math.radians(8)
    a0, r0, r1 = a1 + math.radians(62), R_TAXI1 - 6, R_RING - W_RING / 2 + 12
    u = lambda a: np.array([math.cos(a), math.sin(a)])
    w = lambda a: np.array([-math.sin(a), math.cos(a)])
    p = [r1 * u(a1), r1 * u(a1) + 620 * w(a1), r0 * u(a0) + 330 * u(a0) - 120 * w(a0), r0 * u(a0)]
    t = np.linspace(0, 1, n)[:, None]
    c = (1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1] + 3 * t * t * (1 - t) * p[2] + t ** 3 * p[3]
    g = np.gradient(c, axis=0); g /= np.linalg.norm(g, axis=1, keepdims=True)
    z = .55 + RING_Z * (1 - smooth(.06, .92, t[:, 0]))
    return c, np.stack([-g[:, 1], g[:, 0]], -1), z


def karst(x, y):
    """Slender limestone towers: tall peaks, each with a skirt of smaller ones."""
    rng = np.random.default_rng(7)
    n = 760
    ang, rad = rng.random(n) * 2 * math.pi, 2250 + 8600 * rng.random(n) ** .72
    px, py = rad * np.cos(ang), rad * np.sin(ang)
    keep = fbm(px, py, 2300, 2, 3) > .40 + .07 * smooth(3600, 2250, rad)
    px, py, rad = px[keep], py[keep], rad[keep]
    n = len(px)
    size = np.clip(rng.lognormal(math.log(142), .42, n), 65, 400) * (1 + .5 * smooth(3500, 9500, rad))
    high = size * rng.uniform(1.9, 3.7, n) * (.72 + .45 * smooth(2300, 5200, rad)) + 60
    k = 5
    a, d = rng.random((n, k)) * 2 * math.pi, rng.uniform(.6, 1.8, (n, k)) * size[:, None]
    px = np.r_[px, (px[:, None] + d * np.cos(a)).ravel()]
    py = np.r_[py, (py[:, None] + d * np.sin(a)).ravel()]
    f = rng.uniform(.28, .72, (n, k))
    high = np.r_[high, (high[:, None] * f * rng.uniform(.6, 1.1, (n, k))).ravel()]
    size = np.r_[size, (size[:, None] * f).ravel()]
    far = np.hypot(px, py) - size > 1840                        # keep the dam face and approach clear
    for deg, reach, wide in ((338, 4300, 620), (247, 3900, 420), (SUN_AZ, 5600, 1050)):   # main view, bridge, sunrise gap
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        along, off = px * c + py * s, np.abs(px * s - py * c)
        far &= ~((along > 0) & (along < reach) & (off < size * .8 + wide * (.45 + .55 * along / reach)))
    px, py, high, size = px[far], py[far], high[far], size[far]
    blunt = np.random.default_rng(17).uniform(1.35, 3.0, len(px))   # needles to domes
    wx = x + 170 * (fbm(x, y, 380, 4, 11) - .5) + 80 * (fbm(x, y, 95, 4, 12) - .5)
    wy = y + 170 * (fbm(x, y, 380, 4, 13) - .5) + 80 * (fbm(x, y, 95, 4, 14) - .5)
    d, i = cKDTree(np.c_[px, py]).query(np.c_[wx.ravel(), wy.ravel()], k=8, workers=-1)
    q = d / size[i]
    h = high[i] * np.where(q < 1, (1 - np.clip(q, 0, 1) ** blunt[i]) ** (.55 + .22 * (blunt[i] < 2)), 0) + .15 * high[i] * np.exp(-q * q * .7)
    h = (h ** 5).sum(1) ** .2
    return h.reshape(x.shape)


def outer(x, y):
    """Gorge floor, river islands and mountains."""
    r = np.hypot(x, y)
    floor = -121 + 78 * fbm(x, y, 800, 5, 21) + 30 * smooth(3200, 7000, r)
    floor = np.where(r < 1900, np.minimum(floor, -97 + 30 * smooth(1690, 1900, r)), floor)   # plunge pool
    k = karst(x, y)
    return floor + k + 46 * (fbm(x, y, 120, 5, 22, True) - .55) * np.clip(k / 160, 0, 1)


_path = None


def terrace(x, y):
    """Contour terraces from the runway down to the lake: ground height, and water level or NaN."""
    global _path
    r, a = np.hypot(x, y), np.arctan2(y, x)
    shore = 890 + 55 * np.sin(6 * a + r / 170) + 40 * (fbm(x, y, 300, 3, 24) - .5)
    t = np.clip((r - shore) / (1385 - shore), 0, 1)
    raw = LAKE_Z - .2 + (RING_Z - LAKE_Z - 1.2) * t ** 1.15 + 13 * (fbm(x, y, 330, 4, 25) - .5) * np.sin(math.pi * t) ** .7
    lev = np.floor(raw / STEP); f = raw / STEP - lev
    z = lev * STEP + STEP * smooth(.80, .97, f) + .55 * np.exp(-((f - .05) / .035) ** 2) - .35 * smooth(.09, .16, f) * smooth(.84, .74, f)
    wet = (fbm(x, y, 230, 3, 26) > .47) & (t > .02) & (t < .95)
    z = np.where(t <= 0, LAKE_Z - 14 * smooth(6, 60, shore - r), z)
    z = np.where(r > 1385, z + (RING_Z - .7 - z) * smooth(1385, 1412, r), z)
    if _path is None:
        c = [exit_curve(k) for k in range(ARMS)]
        _path = cKDTree(np.concatenate([q[0] for q in c])), np.concatenate([q[2] for q in c])
    d, i = _path[0].query(np.stack([x.ravel(), y.ravel()], -1), workers=-1)
    d, cap = d.reshape(x.shape), _path[1][i].reshape(x.shape) - 2.2
    m = smooth(75, 24, d)
    z = np.where(z > cap, z * (1 - m) + cap * m, z)
    level = np.where(wet & (d > 34) & (f > .02) & (f < .93), lev * STEP - .02, np.nan)
    return z, level


def height(x, y):
    r = np.hypot(x, y)
    return np.where(r < R_RING, terrace(x, y)[0], outer(x, y))


def weather(v, nrm):
    """Carve cliffs with real 3D relief: flutes, ledges and overhangs that a height map cannot hold."""
    steep = smooth(.80, .40, nrm[:, 2])
    big = noise3(v * [1, 1, .55], 75, 4, 51) - .5
    ledge = noise3(v * [.25, .25, 1.6], 26, 3, 52) - .5
    flute = noise3(v * [1, 1, .10], 17, 3, 53) - .5
    h = nrm * [1, 1, .15]; h /= np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-6)
    return v + h * (steep * (52 * big + 15 * ledge + 11 * flute))[:, None]


def vnormals(v, f):
    a = np.cross(v[f[:, 2]] - v[f[:, 0]], v[f[:, 3]] - v[f[:, 1]])
    n = np.stack([np.bincount(f.ravel(), np.repeat(a[:, c], 4), len(v)) for c in range(3)], -1)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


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


def add_mesh(name, v, f, mat, smooth_shade=True, uv=None):
    """Mesh object from arrays; uv is per vertex, in metres, for materials that flow along a surface."""
    import bpy
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v)); me.vertices.foreach_set('co', np.asarray(v, np.float32).ravel())
    k = f.shape[1]; idx = f.astype(np.int32).ravel()
    me.loops.add(f.size); me.loops.foreach_set('vertex_index', idx)
    me.polygons.add(len(f)); me.polygons.foreach_set('loop_start', np.arange(0, f.size, k, dtype=np.int32))
    if uv is not None:
        me.uv_layers.new(name='flow').data.foreach_set('uv', np.asarray(uv, np.float32)[idx].ravel())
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


def _nodes(m):
    """Small helpers for building shader graphs from world position."""
    t = m.node_tree; N, L = t.nodes.new, t.links.new
    geo = N('ShaderNodeNewGeometry')

    def noise(scale, detail, stretch=(1, 1, 1), rough=.55):
        mp, n = N('ShaderNodeMapping'), N('ShaderNodeTexNoise')
        mp.inputs['Scale'].default_value = stretch
        n.inputs['Scale'].default_value = scale; n.inputs['Detail'].default_value = detail; n.inputs['Roughness'].default_value = rough
        L(geo.outputs['Position'], mp.inputs[0]); L(mp.outputs[0], n.inputs['Vector']); return n.outputs[0]

    def ramp(fac, *stops):
        n = N('ShaderNodeValToRGB'); e = n.color_ramp.elements
        for k, (p, c) in enumerate(stops):
            q = e[k] if k < 2 else e.new(p)
            q.position, q.color = p, (*c, 1)
        L(fac, n.inputs[0]); return n.outputs[0]

    def mix(fac, a, b, mode='MIX'):
        n = N('ShaderNodeMix'); n.data_type = 'RGBA'; n.blend_type = mode
        if isinstance(fac, (int, float)):
            n.inputs[0].default_value = fac
        else:
            L(fac, n.inputs[0])
        L(a, n.inputs[6]); L(b, n.inputs[7]); return n.outputs[2]

    def maths(op, a, b, c=None):
        n = N('ShaderNodeMath'); n.operation = op
        for k, val in enumerate((a, b, c)):
            if val is None:
                continue
            if isinstance(val, (int, float)):
                n.inputs[k].default_value = val
            else:
                L(val, n.inputs[k])
        return n.outputs[0]
    return t, N, L, geo, noise, ramp, mix, maths


def ground_material():
    """Moss and scrub on ledges; weathered limestone with dark seeps and ochre bands on cliffs."""
    m, t, b = principled('Ground', (.05, .08, .03), .95)
    t, N, L, geo, noise, ramp, mix, maths = _nodes(m)
    sep = N('ShaderNodeSeparateXYZ'); L(geo.outputs['Normal'], sep.inputs[0])
    green = ramp(noise(.05, 9), (.30, (.010, .024, .007)), (.55, (.026, .052, .013)), (.75, (.065, .090, .024)))
    base = ramp(noise(.018, 10), (.30, (.115, .100, .080)), (.55, (.245, .222, .182)), (.78, (.36, .335, .285)))
    seep = ramp(noise(.075, 7, (1, 1, .07), .62), (.40, (.26, .25, .24)), (.60, (1, 1, 1)))
    ochre = ramp(noise(.035, 5, (.2, .2, 1.4)), (.52, (1, 1, 1)), (.70, (1.0, .80, .56)))
    rock = mix(1.0, mix(1.0, base, seep, 'MULTIPLY'), ochre, 'MULTIPLY')
    edge = maths('MULTIPLY_ADD', noise(.055, 9), .75, sep.outputs['Z'])
    L(mix(ramp(edge, (.66, (1, 1, 1)), (.84, (0, 0, 0))), green, rock), b.inputs['Base Color'])
    bump = N('ShaderNodeBump'); bump.inputs['Strength'].default_value = 1.0; bump.inputs['Distance'].default_value = 5
    L(maths('ADD', noise(.16, 10), noise(.22, 6, (1, 1, .12))), bump.inputs['Height']); L(bump.outputs[0], b.inputs['Normal'])
    return m


def garden_material():
    """Terraces: mown paths, rice green and ripe gold, darker on the retaining banks."""
    m, t, b = principled('Terrace ground', (.05, .08, .03), .9)
    t, N, L, geo, noise, ramp, mix, maths = _nodes(m)
    sep = N('ShaderNodeSeparateXYZ'); L(geo.outputs['Normal'], sep.inputs[0])
    crop = ramp(noise(.007, 3), (.36, (.020, .050, .010)), (.50, (.065, .105, .018)), (.60, (.19, .155, .030)), (.70, (.040, .080, .014)))
    fine = ramp(noise(.9, 6), (.3, (.55, .55, .55)), (.7, (1.25, 1.25, 1.2)))
    bank = ramp(noise(.3, 6), (.35, (.012, .026, .008)), (.7, (.050, .055, .030)))
    L(mix(ramp(sep.outputs['Z'], (.90, (0, 0, 0)), (.985, (1, 1, 1))), bank, mix(1.0, crop, fine, 'MULTIPLY')), b.inputs['Base Color'])
    bump = N('ShaderNodeBump'); bump.inputs['Strength'].default_value = .8; bump.inputs['Distance'].default_value = .5
    L(noise(1.4, 7), bump.inputs['Height']); L(bump.outputs[0], b.inputs['Normal'])
    return m


def water_material(name, color, ripple, dist):
    m, t, b = principled(name, color, .025, IOR=1.33)
    t, N, L, geo, noise, ramp, mix, maths = _nodes(m)
    bump = N('ShaderNodeBump'); bump.inputs['Strength'].default_value = .14; bump.inputs['Distance'].default_value = dist
    L(noise(ripple, 6), bump.inputs['Height']); L(bump.outputs[0], b.inputs['Normal'])
    return m


def build(res=1500, save='mountains.npz'):
    xs = warped(11000, 3500, res)
    v, f = grid(xs, xs)
    r = np.hypot(v[:, 0], v[:, 1])
    f = f[(r[f] > R_RING + 30).all(1)]
    used, inv = np.unique(f, return_inverse=True); v, f = v[used], inv.reshape(-1, 4)
    v = weather(v, vnormals(v, f))
    ground = ground_material()
    add_mesh('Mountains', v, f, ground)
    n = vnormals(v, f)
    np.savez(save, v=v.astype(np.float32), f=f.astype(np.int32), n=n.astype(np.float32))   # for planting
    rs, an = np.arange(800, R_RING - W_RING / 2 + 6, 1.8), np.linspace(0, 2 * math.pi, 4800, endpoint=False)
    rr, aa = np.meshgrid(rs, an, indexing='ij'); x, y = rr * np.cos(aa), rr * np.sin(aa)
    z, lev = terrace(x, y)
    i = np.arange(x.size).reshape(x.shape); j = np.roll(i, -1, 1)
    q = np.stack([i[:-1], i[1:], j[1:], j[:-1]], -1).reshape(-1, 4)
    add_mesh('Terraced gardens', np.stack([x, y, z], -1).reshape(-1, 3), q, garden_material())
    lv = lev.ravel()[q]
    ok = np.isfinite(lv).all(1) & (np.ptp(lv, axis=1) < .01)
    used, inv = np.unique(q[ok], return_inverse=True)
    add_mesh('Terrace water', np.stack([x, y, lev], -1).reshape(-1, 3)[used], inv.reshape(-1, 4), water_material('Paddy water', (.020, .035, .028), 1.2, .02))
    add_mesh('Lake', *sweep(1.0, 985, lambda r: r * 0 + LAKE_Z, 24, 256), water_material('Lake water', (.008, .040, .040), .12, .5))
    add_mesh('Gorge river', *sweep(R_RING + 40, 9000, lambda r: r * 0 + LOW_Z, 30, 256), water_material('River water', (.012, .045, .040), .06, 1.0))
    a, b2 = R_RING - W_RING / 2, R_RING + W_RING / 2
    asphalt = principled('Runway', (.055, .057, .062), .72)[0]
    paint = principled('Runway paint', (.80, .80, .77), .55)[0]
    prof = lambda r: RING_Z + ring_profile((r - a) / W_RING)
    add_mesh('Ring runway', *sweep(a, b2, prof, 40, 2048), asphalt)
    for r in (a + 4, a + 48, a + 92, b2 - 5):
        add_mesh('Edge line', *sweep(r, r + 1.4, lambda q: prof(q) + .06, 2, 2048), paint)
    for r in (a + 26, a + 70, a + 115):
        v, f = sweep(r, r + 1.1, lambda q: prof(q) + .06, 2, 1440)
        add_mesh('Lane dash', v, f[(np.arange(len(f)) % 8) < 4], paint)


def light(sky, elev=SUN_EL, azim=SUN_AZ):
    import bpy
    from mathutils import Vector
    s = bpy.context.scene
    w = bpy.data.worlds.new('Sky'); s.world = w; w.use_nodes = True
    e = w.node_tree.nodes.new('ShaderNodeTexEnvironment'); e.image = bpy.data.images.load(sky)
    w.node_tree.links.new(e.outputs[0], w.node_tree.nodes['Background'].inputs[0])
    ld = bpy.data.lights.new('Sun', 'SUN'); ld.energy = 17.0; ld.angle = math.radians(.53); ld.color = (1, .72, .47)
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
    out = os.path.abspath(sys.argv[1])
    build(int(sys.argv[3]) if len(sys.argv) > 3 else 1500, os.path.join(os.path.dirname(out), 'mountains.npz'))
    print(f'bank {math.degrees(BANK_MAX):.1f} deg, outer edge {float(ring_profile(1.0)):.1f} m, built {time.time() - t:.1f}s')
    if len(sys.argv) > 2:
        light(os.path.abspath(sys.argv[2]))
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=False)
