"""Central hall: waterfall, pool, forest terraces, reed columns and the roof lattice.

Usage: python hall.py IN.blend OUT.blend   (run after nature.py, which makes the trees)
"""
import os, sys, math, time
import numpy as np
from landform import add_mesh, principled, sweep, fbm
from terminal import ARMS, R_HUB, R_EYE, seeds, roof, arm_angle
from airside import merge, ribbon

POOL_Z, R_PIT = -18.0, 40.0
SECTOR = 2 * math.pi / ARMS


def tubes(p, q, rad, sides=5):
    """Straight members from points p to q."""
    d = q - p; d /= np.linalg.norm(d, axis=1, keepdims=True)
    a = np.cross(d, np.where(np.abs(d[:, 2:]) > .9, [[1., 0, 0]], [[0, 0, 1.]])); a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(d, a); n = len(p); t = np.arange(sides) / sides * 2 * math.pi
    ring = np.cos(t)[:, None, None] * a + np.sin(t)[:, None, None] * b
    rad = np.broadcast_to(rad, n)[:, None]
    v = np.concatenate([(p + ring * rad).reshape(-1, 3), (q + ring * rad).reshape(-1, 3)])
    i = np.arange(sides * n).reshape(sides, n); j = np.roll(i, -1, 0); o = sides * n
    return v, np.stack([i, j, j + o, i + o], -1).reshape(-1, 4)


def lattice():
    """Gridshell beams joining each seed to its Fibonacci neighbours."""
    x, y, z, r, f, q = seeds()
    c = np.stack([x, y, z - 1.5], -1); ps, qs = [], []
    for gap in (21, 34, 55, 89, 144, 233, 377):
        a, b = np.arange(len(x) - gap), np.arange(gap, len(x))
        d = np.linalg.norm(c[a] - c[b], axis=1)
        ok = (f[a] > 2) & (f[b] > 2) & (d < 6.2) & (r[a] > R_EYE + 2)
        ps.append(c[a][ok]); qs.append(c[b][ok])
    return tubes(np.concatenate(ps), np.concatenate(qs), .17, 4)


def columns():
    """Twelve columns of bundled ribs that open like reeds and meet the roof."""
    p, q = [], []
    t = np.linspace(0, 1, 26)
    for k in range(12):
        a = k * math.pi / 6 + math.pi / 12
        cx, cy = 138 * math.cos(a), 138 * math.sin(a)
        for m in range(28):
            b = m / 28 * 2 * math.pi + 1.1 * t                  # a gentle twist, with the building
            rad = 1.5 + 17.5 * t ** 3.2
            x, y = cx + rad * np.cos(b), cy + rad * np.sin(b)
            top = roof(x[-1:], y[-1:])[0][0] - 1.6
            pts = np.stack([x, y, .3 + (top - .3) * (1 - (1 - t) ** 1.25)], -1)
            p.append(pts[:-1]); q.append(pts[1:])
    return tubes(np.concatenate(p), np.concatenate(q), .24, 6)


def terraces():
    """Six stepped gardens facing the fall, with open aisles between them towards the arms."""
    stone, soil, strip, spots = [], [], [], []
    rng = np.random.default_rng(3)
    a0 = arm_angle(R_HUB) + SECTOR / 2
    for k in range(ARMS):
        for i in range(6):
            r0, r1, z = 50 + 9.5 * i, 58.4 + 9.5 * i, 1.3 + 2.5 * i
            a = a0 + k * SECTOR + np.linspace(-1, 1, 48) * (.36 - .022 * i)
            c = lambda r: np.stack([r * np.cos(a), r * np.sin(a)], -1)
            stone.append(ribbon(c(r0), c(r1 + 1.1), z, .3))
            soil.append(ribbon(c(r0 + .7), c(r1 - .2), z + .12))
            strip.append(ribbon(c(r0 - .10), c(r0 - .02), z - .12))
            n = 16 + 2 * i
            r, b = rng.uniform(r0 + 1.2, r1 - .8, n), rng.uniform(a[1], a[-2], n)
            spots.append(np.stack([r * np.cos(b), r * np.sin(b), np.full(n, z)], -1))
    return merge(stone), merge(soil), merge(strip), np.concatenate(spots)


def fall_material():
    """Falling water: clear at the lip, breaking into bright aerated strands on the way down."""
    import bpy
    m = bpy.data.materials.new('Falling water'); m.use_nodes = True
    t = m.node_tree; N, L = t.nodes.new, t.links.new
    geo, scale, n1 = N('ShaderNodeNewGeometry'), N('ShaderNodeMapping'), N('ShaderNodeTexNoise')
    scale.inputs['Scale'].default_value = (2.6, 2.6, .055)
    n1.inputs['Scale'].default_value = 1.0; n1.inputs['Detail'].default_value = 7; n1.inputs['Roughness'].default_value = .68
    L(geo.outputs['Position'], scale.inputs[0]); L(scale.outputs[0], n1.inputs['Vector'])
    ramp = N('ShaderNodeValToRGB'); ramp.color_ramp.elements[0].position = .44; ramp.color_ramp.elements[1].position = .66
    L(n1.outputs[0], ramp.inputs[0])
    clear, white, trans, gloss = N('ShaderNodeBsdfTransparent'), N('ShaderNodeBsdfDiffuse'), N('ShaderNodeBsdfTranslucent'), N('ShaderNodeBsdfGlossy')
    white.inputs[0].default_value = trans.inputs[0].default_value = (.90, .95, .97, 1); gloss.inputs['Roughness'].default_value = .12
    a, b, c = (N('ShaderNodeMixShader') for _ in range(3))
    a.inputs[0].default_value = .55; b.inputs[0].default_value = .15
    L(white.outputs[0], a.inputs[1]); L(trans.outputs[0], a.inputs[2])
    L(a.outputs[0], b.inputs[1]); L(gloss.outputs[0], b.inputs[2])
    L(ramp.outputs[0], c.inputs[0]); L(clear.outputs[0], c.inputs[1]); L(b.outputs[0], c.inputs[2])
    L(c.outputs[0], t.nodes['Material Output'].inputs[0])
    return m


def waterfall():
    """Three nested sheets, narrowing as the water speeds up."""
    top = float(roof(np.array([R_EYE + 1.]), np.array([0.]))[0][0]) - .4
    parts, na, nz = [], 900, 160
    for s in range(3):
        a, u = np.meshgrid(np.linspace(0, 2 * math.pi, na), np.linspace(0, 1, nz), indexing='ij')
        z = top + (POOL_Z - top) * u ** 1.15
        w = fbm(a * 60 + 50 * s + 100, z * .5 + 200, 4.0, 4, 60 + s) - .5
        r = (R_EYE - .5 - 1.3 * s) * (1 - .30 * u ** .6) + w * 3.4 * u
        v = np.stack([r * np.cos(a), r * np.sin(a), z], -1).reshape(-1, 3)
        i = np.arange(na * nz).reshape(na, nz)
        parts.append((v, np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)))
    return merge(parts), top


def spray():
    """Loose droplets around the fall and where it lands."""
    rng = np.random.default_rng(8); n = 9000
    a, u = rng.uniform(0, 2 * math.pi, n), rng.random(n) ** .6
    z = 34 + (POOL_Z - 34) * u
    r = R_EYE * (1 - .28 * u) + rng.normal(0, .5 + 2.2 * u ** 3, n)
    p = np.stack([r * np.cos(a), r * np.sin(a), z], -1)
    return tubes(p, p - np.c_[0 * a, 0 * a, rng.uniform(.15, 1.3, n)], rng.uniform(.012, .04, n), 4)


def garden(spots):
    """Terrace planting, using the forest's tree models at a smaller size."""
    import bpy
    rng = np.random.default_rng(12); n = len(spots)
    me = bpy.data.meshes.new('Terrace trees'); me.vertices.add(n); me.vertices.foreach_set('co', spots.astype(np.float32).ravel())
    vals = (('kind', 'INT', rng.choice([0, 1, 1, 0, 3], n).astype(np.int32)), ('size', 'FLOAT', rng.uniform(.28, .68, n).astype(np.float32)),
            ('turn', 'FLOAT', rng.uniform(0, 6.28, n).astype(np.float32)))
    for a, t, v in vals:
        me.attributes.new(a, t, 'POINT').data.foreach_set('value', v)
    ob = bpy.data.objects.new('Terrace trees', me); bpy.context.scene.collection.objects.link(ob)
    ob.modifiers.new('Instances', 'NODES').node_group = bpy.data.node_groups['Forest']


def build():
    pale = principled('Lattice', (.78, .74, .66), .45)[0]
    stone = principled('Terrace stone', (.60, .55, .47), .55)[0]
    soil = principled('Moss', (.035, .070, .015), .95)[0]
    warm = principled('Warm light', (1, .7, .4), .5, Emission_Color=(1, .60, .26, 1), Emission_Strength=9.0)[0]
    pool = principled('Pool', (.010, .055, .055), .03, IOR=1.33)[0]
    beams = lattice(); add_mesh('Roof lattice', *beams, pale, False)
    add_mesh('Reed columns', *columns(), pale)
    s, g, l, spots = terraces()
    add_mesh('Terraces', *s, stone, False); add_mesh('Terrace moss', *g, soil, False); add_mesh('Terrace lights', *l, warm, False)
    garden(spots)
    v, f = sweep(.2, R_PIT + 1, lambda r: r * 0 + POOL_Z + .16 * np.sin(r * 1.7) * np.exp(-r / 26), 90, 256)
    add_mesh('Pool', v, f, pool)
    ang = np.linspace(0, 2 * math.pi, 361); d = lambda r: np.stack([r * np.cos(ang), r * np.sin(ang)], -1)
    wall = [ribbon(d(R_PIT), d(R_PIT + 1.2), z + 3.4, z) for z in (POOL_Z - .5, -12.0, -6.0, -3.2)]
    add_mesh('Pit walls', *merge(wall), stone, False)
    add_mesh('Pit lights', *merge([ribbon(d(R_PIT + .1), d(R_PIT + .5), z) for z in (-14.9, -8.4)]), warm, False)
    fall, top = waterfall()
    water = fall_material()
    add_mesh('Waterfall', *fall, water); add_mesh('Spray', *spray(), principled('Droplets', (.92, .96, .98), .1)[0])
    return len(beams[1]) // 4, top - POOL_Z


if __name__ == '__main__':
    import bpy
    t = time.time()
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(sys.argv[1]))
    n, drop = build()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(sys.argv[2]), compress=False)
    print(f'hall: {n:,} lattice beams, water falls {drop:.0f} m, {time.time() - t:.1f}s')
