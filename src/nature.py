"""Forest: procedural trees instanced over the basin, the mountains and the arms' gardens.

Usage: python nature.py IN.blend OUT.blend MOUNTAINS.npz [DENSITY]
"""
import os, sys, math, time
import numpy as np
from scipy.spatial import cKDTree
from landform import fbm, terrace, smooth, add_mesh, exit_curve, R_RING, W_RING, LOW_Z
from terminal import ARMS


def tree(seed, leaves, tall, wide, leaf, conic=0.0):
    """One tree: tapered trunk, limbs, and leaves gathered in clumps. Returns wood and leaf quads."""
    rng = np.random.default_rng(seed)
    wood = []

    def limb(p, q, r0, r1, sides=6):
        d = (q - p) / np.linalg.norm(q - p)
        a = np.cross(d, [.3, .9, .1]); a /= np.linalg.norm(a); b = np.cross(d, a)
        t = np.arange(sides) / sides * 2 * math.pi
        c = np.cos(t)[:, None] * a + np.sin(t)[:, None] * b
        v = np.r_[p + c * r0, q + c * r1]
        i = np.arange(sides); j = (i + 1) % sides
        wood.append((v, np.stack([i, j, j + sides, i + sides], -1)))

    m = 15
    top = np.array([rng.normal(0, .04), rng.normal(0, .04), .78]) * tall
    limb(np.zeros(3), top, .022 * tall, .006 * tall, 8)
    f = rng.uniform(0, 1, m) ** .8
    a = np.arange(m) * 2.39996 + rng.normal(0, .3, m)
    spread = wide * np.sqrt(np.clip(1 - (1.7 * f - .75) ** 2 * .75, .1, 1)) * (1 - conic * f) * rng.uniform(.45, .85, m)
    c = np.stack([spread * np.cos(a), spread * np.sin(a), (.36 + .56 * f) * tall], -1)
    rad = wide * rng.uniform(.34, .52, m) * (1 - .55 * conic * f)
    for p in c:
        limb(top * np.clip(p[2] / tall - .12, .2, .95) / .78, p, .008 * tall, .002 * tall, 5)
    k = rng.integers(0, m, leaves)
    d = rng.normal(size=(leaves, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    d[:, 2] = np.where(d[:, 2] < -.3, -d[:, 2], d[:, 2])        # leaves crowd the lit side
    pos = c[k] + d * rad[k][:, None] * np.array([1, 1, .72]) * rng.uniform(.62, 1.05, (leaves, 1))
    n = d + rng.normal(0, .55, (leaves, 3)); n /= np.linalg.norm(n, axis=1, keepdims=True)
    u = np.cross(n, rng.normal(size=(leaves, 3))); u /= np.linalg.norm(u, axis=1, keepdims=True)
    w = np.cross(n, u); s = leaf * rng.uniform(.6, 1.25, (leaves, 1))
    lv = np.stack([pos - u * s, pos + w * s * .55, pos + u * s, pos - w * s * .55], 1).reshape(-1, 3)
    vs, fs, o = [], [], 0
    for v, q in wood:
        vs.append(v); fs.append(q + o); o += len(v)
    nw = sum(len(q) for q in fs)
    return np.concatenate(vs + [lv]), np.concatenate(fs + [np.arange(4 * leaves).reshape(-1, 4) + o]), nw


def leaf_material(name, dark, light):
    import bpy
    m = bpy.data.materials.new(name); m.use_nodes = True
    t = m.node_tree; N, L = t.nodes.new, t.links.new
    b = t.nodes['Principled BSDF']; b.inputs['Roughness'].default_value = .55
    info, ramp = N('ShaderNodeObjectInfo'), N('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color = (*dark, 1); ramp.color_ramp.elements[1].color = (*light, 1)
    each, a, z = N('ShaderNodeNewGeometry'), N('ShaderNodeMath'), N('ShaderNodeMath')     # shade varies by tree and by leaf
    a.operation, z.operation = 'MULTIPLY', 'MULTIPLY_ADD'; a.inputs[1].default_value = .45; z.inputs[1].default_value = .55
    L(each.outputs['Random Per Island'], a.inputs[0]); L(info.outputs['Random'], z.inputs[0]); L(a.outputs[0], z.inputs[2]); L(z.outputs[0], ramp.inputs[0]); L(ramp.outputs[0], b.inputs['Base Color'])
    tr, mix = N('ShaderNodeBsdfTranslucent'), N('ShaderNodeMixShader')
    gain = N('ShaderNodeMix'); gain.data_type = 'RGBA'; gain.blend_type = 'MULTIPLY'
    gain.inputs[0].default_value = 1; gain.inputs[7].default_value = (1.5, 1.7, .5, 1)
    L(ramp.outputs[0], gain.inputs[6]); L(gain.outputs[2], tr.inputs[0]); mix.inputs[0].default_value = .38
    L(b.outputs[0], mix.inputs[1]); L(tr.outputs[0], mix.inputs[2])
    L(mix.outputs[0], t.nodes['Material Output'].inputs[0])
    return m


def folded(v, f):
    """Turn flat diamond leaves into pointed, folded ones."""
    a, b, c, d = (v[f[:, i]] for i in range(4)); u, w = c - a, (b - d) / 2; n = np.cross(u, w); n *= .16 / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-9)
    m = a + u * .5 - n; pts = np.stack([a, a + u * .28 + w * .95, a + u * .66 + w * .74, c - n * .8, a + u * .66 - w * .74, a + u * .28 - w * .95, m], 1); k = np.arange(len(f))[:, None] * 7
    return pts.reshape(-1, 3), np.concatenate([k + q for q in ([0, 6, 2, 1], [6, 4, 3, 2], [0, 5, 4, 6])])


def species(leaves=22000, group='Trees', fine=False):
    """Tree models, kept in a hidden collection for instancing."""
    import bpy
    from landform import principled
    bark = principled('Bark', (.10, .075, .05), .95)[0]
    kinds = (('Camphor', (.018, .045, .010), (.060, .105, .020), 14, 6.2, 0), ('Banyan', (.022, .055, .012), (.085, .120, .022), 12, 7.4, 0),
             ('Fir', (.010, .030, .012), (.028, .060, .020), 17, 3.9, .85), ('Ginkgo', (.10, .10, .012), (.30, .19, .015), 13, 4.6, .3))
    col = bpy.data.collections.new(group); bpy.context.scene.collection.children.link(col)
    for i, (name, dark, light, tall, wide, conic) in enumerate(kinds):
        v, f, nw = tree(40 + i, leaves, tall, wide, 31.5 / math.sqrt(leaves), conic)
        if fine:
            lv, lf = folded(v, f[nw:]); f = np.concatenate([f[:nw], lf + len(v)]); v = np.concatenate([v, lv])
        ob = add_mesh(f'{i} {name}', v, f, bark, False)
        lift = 1.7 if fine else 1                               # indoor leaves are younger and brighter
        ob.data.materials.append(leaf_material(name, *(tuple(lift * c for c in q) for q in (dark, light))))
        mi = np.zeros(len(ob.data.polygons), np.int32); mi[nw:] = 1
        ob.data.polygons.foreach_set('material_index', mi)
        bpy.context.scene.collection.objects.unlink(ob); col.objects.link(ob)
    bpy.context.view_layer.layer_collection.children[group].exclude = True
    return col


def scatter(density, mountains):
    """Groves on the terraces, and trees rooted on the real carved faces of the mountains."""
    rng = np.random.default_rng(9)
    gap = 8.0 / math.sqrt(density)                              # terraces: groves, never in the water
    g = np.arange(-1420, 1420, gap); x, y = np.meshgrid(g, g)
    x, y = (q.ravel() + rng.uniform(-.5, .5, q.size) * gap for q in (x, y))
    r = np.hypot(x, y); k = (r > 830) & (r < 1398); x, y, r = x[k], y[k], r[k]
    z, level = terrace(x, y)
    ok = (z > -5.2) & ~np.isfinite(level)
    ok &= (fbm(x, y, 170, 4, 31) > .50) | (rng.random(len(x)) < .10)
    path = np.concatenate([exit_curve(i)[0] for i in range(ARMS)])
    ok &= cKDTree(path).query(np.stack([x, y], -1), workers=-1)[0] > 30
    p1 = np.stack([x, y, z - .3], -1)[ok]; s1 = rng.uniform(.45, 1.0, len(p1))
    d = np.load(mountains); v, f, n = d['v'], d['f'], d['n']
    c = v[f[:, 0]]; area = np.linalg.norm(np.cross(v[f[:, 2]] - c, v[f[:, 3]] - v[f[:, 1]]), axis=1) / 2
    up, dist = n[f[:, 0], 2], np.hypot(c[:, 0], c[:, 1])
    hold = smooth(.16, .62, up) * (.45 + .9 * smooth(.42, .58, fbm(c[:, 0], c[:, 1], 240, 4, 32)))   # cliffs keep a few
    fade = np.interp(dist, [1700, 3200, 5200, 8000], [1 / 80, 1 / 130, 1 / 330, 0])
    want = area * hold * fade * density * (c[:, 2] > LOW_Z + 1.5)
    m = rng.poisson(want); i = np.repeat(np.arange(len(f)), m)
    w = rng.dirichlet((1, 1, 1, 1), len(i))[..., None]
    p2 = (v[f[i]] * w).sum(1) - [0, 0, .8]; s2 = rng.uniform(.55, 1.25, len(p2)) * np.interp(dist[i], [1800, 5000], [.95, 1.6])
    s2 *= .55 + .45 * smooth(.2, .6, up[i])                     # stunted on steep rock
    p, size = np.concatenate([p1, p2]), np.r_[s1, s2]
    group = fbm(p[:, 0], p[:, 1], 160, 3, 33)
    kind = np.where(group < .44, 0, np.where(group < .54, 1, 2))
    kind[rng.random(len(p)) < .06] = 3                          # a scatter of gold
    return p, kind, size, rng.uniform(0, 2 * math.pi, len(p))


def instance(name, pts, kind, size, turn, col):
    import bpy
    me = bpy.data.meshes.new(name); me.vertices.add(len(pts))
    me.vertices.foreach_set('co', pts.astype(np.float32).ravel())
    for a, t, val in (('kind', 'INT', kind.astype(np.int32)), ('size', 'FLOAT', size.astype(np.float32)), ('turn', 'FLOAT', turn.astype(np.float32))):
        me.attributes.new(a, t, 'POINT').data.foreach_set('value', val)
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    g = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N, L = g.nodes.new, g.links.new

    def attr(a, t):
        n = N('GeometryNodeInputNamedAttribute'); n.data_type = t; n.inputs[0].default_value = a
        return n.outputs[0]

    src = N('GeometryNodeCollectionInfo'); src.inputs[0].default_value = col
    src.inputs['Separate Children'].default_value = True
    inst, xyz = N('GeometryNodeInstanceOnPoints'), N('ShaderNodeCombineXYZ')
    inst.inputs['Pick Instance'].default_value = True
    L(attr('turn', 'FLOAT'), xyz.inputs[2]); L(xyz.outputs[0], inst.inputs['Rotation'])
    L(N('NodeGroupInput').outputs[0], inst.inputs['Points']); L(src.outputs[0], inst.inputs['Instance'])
    L(attr('kind', 'INT'), inst.inputs['Instance Index']); L(attr('size', 'FLOAT'), inst.inputs['Scale'])
    L(inst.outputs[0], N('NodeGroupOutput').inputs[0])
    ob.modifiers.new('Instances', 'NODES').node_group = g
    return ob


if __name__ == '__main__':
    import bpy
    t = time.time()
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(sys.argv[1]))
    p, k, s, a = scatter(float(sys.argv[4]) if len(sys.argv) > 4 else 1.0, sys.argv[3])
    instance('Forest', p, k, s, a, species())
    from dam import ledge_spots
    from hall import garden
    garden(ledge_spots(), 'Dam ledge trees', .25, .62)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(sys.argv[2]), compress=False)
    print(f'{len(p):,} trees, by species {np.bincount(k).tolist()}, {time.time() - t:.1f}s')
