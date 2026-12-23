"""Garden plants for close views: ferns, hostas, azaleas, grass tufts and hanging strands, placed as instances."""
import math
import numpy as np
from landform import add_mesh, principled

FERN, HOSTA, AZALEA, TUFT, STRAND = range(0, 3), range(3, 5), range(5, 8), range(8, 10), range(10, 18)
LENGTHS = np.array([.35, .6, .9, 1.25, 1.6, 2.0, 2.5, 3.0])     # of the strand models, in metres


class Leaves:
    """Collects folded leaves; each is a strip either side of a midrib."""

    def __init__(self):
        self.v, self.f, self.n = [], [], 0

    def add(self, mid, side, half, fold=.35):
        mid, side = np.asarray(mid, float), np.asarray(side, float); t = np.gradient(mid, axis=0); side = np.broadcast_to(side, mid.shape)
        up = np.cross(t, side); up /= np.linalg.norm(up, axis=1, keepdims=True) + 1e-9; up = up * np.where(up[:, 2:] < 0, -1, 1); h = np.asarray(half, float)[:, None]
        m = len(mid); i = np.arange(m - 1) + self.n; self.v += [mid + side * h + up * h * fold, mid, mid - side * h + up * h * fold]
        self.f += [np.stack([i, i + 1, i + 1 + m, i + m], -1), np.stack([i + m, i + 1 + m, i + 1 + 2 * m, i + 2 * m], -1)]; self.n += 3 * m

    def mesh(self):
        return np.concatenate(self.v), np.concatenate(self.f)


def arch(g, long, lift, droop, turn, n):
    """A stalk that rises at angle lift and bends over by droop."""
    t = np.linspace(0, 1, n); e = lift - droop * t ** 1.3; d = np.stack([np.cos(e) * math.cos(turn), np.cos(e) * math.sin(turn), np.sin(e)], -1)
    return np.concatenate([np.zeros((1, 3)), np.cumsum((d[1:] + d[:-1]) / 2, 0)]) * long / (n - 1), d, np.array([-math.sin(turn), math.cos(turn), 0])


def fern(seed):
    g = np.random.default_rng(seed); out = Leaves()
    for i in range(15):
        long = g.uniform(.62, 1.0); p, d, s = arch(g, long, g.uniform(1.0, 1.45), g.uniform(1.0, 1.9), i * 2.4 + g.normal(0, .2), 18)
        out.add(p, s, np.linspace(.006, .002, 18), .1)
        for j in range(2, 18):
            t = j / 17; l = long * .27 * math.sin(math.pi * (.10 + .87 * t)) ** .8
            for w in (-1, 1):
                a = s * w * .90 + d[j] * .42 - [0, 0, .12]; a /= np.linalg.norm(a); q = np.array([0, .3, .7, 1])[:, None]
                out.add(p[j] + a * q * l - [0, 0, .10 * l] * q ** 2, np.cross(a, np.cross(s * w, d[j])), l * np.array([.05, .125, .085, .004]), .2)
    return out.mesh()


def hosta(seed):
    g = np.random.default_rng(seed); out = Leaves()
    for i in range(24):
        inner = i / 24; stalk = g.uniform(.16, .30); turn = i * 2.4 + g.normal(0, .15); lift = 1.35 - .75 * inner + g.normal(0, .08)
        p, d, s = arch(g, stalk, lift, .25, turn, 4); out.add(p, s, np.full(4, .007), .3)
        long = g.uniform(.24, .40); q, _, _ = arch(g, long, lift - .35, g.uniform(.9, 1.5), turn, 9); t = np.linspace(0, 1, 9)
        out.add(p[-1] + q, s, long * .34 * np.sin(math.pi * np.clip(t, .02, 1) ** .72) ** .85 + .002, .38)
    return out.mesh()


def dome(g, n, wide, high):
    d = g.normal(size=(n, 3)); d[:, 2] = np.abs(d[:, 2]) * .9 + .1; d /= np.linalg.norm(d, axis=1, keepdims=True)
    lump = 1 + .13 * np.sin(d[:, 0] * 7 + 1) * np.sin(d[:, 1] * 6 + 2)
    return d * [wide, wide, high] * lump[:, None], d


def azalea(seed):
    g = np.random.default_rng(seed); green, pink = Leaves(), Leaves(); p, d = dome(g, 560, .50, .55); p *= g.uniform(.78, 1, (560, 1))
    for a, n in zip(p, d):
        u = n + g.normal(0, .7, 3); u /= np.linalg.norm(u); s = np.cross(u, g.normal(size=3)); s /= np.linalg.norm(s); l = g.uniform(.05, .085)
        green.add(a + u * np.array([0, .45, 1])[:, None] * l, s, l * np.array([.05, .24, .01]), .25)
    p, d = dome(g, 75, .52, .57)
    for a, n in zip(p, d):
        x = np.cross(n, [.3, .8, .1]); x /= np.linalg.norm(x); y = np.cross(n, x); l = g.uniform(.030, .043)
        for k in range(5):
            c, s = math.cos(k * 1.2566), math.sin(k * 1.2566); u = x * c + y * s; w = y * c - x * s
            pink.add(a + (u[None] * np.array([0, .5, 1])[:, None] + n * np.array([0, .28, .30])[:, None]) * l, w, l * np.array([.08, .42, .20]), .1)
    return green.mesh(), pink.mesh()


def tuft(seed):
    g = np.random.default_rng(seed); out = Leaves()
    for _ in range(80):
        p, _, s = arch(g, g.uniform(.14, .36), g.uniform(.9, 1.5), g.uniform(.4, 1.6), g.uniform(0, 6.28), 6)
        out.add(p + np.r_[g.normal(0, .07, 2), 0], s, .0065 * np.array([.8, 1, 1, .9, .6, .05]), .3)
    return out.mesh()


def strand(seed, long):
    """A trailing stem of small heart-shaped leaves, hanging from the origin."""
    g = np.random.default_rng(seed); out = Leaves(); n = max(int(long * 9), 4); s = np.linspace(0, long, n); ph = g.uniform(0, 6.28, 2)
    path = lambda q: np.stack([.045 * np.sin(q * 2.6 + ph[0]) * np.minimum(q, 1), .045 * np.sin(q * 2.1 + ph[1]) * np.minimum(q, 1), -q], -1)
    out.add(path(s), [1, 0, 0], np.full(n, .0035), 0)
    for q in np.sort(g.random(int(long * 24)) ** .94) * long:
        a = g.uniform(0, 6.28); u = np.array([math.cos(a) * .8, math.sin(a) * .8, g.uniform(-1.0, .1)]); u /= np.linalg.norm(u); l = g.uniform(.07, .125) * (1 - .4 * q / long)
        side = np.cross(u, [0, 0, 1.]); side /= np.linalg.norm(side); t = np.array([0, .22, .5, .8, 1])[:, None]
        out.add(path(np.array([q])) + u * t * l - [0, 0, .25 * l] * t ** 2, side, l * np.array([.10, .40, .36, .16, .01]), .3)
    return out.mesh()


def models():
    """The plant collection, built once and kept out of the view layer."""
    import bpy
    from nature import leaf_material
    if 'Plants' in bpy.data.collections: return bpy.data.collections['Plants']
    col = bpy.data.collections.new('Plants'); bpy.context.scene.collection.children.link(col)
    mats = {n: leaf_material(n, *c) for n, c in (('Fern leaf', ((.060, .150, .024), (.17, .30, .05))), ('Hosta leaf', ((.045, .125, .040), (.15, .27, .08))),
                                                ('Azalea leaf', ((.030, .085, .020), (.09, .17, .035))), ('Grass leaf', ((.035, .090, .016), (.11, .19, .03))), ('Trail leaf', ((.050, .130, .024), (.15, .27, .05))))}
    petal = principled('Azalea petal', (.66, .07, .20), .5)[0]
    jobs = [('fern', fern(50 + i), 'Fern leaf') for i in range(3)] + [('hosta', hosta(60 + i), 'Hosta leaf') for i in range(2)] + [('azalea', azalea(70 + i), 'Azalea leaf') for i in range(3)]
    jobs += [('tuft', tuft(80 + i), 'Grass leaf') for i in range(2)] + [('strand', strand(90 + i, l), 'Trail leaf') for i, l in enumerate(LENGTHS)]
    for i, (name, mesh, mat) in enumerate(jobs):
        extra = mesh[1] if name == 'azalea' else None; v, f = mesh[0] if extra else mesh; n = len(f)
        if extra: f = np.concatenate([f, extra[1] + len(v)]); v = np.concatenate([v, extra[0]])
        ob = add_mesh(f'{i:02d} {name}', v, f, mats[mat])
        if extra:
            ob.data.materials.append(petal); k = np.zeros(len(f), np.int32); k[n:] = 1; ob.data.polygons.foreach_set('material_index', k)
        bpy.context.scene.collection.objects.unlink(ob); col.objects.link(ob)
    bpy.context.view_layer.layer_collection.children['Plants'].exclude = True
    return col


def bed(name, at, seed=0, lamps=None, scale=1.0):
    """Plant a bed: drifts of azalea, fern and hosta at the given points, with grass between them and clear ground round the lamps."""
    from landform import fbm
    from nature import instance
    from scipy.spatial import cKDTree
    if lamps is not None: at = at[cKDTree(lamps).query(at)[0] > 1.15]
    g = np.random.default_rng(seed); n = len(at); bloom = fbm(at[:, 0] + 500, at[:, 1] + 500, 9, 3, 148) > .56; shade = fbm(at[:, 0] + 90, at[:, 1] + 90, 7, 3, 149) > .52
    kind = np.where(bloom, g.choice(AZALEA, n), np.where(shade, g.choice(HOSTA, n), g.choice(FERN, n))); size = g.uniform(.65, 1.2, n) * np.where(shade & ~bloom, 1.25, 1)
    m = 3 * n; i = g.integers(0, n, m); low = at[i] + np.c_[g.normal(0, .16, (m, 2)), np.full(m, -.02)]
    return instance(name, np.concatenate([at, low]), np.r_[kind, g.choice(TUFT, m)], np.r_[size, g.uniform(.6, 1.2, m)] * scale, g.uniform(0, 6.28, n + m), models())


def hang(name, at, long, seed=0):
    """Hang strands from the given points, each close to the wanted length."""
    from nature import instance
    g = np.random.default_rng(seed); j = np.abs(np.log(LENGTHS[None] / long[:, None])).argmin(1)
    return instance(name, at, np.array(STRAND)[j], np.clip(long / LENGTHS[j], .8, 1.2), g.uniform(0, 6.28, len(at)), models())
