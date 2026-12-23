"""Terminal roof: a central hub and six spiral arms fused into one flowing surface.

Usage: python terminal.py SITE.blend OUT.blend
"""
import os, sys, math, time
import numpy as np
from landform import smooth, add_mesh, principled, arch_glass

ARMS, R_HUB, R_TIP = 6, 235.0, 640.0
R_EYE = 17.0            # oculus: the waterfall drops through here
SWEEP = math.radians(40)
GOLDEN = math.pi * (3 - math.sqrt(5))
EAVE = 15.0


def arm_angle(r):
    """Spiral that leaves the hub radially and trails with the traffic."""
    t = np.clip((r - 120) / (R_TIP - 120), 0, 1.1)
    return SWEEP * t ** 1.35


def roof(x, y):
    """Height of the roof, and a footprint value that is positive inside its edge."""
    r, a = np.hypot(x, y), np.arctan2(y, x)
    step = 2 * math.pi / ARMS
    off = (a - arm_angle(r) + step / 2) % step - step / 2       # angle from the nearest arm axis
    slope = np.gradient(arm_angle(np.linspace(0, 800, 801)))
    lean = np.cos(np.arctan(r * np.interp(r, np.arange(801), slope)))
    d = off * r * lean                                          # true distance across the arm
    t = np.clip((r - 150) / (R_TIP - 150), 0, 1)
    half = 92 - 34 * smooth(0, .45, t) + 20 * np.exp(-((t - .66) / .20) ** 2)   # a leaf: waist, belly, point
    half = half * np.clip(1 - np.clip((t - .55) / .45, 0, 1) ** 2.1, 0, 1)
    ridge = 50 - 21 * smooth(0, .85, t); ridge = EAVE + (ridge - EAVE) * (1 - .88 * smooth(.76, 1, t))     # sweeps down to a low prow
    d = d + .16 * half                                          # crest sits towards the leading edge
    q = np.clip(np.where(d > 0, d / np.maximum(1.16 * half, 1e-3), -d / np.maximum(.84 * half, 1e-3)), 0, 3)
    arm_f = 1 - q
    c = np.clip(1 - q, 0, 1)
    arm = EAVE + (ridge - EAVE) * (.62 * c ** .85 + .38 * c ** 2.6)   # sharp crest, wide low eaves
    qh = r / R_HUB
    dome = EAVE + 54 * np.clip(1 - qh ** 2.4, 0, 1) ** .72
    funnel = 1 - smooth(R_EYE, 92, r)                           # roof dips to feed the oculus
    dome = dome - 30 * funnel ** 1.6
    arm = np.where((arm_f > 0) & (r > 60), arm, 0); dome = np.where(qh < 1, dome, 0)
    p = 7.0
    z = (arm ** p + dome ** p) ** (1 / p)
    inside = np.maximum(arm_f * np.maximum(half, 0) * (r > 60), R_HUB - r)
    across = np.where(dome > arm, 1 - np.abs(np.cos(ARMS * off / 2)) ** .5 * smooth(R_HUB, 60, r) , q)
    return z, np.where(r < R_EYE, -1, inside), across


def normal(x, y, e=.6):
    gx = (roof(x + e, y)[0] - roof(x - e, y)[0]) / (2 * e)
    gy = (roof(x, y + e)[0] - roof(x, y - e)[0]) / (2 * e)
    n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def shell(step=2.2):
    s = np.arange(-R_TIP - 10, R_TIP + 10, step)
    x, y = np.meshgrid(s, s, indexing='ij')
    z, f, c = roof(x, y)
    f = np.where(is_glass(c, np.hypot(x, y)), -1, f)             # open under the skylights
    n = len(s); i = np.arange(n * n).reshape(n, n)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    q = q[(f.ravel()[q] > 0).all(1)]
    used, inv = np.unique(q, return_inverse=True); q = inv.reshape(-1, 4)
    v = np.stack([x, y, z - .9], -1).reshape(-1, 3)[used]
    e = np.concatenate([q[:, [i, (i + 1) % 4]] for i in range(4)]); key = np.sort(e, 1) @ [len(v), 1]
    _, first, count = np.unique(key, return_index=True, return_counts=True); e = e[first[count == 1]]      # open edges
    eye = e[(f.ravel()[used][e] >= 12).all(1)]; e = e[(f.ravel()[used][e] < 12).all(1)]; rim = np.unique(e)                        # of the eaves, not of the skylights
    p, inward = v[rim, :2].copy(), None
    for _ in range(6):                                          # slide the stepped grid edge out to the true outline
        g = np.stack([roof(p[:, 0] + .3, p[:, 1])[1] - roof(p[:, 0] - .3, p[:, 1])[1], roof(p[:, 0], p[:, 1] + .3)[1] - roof(p[:, 0], p[:, 1] - .3)[1]], -1) / .6
        n = np.maximum((g ** 2).sum(1), .2)[:, None]; inward = g / np.sqrt(n)
        p = p + np.clip((.25 - roof(p[:, 0], p[:, 1])[1])[:, None] * g / n, -1.2, 1.2)
    zz = roof(p[:, 0] + inward[:, 0] * .5, p[:, 1] + inward[:, 1] * .5)[0] - .9; ok = zz > EAVE - 3
    v[rim[ok], :2], v[rim[ok], 2] = p[ok], zz[ok]
    at = np.full(len(v), -1); at[rim] = np.arange(len(rim)); e = e[ok[at[e]].all(1)]; k = len(rim)
    top = v[rim]; back = np.c_[inward, np.zeros(k)]                                    # edge beam: a rounded lip, then a soffit
    rows = [top, top + back * -.35 + [0, 0, -.35], top + back * -.35 + [0, 0, -1.0], top + back * .1 + [0, 0, -1.35], top + back * 3.0 + [0, 0, -1.15]]
    beam = [np.stack([at[e[:, 0]] + i * k, at[e[:, 1]] + i * k, at[e[:, 1]] + (i + 1) * k, at[e[:, 0]] + (i + 1) * k], -1) for i in range(len(rows) - 1)]
    return (v, q), (np.concatenate(rows), np.concatenate(beam)), curb(v, eye)


def prow():
    """A smooth nose over each arm's point, where the roof is too narrow for tiles, with a rounded lip and a soffit."""
    from airside import arm_half, place
    r = 604 + (R_TIP - .15 - 604) * np.linspace(0, 1, 70) ** .8; s = np.linspace(-1, 1, 41); s = np.sign(s) * np.abs(s) ** .8; parts = []
    h = arm_half(r); rr, ss = np.meshgrid(r, s, indexing='ij')
    for k in range(ARMS):
        p = place(rr.ravel(), (ss * h[:, None]).ravel() * .998, k); z = roof(p[:, 0], p[:, 1])[0]; z = np.maximum(z, EAVE) - .72
        rows = [np.c_[p, z].reshape(len(r), len(s), 3)]
        under = np.c_[place(rr.ravel(), (ss * np.maximum(h - .4, .02)[:, None]).ravel(), k), np.full(rr.size, EAVE - 1.95)].reshape(rows[0].shape)
        v = np.concatenate([rows[0], under[:, ::-1]], 1); n, m = v.shape[:2]; i = np.arange(n * m).reshape(n, m); j = np.roll(i, -1, 1)      # a closed ring at every station
        parts.append((v.reshape(-1, 3), np.stack([i[:-1], i[1:], j[1:], j[:-1]], -1).reshape(-1, 4)))
    v = np.concatenate([a for a, _ in parts]); m = len(parts[0][0]); return v, np.concatenate([f + k * m for k, (_, f) in enumerate(parts)])


def curb(v, e):
    """Slide the skylight edges onto their true curve, in place, and frame them."""
    def off(x, y):                                              # metres outside the glass
        r = np.hypot(x, y); return np.minimum((roof(x, y)[2] - .13 * np.sqrt(np.clip((592 - r) / 90, .0004, 1))) * 62, r - 62)

    rim = np.unique(e); p = v[rim, :2].copy()
    for _ in range(8):
        g = np.stack([off(p[:, 0] + .3, p[:, 1]) - off(p[:, 0] - .3, p[:, 1]), off(p[:, 0], p[:, 1] + .3) - off(p[:, 0], p[:, 1] - .3)], -1) / .6
        n = np.maximum((g ** 2).sum(1), .3)[:, None]; p = p - np.clip(off(p[:, 0], p[:, 1])[:, None] * g / n, -.9, .9)
    ok = (np.abs(off(p[:, 0], p[:, 1])) < .25) & (np.linalg.norm(p - v[rim, :2], axis=1) < 4.5); g = g / np.sqrt(n)
    v[rim[ok], :2] = p[ok]; v[rim[ok], 2] = roof(p[ok, 0], p[ok, 1])[0] - .9
    at = np.full(len(v), -1); at[rim] = np.arange(len(rim)); e = e[ok[at[e]].all(1)]; k = len(rim); top, out = v[rim], np.c_[g, np.zeros(k)]
    rows = [top + [0, 0, .35], top - out * .3 + [0, 0, .35], top - out * .3 + [0, 0, -.8], top + out * .25 + [0, 0, -.8], top + out * .25 + [0, 0, .05]]
    f = [np.stack([at[e[:, 0]] + i * k, at[e[:, 1]] + i * k, at[e[:, 1]] + (i + 1) * k, at[e[:, 0]] + (i + 1) * k], -1) for i in range(4)]
    print(f'skylight edge: {ok.mean():.0%} of {k} points on the curve')
    return np.concatenate(rows), np.concatenate(f)


def seeds(spacing=4.5):
    """Golden-angle points on the roof. Index gaps that are Fibonacci numbers link neighbours."""
    k = np.arange(int((R_TIP / spacing) ** 2 * 3.7)) + .5
    r, a = spacing * .535 * np.sqrt(k), k * GOLDEN
    x, y = r * np.cos(a), r * np.sin(a)
    z, f, q = roof(x, y)
    return x, y, z, r, f, q


def is_glass(q, r, more=0.0):
    return (q < (.13 + more) * np.sqrt(np.clip((592 - r) / 90, 0, 1))) | (r < 62)       # the arms' skylights close in a long ellipse


def scales(spacing=4.5):
    """Overlapping kite-shaped scales, laid out like seeds in a sunflower."""
    x, y, z, r, f, q = seeds(spacing)
    ok = f > spacing * 1.0
    x, y, z, r, f, q = x[ok], y[ok], z[ok], r[ok], f[ok], q[ok]
    nn = normal(x, y)
    down = np.stack([nn[:, 0] * nn[:, 2], nn[:, 1] * nn[:, 2], nn[:, 2] ** 2 - 1], -1)
    out = np.stack([x, y, 0 * x], -1) / np.maximum(r, 1)[:, None]
    out = out - (out * nn).sum(1, keepdims=True) * nn
    u = down + .12 * out                                        # tip points the way rain runs off
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    w = np.cross(nn, u)
    kite = np.array([(-.62, 0, -.02), (-.22, .56, .05), (.45, .40, .16), (.86, 0, .22), (.45, -.40, .16), (-.22, -.56, .05)]) * spacing
    c = np.stack([x, y, z], -1)[:, None]
    v = c + kite[None, :, :1] * u[:, None] + kite[None, :, 1:2] * w[:, None] + kite[None, :, 2:] * nn[:, None]
    rng = np.random.default_rng(5)
    dice = rng.random(len(x))
    kind = np.zeros(len(x), int)                                # 0 pearl, 1 solar, 2 clear glass, 3 planted
    kind[dice < smooth(.16, .30, q) * (1 - smooth(.62, .86, q))] = 1    # solar flanks fade into pearl
    kind[(q > .80) & (dice > .45) & (f < 26)] = 3               # gardens along the eaves
    kind[is_glass(q, r, .045)] = 2                              # skylight spines, glass funnel
    return v, kind


def roof_garden(tiles, blades=110):
    """Sedum, grasses and flowers growing on the planted tiles."""
    g = np.random.default_rng(44); n = len(tiles) * blades; t = np.repeat(np.arange(len(tiles)), blades)
    i = g.integers(1, 5, n); a, b = np.sort(g.random((2, n)), 0); w = np.stack([a, b - a, 1 - b], -1) * .94 + .02
    root = tiles[t, 0] * w[:, :1] + tiles[t, i] * w[:, 1:2] + tiles[t, i + 1] * w[:, 2:]
    turn, tilt = g.uniform(0, 2 * math.pi, n), g.uniform(.1, .75, n); bloom = g.random(n) < .05
    high = np.where(bloom, g.uniform(.55, .8, n), g.uniform(.25, .75, n)) * np.repeat(g.uniform(.6, 1.3, len(tiles)), blades); wide = np.where(bloom, .26, g.uniform(.07, .19, n))
    u = np.stack([np.cos(turn), np.sin(turn), 0 * turn], -1); s = np.stack([-u[:, 1], u[:, 0], 0 * turn], -1) * wide[:, None]
    tip = root + u * (high * np.sin(tilt))[:, None] + [0, 0, 1] * (high * np.cos(tilt))[:, None]
    v = np.stack([root - s * .5, root + s * .5, tip + s * .35, tip - s * .35], 1)
    c = tip[bloom]; r = .16; flower = np.stack([c + [-r, -r, .02], c + [r, -r, .05], c + [r, r, .02], c + [-r, r, .05]], 1)
    quads = lambda q: (q.reshape(-1, 3), np.arange(4 * len(q)).reshape(-1, 4))
    return quads(v), quads(flower)


def add_shell():
    shell_mesh, beam, frame = shell(); m = principled('Shell', (.62, .60, .55), .5)[0]
    add_mesh('Roof shell', *shell_mesh, m); add_mesh('Roof eaves', *beam, m); add_mesh('Skylight curbs', *frame, m, False); add_mesh('Roof prows', *prow(), m)


def add_garden(tiles):
    from nature import leaf_material
    grass, bloom = roof_garden(tiles)
    add_mesh('Roof garden', *grass, leaf_material('Roof grass', (.050, .115, .022), (.17, .24, .05)), False)
    add_mesh('Roof flowers', *bloom, principled('Roof flower', (.70, .16, .24), .6)[0], False)


def add_scales():
    v, kind = scales(); add_garden(v[kind == 3])
    mats = (principled('Scale pearl', (.80, .79, .75), .28, Coat_Weight=.5)[0],
            principled('Scale solar', (.012, .030, .075), .12, Metallic=.35, Coat_Weight=1.0)[0],
            arch_glass('Scale glass', (.84, .93, .92), 1.3),
            principled('Scale planted', (.045, .095, .020), .95)[0])
    for k, name in enumerate(('pearl', 'solar', 'glass', 'planted')):
        p = v[kind == k].reshape(-1, 3)
        add_mesh('Scales ' + name, p, np.arange(len(p)).reshape(-1, 6), mats[k], False)
    return kind


def build():
    add_shell(); kind = add_scales()
    area = (roof(*np.meshgrid(np.arange(-660, 660, 4.), np.arange(-660, 660, 4.)))[1] > 0).sum() * 16
    return area, np.bincount(kind)


if __name__ == '__main__':
    import bpy
    t = time.time()
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(sys.argv[1]))
    area, n = build()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(sys.argv[2]), compress=False)
    print(f'roof plan area {area:,} m2, scales pearl/solar/glass/planted {n.tolist()}, {time.time() - t:.1f}s')
