"""The circular dam under the runway: arcades, spillway falls, hanging ledges, and the gorge bridge.

Usage: python dam.py IN.blend OUT.blend
"""
import os, sys, math, time
import numpy as np
from landform import (add_mesh, principled, ring_profile, smooth, fbm, R_RING, W_RING, RING_Z, LAKE_Z, LOW_Z)
from airside import merge, ribbon
from flow import falling_water, foam_material

R_OUT = R_RING + W_RING / 2
CREST = RING_Z + float(ring_profile(1.0))
BAYS = 180                          # one bay every 2 degrees, about 55 m
FOOT = LOW_Z - 12
BRIDGE_DEG = 247.0


def spill_bays():
    """Bays that carry a waterfall, in groups of one to three with gaps to rest the eye."""
    rng = np.random.default_rng(21); out, b = [], 0
    while b < BAYS:
        run = rng.integers(1, 4)
        out += list(range(b, min(b + run, BAYS))); b += run + rng.integers(1, 4)
    gate = int(BRIDGE_DEG / 360 * BAYS)
    return [b for b in out if abs(b - gate) > 1]


def face(u, z):
    """How far the dam face stands out from the crest line: buttresses, arches, chutes and ledges."""
    down = np.clip((CREST - z) / (CREST - FOOT), 0, 1)
    d = 3 + 20 * down ** 1.7                                    # batter: thicker towards the foot
    fin = smooth(.36, .41, np.abs(u))
    d = d + fin * (3.5 + 11 * down ** 1.2)
    span, rise = .33, 8.0                                       # arcade, open between lake level and crest
    spring = CREST - 5 - rise
    head = spring + rise * np.sqrt(np.clip(1 - (u / span) ** 2, 0, 1))
    arch = (np.abs(u) < span) & (z > LAKE_Z + 7) & (z < head)
    d = np.where(arch, d - 13, d)
    chute = (np.abs(u) < .30) & (z < LAKE_Z + 1.5)
    d = np.where(chute, d - 2.5, d)
    for zl in (LAKE_Z + 4, -36.0, -64.0):                       # planted ledges
        d = d + (3.2 * smooth(2.0, 1.4, np.abs(z - zl))) * (1 - fin) * (1 - .0 * down)
    return d


def polar(a, r, z):
    return np.stack([r * np.cos(a), r * np.sin(a), z], -1)


def dam_wall():
    z = np.unique(np.r_[np.linspace(FOOT, CREST - .2, 92), LAKE_Z + np.array([1.4, 1.6, 2.0, 2.6, 5.4, 6.0, 6.9, 7.1]), [-38, -37.4, -34.6, -34, -66, -65.4, -62.6, -62]])
    u = np.unique(np.r_[np.linspace(-.5, .5, 27), [-.335, -.329, .329, .335, -.302, -.298, .298, .302, -.36, -.41, .36, .41]])
    uu = np.concatenate([b + u[:-1] + .5 for b in range(BAYS)])
    lu = np.concatenate([u[:-1]] * BAYS)
    aa, zz = np.meshgrid(uu / BAYS * 2 * math.pi, z, indexing='ij')
    v = polar(aa, R_OUT + face(lu[:, None], zz), zz)
    i = np.arange(aa.size).reshape(aa.shape); j = np.roll(i, -1, 0)
    return v.reshape(-1, 3), np.stack([i[:, :-1], j[:, :-1], j[:, 1:], i[:, 1:]], -1).reshape(-1, 4)


def caps():
    """Close the tops of the buttresses, which stand out beyond the crest rim."""
    u = np.unique(np.r_[np.linspace(-.5, .5, 27), [-.36, -.41, .36, .41]])[:-1]; uu = np.concatenate([b + u + .5 for b in range(BAYS)]); a = uu / BAYS * 2 * math.pi; z = np.full(len(a), CREST - .2)
    v = np.concatenate([polar(a, np.full(len(a), R_OUT - .5), z), polar(a, R_OUT + face(np.tile(u, BAYS), z), z)]); i = np.arange(len(a)); j = np.roll(i, -1); n = len(a)
    return v, np.stack([i, i + n, j + n, j], -1)


def surrounds(n=48):
    """A carved stone ring lining each arch, from its sill over the crown and down again."""
    bay = 2 * math.pi * R_OUT / BAYS; half, rise = .33 * bay, 8.0; spring = CREST - 5 - rise; sill = LAKE_Z + 5.4
    t = np.linspace(0, math.pi, n); x = np.r_[half, half * np.cos(t), -half]; z = np.r_[sill, spring + rise * np.sin(t), sill]
    g = np.stack([np.gradient(x), np.gradient(z)], -1); g[0], g[-1] = (0, 1), (0, -1); g /= np.linalg.norm(g, axis=1, keepdims=True); nx, nz = g[:, 1], -g[:, 0]
    down = np.clip((CREST - z) / (CREST - FOOT), 0, 1); d = 3 + 20 * down ** 1.7; parts = []
    for b in range(BAYS):
        rows = [polar((b + .5 + (x + e * nx) / bay) / BAYS * 2 * math.pi, R_OUT + d + o, z + e * nz) for e, o in ((-1.5, -12.6), (-1.5, .5), (-1.1, .9), (.5, .9), (.5, .55), (1.45, .55), (1.45, -.6))]
        i = np.arange(len(rows) * len(x)).reshape(len(rows), len(x)); parts.append((np.concatenate(rows), np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)))
    v = np.concatenate([p for p, _ in parts]); m = len(parts[0][0]); return v, np.concatenate([f + k * m for k, (_, f) in enumerate(parts)])


def arch_lights(n=30):
    """A strip of lamps under the curve of each arch, set back out of sight."""
    bay = 2 * math.pi * R_OUT / BAYS; half, rise = .33 * bay - 1.75, 8.0 - 1.75; spring = CREST - 13; t = np.linspace(.30, math.pi - .30, n)
    x, z = half * np.cos(t), spring + rise * np.sin(t); d = 3 + 20 * np.clip((CREST - z) / (CREST - FOOT), 0, 1) ** 1.7; parts = []
    for b in range(BAYS):
        a = (b + .5 + x / bay) / BAYS * 2 * math.pi; p, q = polar(a, R_OUT + d - 4.6, z), polar(a, R_OUT + d - 3.9, z); i = np.arange(n - 1)
        parts.append((np.concatenate([p, q]), np.stack([i, i + 1, i + 1 + n, i + n], -1)))
    return np.concatenate([p for p, _ in parts]), np.concatenate([f + k * 2 * n for k, (_, f) in enumerate(parts)])


def falls(nu=56, nz=60, sheets=2):
    """Each fall leaves the chute, arcs clear of the wall and frays as it drops."""
    parts, uvs, foam, fuv, rng = [], [], [], [], np.random.default_rng(22)
    for b in spill_bays():
        w = rng.uniform(.17, .29)
        for sheet in range(sheets):
            t = np.linspace(0, 1, nz)[None]
            u = np.linspace(-1, 1, nu)[:, None] * w * (1 + .16 * t)
            z = LAKE_Z + 1.2 + (LOW_Z - LAKE_Z - 1.2) * t ** 1.25
            wall = face(np.zeros_like(u), z)
            a = (b + .5 + u) / BAYS * 2 * math.pi
            fray = fbm(u * 420 + 300 * sheet + b * 31, z * .5 + 400, 9.0, 4, 71) - .5
            r = R_OUT + 1.2 + wall[:, :1] + 1.5 + (27 + 2 * sheet) * t ** .62 + fray * 7 * t
            z = np.broadcast_to(z, r.shape)
            v = polar(np.broadcast_to(a, r.shape), r, z)
            i = np.arange(nu * nz).reshape(nu, nz)
            parts.append((v.reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)))
            uvs.append(np.stack(np.broadcast_arrays(u * 55 + b * 77 + sheet * 19, LAKE_Z - z), -1).reshape(-1, 2))
        u, t = np.meshgrid(np.linspace(-1, 1, 30), np.linspace(0, 1, 20), indexing='ij')      # white water fans out
        a = (b + .5 + u * (w + .14 + .30 * t)) / BAYS * 2 * math.pi
        v = polar(a, R_OUT + 14 + 135 * t, np.full(a.shape, LOW_Z + .25 + .02 * (b % 5)))
        i = np.arange(u.size).reshape(u.shape)
        foam.append((v.reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)))
        fuv.append(np.stack([u, t], -1).reshape(-1, 2))
    return merge(parts), np.concatenate(uvs), merge(foam), np.concatenate(fuv)


def ledge_spots():
    """Planting points along the ledges and on top of the buttresses."""
    rng = np.random.default_rng(23); out = []
    for zl, n in ((LAKE_Z + 5.6, 2600), (-34.3, 2200), (-62.3, 2200)):
        b, u = rng.integers(0, BAYS, n), rng.uniform(-.34, .34, n)
        out.append(polar((b + .5 + u) / BAYS * 2 * math.pi, R_OUT + face(u, np.full(n, zl - 1.5)) - rng.uniform(.4, 2.2, n), np.full(n, zl)))
    return np.concatenate(out)


def bridge_path(n=400):
    a = math.radians(BRIDGE_DEG); d, s = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    t = np.linspace(0, 1, n)[:, None]
    return (R_OUT - 6 + 3400 * t) * d + 620 * t ** 2.2 * s


def bridge():
    """A slender maglev viaduct on V-shaped piers, entering the dam through a portal."""
    c = bridge_path(); g = np.gradient(c, axis=0); g /= np.linalg.norm(g, axis=1, keepdims=True)
    m = np.stack([-g[:, 1], g[:, 0]], -1); z = -14.0
    deck = [ribbon(c - 7 * m, c + 7 * m, z, z - 1.4), ribbon(c - 2.6 * m, c + 2.6 * m, z - 1.3, z - 5.0)]
    rail = [ribbon(c + o * m - .9 * m, c + o * m + .9 * m, z + .9, z) for o in (-3.4, 3.4)]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    from hall import tubes
    p, q = [], []
    for x in np.arange(70, s[-1], 96):
        at = lambda k: np.array([np.interp(x + k, s, c[:, 0]), np.interp(x + k, s, c[:, 1])])
        side = np.array([np.interp(x, s, m[:, 0]), np.interp(x, s, m[:, 1])])
        for k in (-26, 26):
            for w in (-2.2, 2.2):
                p.append([*(at(0) + side * w * .6), FOOT]); q.append([*(at(k) + side * w), z - 4.4])
    piers = tubes(np.array(p), np.array(q), 1.5, 10)
    cars = []
    for start, side in ((260, 3.4), (1500, -3.4)):              # two trains, eight cars each
        for i in range(8):
            t = np.linspace(start + i * 26, start + i * 26 + 25.2, 14)
            pc = np.stack([np.interp(t, s, c[:, 0] + side * m[:, 0]), np.interp(t, s, c[:, 1] + side * m[:, 1])], -1)
            pm = np.stack([np.interp(t, s, m[:, 0]), np.interp(t, s, m[:, 1])], -1)
            nose = np.ones(14)
            if i in (0, 7):
                e = np.clip(np.linspace(0, 2.2, 14), 0, 1); nose = np.sqrt(1 - (1 - (e if i == 0 else e[::-1])) ** 2 * .96)
            b = np.linspace(0, 2 * math.pi, 20, endpoint=False)
            cs, sn = np.sign(np.cos(b)) * np.abs(np.cos(b)) ** .6, np.sign(np.sin(b)) * np.abs(np.sin(b)) ** .6
            v = np.concatenate([(pc[:, None] + 1.75 * nose[:, None, None] * cs[None, :, None] * pm[:, None]),
                                (z + 1.1 + 1.9 * nose[:, None] + 1.9 * nose[:, None] * sn[None])[..., None]], -1)
            i0 = np.arange(280).reshape(14, 20); j0 = np.roll(i0, -1, 1)
            f = np.stack([i0[:-1], i0[1:], j0[1:], j0[:-1]], -1)
            cars.append((v.reshape(-1, 3), f))
    win = [k for k in (2, 3, 7, 8)]
    body = merge([(v, np.delete(f, win, 1).reshape(-1, 4)) for v, f in cars])
    glass = merge([(v, f[:, win].reshape(-1, 4)) for v, f in cars])
    return merge(deck + rail), piers, body, glass


def portal(half=9.5, n=40):
    """Where the trains enter: a stone arch standing proud of the wall on a tapered corbel, with rings of light inside."""
    a = math.radians(BRIDGE_DEG); d, s = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    at = lambda x, o, z: np.concatenate([(R_OUT + o)[..., None] * d + x[..., None] * s, z[..., None]], -1)
    t = np.linspace(0, math.pi, n); floor, spring, rise = -19.5, -11.0, 6.0

    def arch(e):
        return np.r_[half + e, (half + e) * np.cos(t), -half - e], np.r_[floor, spring + (rise + e) * np.sin(t), floor]

    def sheet(rows):
        v = np.concatenate([at(x, np.full(len(x), float(o)), z) for (x, z), o in rows]); k = len(rows[0][0][0]); i = np.arange(len(rows) * k).reshape(-1, k)
        return v, np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)

    w = half + 3; prism = np.array([(2, floor), (15, floor), (15, floor - 2), (2, floor - 14)])
    v = np.concatenate([at(np.full(4, x), prism[:, 0], prism[:, 1]) for x in (-w, w)])
    corbel = (v, np.array([(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (0, 3, 2, 1), (4, 5, 6, 7)]))
    stone = merge([sheet([(arch(e), o) for e, o in ((0, 2), (0, 14.4), (.5, 15), (1.7, 15), (1.7, 14.6), (3, 14.6), (3, 2))]), corbel])
    x, z = arch(-.05); dark = sheet([((x, z), 4.7), ((x * 0, z * 0 + floor), 4.7)])
    lamps = merge([sheet([(arch(-.12), o), (arch(-.12), o + .5)]) for o in (6.5, 9.5, 12.5)])
    return stone, dark, lamps


def add_portal():
    import bpy
    stone, dark, lamps = portal()
    add_mesh('Portal', *stone, bpy.data.materials['Arch stone'], False); add_mesh('Portal depth', *dark, principled('Tunnel dark', (.012, .012, .014), .9)[0], False)
    add_mesh('Portal lights', *lamps, bpy.data.materials['Arcade light'], False)


def build():
    concrete = principled('Dam concrete', (.44, .42, .38), .78)[0]
    concrete_look(concrete)
    pale = principled('Bridge deck', (.66, .65, .62), .5)[0]
    warm = principled('Arcade light', (1, .7, .4), .5, Emission_Color=(1, .58, .25, 1), Emission_Strength=11.0)[0]
    add_mesh('Dam', *dam_wall(), concrete, False); add_mesh('Buttress caps', *caps(), concrete, False)
    ang = np.linspace(0, 2 * math.pi, 1441); c = lambda r: np.stack([r * np.cos(ang), r * np.sin(ang)], -1)
    add_mesh('Arch surrounds', *surrounds(), principled('Arch stone', (.47, .44, .38), .75)[0], False)
    add_mesh('Arcade lights', *arch_lights(), warm, False)
    add_mesh('Crest rim', *merge([ribbon(c(R_OUT - .8), c(R_OUT + 3.4), CREST + 1.1, CREST - 1.4)]), pale, False)
    f, uv, foam, fuv = falls()
    add_mesh('Dam falls', *f, falling_water('Dam water', .32, .035, .40), True, uv)
    add_mesh('Dam foam', *foam, foam_material(), False, fuv)
    deck, piers, body, glass = bridge()
    add_mesh('Maglev viaduct', *deck, pale, False); add_mesh('Maglev piers', *piers, pale)
    add_mesh('Maglev trains', *body, principled('Train white', (.85, .86, .87), .2, Coat_Weight=1.0)[0])
    add_mesh('Train windows', *glass, principled('Train glass', (.01, .015, .02), .05)[0])
    add_portal()
    return len(spill_bays())


def concrete_look(mat):
    """Board-marked, water-stained concrete with moss under the ledges."""
    from landform import _nodes
    t, N, L, geo, noise, ramp, mix, maths = _nodes(mat)
    b = t.nodes['Principled BSDF']
    base = ramp(noise(.05, 8), (.3, (.30, .285, .255)), (.7, (.50, .48, .44)))
    stain = ramp(noise(.30, 6, (1, 1, .05), .6), (.38, (.30, .32, .27)), (.62, (1, 1, 1)))
    moss = ramp(noise(.09, 7, (1, 1, .4)), (.56, (0, 0, 0)), (.70, (1, 1, 1)))
    green = ramp(noise(.7, 4), (.3, (.018, .038, .010)), (.7, (.050, .080, .018)))
    L(mix(moss, mix(1.0, base, stain, 'MULTIPLY'), green), b.inputs['Base Color'])


if __name__ == '__main__':
    import bpy
    t = time.time()
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(sys.argv[1]))
    n = build()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(sys.argv[2]), compress=False)
    print(f'dam: crest {CREST:.0f} m, {n} spillways of {BAYS} bays, {time.time() - t:.1f}s')
