"""Ground plane of the terminal: decks, aprons, taxi ring, runway exits and glass facades.

Usage: python airside.py IN.blend OUT.blend
Each arm has an apron on its trailing side and open water on the other.
"""
import os, sys, math, time
import numpy as np
from landform import add_mesh, principled, arch_glass, sweep, smooth, exit_curve
from terminal import ARMS, R_HUB, R_TIP, EAVE, arm_angle, roof

R_TAXI0, R_TAXI1 = 700.0, 762.0
DECK = 0.0


def arm_half(r):
    t = np.clip((r - 150) / (R_TIP - 150), 0, 1)
    h = 92 - 34 * smooth(0, .45, t) + 20 * np.exp(-((t - .66) / .20) ** 2)
    return h * np.clip(1 - np.clip((t - .55) / .45, 0, 1) ** 2.1, 0, 1)


def place(r, d, k):
    """Point at radius r and distance d across arm k."""
    rr = np.arange(0, 1601.)
    lean = np.cos(np.arctan(r * np.interp(r, rr, np.gradient(arm_angle(rr)))))
    a = arm_angle(r) + d / (r * lean) + k * 2 * math.pi / ARMS
    return np.stack([r * np.cos(a), r * np.sin(a)], -1)


def ribbon(a, b, top, bottom=None):
    """Strip between two plan curves; with a bottom it becomes a closed-sided slab."""
    n = len(a)
    rows = [np.c_[a, np.full(n, top)], np.c_[b, np.full(n, top)]]
    if bottom is not None:
        rows = [np.c_[a, np.full(n, bottom)]] + rows + [np.c_[b, np.full(n, bottom)]]
    i = np.arange(n * len(rows)).reshape(len(rows), n)
    return np.concatenate(rows), np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)


def wall(p, z0, z1):
    n = len(p)
    v = np.concatenate([np.c_[p, np.broadcast_to(z0, n)], np.c_[p, np.broadcast_to(z1, n)]])
    i = np.arange(n - 1)
    return v, np.stack([i, i + 1, i + 1 + n, i + n], -1)


def fins(p, z0, z1, every=5.0, deep=.7, wide=.16):
    """Vertical mullions along a facade line."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    q = np.arange(0, s[-1], every)
    c = np.stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])], -1)
    h = np.interp(q, s, np.broadcast_to(z1, len(p)))
    t = np.stack([np.interp(q + 1, s, p[:, 0]), np.interp(q + 1, s, p[:, 1])], -1) - c
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
    m = np.stack([-t[:, 1], t[:, 0]], -1)
    v = [np.c_[c + sx * wide * t + sy * deep * m, zz] for zz in (np.full(len(q), z0), h)
         for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    n = len(q); base = np.arange(n)
    f = [np.stack([base + a * n, base + b * n, base + (b + 4) * n, base + (a + 4) * n], -1) for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))]
    return np.concatenate(v), np.concatenate(f)


def merge(parts):
    vs, fs, o = [], [], 0
    for v, f in parts:
        vs.append(v); fs.append(f + o); o += len(v)
    return np.concatenate(vs), np.concatenate(fs)


def apron_look(mat):
    """Concrete slabs with joints, tyre marks and patches of damp."""
    from landform import _nodes
    t, N, L, geo, noise, ramp, mix, maths = _nodes(mat); b = t.nodes['Principled BSDF']
    br = N('ShaderNodeTexBrick'); br.offset = 0; br.inputs['Scale'].default_value = 1
    br.inputs['Brick Width'].default_value = br.inputs['Row Height'].default_value = 7.5
    br.inputs['Mortar Size'].default_value = .035
    for k, c in (('Color1', (.33, .325, .31)), ('Color2', (.27, .268, .26)), ('Mortar', (.06, .06, .06))):
        br.inputs[k].default_value = (*c, 1)
    L(geo.outputs['Position'], br.inputs['Vector'])
    dirt = ramp(noise(.10, 8), (.35, (.62, .61, .60)), (.65, (1.08, 1.07, 1.05)))
    L(mix(1.0, br.outputs[0], dirt, 'MULTIPLY'), b.inputs['Base Color'])
    L(ramp(noise(.035, 5), (.42, (.22, .22, .22)), (.58, (.75, .75, .75))), b.inputs['Roughness'])


def floor_look(mat):
    """Large honed limestone slabs with hairline joints, polished enough to mirror the fall."""
    from landform import _nodes
    t, N, L, geo, noise, ramp, mix, maths = _nodes(mat); b = t.nodes['Principled BSDF']
    br = N('ShaderNodeTexBrick'); br.offset = .5; br.inputs['Scale'].default_value = 1
    br.inputs['Brick Width'].default_value, br.inputs['Row Height'].default_value = 2.4, 1.2
    br.inputs['Mortar Size'].default_value = .007; br.inputs['Mortar Smooth'].default_value = .4
    for k, c in (('Color1', (.575, .54, .475)), ('Color2', (.50, .468, .408)), ('Mortar', (.20, .185, .16))):
        br.inputs[k].default_value = (*c, 1)
    L(geo.outputs['Position'], br.inputs['Vector'])
    vein = ramp(noise(.9, 9), (.30, (.90, .895, .88)), (.70, (1.05, 1.045, 1.03)))
    L(mix(1.0, br.outputs[0], vein, 'MULTIPLY'), b.inputs['Base Color'])
    L(ramp(noise(.35, 4), (.3, (.07, .07, .07)), (.7, (.17, .17, .17))), b.inputs['Roughness'])


def build():
    concrete = principled('Apron', (.30, .30, .29), .75)[0]
    apron_look(concrete)
    asphalt = principled('Taxiway', (.075, .077, .080), .8)[0]
    stone = principled('Deck', (.56, .53, .47), .2)[0]; floor_look(stone)
    yellow = principled('Guide line', (.80, .52, .03), .5)[0]
    steel = principled('Mullion', (.75, .75, .73), .3, Metallic=.6)[0]
    glass = arch_glass('Facade glass', (.86, .94, .92))
    amber = principled('Interior glow', (.9, .7, .45), .6, Emission_Color=(1, .62, .28, 1), Emission_Strength=7.0)[0]
    deck, apron, line, panes, posts, glow, taxi, floors = ([] for _ in range(8))
    ang = np.linspace(0, 2 * math.pi, 1441)
    disc = lambda r: np.stack([r * np.cos(ang), r * np.sin(ang)], -1)
    deck.append(ribbon(disc(40), disc(R_HUB + 12), DECK + .3, -9))
    for k in range(ARMS):
        r = np.linspace(R_HUB - 20, R_TIP + 46, 240)            # beyond the roof the deck runs on to a point against the apron
        h = arm_half(r)
        deck.append(ribbon(place(r, -(h + 9), k), place(r, h + 2.2 - 10.9 * smooth(R_TIP - 6, R_TIP + 46, r), k),
                           DECK + .28 + .02 * smooth(R_HUB + 25, R_HUB + 45, r), -9))   # just under the hall floor where they overlap
        ra = np.linspace(R_HUB + 45, R_TAXI0 + 8, 160)          # apron on the trailing side
        ha = arm_half(ra)
        reach = 128 * smooth(R_HUB + 20, R_HUB + 130, ra)
        apron.append(ribbon(place(ra, -(ha + 9 + reach), k), place(ra, -(ha + 8), k), DECK, -9))
        mid = -(ha + 9 + .82 * reach)
        line.append(ribbon(place(ra, mid - .35, k), place(ra, mid + .35, k), DECK + .06))
        rf = np.linspace(R_HUB - 8, R_TIP - 19, 240)
        hf = np.maximum(arm_half(rf) - 9, .5)
        for side in (-1, 1):
            p = place(rf, side * hf, k)
            top = np.maximum(roof(p[:, 0], p[:, 1])[0] - 1.2, EAVE - 1.5)
            panes.append(wall(p, DECK + .3, top)); posts.append(fins(p, DECK + .3, top))
            for level in (5.4, 10.6):                           # upper floors, with a lit soffit
                q, w = place(rf, side * np.maximum(hf - 5, .3), k), place(rf, side * np.maximum(hf - 26, .1), k)
                floors.append(ribbon(q, w, DECK + level + .7, DECK + level))
                glow.append(ribbon(place(rf, side * np.maximum(hf - 6, .3), k), place(rf, side * np.maximum(hf - 7.2, .2), k), DECK + level - .06))
        c, m, zc = exit_curve(k)
        taxi.append(ribbon(c - 16 * m, c + 16 * m, zc, zc - 1.8))
        line.append(ribbon(c - .4 * m, c + .4 * m, zc + .07))
    ring = disc(R_HUB - 7)
    free = np.ones(len(ring), bool)
    a = np.arctan2(ring[:, 1], ring[:, 0])
    step = 2 * math.pi / ARMS
    off = (a - arm_angle(R_HUB) + step / 2) % step - step / 2
    free = np.abs(off) * R_HUB > arm_half(R_HUB) - 8
    cut = np.flatnonzero(np.diff(free.astype(int))) + 1
    for part in np.split(np.arange(len(ring)), cut):
        if len(part) > 3 and free[part[0]]:
            p = ring[part]
            top = roof(p[:, 0], p[:, 1])[0] - 1.2
            panes.append(wall(p, DECK + .3, top)); posts.append(fins(p, DECK + .3, top))
    taxi.append(ribbon(disc(R_TAXI0), disc(R_TAXI1), .5, -9))
    line.append(ribbon(disc((R_TAXI0 + R_TAXI1) / 2 - .4), disc((R_TAXI0 + R_TAXI1) / 2 + .4), .58))
    for name, parts, mat in (('Deck', deck, stone), ('Floors', floors, stone), ('Aprons', apron, concrete), ('Taxiways', taxi, asphalt),
                             ('Guide lines', line, yellow), ('Facade glass', panes, glass), ('Mullions', posts, steel),
                             ('Interior glow', glow, amber)):
        add_mesh(name, *merge(parts), mat, False)


if __name__ == '__main__':
    import bpy
    t = time.time()
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(sys.argv[1]))
    build()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(sys.argv[2]), compress=False)
    print(f'airside built in {time.time() - t:.1f}s')
