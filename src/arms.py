"""Gardens inside the six arms: a stream led out from the hall, tree islands, benches and hanging plants.

Usage: python arms.py IN.blend OUT.blend
"""
import math, os, sys, time
import numpy as np
from airside import arm_half, merge, place, ribbon
from hall import garden
from landform import add_mesh, fbm, principled, smooth
from terminal import ARMS, R_HUB, R_TIP

FLOOR, SEAT, HALF, KERB = .3, .78, 2.3, .75                    # the channel's rim doubles as a bench
R0, R1, BAY, GAP = R_HUB + 14, R_TIP - 118, 44.0, 6.0


def stream(r, k):
    """Distance of the stream from the arm's axis: a slow meander that keeps clear of the balconies."""
    return .17 * arm_half(r) * np.sin(2 * math.pi * r / 118 + 1.1 * k + 1.9) * smooth(R0 - 10, R0 + 40, r)


def bays():
    return [(a, min(a + BAY - GAP, R1)) for a in np.arange(R0, R1 - 12, BAY)]


def kerb(r, a, b, k, top, foot=FLOOR):
    return ribbon(place(r, a, k), place(r, b, k), top, foot)


def cap(r, a, b, k, top):
    """Close the end of a channel with a short wall across the flow."""
    d = np.linspace(a, b, 9); e = np.full(9, r)
    return ribbon(place(e, d, k), place(e + KERB, d, k), top, FLOOR)


def build_parts():
    g = np.random.default_rng(140); stone, water, moss, light, wood, legs, trees = ([] for _ in range(7))
    for k in range(ARMS):
        for n, (a, b) in enumerate(bays()):
            r = np.linspace(a, b, 70); c = stream(r, k)
            stone += [kerb(r, c - HALF - KERB, c - HALF, k, SEAT), kerb(r, c + HALF, c + HALF + KERB, k, SEAT)]
            stone += [cap(a, c[0] - HALF - KERB, c[0] + HALF + KERB, k, SEAT), cap(b - KERB, c[-1] - HALF - KERB, c[-1] + HALF + KERB, k, SEAT)]
            water.append(ribbon(place(r, c - HALF, k), place(r, c + HALF, k), SEAT - .10))
            for s in (-1, 1):
                e = c + s * (HALF + KERB); light.append(ribbon(place(r, e + s * .02, k), place(r, e + s * .16, k), FLOOR + .04))
            side = 1 if (n + k) % 2 else -1                     # a lens-shaped island against the stream
            ri = np.linspace(a + 3, b - 3, 60); t = np.linspace(0, 1, 60); bulge = 5.6 * np.sin(math.pi * t) ** .8
            inner = stream(ri, k) + side * (HALF + KERB); outer = inner + side * bulge
            stone.append(kerb(ri, outer, outer + side * .5, k, SEAT + .12))
            light.append(ribbon(place(ri, outer + side * .52, k), place(ri, outer + side * .68, k), FLOOR + .04))
            u = np.linspace(0, 1, 12); rr = np.repeat(ri[:, None], 12, 1); dd = inner[:, None] + (outer - inner)[:, None] * u
            z = SEAT - .05 + 1.0 * np.sin(math.pi * t)[:, None] * np.sin(math.pi * u) ** .7 + .22 * (fbm(rr * 3 + 70 * k, dd * 3 + 90, 5, 3, 141) - .5)
            p = np.concatenate([place(rr.ravel(), dd.ravel(), k), z.reshape(-1, 1)], -1); i = np.arange(p.shape[0]).reshape(z.shape)
            moss.append((p, np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)))
            for tt in np.linspace(.2, .8, 5) + g.uniform(-.04, .04, 5):
                q = np.interp(tt, t, ri); m = np.interp(tt, t, bulge); d = stream(q, k) + side * (HALF + KERB + m * g.uniform(.35, .65))
                trees.append(np.r_[place(np.array([q]), np.array([d]), k)[0], SEAT + .3])
            for s in (-1, 1):                                   # curved benches facing the windows
                for row in range(3):
                    rb = np.linspace(a + 8, b - 8, 26); h = arm_half(rb) - 9 - 7.2 - 2.6 * row
                    if h.min() < 14: continue
                    wood += [ribbon(place(rb, s * h, k), place(rb, s * (h - .55), k), .78, .70),
                             ribbon(place(rb, s * (h - .55), k), place(rb, s * (h - .62), k), 1.22, .74)]
                    for x in rb[1::5]:
                        q = np.array([x, x + .12]); hh = np.interp(q, rb, h); legs.append(ribbon(place(q, s * hh, k), place(q, s * (hh - .5), k), .70, FLOOR))
    return stone, water, moss, light, wood, legs, np.array(trees)


def hanging(count=170000):
    """Leaves over the inner edge of both balconies."""
    g = np.random.default_rng(143); k = g.integers(0, ARMS, count); s = g.choice([-1, 1], count); level = g.integers(0, 2, count)
    r = g.uniform(R_HUB - 6, R_TIP - 90, count); h = arm_half(r) - 9 - 26
    keep = h > 2; k, s, level, r, h = k[keep], s[keep], level[keep], r[keep], h[keep]; n = len(r)
    long = 2.9 * np.clip(fbm(r * 7 + 300 * k, 40. * s + 90 * level, 9, 3, 144) * 2.1 - .62, .03, 1)
    drop = g.random(n) ** 1.3 * long; d = s * (h - .10 - .45 * g.random(n) * np.minimum(drop + .3, 1))
    p = np.zeros((n, 3))
    for j in range(ARMS):
        m = k == j; p[m, :2] = place(r[m], d[m], j)
    p[:, 2] = FLOOR - .3 + np.where(level, 11.3, 6.1) + .12 - drop
    f = g.normal(0, .6, (n, 3)) + [0, 0, .5]; f /= np.linalg.norm(f, axis=1, keepdims=True)
    u = np.cross(f, g.normal(size=(n, 3))); u /= np.linalg.norm(u, axis=1, keepdims=True); w = np.cross(f, u); z = g.uniform(.09, .19, (n, 1))
    return np.stack([p - u * z, p + w * z * .6, p + u * z, p - w * z * .6], 1).reshape(-1, 3), np.arange(4 * n).reshape(-1, 4)


def undergrowth(per=300, blades=26):
    """Ferns and azaleas filling the islands: each clump is a rosette of arching leaves."""
    g = np.random.default_rng(147); at = []
    for k in range(ARMS):
        for n, (a, b) in enumerate(bays()):
            side = 1 if (n + k) % 2 else -1; t = g.random(per); r = a + 3 + (b - a - 6) * t; m = 5.6 * np.sin(math.pi * t) ** .8; u = g.uniform(.05, .95, per)
            z = SEAT - .1 + np.sin(math.pi * t) * np.sin(math.pi * u) ** .7
            at.append(np.c_[place(r, stream(r, k) + side * (HALF + KERB + m * u), k), z][m > .8])
    return rosettes(np.concatenate(at), blades)


def rosettes(c, blades=26, seed=147):
    """Fern clumps at the given points, with azaleas in patches."""
    g = np.random.default_rng(seed); n = len(c); size = g.uniform(.55, 1.25, n); bloom = fbm(c[:, 0] + 500, c[:, 1] + 500, 9, 3, 148) > .56
    i = np.repeat(np.arange(n), blades); q = len(i); a = g.uniform(0, 2 * math.pi, q); e = np.radians(g.uniform(22, 78, q)); s = size[i] * g.uniform(.45, .85, q)
    out = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], -1); tan = np.stack([-np.sin(a), np.cos(a), 0 * a], -1)
    w = (s * g.uniform(.07, .13, q))[:, None]; s = s[:, None]; p = c[i]; mid = p + out * s * .55 + [0, 0, .06]; tip = p + out * s - [0, 0, 1] * (s * .22)
    leaves = np.stack([p, mid + tan * w, tip, mid - tan * w], 1)
    j = np.repeat(np.flatnonzero(bloom), 16); a = g.uniform(0, 2 * math.pi, len(j)); rad = size[j] * g.uniform(.1, .5, len(j)); f = g.normal(0, .5, (len(j), 3)) + [0, 0, 1]
    f /= np.linalg.norm(f, axis=1, keepdims=True); x = np.cross(f, [1, 0, 0]); x /= np.linalg.norm(x, axis=1, keepdims=True); y = np.cross(f, x); h = g.uniform(.05, .10, (len(j), 1))
    o = c[j] + np.stack([np.cos(a) * rad, np.sin(a) * rad, size[j] * .62 - rad * .35], -1)
    petals = np.stack([o - x * h, o - y * h, o + x * h, o + y * h], 1)
    return [(v.reshape(-1, 3), np.arange(len(v) * 4).reshape(-1, 4)) for v in (leaves, petals)]


def uplights(trees, turns=(0, 2.6)):
    """Small lamps in the moss at the foot of each tree."""
    a = np.linspace(0, 2 * math.pi, 13); parts = []
    for i, (x, y, z) in enumerate(trees):
        for b in (i * 2.4 + q for q in turns):
            c = np.array([x + 1.5 * math.cos(b), y + 1.5 * math.sin(b)]); d = lambda e: c + e * np.stack([np.cos(a), np.sin(a)], -1)
            parts.append(ribbon(d(.02), d(.24), z + .62))
    return merge(parts)


def step_aside(v):
    """Move anyone standing in the stream or gardens to the nearest free floor. Changes v in place."""
    from terminal import arm_angle
    r = np.hypot(v[:, 0], v[:, 1]); a = np.arctan2(v[:, 1], v[:, 0]); step = 2 * math.pi / ARMS
    k = np.round((a - arm_angle(r)) / step).astype(int) % ARMS; moved = 0
    rr = np.arange(0, 1601.); lean = np.cos(np.arctan(r * np.interp(r, rr, np.gradient(arm_angle(rr)))))
    d = ((a - arm_angle(r) - k * step + math.pi) % (2 * math.pi) - math.pi) * r * lean
    g = np.random.default_rng(145)
    for i in np.flatnonzero((v[:, 2] < 1) & (r > R0 - 1) & (r < R1 + 2)):
        c = stream(r[i:i + 1], k[i])[0]; e = d[i] - c
        if abs(e) < 10.5:
            v[i, :2] = place(r[i:i + 1], np.array([c + math.copysign(10.6 + 2.5 * g.random(), e)]), k[i])[0]; moved += 1
    return moved


def clear_people():
    import bpy
    me = bpy.data.objects['Crowd'].data; v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3)
    n = step_aside(v); me.vertices.foreach_set('co', v.ravel()); return n


def build():
    import bpy
    stone, water, moss, light, wood, legs, trees = build_parts(); mat = bpy.data.materials
    add_mesh('Arm garden stone', *merge(stone), mat['Terrace stone'], False); add_mesh('Arm streams', *merge(water), mat['Pool'], False)
    add_mesh('Arm garden moss', *merge(moss), mat['Moss']); add_mesh('Arm garden lights', *merge(light), mat['Warm light'], False)
    add_mesh('Arm benches', *merge(wood), principled('Timber', (.36, .20, .10), .45)[0], False); add_mesh('Bench legs', *merge(legs), mat['Mullion'], False)
    add_mesh('Arm hanging plants', *hanging(), mat['Vine'], False); garden(trees, 'Arm trees', .26, .52)
    from nature import leaf_material
    fern, petals = undergrowth(); add_mesh('Arm ferns', *fern, leaf_material('Fern', (.045, .11, .020), (.11, .20, .035)), False)
    add_mesh('Arm azaleas', *petals, principled('Azalea', (.62, .07, .17), .6)[0], False)
    add_mesh('Tree uplights', *uplights(trees), principled('Tree uplight', (1, .85, .65), .5, Emission_Color=(1, .80, .52, 1), Emission_Strength=230.0)[0], False)
    return len(trees), clear_people()


if __name__ == '__main__':
    import bpy
    t = time.time()
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(sys.argv[1]))
    n, moved = build()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(sys.argv[2]), compress=False)
    print(f'arms: {n} trees, {moved} people moved aside, {time.time() - t:.1f}s')
