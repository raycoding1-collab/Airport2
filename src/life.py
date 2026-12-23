"""Close-up detail: people, vehicles, stand markings, arm falls, hanging plants, walkways and lights.

Usage: python life.py IN.blend OUT.blend
"""
import os, sys, math, time
import numpy as np
from landform import add_mesh, principled, arch_glass, ring_profile, sweep, exit_curve, smooth, fbm, R_RING, W_RING, RING_Z, LAKE_Z
from terminal import ARMS, R_HUB, R_TIP, arm_angle, roof
from airside import merge, ribbon, place, arm_half, R_TAXI0, R_TAXI1
from aircraft import stands
from flow import falling_water
from hall import tubes, SECTOR
from nature import instance


def loft(rows, n=12):
    """Closed tube through (x, y, z, half width, half depth) rows."""
    r = np.array(rows, float); a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    v = np.stack([r[:, None, 0] + r[:, None, 3] * np.cos(a), r[:, None, 1] + r[:, None, 4] * np.sin(a), np.broadcast_to(r[:, None, 2], (len(r), n))], -1)
    i = np.arange(len(r) * n).reshape(len(r), n); j = np.roll(i, -1, 1)
    return v.reshape(-1, 3), np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4)


def box(c, s):
    c, s = np.array(c, float), np.array(s, float) / 2
    v = np.array([(x, y, z) for z in (-1, 1) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) * s + c
    return v, np.array([(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])


def figure(seed):
    """A dressed traveller facing +Y: legs, coat or jacket, arms, head, hair and sometimes luggage."""
    g = np.random.default_rng(seed); st = g.uniform(.0, .30); coat = g.random() < .45; w = g.uniform(.92, 1.1)
    legs = [loft([(s * .09, s2 * st, .03, .05, .12), (s * .09, s2 * st - .02, .09, .05, .06), (s * .095, s2 * st * .55, .48, .062, .068), (s * .09, 0, .90, .085, .095)]) for s, s2 in ((-1, 1), (1, -1))]
    hem = .52 if coat else .84
    top = [loft([(0, 0, hem - .01, .02, .02), (0, 0, hem, .19 * w, .14 * w), (0, 0, 1.02, .165 * w, .12 * w), (0, .01, 1.26, .20 * w, .13 * w), (0, 0, 1.42, .19 * w, .11), (0, 0, 1.49, .07, .065)], 16)]
    top += [loft([(s * .22 * w, 0, 1.42, .055, .06), (s * .255 * w, -s2 * .04, 1.16, .047, .05), (s * .25 * w, s2 * st * .5 + .05, .90, .036, .04)]) for s, s2 in ((-1, 1), (1, -1))]
    e = np.linspace(-1, 1, 9); cap = np.sqrt(np.maximum(1 - e ** 2, .003))
    skin = [loft([(0, 0, 1.46, .05, .05), (0, .005, 1.55, .05, .052)]), loft([(0, .012, 1.635 + .118 * a, .076 * b, .094 * b) for a, b in zip(e, cap)])]
    cut = 3 if g.random() < .5 else 1                           # short or long hair
    hair = [loft([(0, -.014, 1.655 + .115 * a, .085 * b, .100 * b) for a, b in zip(e[cut:], cap[cut:])])]
    bag = []
    if g.random() < .5:
        bag = [box((.36, -.22, .36), (.36, .22, .56)), box((.36, -.22, .82), (.22, .03, .36))]
    elif g.random() < .5:
        bag = [box((0, -.20, 1.20), (.28, .16, .42))]
    return legs, top, skin, hair, bag


def crowd_models(count=14):
    import bpy
    pal = [(.03, .035, .05), (.20, .17, .13), (.42, .38, .31), (.55, .54, .50), (.10, .14, .20), (.30, .06, .05), (.05, .12, .11), (.62, .45, .18), (.012, .012, .014), (.18, .22, .26)]
    cloth = [principled(f'Cloth {i}', c, .85)[0] for i, c in enumerate(pal)]
    skins = [principled(f'Skin {i}', c, .5)[0] for i, c in enumerate(((.50, .31, .21), (.36, .20, .12), (.60, .40, .29), (.16, .085, .050)))]
    hairs = [principled(f'Hair {i}', c, .5)[0] for i, c in enumerate(((.010, .008, .007), (.05, .028, .015), (.22, .20, .18)))]
    col = bpy.data.collections.new('People'); bpy.context.scene.collection.children.link(col); g = np.random.default_rng(77)
    for k in range(count):
        parts = figure(100 + k); flat = [(p, i) for i, grp in enumerate(parts) for p in grp]
        v, f = merge([p for p, _ in flat])
        ob = add_mesh(f'P{k:02d}', v, f, cloth[g.integers(len(cloth))])
        for m in (cloth[g.integers(len(cloth))], skins[g.integers(4)], hairs[g.integers(3)], cloth[g.integers(len(cloth))]):
            ob.data.materials.append(m)
        ob.data.polygons.foreach_set('material_index', np.concatenate([np.full(len(p[1]), i, np.int32) for p, i in flat]))
        bpy.context.scene.collection.objects.unlink(ob); col.objects.link(ob)
    bpy.context.view_layer.layer_collection.children['People'].exclude = True
    return col


def crowd_spots():
    """People gather by the fall and in the aisles, and stream along the arms."""
    g = np.random.default_rng(78); out = []
    n = 2600; r = 43 + 160 * g.random(n) ** .75; a = g.uniform(0, 2 * math.pi, n)
    off = (a - arm_angle(R_HUB) + SECTOR / 2) % SECTOR - SECTOR / 2      # aisles are where |off| is small
    ok = (r > 108) | (np.abs(off) < SECTOR / 2 - .40) | (r < 48.5)
    out.append(np.stack([r * np.cos(a), r * np.sin(a), np.full(n, .3)], -1)[ok])
    for k in range(ARMS):
        for z, inset, m in ((.3, 12, 260), (6.1, 16, 110), (11.3, 16, 70)):
            r = g.uniform(R_HUB, R_TIP - 70, m); h = np.maximum(arm_half(r) - inset, 1)
            d = g.uniform(-1, 1, m) * h if z < 1 else g.choice([-1, 1], m) * np.maximum(h - g.uniform(0, 14, m), 1)
            out.append(np.c_[place(r, d, k), np.full(m, z)])
        r = g.uniform(R_HUB + 20, R_TIP - 40, 60); out.append(np.c_[place(r, -(arm_half(r) + g.uniform(-6, 6, 60)), k), np.full(60, .3)])
    a = g.uniform(0, 2 * math.pi, 170); r = g.uniform(27.4, 31.0, 170); out.append(np.stack([r * np.cos(a), r * np.sin(a), np.full(170, 16.15)], -1))
    a = g.uniform(0, 2 * math.pi, 260); r = g.choice([77.2, 103.2], 260) + g.normal(0, .8, 260); out.append(np.stack([r * np.cos(a), r * np.sin(a), np.full(260, 208.1)], -1))
    p = np.concatenate(out); return p, g.integers(0, 14, len(p)), g.uniform(.92, 1.07, len(p)), g.uniform(0, 2 * math.pi, len(p))


def walkways():
    """A glass-edged ring around the fall, reached by three bridges from the top terraces."""
    a = np.linspace(0, 2 * math.pi, 241); c = lambda r: np.stack([r * np.cos(a), r * np.sin(a)], -1)
    deck = [ribbon(c(27), c(31.4), 16.1, 15.3)]; rail = [c(27.1), c(31.3)]; lines = [(rail[0], np.full(241, 16.1)), (rail[1], np.full(241, 16.1))]
    a0 = arm_angle(R_HUB) + SECTOR / 2
    for k in (0, 2, 4):
        u = a0 + k * SECTOR; d, s = np.array([math.cos(u), math.sin(u)]), np.array([-math.sin(u), math.cos(u)])
        t = np.linspace(31, 101, 40)[:, None]; z = 16.1 - 2.2 * smooth(60, 101, t[:, 0])
        m = d * t + s * 7 * np.sin((t - 31) / 70 * math.pi); deck.append(ribbon(m - 1.7 * s, m + 1.7 * s, z, z - .7))
        lines += [(m - 1.6 * s, z), (m + 1.6 * s, z)]
    glass = []
    for p, z in lines:
        i = np.arange(len(p) - 1); n = len(p)
        glass.append((np.concatenate([np.c_[p, z], np.c_[p, z + 1.15]]), np.stack([i, i + 1, i + 1 + n, i + n], -1)))
    top = [tubes(np.c_[p[:-1], z[:-1] + 1.17], np.c_[p[1:], z[1:] + 1.17], .035, 6) for p, z in lines]
    h = a[:-1:10]; hang = tubes(np.stack([31.2 * np.cos(h), 31.2 * np.sin(h), 0 * h + 16], -1),
                                np.stack([40 * np.cos(h), 40 * np.sin(h), roof(40 * np.cos(h), 40 * np.sin(h))[0] - 1.5], -1), .05, 6)
    return merge(deck), merge(glass), merge(top + [hang])


def vines(count=130000):
    """Leaves trailing over the terrace walls and the walkway edge."""
    g = np.random.default_rng(90); a0 = arm_angle(R_HUB) + SECTOR / 2
    i, k = g.integers(0, 6, count), g.integers(0, ARMS, count)
    a = a0 + k * SECTOR + g.uniform(-1, 1, count) * (.36 - .022 * i)
    long = 2.6 * np.clip(fbm(a * 900 + 50 * i, i * 40. + k * 9, 7, 3, 91) * 1.9 - .45, .02, 1)
    drop = g.random(count) ** 1.4 * long
    r = 50 + 9.5 * i - .10 - .35 * g.random(count) * np.minimum(drop + .3, 1)
    p = np.stack([r * np.cos(a), r * np.sin(a), 1.3 + 2.5 * i + .12 - drop], -1)
    n = np.stack([-np.cos(a), -np.sin(a), 0 * a + .5], -1) + g.normal(0, .5, (count, 3)); n /= np.linalg.norm(n, axis=1, keepdims=True)
    u = np.cross(n, g.normal(size=(count, 3))); u /= np.linalg.norm(u, axis=1, keepdims=True); w = np.cross(n, u)
    m = count                                                   # and down the end walls, which are taller
    i, k, side = g.integers(0, 6, m), g.integers(0, ARMS, m), g.choice([-1, 1], m)
    r = 50 + 9.5 * i + g.uniform(0, 9.4, m); a = a0 + k * SECTOR + side * (.36 - .022 * i)
    long = (1.0 + 2.5 * i) * np.clip(fbm(r * 5 + 90 * i, k * 31. + side * 9, 6, 3, 92) * 2.0 - .42, .05, 1)
    drop = g.random(m) ** 1.25 * long; out = .05 + .4 * g.random(m)
    t = np.stack([-np.sin(a), np.cos(a), 0 * a], -1) * side[:, None]
    p = np.concatenate([p, np.stack([r * np.cos(a), r * np.sin(a), 1.3 + 2.5 * i + .1 - drop], -1) + t * out[:, None]])
    n2 = t + [0, 0, .5] + g.normal(0, .5, (m, 3)); n2 /= np.linalg.norm(n2, axis=1, keepdims=True)
    u2 = np.cross(n2, g.normal(size=(m, 3))); u2 /= np.linalg.norm(u2, axis=1, keepdims=True)
    u, w = np.concatenate([u, u2]), np.concatenate([w, np.cross(n2, u2)]); count += m
    s = g.uniform(.07, .16, (count, 1))
    return np.stack([p - u * s, p + w * s * .6, p + u * s, p - w * s * .6], 1).reshape(-1, 3), np.arange(4 * count).reshape(-1, 4)


def lanterns(count=760):
    """Paper lanterns drifting up around the fall in a spiral, and uplights at the foot of each column."""
    g = np.random.default_rng(97); t = g.random(count)
    a = g.integers(0, 3, count) * 2 * math.pi / 3 + 5.2 * t + g.normal(0, .28, count)
    r = 34 + 150 * (1 - t) ** 1.1 + g.normal(0, 6, count); r = np.maximum(r, 24)
    x, y = r * np.cos(a), r * np.sin(a)
    z = np.minimum(9 + 34 * t + g.normal(0, 3, count), roof(x, y)[0] - 5)
    body = loft([(0, 0, -.55, .02, .02), (0, 0, -.55, .26, .26), (0, 0, -.1, .40, .40), (0, 0, .35, .38, .38), (0, 0, .55, .20, .20), (0, 0, .56, .02, .02)], 10)
    v = (body[0][None] * g.uniform(.7, 1.25, (count, 1, 1)) + np.stack([x, y, z], -1)[:, None]).reshape(-1, 3)
    f = (body[1][None] + np.arange(count)[:, None, None] * len(body[0])).reshape(-1, 4)
    ring = np.linspace(0, 2 * math.pi, 33); up = []
    for k in range(12):
        b = k * math.pi / 6 + math.pi / 12; c = np.array([138 * math.cos(b), 138 * math.sin(b)])
        q = lambda e: c + e * np.stack([np.cos(ring), np.sin(ring)], -1)
        up.append(ribbon(q(2.6), q(3.5), .36))
    return (v, f), merge(up)


def arm_falls(nr=110, nt=40):
    """Rainwater leaving the roof on the lake side of each arm."""
    parts, uvs = [], []
    for k in range(ARMS):
        for r0, r1 in ((300, 338), (372, 440), (478, 520)):
            r, t = np.meshgrid(np.linspace(r0, r1, nr), np.linspace(0, 1, nt), indexing='ij')
            h = arm_half(r[:, 0]); fray = fbm(r * 6 + k * 200, t * 40 + 100, 8.0, 4, 95) - .5
            d = h[:, None] + .3 + 5.0 * t ** .55 + fray * 1.6 * t
            p = np.stack([place(r[:, c], d[:, c], k) for c in range(nt)], 1)
            e = place(r[:, 0], h - .4, k); top = roof(e[:, 0], e[:, 1])[0]
            z = top[:, None] + (LAKE_Z - top[:, None]) * t ** 1.5
            i = np.arange(r.size).reshape(r.shape)
            parts.append((np.concatenate([p, z[..., None]], -1).reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)))
            uvs.append(np.stack([r + 90 * k, top[:, None] - z], -1).reshape(-1, 2))
    return merge(parts), np.concatenate(uvs)


def markings():
    red, white, yellow, carts, cabs, dark = [], [], [], [], [], []
    g = np.random.default_rng(96)
    for kind, edge, spot, d, half in stands():
        s = np.array([-d[1], d[0]]); w = 32 if kind else 31
        at = lambda x, y: spot + d * x + s * y
        ring = [at(*q) for q in ((half + 5, -7), (half + 5, 7), (2, w), (-half - 4, w), (-half - 4, -w), (2, -w), (half + 5, -7))]
        for a, b in zip(ring[:-1], ring[1:]):
            n = b - a; n = np.array([-n[1], n[0]]) / np.linalg.norm(n) * .12
            red.append(ribbon(np.stack([a - n, b - n]), np.stack([a + n, b + n]), .05))
        yellow.append(ribbon(np.stack([at(-half - 26, -.12), at(half - 3, -.12)]), np.stack([at(-half - 26, .12), at(half - 3, .12)]), .055))
        for q in range(5):
            x, y, turn = g.uniform(-half, half), g.choice([-1, 1]) * g.uniform(9, 24), g.uniform(-.5, .5) + math.pi * g.integers(2)
            c, m = math.cos(turn), math.sin(turn); R = np.array([[c, -m], [m, c]]) @ np.array([[d[0], d[1]], [-d[1], d[0]]])
            long = g.choice([3.6, 6.5, 8.5]); hi = 1.5 if long < 4 else 2.7
            for lst, bx in ((carts, box((0, 0, .45 + hi / 2), (long, 2.2, hi))), (cabs, box((long / 2 + .7, 0, 1.25), (1.4, 2.0, 1.6)))):
                v, f = bx; v = v.copy(); v[:, :2] = v[:, :2] @ R + at(x, y); lst.append((v, f))
            for wx in (-long * .35, long * .35, long / 2 + .8):
                v, f = box((wx, 0, .36), (.72, 2.25, .72)); v = v.copy(); v[:, :2] = v[:, :2] @ R + at(x, y); dark.append((v, f))
    return merge(red), merge(yellow), merge(carts), merge(cabs), merge(dark)


def lamps():
    """Runway, taxiway and apron lights as small glowing domes."""
    o = np.array([(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0), (0, 0, 1.)]); f = np.array([(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)])
    dots = lambda p, s: ((p[:, None] + o * s).reshape(-1, 3), (np.arange(len(p))[:, None, None] * 5 + f).reshape(-1, 3))
    a = np.arange(480) / 480 * 2 * math.pi; ring = lambda r, z: np.stack([r * np.cos(a), r * np.sin(a), 0 * a + z], -1)
    white = np.concatenate([ring(R_RING - W_RING / 2 + 1, RING_Z + .1), ring(R_RING + W_RING / 2 - 1.5, RING_Z + float(ring_profile(1.)))])
    green = np.concatenate([np.c_[exit_curve(k)[0], exit_curve(k)[2] + .1][::3] for k in range(ARMS)] + [ring((R_TAXI0 + R_TAXI1) / 2, .6)[::2]])
    blue = np.concatenate([ring(R_TAXI0 + 1, .55), ring(R_TAXI1 - 1, .55)])
    return dots(white, .42), dots(green, .30), dots(blue, .30)


def build():
    people = crowd_models(); p, k, s, t = crowd_spots(); instance('Crowd', p, k, s, t, people)
    pale = principled('Walkway', (.72, .69, .62), .4)[0]; brass = principled('Brass', (.62, .42, .16), .25, Metallic=1.0)[0]
    d, g, r = walkways(); add_mesh('Walkways', *d, pale, False); add_mesh('Balustrades', *g, arch_glass('Balustrade', (.88, .95, .93)), False); add_mesh('Handrails', *r, brass)
    from nature import leaf_material
    add_mesh('Vines', *vines(), leaf_material('Vine', (.030, .075, .014), (.075, .13, .025)), False)
    l, up = lanterns()
    add_mesh('Lanterns', *l, principled('Lantern paper', (1, .75, .45), .8, Emission_Color=(1, .55, .20, 1), Emission_Strength=16.0)[0])
    add_mesh('Column uplights', *up, principled('Uplight', (1, .8, .6), .5, Emission_Color=(1, .74, .46, 1), Emission_Strength=38.0)[0], False)
    f, uv = arm_falls(); add_mesh('Arm falls', *f, falling_water('Arm water', .9, .09, .38), True, uv)
    red, yellow, carts, cabs, dark = markings()
    add_mesh('Safety lines', *red, principled('Red paint', (.55, .03, .02), .5)[0], False); add_mesh('Lead-in lines', *yellow, principled('Yellow paint', (.80, .52, .03), .5)[0], False)
    add_mesh('Service vehicles', *carts, principled('Vehicle body', (.74, .75, .74), .35, Coat_Weight=.6)[0], False)
    add_mesh('Vehicle cabs', *cabs, principled('Vehicle cab', (.015, .16, .14), .25, Coat_Weight=.8)[0], False); add_mesh('Vehicle wheels', *dark, principled('Rubber', (.012, .012, .012), .8)[0], False)
    a = arm_angle(np.linspace(60, R_HUB, 60)); rr = np.linspace(60, R_HUB, 60); inlay = []
    for k in range(ARMS):
        for off in (-.030, .030):
            q = lambda e: np.stack([rr * np.cos(a + k * SECTOR + (off * 60 + e) / rr), rr * np.sin(a + k * SECTOR + (off * 60 + e) / rr)], -1)
            inlay.append(ribbon(q(-.09), q(.09), .325))
    add_mesh('Brass inlay', *merge(inlay), brass, False)
    for (v, f), n, c in zip(lamps(), ('Runway lights', 'Centre lights', 'Edge lights'), ((1, .86, .62), (.10, 1, .35), (.08, .22, 1))):
        add_mesh(n, v, f, principled(n, c, .5, Emission_Color=(*c, 1), Emission_Strength=30.0)[0], False)
    return len(p)


if __name__ == '__main__':
    import bpy
    t = time.time()
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(sys.argv[1]))
    n = build()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(sys.argv[2]), compress=False)
    print(f'life: {n:,} people, {len(stands())} stands, {time.time() - t:.1f}s')
