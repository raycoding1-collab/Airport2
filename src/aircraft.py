"""Aircraft: a hydrogen blended-wing jet and a slender-wing airliner, with gates and traffic.

Usage: python aircraft.py IN.blend OUT.blend
Models point along +X, wheels at z = 0. Traffic runs anticlockwise, the way the exits leave the ring.
"""
import os, sys, math, time
import numpy as np
from scipy.interpolate import PchipInterpolator as Pchip
from landform import add_mesh, arch_glass, principled, ring_profile, R_RING, W_RING, RING_Z, BANK_MAX, exit_curve
from airside import merge, place, arm_half, R_TAXI0, R_TAXI1
from terminal import ARMS, R_HUB
from hall import tubes


def quads(n, m, wrap=False):
    i = np.arange(n * m).reshape(n, m); j = np.roll(i, -1, 1) if wrap else None
    a, b = (i, j) if wrap else (i[:, :-1], i[:, 1:])
    return np.stack([a[:-1], a[1:], b[1:], b[:-1]], -1).reshape(-1, 4)


def lifting(sec, ny=120, nc=64):
    """Loft an aerofoil through (span, leading edge, chord, thickness, height) stations, both sides."""
    s = np.array(sec, float); t = np.linspace(0, 1, len(s)); u = np.linspace(0, 1, ny)
    y, le, c, th, z = (Pchip(t, s[:, k])(u)[:, None] for k in range(5))
    b = np.linspace(0, 2 * math.pi, nc, endpoint=False)[None]
    xc = .5 * (1 + np.cos(b))
    prof = 5 * th * (.2969 * np.sqrt(xc) - .126 * xc - .3516 * xc ** 2 + .2843 * xc ** 3 - .1036 * xc ** 4)
    camber = .018 * np.sin(math.pi * xc)
    v = np.stack(np.broadcast_arrays(le + c * xc, y, z + c * (camber + np.where(b < math.pi, prof, -prof))), -1)
    f = quads(ny, nc, True); m = v * [1, -1, 1]
    tag = np.stack(np.broadcast_arrays(xc, np.broadcast_to(u[:, None], (ny, nc)), np.where(b < math.pi, 1., -1.)), -1)
    return (v.reshape(-1, 3), f), (m.reshape(-1, 3), f[:, ::-1]), tag.reshape(-1, 3)


def revolve(xs, rs, at=(0, 0, 0), n=40, sy=1.0, zs=None):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    xs, rs = np.asarray(xs, float), np.asarray(rs, float); zs = 0 * xs if zs is None else np.asarray(zs)
    v = np.stack(np.broadcast_arrays(xs[:, None], sy * rs[:, None] * np.cos(a), rs[:, None] * np.sin(a) + zs[:, None]), -1)
    return v.reshape(-1, 3) + np.array(at), quads(len(xs), n, True)


def engine(at, length=5.6, rad=1.55):
    x = np.linspace(0, 1, 26)
    skin = rad * (.86 + .20 * np.sin(math.pi * x ** .7) - .30 * x ** 3)
    shell = revolve(length * x, skin, at)
    duct = revolve(length * np.array([0, .04, .16, .17]), rad * np.array([.86, .80, .78, .05]), at)
    cone = revolve(length * np.linspace(.80, 1.18, 8), rad * np.linspace(.50, .04, 8), at)
    return shell, merge([duct, cone])


def wheels(spots, rad=.62, wide=.42):
    out = []
    for x, y, top in spots:
        for o in (-.55, .55):
            w = revolve([-wide / 2, -wide / 2, wide / 2, wide / 2], [.02, rad, rad, .02], n=18)
            v = w[0][:, [1, 0, 2]] + [x, y + o, rad]
            out.append((v, w[1]))
        out.append(tubes(np.array([[x, y, rad]]), np.array([[x, y, top]]), .13, 8))
    return merge(out)


def assemble(name, white, dark, metal, accent, glass, length, grey=()):
    """Join parts, turn the nose to +X, and keep the materials separate."""
    import bpy
    parts = [(p, i) for i, group in enumerate((white, dark, metal, accent, glass, grey)) for p in group]
    v, f = merge([p for p, _ in parts]); v = v * [-1, -1, 1] + [length / 2, 0, 0]
    names = (('Hull white', (.86, .87, .88), .22, dict(Coat_Weight=1.0)), ('Tyre and duct', (.015, .015, .017), .6, {}),
             ('Bare metal', (.62, .63, .65), .25, dict(Metallic=1.0)), ('Livery jade', (.010, .20, .17), .22, dict(Coat_Weight=1.0)),
             ('Cabin glass', (.012, .018, .025), .05, {}), ('Wing grey', (.33, .35, .38), .35, dict(Coat_Weight=.5)))
    mats = [bpy.data.materials.get(n) or principled(n, c, r, **k)[0] for n, c, r, k in names]
    ob = add_mesh(name, v, f, mats[0])
    for m in mats[1:]:
        ob.data.materials.append(m)
    ob.data.polygons.foreach_set('material_index', np.concatenate([np.full(len(p[1]), i, np.int32) for p, i in parts]))
    ob.data.update()
    return ob.data, ob


def blended_wing():
    lift = 5.0
    left, right, tag = lifting([(0, 0, 37, .150, lift), (3, 1.0, 35.2, .150, lift), (6.2, 5.2, 28.5, .142, lift), (9.4, 11.2, 19.5, .125, lift + .1),
                                (13, 16.2, 12.2, .112, lift + .3), (19, 20.8, 7.6, .10, lift + .7), (27, 26.4, 4.4, .09, lift + 1.5),
                                (28.6, 28.0, 3.0, .085, lift + 3.4), (29.3, 30.4, 1.5, .08, lift + 6.4)], 150, 96)
    v, f = left
    c, u, up = tag[f].mean(1).T; y = np.abs(v[f][:, :, 1].mean(1))
    cock = (up > 0) & (y < 2.5) & (c > .035) & (c < .075)
    cabin = (up > 0) & (y > 3.0) & (y < 9.6) & (c > .030) & (c < .046) & (np.floor(y / .28) % 2 == 0)
    tip = v[f][:, :, 2].mean(1) > lift + 2.6
    trail = (c > .955) & (y > 7)
    k = np.where(cock | cabin, 4, np.where(tip, 3, np.where(trail, 2, 0)))
    pick = lambda j: [(left[0], left[1][k == j]), (right[0], right[1][k == j])]
    pods = [engine((27.5, s * 4.3, lift + 4.0)) for s in (-1, 1)]
    pylons = [(np.array([(x, s * 4.3 + o, z) for z in (lift + .6, lift + 2.9) for x, o in ((28.4, -.3), (32.2, -.3), (32.2, .3), (28.4, .3))]),
               np.array([(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])) for s in (-1, 1)]
    gear = wheels([(6.5, 0, lift - 1.4), (22, -5.2, lift - .9), (22, 5.2, lift - .9), (24, -5.2, lift - .9), (24, 5.2, lift - .9)])
    return assemble('Blended wing', pick(0) + pylons + [p[0] for p in pods], [gear] + [p[1] for p in pods], pick(2), pick(3), pick(4), 37)


def airliner():
    z0, R, n = 4.6, 2.75, 140
    x = np.linspace(0, 1, n) ** 1.0 * 58
    nose = np.sqrt(np.clip(1 - np.clip(1 - x / 7.5, 0, 1) ** 2.1, 0, 1)); tail = 1 - np.clip((x - 38) / 20, 0, 1) ** 1.7 * .93
    r = R * nose * tail
    zc = z0 - .55 * np.clip(1 - x / 7.5, 0, 1) ** 2 + 1.75 * np.clip((x - 38) / 20, 0, 1) ** 1.6
    v, f = revolve(x, r, n=72, zs=zc)
    q = v[f].mean(1); a = np.degrees(np.arctan2(q[:, 2] - np.interp(q[:, 0], x, zc), np.abs(q[:, 1])))
    k = np.zeros(len(f), int)
    k[(q[:, 0] > 2.0) & (q[:, 0] < 3.9) & (a > 18) & (a < 52)] = 4
    k[q[:, 0] > 47] = 3
    pane = []                                                   # cabin windows as small insets
    for wx in np.arange(7.5, 45, 1.06):
        for s in (-1, 1):
            rr = float(np.interp(wx, x, r)) + .012; zz = float(np.interp(wx, x, zc)); b = np.radians([7, 13.5])
            pane.append((np.array([(wx + o, s * rr * math.cos(t), zz + rr * math.sin(t)) for o, t in ((-.17, b[0]), (.17, b[0]), (.17, b[1]), (-.17, b[1]))]), np.array([(0, 1, 2, 3)])))
    for dx, wide in ((6.6, .92), (43.2, .80)):                  # front and rear doors, drawn as fine outlines
        rr, zz = float(np.interp(dx, x, r)) + .012, float(np.interp(dx, x, zc)); a0, a1, w = -.32, .46, .035
        for s in (-1, 1):
            for o0, o1, b0, b1 in ((-wide / 2, wide / 2, a0, a0 + .016), (-wide / 2, wide / 2, a1 - .016, a1), (-wide / 2, -wide / 2 + w, a0, a1), (wide / 2 - w, wide / 2, a0, a1)):
                b = np.linspace(b0, b1, 8); m = len(b); q = np.arange(m - 1)
                pane.append((np.array([(dx + o, s * rr * math.cos(t), zz + rr * math.sin(t)) for o in (o0, o1) for t in b]), np.stack([q, q + 1, q + 1 + m, q + m], -1)))
    wing = lifting([(1.5, 20, 9.6, .13, z0 - 1.5), (8, 24.4, 6.4, .115, z0 - 1.0), (18, 30.6, 3.9, .10, z0 - .1), (27, 36.4, 2.0, .09, z0 + 1.1), (28.4, 38.0, 1.1, .08, z0 + 2.6)], 70, 48)
    stab = lifting([(.4, 50, 5.2, .10, z0 + 1.6), (9.5, 55.6, 2.2, .09, z0 + 2.2)], 24, 40)
    fin = lifting([(0, 45, 9, .10, 0), (9.6, 53.6, 3.4, .09, 0)], 24, 40)[0]
    fin = (fin[0][:, [0, 2, 1]] + [0, 0, z0 + 2.2], fin[1])
    pods = [engine((21.4, s * 9.2, z0 - 2.0), 5.0, 1.5) for s in (-1, 1)]
    gear = wheels([(5.5, 0, z0 - 1.6), (28, -3.6, z0 - 1.2), (28, 3.6, z0 - 1.2), (29.6, -3.6, z0 - 1.2), (29.6, 3.6, z0 - 1.2)])
    return assemble('Airliner', [(v, f[k == 0])], [gear] + [p[1] for p in pods],
                    [p[0] for p in pods], [(v, f[k == 3]), fin], [(v, f[k == 4])] + pane, 58, [wing[0], wing[1], stab[0], stab[1]])


def put(mesh, xyz, heading, roll=0.0, pitch=0.0):
    import bpy
    from mathutils import Matrix
    ob = bpy.data.objects.new(mesh.name, mesh); bpy.context.scene.collection.objects.link(ob)
    ob.matrix_world = Matrix.Translation(xyz) @ Matrix.Rotation(heading, 4, 'Z') @ Matrix.Rotation(-pitch, 4, 'Y') @ Matrix.Rotation(roll, 4, 'X')
    return ob


def stands():
    """Every occupied stand: aircraft type, arm, radius, position and heading."""
    rng = np.random.default_rng(4); out = []
    for k in range(ARMS):
        for i, r in enumerate(np.arange(372, 640, 66.)):
            if rng.random() < .10:
                continue
            h = float(arm_half(np.array([r]))[0])
            edge, spot, on = (place(np.array([float(q)]), np.array([-(h + e)]), k)[0] for q, e in ((r, -7), (r, 50), (r + 1, 50)))
            face = edge - spot; ahead = on - spot
            face, ahead = face / np.linalg.norm(face), ahead / np.linalg.norm(ahead)
            d = face * .87 + ahead * .50; d /= np.linalg.norm(d)  # nosed in at an angle, so it can roll out forwards
            kind = bool((i + k) % 3) or (k, i) == (4, 2)            # from the gates camera an airliner here would hide its wing edge-on
            out.append((kind, k, r, spot, d))
    return out


DOORS = {True: ((14.9, 4.8), (.61, .79), 3.95), False: ((22.4, 2.72), (0., 1.), 3.75)}   # left front door: place, way out, floor height


def docking(kind, k, r, spot, d):
    """Where a bridge starts at the glass and where its cab stands, on the aircraft's left side."""
    side = np.array([-d[1], d[0]]); (x, y), (nx, ny), floor = DOORS[kind]
    door, out = spot + x * d + y * side, nx * d + ny * side; cab = door + out * 2.6
    q = np.linspace(max(r - 40, R_HUB), r + 40, 161); h = arm_half(q); root = place(q, -(h - 9) - 3.4, k)
    gap = cab - root; far = np.linalg.norm(gap, axis=1); turn = -(gap @ out) / far        # 1 when the tunnel meets the cab square on
    j = int(np.argmin(far + 26 * (1 - turn))); wall = place(q[j:j + 1], -(h[j:j + 1] - 9) + .1, k)[0]
    return wall, root[j], cab, door, out, floor


def boarding_bridge(wall, root, cab, door, out, floor, gate=6.1):
    """A round tower at the building, two glazed tunnels that slide into each other, and a cab with a soft collar."""
    white, glass, dark = [], [], []

    def slab(p, q, half, z0, z1, to, shift=0.0):                 # box along p-q, heights measured from a sloping floor
        g = (q - p)[:2] / np.linalg.norm((q - p)[:2]); m = np.array([-g[1], g[0]])
        v = np.array([(*(e[:2] + m * (shift + s * half)), e[2] + z) for e in (p, q) for s, z in ((-1, z0), (1, z0), (1, z1), (-1, z1))])
        to.append((v, np.array([(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)])))

    def room(p, q, half, high, pitch=2.2):                       # floor, roof, glass sides and slim posts
        slab(p, q, half, -.35, 0, white); slab(p, q, half + .12, high, high + .28, white)
        n = max(1, round(np.linalg.norm(q - p) / pitch))
        for s in (-1, 1):
            slab(p, q, .02, .75, high, glass, s * (half - .06)); slab(p, q, .05, 0, .75, white, s * (half - .06))
            for i in range(n + 1):
                a = p + (q - p) * i / n; b = a + (q - p) / np.linalg.norm(q - p) * .09; slab(a, b, .06, .7, high, white, s * (half - .05))

    a, b = np.r_[root, gate], np.r_[cab, floor + .05]; L = np.linalg.norm(b - a); u = (b - a) / L
    room(a + u * 2.0, a + u * L * .58, 1.75, 2.95); room(a + u * L * .50, b - u * 1.5, 1.45, 2.55)
    for z0, z1, r0, to in ((0, gate - .4, .85, white), (gate - .4, gate + .7, 2.7, white), (gate + .7, gate + 2.9, 2.6, glass), (gate + 2.9, gate + 3.35, 2.85, white)):
        v, f = revolve([z0, z0, z1, z1], [.01, r0, r0, .01], n=36); to.append((v[:, [1, 2, 0]] + [*root, 0], f))
    for i in range(12):
        t = i / 12 * 2 * math.pi; p = root + 2.62 * np.array([math.cos(t), math.sin(t)]); white.append(tubes(np.array([[*p, gate + .6]]), np.array([[*p, gate + 3]]), .07, 6))
    room(np.r_[wall, gate], np.r_[root + (wall - root) / np.linalg.norm(wall - root) * 2.2, gate], 1.75, 2.95)
    o = np.r_[out, 0]; room(b - o * 1.6, b + o * 1.7, 1.75, 2.75, 1.6)
    slab(np.r_[door - out * .55, b[2]], np.r_[door + out * 1.05, b[2]], 1.35, -.1, 2.55, dark)      # the collar that closes onto the hull
    c = a + u * L * .80; m = np.array([-u[1], u[0]]) / np.linalg.norm(u[:2])                          # driven wheels carry the outer end
    for s in (-1, 1):
        p = c[:2] + m * s * 2.3; white.append(tubes(np.array([[*p, .7]]), np.array([[*p, c[2] + .2]]), .20, 10))
        for w in (-.38, .38):
            v, f = revolve([-.17, -.17, .17, .17], [.02, .6, .6, .02], n=20); g = u[:2] / np.linalg.norm(u[:2])
            dark.append((np.c_[(c[:2] + m * (s * 2.3 + w))[None] + v[:, :1] * m + v[:, 1:2] * g, v[:, 2] + .6], f))
    slab(np.r_[c[:2] - u[:2] * .2, c[2]], np.r_[c[:2] + u[:2] * .2, c[2]], 2.5, -.75, -.4, white)
    return white, glass, dark


def add_bridges():
    parts = ([], [], [])
    for kind, k, r, spot, d in stands():
        for to, new in zip(parts, boarding_bridge(*docking(kind, k, r, spot, d))): to.extend(new)
    add_mesh('Jet bridges', *merge(parts[0]), principled('Bridge', (.72, .72, .70), .4)[0], False)
    add_mesh('Bridge glass', *merge(parts[1]), arch_glass('Bridge glazing', (.80, .90, .88)), False)
    add_mesh('Bridge collars', *merge(parts[2]), principled('Collar', (.03, .03, .032), .8)[0], False)


def build():
    import bpy
    (bwb, o1), (jet, o2) = blended_wing(), airliner()
    for o in (o1, o2):
        bpy.data.objects.remove(o)
    count = 0
    for kind, _, _, spot, d in stands():
        put(bwb if kind else jet, (*spot, .02), math.atan2(d[1], d[0])); count += 1
    add_bridges()
    for deg, kind in ((20, bwb), (96, jet), (171, bwb), (262, bwb)):    # taxi ring
        a = math.radians(deg); rt = (R_TAXI0 + R_TAXI1) / 2
        put(kind, (rt * math.cos(a), rt * math.sin(a), .55), a + math.pi / 2); count += 1
    for j, s in ((3, 40), (5, 55)):                             # leaving the runway
        c, _, zc = exit_curve(j); g = c[s + 1] - c[s]
        put(bwb, (*c[s], zc[s] + .07), math.atan2(g[1], g[0])); count += 1
    for deg, s, up, pitch in ((236, .50, 0, 0), (118, .62, 0, 2), (205, .55, 26, 5), (292, .7, 75, 9)):   # on and over the ring
        a, rr = math.radians(deg), R_RING - W_RING / 2 + s * W_RING
        put(bwb, (rr * math.cos(a), rr * math.sin(a), RING_Z + float(ring_profile(s)) + .1 + up), a + math.pi / 2,
            -math.atan(math.tan(BANK_MAX) * s) , math.radians(pitch)); count += 1
    return count


if __name__ == '__main__':
    import bpy
    t = time.time()
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(sys.argv[1]))
    n = build()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(sys.argv[2]), compress=False)
    print(f'{n} aircraft placed, {time.time() - t:.1f}s')
