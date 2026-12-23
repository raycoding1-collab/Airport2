"""Aircraft: a hydrogen blended-wing jet and a slender-wing airliner, with gates and traffic.

Usage: python aircraft.py IN.blend OUT.blend
Models point along +X, wheels at z = 0. Traffic runs anticlockwise, the way the exits leave the ring.
"""
import os, sys, math, time
import numpy as np
from scipy.interpolate import PchipInterpolator as Pchip
from landform import add_mesh, principled, ring_profile, R_RING, W_RING, RING_Z, BANK_MAX, exit_curve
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


def assemble(name, white, dark, metal, accent, glass, length):
    """Join parts, turn the nose to +X, and keep the materials separate."""
    import bpy
    parts = [(p, i) for i, group in enumerate((white, dark, metal, accent, glass)) for p in group]
    v, f = merge([p for p, _ in parts]); v = v * [-1, -1, 1] + [length / 2, 0, 0]
    names = (('Hull white', (.86, .87, .88), .22, dict(Coat_Weight=1.0)), ('Tyre and duct', (.015, .015, .017), .6, {}),
             ('Bare metal', (.62, .63, .65), .25, dict(Metallic=1.0)), ('Livery jade', (.010, .20, .17), .22, dict(Coat_Weight=1.0)),
             ('Cabin glass', (.012, .018, .025), .05, {}))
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
    wing = lifting([(1.5, 20, 9.6, .13, z0 - 1.5), (8, 24.4, 6.4, .115, z0 - 1.0), (18, 30.6, 3.9, .10, z0 - .1), (27, 36.4, 2.0, .09, z0 + 1.1), (28.4, 38.0, 1.1, .08, z0 + 2.6)], 70, 48)
    stab = lifting([(.4, 50, 5.2, .10, z0 + 1.6), (9.5, 55.6, 2.2, .09, z0 + 2.2)], 24, 40)
    fin = lifting([(0, 45, 9, .10, 0), (9.6, 53.6, 3.4, .09, 0)], 24, 40)[0]
    fin = (fin[0][:, [0, 2, 1]] + [0, 0, z0 + 2.2], fin[1])
    pods = [engine((21.4, s * 9.2, z0 - 2.0), 5.0, 1.5) for s in (-1, 1)]
    gear = wheels([(5.5, 0, z0 - 1.6), (28, -3.6, z0 - 1.2), (28, 3.6, z0 - 1.2), (29.6, -3.6, z0 - 1.2), (29.6, 3.6, z0 - 1.2)])
    return assemble('Airliner', [(v, f[k == 0]), wing[0], wing[1], stab[0], stab[1]], [gear] + [p[1] for p in pods],
                    [p[0] for p in pods], [(v, f[k == 3]), fin], [(v, f[k == 4])] + pane, 58)


def put(mesh, xyz, heading, roll=0.0, pitch=0.0):
    import bpy
    from mathutils import Matrix
    ob = bpy.data.objects.new(mesh.name, mesh); bpy.context.scene.collection.objects.link(ob)
    ob.matrix_world = Matrix.Translation(xyz) @ Matrix.Rotation(heading, 4, 'Z') @ Matrix.Rotation(-pitch, 4, 'Y') @ Matrix.Rotation(roll, 4, 'X')
    return ob


def stands():
    """Every occupied stand: aircraft type, building edge, position, heading and half length."""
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
            kind = bool((i + k) % 3)
            out.append((kind, edge, spot, d, 18.5 if kind else 29.0))
    return out


def build():
    import bpy
    (bwb, o1), (jet, o2) = blended_wing(), airliner()
    for o in (o1, o2):
        bpy.data.objects.remove(o)
    bridges, count = [], 0
    for kind, edge, spot, d, half in stands():
            put(bwb if kind else jet, (*spot, .02), math.atan2(d[1], d[0])); count += 1
            nose = spot + d / np.linalg.norm(d) * (half - 9) + np.array([-d[1], d[0]]) * 3.0
            a, b = np.r_[edge, 6.6], np.r_[nose, 5.2]
            bridges.append((a, b, 1.7)); bridges.append((a * .35 + b * .65 - [0, 0, 1], (a * .35 + b * .65) * [1, 1, 0], .5))
    add_mesh('Jet bridges', *merge([tubes(np.array([a]), np.array([b]), w, 12) for a, b, w in bridges]), principled('Bridge', (.70, .70, .68), .35, Metallic=.3)[0])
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
