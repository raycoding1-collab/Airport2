"""The Halo: a ring in the sky holding a hyperboloid veil of water over the terminal.

The veil works like a cooling tower with no walls. Water runs down straight, twisted cables,
air rises through it, and the funnel roof below carries the cooled water into the hall.
Usage: python halo.py IN.blend OUT.blend
"""
import os, sys, math, time
import numpy as np
from landform import add_mesh, principled, arch_glass
from terminal import ARMS, R_HUB, R_EYE, roof, arm_angle
from airside import merge, ribbon
from flow import falling_water

Z_TOP, R_TOP, R_BASE, TWIST = 204.0, 76.0, 60.0, math.radians(112)
Z_BASE = float(roof(np.array([R_BASE]), np.array([0.]))[0][0]) + 2.5


def line(a, t, twist):
    """Point at fraction t down the straight cable that starts at angle a. The family of lines is a hyperboloid."""
    p = np.stack(np.broadcast_arrays(R_TOP * np.cos(a), R_TOP * np.sin(a), Z_TOP), -1)
    q = np.stack(np.broadcast_arrays(R_BASE * np.cos(a + twist), R_BASE * np.sin(a + twist), Z_BASE), -1)
    return p + (q - p) * t[..., None]


def lathe(prof, n=360):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False); p = np.array(prof, float)
    v = np.stack(np.broadcast_arrays(p[:, None, 0] * np.cos(a), p[:, None, 0] * np.sin(a), p[:, None, 1]), -1).reshape(-1, 3)
    i = np.arange(len(p) * n).reshape(len(p), n); j = np.roll(i, -1, 1)
    return v, np.stack([i[:-1], i[1:], j[1:], j[:-1]], -1).reshape(-1, 4)


def veil(na=720, nt=130, sheets=2):
    parts, uvs = [], []
    for s in range(sheets):
        a, t = np.meshgrid(np.linspace(0, 2 * math.pi, na + 1), np.linspace(0, 1, nt), indexing='ij')
        v = line(a, t, TWIST); v[..., :2] *= (1 - .012 * s)
        i = np.arange(v.shape[0] * nt).reshape(-1, nt)
        parts.append((v.reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)))
        uvs.append(np.stack([a * 60 + 500 * s, t * (Z_TOP - Z_BASE)], -1).reshape(-1, 2))
    return merge(parts), np.concatenate(uvs)


def cables():
    from hall import tubes
    p, q, r = [], [], []
    for n, tw, rad in ((144, TWIST, .16), (72, -TWIST, .22)):   # water cables one way, bracing the other
        a = np.arange(n) / n * 2 * math.pi
        p.append(line(a, np.zeros(n), tw)); q.append(line(a, np.ones(n), tw)); r.append(np.full(n, rad))
    return tubes(np.concatenate(p), np.concatenate(q), np.concatenate(r), 5)


def masts():
    """Six leaning legs that rise between the arms, split in two and lift the ring like a crown."""
    from hall import tubes
    p, q, r = [], [], []
    t = np.linspace(.047, 1, 40)                                # from the quay deck up
    for k in range(ARMS):
        a0 = arm_angle(R_HUB) + (k + .5) * 2 * math.pi / ARMS
        for s in (-1, 1):
            for o in (-1, 0, 1):
                a = a0 + math.radians(24) * t ** 1.3 + s * math.radians(13.5) * t ** 1.8 + o * .008 * np.sin(math.pi * t)
                rr = 252 + (92 - 252) * t ** .80 + o * 1.6 * np.sin(math.pi * t)
                z = -8 + (Z_TOP + 1 + 8) * t ** 1.08
                c = np.stack([rr * np.cos(a), rr * np.sin(a), z], -1)
                p.append(c[:-1]); q.append(c[1:]); r.append((2.1 - 1.2 * t[:-1]) * (1 if o == 0 else .62))
    return tubes(np.concatenate(p), np.concatenate(q), np.concatenate(r), 12)


def plinths():
    """A turned stone foot under each mast."""
    parts, t = [], .047
    for k in range(ARMS):
        for s in (-1, 1):
            a = arm_angle(R_HUB) + (k + .5) * 2 * math.pi / ARMS + math.radians(24) * t ** 1.3 + s * math.radians(13.5) * t ** 1.8; rr = 252 - 160 * t ** .80
            v, f = lathe([(.01, 1.5), (3.1, 1.5), (3.4, 1.25), (4.3, .75), (4.6, .3)], 48); parts.append((v + [rr * math.cos(a), rr * math.sin(a), 0], f[:, ::-1]))
    return merge(parts)


def funnel_film(na=540, nr=60):
    """Water sheeting down the glass funnel from the veil to the oculus."""
    a, r = np.meshgrid(np.linspace(0, 2 * math.pi, na + 1), np.linspace(R_BASE + 2, R_EYE + .3, nr), indexing='ij')
    b = a + 1.1 * (1 - r / R_BASE)
    z = roof(r * np.cos(b), r * np.sin(b))[0] + .8
    i = np.arange(r.size).reshape(r.shape)
    f = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    return (np.stack([r * np.cos(b), r * np.sin(b), z], -1).reshape(-1, 3), f), np.stack([a * 34, R_BASE - r], -1).reshape(-1, 2)


def garden_spots(n=520):
    rng = np.random.default_rng(31); a, r = rng.uniform(0, 2 * math.pi, n), rng.uniform(80, 97, n)
    return np.stack([r * np.cos(a), r * np.sin(a), np.full(n, Z_TOP + 11.6)], -1)


def build():
    pearl = principled('Halo pearl', (.80, .79, .75), .25, Coat_Weight=.6)[0]
    steel = principled('Cable steel', (.70, .72, .74), .25, Metallic=.9)[0]
    warm = principled('Halo light', (1, .7, .4), .5, Emission_Color=(1, .62, .30, 1), Emission_Strength=42.0)[0]
    z = Z_TOP
    add_mesh('Halo hull', *lathe([(74.6, z + 4), (74.2, z + 1.4), (77, z - 1.6), (84, z - 3.4), (92, z - 2.6), (100, z + .6), (104.5, z + 3.4), (105.4, z + 4.4)]), pearl)
    add_mesh('Halo roof', *lathe([(105.4, z + 8.6), (105.2, z + 9.6), (102, z + 11.0), (98.6, z + 12.4), (98.2, z + 11.2)]), pearl)
    add_mesh('Halo garden', *lathe([(98.2, z + 11.2), (79, z + 11.2)]), principled('Halo moss', (.035, .070, .015), .95)[0], False)
    add_mesh('Halo rim', *lathe([(79, z + 11.2), (78.6, z + 12.4), (75.4, z + 12.0), (74.6, z + 9.0)]), pearl)
    add_mesh('Halo windows', *lathe([(105.4, z + 4.4), (105.9, z + 6.5), (105.4, z + 8.6)]), arch_glass('Halo glass', (.75, .88, .88)), False)
    add_mesh('Halo inner windows', *lathe([(74.6, z + 4), (74.6, z + 9)]), bpy_mat('Halo glass'), False)
    add_mesh('Halo floors', *merge([lathe([(76, z + 4.1), (104.6, z + 4.1)]), lathe([(76, z + 8.5), (104.6, z + 8.5)])]), pearl, False)
    add_mesh('Halo lights', *merge([lathe([(102.6, z + 8.4), (103.4, z + 8.4)]), lathe([(86, z - 3.42), (86.6, z - 3.40)]), lathe([(78, z + 8.4), (78.8, z + 8.4)])]), warm, False)
    f, uv = veil(); add_mesh('Water veil', *f, falling_water('Veil water', .85, .030, .30), True, uv)
    f, uv = funnel_film(); add_mesh('Funnel water', *f, falling_water('Funnel sheet', .8, .10, .10), True, uv)
    add_mesh('Veil cables', *cables(), steel)
    add_mesh('Halo masts', *masts(), pearl); add_mesh('Mast plinths', *plinths(), pearl)
    from hall import garden
    garden(garden_spots(), 'Halo trees', .22, .55)


def bpy_mat(name):
    import bpy
    return bpy.data.materials[name]


if __name__ == '__main__':
    import bpy
    t = time.time()
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(sys.argv[1]))
    build()
    waist = R_TOP * R_BASE * math.sin(TWIST) / math.sqrt(R_TOP ** 2 + R_BASE ** 2 - 2 * R_TOP * R_BASE * math.cos(TWIST))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(sys.argv[2]), compress=False)
    print(f'halo: veil falls {Z_TOP - Z_BASE:.0f} m, waist radius {waist:.0f} m, {time.time() - t:.1f}s')
