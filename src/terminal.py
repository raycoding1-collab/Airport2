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
    ridge = 50 - 21 * smooth(0, .85, t)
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
    used, inv = np.unique(q, return_inverse=True)
    return np.stack([x, y, z - .9], -1).reshape(-1, 3)[used], inv.reshape(-1, 4)


def seeds(spacing=4.5):
    """Golden-angle points on the roof. Index gaps that are Fibonacci numbers link neighbours."""
    k = np.arange(int((R_TIP / spacing) ** 2 * 3.7)) + .5
    r, a = spacing * .535 * np.sqrt(k), k * GOLDEN
    x, y = r * np.cos(a), r * np.sin(a)
    z, f, q = roof(x, y)
    return x, y, z, r, f, q


def is_glass(q, r):
    return (q < .13) | (r < 62)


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
    kind[is_glass(q, r)] = 2                              # skylight spines, glass funnel
    return v, kind


def build():
    add_mesh('Roof shell', *shell(), principled('Shell', (.62, .60, .55), .5)[0])
    v, kind = scales()
    mats = (principled('Scale pearl', (.80, .79, .75), .28, Coat_Weight=.5)[0],
            principled('Scale solar', (.012, .030, .075), .12, Metallic=.35, Coat_Weight=1.0)[0],
            arch_glass('Scale glass', (.84, .93, .92), 1.3),
            principled('Scale planted', (.045, .095, .020), .95)[0])
    for k, name in enumerate(('pearl', 'solar', 'glass', 'planted')):
        p = v[kind == k].reshape(-1, 3)
        add_mesh('Scales ' + name, p, np.arange(len(p)).reshape(-1, 6), mats[k], False)
    area = (roof(*np.meshgrid(np.arange(-660, 660, 4.), np.arange(-660, 660, 4.)))[1] > 0).sum() * 16
    return area, np.bincount(kind)


if __name__ == '__main__':
    import bpy
    t = time.time()
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(sys.argv[1]))
    area, n = build()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(sys.argv[2]), compress=False)
    print(f'roof plan area {area:,} m2, scales pearl/solar/glass/planted {n.tolist()}, {time.time() - t:.1f}s')
