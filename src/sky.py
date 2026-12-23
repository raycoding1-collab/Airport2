"""Procedural HDR sky: scattering atmosphere plus ray-marched volumetric clouds.

Usage: python sky.py OUT_BASENAME WIDTH [SUN_ELEV_DEG] [SUN_AZIM_DEG] [COVERAGE] [SEED]
Writes OUT.exr (linear, equirectangular, Blender orientation) and OUT_preview.png.
The sun disc is left out: a Blender sun lamp supplies it, at the same angles.
"""
import sys, math, time
import numpy as np
from numba import njit, prange

RG, RT = 6360e3, 6420e3                      # planet and atmosphere radius, m
BR = np.array([5.80e-6, 13.56e-6, 33.1e-6])  # Rayleigh scattering at sea level
BO = np.array([0.65e-6, 1.88e-6, 0.085e-6])  # ozone absorption
BM = 6.0e-6                                  # Mie: a humid basin
HR, HM = 8000.0, 1200.0
SUN = np.array([20.0, 20.0, 20.0])
C0, C1 = 1500.0, 3600.0                      # cloud layer base and top, m


@njit(cache=True)
def depth(r, mu, n):
    """Optical depths (Rayleigh, Mie, ozone) from radius r to space."""
    s = -r * mu + math.sqrt(max(r * r * (mu * mu - 1) + RT * RT, 0.0))
    a = b = o = 0.0
    dt = s / n
    for i in range(n):
        t = (i + .5) * dt
        h = max(math.sqrt(r * r + t * t + 2 * r * mu * t) - RG, 0.0)
        a += math.exp(-h / HR) * dt
        b += math.exp(-h / HM) * dt
        o += max(0.0, 1 - abs(h - 25e3) / 15e3) * dt
    return a, b, o


@njit(parallel=True, cache=True)
def atmosphere(w, h, sun):
    out = np.zeros((h, w, 3))
    for j in prange(h):
        el = (j + .5) / h * math.pi / 2
        for i in range(w):
            ph = (0.5 - (i + .5) / w) * 2 * math.pi
            d = (math.cos(el) * math.cos(ph), math.cos(el) * math.sin(ph), math.sin(el))
            nu = d[0] * sun[0] + d[1] * sun[1] + d[2] * sun[2]
            pr = 3 / (16 * math.pi) * (1 + nu * nu)
            g = .78
            pm = 3 / (8 * math.pi) * (1 - g * g) * (1 + nu * nu) / ((2 + g * g) * (1 + g * g - 2 * g * nu) ** 1.5)
            r0 = RG + 100.0
            s = -r0 * d[2] + math.sqrt(r0 * r0 * (d[2] ** 2 - 1) + RT * RT)
            a = b = o = 0.0
            n = 40
            for k in range(n):
                t0, t1 = s * (k / n) ** 2, s * ((k + 1) / n) ** 2
                t, dt = .5 * (t0 + t1), t1 - t0
                x, y, z = d[0] * t, d[1] * t, r0 + d[2] * t
                r = math.sqrt(x * x + y * y + z * z)
                hh = max(r - RG, 0.0)
                er, em = math.exp(-hh / HR) * dt, math.exp(-hh / HM) * dt
                a += er; b += em; o += max(0.0, 1 - abs(hh - 25e3) / 15e3) * dt
                mu = (x * sun[0] + y * sun[1] + z * sun[2]) / r
                if mu < -math.sqrt(max(1 - (RG / r) ** 2, 0.0)):
                    la = lb = lo = 1e9
                else:
                    la, lb, lo = depth(r, mu, 10)
                for c in range(3):
                    tv = math.exp(-(BR[c] * a + 1.1 * BM * b + BO[c] * o))
                    ts = math.exp(-(BR[c] * la + 1.1 * BM * lb + BO[c] * lo))
                    ms = .055 * math.exp(-.25 * (BR[c] * min(la, 1e6) + BM * min(lb, 1e5)))  # multiple-scattering fill
                    out[j, i, c] += SUN[c] * tv * (ts * (BR[c] * er * pr + BM * em * pm) + ms * (BR[c] * er + BM * em))
    return out


@njit(parallel=True, cache=True)
def _worley(n, pts):
    cells = pts.shape[0]
    out = np.zeros((n, n, n), np.float32)
    for x in prange(n):
        for y in range(n):
            for z in range(n):
                p = (x / n * cells, y / n * cells, z / n * cells)
                ix, iy, iz = int(p[0]), int(p[1]), int(p[2])
                m = 9.0
                for dx in range(-1, 2):
                    for dy in range(-1, 2):
                        for dz in range(-1, 2):
                            q = pts[(ix + dx) % cells, (iy + dy) % cells, (iz + dz) % cells]
                            e = (ix + dx + q[0] - p[0]) ** 2 + (iy + dy + q[1] - p[1]) ** 2 + (iz + dz + q[2] - p[2]) ** 2
                            m = min(m, e)
                out[x, y, z] = 1 - min(math.sqrt(m), 1.0)
    return out


def worley(n, cells, seed):
    # Points are drawn outside the compiled loop: random draws inside it change with the threads.
    return _worley(n, np.random.default_rng(seed).random((cells,) * 3 + (3,)))


def value_noise(n, cells, seed):
    """Tileable smooth noise by cubic upsampling of a periodic random grid."""
    from scipy.ndimage import zoom
    g = np.random.default_rng(seed).random((cells,) * 3).astype(np.float32)
    k = n // cells
    v = zoom(np.pad(g, 3, mode='wrap'), k, order=3, mode='grid-wrap', grid_mode=True)
    return v[3 * k:3 * k + n, 3 * k:3 * k + n, 3 * k:3 * k + n]


def noises(seed=0):
    n = 96
    per = sum(value_noise(n, c, 1000 * seed + 10 + c) * a for c, a in ((4, .5), (8, .28), (16, .15), (32, .07)))
    per = (per - per.min()) / (per.max() - per.min())
    wor = .6 * worley(n, 4, 1 + 1000 * seed) + .28 * worley(n, 8, 2 + 1000 * seed) + .12 * worley(n, 16, 3)
    base = np.clip(.45 * per + .75 * wor - .12, 0, 1).astype(np.float32)
    det = (.6 * worley(n, 6, 4) + .3 * worley(n, 12, 5) + .1 * worley(n, 24, 6)).astype(np.float32)
    return base, det


@njit(cache=True)
def tri(v, x, y, z):
    n = v.shape[0]
    x = (x % 1.0) * n; y = (y % 1.0) * n; z = (z % 1.0) * n
    i, j, k = int(x), int(y), int(z)
    fx, fy, fz = x - i, y - j, z - k
    i %= n; j %= n; k %= n
    a, b, c = (i + 1) % n, (j + 1) % n, (k + 1) % n
    return (((v[i, j, k] * (1 - fz) + v[i, j, c] * fz) * (1 - fy) + (v[i, b, k] * (1 - fz) + v[i, b, c] * fz) * fy) * (1 - fx)
            + ((v[a, j, k] * (1 - fz) + v[a, j, c] * fz) * (1 - fy) + (v[a, b, k] * (1 - fz) + v[a, b, c] * fz) * fy) * fx)


@njit(cache=True)
def density(x, y, h, base, det, cov, fine):
    t = (h - C0) / (C1 - C0)
    if t <= 0 or t >= 1:
        return 0.0
    big = tri(base, x / 46000 + .13, y / 46000 + .37, .21)          # weather: groups and gaps
    top = .30 + .70 * big
    shape = min(t / .07, 1.0) * max(0.0, 1 - (t / top) ** 2.2)       # flat base, rounded crown
    d = tri(base, x / 9500, y / 9500, h / 9500) * (.55 + .9 * big)
    d = d * shape - (1 - cov)
    if d <= 0:
        return 0.0
    if fine:
        d -= .20 * (1 - tri(det, x / 1900, y / 1900, h / 1900)) * (1 - .5 * min(d * 4, 1.0))
    return max(d, 0.0) * 0.11


@njit(cache=True)
def hg(c, g):
    return (1 - g * g) / (4 * math.pi * (1 + g * g - 2 * g * c) ** 1.5)


@njit(parallel=True, cache=True)
def clouds(w, h, sun, suncol, amb, base, det, cov, steps):
    out = np.zeros((h, w, 4), np.float32)
    for j in prange(h):
        el = (j + .5) / h * math.pi / 2
        for i in range(w):
            out[j, i, 3] = 1
            if el < .012:
                continue
            ph = (0.5 - (i + .5) / w) * 2 * math.pi
            dx, dy, dz = math.cos(el) * math.cos(ph), math.cos(el) * math.sin(ph), math.sin(el)
            b = RG * dz
            t0 = -b + math.sqrt(b * b + 2 * RG * C0 + C0 * C0)
            t1 = -b + math.sqrt(b * b + 2 * RG * C1 + C1 * C1)
            t1 = min(t1, t0 + 26000.0)
            nu = dx * sun[0] + dy * sun[1] + dz * sun[2]
            dt = (t1 - t0) / steps
            u = 52.9829189 * ((.06711056 * i + .00583715 * j) % 1.0)
            t = t0 + dt * (u % 1.0)
            T = 1.0; L0 = L1 = L2 = 0.0; tw = 0.0; ww = 0.0
            for k in range(steps):
                x, y = dx * t, dy * t
                z = dz * t + (x * x + y * y) / (2 * RG)
                d = density(x, y, z, base, det, cov, True)
                if d > 0:
                    od = 0.0; ls = 70.0; q = 0.0
                    for m in range(6):
                        q += ls
                        od += density(x + sun[0] * q, y + sun[1] * q, z + sun[2] * q, base, det, cov, m < 2) * ls
                        ls *= 1.8
                    s = 0.0; aa = bb = cc = 1.0
                    for m in range(4):                                # scattering octaves
                        s += aa * math.exp(-od * bb) * (.75 * hg(nu, .82 * cc) + .25 * hg(nu, -.25 * cc))
                        aa *= .55; bb *= .35; cc *= .55
                    s *= 1 - .55 * math.exp(-d * 260)                 # darker, wispy edges
                    a = .35 + .65 * (z - C0) / (C1 - C0)
                    e = math.exp(-d * dt)
                    f = T * (1 - e)
                    L0 += f * (suncol[0] * s + amb[0] * a)
                    L1 += f * (suncol[1] * s + amb[1] * a)
                    L2 += f * (suncol[2] * s + amb[2] * a)
                    tw += f * t; ww += f
                    T *= e
                    if T < .005:
                        break
                t += dt
            far = math.exp(-(tw / ww) / 42000.0) if ww > 0 else 1.0   # aerial perspective
            out[j, i, 0] = L0 * far; out[j, i, 1] = L1 * far; out[j, i, 2] = L2 * far
            out[j, i, 3] = 1 - (1 - T) * far
    return out


def tonemap(x):
    x = np.maximum(x, 0)
    x = (x * (2.51 * x + .03)) / (x * (2.43 * x + .59) + .14)
    return (np.clip(x, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


def main():
    name, w = sys.argv[1], int(sys.argv[2])
    elev, azim, cov = (float(sys.argv[k]) if len(sys.argv) > k else v for k, v in ((3, 9.0), (4, 60.0), (5, .60)))
    h, t = w // 4, time.time()
    e, a = math.radians(elev), math.radians(azim)
    sun = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    aw = min(w, 1024)
    sky = atmosphere(aw, aw // 4, sun)
    la, lb, lo = depth(RG + 2500.0, math.sin(e), 60)
    suncol = SUN * np.exp(-(BR * la + 1.1 * BM * lb + BO * lo))
    amb = sky[aw // 8:].mean((0, 1)) * 1.1
    base, det = noises(int(sys.argv[6]) if len(sys.argv) > 6 else 0)
    cl = clouds(w, h, sun, suncol, amb, base, det, cov, 72)
    from scipy.ndimage import zoom
    if aw != w:
        sky = np.maximum(zoom(sky, (w / aw, w / aw, 1), order=1, mode='nearest', grid_mode=True), 0)
    up = sky * cl[..., 3:] + cl[..., :3]
    down = np.repeat(up[:2].mean(0, keepdims=True), h, 0) * np.linspace(.35, 1, h)[:, None, None]
    img = np.concatenate([down, up]).astype(np.float32)              # row 0 is straight down
    print(f'sun rgb {suncol.round(2)}  ambient {amb.round(3)}  cloud cover {(cl[..., 3] < .5).mean():.2f}  '
          f'finite {np.isfinite(img).all()}  {time.time() - t:.1f}s')
    from PIL import Image
    k = max(1, w // 2048)
    Image.fromarray(tonemap(up[::-1][::k, ::k] * .55)).save(name + '_preview.png')
    import bpy
    im = bpy.data.images.new('sky', w, w // 2, float_buffer=True, alpha=False)
    im.pixels.foreach_set(np.concatenate([img, np.ones_like(img[..., :1])], -1).ravel())
    im.filepath_raw, im.file_format = name + '.exr', 'OPEN_EXR'
    im.save()


if __name__ == '__main__':
    main()
