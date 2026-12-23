"""The stills' mist (src/mist.py), made fast enough and steady enough for film.

The same fog is integrated once per frame into a coarse grid of viewing directions and distances, and every pixel
looks up the light and haze in front of it by its own depth. There is no dither to flicker, and the mist drifts.
"""
import math, os, sys
import numpy as np
from numba import njit, prange
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from landform import SUN_EL, SUN_AZ
from mist import tri, shadow_map
from sky import value_noise

REACH, POWER = 16000.0, 2.6


@njit(parallel=True, cache=True)
def volume(cam, sun, suncol, amb, shade, noise, amount, wind, nx, ny, nz, sub):
    out = np.zeros((ny + 1, nx + 1, nz + 1, 4), np.float32); n2 = shade.shape[0]; ta = cam[12] * cam[14] / cam[13]
    for j in prange(ny + 1):
        for i in range(nx + 1):
            u = (2 * i / nx - 1) * cam[12]; v = (1 - 2 * j / ny) * ta
            dx = cam[3] * u + cam[4] * v - cam[5]; dy = cam[6] * u + cam[7] * v - cam[8]; dz = cam[9] * u + cam[10] * v - cam[11]
            q = math.sqrt(dx * dx + dy * dy + dz * dz); dx /= q; dy /= q; dz /= q
            nu = dx * sun[0] + dy * sun[1] + dz * sun[2]; g = .62
            ph = .80 * (1 - g * g) / (4 * math.pi * (1 + g * g - 2 * g * nu) ** 1.5) + .20 / (4 * math.pi)
            bow = math.degrees(math.acos(min(max(-nu, -1.0), 1.0)))      # angle from the point opposite the sun: spray shows a rainbow at 42
            b0 = math.exp(-((bow - 42.1) / .75) ** 2); b1 = math.exp(-((bow - 41.3) / .70) ** 2); b2 = math.exp(-((bow - 40.4) / .80) ** 2); glow = .10 if bow < 40.4 else 0.0
            T = 1.0; a0 = a1 = a2 = 0.0; prev = 0.0; out[j, i, 0, 3] = 1
            for k in range(nz):
                e = ((k + 1.0) / nz) ** POWER * REACH; dt = (e - prev) / sub
                for s in range(sub):
                    t = prev + dt * (s + .5); x, y, z = cam[0] + dx * t, cam[1] + dy * t, cam[2] + dz * t
                    if z > 1500 or T < .003: break
                    drops = 0.0; r = math.sqrt(x * x + y * y); d = amount * 1.7e-5 * math.exp(-max(z + 90, 0.0) / 520)
                    if z < 420:
                        X, Y = x - wind[0], y - wind[1]
                        big = tri(noise, X * .35 / 5200 + x * .65 / 5200, Y * .35 / 5200 + y * .65 / 5200, .3); top = -66 + 150 * (big - .32) + 26 * min(max((r - 2300) / 1500, 0.0), 1.6)
                        if r < 1590: top = -3 + 16 * (big - .5)
                        b = tri(noise, X / 900 + .2, Y / 900, z / 420 + wind[2] / 420); c = tri(noise, X / 210, Y / 210 + .4, z / 130 + wind[2] / 130)
                        m = (top + 95 * (b - .5) * (1.0 if r > 1590 else .12) - z) / (26.0 if r > 1590 else 5.0)
                        if m > -5: d += amount / (1 + math.exp(-min(max(m, -20.0), 20.0))) * (.35 + 1.1 * c) * (1.15e-3 if r > 1590 else 5.5e-4)
                        if 1590 < r < 1800 and z < 0:                # spray where the dam falls land: churns upwards
                            w = tri(noise, X / 120, Y / 120 + .4, (z - 5 * wind[2]) / 90)
                            drops = amount * 3.2e-3 * (.5 * c * c + .5 * w * w) * math.exp(-(z + 90) / 24) * math.exp(-((r - 1640) / 55) ** 2); d += drops
                        if r < 90 and 30 < z < 210: d += amount * 1.1e-3 * c * math.exp(-((r - 46) / 24) ** 2)
                    fi, fj = (x + 9000) / 12.0, (y + 9000) / 12.0; lit = 1.0
                    if 0 <= fi < n2 - 1 and 0 <= fj < n2 - 1:
                        ii, jj = int(fi), int(fj); p, o = fi - ii, fj - jj
                        sh = (shade[ii, jj] * (1 - o) + shade[ii, jj + 1] * o) * (1 - p) + (shade[ii + 1, jj] * (1 - o) + shade[ii + 1, jj + 1] * o) * p
                        lit = min(max((z - sh) / 14.0 + .5, 0.0), 1.0)
                    if drops > 0 and lit > 0:
                        o = T * (1 - math.exp(-drops * dt)) * lit * .55; a0 += o * suncol[0] * (b0 + glow); a1 += o * suncol[1] * (b1 + glow); a2 += o * suncol[2] * (b2 * 1.3 + glow)
                    f = T * (1 - math.exp(-d * dt)); sky = .75 + .25 * min(max((z + 90) / 400, 0.0), 1.0); sl = min(4 * math.pi * ph, 3.2) * lit * .26
                    a0 += f * (suncol[0] * sl + amb[0] * sky); a1 += f * (suncol[1] * sl + amb[1] * sky); a2 += f * (suncol[2] * sl + amb[2] * sky)
                    T *= math.exp(-d * dt)
                prev = e; out[j, i, k + 1, 0] = a0; out[j, i, k + 1, 1] = a1; out[j, i, k + 1, 2] = a2; out[j, i, k + 1, 3] = T
    return out


@njit(parallel=True, cache=True)
def lookup(vol, z, tan):
    H, W = z.shape; ny, nx, nz = vol.shape[0] - 1, vol.shape[1] - 1, vol.shape[2] - 1; out = np.empty((H, W, 4), np.float32)
    for y in prange(H):
        fy = (y + .5) / H * ny; j = min(int(fy), ny - 1); fy -= j; v = (1 - 2 * (y + .5) / H) * tan * H / W
        for x in range(W):
            fx = (x + .5) / W * nx; i = min(int(fx), nx - 1); fx -= i; u = (2 * (x + .5) / W - 1) * tan
            d = min(z[y, x] * math.sqrt(1 + u * u + v * v), REACH); fz = (d / REACH) ** (1 / POWER) * nz; k = min(int(fz), nz - 1)
            e0 = (k / nz) ** POWER * REACH; e1 = ((k + 1) / nz) ** POWER * REACH; fz = (d - e0) / (e1 - e0)
            for c in range(4):
                a = (vol[j, i, k, c] * (1 - fx) + vol[j, i + 1, k, c] * fx) * (1 - fy) + (vol[j + 1, i, k, c] * (1 - fx) + vol[j + 1, i + 1, k, c] * fx) * fy
                b = (vol[j, i, k + 1, c] * (1 - fx) + vol[j, i + 1, k + 1, c] * fx) * (1 - fy) + (vol[j + 1, i, k + 1, c] * (1 - fx) + vol[j + 1, i + 1, k + 1, c] * fx) * fy
                out[y, x, c] = a + (b - a) * fz
    return out


@njit(parallel=True, cache=True)
def soft(f):
    """Three-pixel blur of the mist layer, so it meets antialiased edges without a hard step."""
    H, W = f.shape[:2]; o = np.empty_like(f)
    for y in prange(H):
        a, b = max(y - 1, 0), min(y + 1, H - 1)
        for x in range(W):
            l, r = max(x - 1, 0), min(x + 1, W - 1)
            for c in range(4): o[y, x, c] = .25 * f[y, x, c] + .125 * (f[a, x, c] + f[b, x, c] + f[y, l, c] + f[y, r, c]) + .0625 * (f[a, l, c] + f[a, r, c] + f[b, l, c] + f[b, r, c])
    return o


class Mist:
    def __init__(self, work):
        import OpenEXR
        self.shade = shadow_map(work); self.amb = {}
        for name in ('sky', 'dusk'):
            with OpenEXR.File(f'{work}/{name}.exr') as f:
                ch = f.channels(); px = next(iter(ch.values())).pixels if len(ch) == 1 else np.stack([ch[k].pixels for k in 'RGB'], -1)
            h = px.shape[0]; self.amb[name] = px[int(h * .15):int(h * .48), ..., :3].mean((0, 1)).astype(float) * np.array([.50, .60, .74])
        e, a = math.radians(SUN_EL), math.radians(SUN_AZ); self.sun = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        n = sum(value_noise(64, c, 80 + c) * w for c, w in ((4, .5), (8, .3), (16, .2))).astype(np.float32); self.noise = (n - n.min()) / np.ptp(n)

    def __call__(self, z, cam, t, amount, dusk=0.0, pale=False, grid=(256, 144, 144, 2)):
        """dusk runs from 0 (morning) to 1. Returns light added and share let through, per pixel."""
        amb = (self.amb['sky'] * (1 - dusk) + self.amb['dusk'] * dusk) * (2.0 if pale else 1.0)
        sun = np.array([19.0, 15.5, 12.5] if pale else [17.0, 12.6, 9.0]) * (1 - dusk)
        vol = volume(cam, self.sun, sun, amb, self.shade, self.noise, amount, np.array([5.5 * t, 3.0 * t, 1.6 * t]), *grid)
        return soft(lookup(vol, z, cam[12]))
