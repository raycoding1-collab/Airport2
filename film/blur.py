"""Motion blur for a half-open (180 degree) shutter, from the exact movement of every pixel."""
import math
import numpy as np
from numba import njit, prange

SHUTTER = .5 / 24                                                 # seconds the shutter is open


@njit(parallel=True, cache=True, fastmath=True)
def camera_speed(z, c, a, b, out):
    """Pixels each still thing travels across the picture between camera a (shutter opens) and b (closes). c is mid-way."""
    H, W = z.shape; tc = c[12]; q = H / W
    for y in prange(H):
        for x in range(W):
            u = (2 * (x + .5) / W - 1) * tc; v = (1 - 2 * (y + .5) / H) * tc * q; d = min(z[y, x], 1e6)
            X = c[0] + (c[3] * u + c[4] * v - c[5]) * d; Y = c[1] + (c[6] * u + c[7] * v - c[8]) * d; Z = c[2] + (c[9] * u + c[10] * v - c[11]) * d
            px = py = 0.0
            for s in range(2):
                k = a if s == 0 else b; e, f, g = X - k[0], Y - k[1], Z - k[2]
                l = k[3] * e + k[6] * f + k[9] * g; m = k[4] * e + k[7] * f + k[10] * g; n = max(-(k[5] * e + k[8] * f + k[11] * g), .05)
                l = (l / n / k[12] + 1) * .5 * W; m = (1 - m / n / (k[12] * q)) * .5 * H; w = 2 * s - 1; px += w * l; py += w * m
            out[y, x, 0] = px; out[y, x, 1] = py


@njit(parallel=True, cache=True, fastmath=True)
def smear(x, z, vel, most, out):
    H, W = z.shape; T = 24; h, w = (H + T - 1) // T, (W + T - 1) // T; top = np.zeros((h, w, 3), np.float32); wide = np.zeros((h, w, 3), np.float32)
    for j in prange(h):                                             # fastest movement in each tile, then in its surroundings
        for i in range(w):
            for y in range(j * T, min((j + 1) * T, H)):
                for r in range(i * T, min((i + 1) * T, W)):
                    s = vel[y, r, 0] ** 2 + vel[y, r, 1] ** 2
                    if s > top[j, i, 2]: top[j, i, 0] = vel[y, r, 0]; top[j, i, 1] = vel[y, r, 1]; top[j, i, 2] = s
    for j in prange(h):
        for i in range(w):
            for b in range(max(j - 1, 0), min(j + 2, h)):
                for a in range(max(i - 1, 0), min(i + 2, w)):
                    if top[b, a, 2] > wide[j, i, 2]: wide[j, i] = top[b, a]
    for y in prange(H):
        for r in range(W):
            m = wide[y // T, r // T]; s = math.sqrt(m[2])
            if s < .8:
                out[y, r] = x[y, r]; continue
            own = math.sqrt(vel[y, r, 0] ** 2 + vel[y, r, 1] ** 2); mine = own > .5 * s
            vx, vy = (vel[y, r, 0], vel[y, r, 1]) if mine else (m[0], m[1]); s = own if mine else s
            f = min(1., most / s); n = min(max(int(s * f) + 1, 3), 25); c0 = c1 = c2 = 0.0; jit = ((r * .7548776662 + y * .5698402910) % 1.0 - .5) * min(max((s * f - 20) / 30, 0.), .7)
            for k in range(n):
                e = ((k + .5 + jit) / n - .5) * f; sx, sy = r + vx * e, y + vy * e; q = abs(e) * s; a = min(max(int(math.floor(sx + .5)), 0), W - 1); b = min(max(int(math.floor(sy + .5)), 0), H - 1)
                p = math.sqrt(vel[b, a, 0] ** 2 + vel[b, a, 1] ** 2) * .5; front = z[b, a] < z[y, r] * .97
                if (front and p * f + 1 < q) or (not front and own * .5 * f + 1 < q):      # that thing never crossed this pixel
                    a = r; b = np.int64(y)
                c0 += x[b, a, 0]; c1 += x[b, a, 1]; c2 += x[b, a, 2]
            out[y, r, 0] = c0 / n; out[y, r, 1] = c1 / n; out[y, r, 2] = c2 / n
