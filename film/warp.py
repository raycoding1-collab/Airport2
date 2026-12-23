"""Builds any film frame from path-traced key frames by carrying their pixels to the new camera through depth.

Each key pixel is a point in the world. It is moved (falling water, aircraft, trains), projected into the new
view and kept if nothing nearer lands on it. Four neighbouring keys are blended with smooth weights, so noise
averages out and sharpness does not pulse. Outer keys are limited to the colours the two inner keys agree on,
which stops reflections from smearing.
"""
import math
import numpy as np
from numba import njit, prange

FAR = 1e6


def squeeze(x): return np.log2(1 + 16 * np.maximum(x, 0)).astype(np.float32)      # keys are carried and mixed on a near-logarithmic scale,
def expand(y): return ((np.exp2(y) - 1) / 16).astype(np.float32)                   # so a lamp cannot ring black dots into the leaves beside it


def pack(c, w, h):
    """Camera as a flat array: position, rotation, half-width tangent, size."""
    return np.concatenate([np.array(c['loc'], float), np.array(c['rot'], float).ravel(), [c['tan'], w, h]])


@njit(parallel=True, cache=True)
def mirror(depth, a, low, high, out):
    """How far away the thing seen in still water is, along each pixel's view, as if behind a mirror. 0 where there is no water.
    The reflected ray is followed across the picture until it passes behind something visible; the sky is infinitely far."""
    h, w = depth.shape; ta = a[12]; tb = ta * h / w; raw = np.zeros((h, w), np.float32); out[:] = 0
    for j in prange(h):
        for i in range(w):
            u = (2 * (i + .5) / w - 1) * ta; v = (1 - 2 * (j + .5) / h) * tb; d = depth[j, i]; z = a[9] * u + a[10] * v - a[11]
            if d > 2e4 or z >= -1e-4: continue
            L = a[2] + z * d; ok = False
            for c in range(len(low)):
                if low[c] < L < high[c]: ok = True
            if not ok: continue
            x = a[3] * u + a[4] * v - a[5]; y = a[6] * u + a[7] * v - a[8]; e = .15 * d / 100 + .05; far = 1e7; before = 0.
            while e < 3e4:
                X = x * (d + e); Y = y * (d + e); Z = z * d - z * e
                f = -(a[5] * X + a[8] * Y + a[11] * Z)
                if f <= .05: break
                p = int((( a[3] * X + a[6] * Y + a[9] * Z) / f / ta + 1) * .5 * w); q = int((1 - (a[4] * X + a[7] * Y + a[10] * Z) / f / tb) * .5 * h)
                if p < 0 or q < 0 or p >= w or q >= h: break
                g = depth[q, p]
                if g < f * .999 and g > before * .97 and g < 2e4 and abs(a[2] + (a[9] * (2 * (p + .5) / w - 1) * ta + a[10] * (1 - 2 * (q + .5) / h) * tb - a[11]) * g - L) > .05:
                    far = d + e * (max(min((g - before) / max(f - before, 1e-6), 1.), 0.) * .04 + .96); break
                before = f; e *= 1.04
            raw[j, i] = 1 / far
    r = 6                                                           # smooth, so ripples bend with the picture instead of tearing
    for j in prange(h):
        for i in range(w):
            if raw[j, i] <= 0: continue
            t = 0.; n = 0
            for dy in range(-r, r + 1, 2):
                for dx in range(-r, r + 1, 2):
                    jj, ii = j + dy, i + dx
                    if 0 <= jj < h and 0 <= ii < w and raw[jj, ii] > 0: t += raw[jj, ii]; n += 1
            out[j, i] = n / t


@njit(parallel=True, cache=True, fastmath=True)
def carry(depth, glass, a, b, out):
    """Where every key pixel lands: x, y in the new image and its new depth. Sky keeps its direction only.
    What water shows moves like the mirrored thing (glass, from mirror) but stays at the depth of the water."""
    h, w = depth.shape; wa, ha, wb, hb = a[13], a[14], b[13], b[14]; ta, tb = a[12], b[12]
    for j in prange(h):
        for i in range(w):
            u = (2 * (i + .5) / wa - 1) * ta; v = (1 - 2 * (j + .5) / ha) * ta * ha / wa; d = depth[j, i]
            x = a[3] * u + a[4] * v - a[5]; y = a[6] * u + a[7] * v - a[8]; z = a[9] * u + a[10] * v - a[11]
            wet = glass[j, i] > 0; level = a[2] + z * d - b[2]
            if wet: d = glass[j, i]
            if d < FAR:
                x = a[0] + x * d; y = a[1] + y * d; z = a[2] + z * d
                x -= b[0]; y -= b[1]; z -= b[2]
            p = b[3] * x + b[6] * y + b[9] * z; q = b[4] * x + b[7] * y + b[10] * z; f = -(b[5] * x + b[8] * y + b[11] * z)
            if f <= 1e-3:
                out[j, i, 0] = -1e6; out[j, i, 1] = -1e6; out[j, i, 2] = 0; continue
            out[j, i, 0] = (p / f / tb + 1) * .5 * wb; out[j, i, 1] = (1 - q / f / (tb * hb / wb)) * .5 * hb
            out[j, i, 2] = f if d < FAR else 1e8
            if wet: out[j, i, 2] = 1.025 * f * level / z if z < -1e-9 and level < 0 else 0      # a touch deeper, so whatever stands in it wins


@njit(cache=True)
def place(jj, ii, pos, b, out):
    """Pixels of moving things land where the thing has moved to."""
    tb, wb, hb = b[12], b[13], b[14]
    for n in range(len(jj)):
        x = pos[n, 0] - b[0]; y = pos[n, 1] - b[1]; z = pos[n, 2] - b[2]
        p = b[3] * x + b[6] * y + b[9] * z; q = b[4] * x + b[7] * y + b[10] * z; f = -(b[5] * x + b[8] * y + b[11] * z); o = out[jj[n], ii[n]]
        if f <= 1e-3:
            o[0] = -1e6; o[1] = -1e6; o[2] = 0; continue
        o[0] = (p / f / tb + 1) * .5 * wb; o[1] = (1 - q / f / (tb * hb / wb)) * .5 * hb; o[2] = f


@njit(cache=True)
def project(pos, b):
    out = np.empty((len(pos), 2), np.float32); tb, wb, hb = b[12], b[13], b[14]
    for n in range(len(pos)):
        x = pos[n, 0] - b[0]; y = pos[n, 1] - b[1]; z = pos[n, 2] - b[2]; f = max(-(b[5] * x + b[8] * y + b[11] * z), .05)
        out[n, 0] = ((b[3] * x + b[6] * y + b[9] * z) / f / tb + 1) * .5 * wb; out[n, 1] = (1 - (b[4] * x + b[7] * y + b[10] * z) / f / (tb * hb / wb)) * .5 * hb
    return out


@njit(parallel=True, cache=True)
def bins(land, H, W, near, far):
    """For every cell of the new image, the nearest and the farthest key pixel that landed in it."""
    h, w = land.shape[:2]; bands = 16
    near[:] = -1; far[:] = -1
    for t in prange(bands):                                         # each band of rows is written by one thread only
        lo, hi = t * H // bands, (t + 1) * H // bands
        for j in range(h):
            for i in range(w):
                y = int(math.floor(land[j, i, 1]))
                if y < lo or y >= hi:
                    continue
                x = int(math.floor(land[j, i, 0]))
                if x < 0 or x >= W:
                    continue
                n = j * w + i; o = near[y, x]
                if o < 0 or land[j, i, 2] < land[o // w, o % w, 2]:
                    near[y, x] = n
                o = far[y, x]
                if o < 0 or land[j, i, 2] > land[o // w, o % w, 2]:
                    far[y, x] = n


@njit(inline='always')
def catmull(t):
    return -.5 * t + t * t - .5 * t * t * t, 1 - 2.5 * t * t + 1.5 * t * t * t, .5 * t + 2 * t * t - 1.5 * t * t * t, -.5 * t * t + .5 * t * t * t


@njit(parallel=True, cache=True)
def rough(depth, out):
    """1 in foliage, where nearly every pixel sits beside a nearer one; 0 on surfaces and along clean outlines."""
    h, w = depth.shape; edge = np.zeros((h, w), np.uint8)
    for j in prange(h):
        for i in range(w):
            lim = .97 * min(depth[j, i], 5e4)
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    if depth[min(max(j + dy, 0), h - 1), min(max(i + dx, 0), w - 1)] < lim: edge[j, i] = 1
    for j in prange(h):
        for i in range(w):
            n = 0
            for dy in range(-3, 4):
                for dx in range(-3, 4): n += edge[min(max(j + dy, 0), h - 1), min(max(i + dx, 0), w - 1)]
            q = min(max((n / 49 - .2) / .15, 0.), 1.); out[j, i] = q * q * (3 - 2 * q)


@njit(parallel=True, cache=True)
def trusty(depth, soft, out):
    """How far each key pixel can be believed, 0 to 1. Low beside a solid outline, whose colour bleeds into what lies behind it,
    and towards the key's own border, because reflections differ from key to key and must hand over gently."""
    h, w = depth.shape
    for j in prange(h):
        for i in range(w):
            lim = .97 * min(depth[j, i], 5e4); s = 1.
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    jj, ii = min(max(j + dy, 0), h - 1), min(max(i + dx, 0), w - 1)
                    if depth[jj, ii] < lim: s = min(s, .03 + .97 * min(soft[j, i], soft[jj, ii]))
            e = min(min(min(i, w - 1 - i), min(j, h - 1 - j)) / (.07 * h), 1.); out[j, i] = s * max(e * e * (3 - 2 * e), .04)


@njit(parallel=True, cache=True)
def fetch(rgb, soft, trust, land, near, far, scale, out, zout, sure, leafy, src):
    """Colour and depth for each new pixel. zout is 0 where the key saw nothing for that place."""
    H, W = near.shape; h, w = land.shape[:2]; tol = .02
    for y in prange(H):
        wx = np.empty(4); wy = np.empty(4)
        for x in range(W):
            bz = 1e12; bd = 1e9; b = -1
            for r in range(2):                                      # first find the front surface, then the closest hit on it
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        yy, xx = y + dy, x + dx
                        if yy < 0 or xx < 0 or yy >= H or xx >= W:
                            continue
                        for c in range(2):
                            n = near[yy, xx] if c == 0 else far[yy, xx]
                            if n < 0:
                                continue
                            j, i = n // w, n % w; ex = land[j, i, 0] - (x + .5); ey = land[j, i, 1] - (y + .5); e = ex * ex + ey * ey; z = land[j, i, 2]
                            if r == 0:
                                if e < .72 * max(1., scale * scale) and z < bz: bz = z
                            elif z < bz * (1 + tol) and e < bd:
                                bd = e; b = n
            if b < 0 or bd > 1.6 * max(1., scale * scale):
                zout[y, x] = 0; continue
            j, i = b // w, b % w; zout[y, x] = land[j, i, 2]; sure[y, x] = trust[j, i]; leafy[y, x] = soft[j, i]; src[y, x] = b
            sx = i + (x + .5 - land[j, i, 0]) / scale; sy = j + (y + .5 - land[j, i, 1]) / scale
            fx, fy = int(math.floor(sx)), int(math.floor(sy)); wx[0], wx[1], wx[2], wx[3] = catmull(sx - fx); wy[0], wy[1], wy[2], wy[3] = catmull(sy - fy)
            for c in range(3):
                s = 0.0; lo = 1e9; hi = -1e9
                for m in range(4):
                    jj = min(max(fy + m - 1, 0), h - 1); t = 0.0
                    for l in range(4):
                        v = rgb[jj, min(max(fx + l - 1, 0), w - 1), c]; t += wx[l] * v
                        if 0 < m < 3 and 0 < l < 3:
                            lo = min(lo, v); hi = max(hi, v)
                    s += wy[m] * t
                g = .25 * (hi - lo); out[y, x, c] = min(max(s, max(lo - g, 0.)), hi + g)


def weights(p):
    """Cubic B-spline weights of the four keys around position p (0 to 1 between the middle two)."""
    return (1 - p) ** 3 / 6, (3 * p ** 3 - 6 * p * p + 4) / 6, (-3 * p ** 3 + 3 * p * p + 3 * p + 1) / 6, p ** 3 / 6


@njit(parallel=True, cache=True)
def blend(cols, zs, sure, leafy, wt, inner, out, zout):
    """cols: keys x H x W x 3. inner marks the two keys either side of the new frame."""
    n, H, W = zs.shape
    for y in prange(H):
        lo = np.empty(3); hi = np.empty(3); acc = np.empty(3)
        for x in range(W):
            z = 1e12
            for k in range(n):
                if inner[k] and 0 < zs[k, y, x] < z: z = zs[k, y, x]
            if z > 1e11:
                for k in range(n):
                    if 0 < zs[k, y, x] < z: z = zs[k, y, x]
            if z > 1e11:
                zout[y, x] = 0; continue
            fuzz = 0.0                                              # leaves differ in depth from key to key, so be lenient there
            for k in range(n):
                if zs[k, y, x] > 0: fuzz = max(fuzz, leafy[k, y, x])
            far = z * (1.03 + .4 * fuzz); lo[:] = 1e9; hi[:] = -1e9; got = 0
            for k in range(n):                                      # what the inner keys show around this pixel
                if not inner[k] or zs[k, y, x] <= 0 or zs[k, y, x] > far: continue
                got += 1
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        yy = min(max(y + dy, 0), H - 1); xx = min(max(x + dx, 0), W - 1)
                        if zs[k, yy, xx] > 0:
                            for c in range(3):
                                v = cols[k, yy, xx, c]; lo[c] = min(lo[c], v); hi[c] = max(hi[c], v)
            acc[:] = 0; t = 0.0; zz = 0.0; seen = 0; best = 0.0; heavy = False
            for k in range(n):
                q = zs[k, y, x]
                if q <= 0 or q > far: continue
                seen += 1; best = max(best, sure[k, y, x]); heavy = heavy or wt[k] > .66
                g = (wt[k] + 1e-6) * sure[k, y, x]; t += g; zz += g * min(q, 1e8)
                for c in range(3):
                    v = cols[k, y, x, c]
                    if got and not inner[k]: v = min(max(v, lo[c]), hi[c])
                    acc[c] += g * v
            if best < .035 and 2 * seen <= n and not heavy:       # only the tinted rim of something that has moved on: leave it to patch
                zout[y, x] = 0; continue
            zout[y, x] = zz / t
            for c in range(3): out[y, x, c] = acc[c] / t


@njit(cache=True)
def patch(rgb, z):
    """Fill the few places no key saw from their farthest neighbours, which are background."""
    H, W = z.shape; todo = [(y, x) for y in range(H) for x in range(W) if z[y, x] <= 0]; left = len(todo)
    for _ in range(400):
        if not todo: break
        done = []; rest = []
        for y, x in todo:
            m = 0.0; by = bx = -1
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < H and 0 <= xx < W and z[yy, xx] > m: m = z[yy, xx]; by, bx = yy, xx
            if m > 0: done.append((y, x, by, bx))
            else: rest.append((y, x))
        for y, x, yy, xx in done: rgb[y, x] = rgb[yy, xx]; z[y, x] = z[yy, xx]
        if not rest: break
        todo = rest
    return left


class Warper:
    def __init__(self, W, H, w, h, scale=1.):
        self.size = W, H; self.scale = scale                        # new pixels per key pixel
        self.land = np.empty((h, w, 3), np.float64); self.src = np.zeros((H, W), np.int64); self.near = np.empty((H, W), np.int64); self.far = np.empty((H, W), np.int64)

    def one(self, key, cam, moved):
        """Colour and depth of one key seen from cam. moved: where the key's moving points are now."""
        W, H = self.size; rgb = np.zeros((H, W, 3), np.float32); z = np.zeros((H, W), np.float32); sure = np.zeros((H, W), np.float32); leafy = np.zeros((H, W), np.float32)
        carry(key['z'], key['glass'], key['cam'], cam, self.land); place(*key['ij'], moved, cam, self.land)
        bins(self.land, H, W, self.near, self.far); fetch(key['rgb'], key['soft'], key['trust'], self.land, self.near, self.far, self.scale, rgb, z, sure, leafy, self.src)
        return rgb, z, sure, leafy

    def frame(self, keys, cam, wt, inner, moved, swept=None, top=0):
        """swept: for the heaviest key, its moving points as the shutter opens and closes; gives self.vel for them."""
        order = [i for i in range(len(keys)) if i != top] + [top]; got = [None] * len(keys)            # heaviest last, so self.src belongs to it
        for i in order: got[i] = self.one(keys[i], cam, moved[i])
        self.vel = None
        if swept is not None:
            i = order[-1]; h, w = self.land.shape[:2]; v = np.zeros((h * w, 2), np.float32); v[keys[i]['ij'][0] * w + keys[i]['ij'][1]] = swept
            on = got[i][1] > 0; self.vel = np.where(on[..., None], v[self.src], 0)
        W, H = self.size; rgb = np.zeros((H, W, 3), np.float32); z = np.zeros((H, W), np.float32)
        blend(np.stack([g[0] for g in got]), np.stack([g[1] for g in got]), np.stack([g[2] for g in got]), np.stack([g[3] for g in got]), np.array(wt), np.array(inner), rgb, z)
        left = patch(rgb, z); return expand(rgb), z, left
