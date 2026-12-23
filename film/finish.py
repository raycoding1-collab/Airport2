"""Mist, glow and grade for one frame. The grade is Blender's own AgX, baked into a table so it takes milliseconds.

Usage: python finish.py luts WORKDIR             (once)
       python finish.py still WORKDIR NAME...    (grade single key renders, for looking at)
"""
import json, math, os, sys
import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src')]

N, LO, HI = 80, -13.0, 8.0                                        # table size and range in stops
LOOKS = ('High Contrast', 'Medium High Contrast')


def bake(work):
    import bpy
    g = 2.0 ** (LO + (HI - LO) * np.arange(N) / (N - 1)); b, c, r = np.meshgrid(g, g, g, indexing='ij'); x = np.stack([r, c, b], -1).reshape(N, N * N, 3)
    s = bpy.context.scene; v = s.view_settings; v.view_transform = 'AgX'; v.exposure = 0
    im = bpy.data.images.new('t', N * N, N, float_buffer=True, alpha=False); im.pixels.foreach_set(np.concatenate([x, np.ones((N, N * N, 1))], -1).astype(np.float32).ravel())
    q = s.render.image_settings; q.file_format = 'PNG'; q.color_mode = 'RGB'; q.color_depth = '16'
    for look in LOOKS:
        v.look = 'AgX - ' + look; p = f'{work}/lut.png'; im.save_render(p, scene=s)
        back = bpy.data.images.load(p); back.colorspace_settings.name = 'Non-Color'; y = np.empty(N * N * N * 4, np.float32); back.pixels.foreach_get(y); bpy.data.images.remove(back)
        np.save(f'{work}/lut_{look}.npy', y.reshape(N, N, N, 4)[..., :3])


@njit(parallel=True, cache=True, fastmath=True)
def tone(x, lut, gain, vig, grain, seed):
    h, w = x.shape[:2]; n = lut.shape[0]; out = np.empty((h, w, 3), np.uint8)
    for j in prange(h):
        s = np.uint32((j + 1) * 2654435761 % 4294967296) ^ np.uint32(seed * 40503 + 77); y = 2 * (j + .5) / h - 1; last = 0.0
        for i in range(w):
            u = 2 * (i + .5) / w - 1; f = gain * (1 - vig * min((u * u + y * y) / 2, 1.) ** 1.3)
            r = (math.log2(max(x[j, i, 0] * f, 1e-6)) - LO) / (HI - LO) * (n - 1); g = (math.log2(max(x[j, i, 1] * f, 1e-6)) - LO) / (HI - LO) * (n - 1); b = (math.log2(max(x[j, i, 2] * f, 1e-6)) - LO) / (HI - LO) * (n - 1)
            r = min(max(r, 0.), n - 1.001); g = min(max(g, 0.), n - 1.001); b = min(max(b, 0.), n - 1.001); R, G, B = int(r), int(g), int(b); r -= R; g -= G; b -= B
            s ^= np.uint32(s << np.uint32(13)); s ^= np.uint32(s >> np.uint32(17)); s ^= np.uint32(s << np.uint32(5)); e = s / 4294967296. ; s ^= np.uint32(s << np.uint32(13)); s ^= np.uint32(s >> np.uint32(17)); s ^= np.uint32(s << np.uint32(5))
            e = e + s / 4294967296. - 1; q = .6 * e + .4 * last; last = e
            lum = 0.0; c0 = c1 = c2 = 0.0
            for c in range(3):
                v = ((lut[B, G, R, c] * (1 - r) + lut[B, G, R + 1, c] * r) * (1 - g) + (lut[B, G + 1, R, c] * (1 - r) + lut[B, G + 1, R + 1, c] * r) * g) * (1 - b) + ((lut[B + 1, G, R, c] * (1 - r) + lut[B + 1, G, R + 1, c] * r) * (1 - g) + (lut[B + 1, G + 1, R, c] * (1 - r) + lut[B + 1, G + 1, R + 1, c] * r) * g) * b
                v = v * 255 + q * grain * (1.15 - .6 * v); out[j, i, c] = np.uint8(min(max(v + .5, 0.), 255.))
    return out


def smaller(x, k): h, w = x.shape[:2]; return x[:h // k * k, :w // k * k].reshape(h // k, k, w // k, k, -1).mean((1, 3))


@njit(parallel=True, cache=True)
def larger(g, h, w):
    H, W, C = g.shape; out = np.empty((h, w, C), np.float32)
    for j in prange(h):
        y = min(max((j + .5) * H / h - .5, 0.), H - 1.001); a = int(y); y -= a
        for i in range(w):
            x = min(max((i + .5) * W / w - .5, 0.), W - 1.001); b = int(x); x -= b
            for c in range(C): out[j, i, c] = (g[a, b, c] * (1 - x) + g[a, b + 1, c] * x) * (1 - y) + (g[a + 1, b, c] * (1 - x) + g[a + 1, b + 1, c] * x) * y
    return out


def bloom(x):
    """Glow round the lamps. Radii are shares of the width, so tests look like the real thing."""
    h, w = x.shape[:2]; k = max(1, w // 1280); s = np.clip(smaller(x, k) - 2.2, 0, 25).astype(np.float32); u = s.shape[1] / 1280; t = smaller(s, 4)
    g = gaussian_filter(s, (2.5 * u, 2.5 * u, 0), truncate=3) * .5 + larger((gaussian_filter(t, (9 * u / 4, 9 * u / 4, 0)) * .3 + gaussian_filter(t, (8 * u, 8 * u, 0)) * .2).astype(np.float32), *s.shape[:2])
    return larger(g.astype(np.float32), h, w)


def blue(x, wb=(.86, .97, 1.17), sat=1.3):
    """Blue hour: a cooler white, so the lamps read warm, and a little more colour in the last of the sky."""
    l = (x @ np.array([.2126, .7152, .0722], np.float32))[..., None]; return np.maximum(l + (x - l) * sat, 0) * np.array(wb, np.float32)


class Finish:
    def __init__(self, work):
        from fog import Mist
        self.mist = Mist(work); self.lut = {k: np.load(f'{work}/lut_{k}.npy') for k in LOOKS}

    def light(self, rgb, z, cam, t, grade, dusk=0., pale=False):
        """Scene light with the air in front of it, still linear."""
        f = self.mist(z, cam, t, grade[1], dusk, pale); x = rgb * f[..., 3:] + f[..., :3]; x += .10 * bloom(x)
        if dusk: x = blue(x)
        if pale:
            l = x @ np.array([.2126, .7152, .0722], np.float32); x = np.maximum(l[..., None] + (x - l[..., None]) * 1.22, 0)
        return x.astype(np.float32)

    def show(self, x, grade, seed=0, grain=1.6):
        return tone(x, self.lut[grade[2]], 2. ** grade[0], .16, grain, seed)


if __name__ == '__main__':
    mode, work = sys.argv[1:3]
    if mode == 'luts': bake(work); sys.exit()
    from PIL import Image
    from mist import read_exr
    from warp import pack
    import shots
    F = Finish(work)
    for n in sys.argv[3:]:
        m = json.load(open(f'{work}/{n}.json')); s = shots.BY[m['shot']]; rgb, z = read_exr(f'{work}/{n}.exr'); g = s['grade']; q = m['t'] / s['secs']
        if 'grade_in' in s:
            e = min(max((q - .55) / .3, 0), 1); g = (g[0] + (s['grade_in'][0] - g[0]) * e, g[1], s['grade_in'][2] if e > .5 else g[2])
        x = F.light(rgb, z, pack(m, m['w'], m['h']), m['t'], g, float(m['dusk']), s.get('pale', False)); Image.fromarray(F.show(x, g)).save(f'{work}/{n}.png')
