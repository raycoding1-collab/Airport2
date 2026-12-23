"""Volumetric mist, sunbeams and final grade, computed per pixel from a render's depth.

Usage: python mist.py RENDER_BASENAME OUT.png SKY.exr CACHE_DIR [EXPOSURE] [MIST 0-2] [LOOK] [pale]
Mist fills the gorge, thins over the plateau and thickens where the falls land. A shadow map of
the terrain decides where sunlight reaches it, which is what makes the beams between the peaks.
"""
import json, math, os, sys, time
import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter, zoom
from landform import SUN_EL, SUN_AZ, height, ring_profile, RING_Z, R_RING, W_RING
from sky import value_noise

CELL, HALF = 12.0, 9000.0


@njit(parallel=True, cache=True)
def shadow_height(h, cell, sx, sy, slope):
    """Lowest height that sunlight reaches above each ground cell."""
    n = h.shape[0]; out = np.empty_like(h)
    for i in prange(n):
        for j in range(n):
            m = -1e4; d = 0.0
            for k in range(1, 330):
                d += cell * (1 + k * .008)
                a, b = i + sx * d / cell, j + sy * d / cell
                if a < 0 or b < 0 or a >= n - 1 or b >= n - 1:
                    break
                m = max(m, h[int(a), int(b)] - d * slope)
            out[i, j] = m
    return out


def shadow_map(cache):
    p = os.path.join(cache, f'shadow_{SUN_EL:g}_{SUN_AZ:g}.npy')
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'landform.py')
    if os.path.exists(p) and os.path.getmtime(p) > os.path.getmtime(src):
        return np.load(p)
    s = np.arange(-HALF, HALF, CELL); x, y = np.meshgrid(s, s, indexing='ij')
    h = height(x, y); r = np.hypot(x, y)
    on = np.abs(r - R_RING) < W_RING / 2 + 10
    h = np.where(on, RING_Z + ring_profile((r - R_RING + W_RING / 2) / W_RING), h)
    from terminal import roof
    z, f, _ = roof(x, y); h = np.where(f > 0, z, h).astype(np.float32)
    a = math.radians(SUN_AZ)
    out = shadow_height(h, CELL, math.cos(a), math.sin(a), math.tan(math.radians(SUN_EL)))
    np.save(p, out); return out


@njit(cache=True)
def tri(v, x, y, z):
    n = v.shape[0]
    x = (x % 1.0) * n; y = (y % 1.0) * n; z = (z % 1.0) * n
    i, j, k = int(x), int(y), int(z); fx, fy, fz = x - i, y - j, z - k
    i %= n; j %= n; k %= n; a, b, c = (i + 1) % n, (j + 1) % n, (k + 1) % n
    return (((v[i, j, k] * (1 - fz) + v[i, j, c] * fz) * (1 - fy) + (v[i, b, k] * (1 - fz) + v[i, b, c] * fz) * fy) * (1 - fx)
            + ((v[a, j, k] * (1 - fz) + v[a, j, c] * fz) * (1 - fy) + (v[a, b, k] * (1 - fz) + v[a, b, c] * fz) * fy) * fx)


@njit(parallel=True, cache=True)
def march(depth, loc, rot, tan, sun, suncol, amb, shade, noise, amount, steps):
    h, w = depth.shape
    out = np.zeros((h, w, 4), np.float32)
    n2 = shade.shape[0]
    for j in prange(h):
        for i in range(w):
            u = (2 * (i + .5) / w - 1) * tan; v = (1 - 2 * (j + .5) / h) * tan * h / w
            dx = rot[0, 0] * u + rot[0, 1] * v - rot[0, 2]
            dy = rot[1, 0] * u + rot[1, 1] * v - rot[1, 2]
            dz = rot[2, 0] * u + rot[2, 1] * v - rot[2, 2]
            q = math.sqrt(dx * dx + dy * dy + dz * dz)
            far = min(depth[j, i] * q, 16000.0) if depth[j, i] < 1e6 else 16000.0
            dx /= q; dy /= q; dz /= q
            nu = dx * sun[0] + dy * sun[1] + dz * sun[2]
            g = .62
            ph = .80 * (1 - g * g) / (4 * math.pi * (1 + g * g - 2 * g * nu) ** 1.5) + .20 / (4 * math.pi)
            jit = (.7548776662 * i + .5698402910 * j) % 1.0
            T = 1.0; a0 = a1 = a2 = 0.0; prev = 0.0
            for k in range(steps):
                e = ((k + 1.0) / steps) ** 1.7 * far; dt = e - prev
                t = prev + dt * jit; prev = e
                x, y, z = loc[0] + dx * t, loc[1] + dy * t, loc[2] + dz * t
                if z > 1500:
                    break
                r = math.sqrt(x * x + y * y)
                d = amount * 1.7e-5 * math.exp(-max(z + 90, 0.0) / 520)                     # clear-air haze
                if z < 420:
                    big = tri(noise, x / 5200, y / 5200, .3)
                    top = -66 + 150 * (big - .32) + 26 * min(max((r - 2300) / 1500, 0.0), 1.6)
                    if r < 1590:                                                    # the plateau stays clear
                        top = -3 + 16 * (big - .5)
                    b = tri(noise, x / 900 + .2, y / 900, z / 420)
                    c = tri(noise, x / 210, y / 210 + .4, z / 130)
                    s = (top + 95 * (b - .5) * (1.0 if r > 1590 else .12) - z) / (26.0 if r > 1590 else 5.0)
                    if s > -5:
                        m = 1 / (1 + math.exp(-min(max(s, -20.0), 20.0)))
                        d += amount * m * (.35 + 1.1 * c) * (1.15e-3 if r > 1590 else 5.5e-4)
                    if 1590 < r < 1800 and z < 0:                                  # spray under the dam falls
                        d += amount * 3.2e-3 * c * c * math.exp(-(z + 90) / 24) * math.exp(-((r - 1640) / 55) ** 2)
                    if r < 90 and 30 < z < 210:                                    # drift around the veil
                        d += amount * 1.1e-3 * c * math.exp(-((r - 46) / 24) ** 2)
                if d <= 0:
                    continue
                fi, fj = (x + 9000) / 12.0, (y + 9000) / 12.0
                lit = 1.0
                if 0 <= fi < n2 - 1 and 0 <= fj < n2 - 1:
                    ii, jj = int(fi), int(fj); p, o = fi - ii, fj - jj
                    sh = (shade[ii, jj] * (1 - o) + shade[ii, jj + 1] * o) * (1 - p) + (shade[ii + 1, jj] * (1 - o) + shade[ii + 1, jj + 1] * o) * p
                    lit = min(max((z - sh) / 14.0 + .5, 0.0), 1.0)
                f = T * (1 - math.exp(-d * dt))
                sky = .75 + .25 * min(max((z + 90) / 400, 0.0), 1.0)
                sl = min(4 * math.pi * ph, 3.2) * lit * .26
                a0 += f * (suncol[0] * sl + amb[0] * sky); a1 += f * (suncol[1] * sl + amb[1] * sky); a2 += f * (suncol[2] * sl + amb[2] * sky)
                T *= math.exp(-d * dt)
                if T < .004:
                    break
            out[j, i, 0] = a0; out[j, i, 1] = a1; out[j, i, 2] = a2; out[j, i, 3] = T
    return out


@njit(parallel=True, cache=True)
def soften(fog, depth, r):
    """Average the ray-march dither over nearby pixels at a similar distance, so it leaves no pattern."""
    h, w = depth.shape; out = np.empty_like(fog)
    for j in prange(h):
        for i in range(w):
            z = min(depth[j, i], 2e4); n = 0.0; a = b = c = d = 0.0
            for y in range(max(0, j - r), min(h, j + r + 1)):
                for x in range(max(0, i - r), min(w, i + r + 1)):
                    if abs(min(depth[y, x], 2e4) - z) <= .04 * z:
                        n += 1; a += fog[y, x, 0]; b += fog[y, x, 1]; c += fog[y, x, 2]; d += fog[y, x, 3]
            out[j, i, 0] = a / n; out[j, i, 1] = b / n; out[j, i, 2] = c / n; out[j, i, 3] = d / n
    return out


def calm_sky(rgb, z, r):
    """Smooth the fine dither left in the clouds. Pixels close to a silhouette are left alone."""
    from scipy.ndimage import minimum_filter
    k = minimum_filter((z > 1e6).astype(np.float32), 5); w = gaussian_filter(k, r) + 1e-6; out = rgb.copy(); on = k > 0
    for c in range(3):
        out[..., c][on] = (gaussian_filter(np.minimum(rgb[..., c], 50) * k, r) / w)[on]
    return out


def behind_glass(fog, z, rgb, m):
    """Dark glass tiles on the roof's skyline show the far mountains, so they take the mist of what lies behind them."""
    from scipy.ndimage import distance_transform_edt
    from terminal import is_glass, roof
    h, w = z.shape; far = z > 900; x, y, up = m['loc']; top, edge, _ = roof(np.array([x]), np.array([y]))
    if not far.any() or far.all() or (edge[0] > 0 and up < top[0]): return fog                  # nothing to do indoors
    d, near = distance_transform_edt(~far, return_indices=True); d *= 3840 / w
    j, i = np.nonzero((d < 24) & ~far); lum = rgb[j, i] @ np.array([.2126, .7152, .0722], np.float32); k = lum < .16; j, i, lum = j[k], i[k], lum[k]
    u, v = (2 * (i + .5) / w - 1) * m['tan'], (1 - 2 * (j + .5) / h) * m['tan'] * h / w
    p = np.array(m['loc']) + np.stack([u, v, -np.ones_like(u)], -1) @ np.array(m['rot']).T * z[j, i][:, None]
    top, edge, across = roof(p[:, 0], p[:, 1]); k = (edge > -1) & (np.abs(p[:, 2] - top) < 3) & is_glass(across, np.hypot(p[:, 0], p[:, 1]), .06)
    j, i = j[k], i[k]; b = (np.clip((.16 - lum[k]) / .08, 0, 1) * np.clip((24 - d[j, i]) / 8, 0, 1))[:, None].astype(np.float32)
    out = fog.copy(); out[j, i] = fog[j, i] * (1 - b) + fog[near[0][j, i], near[1][j, i]] * b
    return out


def read_exr(path):
    import OpenEXR
    with OpenEXR.File(path, separate_channels=True) as f:
        c = {k: v for part in f.parts for k, v in ((n, ch.pixels) for n, ch in part.channels.items())}
    pick = lambda end: next(v for k, v in c.items() if k.endswith(end))
    z = next(v for k, v in c.items() if 'Depth' in k or k.endswith('.Z'))
    return np.stack([pick('Combined.' + k) for k in 'RGB'], -1).astype(np.float32), z.astype(np.float32)


def bloom(x):
    """Glow from the brightest light only, at three sizes."""
    h, w = x.shape[:2]; k = max(1, w // 960)
    s = np.clip(x[:h // k * k, :w // k * k].reshape(h // k, k, w // k, k, 3).mean((1, 3)) - 2.2, 0, 25)
    g = sum(gaussian_filter(s, (r, r, 0)) * a for r, a in ((2.5, .5), (9, .3), (32, .2)))
    return zoom(g, (h / g.shape[0], w / g.shape[1], 1), order=1)[:h, :w]


def grade(x, out, exposure, look='AgX - High Contrast'):
    import bpy
    h, w = x.shape[:2]
    im = bpy.data.images.new('final', w, h, float_buffer=True, alpha=False)
    im.pixels.foreach_set(np.concatenate([x[::-1], np.ones((h, w, 1), np.float32)], -1).astype(np.float32).ravel())
    s = bpy.context.scene; v = s.view_settings
    v.view_transform = 'AgX'; v.exposure = exposure
    try:
        v.look = look
    except TypeError:
        pass
    s.render.image_settings.file_format = 'PNG'; s.render.image_settings.color_mode = 'RGB'; s.render.image_settings.compression = 60
    im.save_render(os.path.abspath(out), scene=s)


def main():
    base, out, sky, cache = sys.argv[1:5]
    look = sys.argv[7] if len(sys.argv) > 7 else 'High Contrast'
    exposure, amount = (float(sys.argv[k]) if len(sys.argv) > k else d for k, d in ((5, .2), (6, 1.0)))
    pale = len(sys.argv) > 8                                    # looking into the sun: cooler, brighter mist and richer colour
    t = time.time(); m = json.load(open(base + '.json'))
    rgb, z = read_exr(base + '.exr'); n = 1                     # later passes, if any, are averaged in
    while os.path.exists(f'{base}.{n + 1}.exr'):
        rgb += read_exr(f'{base}.{n + 1}.exr')[0]; n += 1
    rgb /= n; rgb = calm_sky(rgb, z, 8 * rgb.shape[1] / 3840)
    import OpenEXR
    with OpenEXR.File(sky) as f:
        ch = f.channels(); px = next(iter(ch.values())).pixels if len(ch) == 1 else np.stack([ch[k].pixels for k in 'RGB'], -1)
    hh = px.shape[0]; amb = px[int(hh * .15):int(hh * .48), ..., :3].mean((0, 1)).astype(float) * np.array([.50, .60, .74])
    amb = amb * (2.0 if pale else 1.0)
    shade = shadow_map(cache); t1 = time.time()
    e, a = math.radians(SUN_EL), math.radians(SUN_AZ)
    sun = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    noise = sum(value_noise(64, c, 80 + c) * w for c, w in ((4, .5), (8, .3), (16, .2))).astype(np.float32)
    noise = (noise - noise.min()) / np.ptp(noise)
    fog = march(z, np.array(m['loc']), np.array(m['rot']), m['tan'], sun, np.array([19.0, 15.5, 12.5] if pale else [17.0, 12.6, 9.0]) * (0 if m['dusk'] else 1), amb, shade, noise, amount, 84)
    fog = soften(soften(fog, z, 3), z, 2)
    fog = behind_glass(fog, z, rgb, m)
    fog = gaussian_filter(fog, (.7, .7, 0))                     # hides the hard edges of the depth pass
    x = rgb * fog[..., 3:] + fog[..., :3]
    x = x + .10 * bloom(x)
    if pale:
        l = x @ np.array([.2126, .7152, .0722], np.float32); x = np.maximum(l[..., None] + (x - l[..., None]) * 1.22, 0)
    yy, xx = np.mgrid[-1:1:x.shape[0] * 1j, -1:1:x.shape[1] * 1j]
    x = x * (1 - .16 * np.clip((xx ** 2 + yy ** 2) / 2, 0, 1) ** 1.3)[..., None].astype(np.float32)
    grade(x, out, exposure, 'AgX - ' + look)
    print(f"{m['view']}: shadow map {t1 - t:.0f}s, mist and grade {time.time() - t1:.0f}s, ambient {amb.round(2)}")


if __name__ == '__main__':
    main()
