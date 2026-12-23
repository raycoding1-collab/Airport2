"""Key frames in, finished frames out.

Usage: python build.py jobs WORKDIR SHOT [SCALE] [T0 T1]        queue a shot's key frames for server.py
       python build.py make WORKDIR SHOT OUT.mp4 [SCALE] [T0 T1] build every frame between them and encode
SCALE shrinks everything for tests; SPARSE=3 in the environment uses every third key, for a rough cut. Keys lie every shot['every'] frames, with extra ones on each side for the blend.
"""
import json, math, os, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 'src')]
import shots
from shots import FPS


WIDER = 1.03                                                      # keys see a little past the frame, so its edges are always filled


def key_size(scale): return 2 * round(shots.W * scale * WIDER / 2), 2 * round(shots.H * scale * WIDER / 2)


def step(shot, f):
    """Frames between keys around frame f. 'dense' marks stretches that change too fast to carry pixels far."""
    return next((n for t0, t1, n in shot.get('dense', ()) if t0 * FPS <= f < t1 * FPS), shot['every'])


def key_times(shot, a, b):
    out = set()
    for f in range(a, b): n = step(shot, f); k = f // n; out |= {(k + i) * n for i in ((-1, 0, 1, 2) if f % n else (-1, 0, 1))}
    return sorted(out)


def spot(work, shot, f, scale, tag=''): return f"{work}/keys/{shot['name']}{tag}_{scale:g}_{f + 100:04d}"


def jobs(work, shot, scale, a, b, tag='', **k):
    """Every other key first, so an early look at the whole shot is possible."""
    os.makedirs(work + '/keys', exist_ok=True); ks = key_times(shot, a, b); n = 0
    for f in ks:
        out = spot(work, shot, f, scale, tag)
        if os.path.exists(out + '.exr'): continue
        w, h = key_size(scale); j = dict(out=out, shot=shot['name'], t=f / FPS, w=w, h=h, tan=shots.view(shot, f / FPS)['tan'] * w / round(shots.W * scale), spp=shot['spp'], seed=f + 100, index=True, **shot.get('job', {}), **k)
        p = f"{work}/jobs/{os.environ.get('QUEUE', 'k')}_{next(i for i, s in enumerate(shots.SHOTS) if s['name'] == shot['name']):02d}{tag}_{f + 100:04d}"; open(p + '.tmp', 'w').write(json.dumps(j)); os.rename(p + '.tmp', p + '.json'); n += 1
    print(f"{shot['name']}{tag}: {n} keys queued of {len(ks)}")


def ramp(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


TURN = dict(day=(.6, 4.2), lamps=(2.6, 5.6))                      # seconds: daylight fades, then the arches light up one by one
SETS = [('', {}, 0, TURN['day'][1]), ('n', dict(dusk=True), TURN['lamps'][0], 1e9), ('o', dict(dusk=True, lamps=0), TURN['day'][0], TURN['lamps'][1] + .4)]


def queue(work, shot, scale, a, b):
    if shot.get('dusk') != 'turn': return jobs(work, shot, scale, a, b)
    for tag, k, t0, t1 in SETS:                                   # day, dusk, and dusk with the dam's lamps off
        lo, hi = max(a, math.floor(t0 * FPS)), min(b, math.ceil(min(t1, 1e6) * FPS))
        if hi > lo: jobs(work, shot, scale, lo, hi, tag, **k)


def lit(z, cam, t):
    """How far each part of the dam's lamplight has come on: a wave that runs round the ring both ways from the middle."""
    H, W = z.shape; u = (2 * (np.arange(W) + .5) / W - 1) * cam[12]; v = (1 - 2 * (np.arange(H) + .5) / H)[:, None] * cam[12] * H / W
    x = cam[0] + (cam[3] * u + cam[4] * v - cam[5]) * z; y = cam[1] + (cam[6] * u + cam[7] * v - cam[8]) * z
    off = np.abs((np.degrees(np.arctan2(y, x)) - math.degrees(math.atan2(cam[1], cam[0])) + 180) % 360 - 180); a, b = TURN['lamps']
    return ramp((t - a - (b - a) * np.floor(off / 2) * 2 / 48) / .35).astype(np.float32)


def load(path, W, H):
    import OpenEXR
    from warp import pack, rough, squeeze, mirror, trusty
    from landform import LAKE_Z, LOW_Z
    with OpenEXR.File(path + '.exr', separate_channels=True) as f:
        c = {k: v for part in f.parts for k, v in ((n, ch.pixels) for n, ch in part.channels.items())}
    pick = lambda e: next(v for k, v in c.items() if k.endswith(e))
    z = next(v for k, v in c.items() if 'Depth' in k or k.endswith('.Z')).astype(np.float32); m = json.load(open(path + '.json')); idx = next((v for k, v in c.items() if 'Object Index' in k or 'IndexOB' in k), z * 0)
    ids = np.rint(np.nan_to_num(idx)).astype(np.int32); ids[z > 1e6] = 0; cam = pack(m, m['w'], m['h']); soft = np.empty_like(z); rough(z, soft); jj, ii = np.nonzero(ids)
    glass = np.empty_like(z); mirror(np.where(np.isfinite(z), z, 1e9).astype(np.float32), cam, np.array([LAKE_Z - .01, LOW_Z - .01]), np.array([LAKE_Z + .01, LOW_Z + .01]), glass)
    from scipy.ndimage import binary_dilation
    wet = glass > 0; trust = np.empty_like(z); trusty(z, soft, trust); m1 = wet & binary_dilation(~wet, iterations=4); trust[m1] = np.minimum(trust[m1], .03)      # the rim of a shore is not a reflection, so trust other keys more there
    u = (2 * (ii + .5) / m['w'] - 1) * m['tan']; v = (1 - 2 * (jj + .5) / m['h']) * m['tan'] * m['h'] / m['w']
    pos = np.array(m['loc']) + np.stack([u, v, -np.ones_like(u)], -1) @ np.array(m['rot']).T * z[jj, ii][:, None].astype(float)
    x = np.stack([pick('Combined.' + k) for k in 'RGB'], -1).astype(np.float32)
    for j, i in np.argwhere(~np.isfinite(x).all(-1))[:20000]:         # not a number: take the pixels around it
        q = x[max(j - 2, 0):j + 3, max(i - 2, 0):i + 3].reshape(-1, 3); q = q[np.isfinite(q).all(1)]; x[j, i] = np.median(q, 0) if len(q) else 0
    x *= np.minimum(1, 60 / np.maximum(x.max(-1, keepdims=True), 60))    # the sun on water is beyond any screen
    return dict(soft=soft, trust=trust, glass=glass, rgb=squeeze(x), z=z, cam=cam, t=m['t'], ij=(jj, ii), pos=pos, ids=ids[jj, ii])


class Shot:
    def __init__(self, work, shot, scale, tag=''):
        from warp import Warper
        self.work, self.shot, self.scale, self.tag = work, shot, scale, tag; self.W, self.H = round(shots.W * scale), round(shots.H * scale)
        w, h = key_size(scale); self.warp = Warper(self.W, self.H, w, h); self.keys = {}; self.folk = folk(work); self.shades = shades(work, shot)

    def key(self, f):
        if f not in self.keys:
            if len(self.keys) > 5: del self.keys[min(self.keys)]
            p = spot(self.work, self.shot, f, self.scale, self.tag); self.keys[f] = self.shaded(load(p, self.W, self.H)) if os.path.exists(p + '.exr') else None
        return self.keys[f]

    def shaded(self, k):
        """Notes the runway in and around each aircraft's shadow, to be relit as the shadow moves on."""
        if not self.shades: return k
        h, w = k['z'].shape; c = k['cam']; free = (k['z'] < 900); free[k['ij']] = False; jj, ii = np.nonzero(free); u = (2 * (ii + .5) / w - 1) * c[12]; v = (1 - 2 * (jj + .5) / h) * c[12] * h / w
        pos = c[:3] + np.stack([u, v, -np.ones_like(u)], -1) @ c[3:12].reshape(3, 3).T * k['z'][jj, ii][:, None]; k['shade'] = []
        for s in self.shades:
            m = s.find(pos, k['t'], abs(s.actor['speed']) * 2 * self.shot['every'] / FPS + 4)
            if not m.any(): continue
            was = s.hidden(pos[m], k['t']); k['shade'].append((s, (jj[m], ii[m]), pos[m], was))
            if s.ratio is None and (was > .99).sum() > 1500 and (was < .01).sum() > 1500:
                from warp import expand
                x = expand(k['rgb'][jj[m], ii[m]]); s.ratio = np.median(x[was > .99], 0) / np.median(x[was < .01], 0); print('shadow keeps', np.round(s.ratio, 2), 'of the light')
        return k

    def relit(self, k, t):
        from blur import SHUTTER
        from warp import expand, squeeze
        todo = [x for x in k.get('shade', ()) if x[0].ratio is not None]
        if not todo: return k
        rgb, trust = k['rgb'].copy(), k['trust'].copy(); q = SHUTTER / 3
        for s, at, pos, was in todo:
            now = s.hidden(pos, (t - q, t, t + q)); m = np.abs(now - was) > .004; at = at[0][m], at[1][m]; rgb[at] = squeeze(expand(rgb[at]) * (1 + (s.ratio - 1) * now[m, None]) / (1 + (s.ratio - 1) * was[m, None])); e = (was[m] > .02) & (was[m] < .98); trust[at[0][e], at[1][e]] = .03
        return dict(k, rgb=rgb, trust=trust)

    def frame(self, f):
        """Linear light and depth for frame f (fractions allowed)."""
        import motion
        from blur import SHUTTER, camera_speed
        from warp import weights, pack, project
        n = step(self.shot, f); b = math.floor(f / n); p = f / n - b; t = f / FPS; cam = pack(shots.view(self.shot, t), self.W, self.H); use = []
        for i, w in enumerate(weights(p)):
            k = self.key((b + i - 1) * n)
            if k is not None and w > 1e-3: use.append((k, w, i in (1, 2) if p > 1e-6 else i == 1))
        moved = [motion.advance(k['pos'], k['ids'], k['t'], t, self.shot, self.folk) if len(k['ids']) else k['pos'] for k, _, _ in use]
        top = max(range(len(use)), key=lambda i: use[i][1]); k = use[top][0]; q = SHUTTER / 2; self.ends = [pack(shots.view(self.shot, t + s), self.W, self.H) for s in (-q, q)]; swept = None
        if len(k['ids']):
            x = [motion.advance(k['pos'], k['ids'], k['t'], t + s, self.shot, self.folk) for s in (-q, q)]; a, b = (project(p, c) for p, c in zip(x, self.ends)); swept = np.nan_to_num(b - a); swept[(np.abs(swept).max(1) > 400) | (x[0][:, 0] > 1e8) | (x[1][:, 0] > 1e8)] = 0
        rgb, z, left = self.warp.frame([self.relit(k, t) for k, _, _ in use], cam, [w for _, w, _ in use], [i for _, _, i in use], moved, swept, top)
        vel = np.empty((self.H, self.W, 2), np.float32); camera_speed(z, cam, *self.ends, vel)
        if self.warp.vel is not None: on = np.abs(self.warp.vel).max(-1) > 0; vel[on] = self.warp.vel[on]
        self.vel = vel; return rgb, z, left, cam, t

    def soften(self, x, z):
        from blur import smear
        out = np.empty_like(x); smear(x, np.minimum(z, 1e6), self.vel, 72 * self.scale, out); return out


def shades(work, shot):
    """The shadows of the shot's moving aircraft, in daylight."""
    p = work + '/planes.npz'
    if shot.get('dusk') or not shot.get('aircraft') or not os.path.exists(p): return []
    from landform import SUN_EL, SUN_AZ
    from motion import Shadow
    e, a = math.radians(SUN_EL), math.radians(SUN_AZ); sun = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)]); d = np.load(p)
    return [Shadow(d[n].astype(float), shot['aircraft'][n], sun) for n in sorted(shot['aircraft'])]


def folk(work):
    """The crowd's headings and speeds, saved by the render side (motion.save_folk) so both sides agree."""
    from motion import People
    p = work + '/folk.npz'
    if not os.path.exists(p): return None
    d = np.load(p); out = []
    for i in (0, 1):
        f = People.__new__(People); f.__dict__ = {k[1:]: d[k] for k in d if k[0] == str(i)}; out.append(f)
    return out


def grading(shot, t):
    g = shot['grade']; q = t / shot['secs']
    if 'dawn' in shot:                                            # opens in half light, then the sun comes up
        stops, secs = shot['dawn']; e = min(max(t / secs, 0), 1); g = (g[0] - stops * (1 - e * e * (3 - 2 * e)), *g[1:])
    if 'grade_in' in shot:
        e = min(max((q - .36) / .3, 0), 1); e = e * e * (3 - 2 * e); return (g[0] + (shot['grade_in'][0] - g[0]) * e, g[1], g[2]), e, shot['grade_in'][2]
    return g, 0., None


def encoder(out, W, H, crf=14):
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p', '-c:v', 'libx264', '-preset', 'medium', '-crf', str(crf),
                             '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-movflags', '+faststart', out], stdin=subprocess.PIPE)


def turning(sets, F, shot, f):
    """Day into dusk in linear light, each at its own exposure, then the lamps."""
    t = f / FPS; day, night = shot['grade'], shot['grade_to']; e = float(ramp((t - TURN['day'][0]) / (TURN['day'][1] - TURN['day'][0]))); x = 0.
    if e < 1:
        rgb, z, _, cam, _ = sets[0][0].frame(f); x = sets[0][0].soften(F.light(rgb, z, cam, t, day, 0.), z) * (2. ** day[0] * (1 - e))
    if e > 0:
        on = t >= TURN['lamps'][1] + .4; k = None if t <= TURN['lamps'][0] else sets[1][0].frame(f)
        S = sets[1][0] if on else sets[2][0]
        if on: rgb, z, _, cam, _ = k
        else:
            rgb, z, _, cam, _ = sets[2][0].frame(f)
            if k is not None: rgb = rgb + (k[0] - rgb) * lit(np.minimum(z, 2e4), cam, t)[..., None]
        x = x + S.soften(F.light(rgb, z, cam, t, night, 1.), z) * (2. ** night[0] * e)
    x = x.astype(np.float32); g = (0., 0., day[2]); im = F.show(x, g, f)
    return im if e == 0 else (im * (1 - e) + F.show(x, (0., 0., night[2]), f) * e + .5).astype(np.uint8)


def make(work, shot, out, scale, a, b, tag='', still=None):
    from finish import Finish
    S = Shot(work, shot, scale, tag); F = Finish(work); enc = encoder(out, S.W, S.H) if out else None; t0 = time.time(); holes = 0; worst = a
    if shot.get('dusk') == 'turn': sets = [(Shot(work, shot, scale, n), t0, t1) for n, _, t0, t1 in SETS]
    for f in range(a, b):
        if shot.get('dusk') == 'turn':
            im = turning(sets, F, shot, f)
            if still: from PIL import Image; Image.fromarray(im).save(f'{still}_{f:04d}.png')
            if enc: enc.stdin.write(im.tobytes())
            continue
        rgb, z, left, cam, t = S.frame(f); worst = f if left > holes else worst; holes = max(holes, left); g, e, look = grading(shot, t)
        x = S.soften(F.light(rgb, z, cam, t, g, float(shot.get('dusk') is True), shot.get('pale', False)), z); im = F.show(x, g, f)
        if e > 0: im = (im * (1 - e) + F.show(x, (g[0], g[1], look), f) * e + .5).astype(np.uint8)
        if still: from PIL import Image; Image.fromarray(im).save(f'{still}_{f:04d}.png')
        if enc: enc.stdin.write(im.tobytes())
    if enc: enc.stdin.close(); enc.wait()
    print(f"{shot['name']}: {b - a} frames, {(time.time() - t0) / max(b - a, 1):.1f}s each, at most {holes} pixels filled in (frame {worst})")


if __name__ == '__main__':
    mode, work, name = sys.argv[1:4]; shot = shots.BY[name]; shot = dict(shot, every=shot['every'] * int(os.environ.get('SPARSE', 1))); rest = sys.argv[4:]; out = rest.pop(0) if mode == 'make' else None
    scale = float(rest[0]) if rest else shot.get('scale', 1.); a, b = (int(rest[1]), int(rest[2])) if len(rest) > 2 else (0, shots.frames(shot))
    queue(work, shot, scale, a, b) if mode == 'jobs' else make(work, shot, out, scale, a, b)
