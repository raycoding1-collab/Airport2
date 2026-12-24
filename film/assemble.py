"""Joins the finished shots, lays on titles and sound, and encodes the film.

Usage: python assemble.py WORKDIR OUT.mp4 [WIDTH] [CRF]        shots are WORKDIR/shots/NAME.mp4
"""
import json, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 'src')]
import shots
from shots import FPS

MELT = {'gorge': .5, 'dive': .35, 'concourse': 1.0, 'night': 1.0}       # shots that dissolve into the next, seconds
IN, OUT = 1.6, 2.6                                                 # fade from and to black
CARDS = [                                                          # shot, from, to (seconds into the shot), kind, lines
    ('gorge', 1.5, 5.6, 'title', ('CLOUDWATER', '云水', 'An airport on the crest of a circular dam')),
    ('falls', .7, 4.3, 'fact', ('The lake is a battery', 'When the falls run, the airport is supplying power')),
    ('ring', .7, 5.2, 'fact', ('A 9.4 km runway in one banked ring', 'Aircraft touch down at the point that faces the wind')),
    ('canyon', .7, 4.9, 'fact', ('About 26,300 roof tiles', 'Solar, glass, pearl and planted, set like seeds in a sunflower')),
    ('halo', .9, 5.6, 'fact', ('The Halo', 'A ring of gardens above a 141 m veil of water')),
    ('hall', 1.0, 5.6, 'fact', ('The same water falls through the hall', '57 m, through an opening 34 m wide')),
    ('concourse', .5, 4.0, 'fact', ('A stream runs down every arm', 'Six garden arms lead to the gates')),
    ('night', 3.4, 7.2, 'fact', ('180 arches light the dam', 'after dark')),
    ('dusk', 3.2, 8.0, 'end', ('CLOUDWATER', '云水', 'A design concept, modelled and rendered in 3D')),
]


def font(name, size):
    p = {'cap': 'Montserrat-Light', 'fact': 'Montserrat-Regular', 'sub': 'Montserrat-Light', 'han': 'NotoSerifCJK-Light'}[name]
    path = subprocess.run(['fc-list'], capture_output=True, text=True).stdout; f = next(l.split(':')[0] for l in path.splitlines() if f'/{p}.' in l)
    return ImageFont.truetype(f, size, index=2 if name == 'han' else 0)       # index 2 is Simplified Chinese


def spaced(d, xy, text, f, gap, fill, centre=False):
    w = sum(f.getlength(c) for c in text) + gap * (len(text) - 1); x, y = xy; x -= w / 2 if centre else 0
    for c in text: d.text((x, y), c, font=f, fill=fill, anchor='ls'); x += f.getlength(c) + gap
    return w


def card(kind, lines, W, H):
    """White lettering with a soft shadow, as premultiplied colour and coverage."""
    u = W / 2560; im = Image.new('L', (W, H), 0); d = ImageDraw.Draw(im); dim = 0.
    if kind in ('title', 'end'):                                      # the last one stands above the Halo, against the peaks
        a, b, c, k = (.43, .555, .635, 1.) if kind == 'title' else (.105, .195, .25, .78); u *= k
        spaced(d, (W / 2, H * a), lines[1], font('han', round(104 * u)), 44 * u, 235, True); spaced(d, (W / 2, H * b), lines[0], font('cap', round(112 * u)), 50 * u, 255, True)
        spaced(d, (W / 2, H * c), lines[2], font('fact', round(42 * u)), 3 * u, 250, True)
    else:
        x, y = 128 * u, H - 164 * u; d.rectangle([x, y - 46 * u, x + 3 * u, y + 74 * u], fill=235)
        w = max(spaced(d, (x + 30 * u, y), lines[0], font('fact', round(54 * u)), 1.2 * u, 255), spaced(d, (x + 30 * u, y + 66 * u), lines[1], font('fact', round(38 * u)), .8 * u, 245))
        pool = Image.new('L', (W, H), 0); ImageDraw.Draw(pool).rounded_rectangle([x - 70 * u, y - 80 * u, x + w + 80 * u, y + 110 * u], 60 * u, fill=255); dim = np.asarray(pool.filter(ImageFilter.GaussianBlur(62 * u)), np.float32) / 255 * .60      # a soft pool of shade, for bright roofs
    a = np.asarray(im, np.float32) / 255; s = np.asarray(im.filter(ImageFilter.GaussianBlur(26 * u)), np.float32) / 255 * 1.5 + np.asarray(im.filter(ImageFilter.GaussianBlur(5 * u)), np.float32) / 255 * .55
    return a, 1 - (1 - np.clip(s, 0, {'title': .66, 'end': .7}.get(kind, .58))) * (1 - dim)


def ease(x): x = min(max(x, 0.), 1.); return x * x * (3 - 2 * x)


def timeline(names):
    """Start of every shot on the film's clock, in frames, allowing for dissolves."""
    at, out = 0, {}
    for n in names: k = shots.frames(shots.BY[n]); out[n] = (at, k, round(MELT.get(n, 0) * FPS) if n != names[-1] else 0); at += k - out[n][2]
    return out, at


class Reel:
    def __init__(self, path, W, H): self.n = W * H * 3; self.s = H, W, 3; self.p = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-i', path, '-vf', f'scale={W}:{H}:flags=lanczos:in_color_matrix=bt709', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    def next(self): b = self.p.stdout.read(self.n); return np.frombuffer(b, np.uint8).reshape(self.s).astype(np.float32) if len(b) == self.n else None


def main(work, out, W=2560, crf=18):
    H = W * shots.H // shots.W; names = [s['name'] for s in shots.SHOTS if os.path.exists(f"{work}/shots/{s['name']}.mp4")]; line, total = timeline(names)
    json.dump([[n, a / FPS, k / FPS] for n, (a, k, _) in line.items()], open(work + '/cut.json', 'w')); wav = work + '/film.wav'
    subprocess.run([sys.executable, HERE + '/sound.py', wav, work + '/cut.json'], check=True)
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-i', wav, '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p', '-c:v', 'libx264', '-preset', 'slow', '-crf', str(crf), '-profile:v', 'high',
                            '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-c:a', 'aac', '-b:a', '256k', '-shortest', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    cards = [((line[n][0] + a * FPS), (line[n][0] + b * FPS), *card(k, t, W, H)) for n, a, b, k, t in CARDS if n in line]; reels, last = {}, {}
    for f in range(total):
        x = None
        for n in names:
            a, k, m = line[n]
            if not a <= f < a + k: continue
            if n not in reels: reels[n] = Reel(f'{work}/shots/{n}.mp4', W, H)
            y = reels[n].next(); y = last[n] if y is None else y; last[n] = y; before = names.index(n) and line[names[names.index(n) - 1]][2]
            x = y if x is None else x + (y - x) * ease((f - a + 1) / (before + 1))
        for a, b, ink, shade in cards:
            o = ease((f - a) / (.8 * FPS)) * ease((b - f) / (.7 * FPS))
            if o > 0: x = x * (1 - shade * o * .85)[..., None]; x += (250 - x) * (ink * o)[..., None]
        x = x * ease((f + 1) / (IN * FPS)) * ease((total - f) / (OUT * FPS)); enc.stdin.write((x + .5).clip(0, 255).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait(); print(f'{total / FPS:.1f}s, {len(names)} shots, {os.path.getsize(out) / 1e6:.1f} MB')


if __name__ == '__main__': main(sys.argv[1], sys.argv[2], *(int(v) for v in sys.argv[3:]))
