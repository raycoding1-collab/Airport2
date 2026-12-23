"""The soundtrack, made from nothing but noise and sine waves: water, wind, aircraft, a train and a slow score.

Usage: python sound.py OUT.wav EDIT.json     EDIT.json lists [shot name, start, length] in film seconds
"""
import json, sys
import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

SR = 48000
rng = np.random.default_rng(12)


def noise(n, tilt=0.):
    """Stereo noise, tilt in powers of frequency: -.5 is pink, -1 is brown."""
    f = np.fft.rfftfreq(n, 1 / SR); f[0] = f[1]; out = []
    for _ in range(2):
        x = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * (f / 1000) ** tilt, n); out.append(x / x.std())
    return np.array(out)


def band(x, lo, hi, order=2): return sosfilt(butter(order, [lo, min(hi, SR * .49)], 'band', fs=SR, output='sos'), x)
def low(x, f, order=2): return sosfilt(butter(order, f, 'low', fs=SR, output='sos'), x)
def ease(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def slow(n, rate, lo=0., hi=1.):
    """A smooth random curve that changes about rate times a second."""
    k = max(int(n / SR * rate) + 4, 4); c = rng.random(k); x = np.linspace(0, k - 1.001, n); i = x.astype(int); f = ease(x - i); return lo + (hi - lo) * (c[i] * (1 - f) + c[np.minimum(i + 1, k - 1)] * f)


def room(secs, bright=5000., pre=.02):
    n = int(secs * 1.5 * SR); t = np.arange(n) / SR; x = noise(n) * np.exp(-6.9 * t / secs); x = low(x, bright); x = np.concatenate([np.zeros((2, int(pre * SR))), x], 1); return x / np.sqrt((x ** 2).sum(1, keepdims=True))


def wet(x, ir, mix): return x * (1 - mix) + np.stack([fftconvolve(x[c], ir[c])[:x.shape[1]] for c in (0, 1)]) * mix


def falls(n, size):
    """Falling water. size 0 is a curtain close by, 1 is a dam heard across a gorge."""
    x = noise(n, -.5); body = band(x, 60, 700) * (.5 + .8 * size); hiss = band(noise(n), 1800, 9000) * (.30 - .20 * size); drops = band(noise(n), 700, 3200) * slow(n, 14, .25, 1.) * (.42 - .15 * size)
    return (body + hiss + drops) * slow(n, .7, .8, 1.) + low(noise(n, -1.), 90) * .5 * size


def wind(n): return sum(band(noise(n, -.4), f, f * 2.1, 1) * slow(n, .35, 0, 1.) for f in (160, 320, 610)) * .5


def pad(freqs, n, bright=1.):
    """A warm held chord: detuned partials that drift, brightest as it swells."""
    t = np.arange(n) / SR; out = np.zeros((2, n)); swell = np.sin(np.pi * np.clip(t / (n / SR), 0, 1)) ** .6
    for f in freqs:
        for k in range(1, 9):
            if f * k > 6000: break
            for side in (0, 1):
                for d in (-.0021, .0017):
                    ph = rng.uniform(0, 6.28); w = 2 * np.pi * f * k * (1 + d * (1 + .3 * side)); out[side] += np.sin(w * t + ph + .7 * np.sin(2 * np.pi * rng.uniform(.07, .19) * t + ph)) * k ** (-1.75 + .25 * bright) * (swell ** (1 + .35 * (k - 1))) * (110 / f) ** .3
    return out / max(len(freqs), 1)


def bell(f, n, soft=1.):
    """A struck, glassy note."""
    t = np.arange(n) / SR; a = 1 - np.exp(-t / .006); return a * sum(np.sin(2 * np.pi * f * m * t + rng.uniform(0, 6)) * g * np.exp(-t / d) for m, g, d in ((1, 1, 2.8 * soft), (2.0, .32, 1.7), (3.01, .13, .9), (5.4, .05, .35)))


def put(mix, x, at, gain=1.):
    i = int(at * SR); j = max(-i, 0); k = min(x.shape[-1], mix.shape[1] - i)
    if k > j: mix[:, i + j:i + k] += x[..., j:k] * gain


def fly(secs, at, near, f0=95.):
    """An aircraft passing: roar that swells, falls in pitch and moves across."""
    n = int(secs * SR); t = np.arange(n) / SR; u = (t - at) * 66.; d = np.sqrt(near ** 2 + u ** 2); g = (near / d) ** 1.3; dop = 1 / (1 + 66. / 340 * u / d); ph = 2 * np.pi * np.cumsum(f0 * dop) / SR
    roar = band(noise(n, -.5), 90, 1500); air = band(noise(n), 1500, 6000) * .25 * g; whine = sum(np.sin(ph * k * 7.3) / k for k in (1, 2, 3)) * .05; pan = np.clip(.5 + .5 * u / d, 0, 1)
    x = (roar + air + whine) * g; return np.stack([x[0] * np.sqrt(1 - .75 * pan), x[1] * np.sqrt(.25 + .75 * pan)])


def glide(secs, swell):
    """A maglev train: a hum with rushing air."""
    n = int(secs * SR); t = np.arange(n) / SR; g = np.interp(t / secs, *swell); hum = sum(np.sin(2 * np.pi * f * t * (1 + .004 * np.sin(t))) * a for f, a in ((82, .5), (164.5, .35), (329, .16), (741, .05))); return (np.stack([hum, hum]) * .35 + band(noise(n, -.3), 250, 2600) * .7) * g


def score(total, cuts):
    """Slow chords in D: open and wide outside, warmer in the hall, resolved at dusk. A bell marks each new place."""
    mix = np.zeros((2, int(total * SR))); D = 73.416; r = lambda k: D * 2 ** (k / 12)
    chords = [(0, 7, 14, 24), (0, 7, 16, 23), (-4, 8, 15, 20), (-2, 10, 14, 22), (0, 7, 14, 26), (5, 12, 16, 21), (-4, 8, 12, 19), (-2, 10, 17, 22), (3, 10, 15, 22), (5, 12, 17, 21), (0, 7, 16, 21), (0, 7, 14, 28)]
    lines = [26, 28, 27, 22, 33, 28, 27, 34, 31, 29, 28, 26]
    for i, (name, at, long) in enumerate(cuts):
        c = chords[i % 12]; n = int((long + 4.5) * SR); lift = .4 + .6 * min(i / 6, 1)
        put(mix, pad([r(k + 12) for k in c], n, lift), at - 1.6, .15 + .03 * lift); put(mix, pad([r(c[0])], n, .2), at - 1.6, .055); put(mix, pad([r(c[0] - 12)], n, .1), at - 1.6, .035)
        put(mix, pad([r(c[1] + 24), r(c[2] + 24), r(c[3] + 24)], n, 1.), at - 1.2, .055 + .03 * lift)
        for j, (dt, k) in enumerate(((.0, lines[i % 12]), (long * .36, c[3] + 12), (long * .68, c[2] + 24))): put(mix, np.stack([bell(r(k), int(5 * SR))] * 2) * np.array([[1 - .25 * (j % 2)], [.75 + .25 * (j % 2)]]), at + dt, .075 if j else .105)
    return mix


def main(out, edit):
    cuts = json.load(open(edit)); total = max(a + l for _, a, l in cuts); N = int(total * SR); at = {n: (a, l) for n, a, l in cuts}; fx = np.zeros((2, N)); gorge = room(3.8, 3500); hall = room(4.6, 5200, .035)
    level = dict(gorge=(.55, 1.), falls=(1.15, .55), train=(.45, .9), ring=(.22, 1.), gates=(.16, .5), canyon=(.52, .15), halo=(.40, .3), dive=(.95, .1), hall=(.62, .0), concourse=(.18, .0), night=(.36, 1.), dusk=(.20, .7))
    for name, a, l in cuts:                                          # each place has its own water, crossfaded over the cut
        g, size = level.get(name, (.3, .5)); n = int((l + 1.2) * SR); t = np.arange(n) / SR; env = ease(t / .6) * ease((l + 1.2 - t) / .6); x = falls(n, size)
        if name == 'dive': env = env * (.35 + 1.0 * ease((t - .5) / (l * .6)))
        if name == 'gorge': env = env * (.35 + .65 * ease(t / l))
        x = wet(x, hall if name in ('hall', 'concourse') else gorge, .45 if name in ('hall', 'concourse') else .22); put(fx, x * env, a - .6, g * .105)
        if name not in ('hall', 'concourse'): put(fx, wind(n) * env, a - .6, .05 if name != 'dive' else .11)
    if 'ring' in at: put(fx, wet(fly(at['ring'][1] + 2.5, 1.5, 110), gorge, .3), at['ring'][0] - .5, .20)
    if 'train' in at: put(fx, wet(glide(at['train'][1] + 1.6, ([0, .25, .6, 1], [0, 1, .7, 0])), gorge, .3), at['train'][0] - .6, .10)
    music = wet(score(total, cuts), room(5.5, 4200, .03), .5); x = fx + music * 1.25; t = np.arange(N) / SR; x *= ease(t / 1.8) * ease((total - t) / 3.0)
    x = sosfilt(butter(2, 28, 'high', fs=SR, output='sos'), x); x /= np.sqrt((x ** 2).mean()) / 10 ** (-16.5 / 20); x = np.tanh(x * 1.05) / 1.05; x *= min(1., .89 / np.abs(x).max())
    from scipy.io import wavfile
    wavfile.write(out, SR, (x.T * 32767).astype(np.int16)); print(f'{total:.1f}s, peak {np.abs(x).max():.2f}, level {20 * np.log10(np.sqrt((x ** 2).mean())):.1f} dB')


if __name__ == '__main__': main(*sys.argv[1:3])
