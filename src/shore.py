"""The lake promenade: a stone path on the bank between the lake and the first terrace.

Usage: python shore.py IN.blend OUT.blend
"""
import math, os, sys, time
import numpy as np
from scipy.ndimage import gaussian_filter1d
from airside import merge, ribbon
from landform import LAKE_Z, R_RING, add_mesh, exit_curve, principled, terrace
from terminal import ARMS

TOP, WIDE = LAKE_Z + 1.5, 6.0


def shoreline(n=3600):
    """Radius where the ground rises out of the lake, for n angles, and where taxiways leave it free."""
    a = np.arange(n) / n * 2 * math.pi; r = np.arange(820, 1080, .5)
    aa, rr = np.meshgrid(a, r, indexing='ij'); z, _ = terrace(rr * np.cos(aa), rr * np.sin(aa))
    under = z < LAKE_Z - .1; last = under.shape[1] - 1 - np.argmax(under[:, ::-1], 1)          # outermost flooded point near the shore
    first = np.argmax(~under & (r > 830), 1)
    c = gaussian_filter1d(r[np.where(under.any(1), np.minimum(first, last + 1), 0)], 6, mode='wrap')
    p = np.stack([c * np.cos(a), c * np.sin(a)], -1)
    path = np.concatenate([exit_curve(k)[0] for k in range(ARMS)])
    from scipy.spatial import cKDTree
    return a, c, cKDTree(path).query(p)[0] > 27


def build_parts():
    g = np.random.default_rng(160); a, c, free = shoreline(); at = lambda r, i: np.stack([r * np.cos(a[i]), r * np.sin(a[i])], -1)
    deck, edge, lamps, trees, folk = [], [], [], [], []
    start = int(np.argmin(free)); order = (np.arange(len(a)) + start) % len(a); cut = np.flatnonzero(np.diff(free[order].astype(int))) + 1
    ring = np.linspace(0, 2 * math.pi, 9)
    for part in np.split(order, cut):
        if len(part) < 12 or not free[part[0]]: continue
        r = c[part]; h = WIDE / 2
        deck.append(ribbon(at(r - h, part), at(r + h, part), TOP, LAKE_Z - 2.5))
        for s in (-1, 1): edge.append(ribbon(at(r + s * h - .22, part), at(r + s * h + .22, part), TOP + .42, TOP - .1))
        for i in part[8:-8:14]:                                 # lamps on the lake side, trees behind
            q = at(c[i] - h + .8, i); lamps.append(ribbon(q + .30 * np.stack([np.cos(ring), np.sin(ring)], -1), q + .02 * np.stack([np.cos(ring), np.sin(ring)], -1), TOP + .75, TOP))
        for i in part[4:-4:7]:
            trees.append([*at(c[i] + h + 1.6 + g.uniform(0, 1.5), i), LAKE_Z + .4])
        for i in g.choice(part[4:-4], max(1, len(part) // 9)):
            folk.append([*at(c[i] + g.uniform(-2, 2), i), TOP])
    return merge(deck), merge(edge), merge(lamps), np.array(trees), np.array(folk)


def build():
    import bpy
    from hall import garden
    from nature import instance
    deck, edge, lamps, trees, folk = build_parts(); mat = bpy.data.materials; g = np.random.default_rng(161); n = len(folk)
    add_mesh('Promenade', *deck, principled('Promenade stone', (.50, .46, .39), .6)[0], False); add_mesh('Promenade edge', *edge, mat['Crest'] if 'Crest' in mat else mat['Terrace stone'], False)
    add_mesh('Promenade lamps', *lamps, principled('Promenade lamp', (1, .8, .55), .5, Emission_Color=(1, .66, .34, 1), Emission_Strength=26.0)[0], False)
    garden(trees, 'Promenade trees', .34, .62, False); instance('Promenade people', folk, g.integers(0, 14, n), g.uniform(.92, 1.07, n), g.uniform(0, 6.28, n), bpy.data.collections['People'])
    return len(trees), n


if __name__ == '__main__':
    import bpy
    t = time.time(); bpy.ops.wm.open_mainfile(filepath=os.path.abspath(sys.argv[1]))
    n, m = build(); bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(sys.argv[2]), compress=False)
    print(f'shore: promenade with {n} trees and {m} people, {time.time() - t:.1f}s')
