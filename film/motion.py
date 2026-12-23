"""What moves in the film, and exactly how. Blender uses pose(); the frame builder uses advance() to carry pixels along.

Water falls freely, so it speeds up and its strands stretch. Walkers move at the speed their stride implies.
Aircraft circle the centre at constant radius, so they keep the banked runway's height and roll.
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from landform import LAKE_Z, LOW_Z, R_RING, RING_Z, W_RING, ring_profile
from dam import bridge_path

# falls: drop height, extra head at the lip, effective gravity (m, m, m/s2), top height
FALLS = {1: ('Dam water', 85., 12., 7.0), 2: ('Hall water', 57., 6., 9.0), 3: ('Arm water', 21., 3., 9.8)}
SLIDE = {'Veil water': 14.0, 'Funnel sheet': 6.0}                # water guided by cables and glass keeps a steady speed
RIPPLE = {'Lake water': .16, 'River water': .13, 'Paddy water': .10}
CYCLE = 1.05                                                      # seconds for two steps
HALL_TOP = 38.5


def fall(v, dt, kind):
    """Distance fallen by water that was v metres down, dt seconds later."""
    _, _, head, g = FALLS[kind]; tau = np.sqrt(2 * np.maximum(v + head, .01) / g) + dt
    return .5 * g * np.maximum(tau, 0) ** 2 - head


def reach(v):
    """How far a dam fall has arced out from the wall after falling v metres."""
    return 27 * np.clip(v / 84., 1e-4, 1) ** (.62 / 1.25) + 12 * np.clip(v / 97. + .3, 0, 1) ** 1.7


# trains: start along the viaduct, side, speed (negative is towards the dam)
TRAINS = [dict(start=260, v=-42.), dict(start=1500, v=46.)]
_c = bridge_path(); _s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(_c, axis=0), axis=1))]
_far = np.concatenate([_c[:1] + (_c[:1] - _c[1:2]) / np.linalg.norm(_c[1] - _c[0]) * 400, _c, _c[-1:] + (_c[-1:] - _c[-2:-1]) / np.linalg.norm(_c[-1] - _c[-2]) * 400]); _sf = np.r_[-400, _s, _s[-1] + 400]


def rail(s):
    """Point and direction on the viaduct s metres from the dam; negative s is inside it."""
    s = np.asarray(s, float); p = np.stack([np.interp(s, _sf, _far[:, k]) for k in (0, 1)], -1); q = np.stack([np.interp(s + 2, _sf, _far[:, k]) for k in (0, 1)], -1)
    d = q - p; return p, d / np.linalg.norm(d, axis=-1, keepdims=True)


def along(xy):
    """Inverse of rail(): distance along the viaduct and offset to its side."""
    from scipy.spatial import cKDTree
    s = np.linspace(-400, _s[-1], 8000); p, d = rail(s); i = cKDTree(p).query(xy)[1]; e = xy - p[i]
    return s[i] + (e * d[i]).sum(-1), e[:, 1] * d[i, 0] - e[:, 0] * d[i, 1]


def spin(w, t):
    a = w * t; c, n = math.cos(a), math.sin(a); m = np.eye(4); m[0, :2] = c, -n; m[1, :2] = n, c; return m


def flight(actor, t):
    """Extra transform of a moving aircraft at time t: round the centre, plus an optional climb."""
    m = spin(actor['speed'] / actor['radius'], t - actor.get('t0', 0.)); c = actor.get('climb', 0.) * (t - actor.get('since', 0.)); f = actor.get('floor')
    if f is not None: c = f + 1.5 * math.log1p(math.exp(min((c - f) / 1.5, 60)))      # flares and settles on the runway
    m[2, 3] = c; return m


# people ------------------------------------------------------------------------------------------------------
def strides(k):
    g = np.random.default_rng(100 + k); return g.uniform(.04, .30)


def walker(k): return strides(k) > .13


def pace(k): return 4 * strides(k) / CYCLE if walker(k) else 0.


def legs_at(k, t):
    """Both legs and shoes of figure k at time t, in the order figure() builds them."""
    from life import body
    st = strides(k); q = (100 + k) * 1.7; legs, shoes, sway = [], [], []
    for s, s2 in ((-1, 1), (1, -1)):
        f = (t / CYCLE + k * .37 + (0 if s2 > 0 else .5)) % 1.
        if f < .5: y, lift, knee = st * (1 - 4 * f), 0., 0.          # on the ground, moving back at walking pace
        else:
            u = (f - .5) * 2; e = u * u * (3 - 2 * u); y, lift, knee = st * (2 * e - 1), .09 * math.sin(math.pi * u) ** 1.2, .11 * math.sin(math.pi * u)
        legs.append(body([(s * .085, y - .02, .07 + lift, .052, .060), (s * .088, y * .86, .24 + lift, .056, .066), (s * .092, y * .48 + .025 + knee, .50 + lift * .4, .062, .070), (s * .086, y * .20 + .01 + knee * .4, .74, .076, .084), (s * .066, 0, .90, .080, .092), (s * .05, 0, .99, .05, .06)], 14, 4, .035, q)[0])
        shoes.append(body([(s * .087, y + .035, .004 + lift, .046, .125), (s * .087, y + .035, .035 + lift, .050, .130), (s * .087, y + .015, .075 + lift, .044, .095), (s * .086, y - .02, .115 + lift, .036, .048)], 14, 3)[0])
        sway.append(y / max(st, .01))
    return legs, shoes, sway


class People:
    """Reads the crowd once, gives walkers a sensible heading, and moves them."""
    def __init__(self, pos, kind, turn, size):
        from terminal import arm_angle, ARMS, R_HUB
        self.p, self.k, self.turn = pos.astype(float), kind, turn.astype(float).copy(); r, a = np.hypot(pos[:, 0], pos[:, 1]), np.arctan2(pos[:, 1], pos[:, 0])
        g = np.random.default_rng(5); n = len(pos); self.speed = np.array([pace(j) for j in range(14)])[kind] * size; self.w = np.zeros(n); flip = g.random(n) < .5
        ring = ((r > 26) & (r < 32) & (pos[:, 2] > 15)) | (pos[:, 2] > 200)
        step = 2 * math.pi / ARMS; e = .5; ax = lambda q: arm_angle(q) + np.round((a - arm_angle(r)) / step) * step
        d = np.stack([(r + e) * np.cos(ax(r + e)) - r * np.cos(ax(r)), (r + e) * np.sin(ax(r + e)) - r * np.sin(ax(r))], -1)
        h = np.where(r < R_HUB, a, np.arctan2(d[:, 1], d[:, 0])) + np.where(flip, math.pi, 0) + g.normal(0, .16, n)
        h = np.where(ring, a + np.where(flip, 1, -1) * math.pi / 2, h); go = self.speed > 0; self.turn[go] = h[go] - math.pi / 2     # figures face +Y
        self.w = np.where(ring & go, np.where(flip, 1, -1) * self.speed / np.maximum(r, 1), 0.); self.dir = np.stack([np.cos(h), np.sin(h)], -1) * (self.speed * go * ~ring)[:, None]
        self.r, self.a = r, a

    def at(self, t):
        p = self.p.copy(); p[:, :2] += self.dir * t; on = self.w != 0; a = self.a[on] + self.w[on] * t
        p[on, 0], p[on, 1] = self.r[on] * np.cos(a), self.r[on] * np.sin(a); turn = self.turn.copy(); turn[on] += self.w[on] * t
        return p, turn


# the Blender side --------------------------------------------------------------------------------------------
_state = {}


def setup():
    """Once per session: tag what moves, and rewire the water so time drives it."""
    import bpy
    for o in bpy.data.objects: o.pass_index = 0
    for n, k in (('Dam falls', 1), ('Waterfall', 2), ('Spray', 2), ('Arm falls', 3), ('Maglev trains', 5), ('Train windows', 5)): bpy.data.objects[n].pass_index = k
    for k in range(14): bpy.data.objects[f'P{k:02d}'].pass_index = 4
    vl = bpy.context.view_layer; vl.use_pass_object_index = True; vl.pass_alpha_threshold = 0.; knobs = {}
    for name, length, head, g in FALLS.values():                      # texture coordinate = time of fall, scaled to metres
        t = bpy.data.materials[name].node_tree; N, L = t.nodes.new, t.links.new; uv = next(n for n in t.nodes if n.type == 'UVMAP')
        a, b = (math.sqrt(2 * v / g) for v in (head, head + length)); c = length / (b - a)
        def m(op, x, y):
            n = N('ShaderNodeMath'); n.operation = op; L(x, n.inputs[0]); n.inputs[1].default_value = y; return n.outputs[0]
        sep, com = N('ShaderNodeSeparateXYZ'), N('ShaderNodeCombineXYZ'); maps = [l.to_node for l in t.links if l.from_node == uv]; L(uv.outputs[0], sep.inputs[0])
        L(sep.outputs[0], com.inputs[0]); L(m('SUBTRACT', m('MULTIPLY', m('SQRT', m('MULTIPLY', m('ADD', sep.outputs[1], head), 2 / g), 0), c), a * c), com.inputs[1])
        for q in maps: L(com.outputs[0], q.inputs[0])
        knobs[name] = (maps, c)
    for name, v in SLIDE.items(): knobs[name] = ([n for n in bpy.data.materials[name].node_tree.nodes if n.type == 'MAPPING'], v)
    for name in RIPPLE:
        n = next(n for n in bpy.data.materials[name].node_tree.nodes if n.type == 'TEX_NOISE'); n.noise_dimensions = '4D'; knobs[name] = n
    _state['knobs'] = knobs; crowd = []
    for n in ('Crowd', 'Promenade people'):
        me = bpy.data.objects[n].data; c = len(me.vertices); get = lambda a, f, d, w=1: (lambda b: (me.attributes[a].data.foreach_get(f, b), b.reshape(-1, w) if w > 1 else b)[1])(np.empty(c * w, d))
        crowd.append((me, People(get('position', 'vector', np.float32, 3), get('kind', 'value', np.int32), get('turn', 'value', np.float32), get('size', 'value', np.float32))))
    _state['crowd'] = crowd; tr = []
    for n in ('Maglev trains', 'Train windows'):
        me = bpy.data.objects[n].data; v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3); s, o = along(v[:, :2]); tr.append((me, v, s, o))
    _state['trains'] = tr; me = bpy.data.objects['Spray'].data; v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', v); _state['spray'] = (me, v.reshape(-1, 3))
    _state['home'] = {o.name: o.matrix_world.copy() for o in bpy.data.objects if o.name.startswith(('Airliner', 'Blended'))}; _state['pose'] = None


def save_folk(work):
    if not _state: setup()
    np.savez(work + '/folk.npz', **{f'{i}{k}': v for i, (_, f) in enumerate(_state['crowd']) for k, v in f.__dict__.items()})


def save_planes(work, home=None):
    """Triangles of every aircraft that moves in the film, where it is parked, for carrying its shadow."""
    import bpy, shots
    home = home or _state['home']; out = {}
    for n in sorted({n for s in shots.SHOTS for n in s.get('aircraft', {})}):
        me = bpy.data.objects[n].data; v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', v); m = np.array(home[n]); me.calc_loop_triangles(); f = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get('vertices', f)
        out[n] = (v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])[f].reshape(-1, 3, 3).astype(np.float32)
    np.savez_compressed(work + '/planes.npz', **out)


def pose(t, shot=None, people=True):
    """Put every moving thing where it is t seconds into the shot."""
    import bpy
    from mathutils import Matrix
    if not _state: setup()
    for name, k in _state['knobs'].items():
        if name in RIPPLE: k.inputs['W'].default_value = 3 + RIPPLE[name] * t; continue
        for i, m in enumerate(k[0]):                                   # the two layers of strands slip past each other
            m.inputs['Location'].default_value[1] = -(k[1] * t * (1. if i == 0 else .86) + 1000) * m.inputs['Scale'].default_value[1]
    for me, v, s, o in _state['trains']:
        s = s + np.where(s < 900, TRAINS[0]['v'], TRAINS[1]['v']) * t; p, d = rail(s); w = v.copy(); w[:, 0], w[:, 1] = p[:, 0] - d[:, 1] * o, p[:, 1] + d[:, 0] * o
        me.vertices.foreach_set('co', w.ravel()); me.update()
    me, v = _state['spray']; q = v.reshape(-1, 8, 3).copy(); top = q[:, :, 2].max(1); lo, hi = -18., 34.
    age = lambda z: np.sqrt(2 * (HALL_TOP - z + 6) / 9.0); a0, a1 = age(hi), age(lo); a = a0 + (age(top) - a0 + t) % (a1 - a0); q[:, :, 2] += (HALL_TOP + 6 - 4.5 * a * a - top)[:, None]
    me.vertices.foreach_set('co', q.ravel()); me.update()
    actors = (shot or {}).get('aircraft', {})
    for name, home in _state['home'].items():
        want = Matrix(flight(actors[name], t)) @ home if name in actors else home; ob = bpy.data.objects[name]
        if ob.matrix_world != want: ob.matrix_world = want
        ob.pass_index = 10 + sorted(actors).index(name) if name in actors else 0
    if people:
        mid = (shot or {}).get('mid', 0.)
        for me, folk in _state['crowd']:
            p, turn = folk.at(t - mid)
            if (shot or {}).get('clear'):                          # nobody walks right past the lens
                if 'near' not in _state or _state['near'][0] != shot['name']: import shots; _state['near'] = (shot['name'], np.array([shots.view(shot, q)['loc'] for q in np.linspace(0, shot['secs'], 30)]), {})
                _, eye, hide = _state['near']
                if me.name not in hide: hide[me.name] = np.any([(np.linalg.norm(folk.at(q - mid)[0] - e, axis=1) < shot['clear']) for q, e in zip(np.linspace(0, shot['secs'], 30), eye)], 0)
                p[hide[me.name], 2] = -400
            me.attributes['position'].data.foreach_set('vector', p.astype(np.float32).ravel()); me.attributes['turn'].data.foreach_set('value', turn.astype(np.float32)); me.update()
        for k in range(14):
            if not walker(k): continue
            me = bpy.data.objects[f'P{k:02d}'].data; v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3)
            legs, shoes, _ = legs_at(k, t); slots = leg_slots(k, len(v))
            for new, (old, at) in zip(legs + shoes, slots): v[at:at + len(new)] = new
            me.vertices.foreach_set('co', v.ravel()); me.update()


_slots = {}


def leg_slots(k, n):
    """Where the two legs and two shoes sit in figure k's vertex list."""
    if k not in _slots:
        from life import figure
        parts = figure(100 + k); at, out = 0, []; order = [(p, i, j) for i, grp in enumerate(parts) for j, p in enumerate(grp)]
        for (v, f), i, j in order:
            if i == 0 or (i == 4 and j < 2): out.append((v, at))
            at += len(v)
        if at != n: raise RuntimeError(f'P{k:02d}: expected {at} vertices, found {n}')
        _slots[k] = out
    return _slots[k]


# the frame builder's side ------------------------------------------------------------------------------------
class Shadow:
    """The shadow an aircraft casts on the runway. Key frames hold it where it was, so the runway is relit for the new moment."""
    CELL, SOFT = .25, .45                                         # metres: raster size, and half-width of the soft edge

    def __init__(self, tris, actor, sun):
        big = np.linalg.norm(tris - np.roll(tris, 1, 1), axis=2).max(1) > .8; self.tris, self.dots = tris[big], np.unique(np.round(tris[~big].reshape(-1, 3), 1), axis=0)      # small ones are drawn as dots
        self.actor, self.lean, self.kept, self.ratio = actor, sun[:2] / sun[2], {}, None

    def flat(self, p): return p[:, :2] - self.lean * p[:, 2:3]    # slid along the sunlight to height 0

    def shape(self, t):
        """Raster of the shadow at time t: corner, and how much of the sun is hidden."""
        t = round(t, 4)
        if t not in self.kept:
            from PIL import Image, ImageDraw
            from scipy.ndimage import binary_closing, gaussian_filter
            M = flight(self.actor, t); q = self.flat(np.concatenate([self.tris.reshape(-1, 3), self.dots]) @ M[:3, :3].T + M[:3, 3]); lo = q.min(0) - 6; n = np.ceil((q.max(0) + 6 - lo) / self.CELL).astype(int); q = (q - lo) / self.CELL; k = len(self.tris) * 3
            im = Image.new('L', tuple(int(c) for c in n), 0); d = ImageDraw.Draw(im); [d.polygon([tuple(c) for c in tri], fill=1) for tri in q[:k].reshape(-1, 3, 2)]; d.point([tuple(c) for c in q[k:]], fill=1)
            if len(self.kept) > 40: self.kept.clear()
            self.kept[t] = (lo, gaussian_filter(binary_closing(np.asarray(im) > 0, iterations=2).astype(np.float32), self.SOFT / self.CELL))
        return self.kept[t]

    def hidden(self, p, t):
        """Share of the sun hidden at points p. t may be a list of moments to average, for a moving edge."""
        if np.ndim(t): return sum(self.hidden(p, x) for x in t) / len(t)
        lo, m = self.shape(t); k = np.floor((self.flat(p) - lo) / self.CELL).astype(int); ok = (k >= 0).all(1) & (k[:, 0] < m.shape[1]) & (k[:, 1] < m.shape[0]); out = np.zeros(len(p), np.float32); out[ok] = m[k[ok, 1], k[ok, 0]]; return out

    def find(self, pos, t, spare):
        """Runway points the shadow touches within about spare metres of where it is at time t."""
        r = np.hypot(pos[:, 0], pos[:, 1]); near = np.abs(r - R_RING) < W_RING / 2 + 1; near[near] = np.abs(RING_Z + ring_profile((r[near] - R_RING) / W_RING + .5) - pos[near, 2]) < .5
        if near.sum() < 400: return near & False
        lo, m = self.shape(t); q = self.flat(pos); return near & (q > lo - spare).all(1) & (q < lo + np.array(m.shape[::-1]) * self.CELL + spare).all(1)


def advance(pos, ids, t0, t1, shot, folk=None):
    """World positions at time t1 of points seen at t0. ids are the render's object indices."""
    out = pos.copy(); dt = t1 - t0
    for k in (1, 2, 3):
        m = ids == k
        if not m.any(): continue
        p = pos[m]; top = {1: LAKE_Z + 1.2, 2: HALL_TOP, 3: None}[k]
        if k == 3: v = np.maximum(15 - p[:, 2], 0)
        else: v = top - p[:, 2]
        w = fall(v, dt, k); q = p.copy(); q[:, 2] -= w - v
        if k == 1:
            r = np.hypot(p[:, 0], p[:, 1]); q[:, :2] *= ((r + reach(w) - reach(v)) / r)[:, None]
        q[(w < 0) | (q[:, 2] < {1: LOW_Z, 2: -18., 3: LAKE_Z}[k])] = 1e9        # not yet over the lip, or already in the pool
        out[m] = q
    m = ids == 5
    if m.any():
        s, o = along(pos[m][:, :2]); s0 = s - 0; w = np.where(s0 < 900 + 300, TRAINS[0]['v'], TRAINS[1]['v']); p, d = rail(s + w * dt)
        out[m, 0], out[m, 1] = p[:, 0] - d[:, 1] * o, p[:, 1] + d[:, 0] * o
    for i, name in enumerate(sorted(shot.get('aircraft', {}))):
        m = ids == 10 + i
        if m.any():
            a = shot['aircraft'][name]; M = flight(a, t1) @ np.linalg.inv(flight(a, t0)); out[m] = pos[m] @ M[:3, :3].T + M[:3, 3]
    m = ids == 4
    if m.any() and folk:
        from scipy.spatial import cKDTree
        mid = shot.get('mid', 0.); a = np.concatenate([f.at(t0 - mid)[0] for f in folk]); b = np.concatenate([f.at(t1 - mid)[0] for f in folk]); d, i = cKDTree(a * [1, 1, .5]).query(pos[m] * [1, 1, .5])
        out[m] = pos[m] + (b[i] - a[i])
    return out
