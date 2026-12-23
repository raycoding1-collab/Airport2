"""Export a light version of the airport for the browser viewer.

Usage: python web_export.py OUTDIR CACHE_DIR SKY.exr DUSK.exr
Writes scene.json (what is where) and scene.bin (quantised vertices, colours, indices), plus sky images.
Each vertex colour carries sunlight visibility in its alpha, taken from the same shadow map as the renders.
"""
import gzip, json, math, os, sys, time
import numpy as np
import landform as lf
from landform import fbm, smooth, sweep, vnormals, R_RING, W_RING, RING_Z, LAKE_Z, LOW_Z, ring_profile
from mist import shadow_map

T = time.time(); out, cache = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
SH = shadow_map(cache); blob, meshes, extra = [], [], {}; at = 0


def lit(v):
    i = np.clip(((v[:, :2] + 9000) / 12), 0, SH.shape[0] - 2).astype(int)
    return np.clip((v[:, 2] + 3 - SH[i[:, 0], i[:, 1]]) / 16 + .5, 0, 1)


def push(a):
    global at
    b = a.tobytes(); b += b'\0' * (-len(b) % 4); o = at; blob.append(b); at += len(b); return o


def put(name, mat, vf, col=(1, 1, 1), uv=None, sun=None, smooth_n=True):
    v, f = vf; v = np.asarray(v, float); f = np.asarray(f)
    if f.shape[1] == 4:
        f = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    elif f.shape[1] == 6:
        f = np.concatenate([f[:, [0, k, k + 1]] for k in range(1, 5)])
    lo, hi = v.min(0), v.max(0); s = np.maximum(hi - lo, 1e-3) / 65535
    c = np.broadcast_to(np.asarray(col, float), (len(v), 3)) ** (1 / 2.2)
    q = np.c_[c, lit(v) if sun is None else np.full(len(v), sun)]
    m = dict(name=name, mat=mat, nv=len(v), nf=len(f), lo=lo.round(4).tolist(), s=s.tolist(), flat=not smooth_n,
             pos=push(np.round((v - lo) / s).astype(np.uint16)), col=push((np.clip(q, 0, 1) * 255).astype(np.uint8)), idx=push(f.astype(np.uint32)))
    if uv is not None:
        m['uv'] = push(np.asarray(uv, np.float32))
    meshes.append(m)


def coarse(vf, keep):
    """Drop faces outside a region and unused vertices."""
    v, f = vf; f = f[keep(v[f].mean(1))]; u, i = np.unique(f, return_inverse=True); return v[u], i.reshape(f.shape)


# land
xs = lf.warped(9500, 3300, 470); v, f = lf.grid(xs, xs); r = np.hypot(v[:, 0], v[:, 1])
f = f[(r[f] > R_RING + 40).all(1) & (v[f][:, :, 2].max(1) > LOW_Z - 4)]; u, i = np.unique(f, return_inverse=True); v, f = v[u], i.reshape(-1, 4)
v = lf.weather(v, vnormals(v, f)); n = vnormals(v, f)
a, b = fbm(v[:, 0], v[:, 1], 45, 4, 5)[:, None], lf.noise3(v * [1, 1, .1], 16, 3, 6)[:, None]
rock = (np.array([.12, .105, .085]) + a * np.array([.30, .27, .22])) * (.55 + .7 * b)
green = np.array([.014, .034, .010]) + a * np.array([.040, .070, .016])
k = smooth(.30, .62, n[:, 2] + .5 * (a[:, 0] - .5))[:, None]
put('Mountains', 'land', (v, f), rock * (1 - k) + green * k)
rs, an = np.arange(815, 1436, 5.0), np.linspace(0, 2 * math.pi, 1260, endpoint=False)
rr, aa = np.meshgrid(rs, an, indexing='ij'); x, y = rr * np.cos(aa), rr * np.sin(aa); z, lev = lf.terrace(x, y)
i = np.arange(x.size).reshape(x.shape); j = np.roll(i, -1, 1); q = np.stack([i[:-1], i[1:], j[1:], j[:-1]], -1).reshape(-1, 4)
v = np.stack([x, y, z], -1).reshape(-1, 3); n = vnormals(v, q); c = fbm(v[:, 0], v[:, 1], 140, 3, 8)[:, None]; g = fbm(v[:, 0], v[:, 1], 9, 3, 9)[:, None]
crop = np.where(c < .47, [.030, .068, .014], np.where(c < .56, [.060, .100, .020], [.125, .115, .030])) * (.6 + .8 * g)
bank = np.array([.030, .045, .018]); k = smooth(.90, .985, n[:, 2])[:, None]
put('Gardens', 'land', (v, q), crop * k + bank * (1 - k))
lv = lev.ravel()[q]; ok = np.isfinite(lv).all(1) & (np.ptp(lv, axis=1) < .01); u, i = np.unique(q[ok], return_inverse=True)
put('Paddies', 'water', (np.stack([x, y, lev], -1).reshape(-1, 3)[u] + [0, 0, .06], i.reshape(-1, 4)), (.03, .05, .045))
put('Lake', 'water', sweep(1, 985, lambda r: r * 0 + LAKE_Z, 24, 180), (.012, .055, .055))
put('River', 'water', sweep(R_RING + 40, 7000, lambda r: r * 0 + LOW_Z, 30, 180), (.015, .055, .048))

# dam and runway
import dam
from dam import R_OUT, CREST
zz = np.unique(np.r_[np.linspace(dam.FOOT, CREST - .2, 26), LAKE_Z + np.array([1.4, 1.6, 2., 5.6, 6.9, 7.1]), [-38, -34, -66, -62]])
uu = np.r_[np.linspace(-.5, .5, 9)[:-1], [-.335, -.325, .325, .335, -.41, .41]]; uu = np.unique(uu)
A = np.concatenate([b + uu + .5 for b in range(dam.BAYS)]) / dam.BAYS * 2 * math.pi; U = np.tile(uu, dam.BAYS)
aa, z2 = np.meshgrid(A, zz, indexing='ij'); dv = dam.polar(aa, R_OUT + dam.face(U[:, None], z2), z2).reshape(-1, 3)
i = np.arange(aa.size).reshape(aa.shape); j = np.roll(i, -1, 0); t = lf.noise3(dv * [1, 1, .15], 9, 3, 7)[:, None]
face = np.arctan2(dv[:, 1], dv[:, 0]) - math.radians(lf.SUN_AZ)
put('Dam', 'solid', (dv, np.stack([i[:, :-1], j[:, :-1], j[:, 1:], i[:, 1:]], -1).reshape(-1, 4)), np.array([.27, .26, .23]) * (.45 + 1.0 * t), smooth_n=False)
prof = lambda r: RING_Z + ring_profile((r - R_RING + W_RING / 2) / W_RING); a0 = R_RING - W_RING / 2
put('Runway', 'solid', sweep(a0, R_OUT, prof, 12, 900), (.060, .062, .067))
for r0, w in ((a0 + 4, 1.6), (a0 + 48, 1.6), (a0 + 92, 1.6), (R_OUT - 5, 1.6)):
    put('Line', 'solid', sweep(r0, r0 + w, lambda q: prof(q) + .25, 2, 720), (.80, .80, .76))
from airside import ribbon
an = np.linspace(0, 2 * math.pi, 1081); c = lambda r: np.stack([r * np.cos(an), r * np.sin(an)], -1)
put('Crest', 'solid', ribbon(c(R_OUT - .8), c(R_OUT + 3.4), CREST + 1.1, CREST - 1.4), (.66, .65, .62), smooth_n=False)
for w, h in ((0, 1),):
    fv, fuv, foam, ouv = dam.falls(12, 16, 1); put('Dam falls', 'fall', fv, (.9, .95, .97), fuv)
    put('Foam', 'foam', foam, (.86, .90, .92), ouv)
put('Buttress caps', 'solid', dam.caps(), (.27, .26, .23), smooth_n=False); put('Arch surrounds', 'solid', dam.surrounds(12), (.47, .44, .38), smooth_n=False)
put('Arch lights', 'glow', dam.arch_lights(8), (1, .60, .28))
stone, dark, rings = dam.portal(n=20); put('Portal', 'solid', stone, (.47, .44, .38), smooth_n=False); put('Portal depth', 'solid', dark, (.012, .012, .014)); put('Portal lights', 'glow', rings, (1, .60, .28))
deck, piers, body, glass = dam.bridge()
put('Viaduct', 'solid', deck, (.62, .61, .58), smooth_n=False); put('Piers', 'solid', piers, (.62, .61, .58)); put('Train', 'gloss', body, (.85, .86, .87)); put('Train glass', 'gloss', glass, (.01, .015, .02))

# terminal, halo and hall
import airside, terminal, halo, hall, life
from airside import merge
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
made = {}
def catch(name, v, f, mat, smooth_shade=True, uv=None):
    made.setdefault(name, []).append((np.asarray(v), f, uv)); return None
for m in (airside, terminal, halo, life):
    m.add_mesh = catch
try:
    airside.build()
except AttributeError:
    pass
pal = {'Deck': ('solid', (.52, .49, .43)), 'Floors': ('solid', (.52, .49, .43)), 'Aprons': ('solid', (.29, .285, .27)), 'Taxiways': ('solid', (.085, .087, .09)),
       'Guide lines': ('solid', (.80, .52, .03)), 'Facade glass': ('glass', (.7, .85, .85)), 'Mullions': ('solid', (.70, .68, .62)), 'Interior glow': ('glow', (1, .62, .28))}
for k, (mat, c) in pal.items():
    for v, f, uv in made[k]:
        put(k, mat, (v + ([0, 0, .15] if k == 'Guide lines' else 0), f), c, smooth_n=False)
sh, eave, frame = terminal.shell(4.0); put('Roof shell', 'solid', sh, (.50, .47, .41)); put('Roof eaves', 'solid', eave, (.62, .59, .52)); put('Skylight curbs', 'solid', frame, (.62, .59, .52), smooth_n=False); put('Roof prows', 'solid', terminal.prow(), (.66, .64, .58))
sv, kind = terminal.scales(); solid = {0: ('gloss', (.80, .79, .75)), 1: ('gloss', (.016, .036, .085)), 2: ('glass', (.6, .8, .8)), 3: ('solid', (.045, .095, .020))}
for k, (mat, c) in solid.items():
    p = sv[kind == k].reshape(-1, 3); put(f'Scales {k}', mat, (p, np.arange(len(p)).reshape(-1, 6)), c, smooth_n=False)
v, uv = halo.veil(200, 40, 1); put('Veil', 'fall', v, (.9, .95, .97), uv); v, uv = halo.funnel_film(160, 16); put('Funnel', 'fall', v, (.9, .95, .97), uv)
put('Cables', 'solid', halo.cables(), (.70, .72, .74)); put('Masts', 'gloss', halo.masts(), (.80, .79, .75)); put('Mast plinths', 'gloss', halo.plinths(), (.66, .64, .58))
Z = halo.Z_TOP; L = halo.lathe
put('Halo', 'gloss', L([(74.6, Z + 9), (74.6, Z + 4), (74.2, Z + 1.4), (77, Z - 1.6), (84, Z - 3.4), (92, Z - 2.6), (100, Z + .6), (105.4, Z + 4.4)], 200), (.80, .79, .75))
put('Halo windows', 'glow', L([(105.4, Z + 4.4), (105.9, Z + 6.5), (105.4, Z + 8.6)], 200), (.95, .75, .5)); put('Halo light', 'glow', L([(85, Z - 3.6), (87, Z - 3.5)], 200), (1, .62, .30))
put('Halo roof', 'gloss', L([(105.4, Z + 8.6), (102, Z + 11), (98.6, Z + 12.4), (98.2, Z + 11.2)], 200), (.80, .79, .75)); put('Halo garden', 'solid', L([(98.2, Z + 11.2), (79, Z + 11.2), (78.6, Z + 12.4), (74.6, Z + 9)], 200), (.035, .07, .015))
def beams(P, Q, rad, sides=4, base=hall.tubes):
    keep = np.hypot(P[:, 0], P[:, 1]) < 235; return base(P[keep], Q[keep], np.broadcast_to(rad, len(P))[keep], 3)
hall.tubes = beams; put('Lattice', 'solid', hall.lattice(), (.74, .70, .62)); put('Columns', 'solid', hall.columns(), (.74, .70, .62))
s, g, l, spots = hall.terraces(); put('Terraces', 'solid', s, (.55, .50, .43), smooth_n=False); put('Moss', 'solid', g, (.035, .07, .015)); put('Terrace lights', 'glow', l, (1, .6, .26))
v, uv, top = hall.waterfall(220, 44, 2); put('Hall fall', 'fall', v, (.9, .95, .97), uv); put('Pool', 'water', sweep(.2, 41, lambda r: r * 0 + hall.POOL_Z, 8, 90), (.02, .09, .09))
put('Pit', 'solid', L([(40, hall.POOL_Z), (40, .3)], 180), (.42, .38, .32))
v, uv = life.arm_falls(36, 14); put('Arm falls', 'fall', v, (.9, .95, .97), uv)
d, g, h = life.walkways(); put('Walkways', 'solid', d, (.68, .65, .58), smooth_n=False); put('Balustrade', 'glass', g, (.8, .9, .9)); put('Handrail', 'solid', h, (.6, .42, .18))
import arms
from airside import arm_half, place, ribbon
stone, water, moss, light, wood, legs, armtrees = arms.build_parts(); rf = np.linspace(terminal.R_HUB - 6, terminal.R_TIP - 20, 90); hf = np.maximum(arm_half(rf) - 9.6, .4)
put('Arm floor', 'solid', merge([ribbon(place(rf, -hf, k), place(rf, hf, k), .34) for k in range(terminal.ARMS)]), (.55, .51, .44), sun=0, smooth_n=False)
put('Arm stone', 'solid', merge(stone), (.58, .53, .45), sun=0, smooth_n=False); put('Arm streams', 'water', merge(water), (.012, .055, .055), sun=0); put('Arm moss', 'solid', merge(moss), (.035, .075, .015), sun=0)
put('Arm lights', 'glow', merge(light), (1, .62, .28)); put('Arm benches', 'solid', merge(wood), (.36, .20, .10), sun=0, smooth_n=False)
import shore
pd, pe, pl, ptrees, pfolk = shore.build_parts(); put('Promenade', 'solid', pd, (.50, .46, .39), smooth_n=False)
l, up = life.lanterns(420); put('Lanterns', 'glow', l, (1, .62, .28)); lamp = [l[0].reshape(420, -1, 3).mean(1)]; (w, wf), (gn, gf), (bl, bf) = life.lamps(); lamp[0] = np.concatenate([lamp[0], pl[0][:, :3].reshape(-1, 3)[::36] ])
for nm, vv, ff, c in (('White lights', w, wf, (1, .86, .62)), ('Green lights', gn, gf, (.2, 1, .45)), ('Blue lights', bl, bf, (.2, .4, 1))):
    lamp.append(vv.reshape(-1, 5, 3).mean(1))
extra['lamps'] = [dict(n=len(p), at=push(p.astype(np.float32)), col=c, size=s) for p, c, s in zip(lamp, ((1, .58, .24), (1, .84, .6), (.25, 1, .5), (.25, .45, 1)), (5, 6, 4, 4))]

# aircraft, simplified, with the traffic as placements
import aircraft
placed = []
aircraft.put = lambda mesh, xyz, heading, roll=0., pitch=0.: placed.append([mesh.name, *[round(float(q), 3) for q in (*xyz, heading, roll, pitch)]])
objs = {}
BRIDGE = {'Jet bridges': (.62, .62, .60), 'Bridge glass': (.10, .15, .15), 'Bridge collars': (.03, .03, .032)}
real = aircraft.add_mesh
def keepmesh(name, v, f, mat, *a, **k):
    if name in BRIDGE:
        put(name, 'solid', (v, f), BRIDGE[name]); return None
    return real(name, v, f, mat, *a, **k)
aircraft.add_mesh = keepmesh
b, j = aircraft.blended_wing, aircraft.airliner
def grab(fn):
    def go():
        me, ob = fn(); m = ob.modifiers.new('d', 'DECIMATE'); m.ratio = .10; dg = bpy.context.evaluated_depsgraph_get(); e = ob.evaluated_get(dg).to_mesh()
        e.calc_loop_triangles(); V = np.array([p.co for p in e.vertices]); F = np.array([t.vertices for t in e.loop_triangles]); M = np.array([t.material_index for t in e.loop_triangles])
        cs = np.array([(.86, .87, .88), (.015, .015, .017), (.5, .51, .53), (.010, .20, .17), (.012, .018, .025), (.33, .35, .38)])
        fv = V[F].reshape(-1, 3); put('model ' + me.name, 'gloss', (fv, np.arange(len(fv)).reshape(-1, 3)), np.repeat(cs[M], 3, 0), sun=1); return me, ob
    return go
aircraft.blended_wing, aircraft.airliner = grab(b), grab(j)
aircraft.build(); extra['aircraft'] = placed

# trees: positions only, the page draws them
import nature
p, kind, size, turn = nature.scatter(.20, os.path.join(cache, 'mountains.npz')); rng = np.random.default_rng(1)
near = np.hypot(p[:, 0], p[:, 1]) < 4200; p, kind, size = p[near], kind[near], size[near]; o = rng.permutation(len(p)); p, kind, size = p[o], kind[o], size[o]
sun = lit(p + [0, 0, 6])
hs = np.concatenate([spots, halo.garden_spots(200), armtrees]); p = np.concatenate([hs, p]); kind = np.r_[rng.integers(0, 2, len(hs)), kind]; size = np.r_[rng.uniform(.28, .55, len(hs)), size]
p = np.concatenate([ptrees, p]); kind = np.r_[rng.integers(0, 2, len(ptrees)), kind]; size = np.r_[rng.uniform(.34, .62, len(ptrees)), size]
sun = np.r_[lit(ptrees + [0, 0, 4]), np.full(len(hs) - len(armtrees), .8), np.full(len(armtrees), .25), sun]
extra['trees'] = dict(n=len(p), at=push(np.c_[p, size].astype(np.float32)), tag=push(np.c_[kind, sun * 255, (np.hypot(p[:, 0], p[:, 1]) < 640) * (p[:, 2] < 25) * (terminal.roof(p[:, 0], p[:, 1])[1] > 0) * 255, 0 * kind].astype(np.uint8)))

c, kind, size, _ = life.crowd_spots(); arms.step_aside(c); c = np.concatenate([c, pfolk]); kind = np.r_[kind, rng.integers(0, 14, len(pfolk))]; size = np.r_[size, np.ones(len(pfolk))]; o = rng.permutation(len(c)); c, kind, size = c[o], kind[o], size[o]
extra['people'] = dict(n=len(c), at=push(np.c_[c, size].astype(np.float32)), tag=push(np.c_[kind, lit(c) * 255, (terminal.roof(c[:, 0], c[:, 1])[1] > 9) * 255, 0 * kind].astype(np.uint8)))
open(os.path.join(out, 'scene.bin'), 'wb').write(gzip.compress(b''.join(blob), 9)); json.dump(dict(bytes=at, packed=os.path.getsize(os.path.join(out, 'scene.bin')), meshes=meshes, **extra), open(os.path.join(out, 'scene.json'), 'w'), separators=(',', ':'))
import OpenEXR
from PIL import Image
from sky import tonemap
for name, path, gain in (('sky', sys.argv[3], .60), ('dusk', sys.argv[4], 3.2)):
    with OpenEXR.File(path) as f:
        ch = f.channels(); px = next(iter(ch.values())).pixels if len(ch) == 1 else np.stack([ch[k].pixels for k in 'RGB'], -1)
    k = max(1, px.shape[1] // 4096); Image.fromarray(tonemap(px[:px.shape[0] // 2 + px.shape[0] // 64, :, :3][::k, ::k] * gain)).save(os.path.join(out, name + '.jpg'), quality=88)
print(f"{len(meshes)} meshes, {sum(m['nf'] for m in meshes):,} triangles, {len(p):,} trees, {len(placed)} aircraft, {at / 1e6:.1f} MB ({os.path.getsize(os.path.join(out, 'scene.bin')) / 1e6:.1f} MB compressed), {time.time() - T:.0f}s")
