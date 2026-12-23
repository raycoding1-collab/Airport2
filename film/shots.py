"""The film, shot by shot: length, camera path, light, grade and what moves. Times are seconds, places are metres."""
import math
import numpy as np
from scipy.interpolate import CubicSpline

SUNLIT = dict(cycles=dict(use_light_tree=False, max_bounces=5, transparent_max_bounces=12))     # looks the same, costs a sixth less
FPS, W, H = 24, 2560, 1280                                        # 2:1, which fills a phone held sideways better than 16:9



def polar(deg, r, z): return r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg)), z


# path: (share of the shot, camera, looking at, lens). grade: exposure, mist, look. every: frames between key frames. scale: rendered at this share of full size. dense: from, to, every.
SHOTS = [
    dict(name='gorge', job=SUNLIT, secs=9.0, every=8, dense=[(4.9, 5.6, 2)], spp=4, grade=(-.45, .36, 'High Contrast'), pale=True, dawn=(1.9, 7.5), path=[
        (0, (-1010, -3050, -62), (-640, -1500, -20), 30), (.45, (-960, -2620, -20), (-500, -1300, 0), 30), (1, (-900, -2130, 190), (-60, 0, 40), 28)]),
    dict(name='falls', job=SUNLIT, secs=4.5, every=6, spp=4, grade=(-.55, .55, 'High Contrast'), path=[
        (0, polar(105.5, 1775, -58), polar(94, 1590, -34), 25), (1, polar(99.5, 1812, -34), polar(87, 1590, -30), 25)]),
    dict(name='train', job=SUNLIT, secs=4.0, every=4, spp=4, grade=(-.35, .30, 'High Contrast'), pale=True, path=[
        (0, (-800, -1905, 6), (-630, -1500, -8), 30), (1, (-772, -1850, 4), (-625, -1490, -8), 32)]),
    dict(name='ring', job=SUNLIT, secs=6.0, every=4, spp=4, grade=(0, .8, 'High Contrast'), path=[
        (0, (-1200, -1086, 68), (-655, -1370, 22), 24), (1, (-1166, -1126, 60), (-525, -1410, 22), 24)],
        aircraft={'Blended wing.027': dict(speed=66., radius=1507., t0=-6.6, since=-.7, climb=-5.2, floor=-26.6), 'Blended wing.025': dict(speed=60., radius=1500., t0=-14., climb=0.), 'Blended wing.028': dict(speed=75., radius=1530., climb=6.)}),
    dict(name='gates', secs=4.5, every=6, spp=4, grade=(0, .8, 'High Contrast'), path=[
        (0, (-378, -618, 13), (-128, -318, 22), 24), (1, (-312, -556, 25), (-124, -322, 20), 24)],
        aircraft={'Blended wing.022': dict(speed=9., radius=731.)}),
    dict(name='canyon', secs=5.5, every=3, spp=4, grade=(0, .8, 'High Contrast'), path=[
        (0, (432, -187, -3.4), (90, -42, 56), 18), (1, (346, -184, -1.8), (56, -20, 80), 18)]),
    dict(name='halo', job=SUNLIT, secs=6.5, every=5, spp=4, grade=(0, .8, 'High Contrast'), path=[
        (0, (-128, -196, 104), (0, 0, 116), 24), (.5, (-190, -258, 190), (2, 6, 128), 24), (1, (-262, -322, 276), (12, 24, 136), 24)]),
    dict(name='dive', scale=.75, secs=7.5, every=3, dense=[(4.7, 5.1, 1), (5.8, 7.0, 1)], spp=4, grade=(.1, .6, 'High Contrast'), grade_in=(1.2, .6, 'Medium High Contrast'), clear=9, steer=[   # pitch down, heading
        (0, (8, 17, 335), 86, 245, 18), (.28, (3, 7, 222), 90, 245, 18), (.56, (0, 0, 84), 90, 245, 18), (.74, (0, -.5, 33), 74, 245, 18), (.87, (-4.5, -9.6, 12), 26, 245, 18), (1, (-13.5, -29, 7.6), 2, 245, 18)]),
    dict(name='hall', secs=6.5, every=4, spp=5, grade=(1.2, .8, 'Medium High Contrast'), inside=True, clear=17, path=[
        (0, (-57, -122, 6.4), (0, 0, 16.5), 17.5), (1, (-43, -92, 11.5), (0, 0, 18.5), 17.5)]),
    dict(name='concourse', scale=.75, secs=4.5, every=5, spp=5, grade=(1.4, .8, 'Medium High Contrast'), inside=True, clear=17, path=[
        (0, (309, -287, 3.6), (226, -247, 6.5), 20), (1, (297, -281.5, 3.9), (215, -243, 6.8), 20)]),
    dict(name='night', secs=8.0, every=8, spp=4, grade=(-.1, .9, 'High Contrast'), grade_to=(.3, .5, 'Medium High Contrast'), dusk='turn', path=[
        (0, (2380, -1060, 400), (0, 20, 5), 28), (1, (2440, -900, 452), (0, 40, 10), 28)]),
    dict(name='dusk', secs=8.0, every=6, spp=4, grade=(.2, .5, 'Medium High Contrast'), dusk=True, path=[
        (0, (-560, -690, 205), (30, 50, 58), 27), (1, (-790, -900, 330), (30, 60, 42), 27)]),
]
for _s in SHOTS: _s['mid'] = _s['secs'] / 2
BY = {s['name']: s for s in SHOTS}


def frames(shot): return round(shot['secs'] * FPS)


def view(shot, t):
    """Camera at t seconds: a smooth curve through the path, at an even pace so cuts land on movement."""
    if 'steer' in shot:                                           # flown by pitch and heading, so it can look straight down
        p = shot['steer']; v = CubicSpline([k[0] for k in p], np.array([[*k[1], *k[2:]] for k in p], float), bc_type='natural')(t / shot['secs']); a, b = np.radians(v[3:5])
        ahead = np.array([math.cos(b), math.sin(b), 0]); z = np.array([0, 0, 1.]); back = math.sin(a) * z - math.cos(a) * ahead; up = math.cos(a) * z + math.sin(a) * ahead
        return dict(loc=v[:3].tolist(), rot=np.stack([np.cross(up, back), up, back], 1).tolist(), tan=18. / v[5], w=W, h=H)
    p = shot['path']; u = np.array([k[0] for k in p]); x = np.array([[*k[1], *k[2], k[3]] for k in p], float); q = t / shot['secs']
    v = x[0] + (x[1] - x[0]) * q if len(p) == 2 else CubicSpline(u, x, bc_type='natural')(q)
    loc, aim = v[:3], v[3:6]; back = loc - aim; back /= np.linalg.norm(back); up = np.array(shot.get('up', (0, 0, 1)), float)
    side = np.cross(up, back); side /= np.linalg.norm(side)
    return dict(loc=loc.tolist(), rot=np.stack([side, np.cross(back, side), back], 1).tolist(), tan=18. / v[6], w=W, h=H)
