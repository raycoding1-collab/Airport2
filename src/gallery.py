"""Copy finished renders into the browser page and list them there, and store the model as text so any host serves it.

Usage: python gallery.py RENDER_DIR SITE_DIR
"""
import base64, json, os, re, sys
from PIL import Image

src, site = sys.argv[1:3]; os.makedirs(os.path.join(site, 'img'), exist_ok=True); ready = []
for name in ('edge', 'sunward', 'hall', 'gates', 'canyon', 'halo', 'dusk', 'ring', 'night', 'concourse'):
    p, big = os.path.join(src, name + '.png'), os.path.join(site, 'img', name + '-4k.jpg')
    if not os.path.exists(p): continue
    ready.append(name)
    if os.path.exists(big) and os.path.getmtime(big) > os.path.getmtime(p): continue
    im = Image.open(p).convert('RGB'); im.save(big, quality=90, subsampling=0)
    im.resize((1600, 900), Image.LANCZOS).save(big.replace('-4k', '-1600'), quality=86)
if 'edge' in ready:                                             # preview card, 1200 x 630
    Image.open(os.path.join(site, 'img', 'edge-4k.jpg')).resize((1200, 675), Image.LANCZOS).crop((0, 22, 1200, 652)).save(os.path.join(site, 'thumb.jpg'), quality=88)
f = os.path.join(site, 'index.html'); s = open(f).read()
open(f, 'w').write(re.sub(r'data-ready="[^"]*"', f'data-ready="{" ".join(ready)}"', s)); print(len(ready), 'images:', *ready)
raw = os.path.join(site, 'scene.bin')
if os.path.exists(raw):
    open(os.path.join(site, 'model.json'), 'w').write('"' + base64.b64encode(open(raw, 'rb').read()).decode() + '"')
    j = os.path.join(site, 'scene.json'); d = json.load(open(j)); d.update(file='model.json', packed=os.path.getsize(os.path.join(site, 'model.json'))); json.dump(d, open(j, 'w'), separators=(',', ':'))
