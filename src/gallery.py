"""Copy finished renders into the browser page and list them there.

Usage: python gallery.py RENDER_DIR SITE_DIR
"""
import os, re, sys
from PIL import Image

src, site = sys.argv[1:3]; os.makedirs(os.path.join(site, 'img'), exist_ok=True); ready = []
for name in ('edge', 'sunward', 'hall', 'gates', 'canyon', 'halo', 'dusk', 'ring', 'night', 'concourse'):
    p, big = os.path.join(src, name + '.png'), os.path.join(site, 'img', name + '-4k.jpg')
    if not os.path.exists(p): continue
    ready.append(name)
    if os.path.exists(big) and os.path.getmtime(big) > os.path.getmtime(p): continue
    im = Image.open(p).convert('RGB'); im.save(big, quality=90, subsampling=0)
    im.resize((1600, 900), Image.LANCZOS).save(big.replace('-4k', '-1600'), quality=86)
f = os.path.join(site, 'index.html'); s = open(f).read()
open(f, 'w').write(re.sub(r'data-ready="[^"]*"', f'data-ready="{" ".join(ready)}"', s)); print(len(ready), 'images:', *ready)
