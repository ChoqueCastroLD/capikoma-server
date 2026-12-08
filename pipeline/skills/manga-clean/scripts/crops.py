"""crops.py <ch> <out-name> "src:x,y,w,h,z;..."  -> <root>/_work/<out-name>.png : zoomed crops side by side.
src = clean (last run result) | check (with shape outlines) | raw:<page> | done:<page> (saved webp)"""
import sys, os, cv2, numpy as np
ROOT = os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2')
ch, out, spec = sys.argv[1:4]
jp = lambda p: p if os.path.exists(p) else p[:-4] + '.png'  # raws may be .jpg (sbr2) or lossless .png
cache = {}
def load(k):
    if k not in cache:
        if k.startswith('raw:'): p = jp(f'{ROOT}/raw/{ch}/{k[4:]}.jpg')
        elif k.startswith('done:'): p = f'{ROOT}/cleans/{ch}/{k[5:]}.webp'
        else: p = f'{ROOT}/_work/{k}.png'
        cache[k] = cv2.imdecode(np.fromfile(p, np.uint8), 1)
    return cache[k]
tiles = []
for s in spec.split(';'):
    k, r = s.rsplit(':', 1)
    x, y, w, h, z = map(int, r.split(','))
    tiles.append(cv2.resize(load(k)[y:y + h, x:x + w], None, fx=z, fy=z))
H = max(t.shape[0] for t in tiles)
img = cv2.hconcat([cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, 6, cv2.BORDER_CONSTANT, value=(40, 40, 40)) for t in tiles])
cv2.imencode('.png', img)[1].tofile(f'{ROOT}/_work/{out}.png')
