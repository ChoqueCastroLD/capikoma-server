"""cmp.py <ch> <page> [scale] : raw | clean side by side (whole page) -> _work/cmp.png. Default scale 0.8 (0.62 for spreads)."""
import sys, os, cv2, numpy as np
R = os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2'); ch, pg = sys.argv[1:3]
s = float(sys.argv[3]) if len(sys.argv) > 3 else (0.62 if '-' in pg else 0.8)
jp = lambda p: p if os.path.exists(p) else p[:-4] + '.png'  # raws may be .jpg (sbr2) or lossless .png
rd = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), 1)
a, b = rd(jp(f'{R}/raw/{ch}/{pg}.jpg')), rd(f'{R}/cleans/{ch}/{pg}.webp')
im = np.hstack([a, np.full((a.shape[0], 8, 3), 40, np.uint8), b])
cv2.imwrite(f'{R}/_work/cmp.png', cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
