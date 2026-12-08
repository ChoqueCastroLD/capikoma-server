"""check.py <ch> [page ...] : flag saved cleans where a dark outline pixel of the raw (a dark stroke near the bubble/flat/paper shapes that
also runs outside them = bubble outline / art) came out light in cleans/<ch>/<page>.webp.  No pages = every boxed page."""
import sys, os, glob, json, cv2, numpy as np

ROOT = os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2')
ch, pages = sys.argv[1], sys.argv[2:]
jp = lambda p: p if os.path.exists(p) else p[:-4] + '.png'  # raws may be .jpg (sbr2) or lossless .png
rd = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
if not pages: pages = [os.path.basename(p)[:-5] for p in sorted(glob.glob(f'{ROOT}/boxes/{ch}/*.json'))]
for pg in pages:
    if not os.path.exists(f'{ROOT}/cleans/{ch}/{pg}.webp'): print(pg, 'no clean'); continue
    img, out = rd(jp(f'{ROOT}/raw/{ch}/{pg}.jpg')), rd(f'{ROOT}/cleans/{ch}/{pg}.webp')
    H, W = img.shape[:2]; reg = np.zeros((H, W), np.uint8)
    for k, items in json.load(open(f'{ROOT}/boxes/{ch}/{pg}.json', encoding='utf-8')).items():
        if not k.startswith(('bubble', 'flat', 'paper', 'red')) or k.startswith('paperk'): continue  # LaMa labels may redraw art strokes
        for s in items:
            s = [int(v) for v in s]
            if len(s) == 4: cv2.rectangle(reg, (s[0], s[1]), (s[2] - 1, s[3] - 1), 255, -1)
            elif len(s) == 3: cv2.circle(reg, (s[0], s[1]), s[2], 255, -1)
            else: cv2.line(reg, (s[0], s[1]), (s[2], s[3]), 255, 2 * s[4])
    v0 = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.int16); v1 = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)[:, :, 2]
    dk = ((v0 < 110) & (cv2.dilate(reg, ell(3)) > 0)).astype(np.uint8)
    nl, dl = cv2.connectedComponents(dk, connectivity=8)
    cr = np.unique(dl[(dk > 0) & (reg == 0)]); cr = cr[cr > 0]
    i16 = img.astype(np.int16); ink = i16[:, :, 2] - np.maximum(i16[:, :, 0], i16[:, :, 1]) > 24  # strong red = letters
    bad = np.isin(dl, cr) & ~ink & (v1 - v0 > 60)
    if bad.sum() > 3:
        nb, bl, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(bad.astype(np.uint8), ell(3)))
        print(pg, 'OUTLINE EATEN', bad.sum(), 'px at', '; '.join(f'{x},{y},{x + w},{y + h}' for x, y, w, h, a in st[1:]))
    else:
        print(pg, 'ok')
