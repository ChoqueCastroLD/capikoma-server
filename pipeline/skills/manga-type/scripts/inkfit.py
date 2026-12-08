# ink bbox of an item vs its bubble interior on the FINAL png (raw px): inkfit.py pg item...
# prints ink centre and, at the ink's rows, the bubble's left/right walls -> horizontal margins; and top/bottom margins
import os; os.chdir(os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2')); CH = os.environ.get('CH', 'vol1/c001'); LANG = os.environ.get('LANG_T', 'es')  # run from anywhere
import cv2, numpy as np, json, sys
pg = sys.argv[1]
cl = cv2.imdecode(np.fromfile(f'cleans_upscaled/{CH}/{pg}.webp', np.uint8), 1)
out = cv2.imdecode(np.fromfile(f'type_{LANG}/{CH}/{pg}.png', np.uint8), 1)
H, W = cl.shape[:2]; j = json.load(open(f'type_{LANG}/{CH}/{pg}.json', encoding='utf-8'))
for i in map(int, sys.argv[2:]):
    it = j['items'][i]; x0, y0, x1, y1 = it['box']
    seed = (int(it.get('cx', (x0 + x1) / 2) * 4), int(it.get('cy', (y0 + y1) / 2) * 4))
    m = np.zeros((H + 2, W + 2), np.uint8)
    cv2.floodFill(cl.copy(), m, seed, 0, (14,) * 3, (14,) * 3, cv2.FLOODFILL_MASK_ONLY | (255 << 8) | 4)
    A = cv2.morphologyEx((m[1:-1, 1:-1] == 255).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)) > 0
    A = cv2.dilate(A.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    d = (np.abs(out.astype(int) - cl.astype(int)).max(2) > 60) & (out.min(2) < 200) & A
    ys, xs = np.nonzero(d)
    if not len(ys): print(i, 'no ink'); continue
    iy0, iy1, ix0, ix1 = ys.min(), ys.max(), xs.min(), xs.max()
    rows = A[iy0:iy1 + 1]; L = np.array([np.nonzero(r)[0].min() for r in rows]); R = np.array([np.nonzero(r)[0].max() for r in rows])
    cols = A[:, ix0:ix1 + 1]; T = np.array([np.nonzero(c)[0].min() for c in cols.T]); B = np.array([np.nonzero(c)[0].max() for c in cols.T])
    print(i, f'ink x {ix0/4:.1f}-{ix1/4:.1f} y {iy0/4:.1f}-{iy1/4:.1f} | margin L {(ix0-L.max())/4:.1f} R {(R.min()-ix1)/4:.1f} T {(iy0-T.max())/4:.1f} B {(B.min()-iy1)/4:.1f}  -> dx {((R.min()-ix1)-(ix0-L.max()))/8:+.1f} dy {((B.min()-iy1)-(iy0-T.max()))/8:+.1f}',
          it['text'][:15].replace('\n', '/'))
