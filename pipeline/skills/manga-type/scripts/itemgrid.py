# grid of raw | final crops per item (box grown by pad raw px), scaled so each crop is ~h px tall: itemgrid.py pg items... [pad=12] [h=220]
import os; os.chdir(os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2')); CH = os.environ.get('CH', 'vol1/c001'); LANG = os.environ.get('LANG_T', 'es')  # run from anywhere
import cv2, numpy as np, json, sys
pg = sys.argv[1]; items = [int(a) for a in sys.argv[2:] if a.isdigit()]
pad = int(next((a[4:] for a in sys.argv if a.startswith('pad=')), 12)); hh = int(next((a[2:] for a in sys.argv if a.startswith('h=')), 220))
raw = cv2.imdecode(np.fromfile(f'raw/{CH}/{pg}.jpg', np.uint8), 1); H, W = raw.shape[:2]
out = cv2.resize(cv2.imdecode(np.fromfile(f'type_{LANG}/{CH}/{pg}.png', np.uint8), 1), (W * 4, H * 4))
rawb = cv2.resize(raw, (W * 4, H * 4), interpolation=cv2.INTER_CUBIC)
j = json.load(open(f'type_{LANG}/{CH}/{pg}.json', encoding='utf-8'))
tiles = []
for i in items:
    x0, y0, x1, y1 = j['items'][i]['box']; x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    a, b = rawb[y0 * 4:y1 * 4, x0 * 4:x1 * 4], out[y0 * 4:y1 * 4, x0 * 4:x1 * 4]
    t = np.hstack([a, np.full((a.shape[0], 8, 3), 128, np.uint8), b]); t = cv2.resize(t, (int(t.shape[1] * hh / t.shape[0]), hh))
    cv2.putText(t, str(i), (4, 22), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 255), 2); tiles.append(t)
rows, cur, w = [], [], 0
for t in tiles:
    if w + t.shape[1] > 1600 and cur: rows.append(cur); cur, w = [], 0
    cur.append(t); w += t.shape[1] + 10
rows.append(cur)
R = [np.hstack(sum([[t, np.full((hh, 10, 3), 60, np.uint8)] for t in r], [])) for r in rows]
mw = max(r.shape[1] for r in R); R = [np.hstack([r, np.full((hh, mw - r.shape[1], 3), 60, np.uint8)]) for r in R]
cv2.imwrite('_work/grid_items.jpg', np.vstack(R))
