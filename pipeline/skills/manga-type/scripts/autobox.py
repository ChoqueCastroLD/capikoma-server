"""autobox.py <page> : text blocks of a page from raw vs clean difference (what the cleaner erased = the lettering).
Writes _work/ab_<page>.png (raw with numbered boxes, 2x) and prints one JSON item skeleton per block (raw px, padded 5).
Blocks of one bubble may come split (big line gaps) or two close bubbles merged: check the overlay and fix by eye."""
import os; os.chdir(os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2')); CH = os.environ.get('CH', 'vol1/c001'); LANG = os.environ.get('LANG_T', 'es')  # run from anywhere
import cv2, numpy as np, sys, json
pg = sys.argv[1]
raw = cv2.imdecode(np.fromfile(f'raw/{CH}/{pg}.jpg', np.uint8), 1)
cln = cv2.imdecode(np.fromfile(f'cleans/{CH}/{pg}.webp', np.uint8), 1)
d = (np.abs(raw.astype(int) - cln.astype(int)).sum(2) > 90).astype(np.uint8)
d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
m = cv2.dilate(d, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 13)))
n, lab, st, _ = cv2.connectedComponentsWithStats(m)
bl = sorted([st[i] for i in range(1, n) if st[i, 4] > 300], key=lambda s: (s[0] // 200, s[1]))
H, W = d.shape
ov = cv2.resize(raw, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
items = []
for k, (x, y, w, h, _) in enumerate(bl):
    ys, xs = np.nonzero(d[y:y + h, x:x + w])
    if not len(xs): continue
    b = [max(0, int(x + xs.min() - 5)), max(0, int(y + ys.min() - 5)), min(W, int(x + xs.max() + 6)), min(H, int(y + ys.max() + 6))]
    items.append(b)
    cv2.rectangle(ov, (b[0] * 2, b[1] * 2), (b[2] * 2, b[3] * 2), (0, 0, 255), 2)
    cv2.putText(ov, str(len(items) - 1), (b[0] * 2, b[1] * 2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
cv2.imwrite(f'_work/ab_{pg}.png', ov)
for k, b in enumerate(items): print(k, json.dumps(b))
