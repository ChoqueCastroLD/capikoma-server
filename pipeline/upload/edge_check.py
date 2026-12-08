#!/usr/bin/env python3
"""Two checks of a chapter's renders at full resolution, per language:
1. Text touching ink: dark pixels of the render that lie inside a text's box but are not in the base (the
   balloon outline or a panel line under the letters), near the box's edge -> the text sits on a border.
2. Clean leftovers / overcuts: inside each clean layer's box, compare the clean view with the base: dark marks of
   the base that are still there (leftover letters) are fine to list; large areas that changed outside the mask
   zone (overcut) are flagged by how much of the box changed.
  edge_check.py <project> <chapter> [pages...]  -> prints the flags, writes crops to /tmp/edge_<chapter>/"""
import glob, json, os, sys
import cv2, numpy as np

V = os.environ.get('CAPIKOMA_ROOT', '/data')
project, ch = sys.argv[1], sys.argv[2]
only = set(sys.argv[3:])
out = f'/tmp/edge_{ch.replace("/", "_")}'
os.makedirs(out, exist_ok=True)
flags = []
for p in sorted(glob.glob(f'{V}/{project}/.capikoma/cache/layers/{ch}/*.json')):
    pg = os.path.basename(p)[:-5]
    if only and pg not in only:
        continue
    g = json.load(open(p))['groups']
    base = cv2.imread(f'{V}/{project}/.capikoma/render/raw/{ch}/{pg}.png', 0)
    clean = cv2.imread(f'{V}/{project}/.capikoma/render/clean/{ch}/{pg}.png', 0)
    if base is None or clean is None:
        continue
    H, W = base.shape
    # ink of the base and of the clean view (dark pixels)
    ink_base = base < 90
    ink_clean = clean < 90
    for lang in ('es', 'en', 'pt'):
        view = cv2.imread(f'{V}/{project}/.capikoma/render/{lang}/{ch}/{pg}.png', 0)
        if view is None:
            continue
        for c in g.get(f'lang_{lang}', {}).get('children', []):
            if c.get('kind') != 'Type' or not c.get('bounds'):
                continue
            x, y, w, h = [int(v) for v in c['bounds']]
            if w <= 0 or h <= 0:
                continue
            m = 3
            x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)
            # the letters: dark in the view and not dark in the clean (so balloon outlines don't count)
            letters = (view[y0:y1, x0:x1] < 110) & ~ink_clean[y0:y1, x0:x1]
            # ink of the page under the box: balloon outlines, panel lines
            lines = ink_clean[y0:y1, x0:x1]
            if not letters.any() or not lines.any():
                continue
            # letters touching page ink: dilate the letters by 2 px and see if they meet the page's ink
            touch = cv2.dilate(letters.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & lines
            n = int(touch.sum())
            if n >= 25:
                flags.append((pg, lang, c['name'], f'texto toca el dibujo o el borde del globo: {n} px'))
                crop = cv2.cvtColor(view[max(0, y0 - 40):y1 + 40, max(0, x0 - 40):x1 + 40], cv2.COLOR_GRAY2BGR)
                ys, xs = np.nonzero(touch)
                for yy, xx in zip(ys[::3], xs[::3]):
                    cv2.circle(crop, (int(xx + x0 - max(0, x0 - 40)), int(yy + y0 - max(0, y0 - 40))), 3, (0, 0, 255), -1)
                cv2.imwrite(f'{out}/{pg}_{lang}_{c["name"]}.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    # clean layers: what changed vs the base inside each clean box, and leftovers
    for c in g.get('clean', {}).get('children', []):
        if not c.get('bounds'):
            continue
        x, y, w, h = [int(v) for v in c['bounds']]
        if w <= 0 or h <= 0:
            continue
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        b, k = base[y0:y1, x0:x1].astype(np.int16), clean[y0:y1, x0:x1].astype(np.int16)
        changed = np.abs(b - k) > 40
        frac = float(changed.mean())
        # leftover: dark marks in the clean view inside the box that are letters-sized (not long lines)
        left = (k < 90).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(left, connectivity=8)
        marks = [i for i in range(1, n) if 30 <= st[i, 4] <= 4000 and st[i, 2] < 0.6 * (x1 - x0) and st[i, 3] < 0.6 * (y1 - y0)]
        base_marks = cv2.connectedComponentsWithStats((b < 90).astype(np.uint8), connectivity=8)[0] - 1
        if len(marks) >= 2 and base_marks >= 4 and len(marks) >= 0.3 * base_marks:
            flags.append((pg, 'clean', c['name'], f'posibles restos de letras: {len(marks)} marcas quedan de {base_marks}'))
            crop = np.hstack([cv2.cvtColor(base[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR), cv2.cvtColor(clean[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)])
            cv2.imwrite(f'{out}/{pg}_clean_{c["name"]}.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if frac > 0.85 and (x1 - x0) * (y1 - y0) > 40000:
            flags.append((pg, 'clean', c['name'], f'la capa cambia el {frac:.0%} de su caja (¿zona de más?)'))
for f in flags:
    print(*f)
print(len(flags), 'flags; crops in', out)
