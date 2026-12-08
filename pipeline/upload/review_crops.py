#!/usr/bin/env python3
"""Review crops of a chapter's texts: for every ES text, the base (raw at PSD size) | ES | EN | PT renders around
its box (plus the EN/PT boxes), at full resolution scaled to a fixed width. 6 items per image.
  review_crops.py <project> <chapter> <outdir> [pages...]"""
import glob, json, os, sys
import cv2, numpy as np

V = os.environ.get('CAPIKOMA_ROOT', '/data')  # the library (on the server: /data)
project, ch, out = sys.argv[1], sys.argv[2], sys.argv[3]
only = set(sys.argv[4:])
os.makedirs(out, exist_ok=True)
W = 330
for p in sorted(glob.glob(f'{V}/{project}/.capikoma/cache/layers/{ch}/*.json')):
    pg = os.path.basename(p)[:-5]
    if only and pg not in only:
        continue
    g = json.load(open(p))['groups']
    es = [c for c in g.get('lang_es', {}).get('children', []) if c.get('kind') == 'Type' and c.get('bounds')]
    if not es:
        continue
    views = {}
    for l in ('raw', 'es', 'en', 'pt'):
        f = f'{V}/{project}/.capikoma/render/{l}/{ch}/{pg}.png'
        views[l] = cv2.imread(f) if os.path.exists(f) else None
    base = views['raw']
    if base is None:
        continue
    H, Wd = base.shape[:2]
    by = {l: {c['name']: c for c in g.get(f'lang_{l}', {}).get('children', [])} for l in ('en', 'pt')}
    rows = []
    for c in sorted(es, key=lambda c: (c['bounds'][1] // 400, c['bounds'][0])):
        bs = [c['bounds']] + [by[l][c['name']]['bounds'] for l in ('en', 'pt') if c['name'] in by[l] and by[l][c['name']].get('bounds')]
        x0 = min(b[0] for b in bs); y0 = min(b[1] for b in bs); x1 = max(b[0] + b[2] for b in bs); y1 = max(b[1] + b[3] for b in bs)
        m = 70
        x0, y0, x1, y1 = max(0, x0 - m), max(0, y0 - m), min(Wd, x1 + m), min(H, y1 + m)
        if x1 - x0 < 10 or y1 - y0 < 10:
            continue
        tiles = []
        for l in ('raw', 'es', 'en', 'pt'):
            im = views[l]
            t = im[y0:y1, x0:x1] if im is not None else np.full((y1 - y0, x1 - x0, 3), 40, np.uint8)
            t = cv2.resize(t, (W, max(1, int(W * (y1 - y0) / (x1 - x0)))))
            if l != 'raw':
                b = c['bounds'] if l == 'es' else (by[l].get(c['name']) or {}).get('bounds')
                if b:
                    s = W / (x1 - x0)
                    cv2.rectangle(t, (int((b[0] - x0) * s), int((b[1] - y0) * s)), (int((b[0] + b[2] - x0) * s), int((b[1] + b[3] - y0) * s)), (255, 120, 0), 1)
            tiles.append(t)
        r = np.hstack(tiles)
        cv2.putText(r, f'{pg} {c["name"]}', (6, 18), 0, 0.55, (0, 0, 255), 2)
        rows.append(r)
    for k in range(0, len(rows), 6):
        chunk = rows[k:k + 6]
        w = max(r.shape[1] for r in chunk)
        img = np.vstack([cv2.copyMakeBorder(r, 0, 6, 0, w - r.shape[1], 0, value=(255, 255, 255)) for r in chunk])
        cv2.imwrite(f'{out}/{pg}_{k // 6 + 1}.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 82])
print('ok')
