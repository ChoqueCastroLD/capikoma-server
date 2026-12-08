# text vs bubble border on the FINAL png: edgecheck.py pg... [min_clear_raw_px=1.5]
# per bubbled item: clearance = min distance (raw px) from text ink to the bubble's dark outline; cover = outline px hidden by text/stroke
import os; os.chdir(os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2')); CH = os.environ.get('CH', 'vol1/c001'); LANG = os.environ.get('LANG_T', 'es')  # run from anywhere
import cv2, numpy as np, json, sys
args = [a for a in sys.argv[1:] if not a.replace('.', '').isdigit()]
lim = float(next((a for a in sys.argv[1:] if a.replace('.', '').isdigit()), 1.5))
for pg in args:
    cl = cv2.imdecode(np.fromfile(f'cleans_upscaled/{CH}/{pg}.webp', np.uint8), 1)
    out = cv2.imdecode(np.fromfile(f'type_{LANG}/{CH}/{pg}.png', np.uint8), 1)
    H, W = cl.shape[:2]
    j = json.load(open(f'type_{LANG}/{CH}/{pg}.json', encoding='utf-8'))
    diff = (np.abs(out.astype(int) - cl.astype(int)).max(2) > 60)
    dark = cl.astype(int).sum(2) < 250
    for i, it in enumerate(j['items']):
        x0, y0, x1, y1 = it['box']; ba = (x1 - x0) * (y1 - y0) * 16
        seed = (int(it.get('cx', (x0 + x1) / 2) * 4), int(it.get('cy', (y0 + y1) / 2) * 4))
        m = np.ones((H + 2, W + 2), np.uint8)  # fill only inside a window around the box (leaky outlines, bubbles open to the gutter)
        g = max(x1 - x0, y1 - y0) * 0.6
        m[1 + max(0, int((y0 - g) * 4)):1 + int((y1 + g) * 4), 1 + max(0, int((x0 - g) * 4)):1 + int((x1 + g) * 4)] = 0
        cv2.floodFill(cl.copy(), m, seed, 0, (14,) * 3, (14,) * 3, cv2.FLOODFILL_MASK_ONLY | (255 << 8) | 4)
        A = cv2.morphologyEx((m[1:-1, 1:-1] == 255).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        inbox = A[y0 * 4:y1 * 4, x0 * 4:x1 * 4].mean()
        if inbox < 0.5:  # the text box is not mostly one flat region -> free text over art
            print(pg, i, f'skip (free text, box fill {inbox:.2f})', it['text'][:20].replace('\n', '/')); continue
        ys, xs = np.nonzero(A); bx0, by0, bx1, by1 = xs.min() - 40, ys.min() - 40, xs.max() + 40, ys.max() + 40
        sl = (slice(max(by0, 0), by1), slice(max(bx0, 0), bx1))
        a, d, o = A[sl], diff[sl], out[sl]
        ink = d & (o.min(2) < 200) & ~dark[sl] & (cv2.dilate(a, np.ones((13, 13), np.uint8)) > 0)  # this bubble's coloured/dark text (not the white stroke)
        near = (cv2.dilate(a, np.ones((41, 41), np.uint8)) > 0) & ~(cv2.erode(a, np.ones((41, 41), np.uint8)) > 0)
        edge = dark[sl] & near & (a == 0)                           # the outline stroke around the bubble
        dist = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 5)
        ins = ink & (a > 0); outs = ink & (a == 0)
        clear = dist[ink].min() / 4 if ink.any() and edge.any() else 99
        ring = cv2.dilate(a, np.ones((21, 21), np.uint8)) & ~a.astype(bool)
        cover = int((d & dark[sl] & (ring > 0)).sum() / 16)
        bad = clear < lim or outs.sum() > 16 or cover > 3
        print(pg, i, 'BAD ' if bad else 'ok  ', f'clear={clear:.1f} out={outs.sum()//16} cover={cover}', it['text'][:22].replace('\n', '/'))
