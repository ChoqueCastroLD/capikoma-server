# locate coloured lettering inside white bubbles in the RAW near each item: rawink.py pg items... [grow=15] [dark] [our]
# prints ink colour (median), minAreaRect centre / long / short / angle (raw px), ink bbox
import os; os.chdir(os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2')); CH = os.environ.get('CH', 'vol1/c001'); LANG = os.environ.get('LANG_T', 'es')  # run from anywhere
import cv2, numpy as np, json, sys
pg = sys.argv[1]; items = [int(a) for a in sys.argv[2:] if a.isdigit()]
gr = int(next((a[5:] for a in sys.argv if a.startswith('grow=')), 15))
S = 4
raw = cv2.imdecode(np.fromfile(f'raw/{CH}/{pg}.jpg', np.uint8), 1); H, W = raw.shape[:2]
R = (cv2.imdecode(np.fromfile(f'type_{LANG}/{CH}/{pg}.png', np.uint8), 1) if 'our' in sys.argv else cv2.resize(raw, (W * S, H * S), interpolation=cv2.INTER_CUBIC)).astype(int)  # 'our' = measure the final png
j = json.load(open(f'type_{LANG}/{CH}/{pg}.json', encoding='utf-8'))
white = (R.min(2) > 215).astype(np.uint8)
nearw = cv2.dilate(white, np.ones((9 * S // 2, 9 * S // 2), np.uint8)) > 0
dark = sys.argv.count('dark') > 0
for i in items:
    x0, y0, x1, y1 = j['items'][i]['box']; X0, Y0, X1, Y1 = max(0, x0 - gr) * S, max(0, y0 - gr) * S, min(W, x1 + gr) * S, min(H, y1 + gr) * S
    c = R[Y0:Y1, X0:X1]; sat = c.max(2) - c.min(2)
    ink = ((c.sum(2) < 250) if dark else ((sat > 30) & (c.min(2) < 170) & (((c[..., 0] - c[..., 1] > 25) & (c[..., 0] + 10 >= c[..., 2])) | (c[..., 2] - c[..., 1] > 40)))) & nearw[Y0:Y1, X0:X1]
    n, lab, st, cen = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    keep = np.zeros_like(ink)
    for k in range(1, n):
        if st[k, 4] >= 6 * S: keep |= lab == k
    # biggest cluster: dilate and take the component nearest the box centre
    cl = cv2.dilate(keep.astype(np.uint8), np.ones((10 * S, 10 * S), np.uint8))
    n2, lab2, st2, cen2 = cv2.connectedComponentsWithStats(cl, 8)
    if n2 < 2: print(i, 'none'); continue
    bc = np.array([(x0 + x1) / 2 * S - X0, (y0 + y1) / 2 * S - Y0])
    k = 1 + np.argmax([(keep & (lab2 == q)).sum() for q in range(1, n2)])
    m = keep & (lab2 == k); ys, xs = np.nonzero(m)
    (rx, ry), (rw, rh), ra = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
    if rh > rw: rw, rh, ra = rh, rw, ra + 90
    if ra > 45: ra -= 180
    col = np.median(c[m][:, ::-1], 0).astype(int).tolist()
    print(i, f'col={col} c=({(rx + X0) / S:.1f},{(ry + Y0) / S:.1f}) long={rw / S:.1f} short={rh / S:.1f} ang={ra:.1f} bbox=({(xs.min() + X0) / S:.0f},{(ys.min() + Y0) / S:.0f},{(xs.max() + X0) / S:.0f},{(ys.max() + Y0) / S:.0f})')
    n3, lab3, st3, _ = cv2.connectedComponentsWithStats(cv2.dilate(m.astype(np.uint8), np.ones((S, S), np.uint8)), 8)
    hs = sorted(st3[1:, 3] / S); print('   letters:', n3 - 1, 'heights', [round(h, 1) for h in hs], 'widths', [round(w / S, 1) for w in st3[1:, 2]])
