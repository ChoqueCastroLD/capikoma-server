"""grids.py <ch> <page> "x0,y0,x1,y1,z;..." -> <root>/_work/grids.png : zoomed grid tiles side by side (lines every 10 px,
yellow every 50), each tile labelled with its region; read page px = x0 + tile_x / z."""
import sys, os, cv2, numpy as np
ROOT = os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2')
jp = lambda p: p if os.path.exists(p) else p[:-4] + '.png'  # raws may be .jpg (sbr2) or lossless .png
ch, pg, spec = sys.argv[1:4]
img = cv2.imdecode(np.fromfile(jp(f'{ROOT}/raw/{ch}/{pg}.jpg'), np.uint8), 1)
tiles = []
for s in spec.split(';'):
    x0, y0, x1, y1, z = map(int, s.split(','))
    g = cv2.resize(img[y0:y1, x0:x1], None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST); ov = g.copy()
    for v in range((x0 // 10 + 1) * 10, x1, 10):
        cv2.line(ov, ((v - x0) * z, 0), ((v - x0) * z, g.shape[0]), (0, 255, 255) if v % 50 == 0 else (255, 0, 255), 1)
    for v in range((y0 // 10 + 1) * 10, y1, 10):
        cv2.line(ov, (0, (v - y0) * z), (g.shape[1], (v - y0) * z), (0, 255, 255) if v % 50 == 0 else (255, 0, 255), 1)
    g = cv2.addWeighted(ov, 0.4, g, 0.6, 0)
    for v in range((x0 // 50 + 1) * 50, x1, 50):
        cv2.putText(g, str(v), ((v - x0) * z + 2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 3); cv2.putText(g, str(v), ((v - x0) * z + 2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 255, 0), 1)
    for v in range((y0 // 50 + 1) * 50, y1, 50):
        cv2.putText(g, str(v), (2, (v - y0) * z - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 3); cv2.putText(g, str(v), (2, (v - y0) * z - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 255, 0), 1)
    tiles.append(g)
H = max(t.shape[0] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, 6, cv2.BORDER_CONSTANT, value=(40, 40, 40)) for t in tiles]
cv2.imencode('.png', cv2.hconcat(tiles))[1].tofile(f'{ROOT}/_work/grids.png')
