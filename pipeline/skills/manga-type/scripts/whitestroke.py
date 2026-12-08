# add a white outline to every item whose bubble (clean, around the box centre) is white: whitestroke.py pg... [--dry]
# size in raw px ~ 0.13 x text size (min 1), so it covers bad-clean leftovers without eating the bubble outline
import os; os.chdir(os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2')); CH = os.environ.get('CH', 'vol1/c001'); LANG = os.environ.get('LANG_T', 'es')  # run from anywhere
import sys, json, cv2, numpy as np
dry = '--dry' in sys.argv
for pg in [a for a in sys.argv[1:] if not a.startswith('--')]:
    p = f'type_{LANG}/{CH}/{pg}.json'; j = json.load(open(p, encoding='utf-8'))
    cl = cv2.imdecode(np.fromfile(f'cleans_upscaled/{CH}/{pg}.webp', np.uint8), 1)
    for i, it in enumerate(j['items']):
        x0, y0, x1, y1 = it['box']; cx, cy = it.get('cx', (x0 + x1) / 2), it.get('cy', (y0 + y1) / 2)
        w, h = (x1 - x0) * .3, (y1 - y0) * .3
        c = cl[int((cy - h) * 4):int((cy + h) * 4), int((cx - w) * 4):int((cx + w) * 4)].reshape(-1, 3)
        white = (c.min(1) > 225).mean() > .85
        sz = it.get('size', j.get('size', 17)); st = it.get('stroke')
        if white and not st:
            it['stroke'] = {'size': max(1, round(sz * .13, 1)), 'color': '#ffffff'}
        print(pg, i, 'WHITE' if white else '-', (it.get('text', '')[:24]).replace('\n', '/'), it.get('stroke', ''))
    if not dry: json.dump(j, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
