# rank fonts by shape match against a binary mask of original lettering lines (white glyphs on black)
import os; os.chdir(os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2')); CH = os.environ.get('CH', 'vol1/c001'); LANG = os.environ.get('LANG_T', 'es')  # run from anywhere
import cv2, numpy as np, glob, sys, json
from PIL import Image, ImageDraw, ImageFont
mask = cv2.imread(sys.argv[1], 0) > 127
spec = json.loads(sys.argv[2])  # [[y0,y1,"TEXT"],...]
out = sys.argv[3]
lines = []
for y0, y1, t in spec:
    m = mask[y0:y1]; ys, xs = np.nonzero(m)
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    lines.append((t, m))
def score(ff):
    tot = 0
    for t, m in lines:
        F = ImageFont.truetype(ff, 120)
        im = Image.new('L', (int(F.getlength(t)) + 200, 300), 0)
        ImageDraw.Draw(im).text((50, 50), t, font=F, fill=255)
        a = np.array(im) > 127; ys, xs = np.nonzero(a)
        if not len(ys): return 0
        a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
        ra, rm = a.shape[1] / a.shape[0], m.shape[1] / m.shape[0]
        a = cv2.resize(a, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA)
        A, M = cv2.GaussianBlur(a, (0, 0), 1.5), cv2.GaussianBlur(m, (0, 0), 1.5)
        iou = np.minimum(A, M).sum() / np.maximum(A, M).sum()
        tot += iou * min(ra, rm) / max(ra, rm)
    return tot / len(lines)
res = []
fs = sorted(set(glob.glob('D:/biblioteca/fuentes/**/*.[ot]tf', recursive=True) + glob.glob('D:/biblioteca/fuentes/**/*.[OT]TF', recursive=True)))
seen = set()
for ff in fs:
    try:
        nm = ImageFont.truetype(ff, 20).getname()
        if nm in seen: continue
        seen.add(nm); res.append((score(ff), ff, ' '.join(nm)))
    except Exception: pass
res.sort(reverse=True)
with open(out, 'w', encoding='utf-8') as f:
    for s, ff, nm in res: f.write(f'{s:.3f}\t{nm}\t{ff}\n')
