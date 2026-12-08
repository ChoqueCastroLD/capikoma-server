import json, os, sys, math
from PIL import Image, ImageDraw, ImageChops, ImageStat
ficha_path = sys.argv[1]; base = sys.argv[2]; sheet = sys.argv[3]
f = json.load(open(ficha_path, encoding='utf-8'))
th = []; worst = (99, None); stale = []
for p in f['pages']:
    png = os.path.join(base, p['src']); js = os.path.splitext(png)[0] + '.json'
    if os.path.exists(js) and os.path.getmtime(png) < os.path.getmtime(js): stale.append(os.path.basename(png))
print('PNG viejos (JSON más nuevo que el PNG, posible "does not fit"):', stale or 'ninguno')
for p in f['pages']:
    a = Image.open(os.path.join(base, p['src'])).convert('RGB'); b = Image.open(os.path.join(base, p['webp'])).convert('RGB')
    s = (a.width // 4, a.height // 4); d = ImageChops.difference(a.resize(s), b.resize(s))
    mse = sum(v * v for v in ImageStat.Stat(d).rms) / 3; psnr = 99 if mse == 0 else 10 * math.log10(255 ** 2 / mse)
    if psnr < worst[0]: worst = (psnr, p['webp'])
    t = b.copy(); t.thumbnail((380 if b.width > b.height else 190, 300)); th.append((p['n'], os.path.basename(p['src']), t))
print('PSNR mínimo %.1f dB en %s' % worst)
cols = 9; cw, ch = 400, 330; rows = math.ceil(len(th) / cols)
S = Image.new('RGB', (cols * cw, rows * ch), 'white'); D = ImageDraw.Draw(S)
for i, (n, name, t) in enumerate(th):
    x, y = (i % cols) * cw, (i // cols) * ch; S.paste(t, (x + (cw - t.width) // 2, y + 5)); D.text((x + 10, y + 310), f'{n}: {name}', fill='red')
S.save(sheet, quality=85); print(sheet)
