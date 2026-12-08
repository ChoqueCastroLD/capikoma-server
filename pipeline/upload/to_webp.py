import json, os, sys
from PIL import Image
ficha_path = sys.argv[1]; base = sys.argv[2]
f = json.load(open(ficha_path, encoding='utf-8'))
out_dir = os.path.join(os.path.dirname(ficha_path), 'webp'); os.makedirs(out_dir, exist_ok=True)
for p in f['pages']:
    src = os.path.join(base, p['src'])
    dst = os.path.join(out_dir, f"{p['n']:03d}_{os.path.splitext(os.path.basename(src))[0]}.webp")
    im = Image.open(src).convert('RGB')
    im.save(dst, 'WEBP', quality=92, method=6)
    chk = Image.open(dst); chk.load()
    assert chk.size == im.size, (dst, chk.size, im.size)
    p['webp'] = os.path.relpath(dst, base).replace(os.sep, '/'); p['webp_bytes'] = os.path.getsize(dst); p['size'] = list(im.size)
    print(p['n'], os.path.basename(dst), im.size, round(p['webp_bytes']/1e6, 2), 'MB', flush=True)
json.dump(f, open(ficha_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
print('total', round(sum(p['webp_bytes'] for p in f['pages'])/1e6, 1), 'MB  max', round(max(p['webp_bytes'] for p in f['pages'])/1e6, 2), 'MB')
