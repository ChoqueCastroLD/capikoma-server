# build_lang.py <lang> <ch>  -> type_<lang>/<ch>/*.json from type_es + _work/tr_<chname>_<lang>.py
import sys, json, glob, os, importlib.util
from PIL import ImageFont
lang, ch = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location('tr', f'_work/tr_{ch.split("/")[-1]}_{lang}.py'); tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
F = 'D:/biblioteca/fuentes/'
SUB = {'CC Wild Words Int Italic.ttf': F + 'Fuentes Para Manga & Comic/CC Astro City Int Italic.ttf',
       'CC Wild Words Int Bold Italic.ttf': F + 'Fuentes Para Manga & Comic/CC Astro City Int Bold Italic.ttf',
       'Wild Words Bold Italic.ttf': F + 'Fuentes Para Manga & Comic/CC Astro City Int Bold Italic.ttf',
       'TOONISH.ttf': F + '1. Diálogos Principales/b. Puntas/Komika_Title.ttf'}
_fc = {}
def missing(fn, text):
    if fn not in _fc:
        f = ImageFont.truetype(fn, 60); _fc[fn] = (f, {bytes(f.getmask('\ue123')), bytes(f.getmask('\u0378'))})
    f, nd = _fc[fn]
    return [c for c in set(text) if c.strip() and c not in '*' and (bytes(f.getmask(c)) in nd or f.getbbox(c)[2] == 0)]
os.makedirs(f'type_{lang}/{ch}', exist_ok=True)
for p in sorted(glob.glob(f'type_es/{ch}/*.json')):
    pg = os.path.basename(p)[:-5]
    d = json.load(open(p, encoding='utf-8'))
    its = d.get('items', []) + d.get('free_items', [])
    tx = tr.T.get(pg, [])
    assert len(tx) == len(its), (pg, len(tx), len(its))
    for it, t in zip(its, tx):
        it['text'] = t
        fn = it.get('font', d['font'])
        m = missing(fn, t)
        if m:
            sub = SUB.get(os.path.basename(fn))
            print(f'{pg}: {os.path.basename(fn)} lacks {"".join(sorted(m))}', '->', os.path.basename(sub) if sub else 'NO SUB')
            if sub:
                it['font'] = sub; m2 = missing(sub, t)
                if m2: print('   sub still lacks', ''.join(m2))
    json.dump(d, open(f'type_{lang}/{ch}/{pg}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('built', lang, ch)
