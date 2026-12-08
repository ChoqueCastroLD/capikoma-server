#!/usr/bin/env python3
"""EN/PT texts of a chapter against the ES ones (PSD único layer caches): missing/extra fragments, empty texts,
fonts outside the library, and texts wider, taller or with more lines than the ES (the c004 review rule).
  audit_langs.py <project> <chapter>  -> prints the flags; writes /tmp/<chapter>_flags.json"""
import glob, json, os, sys

V = os.environ.get('CAPIKOMA_ROOT', '/data')  # the library (on the server: /data)
project, ch = sys.argv[1], sys.argv[2]
fams = {l.split('|')[0].strip() for l in open(f'{V}/fuentes/manifest.txt', encoding='utf-8') if l.strip() and not l.startswith('#')}
flags = []
for p in sorted(glob.glob(f'{V}/{project}/.capikoma/cache/layers/{ch}/*.json')):
    pg = os.path.basename(p)[:-5]
    g = json.load(open(p))['groups']
    es = {c['name']: c for c in g.get('lang_es', {}).get('children', []) if c.get('kind') == 'Type'}
    for lang in ('en', 'pt'):
        cur = {c['name']: c for c in g.get(f'lang_{lang}', {}).get('children', []) if c.get('kind') == 'Type'}
        for n in es:
            if n not in cur:
                flags.append((pg, lang, n, 'falta (no hay texto para este fragmento)'))
        for n, c in cur.items():
            t = (c.get('text') or '')
            st = c.get('style') or {}
            if not t.strip():
                flags.append((pg, lang, n, 'vacío'))
            if st.get('font') and st['font'] not in fams:
                flags.append((pg, lang, n, f"fuente fuera de la biblioteca: {st['font']}"))
            e = es.get(n)
            if not e:
                flags.append((pg, lang, n, 'sobra (no existe en ES)'))
                continue
            eb, cb = e.get('bounds') or [0, 0, 0, 0], c.get('bounds') or [0, 0, 0, 0]
            el, cl = (e.get('text') or '').count('\n') + 1, t.count('\n') + 1
            if cb[2] > eb[2] * 1.06 + 4:
                flags.append((pg, lang, n, f'más ancho que el ES: {cb[2]} vs {eb[2]} px ({t.replace(chr(10), " / ")[:40]})'))
            if cb[3] > eb[3] * 1.12 + 4:
                flags.append((pg, lang, n, f'más alto que el ES: {cb[3]} vs {eb[3]} px'))
            if cl > el + 1:
                flags.append((pg, lang, n, f'{cl} líneas vs {el} en ES'))
            if (st.get('size') or 0) and (e.get('style') or {}).get('size') and st['size'] < (e['style']['size']) * 0.8:
                flags.append((pg, lang, n, f"letra {st['size']} vs {e['style']['size']} en ES (se achicó)"))
for f in flags:
    print(*f)
print(len(flags), 'flags')
json.dump(flags, open(f'/tmp/{ch.replace("/", "_")}_flags.json', 'w'))
