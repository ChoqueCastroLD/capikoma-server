#!/usr/bin/env python3
"""EN/PT upload sheets of a chapter from the ES one (same pages and exclusions; renders of each language;
work ids and titles given). make_fichas.py <project> <chapter> '<en title>' '<pt title>'"""
import json, os, sys

V = os.environ.get('CAPIKOMA_ROOT', '/data')  # the library (on the server: /data)
project, ch, t_en, t_pt = sys.argv[1:5]
WORKS = {'en': (2733, 'Steel Ball Run (en)'), 'pt': (2770, 'Steel Ball Run (pt)')}
es = json.load(open(f'{V}/{project}/.capikoma/publish/es/{ch}/ficha.json', encoding='utf-8'))
for l, title in (('en', t_en), ('pt', t_pt)):
    f = {k: es[k] for k in ('number', 'volumeNumber', 'displayNumber', 'publishAt', 'excluded')}
    f['workId'], f['work'] = WORKS[l]
    f['url'] = es.get('url')
    f['title'] = title
    f['pages'] = [{'n': p['n'], 'src': p['src'].replace('/render/es/', f'/render/{l}/')} for p in es['pages']]
    for p in f['pages']:
        assert os.path.exists(os.path.join(V, project, p['src'])), p['src']
    f['status'] = 'ficha creada; falta WebP y validación'
    f['humanReview'] = 'PENDIENTE (revisión del usuario; sin ella no se sube)'
    out = f'{V}/{project}/.capikoma/publish/{l}/{ch}/ficha.json'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(f, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    os.chown(out, 1000, 1000); os.chown(os.path.dirname(out), 1000, 1000)
    print(l, out, len(f['pages']), 'pages')
