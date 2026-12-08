# Reemplaza una página de un capítulo ya subido (PATCH /chapters/:id/pages/:pageId, sin notificar).
# Uso: replace_page.py <ficha.json> <base> <pNNN>   (convierte el PNG de esa página a WebP q92 m6 y la sustituye)
import json, os, sys, urllib.request, urllib.error
from PIL import Image
API = 'https://capibaratraductor.com/api/v1'
KEY = open(os.environ.get('CAPI_KEY_FILE', 'D:/biblioteca/.capi_key')).read().strip()  # the library's .capi_key on the server
ficha_path, base, pg = sys.argv[1], sys.argv[2], sys.argv[3]
f = json.load(open(ficha_path, encoding='utf-8'))
def save(): json.dump(f, open(ficha_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
def call(method, path, body=None):
    req = urllib.request.Request(API + path, method=method, data=None if body is None else json.dumps(body).encode(),
        headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json', 'User-Agent': 'capibara-bot-uploader'})
    try:
        with urllib.request.urlopen(req) as r: return r.status, json.load(r)
    except urllib.error.HTTPError as e: return e.code, json.load(e)
chap = f['chapter']['id']
p = next(p for p in f['pages'] if os.path.splitext(os.path.basename(p['src']))[0] == pg)
dst = os.path.join(base, p['webp'])
Image.open(os.path.join(base, p['src'])).convert('RGB').save(dst, 'WEBP', quality=92, method=6)
st, r = call('GET', f'/chapters/{chap}/pages'); assert r['status'], r
page = next(x for x in r['data']['pages'] if x['number'] == p['n'])
st, r = call('POST', '/uploads', {'files': [{'contentType': 'image/webp', 'size': os.path.getsize(dst)}]}); assert r['status'], r
u = r['data']['uploads'][0]
req = urllib.request.Request(u['uploadUrl'], data=open(dst, 'rb').read(), method='PUT', headers={'Content-Type': u['contentType']})
with urllib.request.urlopen(req, timeout=300) as rr: assert 200 <= rr.status < 300
st, r = call('PATCH', f"/chapters/{chap}/pages/{page['id']}", {'key': u['key']})
print(st, json.dumps(r, ensure_ascii=False)[:400])
if r.get('status'):
    p.setdefault('replaced', []).append({'oldKey': p.get('key'), 'pageId': page['id']}); p['key'] = u['key']; p['webp_bytes'] = os.path.getsize(dst); save()
