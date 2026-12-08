import json, os, sys, time, urllib.request, urllib.error
API = 'https://capibaratraductor.com/api/v1'
KEY = open(os.environ.get('CAPI_KEY_FILE', 'D:/biblioteca/.capi_key')).read().strip()  # the library's .capi_key on the server
ficha_path = sys.argv[1]; base = sys.argv[2]
f = json.load(open(ficha_path, encoding='utf-8'))
def save(): json.dump(f, open(ficha_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
def call(method, path, body=None):
    req = urllib.request.Request(API + path, method=method, data=None if body is None else json.dumps(body).encode(),
        headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json', 'User-Agent': 'capibara-bot-uploader'})
    try:
        with urllib.request.urlopen(req) as r: return r.status, json.load(r)
    except urllib.error.HTTPError as e: return e.code, json.load(e)
# 0. el número no debe existir
st, r = call('GET', f"/works/{f['workId']}/chapters?limit=100")
assert r['status'], r
if any(c['number'] == f['number'] for c in r['data']): sys.exit(f"Ya existe el cap {f['number']}: abortado")
# 1. firmar subidas (en orden de lectura)
pending = [p for p in f['pages'] if not p.get('key')]
if pending:
    st, r = call('POST', '/uploads', {'files': [{'contentType': 'image/webp', 'size': os.path.getsize(os.path.join(base, p['webp']))} for p in pending]})
    assert r['status'], r
    ups = r['data']['uploads']
    # 2. subir una por una
    for p, u in zip(pending, ups):
        data = open(os.path.join(base, p['webp']), 'rb').read()
        for attempt in range(3):
            try:
                req = urllib.request.Request(u['uploadUrl'], data=data, method='PUT', headers={'Content-Type': u['contentType']})
                with urllib.request.urlopen(req, timeout=300) as rr: ok = 200 <= rr.status < 300
                if ok: break
            except Exception as e:
                print('  reintento', p['n'], e, flush=True); time.sleep(3)
        else: save(); sys.exit(f"Falló la subida de la página {p['n']}")
        p['key'] = u['key']; save()
        print(f"subida {p['n']}/{len(f['pages'])}: {os.path.basename(p['webp'])} -> {u['key']}", flush=True)
# 3. crear capítulo
body = {'number': f['number'], 'title': f['title'], 'volumeNumber': f['volumeNumber'], 'displayNumber': f['displayNumber'], 'pages': [p['key'] for p in f['pages']]}
if f.get('publishAt'): body['publishAt'] = f['publishAt']
st, r = call('POST', f"/works/{f['workId']}/chapters", body)
print(st, json.dumps(r, ensure_ascii=False))
if r.get('status'): f['chapter'] = r['data']; f['status'] = 'SUBIDO'; save()
