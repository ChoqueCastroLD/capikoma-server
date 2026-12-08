#!/usr/bin/env python3
"""Buscar fuente: Capishot's font.find over the studio's whole library, for people (api/page/font-find) and agents
(match_font). By shapes alone: no model, no OCR, the same zone gives the same list.

The index of 1860 fonts takes about 16 s to build (Capishot builds it twice from cold: the first search registers
fonts, which makes it stale) and can't be saved, so one session keeps it: `fontfind.py serve <root>`, started by the
server, listening on 127.0.0.1 with its port and token in <root>/.capikoma/fontfind.json. It takes one request at a
time, so the session's one active document is safe. A search reads a file of the base (raw or upscale), never a layer
of the page, so what's typed or cleaned can't be in it.

A process with no such server (a test, a script) gets a session of its own: the same answer, slower to start.
"""
import base64, json, os, secrets, socket, sys, tempfile, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from capi import Capi  # noqa: E402

NEED = ('ñÑ', 'áÁ', '¿', '¡')  # what Spanish can't go without: a letter in either case will do (lettering is often all capitals)
GAP_WORD = 'NIÑO'
SAMPLE = '¿Qué pasó, NIÑO?'
LACKING = 1.25  # a font that lacks any of NEED counts as this much farther: it can still be the closest by far
ASKED = 20  # what the finder is asked for: Capishot's most, and what lacking letters and "5 más" reorder and page
WIDTH, HEIGHT = 720, 96  # an option's picture (twice the panel's points)
LETTERS = 52.0  # the height of its capitals there, whatever the zone's, so the five can be compared
MARGIN = 16
FAST = 2.0  # seconds: a search slower than this was building the index


def info_file(root):
    return os.path.join(root, '.capikoma', 'fontfind.json')


def library(root):
    """{family: {style: file under fuentes}} from the served manifest (fonts.py): what a person's app can fetch."""
    out = {}
    try:
        for line in open(os.path.join(root, 'fuentes', 'manifest.txt'), encoding='utf-8'):
            parts = [x.strip() for x in line.split('|')]
            if len(parts) >= 3 and parts[2].startswith('fonts/'):
                out.setdefault(parts[0], {}).setdefault(parts[1], parts[2][len('fonts/'):])
    except OSError:
        pass
    return out


_LACKS = {}


def lacks(path, need=NEED):
    """The letters of `need` the font has no glyph for, or draws as nothing, each as its group's first. '' when it can't
    be read: unknown, not lacking."""
    import fontpick
    from fontTools.ttLib import TTFont
    if path not in _LACKS:
        try:
            cmap = TTFont(path, lazy=True).getBestCmap() or {}
        except Exception:
            _LACKS[path] = ''
            return ''
        has = lambda c: ord(c) in cmap and not fontpick.blank_glyphs(path, c)
        _LACKS[path] = ''.join(g[0] for g in need if not any(has(c) for c in g))
    return _LACKS[path]


def reorder(options):
    """Those lacking letters count as farther. Stable, so equal distances keep the finder's order."""
    far = lambda o: o['distance'] * (LACKING if o.get('lacks') else 1.0)
    return sorted(options, key=far)


def scaled(params, k, plain=False):
    """An option's params at `k` times its size: outline and shadow with it. `plain`: the letters alone."""
    out = {key: v for key, v in params.items() if key != '__roleEffects'}
    out['size'] = params['size'] * k
    if plain:
        out['stroke'] = None
        return out
    if isinstance(params.get('stroke'), dict):
        out['stroke'] = dict(params['stroke'], width=max(1, round(params['stroke']['width'] * k)))
    effects = []
    for name, e in params.get('__roleEffects') or []:
        effects.append([name, dict(e, distance=round(e['distance'] * k)) if 'distance' in e else e])
    if effects:
        out['__roleEffects'] = effects
    return out


class Finder:
    """One Capishot session with the library's index in it."""

    def __init__(self, root, cli=None, read_root=None):
        self.root = os.path.abspath(root)
        self.tmp = tempfile.mkdtemp(prefix='fontfind-')
        self.capi = Capi(read_root or self.root, cli=cli, write_root=self.tmp)
        self.capi.start()
        self.fonts = library(self.root)
        self.base = None  # (path, mtime, size, dpi) of the base open: an upscale takes 200 ms to read
        self.warm()

    def close(self):
        self.capi.close()
        for f in os.listdir(self.tmp):
            os.unlink(os.path.join(self.tmp, f))
        os.rmdir(self.tmp)

    def run(self, command, **params):
        return self.capi.call('engine.execute', command=command, params=params, wait=True)

    def warm(self):
        """The index built, until a search no longer builds it. -> seconds."""
        t0 = time.time()
        self.run('file.new', width=64, height=64, background='#ffffff')
        for _ in range(4):
            t = time.time()
            self.run('font.find', rect=[0, 0, 64, 64])
            if time.time() - t < FAST:
                break
        self.capi.call('doc.close', force=True)
        return time.time() - t0

    def open_base(self, path):
        at = os.stat(path).st_mtime_ns
        if self.base and self.base[:2] == (path, at):
            return self.base
        if self.base:
            self.capi.call('doc.close', force=True)
            self.base = None
        got = self.capi.call('doc.open', path=path)
        dpi = self.capi.call('doc.inspect').get('resolution') or 72
        self.base = (path, at, (got['width'], got['height']), float(dpi))
        return self.base

    def font_path(self, family, style):
        faces = self.fonts.get(family) or {}
        rel = faces.get(style) or next(iter(faces.values()), None)
        return rel, os.path.join(self.root, 'fuentes', rel) if rel else None

    def draw(self, option, words, plain=False):
        """`words` in the option's font and look on its ground: a PNG."""
        p = option['params']
        # (each at the same capitals' height, whatever the zone's; outline and shadow keep their share of it)
        size = LETTERS / option['cap_ratio']
        look = scaled(p, size / max(1.0, option['px']), plain)
        png = os.path.join(self.tmp, 'o.png')
        for again in (True, False):  # (too wide: once more, at the size that fits)
            self.run('file.new', width=WIDTH, height=HEIGHT, background=option['ground'])
            q = self.run('type.create', x=MARGIN, y=(HEIGHT + LETTERS) // 2, text=words, font=option['family'], fontStyle=option['style'], size=size, color=p['color'])
            x0, _, x1, _ = q['bounds']
            if not again or x1 - x0 <= WIDTH - 2 * MARGIN:
                break
            self.capi.call('doc.close', force=True)
            size *= (WIDTH - 2 * MARGIN) / (x1 - x0)
        style = dict(look, size=size, align='left')  # (its own default turns about the anchor, and cuts the words)
        self.run('type.setBubbleStyle', layer=q['layer'], styles={'floating': style, 'bubble': style, 'narration': style})
        self.capi.call('doc.render', path=png)
        self.capi.call('doc.close', force=True)
        with open(png, 'rb') as f:
            return base64.b64encode(f.read()).decode()

    def find(self, req):
        """`req`: path (the base's file), rect (its px) or frac (its share, [x, y, w, h]); k, skip, words, prefer, families,
        plain (no effects), draw (each option's picture)."""
        path, at, (w, h), dpi = self.open_base(req['path'])
        rect = req.get('rect')
        if rect is None:
            f = req['frac']
            rect = [round(f[0] * w), round(f[1] * h), max(1, round(f[2] * w)), max(1, round(f[3] * h))]
        families = req.get('families') or sorted(self.fonts)
        got = self.run('font.find', rect=rect, k=ASKED, families=families, prefer=req.get('prefer') or [])
        plain = bool(req.get('plain'))
        options = []
        for o in got['options']:
            rel, full = self.font_path(o['family'], o['style'])
            o = dict(o, file=rel, lacks=lacks(full) if full else '', caps_only=caps_only(full) if full else False)
            o['px'] = o['params']['size'] * dpi / 72.0
            options.append(o)
        options = reorder(options)
        skip, k = int(req.get('skip') or 0), int(req.get('k') or 5)
        shown = options[skip:skip + k]
        words = (req.get('words') or '').strip() or SAMPLE
        crop = None
        if req.get('draw') and not skip:
            # (the zone itself, to compare with; the base is the active document here)
            png = os.path.join(self.tmp, 'zone.png')
            self.capi.call('doc.render', rect=got['rect'], path=png)
            with open(png, 'rb') as f:
                crop = base64.b64encode(f.read()).decode()
        for o in shown:
            if plain:
                o['params'] = scaled(o['params'], 1.0, True)
                o['gradient'] = o['shadow'] = None
            o['cap_ratio'] = cap_ratio(self.font_path(o['family'], o['style'])[1])
            if req.get('draw'):
                o['png'] = self.draw(o, words, plain)
                if 'ñ' in o['lacks']:
                    # (the word with its letter missing, as the page would show it)
                    o['gap_png'] = self.draw(o, GAP_WORD.replace('Ñ', ' '), plain)
        return {'crop': crop, 'options': shown, 'more': max(0, len(options) - skip - k), 'rect': got['rect'], 'base': [w, h], 'faces': got['faces']}


def closeness(distance):
    """How close, in words, by the same lines as the app's (native/app/src/fontfind.rs)."""
    return 'very close' if distance < 1.0 else 'close' if distance < 1.4 else 'near' if distance < 2.2 else 'far'


def agent_option(o, of_work=False):
    """An option as an agent takes it: `text_style` goes to the tool of that name as it is (raw px), `stroke` to edit_text."""
    import math
    style = {'font': o['family'], 'size': round(o['px'], 1), 'color': o['params']['color']}
    if o.get('gradient'):
        style['gradient'] = {'kind': 'linear', 'angle': 90, 'stops': [[0, o['gradient']['bottom']], [1, o['gradient']['top']]]}
    if o.get('shadow'):
        dx, dy = o['shadow']['offset']
        # (the angle is where the light comes from: the shadow falls the other way)
        style['shadow'] = {'color': o['shadow']['color'], 'angle': round(math.degrees(math.atan2(dy, -dx))), 'distance': round(math.hypot(dx, dy), 1), 'blur': 0, 'spread': 0, 'opacity': 100}
    stroke = o['params'].get('stroke')
    out = {'family': o['family'], 'face': o['style'], 'font_file': o.get('file'), 'size': style['size'], 'close': closeness(o['distance']), 'text_style': style,
           'rotate': o.get('rotation') or 0}
    if stroke:
        out['stroke'] = {'size': stroke['width'], 'color': stroke['color']}
    if of_work:
        out['of_work'] = True
    if o.get('lacks'):
        out['lacks'] = o['lacks']
    if o.get('caps_only'):
        out['caps_only'] = True
    return out


def caps_only(path):
    import fontpick
    return bool(fontpick.caps_only(path))


def cap_ratio(path):
    """Capitals' height over the font's size."""
    import fontpick
    return (fontpick.cap_ratio(path) if path else None) or 0.72


# ---- the server's one session

def serve(root):
    os.makedirs(os.path.join(root, '.capikoma'), exist_ok=True)
    token = secrets.token_hex(16)
    srv = socket.create_server(('127.0.0.1', 0))
    file = info_file(root)
    fd = os.open(file + '.new', os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump({'port': srv.getsockname()[1], 'token': token, 'pid': os.getpid()}, f)
    os.replace(file + '.new', file)  # (before the index is built: who asks waits here, and doesn't build their own)
    box = {'finder': Finder(root)}

    def reload():
        # (a font came or went: the new index is built aside, searches go on meanwhile)
        box['next'] = Finder(root)

    while True:
        conn, _ = srv.accept()
        if box.get('next'):
            box['finder'].close()
            box['finder'] = box.pop('next')
        with conn:
            conn.settimeout(120)
            try:
                f = conn.makefile('rwb')
                req = json.loads(f.readline())
                if req.pop('token', '') != token:
                    continue
                if req.get('reload'):
                    threading.Thread(target=reload, daemon=True).start()
                    out = {'ok': True}
                else:
                    try:
                        out = box['finder'].find(req)
                    except Exception as e:  # (a request's failure is that request's)
                        out = {'error': str(e)}
                f.write(json.dumps(out, ensure_ascii=False).encode() + b'\n')
                f.flush()
            except (OSError, ValueError):
                continue


_own = None


def find(root, req):
    """A search through the server's session; with none running, on a session of this process."""
    global _own
    try:
        with open(info_file(root), encoding='utf-8') as f:
            at = json.load(f)
        with socket.create_connection(('127.0.0.1', at['port']), timeout=2) as s:
            s.settimeout(120)
            f = s.makefile('rwb')
            f.write(json.dumps(dict(req, token=at['token'])).encode() + b'\n')
            f.flush()
            line = f.readline()
        got = json.loads(line) if line else None
    except (OSError, ValueError, KeyError):
        got = None
    if got is None:
        _own = _own or Finder(root)
        return _own.find(req)
    if 'error' in got:
        raise ValueError(got['error'])
    return got


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'serve':
        serve(os.path.abspath(sys.argv[2]))
    else:
        raise SystemExit('fontfind.py serve <root>')
