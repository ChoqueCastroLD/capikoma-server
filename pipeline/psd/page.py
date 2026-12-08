#!/usr/bin/env python3
"""The page PSD (docs/psd-unico.md): one Capishot PSD per page, groups base / clean / lang_es / lang_en / lang_pt,
layers `raw` and `fragment_N_K` (N in manga reading order, K = part).

    page.py init     <project> <vol/ch> <page>              raw -> PSD at the raw's size with the standard groups
    page.py migrate  <project> <vol/ch> <page>              old files (cleans_upscaled, boxes, type_xx JSON) -> PSD
    page.py render   <project> <vol/ch> <page> [view ...]    views raw, clean, es, en, pt -> render/<view>/<ch>/<page>.png
    page.py validate <project> <vol/ch> <page>              group / layer names (exit 1 with the problems)
    page.py layers   <project> <vol/ch> <page>              the layer tree as JSON (Capikoma; also cached)
    page.py edit     <project> <vol/ch> <page> <ops.json|->   edits (texts, clean zones, deletions), then renders
    page.py auto     <project> <vol/ch> <page>              new page: one AI read (texts, es/en/pt) + clean + type
    page.py restore  <project> <vol/ch> <page> <history id>   put back a previous version of the PSD
    page.py flush    <project> <vol/ch> <page>                writes the PSD the page's session holds unsaved (op log)
    page.py live     <project> <vol/ch> <page>                the page's live-op applier: a batch a line on stdin, a reply a line
    page.py kit      <project> <vol/ch> <page>              light PSD for the browser editor (text groups + empty clean)

Root = $CAPIKOMA_ROOT (default /data). Capishot: $CAPISHOT_CLI; fonts: $XDG_DATA_HOME/fonts (see fonts.py).
"""
import copy, json, os, re, subprocess, sys, tempfile, time, zlib
import cv2, numpy as np

# (OpenCV's own threads: a job's work is pages side by side, and each process at every core made a load of 40 on 14 cores with no gain: the bench's numbers in .bench/ch1)
cv2.setNumThreads(int(os.environ.get('CAPIKOMA_CV_THREADS') or 2))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import logging  # noqa: E402
logging.getLogger('fontTools').setLevel(logging.ERROR)  # (its words on a font's table, "1 extra bytes in post.stringData array", in each job's log)
import capi  # noqa: E402
from capi import Capi, CapiError  # noqa: E402
import ocr  # noqa: E402
import layout  # noqa: E402
import hints  # noqa: E402
import textmask  # noqa: E402
import versions  # noqa: E402
import threading as _threading

_OUT = _threading.Lock()


def print(*a, sep=' ', end='\n', file=None, flush=True):  # noqa: A001
    """print with one write per line under a lock: the steps that run side by side (the translation, the fonts,
    Manga LaMa) must not cut each other's lines in the log Capikoma reads."""
    f = file or sys.stdout
    with _OUT:
        f.write(sep.join(map(str, a)) + end); f.flush()

ROOT = os.environ.get('CAPIKOMA_ROOT', '/data')
GROUPS = ['base', 'clean', 'lang_es', 'lang_en', 'lang_pt']  # bottom to top
LANGS = ['es', 'en', 'pt']
VIEWS = {'raw': ['base'], 'clean': ['base', 'clean'], **{l: ['base', 'clean', f'lang_{l}'] for l in LANGS}}
SAVED_VISIBLE = {'base', 'clean', 'lang_es'}
FRAG = re.compile(r'^fragment_(\d+)_(\d+)$')
RAW_EXTS = ('jpg', 'jpeg', 'png', 'webp')
TYPESET = os.environ.get('CAPIKOMA_TYPESET', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'skills', 'manga-type', 'scripts', 'typeset.py'))
rd = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
_RAW_READ = {}


def raw_image(path):
    """A page's raw, read once in this job and not to be written on: a PNG takes a third of a second, and lettering asks for
    the page's items after each text."""
    key = (path, os.path.getmtime(path))
    got = _RAW_READ.get(key)
    if got is None:
        _RAW_READ.clear()
        got = _RAW_READ[key] = rd(path)
        got.flags.writeable = False
    return got


# ---------------------------------------------------------------- paths

def proj_dir(project):
    return os.path.join(ROOT, project)


def raw_path(project, ch, pg):
    for e in RAW_EXTS:
        p = os.path.join(proj_dir(project), 'raw', ch, f'{pg}.{e}')
        if os.path.exists(p):
            return p
    raise SystemExit(f'no raw for {project}/{ch}/{pg}')


def psd_path(project, ch, pg):
    return os.path.join(proj_dir(project), 'pages', ch, f'{pg}.psd')


def render_path(project, view, ch, pg):
    """Views of the PSD (raw, clean, es, en, pt): a disposable cache, rebuilt from the PSD."""
    return os.path.join(proj_dir(project), '.capikoma', 'render', view, ch, f'{pg}.png')


_TRACE = [0]


def trace(**kw):
    """A step of the work for Capikoma to show (one JSON per line in the job's log, prefixed @@capikoma). `i` orders
    them (microseconds, always growing, also across the steps of a job), so a reader that only sees the log's tail
    still knows which it already had."""
    import time
    _TRACE[0] = max(_TRACE[0] + 1, int(time.time() * 1e6))
    print('@@capikoma ' + json.dumps({'i': _TRACE[0], **kw}, ensure_ascii=False), flush=True)


def rules(project):
    """<project>/rules.yaml: the work's options, translation rules and glossary (with its tags, the only
    thing that lives outside the PSDs). Read-only here: nothing in it rewrites a PSD."""
    p = os.path.join(proj_dir(project), 'rules.yaml')
    try:
        st = os.stat(p)
    except OSError:
        return {}
    # (read once while the file is unchanged: a page_auto job asked it 91 times, half a second of YAML; a copy each
    # time, as a fresh read was)
    key = (p, st.st_mtime_ns, st.st_size)
    if _RULES.get('key') != key:
        import yaml
        with open(p, encoding='utf-8') as f:
            _RULES.update(key=key, value=yaml.safe_load(f) or {})
    import copy
    return copy.deepcopy(_RULES['value'])


_RULES = {}


def is_color(img):
    """MangaJaNai's test: a page is colour when its channels spread more than 12 levels somewhere that matters."""
    small = cv2.resize(img, (max(1, img.shape[1] // 4), max(1, img.shape[0] // 4)), interpolation=cv2.INTER_AREA).astype(np.int16)
    spread = small.max(2) - small.min(2)
    return float(np.percentile(spread, 99)) > 12


def grey_fill(im):
    """A BGR or BGRA picture with its colour taken out, its alpha kept: Manga LaMa's fill for a page with none."""
    out = im.copy()
    out[..., :3] = cv2.cvtColor(np.ascontiguousarray(im[..., :3]), cv2.COLOR_BGR2GRAY)[..., None]
    return out


def chown(p):
    if not hasattr(os, 'chown'):  # (Windows: nothing to hand over)
        return
    try:
        os.chown(p, 1000, 1000)
    except (PermissionError, FileNotFoundError):
        pass


def makedirs_for(p):
    d = os.path.dirname(p)
    os.makedirs(d, exist_ok=True)
    while d.startswith(ROOT) and d != ROOT:
        chown(d); d = os.path.dirname(d)


# ---------------------------------------------------------------- layer tree

def _masks(l):
    """A layer's masks, when it has them (a fade's layer mask, a panel clip's vector mask)."""
    return {k: True for k, v in (('mask', l.get('hasMask')), ('vector_mask', l.get('hasVectorMask'))) if v}


def tree(c):
    """{group name: {'id', 'visible', 'children': [{'id','name','kind','bounds','visible'}]}} plus stray layers."""
    out, stray = {}, []
    for l in c.inspect()['layers']:
        if l.get('kind') == 'Group':
            out[l['name']] = {'id': l['id'], 'visible': l.get('visible', True), **_masks(l),
                              'children': [{**{k: ch.get(k) for k in ('id', 'name', 'kind', 'bounds', 'visible')}, **_masks(ch)} for ch in (l.get('children') or [])]}
        else:
            stray.append({**{k: l.get(k) for k in ('id', 'name', 'kind', 'bounds')}, 'visible': l.get('visible', True)})
    if stray:
        out['_stray'] = {'children': stray}
    return out


def problems(t):
    """What breaks the naming contract (docs/psd-unico.md)."""
    bad = []
    for g in GROUPS:
        if g not in t:
            bad.append(f'missing group {g}')
    for g, v in t.items():
        if g == '_stray':
            bad += [f"layer outside a group: {l['name']!r}" for l in v['children']]
            continue
        if g not in GROUPS:
            bad.append(f'unknown group {g!r}')
            continue
        names = [ch['name'] for ch in v['children']]
        if g == 'base':
            if names != ['raw']:
                bad.append(f'base must hold exactly one layer "raw", has {names}')
            continue
        seen = set()
        for ch in v['children']:
            if g == 'clean' and (ch['name'] == MY_CLEAN or str(ch['name'] or '').startswith('retoque_')):
                pass  # (the person's own clean page and retouches: named so, not by a fragment)
            elif not FRAG.match(ch['name'] or ''):
                bad.append(f"{g}: bad layer name {ch['name']!r} (fragment_N_K; in clean also retoque_<anything>)")
            elif ch['name'] in seen:
                bad.append(f"{g}: duplicate {ch['name']}")
            seen.add(ch['name'])
            if g == 'clean' and ch['kind'] not in ('Pixel', 'SmartObject'):
                bad.append(f"clean: {ch['name']} is a {ch['kind']} layer")
    return bad


def set_views(c, t, visible):
    """The groups `visible` shown, the others hidden. A layer outside the named groups (a stray at the top, an unknown
    group: `problems` says them) never shows in a view, the raw least of all; it is back as it was only with every group."""
    for g in GROUPS:
        if g in t:
            c.run('layer.setProps', layer=t[g]['id'], visible=g in visible)
    every = set(GROUPS) <= set(visible)
    for l in [v for g, v in t.items() if g not in GROUPS and g != '_stray'] + t.get('_stray', {}).get('children', []):
        c.run('layer.setProps', layer=l['id'], visible=every and l.get('visible', True))


RENDER_SIDE = 2048  # (doc.render's largest side in automation)


def render_view(c, visible, path, box=None):
    """What the groups `visible` show, saved to `path`: the page (a PPM: the same pixels as a PNG, 3 times faster out
    and in), or only `box` (PSD px [x0, y0, x1, y1]) of it (a PNG, doc.render of that region: a page at x2 renders in
    0.25 s whatever it shows, a balloon's box of it in a few ms, the same pixels). The document is left as it was
    (every group shown): no change counted, a view rendered before is still right."""
    n, ins = getattr(c, 'changes', None), getattr(c, '_inspected', None)
    t = tree(c)
    set_views(c, t, visible)
    try:
        if box is None:
            c.call('doc.save', path=path)
        else:
            x0, y0, x1, y1 = [int(v) for v in box]
            if x1 - x0 <= RENDER_SIDE and y1 - y0 <= RENDER_SIDE:
                c.call('doc.render', rect=[x0, y0, x1 - x0, y1 - y0], path=path)
            else:
                # (a session renders at most RENDER_SIDE px a side: a bigger box in tiles)
                out = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
                for ty in range(y0, y1, RENDER_SIDE):
                    for tx in range(x0, x1, RENDER_SIDE):
                        w, h = min(RENDER_SIDE, x1 - tx), min(RENDER_SIDE, y1 - ty)
                        c.call('doc.render', rect=[tx, ty, w, h], path=path)
                        out[ty - y0:ty - y0 + h, tx - x0:tx - x0 + w] = cv2.imread(path)
                cv2.imwrite(path, out)
    finally:
        set_views(c, t, set(GROUPS))
        if n is not None:
            c.changes, c._inspected = n, ins


# ---------------------------------------------------------------- building blocks

def upscale_model(img, scale):
    """Colour pages: IllustrationJaNai V3 detail (FDAT, the model the team used); grayscale: MangaJaNai by height."""
    return f'illustrationjanai-v3-detail-{scale}x' if is_color(img) else 'auto'


def base_cache(raw):
    """<project>/.capikoma/base/<ch>/<page>.png: the raw's upscale, reused while the raw doesn't change."""
    rel = os.path.relpath(raw, ROOT).split(os.sep)
    project, ch_parts, name = rel[0], rel[2:-1], os.path.splitext(rel[-1])[0]
    return os.path.join(ROOT, project, '.capikoma', 'base', *ch_parts, f'{name}.png')


def base_log_path(raw):
    """Where a page's base keeps where it came from (`<work>/.capikoma/base/<ch>/<pg>.json`), from its raw's path."""
    parts = os.path.abspath(raw).split(os.sep)
    if 'raw' not in parts[:-1]:
        return None
    i = len(parts) - 1 - parts[::-1].index('raw')
    rel = os.path.splitext(os.sep.join(parts[i + 1:]))[0]
    return os.path.join(os.sep.join(parts[:i]), '.capikoma', 'base', rel + '.json')


def base_note(raw, source, at=None, inside=None):
    """The page's base is now `source`: raw (the raw itself, at its size), upscale (an AI upscale from a PC or an image
    the person uploaded), upscale_clean (an AI upscale of the clean view: the clean layers `inside` are part of it now),
    or resize on a page enlarged without AI before that stopped. A list, so a revert finds what it was."""
    import time
    p = base_log_path(raw)
    if not p:
        return
    try:
        with open(p, encoding='utf-8') as fh:
            log_ = json.load(fh)
    except Exception:
        log_ = []
    log_.append({'at': int(at if at is not None else time.time() * 1000), 'source': source})
    if inside:
        log_[-1]['inside'] = list(inside)
    makedirs_for(p)
    with open(p, 'w', encoding='utf-8') as fh:
        json.dump(log_[-50:], fh)
    chown(p)


SPANISH_NEEDS = 'áéíóúñüÁÉÍÓÚÑ¡¿'
_FONT_LACKS = {}


def font_lacks(path):
    """The letters Spanish needs that a font file has no glyph for ("Ó ¡"), '' when it has them all or can't be read
    (Komika Title - Axis has no Ó: «RELACION» on a page)."""
    path = str(path or '')
    if path not in _FONT_LACKS:
        try:
            from fontTools.ttLib import TTFont
            cmap = TTFont(path, fontNumber=0, lazy=True).getBestCmap() or {}
            # (and the ones it maps to an empty glyph: Fighting Wordz says it has Ó and draws nothing, «VOMITO» on
            # Fire Punch p037)
            import fontpick
            blank = fontpick.blank_glyphs(path, ''.join(c for c in SPANISH_NEEDS if ord(c) in cmap)) if cmap else ''
            _FONT_LACKS[path] = ' '.join(c for c in SPANISH_NEEDS if ord(c) not in cmap or c in blank)
        except Exception:  # noqa: BLE001
            _FONT_LACKS[path] = ''
    return _FONT_LACKS[path]


def font_lacks_for(family, text):
    """The letters of `text` that the font `family` has no glyph for -> [letters]."""
    fam = str(family or '').lower()
    if not fam or not text:
        return []
    path = next((str(fp) for f, fp in font_index() if f.lower() == fam), '') or next((str(fp) for f, fp in font_index() if fam.startswith(f.lower())), '')
    return [c for c in font_lacks(path).split() if c in text] if path else []


def base_log(raw):
    try:
        with open(base_log_path(raw) or '', encoding='utf-8') as fh:
            return json.load(fh)
    except Exception:
        return []


def base_inside(raw):
    """What the base holds of the page's cleaning (an upscale of the clean view flattened those layers into it): (when,
    the layers' names). (0, []) for any other base."""
    log_ = base_log(raw)
    return (log_[-1].get('at', 0), log_[-1].get('inside') or []) if log_ else (0, [])


def items_in_base(raw):
    """The items whose clean is part of the base: done, and not to be done again on their own."""
    return {n for n in (fragment_n(x) for x in base_inside(raw)[1]) if n is not None}


def base_entry_at(raw, ms, changed_it=True):
    """The base's note in the history version saved at `ms`. A version is saved before its change: one saved by a change of
    the base (`changed_it`) holds the note before that change's own. None: nothing noted that far back."""
    before = [e for e in base_log(raw) if e.get('at', 0) <= ms]
    if changed_it:
        before = before[:-1]
    return before[-1] if before else None


def base_source_at(raw, ms):
    """What the base was in the history version saved at `ms` by a change of the base."""
    e = base_entry_at(raw, ms)
    return e['source'] if e else None


def inside_mask_path(raw):
    """Where the cleaning inside the base is on the page: a mask, beside the base's notes."""
    return (base_log_path(raw) or '')[:-5] + '.inside.png'


def note_inside_mask(project, ch, pg, raw):
    """Before the base changes: what the clean layers changed on the page (the clean view against the base, both at their
    size), added to what an earlier flatten left. raw_look puts the raw back only there: an AI's upscale differs from
    anything of ours on every edge, so outside the cleaning the base must be its own comparison."""
    a, b = cv2.imread(render_path(project, 'raw', ch, pg)), cv2.imread(render_path(project, 'clean', ch, pg))
    if a is None or b is None or a.shape != b.shape:
        return
    m = ((a != b).any(2) * 255).astype(np.uint8)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    p = inside_mask_path(raw)
    old = cv2.imread(p, cv2.IMREAD_GRAYSCALE) if base_inside(raw)[1] else None
    if old is not None:
        m |= cv2.resize(old, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST)
    makedirs_for(p); cv2.imwrite(p, m); chown(p)


def raw_look(project, ch, pg, raw_img=None):
    """The page before any cleaning, at the page's size: its base; when the base holds the cleaning (upscale_clean), that
    base with the raw enlarged back where the cleaning went. What compares the raw's letters with the clean takes this."""
    raw = raw_path(project, ch, pg)
    view = cv2.imread(render_path(project, 'raw', ch, pg))
    if not base_inside(raw)[1] or view is None:
        return view
    im = raw_img if raw_img is not None else cv2.imread(raw)
    if view.shape[:2] != im.shape[:2]:
        im = cv2.resize(im, (view.shape[1], view.shape[0]), interpolation=cv2.INTER_CUBIC)
    m = cv2.imread(inside_mask_path(raw), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return im
    m = cv2.resize(m, (view.shape[1], view.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    out = view.copy()
    out[m] = im[m]
    return out


def new_document(c, raw, log=print):
    """Opens the raw, at its own size and with its own pixels, and lays out the empty groups; returns the tree.
    Nothing enlarges a page unless the person asks (Escalar con IA, an image of theirs: edit `rebase`)."""
    trace(stage='upscale', state='skip')
    c.call('doc.open', path=os.path.abspath(raw))
    base_note(raw, 'raw')
    ensure_rgb(c, log)
    # typeset.py sizes are pt at 72 ppi (1 pt = 1 px), the convention of every PSD the team made: set it, no resampling
    c.run('image.imageSize', resolution=72, resample='none')
    first = c.inspect()['layers'][0]['id']
    try:
        c.run('layer.new.layerFromBackground')
    except CapiError:
        pass  # already a plain layer
    first = c.inspect()['layers'][0]['id']
    c.run('layer.setProps', layer=first, name='raw')
    # each group made over the raw layer, the top one first: a new group goes into a selected group in Capishot
    # 0.13 (made one after the other, each inside the last: base held raw and clean, the languages lost inside, and
    # every page failed on lang_es)
    ids = {}
    for g in reversed(GROUPS):
        c.run('layer.select', layer=first)
        ids[g] = c.run('layer.new.group', name=g)['layer']
    c.run('layer.moveTo', layer=first, target=ids['base'], position='into')
    return tree(c)


def ensure_rgb(c, log=print):
    """The document in RGB 8-bit. A raw in indexed colour (a palette PNG) or grayscale opens as such; Capishot edits
    it as RGB but saves it back in its own mode, and an indexed PSD is flat: every layer (the clean, the texts) was
    lost on save (Hiyoku Renri c001, 23 of 26 pages)."""
    ins = c.inspect()
    mode = str(ins.get('mode') or '').lower()
    if mode and mode != 'rgb':
        c.run('image.mode.rgb')
        log(f'the document was {ins.get("mode")}: set to RGB (an indexed PSD is saved flat)')
    if int(ins.get('depth') or 8) != 8:
        c.run('image.mode.bits8')


def add_raster(c, group_id, png, x, y, name):
    """A PNG (with alpha) as a pixel layer `name` at (x, y) inside the group."""
    h, w = cv2.imread(png, cv2.IMREAD_UNCHANGED).shape[:2]
    c.run('layer.select', layer=group_id)
    p = c.call('doc.place', path=os.path.abspath(png), fit=False, center=[x + w / 2, y + h / 2])
    lid = p['layer']
    c.run('layer.rasterize.smartObject')
    c.run('layer.setProps', layer=lid, name=name)
    c.run('layer.moveTo', layer=lid, target=group_id, position='into')
    return lid


def add_text(c, group_id, steps, name):
    """One text: typeset.py's commands for it (type.create first), as layer `name` inside the group."""
    c.run('layer.select', layer=group_id)
    lid = None
    for cmd, params in steps:
        if cmd == 'type.create':
            params = dict(params, name=name)
            lid = c.run(cmd, **params)['layer']
        else:
            c.run(cmd, **params)
    if lid is not None:
        c.run('layer.moveTo', layer=lid, target=group_id, position='into')
        upright_lines(c, lid, next((p.get('align') for cmd, p in steps if cmd == 'type.create'), None) or 'center')
    return lid


def lines_lean(inf):
    """A point text's lean (type.info's transform, its turn taken off): how far right (text units) a line moves per
    unit down. A leaned transform moves each line, so a centred block's axis leans with its letters; 0 upright."""
    a, b, c_, d = (inf.get('transform') or [1, 0, 0, 1])[:4]
    th = np.arctan2(b, a)
    sx = np.cos(th) * a + np.sin(th) * b
    return float((np.cos(th) * c_ + np.sin(th) * d) / sx) if abs(sx) > 1e-9 else 0.0


def _marked(st, base):
    """A run's style set apart from the text's own: bold (faux or a bold face) or another face."""
    face = lambda x: ((x or {}).get('font_family'), ((x or {}).get('font_style') or '').lower())
    bold = lambda x: bool((x or {}).get('faux_bold')) or 'bold' in ((x or {}).get('font_style') or '').lower()
    return bold(st) != bold(base) or face(st) != face(base)


def marked_runs(inf):
    """A text's runs set apart from its first, most common style (a word in bold, «LEÑA»): [(start, end, style)]."""
    runs = [r for r in inf.get('runs') or [] if r.get('end', 0) > r.get('start', 0)]
    if len(runs) < 2:
        return []
    from collections import Counter
    n = Counter()
    for r in runs:
        n[json.dumps(r.get('style') or {}, sort_keys=True)] += r['end'] - r['start']
    base = json.loads(n.most_common(1)[0][0])
    return [(r['start'], r['end'], r.get('style') or {}) for r in runs if _marked(r.get('style'), base)]


def common_style(inf):
    """A text's most common run style (what its words are set in, apart from the marked ones)."""
    from collections import Counter
    n = Counter()
    for r in inf.get('runs') or []:
        n[json.dumps(r.get('style') or {}, sort_keys=True)] += max(0, r.get('end', 0) - r.get('start', 0))
    return json.loads(n.most_common(1)[0][0]) if n else {}


def marked_words(c, lang, name):
    """The words of language `lang`'s text `name` set apart (bold or another face). -> [words]."""
    lay = find(tree(c), f'lang_{lang}', name)
    if not lay:
        return []
    inf = c.run('type.info', layer=lay['id']) or {}
    text = (inf.get('text') or '').replace('\r', '\n')
    return [w for w in (text[a:b].strip() for a, b, _ in marked_runs(inf)) if w]


def lines_align(inf):
    """How a point text's lines line up: its paragraphs' alignment ('center', 'left', 'right'); lines set left by
    upright_lines (start indents on a leaned text) say the alignment they were set for."""
    al = ((inf.get('paragraphs') or [{}])[0].get('style') or {}).get('align') or 'Center'
    ls = inf.get('lines') or []
    if al != 'Left' or len(ls) < 2 or not any(abs(l['x0']) > 0.01 for l in ls):
        return {'Left': 'left', 'Right': 'right'}.get(al, 'center')
    h = lines_lean(inf)
    spread = lambda ref: float(np.ptp([ref(l) + h * l['baseline'] for l in ls]))
    return min(('center', 'left', 'right'), key=lambda k: spread({'center': lambda l: (l['x0'] + l['x1']) / 2,
                                                                  'left': lambda l: l['x0'], 'right': lambda l: l['x1']}[k]))


_PS_NAMES = {}


def _ps_name(p):
    """A library font file's PostScript name ('' when unreadable)."""
    if p not in _PS_NAMES:
        try:
            from fontTools.ttLib import TTFont
            _PS_NAMES[p] = TTFont(font_file(p), lazy=True, fontNumber=0)['name'].getDebugName(6) or ''
        except Exception:
            _PS_NAMES[p] = ''
    return _PS_NAMES[p]


def run_font_path(st):
    """The library file a type run's style ({font_family, postscript_name}) draws in, or None."""
    fam = [p for f, p in font_index() if f == st.get('font_family')]
    got = next((p for p in fam if _ps_name(p) == st.get('postscript_name')), None) or (fam[0] if len(fam) == 1 else None)
    return font_file(got) if got else None


def open_psd(c, psd, log=lambda *a: None):
    """A page's PSD opened in the session `c` (or its document there taken again), its texts in their faces
    (heal_faces: once, when it is read from the file)."""
    c.call('doc.open', path=psd)
    if not getattr(c, 'reused', False):
        heal_faces(c, log)


def keep_frame(c, lid, change):
    """`change()` run on text `lid` with its place kept: its frame as it was, and its box's middle where it was (Capishot
    lays a skewed text out again on a new style or the same words, moved: Fire Punch c003 p100's BZ)."""
    i0 = c.run('type.info', layer=lid) or {}
    change()
    tf0, b0 = i0.get('transform'), i0.get('bounds')
    if not (tf0 and len(tf0) == 6):
        return
    i1 = c.run('type.info', layer=lid) or {}
    if any(abs(float(x) - float(y)) > 1e-3 for x, y in zip(tf0, i1.get('transform') or tf0)):
        c.run('type.edit', layer=lid, transform=[float(v) for v in tf0])
        i1 = c.run('type.info', layer=lid) or {}
    b1 = i1.get('bounds')
    if b0 and b1 and len(b0) == 4 and len(b1) == 4:
        dx, dy = (b0[0] + b0[2]) / 2 - (b1[0] + b1[2]) / 2, (b0[1] + b0[3]) / 2 - (b1[1] + b1[3]) / 2
        if abs(dx) > 1 or abs(dy) > 1:
            t = [float(v) for v in i1.get('transform') or tf0]
            t[4] += dx
            t[5] += dy
            c.run('type.edit', layer=lid, transform=t)


def heal_faces(c, log=print):
    """Type layers set again in their face where Capishot read it back from the PSD as a family it doesn't know, or
    with no style: CCDashDecent Bold Italic reopens as "CCDashDecent " with none, drawn in a fallback upright face
    (LQ5's sbr p002 "HAA" lost its lean on the next edit, review's skew "didn't take" twice), CCGeekSpeak Bold as
    CCGeekSpeak with none, taken for the family's first face by the next edit (sbr p001 item 9 went Regular on a new
    text); its PostScript name still names the face. -> the layers set again."""
    known = {f for f, _ in font_index()}
    fixed = []
    for g in tree(c).values():
        for k in g.get('children') or []:
            if k.get('kind') != 'Type':
                continue
            # (run by run: a word set apart in another face, the guion's *VERDADE* in CC Wild Words Italic, was set back
            # to the first run's face with the whole text on every reopening, Fire Punch c007 p167's PT and EN)
            runs = [r for r in (c.run('type.info', layer=k['id']) or {}).get('runs') or [] if r.get('end') is None or r['end'] > r.get('start', 0)] or [{}]
            todo = []
            for r in runs:
                st = r.get('style') or {}
                if not st.get('font_family') or not st.get('postscript_name') or (st['font_family'] in known and st.get('font_style')):
                    continue
                face = next((library_face(p) for f, p in font_index() if f == st['font_family'].strip() and _ps_name(p) == st['postscript_name']), None)
                if face and face != (st['font_family'], st.get('font_style') or ''):
                    todo.append((r.get('start'), r.get('end'), face))
            if not todo:
                continue
            whole = len(runs) == 1

            def heal(todo=todo, lid=k['id'], whole=whole):
                for a, b, face in todo:
                    if whole or a is None:
                        c.run('type.setStyle', layer=lid, font=face[0], fontStyle=face[1])
                    else:
                        c.run('type.setStyle', layer=lid, range=[a, b], font=face[0], fontStyle=face[1])
            # (its frame kept: Capishot lays a skewed text out again on a new style, moved: Fire Punch c003 p100's BZ
            # went up 141 raw px each time its page was opened again)
            keep_frame(c, k['id'], heal)
            fixed.append(k['name'])
    if fixed:
        log(f"{', '.join(fixed)}: set in their face again (the PSD read it back as an unknown family)")
    return fixed


def lines_ink(inf, up=4):
    """Each line's ink (fill), leaned as the text's transform leans it, from its pen start: [(left, right)] in the
    layout's units, or None (its font not in the library). Capishot centres a line by its advance; a line of dots,
    an accent or a wide side bearing ("…JAPÓN", "CON") sat 3-5 px off the others' ink."""
    runs = inf.get('runs') or []
    st = (runs[0] if runs else {}).get('style') or {}
    path = run_font_path(st)
    if not path or not st.get('size_pt'):
        return None
    from PIL import Image, ImageDraw, ImageFont
    size = float(st['size_pt']) * up
    font = ImageFont.truetype(path, max(1, int(round(size))))
    k = size / max(1, int(round(size))) / up
    track = float(st.get('tracking') or 0) / 1000 * float(st['size_pt'])
    h = lines_lean(inf)
    text = inf.get('text') or ''
    out = []
    for l in inf.get('lines') or []:
        s = text[l['start']:l['end']].rstrip()
        if not s:
            out.append((0.0, 0.0)); continue
        asc, dsc = font.getmetrics()
        im = Image.new('L', (int(font.getlength(s) + len(s) * abs(track) * up + 4 * size), asc + dsc + 2 * up), 0)
        d = ImageDraw.Draw(im); x = 2 * size
        for ch_ in s if track else [s]:
            d.text((x, up), ch_, font=font, fill=255)
            x += font.getlength(ch_) + track * up
        ys, xs = np.nonzero(np.asarray(im) > 127)
        if not len(xs):
            out.append((0.0, 0.0)); continue
        # (a row below the baseline slides right by the lean times its depth)
        sx = (xs - 2 * size) * k + h * (ys - up - asc) * k
        out.append((float(sx.min()), float(sx.max())))
    return out


def upright_plan(inf, align='center', ink=None):
    """Start indents (pt, one per line) and the move (page px) that set a leaned multi-line point text's lines
    upright, as the raw letters them: its letters lean, their axis (`align`: the lines' middles, starts or ends)
    stands up through the block's mean. Capishot leans the whole block, so each line slides by its lean times its
    depth (H2c-4's narration, leaned -10°: its middles walked 157 px right over 11 lines, ESPERANZA on the frame);
    a point text set left starts each line at its start indent, the one per-line offset Capishot honours. -> None
    for a text that has nothing to set (upright, one line, a paragraph box)."""
    ls = inf.get('lines') or []
    h = lines_lean(inf)
    if inf.get('shape') != 'Point' or len(ls) < 2 or abs(h) < 1e-3:
        return None
    w = [l['x1'] - l['x0'] for l in ls]
    ink = ink or [(0.0, wi) for wi in w]
    # (the axis on the lines' ink: their middles, starts or ends, from each line's pen start)
    ref = {'center': lambda i: (ink[i][0] + ink[i][1]) / 2, 'left': lambda i: ink[i][0], 'right': lambda i: ink[i][1]}[align]
    at = float(np.mean([l['x0'] + ref(i) + h * l['baseline'] for i, l in enumerate(ls)]))
    want = [ref(i) + h * l['baseline'] for i, l in enumerate(ls)]
    x = max(want)
    a, b = (inf.get('transform') or [1, 0])[:2]
    k = float(inf.get('pxPerPt') or 1.0)
    return {'indents': [round(x - v, 3) for v in want], 'move': [k * (at - x) * a, k * (at - x) * b]}


def text_frames(c):
    """Each text of the languages' frame (type.info transform), by (layer id, group/name). -> dict."""
    out = {}
    for g, v in tree(c).items():
        if g.startswith('lang_'):
            for l in v.get('children', []):
                if l.get('kind') == 'Type':
                    tf = (c.run('type.info', layer=l['id']) or {}).get('transform')
                    if tf and len(tf) == 6:
                        out[(l['id'], f"{g}/{l['name']}")] = tuple(round(float(x), 3) for x in tf)
    return out


def ops_layers(ops):
    """The layers an edit's ops name (group/name, a bare name, an id as text): what it may move."""
    got = set()
    def walk(v):
        if isinstance(v, dict):
            for k, x in v.items():
                if k in ('layer', 'name', 'target', 'layers', 'names') or isinstance(x, (dict, list)):
                    walk(x) if isinstance(x, (dict, list)) else got.add(str(x))
        elif isinstance(v, list):
            for x in v:
                walk(x) if isinstance(x, (dict, list)) else got.add(str(x))
    walk(ops)
    return got


def text_looks(c):
    """Each text of the languages: its words and their styles (not where it is: a turn or a move is no new look).
    -> {layer id: signature}."""
    out = {}
    for g, v in tree(c).items():
        if not g.startswith('lang_'):
            continue
        for l in v.get('children', []):
            if l.get('kind') == 'Type':
                inf = c.run('type.info', layer=l['id']) or {}
                out[l['id']] = json.dumps([inf.get('text'), inf.get('runs'), inf.get('paragraphs')], sort_keys=True, default=str)
    return out


def upright_lines(c, lid, align=None):
    """A leaned multi-line point text's lines upright on one axis (upright_plan), kept where the block was;
    `align` the alignment it is set for (None: the one it has, lines_align)."""
    inf = c.run('type.info', layer=lid) or {}
    p = upright_plan(inf, align or lines_align(inf), lines_ink(inf))
    if p is None:
        return
    left = all((pa.get('style') or {}).get('align') == 'Left' for pa in inf.get('paragraphs') or [])
    if left and abs(p['move'][0]) + abs(p['move'][1]) < 0.05 and all(abs(l['x0'] - v) < 0.05 for l, v in zip(inf['lines'], p['indents'])):
        return
    for l, ind in zip(inf['lines'], p['indents']):
        c.run('type.setStyle', layer=lid, range=[l['start'], max(l['end'], l['start'] + 1)], align='left',
              startIndent=ind, endIndent=0, firstLineIndent=0)
    if abs(p['move'][0]) > 0.01 or abs(p['move'][1]) > 0.01:
        c.run('type.edit', layer=lid, move=p['move'])


def reading_order(boxes):
    """Indices of boxes [x0,y0,x1,y1] in manga reading order: rows from the top (a box joins a row when its
    vertical middle falls inside the row), each row right to left."""
    idx = sorted(range(len(boxes)), key=lambda i: boxes[i][1])
    rows = []
    for i in idx:
        x0, y0, x1, y1 = boxes[i]; cy = (y0 + y1) / 2
        for r in rows:
            if r['top'] <= cy <= r['bottom']:
                r['items'].append(i); r['bottom'] = max(r['bottom'], y1); break
        else:
            rows.append({'top': y0, 'bottom': y1, 'items': [i]})
    return [i for r in rows for i in sorted(r['items'], key=lambda i: -boxes[i][2])]


def shapes_mask(shapes_json, shape, s):
    """The old clean mask (raw px shapes) drawn at the page's scale s."""
    m = np.zeros(shape, np.uint8)
    for label, shapes in shapes_json.items():
        if not isinstance(shapes, list):
            continue
        for sh in shapes:
            if not isinstance(sh, list) or not sh or not all(isinstance(v, (int, float)) for v in sh):
                continue
            v = [int(round(a * s)) for a in sh]
            if len(v) == 4:
                cv2.rectangle(m, (v[0], v[1]), (v[2], v[3]), 255, -1)
            elif len(v) == 3:
                cv2.circle(m, (v[0], v[1]), max(1, v[2]), 255, -1)
            elif len(v) == 5:
                cv2.line(m, (v[0], v[1]), (v[2], v[3]), 255, max(1, v[4]))
            elif len(v) >= 6 and len(v) % 2 == 0:
                cv2.fillPoly(m, [np.array(v, np.int32).reshape(-1, 2)], 255)
    return m


# ---------------------------------------------------------------- the page's size

# How far from a whole number of times the raw an image may be and still give the page that size (a tool that rounds a
# few px). An image of the person's own at another size is fitted to the page; only an upscale the person asked for
# (`take_size`) makes a page of any size, its raw px x `page_scale`.
SCALE_SLACK = 0.02
SCALE_MAX = 8


class Scale(float):
    """Page px per raw px when the page isn't a whole number of times its raw (a raw reduced to its real size, then 4x:
    1.22). The tools write `s * <px>` for places and `<n> * s` for kernels and thicknesses, whole numbers on a whole
    page: a whole number times this one stays whole, at least 1 unless it was 0; everything else is a float's."""

    def _whole(self, o):
        return (max(1, round(float(self) * o)) if o > 0 else round(float(self) * o)) if isinstance(o, int) and not isinstance(o, bool) else float(self) * o

    __mul__ = __rmul__ = _whole

    # (`s` as a few px of margin beside whole places: `x - s`, `wd + s`)
    def __add__(self, o):
        return round(float(self)) + o if isinstance(o, int) else float(self) + o

    __radd__ = __add__

    def __sub__(self, o):
        return round(float(self)) - o if isinstance(o, int) else float(self) - o

    def __rsub__(self, o):
        return o - round(float(self)) if isinstance(o, int) else o - float(self)


def page_scale(page_w, raw_w):
    """Page px per raw px: a plain whole number on a whole page, the tools as they always were, else a `Scale`."""
    if raw_w > 0 and page_w % raw_w == 0:
        return page_w // raw_w
    return Scale(page_w / max(1, raw_w))


def page_size_for(raw_shape, im_shape):
    """The page's size for a base image: the raw x n when the image is n times the raw (1 to SCALE_MAX, the raw's shape
    within SCALE_SLACK). None: no whole number fits (1.5x, another shape), it is fitted to the page as it is."""
    rh, rw = raw_shape[:2]; ih, iw = im_shape[:2]
    n = int(round(iw / rw))
    if not 1 <= n <= SCALE_MAX or abs(iw - n * rw) > SCALE_SLACK * n * rw or abs(ih - n * rh) > SCALE_SLACK * n * rh:
        return None
    return rw * n, rh * n


PT_MAX = 1290  # Capishot's type size limit is 1296 pt


def settle_text(c, lid, was, k):
    """After Image Size a text is the same size_pt under a transform scaled by k, and everything else takes size_pt for
    the page's px (the panel, the tools' sizes, the review): the scale goes into its own values, the look stays. `was`:
    its type.frame before. A text in perspective keeps its numbers: its corners already moved (its transform didn't)."""
    now = c.run('type.frame', layer=lid) or {}
    m0, m = was.get('transform'), now.get('transform')
    if not m0 or not m or abs(np.hypot(m[0], m[1]) - k * np.hypot(m0[0], m0[1])) > 1e-3 * max(k, 1):
        return
    info = c.run('type.info', layer=lid) or {}
    shape = now.get('shape') or {}
    # (no size past Capishot's PT_MAX: what of the factor doesn't fit stays in the frame, the look the same. Fire
    # Punch p006's big sound at x4 failed the whole rebase, "size must be between 0.1 and 1296 pt", three times)
    big = max([float((r.get('style') or {}).get('size_pt') or 0) for r in info.get('runs') or []] + [0.0])
    k_all = k
    if big * k > PT_MAX:
        k = max(1.0, PT_MAX / big)
    # (the frame's linear part back, but for what stays in it; its place stays where Image Size put it)
    a, b, cc, d, e, f = m
    if shape.get('kind') == 'box':
        # (a box said anew starts at its frame's origin: its corner in text space goes into the frame)
        x0, y0, bw, bh = [float(v) for v in shape['box']]
        c.run('type.edit', layer=lid, box=[0, 0, bw * k, bh * k])
        e, f = a * x0 + cc * y0 + e, b * x0 + d * y0 + f
    c.run('type.edit', layer=lid, transform=[a / k, b / k, cc / k, d / k, e, f])
    if shape.get('kind') == 'inPath':
        # (the path in the page's px had moved with Image Size: said again, its text laid inside it at the new size)
        c.run('type.edit', layer=lid, path=shape['documentPath'], vertical=shape.get('vertical') or 'center', inset=(shape.get('inset') * k_all) if isinstance(shape.get('inset'), (int, float)) else 'auto')
    for r in info.get('runs') or []:
        st = r.get('style') or {}
        q = {}
        for frm, to in (('size_pt', 'size'), ('leading_pt', 'leading'), ('baseline_shift_pt', 'baselineShift')):
            if st.get(frm):
                q[to] = float(st[frm]) * k
        if q:
            c.run('type.setStyle', layer=lid, range=[r['start'], r['end']], **q)
    for r in info.get('paragraphs') or []:
        st = r.get('style') or {}
        q = {}
        for frm, to in (('first_line_indent_pt', 'firstLineIndent'), ('start_indent_pt', 'startIndent'), ('end_indent_pt', 'endIndent'),
                        ('space_before_pt', 'spaceBefore'), ('space_after_pt', 'spaceAfter')):
            if st.get(frm):
                q[to] = float(st[frm]) * k
        if q:
            c.run('type.setStyle', layer=lid, range=[r['start'], r['end']], **q)


def page_resize(c, W, H, log=print):
    """The open page at W x H with everything on it where it was: Capishot's Image Size scales the pixel layers, their
    masks, each text's frame, box and shape and the layer effects (an outline's width); settle_text makes a text's font
    size, line spacing and indents the page's px again. -> the factor."""
    doc = c.inspect()
    k = W / doc['width']
    if (W, H) == (doc['width'], doc['height']):
        return 1.0
    texts = [x['id'] for x in walk_layers(doc['layers']) if x.get('kind') in ('Type', 'Text')]
    was = {i: c.run('type.frame', layer=i) or {} for i in texts}
    mid = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) if b and len(b) == 4 else None
    mids = {i: mid((c.run('type.info', layer=i) or {}).get('bounds')) for i in texts}
    c.run('image.imageSize', width=W, height=H, resample='lanczos')
    for i in texts:
        settle_text(c, i, was[i], k)
        # (its middle where the page's scale puts it: Image Size and a new size lay a skewed sound out again, off its
        # place, Fire Punch c003 p100's BZ 460 px up at half size)
        m0, inf = mids.get(i), c.run('type.info', layer=i) or {}
        m1 = mid(inf.get('bounds'))
        if m0 and m1 and inf.get('transform') and len(inf['transform']) == 6:
            dx, dy = m0[0] * k - m1[0], m0[1] * k - m1[1]
            if abs(dx) > 1 or abs(dy) > 1:
                tf = [float(v) for v in inf['transform']]
                tf[4] += dx
                tf[5] += dy
                c.run('type.edit', layer=i, transform=tf)
    log(f"page {doc['width']}x{doc['height']} -> {W}x{H}, {len(texts)} texts following")
    return k


def scaled_polys(polys, k):
    return [[[round(float(v) * k) for v in pt] for pt in pl] for pl in polys or []]


def sidecars_resized(project, ch, pg, k):
    """What is kept beside the PSD in its px follows it (everything else there is in raw px or in shares of the page):
    the fragments waiting for Manga LaMa, their results not applied yet, the AI masks, the Manga LaMa log."""
    if abs(k - 1) < 1e-9:
        return
    def zoomed(im, nearest=False):
        return cv2.resize(im, (max(1, round(im.shape[1] * k)), max(1, round(im.shape[0] * k))),
                          interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LANCZOS4 if k > 1 else cv2.INTER_AREA)
    p = pending_path(project, ch, pg)
    try:
        cur = json.load(open(p, encoding='utf-8'))
    except (OSError, ValueError):
        cur = None
    if cur:
        for x in cur:
            x['box'] = [round(v * k) for v in x.get('box') or []]
            x['polys'] = scaled_polys(x.get('polys'), k)
            x['holes'] = scaled_polys(x.get('holes'), k)
            for th in x.get('then') or []:
                th['polys'] = scaled_polys(th.get('polys'), k)
                th['holes'] = scaled_polys(th.get('holes'), k)
            if x.get('veil'):
                x['veil'] = veil_scaled(x['veil'], k)
        tmp = p + f'.{os.getpid()}.tmp'
        json.dump(cur, open(tmp, 'w', encoding='utf-8'))
        os.replace(tmp, p); chown(p)
    d = redraw_dir(project, ch, pg)
    if os.path.isdir(d):
        for f in os.listdir(d):
            if not f.endswith('.png'):
                continue
            fp = os.path.join(d, f)
            im = cv2.imread(fp, cv2.IMREAD_UNCHANGED)
            if im is not None:
                cv2.imwrite(fp, zoomed(im)); chown(fp)
            at = fp[:-4] + '.at.json'
            try:
                m = json.load(open(at, encoding='utf-8'))
            except (OSError, ValueError):
                continue
            for key in ('x', 'y'):
                if key in m:
                    m[key] = round(m[key] * k)
            m.pop('size', None)
            json.dump(m, open(at, 'w', encoding='utf-8')); chown(at)
    masks = load_aimasks(project, ch, pg)
    for mid, meta in masks['masks'].items():
        fp = aimask_png(project, ch, pg, mid)
        im = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
        if im is not None:
            im = zoomed(im, nearest=True)
            cv2.imwrite(fp, im); chown(fp)
            meta['w'], meta['h'] = im.shape[1], im.shape[0]
        # (what lands has its place and size too)
        lp = aimask_land_png(project, ch, pg, mid)
        ld = cv2.imread(lp, cv2.IMREAD_GRAYSCALE)
        if ld is not None:
            cv2.imwrite(lp, cv2.resize(ld, (meta['w'], meta['h']), interpolation=cv2.INTER_NEAREST)); chown(lp)
        if meta.get('veil'):
            meta['veil'] = veil_scaled(meta['veil'], k)
        meta['x'], meta['y'] = round(meta['x'] * k), round(meta['y'] * k)
        meta['size'] = [round(v * k) for v in meta['size']]
    if masks['masks']:
        save_aimasks(project, ch, pg, masks)
    p = lama_log_path(project, ch, pg)
    try:
        got = json.load(open(p, encoding='utf-8'))
    except (OSError, ValueError):
        got = None
    if got:
        for x in got:
            x['box'] = [round(v * k) for v in x.get('box') or []]
        tmp = p + f'.{os.getpid()}.tmp'
        json.dump(got, open(tmp, 'w', encoding='utf-8'))
        os.replace(tmp, p); chown(p)


def live_op_at_size(op, W, H):
    """A live op as it should land on a page of W x H: an op says the size its numbers were written at (`size`, the page
    as its author's copy had it), so one sent just before a change of size lands where its author meant. Its `size` goes
    once it has been converted. -> the op."""
    sz = op.get('size')
    if not isinstance(sz, list) or len(sz) != 2 or not sz[0] or sz[0] == W:
        return op
    k = W / sz[0]
    d = dict(op.get('data') or {})
    for key in ('x', 'y', 'dx', 'dy', 'size', 'leading', 'baselineShift', 'firstLineIndent', 'startIndent', 'endIndent'):
        if isinstance(d.get(key), (int, float)) and not isinstance(d.get(key), bool):
            d[key] = d[key] * k
    if isinstance(d.get('box'), list):
        d['box'] = [float(v) * k for v in d['box']]
    if isinstance(d.get('area'), list):
        d['area'] = [{kk: ([float(v) * k for v in vv] if isinstance(vv, list) else vv) for kk, vv in pt.items()} if isinstance(pt, dict) else [float(v) * k for v in pt] for pt in d['area']]
    if isinstance(d.get('transform'), list) and len(d['transform']) == 6:
        t = [float(v) for v in d['transform']]
        d['transform'] = t[:4] + [t[4] * k, t[5] * k]
    if isinstance(d.get('stroke'), dict) and isinstance(d['stroke'].get('width'), (int, float)):
        d['stroke'] = dict(d['stroke'], width=d['stroke']['width'] * k)
    if isinstance(d.get('shadow'), dict):
        d['shadow'] = dict(d['shadow'], **{f: float(d['shadow'].get(f) or 0) * k for f in ('distance', 'blur')})
    if isinstance(d.get('stroke2'), dict) and isinstance(d['stroke2'].get('width'), (int, float)):
        d['stroke2'] = dict(d['stroke2'], width=d['stroke2']['width'] * k)
    if isinstance(d.get('glow'), dict):
        d['glow'] = dict(d['glow'], size=float(d['glow'].get('size') or 0) * k)
    if op.get('kind') == 'masks' and isinstance(d.get('list'), list):
        d['list'] = [dict(m, points=[[float(x) * k, float(y) * k] for x, y in m.get('points') or []]) for m in d['list'] if isinstance(m, dict)]
    if isinstance(d.get('perspective'), dict):
        d['perspective'] = {kk: [[float(v) * k for v in pt] for pt in vv] if isinstance(vv, list) else vv for kk, vv in d['perspective'].items()}
    if op.get('kind') in ('pixels', 'mask') and d.get('png'):
        import base64
        im = cv2.imdecode(np.frombuffer(base64.b64decode(d['png']), np.uint8), cv2.IMREAD_UNCHANGED)
        if im is not None:
            im = cv2.resize(im, (max(1, round(im.shape[1] * k)), max(1, round(im.shape[0] * k))), interpolation=cv2.INTER_LANCZOS4 if k > 1 else cv2.INTER_AREA)
            d['png'] = base64.b64encode(cv2.imencode('.png', im)[1].tobytes()).decode()
    out = {x: v for x, v in op.items() if x != 'size'}
    out['data'] = d
    return out


# ---------------------------------------------------------------- commands

def cmd_init(project, ch, pg, log=print):
    """The page PSD as the page arrives (docs/realtime.md, phase 7): at the raw's exact size with the raw's exact pixels
    as its base, the clean and language groups empty, so every step can start at once. An upscale, when the person asks
    for one, comes later as an edit `rebase`: the PSD takes its size and everything above follows (page_resize)."""
    raw = raw_path(project, ch, pg); out = psd_path(project, ch, pg)
    with Capi(proj_dir(project)) as c:
        t = new_document(c, raw, log)
        set_views(c, t, SAVED_VISIBLE)
        makedirs_for(out); c.call('doc.save', path=out); chown(out)
        write_cache(c, project, ch, pg)
        bad = problems(tree(c))
    if bad:
        raise SystemExit('; '.join(bad))
    log(f'-> {out}')
    cmd_render(project, ch, pg, log=log)
    return {'clean': 0, 'texts': {}}


def typeset_steps(project, ch, pg, lang, json_path, page_png, raw):
    # (in this process when nothing else runs in it, its daemons aside: a new python per text spent 0.35 s of its 0.5 s importing)
    if os.environ.get('CAPIKOMA_TYPESET_FORK') != '1' and all(t.daemon for t in _threading.enumerate() if t is not _threading.main_thread()):
        return typeset_here(project, ch, pg, lang, json_path, page_png, raw)
    out = tempfile.mktemp(suffix='.json')
    env = dict(os.environ, MANGA_ROOT=proj_dir(project), MANGAS_DIR=os.environ.get('MANGAS_DIR', ROOT))
    r = subprocess.run([sys.executable, TYPESET, lang, ch, pg, '--steps', out, '--page', page_png, '--raw', raw, '--json', json_path],
                       capture_output=True, text=True, encoding='utf-8', env=env, cwd=proj_dir(project))
    if r.returncode or not os.path.exists(out):
        raise SystemExit(f'typeset {lang} failed: {(r.stderr or r.stdout)[-800:]}')
    d = json.load(open(out, encoding='utf-8')); os.unlink(out)
    return d['items']


def typeset_failed(lang, e, page_png, raw):
    """typeset.py's exception in one line the person or agent can act on: what, where (the traceback's last line in
    the typesetter: file:line and its code) and the page's scale over its raw, the usual suspect."""
    import traceback
    tb = traceback.extract_tb(e.__traceback__)
    at = next((f for f in reversed(tb) if 'manga-type' in f.filename), tb[-1] if tb else None)
    where = f' at {os.path.basename(at.filename)}:{at.lineno} `{(at.line or "").strip()[:160]}`' if at else ''
    try:
        from PIL import Image
        pw, rw = Image.open(page_png).size[0], Image.open(raw).size[0]
        scale = f'; the page is {pw} px wide over a raw of {rw} (x{pw / max(1, rw):.2f})'
    except Exception:  # noqa: BLE001
        scale = ''
    return (f'typeset {lang} failed: {type(e).__name__}: {e}{where}{scale}. Hint: a bug in the typesetter, not in your '
            f'input: send this line to the Capikoma team; another size or a shorter text may get round it')[:900]


def typeset_here(project, ch, pg, lang, json_path, page_png, raw):
    """typeset_steps run as typeset.py would run in its own process (its arguments, MANGA_ROOT, MANGAS_DIR, the
    project's folder as cwd, what it prints kept out of the job's log), in this one."""
    import contextlib, io, runpy
    out = tempfile.mktemp(suffix='.json')
    argv, cwd, path = sys.argv, os.getcwd(), list(sys.path)
    env0 = {k: os.environ.get(k) for k in ('MANGA_ROOT', 'MANGAS_DIR')}
    said = io.StringIO()
    try:
        sys.argv = [TYPESET, lang, ch, pg, '--steps', out, '--page', page_png, '--raw', raw, '--json', json_path]
        os.environ['MANGA_ROOT'] = proj_dir(project)
        os.environ['MANGAS_DIR'] = env0['MANGAS_DIR'] or ROOT
        os.chdir(proj_dir(project))
        with contextlib.redirect_stdout(said):
            try:
                runpy.run_path(TYPESET, run_name='__main__')
            except SystemExit as e:
                if e.code not in (None, 0):
                    raise SystemExit(f'typeset {lang} failed: {str(e.code)[-800:]}')
            except Exception as e:  # noqa: BLE001
                raise SystemExit(typeset_failed(lang, e, page_png, raw))
    finally:
        sys.argv, sys.path[:] = argv, path
        os.chdir(cwd)
        for k, v in env0.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    if not os.path.exists(out):
        raise SystemExit(f'typeset {lang} failed: {said.getvalue()[-800:]}')
    d = json.load(open(out, encoding='utf-8')); os.unlink(out)
    return d['items']


def cmd_migrate(project, ch, pg, log=print):
    """Old pipeline -> page PSD. base = a fresh upscale of the raw; clean = what the old upscaled clean changed
    inside (a margin around) its mask, one layer per connected piece; texts = the old JSONs laid out again."""
    P = proj_dir(project); raw = raw_path(project, ch, pg); out = psd_path(project, ch, pg)
    old_up_p = os.path.join(P, 'cleans_upscaled', ch, f'{pg}.webp')
    boxes_p = os.path.join(P, 'boxes', ch, f'{pg}.json')
    jsons = {l: os.path.join(P, f'type_{l}', ch, f'{pg}.json') for l in LANGS}
    raw_img = rd(raw)
    old_up = rd(old_up_p) if os.path.exists(old_up_p) else None
    scale = old_up.shape[1] // raw_img.shape[1] if old_up is not None else 1
    wdir = os.path.join(P, '.capikoma', 'work'); makedirs_for(os.path.join(wdir, 'x'))
    work = tempfile.mkdtemp(prefix=f'mig-{pg}-', dir=wdir)
    report = {'page': f'{project}/{ch}/{pg}', 'clean': 0, 'texts': {}, 'errors': []}
    with Capi(P) as c:
        t = new_document(c, raw, log)
        if scale > 1:
            page_resize(c, raw_img.shape[1] * scale, raw_img.shape[0] * scale, log)
            t = tree(c)
        base = rd(base_cache(raw))
        H, W = base.shape[:2]
        if old_up is not None and old_up.shape[:2] != (H, W):
            old_up = cv2.resize(old_up, (W, H), interpolation=cv2.INTER_LANCZOS4)
        # anchors: the ES texts (reading order decides N); clean pieces join the text they cover
        es = json.load(open(jsons['es'], encoding='utf-8')) if os.path.exists(jsons['es']) else {'items': []}
        items = es.get('items', []) + es.get('free_items', [])
        anchors = [[int(v * scale) for v in it['box']] for it in items]
        pieces = []
        if old_up is not None:
            shapes = json.load(open(boxes_p, encoding='utf-8')) if os.path.exists(boxes_p) else {}
            region = shapes_mask(shapes, (H, W), scale)
            near = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (1 + 24 * scale, 1 + 24 * scale)))
            a = cv2.GaussianBlur(old_up, (3, 3), 0).astype(np.int16); b = cv2.GaussianBlur(base, (3, 3), 0).astype(np.int16)
            changed = (np.abs(a - b).max(2) > 28).astype(np.uint8) * 255
            changed = cv2.morphologyEx(changed & near, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            mask = cv2.dilate(changed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (1 + 4 * scale, 1 + 4 * scale))) | region
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (1 + 6 * scale, 1 + 6 * scale)))
            n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            alpha = cv2.GaussianBlur(mask, (0, 0), 1.2)
            for i in range(1, n):
                x, y, w, h, area = st[i]
                if area < 40 * scale * scale:
                    continue
                pieces.append({'box': [int(x), int(y), int(x + w), int(y + h)], 'label': i})
            # each piece goes to the text whose box it overlaps most; otherwise it is its own fragment
            for pc in pieces:
                px0, py0, px1, py1 = pc['box']; best, ov = None, 0
                for k, (ax0, ay0, ax1, ay1) in enumerate(anchors):
                    o = max(0, min(px1, ax1) - max(px0, ax0)) * max(0, min(py1, ay1) - max(py0, ay0))
                    if o > ov:
                        best, ov = k, o
                pc['anchor'] = best
        # fragment numbers: reading order over the texts and the pieces that matched none
        units = [('text', k, anchors[k]) for k in range(len(anchors))] + [('piece', j, pc['box']) for j, pc in enumerate(pieces) if pc['anchor'] is None]
        order = reading_order([u[2] for u in units])
        number = {(units[i][0], units[i][1]): n + 1 for n, i in enumerate(order)}
        # clean layers
        if pieces:
            comp = base.copy()
            kcount = {}
            byn = sorted(pieces, key=lambda pc: (number[('text', pc['anchor'])] if pc['anchor'] is not None else number[('piece', pieces.index(pc))], pc['box'][1], -pc['box'][2]))
            for pc in byn:
                N = number[('text', pc['anchor'])] if pc['anchor'] is not None else number[('piece', pieces.index(pc))]
                K = kcount[N] = kcount.get(N, 0) + 1
                x0, y0, x1, y1 = pc['box']; pad = 3
                x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
                own = (lab[y0:y1, x0:x1] == pc['label']).astype(np.uint8) * 255
                own = cv2.dilate(own, np.ones((5, 5), np.uint8))
                al = np.minimum(alpha[y0:y1, x0:x1], own)
                rgba = np.dstack([old_up[y0:y1, x0:x1], al])
                png = os.path.join(work, f'clean_{N}_{K}.png'); cv2.imwrite(png, rgba)
                add_raster(c, t['clean']['id'], png, x0, y0, f'fragment_{N}_{K}')
                f = al[..., None].astype(np.float32) / 255
                comp[y0:y1, x0:x1] = (old_up[y0:y1, x0:x1] * f + comp[y0:y1, x0:x1] * (1 - f)).astype(np.uint8)
                report['clean'] += 1
        else:
            comp = base
        page_png = os.path.join(work, 'page.png'); cv2.imwrite(page_png, comp)
        # texts: every language from its JSON, item k -> fragment N of ES item k
        for lang in LANGS:
            if not os.path.exists(jsons[lang]):
                continue
            steps = typeset_steps(project, ch, pg, lang, jsons[lang], page_png, raw)
            gid = t[f'lang_{lang}']['id']; kcount = {}; made = 0
            for st_ in steps:
                k = st_['i']
                N = number.get(('text', k))
                if N is None:
                    report['errors'].append(f'{lang} item {k}: no ES counterpart'); continue
                if st_.get('error'):
                    report['errors'].append(f"{lang} item {k}: {st_['error']}"); continue
                K = kcount[N] = kcount.get(N, 0) + 1
                add_text(c, gid, st_['steps'], f'fragment_{N}_{K}'); made += 1
            report['texts'][lang] = made
        ensure_rgb(c, log)
        t = tree(c)
        set_views(c, t, SAVED_VISIBLE)
        makedirs_for(out); c.call('doc.save', path=out); chown(out)
        write_cache(c, project, ch, pg)
        report['problems'] = problems(tree(c))
    import shutil; shutil.rmtree(work, ignore_errors=True)
    log(json.dumps(report, ensure_ascii=False))
    if report['problems']:
        raise SystemExit('; '.join(report['problems']))
    cmd_render(project, ch, pg, log=log)
    return report


CLEAN_TOOLS = {'bubble_clean', 'erase', 'clean_zone', 'redo_clean', 'remove_clean', 'ai_remove', 'clean_items', 'page_auto', 'clean_selection'}
READ_TOOLS = {'look', 'list_texts', 'match_font', 'find_balloon', 'erase_preview', 'compare', 'list_cleans', 'find_fonts', 'resolve', 'ai_mask', 'review'}
TEXT_OPS = {'text', 'add_text', 'letter_like', 'fade', 'visible', 'rename', 'recenter', 'fit'}


def views_touched(ops, langs):
    """The views an edit's ops change (an agent's few tools: one language, or the clean and every language over it),
    so only those are rendered again; None for all of them."""
    got = set()
    for op in ops:
        kind = op.get('op')
        items = [('tool', x.get('name'), x.get('input') or {}) for x in op.get('calls') or []] if kind == 'ai_tools' else [('op', kind, op)]
        for how, name, a in items:
            if how == 'tool' and name in READ_TOOLS:
                continue
            if (how == 'tool' and name in CLEAN_TOOLS) or (how == 'op' and (name in ('clean', 'erase', 'bubble_clean', 'clean_fragment', 'reclean', 'outline', 'clean_image', 'ai_remove')
                                                                             or (name in ('delete', 'revert') and op.get('group') == 'clean'))):
                got.add('clean')
                continue
            if how == 'op' and name == 'live':
                # (the groups its layers are in)
                for g in {str(lo.get('layer') or '').split('/')[0] for lo in a.get('ops') or []}:
                    if g == 'clean':
                        got.add('clean')
                    elif g.startswith('lang_') and g[5:] in langs:
                        got.add(g[5:])
                    elif g:
                        return None
                continue
            if how == 'op' and name == 'merge_kit':
                # the editor's save: the groups the merge took (merge_kit writes them in the op as it runs)
                if a.get('groups') is None:
                    return None
                if 'clean' in a['groups']:
                    got.add('clean')
                got |= {g[5:] for g in a['groups'] if g.startswith('lang_') and g[5:] in langs}
                continue
            lang = a.get('lang') or (str(a.get('group') or '')[5:] if str(a.get('group') or '').startswith('lang_') else None)
            if (how == 'tool' or name in TEXT_OPS or name in ('delete', 'revert')) and lang in langs:
                got.add(lang)
            elif how == 'op' and name in TEXT_OPS and a.get('langs'):
                got |= {l for l in a['langs'] if l in langs}
            else:
                return None
    if 'clean' in got:
        return ['clean'] + list(langs)
    return [l for l in langs if l in got]


def touch_views(project, ch, pg, views, ns):
    """The views (already right) dated `ns`, and the browser's previews of them (keyed by their time) with them: the
    same picture, not built again."""
    prev = os.path.join(os.environ.get('CAPIKOMA_ROOT', ROOT), '.capikoma', 'cache', project, ch, pg)
    for v in views:
        out = render_path(project, v, ch, pg)
        if not os.path.exists(out) or os.stat(out).st_mtime_ns == ns:
            continue
        old = os.stat(out).st_mtime_ns // 1_000_000
        os.utime(out, ns=(ns, ns))
        layer = 'up' if v == 'raw' else v
        try:
            for f in os.listdir(prev):
                if f.startswith(f'{layer}-') and f.endswith(f'-{old}.jpg'):
                    os.replace(os.path.join(prev, f), os.path.join(prev, f[:-len(f'{old}.jpg')] + f'{ns // 1_000_000}.jpg'))
        except OSError:
            pass


def drop_previews(project, ch, pg, view):
    """A view drawn again: the previews of what it was go. (A preview is named after its view's time, and a time can be
    handed on by touch_views: one left behind would answer for the new picture.)"""
    prev = os.path.join(os.environ.get('CAPIKOMA_ROOT', ROOT), '.capikoma', 'cache', project, ch, pg)
    layer = 'up' if view == 'raw' else view
    try:
        for f in os.listdir(prev):
            if f.startswith(f'{layer}-') and f.endswith('.jpg'):
                os.remove(os.path.join(prev, f))
    except OSError:
        pass


def cmd_render(project, ch, pg, views=None, log=print, only=False, c=None, at_ns=None):
    """`only`: just `views` changed (the rest are touched to the PSD's time). `c`: a Capishot session with the page
    PSD just saved as its first document (an edit's own: the PSD isn't opened again). `at_ns`: the views' time
    instead of the PSD's (an edit left unsaved in the session: the PSD gets this time when it is written)."""
    psd = psd_path(project, ch, pg)
    # the work's languages only (a Spanish-only work has no EN/PT view to make; Capikoma looks at these alone)
    rl = rules(project)
    every = ['raw', 'clean'] + [l for l in LANGS if l in work_langs(rl, (rl.get('obra') or {}).get('idioma_base') or 'es')]
    if only:
        # (and any view never rendered yet)
        views = [v for v in every if v in (views or []) or not os.path.exists(render_path(project, v, ch, pg))]
    elif not views:
        views = every
    def render(c):
        # (from a session with changes left unsaved: the views are of now, not of the PSD on disk)
        at = at_ns or (time.time_ns() if c.shared and c.shared.pending() else None)
        t = tree(c)
        for v in views:
            want = set(VIEWS[v])
            set_views(c, t, want)
            out = render_path(project, v, ch, pg); makedirs_for(out)
            tmp = out + '.tmp.png'
            # (a text over raw letters waiting for Manga LaMa is in the picture as the app shows it; the agent API
            # marks its spot «Esperando limpieza» when it serves the view)
            c.call('doc.save', path=tmp)  # a flat export of what is visible (doc.render previews stop at 2048 px)
            os.replace(tmp, out); chown(out)
            drop_previews(project, ch, pg, v)
            # renders are as new as the PSD: Capikoma compares their mtimes
            st = os.stat(psd); os.utime(out, ns=(st.st_atime_ns, at or st.st_mtime_ns))
            if v in LANGS:
                ink = render_path(project, ink_view(v), ch, pg)
                if raw_under_text(t, v):
                    makedirs_for(ink)
                    set_views(c, t, {f'lang_{v}'})
                    c.call('doc.save', path=tmp)
                    os.replace(tmp, ink); chown(ink)
                elif os.path.exists(ink):
                    os.remove(ink)
        log(f'rendered {", ".join(views)}')
    if views and c is not None:
        # (views rendered count no change: a job that saved and rendered leaves the document as its PSD, capi.py close)
        n = c.changes
        c.call('doc.select', index=0)
        render(c)
        c.changes = n
    elif views:
        with Capi(proj_dir(project)) as c:
            open_psd(c, psd)
            render(c)
    if only:
        # (the views the edit didn't change are still right: as new as the PSD)
        touch_views(project, ch, pg, [v for v in every if v not in views], at_ns or os.stat(psd).st_mtime_ns)


def cmd_validate(project, ch, pg, log=print):
    with Capi(proj_dir(project)) as c:
        c.call('doc.open', path=psd_path(project, ch, pg))
        bad = problems(tree(c))
    if bad:
        print('\n'.join(bad)); sys.exit(1)
    log('ok')


def cmd_layers(project, ch, pg, log=print):
    """Prints the cached layer tree, rebuilding it when the PSD is newer."""
    cp, psd = cache_path(project, ch, pg), psd_path(project, ch, pg)

    def fresh():
        try:
            return json.load(open(cp, encoding='utf-8')).get('psd_mtime') == os.path.getmtime(psd)
        except Exception:
            return False
    for _ in range(3):
        if fresh():
            break
        m0 = os.path.getmtime(psd)
        with Capi(proj_dir(project)) as c:
            c.call('doc.open', path=psd)
            write_cache(c, project, ch, pg, psd_mtime=m0)
    print(open(cp, encoding='utf-8').read())




# ---------------------------------------------------------------- history, layer cache

HISTORY_KEEP = 5  # (2026-11-12: 15 whole PSD copies a page filled the disk on the first public day; the Versiones list shows the newest five)
# The editor saves as the person works (every few seconds): their saves in a row are one step of the history (the
# version before the first of them), while they keep saving at most BURST_GAP apart and for at most BURST_MAX.
BURST_GAP = 5 * 60
BURST_MAX = 20 * 60


def history_dir(project, ch, pg):
    return os.path.join(proj_dir(project), '.capikoma', 'history', ch, pg)


def burst_of(d, who, now, burst):
    """The history version an editor's save joins (see BURST_GAP): the newest one, made by the same person's saves
    in a row, recent enough. None: a version of its own."""
    path = os.path.join(d, '.burst.json')
    if not burst:
        return None
    try:
        b = json.load(open(path, encoding='utf-8'))
    except Exception:
        return None
    newest = max((f for f in os.listdir(d) if f.startswith('psd@')), default=None)
    if b.get('file') != newest or b.get('by') != who or now - b.get('last', 0) > BURST_GAP or now - b.get('first', 0) > BURST_MAX:
        return None
    return newest


def history_who(by):
    """Who made a version, as its file name keeps it: the account's or agent's name whole (`agente:Claude`, `Ana_99`),
    percent-encoded so no `@`, `/` or `+` splits it (the server decodes it, store.rs `history`)."""
    from urllib.parse import quote
    return quote(str(by or '').strip()[:60], safe='-_.') or 'human'


def snapshot(project, ch, pg, by, burst=False):
    """Copies the current PSD into the page history (newest HISTORY_KEEP kept) before it is replaced. `burst`: an
    editor's save, joined to the version before the same person's saves in a row (burst_of): -> that version."""
    psd = psd_path(project, ch, pg)
    if not os.path.exists(psd):
        return None
    import shutil, time
    d = history_dir(project, ch, pg); makedirs_for(os.path.join(d, 'x'))
    who, now = history_who(by), time.time()
    joined = burst_of(d, who, now, burst)
    bf = os.path.join(d, '.burst.json')
    if joined:
        b = json.load(open(bf, encoding='utf-8'))
        json.dump({**b, 'last': now}, open(bf, 'w', encoding='utf-8'))
        return joined
    name = f'psd@{int(now * 1000)}@{who}.psd'
    if burst:
        json.dump({'file': name, 'by': who, 'first': now, 'last': now}, open(bf, 'w', encoding='utf-8'))
    elif os.path.exists(bf):
        os.unlink(bf)
    shutil.copy2(psd, os.path.join(d, name)); chown(os.path.join(d, name))
    old = sorted(f for f in os.listdir(d) if f.startswith('psd@'))
    for f in old[:-HISTORY_KEEP]:
        os.unlink(os.path.join(d, f))
    history_shrink(project, ch, pg)
    return name


def history_stems(d):
    """The PSD versions in a history folder, newest first: (name as the list says it, whole or not)."""
    out = []
    for f in (os.listdir(d) if os.path.isdir(d) else []):
        if f.startswith('psd@') and f.endswith('.psd'):
            out.append((f, True))
        elif f.startswith('psd@') and f.endswith('.psd' + versions.SUFFIX):
            out.append((f[:-len(versions.SUFFIX)], False))
    return sorted(out, key=lambda x: x[0], reverse=True)


def history_bytes(d, name):
    """A version's PSD, to the byte: the file, or its delta over the next newer version (versions.py)."""
    whole = os.path.join(d, name)
    try:
        with open(whole, 'rb') as f:
            return f.read()
    except FileNotFoundError:
        pass
    with open(whole + versions.SUFFIX, 'rb') as f:
        delta = f.read()
    base = versions.head(delta)[0]['base']
    nxt = next((n for n, _ in history_stems(d) if n.startswith(f'psd@{base}@')), None)
    if nxt is None:
        raise SystemExit(f'the version {name} is kept over {base}, which is gone')
    return versions.decode(delta, history_bytes(d, nxt))


def history_file(project, ch, pg, name):
    """A version as a PSD file to open: itself when kept whole, else made from its delta into the layer cache
    (not kept in the bucket: made again when needed)."""
    d = history_dir(project, ch, pg)
    name = os.path.basename(name)
    if os.path.exists(os.path.join(d, name)):
        return os.path.join(d, name)
    out = os.path.join(proj_dir(project), '.capikoma', 'cache', 'history', ch, pg, name)
    if not os.path.exists(out):
        b = history_bytes(d, name)
        makedirs_for(out)
        tmp = out + f'.{os.getpid()}.tmp'
        with open(tmp, 'wb') as f:
            f.write(b)
        os.replace(tmp, out); chown(out)
    return out


def history_shrink(project, ch, pg):
    """Every version but the newest kept as what changed against the next newer one (versions.py): five versions
    cost about one PSD. Each delta is read back and checked before its whole file goes. The made-from-delta copies
    of versions no longer kept are dropped."""
    d = history_dir(project, ch, pg)
    stems = history_stems(d)
    wholes = [n for n, whole in stems[1:] if whole]
    newer = None  # (name, bytes) of the version newer than the one at hand
    for name, whole in stems:
        if not wholes:
            break
        b = history_bytes(d, name)
        if newer and whole:
            delta = versions.encode(b, newer[1], int(newer[0].split('@')[1]))
            if versions.decode(delta, newer[1]) != b:
                # (kept whole: a save never fails for its history)
                print(f'history: {name} would not come back the same as a delta: kept whole', file=sys.stderr)
                newer = (name, b)
                continue
            out = os.path.join(d, name + versions.SUFFIX)
            tmp = out + f'.{os.getpid()}.tmp'
            with open(tmp, 'wb') as f:
                f.write(delta)
            os.replace(tmp, out); chown(out)
            os.unlink(os.path.join(d, name))
            wholes.remove(name)
        newer = (name, b)
    made = os.path.join(proj_dir(project), '.capikoma', 'cache', 'history', ch, pg)
    keep = {n for n, _ in stems}
    for f in (os.listdir(made) if os.path.isdir(made) else []):
        if f not in keep:
            os.unlink(os.path.join(made, f))


def cache_path(project, ch, pg):
    return os.path.join(proj_dir(project), '.capikoma', 'cache', 'layers', ch, f'{pg}.json')


def write_cache(c, project, ch, pg, psd_mtime=None):
    """The layer tree with each text layer's text/style, as Capikoma shows it (derived from the PSD, rebuilt on save)."""
    t = layer_tree(c)
    out = cache_path(project, ch, pg); makedirs_for(out)
    tmp = out + '.tmp'
    # the PSD this tree is of (the one opened; a job's write_cache comes right after its own save)
    json.dump({'groups': t, 'problems': problems(t), 'psd_mtime': psd_mtime if psd_mtime is not None else os.path.getmtime(psd_path(project, ch, pg))},
              open(tmp, 'w', encoding='utf-8'), ensure_ascii=False)
    os.replace(tmp, out); chown(out)


def fx_said(items):
    """A text's gradient, shadow and outline as `text_style` says them (px: the page's), from its effects in doc.inspect {textStyle}."""
    out = {}
    ring = stroke_of({'effects': {'items': items}})
    if ring:
        # (review reads a sound's outline against the clean under it: Opus's black "PAF" on black hair)
        out['stroke'] = {'size': ring['width'], 'color': ring['color']}
    hexa = lambda col: '#%02x%02x%02x' % tuple(round(max(0.0, min(1.0, v)) * 255) for v in col['c'][:3])
    for e in items:
        fx = e.get('fx') or {}
        if 'GradientOverlay' in fx and fx['GradientOverlay'].get('common', {}).get('enabled') is not False:
            g = fx['GradientOverlay'].get('gradient') or {}
            out['gradient'] = {'kind': 'radial' if g.get('style') == 'Radial' else 'linear', 'angle': g.get('angle'), 'stops': [[round(at, 3), hexa(col)] for at, col in g.get('stops') or []]}
        if 'DropShadow' in fx and fx['DropShadow'].get('common', {}).get('enabled') is not False:
            d = fx['DropShadow']
            out['shadow'] = {'color': hexa(d['color']), 'opacity': round(d['common'].get('opacity', 1) * 100, 1), 'angle': d.get('angle'), 'distance': d.get('distance'), 'blur': d.get('size'), 'spread': round((d.get('spread') or 0) * 100, 1)}
    return out


def layer_tree(c):
    """The session's layer tree with each text layer's text, style and bounds (write_cache's groups, unsaved)."""
    t = tree(c)
    # each text's layout fingerprint (type.layoutDigest): the browser's Capishot lays a text out exactly as this one
    # given the same font files, and says so when its own differs (capi-stage.js checkLayout)
    try:
        digests = {l.get('layer'): l.get('digest') for l in (c.run('type.layoutDigest') or {}).get('layers') or []}
    except CapiError:
        digests = {}
    # (an effect's settings only come with the styles: asked only when a text has one)
    has_fx = any((n.get('effects') or {}).get('items') for n in walk_layers(c.inspect()['layers']))
    fx_of = {n.get('id'): n['effects']['items'] for n in walk_layers(c.call('doc.inspect', textStyle=True).get('layers') or []) if (n.get('effects') or {}).get('items')} if has_fx else {}
    for g in GROUPS:
        if not g.startswith('lang_') or g not in t:
            continue
        for chl in t[g]['children']:
            if chl['kind'] == 'Type':
                try:
                    info = c.run('type.info', layer=chl['id'])
                except CapiError:
                    continue
                if digests.get(chl['id']):
                    chl['layout'] = digests[chl['id']]
                runs = info.get('runs') or []
                st = ((runs[0] if runs else {}) or {}).get('style', {})
                col = (st.get('color') or {}).get('c') or [0, 0, 0]
                ppt = info.get('pxPerPt') or 1.0
                chl['text'] = info.get('text', '')
                chl['point'] = info.get('shape') == 'Point'
                sh_ = info.get('shape')
                chl['shape'] = (next(iter(sh_), '') if isinstance(sh_, dict) else str(sh_ or '')).lower()
                chl['style'] = {'font': st.get('font_family'), 'fontStyle': st.get('font_style'),
                                'size': round((st.get('size_pt') or st.get('size') or 0) * ppt, 2),
                                'color': '#%02x%02x%02x' % tuple(int(round(v * 255)) for v in col[:3]),
                                'fauxBold': st.get('faux_bold', False), 'fauxItalic': st.get('faux_italic', False)}
                # (words of their own: a copy that compares this listing sees them change, the first run alone wouldn't say)
                if len(info.get('runs') or []) > 1:
                    chl['style']['parts'] = zlib.crc32(json.dumps([[r.get('start'), r.get('end'), r.get('style')] for r in info['runs']], sort_keys=True).encode())
                    chl['words'] = [{'text': info.get('text', '')[int(r.get('start') or 0):int(r.get('end') or 0)], 'font': (r.get('style') or {}).get('font_family'),
                                     'color': '#%02x%02x%02x' % tuple(int(round(v * 255)) for v in (((r.get('style') or {}).get('color') or {}).get('c') or [0, 0, 0])[:3]),
                                     'bold': (r.get('style') or {}).get('faux_bold', False), 'italic': (r.get('style') or {}).get('faux_italic', False)} for r in info['runs']]
                # (its effects: the page's picture changes with them though its letters don't move; an agent reads its gradient and shadow here)
                if chl['id'] in fx_of:
                    items = fx_of[chl['id']]
                    chl['style']['effects'] = zlib.crc32(json.dumps([e.get('fx') for e in items], sort_keys=True).encode())
                    chl['style'].update(fx_said(items))
                # (what the panel sets, when it isn't the plain one)
                # (as it is seen: a leaned text is stored left with indents and drawn centred, said «left» before)
                para = ((info.get('paragraphs') or [{}])[0].get('style') or {}).get('align')
                if para in ('Left', 'Right'):
                    para = lines_align(info).capitalize()
                # (always said, centre too: a page that said none for centre had its texts made left on the open pages)
                chl['style']['align'] = (para or 'Center').lower()
                if st.get('tracking'):
                    chl['style']['tracking'] = st['tracking']
                if st.get('caps') not in (None, 'Normal'):
                    chl['style']['caps'] = str(st['caps']).lower()
                # a family the library doesn't serve is drawn by Capishot in a fallback face, silently: said here
                # (the served manifest first: reading every font file of the library takes a while, an editor's save
                # happens every few seconds)
                if st.get('font_family') and st.get('font_family') not in served_families() and st.get('font_family') not in {f for f, _ in font_index()}:
                    chl['style']['font_known'] = False
                # the angle it is turned by (degrees, clockwise on the page): edit_text rotate adds to it
                tf = info.get('transform') or [1, 0, 0, 1, 0, 0]
                ang = round(float(np.degrees(np.arctan2(tf[1], tf[0]))), 1)
                if abs(ang) >= 0.1:
                    chl['style']['rotation'] = ang
                # (its whole frame: a tool's turn or lean, told to the open copies: liveops.rs text_ops)
                chl['transform'] = [round(float(v), 4) for v in tf[:6]]
                # letter width / height in % (edit_text hscale sets the width; 100 = as drawn)
                # (Capishot keeps them as fractions: 1.0 = 100 %)
                for k_, v_ in (('hscale', st.get('horizontal_scale')), ('vscale', st.get('vertical_scale'))):
                    if isinstance(v_, (int, float)) and v_ > 0 and abs(v_ * 100 - 100) >= 0.5:
                        chl['style'][k_] = round(float(v_) * 100, 1)
                b = info.get('bounds')
                if b and len(b) == 4:  # type.info gives [x0, y0, x1, y1]; the layer tree uses [x, y, w, h]
                    chl['bounds'] = [b[0], b[1], b[2] - b[0], b[3] - b[1]]
    return t


TOLD = []  # the ops a tool said itself since the last job_trees: what the layer trees don't show (a text's corners, its shape, one word's style)


def tell_op(op):
    """A live op whoever has the page open takes for what a tool just did in the session (its `kind` and `data` as a
    person's: apply_live, the app's liveops)."""
    TOLD.append(op)


def job_trees(path, before, after):
    """A tool's edit's layer trees before and after it, as the server diffs them (jobs.rs, liveops.rs `text_ops`), and
    the ops the tool said itself (tell_op)."""
    tmp = path + '.tmp'
    # (this file runs as __main__, the tools import it as `page`: two lists)
    other = getattr(sys.modules.get('page'), 'TOLD', TOLD)
    told = TOLD + (other if other is not TOLD else [])
    json.dump({'before': {'groups': before}, 'after': {'groups': after}, 'ops': told}, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False)
    TOLD.clear(); other.clear()
    os.replace(tmp, path)


def cached_groups(project, ch, pg):
    try:
        return json.load(open(cache_path(project, ch, pg), encoding='utf-8'))['groups']
    except Exception:
        return None


def changed_groups(old, new):
    """The groups whose layers differ (names, places, texts, styles) between two layer trees."""
    sig = lambda t, g: [(x.get('name'), x.get('kind'), x.get('bounds'), x.get('visible'), x.get('text'), json.dumps(x.get('style'), sort_keys=True))
                        for x in ((t or {}).get(g) or {}).get('children', [])]
    return [g for g in GROUPS if sig(old, g) != sig(new, g)]


def save_page(c, project, ch, pg, by='human', extra_tags=(), only_tags=None, burst=False, merged='exact'):
    """Saves the page PSD; the version it replaces goes to the history named with the groups this change touched
    (psd@<ms>@<by>@clean+lang_es.psd), so each step can be reverted on its own. `burst`: an editor's save, one step
    with the same person's saves just before (snapshot). `merged`: the PSD's merged image, 'exact' (as Photoshop draws
    it) or 'fast' (Capishot's own composite, ~3 times faster to save) for an edit on the way (the views are rendered
    from the layers either way; only a viewer of the merged image sees it)."""
    out = psd_path(project, ch, pg)
    # (the changes left unsaved in the session before this job go out in this save too: their groups with it)
    log_path = c.shared.oplog if c.shared else (os.environ.get('CAPIKOMA_CAPI_OPLOG') if capi.REPLAY else None)
    logged = {t for e in capi.oplog_read(log_path) for t in e.get('tags') or []}
    if logged:
        extra_tags = set(extra_tags) | logged
        only_tags = None if only_tags is None else sorted(set(only_tags) | logged)
    old = cached_groups(project, ch, pg)
    snap = snapshot(project, ch, pg, by, burst)
    ensure_rgb(c, log=lambda *a: None)
    t = tree(c)
    set_views(c, t, SAVED_VISIBLE)
    makedirs_for(out); c.call('doc.save', path=out, mergedImage=merged); chown(out)
    write_cache(c, project, ch, pg)
    if snap:
        tags = list(only_tags) if only_tags is not None else sorted(set(changed_groups(old, cached_groups(project, ch, pg)) if old is not None else GROUPS) | set(extra_tags))
        # a change no layer list shows (a toggle of the views only): `none`, no step's revert goes back to it
        d = history_dir(project, ch, pg)
        parts = snap[:-4].split('@')
        if len(parts) > 3:
            # a save joined to the version before (burst): the groups of every save in it
            tags = sorted((set(parts[3].split('+')) - {'none'}) | set(tags))
        name = '@'.join(parts[:3]) + '@' + '+'.join(tags or ['none']) + '.psd'
        os.replace(os.path.join(d, snap), os.path.join(d, name))
        bf = os.path.join(d, '.burst.json')
        if burst and os.path.exists(bf):
            json.dump({**json.load(open(bf, encoding='utf-8')), 'file': name}, open(bf, 'w', encoding='utf-8'))


# The ops an edit may leave unsaved in the page's session (docs/realtime.md, phase 2): they redo the same from the PSD
# after a crash (no AI, no outside file but the editor's kit, which the server keeps).
DEFER_OPS = {'text', 'delete', 'visible', 'rename', 'merge_kit', 'live'}


LIVE_ALIGN = {'Center': 'center', 'Right': 'right', 'JustifyLeft': 'justify', 'JustifyCenter': 'justifyCenter', 'JustifyRight': 'justifyRight',
              'JustifyAll': 'justifyAll'}


def char_style_keys(st):
    """A character style of type.info as type.setStyle's keys."""
    k = {'font': st.get('font_family'), 'fontStyle': st.get('font_style'), 'size': st.get('size_pt'), 'tracking': st.get('tracking'), 'language': st.get('language'),
         'baselineShift': st.get('baseline_shift_pt'), 'fauxBold': st.get('faux_bold'), 'fauxItalic': st.get('faux_italic'),
         'underline': st.get('underline'), 'strikethrough': st.get('strikethrough'), 'leading': st.get('leading_pt') or 'auto',
         'caps': {'AllCaps': 'all', 'SmallCaps': 'small'}.get(st.get('caps'), 'normal')}
    for frm, to in (('horizontal_scale', 'horizontalScale'), ('vertical_scale', 'verticalScale')):
        if st.get(frm) is not None:
            k[to] = st[frm] * 100
    col = (st.get('color') or {}).get('c')
    if col:
        k['color'] = '#%02x%02x%02x' % tuple(round(max(0.0, min(1.0, v)) * 255) for v in col[:3])
    return {a: b for a, b in k.items() if b is not None and b != ''}


def near_color(a, b):
    """Two colours (#rrggbb) taken for the same: an agent's lettering samples the raw's near-black."""
    try:
        return all(abs(int(a[i:i + 2], 16) - int(b[i:i + 2], 16)) <= 16 for i in (1, 3, 5))
    except (TypeError, ValueError):
        return a == b


def font_key(f):
    """A family's name to compare (the app's fonts::key)."""
    return ''.join(ch for ch in str(f or '').lower() if ch.isalnum())


def same_style_key(keys, k, want):
    """A run's `k` still says `want` (char_style_keys' words; the Rust twin is textstyle.rs same_key)."""
    if k == 'font':
        return font_key(keys.get('font')) == font_key(want)
    if k == 'color':
        return near_color(str(keys.get('color') or '#000000'), str(want))
    have = keys.get(k, {'fauxBold': False, 'fauxItalic': False, 'caps': 'normal'}.get(k))
    if isinstance(have, (int, float)) and not isinstance(have, bool) and isinstance(want, (int, float)):
        return abs(have - want) < 0.0015 + 0.05 * (k == 'size')
    return have == want


def follow_parts(n, runs, paras, change):
    """A tag's change on one text (textstyle.rs follow_text, the same rule): `change` says each key's new value and in `from`
    what the tag said; each run and paragraph that still says that takes it, the rest are the text's own. `runs`, `paras`:
    [(start, end, keys)]. -> [(range or None, keys)]."""
    fr = change.get('from') or {}
    def of(list_, pick):
        parts = []
        for a, b, k in list_:
            out = pick(k)
            if parts and parts[-1][1] == out and parts[-1][0][1] == a:
                parts[-1][0][1] = b
            else:
                parts.append(([a, b], out))
        return [(None if r == [0, n] else r, k) for r, k in parts if k]
    def chars(k):
        out, own_font = {}, 'font' in fr and not same_style_key(k, 'font', fr['font'])
        for key, v in change.items():
            if key in ('from', 'stroke', 'align', 'gradient', 'shadow'):
                continue
            if key == 'fontStyle':
                if not own_font:
                    out[key] = v
            elif key in fr and same_style_key(k, key, fr[key]):
                out[key] = v
        return out
    parts = of(runs, chars)
    if 'align' in change:
        parts += of(paras, lambda k: {'align': change['align']} if k.get('align') == fr.get('align') else {})
    return parts


def stroke_follows(have, said):
    """A text's outline {width, color} (or None) is what the tag said (a width of 0: none)."""
    w = float((said or {}).get('width') or 0)
    if not have or not have.get('width'):
        return w <= 0
    return w > 0 and abs(float(have['width']) - w) < 0.05 and near_color(have.get('color') or '#ffffff', said.get('color') or '#ffffff')


def fx_follows(node, key, said):
    """A layer's gradient, shadow, second outline, glow, opacity or orientation (a doc.inspect node) is what a tag said of it (None: none)."""
    if key in ('stroke2', 'glow', 'opacity', 'orientation'):
        have = extra_of(node).get(key)
        if key == 'stroke2':
            return stroke_follows(have, said)
        if key == 'glow':
            if not have or not said:
                return not have and not said
            return near_color(have['color'], said.get('color') or '#ffffff') and all(abs(float(have[k]) - float(said.get(k) or 0)) < 0.05 for k in ('size', 'opacity'))
        if key == 'opacity':
            return abs(float(have) - float(100 if said is None else said)) < 0.5
        return have == (said or 'horizontal')
    id_, body_ = ('gradientOverlay', 'GradientOverlay') if key == 'gradient' else ('dropShadow', 'DropShadow')
    on = next((e for e in (node.get('effects') or {}).get('items') or [] if e.get('id') == id_ and ((e.get('fx') or {}).get(body_) or {}).get('common', {}).get('enabled') is not False), None)
    if on is None or not said:
        return on is None and not said
    want = (gradient_effect(said) if key == 'gradient' else None)
    body = on['fx'][body_]
    hexa = lambda col: '#%02x%02x%02x' % tuple(round(max(0.0, min(1.0, v)) * 255) for v in col['c'][:3])
    if key == 'gradient':
        g, w = body.get('gradient') or {}, want['fx'][body_]['gradient']
        return g.get('style') == w['style'] and abs(float(g.get('angle') or 0) - w['angle']) < 0.01 and [(round(at, 3), hexa(col)) for at, col in g.get('stops') or []] == [(round(at, 3), hexa(col)) for at, col in w['stops']]
    return near_color(hexa(body['color']), said.get('color') or '#000000') and all(abs(float(body.get(a) or 0) * m - float(said.get(b) or 0)) < 0.05 for a, b, m in (('angle', 'angle', 1), ('distance', 'distance', 1), ('size', 'blur', 1), ('spread', 'spread', 100)))


FX_KEYS = ('stroke', 'gradient', 'shadow', 'stroke2', 'glow', 'opacity', 'orientation')


def extra_of(node):
    """A text's second outline {width (past the first), color}, outer glow {color, opacity, size}, opacity (0..100) and
    orientation, from a doc.inspect {textStyle} node (the app's textstyle.rs Extra)."""
    hexa = lambda col: '#%02x%02x%02x' % tuple(round(max(0.0, min(1.0, v)) * 255) for v in col[:3])
    on = lambda e, body: ((e.get('fx') or {}).get(body) or {}).get('common', {}).get('enabled') is not False
    items = (node.get('effects') or {}).get('items') or []
    rings = [e['fx']['Stroke'] for e in items if e.get('id') == 'stroke' and on(e, 'Stroke')]
    out = {'stroke2': None, 'glow': None, 'opacity': round(float(node.get('opacity', 1.0)) * 100, 1),
           'orientation': 'vertical' if ((node.get('text') or {}).get('style') or {}).get('orientation') == 'Vertical' else 'horizontal'}
    if len(rings) > 1 and float(rings[1].get('size') or 0) > float(rings[0].get('size') or 0):
        col = ((rings[1].get('paint') or {}).get('Color') or {}).get('c')
        out['stroke2'] = {'width': round(float(rings[1]['size']) - float(rings[0].get('size') or 0), 3), 'color': hexa(col) if col else '#000000'}
    g = next((e['fx']['OuterGlow'] for e in items if e.get('id') == 'outerGlow' and on(e, 'OuterGlow')), None)
    if g:
        col = ((g.get('paint') or {}).get('Color') or {}).get('c')
        out['glow'] = {'color': hexa(col) if col else '#ffffff', 'opacity': round(float(g['common'].get('opacity', 1)) * 100, 1), 'size': float(g.get('size') or 0)}
    return out


def stroke_of(node):
    """A text's outline as {width, color} (a doc.inspect {textStyle} node), or None."""
    on = next((e for e in (node.get('effects') or {}).get('items') or [] if e.get('id') == 'stroke' and ((e.get('fx') or {}).get('Stroke') or {}).get('common', {}).get('enabled') is not False), None)
    body = ((on or {}).get('fx') or {}).get('Stroke') or {}
    col = ((body.get('paint') or {}).get('Color') or {}).get('c')
    return {'width': body.get('size') or 0, 'color': '#%02x%02x%02x' % tuple(round(max(0.0, min(1.0, v)) * 255) for v in col[:3]) if col else '#ffffff'} if on else None


def follow_text(c, t, change):
    """A `style` op with `from` on type layer `t`: only what still follows the tag changes."""
    info = c.run('type.info', layer=t['id']) or {}
    n = len(info.get('text') or '')
    span = lambda r: (int(r.get('start', 0)), int(r.get('end', 0)))
    runs = [(*span(r), char_style_keys(r.get('style') or {})) for r in info.get('runs') or []]
    paras = [(*span(r), {'align': LIVE_ALIGN.get((r.get('style') or {}).get('align'), 'left')}) for r in info.get('paragraphs') or []]
    for rng, keys in follow_parts(n, runs, paras, change):
        c.run('type.setStyle', layer=t['id'], **keys, **({'range': rng} if rng else {}))
    if isinstance(change.get('stroke'), dict):
        node = next((x for x in walk_layers(c.call('doc.inspect', textStyle=True).get('layers') or []) if x.get('id') == t['id']), {})
        have = stroke_of(node)
        if stroke_follows(have, (change.get('from') or {}).get('stroke')):
            kept = outline_keeping_second(c, t['id'], change['stroke'], {})
            if kept.get('stroke2'):
                set_text_fx(c, t['id'], {'stroke2': kept['stroke2']})
    fx = {k: change[k] for k in ('gradient', 'shadow', 'stroke2', 'glow', 'opacity', 'orientation') if k in change}
    if fx:
        # (each only where it's still what the tag said)
        node = next((x for x in walk_layers(c.call('doc.inspect', textStyle=True).get('layers') or []) if x.get('id') == t['id']), {})
        fx = {k: v for k, v in fx.items() if fx_follows(node, k, (change.get('from') or {}).get(k))}
        if any(k in fx for k in ('gradient', 'shadow', 'stroke2', 'glow')):
            set_text_fx(c, t['id'], fx)
        set_text_layer(c, t['id'], fx)


def walk_layers(layers):
    for l in layers:
        yield l
        yield from walk_layers(l.get('children') or [])


def live_node(layers, path):
    """The layer at `group/name` (or a deeper path) of a doc.inspect tree, or None."""
    node, kids = None, layers or []
    for part in [x for x in str(path or '').split('/') if x]:
        node = next((l for l in kids if l.get('name') == part), None)
        if node is None:
            return None
        kids = node.get('children') or []
    return node


LIVE_PROPS = ('visible', 'opacity', 'blend', 'name', 'locked')


def apply_live(c, op, log=print):
    """One live op (docs/realtime.md §1, PSD px; the server's side of web/live-ops.js opCommands, the same Capishot
    commands): `{layer: "group/name", kind, data}`. A layer that is not there (deleted a moment before, renamed) is
    said and skipped: the op was told to the tabs already, the session follows what it can."""
    doc_ = c.inspect()
    if op.get('size'):
        op = live_op_at_size(op, doc_['width'], doc_['height'])
    kind, d, path = op.get('kind'), op.get('data') or {}, op.get('layer') or ''
    # (the app says a font as the manifest's rows do: a file's other name, which this Capishot would draw in a fallback face)
    if kind in ('create', 'style') and d.get('font'):
        try:
            d = dict(d, font=library_family(d['font']))
        except SystemExit:
            pass
    layers = doc_['layers']
    parts = [x for x in path.split('/') if x]
    if kind == 'masks':
        # (the page's text masks: no layer of the PSD; each text's vector mask from them)
        return apply_masks(c, (d.get('list') or []), doc_)
    if kind == 'create':
        if live_node(layers, path):
            return  # (made already: a create never conflicts)
        par = live_node(layers, '/'.join(parts[:-1])) if len(parts) > 1 else None
        if len(parts) > 1 and par is None:
            log(f'live: no group for {path}'); return
        sel = par['children'][0] if par and par.get('children') else par
        if sel:
            c.run('layer.select', layer=sel['id'])
        name = parts[-1]
        if d.get('type') == 'text':
            q = {k: d[k] for k in ('text', 'x', 'y', 'box', 'font', 'fontStyle', 'size', 'color', 'align', 'leading', 'tracking') if d.get(k) is not None}
            lid = c.run('type.create', **{'text': '', **q})['layer']
        elif d.get('type') == 'group':
            lid = c.run('layer.new.group', name=name)['layer']
        else:
            lid = c.run('layer.new.layer')['layer']
        c.run('layer.setProps', layer=lid, name=name, **{k: d[k] for k in ('visible', 'opacity', 'blend') if k in d})
        if par:
            c.run('layer.moveTo', layer=lid, target=par['id'], position='into')
        return
    t = live_node(layers, path)
    if t is None:
        log(f'live: no layer {path} ({kind} skipped)'); return
    if kind == 'delete':
        if t.get('locked'):
            c.run('layer.setProps', layer=t['id'], locked=False)
        c.run('layer.select', layer=t['id']); c.run('layer.delete')
    elif kind == 'props':
        pr = {k: d[k] for k in LIVE_PROPS if k in d}
        if pr:
            c.run('layer.setProps', layer=t['id'], **pr)
        dx, dy = round(float(d.get('dx') or 0)), round(float(d.get('dy') or 0))
        if dx or dy:
            if t.get('kind') in ('Text', 'Type'):
                c.run('type.edit', layer=t['id'], move=[dx, dy])
            else:
                # (Capishot refuses to move a hidden layer: shown for the move, hidden again)
                hidden = pr.get('visible', t.get('visible', True)) is False
                if hidden:
                    c.run('layer.setProps', layer=t['id'], visible=True)
                c.run('layer.translate', layer=t['id'], dx=dx, dy=dy)
                if hidden:
                    c.run('layer.setProps', layer=t['id'], visible=False)
        box = d.get('box')
        if t.get('kind') in ('Text', 'Type') and isinstance(box, list) and len(box) == 4:
            c.run('type.edit', layer=t['id'], box=[round(float(v)) for v in box])
        # (its shape: the points of the document its lines wrap in)
        area = d.get('area')
        if t.get('kind') in ('Text', 'Type') and isinstance(area, list) and len(area) >= 3:
            c.run('type.edit', layer=t['id'], path={'subpaths': [{'closed': True, 'knots': area}]}, vertical='center')
        # (no shape at all: point text, its lines where they are written; its place comes in `transform`, after)
        pt = d.get('point')
        if t.get('kind') in ('Text', 'Type') and isinstance(pt, list) and len(pt) == 2:
            c.run('type.edit', layer=t['id'], point=[float(v) for v in pt])
        # (turned or scaled: the text's whole frame, absolute, so applying it twice is applying it once)
        tf = d.get('transform')
        if t.get('kind') in ('Text', 'Type') and isinstance(tf, list) and len(tf) == 6:
            # (said with who sent it: Fire Punch c003 p100's BZ went back to one same place again and again, and no
            # one knew whose op put it there)
            log(f"live transform {op.get('layer')} by {op.get('by') or '?'}: {[round(float(v), 2) for v in tf]}")
            c.run('type.edit', layer=t['id'], transform=[float(v) for v in tf])
        # (its perspective: its corners, absolute: an op seen twice goes no further, any copy ends on these)
        ps = d.get('perspective')
        if t.get('kind') in ('Text', 'Type') and isinstance(ps, dict) and ps.get('flat'):
            c.run('type.edit', layer=t['id'], perspective=None)
            b = (c.run('type.info', layer=t['id']) or {}).get('bounds')
            # (a text reopened in perspective has its frame at the page's corner, its place only in its corners: it goes back
            # to where it was drawn)
            if b and ps.get('quad'):
                xs, ys = [float(p[0]) for p in ps['quad']], [float(p[1]) for p in ps['quad']]
                if b[2] <= min(xs) or b[0] >= max(xs) or b[3] <= min(ys) or b[1] >= max(ys):
                    c.run('type.edit', layer=t['id'], move=[(min(xs) + max(xs) - b[0] - b[2]) / 2, (min(ys) + max(ys) - b[1] - b[3]) / 2])
        elif t.get('kind') in ('Text', 'Type') and isinstance(ps, dict) and ps.get('quad'):
            c.run('type.edit', layer=t['id'], perspective={'quad': ps['quad']})
    elif kind == 'text':
        if isinstance(d.get('text'), str):
            # (the same words again change nothing: Capishot lays a skewed text out again on them, moved and smaller,
            # Fire Punch c003 p100's BZ)
            now_ = ((c.run('type.info', layer=t['id']) or {}).get('text') or '').replace('\r', '\n')
            if now_ != d['text'].replace('\r', '\n'):
                c.run('type.edit', layer=t['id'], text=d['text'])
        elif isinstance(d.get('replace'), dict):
            r = d['replace']; now = (c.run('type.info', layer=t['id']) or {}).get('text') or ''
            c.run('type.edit', layer=t['id'], text=now[:int(r.get('start', 0))] + str(r.get('text') or '') + now[int(r.get('end', 0)):])
    elif kind == 'style':
        # (a tag's change: only what still follows the tag)
        if d.get('from') is not None:
            return follow_text(c, t, d)
        # (its outline, gradient, shadow, second outline and glow are layer effects, their px already the page's; its opacity
        # the layer's, its orientation the type's)
        keys = {k: v for k, v in d.items() if k not in FX_KEYS}
        if keys:
            c.run('type.setStyle', layer=t['id'], **keys)
        if isinstance(d.get('stroke'), dict):
            d = outline_keeping_second(c, t['id'], d['stroke'], d)
        if any(k in d for k in ('gradient', 'shadow', 'stroke2', 'glow')):
            set_text_fx(c, t['id'], d)
        set_text_layer(c, t['id'], d)
    elif kind == 'order':
        to = live_node(layers, d.get('target'))
        if to is None or d.get('position') not in ('above', 'below', 'into'):
            log(f'live: no place {d.get("target")} for {path}'); return
        c.run('layer.moveTo', layer=t['id'], target=to['id'], position=d['position'])
    elif kind == 'mask':
        if d.get('reveal'):
            c.run('layer.layerMask.revealAll', layer=t['id'])
        elif d.get('hide'):
            c.run('layer.layerMask.hideAll', layer=t['id'])
        elif d.get('delete') and t.get('hasMask'):
            c.run('layer.layerMask.delete', layer=t['id'])
        elif d.get('png'):
            c.run('layer.layerMask.set', layer=t['id'], png=d['png'], x=round(float(d.get('x') or 0)), y=round(float(d.get('y') or 0)),
                  mode='over' if d.get('mode') == 'over' else 'replace')
    elif kind == 'pixels':
        # (a brush stroke, an eraser, a fill or a LaMa patch of someone's: the picture of that rect, the layer's own
        # pixels; the layer keeps its id and name)
        if t.get('kind') in ('Group', 'Text', 'Type') or not d.get('png'):
            log(f'live: no pixels into {path}'); return
        c.run('layer.putPixels', layer=t['id'], png=d['png'], x=round(float(d.get('x') or 0)), y=round(float(d.get('y') or 0)),
              mode='over' if d.get('mode') == 'over' else 'replace')
    elif kind == 'script':
        return  # (a page's guion: no layer of the PSD, kept by the server)
    else:
        raise SystemExit(f'live op {kind} is not taken')


def text_mask_path(masks, path, size):
    """Text layer `path`'s vector mask as Capishot's path from the page's masks (src/textmasks.rs; the app's masks.rs
    path_for), or None when none takes it: the positives combine (with none, the whole page first), the negatives are
    taken out."""
    on = [m for m in masks if m.get('shown', True) and len(m.get('points') or []) >= 3 and (not m.get('texts') or path in m['texts'])]
    if not on:
        return None
    knots = lambda pts: [[round(float(x), 2), round(float(y), 2)] for x, y in pts]
    pos = [m for m in on if m.get('kind') != 'negative']
    subs = [] if pos else [{'closed': True, 'op': 'combine', 'knots': knots([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]])}]
    subs += [{'closed': True, 'op': 'combine', 'knots': knots(m['points'])} for m in pos]
    subs += [{'closed': True, 'op': 'subtract', 'knots': knots(m['points'])} for m in on if m.get('kind') == 'negative']
    return {'subpaths': subs, 'fillRule': 'nonzero'}


def apply_masks(c, masks, doc_=None):
    """The page's text masks laid on its texts: each text layer of a language its vector mask, unlinked (it stays where the
    page has it when the text moves), or none when no mask takes it."""
    doc_ = doc_ or c.inspect()
    size = (doc_['width'], doc_['height'])
    for g in doc_['layers']:
        if not str(g.get('name') or '').startswith('lang_'):
            continue
        for t in g.get('children') or []:
            if t.get('kind') not in ('Text', 'Type'):
                continue
            p = text_mask_path(masks, f"{g['name']}/{t['name']}", size)
            if p is not None:
                c.run('layer.vectorMask.add', layer=t['id'], path=p)
                c.run('layer.vectorMask.edit', layer=t['id'], linked=False)
            elif t.get('hasVectorMask'):
                c.run('layer.vectorMask.delete', layer=t['id'])


def text_masks_of(project, ch, pg):
    """The page's text masks as the server keeps them (src/textmasks.rs), or []."""
    try:
        return json.load(open(os.path.join(proj_dir(project), '.capikoma', 'masks', ch, f'{pg}.json'), encoding='utf-8')) or []
    except (OSError, ValueError):
        return []


def deferrable(c, ops):
    return c.can_defer() and not capi.REPLAY and bool(ops) and all(op.get('op') in DEFER_OPS for op in ops)


def keep_unsaved(c, project, ch, pg, extra_tags=(), only_tags=None):
    """save_page for a change left in the session: the layer cache (what Capikoma shows) of it, the PSD on disk as it
    was. -> the groups it touched (the history step `page.py flush` makes)."""
    old = cached_groups(project, ch, pg)
    ensure_rgb(c, log=lambda *a: None)
    set_views(c, tree(c), SAVED_VISIBLE)
    write_cache(c, project, ch, pg)
    if only_tags is not None:
        return sorted(only_tags)
    return sorted(set(changed_groups(old, cached_groups(project, ch, pg)) if old is not None else GROUPS) | set(extra_tags))


def live_batch(project, ch, pg, batch, log=print):
    """One batch of live ops into the page's session (`page.py live`): `{runs: [{by, ops, ids}]}` (each run one
    author's ops, in order). Applied in one talk to the session (its lock held only for it), one op log entry per run,
    no view rendered (the flush renders the views they touched). -> ms taken."""
    t0 = time.monotonic()
    psd = psd_path(project, ch, pg)
    rl = rules(project)
    langs = work_langs(rl, (rl.get('obra') or {}).get('idioma_base') or 'es')
    with Capi(proj_dir(project)) as c:
        if not c.can_defer():
            raise CapiError('no page session for live ops')
        open_psd(c, psd)
        runs = batch.get('runs') or []
        for r in runs:
            for lo in r.get('ops') or []:
                try:
                    apply_live(c, lo, log)
                except CapiError as e:  # (one op Capishot refuses: the ones after it, maybe another person's, still go in)
                    log(f'live: {lo.get("kind")} {lo.get("layer")}: {e}')
        # (a new text takes the page's masks: those of every text, or that name it)
        made = any(lo.get('kind') == 'create' and str(lo.get('layer') or '').startswith('lang_') for r in runs for lo in r.get('ops') or [])
        if made and (masks := text_masks_of(project, ch, pg)):
            try:
                apply_masks(c, masks)
            except CapiError as e:
                log(f'live: the masks on a new text: {e}')
        ensure_rgb(c, log=lambda *a: None)
        write_cache(c, project, ch, pg)
        for r in runs:
            ops = [{'op': 'live', 'ops': r.get('ops') or []}]
            vs = views_touched(ops, langs)
            tags = sorted({str(lo.get('layer') or '').split('/')[0] for lo in ops[0]['ops']} & set(GROUPS)) if vs is not None else list(GROUPS)
            # (`live`: the server's journal ids now in the session, never given again after a crash)
            c.defer_save({'page': f'{project}/{ch}/{pg}', 'ops': ops, 'by': r.get('by') or 'human', 'tags': tags,
                          'render': vs if vs is not None else ['all'], 'live': r.get('ids') or []})
    return round((time.monotonic() - t0) * 1000)


def cmd_live(project, ch, pg, log=print):
    """The page's live-op applier (docs/realtime.md, phase 5): kept running by the server while the page gets live
    ops, it reads one batch a line on stdin and answers `{ok, ms}` (or `{ok: false, error}`) a line on stdout.
    Python, Capishot's session and the page are loaded once: a batch costs tens of ms, not a process."""
    err = lambda *a: print(*a, file=sys.stderr, flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            batch = json.loads(line)
            ms = live_batch(project, ch, pg, batch, log=err)
            out = {'ok': True, 'ms': ms}
        except (Exception, SystemExit, capi.PageLost) as e:
            out = {'ok': False, 'error': str(e)}
        print(json.dumps(out), flush=True)


def newest_view_ns(project, ch, pg):
    ns = [os.stat(render_path(project, v, ch, pg)).st_mtime_ns for v in ['raw', 'clean'] + list(LANGS)
          if os.path.exists(render_path(project, v, ch, pg))]
    return max(ns, default=None)


def cmd_flush(project, ch, pg, log=print):
    """Writes the page PSD the page's session holds with changes left unsaved (the op log, CAPIKOMA_CAPI_OPLOG): one
    history step for them all, the PSD dated as its views (rendered when the changes were made, so none goes stale).
    When the session lost them (it went, the server stopped, a job failed on top), they are done again from the PSD."""
    path = os.environ.get('CAPIKOMA_CAPI_OPLOG')
    if not capi.oplog_read(path):
        log('nothing unsaved')
        return
    psd = psd_path(project, ch, pg)
    capi.REPLAY = True
    with Capi(proj_dir(project)) as c:
        c.call('doc.open', path=psd)
        # (read holding the page: what a job's save took into the PSD while this waited for it is not done a second time)
        entries = capi.oplog_read(path)
        if not entries:
            log('nothing unsaved')
            return
        by = entries[-1].get('by') or 'human'
        if c.reused:
            old_ns, at = os.stat(psd).st_mtime_ns, newest_view_ns(project, ch, pg)
            tags = sorted({t for e in entries for t in e.get('tags') or []})
            save_page(c, project, ch, pg, by, only_tags=tags, burst=all(e.get('burst') for e in entries), merged='fast')
            # (live ops render no view as they come: the views they touched, now; only the others keep their pictures)
            vs = {v for e in entries for v in e.get('render') or []}
            # (a view drawn again is another picture: the stamp in its address moves, past any view's time)
            at = max(at or 0, old_ns) + 1_000_000 if vs else max(at or 0, old_ns + 1_000_000)
            os.utime(psd, ns=(at, at))
            touch_views(project, ch, pg, [] if 'all' in vs else [v for v in ['raw', 'clean'] + list(LANGS) if v not in vs], at)
            if vs:
                cmd_render(project, ch, pg, views=None if 'all' in vs else sorted(vs), log=log, only='all' not in vs, c=c)
            write_cache(c, project, ch, pg)
            c.shared.write_stamp()
            log(f'saved {len(entries)} change(s) left in the session')
            return
        if c.shared:
            c.shared.pass_hold()  # (no other client between this look at the log and its replay)
    log(f'the session lost {len(entries)} unsaved change(s): done again from the PSD')
    cmd_edit(project, ch, pg, [op for e in entries for op in e.get('ops') or []], by=by)
    capi.oplog_clear(path)


def made_path(project, ch, pg):
    return os.path.join(proj_dir(project), '.capikoma', 'made', ch, f'{pg}.json')


def made_load(project, ch, pg):
    """Who made a page's layers through the agent API: {layers: {group/name: agente:…}, last: {group: agente:… (its last change)}}."""
    try:
        return json.load(open(made_path(project, ch, pg), encoding='utf-8'))
    except (OSError, ValueError):
        return {'layers': {}, 'last': {}}


def made_note(project, ch, pg, by, new, changed):
    """`new` layers (group/name) were made by `by`, whose last change touched the groups `changed`."""
    d = made_load(project, ch, pg)
    d['layers'].update({n: by for n in new})
    d['last'].update({g: by for g in changed})
    p = made_path(project, ch, pg); makedirs_for(p)
    tmp = p + f'.{os.getpid()}.tmp'
    json.dump(d, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False)
    os.replace(tmp, p); chown(p)


def history_entries(project, ch, pg):
    """The page's versions, newest first: {file, ms, tags} (an old version without tags may have touched anything)."""
    d = history_dir(project, ch, pg)
    out = []
    for f, _ in history_stems(d):
        parts = f[:-4].split('@')
        try:
            out.append({'file': f, 'ms': int(parts[1]), 'tags': parts[3].split('+') if len(parts) > 3 else list(GROUPS)})
        except (IndexError, ValueError):
            pass
    return sorted(out, key=lambda e: -e['ms'])


def revert_source(project, ch, pg, group):
    """The version a revert of `group` goes back to: the one saved before its last change; right after a revert,
    the one before that (so reverting again keeps going back)."""
    rel = [e for e in history_entries(project, ch, pg) if group in e['tags'] or any(t.startswith(group + '~undo') for t in e['tags'])]
    if not rel:
        return None
    undo = [t for t in rel[0]['tags'] if t.startswith(group + '~undo')]
    if undo:
        since = int(undo[0].split('~undo', 1)[1])
        return next((e for e in rel if group in e['tags'] and e['ms'] < since), None)
    return rel[0] if group in rel[0]['tags'] else None


REVERT_LOOK = 8  # (a revert of one item: the group's versions looked at, at most, for one where the item was otherwise)


def revert_item_source(c, project, ch, pg, g, n):
    """The version a revert of item n's layers in `g` goes back to: from revert_source's on, the newest where they
    differ from the page's now (the group's last change may have been another item's). -> history entry or None."""
    first = revert_source(project, ch, pg, g)
    if not first:
        return None
    sig = lambda t: [(x.get('name'), x.get('bounds'), x.get('visible'), x.get('text'), json.dumps(x.get('style'), sort_keys=True))
                     for x in (t.get(g) or {}).get('children', []) if fragment_n(x.get('name') or '') == int(n)]
    now = sig(tree(c))
    rel = [e for e in history_entries(project, ch, pg) if g in e['tags'] and e['ms'] <= first['ms']][:REVERT_LOOK]
    for e in rel:
        c.call('doc.open', path=os.path.abspath(history_file(project, ch, pg, e['file'])))
        sess = c.call('session.list')
        docs = sess.get('documents') if isinstance(sess, dict) else sess
        i = len(docs) - 1
        c.call('doc.select', index=i)
        then = sig(tree(c))
        c.call('doc.close', index=i)
        c.call('doc.select', index=0)
        if then != now:
            return e
    return None


def psd_size_of(path):
    """A PSD's size from its header: (width, height), or None."""
    try:
        with open(path, 'rb') as fh:
            b = fh.read(26)
        if b[:4] != b'8BPS':
            return None
        return int.from_bytes(b[18:22], 'big'), int.from_bytes(b[14:18], 'big')
    except OSError:
        return None


def restore_group(c, g, src, log=print, n=None, names=None):
    """The page's group `g` replaced by the same group of another PSD (a version from the history); with `n`, only
    item n's layers (fragment_n_K) in it, the group's others as they are (dn p002: a revert of the whole lang_es
    meant for one item's skew undid another's text and centring); with `names`, only those layers."""
    t = tree(c)
    mine = (lambda x: x.get('name') in names) if names is not None else (lambda x: True) if n is None else (lambda x: fragment_n(x.get('name') or '') == int(n))
    for x in t.get(g, {}).get('children', []):
        if mine(x):
            c.run('layer.select', layer=x['id']); c.run('layer.delete')
    c.call('doc.open', path=os.path.abspath(src))
    sess = c.call('session.list')
    docs = sess.get('documents') if isinstance(sess, dict) else sess
    src_i = next((i for i, d in enumerate(docs) if os.path.basename(str(d.get('path') or d.get('name') or '')) == os.path.basename(src)), len(docs) - 1)
    page_i = 0 if src_i != 0 else 1
    # (a version from before a change of size: its layers at the page's size, in this open copy only)
    c.call('doc.select', index=page_i)
    pw, ph = c.inspect()['width'], c.inspect()['height']
    c.call('doc.select', index=src_i)
    page_resize(c, pw, ph, log)
    kids = [x for x in tree(c).get(g, {}).get('children', []) if mine(x)]
    if kids:
        c.call('doc.select', index=page_i)
        before = set(_all_ids(c.inspect()['layers']))
        c.call('doc.select', index=src_i)
        c.run('layer.copyToDocument', document=page_i, layers=[k['id'] for k in kids])
        c.call('doc.select', index=page_i)
        new = [l for l in _flat(c.inspect()['layers']) if l['id'] not in before]
        pt = tree(c)
        for l, k in reversed(list(zip(new, kids))):
            c.run('layer.setProps', layer=l['id'], name=k['name'])
            c.run('layer.moveTo', layer=l['id'], target=pt[g]['id'], position='into')
    c.call('doc.select', index=src_i)
    c.call('doc.close', index=src_i)
    c.call('doc.select', index=page_i)
    log(f"{g}{f' item {n}' if n is not None else ''}: {len(kids)} layer(s) back from {os.path.basename(src)}")
    return len(kids)


def cmd_restore(project, ch, pg, hid):
    import shutil
    if os.path.basename(hid) not in {n for n, _ in history_stems(history_dir(project, ch, pg))}:
        raise SystemExit(f'no history entry {hid}')
    snapshot(project, ch, pg, 'restore')
    # (after the snapshot: the version it was may be a delta now)
    src = history_file(project, ch, pg, hid)
    was_, now_ = psd_size_of(psd_path(project, ch, pg)), psd_size_of(src)
    shutil.copy2(src, psd_path(project, ch, pg)); chown(psd_path(project, ch, pg))
    if was_ and now_ and was_[0] != now_[0]:
        sidecars_resized(project, ch, pg, now_[0] / was_[0])
    # (the version's base, and what it holds of the cleaning: the version's clean layers are its own)
    ver = next((e for e in history_entries(project, ch, pg) if e['file'] == os.path.basename(hid)), None)
    rawp = raw_path(project, ch, pg)
    note = base_entry_at(rawp, ver['ms'], 'base' in ver['tags']) if ver else None
    if note:
        base_note(rawp, note['source'], inside=note.get('inside'))
    os.utime(psd_path(project, ch, pg))
    # what waited for Manga LaMa was of the clean this version replaces
    pending_update(project, ch, pg, clear=True)
    with Capi(proj_dir(project)) as c:
        c.call('doc.open', path=psd_path(project, ch, pg))
        write_cache(c, project, ch, pg)
    cmd_render(project, ch, pg)


# ---------------------------------------------------------------- cleaning a zone

def ray_ellipse(g, x, y, rays=120, iters=2500):
    """A balloon's ellipse around (x, y) found by rays: from the point, in every direction, where the ray enters ink
    (a few crossings each: letters first, the outline further on); RANSAC over 5 rays at a time, scored by how many
    rays cross on the ellipse; among those close to the best, the smallest (a ring of drawing around the balloon
    explains as many rays). It works when the outline is merged with a panel border or a sign's letters into one
    huge contour (a see-through balloon over a sign: no sample of five of its contour's points came from the outline
    alone). -> (area, [cx, cy, rx, ry, angle], score) or None."""
    H, W = g.shape
    rng = np.random.default_rng(1)
    rmax = int(min(900, 0.6 * max(H, W)))
    cands = []
    for thr in (90, 120, 150):
        dark = g < thr
        P_, R_ = [], []
        for k in range(rays):
            t = 2 * np.pi * k / rays
            r = np.arange(4, rmax)
            xs, ys = (x + r * np.cos(t)).astype(int), (y + r * np.sin(t)).astype(int)
            ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
            xs, ys = xs[ok], ys[ok]
            d = dark[ys, xs]
            ent = (np.flatnonzero(d[1:] & ~d[:-1]) + 1)[:6]
            P_ += [(xs[i], ys[i]) for i in ent]; R_ += [k] * len(ent)
        if len(set(R_)) < 0.7 * rays:
            continue
        P_ = np.array(P_, np.float64); R_ = np.array(R_)
        by_ray = {k: np.flatnonzero(R_ == k) for k in set(R_.tolist())}
        live = list(by_ray)
        for _ in range(iters):
            ks = rng.choice(live, 5, replace=False)
            pts = np.array([P_[rng.choice(by_ray[k])] for k in ks], np.float32)
            try:
                (cx, cy), (a_, b_), ang = cv2.fitEllipse(pts)
            except cv2.error:
                continue
            rx, ry = a_ / 2, b_ / 2
            if not (rx > 0 and ry > 0) or min(rx, ry) < 25 or max(rx, ry) > 0.6 * max(H, W) or max(rx, ry) > 8 * min(rx, ry):
                continue
            th = np.radians(ang); c_, s_ = np.cos(th), np.sin(th)
            u0, v0 = (x - cx) * c_ + (y - cy) * s_, -(x - cx) * s_ + (y - cy) * c_
            if (u0 / rx) ** 2 + (v0 / ry) ** 2 > 0.81:
                continue
            u = (P_[:, 0] - cx) * c_ + (P_[:, 1] - cy) * s_; v = -(P_[:, 0] - cx) * s_ + (P_[:, 1] - cy) * c_
            on = np.abs(np.sqrt((u / rx) ** 2 + (v / ry) ** 2) - 1) < max(0.03, 4 / min(rx, ry))
            sup = int(np.count_nonzero(np.bincount(R_[on], minlength=rays)))
            if sup >= 0.6 * rays:
                cands.append((rx * ry, [round(cx), round(cy), round(rx), round(ry), round(ang, 1)], sup, P_[on]))
    if not cands:
        return None
    top = max(c[2] for c in cands)
    area, e, sup, inl = min((c for c in cands if c[2] >= 0.9 * top), key=lambda c: c[0])
    # refined on all the points on it (least squares: five points leave it a few px off, and the outline redrawn
    # from it showed steps)
    try:
        (cx, cy), (a_, b_), ang = cv2.fitEllipse(inl.astype(np.float32))
        if abs(a_ / 2 * b_ / 2 - area) < 0.2 * area:
            e = [round(cx), round(cy), round(a_ / 2), round(b_ / 2), round(ang, 1)]
    except cv2.error:
        pass
    return (e[2] * e[3], e, sup)


def ellipse_fits_box(e, box):
    """Whether an ellipse [cx, cy, rx, ry, angle] is the balloon of a raw-px box the layout model saw: inside it
    (grown by 15 %, the model's boxes are loose) and filling at least a third of it (not a letter's ring)."""
    if not box:
        return True
    cx, cy, rx, ry, ang = [float(v) for v in e]
    t = np.radians(ang)
    hw, hh = np.hypot(rx * np.cos(t), ry * np.sin(t)), np.hypot(rx * np.sin(t), ry * np.cos(t))
    bw, bh = box[2] - box[0], box[3] - box[1]
    m = 0.15 * max(bw, bh)
    inside = cx - hw >= box[0] - m and cx + hw <= box[2] + m and cy - hh >= box[1] - m and cy + hh <= box[3] + m
    return inside and 4 * hw * hh >= bw * bh / 3


def find_balloon(raw, x, y, box=None):
    """find_balloon_of, made once per image and arguments (review asks it of the same raw on every call: 5.9 s of a 16-item page), kept with the regions (raw_memo_load)."""
    key = _fingerprint(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw) + (float(x), float(y), tuple(float(v) for v in box) if box else None)
    if key not in _FOUND:
        if len(_FOUND) > 400:
            _FOUND.clear()
        _FOUND[key] = find_balloon_of(raw, x, y, box)
    return copy.deepcopy(_FOUND[key])


_DARK = {}


def dark_contours(g, thr):
    """The contours of a page's pixels darker than `thr` (60 points or more) with their bounding boxes, kept for the
    page (find_balloon_of looked for them on the whole page for every text: ~1 s each, 4 s a page)."""
    import zlib
    key = (g.shape, thr, zlib.crc32(np.ascontiguousarray(g[::7, ::7]).tobytes()))
    if key not in _DARK:
        if len(_DARK) > 12:
            _DARK.clear()
        cs, _ = cv2.findContours((g < thr).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        _DARK[key] = [(c, cv2.boundingRect(c)) for c in cs if len(c) >= 60]
    return _DARK[key]


def find_balloon_of(raw, x, y, box=None):
    """The balloon around a raw-px point, even a see-through one over a sign (its outline is a thin dark ring that
    letters touch and the letters inside don't close): an ellipse fitted to a dark outline that holds the point,
    robustly (RANSAC: the points of letters merged with the outline don't pull it), the smallest good one; else the
    closed light region around it. `box`: the layout model's box of that balloon (detect's cache), which the
    ellipse must fit (a white panel or a phone's screen around the text is not the balloon); with nothing found in
    it, an ellipse inside it. -> {'ellipse': [cx, cy, rx, ry, angle], 'polygon': [x, y, ...], 'box': [...]} or None."""
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw
    H, W = g.shape
    rng = np.random.default_rng(0)
    best = None

    def judge(pts, e):
        (cx, cy), (a, b), ang = e
        rx, ry = a / 2, b / 2
        if not (rx > 0 and ry > 0) or min(rx, ry) < 25 or max(rx, ry) > 0.6 * max(H, W) or max(rx, ry) > 8 * min(rx, ry):
            return None
        if not ellipse_fits_box([cx, cy, rx, ry, ang], box):
            return None
        t = np.radians(ang)
        dx, dy = x - cx, y - cy
        u, v = dx * np.cos(t) + dy * np.sin(t), -dx * np.sin(t) + dy * np.cos(t)
        if (u / rx) ** 2 + (v / ry) ** 2 > 1:
            return None
        pu = (pts[:, 0] - cx) * np.cos(t) + (pts[:, 1] - cy) * np.sin(t)
        pv = -(pts[:, 0] - cx) * np.sin(t) + (pts[:, 1] - cy) * np.cos(t)
        r = np.sqrt((pu / rx) ** 2 + (pv / ry) ** 2)
        on = np.abs(r - 1) < max(0.03, 4 / min(rx, ry))
        # how much of the ring the outline really draws (10 degree sectors)
        cover = len(np.unique((np.degrees(np.arctan2(pv[on] / ry, pu[on] / rx)) // 10).astype(int)))
        return cover, int(on.sum()), (rx * ry)

    for thr in (90, 120, 150):
        for c, (bx, by, bw, bh) in dark_contours(g, thr):
            if not (bx <= x <= bx + bw and by <= y <= by + bh):
                continue
            pts = c[:, 0, :].astype(np.float64)
            cands = [cv2.fitEllipse(c)]
            # (an outline merged with letters is a few tenths of the contour: 5 points all on it, often enough)
            for _ in range(400):
                idx = rng.choice(len(pts), 5, replace=False)
                try:
                    cands.append(cv2.fitEllipse(pts[idx].astype(np.float32)))
                except cv2.error:
                    pass
            for e in cands:
                j = judge(pts, e)
                # a balloon's outline is drawn all round (over a sign too): most of the ring must be there
                if j is None or j[0] < 30:
                    continue
                (cx, cy), (a, b), ang = e
                # the most complete ring, then the one the most outline points follow (letters inside never win)
                score = (j[0], j[1])
                if best is None or score > best[2]:
                    best = (j[2], [round(cx), round(cy), round(a / 2), round(b / 2), round(ang, 1)], score)
    how = 'outline'
    if not best:
        best = ray_ellipse(g, x, y)
        how = 'rays'
        if best and not ellipse_fits_box(best[1], box):
            best = None
    if not best and box:
        # (the model saw a balloon there and no outline fits it: a see-through or open one; its box's ellipse)
        e = [round((box[0] + box[2]) / 2), round((box[1] + box[3]) / 2), round((box[2] - box[0]) / 2), round((box[3] - box[1]) / 2), 0.0]
        best = (e[2] * e[3], e, None)
        how = 'box'
    if best:
        cx, cy, rx, ry, ang = best[1]
        poly = cv2.ellipse2Poly((int(cx), int(cy)), (int(rx), int(ry)), int(round(ang)), 0, 360, 20)
        out = {'ellipse': best[1], 'polygon': [int(v) for p in poly for v in p], 'box': [int(poly[:, 0].min()), int(poly[:, 1].min()), int(poly[:, 0].max()), int(poly[:, 1].max())]}
        if how == 'rays':
            # (no closed outline holds the point: guessed from the dark met in each direction; an open balloon's
            # guess can be anything, an agent took a tiny one for the balloon)
            out['note'] = 'no closed outline around the point: guessed from rays, likely wrong for an open balloon (look before using it)'
        if how == 'box':
            out['note'] = 'no outline found: the ellipse inside the box the layout model saw for this balloon (look before using it)'
        return out
    m = region_for_box(g, [x - 2, y - 2, x + 2, y + 2])
    # (a light region as big as a panel is the panel's ground, not a balloon)
    if m is None or m.mean() > 0.06:
        return None
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 2, True)[:, 0, :]
    return {'ellipse': None, 'polygon': [int(v) for p in c for v in p], 'box': [int(c[:, 0].min()), int(c[:, 1].min()), int(c[:, 0].max()), int(c[:, 1].max())]}


def zone_mask(shapes, s, shape):
    """Shapes in raw px ([x0,y0,x1,y1] rects, [cx,cy,r] circles, polygons as flat lists) at the page scale."""
    return shapes_mask({'zone': shapes}, shape, s)


def fill_within(op, s, shape):
    """Where an op's fill may paint (page mask, uint8 0/1): its `inside` (the balloon's inside up to its outline, raw
    px polygons), never the outline the letters touch nor what lies past it; None when the op gives none."""
    if not op.get('inside'):
        return None
    m = (zone_mask(op['inside'], s, shape) > 0).astype(np.uint8)
    return m if m.any() else None


ZONE_CLEAN_IN = 0.6  # an earlier clean this much inside an erase's zone goes before it erases


def zone_cleans(t, zone):
    """The clean layers of tree `t` that a zone (page-size mask) touches, with how much of each one's box lies in the
    zone itself (each shape's own area: two zones apart never take what lies between them). -> [(layer, part)]"""
    H, W = zone.shape[:2]
    out = []
    for x in t.get('clean', {}).get('children', []):
        lx, ly, lw, lh = [int(round(v)) for v in (x.get('bounds') or [0, 0, 0, 0])]
        if lw <= 0 or lh <= 0:
            continue
        a, b = zone[max(0, ly):min(H, ly + lh), max(0, lx):min(W, lx + lw)], lw * lh
        part = float(a.sum()) / b if a.size else 0.0
        if part > 0.02:
            out.append((x, round(part, 2)))
    return out


def _bands(dk, z, e, least):
    """The columns of `dk` (dark, a crop) dark all along the zone `z` there and on beyond it by `e` px at one end at
    least (a border goes on past the zone; a letter's stroke ends in it), the zone at least `least` px tall there."""
    out = np.zeros(dk.shape[1], bool)
    h = dk.shape[0]
    for j in np.nonzero(z.sum(axis=0) >= least)[0]:
        r = np.nonzero(z[:, j])[0]
        a, b = r[0], r[-1] + 1
        if dk[a:b, j].mean() < 0.97:
            continue
        up, down = dk[max(0, a - e):a, j], dk[b:b + e, j]
        out[j] = (len(up) == e and up.all()) or (len(down) == e and down.all()) or (a == 0 and b == h)
    return out


def _soft_edge(band, g, z, most):
    """The columns `band` (a border) and its soft edge beside it: the columns next to it greyer than the zone's
    ground (a scan's blur), `most` px at most each side."""
    out = band.copy()
    if not band.any():
        return out
    ground = float(np.median(g[z])) if z.any() else 255.0
    med = np.array([np.median(g[z[:, j], j]) if z[:, j].any() else 255 for j in range(g.shape[1])])
    for j in np.nonzero(band)[0]:
        for step in (-1, 1):
            k = j + step
            while 0 <= k < len(out) and abs(k - j) <= most and not band[k] and med[k] < ground - 12:
                out[k] = True
                k += step
    return out


def lettering_mask(img, zone, s=1, keep=None, mode='auto', rules=True):
    """Every letter inside `zone` (page-size 0/1), wherever it is: dark letters on a sign, the grey ones a see-through
    balloon lets show, light letters on a dark ground (`mode` dark | light | auto by the zone's ground), light letters
    outlined in black on a mid or textured ground (a SFX over screentone: auto finds them first, fill and outline
    as one letter, hints.outlined_light). A letter is what a closing (opening) the size of a thick stroke takes away from
    the ground; long straight strokes (a panel border, a sign's edge) and the `keep` mask (balloon outlines crossing
    the zone) are never in it. -> 0/1 mask."""
    H, W = img.shape[:2]
    out = np.zeros((H, W), np.uint8)
    # each zone on its own (two signs far apart: each its stroke size, its own straight lines)
    n_, lab_ = cv2.connectedComponents((zone > 0).astype(np.uint8), connectivity=8)
    if n_ > 2:
        for i in range(1, n_):
            out |= lettering_mask(img, (lab_ == i).astype(np.uint8), s, keep, mode)
        return out
    bb = bbox_of(zone)
    if bb is None:
        return out
    y0, y1, x0, x1 = bb
    side = max(y1 - y0, x1 - x0)
    k = int(np.clip(side * 0.08, 9 * s, 61 * s)) | 1
    m = k
    Y0, Y1, X0, X1 = max(0, y0 - m), min(H, y1 + m), max(0, x0 - m), min(W, x1 + m)
    g = cv2.cvtColor(img[Y0:Y1, X0:X1], cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img[Y0:Y1, X0:X1]
    z = zone[Y0:Y1, X0:X1] > 0
    if mode == 'auto':
        # (outlined light letters on a tone: the dark mode took the tone and the outlines, the letters' white stayed)
        ol = hints.outlined_light(g, z, s)
        if ol is not None:
            if keep is not None:
                ol &= 1 - (keep[Y0:Y1, X0:X1] > 0).astype(np.uint8)
            out[Y0:Y1, X0:X1] = ol
            return out
        mode = 'light' if np.median(g[z]) < 110 else 'dark'
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    # (beyond the page the ground goes on as it is: a panel border along the page's edge is no thin stroke)
    if mode == 'dark':
        diff = cv2.morphologyEx(g, cv2.MORPH_CLOSE, se, borderType=cv2.BORDER_REPLICATE).astype(np.int16) - g
    else:
        diff = g.astype(np.int16) - cv2.morphologyEx(g, cv2.MORPH_OPEN, se, borderType=cv2.BORDER_REPLICATE)
    let = ((diff > 22) & z).astype(np.uint8)
    # a letter the zone's edge cuts is taken whole when it is mostly inside (a zone drawn a little tight left half
    # letters, and the agent saw "erased"); a mark mostly outside stays the drawing's
    full = (diff > 22).astype(np.uint8)
    nf, lf, sf, _ = cv2.connectedComponentsWithStats(full, connectivity=8)
    if nf > 1:
        inside = np.bincount(lf[z], minlength=nf)
        whole = np.zeros(nf, bool)
        # (a piece reaching the window's border runs on beyond it, an art line: never taken past the zone)
        hh_, ww_ = full.shape
        cut = (sf[:, 0] == 0) | (sf[:, 1] == 0) | (sf[:, 0] + sf[:, 2] >= ww_) | (sf[:, 1] + sf[:, 3] >= hh_)
        whole[1:] = (inside[1:] >= 0.5 * sf[1:, cv2.CC_STAT_AREA]) & (inside[1:] < sf[1:, cv2.CC_STAT_AREA]) & ~cut[1:]
        let |= whole[lf].astype(np.uint8)
        # (the tip of it the zone takes in left too: a note's drawn arrow lost its head to the line's margin)
        apart = np.zeros(nf, bool)
        apart[1:] = (inside[1:] > 0) & (inside[1:] < 0.5 * sf[1:, cv2.CC_STAT_AREA]) & ~cut[1:]
        let &= (~apart[lf]).astype(np.uint8)
    if mode == 'dark' and rules:
        # a straight dark band across the zone and beyond it (a panel border, at the page's edge too) stays, all its
        # width (a letter's stroke ends inside the margin around the zone)
        # (screentone dots smoothed away first: rows of dots counted as a band across the zone, and the letters on
        # the tone went with it)
        dk = cv2.medianBlur(g, 2 * s + 1) < 110
        # (a border just outside the zone counts: its soft edge is inside)
        zu = z.astype(np.uint8)
        zc, zr = cv2.dilate(zu, np.ones((1, 16 * s + 1), np.uint8)) > 0, cv2.dilate(zu, np.ones((16 * s + 1, 1), np.uint8)) > 0
        cols, rows = _bands(dk, zc, m // 2, 80 * s), _bands(dk.T, zr.T, m // 2, 80 * s)
        let[:, _soft_edge(cols, g, zc, 8 * s)] = 0
        let[_soft_edge(rows, g.T, zr.T, 8 * s), :] = 0
    # long straight strokes stay (a sign's edge, a panel border): no letter is a straight line that long
    edges = (diff > 40).astype(np.uint8)
    # (dots out first: a screentone's rows of dots read as long lines, and the letters on it were cut along them)
    ne, le, se_, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
    dotlike = np.zeros(ne, bool); dotlike[1:] = np.maximum(se_[1:, cv2.CC_STAT_WIDTH], se_[1:, cv2.CC_STAT_HEIGHT]) < 5 * s
    edges[dotlike[le]] = 0
    edges *= 255
    short = min(y1 - y0, x1 - x0)
    ln = int(max(min(side * 0.45, short * 0.8), 40 * s))  # (a panel border along a wide zone is as long as its height)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=int(ln * 0.5), minLineLength=ln, maxLineGap=3 * s) if rules else None
    if lines is not None:
        rule = np.zeros_like(let)
        for x_, y_, a_, b_ in lines.reshape(-1, 4):
            cv2.line(rule, (int(x_), int(y_)), (int(a_), int(b_)), 1, max(3, 3 * s))
        let &= 1 - rule
    if keep is not None:
        let &= 1 - (keep[Y0:Y1, X0:X1] > 0).astype(np.uint8)
    # specks out (screentone dots, JPEG noise)
    n, lab, st, _ = cv2.connectedComponentsWithStats(let, connectivity=8)
    small = np.zeros(n, bool); small[1:] = st[1:, cv2.CC_STAT_AREA] < 6 * s * s
    # a screentone under the letters: dozens of dots alike, each far smaller than a stroke's length. They go, all
    # of them (a SFX's few dots and accents are far fewer); erase_preview showed the tone in red, not the letters
    dim = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
    dots = np.zeros(n, bool); dots[1:] = (dim[1:] < max(4 * s, 0.35 * k)) & ~small[1:]
    if dots.sum() >= 40:
        ds = dim[dots]
        alike = dots & (np.abs(dim - np.median(ds)) <= max(2 * s, 0.5 * np.median(ds)))
        # (and tiny next to the letters there: small separate letters of a long text are alike too, and a big zone's
        # limit took them for dots)
        big = float(np.percentile(dim[1:], 95)) if n > 1 else 0.0
        if alike.sum() >= 0.6 * dots.sum() and np.median(ds) < 0.25 * big:
            small |= dots
    let[small[lab]] = 0
    out[Y0:Y1, X0:X1] = let
    return out


def traced_outline(raw, e, box, th, step=3.0):
    """A balloon's outline as the raw draws it, inside `box` (raw px): along the ellipse e [cx, cy, rx, ry, angle],
    every `step` px, the middle of the dark line across it (a run about the line's thickness `th` near the ellipse);
    where letters cross it (a longer run, or none), the offset carried over from its neighbours; smoothed. -> one list
    of [x, y] points per stretch of the ellipse inside the box (an empty list when the line can't be traced)."""
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw
    H, W = g.shape
    cx, cy, rx, ry, ang = [float(v) for v in e]
    t = np.radians(ang)
    n_ = max(36, int(2 * np.pi * max(rx, ry) / step))
    pts, offs, inside = [], [], []
    for a in np.linspace(0, 2 * np.pi, n_, endpoint=False):
        x, y = rx * np.cos(a), ry * np.sin(a)
        px, py = cx + x * np.cos(t) - y * np.sin(t), cy + x * np.sin(t) + y * np.cos(t)
        nx, ny = (x / rx ** 2) * np.cos(t) - (y / ry ** 2) * np.sin(t), (x / rx ** 2) * np.sin(t) + (y / ry ** 2) * np.cos(t)
        nn = np.hypot(nx, ny) or 1
        nx, ny = nx / nn, ny / nn
        ds = np.arange(-10, 10.5, 0.5)
        prof = np.array([g[int(round(py + d * ny)), int(round(px + d * nx))] if 0 <= int(round(px + d * nx)) < W and 0 <= int(round(py + d * ny)) < H else 255 for d in ds])
        dark = prof < 120
        off = None
        # the dark runs across: the one nearest the ellipse, if it is about a line's thickness
        runs, i = [], 0
        while i < len(dark):
            if dark[i]:
                j = i
                while j + 1 < len(dark) and dark[j + 1]:
                    j += 1
                runs.append((i, j)); i = j + 1
            else:
                i += 1
        ok = [(abs((ds[i] + ds[j]) / 2), (ds[i] + ds[j]) / 2) for i, j in runs if (j - i + 1) * 0.5 <= 2.2 * th + 1 and i > 0 and j < len(dark) - 1]
        if ok:
            dist, mid = min(ok)
            if dist <= 6:
                off = mid
        pts.append((px, py, nx, ny)); offs.append(off)
        inside.append(box[0] <= px <= box[2] and box[1] <= py <= box[3])
    known = [k for k, o in enumerate(offs) if o is not None]
    if len(known) < 0.3 * n_:
        return []
    o = np.array(offs, dtype=object)
    full = np.zeros(n_)
    for k in range(n_):
        if o[k] is not None:
            full[k] = o[k]
        else:
            # (the nearest known offsets either side round the ellipse, weighted by distance)
            lo = next((k - d for d in range(1, n_) if o[(k - d) % n_] is not None), k)
            hi = next((k + d for d in range(1, n_) if o[(k + d) % n_] is not None), k)
            ol, oh = o[lo % n_], o[hi % n_]
            full[k] = ol + (oh - ol) * (k - lo) / max(1, hi - lo)
    # a running median, round the ellipse (a stray dark run of the drawing doesn't pull the line)
    sm = np.array([np.median(np.take(full, range(k - 3, k + 4), mode='wrap')) for k in range(n_)])
    out, cur = [], []
    # the stretches inside the box, in order round the ellipse (a stretch running over angle 0 is joined)
    start = next((k for k in range(n_) if not inside[k]), None)
    order = range(n_) if start is None else [(start + k) % n_ for k in range(n_)]
    for k in order:
        if inside[k]:
            px, py, nx, ny = pts[k]
            cur.append([round(px + sm[k] * nx, 2), round(py + sm[k] * ny, 2)])
        elif cur:
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    return [c for c in out if len(c) >= 2]


def outline_style(raw, e):
    """How thick (raw px) and dark a balloon's outline is, measured across it at many places along the ellipse
    [cx, cy, rx, ry, angle] of the raw (where a letter crosses it, the dark run is longer: those places don't count).
    -> (thickness, [r, g, b])."""
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw
    H, W = g.shape
    cx, cy, rx, ry, ang = [float(v) for v in e]
    t = np.radians(ang)
    runs, darks = [], []
    for a in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        x, y = rx * np.cos(a), ry * np.sin(a)
        px, py = cx + x * np.cos(t) - y * np.sin(t), cy + x * np.sin(t) + y * np.cos(t)
        nx, ny = (x / rx ** 2) * np.cos(t) - (y / ry ** 2) * np.sin(t), (x / rx ** 2) * np.sin(t) + (y / ry ** 2) * np.cos(t)
        n = np.hypot(nx, ny) or 1
        prof = []
        for d in np.arange(-10, 10.5, 0.5):
            X, Y = int(round(px + d * nx / n)), int(round(py + d * ny / n))
            prof.append(int(g[Y, X]) if 0 <= X < W and 0 <= Y < H else 255)
        prof = np.array(prof)
        dark = prof < 120
        if not dark[18:23].any():
            continue
        i = int(np.argmin(prof[14:27])) + 14
        lo, hi = i, i
        while lo > 0 and dark[lo - 1]:
            lo -= 1
        while hi < len(prof) - 1 and dark[hi + 1]:
            hi += 1
        if lo == 0 or hi == len(prof) - 1:
            continue  # a letter or the art runs across: not the line alone
        runs.append((hi - lo + 1) * 0.5); darks.append(prof[lo:hi + 1].min())
    if not runs:
        return 4.0, [40, 40, 40]
    v = int(np.median(darks))
    return float(np.clip(np.median(runs), 2, 12)), [v, v, v]


def outline_keep(polys, shape, s=1, img=None):
    """The outlines of balloons that cross a zone (polygons, page px), never erased: the dark line itself, found in a
    band along each polygon (`img` given), or the whole band. Only the line: letters seen through the balloon right
    beside it must go (kept, Manga LaMa grew them back as ghosts)."""
    keep = np.zeros(shape[:2], np.uint8)
    for p in polys or []:
        pts = np.array(p, np.int32).reshape(-1, 2)
        if len(pts) >= 3:
            cv2.polylines(keep, [pts], True, 1, max(9, 9 * s))
    if img is not None and keep.any():
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        line = (keep > 0) & (g < 110)
        keep = cv2.dilate(line.astype(np.uint8), np.ones((3, 3), np.uint8))
    return keep


FLAT_DETAIL = 5.0  # band energy of a ground with a drawing or tone in it, however soft (review.BLUR_GROUND)

# A screentone, hatching or a fine pattern: over a window of TONE_WIN px, the fine detail (the grey less its blur) changes
# sign this often per px, both ways (Hiyoku p010's dots and stripes 0.75, the white halo round its letters 0.4, a panel's
# white 0), and is this strong (mean grey levels). A clean keeping under TONE_KEEP of it there flattened it (p010's fill
# over item 16: 0.06 of it). A pattern only counts where it goes on past what was painted: TONE_RING of the ring round it
# (dense small letters in a white balloon are no pattern: their ring is the balloon's white)
TONE_WIN, TONE_DENSE, TONE_STRONG, TONE_KEEP, TONE_RING = 15, 0.5, 12.0, 0.35, 0.3
TONE_PX = 300  # (raw px of a pattern flattened: a place)
TONE_HALO = 12  # (raw px: how far a plain ring round letters on a pattern goes, their white halo)


def tone_detail(g, s=1):
    """A grey image's fine detail: (its strength, how often it changes sign per px), each over TONE_WIN px (x `s`, the
    PSD's scale). -> two float32 arrays like g."""
    g = g.astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), 2.0 * s)
    k = TONE_WIN * s
    sg = np.where(hp > 6, 1, np.where(hp < -6, -1, 0)).astype(np.int8)
    turns = np.zeros(g.shape, np.float32)
    turns[:, 1:] += (sg[:, 1:] != sg[:, :-1]) & (sg[:, 1:] != 0)
    turns[1:, :] += (sg[1:, :] != sg[:-1, :]) & (sg[1:, :] != 0)
    return cv2.blur(np.abs(hp), (k, k)), cv2.blur(turns, (k, k))


def tone_of(g, s=1):
    """Where a grey image is a screentone, hatching or a fine pattern (tone_detail). -> (bool mask, its strength)."""
    e, d = tone_detail(g, s)
    return (d >= TONE_DENSE) & (e >= TONE_STRONG), e


def tone_halo(img, piece, s=1):
    """Letters on a screentone and the plain ring hugging them (Hiyoku p010's white halo round dark letters on dots):
    what Manga LaMa redraws, the pattern round them left as it is. The ring: the ground's even light (dark, for light
    letters) joined to the letters within TONE_HALO px x `s`; the pattern's light between its dots is no even light.
    -> uint8 0/1 like piece."""
    out = (piece > 0).astype(np.uint8)
    if not out.any():
        return out
    ys, xs = np.nonzero(out)
    p = (TONE_HALO + 6) * s
    y0, y1, x0, x1 = max(0, ys.min() - p), min(out.shape[0], ys.max() + p + 1), max(0, xs.min() - p), min(out.shape[1], xs.max() + p + 1)
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img[y0:y1, x0:x1]
    m = out[y0:y1, x0:x1]
    el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    dark = float(g[m > 0].mean()) < 128
    # (one even light: the pattern's light between its dots is a few px wide, the ring with its letters wider. The letters
    # count as light here: measured with them as ink, a ring 3 px wide had no even px at all beside them, none of it
    # joined them and the halo stayed on the page)
    light = (((g > 200) if dark else (g < 55)) | (m > 0)).astype(np.uint8)
    plain = cv2.morphologyEx(light, cv2.MORPH_OPEN, el(2 * s)) & (m == 0)
    ring = plain & (cv2.dilate(m, el(TONE_HALO * s)) > 0)
    n, lab = cv2.connectedComponents(ring, connectivity=8)
    on = np.unique(lab[(cv2.dilate(m, el(2 * s)) > 0) & (ring > 0)])
    whole = m | np.isin(lab, on[on > 0]).astype(np.uint8)
    whole = cv2.dilate(cv2.morphologyEx(whole, cv2.MORPH_CLOSE, el(2 * s)), el(2 * s))
    out[y0:y1, x0:x1] = whole
    return out


def tone_painted(img, ink, s=1):
    """How much of a pattern a fill of `ink` (page mask) would paint flat on `img`: the pattern's px under it, when
    the pattern goes on round it (TONE_RING of a ring 5 to 25 px out). 0 on a balloon's white, a flat box, a
    black panel. -> px (at img's size)."""
    m = (ink > 0).astype(np.uint8)
    if not m.any():
        return 0
    ys, xs = np.nonzero(m)
    p = 40 * s
    y0, y1, x0, x1 = max(0, ys.min() - p), min(img.shape[0], ys.max() + p + 1), max(0, xs.min() - p), min(img.shape[1], xs.max() + p + 1)
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img[y0:y1, x0:x1]
    tone, _ = tone_of(g, s)
    mm = m[y0:y1, x0:x1]
    el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r * s + 1, 2 * r * s + 1))
    ring = (cv2.dilate(mm, el(25)) > 0) & (cv2.dilate(mm, el(5)) == 0)
    if not ring.any() or tone[ring].mean() < TONE_RING:
        return 0
    return int((tone & (mm > 0)).sum())


def flat_enough(img, mask):
    """A zone whose surroundings are plain (a balloon, a flat or gradient box): a computed fill does it, no AI."""
    ring = cv2.dilate(mask, np.ones((15, 15), np.uint8)) & ~cv2.dilate(mask, np.ones((5, 5), np.uint8))
    px = img[ring > 0].astype(np.float32)
    if len(px) < 50:
        return False
    # remove the smooth trend (gradients) and look at what is left
    if float(np.percentile(np.abs(px - np.median(px, 0)).max(1), 90)) >= 40:
        return False
    # (a soft or low-contrast texture has a small spread and is no flat ground: a membrane over it is a blur. The band review's
    # blur reads, at a reader's scale)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
    ys, xs = np.nonzero(ring)
    y0, y1, x0, x1 = max(0, ys.min() - 12), ys.max() + 13, max(0, xs.min() - 12), xs.max() + 13
    sub = g[y0:y1, x0:x1]
    hp = cv2.GaussianBlur(sub, (0, 0), 1.0) - cv2.GaussianBlur(sub, (0, 0), 3.0)
    return float(np.median((hp * hp)[ring[y0:y1, x0:x1] > 0])) < FLAT_DETAIL


_K4 = np.array([[0, .25, 0], [.25, 0, .25], [0, .25, 0]], np.float32)


def _harmonic(u, m, top=True):
    """Laplace's equation on the masked pixels of u (float32 HxWx3; m bool), the rest fixed: solved on a half-size
    copy first (recursively) and relaxed from there, so it converges in a few dozen sweeps at each size. A coarse
    pixel is known when any of its fine pixels is (a thin known edge must not vanish at the small sizes)."""
    h, w = m.shape
    if max(h, w) > 16:
        sh, sw = (h + 1) // 2, (w + 1) // 2
        known = (~m).astype(np.float32)
        kn = cv2.resize(known, (sw, sh), interpolation=cv2.INTER_AREA)
        us = cv2.resize(u * known[..., None], (sw, sh), interpolation=cv2.INTER_AREA) / np.maximum(kn, 1e-6)[..., None]
        coarse = _harmonic(us, kn < 1e-3, False)
        up = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_LINEAR)
        u = u.copy(); u[m] = up[m]
        n = 40 if top else 60
    else:
        u = u.copy(); u[m] = u[~m].mean(0) if (~m).any() else 128
        n = 300
    for _ in range(n):
        avg = cv2.filter2D(u, -1, _K4, borderType=cv2.BORDER_REPLICATE)
        u[m] = avg[m]
    return u


def harmonic_fill(img, mask):
    """The masked pixels filled smoothly from the ones around them (a membrane over the hole: gradients go on)."""
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = max(0, ys.min() - 2), min(img.shape[0], ys.max() + 3), max(0, xs.min() - 2), min(img.shape[1], xs.max() + 3)
    out = img.copy()
    out[y0:y1, x0:x1] = np.clip(_harmonic(img[y0:y1, x0:x1].astype(np.float32), mask[y0:y1, x0:x1] > 0) + .5, 0, 255).astype(np.uint8)
    return out

def plain_fill(img, mask):
    """harmonic_fill from the ground around the mask only: a line it touches (a panel border, a balloon outline)
    is not ground, and filling from it smeared a grey ramp into the balloon (the next flood fill then leaked out
    through it). Those pixels are read as the ground's median; the image itself is not changed outside the mask."""
    ring = cv2.dilate(mask, np.ones((9, 9), np.uint8)) & ~mask
    px = img[ring > 0].astype(np.float32)
    src = img
    if len(px) >= 20:
        med = np.median(px, 0)
        bad = np.zeros(mask.shape, bool)
        bad[ring > 0] = np.abs(px - med).max(1) > 40
        if bad.any():
            src = img.copy(); src[bad] = med.astype(np.uint8)
    out = harmonic_fill(src, mask)
    if src is not img:
        out[mask == 0] = img[mask == 0]
    return out


def ground_period(g, known, axis, pmin=4, pmax=48):
    """The ground's period along an axis (1: x, 0: y), from its known pixels only: the first strong peak of their
    correlation with themselves shifted (a dip before it, so a smooth ground's slow decay is none), and its
    correlation; (None, best) when the ground repeats nothing. Windows, tiles, a fence, a screen tone."""
    cs = []
    for d in range(pmin, pmax + 1):
        a, b = (g[:, :-d], g[:, d:]) if axis == 1 else (g[:-d], g[d:])
        v = (known[:, :-d] & known[:, d:]) if axis == 1 else (known[:-d] & known[d:])
        if v.sum() < 200:
            cs.append(-1.0)
            continue
        x, y = a[v], b[v]
        x, y = x - x.mean(), y - y.mean()
        den = float(np.sqrt((x * x).sum() * (y * y).sum()))
        cs.append(float((x * y).sum() / den) if den > 1e-6 else -1.0)
    cs = np.array(cs)
    peaks = [i for i in range(1, len(cs) - 1) if cs[i] >= cs[i - 1] and cs[i] >= cs[i + 1] and cs[i] - cs[:i].min() >= 0.2]
    if not peaks:
        return None, float(cs.max()) if len(cs) else -1.0
    best = max(cs[i] for i in peaks)
    i = next(i for i in peaks if cs[i] >= max(0.45, 0.85 * best)) if best >= 0.45 else None
    return (pmin + i, float(cs[i])) if i is not None else (None, float(best))


def ground_segments(gray, m, s=1):
    """The ground cut by its strong straight edges (a building's side, a roof's line, a ruled line), each carried on
    through the mask (a straight edge goes on behind the letters) until the drawing shows it ending: a label per
    pixel, the edges themselves 0. A copy stays within one label: one facade, one strip of a ruled page."""
    H, W = m.shape
    e = cv2.Canny(gray, 60, 150)
    near = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    seen = e.copy(); seen[near] = 0  # (the letters' own outlines are no ground)
    ls = cv2.HoughLinesP(seen, 1, np.pi / 180, int(50 * s), minLineLength=int(60 * s), maxLineGap=int(8 * s))
    bar = np.zeros((H, W), np.uint8)
    ed = cv2.dilate(e, np.ones((3, 3), np.uint8)) > 0
    gf = cv2.GaussianBlur(gray, (0, 0), 0.7 * s).astype(np.float32)
    for x0, y0, x1, y1 in ([] if ls is None else ls.reshape(-1, 4).tolist()):
        # an edge, not a run of texture (a screen tone's dots line up too): one side darker than the other all along it
        n_ = np.array([y0 - y1, x1 - x0], np.float64); n_ /= max(1e-6, float(np.hypot(*n_)))
        t_ = np.linspace(0, 1, 24)
        px, py = x0 + t_ * (x1 - x0), y0 + t_ * (y1 - y0)
        a_ = [gf[int(np.clip(round(y + sg * 3 * s * n_[1]), 0, H - 1)), int(np.clip(round(x + sg * 3 * s * n_[0]), 0, W - 1))]
              for sg in (1, -1) for x, y in zip(px, py)]
        a_ = np.array(a_); c_ = np.array([gf[int(np.clip(round(y), 0, H - 1)), int(np.clip(round(x), 0, W - 1))] for x, y in zip(px, py)])
        dd = a_[:24] - a_[24:]
        step = (np.abs(dd) >= 30).mean() >= 0.6 and (np.sign(dd) == np.sign(np.median(dd))).mean() >= 0.85
        # (or a drawn line: darker than both its sides all along it)
        if not (step or (np.minimum(a_[:24], a_[24:]) - c_ >= 30).mean() >= 0.6):
            continue
        d = np.array([x1 - x0, y1 - y0], np.float64); d /= max(1e-6, float(np.hypot(*d)))
        ends = []
        for p, sg in (((x0, y0), -1), ((x1, y1), 1)):
            p = np.array(p, np.float64); last = p.copy(); miss = 0
            while miss <= 3 * s:
                p = p + sg * d
                qx, qy = int(round(p[0])), int(round(p[1]))
                if not (0 <= qx < W and 0 <= qy < H):
                    break
                if m[qy, qx] or ed[qy, qx]:
                    miss = 0; last = p.copy()
                else:
                    miss += 1
            ends.append(last)
        cv2.line(bar, tuple(int(round(v)) for v in ends[0]), tuple(int(round(v)) for v in ends[1]), 1, 1)
    _, lab = cv2.connectedComponents((bar == 0).astype(np.uint8), connectivity=4)
    return lab


def _solid(g0, dark):
    """Of a ground's dark pixels, the share that is solid black (a window filled in) rather than dots or lines."""
    if dark.sum() < 8:
        return None
    return float((cv2.erode(dark.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)[dark].mean())


def pattern_fill(img, mask, s=1):
    """The mask filled by repeating the ground's own period (a window grid, tiles, a fence, a screen tone): each
    tile of it is copied from the place a whole number of periods away (refined by a pixel, for a grid that is only
    nearly regular) whose surroundings match the tile's own, from the outside in, so the copies also match each
    other; the seams between copies softened. A copy never brings structure that is not there: it stays within one
    segment of the ground (ground_segments: a building's side stops it), its surroundings match the tile's on every
    side, an edge it carries to the tile's border goes on outside it (and an edge reaching the border goes on in it),
    and its windows are the neighbours' kind (dotted or black). Returns (filled image, the pixels done): a tile whose
    ground repeats nothing, or that no copy passes, is left (Manga LaMa's)."""
    m = mask > 0
    H, W = m.shape
    out = img.copy()
    done = np.zeros((H, W), bool)
    if not m.any():
        return out, done
    g0 = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img).copy()
    # (matched blurred: a window solid in one row and dotted in the next, or a pixel off on a nearly regular grid,
    # is the same window still)
    # (of the known pixels only: the letters under the mask bleed into a plain blur next to it)
    kf = (~m).astype(np.float32)
    g = cv2.GaussianBlur(g0.astype(np.float32) * kf, (0, 0), 1.5 * s) / np.maximum(cv2.GaussianBlur(kf, (0, 0), 1.5 * s), 1e-3)
    ys, xs = np.nonzero(m)
    by0, by1, bx0, bx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    T, B = 24 * s, 96 * s  # a tile; the block sharing one period, and the room read around it
    known = ~m
    # how deep the mask is about each pixel (a tile on a wide hole's fringe still goes, it starts the fill inwards)
    deep = cv2.dilate(cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3), np.ones((2 * T + 1,) * 2, np.uint8))
    lab = ground_segments(g0, m, s)
    per = {}
    for y in range(by0, by1, B):
        for x in range(bx0, bx1, B):
            wy0, wy1, wx0, wx1 = max(0, y - B), min(H, y + 2 * B), max(0, x - B), min(W, x + 2 * B)
            gw, kw = g[wy0:wy1, wx0:wx1], known[wy0:wy1, wx0:wx1]
            # (a screen tone's dots, finer, are tone_rescreen's after Manga LaMa)
            per[(y, x)] = (ground_period(gw, kw, 1, 10 * s, 64 * s)[0], ground_period(gw, kw, 0, 10 * s, 64 * s)[0])
    # a block whose own room was mostly the mask takes a neighbour's period (the match below still decides)
    for (y, x), v in list(per.items()):
        if v == (None, None):
            near = [per.get((y + dy, x + dx)) for dy in (-B, 0, B) for dx in (-B, 0, B)]
            near = [n for n in near if n and n != (None, None)]
            if near:
                per[(y, x)] = max(near, key=lambda n: sum(1 for k in near if k == n))
    filled = known.copy()
    src_id = np.zeros((H, W), np.int32)  # which copy each pixel came from (the seams are where it changes)
    tiles = [(y, x) for y in range(by0, by1, T) for x in range(bx0, bx1, T) if m[y:y + T, x:x + T].any()]
    tried = {}
    nid = 0
    k3 = np.ones((3, 3), np.uint8)
    rim = int(3 * s)
    kt = np.ones((2 * rim + 1,) * 2, np.uint8)  # (an edge goes on within this much of where it ended)
    for _ in range(200):
        moved = False
        was = filled.copy()  # (from the outside in: a tile filled in this pass is no anchor for the next one yet)
        for ty, tx in tiles:
            ty1, tx1 = min(H, ty + T), min(W, tx + T)
            need = m[ty:ty1, tx:tx1] & ~filled[ty:ty1, tx:tx1]
            if not need.any() or deep[ty:ty1, tx:tx1].max() < 8 * s:
                continue  # (a thin stroke: Manga LaMa mends it from its sides, a copy a pixel off breaks a fine line)
            px_, py_ = per[(by0 + (ty - by0) // B * B, bx0 + (tx - bx0) // B * B)]
            if px_ is None and py_ is None:
                continue
            c_ = max(T // 2, (max(px_ or 0, py_ or 0) + 1) // 2)
            cy0, cy1, cx0, cx1 = max(0, ty - c_), min(H, ty1 + c_), max(0, tx - c_), min(W, tx1 + c_)
            A = was[cy0:cy1, cx0:cx1]
            ver = int(A.sum())
            if A.mean() < 0.25 or tried.get((ty, tx)) == ver:
                continue
            tried[(ty, tx)] = ver
            ga, la, g0a = g[cy0:cy1, cx0:cx1], lab[cy0:cy1, cx0:cx1], g0[cy0:cy1, cx0:cx1]
            dev = float(np.abs(ga[A] - np.median(ga[A])).mean())
            thr = max(6.0, 0.6 * dev)
            # the tile's place in the context, its sides (above, below, left, right, and its own known pixels)
            ry0, ry1, rx0, rx1 = ty - cy0, ty1 - cy0, tx - cx0, tx1 - cx0
            side = np.zeros(A.shape, np.uint8)
            side[:ry0, :] = 1; side[ry1:, :] = 2; side[ry0:ry1, :rx0] = 3; side[ry0:ry1, rx1:] = 4; side[ry0:ry1, rx0:rx1] = 5
            nd = np.zeros(A.shape, bool); nd[ry0:ry1, rx0:rx1] = need
            # the tile's border, both sides of it
            band = ((cv2.dilate(nd.astype(np.uint8), kt) > 0) & A & ~nd) | (nd & (cv2.dilate((A & ~nd).astype(np.uint8), kt) > 0))
            band = cv2.dilate(band.astype(np.uint8), k3) > 0
            tl = int(np.bincount(la[nd & (la > 0)].ravel()).argmax()) if (la[nd] > 0).any() else 0  # (the tile's segment)
            nb = A & ((la == tl) | (la == 0) | (tl == 0))
            # a flat ground (a black or white wall) has nothing to repeat that Manga LaMa would lose
            if nb.sum() < 0.1 * A.size or float(g0a[nb].std()) < 14:
                continue
            # the window kind of the tile's neighbours along its own row, in its own segment
            row = nb.copy(); row[:ry0] = False; row[ry1:] = False
            sol_t = _solid(g0a, (g0a < 90) & row)
            # what the drawing around holds: a copy bringing more marks than that brings what is not there
            dens_t = float((cv2.Canny(g0a, 60, 150) > 0)[nb].mean())
            offs = []
            for p_, ax in ((px_, 1), (py_, 0)):
                if p_ is None:
                    continue
                for sg in (1, -1):
                    got = 0
                    for k in range(1, 4 + (max(by1 - by0, bx1 - bx0) // p_)):
                        o = (0, sg * k * p_) if ax == 1 else (sg * k * p_, 0)
                        sy0, sx0 = ty + o[0], tx + o[1]
                        if sy0 < 0 or sx0 < 0 or sy0 + (ty1 - ty) > H or sx0 + (tx1 - tx) > W:
                            break
                        if filled[sy0:sy0 + ty1 - ty, sx0:sx0 + tx1 - tx][need].mean() >= 0.9:
                            offs += [(o[0] + dy, o[1] + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
                            got += 1
                            if got == 4:
                                break
            if px_ and py_:
                offs += [(sy * l * py_, sx * k * px_) for sy in (1, -1) for sx in (1, -1) for k in (1, 2) for l in (1, 2)]
            cands = []
            for oy, ox in set(offs):
                sy0, sy1, sx0, sx1 = cy0 + oy, cy1 + oy, cx0 + ox, cx1 + ox
                if sy0 < 0 or sx0 < 0 or sy1 > H or sx1 > W:
                    continue
                S = filled[sy0:sy1, sx0:sx1]
                ls_ = lab[sy0:sy1, sx0:sx1]
                same = (ls_ == la) | (ls_ == 0) | (la == 0)  # (within one segment of the ground; an edge's own pixels go with either side)
                cov = (S & same)[nd]
                if cov.mean() < 0.9:
                    continue
                pair = A & S & same
                if pair.sum() < 0.15 * A.size:
                    continue
                err = float(np.abs(ga[pair] - g[sy0:sy1, sx0:sx1][pair]).mean()) * (1 + 0.002 * (abs(oy) + abs(ox)) / s)
                if err <= thr:
                    cands.append((err, oy, ox))
            passed = []
            for err, oy, ox in sorted(cands)[:8]:
                sy0, sy1, sx0, sx1 = cy0 + oy, cy1 + oy, cx0 + ox, cx1 + ox
                ls_ = lab[sy0:sy1, sx0:sx1]
                gs, S = g[sy0:sy1, sx0:sx1], filled[sy0:sy1, sx0:sx1] & ((ls_ == la) | (ls_ == 0) | (la == 0))
                pair = A & S
                d = np.abs(ga - gs)
                # every side the tile has known around it matches: no strong structure (a black band) on one side
                # that the tile's own side lacks
                ok = True
                for k_ in range(1, 6):
                    sp = pair & (side == k_)
                    if sp.sum() >= 0.2 * max(1, (side == k_).sum()) and sp.sum() >= 12:
                        if d[sp].mean() > thr or (d[sp] > 40).mean() > 0.08:
                            ok = False; break
                if not ok:
                    continue
                # the edges at the tile's border go on across it: pasted in, the copy makes no edge there that its
                # own place lacks (a seam, a line a pixel off) and cuts none it has (a line ending at the border)
                comp = np.where(nd, gs, ga)
                ec = (cv2.Canny(np.clip(comp, 0, 255).astype(np.uint8), 30, 80) > 0) & band
                es = (cv2.Canny(np.clip(gs, 0, 255).astype(np.uint8), 30, 80) > 0) & band
                miss = (ec & ~(cv2.dilate(es.astype(np.uint8), k3) > 0)).sum() + (es & ~(cv2.dilate(ec.astype(np.uint8), k3) > 0)).sum()
                if miss > max(6, 0.15 * (ec.sum() + es.sum())):
                    continue
                g0s = g0[sy0:sy1, sx0:sx1]
                if float((cv2.Canny(g0s, 60, 150) > 0)[nd].mean()) > 2 * dens_t + 0.02:
                    continue
                if sol_t is not None:
                    sol_s = _solid(g0s, (g0s < 90) & nd)
                    if sol_s is not None and abs(sol_s - sol_t) > 0.35:
                        continue
                passed.append((err, oy, ox))
            # sure only when two copies from other places agree on what goes in (the ground really repeats there;
            # a city or a ruled page nearly regular gives each its own)
            best = None
            pm = min(p_ for p_ in (px_, py_) if p_)
            for i, (_, oy, ox) in enumerate(passed):
                a_ = g[ty + oy:ty1 + oy, tx + ox:tx1 + ox][need]
                for _, oy2, ox2 in passed[i + 1:]:
                    if abs(oy2 - oy) + abs(ox2 - ox) < pm // 2:
                        continue
                    if float(np.abs(a_ - g[ty + oy2:ty1 + oy2, tx + ox2:tx1 + ox2][need]).mean()) <= thr:
                        best = (oy, ox); break
                if best:
                    break
            if best is None:
                continue
            oy, ox = best
            nid += 1
            ls_, lt_ = lab[ty + oy:ty1 + oy, tx + ox:tx1 + ox], lab[ty:ty1, tx:tx1]
            tt = need & filled[ty + oy:ty1 + oy, tx + ox:tx1 + ox] & ((ls_ == lt_) | (ls_ == 0) | (lt_ == 0))
            out[ty:ty1, tx:tx1][tt] = out[ty + oy:ty1 + oy, tx + ox:tx1 + ox][tt]
            g[ty:ty1, tx:tx1][tt] = g[ty + oy:ty1 + oy, tx + ox:tx1 + ox][tt]
            g0[ty:ty1, tx:tx1][tt] = g0[ty + oy:ty1 + oy, tx + ox:tx1 + ox][tt]
            filled[ty:ty1, tx:tx1] |= tt
            done[ty:ty1, tx:tx1] |= tt
            src_id[ty:ty1, tx:tx1][tt] = nid
            moved = True
        if not moved:
            break
    if done.any():
        # a sliver or a speck of copies is no sure fill (a lone column on a flat wall, a bit of a ruled line): Manga LaMa's
        n_, cl, st_, _ = cv2.connectedComponentsWithStats(done.astype(np.uint8), connectivity=8)
        thick = cv2.distanceTransform(done.astype(np.uint8), cv2.DIST_L2, 3)
        for i in range(1, n_):
            bad = cl == i
            if st_[i, cv2.CC_STAT_AREA] < T * T // 2 or thick[bad].max() < 4 * s:
                done[bad] = False; out[bad] = img[bad]
    if done.any():
        # the seams: where the copy changes, and the mask's edge
        sid = src_id.astype(np.float32)
        seam = ((cv2.dilate(sid, k3) != sid) | (cv2.erode(sid, k3) != sid)) & done
        soft = cv2.GaussianBlur(out, (0, 0), 0.8)
        out[seam] = soft[seam]
    return out, done


SOUND_THICK = 4.0     # raw px: a sound's letters drawn on the art with strokes at least this half-thick are told from the drawing by it
SOUND_KEEP = 0.45     # of the thickest stroke: the marks kept as its letters


def sound_strokes(ink, s=1, gray=None):
    """A sound effect's letters among the ink of its box on the art (`ink`, uint8 page mask of its zone): the marks
    whose strokes are thick like its letters' (the thickest's SOUND_KEEP and up), their holes filled (a hollow letter's
    inside and a B's counters go too: the art under them is redrawn), grown over their rim. -> (mask uint8, [box raw px
    of each piece, reading order]) or (None, None) when its letters are thin (pen strokes like the drawing's: told
    apart by nothing here). Fire Punch p022's BLAM across the deer: the box's ink took the whole deer away."""
    ys, xs = np.nonzero(ink)
    if not len(ys):
        return None, None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    sub = (ink[y0:y1, x0:x1] > 0).astype(np.uint8)
    dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
    n, lab, st, _ = cv2.connectedComponentsWithStats(sub, 8)
    if n < 2:
        return None, None
    mx = np.zeros(n, np.float32)
    np.maximum.at(mx, lab.ravel(), dist.ravel())
    mx[0] = 0
    top = float(mx.max())
    if top < SOUND_THICK * s:
        return None, None
    keep = [k for k in range(1, n) if mx[k] >= SOUND_KEEP * top and st[k, cv2.CC_STAT_AREA] >= top ** 2]
    if not keep:
        return None, None
    m = np.isin(lab, keep).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(m, cs, -1, 1, -1)
    g = max(3, int(0.25 * top)) | 1
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g, g)))
    out = np.zeros_like(ink, dtype=np.uint8)
    out[y0:y1, x0:x1] = m
    boxes = []
    cen = [(st[k, 0] + st[k, 2] / 2, st[k, 1] + st[k, 3] / 2) for k in keep]
    for cnt in cs:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        # (with its letters' count: the marks kept whose middles it holds, B and L drawn close as one piece)
        cnt_ = sum(1 for cx, cy in cen if cv2.pointPolygonTest(cnt, (float(cx), float(cy)), False) >= 0)
        boxes.append([(x0 + bx) / s, (y0 + by) / s, (x0 + bx + bw) / s, (y0 + by + bh) / s, max(1, cnt_)])
    # (pieces one inside another's box, a letter's loose stroke: one piece)
    boxes.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    merged = []
    for b in boxes:
        hit = next((m_ for m_ in merged if b[0] >= m_[0] - 2 and b[1] >= m_[1] - 2 and b[2] <= m_[2] + 2 and b[3] <= m_[3] + 2), None)
        if hit is None:
            merged.append(list(b))
        else:
            hit[4] = max(hit[4], b[4])
    merged.sort(key=lambda b: (b[0] + b[2]) / 2)
    # (a piece far wider than the letters, the drawing's thick parts chained with one: p022's A with the deer's
    # back made one 1000 px piece and BANG's A was set on the L): out of the pieces and the mask
    if len(merged) >= 3:
        mw = float(np.median([b[2] - b[0] for b in merged]))
        wide = [b for b in merged if (b[2] - b[0]) > 2.5 * mw and (b[2] - b[0]) > 1.6 * (b[3] - b[1])]
        if wide and len(wide) < len(merged):
            mh = float(np.median([b[3] - b[1] for b in merged if b not in wide]))
            found = []
            for b in wide:
                bx0, by0, bx1, by1 = [int(v * s) for v in b[:4]]
                sub = out[by0:by1, bx0:bx1].copy()
                if gray is not None:  # (the raw's own dark: the hatching the strokes' fill joined stays out)
                    sub = (gray[by0:by1, bx0:bx1] < 90).astype(np.uint8)
                # (cleared but for the other pieces' boxes it overlaps: p022's M lost its left stroke)
                clr = np.ones((by1 - by0, bx1 - bx0), bool)
                for o_ in merged:
                    if o_ in wide:
                        continue
                    ox0, oy0, ox1, oy1 = [int(v * s) for v in o_[:4]]
                    clr[max(0, oy0 - by0):max(0, oy1 - by0), max(0, ox0 - bx0):max(0, ox1 - bx0)] = False
                out[by0:by1, bx0:bx1][clr] = 0
                # (its letter kept: the thin joins to the drawing opened away at the strokes' thickness, a mark as
                # tall as the other letters and no wider than one put back; the PSD's raw chained p022's A with the
                # deer's back and the A was left in English)
                dist = cv2.distanceTransform(sub.astype(np.uint8), cv2.DIST_L2, 3)
                if not (dist > 0).any():
                    continue
                # (capped: a filled region's distances made a 6 GB kernel and the page was killed)
                r = int(min(max(2, int(0.6 * np.percentile(dist[dist > 0], 90))), 25, max(2, min(sub.shape) // 8)))
                op = cv2.morphologyEx(sub.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
                n_, lab_, st_, _ = cv2.connectedComponentsWithStats(op, 8)
                for k_ in range(1, n_):
                    x_, y_, w_, h_ = st_[k_, :4]
                    if h_ >= 0.5 * mh * s and w_ <= 2.0 * mw * s and w_ <= 1.6 * h_:
                        keep_ = cv2.dilate((lab_ == k_).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) & sub.astype(np.uint8)
                        out[by0:by1, bx0:bx1] |= keep_.astype(out.dtype)
                        found.append([(bx0 + x_) / s, (by0 + y_) / s, (bx0 + x_ + w_) / s, (by0 + y_ + h_) / s, 1])
            merged = sorted([b for b in merged if b not in wide] + found, key=lambda b: (b[0] + b[2]) / 2)
    return out, merged


def piece_letters(img, pb, s=1, want_dark=False):
    """A sound piece's letters (pb: its box, raw px) as a page mask: dark letters or light ones, whichever's thick
    strokes (sound_strokes) fill the piece's box the way a letter does, looked at in a window past the box so a
    ground (a black panel) shows as bigger than it. None when neither does (the caller takes the box's ink)."""
    H, W = img.shape[:2]
    bw, bh = (pb[2] - pb[0]) * s, (pb[3] - pb[1]) * s
    x0, y0 = max(0, int(pb[0] * s - 0.3 * bw)), max(0, int(pb[1] * s - 0.3 * bh))
    x1, y1 = min(W, int(pb[2] * s + 0.3 * bw)), min(H, int(pb[3] * s + 0.3 * bh))
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    best = None
    dark = g < 110
    for m in (dark, (g > 150)):
        is_dark = m is dark
        # (a ground runs past the window, a letter doesn't: the marks touching its edge are no letters)
        n_, lab_ = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
        # (the page's own edge is no window edge: p006's THOK runs off the page)
        sides = ([lab_[0]] if y0 > 0 else []) + ([lab_[-1]] if y1 < H else []) + ([lab_[:, 0]] if x0 > 0 else []) + ([lab_[:, -1]] if x1 < W else [])
        edge = np.unique(np.concatenate(sides)) if sides else np.array([0])
        m = m & ~np.isin(lab_, edge[edge > 0])
        full = np.zeros((H, W), np.uint8); full[y0:y1, x0:x1] = m
        sm, _ = sound_strokes(full, s)
        if sm is None:
            continue
        ys, xs = np.nonzero(sm[y0:y1, x0:x1])
        if not len(ys):
            continue
        a = [xs.min() + x0, ys.min() + y0, xs.max() + x0, ys.max() + y0]
        b = [pb[0] * s, pb[1] * s, pb[2] * s, pb[3] * s]
        iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        iou = iw * ih / max(1.0, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih)
        if iou >= 0.3 and (best is None or iou > best[0]):
            best = (iou, sm, is_dark)
    if want_dark:
        return (best[1], best[2]) if best else (None, None)
    return best[1] if best else None


def ink_in_zone(img, zone):
    """Lettering pixels of a zone: marks far from the zone's own colour. A mark mostly inside the zone is taken whole,
    also the part of it beyond the edge (a letter the zone cuts, a tall capital touching it); a mark mostly outside
    (a balloon outline, the drawing around) is left. Grown a little to take the antialiasing."""
    H, W = zone.shape[:2]
    ys, xs = np.nonzero(zone)
    if not len(ys):
        return np.zeros((H, W), np.uint8)  # (a box off the page, p031's «...» read past its edge: nothing to take)
    zy0, zy1, zx0, zx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    # room around the zone for the letters it cuts (a tight box leaves tall glyphs and descenders outside)
    mg = int(min(80, max(30, 0.4 * min(zy1 - zy0, zx1 - zx0))))
    y0, y1, x0, x1 = max(0, zy0 - mg), min(H, zy1 + mg), max(0, zx0 - mg), min(W, zx1 + mg)
    c = img[y0:y1, x0:x1].astype(np.float32); z = zone[y0:y1, x0:x1] > 0
    med = np.median(c[z], 0)
    dist = np.linalg.norm(c - med, axis=2)
    core = max(40.0, float(np.percentile(dist[z], 97)) / 2)
    m = (dist >= core).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    # a mark reaching the window's edge goes on past it: one that crosses the whole window (a panel border, a speed
    # line through the zone) or that is long for the zone (a line coming in from the drawing) is not a letter; a
    # letter the window cuts (a tall glyph, a descender past a tight box) still is
    hh, ww = m.shape
    edge = (y0 > 0, y1 < H, x0 > 0, x1 < W)
    long = 2.5 * min(zy1 - zy0, zx1 - zx0)
    for i in range(1, n):
        if st[i, 4] < 4:
            continue
        bx, by, bw, bh = st[i, :4]
        top, bottom, left, right = edge[0] and by == 0, edge[1] and by + bh == hh, edge[2] and bx == 0, edge[3] and bx + bw == ww
        if (top and bottom) or (left and right):
            continue
        if (top or bottom or left or right) and max(bw, bh) > long:
            continue
        comp = lab == i
        inside = (comp & z).sum()
        if inside and inside * 2 >= st[i, 4]:
            keep[comp] = 1
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    out = np.zeros(zone.shape, np.uint8); out[y0:y1, x0:x1] = keep * 255
    return out


def plain_ground(img, zone, s=1):
    """The plain ground a zone's lettering sits on (a white open balloon, a flat yellow box), from the ring just
    outside the zone: its commonest colour, when most of the ring is it (the letters the zone cuts, a balloon's
    outline or a bit of the drawing are the rest). The zone's own median is no ground: in a tight box around yellow
    letters outlined in black it was the yellow, the white counters went as "ink" and the fill left olive stains.
    -> {'color': BGR float array, 'flat': bool (one colour, painted exactly), 'noise': its spread} or None (art,
    screentone, a gradient)."""
    z = (zone > 0).astype(np.uint8)
    if not z.any():
        return None
    # rings further and further out: a zone drawn through the letters has their outlines all along its first ring
    for a, b in ((2, 9), (9, 25), (25, 49)):
        a, b = (a * s) | 1, (b * s) | 1
        ring = (cv2.dilate(z, np.ones((b, b), np.uint8)) > 0) & ~(cv2.dilate(z, np.ones((a, a), np.uint8)) > 0)
        rv = img[ring].astype(np.float32)
        if len(rv) < 40:
            return None
        q = np.round(rv / 16).astype(np.int32); key = q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]
        vals, cnt = np.unique(key, return_counts=True)
        mode = rv[key == vals[cnt.argmax()]].mean(0)
        near = np.abs(rv - mode).max(1) < 28
        if near.mean() >= 0.55:
            break
    else:
        return None
    col = np.median(rv[near], 0)
    noise = float(np.percentile(np.abs(rv[near] - col).max(1), 90))
    if noise > 20:
        return None  # (a gradient or a texture: harmonic fill or Manga LaMa)
    # the zone itself holds the ground too (a ring of white around a zone wholly on the drawing is no ground of it)
    zv = img[z > 0].astype(np.float32)
    if (np.abs(zv - col).max(1) < 28).mean() < 0.15:
        return None
    return {'color': col, 'flat': noise <= 12, 'noise': noise}


def inside_ground(img, zone, within):
    """The ground of a zone in a balloon whose inside is known (`within`, page mask): the commonest colour of that
    inside round the zone, when most of it is that colour. A ring round a zone as big as the balloon is its outline and
    the drawing past it: QP2's sbr p001 item 2, review's leftover box, was filled brown. -> as plain_ground (checked),
    or None."""
    z = zone > 0
    if not z.any():
        return None
    ys, xs = np.nonzero(z)
    H, W = z.shape
    m = int(max(8, 0.25 * min(ys.max() - ys.min(), xs.max() - xs.min())))
    y0, y1, x0, x1 = max(0, ys.min() - m), min(H, ys.max() + 1 + m), max(0, xs.min() - m), min(W, xs.max() + 1 + m)
    w_ = within[y0:y1, x0:x1] > 0
    # (the inside round the zone, its letters not in it: a tight zone's yellow letters were most of it; the inside
    # under the zone too when the zone is most of the balloon, what is left round it a sliver on the outline)
    for part in (w_ & ~z[y0:y1, x0:x1], w_):
        rv = img[y0:y1, x0:x1][part].astype(np.float32)
        if len(rv) < 200:
            continue
        q = np.round(rv / 16).astype(np.int32); key = q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]
        vals, cnt = np.unique(key, return_counts=True)
        mode = rv[key == vals[cnt.argmax()]].mean(0)
        near = np.abs(rv - mode).max(1) < 28
        if near.mean() < 0.5:
            continue
        col = np.median(rv[near], 0)
        noise = float(np.percentile(np.abs(rv[near] - col).max(1), 90))
        if noise > 20:
            continue
        # (checked: the balloon's own inside, never a halo of letters on another ground; halo_ground took the
        # drawing past the outline for it and painted the balloon brown)
        return {'color': col, 'flat': noise <= 12, 'noise': noise, 'checked': True}
    return None


def halo_ground(img, ink, near, s=1, most=24):
    """The ground lettering really sits on when the colour just around it (`near`, plain_ground's) is its outline:
    black letters outlined thick in white on a black panel (q13's "DEATH NOTE… A NOTE-BOOK OF DEATH!") read white as
    their ground, and the fill painted them white. Going out from the letters (`ink`, a page mask) band by band, the
    near colour is a halo when it ends within `most` px (its share of a band under 30%) and another colour is most of
    the ring past it. -> None (the near colour is the ground: a balloon's white goes on past the letters) or
    {'color' (BGR), 'noise', 'share' (of the ring past the halo), 'flat' (that ring one colour all round: a fill
    paints letters and halo with it), 'halo' (uint8 page mask of the outline: the letters' too), 'width' (px)}."""
    m = (ink > 0).astype(np.uint8)
    if not m.any() or near is None:
        return None
    H, W = m.shape
    ys, xs = np.nonzero(m)
    mg = (most + 16) * s
    y0, y1, x0, x1 = max(0, ys.min() - mg), min(H, ys.max() + mg + 1), max(0, xs.min() - mg), min(W, xs.max() + mg + 1)
    c = img[y0:y1, x0:x1].astype(np.float32)
    dt = cv2.distanceTransform(1 - m[y0:y1, x0:x1], cv2.DIST_L2, 3) / s
    c1 = np.abs(c - near['color']).max(2) < 40
    shares = []
    for d in range(2, most + 13, 2):
        band = (dt > d - 2) & (dt <= d)
        if band.sum() < 30:
            return None
        shares.append((d, float(c1[band].mean())))
    # (an outline's width varies letter to letter, and a face beside the letters is the near colour too: the halo
    # ends where the share has come down most of the way to its floor)
    top, floor = shares[0][1], min(v for _, v in shares)
    if top < 0.6 or floor > 0.35:
        return None  # (the near colour goes on: it is the ground)
    width = next(d for d, v in shares if v <= floor + 0.25 * (top - floor))
    # (a halo is thin beside its letters; a balloon's white around them runs half a letter and more to its outline)
    n_, _, st, _ = cv2.connectedComponentsWithStats(m[y0:y1, x0:x1], connectivity=8)
    # (the letters' height by their ink: bits of hair the letter mask took are many and small)
    hs = sorted((st[i, 3], st[i, 4]) for i in range(1, n_) if st[i, 4] >= 20 * s * s)
    cum = np.cumsum([a for _, a in hs]) if hs else []
    lh = hs[int(np.searchsorted(cum, cum[-1] / 2))][0] / s if hs else 0
    if width < 3 or width > most or not lh or width > 0.35 * lh:
        return None
    ring = (dt > width + 2) & (dt <= width + 14)
    rv = c[ring]
    if len(rv) < 40:
        return None
    q = np.round(rv / 16).astype(np.int32); key = q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]
    vals, cnt = np.unique(key, return_counts=True)
    mode = rv[key == vals[cnt.argmax()]].mean(0)
    close = np.abs(rv - mode).max(1) < 28
    col = np.median(rv[close], 0)
    if np.abs(col - near['color']).max() < 60 or close.mean() < 0.5:
        return None
    noise = float(np.percentile(np.abs(rv[close] - col).max(1), 90))
    # the outline: the near colour's pixels within its width of the letters, the soft rim with them
    halo = np.zeros((H, W), np.uint8)
    halo[y0:y1, x0:x1] = (((dt <= width + 1) & (c1 | (np.abs(c - col).max(2) >= 40))) | (m[y0:y1, x0:x1] > 0)).astype(np.uint8) * 255
    return {'color': col, 'noise': noise, 'share': float(close.mean()), 'flat': bool(close.mean() >= 0.9 and noise <= 12),
            'halo': halo, 'width': width}


def ground_ink(img, zone, ground, s=1, seed=None):
    """Every mark inside `zone` that differs from its plain `ground` (plain_ground): a letter's fill, its outline and
    their antialiased rim, as one, whatever their colours (yellow letters outlined in black, red on yellow). A mark
    mostly outside the zone (a balloon outline, the drawing beyond) stays, and with `seed` (a page mask) only the
    marks touching it are taken. Grown a little to take the soft rim. -> uint8 page mask 0/255."""
    H, W = zone.shape[:2]
    ys, xs = np.nonzero(zone)
    if not len(ys):
        return np.zeros((H, W), np.uint8)
    zy0, zy1, zx0, zx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    mg = int(min(80 * s, max(30 * s, 0.4 * min(zy1 - zy0, zx1 - zx0))))
    y0, y1, x0, x1 = max(0, zy0 - mg), min(H, zy1 + mg), max(0, zx0 - mg), min(W, zx1 + mg)
    c = img[y0:y1, x0:x1].astype(np.float32); z = zone[y0:y1, x0:x1] > 0
    dist = np.abs(c - ground['color']).max(2)
    tol = max(30.0, 2.5 * ground['noise'])
    m = (dist >= tol).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    hh, ww = m.shape
    edge = (y0 > 0, y1 < H, x0 > 0, x1 < W)
    long = 2.5 * min(zy1 - zy0, zx1 - zx0)
    inside = np.bincount(lab[z], minlength=n)
    sd = seed[y0:y1, x0:x1] > 0 if seed is not None else None
    touch = np.bincount(lab[sd], minlength=n) if sd is not None else None
    keep = np.zeros(n, bool)
    for i in range(1, n):
        if st[i, 4] < 3 * s * s or not inside[i] or inside[i] * 2 < st[i, 4]:
            continue
        bx, by, bw, bh = st[i, :4]
        top, bottom, left, right = edge[0] and by == 0, edge[1] and by + bh == hh, edge[2] and bx == 0, edge[3] and bx + bw == ww
        if (top and bottom) or (left and right) or ((top or bottom or left or right) and max(bw, bh) > long):
            continue
        if touch is not None and not touch[i]:
            continue
        keep[i] = True
    got = keep[lab].astype(np.uint8)
    if not got.any():
        return np.zeros((H, W), np.uint8)
    # the antialiased rim: grown, then on to the pixels beside it still off the ground (a scan's soft edge)
    r = max(2, round(1.5 * s))
    got = cv2.dilate(got, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    soft = (dist >= max(10.0, 1.5 * ground['noise'])).astype(np.uint8)
    got |= cv2.dilate(got, np.ones((2 * r + 1, 2 * r + 1), np.uint8)) & soft
    out = np.zeros((H, W), np.uint8); out[y0:y1, x0:x1] = got * 255
    return out


# ---- a text must stay inside its balloon: checked on the clean page after every typing, the letter made smaller
# until every line fits with a margin (a text on the art, with no balloon around it, is left as it is)

FIT_MIN = 0.62   # never smaller than this share of the size it was given
FIT_FLOOR = 0.62  # the same floor when the original sits inside: smaller is unreadable (left there and reported)
FIT_STEP = 0.94


_PARTS = {}   # (image fingerprint, ink) -> (labels, stats): the page's light parts at that margin, 4-connected
_JUDGED = {}  # (image fingerprint, ink, part) -> its box when it is a balloon (balloon_region), or None


def _fingerprint(gray):
    import zlib
    g = np.ascontiguousarray(gray)
    return g.shape, zlib.crc32(g.data)


def light_parts(gray, fp, ink):
    """The parts of an image lighter than `ink`, 4-connected (a flood fill's reach from any of their pixels):
    (labels, stats), made once per image and margin."""
    key = (fp, ink)
    if key not in _PARTS:
        if len(_PARTS) >= 6:
            _PARTS.clear()
            _JUDGED.clear()
        _, lab, st, _ = cv2.connectedComponentsWithStats((gray > ink).astype(np.uint8), connectivity=4)
        _PARTS[key] = (lab, st)
    return _PARTS[key]


def balloon_region(img, cx, cy):
    """The balloon or box around (cx, cy): the region of the clean page the point sits in, bounded by ink lines (a
    white or tinted balloon, a cream box with a gradient). A mask, or None when there is none: the point sits on
    art, the region is the page's own background, or it isn't drawn around by a line. `img`: the clean page."""
    H, W = img.shape[:2]
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cx, cy = int(min(W - 1, max(0, cx))), int(min(H - 1, max(0, cy)))
    # the seed: the lightest pixel near the centre (the centre itself may sit on a leftover or a crease)
    win = gray[max(0, cy - 12):cy + 13, max(0, cx - 12):cx + 13]
    if win.size == 0 or win.max() < 60:
        return None
    oy, ox = np.unravel_index(win.argmax(), win.shape)
    sy, sx = max(0, cy - 12) + oy, max(0, cx - 12) + ox
    seed = int(gray[sy, sx])
    fp = _fingerprint(gray)

    # the fill runs over everything that isn't ink (darker than the seed by a margin), so a gradient or a tint
    # doesn't stop it; the balloon's outline does. Tried from a tight margin to a wide one: a light or translucent
    # balloon leaks into the drawing at the wide one (it was never found), a gradient box needs it. The largest
    # region that still looks like a balloon wins. (The fill is the light part the seed is in, 4-connected: the
    # page's parts found once per image and margin, each part judged once: letter_items, its checks and review
    # ask the same balloons from many seeds, 3.6 s of a page.)
    def _try(ink):
        lab, st = light_parts(gray, fp, ink)
        part = int(lab[sy, sx])
        key = (fp, ink, part)
        if key not in _JUDGED:
            _JUDGED[key] = _judge(ink, lab, st, part)
        got = _JUDGED[key]
        if got is None:
            return None
        y0, y1, x0, x1 = got
        r8 = np.zeros((H, W), np.uint8)
        r8[y0:y1, x0:x1] = lab[y0:y1, x0:x1] == part
        return r8

    def _judge(ink, lab, st, part):
        """The part's box (y0, y1, x0, x1) when it is a balloon, else None."""
        area = int(st[part, cv2.CC_STAT_AREA])
        if area < 400 or area > 0.2 * H * W:
            return None
        x0, y0 = int(st[part, cv2.CC_STAT_LEFT]), int(st[part, cv2.CC_STAT_TOP])
        x1, y1 = x0 + int(st[part, cv2.CC_STAT_WIDTH]), y0 + int(st[part, cv2.CC_STAT_HEIGHT])
        r8 = np.zeros((H, W), np.uint8)
        r8[y0:y1, x0:x1] = lab[y0:y1, x0:x1] == part
        reg = r8 > 0
        # a region reaching the page's edge is the background between panels, unless it is a balloon the page cuts
        if (x0 == 0 or y0 == 0 or x1 == W or y1 == H) and (x1 - 1 - x0 > 0.25 * W or y1 - 1 - y0 > 0.25 * H):
            return None
        # drawn around by a line: the rim just outside is ink; flat or softly shaded inside (a halftone or a drawing
        # bounded by lines is neither). Worked on the region's box grown by the rim.
        # (a band 7 px wide: at a tight margin the region stops at the outline's soft edge, the ink is past it)
        Y0, Y1, X0, X1 = max(0, y0 - 8), min(H, y1 + 8), max(0, x0 - 8), min(W, x1 + 8)
        sreg = reg[Y0:Y1, X0:X1]
        rim = (cv2.dilate(r8[Y0:Y1, X0:X1], np.ones((15, 15), np.uint8)) > 0) & ~sreg
        if Y0 < 2: rim[:2 - Y0, :] = False
        if Y1 > H - 2: rim[rim.shape[0] - (Y1 - (H - 2)):, :] = False
        if X0 < 2: rim[:, :2 - X0] = False
        if X1 > W - 2: rim[:, rim.shape[1] - (X1 - (W - 2)):] = False
        if rim.sum() < 50:
            return None
        sg = gray[Y0:Y1, X0:X1]
        rim_v, in_v = sg[rim], sg[sreg]
        # (the rim must be real ink whatever the margin tried: a light patch of the drawing is ringed by mid tones)
        if float(in_v.mean()) - float(rim_v.mean()) < 35 or float(in_v.std()) > 30:
            return None
        if float((rim_v <= min(ink, 100)).mean()) < 0.45:
            # (a thin outline is under half of the wide band, the rest the white past it: the band just outside the
            # region must then be ink most of the way round; a balloon cut by the page read as the art, never centred)
            near = (cv2.dilate(r8[Y0:Y1, X0:X1], np.ones((7, 7), np.uint8)) > 0) & ~sreg & rim
            if near.sum() < 50 or float(np.median(sg[near])) > min(ink, 100):
                return None
        return y0, y1, x0, x1
    best = None
    for ink in sorted({max(30, min(100, seed - 40)), max(30, seed - 25), max(30, seed - 12)}):
        r = _try(ink)
        if r is not None and (best is None or r.sum() > best.sum()):
            best = r
    return best


_REGIONS = {}  # (what, the image's fingerprint, its args) -> the region as (dtype, shape, y0, x0, crop), or None
_FOUND = {}  # (the image's fingerprint, x, y, box) -> find_balloon's answer
_RAW_MEMO_SAVED = {}  # (the image's fingerprint) -> how many of them its file holds


def code_stamp():
    """Which version of the pipeline this is (what a saved measure was made with: a new one measures again)."""
    d = os.path.dirname(os.path.abspath(__file__))
    return max(os.path.getmtime(os.path.join(d, f)) for f in os.listdir(d) if f.endswith('.py'))


_RAW_MEMO_READ = set()  # (the pages this process read it for: detect_page)


def raw_memo_path(project, ch, pg):
    return os.path.join(proj_dir(project), '.capikoma', 'review', ch, f'{pg}.raw.pkl')


def raw_memo_load(project, ch, pg):
    """What this page's raw has been measured to be, across jobs (each job is a new process; the raw doesn't change, and the keys carry its fingerprint)."""
    import pickle
    try:
        with open(raw_memo_path(project, ch, pg), 'rb') as f:
            got = pickle.load(f)
        if got.get('stamp') == code_stamp():
            _REGIONS.update(got['regions'])
            _FOUND.update(got['found'])
            _RAW_MEMO_SAVED[got['fp']] = len(got['regions']) + len(got['found'])
    except (OSError, ValueError, EOFError, KeyError, AttributeError, pickle.UnpicklingError):
        pass


def raw_memo_save(project, ch, pg, gray):
    """The regions and balloons found on the raw (`gray`) kept for the next job; what other views (a clean) gave isn't."""
    import pickle
    fp = _fingerprint(gray)
    keep = {'stamp': code_stamp(), 'fp': fp, 'regions': {k: v for k, v in _REGIONS.items() if k[1] == fp[0] and k[3] == fp[1]}, 'found': {k: v for k, v in _FOUND.items() if k[:2] == fp}}
    # (nothing new: not written again)
    n = len(keep['regions']) + len(keep['found'])
    if _RAW_MEMO_SAVED.get(fp) == n:
        return
    _RAW_MEMO_SAVED[fp] = n
    p = raw_memo_path(project, ch, pg)
    makedirs_for(p)
    tmp = p + f'.{os.getpid()}.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(keep, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, p); chown(p)


def _remembered(what, gray, args, make):
    """A region of the page found once per image and arguments (letter_items, its checks and review ask the same
    balloon of the same raw dozens of times: 105 searches, 16 s of a 12-item page): kept as its crop, given back
    as a new full mask each time."""
    import zlib
    g = np.ascontiguousarray(gray)
    key = (what, g.shape, str(g.dtype), zlib.crc32(g.data), args)
    if key in _REGIONS:
        got = _REGIONS[key]
        if got is None:
            return None
        dt, shape, y0, x0, crop = got
        m = np.zeros(shape, dt)
        m[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
        return m
    m = make()
    if len(_REGIONS) > 400:
        _REGIONS.clear()
    if m is None:
        _REGIONS[key] = None
        return None
    bb = bbox_of(m)
    if bb is None:
        _REGIONS[key] = (m.dtype, m.shape, 0, 0, m[:0, :0].copy())
    else:
        _REGIONS[key] = (m.dtype, m.shape, bb[0], bb[2], m[bb[0]:bb[1], bb[2]:bb[3]].copy())
    return m.copy()


def region_for_box(gray, box):
    """region_for_box_of, remembered for the image (_remembered)."""
    return _remembered('box', gray, tuple(float(v) for v in box), lambda: region_for_box_of(gray, box))


def region_for_box_of(gray, box):
    """The balloon or box holding a text box (page px), tried from several seeds inside it (the middle may sit on
    letters or a smudge of a quick fill): the region found most often that holds the box's middle. Or None."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    votes = {}
    for fx, fy in ((.5, .5), (.25, .25), (.75, .25), (.25, .75), (.75, .75), (.5, .1), (.5, .9)):
        r = balloon_region(gray, x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy)
        if r is None:
            continue
        bb = bbox_of(r)
        if not (bb[2] <= cx <= bb[3] and bb[0] <= cy <= bb[1]):
            continue
        k = tuple(v // 8 for v in bb)
        votes.setdefault(k, [0, r])[0] += 1
    if not votes:
        return None
    return max(votes.values(), key=lambda v: (v[0], -int(v[1].sum())))[1]


def own_region(gray, box, balloon_box=None):
    """own_region_of, remembered for the image (_remembered)."""
    bb = tuple(float(v) for v in balloon_box) if balloon_box else None
    return _remembered('own', gray, (tuple(float(v) for v in box), bb), lambda: own_region_of(gray, box, balloon_box))


def own_region_of(gray, box, balloon_box=None):
    """region_for_box kept to the item's own balloon (`balloon_box`, the layout model's, raw px): a balloon whose
    outline is broken at its tail leaks into the panel's white, and its text was centred in the panel, over a face
    (pruebas-facil p001 n 5). The leak cut where it is narrow (the outline's gap), the part around the letters kept.
    A balloon whose line of letters runs from outline to outline is two light parts: joined (split_parts).
    -> a bool mask or None."""
    reg = region_for_box(gray, box)
    if not balloon_box:
        return reg
    if reg is None:
        return split_parts(gray, None, balloon_box, box)
    y0, y1, x0, x1 = bbox_of(reg)
    bx0, by0, bx1, by1 = [float(v) for v in balloon_box]
    g = max(8.0, 0.06 * max(bx1 - bx0, by1 - by0))
    if x0 >= bx0 - g and y0 >= by0 - g and x1 <= bx1 + g and y1 <= by1 + g:
        return split_parts(gray, reg, balloon_box, box)
    H, W = reg.shape[:2]
    # (the leak runs through the outline's gap into the panel: the balloon's box, as an ellipse, keeps the balloon;
    # as a rectangle its corners kept the panel's white, and the balloon read as a caption box)
    rect = np.zeros((H, W), np.uint8)
    cv2.ellipse(rect, (int(round((bx0 + bx1) / 2)), int(round((by0 + by1) / 2))), (int(round((bx1 - bx0) / 2 + g / 2)), int(round((by1 - by0) / 2 + g / 2))),
                0, 0, 360, 1, -1)
    r = (reg & (rect > 0)).astype(np.uint8)
    # (opened by a disc wider than an outline's gap: the balloon and the panel's white come apart there)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    op = cv2.morphologyEx(r, cv2.MORPH_OPEN, k)
    n, lab = cv2.connectedComponents(op, connectivity=4)
    if n <= 1:
        return r > 0
    x_0, y_0, x_1, y_1 = [int(v) for v in box]
    cnt = np.bincount(lab[max(0, y_0):y_1, max(0, x_0):x_1].ravel(), minlength=n)
    cnt[0] = 0
    if not cnt.any():
        return r > 0
    # (the parts in the letters' box, the counters of its letters out)
    size = np.bincount(lab.ravel(), minlength=n)
    size[0] = 0
    keep = (cnt > 0) & (size >= 0.1 * size[cnt > 0].max())
    got = (cv2.dilate(keep[lab].astype(np.uint8), k) > 0) & (r > 0)
    if int(keep.sum()) < 2:
        return got
    # (a line of letters from outline to outline cut the balloon in two: the parts and the letters between them)
    cs, _ = cv2.findContours(got.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros(got.shape, np.uint8)
    cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cs))], 1)
    return (hull > 0) & (r > 0) | got


def split_parts(gray, reg, balloon_box, box=None):
    """A balloon's light region with the other light parts inside its box joined to it, when it misses part of the
    letters' `box` or is much smaller than the balloon: a line of letters touching the outline on both sides cuts the white in two ("RIGHT" over "…",
    pruebas-facil p001 n 8: its text was sized on the dots alone, 7 px). The parts found from seeds over the balloon's
    box, those inside it, and their convex hull (the letters between them). -> a bool mask (`reg` as it is when
    whole) or None."""
    bx0, by0, bx1, by1 = [int(round(float(v))) for v in balloon_box]
    H, W = gray.shape[:2]
    bx0, by0, bx1, by1 = max(0, bx0), max(0, by0), min(W, bx1), min(H, by1)
    if bx1 - bx0 < 8 or by1 - by0 < 8:
        return reg
    area = 0.785 * (bx1 - bx0) * (by1 - by0)  # (the ellipse in the box)
    if reg is not None and reg.sum() >= 0.6 * area:
        ry0, ry1, rx0, rx1 = bbox_of(reg)
        if box is None:
            return reg
        x0, y0, x1, y1 = [float(v) for v in box]
        cover = max(0.0, min(x1, rx1) - max(x0, rx0)) * max(0.0, min(y1, ry1) - max(y0, ry0)) / max(1.0, (x1 - x0) * (y1 - y0))
        if cover >= 0.8:
            return reg
    g = max(8, int(0.06 * max(bx1 - bx0, by1 - by0)))
    parts = [] if reg is None else [reg]
    for fy in (0.15, 0.3, 0.5, 0.7, 0.85):
        for fx in (0.3, 0.5, 0.7):
            x, y = bx0 + fx * (bx1 - bx0), by0 + fy * (by1 - by0)
            if any(p[int(y), int(x)] for p in parts):
                continue
            r = balloon_region(gray, x, y)
            if r is None:
                continue
            ry0, ry1, rx0, rx1 = bbox_of(r)
            if rx0 >= bx0 - g and ry0 >= by0 - g and rx1 <= bx1 + g and ry1 <= by1 + g and r.sum() >= 0.05 * area:
                parts.append(r)
    if len(parts) < 2:
        return reg if reg is not None else (parts[0] if parts else None)
    u = np.zeros((H, W), np.uint8)
    for p in parts:
        u |= p.astype(np.uint8)
    cs, _ = cv2.findContours(u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(u)
    cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cs))], 1)
    # (the letters and the outline's ink inside the hull stay out of the light region: the hull's light pixels only)
    light = gray > (np.median(gray[u > 0]) - 60 if u.any() else 128)
    return (hull > 0) & light


def line_rects(info):
    """Each laid-out line of a type layer as a document rectangle [x0, y0, x1, y1] (the text's transform applied):
    the ink of a line of capitals, the cap height above the baseline and half the descent below."""
    tr = info.get('transform') or [1, 0, 0, 1, 0, 0]
    out = []
    for ln in info.get('lines') or []:
        top, bottom = ln['baseline'] - 0.74 * ln['ascent'], ln['baseline'] + 0.5 * ln['descent']
        pts = [(ln['x0'], top), (ln['x1'], top), (ln['x1'], bottom), (ln['x0'], bottom)]
        d = [(tr[0] * x + tr[2] * y + tr[4], tr[1] * x + tr[3] * y + tr[5]) for x, y in pts]
        out.append([min(p[0] for p in d), min(p[1] for p in d), max(p[0] for p in d), max(p[1] for p in d)])
    return out


def fits_region(info, inner):
    """Do every line's corners lie inside the (eroded) region?"""
    H, W = inner.shape
    for x0, y0, x1, y1 in line_rects(info):
        for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1), ((x0 + x1) / 2, y0), ((x0 + x1) / 2, y1)):
            xi, yi = int(round(x)), int(round(y))
            if xi < 0 or yi < 0 or xi >= W or yi >= H or not inner[yi, xi]:
                return False
    return True


def region_holds(rw, rh, tw, th, k=0.75):
    """Whether a region rw x rh can be the balloon of a text tw x th (a text overflowing its own balloon is still
    mostly inside it)."""
    return rw >= k * tw and rh >= k * th


REBREAK_BELOW = 0.85  # a text that must shrink under this share to fit tries its words in more lines first


def rebreaks(text, more=3):
    """The words of `text` in 1 to `more` lines more than it has, each layout balanced (its longest line as short as
    can be, in letters). A word cut with a hyphen at a line's end is joined again first. -> [[line, ...], ...]."""
    words = re.sub(r'(\w)-\s*\n\s*(?=\w)', r'\1', text).split()
    have = len([l for l in text.split('\n') if l.strip()]) or 1
    out = []
    for n in range(have + 1, min(len(words), have + more) + 1):
        L = [len(w) for w in words]
        # (smallest longest line for words[i:] in m lines; ties: the earlier lines longer, as balloons are lettered)
        memo = {}

        def go(i, m):
            if (i, m) in memo:
                return memo[(i, m)]
            if m == 1:
                r = (sum(L[i:]) + len(L) - i - 1, [len(L)])
            else:
                r = None
                w = -1
                for j in range(i + 1, len(L) - m + 2):
                    w += L[j - 1] + 1
                    sub = go(j, m - 1)
                    cand = (max(w, sub[0]), [j] + sub[1])
                    if r is None or cand[0] < r[0]:
                        r = cand
            memo[(i, m)] = r
            return r
        cuts, i, lines = go(0, n)[1], 0, []
        for j in cuts:
            lines.append(' '.join(words[i:j])); i = j
        out.append(lines)
    return out


def fit_in_balloon(c, layer, gray, log=print, name='', raw_box=None, outlines=None):
    """A type layer kept inside its balloon: its size (and leading) shrunk step by step until every line fits, down
    to FIT_MIN. `raw_box` (page px): where the original lettering was; when it sits inside the balloon the text must
    too (down to FIT_FLOOR, never left overflowing), when the original itself leaves the balloon the text may as
    well (nothing is done). -> None (no balloon found, allowed out, or it fit), the final share of the size, or a
    'does not fit' warning string."""
    info = c.run('type.info', layer=layer)
    b = info.get('bounds')
    if not b:
        return None
    reg = balloon_region(gray, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    if reg is None and outlines is not None:
        # (the page's outline broken where a quick fill went over letters touching it, Manga LaMa still to come on a
        # PC: the balloon as the raw draws it, its letters out; p067's joined balloon leaked to the whole page and
        # «...MUE...» was shrunk to 62% into its letters' box, the owner's GPU run)
        reg = balloon_region(outlines() if callable(outlines) else outlines, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        if reg is not None and raw_box is not None:
            # (only one around the original's letters: a lobe beside them, p067's «¿POR... POR QUÉ», left it at 62%)
            x0r, y0r, x1r, y1r = [int(v) for v in raw_box]
            by0, by1, bx0, bx1 = bbox_of(reg)
            sl = 0.1 * max(x1r - x0r, y1r - y0r)
            if not (bx0 <= x0r + sl and by0 <= y0r + sl and bx1 >= x1r - sl and by1 >= y1r - sl):
                reg = None
        if reg is not None:
            # (whole inside: the raw's letters left holes in it, and no text fitted round them)
            cs_, _ = cv2.findContours((reg > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            reg = np.zeros(reg.shape, np.uint8)
            cv2.drawContours(reg, cs_, -1, 1, -1)
    if reg is None and raw_box is not None:
        # no balloon (a caption on the art): the text keeps to where its original was, a little grown
        H_, W_ = gray.shape[:2]
        x0r, y0r, x1r, y1r = raw_box
        # (only a little grown: the red caption of SBR p026 grew over the face beside it)
        gx_, gy_ = 0.06 * (x1r - x0r) + 4, 0.03 * (y1r - y0r) + 4
        reg = np.zeros((H_, W_), np.uint8)
        reg[max(0, int(y0r - gy_)):min(H_, int(y1r + gy_)), max(0, int(x0r - gx_)):min(W_, int(x1r + gx_))] = 1
    if reg is None:
        return None
    y0, y1, x0, x1 = bbox_of(reg)
    rw, rh = x1 - 1 - x0, y1 - 1 - y0
    must = False
    if raw_box is not None:
        # the original lettering (its box a little shrunk: the reading's boxes are loose) inside the balloon?
        x0r, y0r, x1r, y1r = raw_box
        dx, dy = (x1r - x0r) * 0.1, (y1r - y0r) * 0.1
        pts = [(x0r + dx, y0r + dy), (x1r - dx, y0r + dy), (x0r + dx, y1r - dy), (x1r - dx, y1r - dy)]
        H_, W_ = reg.shape
        grown = cv2.dilate(reg, np.ones((9, 9), np.uint8))
        must = all(0 <= int(y) < H_ and 0 <= int(x) < W_ and grown[int(y), int(x)] for x, y in pts)
        if not must:
            return None  # the original leaves its balloon: so may the text
    if not must:
        # (unsure the region is its balloon) a region many times the text (a patch of sky between panel lines) is not
        if rw * rh > 10 * max(1, (b[2] - b[0]) * (b[3] - b[1])):
            return None
        # nor one much smaller than the text: a translucent balloon or box shows the drawing through it, and what is
        # found is a light patch between its lines; shrinking the text into that leaves it tiny
        if not region_holds(rw, rh, b[2] - b[0], b[3] - b[1]):
            return None
    m = max(4, int(0.02 * min(rw, rh)))
    inner = cv2.erode(reg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m + 1, 2 * m + 1))) > 0
    if fits_region(info, inner):
        return None
    if must:
        # first centred where the original was, at its size (never elsewhere: a region may be two balloons joined)
        tx, ty = (raw_box[0] + raw_box[2]) / 2, (raw_box[1] + raw_box[3]) / 2
        bb = info.get('bounds') or b
        c.run('type.edit', layer=layer, move=[tx - (bb[0] + bb[2]) / 2, ty - (bb[1] + bb[3]) / 2])
        info = c.run('type.info', layer=layer)
        if fits_region(info, inner):
            log(f'{name}: centred on its original to stay inside the balloon')
            return 1.0
    runs = info.get('runs') or [{}]
    st0 = (runs[0] or {}).get('style') or {}
    pt0 = st0.get('size_pt')
    if not pt0:
        return None
    floor = FIT_FLOOR if must else FIT_MIN

    def size(k):
        lead = scaled_leading(st0, pt0 * k)
        c.run('type.setStyle', layer=layer, size=round(pt0 * k, 2), **({'leading': round(lead, 2)} if lead else {}))

    def shrink():
        k = 1.0
        while k * FIT_STEP >= floor:
            k *= FIT_STEP
            size(k)
            if fits_region(c.run('type.info', layer=layer), inner):
                return k
        return None
    k = shrink()
    text0 = info.get('text') or ''
    if must and (k is None or k < REBREAK_BELOW) and text0:
        # (shrinking alone left tiny letters in a tall, narrow balloon: the words in more lines first, as a letterer
        # does; the layout that keeps the biggest size wins)
        tx, ty = (raw_box[0] + raw_box[2]) / 2, (raw_box[1] + raw_box[3]) / 2

        def put(text, k_):
            c.run('type.edit', layer=layer, text=text)
            size(k_)
            bb = c.run('type.info', layer=layer).get('bounds')
            if bb:
                c.run('type.edit', layer=layer, move=[tx - (bb[0] + bb[2]) / 2, ty - (bb[1] + bb[3]) / 2])
        best = (k or 0, text0)
        for lines in rebreaks(text0):
            put('\n'.join(lines), 1.0)
            kk = 1.0 if fits_region(c.run('type.info', layer=layer), inner) else shrink()
            if kk and kk > best[0] + 0.01:
                best = (kk, '\n'.join(lines))
        put(best[1], best[0] or k or 1.0)
        if best[1] != text0:
            log(f'{name}: in {best[1].count(chr(10)) + 1} lines to stay bigger inside the balloon')
        k = best[0] or None
        if k is None:
            size(FIT_STEP ** int(np.log(floor) / np.log(FIT_STEP)))
    if k is not None:
        log(f'{name}: {round(k * 100)}% to stay inside the balloon')
        return k
    k = floor
    if must:
        log(f'warning: {name}: does not fit its balloon even at {round(k * 100)}%; left at that size')
        return f'{name} no cabe en su globo'
    # not even small: the balloon found is probably not its own (a text on the art); left as it was
    lead = scaled_leading(st0, pt0)
    c.run('type.setStyle', layer=layer, size=round(pt0, 2), **({'leading': round(lead, 2)} if lead else {}))
    n_ = fragment_n(name)
    log(f"note: nothing to do unless review or your eye says so: {name}{f' (item {n_})' if n_ is not None else ''} kept its size, the region found around it is likely not its balloon (too small even at {round(k * 100)}%)")
    return f'{name} no cabe en su globo'


def fit_group(c, project, ch, pg, group, work, log=print, names=None, page_img=None, raw_boxes=None):
    """Every text of a group kept inside its balloon (see fit_in_balloon); the problems as a list. `raw_boxes`
    ({fragment n: page px box}): where each original was, so a text stays in only where its original does."""
    t = tree(c)
    kids = [x for x in t.get(group, {}).get('children', []) if x['kind'] == 'Type' and (not names or x['name'] in names)]
    # a text on the art (the mask file knows the kind of each fragment) has no balloon to stay in, unless its
    # original sits in one
    frs_ = (load_mask(project, ch, pg) or {}).get('fragments', [])
    free = {f['n'] for f in frs_ if f.get('kind') == 'free'}
    # (a sound or a shout drawn on the art never: p057's laugh was shrunk to 62% for a «balloon» found in the drawing)
    art_voice = {f['n'] for f in frs_ if f.get('kind') == 'free' and f.get('role') in ('sound', 'shout')}
    kids = [x for x in kids if fragment_n(x['name']) not in art_voice
            and (fragment_n(x['name']) not in free or (raw_boxes and fragment_n(x['name']) in raw_boxes))]
    if not kids:
        return []
    # (the cleaned page, when the caller has it; the raw's letters out of it too: with Manga LaMa left for the PC's GPU a
    # flat-filled balloon still showed them there and «...MUE...» was shrunk to 62%, Fire Punch p067 on the owner's GPU)
    gray = letters_taken_out(project, ch, pg, composite(c, work) if page_img is None else page_img)
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)  # once, not per text
    gray = waiting_letters_white(project, ch, pg, gray)
    memo_ = []

    def outlines():
        # (the raw at the page's size, its letters out: whole outlines, made once and only when asked)
        if not memo_:
            rv = cv2.imread(render_path(project, 'raw', ch, pg))
            if rv is None or rv.shape[:2] != gray.shape[:2]:
                rv = cv2.resize(raw_image(raw_path(project, ch, pg)), (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_CUBIC)
            og = letters_taken_out(project, ch, pg, rv)
            memo_.append(waiting_letters_white(project, ch, pg, cv2.cvtColor(og, cv2.COLOR_BGR2GRAY) if og.ndim == 3 else og))
        return memo_[0]
    bad = []
    for x in kids:
        r = fit_in_balloon(c, x['id'], gray, log, f'{group}/{x["name"]}', (raw_boxes or {}).get(fragment_n(x['name'])), outlines=outlines)
        if isinstance(r, str):
            bad.append(r)
    return bad


def composite(c, work):
    """The page as it looks now (base + clean), at full size."""
    t = tree(c)
    set_views(c, t, {'base', 'clean'})
    p = os.path.join(work, 'comp.ppm'); c.call('doc.save', path=p)  # (a PPM: the same pixels as a PNG, 3 times faster out and in)
    return rd(p)


# Capishot's Remove with AI (edit.removeAi), the eraser the user asked for: Manga LaMa at its best, at full resolution
REMOVE_AI = os.environ.get('CAPIKOMA_REMOVE_AI', '1') != '0'


def remove_outlines(masks):
    """The outlines of every piece of `masks` (uint8, page size), for a lasso selection."""
    out = []
    for m in masks:
        for cn in cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            if len(cn) < 3:
                continue
            pts = cv2.approxPolyDP(cn, 0.7, True).reshape(-1, 2).tolist()
            if len(pts) >= 3:
                out.append([[float(x), float(y)] for x, y in pts])
    return out


def remove_ai_run(w, masks):
    """edit.removeAi over `masks` on the open document's selected layer (in place), as a selection: its stroke mode
    hides from the model the small marks around the hole as letters, and on a screentone those are the tone's dots,
    so it filled a blurred grey patch (Hiyoku Renri's Swish); given the selection it carries the dots on. False when
    this Capishot has no such command (an older build: the caller uses inpaintAi)."""
    polys = remove_outlines(masks)
    if not polys:
        return True
    for k, pl in enumerate(polys):
        w.run('select.lasso', points=pl, mode='replace' if k == 0 else 'add', antiAlias=True)
    try:
        w.run_long('edit.removeAi', device='cpu')
    except CapiError as e:
        if 'removeAi' in str(e) and re.search(r'unknown|not found|no such', str(e), re.I):
            return False
        raise
    finally:
        try:
            w.run('select.deselect')
        except CapiError:
            pass
    return True


def lettering_zone(img, zone):
    """The lettering inside a loosely given `zone` (uint8 page mask), as a person paints it for Remove with AI: the
    dark letters and the white rim around them (pieces mostly inside the zone: the hair or a balloon running out of
    it are the drawing), closed and grown a little. Inside a big zone the inpainter fills a big hole with a blurred
    grey; around the letters alone it carries the ground on (a screentone's dots). -> uint8 page mask (zone & it)."""
    ys, xs = np.nonzero(zone)
    if not len(ys):
        return zone
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = 12
    Y0, Y1, X0, X1 = max(0, ys.min() - m), min(g.shape[0], ys.max() + 1 + m), max(0, xs.min() - m), min(g.shape[1], xs.max() + 1 + m)
    sub, z = g[Y0:Y1, X0:X1], zone[Y0:Y1, X0:X1] > 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    light = cv2.morphologyEx((sub > 200).astype(np.uint8), cv2.MORPH_OPEN, k) > 0  # white wider than a tone's gaps
    out = np.zeros(sub.shape, bool)
    for part in (light, sub < 100):
        n, lab, st, _ = cv2.connectedComponentsWithStats(part.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x_, y_, w_, h_, a_ = st[i]
            if a_ < 12:
                continue
            comp = lab[y_:y_ + h_, x_:x_ + w_] == i
            if (comp & z[y_:y_ + h_, x_:x_ + w_]).sum() > 0.85 * a_:
                out[y_:y_ + h_, x_:x_ + w_] |= comp
    if not out.any():
        return zone
    out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) & z
    full = np.zeros(zone.shape, np.uint8)
    full[Y0:Y1, X0:X1] = out * 255
    return full


def flat_tidy(before, after, ink, grow=9):
    """Remove with AI's page with the letters' leftovers gone where they sat on a flat ground: it leaves the soft edge
    of each letter as it was (grey ghosts in a white balloon, p121 of the bench). Each word of `ink` (page-size mask)
    grown by `grow` px whose rim is one even colour is filled smoothly from that rim; a word touching an outline or
    art keeps what the AI drew. -> the page (a copy when anything changed)."""
    bb = bbox_of((ink > 0).astype(np.uint8), grow + 4)
    if bb is None:
        return after
    y0, y1, x0, x1 = bb
    zone = cv2.dilate((ink[y0:y1, x0:x1] > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
    n, lab = cv2.connectedComponents(zone)
    b = before[y0:y1, x0:x1]
    fill = np.zeros(zone.shape, np.uint8)
    for i in range(1, n):
        z = (lab == i).astype(np.uint8)
        rim = (cv2.dilate(z, np.ones((5, 5), np.uint8)) > 0) & (z == 0)
        if rim.sum() < 30:
            continue
        rv = b[rim].astype(np.float32)
        if float(np.percentile(np.abs(rv - np.median(rv, 0)).max(1), 95)) < 25:
            fill |= z
    if not fill.any():
        return after
    out = after.copy()
    sm = harmonic_fill(b, fill * 255)
    out[y0:y1, x0:x1][fill > 0] = sm[fill > 0]
    return out


DARK_RIM = 0.8  # of a fragment's rim this dark: its ground is the black, filled with it


def flat_piece(img, ink, grow=9):
    """A fragment whose every word sits on a flat ground (flat_tidy's test) cleaned at once without AI: its letters
    grown by `grow` px filled smoothly from their rim. Remove with AI on the server's CPU took 25 to 35 s a page for
    white balloons a fill makes as well. -> (BGRA piece, x0, y0), or None when any word touches art."""
    bb = bbox_of((ink > 0).astype(np.uint8), grow + 6)
    if bb is None:
        return None
    y0, y1, x0, x1 = bb
    zone = cv2.dilate((ink[y0:y1, x0:x1] > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
    n, lab = cv2.connectedComponents(zone)
    b = img[y0:y1, x0:x1]
    plain = np.zeros(zone.shape, np.uint8)
    sm = b.copy()
    for i in range(1, n):
        z = (lab == i).astype(np.uint8)
        rim = (cv2.dilate(z, np.ones((5, 5), np.uint8)) > 0) & (z == 0)
        if rim.sum() < 30:
            return None
        rv = b[rim].astype(np.float32)
        med = np.median(rv, 0)
        dev = float(np.percentile(np.abs(rv - med).max(1), 95))
        if dev >= FLAT_RIM:
            # (white letters on a black ground with a few light specks, p049's captions on the night: the black, as a
            # letterer paints it; Manga LaMa drew grey smudges there)
            # (judged a little out, past the letters' white ring the mask may leave)
            far = (cv2.dilate(z, np.ones((17, 17), np.uint8)) > 0) & (cv2.dilate(z, np.ones((7, 7), np.uint8)) == 0)
            fv = b[far].astype(np.float32) if far.any() else rv
            dark = fv.max(1) < 70
            if dark.mean() >= DARK_RIM:
                # (the letters' white ring with them: what a dark fill leaves light around the zone goes too)
                zz = cv2.dilate(z, np.ones((7, 7), np.uint8))
                sm[zz > 0] = np.median(fv[dark], 0).astype(np.uint8); plain |= zz; zone |= zz
                continue
            return None
        if dev < PLAIN_RIM:
            # (one colour all round, a white balloon: that colour; the smooth fill took a second a balloon)
            sm[z > 0] = med.astype(np.uint8); plain |= z
    rest = zone & (1 - plain)
    if rest.any():
        sm = np.where(rest[..., None] > 0, harmonic_fill(b, rest * 255), sm)
    return np.dstack([sm, zone * 255]), x0, y0


PLAIN_RIM = 6  # ... this even: one colour, filled as it is
FLAT_RIM = 25  # a word's rim this even (the 95th percentile of its pixels' distance to its median colour): a flat ground


def removed_piece(before, after, mask):
    """What Remove with AI changed for one fragment (`mask`, page size): the pixels it changed near the mask (its hole
    grows over the letters the mask touches, up to its reach) -> (BGRA piece, x0, y0) or None."""
    near = cv2.dilate((mask > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))) > 0
    ch = near & (np.abs(after.astype(np.int16) - before.astype(np.int16)).max(2) > 0)
    bb = bbox_of(ch.astype(np.uint8))
    if bb is None:
        return None
    y0, y1, x0, x1 = bb
    piece = np.dstack([after[y0:y1, x0:x1], ch[y0:y1, x0:x1].astype(np.uint8) * 255])
    return piece, x0, y0


def content_fill(c, t, img, ink, N, K, work, log=print):
    """Capishot's Content-Aware Fill (the app's Rellenar), no AI, on the letters grown a little: pieces of what lies around,
    for a background that repeats. -> (layer, the page with it)."""
    m = cv2.dilate((ink > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    name = f'fragment_{N}_{K}'
    src = os.path.join(work, f'{name}-page.png'); cv2.imwrite(src, img)
    with Capi(c.root) as w:
        w.call('doc.open', path=src)
        w.run('layer.select', layer=w.inspect()['layers'][0]['id'])
        cn = [q.reshape(-1, 2).tolist() for q in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if len(q) >= 3]
        for i, pl in enumerate(cn):
            w.run('select.lasso', points=pl, mode='replace' if i == 0 else 'add', antiAlias=True)
        w.run_long('edit.contentAwareFill', sampling='auto', output='current')
        out = os.path.join(work, f'{name}-filled.png'); w.call('doc.save', path=out)
    filled = cv2.imread(out)[..., :3]
    y0, y1, x0, x1 = bbox_of(m)
    al = cv2.GaussianBlur(m * 255, (0, 0), 1.0)[y0:y1, x0:x1]
    png = os.path.join(work, f'{name}.png'); cv2.imwrite(png, np.dstack([filled[y0:y1, x0:x1], al]))
    lid = add_raster(c, t['clean']['id'], png, int(x0), int(y0), name)
    log(f'{name}: content-aware fill')
    return lid, filled


def clean_zone(c, t, img, zone, N, K, work, method='auto', log=print, ink=None, poly=None, bill=None, defer=None, keep=None, ground=None, within=None, spare=None, holes=False):
    """One clean layer clean/fragment_N_K for the zone (page-size mask): only the lettering inside it changes.
    method auto: computed fill when the surroundings are plain, Manga LaMa (Capishot) otherwise. `ink`: the
    lettering already found (else found in the zone); `poly`: its outline for Capikoma to draw. On a plain ground
    (plain_ground) the fill takes every mark that differs from it and paints it the ground's own colour (`ground`:
    the caller's, for the lettering `ink` it found). `within` (page mask): where a fill may paint at all, the
    balloon's inside (fill_within). `spare` (page mask): drawing a fill never paints (art_kept). `holes`: an agent's AI
    mask of it keeps its holes (a pattern between letters on a screentone, tone_halo's), never filled in."""
    s_ = max(1, round(img.shape[1] / 1000))
    if ground is None and ink is None and method in ('fill', 'auto'):
        ground = (inside_ground(img, zone, within) if within is not None else None) or plain_ground(img, zone, s_)
        if ground is not None:
            ink = ground_ink(img, zone, ground, s_)
            # (auto: only when that takes the zone's marks; a sign's letters cut by the zone, the drawing, are left
            # half there by it, and go to Manga LaMa whole as before)
            off = (np.abs(img.astype(np.float32) - ground['color']).max(2) >= 40) & (zone > 0)
            if not ink.any() and method == 'fill':
                # (nothing left on the ground: the zone painted it, never the colours round it smeared in; review's
                # leftover box over sbr p001's cleaned item 2 came out brown)
                ink = zone.astype(np.uint8) * 255 if zone.max() <= 1 else zone.astype(np.uint8)
            elif not ink.any() or (method == 'auto' and (off & (ink == 0)).sum() > 0.15 * max(1, off.sum())):
                ink, ground = None, None
    elif ground is None and ink is not None and method == 'fill' and ink.any():
        ground = plain_ground(img, ink, s_)  # (the lettering given: the ground around it, to paint exactly)
    hg = halo_ground(img, ink, ground, s_) if ground is not None and ink is not None and not ground.get('checked') else None
    outlined = False
    if hg is not None:
        # (that colour is the letters' outline, another ground past it: q13's white blotches on a black panel)
        if not hg['flat']:
            if method == 'fill':
                raise SystemExit(f"not done: the letters are outlined in {'#%02x%02x%02x' % tuple(int(v) for v in ground['color'][::-1])} on a "
                                 f"{'#%02x%02x%02x' % tuple(int(v) for v in hg['color'][::-1])} ground that is not one colour all round: a fill "
                                 "would paint the outline's colour there; erase (Manga LaMa on an AI mask of the letters and their outline)")
            ink, ground, outlined = np.maximum(ink, hg['halo']), None, True
        else:
            ink, ground = np.maximum(ink, hg['halo']), hg
    if ink is None:
        ink = ink_in_zone(img, zone) if method != 'whole' else zone
    if not ink.any():
        ink = zone
    if method == 'content':
        return content_fill(c, t, img, ink, N, K, work, log)
    use_ai = method in ('ai', 'pattern') or outlined or (method == 'auto' and ground is None and not flat_enough(img, ink))
    ys, xs = np.nonzero(ink); pad = 6
    y0, y1, x0, x1 = max(0, ys.min() - pad), min(img.shape[0], ys.max() + pad + 1), max(0, xs.min() - pad), min(img.shape[1], xs.max() + pad + 1)
    name = f'fragment_{N}_{K}'
    box = [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]  # PSD px
    trace(stage='clean', n=N, k=K, method='lama' if use_ai else 'fill', state='start', box=box, poly=poly or [])
    if not use_ai:
        # grown a little: the letters' anti-aliased rim and the upscale's halo would stay as a ghost (the
        # surroundings are plain here, so the extra fill shows nothing)
        ink = cv2.dilate((ink > 0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * s_ + 1, 4 * s_ + 1)))
        # grown, it reached a panel border or a balloon outline beside the letters again: those stay (the lines the
        # caller found itself, when it did: a sign's big letters touching a balloon outline are no passing line)
        if keep is not None:
            ink = ink & ((1 - (keep > 0)) * 255).astype(np.uint8)
        else:
            ink = ink & ((1 - passing_lines(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), [x0, y0, x1, y1], s_)) * 255).astype(np.uint8)
        if spare is not None:
            ink = ink & ((1 - (spare > 0)) * 255).astype(np.uint8)
        # a border the letters broke is drawn on across where they were (they are gone, the line runs through)
        bridge, drawn = rule_bridges(img, ink, [x0, y0, x1, y1], s_) if keep is None else (None, None)
        if bridge is not None and bridge.any():
            ink = ink | (bridge * 255).astype(np.uint8)
        if within is not None:
            ink = ink & ((within > 0) * 255).astype(np.uint8)
        # (a fill over a screentone or a pattern paints it one flat grey: Hiyoku p010's item 16, white-haloed letters on
        # striped dots, came out a grey patch. That goes to Manga LaMa, which draws the pattern on)
        toned = tone_painted(img, ink, s_)
        if toned >= TONE_PX * s_ * s_:
            if method == 'fill':
                raise SystemExit(f'not done: the zone lies on a screentone or a pattern ({toned // (s_ * s_)} raw px of it under the fill) that goes on '
                                 'around it, and a fill paints it one flat grey: erase (Manga LaMa on an AI mask of the letters and their halo)')
            log(f'{name}: on a screentone ({toned} px), Manga LaMa instead of a fill')
            use_ai = True
    if not use_ai:
        if ground is not None and ground['flat']:
            # (one colour: painted exactly; a membrane from a ring the letters' outline touched came out olive)
            filled = img.copy(); filled[ink > 0] = np.clip(ground['color'] + .5, 0, 255).astype(np.uint8)
        else:
            filled = plain_fill(img, ink)
        if bridge is not None and bridge.any():
            filled[bridge > 0] = drawn[bridge > 0]
        al = cv2.GaussianBlur(ink, (0, 0), 1.0)[y0:y1, x0:x1]
        png = os.path.join(work, f'{name}.png'); cv2.imwrite(png, np.dstack([filled[y0:y1, x0:x1], al]))
        lid = add_raster(c, t['clean']['id'], png, x0, y0, name)
        log(f'{name}: fill')
        trace(stage='clean', n=N, k=K, method='fill', state='done', box=box)
        return lid, filled
    # Manga LaMa on the visible page: the selection follows the lettering's contours, with a little room around (it
    # redraws better with some of the background inside its mask)
    ink = cv2.dilate((ink > 0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    if keep is not None:
        # (the caller found the lines itself: a balloon outline crossing letters, kept exactly)
        ink = ink & ((1 - (keep > 0)) * 255).astype(np.uint8)
    else:
        ink = ink & ((1 - passing_lines(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), [x0, y0, x1, y1], max(1, round(img.shape[1] / 1000)))) * 255).astype(np.uint8)
    if method != 'whole':
        # a ground that repeats (a window grid, tiles, a fence) is filled with its own period first, free and here:
        # Manga LaMa blurred DN p002's skyscraper behind its narration into a grey band in every run. It keeps only
        # what repeats nothing
        pf, pd = pattern_fill(img, ink, s_)
        if pd.sum() >= 0.1 * max(1, (ink > 0).sum()) or (method == 'pattern' and pd.any()):
            pys, pxs = np.nonzero(pd)
            qy0, qy1, qx0, qx1 = pys.min(), pys.max() + 1, pxs.min(), pxs.max() + 1
            al = cv2.GaussianBlur(pd.astype(np.uint8) * 255, (0, 0), 1.0)[qy0:qy1, qx0:qx1]
            png = os.path.join(work, f'{name}.png'); cv2.imwrite(png, np.dstack([pf[qy0:qy1, qx0:qx1], al]))
            lid = add_raster(c, t['clean']['id'], png, int(qx0), int(qy0), name)
            log(f'{name}: pattern fill ({round(100 * pd.sum() / max(1, (ink > 0).sum()))}% of it)')
            trace(stage='clean', n=N, k=K, method='pattern', state='done', box=box)
            img = pf
            ink = ink & ((~pd) * 255).astype(np.uint8)
            if cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).sum() == 0:
                return lid, pf
            K += 1
            name = f'fragment_{N}_{K}'
        elif method == 'pattern':
            raise SystemExit('not done: the ground around repeats nothing (no window grid, tiles or fence to copy): '
                             'clean_zone "ai" (Manga LaMa on an AI mask)')
    cnts, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if defer is not None:
        # the browser redraws it (free, on its GPU): what it needs is kept for it (an agent's AI mask: the mask itself,
        # with its holes)
        defer.append({'name': name, 'n': N, 'k': K, 'box': box, 'outline': poly or [],
                      'polys': [cn.reshape(-1, 2).tolist() for cn in cnts if len(cn) >= 3], **({'mask': ink.copy()} if holes else {})})
        log(f'{name}: Manga LaMa in the browser')
        trace(stage='clean', n=N, k=K, method='lama', state='pending', box=box)
        return None, None
    if REMOVE_AI:
        # (on the page as it looks now, `img`: base and the earlier cleans, in a Capishot of its own)
        src = os.path.join(work, f'{name}-page.png'); cv2.imwrite(src, img)
        with Capi(c.root, env={k: os.environ.get('CAPIKOMA_LAMA_THREADS', '4') for k in ('RAYON_NUM_THREADS', 'OMP_NUM_THREADS')}) as w:
            w.call('doc.open', path=src)
            w.run('layer.select', layer=w.inspect()['layers'][0]['id'])
            # (a zone given loosely, by a person or an agent: its lettering, finely, as a person paints it)
            sel = ink if method == 'whole' else np.maximum(ink, lettering_zone(img, (zone > 0).astype(np.uint8) * 255))
            ok = remove_ai_run(w, [sel])
            if ok:
                out = os.path.join(work, f'{name}-removed.png'); w.call('doc.save', path=out)
        if ok:
            after = flat_tidy(img, rd(out)[..., :3], ink)
            got = removed_piece(img, after, sel)
            if got is None:
                log(f'{name}: Remove with AI changed nothing')
                trace(stage='clean', n=N, k=K, method='lama', state='done', box=box)
                return None, None
            piece, px, py = tone_rescreen(img, *got)
            png = os.path.join(work, f'{name}.png'); cv2.imwrite(png, piece)
            lid = add_raster(c, t['clean']['id'], png, int(px), int(py), name)
            log(f'{name}: Remove with AI')
            bill_compute(bill, 'redraw')
            trace(stage='clean', n=N, k=K, method='lama', state='done', box=box)
            a = piece[..., 3:4].astype(np.float32) / 255
            filled = img.copy()
            hh, ww = piece.shape[:2]
            filled[py:py + hh, px:px + ww] = (piece[..., :3] * a + filled[py:py + hh, px:px + ww] * (1 - a)).astype(np.uint8)
            return lid, filled
    first = True
    for cn in cnts:
        if len(cn) < 3:
            continue
        c.run('select.lasso', points=cn.reshape(-1, 2).tolist(), mode='replace' if first else 'add', antiAlias=True)
        first = False
    # on the page as it is cleaned so far (base and the earlier cleans), when an earlier clean covers this place:
    # on the raw alone Manga LaMa saw the letters those cleans hide and drew them back into its patch
    stamp = None
    bx_ = (x0, y0, x1, y1)
    if any(ch.get('bounds') and ch['bounds'][0] < bx_[2] and ch['bounds'][0] + ch['bounds'][2] > bx_[0] and ch['bounds'][1] < bx_[3] and ch['bounds'][1] + ch['bounds'][3] > bx_[1]
           for ch in (t.get('clean') or {}).get('children', [])):
        try:
            hidden = [g for g in t if g.startswith('lang_') and t[g].get('visible', True)]
            for g in hidden:
                c.run('layer.setProps', layer=t[g]['id'], visible=False)
            c.run('layer.select', layer=t['clean']['children'][0]['id'])
            stamp = c.run('layer.stampVisible')['layer']
            for g in hidden:
                c.run('layer.setProps', layer=t[g]['id'], visible=True)
        except CapiError:
            stamp = None
    c.run('layer.select', layer=stamp if stamp else t['base']['children'][0]['id'])
    r = c.run_long('edit.inpaintAi', output='new', quality='best', device='cpu', **({'layer': stamp} if stamp else {}))
    lid = r['layer']
    try:
        c.run('select.deselect')
    except CapiError:
        pass
    if stamp:
        c.run('layer.select', layer=stamp); c.run('layer.delete')
    c.run('layer.setProps', layer=lid, name=name)
    c.run('layer.moveTo', layer=lid, target=t['clean']['id'], position='into')
    log(f'{name}: Manga LaMa')
    bill_compute(bill, 'redraw')
    trace(stage='clean', n=N, k=K, method='lama', state='done', box=box)
    return lid, None


def quick_fill(img, zone):
    """The zone filled smoothly at a quarter of the size (OpenCV's inpaint, milliseconds): not a clean, only a page
    to lay texts out on while Manga LaMa runs. Smooth matters: the layout finds a balloon by flooding from its middle
    across small steps, and a flat patch in a gradient stopped it at the letters (the text came out tiny)."""
    h, w = zone.shape
    ring = (cv2.dilate(zone.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~zone
    if ring.sum() >= 20:
        rv = img[ring].astype(np.float32)
        # the ground is the ring's commonest colour (a tiny balloon's ring also takes its outline and the art beyond)
        q = np.round(rv / 16).astype(np.int32); key = q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]
        vals, cnt = np.unique(key, return_counts=True)
        mode = rv[key == vals[cnt.argmax()]].mean(0)
        near = np.abs(rv - mode).max(1) < 24
        if near.mean() >= 0.5:
            rv = rv[near]
        if float(np.percentile(np.abs(rv - np.median(rv, 0)).max(1), 90)) < 12:
            # a flat ground (a white balloon): its colour exactly (a smoothed fill of a tiny balloon left a
            # smudge that stopped the layout's flood, and the text came out a third of its size)
            out = img.copy(); out[zone] = np.median(rv, 0).astype(np.uint8)
            return out
    f = 4 if min(h, w) >= 32 else 1
    small = cv2.resize(img, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    zs = cv2.resize(zone.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    zs = cv2.dilate(zs, np.ones((3, 3), np.uint8))
    filled = cv2.inpaint(small, zs * 255, 3, cv2.INPAINT_TELEA)
    up = cv2.GaussianBlur(cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), max(1, f / 2))
    out = img.copy(); out[zone] = up[zone]
    return out


# ---- screentone: lettering erased from a printed tone comes back as that tone. Manga LaMa (and Remove with AI) fill
# it with a smooth grey, a patch every reader sees (the user's review of Hiyoku Renri c001: Swish, Bam, AGITA); its
# dots copied from around came back a patchwork of cloned blocks (pruebas-dn t01 p002 "…DOWN TO SIXTH PLACE."). As a
# person does it: LaMa's grey screened again, on the tone's own grid, its dots as big as the grey asks.

def tone_grid(d, w, pmin=2.5, pmax=24):
    """The screentone's grid (two frequency vectors (fy, fx), cycles/px) of the darkness `d` on the ground `w`
    (float weights), or None when that ground has no strong periodic peak (paper, a flat grey, the drawing)."""
    if w.sum() < 400:
        return None
    x = (d - (d * w).sum() / w.sum()) * w
    if (x * x).sum() / w.sum() < 30:
        return None
    H, W = x.shape
    N = min(1024, 1 << int(np.ceil(np.log2(max(H, W, 256)))))
    F = np.abs(np.fft.fftshift(np.fft.fft2(x * np.outer(np.hanning(H), np.hanning(W)), (N, N))))
    f = (np.arange(N) - N // 2) / N
    fy, fx = np.meshgrid(f, f, indexing='ij')
    r = np.hypot(fy, fx)
    band = (r >= 1 / pmax) & (r <= 1 / pmin) & (fy >= 0) & ~((fy == 0) & (fx < 0))
    S = np.where(band, F, 0)
    med = float(np.median(F[band]))

    def sub(a, b, c):  # (the peak between bins: a parabola through its neighbours)
        den = a - 2 * b + c
        return 0.5 * (a - c) / den if den else 0.0
    peaks = []
    for _ in range(6):
        y, xx = divmod(int(S.argmax()), N)
        if S[y, xx] < 8 * med:
            break
        oy, ox = sub(F[y - 1, xx], F[y, xx], F[(y + 1) % N, xx]), sub(F[y, xx - 1], F[y, xx], F[y, (xx + 1) % N])
        peaks.append(np.array([fy[y, xx] + oy / N, fx[y, xx] + ox / N]))
        rr = max(3, int(N / pmax / 3))
        for yy, xs in ((y, xx), (N - y, N - xx)):  # (and its mirror)
            S[max(0, yy - rr):yy + rr + 1, max(0, xs - rr):xs + rr + 1] = 0
    if len(peaks) < 2:
        return None
    # the strongest, and the strongest across it of about its length: a grid of dots, not lines
    k1 = peaks[0]
    for k in peaks[1:]:
        if abs(k1[0] * k[1] - k1[1] * k[0]) / (np.hypot(*k1) * np.hypot(*k)) > 0.5 and 0.6 < np.hypot(*k) / np.hypot(*k1) < 1.7:
            return k1, k
    return None


def tone_spread(v, wt, s0, smax=256):
    """`v` (H, W, n), known where `wt` (float), carried over the whole window: each pixel the nearest ground's
    (blurs of growing size, the finest that reaches it)."""
    out = np.zeros(v.shape, np.float32); done = np.zeros(wt.shape, bool); s = s0
    num0 = v * wt[..., None]
    while True:
        num = np.dstack([cv2.GaussianBlur(num0[..., i], (0, 0), s) for i in range(v.shape[2])])
        den = cv2.GaussianBlur(wt, (0, 0), s)
        ok = ~done & (den > (1e-6 if s >= smax else 0.08))
        out[ok] = num[ok] / den[ok, None]; done |= ok
        if done.all() or s >= smax:
            return out
        s = min(smax, s * 2)


# the screen's levels: cos u + cos v over one cell, sorted (the threshold that inks a given share of it)
_SCREEN = np.sort((np.cos(np.linspace(0, 2 * np.pi, 256, endpoint=False))[:, None]
                   + np.cos(np.linspace(0, 2 * np.pi, 256, endpoint=False))[None, :]).ravel())


def tone_rescreen(page, piece, x0, y0, margin=48, ss=4):
    """A clean's piece (BGRA at x0, y0 on `page`, the page under it, BGR) on a screentone: its smooth grey screened
    again as that tone (AM: the grid's period, angle and phase read on the ring around it and carried in, each dot as
    big as LaMa's grey there asks); what it drew (a line, an edge) and where the ground around is no tone stay as
    LaMa drew them. -> (piece, x0, y0), the same piece when the ground is no screentone (paper, flat grey, the drawing)."""
    h, w = piece.shape[:2]
    H, W = page.shape[:2]
    X0, Y0, X1, Y1 = max(0, x0 - margin), max(0, y0 - margin), min(W, x0 + w + margin), min(H, y0 + h + margin)
    g = cv2.cvtColor(page[Y0:Y1, X0:X1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    oy, ox = y0 - Y0, x0 - X0
    hole = np.zeros(g.shape, bool)
    hole[oy:oy + h, ox:ox + w] = piece[..., 3] > 0
    if not hole.any():
        return piece, x0, y0
    # the tone around: the ring, its drawing's solid whites and blacks left out
    ring = (cv2.dilate(hole.astype(np.uint8), np.ones((2 * margin - 7, 2 * margin - 7), np.uint8)) > 0) & ~hole
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    solid = (cv2.morphologyEx((g > 235).astype(np.uint8), cv2.MORPH_OPEN, k7) | cv2.morphologyEx((g < 25).astype(np.uint8), cv2.MORPH_OPEN, k7)) > 0
    ground = ring & ~(cv2.dilate(solid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    d = 255 - g
    grid = tone_grid(d, ground.astype(np.float32))
    if grid is None:
        return piece, x0, y0
    k1, k2 = grid
    per = 1 / max(np.hypot(*k1), np.hypot(*k2))
    # each grid direction's phase, read locally (a scan is never quite regular), and how much of the ground it explains
    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]].astype(np.float32)
    sl = max(2.0, 1.5 / min(np.hypot(*k1), np.hypot(*k2)))
    gw = ground.astype(np.float32)
    nc = lambda a: cv2.GaussianBlur(a * gw, (0, 0), sl) / np.maximum(cv2.GaussianBlur(gw, (0, 0), sl), 1e-6)
    mu = nc(d); sd = np.sqrt(np.maximum(nc(d * d) - mu * mu, 1e-3))
    zs, good = [], ground.copy()
    for k in (k1, k2):
        ph = 2 * np.pi * (k[0] * yy + k[1] * xx)
        zr, zi = nc((d - mu) * np.cos(ph)), nc(-(d - mu) * np.sin(ph))
        a = np.maximum(np.hypot(zr, zi), 1e-6)
        zs += [zr / a, zi / a]; good &= a / sd > 0.18
    if good.sum() < 200:
        return piece, x0, y0
    gv = g[good]
    paper, ink = float(np.percentile(gv, 99.5)), float(np.percentile(gv, 0.5))
    if paper - ink < 40:
        return piece, x0, y0
    gf = good.astype(np.float32)
    phase = tone_spread(np.dstack(zs), gf, sl)
    tone_here = tone_spread(gf[..., None], ring.astype(np.float32), sl)[..., 0] > 0.5
    # LaMa's grey; what it drew (far off its own blur) stays, a little grown
    filled = g.copy()
    filled[hole] = cv2.cvtColor(np.ascontiguousarray(piece[..., :3]), cv2.COLOR_BGR2GRAY).astype(np.float32)[piece[..., 3] > 0]
    L = cv2.GaussianBlur(filled, (0, 0), max(1.0, 0.7 * per))
    dv = np.abs(cv2.GaussianBlur(filled, (0, 0), 1.2) - cv2.GaussianBlur(filled, (0, 0), 5))
    drawn = cv2.dilate((hole & (dv > 25)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    redo = hole & tone_here & ~drawn & (L > ink + 8) & (L < paper - 4)
    redo = cv2.morphologyEx(redo.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    if redo.sum() < 30:
        return piece, x0, y0
    # the screen, drawn finely and averaged down: inked where it's over the level that inks the grey's share
    Hs, Ws = g.shape[0] * ss, g.shape[1] * ss
    ys_, xs_ = np.mgrid[0:Hs, 0:Ws].astype(np.float32)
    ys_, xs_ = (ys_ + 0.5) / ss - 0.5, (xs_ + 0.5) / ss - 0.5
    up = lambda a: cv2.resize(a, (Ws, Hs), interpolation=cv2.INTER_LINEAR)
    s = np.zeros((Hs, Ws), np.float32)
    for i, k in enumerate((k1, k2)):
        s += np.cos(2 * np.pi * (k[0] * ys_ + k[1] * xs_) + np.arctan2(up(phase[..., 2 * i + 1]), up(phase[..., 2 * i])))
    share = np.clip((paper - L) / (paper - ink), 0, 1)
    cov = cv2.resize((s > np.interp(1 - up(share), np.linspace(0, 1, len(_SCREEN)), _SCREEN)).astype(np.float32),
                     (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA)
    # as soft as the scan: the blur that draws the ring around as it is
    best = None
    for sb in (0, 0.5, 0.7, 0.9, 1.1, 1.4, 1.8):
        r = paper - (cv2.GaussianBlur(cov, (0, 0), sb) if sb else cov) * (paper - ink)
        e = float(np.mean((r[good] - g[good]) ** 2))
        if best is None or e < best[0]:
            best = (e, r)
    out = np.clip(best[1] + 0.5, 0, 255).astype(np.uint8)
    new = piece.copy()
    sm = redo[oy:oy + h, ox:ox + w]
    new[..., :3][sm] = out[oy:oy + h, ox:ox + w][sm][:, None]
    return new, x0, y0


def redrawn_piece(page, im, ox=0, oy=0, ink=None):
    """The layer of a fragment a worker or the browser redrew (BGRA, at ox, oy on `page`, the page under it, BGR, or
    None: as it came): what it changed, Manga LaMa's pixels, its smooth grey on a screentone screened again as that
    tone (tone_rescreen), on a black and white drawing in the ground's grey levels (`ink`: (the raw, the AI mask it came
    from), lama_ink). -> (piece, x, y)."""
    ys, xs = np.nonzero(im[..., 3])
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    piece, x, y = im[y0:y1, x0:x1, :4], int(x0) + ox, int(y0) + oy
    if page is None:
        return piece, x, y
    out = tone_rescreen(page, piece, x, y)[0]
    if ink is not None and out is piece:
        out = lama_ink(ink[0], ink[1], page, piece, x, y)
    return out, x, y


def lama_tidy(before, piece, zone):
    """Manga LaMa's result on a flat ground (a white balloon, a plain box) without its faint smudges: where it differs
    from a smooth fill of the ground by a little (grey specks, a dotted streak under a big "DAMN!"), the smooth fill;
    where it differs a lot (lines or art it redrew), LaMa's. On a textured ground nothing changes. `before`: the page
    under the zone (BGR), `piece`: LaMa's layer there (BGRA), `zone`: its pixels."""
    ring = (cv2.dilate(zone.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~zone
    if ring.sum() < 50 or not zone.any():
        return piece
    rv = before[ring].astype(np.float32)
    if float(np.percentile(np.abs(rv - np.median(rv, 0)).max(1), 90)) >= 25:
        return piece  # not a flat ground
    smooth = harmonic_fill(before, zone.astype(np.uint8) * 255)
    d = np.abs(piece[..., :3].astype(np.int16) - smooth.astype(np.int16)).max(2)
    faint = zone & (d < 45)
    out = piece.copy()
    out[..., :3][faint] = smooth[faint]
    return out


def lama_start(c, img, frags, work, procs=None):
    """Manga LaMa (quality best, always: the user's rule) for many fragments at once, started in the background:
    `frags` = [(n, ink mask)], each erased from `img` (the page as it looks now). The fragments are dealt to many
    Capishot processes running at the same time, each inpainting its whole group in one call on the page saved as a
    PNG; lama_finish cuts the result back into one layer per fragment (clean/fragment_N_1), so each stays revertible
    on its own. `c` (the page's own Capishot) is not used until lama_finish: the caller may go on with it. -> handle."""
    import threading
    if not frags:
        return None
    # many small Capishots beat a few big ones: 2/3 of the cores as processes of 2 threads each (measured on SBR
    # c002 p071, 14 cores: 4 x default threads 22.6 s, 10 x 2 threads 15.7 s)
    procs = max(1, min(len(frags), int(procs or os.environ.get('CAPIKOMA_LAMA_PROCS') or max(2, (os.cpu_count() or 4) * 2 // 3))))
    # and no more than the container's memory holds (a Manga LaMa process of a full page takes ~0.9 GB: 9 of them
    # under a 6 GB limit were killed without a word)
    try:
        lim = open('/sys/fs/cgroup/memory.max').read().strip()
        if lim.isdigit():
            procs = max(1, min(procs, int(int(lim) / 1.2e9) - 1))
    except OSError:
        pass
    threads = {k: os.environ.get('CAPIKOMA_LAMA_THREADS', '2') for k in ('RAYON_NUM_THREADS', 'OMP_NUM_THREADS')}
    base_png = os.path.join(work, 'lama-base.png'); cv2.imwrite(base_png, img)
    grown = {}
    for n, ink in frags:
        g = np.zeros(ink.shape, np.uint8)
        y0, y1, x0, x1 = bbox_of(ink, 6)
        g[y0:y1, x0:x1] = cv2.dilate((ink[y0:y1, x0:x1] > 0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        grown[n] = g
    # groups of about equal area (the biggest first, each to the lightest group)
    groups = [[] for _ in range(procs)]; load = [0] * procs
    for n, _ in sorted(frags, key=lambda f: -int((grown[f[0]] > 0).sum())):
        k = load.index(min(load)); groups[k].append(n); load[k] += int((grown[n] > 0).sum())
    results, errors, removed = {}, [], set()
    # (Remove with AI is given the letters themselves, a little grown: it grows its hole over what they touch)
    inks = {n: cv2.dilate((ink > 0).astype(np.uint8) * 255, np.ones((3, 3), np.uint8)) for n, ink in frags}
    P = c.root

    def run(k, ns):
        try:
            with Capi(P, env=threads) as w:
                w.call('doc.open', path=base_png)
                if REMOVE_AI:
                    w.run('layer.select', layer=w.inspect()['layers'][0]['id'])
                    if remove_ai_run(w, [inks[n] for n in ns]):
                        out = os.path.join(work, f'lama-{k}.png'); w.call('doc.save', path=out)
                        results[k] = out; removed.add(k)
                        return
                first = True
                for n in ns:
                    for cn in cv2.findContours(grown[n], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                        if len(cn) >= 3:
                            w.run('select.lasso', points=off_edges(cn, grown[n].shape[1], grown[n].shape[0]), mode='replace' if first else 'add', antiAlias=True)
                            first = False
                base = w.inspect()['layers'][0]['id']
                w.run('layer.select', layer=base)
                w.run_long('edit.inpaintAi', output='new', quality='best', device='cpu')
                w.run('layer.setProps', layer=base, visible=False)
                out = os.path.join(work, f'lama-{k}.png'); w.call('doc.save', path=out)
                results[k] = out
        except Exception as e:  # noqa: BLE001
            errors.append(f'{type(e).__name__}: {e}')
    for k, ns in enumerate(groups):
        for n in ns:
            y0, y1, x0, x1 = bbox_of(grown[n])
            trace(stage='clean', n=n, k=1, method='lama', state='start', box=[int(x0), int(y0), int(x1 - x0), int(y1 - y0)])
    ths = [threading.Thread(target=run, args=(k, ns)) for k, ns in enumerate(groups) if ns]
    [th.start() for th in ths]
    return {'threads': ths, 'groups': groups, 'grown': grown, 'results': results, 'errors': errors, 'work': work,
            'removed': removed, 'inks': inks, 'base': base_png}


def lama_finish(c, t, img, h, log=print, bill=None):
    """lama_start's work waited for and laid in: one layer per fragment (clean/fragment_N_1). -> the page with it."""
    if h is None:
        return img
    [th.join() for th in h['threads']]
    groups, grown, results, errors, work = h['groups'], h['grown'], h['results'], h['errors'], h['work']
    if errors:
        raise CapiError('Manga LaMa: ' + '; '.join(errors))
    out_img = img.copy()
    for k, ns in enumerate(groups):
        if k not in results:
            continue
        if k in h.get('removed', ()):
            # Remove with AI redrew the page in place: each fragment's layer is what it changed around its letters
            after = rd(results[k])[..., :3]
            before = rd(h['base'])[..., :3]  # (the page it ran on: `img` may have taken other cleans since)
            for n in ns:
                got = removed_piece(before, flat_tidy(before, after, h['inks'][n]), h['inks'][n])
                name = f'fragment_{n}_1'
                if got is None:
                    log(f'{name}: Remove with AI changed nothing')
                    continue
                piece, x0, y0 = tone_rescreen(before, *got)
                png = os.path.join(work, f'{name}.png'); cv2.imwrite(png, piece)
                add_raster(c, t['clean']['id'], png, int(x0), int(y0), name)
                hh, ww = piece.shape[:2]
                a = piece[..., 3:4].astype(np.float32) / 255
                out_img[y0:y0 + hh, x0:x0 + ww] = (piece[..., :3] * a + out_img[y0:y0 + hh, x0:x0 + ww] * (1 - a)).astype(np.uint8)
                bill_compute(bill, 'redraw')
                log(f'{name}: Remove with AI')
                trace(stage='clean', n=n, k=1, method='lama', state='done', box=[int(x0), int(y0), int(ww), int(hh)])
            continue
        lay = cv2.imread(results[k], cv2.IMREAD_UNCHANGED)
        if lay is None or lay.ndim != 3 or lay.shape[2] != 4:
            raise CapiError(f'Manga LaMa: no layer saved for group {k}')
        for n in ns:
            g = grown[n]
            y0, y1, x0, x1 = bbox_of(g)
            piece = lay[y0:y1, x0:x1].copy()
            piece[..., 3] = np.minimum(piece[..., 3], g[y0:y1, x0:x1])  # only this fragment's zone
            piece = lama_tidy(img[y0:y1, x0:x1], piece, g[y0:y1, x0:x1] > 0)
            piece, x0, y0 = tone_rescreen(img, piece, int(x0), int(y0))
            y1, x1 = y0 + piece.shape[0], x0 + piece.shape[1]
            name = f'fragment_{n}_1'
            png = os.path.join(work, f'{name}.png'); cv2.imwrite(png, piece)
            add_raster(c, t['clean']['id'], png, int(x0), int(y0), name)
            a = piece[..., 3:4].astype(np.float32) / 255
            out_img[y0:y1, x0:x1] = (piece[..., :3] * a + out_img[y0:y1, x0:x1] * (1 - a)).astype(np.uint8)
            bill_compute(bill, 'redraw')
            log(f'{name}: Manga LaMa')
            trace(stage='clean', n=n, k=1, method='lama', state='done', box=[int(x0), int(y0), int(x1 - x0), int(y1 - y0)])
    return out_img


def lama_many(c, t, img, frags, work, log=print, bill=None, procs=None):
    """Manga LaMa on many fragments at once and its layers laid in (lama_start + lama_finish)."""
    return lama_finish(c, t, img, lama_start(c, img, frags, work, procs), log, bill)


# ---------------------------------------------------------------- the mask: what the page's clean erases

BALLOON_KINDS = ('bubble', 'narration', 'thought', 'sound_in_bubble', 'title', 'note')


def mask_path(project, ch, pg):
    """The page's mask (`.capikoma/mask/<ch>/<pg>.json`): what the clean erases, one entry per fragment, in raw px
    shapes the browser's editor draws and changes: {at, source: ai|hand, fragments: [{n, kind, role, text, method,
    shapes}], review: {kept: [{label, n, poly}]}, cleaned: {n: the shapes its clean layer was made from}}."""
    return os.path.join(proj_dir(project), '.capikoma', 'mask', ch, f'{pg}.json')


def load_mask(project, ch, pg):
    try:
        d = json.load(open(mask_path(project, ch, pg), encoding='utf-8'))
        return d if isinstance(d, dict) and isinstance(d.get('fragments'), list) else None
    except Exception:
        return None


def save_mask(project, ch, pg, data):
    import time
    p = mask_path(project, ch, pg); makedirs_for(p)
    data = dict(data, at=int(time.time() * 1000))
    tmp = p + f'.{os.getpid()}.tmp'
    json.dump(data, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False)
    os.replace(tmp, p); chown(p)
    return data


def flat_polys(polys):
    """Polygons as [[x, y], …] lists -> the editor's flat shapes [x0, y0, x1, y1, …] (3 points or more)."""
    return [[v for pt in pl for v in pt] for pl in polys if len(pl) >= 3]


def mask_shapes(msk, s):
    """A page-size mask -> the editor's shapes (raw px): its outline polygons."""
    return flat_polys(mask_outline(msk, s))


def mask_update(project, ch, pg, n, shapes=None, method=None, cleaned=None, drop=False):
    """One fragment of the mask file: its shapes/method set (the entry made if new), `cleaned` recorded (the shapes
    its clean layer was made from), or the entry dropped. A file is started when there is none."""
    d = load_mask(project, ch, pg) or {'source': 'hand', 'fragments': [], 'review': {'kept': []}, 'cleaned': {}}
    d.setdefault('cleaned', {})
    frs = [f for f in d['fragments'] if f.get('n') != n] if drop else d['fragments']
    if drop:
        d['cleaned'].pop(str(n), None)
    else:
        f = next((f for f in frs if f.get('n') == n), None)
        if f is None:
            f = {'n': n, 'kind': '', 'role': '', 'text': '', 'method': method or 'auto', 'shapes': []}
            frs.append(f); frs.sort(key=lambda x: x.get('n', 0))
        if shapes is not None:
            f['shapes'] = shapes
        if method:
            f['method'] = method
        if cleaned is not None:
            d['cleaned'][str(n)] = cleaned
    d['fragments'] = frs
    return save_mask(project, ch, pg, d)


def mask_rename(project, ch, pg, renames):
    """The mask's fragments follow their layers' new numbers (compact_fragments)."""
    d = load_mask(project, ch, pg)
    if not d or not renames:
        return
    mp = {}
    for old, new in renames.items():
        a, b = FRAG.match(old), FRAG.match(new)
        if a and b:
            mp[int(a.group(1))] = int(b.group(1))
    if not mp:
        return
    for f in d['fragments']:
        f['n'] = mp.get(f.get('n'), f.get('n'))
    d['cleaned'] = {str(mp.get(int(k), int(k))): v for k, v in (d.get('cleaned') or {}).items() if str(k).isdigit()}
    for k in (d.get('review') or {}).get('kept') or []:
        k['n'] = mp.get(k.get('n'), k.get('n'))
    d['fragments'].sort(key=lambda x: x.get('n', 0))
    save_mask(project, ch, pg, d)


def fragment_n(name):
    """The fragment number of a layer name `fragment_N_K`, else None."""
    m = FRAG.match(name or '')
    return int(m.group(1)) if m else None


def mask_pending(data, clean_names):
    """The fragments of a mask file still to clean: no clean layer with their number, or shapes changed since
    their clean was made (`clean_names`: the clean group's layer names)."""
    have = {int(m.group(1)) for nm in clean_names for m in [FRAG.match(nm or '')] if m}
    if MY_CLEAN in clean_names:
        # the person's own clean (uploaded): every fragment of the mask it was made over is done
        have |= {f.get('n') for f in (data or {}).get('fragments', [])}
    cleaned = (data or {}).get('cleaned') or {}
    return [f for f in (data or {}).get('fragments', []) if f.get('shapes') and (f['n'] not in have or cleaned.get(str(f['n'])) != f['shapes'])]


def edge_redrawn(im, mask, ox, oy, band=28, ground=None):
    """Manga LaMa's answer where the mask runs off the page: what it drew dark there, on a light ground, is the letter
    it saw mirrored past the edge (Capishot pads the crop by mirroring the image, not the mask: p048's H feet came
    back under FWOOSH). Those pixels take the light ground beside them, row by row. `im` the redrawn crop at (ox, oy),
    `mask` the page's. -> im."""
    H, W = mask.shape[:2]
    h, w = im.shape[:2]
    out = im.copy()
    m = mask[oy:oy + h, ox:ox + w] > 0
    if m.shape != (h, w) or not m.any():
        return im
    g = out if out.ndim == 2 else cv2.cvtColor(out[..., :3], cv2.COLOR_BGR2GRAY)
    nc = out.shape[2] if out.ndim == 3 else 0
    col = (lambda v: v[..., :3] if nc == 4 else v)  # noqa: E731 (Manga LaMa's answer comes with its alpha: the colour only)
    # (its transparent pixels are no ground: black under alpha 0 made every row look dark)
    op_ = (out[..., 3] > 0) if nc == 4 else np.ones(g.shape, bool)
    # (the ground beside the mask from the page under the answer, when given: Manga LaMa's answer is opaque only
    # inside its mask)
    if ground is not None:
        gu = ground[oy:oy + h, ox:ox + w]
        gu = gu[..., :3] if gu.ndim == 3 else gu
        if gu.shape[:2] == (h, w):
            gg = cv2.cvtColor(gu, cv2.COLOR_BGR2GRAY) if gu.ndim == 3 else gu
            src = gu if nc in (3, 4) and gu.ndim == 3 else None
        else:
            gg, src = None, None
    else:
        gg, src = None, None
    for side in ('bottom', 'top', 'right', 'left'):
        if side == 'bottom' and oy + h >= H - 3:
            rows = range(max(0, h - band), h)
        elif side == 'top' and oy <= 3:
            rows = range(0, min(h, band))
        else:
            rows = None
        if rows is not None:
            for y in rows:
                mr = m[y]
                if not mr.any():
                    continue
                gm = ~mr & (np.ones_like(mr) if gg is not None else op_[y])
                ground = (gg if gg is not None else g)[y][gm]
                if ground.size < 8 or np.median(ground) < 200:
                    continue
                fix = mr & op_[y] & (g[y] < 150)
                # (and the mask's dark pixels the answer left transparent: the raw's letter shows there, p048's corner)
                bare = (mr & ~op_[y] & (gg[y] < 150)) if (gg is not None and nc == 4) else np.zeros_like(mr)
                if fix.any() or bare.any():
                    row = col(out[y])
                    val = np.median((src[y] if src is not None else row)[gm], axis=0)
                    row[fix | bare] = val
                    if bare.any():
                        out[y][bare, 3] = 255
        if side == 'right' and ox + w >= W - 3:
            cols = range(max(0, w - band), w)
        elif side == 'left' and ox <= 3:
            cols = range(0, min(w, band))
        else:
            continue
        for x in cols:
            mc = m[:, x]
            if not mc.any():
                continue
            gm = ~mc & (np.ones_like(mc) if gg is not None else op_[:, x])
            ground = (gg if gg is not None else g)[:, x][gm]
            if ground.size < 8 or np.median(ground) < 200:
                continue
            fix = mc & op_[:, x] & (g[:, x] < 150)
            if fix.any():
                cc = col(out[:, x])
                cc[fix] = np.median((src[:, x] if src is not None else cc)[gm], axis=0)
    return out


def apply_review(masks, pieces, keep, balloon, protect):
    """Claude's verdict on the doubtful pieces taken into the masks: the pieces named in `keep` are left (not
    erased). A text on the drawing half kept is kept whole (a text cut in two is worse than one left as it is);
    a `protect`ed fragment (a balloon's or a box's lettering) never ends up empty: that verdict is ignored, the text
    must go. -> (pieces kept, fragments whose verdict was ignored)."""
    kept, ignored = 0, []
    before = [m.copy() if m is not None else None for m in masks]
    for label, n, piece, doubtful in pieces:
        if doubtful and label in keep:
            masks[n - 1][piece] = 0; kept += 1
    for n in {p[1] for p in pieces}:
        if balloon[n - 1]:
            continue
        area = {lab: int(pc.sum()) for lab, m, pc, d in pieces if m == n and d}
        if area and sum(a for lab, a in area.items() if lab in keep) * 2 >= sum(area.values()):
            masks[n - 1][:] = 0
    for n in {p[1] for p in pieces}:
        if protect[n - 1] and before[n - 1] is not None and before[n - 1].any() and not masks[n - 1].any():
            masks[n - 1] = before[n - 1]; ignored.append(n)
            kept -= sum(1 for lab, m, pc, d in pieces if m == n and d and lab in keep)
    return kept, ignored


def pending_path(project, ch, pg):
    return os.path.join(proj_dir(project), '.capikoma', 'pending', ch, f'{pg}.json')


def typed_entries(t, entries):
    """Pending entries (going on the wait now) marked `typed` when their item has a text already, in any language: the
    page was typed first, its texts over the raw's letters are the page as it is (review owes their item a clean:
    review.clean_owed)."""
    have = {fragment_n(x.get('name')) for g, v in t.items() if g.startswith('lang_') for x in v.get('children', []) if x.get('kind') == 'Type'}
    for e in entries:
        if (e.get('n') if e.get('n') is not None else fragment_n(e.get('name'))) in have:
            e['typed'] = True
    return entries


def ink_view(lang):
    """The name of a language's texts alone with their alpha, as a view's file (render_path): written beside the language's
    view while a text lies over the raw's letters, what review composes on the ground with the letters out."""
    return f'ink_{lang}'


def raw_under_text(t, lang):
    """Whether a text of `lang` has no clean of its item in the tree `t` (or none at all to tell it by)."""
    cleans = {fragment_n(x.get('name')) for x in t.get('clean', {}).get('children', [])}
    return any(fragment_n(x.get('name')) not in cleans for x in t.get(f'lang_{lang}', {}).get('children', []) if x.get('kind') == 'Type')


MY_CLEAN = 'mi_limpieza'  # the clean layer made from a clean page the person uploaded


def clean_upload_ok(project, ch, pg, path, kind):
    """Whether `path` is where a clean page the person uploads waits (api/page/clean: <pg>-<its id>-clean.png, each its
    own, in the chapter's upload folder) for the edit that lays it in."""
    d = os.path.realpath(os.path.join(proj_dir(project), '.capikoma', 'work', 'upload', ch))
    p = os.path.realpath(path)
    return os.path.dirname(p) == d and os.path.basename(p).startswith(f'{pg}-') and p.endswith(f'-{kind}')


def live_path(project, ch, pg):
    """The page as the AI has it right now (raw size, JPEG): what Capikoma shows under the boxes while it works."""
    return os.path.join(proj_dir(project), '.capikoma', 'cache', 'live', ch, f'{pg}.jpg')


def live_preview(project, ch, pg, img, what):
    """The page at this point of the work (`quick`: letters filled in quickly; `clean`: Manga LaMa's clean) for
    Capikoma to show while the AI goes on. Never fails the work."""
    try:
        H0, W0 = rd(raw_path(project, ch, pg)).shape[:2]
        p = live_path(project, ch, pg); makedirs_for(p)
        small = cv2.resize(img, (W0, H0), interpolation=cv2.INTER_AREA) if img.shape[1] != W0 else img
        tmp = p + f'.{os.getpid()}.jpg'
        cv2.imwrite(tmp, small, [cv2.IMWRITE_JPEG_QUALITY, 85]); os.replace(tmp, p); chown(p)
        trace(stage='preview', what=what)
    except Exception as e:  # noqa: BLE001
        print(f'live preview skipped: {e}', flush=True)


# An editor's retouches go every few seconds: those of one sitting are one layer, retoque_<ms of the last>_<how many saves>
# (the app counts saves by that number to know its own echo). The history keeps its own steps: Revertir doesn't care.
RETOQUE = re.compile(r'^retoque_(\d+)(?:_(\d+))?$')
RETOQUES_MAX = 8  # layers of retouches on a page, at most: past this the next joins the top one, however old


def retouch_joins(children, now_ms):
    """The clean group's top layer (children: top first), if the next retouch joins it: a retouch's, recent (BURST_GAP) or
    with too many on the page already. -> (that layer, the saves in it) or None."""
    top = (children or [None])[0]
    m = RETOQUE.match(top['name']) if top else None
    if not m:
        return None
    many = sum(1 for x in children if RETOQUE.match(x['name'])) >= RETOQUES_MAX
    if not many and now_ms - int(m.group(1)) > BURST_GAP * 1000:
        return None
    return top, int(m.group(2) or 1)


def my_clean_layer(c, t, img, path, work, log=print, add=False, before=None, own=False):
    """A clean page the person made elsewhere, laid in the clean group as MY_CLEAN: only what differs from the page
    as it is now (base + clean), so the base stays sharp under it and a new upload replaces the old one. A page that
    differs almost everywhere (another scan, another size) goes in whole. `before`: the editor's view before the
    person's retouches (both lossless, from the same pixels): only what differs from it goes in, exactly. `own`: a
    generated square (Relleno generativo), a layer of its own, the next retouches don't join it. -> the page with it."""
    H, W = img.shape[:2]
    up = cv2.imread(path, cv2.IMREAD_COLOR)
    if up is None:
        raise SystemExit('the uploaded clean is not an image')
    if up.shape[:2] != (H, W):
        up = cv2.resize(up, (W, H), interpolation=cv2.INTER_LANCZOS4 if up.shape[1] < W else cv2.INTER_AREA)
    # `add`: the editor's retouches (lossless, against the page it showed): a layer of their own, the faint touches too
    # (a light residue whitened); else a clean made elsewhere, which replaces the last one
    now_ms = int(time.time() * 1000)
    joins = retouch_joins(t.get('clean', {}).get('children', []), now_ms) if add and not own else None
    name = f'retoque_{now_ms}_1_gen' if own else f'retoque_{now_ms}_{joins[1] + 1}' if joins else f'retoque_{now_ms}' if add else MY_CLEAN
    if not add:
        for old in [x for x in t.get('clean', {}).get('children', []) if x['name'] == MY_CLEAN]:
            c.run('layer.select', layer=old['id']); c.run('layer.delete')
    ref = cv2.imread(before, cv2.IMREAD_COLOR) if before else None
    if ref is not None and ref.shape[:2] != (H, W):
        # (retouches sent before the page changed size: both from the same pixels, so measured there and scaled with it)
        ref = cv2.resize(ref, (W, H), interpolation=cv2.INTER_NEAREST)
        up = cv2.resize(cv2.imread(path, cv2.IMREAD_COLOR), (W, H), interpolation=cv2.INTER_NEAREST)
    if ref is not None:
        # the pixels the person touched, a stroke of one pixel too (the editor's own view under them was a compressed
        # picture: compared with the page here, its noise would come in all over)
        if ref.shape[:2] != (H, W):
            ref = cv2.resize(ref, (W, H), interpolation=cv2.INTER_NEAREST)
        diff = (cv2.absdiff(up, ref).max(axis=2) > 2).astype(np.uint8)
    else:
        diff = (cv2.absdiff(up, img).max(axis=2) > (12 if add else 28)).astype(np.uint8)
        # compression noise and resampled edges out, the letters' rims in
        diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        diff = cv2.dilate(diff, np.ones((5, 5), np.uint8))
    whole = diff.mean() > 0.5 and not add
    if whole:
        diff[:] = 1
    bb = bbox_of(diff)
    if bb is None:
        log('the uploaded clean is the same as the page: nothing to lay in')
        return img
    y0, y1, x0, x1 = bb
    lay = np.dstack([up[y0:y1, x0:x1], diff[y0:y1, x0:x1] * 255])
    png = os.path.join(work, f'{name}.png'); cv2.imwrite(png, lay)
    lid = add_raster(c, tree(c)['clean']['id'], png, int(x0), int(y0), name)
    if joins:
        c.run('layer.select', layer=lid)
        merged = c.run('layer.mergeDown')
        c.run('layer.setProps', layer=(merged or {}).get('layer') or tree(c)['clean']['children'][0]['id'], name=name)
    log(f'{name}: {"retouches" if add else "the uploaded clean"} laid in ({"whole page" if whole else f"{diff.mean() * 100:.1f}% of the page changed"})')
    out = img.copy(); m = diff > 0
    out[m] = up[m]
    return out


def redraw_dir(project, ch, pg):
    """Where the browser's redrawn fragments of a page wait (`<name>.png`) until an edit takes them."""
    return os.path.join(proj_dir(project), '.capikoma', 'work', 'redraw', ch, pg)


def lama_log_path(project, ch, pg):
    """<work>/.capikoma/lama/<ch>/<pg>.json: the page's last Manga LaMa results that went into its PSD."""
    return os.path.join(proj_dir(project), '.capikoma', 'lama', ch, f'{pg}.json')


LAMA_LOG = 30  # results kept per page
LAMA_EMPTY_TRIES = 2  # how many times a fragment may come back with nothing in it before it leaves the wait


def lama_logged(project, ch, pg, name, box, device=None, empty=False):
    """A Manga LaMa result put in the PSD, noted ({name, fragment, at (ms), box [x, y, w, h] PSD px, done, and device:
    directml, wgpu or cpu when a GPU worker said where it ran}): the agent API says the last ones (an agent saw
    waiting_lama empty and could not tell a result had come)."""
    p = lama_log_path(project, ch, pg)
    try:
        got = json.load(open(p, encoding='utf-8'))
    except Exception:  # noqa: BLE001 (none yet)
        got = []
    got = [x for x in got if x.get('name') != name][-(LAMA_LOG - 1):]
    got.append({'name': name, 'fragment': fragment_n(name), 'at': int(time.time() * 1000), 'box': [int(v) for v in box], 'done': True})
    if device:
        got[-1]['device'] = device
    if empty:
        got[-1]['empty'] = True
    makedirs_for(p)
    tmp = p + f'.{os.getpid()}.tmp'
    json.dump(got, open(tmp, 'w', encoding='utf-8'))
    os.replace(tmp, p); chown(p)


def pending_update(project, ch, pg, add=(), drop=(), clear=False):
    """The fragments waiting for Manga LaMa in the browser: `add` entries (by name), `drop` names, or `clear` them
    all. A redraw the browser already sent for a name that changes here is of the old polygons: it goes too."""
    p = pending_path(project, ch, pg)
    try:
        cur = [] if clear else json.load(open(p, encoding='utf-8'))
    except Exception:
        cur = []
    names = {a['name'] for a in add} | set(drop)
    had = cur
    cur = [x for x in cur if x['name'] not in names] + list(add)
    # (only when it changes: a redraw older than this file is one to do again, and any edit on the page sent a fragment that
    # had arrived, waiting for the others, back to the GPU)
    if cur and (clear or cur != had or not os.path.exists(p)):
        makedirs_for(p)
        tmp = p + f'.{os.getpid()}.tmp'
        json.dump(cur, open(tmp, 'w', encoding='utf-8'))
        os.replace(tmp, p); chown(p)
    elif not cur and os.path.exists(p):
        os.remove(p)
    d = redraw_dir(project, ch, pg)
    if os.path.isdir(d):
        for f in os.listdir(d):
            if clear or f[:-4] in names:
                try: os.remove(os.path.join(d, f))
                except OSError: pass
    return cur


# ---------------------------------------------------------------- AI masks: what Manga LaMa removes, made and approved
# by the agent. Manga LaMa removes exactly a mask the agent made and looked at (ai_mask), queued when it says so
# (ai_remove): one clean layer per mask, redrawn on a GPU worker of the team (browser or PC, never here) with
# Capishot's Remove tool. Kept per page, small (the mask's own crop, PSD px), with who made it.

AIMASK_MODES = ('new', 'add', 'subtract')
AIMASK_KEEP = 60  # masks kept per page (the oldest drafts go first)
AIMASK_ID = re.compile(r'^m\d{1,6}$')


def aimask_path(project, ch, pg):
    """`.capikoma/aimask/<ch>/<pg>.json`: {next, masks: {id: {id, by, at, source, n, state (draft | queued), name
    (the clean layer it is queued as), x, y, w, h (its crop, PSD px), size [W, H] (the PSD's), px, box (raw px)}}};
    each mask's pixels beside it, `<pg>/<id>.png` (its crop)."""
    return os.path.join(proj_dir(project), '.capikoma', 'aimask', ch, f'{pg}.json')


SEE_THROUGH_SOURCE = 'see-through letters'  # (an AI mask flow.see_through_mask made: a see-through balloon's letters)


def letters_taken_out(project, ch, pg, img):
    """The page as it looks now (PSD px, BGR or grey) with the raw's letters out of every item that still shows them, as
    on a clean one: what lettering lays a text out on, so it comes out the same over a page never cleaned (flow.letters_out; never saved). -> a copy, or `img`."""
    import flow
    raw = raw_image(raw_path(project, ch, pg))
    k = img.shape[1] / raw.shape[1]
    base_view = cv2.imread(render_path(project, 'raw', ch, pg))
    base_view = raw if base_view is None or k == 1 else base_view
    if base_view.shape[:2] != img.shape[:2]:
        base_view = cv2.resize(raw, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
    bgr = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    items = [it for it in detect_page(project, ch, pg, log=lambda *a: None)['items'] if flow.letters_intact(base_view, bgr, it, k)]
    if not items:
        return img
    out = flow.letters_out(bgr, raw, items, k)
    return out if img.ndim == 3 else cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)


def waiting_letters_white(project, ch, pg, gray):
    """A page (PSD px, grey or BGR) with the letters of a see-through balloon waiting for Manga LaMa (their AI mask, a
    draft or queued, SEE_THROUGH_SOURCE) white, and the inside of their balloon or box (the mask's `room`): it is the balloon's room
    already, for the flood that finds it (it stopped at the raw's letters and at the translucent grey, and a
    see-through caption's Spanish ran across the page on one line). -> a copy, or `gray`."""
    out = gray
    for mid, m in (load_aimasks(project, ch, pg).get('masks') or {}).items():
        # (drafts too: page_auto letters before its queued masks are marked)
        if m.get('state') not in ('draft', 'queued') or m.get('source') != SEE_THROUGH_SOURCE:
            continue
        try:
            _, am = aimask_load(project, ch, pg, mid)
        except ValueError:
            continue
        if am.shape != gray.shape[:2]:
            continue
        out = out.copy() if out is gray else out
        out[am > 0] = 255
        # (and the balloon's or box's inside: its translucent grey is no light region to the flood, a fill made it one)
        room = m.get('room') or {}
        k = int(room.get('s') or 1)
        if room.get('ellipse'):
            e = room['ellipse']
            cv2.ellipse(out, (int(e[0] * k), int(e[1] * k)), (int(e[2] * k), int(e[3] * k)), float(e[4]), 0, 360, 255, -1)
        elif room.get('box'):
            x0, y0, x1, y1 = [int(v * k) for v in room['box']]
            out[y0:y1, x0:x1] = 255
    return out


def aimask_png(project, ch, pg, mid):
    if not AIMASK_ID.match(str(mid)):
        raise ValueError(f'no AI mask {mid!r} (ids are m1, m2...)')
    return os.path.join(proj_dir(project), '.capikoma', 'aimask', ch, pg, f'{mid}.png')


def load_aimasks(project, ch, pg):
    try:
        d = json.load(open(aimask_path(project, ch, pg), encoding='utf-8'))
        if isinstance(d, dict) and isinstance(d.get('masks'), dict):
            return d
    except Exception:  # noqa: BLE001 (none yet)
        pass
    return {'next': 1, 'masks': {}}


def save_aimasks(project, ch, pg, d):
    p = aimask_path(project, ch, pg); makedirs_for(p)
    tmp = p + f'.{os.getpid()}.tmp'
    json.dump(d, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False)
    os.replace(tmp, p); chown(p)


def aimask_load(project, ch, pg, mid):
    """A page's AI mask -> (its record, the mask: uint8 0/255 at the PSD's size)."""
    meta = load_aimasks(project, ch, pg)['masks'].get(str(mid))
    crop = cv2.imread(aimask_png(project, ch, pg, mid), cv2.IMREAD_GRAYSCALE) if meta else None
    if meta is None or crop is None:
        raise ValueError(f'no AI mask {mid} on this page (ai_mask makes one)')
    W, H = meta['size']
    m = np.zeros((H, W), np.uint8)
    x, y = meta['x'], meta['y']
    m[y:y + crop.shape[0], x:x + crop.shape[1]] = (crop > 127).astype(np.uint8) * 255
    return meta, m


def aimask_record(mask, s, mid, by, source, n=None):
    """A mask's record (without its file): its crop, size and box in raw px. -> dict, or None when it is empty."""
    bb = bbox_of(mask)
    if bb is None:
        return None
    y0, y1, x0, x1 = bb
    H, W = mask.shape[:2]
    return {'id': mid, 'by': str(by or '')[:60], 'at': int(time.time() * 1000), 'source': source, 'n': int(n) if n else None,
            'state': 'draft', 'x': int(x0), 'y': int(y0), 'w': int(x1 - x0), 'h': int(y1 - y0), 'size': [int(W), int(H)],
            'px': int(round(int((mask > 0).sum()) / (s * s))), 'box': [int(x0 // s), int(y0 // s), int(-(-x1 // s)), int(-(-y1 // s))]}


def aimask_same(project, ch, pg, a, b):
    """Whether two AI masks of the page are the same pixels at the same place."""
    d = load_aimasks(project, ch, pg)['masks']
    ma, mb = d.get(a), d.get(b)
    if not ma or not mb or any(ma.get(k) != mb.get(k) for k in ('x', 'y', 'w', 'h')):
        return False
    ia, ib = cv2.imread(aimask_png(project, ch, pg, a), cv2.IMREAD_GRAYSCALE), cv2.imread(aimask_png(project, ch, pg, b), cv2.IMREAD_GRAYSCALE)
    return ia is not None and ib is not None and ia.shape == ib.shape and not np.any(ia != ib)


def aimask_save(project, ch, pg, mask, s, by, source, n=None):
    """A new AI mask of the page (uint8, PSD size): its crop on disk and its record. -> the record."""
    d = load_aimasks(project, ch, pg)
    mid = f"m{int(d.get('next') or 1)}"
    meta = aimask_record(mask, s, mid, by, source, n)
    if meta is None:
        raise ValueError('the mask is empty: nothing to remove')
    p = aimask_png(project, ch, pg, mid); makedirs_for(p)
    cv2.imwrite(p, ((mask[meta['y']:meta['y'] + meta['h'], meta['x']:meta['x'] + meta['w']] > 0) * 255).astype(np.uint8)); chown(p)
    d['next'] = int(d.get('next') or 1) + 1
    d['masks'][mid] = meta
    # (the oldest drafts go past AIMASK_KEEP; a queued one stays while its clean may come, a held one while it waits for its look)
    for old in sorted((k for k, v in d['masks'].items() if v.get('state') == 'draft' and not v.get('held') and k != mid), key=lambda k: d['masks'][k]['at'])[:max(0, len(d['masks']) - AIMASK_KEEP)]:
        d['masks'].pop(old, None)
        try: os.remove(aimask_png(project, ch, pg, old))
        except OSError: pass
    save_aimasks(project, ch, pg, d)
    return meta


def aimask_delete(project, ch, pg, mid):
    """An AI mask thrown away (ai_mask {"mask": "m2", "delete": true}): its record and picture gone, off the wait when it was queued
    and not taken yet (one that ran: undo takes its clean back). -> words."""
    import fcntl
    p = aimask_path(project, ch, pg); makedirs_for(p)
    with open(p + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        d = load_aimasks(project, ch, pg)
        meta = d['masks'].get(str(mid))
        if meta is None:
            raise ValueError(f"no AI mask {mid} on this page (masks: {', '.join(sorted(d['masks'])) or 'none'})")
        off = ''
        if meta.get('state') != 'draft':
            # (still waiting: off the wait, nothing of it reaches the page; bench p1's Opus queued three by mistake and could only watch them land)
            pp = pending_path(project, ch, pg)
            try:
                wait = json.load(open(pp, encoding='utf-8'))
            except (OSError, ValueError):
                wait = []
            left = [e for e in wait if e.get('mask') != str(mid)]
            if len(left) == len(wait):
                # (it ran: only its record goes, its clean stays on the page; Fire Punch c003 p106's m4 could never be
                # thrown away)
                d['masks'].pop(str(mid))
                save_aimasks(project, ch, pg, d)
                try: os.remove(aimask_png(project, ch, pg, mid))
                except OSError: pass
                return (f"mask {mid} had run already: its record deleted, its clean stays on the page (undo {{\"what\":\"clean\"}} takes "
                        "that clean back)")
            tmp = pp + f'.{os.getpid()}.tmp'
            json.dump(left, open(tmp, 'w', encoding='utf-8'))
            os.replace(tmp, pp); chown(pp)
            off = ' off the wait for Manga LaMa and'
        d['masks'].pop(str(mid))
        save_aimasks(project, ch, pg, d)
    try: os.remove(aimask_png(project, ch, pg, mid))
    except OSError: pass
    return f'mask {mid}{off} deleted: it will not run'


AIMASK_WIDE_PX = 30000  # aimask_too_wide: this much of a mask away from all the page's letters


def aimask_too_wide(project, ch, pg, mid, boxes):
    """An agent queueing a mask far past the page's lettering (`boxes`, its items' letters, raw px): Manga LaMa would redraw that much of
    the drawing, and it only shows once it has landed (bench p1's Opus: 322k px of hair and sky by mistake). -> the refusal, or None."""
    d = load_aimasks(project, ch, pg)['masks'].get(mid)
    if not d or int(d.get('px') or 0) < AIMASK_WIDE_PX or d.get('land'):
        return None
    _, m = aimask_load(project, ch, pg, mid)
    off = m > 0
    # (its record's own PSD px for raw px)
    k = d['w'] / max(1, d['box'][2] - d['box'][0])
    for x0, y0, x1, y1 in boxes:
        off[max(0, int(y0 * k) - 20):int(y1 * k) + 20, max(0, int(x0 * k) - 20):int(x1 * k) + 20] = False
    # (what the text model saw as letters is letters too, an item or not: a sound detect listed no item for, the S of
    # Fire Punch c002 p082's SNAP, was refused until forced)
    try:
        import textmask
        got = textmask.load(proj_dir(project), ch, pg, raw_path(project, ch, pg))
        if got is not None and off.any():
            x0, y0, x1, y1 = [int(v) for v in d['box']]
            lab = got.labels[max(0, y0):y1, max(0, x0):x1]
            if lab.size:
                seen = cv2.resize((lab > 0).astype(np.uint8), (off.shape[1], off.shape[0]), interpolation=cv2.INTER_NEAREST)
                off &= ~(cv2.dilate(seen, np.ones((41, 41), np.uint8)) > 0)
    except Exception:  # noqa: BLE001 (no text mask of this raw: the items' boxes alone, as before)
        pass
    px = int(off.sum())
    if px < AIMASK_WIDE_PX:
        return None
    return (f'not queued: {px} px of {mid} lie away from the page\'s letters: Manga LaMa would redraw all that drawing. A tighter mask: ai_mask {{"n":…,"from":"letters"}}, or '
            f'ai_mask {{"mask":"{mid}","delete":true}} to drop it; ai_remove means "run Manga LaMa on it", not "delete the mask". If you did mean all of it: ai_remove {{"mask":"{mid}","force":true}}')


DEEP_OF, DEEP_PX = 2.0, 12  # a mask's holes deeper than this many times the letters' strokes' (and these px): Manga LaMa fills them flat


def hole_depth(m):
    """How far into a mask (bool) its pixels lie from the nearest pixel outside it, px (its 99th percentile): a letter's stroke's half width,
    a painted box's half side. 0 for an empty one."""
    m = np.asarray(m).astype(bool)
    if not m.any():
        return 0.0
    dt = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    return float(np.percentile(dt[m], 99))


def too_deep(mask_depth, letters_depth):
    """Whether a mask's holes run far deeper than its letters' strokes (hole_depth, both raw px)."""
    return bool(letters_depth and mask_depth > DEEP_OF * letters_depth + DEEP_PX)


def raw_enlarged(project, ch, pg):
    """How many times the raw was enlarged from a smaller image with pixel blocks (the server's real size, cached beside
    the page by rawsize.rs: una obra de prueba 3.28), or None when it wasn't or isn't known yet."""
    try:
        found = json.load(open(os.path.join(proj_dir(project), '.capikoma', 'realsize', ch, f'{pg}.json'), encoding='utf-8')).get('found') or {}
    except (OSError, ValueError, AttributeError):
        return None
    f = float(found.get('factor') or 0)
    return f if f >= ENLARGED_MIN else None


ENLARGED_MIN = 1.5  # raw_enlarged: an enlargement under this leaves no halo of blocks worth a wider mask


def aimask_too_deep(project, ch, pg, mid, raw):
    """An agent's own painted mask (not the letters' from the model's pieces, nor Capikoma's letters: ai_mask from
    "letters", which review and the refusal itself propose, was refused by its own rule, una obra de prueba p003) whose holes run
    far deeper than its letters' strokes: Manga LaMa fills a hole that deep flat (Opus's p001: boxes painted over "THOK",
    113 px deep where its strokes are 30, came out a white smear over the screentone and the grass). Never on an enlarged
    raw: there the letters' halo of blocks is part of them, a mask of the letters alone left it and Manga LaMa drew
    letters again from it, and a rectangle per paragraph is what cleaned (una obra de prueba p003, p011, p012). `raw`: the raw,
    raw px. -> the refusal, or None."""
    import sfxfit
    d = load_aimasks(project, ch, pg)['masks'].get(mid)
    if not d or d.get('land') or str(d.get('source') or '') in ('pieces', 'letters', SEE_THROUGH_SOURCE) or raw_enlarged(project, ch, pg):
        return None
    _, m = aimask_load(project, ch, pg, mid)
    H, W = raw.shape[:2]
    if m.shape != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
    box = d['box']
    got = sfxfit.letters_mask(raw, box)
    if not got:
        return None
    lm, (ax, ay), _ = got
    ink = np.zeros((H, W), bool)
    ink[ay:ay + lm.shape[0], ax:ax + lm.shape[1]] = lm > 0
    x0, y0, x1, y1 = [int(v) for v in box]
    deep, strokes = hole_depth(m[y0:y1, x0:x1] > 127), hole_depth(ink[y0:y1, x0:x1])
    if not too_deep(deep, strokes):
        return None
    return (f'not queued: {mid} makes holes {deep:.0f} px deep where its letters\' strokes are {strokes:.0f}: Manga LaMa fills a hole that deep flat, '
            f'a white smear over the screentone. A mask of the letters: ai_mask {{"n":…,"from":"letters","grow":2}}, then ai_remove it; if you did mean '
            f'all of it: ai_remove {{"mask":"{mid}","force":true}}')


def aimask_land_png(project, ch, pg, mid):
    """Where a mask's `land` is kept, beside it: what of Manga LaMa's result lands (a see-through balloon's letters)."""
    return aimask_png(project, ch, pg, mid)[:-4] + '.land.png'


def aimask_land_save(project, ch, pg, meta, land, veil=None):
    """What lands of Manga LaMa's result on a see-through mask (page size), kept beside it, and the white over the drawing there
    (flow.veil_of, page px) when known: Manga LaMa gets the crop with it taken off (the pending entry's `veil`), and veil_on puts it back."""
    p = aimask_land_png(project, ch, pg, meta['id'])
    cv2.imwrite(p, land[meta['y']:meta['y'] + meta['h'], meta['x']:meta['x'] + meta['w']]); chown(p)
    aimask_mark(project, ch, pg, meta['id'], land=True, veil=veil)
    meta['land'] = True
    meta['veil'] = veil


def veil_scaled(v, k):
    """A veil's place on a page k times the size."""
    if not v:
        return v
    if v.get('box'):
        return {**v, 'box': [round(x * k) for x in v['box']]}
    cx, cy, rx, ry, ang = v['ellipse']
    return {**v, 'ellipse': [cx * k, cy * k, rx * k, ry * k, ang], 'in': v['in'] * k}


def veil_area(v, H, W, ox=0, oy=0):
    """The inside of a veil on a crop of H x W at (ox, oy): -> bool mask."""
    m = np.zeros((H, W), np.uint8)
    if v.get('box'):
        x0, y0, x1, y1 = v['box']
        m[max(0, y0 - oy):max(0, y1 + 1 - oy), max(0, x0 - ox):max(0, x1 + 1 - ox)] = 1
    else:
        cx, cy, rx, ry, ang = v['ellipse']
        cv2.ellipse(m, (int(round(cx - ox)), int(round(cy - oy))), (max(1, int(rx - v['in'])), max(1, int(ry - v['in']))), ang, 0, 360, 1, -1)
    return m > 0


def veil_on(im, v, ox, oy):
    """A redrawn crop (BGR or BGRA) worked with the veil off, the white put back over the drawing inside its place."""
    out = im.copy()
    at = veil_area(v, *im.shape[:2], ox, oy)
    out[..., :3][at] = np.clip(v['a'] + v['b'] * im[..., :3][at].astype(np.float32), 0, 255).astype(np.uint8)
    return out


SEAM_BAND = 2  # px: the edge of what lands, where Manga LaMa's result isn't trusted
SEAM_MAX = 12.0  # grey levels: past this across the seam it's a line of the drawing, not the two grounds apart


def seam_matched(im, under, land):
    """A redrawn crop (BGR, float32) joined to the page `under` it along the edge of `land` (bool). The result's last SEAM_BAND px
    are dropped and filled across (p2's see-through boxes: a dark line along each letter's mask, a brick pattern over the box); the
    step between the result and the page, read across that band where the ground is plain (a line of the drawing isn't the two
    grounds apart), is spread over what lands as a membrane, so nothing shows where it ends. -> the crop."""
    if not land.any():
        return im
    ys, xs = np.nonzero(land)
    y0, y1, x0, x1 = max(0, ys.min() - 8), ys.max() + 9, max(0, xs.min() - 8), xs.max() + 9
    m8 = land[y0:y1, x0:x1].astype(np.uint8)
    kb = np.ones((2 * SEAM_BAND + 1, 2 * SEAM_BAND + 1), np.uint8)
    inner = cv2.erode(m8, kb, borderValue=0) > 0
    out8 = cv2.dilate(m8, np.ones((3, 3), np.uint8)) == 0
    u_, r_ = under[y0:y1, x0:x1].astype(np.float32), im[y0:y1, x0:x1].copy()
    # (each pixel of the inner edge against the page's nearest pixel past the band)
    zero = (~out8).astype(np.uint8)
    _, lab = cv2.distanceTransformWithLabels(zero, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    pos = np.zeros((int(lab.max()) + 1, 2), np.int32)
    pos[lab[zero == 0]] = np.argwhere(zero == 0)
    edge = inner & ~(cv2.erode(inner.astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=0) > 0)
    d = np.zeros(r_.shape, np.float32)
    known = np.zeros(m8.shape, bool)
    if edge.any():
        ey, ex = np.nonzero(edge)
        ny, nx = pos[lab[ey, ex]].T
        dd = u_[ny, nx] - r_[ey, ex]
        g = cv2.morphologyEx(cv2.cvtColor(under[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
        ok = (np.abs(dd).max(1) <= SEAM_MAX) & (g[ny, nx] <= SEAM_MAX)
        d[ey[ok], ex[ok]] = dd[ok]
        known[ey[ok], ex[ok]] = True
    if known.any():
        # (only what's read, and no pull to zero from outside: all else is solved)
        r_ = r_ + np.where(inner[..., None], _harmonic(d, ~known), 0)
    # (the band itself: from what lands, as moved, to the page past it)
    r_[m8 == 0] = u_[m8 == 0]
    fill = (m8 > 0) & ~inner
    r_ = _harmonic(r_, fill)
    res = im.copy()
    res[y0:y1, x0:x1][m8 > 0] = r_[m8 > 0]
    return res


def aimask_landed(project, ch, pg, name, im, ox, oy, feather=2.0, under=None):
    """A redrawn layer (BGRA crop at ox, oy) of the clean `name`: when its mask keeps a `land`, only that takes Manga LaMa's
    pixels, feathered; the raw stays elsewhere, with the drawing it really has. `under`: the page under it (BGR): a known veil's result
    is joined to it (seam_matched). A mask without one lands whole."""
    d = load_aimasks(project, ch, pg)['masks']
    m = next((r for r in d.values() if r.get('name') == name and r.get('land')), None)
    land = cv2.imread(aimask_land_png(project, ch, pg, m['id']), cv2.IMREAD_GRAYSCALE) if m else None
    if land is None:
        return im
    if m.get('veil'):
        # (all of it is its result: a worker marks what came out as it went in as untouched, and the letters taken off the white read
        # black both ways, a stroke it drew black over them stayed the raw's letter)
        im, feather = veil_on(im, m['veil'], ox, oy), 0.8
        im[..., 3] = 255
    H, W = im.shape[:2]
    a = np.zeros((H, W), np.uint8)
    x0, y0 = int(m['x']) - ox, int(m['y']) - oy
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + land.shape[1]), min(H, y0 + land.shape[0])
    if xb <= xa or yb <= ya:
        return im
    a[ya:yb, xa:xb] = land[ya - y0:yb - y0, xa - x0:xb - x0]
    if m.get('veil') and under is not None:
        im = im.copy()
        im[..., :3] = np.clip(seam_matched(im[..., :3].astype(np.float32), under[oy:oy + H, ox:ox + W], a > 0) + .5, 0, 255).astype(np.uint8)
    a = cv2.GaussianBlur(a, (0, 0), feather)
    out = im.copy()
    out[..., 3] = (out[..., 3].astype(np.float32) * (a.astype(np.float32) / 255)).astype(np.uint8)
    return out


def aimask_mark(project, ch, pg, mid, **kw):
    """A mask's record changed (state queued, the clean's name)."""
    d = load_aimasks(project, ch, pg)
    if str(mid) in d['masks']:
        d['masks'][str(mid)].update(kw)
        save_aimasks(project, ch, pg, d)


def aimask_combine(cur, add, mode='new'):
    """A mask edit: `new` (`add` alone), `add` (both), `subtract` (`cur` less `add`). uint8 0/255."""
    if mode not in AIMASK_MODES:
        raise ValueError(f'mode is one of {", ".join(AIMASK_MODES)}')
    a = add > 0
    if mode == 'new' or cur is None:
        if mode == 'subtract':
            raise ValueError('subtract needs a mask to subtract from (mask: its id)')
        return a.astype(np.uint8) * 255
    c_ = cur > 0
    return ((c_ | a) if mode == 'add' else (c_ & ~a)).astype(np.uint8) * 255


def aimask_paint(shape, s, shapes=(), strokes=()):
    """What an agent paints (raw px) as a page mask (PSD px, `shape`): shapes filled (rectangles [x0,y0,x1,y1],
    polygons [x,y,x,y,...] or [[x,y],...]), strokes [{points: [[x,y],...], size}] as round brush strokes of that
    width (default 12 raw px). -> uint8 0/255."""
    m = zone_mask([[v for pt in sh for v in pt] if sh and isinstance(sh[0], (list, tuple)) else sh for sh in shapes or []], s, shape) if shapes else np.zeros(shape, np.uint8)
    for st in strokes or []:
        pts = st.get('points') if isinstance(st, dict) else st
        if not pts:
            continue
        r = max(1, int(round(float((st.get('size') if isinstance(st, dict) else None) or 12) * s / 2)))
        p = [(int(round(float(q[0]) * s)), int(round(float(q[1]) * s))) for q in pts]
        for a, b in zip(p, p[1:] or p):
            cv2.line(m, a, b, 255, 2 * r + 1)
        for q in p:
            cv2.circle(m, q, r, 255, -1)
    return m


def aimask_brush(ink, s=1, keep=None, grow=3):
    """A mask for Manga LaMa the way a letterer paints one: the letters (`ink`, PSD px) under one solid brush stroke,
    their gaps, small holes and halo in it, and whatever line they lie on (a panel border a SFX crosses: Manga LaMa
    draws it again from both sides; a mask cut along the border left the letter's tip there, a bump). The brush is
    half a stroke wider than the letters, `grow` raw px at least; `keep` (outlines kept) stays out. -> uint8 0/255."""
    m = (ink > 0).astype(np.uint8)
    if not m.any():
        return m
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    sw = max(2.0 * float(np.percentile(dt[dt > 0], 90)), 2.0 * s)  # (the letters' stroke width)
    r = max(int(round(float(grow) * s)), int(round(0.5 * sw)))
    b = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    k = max(3, int(round(1.5 * sw))) | 1
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    # (a letter's counter, a gap closed on all sides: in; a ring of letters around a drawing keeps the drawing)
    cnts, hier = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for i, cn in enumerate(cnts):
        if hier is not None and hier[0][i][3] >= 0 and cv2.contourArea(cn) < 25 * sw * sw:
            cv2.drawContours(b, [cn], -1, 1, -1)
    if keep is not None:
        b &= 1 - (keep > 0).astype(np.uint8)
    return b * 255


def item_letters_only(ink, box, lh, img=None):
    """An item's letters among the ink found around them (`box` its letters' box, `lh` their height, PSD px): the
    pieces mostly inside the box and no taller than a letter or two, on the letters' own ground (`img`: around each
    piece, as around them all). The drawing beside them is none: CMP2's SPLASH took the hair's drawn white splash
    under it. -> the ink kept, uint8."""
    m = (ink > 0).astype(np.uint8)
    # (a solid dark block joined to them, the hair a letter touches, is no letter: what survives an opening wider than
    # a letter's stroke goes, as review's leftovers)
    kw = int(max(5, 0.5 * lh)) | 1
    blocks = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((kw, kw), np.uint8))
    m &= 1 - (cv2.dilate(blocks, np.ones((5, 5), np.uint8)) > 0).astype(np.uint8)
    n_, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n_ <= 1:
        return m
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    inside = np.zeros(m.shape, np.uint8)
    inside[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 1
    share = np.bincount(lab[inside > 0], minlength=n_) / np.maximum(1, st[:, cv2.CC_STAT_AREA])
    ok = (share >= 0.6) & (st[:, cv2.CC_STAT_HEIGHT] <= 1.8 * lh)
    ok[0] = False
    m = ok[lab].astype(np.uint8) * m
    if img is not None and m.any():
        # (on the letters' light ground, ink where the drawing around is mostly dark is the drawing: the black hair
        # with white shapes drawn on it, joined to SPLASH's H; letters' outlines leave their ground light around)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        ring = (cv2.dilate(m, np.ones((9, 9), np.uint8)) > 0) & (m == 0)
        if ring.sum() > 20 and float(np.median(g[ring])) > 160:
            w = int(max(7, 0.6 * lh)) | 1
            dens = cv2.boxFilter((g < 100).astype(np.float32), -1, (w, w))
            m = m * (dens <= 0.55).astype(np.uint8)
    return m


def aimask_letters(img, zone, s=1, keep=None, grow=3, mode='auto', only=None):
    """The letters Capikoma's code finds in `zone` (page mask), as Manga LaMa's mask: lettering_mask under a solid
    brush (aimask_brush: gaps, rim, halo and a border they cross go with them), never over `keep` (outlines to
    keep). `only`: (box, letter height), PSD px: an item's letters alone (item_letters_only), the mask kept within
    its box. -> uint8 0/255."""
    z = (zone > 0).astype(np.uint8)
    ink = lettering_mask(img, z, s, keep, mode)
    if only is not None:
        ink = item_letters_only(ink, *only, img=img)
    if not ink.any():
        return np.zeros(zone.shape[:2], np.uint8)
    # a letter lying along a panel border: the border's own width stays out, the part thicker than it (the letter
    # merged into the line) comes in (the tip of a SFX's S on the border was left, a bump after Manga LaMa)
    band = (lettering_mask(img, z, s, keep, mode, rules=False) > 0) & ~(ink > 0)
    if band.any():
        b8 = band.astype(np.uint8)
        dt = cv2.distanceTransform(b8, cv2.DIST_L2, 3)
        t = 2.0 * float(np.median(dt[dt > 0]))  # (the border's width: most of what was left out)
        k = int(round(t)) + 2 * s + 1
        thick = cv2.morphologyEx(b8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        near = cv2.dilate((ink > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        ink = ((ink > 0) | ((thick & near) > 0)).astype(np.uint8)
    m = aimask_brush(ink, s, keep, grow)
    # a border the letters cut (their white rim through the line): that stretch of it in the mask too, so Manga LaMa
    # draws the line on through it (left out, the line stayed broken where the letter had been)
    y0, y1, x0, x1 = bbox_of(m)
    bridge, _ = rule_bridges(img, m, [x0, y0, x1, y1], s)
    if bridge.any():
        m |= cv2.dilate(bridge * 255, np.ones((2 * s + 1, 2 * s + 1), np.uint8))
        if keep is not None:
            m = m & ((1 - (keep > 0)) * 255).astype(np.uint8)
    if only is not None:
        # (the brush and a border's bridge no further than a little past the item's letters)
        (x0, y0, x1, y1), lh = only
        g = max(3 * s, 0.25 * lh)
        cut = np.zeros(m.shape, np.uint8)
        cut[max(0, int(y0 - g)):max(0, int(y1 + g)), max(0, int(x0 - g)):max(0, int(x1 + g))] = 1
        m = m * cut
    return m


def aimask_outlines(mask):
    """A mask's outlines (PSD px): (outer polygons, holes), each [[x, y], ...]. The outer ones alone are what an older
    worker selects (it fills the holes too). An outline along the page's edge goes past it (off_edges)."""
    cnts, hier = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    outer, holes = [], []
    H, W = mask.shape[:2]
    for i, cn in enumerate(cnts):
        if len(cn) < 3:
            # (a sliver one or two pixels across: a small square around it, so it is not lost)
            x, y = cn.reshape(-1, 2).min(0)
            X, Y = cn.reshape(-1, 2).max(0)
            cn = np.array([[x, y], [X + 1, y], [X + 1, Y + 1], [x, Y + 1]])
        hole = hier is not None and hier[0][i][3] >= 0
        pl = cn.reshape(-1, 2).tolist() if hole else off_edges(cn.reshape(-1, 2), W, H)
        (holes if hole else outer).append(pl)
    return outer, holes


EDGE_PAST = 2  # px an outline on the page's edge is taken past it


def off_edges(pts, W, H):
    """An outline's points ([[x, y], ...], pixel centres as findContours gives them) with those on the page's edge
    taken EDGE_PAST px past it: a selection along a contour stops half a pixel short of it, so a mask down to the
    page's last row left that row of the raw under it, and Manga LaMa grew it back (Fire Punch p001: THOK's black
    letters came back as blobs along the page's foot). -> [[x, y], ...]."""
    out = []
    for x, y in np.asarray(pts).reshape(-1, 2).tolist():
        x = -EDGE_PAST if x <= 0 else W - 1 + EDGE_PAST if x >= W - 1 else x
        y = -EDGE_PAST if y <= 0 else H - 1 + EDGE_PAST if y >= H - 1 else y
        out.append([int(x), int(y)])
    return out


# Manga LaMa's working side (px): a mask longer than that is redrawn scaled down, blurred (Death Note p002's narration
# over a building, 1500 px tall: its windows came back as a grey smear); and the band a second pass takes at a time
AIMASK_TILE, AIMASK_BAND = 512, 300


def aimask_bands(mask):
    """A mask longer than AIMASK_TILE cut across its long side into bands of AIMASK_BAND px at most (cut where it is
    narrowest), for a second pass at full resolution. -> [bool band mask], [] for a mask Manga LaMa takes whole."""
    bb = bbox_of((mask > 0).astype(np.uint8))
    if bb is None or max(bb[1] - bb[0], bb[3] - bb[2]) <= AIMASK_TILE:
        return []
    tall = bb[1] - bb[0] >= bb[3] - bb[2]
    m = mask > 0 if tall else (mask > 0).T
    a0, a1 = (bb[0], bb[1]) if tall else (bb[2], bb[3])
    rows = m[a0:a1].sum(1)
    cuts, top = [0], 0
    while (a1 - a0) - top > AIMASK_BAND:
        lo = top + AIMASK_BAND // 2
        top = lo + int(np.argmin(rows[lo:top + AIMASK_BAND]))
        cuts.append(top)
    cuts.append(a1 - a0)
    out = []
    for c0, c1 in zip(cuts, cuts[1:]):
        b = np.zeros_like(m)
        b[a0 + c0:a0 + c1] = m[a0 + c0:a0 + c1]
        if b.any():
            # (a mask in pieces far apart, two rectangles: the gap between them made empty bands, and an empty band
            # broke ai_remove with "cannot unpack non-iterable NoneType object", una obra de prueba p011)
            out.append(b if tall else b.T)
    return out


def aimask_followups(mask, bands, img, s=1):
    """The bands of a big mask (aimask_bands) worth a second pass of Manga LaMa, after the first took the letters:
    those whose ground round them is line art (a building's window grid: what lies round them is mostly black or white
    once blurred), redrawn at full resolution. A band on a screentone sky stays as the first pass left it: redrawn
    again it came back streaked. Both passes run in one document, so the second sees the first's fill, not the
    letters (a band pass on the raw brought them back as ghosts). `img` BGR at the mask's size. -> [{polys, holes}]."""
    if not bands:
        return []
    g = cv2.blur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5 * s, 5 * s))
    m = (mask > 0).astype(np.uint8)
    my0, my1, mx0, mx1 = bbox_of(m)
    tall = my1 - my0 >= mx1 - mx0
    out_m = cv2.dilate(m, np.ones((9 * s, 9 * s), np.uint8)) == 0
    out = []
    for b in bands:
        b8 = b.astype(np.uint8)
        ring = (cv2.dilate(b8, np.ones((41 * s, 41 * s), np.uint8)) > 0) & out_m
        # (only beside the band: past its ends lies the ground of the bands next to it)
        y0, y1, x0, x1 = bbox_of(b8)
        if tall:
            ring[:y0], ring[y1:] = False, False
        else:
            ring[:, :x0], ring[:, x1:] = False, False
        v = g[ring]
        if v.size and ((v < 60) | (v > 225)).mean() > 0.35:
            outer, holes = aimask_outlines(b8 * 255)
            out.append({'polys': outer, 'holes': holes})
    return out


def aimask_entry(mask, mid, N, K, s=1, then=(), again=None):
    """The pending entry of a mask queued for Manga LaMa (pending_path's list): the clean fragment_N_K, its box (PSD
    px [x, y, w, h]), `polys` (outer outlines, what every worker takes), `holes` (inner ones), `tool`: the
    browser runs Capishot's Remove tool (paint.remove) on exactly that mask, `then`: the masks it runs on next in
    the same document ({polys, holes}, aimask_followups), and `again`: which of Manga LaMa's passes over a big mask it
    is (AGAIN_PX: 1 the mask, 2 where that came out smooth, 3 the rest; lama_again), with `first`, the clean of pass 1."""
    outer, holes = aimask_outlines(mask)
    y0, y1, x0, x1 = bbox_of(mask)
    e = {'name': f'fragment_{N}_{K}', 'n': int(N), 'k': int(K), 'box': [int(x0), int(y0), int(x1 - x0), int(y1 - y0)],
         'outline': mask_outline(mask, s), 'polys': outer, 'holes': holes, 'tool': 'paint.remove', 'mask': mid,
         'then': list(then)}
    if again is None and int(np.count_nonzero(mask)) >= AGAIN_PX * s * s:
        again = 1
    if again:
        e['again'] = int(again)
    return e


# Manga LaMa on a big hole over drawing fills it smooth: Fire Punch's THOK (black, 50 px strokes over grass) came back a
# washed grey smear with streaks, detail 0.36 of the ground's. Run on bench in production (.bench/bot9: one mask per letter, outer
# band then inside, the tightest mask, the letters again over the first fill), what drew the most was three passes: the
# mask; then the zone that came out smooth (again_zone) redrawn with the first fill's detailed edge round it; then the
# first taken away and what the second left as it was (again_rest) redrawn round the second's pixels. THOK 0.36 -> 0.58,
# BLAM's A and M 0.19 -> 1.09, the big R 0.07 -> 0.67, the grass and hatching going on through the word.
AGAIN_PX = 6000      # (raw px) a mask from this big may come back smooth: passes 2 and 3 when it does
AGAIN_SHARE = 0.2    # ... when this share of it came out smooth (band energy under AGAIN_LOW of the ground's round it)
AGAIN_LOW = 0.1225   # (review.blur_measure's: a detail of 0.35 in amplitude)
AGAIN_GROUND = 5.0   # ... on a ground with drawing (review.BLUR_GROUND): on a plain one there's nothing to draw


def again_zone(raw, page, mask, s=1):
    """Where Manga LaMa's fill of `mask` came out smooth on a ground with drawing, as pass 2 redraws it: the band
    energy (review.band_energy) of `page` under AGAIN_LOW of the raw's round the mask, opened and grown a little,
    inside the mask. `raw`, `page` BGR at the mask's size (PSD px), `s` the PSD's scale. -> bool, or None (under
    AGAIN_SHARE of it smooth, or a plain ground: it stays as it came)."""
    import review
    m = (mask > 0).astype(np.uint8)
    if m.sum() < AGAIN_PX * s * s:
        return None
    k = max(1.0, mask.shape[1] / 1500)
    sq = lambda n: np.ones((int(n * k) | 1,) * 2, np.uint8)
    gray = lambda v: (cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) if v.ndim == 3 else v).astype(np.float32)
    ring = (cv2.dilate(m, sq(51)) > 0) & ~(cv2.dilate(m, sq(9)) > 0)
    if not ring.any():
        return None
    gd = float(np.median(review.band_energy(gray(raw), k)[ring]))
    if gd < AGAIN_GROUND:
        return None
    low = ((m > 0) & (review.band_energy(gray(page), k) < AGAIN_LOW * gd)).astype(np.uint8)
    low = cv2.morphologyEx(low, cv2.MORPH_OPEN, sq(5))
    low = (cv2.dilate(low, sq(13)) > 0) & (m > 0)
    return low if low.sum() >= AGAIN_SHARE * m.sum() else None


def again_rest(mask, drawn, s=1):
    """Pass 3's mask, once pass 1 is taken away: the pixels of `mask` pass 2 didn't draw (`drawn`, bool at the mask's
    size: its layer, less what it left as pass 1 had it, again_whole): the raw's letters and their halo where pass 1
    had detail, and pass 1's smear where pass 2 kept it. Grown 2 px so each hole has room; pass 2's pixels between them
    are its ground. -> bool. (Not by looking like the raw: a fill in the ground's grey levels has the raw's white
    paper, lama_ink.)"""
    m = mask > 0
    sq = np.ones((int(5 * s) | 1,) * 2, np.uint8)
    rest = cv2.dilate((m & ~drawn).astype(np.uint8), sq) > 0
    return rest & (cv2.dilate(m.astype(np.uint8), sq) > 0)


def lama_again(e, mask, raw, page, N, K, s=1, drawn=None):
    """What follows a pass of Manga LaMa over a big mask landing (its pending entry `e`, `again` 1 or 2; `mask` the AI
    mask it came from, `raw` and `page` BGR at its size, `page` with pass 1 in; after pass 2, `drawn`: what it drew,
    again_rest): the next pass's entry as fragment_N_K (AGAIN_PX's notes), or None (pass 1 came out with detail, pass 3
    ran)."""
    st = int(e.get('again') or 0)
    if st == 1:
        z = again_zone(raw, page, mask, s)
        return None if z is None else aimask_entry(z.astype(np.uint8) * 255, e.get('mask'), N, K, s, again=2) | {'first': e['name']}
    if st == 2 and drawn is not None:
        z = again_rest(mask, drawn, s)
        return aimask_entry(z.astype(np.uint8) * 255, e.get('mask'), N, K, s, again=3) if z.any() else None
    return None



def again_whole(im, e, under, ox, oy):
    """A later pass of Manga LaMa over a big mask (its pending entry `e`, its BGRA layer `im` at ox, oy on `under`, the
    page it ran on): whole inside its zone. A worker leaves out what came back as it went in, and on pass 2 that was
    pass 1's fill: once pass 1 went, the raw's black letter showed there, dots all over the word (FP p001's specks).
    -> (BGRA, what it drew: bool at the page's size, its layer less what it filled so, again_rest)."""
    zone = np.zeros(under.shape[:2], np.uint8)
    cv2.fillPoly(zone, [np.asarray(p, np.int32).reshape(-1, 2) for p in e.get('polys') or []], 255)
    for p in e.get('holes') or []:
        cv2.fillPoly(zone, [np.asarray(p, np.int32).reshape(-1, 2)], 0)
    H, W = under.shape[:2]
    h, w = im.shape[:2]
    xa, ya, xb, yb = max(0, ox), max(0, oy), min(W, ox + w), min(H, oy + h)
    drawn = np.zeros(under.shape[:2], bool)
    if xb <= xa or yb <= ya:
        return im, drawn
    out = im.copy()
    sub = out[ya - oy:yb - oy, xa - ox:xb - ox]
    gap = (zone[ya:yb, xa:xb] > 0) & (sub[..., 3] < 255)
    drawn[ya:yb, xa:xb] = (sub[..., 3] > 0) & ~gap
    if gap.any():
        a = sub[..., 3:4].astype(np.float32) / 255
        mix = (sub[..., :3] * a + under[ya:yb, xa:xb] * (1 - a) + .5).astype(np.uint8)
        sub[..., :3][gap] = mix[gap]
        sub[..., 3][gap] = 255
    return out, drawn


def again_chain(project, ch, pg, e, name):
    """The names of the cleans of the passes over `e`'s big mask before `name` (its record's `passes`), empty for a
    first pass or any other clean."""
    if not e or int(e.get('again') or 0) < 2 or not e.get('mask'):
        return set()
    meta = load_aimasks(project, ch, pg)['masks'].get(str(e['mask'])) or {}
    return {x for x in (meta.get('passes') or []) if x != name} | ({e['first']} if e.get('first') else set())

# Manga LaMa fills a black and white drawing in greys: the paper between its lines comes back light grey and its lines
# soft, so the fill reads as a grey patch the letters' shape (FP p001's THOK after its three passes: the T's outline
# where pass 2's grey met pass 3's white). Its tones put back on the ground's own (the ring's grey levels, rank for
# rank): what it made lighter than that goes all the way (paper), what darker a quarter of the way (a line, never a
# blot). THOK 0.57 -> 0.97 of the ground's detail, no letter shape left (.bench/bot10).
INK_RING = (9, 51)   # (raw px at 1500 wide) the ground: this far from the mask
INK_DARK = 0.25      # how far a pixel goes when the ground's tones would make it darker (0.5: the word a dark patch)
SPECK_PX = 10        # (raw px) a dark dot this small left alone in a fill is a speck, its ground put back
SPECK_SIDE = 5
SPECK_PAIR = 2       # ... with up to this many others as small within 2 px (a few loose dots: the specks of FP p001)


def lama_ink(raw, mask, under, piece, x0, y0):
    """A Manga LaMa clean on a black and white page with drawing round it (`piece` BGRA at x0, y0 on `under`, the page
    under it, BGR; `mask` the AI mask it came from, `raw` BGR, both at the page's size): the pixels it changed inside
    the mask in the ground's grey levels (INK_RING's notes) and without loose dark specks. -> the piece, as it came
    when the ground is plain (a balloon: lama_tidy's) or the mask is somewhere else."""
    import review
    H, W = under.shape[:2]
    h, w = piece.shape[:2]
    k = max(1.0, W / 1500)
    sq = lambda n: np.ones((int(n * k) | 1,) * 2, np.uint8)
    m = (mask > 0).astype(np.uint8)
    ring = (cv2.dilate(m, sq(INK_RING[1])) > 0) & ~(cv2.dilate(m, sq(INK_RING[0])) > 0)
    if ring.sum() < 200:
        return piece
    gray = lambda v: cv2.cvtColor(np.ascontiguousarray(v[..., :3]), cv2.COLOR_BGR2GRAY)
    gr = gray(raw)
    if float(np.median(review.band_energy(gr.astype(np.float32), k)[ring])) < AGAIN_GROUND:
        return piece
    # the page with the piece in, inside the mask: the tones to put back on the ground's
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xb <= xa or yb <= ya:
        return piece
    after = gray(under).astype(np.float32)
    al = piece[ya - y0:yb - y0, xa - x0:xb - x0, 3].astype(np.float32) / 255
    pg_ = gray(piece[ya - y0:yb - y0, xa - x0:xb - x0]).astype(np.float32)
    after[ya:yb, xa:xb] = after[ya:yb, xa:xb] * (1 - al) + pg_ * al
    inside = m > 0
    if inside.sum() < 50:
        return piece
    hist = np.bincount(np.clip(after[inside] + .5, 0, 255).astype(np.int64), minlength=256).astype(np.float64)
    src = (hist.cumsum() - hist / 2) / hist.sum()
    lut = np.percentile(gr[ring], np.clip(src, 0, 1) * 100)
    # only what it changed, inside the mask
    mine = inside[ya:yb, xa:xb] & (al > 0) & (np.abs(pg_ - gray(under[ya:yb, xa:xb]).astype(np.float32)) > 3)
    if not mine.any():
        return piece
    g = pg_.copy()
    o = lut[np.clip(g + .5, 0, 255).astype(np.int64)]
    g = np.where(mine, np.where(o > g, o, g + INK_DARK * (o - g)), g)
    # loose dark specks inside the mask, its own or the raw's a worker left out (what came back as it went in): the
    # ground round them, in the piece
    seen = np.where(al > 0, g, after[ya:yb, xa:xb])
    ins = inside[ya:yb, xa:xb]
    n, lab, st, _ = cv2.connectedComponentsWithStats(((seen < 100) & ins).astype(np.uint8), 8)
    small = np.zeros(n, bool)
    small[1:] = (st[1:, 4] <= SPECK_PX * k * k) & (np.maximum(st[1:, 2], st[1:, 3]) <= SPECK_SIDE * k)
    hit = np.zeros(g.shape, bool)
    if small.any():
        # (alone: no bigger dark stroke within 2 px, at most SPECK_PAIR others close: a stroke or a cluster is drawing)
        sp = small[lab]
        near = cv2.dilate(((seen < 100) & ~sp).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        nb, lb = cv2.connectedComponents(cv2.dilate(sp.astype(np.uint8), np.ones((5, 5), np.uint8)), connectivity=8)
        pair = np.unique(np.stack([lab[sp], lb[sp]], 1), axis=0)
        per = np.bincount(pair[:, 1], minlength=nb)
        lone = small.copy()
        lone[np.unique(lab[sp & near])] = False
        lone[pair[per[pair[:, 1]] > SPECK_PAIR + 1, 0]] = False
        hit = (cv2.dilate((lone[lab] & ins).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ins
    out = piece.copy()
    sub = out[ya - y0:yb - y0, xa - x0:xb - x0]
    if hit.any():
        seen = np.where(hit, np.maximum(seen, cv2.medianBlur(np.clip(seen + .5, 0, 255).astype(np.uint8), 7).astype(np.float32)), seen)
        sub[..., 3][hit] = 255
    put = mine | hit
    sub[..., :3][put] = np.clip(seen[put] + .5, 0, 255).astype(np.uint8)[:, None]
    return out


def aimask_preview(raw, clean, mask, s, mid=None):
    """A mask seen as an agent checks it: in red over the raw (left) and the clean view (right), its box with some
    room, enlarged when small. `raw`, `clean`: BGR at raw size; `mask` PSD px. -> (BGR picture, text)."""
    H, W = raw.shape[:2]
    m = cv2.resize(mask, (W, H), interpolation=cv2.INTER_AREA) > 0 if mask.shape[:2] != (H, W) else mask > 0
    if clean.shape[:2] != (H, W):
        clean = cv2.resize(clean, (W, H), interpolation=cv2.INTER_AREA)
    bb = bbox_of(m.astype(np.uint8), 24)
    if bb is None:
        raise ValueError('the mask is empty')
    y0, y1, x0, x1 = bb
    my0, my1, mx0, mx1 = bbox_of(m.astype(np.uint8))
    edge = np.zeros(m.shape, np.uint8)
    cv2.drawContours(edge, cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0], -1, 1, 1)

    def over(img):
        ov = img.copy()
        ov[m] = (ov[m] * 0.45 + np.array([0, 0, 255]) * 0.55).astype(np.uint8)
        ov[edge > 0] = (0, 0, 255)
        return ov[y0:y1, x0:x1]
    a, b = over(raw), over(clean)
    gap = np.full((a.shape[0], 8, 3), 255, np.uint8)
    pic = np.hstack([a, gap, b])
    f = min(1.0, 1400 / max(pic.shape[:2]))
    if max(pic.shape[:2]) * f < 1000:
        f = min(4.0, 1000 / max(pic.shape[:2]))  # (a small mask enlarged: its edge against the letters is what is judged)
    if f != 1.0:
        pic = cv2.resize(pic, (int(pic.shape[1] * f), int(pic.shape[0] * f)), interpolation=cv2.INTER_NEAREST if f > 1 else cv2.INTER_AREA)
    px = int(round(int((mask > 0).sum()) / (s * s)))
    text = (f"{'mask ' + mid + ': ' if mid else ''}{px} px in red (Manga LaMa redraws exactly that), box {[int(mx0), int(my0), int(mx1), int(my1)]} raw px; "
            f'left the raw, right the clean view. The picture starts at raw px ({x0}, {y0}) at x{f:.3f}: a point (x, y) of the left half is raw px '
            f'({x0} + x / {f:.3f}, {y0} + y / {f:.3f}); the right half starts {int(round((x1 - x0 + 8) * f))} px further right. '
            'Check: red on every letter to remove (its outline and halo too) and on nothing else')
    return pic, text


def pieces_picture(raw, got, listing, box=None):
    """The mask model's pieces as an agent chooses from them: drawn over the raw in green (`suggested`) or orange (doubted), an item's own a little
    darker, each with its id by it; only those in `box` (raw px) when given. -> (BGR picture at the raw's scale or less, its factor)."""
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box] if box else (0, 0, W, H)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError('box is outside the page')
    pic = raw.copy()
    shown = [p for p in listing if p['box'][0] < x1 and p['box'][2] > x0 and p['box'][1] < y1 and p['box'][3] > y0]
    lut = np.zeros((max([p['id'] for p in listing], default=0) + 1, 3), np.uint8)
    on = np.zeros(lut.shape[0], bool)
    for p in shown:
        lut[p['id']] = (60, 170, 0) if p['suggested'] else (0, 140, 255)
        on[p['id']] = True
    m = on[got.labels]
    pic[m] = (pic[m] * 0.4 + lut[got.labels[m]] * 0.6).astype(np.uint8)
    pic = pic[y0:y1, x0:x1]
    f = min(1.0, 1800 / max(pic.shape[:2]))
    if max(pic.shape[:2]) < 900:
        f = min(4.0, 1400 / max(pic.shape[:2]))
    pic = cv2.resize(pic, (max(1, int(pic.shape[1] * f)), max(1, int(pic.shape[0] * f))), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_NEAREST)
    for p in shown:
        at = (int((p['box'][0] - x0) * f), max(10, int((p['box'][1] - y0) * f) - 2))
        for col, th in (((255, 255, 255), 3), ((0, 0, 0), 1)):
            cv2.putText(pic, str(p['id']), at, cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, th, cv2.LINE_AA)
    return pic, f


def grown_quad(q, along=0.06, across=0.5):
    """A tilted line's quad grown about its middle (`along` its length, `across` its height, shares of its height
    each side), as a zone's polygon."""
    cx, cy, L, h, ang = ocr.quad_frame(q)
    a = np.radians(ang)
    d, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    hl, hh = L / 2 + along * h, h / 2 + across * h / 2
    c = np.array([cx, cy])
    return [round(float(v), 1) for p in (c - d * hl - n * hh, c + d * hl - n * hh, c + d * hl + n * hh, c - d * hl + n * hh) for v in p]


def tilted_zone(it):
    """Whether an item's zone is its lines' own quads (grown_quad): tilted lines alike, a quad for each line."""
    return bool(it.get('quads')) and len(it['quads']) == len(it.get('lines') or []) and block_tilt(it) is not None


def item_zone(project, ch, pg, n):
    """detect's item `n` as a zone (raw px rectangles): its lines' boxes, else its text box, with a little room."""
    d = detect_page(project, ch, pg, log=lambda *a: None)
    it = next((x for x in d.get('items') or [] if x.get('n') == int(n)), None)
    if it is None:
        raise ValueError(f'detect has no item {n} on this page')

    def pad(b, k):
        p = max(3.0, k * min(b[2] - b[0], b[3] - b[1]))
        return [b[0] - p, b[1] - p, b[2] + p, b[3] + p]
    if tilted_zone(it):
        # (tilted handwriting: its lines' quads; the upright box of a long tilted line holds the drawing around it)
        return [grown_quad(q) for q in it['quads']]
    return [pad(b, 0.15) for b in it.get('lines') or []] or [pad(it['text_box'], 0.12)]


def aimask_make(project, ch, pg, raw, clean, a, by='agent'):
    """ai_mask: a mask for Manga LaMa made or changed as the agent says, kept, and shown. `raw` (raw px) and `clean`
    (the page as it looks now, base and cleans, PSD px) BGR; `a` the tool's input, raw px: `mask` (an id: the mask
    to change), `pieces` (the mask model's: ids from text_pieces, "all" or "suggested"), `shapes` / `strokes` (painted, and added to the pieces),
    `n` (detect's item: its zone), `from` "pieces" (the model's pieces in the zone the n, shapes or strokes give; the default for n alone), "letters"
    (the letters Capikoma's code finds there, for what the model missed), `keep` (outlines kept), `grow`, `mode` (new | add | subtract; default add on
    a mask, else new). A draft changes in place; a mask already queued is copied into a new one. -> (record, picture, text)."""
    s = page_scale(clean.shape[1], raw.shape[1])
    shape = clean.shape[:2]
    cur, meta0 = None, None
    if a.get('mask'):
        meta0, cur = aimask_load(project, ch, pg, a['mask'])
        if tuple(cur.shape) != tuple(shape):
            raise ValueError(f"mask {a['mask']} was made on another size of the page: make it again")
    n = a.get('n') if a.get('n') is not None else a.get('fragment')
    shapes, strokes = a.get('shapes') or [], a.get('strokes') or []
    if a.get('from') not in (None, 'pieces', 'letters', 'paint'):
        raise ValueError('from is "pieces" (the mask model\'s in the zone), "letters" (what Capikoma\'s code finds in the zone) or "paint" (the shapes and strokes as given)')
    got = page_pieces(project, ch, pg) if a.get('pieces') is not None or a.get('from') == 'pieces' or (a.get('from') is None and n is not None and not shapes and not strokes) else None
    if (a.get('pieces') is not None or a.get('from') == 'pieces') and got is None:
        raise ValueError('the mask model is not available here: from "letters", or paint it with shapes and strokes')
    # (the item alone, with no model here or no piece of it: the code's letters)
    letters = a.get('from') in ('letters', 'thick') or (a.get('from') is None and a.get('pieces') is None and n is not None and not shapes and not strokes)
    # (an enlarged raw: its letters' halo of blocks is part of them, the default grow taken that many times; a mask of the
    # letters alone left it, and Manga LaMa drew letters again from it, una obra de prueba)
    big = raw_enlarged(project, ch, pg) if letters else None
    grow_l = a.get('grow') if a.get('grow') is not None else round(3 * big) if big else None
    drawn = land = veil = None
    if a.get('pieces') is not None:
        want = a['pieces']
        ids = [p['id'] for p in got.pieces if want == 'all' or (want == 'suggested' and p['suggested'])] if isinstance(want, str) else [int(i) for i in want]
        bad = [i for i in ids if i not in got.by_id]
        if bad or (isinstance(want, str) and want not in ('all', 'suggested')):
            raise ValueError(f'pieces is a list of text_pieces ids, "all" or "suggested"{f": no piece {bad}" if bad else ""}')
        raw_m = got.grown(ids, a.get('grow')).astype(np.uint8) * 255
        drawn = cv2.resize(raw_m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) if raw_m.shape[:2] != shape else raw_m
        if shapes or strokes:
            drawn = drawn | aimask_paint(shape, s, shapes, strokes)
    elif a.get('from') == 'pieces':
        zone = aimask_paint(shape, s, shapes or ([] if strokes else item_zone(project, ch, pg, n)), strokes) if shapes or strokes or n is not None else None
        if zone is None:
            raise ValueError('from "pieces": give the zone, n or shapes or strokes')
        small = cv2.resize(zone, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_NEAREST) > 0 if zone.shape[:2] != raw.shape[:2] else zone > 0
        ids = textmask.meets(got, {'text_box': [0, 0, 0, 12]}, small)
        if not ids:
            raise ValueError('no piece of the mask model in that zone: paint the mask yourself (shapes or strokes), or from "letters"')
        raw_m = got.grown(list(ids), a.get('grow')).astype(np.uint8) * 255
        drawn = cv2.resize(raw_m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) if raw_m.shape[:2] != shape else raw_m
    elif got is not None and letters and n is not None:
        # (an item's letters: the pieces that are its own, a see-through ground's with its veil as flow proposes it)
        import flow
        its = detect_page(project, ch, pg, log=lambda *a: None).get('items') or []
        it = next((x for x in its if x.get('n') == int(n)), None)
        raw_m = textmask.item_mask(got, it, textmask.owners(got, its), grow_l, raw) if it is not None else None
        if (raw_m is None or not raw_m.any()) and it is not None:
            # (no piece given to it: the model's sure pieces lying in its box are its letters; the code's letters on white
            # letters over black took the white shoulder under Fire Punch c003 p100's ZT instead)
            tb_ = it['text_box']
            inside_ = lambda b: max(0, min(b[2], tb_[2]) - max(b[0], tb_[0])) * max(0, min(b[3], tb_[3]) - max(b[1], tb_[1])) >= 0.6 * max(1, (b[2] - b[0]) * (b[3] - b[1]))
            ids_ = [p_['id'] for p_ in got.pieces if p_['score'] >= 0.85 and inside_(p_['box'])]
            if ids_:
                g_ = 3 if grow_l is None else grow_l
                raw_m = cv2.dilate(got.mask(ids_).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g_ + 1, 2 * g_ + 1))) > 0
        if raw_m is not None and raw_m.any():
            raw_m = raw_m.astype(np.uint8) * 255
            drawn = cv2.resize(raw_m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) if raw_m.shape[:2] != shape else raw_m
            st_ = flow.see_through(raw, it) if cur is None else None
            if st_:
                cut = flow.veil_cut(raw, it, st_, None, s, flow.pieces_ink(got, it, its))
                drawn, land = cut[:2] if cut else flow.see_through_hole(drawn, None, s)
                veil = cut[2] if cut else None
    if drawn is None and (shapes or strokes or (letters and n is not None)):
        zone = aimask_paint(shape, s, shapes or ([] if strokes else item_zone(project, ch, pg, n)), strokes)
        if letters:
            zone = off_marks(zone, detect_marks(project, ch, pg), s)
            # (outlines as polygons, flat or as points, or a balloon's ellipse [cx, cy, rx, ry, angle] from find_balloon)
            kp = [[w for q in p for w in (q if isinstance(q, (list, tuple)) else [q])] for p in a.get('keep') or []]
            kp = [cv2.ellipse2Poly((int(p[0]), int(p[1])), (int(p[2]), int(p[3])), int(p[4]), 0, 360, 4).reshape(-1).tolist() if len(p) == 5 else p for p in kp]
            keep = outline_keep([[v * s for v in p] for p in kp], clean.shape, s, clean) if kp else None
            # (the raw's letters, never the page's own lettering or a clean's fill: an item lettered already found
            # a screentone's edge; an item's letters alone, not the drawing around them)
            raw_s = raw if raw.shape[:2] == shape else cv2.resize(raw, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
            only = None
            if n is not None:
                try:
                    its = detect_page(project, ch, pg, log=lambda *a: None).get('items') or []
                except SystemExit:  # (no detect of this page: the zone's letters as found)
                    its = []
                it = next((x for x in its if x.get('n') == int(n)), None)
                if it is not None:
                    lh = float((it.get('hint') or {}).get('letter_height') or (it['text_box'][3] - it['text_box'][1]))
                    only = ([v * s for v in it['text_box']], lh * s)
            import flow
            word = None
            if only is not None and it.get('sfx') and not strokes:
                # (the model's sure pieces in its box first: thin white letters over black, Fire Punch c003 p100's ZT, gave
                # solid_word the white shoulder under them, the biggest solid white there)
                pcs = page_pieces(project, ch, pg)
                if pcs is not None:
                    tb_ = it['text_box']
                    in_ = lambda b: max(0, min(b[2], tb_[2]) - max(b[0], tb_[0])) * max(0, min(b[3], tb_[3]) - max(b[1], tb_[1])) >= 0.6 * max(1, (b[2] - b[0]) * (b[3] - b[1]))
                    ids_ = [p_['id'] for p_ in pcs.pieces if p_['score'] >= 0.85 and in_(p_['box'])]
                    if ids_:
                        word = pcs.grown(ids_, None) > 0
                if word is None:
                    word = textmask.solid_word(raw, it)
            if a.get('from') == 'thick':
                word = thick_letters(raw_s, zone > 0, s)
            if word is not None:
                # (a big sound drawn solid over the drawing: its whole word and halo, every letter, never its counters;
                # within the shapes given, when given)
                w8 = word.astype(np.uint8) * 255
                drawn = cv2.resize(w8, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) if w8.shape[:2] != shape else w8
                if shapes:
                    drawn = drawn & (zone > 0).astype(np.uint8) * 255
                if keep is not None:
                    drawn = drawn & ((1 - (keep > 0)) * 255).astype(np.uint8)
            else:
                drawn = aimask_letters(raw_s, zone, s, keep, 3 if grow_l is None else grow_l, only=only)
            if not drawn.any():
                raise ValueError('no letters found in that zone: paint the mask yourself (shapes or strokes, without from)')
            if only is not None and cur is None and not shapes and not strokes and flow.see_through(raw, it):
                # (a see-through ground, as clean_items proposes it: flow.see_through_mask)
                st_ = flow.see_through(raw, it)
                cut = flow.veil_cut(raw, it, st_, keep, s)
                drawn, land = cut[:2] if cut else flow.see_through_hole(drawn, keep, s)
                veil = cut[2] if cut else None
        else:
            drawn = zone
    if drawn is None and cur is None:
        raise ValueError('give what to mask: shapes, strokes, n (a detect item), with from "letters" to start from its letters')
    said = 'shown'
    if drawn is not None:
        mode = a.get('mode') or ('add' if cur is not None else 'new')
        m = aimask_combine(cur, drawn, mode)
        n_ = int(n) if n is not None else (meta0 or {}).get('n')
        src = 'pieces' if got is not None and a.get('from') != 'letters' and (a.get('pieces') is not None or a.get('from') == 'pieces' or land is not None or letters) else 'letters' if letters else 'paint'
        if meta0 is not None and meta0.get('state') == 'draft':
            meta = aimask_record(m, s, meta0['id'], by, f"{meta0.get('source') or src}+{mode}", n_)
            if meta is None:
                raise ValueError('that leaves the mask empty: nothing changed')
            meta['at0'] = meta0.get('at0') or meta0.get('at')
            meta['by0'] = meta0.get('by0') or meta0.get('by')
            p = aimask_png(project, ch, pg, meta['id'])
            cv2.imwrite(p, ((m[meta['y']:meta['y'] + meta['h'], meta['x']:meta['x'] + meta['w']] > 0) * 255).astype(np.uint8)); chown(p)
            d = load_aimasks(project, ch, pg); d['masks'][meta['id']] = meta; save_aimasks(project, ch, pg, d)
            said = 'changed'
        else:
            meta = aimask_save(project, ch, pg, m, s, by, f"copy of {meta0['id']}+{mode}" if meta0 else src, n_)
            said = f"new (a copy of {meta0['id']}, queued already)" if meta0 else 'new'
            if land is not None:
                aimask_land_save(project, ch, pg, meta, land, veil)
        cur = m
    else:
        meta = meta0
    pic, text = aimask_preview(raw, clean, cur, s, meta['id'])
    if big and drawn is not None:
        text += (f'. The raw is enlarged x{big:.2f} (blocks): ' + (f'the letters grown {grow_l} raw px to take their halo' if a.get('grow') is None else
                 f'grow {a["grow"]} as asked (the default here is {round(3 * big)})') +
                 '; if Manga LaMa draws letters again from what is left, a solid rectangle per paragraph (shapes, from "paint") cleans it')
    nxt = (f'. It is queued as {meta["name"]} already: to change it, ai_mask {{"mask": "{meta["id"]}", ...}} makes a new one' if meta.get('state') == 'queued' else
           f'. Next: right, ai_remove {{"mask": "{meta["id"]}"}} (Manga LaMa on a GPU worker of the team); not right, ai_mask {{"mask": "{meta["id"]}", '
           '"strokes" or "shapes", "mode": "add" | "subtract"}')
    return meta, pic, f'{said}: {text}{nxt}'


# ---------------------------------------------------------------- edits

def same_spot_n(t, lang, box):
    """The fragment number of a text of another language whose bounds contain the centre of `box` (PSD px), if any."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    for g in GROUPS:
        if not g.startswith('lang_') or g == f'lang_{lang}':
            continue
        for ch in t.get(g, {}).get('children', []):
            b = ch.get('bounds'); m = FRAG.match(ch['name'] or '')
            if m and b and b[0] <= cx <= b[0] + b[2] and b[1] <= cy <= b[1] + b[3]:
                return int(m.group(1))
    return None


def layer_effects(c, lid=None):
    """The effects of layer `lid` as Capishot lists them ([{kind, enabled}], in order); without `lid`, every layer's
    ({id: effects}, one inspect)."""
    got = {}

    def walk(ls):
        for x in ls:
            got[x.get('id')] = (x.get('effects') or {}).get('items') or []
            walk(x.get('children') or [])
    walk(c.inspect().get('layers') or [])
    return got if lid is None else got.get(lid, [])


def set_outline(c, lid, stroke, s):
    """Text `lid`'s outline set to `stroke` {size (raw px; 0: none), color, halo?: {size (raw px beyond the outline),
    color}}: its strokes replaced (its other effects kept), the outline over a second, wider stroke (the halo) when
    given (Capishot draws a layer's first stroke over the next: a 3 px black over a 7 px white shows a white band).
    shadow?: {distance (raw px; 0: none), angle (Photoshop's light), color}: the outline cast that far, solid (a hard
    drop shadow cast from the fill and its strokes, `source: fill+stroke`), its shadows replaced."""
    kinds = ('Stroke', 'Drop Shadow') if 'shadow' in stroke else ('Stroke',)
    for i in reversed([i for i, e in enumerate(layer_effects(c, lid)) if e.get('kind') in kinds]):
        c.run('layer.layerStyle.clear', layer=lid, effect=i)
    size = float(stroke.get('size') or 0)
    if size <= 0:
        return
    c.run('layer.select', layer=lid)
    c.run('layer.layerStyle.stroke', size=size * s, color=stroke.get('color') or '#000000', position='outside', add=True)
    halo = stroke.get('halo') or {}
    if float(halo.get('size') or 0) > 0:
        c.run('layer.layerStyle.stroke', size=(size + float(halo['size'])) * s, color=halo.get('color') or '#ffffff', position='outside', add=True)
    sh = stroke.get('shadow') or {}
    if float(sh.get('distance') or 0) > 0:
        c.run('layer.layerStyle.dropShadow', layer=lid, blend='Normal', opacity=100, color=sh.get('color') or stroke.get('color') or '#000000',
              angle=float(sh.get('angle', 120)), useGlobalLight=False, distance=float(sh['distance']) * s, spread=0, size=0,
              antiAlias=True, noise=0, source='fill+stroke', add=True)


def gradient_effect(g):
    """A text's fill as `layer.layerStyle.replace` takes it: {kind: linear|radial, angle, stops: [[0..1, "#rrggbb"], ...]}. The stops
    between the ends only go in the effect's whole snapshot. The app says the same (textstyle.rs Gradient::entry)."""
    def color(h):
        h = str(h).lstrip('#')
        return {'mode': 'Rgb', 'c': [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [0.0], 'alpha': 1.0}
    stops = sorted(([float(at), h] for at, h in g['stops']), key=lambda st: st[0])
    if len(stops) < 2:
        raise ValueError('a gradient has at least two stops')
    return {'kind': 'gradientOverlay', 'params': {}, 'fx': {'GradientOverlay': {'common': {'blend': 'Normal', 'enabled': True, 'opacity': 1.0}, 'dither': False, 'gradient': {
        'stops': [[at, color(h)] for at, h in stops], 'opacity_stops': [], 'style': 'Radial' if g.get('kind') == 'radial' else 'Linear', 'angle': float(g.get('angle', 90)),
        'scale': 1.0, 'reverse': False, 'align': True, 'offset': [0.0, 0.0]}}}}


def shadow_effect(sh):
    """A text's shadow as `layer.layerStyle.replace` takes it: {color, opacity (0..100), angle (Photoshop's light), distance, blur, spread (0..100)}
    in the page's px; cast by the letters and their outline, as the app's (textstyle.rs Shadow::entry)."""
    return {'kind': 'dropShadow', 'params': {'blend': 'Normal', 'color': sh.get('color') or '#000000', 'opacity': float(sh.get('opacity', 100)), 'angle': float(sh.get('angle', 135)),
            'useGlobalLight': False, 'distance': float(sh.get('distance') or 0), 'size': float(sh.get('blur') or 0), 'spread': float(sh.get('spread') or 0),
            'antiAlias': True, 'noise': 0, 'source': 'fill+stroke'}}


def glow_effect(g):
    """A text's outer glow as `layer.layerStyle.replace` takes it: {color, opacity (0..100), size} in the page's px, in Normal so it shows on
    white, as the app's (textstyle.rs Glow::entry)."""
    return {'kind': 'outerGlow', 'params': {'blend': 'Normal', 'color': g.get('color') or '#ffffff', 'opacity': float(g.get('opacity', 75)), 'size': float(g.get('size') or 0),
            'spread': 0, 'technique': 'softer', 'range': 50, 'noise': 0}}


def set_text_fx(c, lid, d):
    """Text `lid`'s gradient fill, shadow, second outline and glow as an op says them (`gradient`, `shadow`, `stroke2`, `glow`: their value,
    None (or a width of 0) takes it off; not there: stays), its other effects kept, one step. The second outline is a second stroke as wide
    as the first plus its own width (Capishot draws a layer's first stroke over the next)."""
    node = next((n for n in walk_layers(c.call('doc.inspect', textStyle=True).get('layers') or []) if n.get('id') == lid), {})
    goes = {i for k, i in (('gradient', 'gradientOverlay'), ('shadow', 'dropShadow'), ('glow', 'outerGlow')) if k in d}
    items = (node.get('effects') or {}).get('items') or []
    rings = [e for e in items if e.get('id') == 'stroke']
    fx = [{'kind': e.get('id'), 'params': {}, 'fx': e.get('fx')} for e in items if e.get('id') not in goes and e.get('id') != 'stroke']
    keep = [{'kind': 'stroke', 'params': {}, 'fx': e.get('fx')} for e in rings]
    if 'stroke2' in d and rings:
        first = keep[:1]
        st = d.get('stroke2') or {}
        if float(st.get('width') or 0) > 0:
            w1 = float(((rings[0].get('fx') or {}).get('Stroke') or {}).get('size') or 0)
            first.append({'kind': 'stroke', 'params': {'size': w1 + float(st['width']), 'color': st.get('color') or '#000000', 'position': 'outside', 'blend': 'Normal', 'opacity': 100}})
        keep = first
    fx = keep + fx
    if d.get('gradient'):
        fx.append(gradient_effect(d['gradient']))
    if d.get('shadow'):
        fx.append(shadow_effect(d['shadow']))
    if d.get('glow'):
        fx.append(glow_effect(d['glow']))
    c.run('layer.layerStyle.replace', layer=lid, effects=fx)


def outline_keeping_second(c, lid, st, d):
    """Text `lid`'s outline set to op's `st` {width, color} (set_outline takes every stroke off): its second outline, unless `d` says one,
    goes back over it. -> `d` with the second outline to put back."""
    node = next((n for n in walk_layers(c.call('doc.inspect', textStyle=True).get('layers') or []) if n.get('id') == lid), {})
    second = extra_of(node)['stroke2']
    set_outline(c, lid, {'size': float(st.get('width') or 0), 'color': st.get('color') or '#ffffff'}, 1)
    if second and 'stroke2' not in d and float(st.get('width') or 0) > 0:
        return dict(d, stroke2=second)
    return d


def set_text_layer(c, lid, d):
    """Text `lid`'s opacity (0..100, the layer's) and orientation ("vertical": its letters one under another) as an op says them; not there: stays."""
    if isinstance(d.get('opacity'), (int, float)) and not isinstance(d.get('opacity'), bool):
        c.run('layer.setProps', layer=lid, opacity=round(max(0.0, min(100.0, float(d['opacity']))) / 100, 3))
    if d.get('orientation') in ('vertical', 'horizontal'):
        c.run('type.orientation.' + d['orientation'], layer=lid)


def clean_spot_n(t, box, waiting=()):
    """The fragment number of the clean under a text's `box` (PSD px [x0, y0, x1, y1]): of the clean layers and the
    cleans waiting for Manga LaMa (`waiting`: [{name, box [x, y, w, h]}]), the one lying most inside the box (half of
    it at least). A text added there takes it, so a balloon's clean and its text share N (clean/fragment_1_1 got the
    text lang_es/fragment_3_1). None when none lies there."""
    best = (0.0, None)
    for nm, b in [(ch['name'], ch.get('bounds')) for ch in t.get('clean', {}).get('children', [])] + [(w.get('name'), w.get('box')) for w in waiting]:
        m = FRAG.match(nm or '')
        if not m or not b or b[2] <= 0 or b[3] <= 0:
            continue
        w_ = max(0.0, min(box[2], b[0] + b[2]) - max(box[0], b[0])); h_ = max(0.0, min(box[3], b[1] + b[3]) - max(box[1], b[1]))
        part = w_ * h_ / (b[2] * b[3])
        if part >= 0.5 and w_ * h_ > best[0]:
            best = (w_ * h_, int(m.group(1)))
    return best[1]


def next_k(t, group, N, waiting=()):
    """The next free K of fragment N's layers in the group, the names still waiting for Manga LaMa (`waiting`: they
    have no layer yet) counted as taken: two erases of one text waiting at once got one name, and one lost the other."""
    names = [ch['name'] for ch in t.get(group, {}).get('children', [])] + list(waiting)
    ks = [int(m.group(2)) for nm in names for m in [FRAG.match(nm or '')] if m and int(m.group(1)) == N]
    return max(ks, default=0) + 1


def fragment_box(project, ch, pg, t, n, s):
    """Where text `n`'s original letters are (raw px [x0, y0, x1, y1]): its shapes in the page's mask, else its clean
    layers (they cover where its letters were); None when neither knows."""
    f = next((f for f in (load_mask(project, ch, pg) or {}).get('fragments', []) if int(f['n']) == n), None)
    if f and f.get('shapes'):
        return shapes_box(f['shapes'])
    bs = [x['bounds'] for x in t.get('clean', {}).get('children', []) if fragment_n(x['name']) == n and x.get('bounds')]
    if bs:
        return [min(b[0] for b in bs) / s, min(b[1] for b in bs) / s, max(b[0] + b[2] for b in bs) / s, max(b[1] + b[3] for b in bs) / s]
    return None


def bubble_remove(c, t, s, n, box=None, point=None, tolerance=None, check_box=None, waiting=(), balloon=None, work=None, marks=()):
    """Capishot's Bubble Text Remover (edit.removeBubbleText, no AI) on the balloon holding the text of `box` (raw px)
    or at `point` (raw px), its result a clean layer `fragment_<n>_<k>` of its own; the texts are hidden while it looks
    at the page. The points tried: `point`, then the white just outside the text on each side (a point on a letter, or
    in the hole of an O, can be taken for the balloon); a balloon found must hold the text. -> ({name, pixels,
    background, balloon (raw px)}, None), (None, 'empty') when the balloon has no letters left, or (None, why: notPlain
    for screentone or art inside, an open balloon, no balloon). `balloon`: the layout model's box of the balloon
    (raw px, detect's cache): more points tried inside it, and a region found beyond it is not the balloon (a white
    panel, a phone's screen). `work`: the job's folder (at x2 and more, the remover runs at the raw's size with it).
    `marks`: detect's drawn marks there (caption_mark, raw px boxes), left as the raw has them."""
    if s > 1 and work:
        # WAITING ON CAPISHOT (las notas del equipo): #25 (72b66aca9) sizes the remover's search for the
        # page, but at x2 the soft edges of the letters are left as a ghost (245-250 in a 255 balloon, every balloon
        # of AG1-2; a lower tolerance only turns the balloon notPlain). It runs at the raw's size instead, its result
        # landed at x2 (bubble_remove_raw, bubble_tile settles that halo); drop this when the remover grows its paint
        # over the letters' edges at the page's scale.
        try:
            return bubble_remove_raw(c, s, n, work, box=box, point=point, tolerance=tolerance, check_box=check_box, waiting=waiting, balloon=balloon, marks=marks)
        except CapiError as e:
            print(f'bubble_remove: at the raw\'s size it failed ({e}), at x{s} then', file=sys.stderr)
    pts = [(point[0] * s, point[1] * s)] if point else []
    # (a point alone: the text there, when the page knows it, still checks what was found: a phone's white screen
    # was taken for the balloon of the words on it)
    chk = box or check_box
    if chk:
        x0, y0, x1, y1 = [float(v) * s for v in chk]
    if box:
        x0, y0, x1, y1 = [float(v) * s for v in box]
        m = max(8.0, 0.06 * (y1 - y0))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        pts += [(x0 - m, cy), (x1 + m, cy), (cx, y0 - m), (cx, y1 + m), (x0 - m, y0 + (y1 - y0) / 4), (x1 + m, y1 - (y1 - y0) / 4)]
    if balloon:
        bx0, by0, bx1, by1 = [float(v) * s for v in balloon]
        if box:
            # (halfway between the text and the balloon's edge: in its white when the text nearly fills it)
            pts += [((x0 + bx0) / 2, cy), ((x1 + bx1) / 2, cy), (cx, (y0 + by0) / 2), (cx, (y1 + by1) / 2)]
        bm = max(12.0 * s, 0.15 * max(bx1 - bx0, by1 - by0))
    # (and the names waiting for Manga LaMa: a clean done now took one, and removing one removed both)
    taken = {x['name'] for x in t.get('clean', {}).get('children', [])} | set(waiting)
    name = next(f'fragment_{n}_{k}' for k in range(1, 999) if f'fragment_{n}_{k}' not in taken)
    shown = [g for g in t if g.startswith('lang_') and t[g].get('visible', True)]
    for g in shown:
        c.run('layer.setProps', layer=t[g]['id'], visible=False)
    lid, r, why = None, None, []
    d_ = c.inspect() or {}
    page_area = float(d_.get('width') or 0) * float(d_.get('height') or 0)
    try:
        c.run('layer.select', layer=t['clean']['id'])
        lid = c.run('layer.new.layer', name=name)['layer']
        c.run('layer.moveTo', layer=lid, target=t['clean']['id'], position='into')
        for px, py in pts:
            c.run('layer.select', layer=lid)
            try:
                r = c.run('edit.removeBubbleText', x=px, y=py, sampleAll=True, **({'tolerance': tolerance} if tolerance else {}))
            except CapiError as e:
                why.append(str(e))
                if 'notPlain' in str(e):
                    break
                continue
            bb = r.get('bubbleBounds') or [0, 0, 0, 0]
            if balloon and (bb[0] < bx0 - bm or bb[1] < by0 - bm or bb[0] + bb[2] > bx1 + bm or bb[1] + bb[3] > by1 + bm):
                c.run('edit.undo')
                why.append(f'noBubble (panel): the area found at ({px / s:.0f}, {py / s:.0f}) is {round(bb[2] / s)}x{round(bb[3] / s)} px and goes beyond '
                           f'the balloon the layout model saw there ({[round(v) for v in balloon]}): a panel or a screen, not its balloon')
                r = None
                continue
            if chk:
                inter = max(0.0, min(x1, bb[0] + bb[2]) - max(x0, bb[0])) * max(0.0, min(y1, bb[1] + bb[3]) - max(y0, bb[1]))
                if box and inter < 0.85 * (x1 - x0) * (y1 - y0):
                    # (a gap between letters can pass for a tiny balloon)
                    c.run('edit.undo')
                    why.append(f'noBubble (wrong): the area found at ({px / s:.0f}, {py / s:.0f}) does not hold the text')
                    r = None
                    continue
                # (stricter for a point alone, checked against its text's box: a phone's screen; with a box, a "..."
                # in a big balloon is 100x its text)
                far_, pg_ = (25, 0.06) if box else (12, 0.03)
                if bb[2] * bb[3] > far_ * max(1.0, (x1 - x0) * (y1 - y0)) and bb[2] * bb[3] > pg_ * page_area:
                    # (a small balloon open onto a white panel: the panel taken for its balloon, the outline erased)
                    c.run('edit.undo')
                    why.append(f'noBubble (panel): the area found at ({px / s:.0f}, {py / s:.0f}) is {round(bb[2] / s)}x{round(bb[3] / s)} px, far bigger than the text: a panel, not its balloon')
                    r = None
                    continue
            break
    finally:
        for g in shown:
            c.run('layer.setProps', layer=t[g]['id'], visible=True)
        if r is None and lid is not None:
            c.run('layer.select', layer=lid); c.run('layer.delete')
    if r is not None:
        bb = r.get('bubbleBounds') or [0, 0, 0, 0]
        keep_bubble_marks(c, lid, bb)
        clear_marks(c, lid, bb, marks, s)
        if box:
            letters_only(c, lid, bb, [float(v) * s for v in box])
        return {'name': name, 'pixels': r.get('pixels'), 'background': r.get('background'),
                'balloon': [round(bb[0] / s), round(bb[1] / s), round((bb[0] + bb[2]) / s), round((bb[1] + bb[3]) / s)]}, None
    # what was found, in order: screentone or art in the balloon; the balloon, with nothing left in it (a point
    # outside it reaching the edge says nothing then); an open balloon; nothing
    if not any('notPlain' in w for w in why) and any('noText' in w for w in why):
        return None, 'empty'
    msg = next((w for w in why if 'notPlain' in w), None) or next((w for w in why if 'edge' in w), None) or (why[-1] if why else 'no point to try')
    hint = (' (screentone or art inside the balloon: use erase, with Manga LaMa)' if 'notPlain' in msg
            else ' (the balloon is open: it runs off the page or into the panel, use erase)' if 'edge' in msg
            else ' (give x, y in the balloon\'s own white, or use erase)' if 'panel' in msg
            else ' (no balloon found around the text: give x, y in its white, or use erase)')
    return None, msg.split(': ', 1)[-1] + hint


MARK_ROW = 3  # pieces as tall as this many others: a balloon's big letters, never its drawn marks
MARK_OF_LETTER = 2.2  # (a mark in a balloon this many times its letters' height: yeo p002's horseshoe icon 2.7, a letter 1.3 at most)


def bubble_marks(g, filled):
    """The drawn marks (an icon, a symbol) among the ink a balloon's remover filled: `g` the raw's grey there, `filled`
    (bool) what it filled. Its letters are most of its ink pieces; a piece inside the fill much taller than they
    are (MARK_OF_LETTER times their median height) and not as wide as a line of them is drawing (yeo p002's horseshoe
    beside its caption's words, erased by bubble_clean). A piece holding OUTLINED_HOLES light holes or more is
    letters in a dark outline, joined in one piece a line or a block, never a mark (sbr p001's "YOU'D BE DEAD NOW!"
    was kept whole, its specks set the letters' height). -> bool mask of those marks, grown 2 px (their antialiased
    edge), or None."""
    ink = ((g < 110) & filled).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    # (dots are no letters to measure by: Hiyoku p021's "...?" took its "?" for a mark beside three dots, and the clean kept half of it;
    # nor are dashes, solid bars far wider than tall)
    # (a dot is round and whole: a small bold letter fills as much of its box, an N, an O, but it has notches or a counter, and a
    # balloon of two such letters beside an icon had nothing left to measure the icon by)
    dot = lambda i: 0.6 * st[i, 3] <= st[i, 2] <= 1.6 * st[i, 3] and st[i, 4] >= 0.6 * st[i, 2] * st[i, 3] and hull_share(lab, i, st[i]) >= DOT_HULL
    dash = lambda i: st[i, 2] >= 1.5 * st[i, 3] and st[i, 4] >= 0.6 * st[i, 2] * st[i, 3]
    hs = [int(st[i, 3]) for i in range(1, n) if st[i, 3] >= 4 and st[i, 4] >= 6 and not dot(i) and not dash(i)]
    if len(hs) < 3:
        return None
    lh = float(np.median(hs))
    tall = lambda h: [i for i in range(1, n) if st[i, 3] > MARK_OF_LETTER * h and st[i, 2] < 3 * st[i, 3] and st[i, 4] >= 4 * h
                      and inner_holes(lab, i, st[i]) < OUTLINED_HOLES]
    big = tall(lh)
    # (more than MARK_ROW of them as tall as each other are a run of big letters, and their height the letters': Hiyoku p012's
    # «FU-WA-HA-HA-HA-HA!!», its hyphens and the specks the fill reached setting a small height, kept FU, the HAs and the bangs)
    run = max(([j for j in big if abs(int(st[j, 3]) - int(st[i, 3])) <= 0.15 * st[i, 3]] for i in big), key=len, default=[])
    if len(run) > MARK_ROW:
        big = tall(float(np.median([st[j, 3] for j in run])))
    if not big:
        return None
    m = np.isin(lab, big).astype(np.uint8)
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0


DOT_HULL = 0.88  # (a dot fills its convex hull: drawn dots 0.89 and up, a bold N 0.75, an O 0.72 with its counter)


def hull_share(lab, i, st):
    """How much of its convex hull ink piece `i` of labels `lab` (its stats `st`) fills: 1 a solid round or square dot."""
    x, y, w, h = [int(v) for v in st[:4]]
    piece = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
    cs, _ = cv2.findContours(piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return 0.0
    hull = np.zeros_like(piece)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.vstack(cs)), 1)
    return float(piece.sum()) / max(1, int(hull.sum()))


OUTLINED_HOLES = 3  # (outlined letters: a fill per letter and their counters; an icon's arch none, a ring one)


def inner_holes(lab, i, st):
    """How many holes of 6 px or more ink piece `i` of labels `lab` (its stats `st`) encloses."""
    x, y, w, h = [int(v) for v in st[:4]]
    piece = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
    cs, hier = cv2.findContours(np.pad(piece, 1), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return 0
    return sum(1 for c, hh in zip(cs, hier[0]) if hh[3] >= 0 and cv2.contourArea(c) >= 6)


def keep_bubble_marks(c, lid, bb):
    """The remover's layer `lid` (its balloon `bb`, doc px x, y, w, h) leaves the drawn marks in it as the raw has
    them (bubble_marks): its pixels there cleared. The clean never erases what is not a letter."""
    x, y, w, h = [int(round(v)) for v in bb]
    if w <= 0 or h <= 0 or max(w, h) > RENDER_SIDE:
        return
    d = tempfile.mkdtemp(prefix='bubble-marks-', dir=getattr(c, 'write_root', None))
    try:
        render_view(c, {'base'}, os.path.join(d, 'raw.png'), box=(x, y, x + w, y + h))
        g = cv2.imread(os.path.join(d, 'raw.png'), cv2.IMREAD_GRAYSCALE)
        c.call('doc.render', rect=[x, y, w, h], layers=[lid], path=os.path.join(d, 'lay.png'))
        lay = cv2.imread(os.path.join(d, 'lay.png'), cv2.IMREAD_UNCHANGED)
        if g is None or lay is None or lay.ndim != 3 or lay.shape[2] != 4 or lay.shape[:2] != g.shape:
            return
        m = bubble_marks(g, lay[..., 3] > 0)
        if m is None:
            return
        lay[m] = 0
        import base64
        png = base64.b64encode(cv2.imencode('.png', lay)[1].tobytes()).decode()
        c.run('layer.putPixels', layer=lid, png=png, x=x, y=y, mode='replace')
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)


def raw_psd(v, s, back=False):
    """Raw px -> PSD px (x `s`), or PSD px -> raw px with `back` (/ `s`): a number or a sequence of them."""
    k = 1 / s if back else s
    return [float(x) * k for x in v] if isinstance(v, (list, tuple)) else float(v) * k


def clear_marks(c, lid, bb, marks, s):
    """Layer `lid`'s pixels cleared on detect's `marks` (raw px boxes, 2 px grown) inside `bb` (doc px x, y, w, h)."""
    import base64
    for b in marks:
        x0, y0 = max(int(bb[0]), int(round((b[0] - 2) * s))), max(int(bb[1]), int(round((b[1] - 2) * s)))
        x1, y1 = min(int(bb[0] + bb[2]), int(round((b[2] + 2) * s))), min(int(bb[1] + bb[3]), int(round((b[3] + 2) * s)))
        if x1 > x0 and y1 > y0:
            png = base64.b64encode(cv2.imencode('.png', np.zeros((y1 - y0, x1 - x0, 4), np.uint8))[1].tobytes()).decode()
            c.run('layer.putPixels', layer=lid, png=png, x=x0, y=y0, mode='replace')


def letters_only(c, lid, bb, box):
    """The remover's layer `lid` (its balloon `bb`, doc px x, y, w, h) kept to the letters of its text `box` (doc px):
    the raw's dark ink pieces wholly inside the box grown a letter (yeo p001's "…" before "YEAH", past detect's box),
    grown a third of a letter (their rim). What it
    filled beyond them is the balloon's drawing: yeo p002's slanted corner, light grey, painted white with "MAYBE
    SOMEONE WILL NOTICE……". The clean stops at the letters."""
    x, y, w, h = [int(round(v)) for v in bb]
    if w <= 0 or h <= 0 or max(w, h) > RENDER_SIDE:
        return
    d = tempfile.mkdtemp(prefix='bubble-letters-', dir=getattr(c, 'write_root', None))
    try:
        render_view(c, {'base'}, os.path.join(d, 'raw.png'), box=(x, y, x + w, y + h))
        g = cv2.imread(os.path.join(d, 'raw.png'), cv2.IMREAD_GRAYSCALE)
        c.call('doc.render', rect=[x, y, w, h], layers=[lid], path=os.path.join(d, 'lay.png'))
        lay = cv2.imread(os.path.join(d, 'lay.png'), cv2.IMREAD_UNCHANGED)
        if g is None or lay is None or lay.ndim != 3 or lay.shape[2] != 4 or lay.shape[:2] != g.shape:
            return
        filled = lay[..., 3] > 0
        if not filled.any() or np.median(cv2.cvtColor(lay[..., :3], cv2.COLOR_BGR2GRAY)[filled]) < 180:
            return  # (dark letters on a light balloon only: light letters on a dark one are not its dark ink)
        n, lab, st, _ = cv2.connectedComponentsWithStats((g < 110).astype(np.uint8), connectivity=8)
        hs = [int(st[i, 3]) for i in range(1, n) if st[i, 4] >= 6]
        if not hs:
            return
        lh = float(np.median(hs))
        bx0, by0, bx1, by1 = box[0] - x - lh, box[1] - y - lh, box[2] - x + lh, box[3] - y + lh
        ins = [i for i in range(1, n) if st[i, 0] >= bx0 and st[i, 1] >= by0 and st[i, 0] + st[i, 2] <= bx1 and st[i, 1] + st[i, 3] <= by1]
        if not ins:
            return
        r = max(2, int(round(lh / 3)))
        keep = cv2.dilate(np.isin(lab, ins).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        off = (lay[..., 3] > 0) & ~keep
        if not off.any():
            return
        lay[off] = 0
        import base64
        png = base64.b64encode(cv2.imencode('.png', lay)[1].tobytes()).decode()
        c.run('layer.putPixels', layer=lid, png=png, x=x, y=y, mode='replace')
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)


def bubble_remove_raw(c, s, n, work, **kw):
    """bubble_remove on a page at x`s`, the remover run at the raw's size (waiting on Capishot #25: see
    bubble_remove): on a copy of the document (texts hidden) made the raw's size, the remover's layer there is what it
    filled (its alpha) and with what (its colours); that lands in a layer `fragment_<n>_<k>` of the page's clean at
    x`s` (land_bubble), every check in raw px as at x1. -> as bubble_remove; CapiError when the copy can't be made
    (the page is left as it was)."""
    page_i = (c.call('session.list') or {}).get('active')
    d = c.inspect() or {}
    W, H = int(d.get('width') or 0), int(d.get('height') or 0)
    w1, h1 = round(raw_psd(W, s, back=True)), round(raw_psd(H, s, back=True))
    dup, got = False, None
    try:
        c.run('image.duplicate', name='bubble-raw')
        dup = True
        c.run('image.imageSize', width=w1, height=h1, resample='bicubic')
        # (the copy's texts hidden by bubble_remove, as on the page)
        r, why = bubble_remove(c, tree(c), 1, n, **kw)
        if r is None:
            return r, why
        t1 = tree(c)
        lay = next(x for x in t1['clean']['children'] if x['name'] == r['name'])
        bx, by, bw, bh = [int(v) for v in lay['bounds']]
        # (that layer alone, on nothing: its pixels with their alpha)
        tmp = os.path.join(work, 'bubble-raw.png')
        c.call('doc.render', rect=[bx, by, bw, bh], layers=[lay['id']], path=tmp)
        got = (cv2.imread(tmp, cv2.IMREAD_UNCHANGED), (bx, by), r)
    finally:
        if dup:
            c.call('doc.close', force=True)
            if page_i is not None:
                c.call('doc.select', index=page_i)
    tile, at, r = got
    if tile is None or tile.ndim != 3 or tile.shape[2] != 4:
        raise CapiError('bubble_remove_raw: the remover\'s layer came out without alpha')
    pixels = land_bubble(c, s, r['name'], tile, at, work, r.get('background'))
    return {**r, 'pixels': pixels}, None


def bubble_tile(tile, s, page, background='solid'):
    """What the remover filled at the raw's size (`tile`: BGRA, its layer cropped) at x`s`: (BGRA, its alpha the
    filled region scaled up with a smooth edge). `page`: the page's pixels there at x`s` (BGR, the texts hidden; the
    tile's box scaled, `PAD` x`s` px more on each side, so the tile sits at (PAD, PAD)). The fill is the balloon's
    own white at x`s` (the median of what lies just outside the region, near the remover's colour), a non-solid
    background its colours scaled; nothing is painted on the outline: dark ink that runs out of the region, near its
    edge (the outline the region touches, or a letter's halo over it), is left as it is."""
    # (its feathered edge counted whole and the region grown s px before its edge is smoothed: the letters at x`s`
    # are softer than at x1, and their halo, half painted in that ramp, showed as a 253 ghost of them in a 255 balloon)
    a1 = (tile[..., 3] > 0).astype(np.float32)
    hh, ww = page.shape[:2]
    P = BUBBLE_PAD * s
    a = np.zeros((hh, ww), np.float32)
    up = lambda m, interp=cv2.INTER_LINEAR: cv2.resize(m, (tile.shape[1] * s, tile.shape[0] * s), interpolation=interp)
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    a[P:P + tile.shape[0] * s, P:P + tile.shape[1] * s] = np.clip(up(a1), 0, 1)
    region = a >= 0.5  # (as the remover found it: what lies beyond it is the outline's, the grown edge may reach it)
    a = cv2.GaussianBlur(cv2.dilate(a, k(s)), (0, 0), 0.5 * s)
    core = a >= 0.5
    if not core.any():
        return np.zeros((hh, ww, 4), np.uint8)
    rgb1 = tile[..., :3][tile[..., 3] > 127]
    c1 = np.median(rgb1, axis=0) if len(rgb1) else np.median(page.reshape(-1, 3), axis=0)
    # (its most common colour, a few px out: the median of a ring hugging the letters took their halo, 254 in a 255
    # balloon, and the region showed as a ghost of them)
    ring = cv2.dilate(core.astype(np.uint8), k(5 * s)).astype(bool) & ~cv2.dilate(core.astype(np.uint8), k(2 * s)).astype(bool)
    near = ring & (np.abs(page.astype(np.int16) - c1.astype(np.int16)).max(2) <= 24)
    if near.sum() >= 20:
        cols, cnt = np.unique(page[near], axis=0, return_counts=True)
        fill = cols[cnt.argmax()].astype(np.float64)
    else:
        fill = c1
    out = np.zeros((hh, ww, 4), np.uint8)
    if background in (None, '', 'solid'):
        out[..., :3] = np.round(fill).astype(np.uint8)
    else:
        pm = np.zeros((hh, ww, 3), np.float32); wt = np.zeros((hh, ww), np.float32)
        pm[P:P + tile.shape[0] * s, P:P + tile.shape[1] * s] = up(tile[..., :3].astype(np.float32) * a1[..., None])
        wt[P:P + tile.shape[0] * s, P:P + tile.shape[1] * s] = up(a1)
        out[..., :3] = np.where(wt[..., None] > 1e-3, pm / np.maximum(wt, 1e-3)[..., None], fill).clip(0, 255).astype(np.uint8)
    # the outline: ink darker than the fill joined to ink beyond the region, the part of it near the region's edge
    lum = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY).astype(np.int16)
    flum = float(cv2.cvtColor(np.uint8([[np.round(fill)]]), cv2.COLOR_BGR2GRAY)[0, 0])
    ink = (lum < flum - 30).astype(np.uint8)
    nl, lab = cv2.connectedComponents(ink, connectivity=8)
    beyond = (ink > 0) & ~region
    out_lab = np.unique(lab[beyond])
    joined = np.isin(lab, out_lab[out_lab > 0])
    # (near that ink beyond the region, not near the region's edge: a word whose letter touches the outline is one
    # piece of ink with it, and its letters' edges were kept)
    near_out = cv2.distanceTransform((~beyond).astype(np.uint8), cv2.DIST_L2, 3) <= 2 * s + 1
    keep = cv2.dilate((joined & near_out).astype(np.uint8), k(1)).astype(np.float32)
    keep = cv2.GaussianBlur(keep, (0, 0), 0.5) if keep.any() else keep
    out[..., 3] = np.round(255 * a * (1 - np.clip(keep, 0, 1))).astype(np.uint8)
    return out


BUBBLE_PAD = 8  # raw px around the remover's region looked at when it lands at x2 (its ring, the outline beyond it)


def land_bubble(c, s, name, tile, at, work, background='solid'):
    """The remover's layer at the raw's size (`tile` BGRA at `at`, raw px) as layer `name` of the page's clean at
    x`s` (bubble_tile: the page's own pixels there, the texts hidden, give its fill and its outline). -> the pixels
    painted."""
    t = tree(c)
    d = c.inspect() or {}
    W, H = int(d.get('width') or 0), int(d.get('height') or 0)
    x0, y0 = [int(round(v)) for v in raw_psd(at, s)]
    P = BUBBLE_PAD * s
    bx0, by0, bx1, by1 = x0 - P, y0 - P, x0 + tile.shape[1] * s + P, y0 + tile.shape[0] * s + P
    cx0, cy0, cx1, cy1 = max(0, bx0), max(0, by0), min(W, bx1), min(H, by1)
    tmp = os.path.join(work, 'bubble-x2.png')
    render_view(c, {'base', 'clean'}, tmp, box=(cx0, cy0, cx1, cy1))
    seen = cv2.imread(tmp)
    page = np.zeros((by1 - by0, bx1 - bx0, 3), np.uint8)
    page[...] = 255
    page[cy0 - by0:cy1 - by0, cx0 - bx0:cx1 - bx0] = seen
    out = bubble_tile(tile, s, page, background)[cy0 - by0:cy1 - by0, cx0 - bx0:cx1 - bx0]
    ys, xs = np.nonzero(out[..., 3])
    if not len(ys):
        raise CapiError('bubble_remove_raw: nothing to land at x%d' % s)
    out = out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    import base64
    png = base64.b64encode(cv2.imencode('.png', out)[1].tobytes()).decode()
    c.run('layer.select', layer=t['clean']['id'])
    lid = c.run('layer.new.layer', name=name)['layer']
    c.run('layer.moveTo', layer=lid, target=t['clean']['id'], position='into')
    c.run('layer.putPixels', layer=lid, png=png, x=cx0 + int(xs.min()), y=cy0 + int(ys.min()), mode='replace')
    return int((out[..., 3] > 0).sum())


def shapes_box(shapes):
    """[x0, y0, x1, y1] around zone shapes (raw px: rectangles, polygons, circles [cx, cy, r], lines [x0, y0, x1, y1, w])."""
    xs, ys = [], []
    for sh in shapes:
        if len(sh) == 3:
            xs += [sh[0] - sh[2], sh[0] + sh[2]]; ys += [sh[1] - sh[2], sh[1] + sh[2]]
        elif len(sh) == 5:
            xs += [sh[0] - sh[4], sh[2] + sh[4], sh[0] + sh[4], sh[2] - sh[4]]; ys += [sh[1] - sh[4], sh[3] + sh[4], sh[1] + sh[4], sh[3] - sh[4]]
        else:
            xs += sh[0::2]; ys += sh[1::2]
    return [min(xs), min(ys), max(xs), max(ys)]


def text_n_at(t, x, y, base='es'):
    """The fragment number of the base language's text over a point (document px), else of any text, else None."""
    groups = [f'lang_{base}'] + [g for g in t if g.startswith('lang_') and g != f'lang_{base}']
    for g in groups:
        for ch in t.get(g, {}).get('children', []):
            b, m = ch.get('bounds'), FRAG.match(ch.get('name') or '')
            if m and b and b[0] <= x <= b[0] + b[2] and b[1] <= y <= b[1] + b[3]:
                return int(m.group(1))
    return None


def thick_letters(raw, zone, s=1.0):
    """ai_mask from "thick": a thick sound's letters stuck to the drawing, inside `zone` (bool, `raw`'s size, scale
    `s` of raw px): the dark ink an opening of radius 4 keeps (hair, hatching and a balloon's outline are thinner and
    go), pieces of 400 raw px or more, grown 4 back within the ink, and a halo of 5. The Fire Punch letterer's own mask
    for c005's «VRM», where from "letters" and the model's pieces took hair and balloons' edges. -> bool."""
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw
    ink = ((g < THICK_DARK) & zone).astype(np.uint8)
    el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(r * s)) + 1,) * 2)
    core = cv2.morphologyEx(ink, cv2.MORPH_OPEN, el(4))
    n, lab, st, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    core = np.isin(lab, [i for i in range(1, n) if st[i, 4] >= 400 * s * s]).astype(np.uint8)
    word = cv2.dilate(core, el(4)) & ink
    return (cv2.dilate(word, el(5)) > 0) & zone


THICK_DARK = 100  # (a thick sound's ink)


def mask_item(project, ch, pg, meta):
    """The detect item an AI mask with no item (painted, strokes) covers most of, its box raw px: its clean then is
    that item's (fragment_N_K), not a number taken by another (Fire Punch c005 p135's painted masks all came back as
    fragment_4_1). None when it covers none."""
    try:
        its = detect_page(project, ch, pg, log=lambda *a: None).get('items') or []
    except Exception:  # noqa: BLE001 (no detect: a new number)
        return None
    x0, y0, x1, y1 = meta['x'], meta['y'], meta['x'] + meta['w'], meta['y'] + meta['h']
    best, top = None, 0
    for it in its:
        b = it.get('box') or it.get('text_box')
        if it.get('n') is None or not b or len(b) != 4:
            continue
        o = max(0, min(x1, b[2]) - max(x0, b[0])) * max(0, min(y1, b[3]) - max(y0, b[1]))
        if o > top:
            best, top = int(it['n']), o
    return best if top >= 0.3 * max(1, meta['w'] * meta['h']) else None


def next_n(t, waiting=()):
    """The next free text number: after every fragment_N_K of the page, the names waiting for Manga LaMa too."""
    names = [ch['name'] for g in GROUPS for ch in t.get(g, {}).get('children', [])] + list(waiting)
    ns = [int(m.group(1)) for nm in names for m in [FRAG.match(nm or '')] if m]
    return max(ns, default=0) + 1


def find(t, group, name):
    for ch in t.get(group, {}).get('children', []):
        if ch['name'] == name:
            return ch
    raise SystemExit(f'no layer {group}/{name}')


def font_roles(project):
    """Role -> font path for the typesetter: the font of the work's tag for each role, TEXTO's for a role with none."""
    import script
    return {r: 'D:/biblioteca/fuentes/' + str(f).lstrip('/') for r, f in script.role_fonts(proj_dir(project)).items()}


def work_tags(project):
    """The work's tags (script.py): the one source of how a kind of text looks."""
    import script
    return script.tags(proj_dir(project))


# a font that has every letter of es, en and pt (Wild Words): what a text falls back to when its own lacks one
FALLBACK_FONT = '1. Diálogos Principales/NewWildWordsRoman.TTF'
_CMAPS = {}


def font_file(path):
    """A typeset font path (D:/biblioteca/fuentes/… or under fuentes/) on this machine."""
    rel = str(path).replace('\\', '/').split('/fuentes/', 1)[-1]
    return os.path.join(os.environ.get('MANGAS_DIR', ROOT), 'fuentes', rel)


def missing_glyphs(path, text):
    """The characters of `text` the font has no glyph for (spaces and line breaks aside); unknown font: none."""
    f = font_file(path)
    if f not in _CMAPS:
        try:
            from fontTools.ttLib import TTFont
            _CMAPS[f] = set(TTFont(f, lazy=True).getBestCmap() or {})
        except Exception:
            _CMAPS[f] = None
    cm = _CMAPS[f]
    if not cm:
        return ''
    gone = {ch for ch in text if not ch.isspace() and ch not in '*' and ord(ch) not in cm}
    # mapped but drawn as nothing (an empty glyph), or guillemets drawn as "<<": just as missing on the page
    import fontpick
    gone |= set(fontpick.blank_glyphs(f, ''.join(ch for ch in set(text) if ch not in gone and not ch.isspace() and ch != '*')))
    gone |= set(fontpick.ascii_guillemets(f, ''.join(ch for ch in set(text) if ch not in gone)))
    return ''.join(sorted(gone))


_FONT_INDEX = None


def font_index():
    """(family name, path) of every font of the library, read once. The family is the one Capishot knows the file by
    (the served fonts' manifest, fuentes/manifest.txt, made by fonts.py); a file with several family names inside
    ("Latin Anime Ace" and "Anime Ace") gave fontTools' first one, which depends on its version, and Capishot drew a
    family it didn't know in a fallback face. The file's other names are aliases (`font_aliases`)."""
    global _FONT_INDEX, _FONT_ALIASES
    if _FONT_INDEX is None:
        _FONT_INDEX, _FONT_ALIASES = [], {}
        base = os.path.join(os.environ.get('MANGAS_DIR', ROOT), 'fuentes')
        served = {}
        try:
            for line in open(os.path.join(base, 'manifest.txt'), encoding='utf-8'):
                parts = [x.strip() for x in line.split('|')]
                if len(parts) >= 3 and parts[2].startswith('fonts/'):
                    served.setdefault(parts[2][len('fonts/'):], parts[0])
        except OSError:
            pass
        files = []
        for dp, _, fs in os.walk(base):
            for fn in fs:
                if fn.lower().endswith(('.ttf', '.otf')):
                    full = os.path.join(dp, fn)
                    try:
                        st = os.stat(full)
                    except OSError:
                        continue
                    files.append((os.path.relpath(full, base).replace(os.sep, '/'), full, st.st_size, st.st_mtime_ns))
        # what reading every file found, kept for the same files and manifest (reading them all takes a while, and
        # the editor's saves come every few seconds)
        import hashlib
        key = hashlib.sha1(json.dumps([sorted(served.items()), sorted((r, n, m) for r, _, n, m in files)]).encode()).hexdigest()
        cache = os.path.join(os.environ.get('CAPIKOMA_ROOT', ROOT), '.capikoma', 'cache', 'font-index.json')
        try:
            got = json.load(open(cache, encoding='utf-8'))
            if got.get('key') == key:
                _FONT_INDEX, _FONT_ALIASES = [tuple(x) for x in got['index']], got['aliases']
                return _FONT_INDEX
        except Exception:
            pass
        from fontTools.ttLib import TTFont
        for rel, full, _, _ in files:
            try:
                names = TTFont(full, lazy=True)['name']
                inner = [str(r.toUnicode()).strip() for r in names.names if r.nameID in (1, 16)]
                fam = served.get(rel) or names.getDebugName(1)
            except Exception:
                continue
            if not fam:
                continue
            _FONT_INDEX.append((fam, 'D:/biblioteca/fuentes/' + rel))
            for a in inner:
                if a and a != fam:
                    _FONT_ALIASES.setdefault(a.lower(), fam)
        try:
            makedirs_for(cache)
            tmp = cache + f'.{os.getpid()}.tmp'
            json.dump({'key': key, 'index': _FONT_INDEX, 'aliases': _FONT_ALIASES}, open(tmp, 'w', encoding='utf-8'))
            os.replace(tmp, cache); chown(cache)
        except OSError:
            pass
    return _FONT_INDEX


_FONT_ALIASES = {}
_SERVED = None


def served_faces():
    """(family, style, file) of every face Capikoma serves (fuentes/manifest.txt), read once: one cache for
    served_families and served_style (a set for one and pairs for the other in one global broke every edit_text font
    change made after a tree was read: QP2's "too many values to unpack")."""
    global _SERVED
    if _SERVED is None:
        _SERVED = []
        try:
            for line in open(os.path.join(os.environ.get('MANGAS_DIR', ROOT), 'fuentes', 'manifest.txt'), encoding='utf-8'):
                parts = [x.strip() for x in line.split('|')]
                if line.strip() and not line.lstrip().startswith('#') and len(parts) >= 3 and parts[0]:
                    _SERVED.append((parts[0], parts[1] or 'Regular', parts[2]))
        except OSError:
            pass
    return _SERVED


def served_families():
    """The families of the fonts Capikoma serves: the ones Capishot has."""
    return {fam for fam, _, rel in served_faces() if rel.startswith('fonts/')}


def font_aliases():
    """{another family name inside a font file (lower case): the family Capishot knows it by}."""
    font_index()
    return _FONT_ALIASES


def wrap_options(text, max_lines=12):
    """Ways to break `text` into lines: as written, then balanced breaks of 1..max_lines lines (a hyphenated word
    stays whole)."""
    yield text.split('\n')
    words = text.replace('\n', ' ').split()
    n = len(words)
    for k in range(1, min(n, max_lines) + 1):
        tot = sum(len(w) for w in words) + n - 1; t = tot / k; lines = []; cur = ''
        for w in words:
            if cur and len(cur) + 1 + len(w) > t * 1.15 and len(lines) < k - 1:
                lines.append(cur); cur = w
            else:
                cur = (cur + ' ' + w).strip()
        lines.append(cur)
        yield lines


def best_layout(text, font_path, box_w, box_h, max_size, leading=1.15, measure=None):
    """The line breaks and the largest size (px) at which `text` fits box_w x box_h -> (size, lines) or None.
    `measure(size, line) -> width` (default: the font file with PIL)."""
    if measure is None:
        from PIL import ImageFont
        cache = {}
        def measure(sz, line):
            f = cache.get(int(sz)) or cache.setdefault(int(sz), ImageFont.truetype(font_path, max(1, int(sz))))
            return f.getlength(line)
    best = None
    for lines in wrap_options(text):
        lo, hi = 4.0, float(max_size)
        while hi - lo > 0.5:
            sz = (lo + hi) / 2
            if max(measure(sz, l) for l in lines) <= box_w and len(lines) * sz * leading <= box_h:
                lo = sz
            else:
                hi = sz
        if lo > 4.5 and (best is None or lo > best[0] + 0.5):
            best = (lo, lines)
    return best


def is_title(size_pt, ppt, doc_h):
    """Whether a text that big is a title or lettering of the art (laid out as the base has it) rather than dialogue
    (laid out again to fit): its letters over 4.5 % of the page's height. A fixed 60 pt took every balloon of a page at
    2x (72 pt dialogue on a 4950 px page) for a title."""
    return (size_pt or 0) * (ppt or 1.0) >= max(60.0, 0.045 * (doc_h or 0))


def balloon_room_w(project, ch, pg, name, s):
    """The width a text of item `name` (fragment_N_K) may take in its balloon, page px (`s` page px per raw px): its
    detect box less a margin each side, for a balloon; None for anything else."""
    try:
        n = fragment_n(name)
        it = next((x for x in detect_page(project, ch, pg, log=lambda *a: None).get('items') or [] if x.get('n') == n), None)
    except (Exception, SystemExit):  # noqa: BLE001 (no detect: the base's width alone)
        return None
    if not it or it.get('kind') != 'balloon' or not it.get('box'):
        return None
    return (it['box'][2] - it['box'][0]) * 0.78 * s


def narrow_first(c, lid, text, size, k):
    """A translation `k` times too wide for its base's place: its letters narrowed first (down to 85 %), as a letterer
    does, and only what's left taken off its size (never under 0.85 of it); the Fire Punch c007 testers' PT came out
    23 where the raw's letters are 27."""
    hs = max(0.85, min(1.0, k))
    if hs < 1.0:
        c.run('type.setStyle', layer=lid, range=[0, len(text)], horizontalScale=round(hs * 100, 1))
    rest = k / hs
    if rest < 0.98:
        c.run('type.setStyle', layer=lid, size=round(size * max(0.85, rest), 2))


REFIT_FLOOR = 0.95  # refit_like: under this share of the base's size, its letters narrowed first (92 %, then 85 %)


def refit_like(c, layer, twin_info, text, log=print, grow=(1.12, 1.10), leading=1.15):
    """A translated text laid out again in its twin's place (the base language's layer): the breaks and the biggest
    size that fit there, as point text, centred on it. Copied as it was, a longer translation only shrank (tiny text in
    narrow balloons). -> the size set, or None."""
    tb = twin_info.get('bounds')
    fam = ((c.run('type.info', layer=layer) or {}).get('runs') or [{}])[0].get('style', {}).get('font_family')
    path = next((font_file(p) for f, p in font_index() if f == fam), None)
    if not tb or not path:
        return None
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    tsize = (((twin_info.get('runs') or [{}])[0] or {}).get('style') or {}).get('size_pt') or 0
    r = best_layout(text, path, tw * grow[0], th * grow[1], max(8.0, tsize * 1.15))
    if not r:
        return None
    sz, lines = r
    ppt = (c.run('type.info', layer=layer) or {}).get('pxPerPt') or 1.0
    hs = None
    if tsize and sz < REFIT_FLOOR * tsize * ppt:
        # (smaller than the base: its letters narrowed first, as a letterer does, the size kept; the Fire Punch c007
        # testers' PT came out smaller than the raw's letters)
        for k in (0.92, 0.85):
            r2 = best_layout(text, path, tw * grow[0] / k, th * grow[1], max(8.0, tsize * 1.15))
            if r2 and r2[0] > sz:
                sz, lines, hs = r2[0], r2[1], k
            if sz >= REFIT_FLOOR * tsize * ppt:
                break
    try:
        c.run('type.convertToPointText', layer=layer)
    except CapiError as e:
        if 'already point text' not in str(e):
            raise
    c.run('type.edit', layer=layer, text='\n'.join(lines))
    c.run('type.setStyle', layer=layer, size=round(sz / ppt, 2), leading=round(sz * leading / ppt, 2))
    if hs:
        c.run('type.setStyle', layer=layer, range=[0, len('\n'.join(lines))], horizontalScale=round(hs * 100, 1))
    nb = c.run('type.info', layer=layer).get('bounds')
    if nb:
        c.run('type.edit', layer=layer, move=[(tb[0] + tb[2]) / 2 - (nb[0] + nb[2]) / 2, (tb[1] + tb[3]) / 2 - (nb[1] + nb[3]) / 2])
    return sz


def original_centre(shapes):
    """The middle of a fragment's original lettering from its mask shapes (raw px), specks (under 2 % of the area)
    left out: a dot of dust far off moved the middle. None without shapes."""
    def area(sh):
        xs, ys = np.array(sh[0::2], float), np.array(sh[1::2], float)
        return 0.5 * abs(np.dot(xs, np.roll(ys, 1)) - np.dot(ys, np.roll(xs, 1)))
    shapes = [sh for sh in shapes if len(sh) >= 6]
    if not shapes:
        return None
    A = [area(sh) for sh in shapes]; tot = sum(A) or 1
    keep = [sh for sh, a in zip(shapes, A) if a >= 0.02 * tot] or shapes
    xs = [v for sh in keep for v in sh[0::2]]; ys = [v for sh in keep for v in sh[1::2]]
    return ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)


def centre_offset(bounds, centre, least=12.0):
    """The move (dx, dy) that puts a text's bounds [x0, y0, x1, y1] on `centre`; None when it is already within
    `least` px on both axes."""
    dx = centre[0] - (bounds[0] + bounds[2]) / 2
    dy = centre[1] - (bounds[1] + bounds[3]) / 2
    return None if abs(dx) <= least and abs(dy) <= least else (round(dx, 1), round(dy, 1))


def served_style(family, style=None):
    """The style a text in `family` can be set in, from the fonts Capikoma serves (fuentes/manifest.txt): `style` when
    the library has it, else the face nearest a Regular one; None for a family it doesn't serve. A family
    without a Regular face (CC Wild Words Int: Italic, Bold Italic) saved with no style has nothing for the browser's
    Capishot to load, and is drawn there in a fallback font."""
    faces = [st for fam, st, _ in served_faces() if fam == family]
    if not faces:
        return None
    want = (style or '').strip().lower()
    asked = next((x for x in faces if want and x.lower() == want), None)
    # else the face nearest a Regular one, as Capishot's render picks it (CC Wild Words Int: Italic, not Bold Italic)
    return asked or min(faces, key=face_distance)


def face_distance(style):
    """How far a style is from Regular: weight first (bold, heavy, black...), then slant (web/page-fonts.js too)."""
    s = str(style or '').lower()
    w = 3 if re.search(r'black|heavy|extra ?bold|ultra', s) else 1.5 if re.search(r'semi ?bold|demi', s) else 2 if 'bold' in s else 1 if re.search(r'light|thin', s) else 0
    return w * 2 + (1 if re.search(r'italic|oblique|ital\b', s) else 0)


def switch_font_if_missing(c, project, layer, text, log=print):
    """A type layer whose font lacks a letter of its text (a translation into a language the font doesn't cover)
    set in one that has them. -> the family set, or None."""
    fam = ((c.run('type.info', layer=layer) or {}).get('runs') or [{}])[0].get('style', {}).get('font_family')
    cur = next((x for x in font_index() if x[0] == fam), None)
    if not cur or not missing_glyphs(cur[1], text):
        return None
    alt = covered_font(project, cur[1], text, log)
    famalt = next((x[0] for x in font_index() if font_file(x[1]) == font_file(alt)), None)
    if famalt and famalt != fam:
        sty = served_style(famalt)
        c.run('type.setStyle', layer=layer, font=famalt, **({'fontStyle': sty} if sty else {}))
        return famalt
    return None


# marks a font may lack, and the ones that read the same in their place (first the font has wins)
STAND_INS = {'«': '“"', '»': '”"', '‹': "‘'", '›': "’'", '“': '"', '”': '"', '„': '"', '‘': "'", '’': "'", '—': '–-', '–': '-', '…': ('...',), '●': '•·'}


def stand_in_marks(font, text):
    """`text` with the quotes and dashes `font` has no glyph for set in ones it has («» as “” or "): a caption with
    «el sonido de las olas» in Latin Anime Ice, which has none, went whole to another font, in small letters."""
    gone = missing_glyphs(font, text)
    for ch in gone:
        alt = next((a for a in STAND_INS.get(ch) or () if not missing_glyphs(font, a)), None)
        if alt is not None:
            text = text.replace(ch, alt)
    return text


def covered_font(project, font, text, log=print):
    """`font`, or one that has every letter of `text`: the work's fonts of the same use first (its tags),
    then FALLBACK_FONT. A Portuguese text in a font without Õ Ç Ê came out with holes ("PREOCUPAÇ ES")."""
    if not missing_glyphs(font, text):
        return font
    # the work's own choice for it (`fallback` of the tag with that font): every PT text of a
    # work in the same font, not the nearest one each time
    tags_now = work_tags(project)
    for x in tags_now:
        if x.get('fallback') and x.get('font') and \
                os.path.basename(str(x['font'])).lower() == os.path.basename(font_file(font)).lower():
            alt = 'D:/biblioteca/fuentes/' + str(x['fallback'])
            if os.path.exists(font_file(alt)) and not missing_glyphs(alt, text):
                log(f'font without {missing_glyphs(font, text)!r}: {os.path.basename(font_file(alt))} instead (its tag\'s fallback)')
                return alt
    # one that leans like it (an italic narration in an upright fallback looked like another text): the house
    # fallback and the work's own fonts first, then the library's fonts of its folder, then any
    # the nearest by shape (stroke, slant, width: the library's measured features) that has every letter
    near = nearest_covering(font, text)
    if near:
        log(f'font without {missing_glyphs(font, text)!r}: {os.path.basename(font_file(near))} instead (the nearest in shape)')
        return near
    lean = font_leans(font)
    cands = [FALLBACK_FONT] + [x.get('font') for x in tags_now]
    cands = ['D:/biblioteca/fuentes/' + str(f) for f in cands if f]
    folder = os.path.dirname(font_file(font))
    lib = [p_ for _, p_ in font_index()]
    cands += [p_ for p_ in lib if os.path.dirname(font_file(p_)) == folder] + lib
    for want_same in (True, False):
        for f in cands:
            ff = font_file(f)
            if not os.path.exists(ff) or (want_same and font_leans(f) != lean):
                continue
            if not missing_glyphs(f, text):
                log(f'font without {missing_glyphs(font, text)!r}: {os.path.basename(ff)} instead')
                return f
    return font


def library_family(name):
    """The family name Capishot knows for `name`: a family of the library (any case), or a font file of it (its path
    under fuentes/ or its file name, with or without the extension). Unknown: SystemExit saying so."""
    n = str(name).strip()
    idx = font_index()
    for fam, _ in idx:
        if fam == n:
            return fam
    low = n.lower()
    for fam, _ in idx:
        if fam.lower() == low:
            return fam
    if low in font_aliases():
        return font_aliases()[low]
    base = os.path.splitext(os.path.basename(n.replace('\\', '/')))[0].lower()
    for fam, p_ in idx:
        if os.path.splitext(os.path.basename(str(p_).replace('\\', '/')))[0].lower() == base:
            return fam
    face = library_face(n)
    if face:
        return face[0]
    # (a file's other row in the manifest, the name the app has for it: the family it's known by here)
    for fam_, _, rel in served_faces():
        if fam_.lower() == low:
            file_ = os.path.basename(rel)
            for fam, p_ in idx:
                if os.path.basename(str(p_)) == file_:
                    return fam
    raise SystemExit(f'font {n!r} is not in the library (find_fonts lists the families; a file of fuentes/ works too)')


def library_face(name):
    """(family, style) when `name` names one face: a font file of the library (fuentes/manifest.txt's style for it)
    or a family and style ("SF Grunge Sans Italic"); None for a bare family. An agent's font "…-Italic.ttf" was set
    in the family's Regular face."""
    n = str(name).strip()
    base = os.path.splitext(os.path.basename(n.replace('\\', '/')))[0].lower()
    try:
        lines = open(os.path.join(os.environ.get('MANGAS_DIR', ROOT), 'fuentes', 'manifest.txt'), encoding='utf-8').read().splitlines()
    except OSError:
        return None
    rows = [[x.strip() for x in ln.split('|')] for ln in lines if ln.strip() and not ln.lstrip().startswith('#')]
    rows = [r for r in rows if len(r) >= 3 and r[0]]
    if any(r[0].lower() == n.lower() for r in rows) or n.lower() in font_aliases():
        return None
    for fam, st, rel in (r[:3] for r in rows):
        if os.path.splitext(os.path.basename(rel))[0].lower() == base:
            return fam, st or 'Regular'
    # (a family and style as detect's font hint and match_font say them, its file's extension put to it or its
    # spaces and hyphens otherwise: QP3's dn p001 "SecretOrigins Condensed BB Italic.ttf" refused twice)
    key = lambda t: re.sub(r'[^0-9a-z]', '', t.lower())
    bare = key(re.sub(r'\.(ttf|otf|ttc)$', '', n, flags=re.I))
    for fam, st, _ in (r[:3] for r in rows):
        if st and bare == key(f'{fam} {st}'):
            return fam, st
    return None


_FEATS = None


def nearest_covering(font, text):
    """The library font nearest `font` in shape (fontpick features: stroke, slant, advance; cached in
    .capikoma/font-features.json) that has every letter of `text`; None without those features."""
    global _FEATS
    if _FEATS is None:
        try:
            _FEATS = {k: v['f'] for k, v in json.load(open(os.path.join(ROOT, '.capikoma', 'font-features.json'), encoding='utf-8')).get('fonts', {}).items() if v.get('f')}
        except Exception:
            _FEATS = {}
    f0 = _FEATS.get(font)
    if not f0:
        return None
    def dist(f):
        return abs(f['sw'] - f0['sw']) / 0.03 + abs(f['slant'] - f0['slant']) / 4 + abs(f['adv'] - f0['adv']) / 0.08
    for d, path in sorted((dist(f), p_) for p_, f in _FEATS.items() if p_ != font):
        if d > 6:
            break
        if os.path.exists(font_file(path)) and not missing_glyphs(path, text):
            return path
    return None


_LEANS = {}


def font_leans(font):
    """Whether a font file leans (italic or oblique: its italic angle, or its name says so)."""
    ff = font_file(font)
    if ff not in _LEANS:
        try:
            from fontTools.ttLib import TTFont
            f = TTFont(ff, lazy=True, fontNumber=0)
            _LEANS[ff] = abs(float(f['post'].italicAngle)) > 0.5 or bool(f['OS/2'].fsSelection & 1)
        except Exception:
            _LEANS[ff] = bool(re.search(r'italic|oblique|\bint\b|slant', os.path.basename(ff), re.I))
    return _LEANS[ff]


def font_leans_family(family):
    """Whether a library family's font file leans (font_leans); False when the library has no such family."""
    path = next((p for f, p in font_index() if f == family), None)
    return bool(path) and font_leans(path)


SOUND_PIECE_LETTERS = 3  # a sound block of this many letters at most may be a piece of a word drawn apart (TH A DU MP, FSS SSS)


def grow_sound_boxes(blocks, img):
    """grow_sound_once until the boxes stop growing (a box that started on one OCR line, THOK's K, reaches its O and
    H the first time and its T the next: the owner's GPU run kept the T in English). In place."""
    for _ in range(4):
        before = [list(b['box']) for b in blocks]
        grow_sound_once(blocks, img)
        if [list(b['box']) for b in blocks] == before:
            break
    return blocks


def grow_sound_once(blocks, img):
    """Each sound's box grown over the rest of its letters (Fire Punch p062's FLOP: the reading's box held its O and
    P, the F and L above were left in English): the thick marks around it (sound_strokes' strokes, as thick as its
    own) chained to its letters, each within half a letter of the next. In place; the reading's other blocks' boxes
    are never entered."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    for b in blocks:
        # (one the OCR read part of: the reading's box went round what it read; a sound read with no line, spread
        # over the art, is sound_strokes' and its pieces')
        if b.get('role') != 'sound' or not b.get('lines'):
            continue
        x0, y0, x1, y1 = [int(v) for v in b['box']]
        bw, bh = x1 - x0, y1 - y0
        m = max(bw, bh)
        X0, Y0, X1, Y1 = max(0, x0 - m), max(0, y0 - m), min(W, x1 + m), min(H, y1 + m)
        dark = (g[Y0:Y1, X0:X1] < 110).astype(np.uint8)
        # (thin lines out first, a panel's border among them: p062's L ran into one and came with the whole border)
        tb = float(cv2.distanceTransform(dark, cv2.DIST_L2, 5)[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0].max() or 0)
        if tb < SOUND_THICK:
            continue
        r_ = max(1, int(0.5 * tb))
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
        if n < 2:
            continue
        dist = cv2.distanceTransform(dark, cv2.DIST_L2, 5)
        thick = np.zeros(n, np.float32)
        np.maximum.at(thick, lab.ravel(), dist.ravel())
        inside = lambda k: not (st[k, 0] + st[k, 2] < x0 - X0 or st[k, 0] > x1 - X0 or st[k, 1] + st[k, 3] < y0 - Y0 or st[k, 1] > y1 - Y0)
        own = [k for k in range(1, n) if inside(k) and thick[k] >= SOUND_THICK]
        if not own:
            continue
        t0 = max(thick[k] for k in own)
        own = [k for k in own if thick[k] >= SOUND_KEEP * t0]
        lh = float(np.median([max(st[k, 2], st[k, 3]) for k in own]))
        # (a component touching the window's edge is the drawing or a panel, never a letter)
        # (the page's own edge is no window edge: p006's THOK runs off the page)
        edge = lambda k: (st[k, 0] == 0 and X0 > 0) or (st[k, 1] == 0 and Y0 > 0) or (st[k, 0] + st[k, 2] >= X1 - X0 and X1 < W) or (st[k, 1] + st[k, 3] >= Y1 - Y0 and Y1 < H)
        # (a letter like its own: as thick, and no taller than a letter of that stroke gets, some 15 half-strokes;
        # its own measured whole, the opening broke p062's O in four)
        big = max(15 * tb, 1.6 * max(max(st[k, 2], st[k, 3]) for k in own))  # (or its own letters' height: thin hand strokes, p057's laugh)
        cand = [k for k in range(1, n) if k not in own and 0.6 * t0 <= thick[k] <= 1.6 * t0 and not edge(k)
                and max(st[k, 2], st[k, 3]) <= big and st[k, cv2.CC_STAT_AREA] <= 0.5 * big * big]
        lh = max(lh, 6 * tb)
        others = [o['box'] for o in blocks if o is not b]
        grew = True
        while grew:
            grew = False
            bx = [min(st[k, 0] for k in own), min(st[k, 1] for k in own), max(st[k, 0] + st[k, 2] for k in own), max(st[k, 1] + st[k, 3] for k in own)]
            for k in list(cand):
                gx_ = max(st[k, 0] - bx[2], bx[0] - (st[k, 0] + st[k, 2]), 0)
                gy_ = max(st[k, 1] - bx[3], bx[1] - (st[k, 1] + st[k, 3]), 0)
                if max(gx_, gy_) <= 0.35 * lh:
                    cx, cy = X0 + st[k, 0] + st[k, 2] / 2, Y0 + st[k, 1] + st[k, 3] / 2
                    if any(o[0] <= cx <= o[2] and o[1] <= cy <= o[3] for o in others):
                        cand.remove(k); continue
                    own.append(k); cand.remove(k); grew = True
        nb = [X0 + min(st[k, 0] for k in own), Y0 + min(st[k, 1] for k in own), X0 + max(st[k, 0] + st[k, 2] for k in own), Y0 + max(st[k, 1] + st[k, 3] for k in own)]
        nb = [int(v) for v in (min(nb[0], x0), min(nb[1], y0), max(nb[2], x1), max(nb[3], y1))]
        # (grown past four times its area: the drawing came with it, the box stays as read)
        if nb != [x0, y0, x1, y1] and (nb[2] - nb[0]) * (nb[3] - nb[1]) <= 4 * bw * bh:
            b['box'] = nb
            # (its letters, each cleaned with the rest (piece_letters); marks the opening broke apart, an O in four,
            # one again; the word lettered whole along them, sound_tilt)
            bxs = sorted([[X0 + st[k, 0], Y0 + st[k, 1], X0 + st[k, 0] + st[k, 2], Y0 + st[k, 1] + st[k, 3]] for k in own], key=lambda q: (q[1], q[0]))
            pcs = []
            for q in bxs:
                hit = next((p_ for p_ in pcs if max(q[0] - p_[2], p_[0] - q[2], q[1] - p_[3], p_[1] - q[3]) <= 0.2 * lh), None)
                if hit:
                    hit[:] = [min(hit[0], q[0]), min(hit[1], q[1]), max(hit[2], q[2]), max(hit[3], q[3])]
                else:
                    pcs.append(list(q))
            if pcs:
                b['grown'] = [[int(v) for v in p_] for p_ in pcs]
    return blocks


def laugh_groups(img, box):
    """A laugh's words as the raw draws them across `box` (raw px): its solid strokes (tone and drawing opened away)
    cut where they part clearly more than the letters of a word do, each group's box tight on its letters (the
    opening's radius given back). [] when fewer than two groups. The reading split p058's AH HA HA ... HA! a
    different way each run: these are the raw's own."""
    x0, y0, x1, y1 = [int(v) for v in box[:4]]
    x0, y0 = max(0, x0), max(0, y0)
    g = img[y0:y1, x0:x1]
    if g.size == 0:
        return []
    g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY) if g.ndim == 3 else g
    dk = (g < 90).astype(np.uint8)
    if not dk.any():
        return []
    dist = cv2.distanceTransform(dk, cv2.DIST_L2, 3)
    r = int(min(max(2, int(round(0.9 * np.percentile(dist[dist > 0], 99)))), 25))
    dk = cv2.morphologyEx(dk, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    e = np.diff(np.r_[0, (dk.sum(0) > 0).astype(int), 0])
    segs = list(zip(np.nonzero(e == 1)[0], np.nonzero(e == -1)[0]))
    if len(segs) < 2:
        return []
    gaps = [segs[i + 1][0] - segs[i][1] for i in range(len(segs) - 1)]
    cut = max(22.0, 3.0 * float(np.percentile(gaps, 30)))  # (letters of a word part by 6-21 px, words by 35-64: p058)
    groups, st = [], 0
    for i, gp in enumerate(gaps + [None]):
        if gp is None or gp > cut:
            gx0, gx1 = segs[st][0], segs[i][1]
            ys = np.nonzero(dk[:, gx0:gx1].any(1))[0]
            if len(ys):
                groups.append([x0 + int(gx0) - r, y0 + int(ys.min()) - r, x0 + int(gx1) + r, y0 + int(ys.max()) + r])
            st = i + 1
    if len(groups) < 2:
        return []
    # (a group whose letters the opening thinned to a sliver, p058's last HA!: as tall as most, on its own middle)
    mh = float(np.median([q[3] - q[1] for q in groups]))
    for q in groups:
        if q[3] - q[1] < 0.8 * mh:
            cy = (q[1] + q[3]) / 2
            q[1], q[3] = int(cy - 0.4 * mh), int(cy + 0.4 * mh)
    return groups


def word_groups(img, box):
    """The raw's words inside a sound piece's box, left to right (raw px boxes, the piece's height): its solid strokes
    (the tone and the drawing's lines opened away) cut where they part by a third of the piece's height or more. One
    box when nothing parts them (p058: a piece over two HAs is two)."""
    x0, y0, x1, y1 = [int(v) for v in box[:4]]
    x0, y0 = max(0, x0), max(0, y0)
    g = img[y0:y1, x0:x1]
    if g.size == 0:
        return [[x0, y0, x1, y1]]
    g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY) if g.ndim == 3 else g
    dk = (g < 90).astype(np.uint8)
    if not dk.any():
        return [[x0, y0, x1, y1]]
    dist = cv2.distanceTransform(dk, cv2.DIST_L2, 3)
    r = int(min(max(2, int(round(0.9 * np.percentile(dist[dist > 0], 99)))), 25))
    dk = cv2.morphologyEx(dk, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    prof = dk.sum(0) > 0
    xs = np.nonzero(prof)[0]
    if len(xs) == 0:
        return [[x0, y0, x1, y1]]
    out, st, last = [], xs[0], xs[0]
    for x in xs[1:]:
        if x - last > max(8, (y1 - y0) / 3):
            out.append([x0 + int(st), y0, x0 + int(last) + 1, y1]); st = x
        last = x
    out.append([x0 + int(st), y0, x0 + int(last) + 1, y1])
    return out


def words_as_pieces(blocks, img):
    """A sound of several words read as one line across the art (p058's HA HA HA! over the panel, OCR «MHH H»): when
    the raw draws its words apart, as many ink groups as words, each word is a piece where the raw has it (lettered
    across them, split_sound); one line set it as one huge ¡JA JA JA! over a balloon. In place."""
    gray = None
    for b in blocks:
        words = [w for w in str(b.get('source') or '').split() if re.search(r'\w', w)]
        x0, y0, x1, y1 = [int(v) for v in b['box']]
        if (b.get('role') not in ('sound', 'shout') or b.get('kind') in BALLOON_KINDS or b.get('pieces') or b.get('grown')
                or len(words) < 2 or (x1 - x0) < 1.0 * (y1 - y0)):
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if gray is None else gray
        # (the raw's solid strokes, the tone and the drawing's lines opened away, cut where they part most: as many
        # groups as words)
        dk = (gray[max(0, y0):y1, max(0, x0):x1] < 90).astype(np.uint8)
        if dk.size == 0 or not dk.any():
            continue
        dist = cv2.distanceTransform(dk, cv2.DIST_L2, 3)
        r = int(min(max(2, int(round(0.9 * np.percentile(dist[dist > 0], 99)))), 25))
        dk = cv2.morphologyEx(dk, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        prof = dk.sum(0) > 0
        segs, k = [], 0
        while k < len(prof):
            if prof[k]:
                e = k
                while e < len(prof) and prof[e]:
                    e += 1
                segs.append([k, e]); k = e
            else:
                k += 1
        if len(segs) < len(words):
            continue
        gaps = sorted(range(len(segs) - 1), key=lambda i: segs[i + 1][0] - segs[i][1], reverse=True)[:len(words) - 1]
        # (the cuts clearly wider than the gaps inside the words)
        rest = [segs[i + 1][0] - segs[i][1] for i in range(len(segs) - 1) if i not in gaps]
        if gaps and min(segs[i + 1][0] - segs[i][1] for i in gaps) < 1.5 * max(4.0, float(np.median(rest)) if rest else 4.0):
            continue
        cuts = sorted(gaps)
        groups, st = [], 0
        for i in cuts + [len(segs) - 1]:
            gx0, gx1 = segs[st][0], segs[i][1]
            # (the block's height: the opened strokes are only the letters' thickest parts)
            groups.append([x0 + gx0, y0, x0 + gx1, y1])
            st = i + 1
        b['pieces'] = [g + [len(re.sub(r'\W', '', w)) or 1] for g, w in zip(groups, words)]
        b['piece_texts'] = words
        b['role'] = 'sound'  # (in pieces where the raw has them: a laugh read as a voice too)
    return blocks


def lines_as_pieces(blocks):
    """A sound the OCR read in lines far apart (p054's YA ... NK across the panel): its lines are its pieces, each
    with its letters' count, lettered across them (split_sound). In place."""
    for b in blocks:
        rl = b.get('read_lines') or []
        if b.get('role') != 'sound' or len(rl) < 2 or b.get('pieces') or vertical_lines(b) is not None and column_text(b, b.get('source')):
            continue
        srt = sorted(rl, key=lambda l: l[0])
        lh = float(np.median([min(l[2] - l[0], l[3] - l[1]) for l in srt]))
        gaps = [max(srt[k + 1][0] - srt[k][2], 0) for k in range(len(srt) - 1)]
        if gaps and min(gaps) >= 1.0 * lh:
            tx = b.get('read_texts') or []
            b['pieces'] = [list(l) + [max(1, len(re.sub(r'\W', '', str(tx[rl.index(l)] if rl.index(l) < len(tx) else ''))) or int(round((l[2] - l[0]) / max(1, l[3] - l[1]))) or 1)] for l in srt]
            b['piece_texts'] = [str(tx[rl.index(l)]) if rl.index(l) < len(tx) else '' for l in srt]
    return blocks


def panel_between(gray, a, b):
    """Whether a panel's border runs between two boxes (raw px): a dark line across the gap between them, along the
    span both cover and past it (p056's THUMP and the FSSS below it in the next panel are two sounds)."""
    if gray is None:
        return False
    H, W = gray.shape[:2]
    def line_in(band, axis):
        if band.size == 0:
            return False
        dark = (band < 90).mean(axis=axis)
        return bool((dark > 0.85).any())
    if a[3] <= b[1] or b[3] <= a[1]:
        top, bot = (a, b) if a[3] <= b[1] else (b, a)
        x0, x1 = int(max(0, min(a[0], b[0]))), int(min(W, max(a[2], b[2])))
        return line_in(gray[int(top[3]):int(bot[1]), x0:x1], 1)
    if a[2] <= b[0] or b[2] <= a[0]:
        lef, rig = (a, b) if a[2] <= b[0] else (b, a)
        y0, y1 = int(max(0, min(a[1], b[1]))), int(min(H, max(a[3], b[3])))
        return line_in(gray[y0:y1, int(lef[2]):int(rig[0])], 0)
    return False


def drop_covering_sounds(blocks, log=print):
    """A sound box the reader drew over two or more sounds it also read on their own (p058's laugh: one box «MHH H»
    over three HA, each read too): a duplicate, out; joined with them it lettered AH¡AJA¡JA! over a balloon."""
    snd = [b for b in blocks if b.get('role') in ('sound', 'shout') and b.get('kind') not in BALLOON_KINDS]

    def inside(a, b):  # (a's middle in b, a smaller than b)
        cx, cy = (a['box'][0] + a['box'][2]) / 2, (a['box'][1] + a['box'][3]) / 2
        area = lambda q: (q['box'][2] - q['box'][0]) * (q['box'][3] - q['box'][1])
        return b['box'][0] <= cx <= b['box'][2] and b['box'][1] <= cy <= b['box'][3] and area(a) < 0.7 * area(b)
    out = []
    for b in snd:
        if sum(1 for a in snd if a is not b and inside(a, b)) >= 2:
            out.append(b)
    # (a laugh's HA read again inside a laugh read whole, p058's right side: lettered twice, two JAs on one HA; the
    # whole one gets a JA on each of the raw's groups)
    laugh = lambda q: re.fullmatch(r'[AH\s!¡.-]+', str(q.get('source') or '').upper()) and re.search(r'HA|AH', str(q.get('source') or '').upper())
    for a in snd:
        if laugh(a) and not any(a is o for o in out) and any(b is not a and laugh(b) and not any(b is o for o in out) and inside(a, b) for b in snd):
            out.append(a)
    if out:
        log(f'{len(out)} sound box(es) over sounds read on their own dropped: {[b.get("source") for b in out]}')
    return [b for b in blocks if not any(b is o for o in out)]


def join_sound_pieces(blocks, gray=None):
    """The reading's blocks with a sound drawn in pieces across the art (Fire Punch p048's TH / A / DU / MP, read as
    four sounds and translated as ¡P / U / M / !) joined into one block: its words and each language's joined, its box
    their union, `pieces` their boxes (the mask cleans each, the lettering sets the word across them, split_sound).
    Pieces: sounds on the art of a few letters on one line, each within its own height and a half of the next."""
    # (a sound the reading put twice, once where the OCR read its letters and once where it read none: the second is
    # no lettering. Fire Punch p022's CRUNCH came out again on the tree trunk)
    # (only right beside it: a sound repeated across the page, p061's three PLINKs, is three sounds)
    norm = lambda b: re.sub(r'\W', '', str(b.get('source') or '').upper())
    gap = lambda a, b: max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3], 0)
    read_ = [b for b in blocks if b.get('role') == 'sound' and b.get('lines') and norm(b)]

    said_ = [b for b in blocks if b.get('role') != 'sound' and b.get('lines') and norm(b)]

    # (a read sound whose box holds several pieces read apart, the same word each, p058's HA HA HA!: the pieces are the
    # sounds, the read one over all of them goes; it came out as one huge JAJAJA)
    def holds(o, b):
        t = 0.15 * (o['box'][3] - o['box'][1])
        return o['box'][0] - t <= b['box'][0] and o['box'][1] - t <= b['box'][1] and b['box'][2] <= o['box'][2] + t and b['box'][3] <= o['box'][3] + t
    wide = [o for o in read_ if sum(1 for b in blocks if b is not o and b.get('role') == 'sound' and norm(b) == norm(o) and holds(o, b)) >= 2]
    blocks = [b for b in blocks if b not in wide]
    read_ = [o for o in read_ if o not in wide]

    def echo(b):
        if b.get('lines') or not norm(b):
            return False
        if b.get('role') == 'sound':
            return any(norm(o) == norm(b) and gap(o['box'], b['box']) < 0.5 * (o['box'][3] - o['box'][1]) for o in read_)
        # (words the OCR reads nowhere there, the same as a block it read: p030's second PULL OUT! on the art)
        return any(norm(o) == norm(b) and o.get('role') == b.get('role') for o in said_)
    blocks = [b for b in blocks if not echo(b)]

    def short(b):
        src = str(b.get('source') or '')
        return b.get('role') == 'sound' and '\n' not in src.strip() and 0 < len(re.sub(r'\W', '', src)) <= SOUND_PIECE_LETTERS
    gap = lambda a, b: max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3], 0)
    idx = [k for k, b in enumerate(blocks) if short(b)]
    groups, used = [], set()
    for k in idx:
        if k in used:
            continue
        g = [k]; used.add(k)
        grew = True
        while grew:
            grew = False
            for j in idx:
                if j in used:
                    continue
                # (near, and of a size: p023's small R in the panel above is no piece of the big R R R)
                hj = blocks[j]['box'][3] - blocks[j]['box'][1]
                def reach(a, b):
                    # (on one row, alike in height: a word drawn apart along it, p056's FSS ... SSS)
                    ha, hb = a[3] - a[1], b[3] - b[1]
                    row = min(a[3], b[3]) - max(a[1], b[1]) >= 0.6 * min(ha, hb) and 0.8 <= ha / max(1, hb) <= 1.25
                    return (4.0 if row else 2.5) * max(ha, hb)
                if any(gap(blocks[j]['box'], blocks[m]['box']) <= reach(blocks[j]['box'], blocks[m]['box'])
                       and not panel_between(gray, blocks[j]['box'], blocks[m]['box'])
                       and 0.5 <= hj / max(1, blocks[m]['box'][3] - blocks[m]['box'][1]) <= 2 for m in g):
                    g.append(j); used.add(j); grew = True
        if len(g) >= 2:
            groups.append(sorted(g))
    if not groups:
        return blocks
    drop, out = set(), list(blocks)
    for g in groups:
        # (its pieces in the order they read across the page, along their wider spread: p058's AH before its HA)
        cx = [(blocks[k]['box'][0] + blocks[k]['box'][2]) / 2 for k in g]; cy = [(blocks[k]['box'][1] + blocks[k]['box'][3]) / 2 for k in g]
        g = [k for _, k in sorted(zip(cx if max(cx) - min(cx) >= max(cy) - min(cy) else cy, g))]
        bs = [blocks[k] for k in g]
        j = dict(bs[0])
        j['box'] = [min(b['box'][0] for b in bs), min(b['box'][1] for b in bs), max(b['box'][2] for b in bs), max(b['box'][3] for b in bs)]
        j['source'] = ''.join(str(b.get('source') or '').strip() for b in bs)
        for l in LANGS:
            if any(b.get(l) for b in bs):
                j[l] = ''.join(str(b.get(l) or '').strip() for b in bs)
        j['pieces'] = [list(b['box']) + [max(1, len(re.sub(r'\W', '', str(b.get('source') or ''))))] for b in bs]  # (with its letters' count)
        j['piece_of'] = bs  # (its pieces' blocks: their translation may still be coming, refresh_joined)
        j['piece_texts'] = [str(b.get('source') or '').strip() for b in bs]
        j['kind'] = 'free'
        for k_ in ('lines', 'read_lines', 'quads', 'read_texts', 'virtual', 'ai_box'):
            j.pop(k_, None)
        out[min(g)] = j
        drop.update(set(g) - {min(g)})
    return [b for k, b in enumerate(out) if k not in drop]


def balloon_lobes(gray, lines):
    """Which balloon each read line (raw px boxes) sits in: their regions, or, when the balloons touch (one white
    region, a chain of balloons), its lobes, the region eroded until the lines fall apart at the necks. -> [key per
    line] with at least two keys, or None (one balloon, or no region)."""
    keys = []
    for l in lines:
        r = region_for_box(gray, l)
        keys.append(tuple(int(v) for v in bbox_of(r)) if r is not None else None)
    if None in keys:
        return None
    if len(set(keys)) >= 2:
        return keys
    # (one region: lobes only where some lines sit side by side, never over each other; a balloon's lines overlap)
    side = any(min(a[2], b[2]) <= max(a[0], b[0]) for i, a in enumerate(lines) for b in lines[i + 1:])
    if not side:
        return None
    r = region_for_box(gray, lines[0])
    y0, y1, x0, x1 = bbox_of(r)
    sub = r[y0:y1, x0:x1].astype(np.uint8)
    cs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    full = np.zeros(sub.shape, np.uint8); cv2.drawContours(full, cs, -1, 1, -1)  # (its letters' holes filled)
    lh = float(np.median([l[3] - l[1] for l in lines]))
    for k in range(3, int(3 * lh) + 1, max(2, int(lh / 8))):
        er = cv2.erode(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        n, lab = cv2.connectedComponents(er)
        ids = []
        for l in lines:
            v = lab[max(0, int(l[1]) - y0):max(0, int(l[3]) - y0), max(0, int(l[0]) - x0):max(0, int(l[2]) - x0)]
            v = v[v > 0]
            ids.append(int(np.bincount(v).argmax()) if v.size else 0)
        if 0 in ids:
            return None  # (eroded past a line before the lobes came apart)
        if len(set(ids)) >= 2:
            return ids
    return None


def join_stacked_lines(blocks, gray):
    """Lines the reading gave as blocks of their own though they are one text (Fire Punch p048's caption
    «...SHE WAS» / «RETURNED» / «TO ASH.» as three "balloons": each was cleaned apart, Manga LaMa saw the next one's
    letters and drew ghosts of them): blocks of the same role one under the other, centred alike, a fraction of a
    line apart and in no balloons of their own, joined; each language's words joined line by line once they come
    (refresh_joined)."""
    def single(b):
        return b.get('role') != 'sound' and len(b.get('read_lines') or b.get('lines') or []) == 1 and '\n' not in str(b.get('source') or '').strip()
    out = []
    for b in sorted(blocks, key=lambda b: b['box'][1]):
        # (the nearest block above of its role: a sound between them in the page's order is no break)
        pi = next((i for i in range(len(out) - 1, -1, -1) if out[i].get('role') == b.get('role')), None)
        prev = out[pi] if pi is not None else None
        if prev is not None and single(b) and (prev.get('_stack') or single(prev)) and prev.get('role') == b.get('role'):
            a, c = prev['box'], b['box']
            lh = min(a[3] - a[1], c[3] - c[1]) if not prev.get('_stack') else prev['_lh']
            wide = max(a[2] - a[0], c[2] - c[0])
            near = -0.3 * lh <= c[1] - a[3] <= 0.6 * lh and abs((a[0] + a[2]) - (c[0] + c[2])) / 2 <= 0.25 * wide
            # (each in a balloon of its own: a light region around the whole line, not a letter's white inside)
            def holder(bx):
                r = region_for_box(gray, bx)
                if r is None:
                    return None
                y0, y1, x0, x1 = bbox_of(r)
                return (y0, y1, x0, x1) if x0 <= bx[0] + 2 and x1 >= bx[2] - 2 and y0 <= bx[1] + 2 and y1 >= bx[3] - 2 else None
            ha, hc = holder(a), holder(c)
            own = ha != hc  # (one balloon each, or one in a balloon and one not: two texts)
            if near and not own:
                if not prev.get('_stack'):
                    j = dict(prev, _stack=True, _lh=lh, piece_of=[prev], join_sep='\n')
                    for k_ in ('quads', 'virtual', 'read_texts', *LANGS):
                        j.pop(k_, None)
                    out[pi] = prev = j
                prev['piece_of'].append(b)
                prev['box'] = [min(a[0], c[0]), a[1], max(a[2], c[2]), c[3]]
                prev['ai_box'] = list(prev['box'])
                prev['lines'] = list(prev.get('lines') or []) + list(b.get('lines') or [])
                prev['read_lines'] = list(prev.get('read_lines') or []) + list(b.get('read_lines') or [])
                prev['source'] = str(prev.get('source') or '') + '\n' + str(b.get('source') or '')
                continue
        out.append(b)
    for b in out:
        b.pop('_stack', None); b.pop('_lh', None)
    return out


def refresh_joined(blocks):
    """A joined sound's words in each language from its pieces' (join_sound_pieces), once their translation came."""
    for b in blocks:
        bs = b.get('piece_of')
        if bs:
            for l in LANGS:
                if any(x.get(l) for x in bs):
                    b[l] = b.get('join_sep', '').join(str(x.get(l) or '').strip() for x in bs)


def word_and_dots(src):
    """A one-line source that is a short word with its dots, «LU...» or «...NA?», as the two lines the raw letters it
    in (["LU", "..."]); any other source as its own lines. p041's «LU...» read on one line was set 13 px across where
    the owner's is a column."""
    lines = [l for l in str(src or '').split('\n') if l.strip()]
    if len(lines) == 1:
        parts = re.findall(r'[.…]+|[^.…\s]+', lines[0].strip())
        if len(parts) == 2 and any(re.fullmatch(r'[.…]+', x) for x in parts) and len(re.sub(r'\W', '', lines[0])) <= 3:
            return parts
    # (and «...O / ...», «...THER!» read with the dots on the word's line: the raw's own lines, ... / O / ..., the
    # same column as the reading that gave them apart; p041's came out spaced across, «...¡N» cut off)
    parts = [re.findall(r'[.…]+|[^.…\s]+', l.strip()) for l in lines]
    flat = [x for ps in parts for x in ps]
    words = [x for x in flat if not re.fullmatch(r'[.…]+', x)]
    if (len(flat) > len(lines) and (len(lines) >= 2 or (len(flat) == 2 and re.fullmatch(r'[.…]+', flat[0]))) and len(words) == 1 and len(re.sub(r'\W', '', words[0])) <= 5
            and all(sum(1 for x in ps if not re.fullmatch(r'[.…]+', x)) <= 1 for ps in parts)):
        return flat
    return lines


def vertical_lines(b):
    """The block's read lines when every one is a column (at least 1.8 times as tall as wide), else None; [] when
    it has none (only a shout or a sound may then be a column, by its box)."""
    ls = b.get('read_lines') or b.get('lines') or []
    if not ls:
        # (a balloon the OCR read nothing of, its raw a letter a line between dots: p042's ... / O / ...)
        src0_ = [l for l in str(b.get('source') or '').split('\n') if l.strip()]
        x0_, y0_, x1_, y1_ = b['box']
        if len(src0_) >= 3 and all(len(re.sub(r'\W', '', l)) <= 1 for l in src0_) and (y1_ - y0_) >= 1.6 * (x1_ - x0_):
            return []
        # (or a short word with its dots, read «...O / ...» or «...THER!»: p041's balloons, 1.5 times as tall)
        wd0_ = word_and_dots(b.get('source'))
        if len(wd0_) >= 2 and max(len(re.sub(r'\W', '', l)) for l in wd0_) <= 5 and (y1_ - y0_) >= 1.5 * (x1_ - x0_):
            return []
        return [] if b.get('role') in ('shout', 'sound') else None
    if all((l[3] - l[1]) >= 1.8 * (l[2] - l[0]) for l in ls):
        return ls
    # (or a letter a line, read as lines of their own one under the other: p054's F / S / S / S / S / S)
    x0, y0, x1, y1 = b['box']
    # (or the raw's text a letter a line in a tall box, the OCR having read a piece of it: p013's M / M / P / H / ?!)
    src_ = [l for l in str(b.get('source') or '').split('\n') if l.strip()]
    if len(src_) >= 3 and all(len(re.sub(r'\W', '', l)) <= 1 for l in src_) and (y1 - y0) >= 1.6 * (x1 - x0):
        return []  # (from 1.6 times as tall: p042's ... / O / ... balloons are 1.8)
    # (a short word over lines of its own in a narrow box, LU / ...: p042's ¿LU? column; p041's read as «LU...»)
    wd_ = word_and_dots(b.get('source'))
    if len(wd_) >= 2 and max(len(re.sub(r'\W', '', l)) for l in wd_) <= 3 and (y1 - y0) >= 2.0 * (x1 - x0):
        return []
    srt = sorted(ls, key=lambda l: l[1])
    if len(srt) >= 3 and (y1 - y0) >= 2.5 * (x1 - x0) and all((l[2] - l[0]) <= 1.6 * (l[3] - l[1]) for l in srt) \
            and all(srt[k + 1][1] >= srt[k][1] + 0.5 * (srt[k][3] - srt[k][1]) for k in range(len(srt) - 1)):
        return []
    return None


def letter_look(m):
    """A letter's look from its ink mask: (width / height, the share of its box the ink fills, its lean: the ink's
    x over y second moment, 0 upright)."""
    m = np.asarray(m).astype(np.uint8)
    h, w = m.shape[:2]
    M = cv2.moments(m, True)
    return np.array([w / max(1, h), float(m.mean()), M['mu11'] / max(1e-6, M['mu02'])])


_GLYPH_LOOKS = {}


def glyph_look(path, ch):
    """letter_look of `ch` drawn in the font at `path` (D:/biblioteca/fuentes/…), or None."""
    k = (path, ch)
    if k not in _GLYPH_LOOKS:
        try:
            from PIL import Image as Image_, ImageDraw as ImageDraw_, ImageFont
            ft_ = ImageFont.truetype(font_file(path), 200)
            bb_ = ft_.getbbox(ch)
            cv_ = Image_.new('L', (max(1, bb_[2] - bb_[0]), max(1, bb_[3] - bb_[1])), 0)
            ImageDraw_.Draw(cv_).text((-bb_[0], -bb_[1]), ch, font=ft_, fill=255)
            _GLYPH_LOOKS[k] = letter_look(np.asarray(cv_) > 128)
        except Exception:  # noqa: BLE001
            _GLYPH_LOOKS[k] = None
    return _GLYPH_LOOKS[k]


def sound_library_fonts():
    """The library's onomatopoeia fonts (its ONOMATOPEYAS and 5. Onomatopeyas folders), as D:/biblioteca/fuentes/… paths."""
    root = os.path.join(os.environ.get('MANGAS_DIR', ROOT), 'fuentes')
    out = []
    for d in ('ONOMATOPEYAS', '5. Onomatopeyas'):
        try:
            names = sorted(os.listdir(os.path.join(root, d)))
        except OSError:
            continue
        out += [f'D:/biblioteca/fuentes/{d}/{n}' for n in names if n.lower().endswith(('.ttf', '.otf'))]
    return out


def solid_letters(img, box, n):
    """A sound's letters drawn apart over a hatched drawing (p055's F S S S S S: the strokes found it as one piece,
    joined through the hatching): the dark strokes opened at a few radii until `n` blobs of about one letter's size
    and shape stand out. -> [[x0, y0, x1, y1, 1]] left to right, or None."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = g.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box[:4]]
    pad = int(0.25 * (y1 - y0))
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    dark = (g[Y0:Y1, X0:X1] < 90).astype(np.uint8)
    for r in (5, 7, 9, 11):
        m = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        k, _, st, _ = cv2.connectedComponentsWithStats(m)
        cs = [st[i] for i in range(1, k) if st[i][4] >= (2 * r) ** 2 * 4 and 0.4 <= st[i][2] / max(1, st[i][3]) <= 1.4]
        if len(cs) < n:
            continue
        hm = float(np.median([c[3] for c in cs]))
        cs = [c for c in cs if 0.75 * hm <= c[3] <= 1.3 * hm]
        if len(cs) == n:
            return sorted([[int(c[0] + X0), int(c[1] + Y0), int(c[0] + c[2] + X0), int(c[1] + c[3] + Y0), 1] for c in cs], key=lambda q: q[0])
    return None


def columns_of(b, text):
    """Shouts lettered as columns side by side in one block (a letter a line each, GUUH! / OOOH!): [(box raw px, its
    line of the translation)], each the raw's own column (its read line), else the box cut evenly right to left.
    None for any other."""
    src = [l for l in str(b.get('source') or '').split('\n') if l.strip()]
    tl = [l for l in str(text or '').split('\n') if l.strip()]
    k = len(src)
    x0, y0, x1, y1 = b['box']
    vl = vertical_lines(b)
    if vl is None or k < 2 or len(tl) != k or k > 4 or any(len(re.sub(r'\W', '', l)) > 8 or ' ' in l.strip() for l in src):
        return None
    # (lines of dots are no columns: p042's ... / O / ... is one balloon's column, cut in three it came out 17 px)
    if sum(1 for l in src if re.sub(r'\W', '', l)) < 2:
        return None
    if len(vl) == k:
        return [(list(vl[j]), tl[j]) for j in range(k)]
    w = (x1 - x0) / k
    if vl or (y1 - y0) < 2.5 * w:
        return None
    return [([x1 - (j + 1) * w, y0, x1 - j * w, y1], tl[j]) for j in range(k)]


def column_text(b, text):
    """A block lettered in a column, a letter a line (a box at least 2.5 times as tall as wide, one short word): its
    translation set the same way, the marks too (¡ / A / A / H / !). None for any other."""
    x0, y0, x1, y1 = b['box']
    src = re.sub(r'\s+', '', str(b.get('source') or ''))
    t = re.sub(r'\s+', '', str(text or ''))
    src_l_ = word_and_dots(b.get('source'))
    # (a short word over lines of its own, LU / ...: a column from twice as tall as wide)
    tall_ = (1.6 if len(src_l_) >= 3 and all(len(re.sub(r'\W', '', l)) <= 1 for l in src_l_)
             else 2.0 if len(src_l_) >= 2 and max(len(re.sub(r'\W', '', l)) for l in src_l_) <= 3 else 2.5)
    if not t or not src or (y1 - y0) < tall_ * (x1 - x0) or len(re.sub(r'\W', '', src)) > 12 or len(t) > 16 or vertical_lines(b) is None:
        return None
    w_ = re.sub(r'[^\w ]', ' ', str(text or '')).split()
    # (a short shout stays a column though, the owner's p067 ¿P / O / R / Q / U / É? for the raw's W / H / Y / ?)
    shout_ = b.get('role') == 'shout' and len(''.join(w_)) <= 8
    if len(w_) > 1 and any(len(x) > 1 for x in w_) and not shout_:
        return None  # (a word turned to words, PLEASE → POR FAVOR: laid out as words, not a letter a line)
    # (lines of dots alone are no column of their own: p042's BRO / ... is one column)
    lettered_ = [l for l in src_l_ if re.sub(r'\W', '', l)]
    if len(lettered_) > 1 and not all(len(re.sub(r'\W', '', l)) <= 1 for l in src_l_):
        return None  # (columns side by side are columns_of's: p007's HFFF! / UUH! became one column)
    if b.get('role') == 'sound' and block_tilt(b) is not None:
        return None  # (a sound's letters running down at a slant, p056's PLINK: one word turned along them, sound_tilt)
    if '\n' in str(text or '').strip() and len([x for x in str(text).split() if re.sub(r'[.…]', '', x)]) > 1:
        return None  # (lines of dots aren't words: p042's ... / NO / ... is a column, N / O, as the owner's)
    # (a run of dots is one line, as the owner's «HER / ...»: three lines of a dot each made the letters tiny)
    out_, k_ = [], 0
    while k_ < len(t):
        if t[k_] in '.…':
            e_ = k_
            while e_ < len(t) and t[e_] in '.…':
                e_ += 1
            out_.append(t[k_:e_]); k_ = e_
        else:
            out_.append(t[k_]); k_ += 1
    return '\n'.join(out_)


def split_sound(src, text, pieces):
    """A sound's translation cut into its raw's pieces (sound_strokes' boxes, raw px): [(box, its part)] in the
    order the raw's pieces read (along their wider spread: B L A M left to right, TH A DU MP down), each piece with
    as many letters of the translation as it has of the original (a piece's letters by its shape: one tall letter,
    two side by side), ¡ ¿ with the first and ! ? with the last. None when there are fewer letters than pieces."""
    if not pieces or len(pieces) < 2:
        return None
    cx = [(b[0] + b[2]) / 2 for b in pieces]; cy = [(b[1] + b[3]) / 2 for b in pieces]
    order = sorted(range(len(pieces)), key=(lambda k: cx[k]) if max(cx) - min(cx) >= max(cy) - min(cy) else (lambda k: cy[k]))
    pcs = [pieces[k] for k in order]
    t = ' '.join(str(text or '').split())
    head = re.match(r'^[¡¿"«(]*', t).group(0)
    tail = re.search(r'[!?.…"»)]*$', t).group(0)
    core = t[len(head):len(t) - len(tail)] if tail else t[len(head):]
    letters = [ch for ch in core if ch.isalnum()]
    if not letters:
        return None
    # (a piece's letters: as sound_strokes counted them, else by its shape: as wide as tall is one, twice two)
    est = [int(b[4]) if len(b) > 4 else max(1, int(round((b[2] - b[0]) / max(1.0, b[3] - b[1]) * 1.1))) for b in pcs]
    pcs = [list(b[:4]) for b in pcs]
    # (letters of one word drawn apart, SNAP's: no pieces; a word spread across the art, B  L  A  M: pieces; the
    # pieces taken as one keep their letters' count)
    gap = lambda a, b: max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3], 0)
    k = 0
    while k < len(pcs) - 1:
        a, b = pcs[k], pcs[k + 1]
        if gap(a, b) < 0.25 * min(a[3] - a[1], b[3] - b[1]):
            pcs[k:k + 2] = [[min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]]
            est[k:k + 2] = [est[k] + est[k + 1]]
        else:
            k += 1
    if len(pcs) < 2:
        return None
    while len(pcs) > len(letters):
        # (fewer letters than pieces, BLAM as ¡PUM!: the smallest piece's place left empty, cleaned, as the owner's
        # Fire Punch p022 left BLAM's A)
        k = min(range(len(pcs)), key=lambda k: (pcs[k][2] - pcs[k][0]) * (pcs[k][3] - pcs[k][1]))
        del pcs[k]; del est[k]
    if len(pcs) < 2:
        return None
    src_n = len(re.sub(r'\W', '', str(src or ''))) or sum(est)
    # (a short translation with fewer letters than the raw, THUMP as ¡TOC!: whole on the raw's biggest piece, as the
    # owner's p056; cut in two it read «TO / TOC»)
    if len(pcs) == 2 and len(letters) <= 4 and len(letters) < src_n:
        k = max(range(len(pcs)), key=lambda k: (est[k], (pcs[k][2] - pcs[k][0]) * (pcs[k][3] - pcs[k][1])))
        return [(pcs[k], t)]
    if sum(est) != src_n and src_n >= len(pcs):
        est = [e * src_n / sum(est) for e in est]
    tot = float(sum(est)); cum = 0.0; cuts = [0]
    for e in est[:-1]:
        cum += e
        cuts.append(int(round(cum / tot * len(letters))))
    cuts.append(len(letters))
    for k in range(1, len(cuts)):
        cuts[k] = max(cuts[k], cuts[k - 1] + 1)
    for k in range(len(cuts) - 2, 0, -1):
        cuts[k] = min(cuts[k], cuts[k + 1] - 1)
    parts = [''.join(letters[cuts[k]:cuts[k + 1]]) for k in range(len(pcs))]
    if any(not p_ for p_ in parts):
        return None
    parts[0] = head + parts[0]; parts[-1] = parts[-1] + tail
    return list(zip(pcs, parts))


def typeset_items(project, ch, pg, lang, items, page_png, raw, work):
    """Lays out transient items (raw px boxes) with typeset.py; nothing is stored but the PSD layers. A text whose
    font lacks one of its letters takes a font that has them (covered_font)."""
    base_font = font_roles(project)['dialogue']
    for it in items:
        if isinstance(it.get('text'), str):
            it['text'] = stand_in_marks(it.get('font') or base_font, it['text'])
        it['font'] = covered_font(project, it.get('font') or base_font, it.get('text') or '')
    doc = {'font': base_font, 'size': 14, 'items': items}
    jp = os.path.join(work, f'items_{lang}.json'); json.dump(doc, open(jp, 'w', encoding='utf-8'), ensure_ascii=False)
    return typeset_steps(project, ch, pg, lang, jp, page_png, raw)


def hide_in_shapes(c, layer, shapes, s, density, feather, hard=False):
    """A layer mask on a text layer that hides it inside `shapes` (raw px polygons) at `density` %, softened by
    `feather` raw px; `hard`: a drawing in front of the text (a wall), its edge sharp: the mask hides the layer's
    effects too (by default Photoshop draws the outline around what the mask leaves: q14's "Tap" behind the wall
    got an outline along the cut that read as a fade). The mask stays where it is when the text moves."""
    first = True
    for sh in shapes:
        pts = [[float(sh[i]) * s, float(sh[i + 1]) * s] for i in range(0, len(sh) - 1, 2)]
        if len(pts) >= 3:
            c.run('select.lasso', points=pts, mode='replace' if first else 'add', antiAlias=True)
            first = False
    if first:
        return False
    c.run('layer.layerMask.hideSelection', layer=layer)
    c.run('select.deselect')
    c.run('layer.layerMask.edit', layer=layer, density=float(density), feather=float(feather) * s)
    c.run('layer.layerMask.linked', layer=layer, linked=False)
    if hard:
        c.run('layer.layerStyle.blendingOptions', layer=layer, layerMaskHidesEffects=True)
    return True


def scaled_leading(st, new_pt):
    """A fixed leading (pt) scaled with a size change from st['size_pt'] to new_pt; None for auto leading."""
    old, lead = st.get('size_pt'), st.get('leading_pt')
    if not old or not lead:
        return None
    return round(float(lead) * float(new_pt) / float(old), 2)


ADD_TEXT_LAYOUT = ('size', 'width', 'lock', 'leading', 'tracking', 'align', 'bold', 'color', 'stroke', 'rotate', 'skew', 'markcolor')


# the edit ops an outside agent may send (the agent API's edit endpoint, agentapi.rs's allowed ones that change the page)
AGENT_EDIT_OPS = {'text', 'add_text', 'delete', 'visible', 'rename', 'fade', 'outline', 'clean', 'erase', 'bubble_clean', 'clean_fragment', 'reclean',
                  'fit', 'recenter', 'revert', 'ai_remove'}


WORK_STALE_S = 3600  # an edit's folder this old is no edit's any more: one that failed half way left it (500 MB each)


def sweep_work(wdir, now=None):
    """The edits' folders an edit that failed half way left behind (its composite, its pieces: a work of agents grew
    13 GB in two hours), gone. -> how many."""
    import shutil
    now = now or time.time()
    gone = 0
    try:
        names = os.listdir(wdir)
    except OSError:
        return 0
    for nm in names:
        p = os.path.join(wdir, nm)
        try:
            if nm.startswith('edit-') and os.path.isdir(p) and now - os.path.getmtime(p) > WORK_STALE_S:
                shutil.rmtree(p, ignore_errors=True)
                gone += 1
        except OSError:
            pass
    return gone


def cmd_edit(project, ch, pg, ops, by='human', log=print):
    """ops: list of
      {"op":"text","group":"lang_es","name":"fragment_3_1", "text"?, "font"?, "size"?, "color"?, "dx"?, "dy"?, "bold"?, "hscale"? (%), "point"? (point text: no box re-wrap), "leading"? (line pitch / size)}
      {"op":"delete","group","name"}            {"op":"visible","group","name","visible"}
      {"op":"fade","group","name","shapes":[raw px polygons],"density"?:65,"feather"?:2,"hard"?}  (seen through a balloon; hard: behind a drawing)
      {"op":"genclean","model":"nano-banana|nano-banana-pro|gpt-image","zones"?:[[x0,y0,x1,y1]],"whole"?:bool,"prompt"?}
        (lettering/logos/watermarks removed by an image model; default zones = the mask's fragments)
      {"op":"outline","points":[[x,y],...] | "ellipse":[cx,cy,w,h,angle],"box":[x0,y0,x1,y1],"thickness"?:5,"color"?:[r,g,b],"erase"?:10}
        (a balloon's outline redrawn in the box, where the clean broke it)
      {"op":"rename","group","name","to"}
      {"op":"clean","fragment"?:N,"shapes":[raw px shapes],"method"?:"auto|ai|fill|pattern|whole"}
      {"op":"add_text","lang","fragment"?:N,"box":[raw px],"text","role"?,"free"?, layout options of typeset.py:
       "size"? (letter size, raw px), "width"? (line measure, raw px), "lock"? (keep that size), "leading"?,
       "rotate"? (degrees), "color"?, "stroke"?, "bold"?, "font_file"? (a font under fuentes/),
       "markcolor"? ([r,g,b]: the colour of the *marked* letters of the text), ...}
    Coordinates in raw px (the PSD is the raw x scale)."""
    P = proj_dir(project); raw = raw_path(project, ch, pg); psd = psd_path(project, ch, pg)
    if not os.path.exists(psd):
        raise SystemExit('the page has no PSD yet')
    wdir = os.path.join(P, '.capikoma', 'work'); makedirs_for(os.path.join(wdir, 'x'))
    sweep_work(wdir)
    work = tempfile.mkdtemp(prefix=f'edit-{pg}-', dir=wdir)
    raw_img = rd(raw)
    save_tags = {'only': None, 'extra': set()}
    # the fragments waiting for the browser change only once the PSD is saved (a failed edit loses none)
    pend = {'add': [], 'drop': set(), 'clear': False}
    type_ground = [None, None]

    def waiting_names():
        """The clean names waiting for Manga LaMa: the page's (not dropped here) and the ones added in this edit."""
        try:
            cur = [] if pend['clear'] else [x['name'] for x in json.load(open(pending_path(project, ch, pg), encoding='utf-8'))]
        except Exception:
            cur = []
        return [nm for nm in cur if nm not in pend['drop']] + [x['name'] for x in pend['add']]

    def waiting_entries():
        """waiting_names' entries ({name, box [x, y, w, h] PSD px, ...})."""
        try:
            cur = [] if pend['clear'] else json.load(open(pending_path(project, ch, pg), encoding='utf-8'))
        except Exception:
            cur = []
        return [x for x in cur if x.get('name') not in pend['drop']] + list(pend['add'])

    def lama_next(c, w_, drawn=None):
        """After a pass of Manga LaMa over a big mask landed (`w_` its entry; `drawn`: what a later pass drew,
        again_whole): pass 2 takes pass 1's clean away, and the next pass is queued (lama_again). -> the page as it is
        now."""
        try:
            meta_, m_ = aimask_load(project, ch, pg, w_['mask'])
        except (ValueError, OSError):
            return None
        if w_.get('again') == 2 and w_.get('first'):
            for old in [x for x in tree(c)['clean']['children'] if x['name'] == w_['first']]:
                c.run('layer.select', layer=old['id']); c.run('layer.delete')
        img_ = composite(c, work)
        if tuple(m_.shape) != img_.shape[:2]:
            return img_
        H_, W_ = m_.shape
        raw_ = raw_img if raw_img.shape[:2] == m_.shape else cv2.resize(raw_img, (W_, H_), interpolation=cv2.INTER_CUBIC)
        N_ = int(w_.get('n') or 0) or int(FRAG.match(w_['name']).group(1))
        nxt = lama_again(w_, m_, raw_, img_, N_, next_k(tree(c), 'clean', N_, waiting_names()), s, drawn if drawn is not None and drawn.shape == m_.shape else None)
        if nxt is None or nxt['again'] == 3:
            aimask_mark(project, ch, pg, w_['mask'], again='done')
        if nxt is None:
            return img_
        # (the cleans its passes made: review finds the mask that ran by them)
        aimask_mark(project, ch, pg, w_['mask'], passes=list(dict.fromkeys(list(meta_.get('passes') or [w_['name']]) + [nxt['name']])))
        pend['add'] += typed_entries(tree(c), [nxt])
        log(f"{nxt['name']}: Manga LaMa's pass {nxt['again']} over mask {w_['mask']} ({'where pass 1 came out smooth' if nxt['again'] == 2 else 'the rest, round pass 2'}) queued")
        trace(stage='clean', n=N_, k=nxt['k'], method='lama', state='pending', box=nxt['box'], mask=w_['mask'])
        return img_

    def propose(op, later, shape, source, keep_=None):
        """An agent's op (`propose`): what it would have left for Manga LaMa (`later`'s entries) kept instead as AI
        masks for the agent to check and queue itself (ai_remove), or queued now when it approved them already
        (`approve`). The ids go on the op (`proposed`)."""
        for e in later:
            m = e.get('mask')
            if m is None:
                m = np.zeros(shape, np.uint8)
                for pl in e['polys']:
                    cv2.fillPoly(m, [np.array(pl, np.int32).reshape(-1, 2)], 255)
            if m.any() and not e.get('brushed'):
                # (the letters a clean tool left, painted over as a letterer would: one solid stroke)
                m = aimask_brush(m, s, keep_)
            if m.any():
                meta = aimask_save(project, ch, pg, m, s, by, source, e['n'])
                op.setdefault('proposed', []).append(meta['id'])
                log(f"{source}: Manga LaMa not run: proposed AI mask {meta['id']} ({meta['px']} px, box {meta['box']} raw px)")
                trace(stage='clean', n=e['n'], k=e['k'], method='lama', state='proposed', box=e['box'], mask=meta['id'])
        if op.get('approve'):
            for mid in op.get('proposed') or []:
                do({'op': 'ai_remove', 'mask': mid})
    with Capi(P) as c:
        open_psd(c, psd)
        doc = c.inspect(); s = page_scale(doc['width'], raw_img.shape[1])
        img = None
        before = {g: {x['id'] for x in v.get('children', [])} for g, v in tree(c).items() if g.startswith('lang_')}
        # (a tool's edit: its layers as the session had them right before it and right after it, read inside this
        # same hold of the session, for the server to tell the change as ops; a cache read before the job waited
        # missed what live ops changed meanwhile)
        trees_out = os.environ.get('CAPIKOMA_JOB_TREES')
        tree0 = layer_tree(c) if trees_out else None
        def do(op):
            """One op of the list; the AI agent (agent.py) runs its own through it, one at a time, in this same
            session (the PSD is saved once, at the end)."""
            nonlocal img
            t = tree(c); kind = op.get('op')
            if kind == 'text':
                l = find(t, op['group'], op['name'])
                inf0 = c.run('type.info', layer=l['id']) or {}
                # (a leaned text's lines stand up again on the axis it had, whatever the op changed: upright_lines)
                al0 = lines_align(inf0)
                st0 = ((inf0.get('runs') or [{}])[0] or {}).get('style') or {}
                if op.get('point'):
                    # point text: the lines break only where the text says (a paragraph box re-wraps a word in two)
                    try:
                        c.run('type.convertToPointText', layer=l['id'])
                    except CapiError as e:
                        if 'already point text' not in str(e):
                            raise
                # (`stroke` false or null takes the outline off, as {"size": 0}: false raised a TypeError, null did nothing)
                if 'stroke' in op:
                    set_outline(c, l['id'], op['stroke'] if isinstance(op['stroke'], dict) else {'size': 0}, s)
                if 'text' in op:
                    # its font lacks a letter of the new text: a quote or dash it has in its place, else a font
                    # that has them (the family name for Capishot)
                    # (its own face's file: the family's first face lacked what its Bold Italic has)
                    path0 = run_font_path(st0)
                    cur = (st0.get('font_family'), path0) if path0 else next((x for x in font_index() if x[0] == st0.get('font_family')), None)
                    if cur and not op.get('font'):
                        op = dict(op, text=stand_in_marks(cur[1], str(op['text'])))
                    c.run('type.edit', layer=l['id'], text=op['text'])
                    if cur and missing_glyphs(cur[1], op['text']) and not op.get('font'):
                        alt = covered_font(project, cur[1], op['text'], log)
                        famalt = next((x[0] for x in font_index() if font_file(x[1]) == font_file(alt)), None)
                        if famalt:
                            op = dict(op, font=famalt)
                if op.get('font'):
                    # a family name, or a file of the library (the rules name files: "Latin Anime Ice.ttf" is the
                    # family Latin Anime Ace); an unknown one is said, never drawn silently in a fallback face. A
                    # file or "Family Style" names its face too ("SF Grunge Sans Italic" stays italic)
                    face = None if op.get('fontStyle') else library_face(op['font'])
                    op = dict(op, font=library_family(op['font']), **({'fontStyle': face[1]} if face else {}))
                if 'text' in op:
                    # (new words keep the slants and faux bold their first run had: letter_items' fit answered bold true on a text that had lost it)
                    op = {**({'bold': True} if st0.get('faux_bold') else {}), **({'italic': True} if st0.get('faux_italic') else {}), **op}
                style = {k: op[k] for k in ('font', 'size', 'color') if op.get(k) not in (None, '')}
                if op.get('fontStyle'):
                    style['fontStyle'] = op['fontStyle']
                if style.get('font') and not style.get('fontStyle'):
                    # another family keeps the face it had (an italic narration stays italic) when the family has it
                    cur_sty = ((((c.run('type.info', layer=l['id']) or {}).get('runs') or [{}])[0] or {}).get('style') or {}).get('font_style')
                    if cur_sty and served_style(style['font'], cur_sty) == cur_sty:
                        style['fontStyle'] = cur_sty
                if style.get('font'):
                    # in a face the library serves (a family without a Regular one needs its style named)
                    sty = served_style(style['font'], style.get('fontStyle'))
                    if sty:
                        style['fontStyle'] = sty
                if 'bold' in op:
                    style['fauxBold'] = bool(op['bold'])
                if 'italic' in op:
                    # a slant put on by hand (Capishot's faux italic): the agent's tools set it, and only this takes it off
                    style['fauxItalic'] = bool(op['italic'])
                if op.get('hscale'):
                    # horizontal scale (%): taller letters in the same width, as letterers do for a wide title
                    style['horizontalScale'] = float(op['hscale'])
                if 'size' in style:
                    # raw px -> PSD px -> pt (the PSD's resolution may make a pt more than a px)
                    inf = c.run('type.info', layer=l['id']) or {}
                    ppt = inf.get('pxPerPt') or 1.0
                    style['size'] = float(style['size']) * s / ppt
                    # the line spacing goes with the size (a fixed leading left the lines overlapping when it grew)
                    lead = scaled_leading(((inf.get('runs') or [{}])[0] or {}).get('style') or {}, style['size'])
                    if lead and 'leading' not in op:
                        style['leading'] = lead
                if op.get('leading'):
                    # line pitch as a share of the size (1.15 = the scan's tight lettering)
                    size_pt = style.get('size') or (((c.run('type.info', layer=l['id']) or {}).get('runs') or [{}])[0].get('style') or {}).get('size_pt')
                    if size_pt:
                        style['leading'] = round(float(size_pt) * float(op['leading']), 2)
                if style:
                    # a new size, width, font or leading grows the text from its corner: it is kept centred where it was
                    # (a leading alone too: review's "leading, then center_in_balloon" took QP4's facil p001 item 4
                    # and the bench's facil p002 "¿MM?" onto the balloon's outline, undone each round)
                    keep_c = any(k in style for k in ('size', 'horizontalScale', 'font', 'leading')) and not op.get('anchor_corner')
                    b0 = (c.run('type.info', layer=l['id']) or {}).get('bounds') if keep_c else None
                    c.run('type.setStyle', layer=l['id'], **style)
                    b1 = (c.run('type.info', layer=l['id']) or {}).get('bounds') if b0 else None
                    if b0 and b1:
                        mv = [(b0[0] + b0[2]) / 2 - (b1[0] + b1[2]) / 2, (b0[1] + b0[3]) / 2 - (b1[1] + b1[3]) / 2]
                        if abs(mv[0]) > 0.5 or abs(mv[1]) > 0.5:
                            c.run('type.edit', layer=l['id'], move=mv)
                if op.get('dx') or op.get('dy'):
                    c.run('type.edit', layer=l['id'], move=[float(op.get('dx', 0)) * s, float(op.get('dy', 0)) * s])
                # (a size asked for is kept: the person or the agent chose it; only new text alone is fitted)
                if 'text' in op and not op.get('nofit') and op.get('size') in (None, ''):
                    fit_group(c, project, ch, pg, op['group'], work, log, names=[op['name']])
                upright_lines(c, l['id'], al0)
            elif kind == 'delete':
                l_ = next((x for x in t.get(op['group'], {}).get('children', []) if x['name'] == op['name']), None)
                if l_ is None and op['group'] == 'clean' and op['name'] in waiting_names():
                    # only waiting for Manga LaMa (no layer yet): taken off the wait
                    pend['drop'].add(op['name'])
                    pend['add'] = [x for x in pend['add'] if x['name'] != op['name']]
                    log(f"{op['name']}: taken off the wait for Manga LaMa")
                    return
                if l_ is None and not str(by).startswith('agente'):
                    # (a person's editor deleting what someone else removed a moment before: already done, no failed job;
                    # an agent is told, its name was wrong)
                    log(f"{op['group']}/{op['name']}: already gone")
                    return
                if l_ is None:
                    raise SystemExit(f"no layer {op['group']}/{op['name']} (page lists them)")
                c.run('layer.select', layer=l_['id'])
                c.run('layer.delete')
                if op['group'] == 'clean':
                    pend['drop'].add(op['name'])
                    m = FRAG.match(op['name'] or '')
                    # (the item's record goes with its last clean: another layer of it, or its wait for Manga LaMa, keeps it)
                    rest = [x['name'] for x in tree(c).get('clean', {}).get('children', [])] + waiting_names()
                    if m and not any(fragment_n(x) == int(m.group(1)) for x in rest if x != op['name']):
                        pend.setdefault('mask_drop', []).append(int(m.group(1)))
            elif kind == 'fade':
                # a text seen through a translucent balloon (a title the raw draws behind the balloons): a layer mask
                # hides it inside the shapes at `density` % (100 = gone), softened by `feather` raw px
                # (`hard`: the drawing in front of a text, a wall: no feather, and the mask hides its outline too)
                hide_in_shapes(c, find(t, op['group'], op['name'])['id'], op['shapes'], s, float(op.get('density', 65)),
                            0.0 if op.get('hard') else float(op.get('feather', 2)), bool(op.get('hard')))
            elif kind == 'outline':
                # a balloon's outline drawn again where the clean broke it (Manga LaMa redraws thin lines as smudges):
                # inside `box`, a band along the ellipse is filled from around it and the arc is drawn on it, antialiased
                if img is None:
                    img = composite(c, work)
                x0, y0, x1, y1 = [int(round(float(v) * s)) for v in op['box']]
                H_, W_ = img.shape[:2]
                x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W_, x1), min(H_, y1)
                band = np.zeros(img.shape[:2], np.uint8)
                # the outline: a curve of points (fitted on the outline around the damage), or an ellipse
                pts_ = np.array([[float(x) * s, float(y) * s] for x, y in op['points']], np.float32) if op.get('points') else None
                def draw_(canvas, value, width, aa=False):
                    if pts_ is not None:
                        cv2.polylines(canvas, [np.round(pts_ * 16).astype(np.int32)], False, value, width, cv2.LINE_AA if aa else cv2.LINE_8, 4)
                    else:
                        cx, cy, ew, eh, ang = [float(v) for v in op['ellipse']]
                        cv2.ellipse(canvas, (int(round(cx * s)), int(round(cy * s))), (int(round(ew * s / 2)), int(round(eh * s / 2))), ang, 0, 360, value, width, cv2.LINE_AA if aa else cv2.LINE_8)
                draw_(band, 255, max(3, int(round(float(op.get('erase', 10)) * 2 * s))))
                clip = np.zeros_like(band); clip[y0:y1, x0:x1] = 255
                band &= clip
                if band.any():
                    out_ = harmonic_fill(img, band)
                    col = [int(v) for v in (op.get('color') or [40, 40, 40])][:3]
                    line = np.zeros(img.shape[:2], np.uint8)
                    draw_(line, 255, max(1, int(round(float(op.get('thickness', 5)) * s))), aa=True)
                    a_ = (line.astype(np.float32) / 255)[..., None] * (clip[..., None] > 0)
                    out_ = (out_ * (1 - a_) + np.array(col[::-1], np.float32) * a_).astype(np.uint8)
                    alpha = cv2.dilate(band, np.ones((3, 3), np.uint8))
                    ys_, xs_ = np.nonzero(alpha)
                    by0, by1, bx0, bx1 = ys_.min(), ys_.max() + 1, xs_.min(), xs_.max() + 1
                    png_ = os.path.join(work, 'outline.png')
                    cv2.imwrite(png_, np.dstack([out_[by0:by1, bx0:bx1], alpha[by0:by1, bx0:bx1]]))
                    N = int(op.get('fragment') or next_n(t, waiting_names()))
                    add_raster(c, t['clean']['id'], png_, int(bx0), int(by0), f'fragment_{N}_{next_k(t, "clean", N)}')
                    save_tags['extra'].add('clean')
                    img = None
            elif kind == 'genclean':
                # lettering, logos and watermarks removed by an image model (Nano Banana, GPT Image) through OpenRouter:
                # the mask's zones (or `zones`, or the whole page) each sent as a crop with room around; only what the
                # model changed comes back (the page keeps its resolution), as one clean layer
                import genimage
                if img is None:
                    img = composite(c, work)
                H_, W_ = img.shape[:2]
                model = op.get('model') or 'nano-banana'
                if model not in genimage.MODELS:
                    raise SystemExit(f'unknown image model {model}')
                if op.get('whole'):
                    zones = [[0, 0, W_ / s, H_ / s]]
                elif op.get('zones'):
                    zones = [[float(v) for v in z[:4]] for z in op['zones']]
                else:
                    zones = []
                    for f in (load_mask(project, ch, pg) or {}).get('fragments', []):
                        zm = zone_mask(f.get('shapes') or [], s, img.shape[:2])
                        if zm.any():
                            ys_, xs_ = np.nonzero(zm)
                            zones.append([xs_.min() / s, ys_.min() / s, (xs_.max() + 1) / s, (ys_.max() + 1) / s])
                if not zones:
                    raise SystemExit('nothing to clean: no zones and the mask is empty')
                out_ = img.copy(); spent = 0.0; done_ = 0; errors_ = []
                for zx0, zy0, zx1, zy1 in zones:
                    pad = int(float(op.get('margin', 64)) * s)
                    X0, Y0 = max(0, int(zx0 * s) - pad), max(0, int(zy0 * s) - pad)
                    X1, Y1 = min(W_, int(zx1 * s) + pad), min(H_, int(zy1 * s) + pad)
                    crop = out_[Y0:Y1, X0:X1]
                    trace(stage='genclean', state='start', box=[X0, Y0, X1 - X0, Y1 - Y0], model=model)
                    try:
                        edited, usd, mid = genimage.edit(crop, model, ROOT, op.get('prompt'))
                    except genimage.Refused as e:
                        spent += e.usd; errors_.append(str(e))
                        if e.usd:
                            log_spend(project, ch, pg, {'usd': e.usd, 'model': genimage.MODELS[model]['id']}, 'genclean')
                        log(f'warning: {e}')
                        continue
                    spent += usd; done_ += 1
                    log_spend(project, ch, pg, {'usd': usd, 'model': mid}, 'genclean')
                    merged, _ = genimage.merge_changes(crop, edited)
                    out_[Y0:Y1, X0:X1] = merged
                    log(f'genclean {genimage.MODELS[model]["label"]}: zone {X0},{Y0} {X1 - X0}x{Y1 - Y0} (US${usd:.3f})')
                if not done_:
                    # every zone refused: alone, the edit fails with the model's reason; with other ops, they still apply
                    if len(ops) == 1:
                        raise SystemExit('; '.join(errors_) or 'the model gave no image')
                    log('warning: genclean: ' + ('; '.join(errors_) or 'the model gave no image'))
                    img = None
                    return
                diff = cv2.absdiff(out_, img).max(axis=2) > 2
                if diff.any():
                    alpha = cv2.dilate(diff.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
                    ys_, xs_ = np.nonzero(alpha)
                    by0, by1, bx0, bx1 = ys_.min(), ys_.max() + 1, xs_.min(), xs_.max() + 1
                    png_ = os.path.join(work, 'genclean.png')
                    cv2.imwrite(png_, np.dstack([out_[by0:by1, bx0:bx1], alpha[by0:by1, bx0:bx1]]))
                    N = int(op.get('fragment') or next_n(t, waiting_names()))
                    add_raster(c, t['clean']['id'], png_, int(bx0), int(by0), f'fragment_{N}_{next_k(t, "clean", N)}')
                    save_tags['extra'].add('clean')
                log(f'genclean: {done_} of {len(zones)} zone(s), US${spent:.3f}' + (f'; {len(errors_)} refused' if errors_ else ''))
                img = None
            elif kind == 'visible':
                c.run('layer.setProps', layer=find(t, op['group'], op['name'])['id'], visible=bool(op['visible']))
            elif kind == 'rename':
                if not FRAG.match(op['to']):
                    raise SystemExit(f"bad name {op['to']}")
                c.run('layer.setProps', layer=find(t, op['group'], op['name'])['id'], name=op['to'])
            elif kind == 'clean':
                N = int(op.get('fragment') or tool_n(project, ch, pg, t, shapes_box(op['shapes']) if op.get('shapes') else None, waiting_names()))
                if img is None:
                    img = composite(c, work)
                zone = off_marks(zone_mask(op['shapes'], s, img.shape[:2]), detect_marks(project, ch, pg), s)
                in_ = fill_within(op, s, zone.shape[:2]) if op.get('method') == 'fill' else None
                if in_ is not None:
                    zone = zone * in_
                if not zone.any():
                    return
                later = [] if op.get('local') or op.get('propose') else None
                if op.get('propose') and op.get('method') == 'ai':
                    # an agent's: Manga LaMa only on a mask it checks first, proposed from the letters in the zone (the
                    # zone itself when none are found)
                    m_ = aimask_letters(img, zone, s)
                    later.append({'n': N, 'k': 0, 'box': [], 'mask': m_ if m_.any() else zone, 'brushed': True})
                    propose(op, later, img.shape[:2], 'clean_zone')
                    return
                # Manga LaMa chosen (or the brush): it redraws the zone as drawn, the way Capishot does with a selection
                lama_zone = zone if op.get('method') == 'ai' else None
                # (the zone asked to be redrawn is redrawn whole: lines that pass through it are not kept back, the
                # white-outlined letters joined into long strokes stayed as raw letters in the patch; a fill keeps the
                # drawing outside the letters, Hiyoku p021's spiky balloon's hatching and Okabe's hair)
                _, filled = clean_zone(c, tree(c), img, zone, N, next_k(t, 'clean', N, waiting_names()), work, op.get('method', 'auto'), log,
                                       ink=lama_zone, bill=(project, ch, pg), defer=later,
                                       keep=np.zeros(zone.shape, np.uint8) if lama_zone is not None else None, within=in_,
                                       spare=art_kept(project, ch, pg, zone.shape) if lama_zone is None else None)
                if op.get('propose'):
                    propose(op, later, img.shape[:2], 'clean_zone')
                else:
                    pend['add'] += typed_entries(tree(c), later or [])
                # the mask file says what the page's clean erases: these zones join its fragment
                pend.setdefault('mask', []).append((N, list(op['shapes']), op.get('method', 'auto')))
                img = filled if filled is not None else None
            elif kind == 'letter_like':
                # a text of the base language written in another language as a letterer would: a copy of it (font,
                # size, colours, outline, rotation, place), with the new words, laid out again where it is; the
                # language's text of that name, if any, replaced
                base_ = (rules(project).get('obra') or {}).get('idioma_base') or 'es'
                g_, src_ = f"lang_{op['lang']}", find(t, f'lang_{base_}', op['name'])
                if op['lang'] == base_ or g_ not in t:
                    raise SystemExit(f"letter_like: {op['lang']} is not another language of this work")
                if not src_:
                    raise SystemExit(f"letter_like: no {base_} text {op['name']} (page lists them)")
                for old in [x for x in t[g_]['children'] if x['name'] == op['name']]:
                    c.run('layer.select', layer=old['id']); c.run('layer.delete')
                info_ = c.run('type.info', layer=src_['id'])
                c.run('layer.select', layer=src_['id'])
                nid = c.run('layer.duplicate')['layer']
                c.run('layer.moveTo', layer=nid, target=tree(c)[g_]['id'], position='into')
                c.run('layer.setProps', layer=nid, name=op['name'], visible=True)
                plain = str(op['text'])
                c.run('type.edit', layer=nid, text=plain)
                switch_font_if_missing(c, project, nid, plain, log)
                tsz = (((info_.get('runs') or [{}])[0] or {}).get('style') or {}).get('size_pt') or 0
                ppt_ = info_.get('pxPerPt') or 1.0
                # a letter of a SFX, a "...", a short shout: the base's copy as it is (its size, angle, outline); laid
                # out again, "..." came out at 5 px and a rotated letter lost its angle
                short = len(plain.replace('\n', '').strip()) <= 4
                keep_ = op.get('keep_layout') or short
                fitted = None
                if '\n' in plain and not keep_:
                    # the lines as the caller broke them: never re-wrapped, the base's size unless wider than it
                    try:
                        c.run('type.convertToPointText', layer=nid)
                    except CapiError as e:
                        if 'already point text' not in str(e):
                            raise
                    c.run('type.edit', layer=nid, text=plain)
                    b0_, b1_ = info_.get('bounds'), (c.run('type.info', layer=nid) or {}).get('bounds')
                    # (as wide as its balloon lets it, not only its base text: a longer translation has the balloon's
                    # room; Fire Punch c007 p167's PT came out 23 where the base is 27 in a balloon with room)
                    room_w = balloon_room_w(project, ch, pg, op['name'], s)
                    w0_ = max(b0_[2] - b0_[0], room_w or 0) if b0_ else 0
                    if b0_ and b1_ and tsz and (b1_[2] - b1_[0]) > 1.08 * w0_:
                        narrow_first(c, nid, plain, tsz, w0_ / (b1_[2] - b1_[0]))
                    keep_ = True
                elif not keep_ and not is_title(tsz, ppt_, doc['height']):
                    fitted = refit_like(c, nid, info_, plain, log)
                    if fitted is not None and tsz and fitted < 0.6 * tsz * ppt_:
                        # (a layout that only fits much smaller than the base: the base's size and line spacing, broken
                        # like it, instead; refit's small leading left the lines on top of each other)
                        lead_ = (((info_.get('runs') or [{}])[0] or {}).get('style') or {}).get('leading_pt')
                        c.run('type.setStyle', layer=nid, size=tsz, leading=lead_ or round(tsz * 1.15, 2))
                        fitted = None
                if keep_ or fitted is None:
                    b0_, b1_ = info_.get('bounds'), (c.run('type.info', layer=nid) or {}).get('bounds')
                    if b0_ and b1_:
                        c.run('type.edit', layer=nid, move=[(b0_[0] + b0_[2]) / 2 - (b1_[0] + b1_[2]) / 2, (b0_[1] + b0_[3]) / 2 - (b1_[1] + b1_[3]) / 2])
                if fitted is None and not keep_:
                    # no layout found for it there: broken into as many lines as the base text has, the size brought down
                    # if it is still wider than the base (never left on one line across the page)
                    nl = max(1, len(str(info_.get('text') or '').split('\n')))
                    lines = next((ls for ls in wrap_options(plain) if len(ls) == nl), None) or next(iter(wrap_options(plain)))
                    c.run('type.edit', layer=nid, text='\n'.join(lines))
                    b0_, b1_ = info_.get('bounds'), (c.run('type.info', layer=nid) or {}).get('bounds')
                    if b0_ and b1_ and tsz and (b1_[2] - b1_[0]) > 1.08 * (b0_[2] - b0_[0]):
                        narrow_first(c, nid, '\n'.join(lines), tsz, (b0_[2] - b0_[0]) / (b1_[2] - b1_[0]))
                    b1_ = (c.run('type.info', layer=nid) or {}).get('bounds')
                    if b0_ and b1_:
                        c.run('type.edit', layer=nid, move=[(b0_[0] + b0_[2]) / 2 - (b1_[0] + b1_[2]) / 2, (b0_[1] + b0_[3]) / 2 - (b1_[1] + b1_[3]) / 2])
                # its lines as far apart for its size as the base's are for theirs: shrunk, refitted or broken again, the
                # copy kept the base's leading in points and its lines ran into each other (Fire Punch c003's PT, 4 lines
                # of size 36 in 106 px; the letterer set every leading by hand after)
                now_ = c.run('type.info', layer=nid) or {}
                if '\n' in (now_.get('text') or '').replace('\r', '\n'):
                    st0_ = (((info_.get('runs') or [{}])[0] or {}).get('style') or {})
                    stn_ = (((now_.get('runs') or [{}])[0] or {}).get('style') or {})
                    k_lead = (st0_.get('leading_pt') / st0_['size_pt']) if st0_.get('leading_pt') and st0_.get('size_pt') else 1.2
                    k_lead = min(1.35, max(1.05, k_lead))
                    if stn_.get('size_pt'):
                        n_chars = len((now_.get('text') or '').replace('\r', '\n'))
                        c.run('type.setStyle', layer=nid, range=[0, n_chars], leading=round(stn_['size_pt'] * k_lead, 2))
                        b0_, b1_ = info_.get('bounds'), (c.run('type.info', layer=nid) or {}).get('bounds')
                        if b0_ and b1_:
                            c.run('type.edit', layer=nid, move=[(b0_[0] + b0_[2]) / 2 - (b1_[0] + b1_[2]) / 2, (b0_[1] + b0_[3]) / 2 - (b1_[1] + b1_[3]) / 2])
                # a turned or warped one-line text (a sound down the panel) longer in this language than in the base: its
                # letters narrowed along the line to the base's length, never past its panel (Fire Punch c003's SPLASH,
                # SPLOOTCH in English, ran off it)
                tf_ = info_.get('transform') or [1, 0, 0, 1]
                if '\n' not in plain and (abs(tf_[1]) > 0.05 or abs(tf_[2]) > 0.05 or info_.get('warp')):
                    inf_n = c.run('type.info', layer=nid) or {}
                    l0, l1 = (info_.get('lines') or [{}])[0], (inf_n.get('lines') or [{}])[0]
                    lb, ln = (l0.get('x1', 0) - l0.get('x0', 0)), (l1.get('x1', 0) - l1.get('x0', 0))
                    if lb > 0 and ln > 1.05 * lb:
                        hs = float(((((inf_n.get('runs') or [{}])[0] or {}).get('style') or {}).get('horizontal_scale')) or 1.0)
                        c.run('type.setStyle', layer=nid, range=[0, len(plain)], horizontalScale=round(max(45.0, hs * 100 * lb / ln), 1))
                        b0_, b1_ = info_.get('bounds'), (c.run('type.info', layer=nid) or {}).get('bounds')
                        if b0_ and b1_:
                            c.run('type.edit', layer=nid, move=[(b0_[0] + b0_[2]) / 2 - (b1_[0] + b1_[2]) / 2, (b0_[1] + b0_[3]) / 2 - (b1_[1] + b1_[3]) / 2])
                # the base's words set apart (bold, another face) on the words the caller names as theirs («LEÑA»: LENHA)
                mr_ = marked_runs(info_)
                face_ = lambda st_: {k2: v2 for k2, v2 in (('font', st_.get('font_family')), ('fontStyle', st_.get('font_style')),
                                                          ('fauxBold', bool(st_.get('faux_bold'))), ('fauxItalic', bool(st_.get('faux_italic')))) if v2 is not None}
                if mr_:
                    # (the copy's words all in the base's own style first: a base starting with its bold word made it all bold)
                    now_ = (c.run('type.info', layer=nid) or {}).get('text') or plain
                    if face_(common_style(info_)):
                        c.run('type.setStyle', layer=nid, range=[0, len(now_)], **face_(common_style(info_)))
                if op.get('bold') and mr_:
                    style_ = face_(mr_[0][2])
                    now_ = (c.run('type.info', layer=nid) or {}).get('text') or plain
                    up_ = now_.upper()
                    for w_ in op['bold']:
                        at_ = up_.find(str(w_).upper())
                        if at_ >= 0 and style_:
                            c.run('type.setStyle', layer=nid, range=[at_, at_ + len(w_)], **style_)
                # the lines lined up as the base's are SEEN, not as its paragraphs are stored: a leaned text is stored
                # left with indents (upright_lines) and drawn centred, and its copy kept those indents for other words,
                # its lines ragged left (Fire Punch c002 EN/PT)
                if '\n' in plain:
                    vis_ = lines_align(info_)
                    inf_n = c.run('type.info', layer=nid) or {}
                    if lines_lean(inf_n) and len(inf_n.get('lines') or []) > 1:
                        upright_lines(c, nid, vis_)
                    else:
                        c.run('type.setStyle', layer=nid, range=[0, len(plain)], align=vis_, startIndent=0, endIndent=0, firstLineIndent=0)
                # the language's layers in the base's order (what covers what: a caption over a sign stays over it)
                tt_ = tree(c)
                have_ = {x['name']: x['id'] for x in tt_[g_]['children']}
                for x in reversed(tt_[f'lang_{base_}']['children']):
                    if x['name'] in have_:
                        c.run('layer.moveTo', layer=have_[x['name']], target=tt_[g_]['id'], position='into')
                log(f"{op['lang']} {op['name']}: lettered like {base_}")
                t = tree(c)
            elif kind == 'bubble_clean':
                # a plain balloon's text taken out by Capishot's Bubble Text Remover, without AI (bubble_remove);
                # where: a point inside it (x, y), the box of its original text, or the text's number (its place in the
                # mask, else its clean layers)
                box = op.get('box')
                if not box and op.get('x') is None and op.get('fragment'):
                    box = fragment_box(project, ch, pg, t, int(op['fragment']), s)
                    if not box:
                        raise SystemExit(f"bubble_clean: text {op['fragment']} has no place known on this page (give box or x, y)")
                pt_ = (float(op['x']), float(op['y'])) if op.get('x') is not None else None
                if not box and not pt_:
                    raise SystemExit('bubble_clean: give x, y (a point inside the balloon) or box (its text, raw px)')
                at_ = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2) if box else pt_
                N = int(op.get('fragment') or text_n_at(t, at_[0] * s, at_[1] * s, (rules(project).get('obra') or {}).get('idioma_base') or 'es')
                        or tool_n(project, ch, pg, t, box or [at_[0] - 1, at_[1] - 1, at_[0] + 1, at_[1] + 1], waiting_names()))
                # (the balloon the layout model saw there, when detect ran on this raw: the model is not run here)
                bal_ = detect_balloon_at(project, ch, pg, at_[0], at_[1], box)
                r, why = bubble_remove(c, t, s, N, box=box, point=pt_, tolerance=op.get('tolerance'), waiting=waiting_names(), balloon=bal_, work=work, marks=detect_marks(project, ch, pg),
                                       check_box=None if box else next((shapes_box(f['shapes']) for f in (load_mask(project, ch, pg) or {}).get('fragments', [])
                                                                        if int(f['n']) == N and f.get('shapes')), None))
                where = f"box {[round(v) for v in box]}" if box else f"({op.get('x')}, {op.get('y')})"
                if r is None and why == 'empty':
                    log(f'bubble_clean {where}: no letters left in that balloon, nothing to do')
                elif r is None:
                    lb_ = box or (bal_ if pt_ else None)
                    if 'notPlain' in why and lb_:
                        # (Capishot's remover takes coloured letters for a ground that is not plain: yellow letters
                        # outlined in black in a white balloon, red letters on a flat yellow box. Their ground is
                        # plain, and clean_zone fill paints them with it)
                        gr_ = plain_ground(raw_img, zone_mask([[float(v) for v in lb_]], 1, raw_img.shape[:2]))
                        if gr_ is not None:
                            col_ = '#%02x%02x%02x' % tuple(int(v) for v in gr_['color'][::-1])
                            raise SystemExit(f'bubble_clean at {where}: the balloon has coloured or outlined letters on a plain {col_} ground '
                                             f'(the remover takes them for no plain ground): plain ground, use clean_zone method fill on box '
                                             f'{[round(float(v)) for v in lb_]} (paints every letter, its outline and rim with {col_}, no AI)')
                    raise SystemExit(f'bubble_clean at {where}: {why}')
                else:
                    log(f"{r['name']}: balloon text removed without AI ({r.get('pixels', 0)} px, {r.get('background')} background, balloon {r['balloon']} raw px)")
                    save_tags['extra'].add('clean')
                if r is not None or why == 'empty':
                    # the mask's record of it: cleaned (the flow's own clean, `do=texts` after, leaves it as it is)
                    mk_ = load_mask(project, ch, pg)
                    f_ = next((f for f in (mk_ or {}).get('fragments', []) if int(f['n']) == N), None)
                    if f_ and f_.get('shapes'):
                        mk_.setdefault('cleaned', {})[str(N)] = f_['shapes']
                        save_mask(project, ch, pg, mk_)
                img = None
                t = tree(c)
            elif kind == 'erase':
                # every letter in the zone (a sign, a label, the grey letters a see-through balloon shows) erased with
                # Manga LaMa, the balloon outlines in `keep` (polygons, raw px) and long straight lines left as they are
                N = int(op.get('fragment') or tool_n(project, ch, pg, t, shapes_box(op['shapes']) if op.get('shapes') else None, waiting_names()))
                zone = off_marks(zone_mask(op['shapes'], s, (doc['height'], doc['width'])), detect_marks(project, ch, pg), s)
                if op.get('fresh', True):
                    # the earlier cleans of this zone go first: Manga LaMa redraws from the raw, and their half-erased
                    # letters (its ghosts) would be left beside its new mask, or grown back from the raw around it
                    for x, part in zone_cleans(tree(c), zone > 0):
                        if part >= ZONE_CLEAN_IN:
                            c.run('layer.select', layer=x['id']); c.run('layer.delete')
                            log(f"erase: the earlier clean {x['name']} of the zone goes")
                    t = tree(c)
                    img = None
                if img is None:
                    img = composite(c, work)
                keep = outline_keep([[v * s for v in p] for p in op.get('keep') or []], img.shape, s, img)
                # balloons given as ellipses: their outline goes with the letters (letters crossing it leave no stubs
                # for Manga LaMa to grow back) and is drawn again afterwards, as thick and dark as it is
                ells = [e for e in op.get('ellipses') or [] if len(e) == 5]
                redo = [(e, outline_style(raw_img, e)) for e in ells]
                ink = lettering_mask(img, (zone > 0).astype(np.uint8), s, keep, op.get('mode', 'auto'))
                for e, (th, col) in redo:
                    ring = np.zeros(img.shape[:2], np.uint8)
                    cv2.ellipse(ring, (int(e[0] * s), int(e[1] * s)), (int(e[2] * s), int(e[3] * s)), float(e[4]), 0, 360, 1, max(3, int(round((th + 4) * s))))
                    ink |= ring & (zone > 0)
                if not ink.any():
                    raise SystemExit('no lettering found in that zone')
                # the letters on a plain ground (a white sign, a see-through balloon's inside) are filled from it,
                # exactly; Manga LaMa only where there is drawing (on a plain ground its big holes came back as grey
                # ghosts of the letters)
                near = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15 * s | 1, 15 * s | 1)))
                n_, lab_ = cv2.connectedComponents(near, connectivity=8)
                flat, lama_, halo_, tone_ = np.zeros_like(ink), np.zeros_like(ink), np.zeros_like(ink), np.zeros_like(ink)
                grounds = []  # ([ground, its pieces]): each ground filled with its own colour

                def toned(m_, piece_):
                    # (letters on a screentone or a pattern that goes on round what a fill would paint: Manga LaMa on them and
                    # the plain ring hugging them, the pattern round them left; a fill paints it one flat grey, Hiyoku p010's
                    # item 16 on striped dots)
                    if tone_painted(img, m_, s) < TONE_PX * s * s:
                        return False
                    log(f"erase: {int(piece_.sum())} px of letters on a screentone, for Manga LaMa")
                    tone_[:] |= tone_halo(img, piece_, s)
                    return True
                for k_ in range(1, n_):
                    piece = ink & (lab_ == k_).astype(np.uint8)
                    if not piece.any():
                        continue
                    # (coloured letters outlined in black on a white open balloon: the dark mode took their outline
                    # only, the yellow fill's ring was "not flat" and all of it went to Manga LaMa. The plain ground
                    # around the piece takes every mark off it that touches the letters, filled with its colour)
                    reg_ = ((lab_ == k_) & (zone > 0)).astype(np.uint8)
                    gr_ = plain_ground(img, reg_, s) if op.get('method') != 'ai' else None
                    hg_ = halo_ground(img, piece, gr_, s) if gr_ is not None else None
                    for g_ in (gr_, hg_):
                        if g_ is not None:
                            g_['checked'] = True  # (clean_zone needs not look again)
                    if hg_ is not None:
                        # (the near colour is the letters' outline: past it, the real ground. One colour all round: letters
                        # and outline painted with it; else the outline goes to Manga LaMa with the letters, never a fill
                        # of the outline's colour on a ground of another)
                        whole_ = piece | (hg_['halo'] > 0).astype(np.uint8)
                        log(f"erase: letters outlined {'#%02x%02x%02x' % tuple(int(v) for v in gr_['color'][::-1])} on a "
                            f"{'#%02x%02x%02x' % tuple(int(v) for v in hg_['color'][::-1])} ground ({round(100 * hg_['share'])}% of it around): "
                            + ('filled with the ground' if hg_['flat'] else 'not one colour all round, for Manga LaMa'))
                        if hg_['flat'] and toned(whole_, piece):
                            pass
                        elif hg_['flat']:
                            grounds.append([hg_, whole_])
                            flat |= whole_
                        else:
                            halo_ |= whole_
                    elif gr_ is not None:
                        got_ = piece | (ground_ink(img, reg_, gr_, s, seed=piece) > 0).astype(np.uint8)
                        if toned(got_, piece):
                            continue
                        same_ = next((g for g in grounds if g[0] is not None and np.abs(g[0]['color'] - gr_['color']).max() < 16), None)
                        if same_:
                            same_[1] |= got_
                        else:
                            grounds.append([gr_, got_])
                        flat |= got_
                    elif op.get('method') != 'ai' and flat_enough(img, piece * 255) and not toned(piece, piece):
                        same_ = next((g for g in grounds if g[0] is None), None)
                        if same_:
                            same_[1] |= piece
                        else:
                            grounds.append([None, piece.copy()])
                        flat |= piece
                    elif not (tone_ & piece).any() and not toned(piece, piece):
                        lama_ |= piece
                # (a fill never paints past the balloon's inside: letters touching its outline took the outline and
                # the drawing beyond into their marks)
                in_ = fill_within(op, s, ink.shape[:2])
                if in_ is not None:
                    for g in grounds:
                        g[1] = g[1] & in_
                    grounds = [g for g in grounds if g[1].any()]
                    flat &= in_
                for gr_, m_ in grounds:
                    _, filled = clean_zone(c, tree(c), img, zone, N, next_k(tree(c), 'clean', N, waiting_names()), work, 'fill', log, ink=m_ * 255,
                                           bill=(project, ch, pg), keep=keep, ground=gr_, within=in_)
                    img = filled if filled is not None else img
                if lama_.any() or halo_.any() or tone_.any():
                    # Manga LaMa runs in the person's browser or on their PC (capikoma-gpu), never here: that part
                    # waits for them (the page shows it pending) and comes back as its own clean layer
                    later = []
                    if lama_.any():
                        clean_zone(c, tree(c), img, zone, N, next_k(tree(c), 'clean', N, waiting_names()), work, 'ai', log, ink=lama_ * 255, bill=(project, ch, pg), keep=keep, defer=later)
                    if halo_.any():
                        # (letters and their outline, as found: a brush as wide as that solid block took half the panel)
                        k0_ = len(later)
                        clean_zone(c, tree(c), img, zone, N, next_k(tree(c), 'clean', N, waiting_names() + [e['name'] for e in later]), work, 'ai', log,
                                   ink=halo_ * 255, bill=(project, ch, pg), keep=keep, defer=later)
                        for e in later[k0_:]:
                            e['brushed'] = True
                    if tone_.any():
                        # (on a screentone: the letters and their ring as found, the pattern between them left)
                        k0_ = len(later)
                        clean_zone(c, tree(c), img, zone, N, next_k(tree(c), 'clean', N, waiting_names() + [e['name'] for e in later]), work, 'ai', log,
                                   ink=tone_ * 255, bill=(project, ch, pg), keep=keep, defer=later, holes=True)
                        for e in later[k0_:]:
                            e['brushed'] = True
                    lama_ = lama_ | halo_ | tone_
                    if op.get('propose'):
                        # (an agent's: a mask it checks and queues itself, ai_remove)
                        propose(op, later, img.shape[:2], 'erase', keep)
                    else:
                        pend['add'] += typed_entries(tree(c), [{k: v for k, v in e.items() if k != 'mask'} for e in later])
                log(f'erase: {int(flat.sum())} px filled from a plain ground, {int(lama_.sum())} px ' + ('proposed for Manga LaMa as AI masks' if op.get('propose') else 'wait for Manga LaMa (the browser or a PC)'))
                save_tags['extra'].add('clean')
                img = None
                bb = bbox_of((zone > 0).astype(np.uint8))
                for e, (th, col) in redo:
                    by0, by1, bx0, bx1 = bb
                    box_ = [bx0 / s - th, by0 / s - th, bx1 / s + th, by1 / s + th]
                    # along the balloon's own line as the raw draws it (a hand-drawn balloon is no exact ellipse: the
                    # ellipse redrawn across the zone met the real line with a step at the zone's edges)
                    arcs = traced_outline(raw_img, e, box_, th)
                    for pts in arcs or [None]:
                        do({'op': 'outline', 'ellipse': [e[0], e[1], 2 * e[2], 2 * e[3], e[4]], **({'points': pts} if pts else {}), 'box': box_,
                            'thickness': th, 'color': col, 'erase': max(3.0, th), 'fragment': N})
            elif kind == 'clean_image':
                # a clean page the person uploaded (only from where api/page/clean keeps it)
                path = os.path.realpath(op['path'])
                before = op.get('before')
                if not clean_upload_ok(project, ch, pg, path, 'clean.png') or (before and not clean_upload_ok(project, ch, pg, before, 'before.png')):
                    raise SystemExit('an uploaded clean must come from the page\'s upload place')
                if img is None:
                    img = composite(c, work)
                was = {x['name'] for x in tree(c).get('clean', {}).get('children', [])}
                img = my_clean_layer(c, tree(c), img, path, work, log, add=bool(op.get('add')), before=before, own=bool(op.get('own')))
                if op.get('own') and str(by).startswith('agente:'):
                    # (an agent's Relleno generativo is its own: its undo or remove_clean takes it back without Borrar)
                    new = {f"clean/{x['name']}" for x in tree(c).get('clean', {}).get('children', []) if x['name'] not in was}
                    made_note(project, ch, pg, by, new, {'clean'})
                save_tags['extra'].add('clean')
                os.remove(path)
                if before and os.path.exists(before):
                    os.remove(before)
            elif kind == 'raster':
                # a fragment redrawn in the browser (only from where the server keeps them): in the clean group under
                # its name, an older one goes
                path = os.path.realpath(op['path'])
                if os.path.dirname(path) != os.path.realpath(redraw_dir(project, ch, pg)):
                    raise SystemExit('a redrawn layer must come from the page\'s redraw folder')
                im = None if op.get('nothing') else cv2.imread(path, cv2.IMREAD_UNCHANGED)
                if im is None or im.ndim < 3 or im.shape[2] < 4 or not im[..., 3].any():
                    # (the worker says it changed nothing: off the wait. An older worker sends that as a PNG with nothing in it: asked once more, then off
                    # the wait: a mask Manga LaMa answers with nothing went round on a PC's GPU for as long as the page lived, and its agent waited on it)
                    w_ = next((x for x in waiting_entries() if x.get('name') == op['name']), None)
                    tries = int((w_ or {}).get('empty') or 0) + 1
                    if w_ is not None and not op.get('nothing') and tries < LAMA_EMPTY_TRIES:
                        pend['add'] = [x for x in pend['add'] if x['name'] != op['name']] + [dict(w_, empty=tries)]
                        log(f"warning: {op['name']}: Manga LaMa gave nothing back, asked again")
                    else:
                        pend['drop'].add(op['name'])
                        pend['add'] = [x for x in pend['add'] if x['name'] != op['name']]
                        pend.setdefault('lama_empty', []).append((op['name'], (w_ or {}).get('box') or [0, 0, 0, 0], op.get('device')))
                        log(f"warning: {op['name']}: Manga LaMa changed nothing: off the wait, nothing changed on the page")
                    return
                g = t[op.get('group', 'clean')]
                for old in [x for x in g['children'] if x['name'] == op['name']]:
                    c.run('layer.select', layer=old['id']); c.run('layer.delete')
                # a crop comes with its place on the page; a page-size PNG has it in itself
                # (on a screentone, LaMa's smooth grey screened again as the tone around it)
                under = composite(c, work) if op.get('group', 'clean') == 'clean' else None
                ox_, oy_, sw_ = int(op.get('x') or 0), int(op.get('y') or 0), op.get('sw')
                if sw_ and int(sw_) != doc['width']:
                    # (made for the page at another size: it lands where it was meant)
                    kr_ = doc['width'] / int(sw_)
                    im = cv2.resize(im, (max(1, round(im.shape[1] * kr_)), max(1, round(im.shape[0] * kr_))), interpolation=cv2.INTER_LANCZOS4 if kr_ > 1 else cv2.INTER_AREA)
                    ox_, oy_ = round(ox_ * kr_), round(oy_ * kr_)
                im = aimask_landed(project, ch, pg, op['name'], im, ox_, oy_, under=under)
                w_ = next((x for x in waiting_entries() if x.get('name') == op['name']), None)
                drawn_ = None
                if under is not None and w_ and int(w_.get('again') or 0) >= 2:
                    im, drawn_ = again_whole(im, w_, under, ox_, oy_)
                ink_ = None
                if op.get('group', 'clean') == 'clean' and not is_color(raw_img):
                    # (Manga LaMa tints what it invents on a black and white page: FP p018's R came back with green scribbles)
                    im = grey_fill(im)
                    if under is not None and w_ and w_.get('mask'):
                        try:
                            ink_ = aimask_load(project, ch, pg, w_['mask'])[1]
                        except (ValueError, OSError):
                            ink_ = None
                if op.get('group', 'clean') == 'clean' and under is not None:
                    # (no mask file for it: the item's cleaned outline, grown a little, for what Manga LaMa drew at the edge)
                    try:
                        cl_ = ((load_mask(project, ch, pg) or {}).get('cleaned') or {}).get(str(fragment_n(op['name']))) or []
                        if cl_:
                            em_ = np.zeros(under.shape[:2], np.uint8)
                            for poly_ in (cl_ if isinstance(cl_[0], list) else [cl_]):
                                if poly_:
                                    k_ = under.shape[1] / max(1, raw_img.shape[1])
                                    cv2.fillPoly(em_, [(np.array(poly_, np.float64).reshape(-1, 2) * k_).astype(np.int32)], 1)
                            em_ = cv2.dilate(em_, np.ones((9, 9), np.uint8))
                            if ink_ is not None and ink_.shape == em_.shape:
                                em_ = em_ | (ink_ > 0).astype(np.uint8)
                            im2_ = edge_redrawn(im, em_, ox_, oy_, ground=under)
                            ch_ = int((im2_ != im).any(axis=-1).sum()) if im2_.ndim == 3 else int((im2_ != im).sum())
                            if ch_:
                                log(f"{op['name']}: {ch_} px Manga LaMa drew back at the page's edge painted out")
                            im = im2_
                    except Exception as e_:  # noqa: BLE001
                        log(f"{op['name']}: edge repaint skipped ({e_})")
                if ink_ is not None and ink_.shape == under.shape[:2]:
                    raw_ = raw_img if raw_img.shape[:2] == ink_.shape else cv2.resize(raw_img, ink_.shape[::-1], interpolation=cv2.INTER_CUBIC)
                    piece, px_, py_ = redrawn_piece(under, im, ox_, oy_, ink=(raw_, ink_))
                else:
                    piece, px_, py_ = redrawn_piece(under, im, ox_, oy_)
                crop = os.path.join(work, f"{op['name']}.png"); cv2.imwrite(crop, piece)
                lid_ = add_raster(c, g['id'], crop, px_, py_, op['name'])
                if op.get('group', 'clean') == 'clean':
                    # under the group's other layers: it only covers letters over the art, and a balloon outline drawn
                    # again across it (erase) stays over it. A big mask's later pass goes over its earlier ones: pass 3's
                    # rim joins pass 2's edge (under it, the edge stayed a seam in the letter's shape). A new clean of an
                    # item goes over that item's older ones: under them, the old (bad) clean still showed, the page never
                    # changed and review said the same leftover again (una obra de prueba: most of a chapter's lost rounds)
                    kids_ = [x for x in tree(c)['clean']['children'] if x['id'] != lid_]
                    chain_ = again_chain(project, ch, pg, w_, op['name'])
                    n_ = fragment_n(op['name'])
                    mine_ = [x for x in kids_ if x['name'] in chain_ or (n_ is not None and fragment_n(x['name']) == n_)]
                    # (and over any other clean it lies on: a second pass by another item's mask over the same spot went
                    # under the first, which still showed: Fire Punch p023's R, Kaguya's fragment_12 under fragment_11)
                    ph_, pw_ = piece.shape[:2]
                    box_ = [px_, py_, pw_, ph_]
                    hit_ = lambda b: b and b[0] < box_[0] + box_[2] and box_[0] < b[0] + b[2] and b[1] < box_[1] + box_[3] and box_[1] < b[1] + b[3]  # noqa: E731
                    on_ = [x for x in kids_ if x not in mine_ and hit_(x.get('bounds')) and not str(x['name']).startswith(('retoque', '_'))]
                    over_ = [x for x in kids_ if x in mine_ or x in on_]
                    if over_:
                        c.run('layer.moveTo', layer=lid_, target=over_[0]['id'], position='above')
                    elif kids_:
                        c.run('layer.moveTo', layer=lid_, target=kids_[-1]['id'], position='below')
                pend['drop'].add(op['name'])
                save_tags['extra'].add('clean')
                if op.get('group', 'clean') == 'clean':
                    pend.setdefault('lama', []).append((op['name'], [px_, py_, int(piece.shape[1]), int(piece.shape[0])], op.get('device')))
                log(f"{op['name']}: redrawn in the browser")
                img = None
                if op.get('group', 'clean') == 'clean' and w_ and w_.get('again') in (1, 2) and w_.get('mask'):
                    # (a big mask's next pass of Manga LaMa: lama_again)
                    img = lama_next(c, w_, drawn_)
            elif kind == 'redraw':
                # what waited for the browser, done here instead (paid)
                if img is None:
                    img = composite(c, work)
                try:
                    waiting = json.load(open(pending_path(project, ch, pg), encoding='utf-8'))
                except Exception:
                    waiting = []
                want = set(op.get('names') or [w['name'] for w in waiting])
                for w in [w for w in waiting if w['name'] in want]:
                    ink = np.zeros(img.shape[:2], np.uint8)
                    for pl in w['polys']:
                        cv2.fillPoly(ink, [np.array(pl, np.int32)], 255)
                    if not ink.any():
                        continue
                    for old in [x for x in tree(c)['clean']['children'] if x['name'] == w['name']]:
                        c.run('layer.select', layer=old['id']); c.run('layer.delete')
                    clean_zone(c, tree(c), img, ink, w['n'], w['k'], work, 'ai', log, ink=ink, bill=(project, ch, pg))
                    pend['drop'].add(w['name'])
                    save_tags['extra'].add('clean')
                    img = composite(c, work)
            elif kind == 'ai_remove':
                # an AI mask the agent checked, queued for Manga LaMa on a GPU worker of the team (the person's browser
                # or PC, never here): its own clean layer when it comes back. A mask queued again keeps its name (the
                # new result replaces the old)
                meta, m = aimask_load(project, ch, pg, op['mask'])
                if tuple(m.shape) != (doc['height'], doc['width']):
                    raise SystemExit(f"ai_remove: mask {op['mask']} was made on another size of the page: make it again (ai_mask)")
                old = FRAG.match(meta.get('name') or '') if meta.get('state') == 'queued' else None
                if old:
                    N, K = int(old.group(1)), int(old.group(2))
                else:
                    N = int(op.get('fragment') or meta.get('n') or mask_item(project, ch, pg, meta) or next_n(t, waiting_names()))
                    K = next_k(t, 'clean', N, waiting_names())
                bands = aimask_bands(m)
                if bands and img is None:
                    img = composite(c, work)
                # (a see-through ground's lands only on its letters: its passes are its own)
                e = aimask_entry(m, meta['id'], N, K, s, aimask_followups(m, bands, img, s), again=0 if meta.get('veil') or meta.get('land') else None)
                if meta.get('veil'):
                    e['veil'] = meta['veil']
                pend['add'] += typed_entries(tree(c), [e])
                pend.setdefault('aimask', []).append((meta['id'], e['name']))
                op['queued'] = e['name']
                log(f"{e['name']}: AI mask {meta['id']} ({meta['px']} px) queued for Manga LaMa (Capishot's Remove tool, on a GPU worker)")
                trace(stage='clean', n=N, k=K, method='lama', state='pending', box=e['box'], mask=meta['id'])
                save_tags['extra'].add('clean')
            elif kind == 'add_text':
                lang = op['lang']
                # no number given: the same text in another language (a text over the same spot) gives it, so the
                # three languages share the fragment; else the clean under it (done, or waiting for Manga LaMa), so
                # its clean and its text share it; else the next free number
                box_ = [int(v) * s for v in op['box']]
                N = int(op.get('fragment') or same_spot_n(t, lang, box_) or clean_spot_n(t, box_, waiting_entries()) or tool_n(project, ch, pg, t, op['box'], waiting_names()))
                if img is None:
                    img = composite(c, work)
                # (the page a text is laid out on: the raw's letters out of it, once for each state of the clean)
                page_png = os.path.join(work, 'page.ppm')
                if type_ground[0] is not img:
                    type_ground[:] = [img, letters_taken_out(project, ch, pg, waiting_letters_white(project, ch, pg, img))]
                    cv2.imwrite(page_png, type_ground[1])
                roles = font_roles(project)
                item = {'box': [int(v) for v in op['box']], 'text': op['text'], 'font': roles.get(op.get('role', 'dialogue'), roles['dialogue'])}
                if op.get('free'):
                    item['free'] = True
                # layout options for typeset.py (raw px): lines break at this size and measure, not at the automatic
                # one (a later size change scales the letters but keeps the breaks and the line spacing)
                item.update(work_text_style(project))
                if item.get('bold') == 'auto':
                    # (negrita auto: bold over the drawing only; "auto" itself went on as true, bold on every balloon)
                    item['bold'] = bool(op.get('free'))
                item.update({k: op[k] for k in ADD_TEXT_LAYOUT if op.get(k) not in (None, '')})
                if op.get('font_file'):
                    # a font of the library for this one text (a note written by hand, a sign): path under fuentes/
                    item['font'] = 'D:/biblioteca/fuentes/' + str(op['font_file']).lstrip('/')
                st_ = typeset_items(project, ch, pg, lang, [item], page_png, raw, work)[0]
                if st_.get('error'):
                    raise SystemExit(st_['error'])
                nm_ = f"fragment_{N}_{next_k(t, f'lang_{lang}', N)}"
                add_text(c, t[f'lang_{lang}']['id'], st_['steps'], nm_)
                if not op.get('free'):
                    # (the ground this text was laid out on is the one it fits on: not the page saved and read again for each of a page's texts)
                    fit_group(c, project, ch, pg, f'lang_{lang}', work, log, names=[nm_], page_img=type_ground[1])
            elif kind == 'match_fragments':
                match_fragments(c, log, waiting=waiting_names())
            elif kind == 'revert':
                # one step back for one group: its layers as the version before its last change had them; with `n`,
                # only that item's layers (the group's others stay)
                g = op['group']
                if op.get('n') is not None and g == 'base':
                    raise SystemExit('the base has no items: revert it whole')
                e = revert_source(project, ch, pg, g) if op.get('n') is None else revert_item_source(c, project, ch, pg, g, op['n'])
                if not e:
                    raise SystemExit('there is no earlier version of that step' if op.get('n') is None else
                                     f"item {op['n']}'s layers in {g} are the same in every earlier version")
                src_ = history_file(project, ch, pg, e['file'])
                at_in, names_in = base_inside(raw)
                # (a version from before the flatten: the base's note, or a change of the base the history saved at or
                # after it, a few ms either side of the note's time)
                based = [x['ms'] for x in history_entries(project, ch, pg) if 'base' in x['tags']]
                if g == 'clean' and names_in and (e['ms'] <= at_in or 'base' in e['tags'] or any(m >= e['ms'] for m in based)):
                    raise SystemExit('Esa limpieza está dentro de la base: se recupera con Revertir en Base.')
                if g == 'base':
                    # the base as it was then, at the size it had: the page goes back to it, everything above following
                    if len(ops) > 1:
                        raise SystemExit('a revert of the base goes alone: the page may change size')
                    W_, H_ = psd_size_of(src_) or (doc['width'], doc['height'])
                    k_ = page_resize(c, W_, H_, log)
                    if k_ != 1.0:
                        sidecars_resized(project, ch, pg, k_)
                    # (no clean made since: its layers exactly as they were, not scaled there and back; made since, over a
                    # base that held the cleaning: those stay on top of the layers that come back out of it)
                    later = any('clean' in x['tags'] for x in history_entries(project, ch, pg) if x['ms'] > e['ms'])
                    if not later and (k_ != 1.0 or names_in):
                        restore_group(c, 'clean', src_, log)
                    elif names_in:
                        newer = [x['id'] for x in tree(c)['clean']['children']]
                        restore_group(c, 'clean', src_, log, names=set(names_in))
                        gid = tree(c)['clean']['id']
                        for lid in reversed(newer):
                            c.run('layer.moveTo', layer=lid, target=gid, position='into')
                restore_group(c, g, src_, log, n=op.get('n'))
                save_tags['only'] = [f"{g}~undo{e['ms']}"]
                if g == 'base':
                    # (what it came from then)
                    rh_, rw_ = raw_img.shape[:2]
                    was_ = base_entry_at(raw, e['ms']) or {}
                    base_note(raw, was_.get('source') or ('raw' if (W_, H_) == (rw_, rh_) else 'upscale'), inside=was_.get('inside'))
                if g == 'clean' and op.get('n') is not None:
                    # (that item's Manga LaMa waits go: its layers are the earlier version's now)
                    pend['drop'] |= {x['name'] for x in waiting_entries() if fragment_n(x.get('name') or '') == int(op['n'])}
                elif g == 'clean':
                    pend['clear'] = True
                img = None
            elif kind == 'clear':
                # a step taken off the page (the page's menu: Quitar el texto, Quitar la limpieza): every layer of the
                # group goes; the version saved before this edit keeps them (Versiones)
                g = op.get('group') or ''
                if g != 'clean' and not re.fullmatch(r'lang_[A-Za-z0-9-]{2,8}', g):
                    raise SystemExit(f'only the clean or a language is cleared, not {g!r}')
                gone = list(tree(c).get(g, {}).get('children', []))
                for x in gone:
                    if x.get('locked'):
                        c.run('layer.setProps', layer=x['id'], locked=False)
                    c.run('layer.select', layer=x['id']); c.run('layer.delete')
                if g == 'clean':
                    # (what waited for Manga LaMa and the items' records go with their layers)
                    ns = {fragment_n(x['name']) for x in gone} | {fragment_n(x.get('name') or '') for x in waiting_entries()}
                    pend['clear'] = True
                    pend.setdefault('mask_drop', []).extend(sorted(n for n in ns if n))
                save_tags['only'] = [g]
                log(f'{g}: {len(gone)} layer(s) taken off')
            elif kind == 'rebase':
                # another base: the raw as it is (`raw`), or an upscale (`cache`: a PC's worker's, whose size the page takes
                # as it came, `take_size`, or the person's image: its size when it is a whole number of times the raw,
                # else it is fitted).
                src = op.get('source', 'cache')
                rh, rw = raw_img.shape[:2]
                if src == 'raw':
                    path, size = os.path.join(work, 'base.png'), (rw, rh)
                    # (no resampling: the raw's own pixels, in RGB like every base)
                    cv2.imwrite(path, raw_img)
                elif src == 'cache':
                    path = base_cache(raw)
                    if not (os.path.exists(path) and os.path.getmtime(path) >= os.path.getmtime(raw)):
                        raise SystemExit('La imagen de la base nueva no llegó al servidor: vuelve a pedirla.')
                    shape_ = cv2.imread(path).shape
                    size = (shape_[1], shape_[0]) if op.get('take_size') else page_size_for(raw_img.shape, shape_) or (doc['width'], doc['height'])
                else:
                    raise SystemExit(f'unknown base source {src}')
                if len(ops) > 1:
                    raise SystemExit('a new base goes alone: the page may change size')
                # (an upscale of the clean view: the layers that picture held are inside the new base now; the version saved
                # before this edit keeps them, the base and the old size, for Revertir and Versiones)
                flat_ = op.get('flatten')
                if flat_ is not None:
                    note_inside_mask(project, ch, pg, raw)
                    for x in tree(c)['clean']['children']:
                        if x['name'] in flat_:
                            c.run('layer.select', layer=x['id']); c.run('layer.delete')
                k_ = page_resize(c, size[0], size[1], log)
                W, H = size
                if k_ != 1.0:
                    sidecars_resized(project, ch, pg, k_)
                im = cv2.imread(path)
                if im.shape[:2] != (H, W):
                    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_LANCZOS4 if im.shape[1] < W else cv2.INTER_AREA)
                    path = os.path.join(work, 'base-fit.png'); cv2.imwrite(path, im)
                t = tree(c)
                for x in t['base']['children']:
                    c.run('layer.select', layer=x['id']); c.run('layer.delete')
                add_raster(c, tree(c)['base']['id'], path, 0, 0, 'raw')
                save_tags['only'] = ['base']
                log(f'base replaced ({src}), page {W}x{H}')
                if flat_ is not None:
                    base_note(raw, 'upscale_clean', inside=base_inside(raw)[1] + list(flat_))
                else:
                    base_note(raw, 'raw' if src == 'raw' else 'upscale')
                img = None
            elif kind == 'retype':
                # the texts of these languages typeset again from the AI's reading (read now if there was none)
                rl = rules(project)
                blocks = read_page(project, ch, pg, raw, raw_img, rl, work, log)
                order = reading_order([b['box'] for b in blocks])
                if img is None:
                    img = composite(c, work)
                page_png = os.path.join(work, 'page.png'); cv2.imwrite(page_png, img)
                base = (rl.get('obra') or {}).get('idioma_base') or 'es'
                type_langs(c, project, ch, pg, blocks, order, [l for l in op['langs'] if l in LANGS], page_png, raw, work, base, log)
                match_fragments(c, log, waiting=waiting_names())
                img = None
            elif kind == 'reclean':
                # one clean layer done again (fill or Manga LaMa) over the same letters
                t = tree(c)
                lay = find(t, 'clean', op['name'])
                m = FRAG.match(op['name'])
                N, K = (int(m.group(1)), int(m.group(2))) if m else (next_n(t, waiting_names()), 1)
                c.run('layer.setProps', layer=lay['id'], visible=False)
                img = composite(c, work)
                x0, y0, w0, h0 = [int(v) for v in lay['bounds']]
                zone = np.zeros(img.shape[:2], np.uint8); zone[max(0, y0):y0 + h0, max(0, x0):x0 + w0] = 255
                # (out of the way by name only: when all it makes is a proposal, the page keeps its clean until that mask lands. Dropped
                # first, a mask nobody queued left the raw's letters under the new text: bench p1's Haiku on Death Note p001)
                was_ = f"{op['name']}~redo"
                c.run('layer.setProps', layer=lay['id'], name=was_)
                later = [] if op.get('local') or op.get('propose') else None
                _, filled = clean_zone(c, tree(c), img, zone, N, K, work, op.get('method', 'auto'), log, bill=(project, ch, pg), defer=later)
                if op.get('propose') and later and not find(tree(c), 'clean', op['name']):
                    c.run('layer.setProps', layer=lay['id'], name=op['name'], visible=True)
                    op['kept'] = op['name']
                else:
                    c.run('layer.select', layer=lay['id']); c.run('layer.delete')
                    pend['drop'].add(op['name'])
                if op.get('propose'):
                    propose(op, later, img.shape[:2], 'redo_clean')
                else:
                    pend['add'] += typed_entries(tree(c), later or [])
                save_tags['extra'].add('clean')
                img = None
            elif kind == 'clean_fragment':
                # one text's lettering erased, from the page's mask (the clean's own: made by the reading): an outside
                # agent's small step, fragment by fragment, so the person watches the page clean text by text
                mk = load_mask(project, ch, pg)
                n_ = int(op['n'])
                f = next((f for f in (mk or {}).get('fragments', []) if int(f['n']) == n_), None)
                if not f or not f.get('shapes'):
                    raise SystemExit(f'no text {n_} on this page (do=find lists them)')
                for old in [x for x in tree(c).get('clean', {}).get('children', []) if fragment_n(x['name']) == n_]:
                    c.run('layer.select', layer=old['id']); c.run('layer.delete')
                # a plain closed balloon: Capishot's Bubble Text Remover, exact and without AI; else the clean below
                r_, why_ = bubble_remove(c, tree(c), s, n_, box=shapes_box(f['shapes']), waiting=waiting_names(), work=work, marks=detect_marks(project, ch, pg)) if f.get('kind') in (None, '', 'bubble', 'narration', 'thought', 'speech', 'dialogue') or op.get('bubble') else (None, 'not a balloon')
                if r_ is not None or why_ == 'empty':
                    log(f"{r_['name']}: balloon text removed without AI ({r_['pixels']} px)" if r_ else f'text {n_}: nothing left to take out')
                    mk.setdefault('cleaned', {})[str(n_)] = f['shapes']
                    save_mask(project, ch, pg, mk)
                    save_tags['extra'].add('clean')
                    img = None
                    return
                log(f'text {n_}: not by the bubble remover ({why_}): cleaned as before')
                img = composite(c, work)
                ink = zone_mask(f['shapes'], s, img.shape[:2])
                if ink.any():
                    method = 'fill' if f.get('method') == 'fill' else op.get('method', 'auto')
                    # Manga LaMa runs in the person's browser or on their PC (capikoma-gpu), never here: a fragment
                    # that needs it waits for them; a plain fill is done at once
                    later = [] if op.get('local', True) else None
                    clean_zone(c, tree(c), img, ink, n_, 1, work, 'ai' if method == 'auto' and not flat_enough(img, ink) else method,
                               log, ink=ink, poly=mask_outline(ink, s), bill=(project, ch, pg), defer=later)
                    if op.get('propose') and later is not None:
                        propose(op, later, img.shape[:2], 'clean_fragment')
                    else:
                        pend['add'] += typed_entries(tree(c), later or [])
                    mk.setdefault('cleaned', {})[str(n_)] = f['shapes']
                    save_mask(project, ch, pg, mk)
                save_tags['extra'].add('clean')
                img = None
            elif kind == 'check':
                # after the save (the views must be fresh): remembered, run at the end
                pend['check'] = op.get('langs')
            elif kind == 'fit':
                # every text (or those of `langs`) kept inside its balloon
                bad_ = []
                for g_ in [g_ for g_ in GROUPS if g_.startswith('lang_') and (not op.get('langs') or g_[5:] in op['langs'])]:
                    bad_ += fit_group(c, project, ch, pg, g_, work, log)
                log(f'fit: {len(bad_)} text(s) still outside their balloon' if bad_ else 'fit: every text inside its balloon')
            elif kind == 'recenter':
                # each balloon text centred again on its original lettering (the mask's shapes): a text moved off it
                # by hand or by an agent sat on a face or across the balloon's outline (Hiyoku Renri p010)
                mk = {f['n']: f for f in (load_mask(project, ch, pg) or {}).get('fragments', [])}
                moved = 0
                for g_ in [g_ for g_ in GROUPS if g_.startswith('lang_') and (not op.get('langs') or g_[5:] in op['langs'])]:
                    for x in tree(c).get(g_, {}).get('children', []):
                        f = mk.get(fragment_n(x['name']))
                        if x['kind'] != 'Type' or (op.get('names') and x['name'] not in op['names']):
                            continue
                        if f and f.get('kind') in BALLOON_KINDS:
                            oc = original_centre(f.get('shapes') or [])
                        elif not f and op.get('names'):
                            # a page without the mask (made before it, or by another tool), a text asked for by name:
                            # its original's place is where its clean layers erased the letters
                            ob = fragment_box(project, ch, pg, tree(c), fragment_n(x['name']), s) if fragment_n(x['name']) else None
                            oc = ((ob[0] + ob[2]) / 2, (ob[1] + ob[3]) / 2) if ob else None
                        else:
                            continue
                        b_ = (c.run('type.info', layer=x['id']) or {}).get('bounds')
                        if not oc or not b_:
                            continue
                        d = centre_offset([v / s for v in b_], oc, float(op.get('min', 12)))
                        if d:
                            c.run('type.edit', layer=x['id'], move=[d[0] * s, d[1] * s]); moved += 1
                log(f'recenter: {moved} text(s) moved onto their original')
            elif kind == 'highlights':
                # the base language's highlighted words (another colour or weight) carried to the translations
                rl = rules(project); base_l = (rl.get('obra') or {}).get('idioma_base') or 'es'
                langs_ = [l for l in (op.get('langs') or LANGS) if l in LANGS and l != base_l]
                n, usage = carry_highlights(c, tree(c), base_l, langs_, op.get('names'), log)
                if usage:
                    log_spend(project, ch, pg, usage, 'highlights')
                log(f'highlights carried to {n} text(s)')
            elif kind == 'address_notes':
                n = address_notes(c, project, ch, pg, op.get('ids'), log, after=pend.setdefault('notes', []))
                log(f'notes addressed: {n}')
                if n:
                    for g_ in [g_ for g_ in GROUPS if g_.startswith('lang_')]:
                        fit_group(c, project, ch, pg, g_, work, log)
            elif kind == 'ai_fix':
                # the open comments fixed by the agent, op by op through do() in this same session
                import agent
                agent.fix_notes(c, do, project, ch, pg, work, op.get('ids'), log, after=pend.setdefault('notes', []))
                img = None
            elif kind in ('ai_tools', 'capishot'):
                # an outside agent (the agent API) or a test: Capikoma's agent tools, or Capishot's own commands, as
                # listed; what each answered goes to `out` (inside the work's folder) for the API to give back
                import agent
                if kind == 'ai_tools':
                    # (how many GPU workers, PCs and browsers, could take its Manga LaMa work when it was asked)
                    do.gpu_workers = op.get('gpu_workers')
                    res = agent.run_calls(c, do, project, ch, pg, work, op['calls'], log, by, op.get('may_delete', True))
                    pend.setdefault('tools', []).extend(res)
                else:
                    res = agent.run_capishot(c, op['commands'], log, by)
                if op.get('out'):
                    outp = os.path.realpath(op['out'])
                    if not outp.startswith(os.path.realpath(os.path.join(P, '.capikoma', 'work')) + os.sep):
                        raise SystemExit('the results must go inside the work folder')
                    makedirs_for(outp)
                    json.dump(res, open(outp, 'w', encoding='utf-8'), ensure_ascii=False, default=str)
                save_tags['extra'].update(['clean'])
                img = None
            elif kind == 'ai_review':
                # after the save (the views must be fresh): remembered, run at the end
                pend['review'] = op.get('langs')
            elif kind == 'merge_kit':
                op['groups'] = merge_kit(c, op['path'], op.get('layers') or {}, log, op.get('offsets') or {})
            elif kind == 'live':
                # live ops (api/page/ops): the tabs applied them already; the session the same, command for command
                for lo in op.get('ops') or []:
                    apply_live(c, lo, log)
            else:
                raise SystemExit(f'unknown op {kind}')

        def tell():
            """What the tool changed so far told now as the job's ops (the server reads the file the line names,
            jobs.rs), so whoever has the page open sees it as it goes; the next part counted from here."""
            nonlocal tree0
            if trees_out:
                now = layer_tree(c)
                do.parts = getattr(do, 'parts', 0) + 1
                part = f'{trees_out}.{do.parts}'
                job_trees(part, tree0, now)
                print(f'@@capikoma-trees {part}', flush=True)
                tree0 = now

        def pause():
            """Between two steps of a long tool (page_auto): the session let go when someone waits for it (capi.py
            Shared.pause), what the tool changed so far told first as the job's ops (the server reads the file the
            line names, jobs.rs), the next part's changes counted from where it takes the session back."""
            nonlocal img, tree0
            tell()
            if not (c.shared and c.shared.waiting()):
                return False
            let_go = c.pause()
            if let_go:
                img = None
            if trees_out:
                tree0 = layer_tree(c)
            return let_go
        do.pause = pause
        do.tell = tell
        do.waiting = waiting_names  # (the agent's tools say what now waits for Manga LaMa)
        do.waiting_entries = waiting_entries  # (and where: a text added over one takes its number)
        # an outside agent's tools that only looked, or were refused ("not done, nothing changed"): no save, no
        # history step, no render
        import agent
        print0 = agent.doc_print(c) if ops and all(op.get('op') == 'ai_tools' for op in ops) else None
        # (the agent API's edit ops, a revert: a call of fixes like its tools, refused past the last round and counted
        # as one; QP2's facil p001 reverted after ronda 3 and its next review said «ronda 4 de 3»)
        fixes = [op for op in ops if op.get('op') in AGENT_EDIT_OPS]
        if fixes:
            import review
            no = review.rounds_over(project, ch, pg, by)
            if no:
                raise SystemExit(no)
        # (each text's words and style before the ops: only the ones they changed are set upright after)
        look0 = text_looks(c)
        frames0 = text_frames(c)
        for op in ops:
            do(op)
        if fixes:
            rnd = review.spend_round(project, ch, pg, by)
            if rnd is not None:
                log(review.round_left(rnd))
        if any(op.get('op') not in ('live', 'merge_kit', 'clean_image') for op in ops):
            # (a leaned text's lines upright on the style the ops left it with: the fit's size and leading come by
            # many ways; the editor's own changes, already in the tabs, are left as the person made them)
            # Only the texts the ops changed (their words or style, or new): a text no op touched is left as it is (every
            # leaned text was set upright again after any call, and Fire Punch c003 p100's skewed BZ moved each time an
            # agent turned ZT or set another text's leading)
            for lid, look in text_looks(c).items():
                if look0.get(lid) != look:
                    upright_lines(c, lid)
            # (a text no op named and whose words and style are the same has its frame as before the call: Fire Punch c003
            # p100's skewed BZ and ZT went 141 and 69 raw px up with every agent call through the page's kept session)
            named = ops_layers(ops)
            looks1 = text_looks(c)
            for (lid, name), tf in text_frames(c).items():
                was = frames0.get((lid, name))
                skewed = abs(was[1]) > 0.02 or abs(was[2]) > 0.02 or abs(was[0] - was[3]) > 0.02 if was else False
                if was and skewed and was != tf and name not in named and name.split('/', 1)[-1] not in named and look0.get(lid) == looks1.get(lid):
                    c.run('type.edit', layer=lid, transform=list(was))
                    log(f'{name}: its frame put back (no op named it)')
        if print0 is not None and agent.changed_nothing(pend.get('tools', [])) and agent.doc_print(c) == print0:
            log('nothing changed: not saved')
            import shutil; shutil.rmtree(work, ignore_errors=True)
            return
        # (names stay as they are: a gap left by deleted layers is harmless, while renumbering under people and agents
        # working on the page at once sent their next edit to another fragment)
        renames = {}
        after = {g: {x['id'] for x in v.get('children', [])} for g, v in tree(c).items() if g.startswith('lang_')}
        redone = [g[5:] for g, ids in before.items() if ids and not ids & after.get(g, set())]
        # (the editor's saves, made as the person works: one history step while they keep at it)
        burst = bool(ops) and all(op.get('op') in ('merge_kit', 'clean_image') for op in ops)
        # (a few ops that redo the same: the PSD is written later, once the page is quiet, by the server)
        defer = deferrable(c, ops)
        if defer:
            tags = keep_unsaved(c, project, ch, pg, extra_tags=save_tags['extra'], only_tags=save_tags['only'])
        else:
            save_page(c, project, ch, pg, by, extra_tags=save_tags['extra'], only_tags=save_tags['only'], burst=burst, merged='fast')
        if trees_out:
            job_trees(trees_out, tree0, cached_groups(project, ch, pg))
        bad = problems(tree(c))
        # (before the views: they leave out the texts over what waits now)
        if pend['clear']:
            pending_update(project, ch, pg, clear=True)
        pending_update(project, ch, pg, add=pend['add'], drop=pend['drop'])
        rl_ = rules(project)
        vs = views_touched(ops, work_langs(rl_, (rl_.get('obra') or {}).get('idioma_base') or 'es'))
        # the views it changed, made in this same session from the PSD just saved (not opened again); an AI check or
        # review after the save renders them all anyway
        rendered = not ('check' in pend or 'review' in pend)
        if rendered:
            cmd_render(project, ch, pg, views=vs, log=log, only=vs is not None, c=c, at_ns=time.time_ns() if defer else None)
        if defer:
            c.defer_save({'page': f'{project}/{ch}/{pg}', 'ops': ops, 'by': by, 'tags': tags, 'burst': burst})
            log('changes kept in the page session (the PSD is written once the page is quiet)')
    for mark in pend.get('notes', []):
        mark()
    if redone:
        n = close_check_notes(project, ch, pg, redone)
        if n:
            log(f'{n} automatic comment(s) of the old texts closed ({", ".join(redone)} redone)')
    if 'check' in pend or 'review' in pend:
        cmd_render(project, ch, pg, log=log)
    if 'check' in pend:
        check_page(project, ch, pg, pend['check'], log)
    if 'review' in pend:
        import agent
        agent.review_page(project, ch, pg, pend['review'], log)
    for mid, name_ in pend.get('aimask', []):
        aimask_mark(project, ch, pg, mid, state='queued', name=name_, queued=int(time.time() * 1000), again=None, passes=[name_])
    for name_, box_, device_ in pend.get('lama', []):
        lama_logged(project, ch, pg, name_, box_, device_)
    for name_, box_, device_ in pend.get('lama_empty', []):
        lama_logged(project, ch, pg, name_, box_, device_, empty=True)
    for n, shapes, method in pend.get('mask', []):
        cur = next((f for f in (load_mask(project, ch, pg) or {}).get('fragments', []) if f.get('n') == n), None)
        all_shapes = (cur['shapes'] if cur else []) + shapes
        mask_update(project, ch, pg, n, shapes=all_shapes, method=method, cleaned=all_shapes)
    for n in pend.get('mask_drop', []):
        mask_update(project, ch, pg, n, drop=True)
    pending_rename(project, ch, pg, renames)
    mask_rename(project, ch, pg, renames)
    import shutil; shutil.rmtree(work, ignore_errors=True)
    if bad:
        log('warning: ' + '; '.join(bad))
    if not rendered:
        cmd_render(project, ch, pg, views=vs, log=log, only=vs is not None)


# ---------------------------------------------------------------- new page with AI (one call)

READ_SCHEMA = {
    'type': 'object',
    'properties': {'blocks': {'type': 'array', 'items': {
        'type': 'object',
        'properties': {
            'box': {'type': 'array', 'items': {'type': 'integer'}, 'description': 'x0,y0,x1,y1 of the lettering, image px'},
            'kind': {'type': 'string', 'enum': ['bubble', 'narration', 'thought', 'free', 'sound_in_bubble', 'title', 'note']},
            'role': {'type': 'string', 'enum': ['dialogue', 'shout', 'thought', 'narration', 'note', 'sound', 'title']},
            'source': {'type': 'string'}, 'es': {'type': 'string'}, 'en': {'type': 'string'}, 'pt': {'type': 'string'},
        },
        'required': ['box', 'kind', 'role', 'source', 'es', 'en', 'pt'], 'additionalProperties': False}}},
    'required': ['blocks'], 'additionalProperties': False}

SFX_KEEP = "The only lettering left alone is sound effects drawn as part of the art (big stylised onomatopoeia) and brand logos."
# a raw in a Latin alphabet (a scanlation's English): its sound effects are words a reader reads, lettered by the team
# that translated it; left in English they were the most visible miss of Hiyoku Renri c001 (SHOUT, RUMBLE, Munch, tap
# tap, Staaaare were all left out by the reading)
SFX_TRANSLATE = ("Sound effects written in words of the original's alphabet (SHOUT, RUMBLE, Munch, tap tap, WOOOSH, Staaare, "
                 "Grab), small or big, stylised, outlined or over the drawing, are lettering to replace too: list each one "
                 "(kind \"free\", role \"sound\"), each word or repeated word group with its own box. Only sound effects "
                 "drawn in another script (Japanese kana) and brand logos are left alone.")


def sfx_rule(rl):
    """The reading's rule for sound effects: translated when the raw is lettered in a Latin alphabet (rules
    obra.idioma_original), else left as drawn."""
    return SFX_TRANSLATE if latin_raw(rl) else SFX_KEEP


def latin_raw(rl):
    src = (((rl or {}).get('obra') or {}).get('idioma_original') or ((rl or {}).get('obra') or {}).get('idioma_origen') or '').lower()
    return src in ocr.LATIN


READ_PROMPT = """This is one manga page. List every piece of lettering a scanlation team must replace: speech balloons, thoughts, narration boxes, titles, chapter headers, notes, signs, map labels, captions drawn over the art, and sound words written inside balloons. {sfx} A label or sign in the drawing is lettering (kind "free"): list it with its box. A name drawn as a big sign or logo (a character's or a place's name) stays as drawn: when such a sign mixes a name with words to translate ("ASTON MACHAN HERE"), the block is only those words, with their own box. Lettering printed on a drawn object that reads the same in any language (the title on a book's cover, a brand, a logo) and a printed page drawn as background (a dictionary entry, a newspaper, a page of a book) are part of the drawing: leave them out, unless a balloon or caption reads them aloud. Handwriting a character writes (a note, a letter, a diary page) is lettering. Balloons drawn over a sign are blocks of their own. The page number printed in a margin or corner (a lone number like "43") is not lettering: leave it out. A small balloon holding only punctuation ("...", "!", "?!") is a block of its own, its text as written. Every balloon is a block of its own, even one that only continues another's word or holds a single letter ("BRO..." / "...THER" / "...O..." in three balloons are three blocks).

For each block give its box (the lettering itself, in pixels of this image), what kind it is, the font role, the original text, and its translation into {langs}. Write translations in capitals like the original lettering, with correct punctuation (¡ ¿ in Spanish), and put line breaks (\\n) that make a balanced block for the balloon shape. If the original is already English, en keeps its meaning in the team's own words.

{quality}

The work's rules are given above (translation decisions, style per language, glossary: use these terms exactly).{hint}"""

# the work's rules go first in the reading's prompt, alone in their block: the same for every page of a work, they are
# read from the prompt cache after the first page (a twentieth of the price)
READ_RULES = "The work's rules (translation decisions, style per language, glossary: use these terms exactly):\n"
LANG_NAMES = {'es': 'neutral Latin American Spanish (es)', 'en': 'English (en)', 'pt': 'Brazilian Portuguese (pt)'}


def read_schema(langs):
    """READ_SCHEMA asking only for these languages' translations (a work made in Spanish only pays no EN/PT)."""
    import copy
    sc = copy.deepcopy(READ_SCHEMA)
    it = sc['properties']['blocks']['items']
    for l in LANGS:
        if l not in langs and l in it['properties']:
            it['properties'].pop(l); it['required'].remove(l)
    return sc

def translating_rules():
    """The studio's rules of translating, the agent guide's `## Translating` (translating.md, which the server's guide
    includes too), without what is marked for one kind of reader (the agent's tools, lettering, solo type); the
    work's scan's own text instead when it has one (its Prompts, prompts.py)."""
    import prompts
    return prompts.text('traduccion') or translating_default()


def translating_default():
    """translating_rules as Capikoma has them (what a scan's Prompts start from)."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'translating.md'), encoding='utf-8') as f:
        text = f.read()
    text = re.sub(r'<!--/?auto-->', '', text)  # (the flow's own: kept here, out of the agents' guide)
    text = re.sub(r'<!--(\w+)-->.*?<!--/\1-->', '', text, flags=re.S)
    # (a bullet whose start was the agent's: what's left of it is a bullet of its own)
    text = re.sub(r'\n (?=\S)', '\n- ', text)
    return re.sub(r'\n{3,}', '\n\n', text).strip()


FAST_MODELS = ('claude-opus-5-5', 'claude-opus-5', 'claude-opus-4-8')


def usage_of(resp):
    """A response's tokens for ai-spend.jsonl: input, output, prompt-cache reads/writes, and `speed: fast` (fast mode
    is priced at twice the standard rate)."""
    u = resp.usage
    d = {'input': u.input_tokens, 'output': u.output_tokens}
    cr, cw = getattr(u, 'cache_read_input_tokens', 0) or 0, getattr(u, 'cache_creation_input_tokens', 0) or 0
    if cr or cw:
        d.update(cache_read=cr, cache_write=cw)
    if getattr(u, 'speed', None) == 'fast':
        d['speed'] = 'fast'
    return d


class _FastMessages:
    """client.beta.messages with Opus fast mode (up to 2.5x the output speed: the reading went from 12 s to 5 s) on
    the calls made with fast=True, unless CAPIKOMA_AI_FAST=0; a call fast mode refuses (its own rate limit, a model without it) is made
    again at standard speed."""
    def __init__(self, messages):
        self._m = messages

    def create(self, fast=False, **kw):
        # (only the reading asks for it: its long output is what a page waits for; short answers (the check, the
        # mask review) spend their time before the first token, where fast mode buys nothing: measured 2.3 s vs 2.5 s)
        if fast and os.environ.get('CAPIKOMA_AI_FAST', '1') != '0' and kw.get('model') in FAST_MODELS:
            import anthropic
            fk = dict(kw, speed='fast', betas=list(kw.get('betas') or []) + ['fast-mode-2026-02-01'])
            try:
                return self._m.create(**fk)
            except (anthropic.RateLimitError, anthropic.BadRequestError, anthropic.PermissionDeniedError) as e:
                print(f'fast mode refused ({type(e).__name__}: {str(e)[:160]}): standard speed', file=sys.stderr, flush=True)
        return self._m.create(**kw)

    def __getattr__(self, k):
        return getattr(self._m, k)


class _FastBeta:
    def __init__(self, beta):
        self._b = beta
        self.messages = _FastMessages(beta.messages)

    def __getattr__(self, k):
        return getattr(self._b, k)


class _FastClient:
    def __init__(self, client):
        self._c = client
        self.beta = _FastBeta(client.beta)

    def __getattr__(self, k):
        return getattr(self._c, k)


def ai_client():
    import anthropic
    import unpaid
    unpaid.check()
    key = os.environ.get('ANTHROPIC_API_KEY') or open(os.path.join(ROOT, '.anthropic_key')).read().strip()
    # An organisation-level key needs the workspace (ANTHROPIC_WORKSPACE_ID or <root>/.anthropic_workspace)
    ws = os.environ.get('ANTHROPIC_WORKSPACE_ID') or ''
    wf = os.path.join(ROOT, '.anthropic_workspace')
    if not ws and os.path.exists(wf):
        ws = open(wf).read().strip()
    # gzip only: Debian's python3-brotli (1.1, pulled in by fonttools) can't decode the SDK's brotli responses
    headers = {'Accept-Encoding': 'gzip, deflate'}
    if ws:
        headers['anthropic-workspace-id'] = ws
    return _FastClient(anthropic.Anthropic(api_key=key, default_headers=headers))


# what image work on the server costs us (USD), charged to the wallet that ran it (x the margin, in Capikoma)
COMPUTE_USD = {'upscale': float(os.environ.get('CAPIKOMA_PRICE_UPSCALE') or 0.01), 'redraw': float(os.environ.get('CAPIKOMA_PRICE_REDRAW') or 0.003)}


def log_spend(project, ch, pg, usage, what):
    """One paid thing in <project>/.capikoma/ai-spend.jsonl: an AI call (its tokens) or server image work (`usd`),
    with the wallet of the work's scan that pays it and who started it (the scan's billing)."""
    import time
    sf = os.path.join(proj_dir(project), '.capikoma', 'ai-spend.jsonl')
    makedirs_for(sf)
    with open(sf, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps({'at': int(time.time() * 1000), 'day': time.strftime('%Y-%m-%d'), 'page': f'{ch}/{pg}', 'what': what,
                            'model': os.environ.get('CAPIKOMA_AI_MODEL', 'claude-opus-5-5'), 'wallet': os.environ.get('CAPIKOMA_WALLET', ''),
                            'by': os.environ.get('CAPIKOMA_PAYER', ''), **usage}) + '\n')
    chown(sf)


def bill_compute(bill, what):
    """Server image work (upscale, redraw) of page `bill` = (project, ch, pg): its cost logged."""
    if bill:
        log_spend(*bill, {'usd': COMPUTE_USD[what], 'model': f'server-{what}'}, what)


def ai_read(img_path, rules_text, hint="", langs=LANGS, rl_=None):
    import base64
    client = ai_client()
    data = base64.standard_b64encode(open(img_path, 'rb').read()).decode()
    langs = [l for l in LANGS if l in langs]
    resp = client.beta.messages.create(
        fast=True,
        model=os.environ.get('CAPIKOMA_AI_MODEL', 'claude-opus-5-5'),
        max_tokens=16000,
        betas=['server-side-fallback-2026-07-01'],
        fallbacks='default',
        output_config={'effort': os.environ.get('CAPIKOMA_AI_EFFORT', 'low'), 'format': {'type': 'json_schema', 'schema': read_schema(langs)}},
        messages=[{'role': 'user', 'content': [
            {'type': 'text', 'text': READ_RULES + (rules_text or '(none)'), 'cache_control': {'type': 'ephemeral'}},
            {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': data}},
            {'type': 'text', 'text': READ_PROMPT.format(sfx=sfx_rule(rl_), langs=', '.join(LANG_NAMES[l] for l in langs), quality=translating_rules(), hint=hint)}]}])
    if resp.stop_reason == 'refusal':
        raise SystemExit('the model declined this page')
    text = next(b.text for b in resp.content if b.type == 'text')
    return json.loads(text)['blocks'], usage_of(resp)


def work_langs(rl, base):
    """The work's languages (rules.yaml obra.idiomas, else all), the base first: a work made in Spanish only gets no
    EN/PT texts."""
    langs = [l for l in ((rl.get('obra') or {}).get('idiomas') or LANGS) if l in LANGS]
    if base not in langs:
        langs.append(base)
    return sorted(langs, key=lambda l: l != base)


UNTIL = ('upscale', 'mask', 'clean', 'all')


def rl_src(rl):
    """The key of the original text in the AI's blocks (READ_SCHEMA `source`)."""
    return 'source'


OCR_HINT = '''

An OCR found these lines of lettering (box x0,y0,x1,y1 in this image's pixels, then the text it read; it may misspell).
Each one is lettering to replace unless it is plainly a misread of the drawing: put every one inside exactly one
block, give each block the box that encloses its lines, and use them to read the text right.
{lines}'''


def ocr_lines(project, ch, pg, raw, rl, log=print):
    """The raw's lines of lettering by OCR, when its lettering is in a Latin alphabet (rules obra.idioma_original)
    and the OCR is installed; kept per raw like the reading. [] otherwise."""
    src = ((rl.get('obra') or {}).get('idioma_original') or (rl.get('obra') or {}).get('idioma_origen') or '').lower()
    if src not in ocr.LATIN or not ocr.available():
        return []
    cp = os.path.join(proj_dir(project), '.capikoma', 'cache', 'ocr', ch, f'{pg}.json')
    try:
        d = json.load(open(cp, encoding='utf-8'))
        if d.get('raw_mtime') == os.path.getmtime(raw):
            return d['lines']
    except Exception:
        pass
    lines = ocr.read_lines(raw)
    log(f'OCR: {len(lines)} line(s) of lettering')
    makedirs_for(cp)
    json.dump({'raw_mtime': os.path.getmtime(raw), 'lines': lines}, open(cp, 'w', encoding='utf-8'), ensure_ascii=False); chown(cp)
    return lines


def unread_balloons(img, boxes):
    """Balloons with lettering that no block covers (a small "HAH" both the reading and the OCR missed), found by
    code on the raw: closed light regions, not touching the page's edge, shaped like a balloon (filling most of
    their frame), holding letter-sized marks, and no block's box in them. -> [raw px boxes of the
    marks], for the reading's second look to read or reject."""
    H, W = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    white = (g > 200).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(white, connectivity=4)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 0.0004 * H * W or area > 0.05 * H * W or x == 0 or y == 0 or x + w >= W or y + h >= H:
            continue
        reg = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        inv = np.pad(1 - reg, 1, constant_values=1)
        cv2.floodFill(inv, None, (0, 0), 2)
        holes = (inv[1:-1, 1:-1] == 1).astype(np.uint8)
        if (reg.sum() + holes.sum()) < 0.6 * w * h:
            continue
        m, hl, hs, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
        # (letters of a short word often touch: one mark of a few letters counts too)
        marks = [k for k in range(1, m) if 3 <= hs[k, 3] <= 0.5 * h and hs[k, 2] <= 0.85 * w and hs[k, 4] >= 6]
        if not marks or sum(hs[k, 4] for k in marks) < 20:
            continue
        mx0 = x + min(hs[k, 0] for k in marks); my0 = y + min(hs[k, 1] for k in marks)
        mx1 = x + max(hs[k, 0] + hs[k, 2] for k in marks); my1 = y + max(hs[k, 1] + hs[k, 3] for k in marks)
        if mx1 - mx0 < 1.8 * (my1 - my0) and len(marks) < 3:
            continue  # a dot or a single mark (a pupil, a button), not a word
        if any(b[0] < x + w and b[2] > x and b[1] < y + h and b[3] > y and
               x <= (b[0] + b[2]) / 2 <= x + w and y <= (b[1] + b[3]) / 2 <= y + h for b in boxes):
            continue
        out.append([int(mx0), int(my0), int(mx1), int(my1)])
    return out


def detect_path(project, ch, pg):
    return os.path.join(proj_dir(project), '.capikoma', 'detect', ch, f'{pg}.json')


def detect_cached_items(project, ch, pg):
    """detect's items from its cache of this raw (never run here), less the giant false ones (drop_giants: their
    490 px letter height was measured against a balloon inside them). -> [items] or None (no cache of this raw)."""
    try:
        d = json.load(open(detect_path(project, ch, pg), encoding='utf-8'))
        if d.get('v') != DETECT_V or d.get('raw_mtime') != os.path.getmtime(raw_path(project, ch, pg)):
            return None
    except Exception:  # noqa: BLE001 (detect not run on this raw)
        return None
    img = raw_image(raw_path(project, ch, pg))
    return letters_read(two_balloons(drop_giants(d.get('items') or [], d.get('panels'))[0], img), img)


def detect_shapes(img, lines):
    """The page's lettering found by code, no AI: closed light balloons holding letter-like marks, and the OCR's
    lines (Latin raws) outside them grouped into blocks. -> items in reading order: {kind 'balloon' | 'on_art', box
    (the balloon or block, raw px), text_box (its letters), text (the OCR's, '' when it has none), lines}."""
    H, W = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    n, lab, st, _ = cv2.connectedComponentsWithStats((g > 200).astype(np.uint8), connectivity=4)
    items = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 0.0004 * H * W or area > 0.08 * H * W:
            continue
        cut = [x == 0, y == 0, x + w >= W, y + h >= H]
        if any(cut) and (sum(cut) > 1 or (h if cut[0] or cut[2] else w) > 0.25 * (H if cut[0] or cut[2] else W)):
            continue  # (the ground between panels; a balloon the page's edge cuts on one side is kept: read as the art, its text was never centred)
        reg = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        inv = np.pad(1 - reg, 1, constant_values=1)
        cv2.floodFill(inv, None, (0, 0), 2)
        holes = (inv[1:-1, 1:-1] == 1).astype(np.uint8)
        if (reg.sum() + holes.sum()) < 0.6 * w * h:
            continue  # (not balloon-shaped: a sky between lines, a shirt)
        m, hl, hs, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
        marks = [k for k in range(1, m) if 3 <= hs[k, 3] <= 0.5 * h and hs[k, 2] <= 0.85 * w and hs[k, 4] >= 6]
        if not marks or sum(hs[k, 4] for k in marks) < 20:
            continue
        mx0 = x + min(hs[k, 0] for k in marks); my0 = y + min(hs[k, 1] for k in marks)
        mx1 = x + max(hs[k, 0] + hs[k, 2] for k in marks); my1 = y + max(hs[k, 1] + hs[k, 3] for k in marks)
        if mx1 - mx0 < 1.8 * (my1 - my0) and len(marks) < 3 and my1 - my0 < 1.8 * (mx1 - mx0):
            continue  # a dot or a single mark (a pupil, a button), not a word
        items.append({'kind': 'balloon', 'box': [int(x), int(y), int(x + w), int(y + h)], 'text_box': [int(mx0), int(my0), int(mx1), int(my1)], 'lines': [],
                      **({'cut': True} if any(cut) else {})})
    free = []
    for ln in lines:
        cx, cy = (ln['box'][0] + ln['box'][2]) / 2, (ln['box'][1] + ln['box'][3]) / 2
        host = next((it for it in items if it['box'][0] <= cx <= it['box'][2] and it['box'][1] <= cy <= it['box'][3]), None)
        (host['lines'] if host else free).append(ln)
    # (a light patch of the drawing at the page's edge holds no line the OCR read)
    items = [it for it in items if not it.pop('cut', False) or it['lines']]
    for b in ocr.group_lines(free) if free else []:
        bx = b['box']
        items.append({'kind': 'on_art', 'box': [int(v) for v in bx], 'text_box': [int(v) for v in bx], 'lines': b['lines']})
    for it in items:
        it['lines'].sort(key=lambda l: (l['box'][1], l['box'][0]))
        if any(l.get('big') for l in it['lines']):
            it['big'] = True  # (read only when the page was read smaller: big stylised letters)
        if it['lines']:
            # (the OCR's lines too: letters touching the balloon's outline are no marks, and the box stopped short)
            it['text_box'] = [min([it['text_box'][0]] + [l['box'][0] for l in it['lines']]), min([it['text_box'][1]] + [l['box'][1] for l in it['lines']]),
                              max([it['text_box'][2]] + [l['box'][2] for l in it['lines']]), max([it['text_box'][3]] + [l['box'][3] for l in it['lines']])]
        it['text'] = '\n'.join(l['text'] for l in it['lines'])
        if it['lines'] and all(l.get('quad') for l in it['lines']):
            it['quads'] = [list(l['quad']) for l in it['lines']]  # (tilted handwriting: tilted_unread looks between them)
        it['lines'] = [l['box'] for l in it['lines']]
    order = reading_order([it['text_box'] for it in items])
    return [items[i] for i in order]


DETECT_V = 12  # the cache's shape: older ones are made again (4: outlined SFX hints, 5: balloons the page cuts, 6: tilted unread lines, 7: outlined SFX on the art, 8: no drawing proposed: marks without dots, window grids, 9: a caption's icon out of its text box, 10: a sign's words from the mask model, 11: a letter height far under its lines, 12: the marks the OCR lost read on the ink)
UNREAD = '[?]'  # an item's line of letters the OCR could not read, in its `text`


def unread_lines(g, lines, text_box):
    """Lines of letters inside an item that no OCR line covers (p012's MOMENTS between UNTIL JUST and AGO I WAS),
    found by code on the raw (grey, `g`): down its text box, runs of rows with ink between rows without (or the box's
    edge), about a line tall, as wide as a word, on none of its OCR lines. -> raw px boxes."""
    if not lines:
        return []
    H, W = g.shape[:2]
    h = float(np.median([b[3] - b[1] for b in lines]))
    pad = int(0.5 * h)
    x0 = max(0, int(text_box[0]), min(b[0] for b in lines) - pad); x1 = min(W, int(text_box[2]), max(b[2] for b in lines) + pad)
    ya, yb = max(0, int(text_box[1])), min(H, int(text_box[3]))
    if yb - ya < 0.5 * h or x1 - x0 < h:
        return []
    dark = g[ya:yb, x0:x1] < 110
    prof = dark.sum(1)
    on = prof >= max(2, 0.03 * (x1 - x0))
    empty = prof <= max(1, 0.01 * (x1 - x0))
    d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    out = []
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        # (empty rows on both sides, past a few rows of soft edge, or the box's edge: screentone's rows are never empty)
        if not (0.5 * h <= b - a <= 1.5 * h) or not (a == 0 or empty[max(0, a - 4):a].any()) or not (b == len(on) or empty[b:b + 4].any()):
            continue
        if any(min(ya + b, l[3]) - max(ya + a, l[1]) > 0.3 * (b - a) for l in lines):
            continue  # (a line the OCR read)
        cs = np.flatnonzero(dark[a:b].any(0))
        if len(cs) == 0 or cs[-1] - cs[0] < 0.8 * h:
            continue  # (a speck, a dash: not a word)
        band = dark[a:b, cs[0]:cs[-1] + 1]
        fill = band.mean()
        # (letters have strokes that stand: in some of its columns the ink is a third of the line high or more. A
        # balloon's own outline crossing the text box is a thin arc, a few px in every column: Fire Punch c002 p072's
        # top edge came as a «[?]» line and the clean erased it)
        if 0.08 <= fill <= 0.65 and np.percentile(band.sum(0), 90) >= 0.33 * (b - a):
            out.append([int(x0 + cs[0]), int(ya + a), int(x0 + cs[-1] + 1), int(ya + b)])
    return out


def tilted_unread(g, quads):
    """Lines of tilted handwriting the OCR skipped, found by code (detect has no text to compare): each gap between
    two read lines wide enough for one (tilted_gaps), stretched along the tilt to its ink (ocr.extend_quad), kept
    when it holds letters (dark marks over 3% of its band, rules along it left out, under half of it).
    -> [(quad, raw px box)], [] when the lines are not tilted or no gap holds letters."""
    virt = tilted_gaps(quads, None, '') or []
    out = []
    H, W = g.shape[:2]
    for q in virt:
        eq = ocr.extend_quad(g, q)
        cx, cy, L, h, ang = ocr.quad_frame(eq)
        ow, oh = int(L) + 2, int(h) + 2
        M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        M[0, 2] += ow / 2 - cx; M[1, 2] += oh / 2 - cy
        band = cv2.warpAffine(g, M, (ow, oh), flags=cv2.INTER_LINEAR, borderValue=255) < 110
        band[band.mean(axis=1) > 0.6] = False
        if band.size and 0.03 <= band.mean() <= 0.5:
            b = quad_box(eq)
            out.append((eq, [max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])]))
    return out


def big_letters(it, page_h):
    """Whether an item over the art is a sound effect: lines read only when the page was read smaller, or one or
    two lines of letters twice as tall as the page's (`page_h`, the median OCR line)."""
    if it['kind'] != 'on_art':
        return False
    if it.get('big'):
        return True
    hs = sorted(b[3] - b[1] for b in it['lines'])
    return bool(hs) and len(hs) <= 2 and page_h > 0 and hs[len(hs) // 2] >= 2 * page_h


def drawn_sfx(img, it):
    """Whether an item over the art is a sound effect by its look: a line or two of light letters in a dark outline
    across the drawing (flow.outlined_fill_ink; CMP4's "SPLASH", its letters 1.7 times the page's, was lettered in
    the dialogue's face). On a plain ground ("Nyan~" white in a black outline on a white panel) it may be a voice."""
    import flow
    if it['kind'] != 'on_art' or not it.get('lines') or len(it['lines']) > 2:
        return False
    return flow.outlined_fill_ink(img, it) is not None and not flow.plain_ground(img, it['text_box'])


def partial_sfx(img, items):
    """Sound-effect words no OCR or model read, near the page's sound effects of outlined light letters, in their
    style (p027's third "Ta", half hidden by a wall, beside two "Tap"): around each such item (2.5 times its size),
    outlined light letters (hints.outlined_light) outside every item, grouped as words, a group holding a letter as
    tall as the item's (12% either way), as heavy (its strokes 35%), its outline as wide (1 px) and with a halo when
    the item's letters have one.
    -> new items (on_art, sfx, partial, their text "[?]", unsure)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    H, W = g.shape
    taken = [it['text_box'] for it in items]
    out = []
    for it in [x for x in items if x.get('sfx')]:
        h = it.get('hint') or {}
        if not h.get('stroke') or not h.get('letter_height') or h.get('vertical'):
            continue
        x0, y0, x1, y1 = it['text_box']
        mine = hints.outlined_letters(img, it['text_box'])
        if not mine:
            continue
        sw = mine[0]['width']
        halo = any(e['halo'] for e in mine[0]['each'])
        wt = float(np.median([e['weight'] for e in mine[0]['each']]))
        lv = float(np.median([e['level'] for e in mine[0]['each']]))
        lh = float(h['letter_height'])
        r = int(2.5 * max(x1 - x0, y1 - y0))
        X0, Y0, X1, Y1 = max(0, x0 - r), max(0, y0 - r), min(W, x1 + r), min(H, y1 + r)
        p = hints.outlined_light(g[Y0:Y1, X0:X1], np.ones((Y1 - Y0, X1 - X0), bool), 1, parts=True)
        if not p:
            continue
        free = [dict(e, box=[e['box'][0] + X0, e['box'][1] + Y0, e['box'][2] + X0, e['box'][3] + Y0]) for e in p['each']]
        free = [e for e in free if all(layout.part_in(e['box'], t) < 0.5 for t in taken + [o['text_box'] for o in out])]
        # (as white, and strokes not much thinner: a letter's piece; an ear or a motion line drawn alike is thinner)
        free = [e for e in free if e['weight'] >= 0.4 * wt and e['level'] >= lv - 12]
        # one word: letters closer than half a letter's height
        groups = []
        for e in sorted(free, key=lambda e: e['box'][0]):
            gap = 0.5 * lh
            for gr in groups:
                b = gr['box']
                if e['box'][0] - gap <= b[2] and b[0] - gap <= e['box'][2] and e['box'][1] - gap <= b[3] and b[1] - gap <= e['box'][3]:
                    gr['box'] = [min(b[0], e['box'][0]), min(b[1], e['box'][1]), max(b[2], e['box'][2]), max(b[3], e['box'][3])]
                    gr['each'].append(e)
                    break
            else:
                groups.append({'box': list(e['box']), 'each': [e]})
        for gr in groups:
            like = [e for e in gr['each'] if abs((e['box'][3] - e['box'][1]) - lh) <= 0.12 * lh and abs(e['width'] - sw) <= 1 and e['halo'] == halo
                    and abs(e['weight'] - wt) <= 0.35 * wt]
            if not like:
                continue
            m = int(round(sw)) + 3  # (its outline and halo round the fills)
            b = gr['box']
            tb = [max(0, b[0] - m), max(0, b[1] - m), min(W, b[2] + m), min(H, b[3] + m)]
            out.append({'kind': 'on_art', 'box': tb, 'text_box': tb, 'lines': [tb], 'text': UNREAD, 'unread': [tb], 'seen_by': 'code',
                        'score': 0.0, 'sfx': True, 'partial': True})
    return out


def detect_sure(it, ocr_ran, model_ran):
    """Whether detect stands by an item: with the model, both sources saw it (score 0.5 up), or the model alone very
    surely (0.8 up); without it, an OCR line in it or no OCR on the raw (a light region with marks and no OCR line in
    it, on a raw the OCR reads: maybe the drawing)."""
    if not model_ran:
        return bool(it['lines']) or not ocr_ran
    sc = it.get('score') or 0
    return (it['seen_by'] == 'both' and sc >= 0.5) or (it['seen_by'] == 'model' and sc >= 0.8)


def lettering_balloon(raw, it):
    """Whether a proposal of detect's in a balloon (sure: false) is lettering all the same: a small closed balloon
    (the layout model's box, a few letters high, its light region kept inside it and filling it) of one light colour
    with ink inside its text box (sbr2 p002's last "HAH", skipped and left raw). Lines of the art have no such
    balloon. -> bool."""
    bb = it.get('balloon_box')
    if it['kind'] != 'balloon' or not bb or it.get('in_art'):
        return False
    H, W = raw.shape[:2]
    bx0, by0, bx1, by1 = [float(v) for v in bb]
    tb = [int(round(v)) for v in it['text_box']]
    if max(bx1 - bx0, by1 - by0) > 0.12 * min(H, W) or tb[0] < bx0 - 2 or tb[1] < by0 - 2 or tb[2] > bx1 + 2 or tb[3] > by1 + 2 \
            or tb[2] - tb[0] < 4 or tb[3] - tb[1] < 4:
        return False
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    reg = own_region(g, tb, bb)
    if reg is None:
        return False
    reg = reg > 0
    y0, y1, x0, x1 = bbox_of(reg)
    m = max(3.0, 0.06 * max(bx1 - bx0, by1 - by0))
    if x0 < bx0 - m or y0 < by0 - m or x1 > bx1 + m or y1 > by1 + m or reg.sum() < 0.35 * (bx1 - bx0) * (by1 - by0):
        return False
    ground = float(np.median(g[reg]))
    ink = float((g[tb[1]:tb[3], tb[0]:tb[2]] < ground - 60).mean())
    if ground < 200 or not 0.04 <= ink <= 0.6:
        return False
    # (one colour, 2 px in: the letters' and the outline's soft edges belong to them; flow.balloon_plain's measure)
    px = raw[cv2.erode(reg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0].reshape(-1, 3).astype(np.float32)
    return len(px) >= 30 and float((np.abs(px - np.median(px, 0)).max(1) <= 30).mean()) >= 0.9


def dots_marks(g, box):
    """Whether a box holds an ellipsis: two marks or more of dark ink wholly inside it, each solid and round enough
    (half its box or more inked, at most twice as long as wide), alike in size (2.5 times at most) and in a row or
    a column. A rooftop's lines, a finger or an apron's edge (the drawing, proposed by the code alone) hold none."""
    H, W = g.shape
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return False
    _, _, st, cen = cv2.connectedComponentsWithStats((g[y0:y1, x0:x1] < 110).astype(np.uint8), connectivity=8)
    bw, bh = x1 - x0, y1 - y0
    dots = [(s, c) for s, c in zip(st[1:], cen[1:]) if s[4] >= 4 and s[0] > 0 and s[1] > 0 and s[0] + s[2] < bw and s[1] + s[3] < bh
            and max(s[2], s[3]) <= 2 * min(s[2], s[3]) and s[4] >= 0.5 * s[2] * s[3]]
    for i, (a, ca) in enumerate(dots):
        for b, cb in dots[i + 1:]:
            if max(a[4], b[4]) <= 2.5 * min(a[4], b[4]) and (abs(ca[1] - cb[1]) <= max(a[3], b[3]) or abs(ca[0] - cb[0]) <= max(a[2], b[2])):
                return True
    return False


def _mark_pieces(g, box, lh):
    """The ink pieces of a box (dark, wholly inside it: a balloon's outline or the art crossing its edge isn't one), the
    pieces of one glyph a pixel apart joined, each `(x0, y0, x1, y1, area)` in page px, and what each is for `lh` tall
    letters: 'dot' (small, solid, round), 'mark' (a ? or !: a stroke about a letter tall with a dot just below it) or
    'letter'. A ? or ! glyph is its stroke and its dot together, a thin one's broken stroke too."""
    H, W = g.shape
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return []
    ink = (g[y0:y1, x0:x1] < 110).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(ink, np.ones((3, 3), np.uint8)), connectivity=8)
    bw, bh = x1 - x0, y1 - y0
    ps = []
    for i in range(1, n):
        sx, sy, sw, sh, _ = st[i]
        area = int((ink[sy:sy + sh, sx:sx + sw] & (lab[sy:sy + sh, sx:sx + sw] == i)).sum())
        if area < 4 or sx <= 0 or sy <= 0 or sx + sw >= bw or sy + sh >= bh:
            continue
        ps.append([x0 + sx, y0 + sy, x0 + sx + sw, y0 + sy + sh, area])
    out = []
    for p in ps:
        w, h = p[2] - p[0], p[3] - p[1]
        if 0.1 * lh <= max(w, h) <= 0.45 * lh and max(w, h) <= 1.6 * min(w, h) and p[4] >= 0.25 * w * h:
            out.append(p + ['dot'])
        else:
            out.append(p + ['letter'])
    # (a stroke with a dot just under it is a ? or a !: the dot is part of it)
    for p in out:
        w, h = p[2] - p[0], p[3] - p[1]
        if p[5] != 'letter' or not 0.4 * lh <= h <= 1.5 * lh or w > 0.75 * h:
            continue
        cx = (p[0] + p[2]) / 2
        under = [d for d in out if d[5] == 'dot' and abs((d[0] + d[2]) / 2 - cx) <= max(0.35 * lh, w / 2) and 0 <= d[1] - p[3] <= 0.5 * lh]
        if under:
            d = min(under, key=lambda d: d[1])
            d[5] = 'used'
            p[3], p[4] = d[3], p[4] + d[4]
            p[5] = 'mark'
            p.append('!' if w <= 0.3 * h else '?')
    # (a thin glyph's stroke in two pieces: the one touching a ? or ! is part of it)
    for p in out:
        if p[5] != 'mark':
            continue
        for q in out:
            if q[5] == 'letter' and q[0] <= p[2] + 2 and p[0] <= q[2] + 2 and q[1] <= p[3] + 2 and p[1] <= q[3] + 2 and q[3] - q[1] < p[3] - p[1]:
                q[5] = 'used'
                p[0], p[1], p[2], p[3], p[4] = min(p[0], q[0]), min(p[1], q[1]), max(p[2], q[2]), max(p[3], q[3]), p[4] + q[4]
    return [p for p in out if p[5] != 'used']


def _marks_said(ps, column):
    """Marks pieces in reading order (down a `column`, else left to right) as text: dots in a row are one "...", each ?
    or ! itself."""
    ps = sorted(ps, key=lambda p: (p[1], p[0]) if column else (p[0], p[1]))
    out, dots = '', 0
    for p in ps + [None]:
        if p is not None and p[5] == 'dot':
            dots += 1
            continue
        # (a lone dot is as likely a comma or a speck: only a row of them is said)
        out += '...' if dots >= 2 else ''
        dots = 0
        if p is not None:
            out += p[6]
    return out


def read_marks(g, it, page_h):
    """The marks the OCR missed in an item, read on its ink (dots, ? and !; a lost "..." is the usual: FP p002's
    «HAAH...» read HAAH, Hiyoku p021's «...?» read nothing). An item the OCR read nothing in: the marks alone in its
    text box, when that's all its ink holds. An item with lines: the marks after the last letter of its last line, in
    reading order (to the right of a line, below a column of letters), dots only. -> the item's text with them, or None when the
    ink says nothing more (or holds letters it can't read: those stay the OCR's and the `[?]`'s)."""
    if it.get('kind') != 'balloon':
        return None
    ls = it.get('lines') or []
    text = it.get('text') or ''
    if not ls or not text.strip():
        lh = float(page_h or 0)
        if lh < 8:
            return None
        ps = _mark_pieces(g, it['text_box'], lh)
        if not ps or any(p[5] == 'letter' for p in ps):
            return None
        xs, ys = [p[0] for p in ps] + [p[2] for p in ps], [p[1] for p in ps] + [p[3] for p in ps]
        said = _marks_said(ps, max(ys) - min(ys) > max(xs) - min(xs))
        return said or None
    lines = text.split('\n')
    # (each line and its words, when the OCR said one per line; else the last only)
    pairs = list(enumerate(ls)) if len(lines) == len(ls) else [(len(lines) - 1, ls[-1])]
    changed = False
    for i, (lx0, ly0, lx1, ly1) in pairs:
        if lines[i].strip() in ('', UNREAD):
            continue
        column = (ly1 - ly0) > 2.5 * (lx1 - lx0)
        if column:
            lh = float(lx1 - lx0)
            box = [lx0 - 0.3 * lh, ly0, lx1 + 0.3 * lh, ly1 + 2.5 * lh]
        else:
            lh = float(ly1 - ly0)
            box = [lx0, ly0 - 0.25 * lh, lx1 + 2.5 * lh, ly1 + 0.25 * lh]
        if lh < 8:
            continue
        bb = it.get('balloon_box') or it.get('box')
        if bb:
            box = [max(box[0], bb[0]), max(box[1], bb[1]), min(box[2], bb[2]), min(box[3], bb[3])]
        ps = _mark_pieces(g, box, lh)
        key = (lambda p: p[3]) if column else (lambda p: p[2])
        letters = [p for p in ps if p[5] == 'letter']
        if not letters:
            continue
        end = max(key(p) for p in letters)
        # (after letters only the dots: a slanted ! and a ? look too alike beside them; a row of them alike in size
        # starting by the last letter, never the screentone's dots around)
        dots = sorted((p for p in ps if p[5] == 'dot' and key(p) > end), key=key)
        row, at = [], end
        for p in dots:
            c = ((p[0] + p[2]) / 2, (p[1] + p[3]) / 2)
            if not row:
                if key(p) - at > 0.9 * lh:
                    break
            else:
                q = row[-1]
                qc = ((q[0] + q[2]) / 2, (q[1] + q[3]) / 2)
                if np.hypot(c[0] - qc[0], c[1] - qc[1]) > 0.8 * lh or max(p[4], q[4]) > 2.5 * min(p[4], q[4]):
                    continue
            row.append(p)
        said = _marks_said(row, column)
        if not said:
            continue
        have = re.search(r'[.…?!¿¡,]*$', lines[i]).group(0)
        # (what the OCR got of them already: kept when it holds as much)
        if len(have.replace('…', '.')) >= len(said.replace('...', '.')) and have.replace('…', '...').count('.') >= said.count('.'):
            continue
        lines[i] = lines[i][:len(lines[i]) - len(have)] + said
        changed = True
    return '\n'.join(lines) if changed else None


def dot_lines(g, it):
    """Rows of dots the OCR read as no line of a balloon's letters: a «...» standing alone above or below its words (FP
    p001's «...\nBROTH-\nER!», «JUST\nRELAX\n...»), so they are neither left on the clean nor out of the guion. Only
    lines across (a column of letters keeps its own). -> [row box, raw px], top to bottom."""
    ls = it.get('lines') or []
    # (on the art too, three dots in a row at least: Fire Punch c003 p105's «IF I'M NOT DOING ANYTHING / ...» lost its
    # last line; the drawing's specks seldom make three alike in a row under the words)
    art = it.get('kind') == 'on_art'
    if (it.get('kind') != 'balloon' and not art) or not ls or any((b[3] - b[1]) > 1.5 * (b[2] - b[0]) for b in ls):
        return []
    lh = float(np.median([b[3] - b[1] for b in ls]))
    if lh < 8:
        return []
    tb = it.get('text_box') or ls[0]
    bb = it.get('balloon_box') or it.get('box') or tb
    if art:
        # (no balloon to keep to: the box is its letters')
        bb = [tb[0] - lh, tb[1] - 1.5 * lh, tb[2] + lh, tb[3] + 1.5 * lh]
    box = [max(bb[0], tb[0] - lh), max(bb[1], tb[1] - 1.5 * lh), min(bb[2], tb[2] + lh), min(bb[3], tb[3] + 1.5 * lh)]
    dots = [p for p in _mark_pieces(g, box, lh) if p[5] == 'dot']
    # (not a line's own: its marks inside it)
    free = [p for p in dots if not any(b[0] - 0.2 * lh <= (p[0] + p[2]) / 2 <= b[2] + 0.2 * lh and b[1] - 0.15 * lh <= (p[1] + p[3]) / 2 <= b[3] + 0.15 * lh for b in ls)]
    rows = []
    for p in sorted(free, key=lambda p: (p[0] + p[2]) / 2):
        cy = (p[1] + p[3]) / 2
        r = next((r for r in rows if abs(r['cy'] - cy) <= 0.3 * lh and (p[0] + p[2]) / 2 - r['x1'] <= 0.8 * lh), None)
        if r is None:
            rows.append({'cy': cy, 'ps': [p], 'x1': (p[0] + p[2]) / 2})
        else:
            r['ps'].append(p)
            r['x1'] = (p[0] + p[2]) / 2
    out = []
    for r in rows:
        if len(r['ps']) < (3 if art else 2):
            continue
        x0, y0 = min(p[0] for p in r['ps']), min(p[1] for p in r['ps'])
        x1, y1 = max(p[2] for p in r['ps']), max(p[3] for p in r['ps'])
        # (above the first line or below the last, near the words: between two lines it's another line the OCR read)
        top, bottom = min(b[1] for b in ls), max(b[3] for b in ls)
        # (and under the words, a row as short as an ellipsis: a balloon's edge or the tone around has none)
        lx0, lx1 = min(b[0] for b in ls), max(b[2] for b in ls)
        if not (lx0 <= (x0 + x1) / 2 <= lx1) or x1 - x0 > 2.5 * lh or len(r['ps']) > 4:
            continue
        if (y1 <= top and top - y1 <= 1.2 * lh) or (y0 >= bottom and y0 - bottom <= 1.2 * lh):
            out.append([int(x0), int(y0), int(x1), int(y1)])
    return sorted(out, key=lambda b: b[1])


def art_kept(project, ch, pg, shape):
    """What a fill must never paint over, at the page's size `shape`: the raw's dark ink outside where letters were
    (review.letter_zones: the items' lines, the mask model's letter pieces, the AI masks), the drawing around a
    balloon's letters. None when it can't be told (no detect yet)."""
    try:
        import review
        raw = cv2.imread(raw_path(project, ch, pg), cv2.IMREAD_GRAYSCALE)
        d = json.load(open(detect_path(project, ch, pg), encoding='utf-8'))
        zone = review.letter_zones(project, ch, pg, raw_path(project, ch, pg), raw.shape[:2], d.get('items') or [])
    except (Exception, SystemExit):  # noqa: BLE001 (no raw, no detect: nothing kept back, the fill as it was)
        return None
    art = ((raw < review.DAMAGE_DARK) & ~zone).astype(np.uint8)
    # (drawing is lines and shapes; a speck, a dash or a smudge left by the letters is what a fill is for)
    n, lab, st, _ = cv2.connectedComponentsWithStats(art, connectivity=8)
    art = (np.isin(lab, [i for i in range(1, n) if st[i, 4] >= review.DAMAGE_PX]) * 255).astype(np.uint8)
    return cv2.resize(art, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) if art.shape != tuple(shape[:2]) else art


def detect_marks(project, ch, pg):
    """The drawn marks detect found at the start of balloon texts (caption_mark, raw px boxes) on this page."""
    try:
        return [it['mark'] for it in json.load(open(detect_path(project, ch, pg), encoding='utf-8')).get('items') or [] if it.get('mark')]
    except Exception:  # noqa: BLE001 (no detect yet: none known)
        return []


def off_marks(zone, marks, s):
    """A clean's page-size `zone` less detect's marks (raw px boxes at x`s`, 2 raw px grown): the clean never erases them."""
    for b in marks:
        x0, y0, x1, y1 = [int(round((v + d) * s)) for v, d in zip(b, (-2, -2, 2, 2))]
        zone[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 0
    return zone


def caption_mark(g, it):
    """The drawn mark at the start of a balloon's text (an icon before a caption's letters: yeo p002's horseshoe): the
    ink of its text box left of every OCR line, one piece as tall as 1.4 of its lines or more, about square, a gap
    from the letters. -> (its box, raw px; the text box's new left: halfway in the gap), or None. The text box
    held it, and the clean erased it with the letters, the lettering centred over it."""
    ls = it.get('lines') or []
    if it.get('kind') != 'balloon' or not ls or it.get('unread'):
        return None
    tb = [int(round(v)) for v in it['text_box']]
    lx0 = int(min(b[0] for b in ls))
    lh = float(np.median([b[3] - b[1] for b in ls]))
    y0, y1 = max(0, tb[1]), min(g.shape[0], tb[3])
    x0, x1 = max(0, tb[0]), min(g.shape[1], lx0)
    if x1 - x0 < lh or y1 - y0 < 4:
        return None
    n, _, st, _ = cv2.connectedComponentsWithStats((g[y0:y1, x0:x1] < 110).astype(np.uint8), connectivity=8)
    ps = [st[i] for i in range(1, n) if st[i, 4] >= 6]
    if not ps:
        return None
    big = max(ps, key=lambda p: p[4])
    bx0, by0, bx1, by1 = x0 + int(big[0]), y0 + int(big[1]), x0 + int(big[0] + big[2]), y0 + int(big[1] + big[3])
    gap = lx0 - bx1
    mid = (by0 + by1) / 2
    if (big[4] < 0.8 * sum(p[4] for p in ps) or big[3] < 1.4 * lh or not 0.5 <= big[2] / big[3] <= 2.0 or gap < 0.3 * lh
            or not min(b[1] for b in ls) <= mid <= max(b[3] for b in ls)):
        return None
    return [bx0, by0, bx1, by1], bx1 + int(np.ceil(gap / 2))


def window_grid(g, box, most=800):
    """Whether a box's ink is a grid of windows: forty small marks or more of one size (30% either way), 45% of
    the box's small marks or more each with a like mark a step away along both of the grid's two directions (the
    two steps between them most marks share, seen at any angle: a building in perspective). A balloon's letters may
    pass too: the caller asks only where the OCR read no word. At most `most` marks are compared (evenly taken)."""
    H, W = g.shape
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return False
    _, _, st, cen = cv2.connectedComponentsWithStats((g[y0:y1, x0:x1] < 110).astype(np.uint8), connectivity=8)
    small = [i for i in range(1, len(st)) if st[i, 4] >= 3 and st[i, 2] <= 30 and st[i, 3] <= 30]
    if len(small) < 40:
        return False
    mw, mh = np.median(st[small, 2]), np.median(st[small, 3])
    alike = [i for i in small if abs(st[i, 2] - mw) <= max(1.5, 0.3 * mw) and abs(st[i, 3] - mh) <= max(1.5, 0.3 * mh)]
    if len(alike) < 40:
        return False
    share = 1.0
    if len(alike) > most:
        share = most / len(alike)
        alike = alike[::int(np.ceil(len(alike) / most))]
    P = cen[alike]
    D = P[None, :, :] - P[:, None, :]
    L = np.hypot(D[..., 0], D[..., 1])
    np.fill_diagonal(L, np.inf)
    reach = 3 * np.median(L.min(1))
    near = (L <= reach) & ((D[..., 0] > 0) | ((D[..., 0] == 0) & (D[..., 1] > 0)))
    steps = D[near]
    if len(steps) < 2:
        return False

    def tol(v):
        return 0.2 * np.hypot(*v) + 1
    count = np.array([int((np.hypot(*(steps - v).T) <= tol(v)).sum()) for v in steps])
    v1 = steps[int(np.argmax(count))]
    a1 = np.arctan2(v1[1], v1[0])
    off = np.abs(np.sin(np.arctan2(steps[:, 1], steps[:, 0]) - a1)) >= 0.5
    if not off.any():
        return False
    v2 = steps[int(np.argmax(np.where(off, count, -1)))]

    def has(v):
        return (np.hypot(*(D - v).transpose(2, 0, 1)) <= tol(v)).any(1) | (np.hypot(*(D + v).transpose(2, 0, 1)) <= tol(v)).any(1)
    return float((has(v1) & has(v2)).sum()) >= 0.45 * len(small) * share


def detect_found(img, lines, dets, latin=False):
    """The page's items from the code's shapes, the OCR's lines and the model's boxes (layout.merge), each with its
    ladder (the tools to try, cheapest first), `sure`, its panel and typography hints (never in columns on a
    Latin-script raw, `latin`). -> (items, panel boxes)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    # (a thin box only when it holds an ellipsis: «...» alone is 6 px tall, Fire Punch c003 p103)
    thin_dots = lambda tb: dots_marks(g, [tb[0] - 4, tb[1] - 4, tb[2] + 4, tb[3] + 4])
    code = []
    for it in detect_shapes(img, lines):
        tb = it['text_box']
        if min(tb[2] - tb[0], tb[3] - tb[1]) >= 10:
            code.append(it)
        elif thin_dots(tb):
            # (its box grown to hold its dots whole: each reading of them looks only at ink wholly inside it)
            it['text_box'] = [max(0, tb[0] - 4), max(0, tb[1] - 4), min(g.shape[1], tb[2] + 4), min(g.shape[0], tb[3] + 4)]
            code.append(it)
    model_ran = dets is not None
    items = layout.merge(code, dets)
    hs = sorted(l['box'][3] - l['box'][1] for l in lines if not l.get('big'))
    page_h = hs[len(hs) // 2] if hs else 0
    out = []
    for it in items:
        # lines of its letters the OCR missed: in its lines (in order), "[?]" in its text
        tilt = tilted_unread(g, it['quads']) if it.get('quads') else []
        miss = [] if tilt or not it['lines'] else unread_lines(g, it['lines'], it['text_box'])
        if tilt:
            # (tilted handwriting: the line the OCR skipped, in its place among the others, its quad with it)
            said = it['text'].split('\n') if it['text'] else [''] * len(it['lines'])
            both = sorted(list(zip(it['lines'], said, it['quads'])) + [(b, UNREAD, q) for q, b in tilt],
                          key=lambda p: ocr.quad_frame(p[2])[1] - ocr.quad_frame(p[2])[0] * np.tan(np.radians(ocr.quad_frame(p[2])[4])))
            it['lines'], it['text'], it['quads'] = [p[0] for p in both], '\n'.join(p[1] for p in both), [p[2] for p in both]
            it['unread'] = [b for _, b in tilt]
            u = ocr.union(it['lines'])
            it['text_box'] = [min(it['text_box'][0], u[0]), min(it['text_box'][1], u[1]), max(it['text_box'][2], u[2]), max(it['text_box'][3], u[3])]
            if it['kind'] != 'balloon':
                it['box'] = [min(it['box'][0], u[0]), min(it['box'][1], u[1]), max(it['box'][2], u[2]), max(it['box'][3], u[3])]
        if miss:
            said = it['text'].split('\n') if it['text'] else [''] * len(it['lines'])
            both = sorted(list(zip(it['lines'], said)) + [(b, UNREAD) for b in miss], key=lambda p: (p[0][1], p[0][0]))
            it['lines'], it['text'], it['unread'] = [p[0] for p in both], '\n'.join(p[1] for p in both), miss
        # (the marks the OCR lost, read on the ink: "..." balloons, a «HAAH...» read HAAH, a «...» line of its own)
        rows = dot_lines(g, it)
        if rows and it.get('text'):
            said_ = it['text'].split('\n')
            if len(said_) == len(it['lines']):
                both = sorted(list(zip(it['lines'], said_, it.get('quads') or [None] * len(said_)))
                              + [(b, '...', [b[0], b[1], b[2], b[1], b[2], b[3], b[0], b[3]]) for b in rows], key=lambda p: p[0][1])
                it['lines'], it['text'] = [p[0] for p in both], '\n'.join(p[1] for p in both)
                if it.get('quads'):
                    it['quads'] = [p[2] for p in both]
                u = ocr.union(it['lines'])
                it['text_box'] = [min(it['text_box'][0], u[0]), min(it['text_box'][1], u[1]), max(it['text_box'][2], u[2]), max(it['text_box'][3], u[3])]
                if it['kind'] != 'balloon':
                    it['box'] = [min(it['box'][0], u[0]), min(it['box'][1], u[1]), max(it['box'][2], u[2]), max(it['box'][3], u[3])]
        said = read_marks(g, it, page_h)
        if said is not None:
            if not it.get('lines'):
                tb = [int(v) for v in it['text_box']]
                it['lines'], it['quads'] = [tb], [[tb[0], tb[1], tb[2], tb[1], tb[2], tb[3], tb[0], tb[3]]]
                it['marks_only'] = True
            it['text'] = said
        # (a caption's icon before its letters is drawing: the text box starts at the letters, every clean keeps it)
        mk = caption_mark(g, it)
        if mk:
            it['mark'], it['text_box'] = mk[0], [mk[1]] + list(it['text_box'][1:])
        if big_letters(it, page_h) or drawn_sfx(img, it):
            it['sfx'] = True
        it.pop('big', None)
        it['sure'] = detect_sure(it, bool(lines), model_ran)
        # (unsure and big, seen by the code alone: the drawing, half of what an agent got was eyes and collars; a
        # small one is kept when it holds a "..." the OCR can't read, its dots: dots_marks)
        tb = it['text_box']
        # (its dots looked for a few px around its box: a «...» alone in its balloon comes boxed tight to its dots, every dot
        # touching the edge, and was dropped, Fire Punch c003 p103)
        pad_ = [tb[0] - 4, tb[1] - 4, tb[2] + 4, tb[3] + 4]
        if it['seen_by'] == 'code' and not detect_sure(it, bool(lines), False) and ((tb[2] - tb[0]) * (tb[3] - tb[1]) >= 2500 or not dots_marks(g, pad_)):
            continue
        # (a building's windows in a regular grid, the OCR reading no word in 40% of its lines or more, junk in the
        # rest: DN p002's tower, proposed as text; a balloon's letters may stand in a lattice too, read)
        said = (it.get('text') or '').split('\n') if it.get('text') else []
        if lines and (not said or sum(s.strip() == UNREAD for s in said) >= 0.4 * len(said)) and window_grid(g, tb):
            continue
        x0, y0, x1, y1 = tb
        m = np.zeros(g.shape, np.uint8); m[max(0, y0):y1, max(0, x0):x1] = 255
        # the tools to try, cheapest first: the next only when the one before failed or left marks
        it['ladder'] = (['bubble_clean', 'clean_zone_fill', 'erase'] if it['kind'] == 'balloon' or flat_enough(img, m) else ['erase'])
        try:
            it['hint'] = hints.typography(img, tb, vertical_ok=not latin)
        except Exception:  # noqa: BLE001 (a hint is never worth a failed detect)
            it['hint'] = None
        # (a «...?» balloon's marks are lettered at the page's letter size, never at its dots': Hiyoku p021's came out a speck)
        if it.pop('marks_only', False) and it.get('hint') and page_h:
            it['hint']['letter_height'] = max(float(it['hint'].get('letter_height') or 0), float(page_h))
        out.append(it)
    try:
        more = partial_sfx(img, out)
    except Exception:  # noqa: BLE001 (a proposal is never worth a failed detect)
        more = []
    for it in more:
        it.update(sure=False, ladder=['erase'], hint=hints.typography(img, it['text_box'], vertical_ok=not latin))
    out += more
    out = drop_envelopes(out)
    out = split_detect_lobes(out, g)
    # (a box with nothing read in it and no line, over a twentieth of the page: a panel the layout model took for a
    # balloon, Fire Punch c003 p103's item 9 over the whole panel; a small one, its letters unread, stays)
    page_a = float(g.shape[0] * g.shape[1])
    out = [it for it in out if it.get('lines') or (it.get('text') or '').strip()
           or (it['text_box'][2] - it['text_box'][0]) * (it['text_box'][3] - it['text_box'][1]) <= 0.05 * page_a]
    lab, pboxes = layout.page_panels(g)
    for it in out:
        k = layout.panel_of(lab, pboxes, it['text_box'])
        it['panel'] = None if k is None else str(k)  # (as the cache's JSON keys are)
    return out, {str(k): v for k, v in pboxes.items()}


def split_detect_lobes(items, gray):
    """A balloon item whose lines sit in two balloons, or two lobes of a joined one (split_across_balloons on detect's
    items: Fire Punch c003 p103's item 6, «STEW...» and «...AND...» in the two lobes of one balloon, lettered as one).
    Only where each line has its words (`text` a line per line). -> the items, such ones in two."""
    out = []
    for it in items:
        ls, said = it.get('lines') or [], (it.get('text') or '').split('\n')
        if it.get('kind') != 'balloon' or len(ls) < 2 or len(said) != len(ls):
            out.append(it); continue
        b = {'box': list(it['text_box']), 'read_lines': [list(l[:4]) for l in ls], 'read_texts': said, 'lines': [list(l[:4]) for l in ls],
             'source': '\n'.join(said)}
        got = split_across_balloons([b], gray, log=lambda *_: None)
        if len(got) < 2:
            out.append(it); continue
        for part in got:
            n_ = copy.deepcopy(it)
            pl = part['read_lines']
            idx = [next(k for k, l in enumerate(ls) if list(l[:4]) == list(x)) for x in pl]
            n_['lines'], n_['text'] = [ls[k] for k in idx], '\n'.join(part['read_texts'])
            if it.get('quads') and len(it['quads']) == len(ls):
                n_['quads'] = [it['quads'][k] for k in idx]
            u = [min(l[0] for l in pl), min(l[1] for l in pl), max(l[2] for l in pl), max(l[3] for l in pl)]
            n_['text_box'] = u
            n_.pop('unread', None)
            out.append(n_)
    return out


def drop_envelopes(items):
    """An item that only wraps another: its box at least twice the other's around it, and each of its lines lying on
    one of the other's (Fire Punch c003 p098: a box over the whole panel, its text «[?] MOUTHS TO FEED?» the balloon's
    «FEWER MOUTHS TO FEED?» beside it, an item no agent should touch). -> the items without them."""
    area = lambda b: max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    inside = lambda a, b: a[0] >= b[0] - 4 and a[1] >= b[1] - 4 and a[2] <= b[2] + 4 and a[3] <= b[3] + 4
    def on(l, ls):
        return any(max(0, min(l[2], o[2]) - max(l[0], o[0])) * max(0, min(l[3], o[3]) - max(l[1], o[1])) >= 0.5 * max(1, area(l)) for o in ls)
    drop = set()
    for i, a in enumerate(items):
        la = [l[:4] for l in a.get('lines') or []]
        if not la:
            continue
        for j, b in enumerate(items):
            if i == j or j in drop or not b.get('lines'):
                continue
            if inside(b['text_box'], a['text_box']) and area(a['text_box']) >= 2 * area(b['text_box']) and all(on(l, [x[:4] for x in b['lines']]) for l in la):
                drop.add(i)
                break
    return [it for k, it in enumerate(items) if k not in drop]


CJK = re.compile(r'[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uff66-\uff9f]')
# (not "se queda como está": a glossary's context says so of a name kept untranslated, Hiyoku p021's SHINING FINGER, and its balloon went unlettered)
ART_KEEP = ('no se limpia', 'ni se limpia', 'no se toca', 'ni se toca', 'se queda como dibujad', 'se quedan como dibujad', 'queda el arte', 'stays as drawn',
            'stay as drawn', 'not cleaned', 'never cleaned', 'não se limpa', 'nao se limpa', 'logos stay', 'los logos se quedan')


def _art_norm(t):
    return re.sub(r'[^0-9A-Z\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]', '', str(t).upper())


def art_terms(rl):
    """What a work's rules keep as drawn: (keep, same). `keep`: words the rules say are not cleaned (PRO-KIRA /
    ANTI-KIRA "no se traducen ni se limpian", a logo named in parentheses), from the glossary's context and the rules'
    lines; `same`: glossary words that read the same translated (Death Note), a title printed on a drawn object when
    it is all an item on the art says. Both normalised (_art_norm)."""
    rl = rl or {}
    keep, same = set(), set()
    for g in rl.get('glosario') or []:
        if not isinstance(g, dict) or not g.get('original'):
            continue
        tr = g.get('traduccion')
        trs = [str(v) for v in tr.values()] if isinstance(tr, dict) else [str(tr)] if tr is not None else []
        parts = [_art_norm(x) for x in str(g['original']).split('/') if _art_norm(x)]
        if any(w in str(g.get('contexto') or '').lower() for w in ART_KEEP):
            keep.update(parts)
        elif trs and all(_art_norm(t) == _art_norm(g['original']) for t in trs):
            same.update(parts)
    lines = []
    for key in ('traduccion', 'notas', 'typeo', 'limpieza'):
        x = rl.get(key)
        lines += [str(y) for y in x] if isinstance(x, list) else [str(x)] if isinstance(x, str) else []
    for ln in lines:
        low = ln.lower()
        if not any(w in low for w in ART_KEEP):
            continue
        # (the words it names: capitals and hyphens, quoted, or a logo in parentheses)
        for w in re.findall(r'\b[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+\b|\b[A-Z]{3,}\b|["“«‘\']([^"”»’\']{2,40})["”»’\']|\(logo ([^)]{1,40})\)', ln):
            for v in (w if isinstance(w, tuple) else (w,)):
                if _art_norm(v) and _art_norm(v) not in ('ES', 'EN', 'PT', 'SFX', 'NO'):
                    keep.add(_art_norm(v))
    return keep, same


def logo_look(it, others):
    """Whether an item on the art looks like a name printed on a drawn object, rules or not (otraprueba's copy of
    the page has no glossary): an unsure proposal of one line of a few words with no punctuation, tilted with the
    object (8 degrees or more), whose words the page's lettering says elsewhere (the narration "DEATH NOTE… A
    NOTE-BOOK OF DEATH!" over the notebook whose cover reads "DEATH NOTE")."""
    text = (it.get('text') or '').strip()
    if it.get('kind') != 'on_art' or it.get('sfx') or it.get('sure') is not False or not text or '\n' in text or UNREAD in text:
        return False
    if re.search(r'[!?¡¿…,.]', text) or not 2 <= len(text.split()) <= 3 or abs(float((it.get('hint') or {}).get('angle') or 0)) < 8:
        return False  # (one word is a sound effect as often: p009's "TWIRL" said twice)
    w = _art_norm(text)
    return len(w) >= 4 and any(w in _art_norm(o.get('text') or '') and len(_art_norm(o.get('text') or '')) > len(w) + 2
                               for o in others if o is not it and not o.get('sfx'))


def in_art(it, rl, latin, terms=None, others=()):
    """Whether an item is lettering drawn in the art that stays (clean_items and page_auto leave it unless asked
    by name with "in_art": true): words the rules keep as drawn; on a raw lettered in a Latin alphabet, a printed
    page in another script (q13's dictionary entry, English and Japanese in the drawing); a word of the glossary that
    reads the same translated, alone on the art, unsure or tilted with its object (the "DEATH NOTE" on the notebook's
    cover: the logo, partly erased when an agent gave its own words for it); or one by its look (logo_look).
    -> why (short), or None."""
    keep, same = terms if terms is not None else art_terms(rl)
    text = it.get('text') or ''
    words = _art_norm(text.replace(UNREAD, ''))
    if words and keep and any(words == k or (len(k) >= 4 and k in words and len(words) <= 2 * len(k)) for k in keep):
        return 'the rules keep it as drawn'
    if latin:
        cjk = [ln for ln in text.split('\n') if len(CJK.findall(ln)) >= 2 and 2 * len(CJK.findall(ln)) >= len(re.sub(r'\s', '', ln))]
        if len(cjk) >= 2 or any(len(CJK.findall(ln)) >= 4 for ln in cjk):
            return 'printed in the drawing in another script (a page of a book, a sign)'
    # (a story's title lettered in its box reads the same too, level and sure: the team letters it, p001's "C-Kira")
    if it.get('kind') == 'on_art' and not it.get('sfx') and words and words in same and (it.get('sure') is False or abs(float((it.get('hint') or {}).get('angle') or 0)) >= 5):
        return 'a name printed on a drawn object (it reads the same translated: a title, a logo)'
    if logo_look(it, others):
        return 'a name printed on a drawn object (its look: a few words tilted with the object, said elsewhere on the page)'
    if folio(it):
        return "the page's number, printed in the margin outside every panel (it reads the same in any language: no entry, never cleaned)"
    return None


def folio(it):
    """Whether an item is the page's number: one to three digits alone, level, on the paper outside every panel (Fire
    Punch p006's «10», p010's «14»: cleaned and lettered again in the dialogue's face, bolder than the book's own)."""
    return bool(it.get('kind') == 'on_art' and not it.get('sfx') and it.get('panel') is None and re.fullmatch(r'\d{1,3}', str(it.get('text') or '').strip())
                and abs(float((it.get('hint') or {}).get('angle') or 0)) < 5)


def drawn_sign(it, others):
    """Whether an unsure item is a piece of a sign drawn in the art (yeo p001's "ASTON MACHAN HERE" on a board behind
    the balloons, read in pieces as big-letter sound effects): its letters 2.5 times the page's dialogue (the sure
    items' median letter height) or more, and either level and sharing five letters in a row with a word the page's
    lettering says (an anchor: "ACHAN" of MACHAN), or as tall as an anchor's (30% either way) with every word of it
    said on the page ("ON", "MA HERE")."""
    def lh(o):
        return float((o.get('hint') or {}).get('letter_height') or 0)
    page = sorted(lh(o) for o in others if o.get('sure') is not False and not o.get('sfx') and lh(o))
    if not page or it.get('sure') is not False:
        return False
    big = 2.5 * page[len(page) // 2]
    said = [_art_norm(o.get('text') or '') for o in others if o.get('sure') is not False and not o.get('sfx')]
    names = {w for o in others if o.get('sure') is not False and not o.get('sfx') for w in re.split(r'[^A-Z]+', (o.get('text') or '').upper()) if len(w) >= 5}

    def anchor(o):
        t = _art_norm((o.get('text') or '').replace(UNREAD, ''))
        return (o.get('sure') is False and lh(o) >= big and abs(float((o.get('hint') or {}).get('angle') or 0)) < 5
                and any(t[i:i + 5] in w for w in names for i in range(len(t) - 4)))
    if lh(it) < big:
        return False
    if anchor(it):
        return True
    words = [_art_norm(w) for w in (it.get('text') or '').replace(UNREAD, ' ').split() if len(_art_norm(w)) >= 2]
    return bool(words) and all(any(w in s for s in said) for w in words) \
        and any(o is not it and anchor(o) and abs(lh(it) - lh(o)) <= 0.3 * lh(o) for o in others)


def handwritten(it, raw=None):
    """Whether an item on the art is handwriting a character wrote (a diary's lines, a note), by its look: on a raw
    lettered in capitals, its OCR lines mostly small letters (40% of 6 or more), set at an angle (5 degrees or more:
    the hint's, or its lines' tilt). Printed lines in small letters stand level (a publication line); light letters
    in a dark outline on the `raw` are a caption's display letters (H1-1's tilted "Excitement" under a わい, set in a
    hand font at two thirds of its size)."""
    if it.get('kind') != 'on_art' or it.get('sfx'):
        return False
    letters = [c for c in (it.get('text') or '').replace(UNREAD, '') if c.isalpha()]
    if len(letters) < 6 or sum(c.islower() for c in letters) < 0.4 * len(letters):
        return False
    tilt = abs(float((it.get('hint') or {}).get('angle') or 0))
    if it.get('quads'):
        tilt = max(tilt, abs(float(np.median([ocr.quad_frame(q)[4] for q in it['quads']]))))
    if tilt < 5:
        return False
    try:
        import sfxfit
        # (outlined by the raw's shapes themselves, not by what its ink encloses: a ruled page's lines closed by
        # the panel's border hold light stripes, DN p001's diary in a pen's thin hand set as heavy outlined capitals)
        return raw is None or not (sfxfit.letters_mask(raw, it['text_box']) or (None, None, False))[2]
    except Exception:  # noqa: BLE001
        return True


def reject_path(project, ch, pg):
    return os.path.join(proj_dir(project), '.capikoma', 'detect', ch, f'{pg}.reject.json')


def merge_path(project, ch, pg):
    return os.path.join(proj_dir(project), '.capikoma', 'detect', ch, f'{pg}.merge.json')


def load_merges(project, ch, pg):
    try:
        return json.load(open(merge_path(project, ch, pg), encoding='utf-8'))
    except Exception:  # noqa: BLE001 (none yet)
        return []


def apply_merges(out, merges):
    """detect's items with an agent's merges done: each record's items (found by their boxes, as rejects are) become
    its first one, which keeps its n: its box and text_box their union, its words theirs in order, their cleans and
    texts its own; the others leave the list (a big sound read a letter an item, a balloon read twice). Every other n
    stays. -> (items, [{n, into}])."""
    gone = []
    for m in merges:
        hit = [it for b in m.get('boxes') or [] for it in out if layout.iou(it['box'], b) >= 0.6]
        hit = [it for i, it in enumerate(hit) if it not in hit[:i]]
        if len(hit) < 2:
            continue
        keep, rest = hit[0], hit[1:]
        for k_ in ('box', 'text_box'):
            bs = [it[k_] for it in hit]
            keep[k_] = [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]
        words = [it.get('text') or '' for it in hit]
        # (the same words read twice are said once; letters of one sound join with nothing between)
        uniq = [w for i, w in enumerate(words) if w and w not in words[:i]]
        keep['text'] = ('' if all(len(w.strip()) <= 2 for w in uniq) else ' ').join(uniq)
        keep['cleaned'] = sorted({c for it in hit for c in it.get('cleaned') or []})
        texts = {}
        for it in hit:
            for lg, names in (it.get('texts') or {}).items():
                texts[lg] = sorted(set(texts.get(lg, [])) | set(names))
        keep['texts'] = texts
        if any(it.get('lines') for it in hit):
            keep['lines'] = [ln for it in hit for ln in it.get('lines') or []]
        keep['merged'] = [it['n'] for it in rest]
        gone += [{'n': it['n'], 'into': keep['n']} for it in rest]
        out = [it for it in out if not any(it is r for r in rest)]
    return out, gone


def detect_merge(project, ch, pg, merge=(), unmerge=(), by='agent', log=print):
    """Items `merge` (their numbers, the first keeps its n) made one for everyone on the page, or the merges of the
    items `unmerge` taken back: kept by box beside the detect cache. -> detect_page after."""
    import fcntl
    p = merge_path(project, ch, pg)
    makedirs_for(p)
    with open(p + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        ms = load_merges(project, ch, pg)
        now = detect_page(project, ch, pg, log)
        by_n = {it['n']: it for it in now['items']}
        if merge:
            ns = [int(n) for n in merge]
            bad = [n for n in ns if n not in by_n]
            if bad or len(set(ns)) < 2:
                raise ValueError(f'merge takes two or more items of the page now; detect has no item {bad} (it has {sorted(by_n)})' if bad else 'merge takes two or more different items')
            ms.append({'boxes': [by_n[n]['box'] for n in ns], 'by': by, 'at': int(time.time() * 1000)})
        if unmerge:
            drop = [by_n[int(n)]['box'] for n in unmerge if int(n) in by_n and by_n[int(n)].get('merged')]
            if not drop:
                raise ValueError(f'no merged item {list(unmerge)} (merged now: {sorted(n for n, it in by_n.items() if it.get("merged")) or "none"})')
            # (a merged item's box is its parts' union: the records whose every box lies in it)
            inside = lambda b, u: b[0] >= u[0] - 2 and b[1] >= u[1] - 2 and b[2] <= u[2] + 2 and b[3] <= u[3] + 2  # noqa: E731
            ms = [m for m in ms if not any(all(inside(b, u) for b in m.get('boxes') or []) for u in drop)]
        tmp = p + '.tmp'
        json.dump(ms, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False)
        os.replace(tmp, p); chown(p)
    return detect_page(project, ch, pg, log)


def split_path(project, ch, pg):
    return os.path.join(proj_dir(project), '.capikoma', 'detect', ch, f'{pg}.split.json')


def load_splits(project, ch, pg):
    try:
        return json.load(open(split_path(project, ch, pg), encoding='utf-8'))
    except Exception:  # noqa: BLE001 (none yet)
        return []


def apply_splits(out, splits):
    """detect's items with an agent's splits done: an item that is two balloons (found by its box) keeps its n for its
    first part, and each other part is an item of its own right after it, with the n the split gave it then (kept in
    the record: stable). A part's box is its letters' box; its words the ones said, else the item's. -> items."""
    for sp in splits:
        at = next((i for i, it in enumerate(out) if layout.iou(it['box'], sp['box']) >= 0.6), None)
        if at is None:
            continue
        it, parts, texts = out[at], sp['parts'], sp.get('texts') or []
        made = []
        for k_, b in enumerate(parts):
            b = [float(v) for v in b]
            words = texts[k_] if k_ < len(texts) and texts[k_] is not None else it.get('text')
            if k_ == 0:
                made.append({**it, 'box': b, 'text_box': b, 'text': words, 'split': [int(n) for n in sp['ns']]})
            else:
                made.append({**{x: y for x, y in it.items() if x not in ('lines', 'font_hint', 'room', 'merged')}, 'n': int(sp['ns'][k_ - 1]), 'box': b, 'text_box': b, 'text': words,
                             'cleaned': [], 'texts': {}, 'split_of': it['n']})
        out = out[:at] + made + out[at + 1:]
    return out


HEIGHT_SPLIT = 1.35  # an item's lines this many times taller above than below on average (or below than above): two blocks
HEIGHT_SPLIT_EACH = 1.15  # ... and every line of the bigger part taller than every one of the other by this much (the OCR's line boxes are padded)


def height_splits(items):
    """Items read as one that are two blocks of lettering one over the other at very different sizes (SBR p121's title
    over its narration, one white box for both): [(n, [box of the upper lines, box of the lower ones])] (raw px).
    Balloons stay whole (a word in big letters among small ones is the raw's stress)."""
    out = []
    for it in items:
        lines = [l for l in it.get('lines') or [] if len(l) == 4 and l[3] > l[1]]
        if it.get('n') is None or it.get('kind') == 'balloon' or it.get('split') or it.get('split_of') is not None or len(lines) < 2:
            continue
        # (lettering read for sure only: a sound effect or the art read as «[?]» lines is no title over a text)
        text = str(it.get('text') or '')
        if '[?]' in text or sum(ch.isalpha() for ch in text) < 20:
            continue
        lines = sorted(lines, key=lambda l: (l[1] + l[3]) / 2)
        hs = [l[3] - l[1] for l in lines]
        for k in range(1, len(lines)):
            top, bot = hs[:k], hs[k:]
            mt, mb = sum(top) / len(top), sum(bot) / len(bot)
            small = len(bot) if mt > mb else len(top)
            if small >= 2 and ((min(top) >= HEIGHT_SPLIT_EACH * max(bot) and mt >= HEIGHT_SPLIT * mb) or (min(bot) >= HEIGHT_SPLIT_EACH * max(top) and mb >= HEIGHT_SPLIT * mt)):
                box = lambda ls: [min(l[0] for l in ls), min(l[1] for l in ls), max(l[2] for l in ls), max(l[3] for l in ls)]
                out.append((int(it['n']), [box(lines[:k]), box(lines[k:])]))
                break
    return out


def detect_split(project, ch, pg, n=None, boxes=(), texts=(), unsplit=(), by='agent', log=print):
    """Item `n` made as many items as `boxes` (raw px, each around one balloon's letters; `texts`: each part's words),
    the first keeping its n and the others taking new ones, for everyone on the page; or the splits of the items
    `unsplit` taken back. Kept by box beside the detect cache. -> detect_page after."""
    import fcntl
    p = split_path(project, ch, pg)
    makedirs_for(p)
    with open(p + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        sps = load_splits(project, ch, pg)
        now = detect_page(project, ch, pg, log)
        by_n = {it['n']: it for it in now['items']}
        if n is not None:
            it = by_n.get(int(n))
            if it is None:
                raise ValueError(f'detect has no item {n} now (it has {sorted(by_n)})')
            if it.get('split') or it.get('split_of') is not None:
                raise ValueError(f'item {n} is a split already: {{"unsplit":[{it.get("split_of", n)}]}} first')
            if len(boxes) < 2 or any(len(b) != 4 or b[2] <= b[0] or b[3] <= b[1] for b in boxes):
                raise ValueError('split takes "boxes": two or more [x0,y0,x1,y1] (raw px), each around one balloon\'s letters')
            taken = [x['n'] for x in now['items']] + [r['n'] for r in now.get('rejected') or [] if r.get('n') is not None] \
                + [m['n'] for m in now.get('merged') or []] + [x for s_ in sps for x in s_['ns']]
            first = max(taken or [0]) + 1
            sps.append({'box': it['box'], 'parts': [[float(v) for v in b] for b in boxes], 'texts': list(texts or []), 'ns': list(range(first, first + len(boxes) - 1)),
                        'by': by, 'at': int(time.time() * 1000)})
        if unsplit:
            ns = {int(x) for x in unsplit}
            keep = [s_ for s_ in sps if not any(layout.iou(by_n[m]['box'], s_['parts'][0]) >= 0.6 for m in ns if m in by_n and by_n[m].get('split'))]
            if len(keep) == len(sps):
                raise ValueError(f'no split item {sorted(ns)} (split now: {sorted(m for m, x in by_n.items() if x.get("split")) or "none"})')
            sps = keep
        tmp = p + '.tmp'
        json.dump(sps, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False)
        os.replace(tmp, p); chown(p)
    return detect_page(project, ch, pg, log)


def load_rejects(project, ch, pg):
    try:
        return json.load(open(reject_path(project, ch, pg), encoding='utf-8'))
    except Exception:  # noqa: BLE001 (none yet)
        return []


def detect_reject(project, ch, pg, reject=(), unreject=(), by='agent', log=print):
    """Marks detect's items `reject` (their numbers) as no lettering, or takes back the marks of the items `unreject`
    (the same numbers: a rejected item keeps its n, in `rejected`), for everyone on the page: kept by box beside the
    detect cache, with who and when. -> detect_page after."""
    import fcntl
    p = reject_path(project, ch, pg)
    makedirs_for(p)
    with open(p + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        rs = load_rejects(project, ch, pg)
        now = detect_page(project, ch, pg, log)
        by_n = {it['n']: it for it in now['items']}
        out_n = {r['n']: r for r in now['rejected'] if r.get('n') is not None}
        if reject:
            bad = [n for n in reject if int(n) not in by_n and int(n) not in out_n]
            if bad:
                raise ValueError(f'detect has no item {bad} now (it has {sorted(list(by_n) + list(out_n))})')
            for n in reject:
                it = by_n.get(int(n))
                if it is not None:  # (one rejected already: as it is)
                    rs.append({'box': it['box'], 'text_box': it['text_box'], 'kind': it['kind'], 'seen_by': it.get('seen_by'), 'by': by, 'at': int(time.time() * 1000)})
        if unreject:
            drop = {int(n) for n in unreject}
            bad = sorted(n for n in drop if n not in out_n)
            if bad:
                raise ValueError(f'no rejected item {bad} (rejected now: {sorted(out_n) or "none"})')
            # (every mark on that item: two agents may have rejected it)
            rs = [r for r in rs if not any(layout.iou(r['box'], out_n[n]['box']) >= 0.6 for n in drop)]
        tmp = p + '.tmp'
        json.dump(rs, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False)
        os.replace(tmp, p); chown(p)
    return detect_page(project, ch, pg, log)


def detect_balloon_at(project, ch, pg, x, y, text_box=None):
    """The model's balloon box (raw px) around a point, from detect's cache of the raw (the model never runs
    here): None when detect has not run on this raw, or the model saw no balloon there."""
    try:
        d = json.load(open(detect_path(project, ch, pg), encoding='utf-8'))
        if d.get('v') != DETECT_V or d.get('raw_mtime') != os.path.getmtime(raw_path(project, ch, pg)):
            return None
        return layout.balloon_at(d.get('dets'), x, y, text_box)
    except Exception:  # noqa: BLE001
        return None


def drop_giants(items, panels=None):
    """detect's giant false items out, before they mislead an agent or the tools (f1, SBR p026: a "balloon" over
    half a panel whose letter height was 490 px, and letter_items measured the next balloon's raw letters against
    it). An item whose box holds another item's letters and is many times its size is the other item read twice
    (its OCR text goes to that item when it has none); an item much larger than its own lines, over a good part of
    its panel, is cut to its lines; a letter height taller than the item's letters, or than its lines, is theirs.
    Sound effects are left as they are (they are large). `panels`: {key: [x0, y0, x1, y1]}. -> (items, dropped:
    [{text_box, text, why}]); the items given are not changed."""
    import copy

    def area(b):
        return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))

    def part_in(a, b):
        w = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return w * h / area(a)
    items = [copy.deepcopy(it) for it in items]
    dropped, gone = [], set()
    for i, it in enumerate(items):
        if it.get('sfx'):
            continue
        tb = it['text_box']
        # (a sure item, its letters where the giant's lines are: a small proposal inside a real balloon drops nothing)
        own = [l for l in it.get('lines') or [] if len(l) == 4]
        inner = [j for j, o in enumerate(items) if j != i and j not in gone and o.get('sure') is not False and not o.get('sfx')
                 and part_in(o['text_box'], tb) >= 0.8 and area(tb) >= 3 * area(o['text_box'])
                 and sum(part_in(l, o['text_box']) >= 0.5 for l in own) >= 0.7 * len(own)]
        if inner:
            gone.add(i)
            j = min(inner, key=lambda j: -area(items[j]['text_box']))
            o = items[j]
            if not (o.get('text') or '').strip() and (it.get('text') or '').strip():
                o['text'] = it['text']
                o['lines'] = o.get('lines') or [l for l in it.get('lines') or [] if part_in(l, o['text_box']) >= 0.5]
            dropped.append({'text_box': tb, 'text': it.get('text') or '', 'why': f'holds the letters of the item at {[round(v) for v in o["text_box"]]} and is {area(tb) / area(o["text_box"]):.0f}x its size: the same letters read twice'})
            continue
        lines = [l for l in it.get('lines') or [] if len(l) == 4]
        pb = (panels or {}).get(str(it.get('panel'))) if it.get('panel') is not None else None
        if lines:
            u = [min(l[0] for l in lines), min(l[1] for l in lines), max(l[2] for l in lines), max(l[3] for l in lines)]
            if area(u) < 0.25 * area(tb) and (pb is None or area(tb) >= 0.25 * area(pb)):
                it['text_box'] = u
                if it.get('kind') != 'balloon':
                    it['box'] = list(u)
        h = it.get('hint') or {}
        lh = h.get('letter_height')
        if lh:
            tb = it['text_box']
            lhs = sorted(l[3] - l[1] for l in lines)
            most = min(tb[3] - tb[1], 1.5 * lhs[len(lhs) // 2]) if lhs else tb[3] - tb[1]
            if lh > most * 1.05:
                h['letter_height'] = float(round(lhs[len(lhs) // 2] * 0.8, 1)) if lhs else None
    return [it for i, it in enumerate(items) if i not in gone], dropped


TWO_ROWS = 2        # two_balloons: at least this many of each side's lines level with a line of the other's...
TWO_OUTLINE = 0.6   # ... and a dark outline on this share of the rows between them
TWO_DARK = 100


def balloon_cut(img, it):
    """Where a balloon's lines stand in two columns with a drawn outline between them, two balloons read as one (banco c6 p018: "SEE YOU LATER, TACHYON-SAN" beside "...I'M NOT GOING TO ENGAGE",
    the OCR reading LATER and CONVERSATION as one line): the x between them, or None. One balloon never has two lines level and apart."""
    ls = it.get('lines') or []
    if it.get('kind') != 'balloon' or it.get('sfx') or len(ls) < 2 * TWO_ROWS:
        return None
    gaps = [(a[2], b[0]) for a in ls for b in ls if b[0] > a[2] and min(a[3], b[3]) - max(a[1], b[1]) > 0.5 * min(a[3] - a[1], b[3] - b[1])]
    if not gaps:
        return None
    a, b = max(g[0] for g in gaps), min(g[1] for g in gaps)
    if b <= a:
        return None
    # (each side's lines, as far as they reach towards the other: a line across the gap goes to both)
    mid = (a + b) / 2
    left, right = [l for l in ls if l[2] <= mid], [l for l in ls if l[0] >= mid]
    if len(left) < TWO_ROWS or len(right) < TWO_ROWS or len(gaps) < TWO_ROWS or len(left) + len(right) < len(ls) - 1:
        return None
    x0, x1 = max(l[2] for l in left), min(l[0] for l in right)
    if x1 <= x0:
        return None
    y0, y1 = int(min(b[1] for b in ls)), int(max(b[3] for b in ls))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    rows = g[y0:y1, int(x0):int(x1) + 1]
    # (not the rows of a line across the gap: its letters are no outline)
    across = np.zeros(y1 - y0, bool)
    for l in ls:
        if l[0] < x0 and l[2] > x1:
            across[max(0, int(l[1]) - y0):max(0, int(l[3]) - y0)] = True
    dark = (rows < TWO_DARK).any(1)[~across]
    if not dark.size or dark.mean() < TWO_OUTLINE:
        return None
    return float((x0 + x1) / 2)


def line_cut(img, b, text, x):
    """A line across two balloons cut near `x`: at its widest gap between letters there, and its words by that place. -> (left box, its words, right box, its words)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    x0, y0, x1, y1 = [int(v) for v in b]
    ink = (g[y0:y1, x0:x1] < 110).any(0)
    best, a = (0, x - x0), None
    for i, on in enumerate(list(ink) + [True]):
        if not on and a is None:
            a = i
        elif on and a is not None:
            if i - a > best[0] and abs((a + i) / 2 + x0 - x) <= 0.25 * (x1 - x0):
                best = (i - a, (a + i) / 2)
            a = None
    cut = x0 + best[1]
    words = text.split()
    # (as many letters each side as its share of the line's width)
    share = (cut - x0) / max(1, x1 - x0) * sum(len(w) for w in words)
    k, run = 0, 0
    while k < len(words) - 1 and run + len(words[k]) / 2 < share:
        run += len(words[k])
        k += 1
    k = max(1, k) if len(words) > 1 else k
    return [x0, y0, int(cut), y1], ' '.join(words[:k]), [int(cut), y0, x1, y1], ' '.join(words[k:])


def two_balloons(items, img):
    """Items of two balloons read as one (balloon_cut) split there: each with its lines, its words and its hints. No cache of it: a page's items are cut as they are read."""
    out = []
    for it in items:
        x = balloon_cut(img, it)
        if x is None:
            out.append(it)
            continue
        said = str(it.get('text') or '').split('\n')
        said = said if len(said) == len(it['lines']) else [''] * len(it['lines'])
        qs = it.get('quads') or []
        sides = ([], [])
        for i, b in enumerate(it['lines']):
            q = qs[i] if len(qs) == len(it['lines']) else None
            if b[0] < x and b[2] > x:
                l, tl, r, tr = line_cut(img, b, said[i], x)
                sides[0].append((l, tl, None))
                sides[1].append((r, tr, None))
            else:
                sides[0 if b[2] <= x else 1].append((b, said[i], q))
        bb = it['box']
        for j, side in enumerate(sides):
            ls = sorted(side, key=lambda s: s[0][1])
            tb = [min(s[0][0] for s in ls), min(s[0][1] for s in ls), max(s[0][2] for s in ls), max(s[0][3] for s in ls)]
            one = dict(it, lines=[s[0] for s in ls], text='\n'.join(s[1] for s in ls), text_box=tb)
            one['quads'] = [s[2] for s in ls] if all(s[2] for s in ls) else []
            one['box'] = [bb[0], bb[1], int(x), bb[3]] if j == 0 else [int(x), bb[1], bb[2], bb[3]]
            # (the outline detect drew, when it's this side's: the other has its own to find)
            bl = it.get('balloon_box')
            if bl and ((bl[0] + bl[2]) / 2 < x) != (j == 0):
                one.pop('balloon_box')
            try:
                one['hint'] = hints.typography(img, tb, vertical_ok=False)
            except Exception:  # noqa: BLE001 (as detect's)
                pass
            out.append(one)
    return out


WINDOW_W = 0.25       # a system window is this share of the page's width at least...
WINDOW_FULL = 0.97    # ... and less than this (a frame as wide as the page is its panel)
WINDOW_SQUARE = 0.9   # its outline fills this share of its bounding box at least: a rectangle, rounded corners too
WINDOW_PLAIN = 0.012  # edge pixels in its inside, its letters and dividers left out, at most: plain or a gradient, no drawing
WINDOW_RULE = 0.6     # a divider runs across this share of the inside at least


def window_frames(img):
    """The page's framed plain boxes, smallest first: [(outer [x0, y0, x1, y1], inside [x0, y0, x1, y1], edges)], `edges`
    the page's Canny map, for system_windows."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    H, W = g.shape[:2]
    edges = cv2.Canny(g, 50, 150)
    cs, _ = cv2.findContours(cv2.dilate(edges, np.ones((3, 3), np.uint8)), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        x, y, w, h = cv2.boundingRect(c)
        if not (WINDOW_W * W <= w <= WINDOW_FULL * W) or h < 40 or h > WINDOW_FULL * H or cv2.contourArea(c) < WINDOW_SQUARE * w * h:
            continue
        # (its inside past the frame's stroke: the first column and row in from each side with no edge along them)
        t = max(3, min(w, h) // 60)
        out.append(([x, y, x + w, y + h], [x + t, y + t, x + w - t, y + h - t]))
    out.sort(key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))
    return out, edges


def window_rules(edges, inside, boxes):
    """The y of each divider across a window's `inside` (a row of edges over WINDOW_RULE of its width, under no letters)."""
    x0, y0, x1, y1 = inside
    rows = (edges[y0:y1, x0:x1] > 0).sum(1)
    hit = [y0 + i for i, r in enumerate(rows) if r >= WINDOW_RULE * (x1 - x0) and not any(b[1] - 2 <= y0 + i <= b[3] + 2 for b in boxes)]
    out = []
    for y in hit:
        if out and y - out[-1][-1] <= 3:
            out[-1].append(y)
        else:
            out.append([y])
    return [sum(r) / len(r) for r in out]


def window_plain(edges, inside, boxes, rules):
    """Whether a window's inside is plain (a flat or graded fill): few edges once its letters and dividers are out."""
    x0, y0, x1, y1 = inside
    m = edges[y0:y1, x0:x1].copy()
    for b in boxes:
        m[max(0, int(b[1]) - 4 - y0):max(0, int(b[3]) + 4 - y0), max(0, int(b[0]) - 4 - x0):max(0, int(b[2]) + 4 - x0)] = 0
    for r in rules:
        m[max(0, int(r) - 4 - y0):max(0, int(r) + 5 - y0)] = 0
    return (m > 0).mean() <= WINDOW_PLAIN if m.size else False


def system_windows(items, img):
    """A system window (a manhwa's «Quest Info»: a plain framed box with a title, body lines, bullets, notes) read as one item per
    section instead of one block, or a line each: its lines in reading order, cut where a divider runs across the box or a gap is
    clearly wider than its lines' own. Each section's `box` is its part of the window, the raw's own margin kept, where its
    translation is fitted (flow.text_area); `system` gives it the work's SISTEMA tag (flow.item_role). A box with one section, or
    two and no divider (a caption of two paragraphs), stays as it was. No cache of it: a page's items are cut as they are read."""
    if len(items) < 2 and not any(len(it.get('lines') or []) >= 2 for it in items):
        return items
    frames, edges = window_frames(img)
    if not frames:
        return items
    taken, made = set(), []
    for outer, inside in frames:
        x0, y0, x1, y1 = inside
        mine = [i for i, it in enumerate(items) if i not in taken and not it.get('sfx')
                and x0 <= (it['text_box'][0] + it['text_box'][2]) / 2 <= x1 and y0 <= (it['text_box'][1] + it['text_box'][3]) / 2 <= y1]
        if not mine:
            continue
        # (each line with its words when the item's reading has one per line, else the item's lines as one)
        atoms = []
        for i in mine:
            it = items[i]
            ls = it.get('lines') or [it['text_box']]
            said = str(it.get('text') or '').split('\n')
            qs = it.get('quads') or []
            if len(said) == len(ls):
                atoms += [(list(b), said[k], qs[k] if len(qs) == len(ls) else None, i) for k, b in enumerate(ls)]
            else:
                atoms.append((list(it['text_box']), str(it.get('text') or ''), None, i))
        atoms.sort(key=lambda a: (a[0][1], a[0][0]))
        rules = window_rules(edges, inside, [a[0] for a in atoms])
        if not window_plain(edges, inside, [a[0] for a in atoms], rules):
            continue
        hs = sorted(a[0][3] - a[0][1] for a in atoms)
        gaps = [atoms[k + 1][0][1] - atoms[k][0][3] for k in range(len(atoms) - 1)]
        least = min([g for g in gaps if g > 0] or [0])
        secs = [[atoms[0]]] if atoms else []
        for k, gp in enumerate(gaps):
            between = any(atoms[k][0][3] <= r <= atoms[k + 1][0][1] for r in rules)
            if between or gp > max(1.6 * least, 1.2 * hs[len(hs) // 2]):
                secs.append([])
            secs[-1].append(atoms[k + 1])
        if len(secs) < 2 or (len(secs) < 3 and not rules):
            continue
        # (the raw's margin inside the frame, the same on both sides: a left aligned list keeps its left edge)
        pad = max(4, min(min(a[0][0] for a in atoms) - x0, x1 - max(a[0][2] for a in atoms)))
        for j, sec in enumerate(secs):
            top, bottom = sec[0][0][1], sec[-1][0][3]
            # (its part runs to the divider or the middle of the gap above and below, the frame's inside at the ends)
            up = y0 if j == 0 else max([r for r in rules if secs[j - 1][-1][0][3] <= r <= top] or [(secs[j - 1][-1][0][3] + top) / 2])
            down = y1 if j == len(secs) - 1 else min([r for r in rules if bottom <= r <= secs[j + 1][0][0][1]] or [(bottom + secs[j + 1][0][0][1]) / 2])
            base = items[sec[0][3]]
            one = {k: v for k, v in base.items() if k not in ('balloon_box', 'unread')}
            one.update(kind='on_art', lines=[a[0] for a in sec], text='\n'.join(a[1] for a in sec), text_box=ocr.union([a[0] for a in sec]),
                       quads=[a[2] for a in sec] if all(a[2] for a in sec) else [], box=[int(x0 + pad), int(up), int(x1 - pad), int(down)],
                       system=True, window=[int(v) for v in outer])
            try:
                one['hint'] = hints.typography(img, one['text_box'], vertical_ok=False)
            except Exception:  # noqa: BLE001 (as detect's)
                pass
            made.append((min(mine), one))
        taken |= set(mine)
    if not made:
        return items
    # (each window's sections where its first item was, the page's other items as they were)
    out = []
    for i, it in enumerate(items):
        out += [one for at, one in made if at == i]
        if i not in taken:
            out.append(it)
    return out


def letters_read(items, raw):
    """Items with the raw's letters read on their lines as their hint's letter height (hints.line_capitals: what lettering and review read too), for all that rest on it: masks, the guide, the guion. A sound
    effect's, a sign's or handwriting's stay: flow.raw_height measures those its way."""
    for it in items:
        got = None if it.get('sfx') or it.get('sign') or it.get('hand') else hints.line_capitals(raw, it)
        if got:
            it['hint'] = dict(it.get('hint') or {}, letter_height=got[0])
    return items


def page_pieces(project, ch, pg, log=lambda *a: None):
    """The page's pieces of text from the mask model (textmask.Pieces, kept by the raw), or None where it can't run."""
    return textmask.of_page(proj_dir(project), ch, pg, raw_path(project, ch, pg), log, chown)


def detect_fresh(project, ch, pg, d, raw):
    """Whether what `detect_page` kept for a page (`d`, its file's) still stands: of this raw, with the models that are here now."""
    if d.get('v') != DETECT_V or d.get('raw_mtime') != os.path.getmtime(raw):
        return False
    if d.get('model') != 'ok' and layout.enabled() and layout.runtime() and os.path.exists(layout.model_path()):
        return False  # (made without the model, which is here now)
    if not d.get('textmask') and textmask.available():
        return False  # (made without the mask model, which is here now)
    return True


def detect_read(project, ch, pages):
    """A chapter's guide: {page: detect_page's answer, or None when nobody read it yet}. No model runs here, so one process answers for all of them."""
    out = {}
    for pg in pages:
        try:
            ok = detect_fresh(project, ch, pg, json.load(open(detect_path(project, ch, pg), encoding='utf-8')), raw_path(project, ch, pg))
        except (OSError, ValueError):
            ok = False
        out[pg] = detect_page(project, ch, pg, log=lambda *a: None) if ok else None
    return out


TWIN_OVER = 0.7  # an item with no reading whose letters' box shares this much with a read item's: the same letters twice


SOUND_LINE, SOUND_LINE_PAGE, SOUND_LETTERS = 3.0, 0.08, 6  # big_word_sounds: a line this many times a balloon's (or this share of the page's height) high, of this many letters at most


def big_word_sounds(items, img):
    """A «balloon» of one short word in letters far taller than the page's balloons' is a sound drawn on the art (white
    letters in a black outline read as a balloon: Fire Punch c007 p187's «AM», lettered as dialogue and its «M!» set
    over the next balloon). -> items, those as on_art sounds."""
    def per_line(it):
        # (a letter's size: the line's height, and no more than the box's width a letter allows: a column, «WAAAAH!»
        # one letter a line read as one line, is small letters)
        tb = it.get('text_box') or it.get('box')
        ls = [l for l in str(it.get('text') or '').split('\n') if l.strip()]
        if not tb or not ls:
            return 0.0
        wide = max(len(re.sub(r'\s', '', l)) for l in ls)
        return min((tb[3] - tb[1]) / len(ls), 1.4 * (tb[2] - tb[0]) / max(1, wide))
    page_h = img.shape[0]
    lines = sorted(per_line(it) for it in items if it.get('kind') == 'balloon' and not it.get('sfx') and len(re.sub(r'\W', '', str(it.get('text') or ''))) > SOUND_LETTERS)
    mid = lines[len(lines) // 2] if lines else None
    out = []
    for it in items:
        letters = re.sub(r'\W', '', str(it.get('text') or ''))
        pl = per_line(it)
        if it.get('kind') == 'balloon' and not it.get('sfx') and 0 < len(letters) <= SOUND_LETTERS and \
                ((mid and pl >= SOUND_LINE * mid) or pl >= SOUND_LINE_PAGE * page_h) and not in_closed_balloon(img, it):
            it = dict(it, kind='on_art', sfx=True)
        out.append(it)
    return out


def in_closed_balloon(img, it):
    """Whether an item's letters sit in a closed balloon bigger than them (a shout's big word in its balloon stays a
    balloon's text): flow.balloon_inside round it, wider than its letters by a share."""
    try:
        import flow
        ins = flow.balloon_inside(img, dict(it, text_box=it.get('text_box') or it.get('box')))
    except Exception:  # noqa: BLE001
        return False
    if ins is None or not ins.any():
        return False
    ys, xs = np.nonzero(ins)
    tb = it.get('text_box') or it.get('box')
    return (xs.max() - xs.min()) >= 1.15 * (tb[2] - tb[0]) and (ys.max() - ys.min()) >= 1.15 * (tb[3] - tb[1])


def dots_into_balloons(items):
    """A balloon's «...» read apart from its words joins them: its box in theirs, its dots on a line of their text, in
    reading order (Fire Punch c007 p172's 1 and 8, «...» under «MPH» and «YOU», listed as items of their own that
    review called textless and a reject of them took the words out too). -> items."""
    dots_only = lambda t: bool(re.fullmatch(r'[\s.…·]+', str(t or ''))) and bool(re.search(r'[.…]', str(t or '')))
    out = [dict(it) for it in items]
    gone = set()
    for i, it in enumerate(out):
        if not dots_only(it.get('text')) or it.get('kind') != 'balloon' or not it.get('text_box'):
            continue
        tb = it['text_box']
        cx, cy = (tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2
        owner = next((j for j, o in enumerate(out) if j != i and j not in gone and str(o.get('text') or '').strip() and not dots_only(o.get('text'))
                      and o.get('balloon_box') and o['balloon_box'][0] <= cx <= o['balloon_box'][2] and o['balloon_box'][1] <= cy <= o['balloon_box'][3]), None)
        if owner is None:
            continue
        o = out[owner]
        ob = o['text_box']
        below = tb[1] >= (ob[1] + ob[3]) / 2
        o['text'] = (o['text'].rstrip() + '\n' + it['text'].strip()) if below else (it['text'].strip() + '\n' + o['text'].lstrip())
        o['text_box'] = [min(ob[0], tb[0]), min(ob[1], tb[1]), max(ob[2], tb[2]), max(ob[3], tb[3])]
        if o.get('lines') and it.get('lines'):
            o['lines'] = sorted(list(o['lines']) + list(it['lines']), key=lambda l: l[1])
        gone.add(i)
    return [it for i, it in enumerate(out) if i not in gone]


def empty_twins(items):
    """The places in `items` of those with no reading at all lying on another item's letters (Fire Punch p010's «...LET'S TRAVEL THE
    WORLD TOGETHER. OKAY?» listed twice, once with no words: every agent spent a call rejecting the empty one, and one
    rejected the wrong one): never listed, numbered all the same so every other item keeps its n. An unread item ([?])
    and a balloon of marks are no twins."""
    def share(a, b):
        w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        if w <= 0 or h <= 0:
            return 0.0
        return w * h / max(1.0, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))
    read = [it for it in items if str(it.get('text') or '').strip()]
    out = [i for i, it in enumerate(items) if not str(it.get('text') or '').strip()
           and any(share(it['text_box'], o['text_box']) >= TWIN_OVER for o in read)]
    # (and the same words read twice on the same letters: the later one, Fire Punch c007 p183's «GUH!» as items 1 and 13)
    words = lambda t: re.sub(r'[^A-Z0-9]', '', str(t or '').upper())
    for i, it in enumerate(items):
        w = words(it.get('text'))
        if i in out or not w or '[?]' in str(it.get('text')):
            continue
        if any(j < i and j not in out and words(o.get('text')) == w and share(it['text_box'], o['text_box']) >= TWIN_OVER for j, o in enumerate(items)):
            out.append(i)
    return sorted(out)


_DETECT_MEMO = {}


def detect_page(project, ch, pg, log=print, groups=None):
    """detect_page_now, the same answer again while nothing it reads changed: its detect files, the raw, the PSD, the
    work's rules and tags, `groups` (Fire Punch c007 p177's block 0 read it 18 times, 11 s)."""
    import copy
    import hashlib
    mt = lambda p_: os.path.getmtime(p_) if os.path.exists(p_) else 0
    dd = os.path.dirname(detect_path(project, ch, pg))
    try:
        mine = sorted((f, mt(os.path.join(dd, f))) for f in os.listdir(dd) if f.startswith(pg + '.'))
    except OSError:
        mine = []
    pd = proj_dir(project)
    key = json.dumps([project, ch, pg, mine, mt(raw_path(project, ch, pg)), mt(psd_path(project, ch, pg)),
                      mt(os.path.join(pd, 'rules.yaml')), mt(os.path.join(pd, '.capikoma', 'tags.json')),
                      hashlib.sha1(json.dumps(groups, sort_keys=True, default=str).encode()).hexdigest() if groups is not None else None],
                     default=str)
    if key in _DETECT_MEMO:
        return copy.deepcopy(_DETECT_MEMO[key])
    got = detect_page_now(project, ch, pg, log, groups)
    if len(_DETECT_MEMO) > 32:
        _DETECT_MEMO.clear()
    _DETECT_MEMO[key] = copy.deepcopy(got)
    return got


def detect_page_now(project, ch, pg, log=print, groups=None):
    """`groups`: the layer tree to read what the page has (an edit's session before its save); else the saved one.
    The page's balloons and lettering (detect_found: the code, the OCR and the layout model, cached by the raw's
    mtime), less what an agent rejected (numbered with them, so every n stays), in reading order through the panels (the work's direction), with what to
    try first on each and what the page already has there (a clean, texts): an outside agent's map of the page, at
    no cost. -> {items, rejected, model ('ok' | 'off'), direction}."""
    raw = raw_path(project, ch, pg)
    cp = detect_path(project, ch, pg)
    d = None
    try:
        d = json.load(open(cp, encoding='utf-8'))
        if not detect_fresh(project, ch, pg, d, raw):
            d = None
    except Exception:  # noqa: BLE001 (not found yet)
        d = None
    img = raw_image(raw)
    if d is None:
        img = img.copy()
    # (what the raw's items measured in an earlier process: 3 s of a 16-item page each time, on a chapter's guide a minute)
    if (project, ch, pg) not in _RAW_MEMO_READ:
        _RAW_MEMO_READ.add((project, ch, pg))
        raw_memo_load(project, ch, pg)
    measured = len(_REGIONS) + len(_FOUND)
    rl = rules(project)
    if d is None:
        lines = []
        if latin_raw(rl) and ocr.available():
            try:
                lines = ocr.read_lines(raw)
                # (and read smaller: big sound effects the full size misses)
                lines += ocr.read_big(raw, lines)
            except Exception as e:  # noqa: BLE001
                log(f'ocr: {e}')
        try:
            dets = layout.detections(img, log)
        except Exception as e:  # noqa: BLE001 (the code alone, as before)
            log(f'layout model: {e}')
            dets = None
        items, panels = detect_found(img, lines, dets, latin_raw(rl))
        got = page_pieces(project, ch, pg, log)
        # (a Latin raw's: another script's big drawn words are art unless a person says so)
        items = textmask.with_signs(items, got) if latin_raw(rl) else items
        d = {'v': DETECT_V, 'raw_mtime': os.path.getmtime(raw), 'model': 'ok' if dets is not None else 'off', 'textmask': got is not None, 'items': items, 'panels': panels, 'dets': dets}
        makedirs_for(cp)
        tmp = cp + '.tmp'
        json.dump(d, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False)
        os.replace(tmp, cp); chown(cp)
    rs = load_rejects(project, ch, pg)
    way = layout.direction(rl)
    # (numbered with the rejected items: an item keeps its n when another is rejected or put back)
    # (giant false items out first: never numbered, never measured against)
    found, dropped = drop_giants(d['items'], d.get('panels'))
    found = letters_read(system_windows(two_balloons(found, img), img), img)
    # (a name the glossary knows, misread by the OCR, is the name for whoever reads the items: HOUOUIN read NInoNOH)
    import translate
    names = translate.name_words((), translate.glossary_terms(rl))
    if names:
        found = [dict(it, text=translate.fix_names(it['text'], names)[0]) if it.get('text') else it for it in found]
    # (letters the mask model is sure of under a doubtful item: lettering, at load from the kept pieces, no new cache)
    if latin_raw(rl):
        got_ = textmask.load(proj_dir(project), ch, pg, raw)
        gray_ = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        # (a big word read as a balloon is a sound before the sounds the model alone found are looked for: they look for
        # a big sound on the page, Fire Punch c007 p187's «BL» beside its «AM»)
        found = textmask.missed_sounds(big_word_sounds(textmask.sure_letters(found, got_, d.get('panels'), gray_), img), got_)
        if got_ is not None:
            found = textmask.letters_only(found, got_, gray_)
            # (a double balloon's lobes read as one item: an item each, Fire Punch c007 p170's «UM.» under its lobe)
            found = textmask.split_by_groups(found, got_)
    found = big_word_sounds(found, img)
    found = dots_into_balloons(found)
    items = [found[i] for i in layout.tree_order(found, d.get('panels') or {}, way == 'rtl')]
    hit = layout.match_rejects(items, rs)
    # the panels numbered as they are read
    pn = {}
    for it in items:
        if it.get('panel') is not None:
            pn.setdefault(it['panel'], len(pn) + 1)
    # what the page has there now (the layer tree Capikoma keeps)
    try:
        groups = groups if groups is not None else json.load(open(cache_path(project, ch, pg), encoding='utf-8')).get('groups') or {}
    except Exception:  # noqa: BLE001
        groups = {}
    s = 1.0
    try:
        rw = img.shape[1]; pw = (groups.get('base', {}).get('children') or [{}])[0].get('bounds', [0, 0, rw, 0])[2]
        s = (pw / rw) if rw and pw else 1.0
    except Exception:  # noqa: BLE001
        pass

    def raw_b(b):  # the tree's [x, y, w, h] in document px -> raw px box
        return [b[0] / s, b[1] / s, (b[0] + b[2]) / s, (b[1] + b[3]) / s]

    def part_in(a, b):  # the share of box a inside box b
        w = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return w * h / max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    out, rejected = [], []
    terms = art_terms(rl)
    latin = latin_raw(rl)
    # (each item's n is its fragment number: the layers made for it are fragment_<n>_K)
    nums = number_items(project, ch, pg, items, groups, s)
    twins = set(empty_twins(items)) - set(hit)
    for i_, it in enumerate(items):
        n_ = nums[i_]
        others_n = set(nums) - {n_}
        if i_ in twins:
            continue
        if i_ in hit:
            # (with what detect read there: review looks for its letters still on the clean)
            rejected.append({'n': n_, **rs[hit[i_]], **{x: it[x] for x in ('text', 'sure', 'sfx') if it.get(x) is not None}})
            continue
        tb = it['text_box']
        cleans = [c['name'] for c in groups.get('clean', {}).get('children', []) if c.get('bounds') and (part_in(tb, raw_b(c['bounds'])) >= 0.5 or fragment_n(c['name']) == n_)]
        # (a clean inside the base is its clean all the same)
        cleans += [x for x in base_inside(raw)[1] if fragment_n(x) == n_ and x not in cleans]
        # (a text named for another item is that item's unless it lies on this one's letters too (one balloon read twice): Fire Punch p010's
        # balloon, its box the panel's, took the sound under it and review read the sound's letters as the balloon's outside it)
        texts = {gname[5:]: [c['name'] for c in gv.get('children', []) if c.get('kind') == 'Type' and c.get('bounds')
                             and (fragment_n(c['name']) == n_ or (part_in(raw_b(c['bounds']), [it['box'][0], it['box'][1], it['box'][2], it['box'][3]]) >= 0.5
                                                                  and (fragment_n(c['name']) not in others_n or part_in(raw_b(c['bounds']), tb) >= 0.5)))]
                 for gname, gv in groups.items() if gname.startswith('lang_')}
        art = in_art(it, rl, latin, terms, items)
        # (a sign goes from the clean and is lettered, best effort, a name too)
        if not art and drawn_sign(it, items):
            it['sign'] = True
        out.append({'n': n_, **it, 'panel': pn.get(it.get('panel')), 'cleaned': cleans, 'texts': {k: v for k, v in texts.items() if v},
                    **({'in_art': art} if art else {}), **({'hand': True} if not art and handwritten(it, img) else {}),
                    # (a proposal that is a small closed balloon with letters: lettering, cleaned by "all" and to be translated)
                    **({'lettering': True} if it.get('sure') is False and not art and lettering_balloon(img, it) else {})})
    # (an agent's merges: a sound read a letter an item, a balloon read twice, one item from now)
    out = apply_splits(out, load_splits(project, ch, pg))
    out, merged_away = apply_merges(out, load_merges(project, ch, pg))
    # (text an agent may take for page furniture or a credit: a side column, a translator's note, said translatable)
    import flow
    for it in out:
        why = flow.translatable(it, img)
        if why:
            it['translate'] = why
        # (letters one under the other on the raw: lettered so, as a column, never one small line across)
        if not it.get('in_art') and flow.raw_columns(it):
            it['column'] = True
    # (a mark that matches no item now, the raw changed: n null)
    rejected += [{'n': None, **r} for j, r in enumerate(rs) if j not in set(hit.values())]
    # the font closest to the raw's lettering per item (the role's unless another is clearly closer): seen before
    # lettering (letterfit, cached per page)
    try:
        import letterfit
        fh = letterfit.font_hints(project, ch, pg, out, raw=img, log=log, raw_file=raw)
        for it in out:
            h = fh.get(letterfit.item_key(it))
            if h:
                it['font_hint'] = letterfit.brief_hint(h)
            # (the room its translation has at the raw's size, said before translating)
            room = None if it.get('in_art') else flow.item_room(img, it, h)
            if room:
                it['room'] = room
    except (Exception, SystemExit) as e:  # noqa: BLE001 (no fonts here: the items without it)
        log(f'font hints: {e}')
    if len(_REGIONS) + len(_FOUND) != measured:
        raw_memo_save(project, ch, pg, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    import script
    script.write_order(proj_dir(project), ch, pg, out)
    got = {'items': out, 'rejected': rejected, 'model': d.get('model', 'off'), 'direction': way}
    if dropped:
        got['dropped'] = dropped
    if rejected:
        got['note'] = 'a rejected item keeps its n (the others too); {"unreject":[n]} puts it back'
    if merged_away:
        got['merged'] = merged_away
    hints = merge_hints(out)
    if hints:
        got['merge_hint'] = hints
    return got


def merge_hints(items):
    """Items that look like one, said for the agent to merge (never merged here: every n stays): the letters of one
    big sound read an item each (Fire Punch's BLAM as B, L, AM: short words in a row, close and the same height), and
    one balloon read twice (two items, nearly the same box). -> [{merge: [n, …], why}]."""
    out = []
    sfx = [it for it in items if (it.get('sfx') or it.get('kind') == 'sfx' or not it.get('balloon_box')) and 0 < len((it.get('text') or '').strip()) <= 3]
    used = set()
    for it in sfx:
        if it['n'] in used:
            continue
        group = [it]
        for o in sfx:
            if o['n'] in used or o in group:
                continue
            a, b = group[-1]['text_box'], o['text_box']
            ha, hb = a[3] - a[1], b[3] - b[1]
            gap = max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3])
            if min(ha, hb) > 0 and max(ha, hb) / min(ha, hb) < 1.6 and gap < 0.8 * max(ha, hb) and o.get('panel') == it.get('panel'):
                group.append(o)
        if len(group) >= 2:
            used |= {g['n'] for g in group}
            out.append({'merge': [g['n'] for g in group], 'why': f"letters of one sound read apart ({' '.join((g.get('text') or '').strip() for g in group)}): detect {{\"merge\": {[g['n'] for g in group]}}}"})
    for i, a in enumerate(items):
        for b in items[i + 1:]:
            if layout.iou(a['text_box'], b['text_box']) >= 0.85:
                out.append({'merge': [a['n'], b['n']], 'why': f"items {a['n']} and {b['n']} are one text read twice (the same box): detect {{\"merge\": [{a['n']}, {b['n']}]}}"})
    return out


# ---------------------------------------------------------------- one number per item: detect's n is the fragment's

def detect_nums_path(project, ch, pg):
    return os.path.join(proj_dir(project), '.capikoma', 'detect', ch, f'{pg}.nums.json')


def item_numbers(items, layers=(), mask=(), saved=()):
    """The fragment number of each of detect's items (`items`: reading order, rejected ones too, {box, text_box}),
    so the n an agent reads in detect is the N of every layer made for it (clean/fragment_N_K, lang_xx/fragment_N_K),
    stable from call to call, and no item takes a number the page's layers already use elsewhere.
    `layers`: [(N, raw box)] of the page's fragment layers (cleans, texts, cleans waiting for Manga LaMa); `mask`:
    [(n, raw box)] of the page's mask (the automatic flow's texts); `saved`: [{text_box, n}] given before.
    In turn: the number given before, whatever lies where (yeo p001's "ASTON", lettered wider than its sign and mostly over
    the next one's box, turned item 8 into 17 and edit_text n:8 failed); the number of the layers lying in the item (the
    one with the most area, when two items share one: an old clean_zone numbered by call order); the mask's text there;
    else the item's place in reading order when no layer, text or item gone uses it, or the next free one.
    -> [n per item], all different."""
    def inter(a, b):
        return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))

    def area(a):
        return max(1.0, (a[2] - a[0]) * (a[3] - a[1]))

    def home(b):  # the item a layer's box lies in (half of it at least; the most), else the one holding its middle
        best = max(((inter(b, it['box']) / area(b), -area(it['box']), i) for i, it in enumerate(items)), default=(0, 0, None))
        if best[0] >= 0.5:
            return best[2]
        # (a Manga LaMa piece is cut with a margin: bigger than a small balloon, its middle still in it)
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        mid = [(area(it['box']), i) for i, it in enumerate(items) if it['box'][0] <= cx <= it['box'][2] and it['box'][1] <= cy <= it['box'][3]]
        return min(mid)[1] if mid else None
    homes = {}  # N -> {item index or None (outside every item)}
    claims = {}  # item index -> {N: area}
    for N, b in layers:
        h = home(b)
        homes.setdefault(int(N), set()).add(h)
        if h is not None:
            claims.setdefault(h, {}).setdefault(int(N), 0.0)
            claims[h][int(N)] += inter(b, items[h]['box'])
    used_mask = {int(n) for n, _ in mask}
    nums, taken = [None] * len(items), set()
    # (each item its closest row given before, closest pairs first)
    # (an item the mask model grew to its whole word is the one its reading was: textmask.sure_letters' read_box)
    near = sorted(((max(layout.iou(s['text_box'], it['text_box']), layout.iou(s['text_box'], it.get('read_box') or it['text_box'])), -i, int(s['n']))
                   for i, it in enumerate(items) for s in saved if s.get('n') is not None), reverse=True)
    for u, i, N in near:
        if u >= 0.6 and nums[-i] is None and N not in taken:
            nums[-i] = N; taken.add(N)
    for _, N, i in sorted(((-a, N, i) for i, c in claims.items() for N, a in c.items())):
        if nums[i] is None and N not in taken:
            nums[i] = N; taken.add(N)
    for i, it in enumerate(items):
        if nums[i] is not None:
            continue
        got = max(((inter(b, it['text_box']) / area(b), int(n)) for n, b in mask), default=(0, None))
        if got[0] >= 0.5 and got[1] not in homes and got[1] not in taken:
            nums[i] = got[1]; taken.add(got[1])
    # (a number stays that item's for good: one gone from detect is no one else's)
    busy = taken | set(homes) | used_mask | {int(s['n']) for s in saved if s.get('n') is not None}
    for i in range(len(items)):
        if nums[i] is None:
            n = i + 1 if i + 1 not in busy else max(busy | {len(items)}) + 1
            nums[i] = n; busy.add(n); taken.add(n)
    return nums


def page_fragments(project, ch, pg, groups, s):
    """The page's fragment layers as [(N, raw box)]: its cleans and texts (`groups`: the layer tree, document px,
    `s` document px per raw px) and the cleans waiting for Manga LaMa; and its mask's texts [(n, raw box)]."""
    out = []
    for g, v in (groups or {}).items():
        if g != 'clean' and not g.startswith('lang_'):
            continue
        for x in v.get('children') or []:
            m, b = FRAG.match(x.get('name') or ''), x.get('bounds')
            if m and b and b[2] > 0 and b[3] > 0:
                out.append((int(m.group(1)), [b[0] / s, b[1] / s, (b[0] + b[2]) / s, (b[1] + b[3]) / s]))
    try:
        for w in json.load(open(pending_path(project, ch, pg), encoding='utf-8')):
            m, b = FRAG.match(w.get('name') or ''), w.get('box')
            if m and b and len(b) == 4:
                out.append((int(m.group(1)), [b[0] / s, b[1] / s, (b[0] + b[2]) / s, (b[1] + b[3]) / s]))
    except Exception:  # noqa: BLE001 (none waiting)
        pass
    mask = [(int(f['n']), shapes_box(f['shapes'])) for f in (load_mask(project, ch, pg) or {}).get('fragments', []) if f.get('shapes')]
    return out, mask


def load_item_nums(project, ch, pg):
    try:
        return json.load(open(detect_nums_path(project, ch, pg), encoding='utf-8')).get('items') or []
    except Exception:  # noqa: BLE001 (none yet)
        return []


def number_items(project, ch, pg, items, groups, s):
    """item_numbers for the page now, kept beside detect's cache (the next call keeps them). -> [n per item]."""
    layers, mask = page_fragments(project, ch, pg, groups, s)
    saved = load_item_nums(project, ch, pg)
    nums = item_numbers(items, layers, mask, saved)
    rows = [{'n': n, 'text_box': [round(v) for v in it['text_box']], 'box': [round(v) for v in it['box']]} for n, it in zip(nums, items)]
    # (an item detect no longer finds keeps its number, for when it comes back; nobody else takes it)
    rows += [dict(r, gone=True) for r in saved if r.get('n') is not None and int(r['n']) not in set(nums)]
    if rows != saved:
        p = detect_nums_path(project, ch, pg)
        try:
            makedirs_for(p)
            tmp = p + f'.{os.getpid()}.tmp'
            json.dump({'items': rows}, open(tmp, 'w', encoding='utf-8'))
            os.replace(tmp, p); chown(p)
        except OSError:
            pass
    return nums


def box_n(project, ch, pg, box):
    """detect's number of the item a raw-px box is about (its letters half inside the box, or the box half inside
    its balloon), so a tool given a box instead of n names its layers as detect does; None (no detect yet, no item)."""
    best = (0.0, None)
    for r in load_item_nums(project, ch, pg):
        if r.get('gone'):
            continue
        a = max(layout.part_in(r['text_box'], box), layout.part_in(box, r['box']) if layout.area(box) <= layout.area(r['box']) else 0)
        if a >= 0.5 and a > best[0]:
            best = (a, int(r['n']))
    return best[1]


def free_n(project, ch, pg, t, waiting=()):
    """The next free fragment number: after the page's layers and waiting cleans (next_n), and after every number
    detect gave an item (a box outside them took an item's number, and its layers then belonged to two places)."""
    return max([next_n(t, waiting)] + [int(r['n']) + 1 for r in load_item_nums(project, ch, pg)])


def tool_n(project, ch, pg, t, box, waiting=()):
    """The fragment number for a layer made over `box` (raw px) with none given: detect's item there, else free_n."""
    return (box_n(project, ch, pg, box) if box else None) or free_n(project, ch, pg, t, waiting)


def unread_bands(ai, mine, source, read):
    """Lines of a block the OCR could not read (stylised letters: the last "HAA!" of SBR's yellow laugh, "STOP IT!"
    and "THIEF!" around the lines it did read): when the AI's text is clearly longer than what the OCR read, extra
    line boxes where those words are, so their letters are erased too: a gap between two lines read, a line above
    when the text's start is missing, a line below when its end is (as far as the AI's box goes, when it goes
    further). [] otherwise."""
    import difflib
    norm = lambda t: re.sub(r'[^0-9A-Za-zÀ-ÿ]', '', t)
    left = len(norm(source)) - len(norm(read))
    punct_line = len([x for x in source.split('\n') if x.strip()]) > len(mine) and any(x.strip() and not norm(x) for x in source.split('\n'))
    if left < 3 and not punct_line:
        return []
    u = ocr.union(mine)
    lh = sorted(b[3] - b[1] for b in mine)[len(mine) // 2]
    rows = sorted(mine, key=lambda b: b[1])
    # a gap of a line's height between two lines read is a line it could not read, however short against the whole
    # text (THESIS, SETTING, LET ME: one word of a long balloon, below the 12% asked of a missing start or end, was
    # left on the page)
    out = [[u[0], a[3], u[2], b[1]] for a, b in zip(rows, rows[1:]) if b[1] - a[3] >= 0.6 * lh]
    big = left >= max(3, 0.12 * len(norm(source)))
    if not out and not big and not punct_line:
        return []
    a, b = norm(source).upper(), norm(read).upper()
    m = [x for x in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks() if x.size]
    head, tail = (m[0].a, len(a) - (m[-1].a + m[-1].size)) if m else (0, len(a))
    # with no gap to explain it, a missing start or end; the AI's box going past the lines says so too
    # (a missing start or end only for a clearly longer text: a misread last word is not one)
    below = big and (tail >= 3 or (not out and ai[3] - u[3] >= lh / 2))
    above = big and (head >= 3 or (not out and u[1] - ai[1] >= lh / 2))
    # a line of punctuation alone ("WHA / ...!", "KYOUMA / ..."): the OCR never reads it and it has no letters to
    # count; the text's lines say it is there
    src_lines = [x for x in source.split('\n') if x.strip()]
    if len(src_lines) > len(mine) + len(out):
        below = below or not norm(src_lines[-1])
        above = above or not norm(src_lines[0])
    if below:
        out.append([u[0], u[3], u[2], min(ai[3], u[3] + int(lh * 1.6)) if ai[3] - u[3] >= lh / 2 else u[3] + int(lh * 1.3)])
    if above:
        out.append([u[0], max(ai[1], u[1] - int(lh * 1.6)) if u[1] - ai[1] >= lh / 2 else max(0, u[1] - int(lh * 1.3)), u[2], u[1]])
    return out

def quad_box(q):
    xs, ys = q[0::2], q[1::2]
    return [int(min(xs)), int(min(ys)), int(max(xs)) + 1, int(max(ys)) + 1]


def tilted_gaps(quads, source, read):
    """unread_bands for a block of tilted lines (handwriting at an angle, as the OCR's quads say): when the text is
    clearly longer than what the OCR read (`source` None: no text to tell, every gap), a line of the same tilt and
    height in each gap between two read lines wide enough for one (the OCR skipped "C-o Nakamura, D-rou" between two
    lines of a note), as long as its two neighbours together (the mask step stretches it to its ink). -> [quad], or
    None when the lines are not tilted."""
    fr = [ocr.quad_frame(q) for q in quads if q and len(q) == 8]
    if len(fr) < 2 or len(fr) != len(quads) or abs(float(np.median([f[4] for f in fr]))) <= ocr.TILTED:
        return None
    norm = lambda t: re.sub(r'[^0-9A-Za-zÀ-ÿ]', '', t)
    if source is not None and len(norm(source)) - len(norm(read)) < max(3, 0.12 * len(norm(source))):
        return []
    a = np.radians(float(np.median([f[4] for f in fr])))
    d, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    h = float(np.median([f[3] for f in fr]))
    rows = sorted(((f[0] * n[0] + f[1] * n[1], f) for f in fr), key=lambda t: t[0])
    steps = [b[0] - a_[0] for a_, b in zip(rows, rows[1:])]
    pitch = max(min(steps), 1.2 * h)
    out = []
    for (oa, fa), (ob, fb), st in zip(rows, rows[1:], steps):
        k = int(round(st / pitch)) - 1
        if k < 1:
            continue
        ends = [(f[0] * d[0] + f[1] * d[1]) + sgn * f[2] / 2 for f in (fa, fb) for sgn in (-1, 1)]
        u0, u1 = min(ends), max(ends)
        for j in range(1, k + 1):
            o = oa + st * j / (k + 1)
            c = d * (u0 + u1) / 2 + n * o
            L = u1 - u0
            pts = [c - d * L / 2 - n * h / 2, c + d * L / 2 - n * h / 2, c + d * L / 2 + n * h / 2, c - d * L / 2 + n * h / 2]
            out.append([int(round(v)) for p in pts for v in p])
    return out


def line_in_text(line, text):
    """Whether an OCR line's letters are in a block's text (the OCR drops spaces and misreads a letter or two): the
    longest run they share covers most of the line (all but a letter on short lines)."""
    import difflib
    norm = lambda t: re.sub(r'[^0-9A-Z]', '', (t or '').upper().replace('0', 'O'))
    a, b = norm(text), norm(line)
    if len(b) < 2 or not a:
        return True
    m = difflib.SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b))
    return m.size / len(b) >= (0.8 if len(b) < 5 else 0.6)


MISSED_PROMPT = """These pieces of a manga page need a second look (each is numbered and framed in red on the image; the
text read so far is given, it may misspell or be wrong). For each give the text as written (capitals like the
original, line breaks as \\n), what kind it is and the font role.
Each frame's text is what is written inside that frame: never the text of a balloon or block beside it (those are
read already); a frame over the drawing alone has none.
replace = false when the frame holds no lettering to replace: nothing written there (the drawing only), a part of a
name or logo drawn big as a sign (it stays as drawn), lettering printed on a drawn object that reads the same in any
language (a title on a book's cover, a brand), a printed page drawn as background (a dictionary, a newspaper){sfx_keep}
box: the lettering's own box (x0,y0,x1,y1 in pixels of this image); when the frame is a little off its own lettering
(the text read so far, cut by the frame), the box of that whole lettering; [] when replace is false.
A balloon holding only punctuation ("...", "!", "?!", "!!") is lettering to replace: replace = true, its text as
written ("...").
{items}"""


def drop_strays(img, msk, sure=None):
    """A fragment's mask without its small pieces lying off the ground its text sits on: when the text is on a plain
    ground (a balloon, a box), a piece much smaller than its letters whose surroundings are mostly another colour is
    a speck of the drawing beside it, not a letter (punctuation sits on the same ground and stays). Text on the art
    keeps everything; `sure` (the OCR's letters) are never dropped. -> (mask, pieces dropped)."""
    bb = bbox_of(msk, 24)
    if bb is None:
        return msk, 0
    y0, y1, x0, x1 = bb
    m = (msk[y0:y1, x0:x1] > 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 2:
        return msk, 0
    big = st[1:, cv2.CC_STAT_AREA].max()
    main = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.25 * big])
    c = img[y0:y1, x0:x1].astype(np.int16) if img.ndim == 3 else cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR).astype(np.int16)
    k = np.ones((9, 9), np.uint8)
    ring = (cv2.dilate(main.astype(np.uint8), k) > 0) & (m == 0)
    if ring.sum() < 50:
        return msk, 0
    ground = np.median(c[ring], axis=0)
    off = np.abs(c - ground).max(axis=2) > 40
    if off[ring].mean() > 0.2:
        return msk, 0  # the text's own ground is not plain (text on the drawing): nothing is told apart
    out, dropped = msk.copy(), 0
    for i in range(1, n):
        if main[lab == i].any():
            continue
        piece = lab == i
        if sure is not None and (sure[y0:y1, x0:x1][piece] > 0).mean() > 0.5:
            continue  # a letter the OCR found in its line (the last one a pen is writing, the pen beside it)
        r = (cv2.dilate(piece.astype(np.uint8), k) > 0) & (m == 0)
        if r.any() and off[r].mean() > 0.4:
            out[y0:y1, x0:x1][piece] = 0
            dropped += 1
    return out, dropped


def sound_tilt(img, b):
    """A sound on the art with no line read, drawn on a slant (SNAP rising across the panel): the angle of its
    letters' long axis (degrees, + clockwise as typeset's rotate), from their ink's principal axis (the drawing's thin
    lines left out when its strokes tell, sound_strokes); None when it is level (under 10 degrees), upright (past 80:
    a column is column_text's) or not clearly longer than wide (a blob of letters, SNAP's)."""
    x0, y0, x1, y1 = [int(v) for v in b['box']]
    zone = np.zeros(img.shape[:2], np.uint8)
    cv2.rectangle(zone, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), 255, -1)
    ink = (ink_in_zone(img, zone) > 0).astype(np.uint8)
    thick, _ = sound_strokes(ink)
    ys, xs = np.nonzero(thick if thick is not None else ink)
    if len(xs) < 50:
        return None
    pts = np.stack([xs, ys], 1).astype(np.float64)
    pts -= pts.mean(0)
    w, v = np.linalg.eigh(np.cov(pts.T))
    if w[1] < 2.5 * w[0]:  # (clearly longer than wide)
        return None
    vx, vy = v[0, 1], v[1, 1]
    if vx < 0:
        vx, vy = -vx, -vy
    a = float(np.degrees(np.arctan2(vy, vx)))
    if abs(a) > 80 and not column_tilted(b):
        return None  # (upright past 80: a column, column_text's, unless its letters lean)
    return round(a, 1) if 10 <= abs(a) <= 88 else None


def column_tilted(b):
    """A tall block whose OCR line leans (block_tilt): letters running down at a slant, not a column."""
    return block_tilt(b) is not None


def block_tilt(b):
    """A block's angle (degrees, + = clockwise as typeset.py's rotate) when its OCR lines are tilted alike (one
    angle, past ocr.TILTED); else None."""
    fr = [ocr.quad_frame(q) for q in (b.get('quads') or []) if q and len(q) == 8]
    if not fr:
        return None
    a = float(np.median([f[4] for f in fr]))
    if abs(a) <= ocr.TILTED or max(abs(f[4] - a) for f in fr) > 6:
        return None
    return round(a, 1)


def split_side_by_side(blocks, log=print):
    """A block of lettering on the art the reading made of words lying side by side on one row, far apart (two
    FLIPs a page turn apart, read as "FLIP FLIP"): one block per word, each on its own line (typeset as one, the
    text sat between them). Only when the text has one word per OCR line."""
    out = []
    for b in blocks:
        rl = b.get('read_lines') or []
        words = (b.get('source') or '').split()
        if b.get('kind') != 'free' or len(rl) < 2 or len(words) != len(rl) or len(b.get('lines') or []) != len(rl):
            out.append(b); continue
        order = sorted(range(len(rl)), key=lambda i: rl[i][0])
        lh = float(np.median([l[3] - l[1] for l in rl]))
        row = all(min(rl[i][3], rl[j][3]) - max(rl[i][1], rl[j][1]) > 0.5 * lh for i, j in zip(order, order[1:]))
        apart = all(rl[j][0] - rl[i][2] > lh for i, j in zip(order, order[1:]))
        if not (row and apart):
            out.append(b); continue
        qs = b.get('quads') or [None] * len(rl)
        for w, i in zip(words, order):
            nb = {k: v for k, v in b.items() if k not in ('lines', 'read_lines', 'read_texts', 'quads', 'virtual', 'box', 'source', 'ai_box')}
            nb.update(box=list(rl[i]), lines=[list(rl[i])], read_lines=[list(rl[i])], source=w,
                      **({'read_texts': [b['read_texts'][i]]} if len(b.get('read_texts') or []) == len(rl) else {}),
                      **({'quads': [qs[i]]} if i < len(qs) and qs[i] else {}))
            out.append(nb)
        log(f"split side by side: {b.get('source')!r} -> {len(rl)} blocks")
    return out


def copied_reads(blocks, missed):
    """The second look's blocks that came back with another block's text, word for word: it read the balloon next
    to the frame, not what is in it (a dictionary page drawn in the art took a balloon's "DEATH: BEING DEAD...", a
    face took the caption beside it, and both were erased). -> those blocks."""
    norm_ = lambda t: re.sub(r'[^0-9A-Z]', '', (t or '').upper())
    ids = {id(b) for b in missed}
    seen = {norm_(b.get('source')) for b in blocks if id(b) not in ids and norm_(b.get('source'))}
    # (a text of a few letters may well repeat: two FLIPs, two WHAT?!s)
    out = [b for b in missed if not b.get('drop') and len(norm_(b.get('source'))) >= 8 and norm_(b.get('source')) in seen]
    # (and a part of the block it sits in: p048's caption «...SHE WAS / RETURNED / TO ASH.» came back with its last line
    # «ASH.» as a block of its own, lettered again small under the caption)
    for b in missed:
        if b in out or b.get('drop') or not norm_(b.get('source')):
            continue
        if inside_reader(b, blocks, ids) is not None:
            out.append(b)
    return out


def split_read_chain(blocks, copied, log=print):
    """A sound read as one block of several lines (p048's «THA / DU / MP» at its TH) whose other pieces the second
    look found apart on the art, each read as the whole sound again: the block becomes one block per line, each at
    its piece, and their translations are made per piece (whole, it was lettered «¡BA DUM!» at the TH and the A, DU
    and MP stayed in English). -> the copies left."""
    norm_ = lambda t: re.sub(r'[^0-9A-Z]', '', (t or '').upper())
    mid = lambda x: ((x['box'][0] + x['box'][2]) / 2, (x['box'][1] + x['box'][3]) / 2)
    left = list(copied)
    for h in [x for x in blocks if x.get('role') == 'sound' and x not in copied]:
        ls_ = [l.strip() for l in str(h.get('source') or '').split('\n') if norm_(l)]
        if len(ls_) < 2:
            continue
        outs = [c for c in left if norm_(c.get('source')) == norm_(h.get('source'))
                and not (h['box'][0] <= mid(c)[0] <= h['box'][2] and h['box'][1] <= mid(c)[1] <= h['box'][3])]
        if len(outs) + 1 != len(ls_):
            continue
        ps = [h] + outs
        cx, cy = [mid(x)[0] for x in ps], [mid(x)[1] for x in ps]
        key = cx if max(cx) - min(cx) >= max(cy) - min(cy) else cy
        ps = [x for _, x in sorted(zip(key, range(len(ps))), key=lambda t: t[0])]
        ps = [([h] + outs)[k] for k in ps]
        for x, l in zip(ps, ls_):
            x['source'] = l
            x['role'], x['kind'] = 'sound', 'free'
            for k_ in LANGS:
                x.pop(k_, None)
            x.pop('drop', None)
            if x is not h:
                left.remove(x)
        log(f'a sound read whole at one piece, its pieces found apart: {" / ".join(ls_)}')
    return left


def inside_reader(b, blocks, ids=None):
    """The reading's block (not one of `ids`) that `b` sits in, its text a part of that one's: or None."""
    norm_ = lambda t: re.sub(r'[^0-9A-Z]', '', (t or '').upper())
    t = norm_(b.get('source'))
    cx, cy = (b['box'][0] + b['box'][2]) / 2, (b['box'][1] + b['box'][3]) / 2
    for h in blocks:
        if h is b or (ids and id(h) in ids) or h.get('drop') or h.get('role') == 'sound':
            continue
        x0, y0, x1, y1 = h['box']
        if x0 <= cx <= x1 and y0 <= cy <= y1 and t and t in norm_(h.get('source')) and len(t) < len(norm_(h.get('source'))):
            return h
    return None


def ai_read_missed(raw_img, missed, rules_text, langs, work, latin=False):
    """The reading's second look (see read_page): the missed blocks framed on the page. -> ([block or None], usage)."""
    import base64, copy
    H0, W0 = raw_img.shape[:2]
    f = min(1.0, 1568 / max(H0, W0))
    view = cv2.resize(raw_img, (int(W0 * f), int(H0 * f)), interpolation=cv2.INTER_AREA) if f < 1 else raw_img.copy()
    for k, b in enumerate(missed, 1):
        x0, y0, x1, y1 = [int(v * f) for v in b['box']]
        cv2.rectangle(view, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), (0, 0, 255), 2)
        cv2.putText(view, str(k), (x0 - 3, max(12, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    p = os.path.join(work, 'missed.png'); cv2.imwrite(p, view)
    sc = copy.deepcopy(read_schema(langs))
    it = sc['properties']['blocks']['items']
    it['properties'].pop('box'); it['required'].remove('box')
    it['properties']['n'] = {'type': 'integer'}; it['required'].append('n')
    it['properties']['replace'] = {'type': 'boolean'}; it['required'].append('replace')
    it['properties']['box'] = {'type': 'array', 'items': {'type': 'integer'}}; it['required'].append('box')
    items = '\n'.join(f"{k}: {b.get('source') or ''}" for k, b in enumerate(missed, 1))
    # (vision only, as the reading: the translation step translates what this finds)
    import llmcall
    res, usage = llmcall.call(VISION_MODEL, [p], MISSED_PROMPT.format(items=items, sfx_keep=(". A sound effect written in words of the original's alphabet "
        "(SHOUT, RUMBLE, Munch, tap) is lettering to replace (kind free, role sound), even small or over the drawing; a "
        "sound effect drawn in another script (Japanese kana) stays.") if latin else ', a sound effect drawn into the art.'), sc, effort='low', fast=True, max_tokens=4000)
    got = {int(b['n']): b for b in res['blocks']}
    for g in got.values():
        bx = g.get('box') or []
        g['box'] = [int(round(v / f)) for v in bx[:4]] if len(bx) >= 4 and bx[2] > bx[0] and bx[3] > bx[1] else None
    return [got.get(k) for k in range(1, len(missed) + 1)], usage


def snap_to_lines(blocks, lines, log=print):
    """The AI's blocks set on the OCR's lines: each block's box becomes the box of its lines (the AI's are loose)
    and keeps them (`lines`, raw px) for its letter mask. Lines no block took are lettering the AI missed: they
    become blocks of their own, with the text the OCR read and no translation (erased; the person writes them)."""
    owner = ocr.assign(lines, [b['box'] for b in blocks])
    # a line whose words are not in its block's text is another text the block's box swallowed (two balloons over
    # a sign read as the sign): it goes out, to become a block of its own
    # (only when the block's other lines already hold its whole text: a garbled line of the block itself stays)
    inside = {j for j, o in enumerate(owner) if o >= 0}
    norm_ = lambda t: re.sub(r'[^0-9A-Z]', '', (t or '').upper())
    for k, b in enumerate(blocks):
        js = [j for j in inside if owner[j] == k]
        bad = [j for j in js if not line_in_text(lines[j]['text'], b.get('source') or '')]
        if not bad:
            continue
        held = sum(len(norm_(lines[j]['text'])) for j in js if j not in bad)
        extra = sum(len(norm_(lines[j]['text'])) for j in bad)
        n_src = len(norm_(b.get('source')))
        # (and the line is more than the block's text has room for: a misread "THIS" is the text's own missing word)
        if held >= 0.85 * n_src and held + extra > 1.15 * n_src:
            for j in bad:
                owner[j] = -1
    for k, b in enumerate(blocks):
        own = [(l['box'], l.get('quad')) for l, o in zip(lines, owner) if o == k]
        # a line reaching far out of the AI's box sideways crosses into something else (an OCR line that runs from a
        # balloon over the sign behind it): only its part near the box is this block's (its quad no longer is)
        x0a, _, x1a, _ = b['box']
        own = [([max(l[0], x0a - (l[3] - l[1])), l[1], min(l[2], x1a + (l[3] - l[1])), l[3]], None) if (l[2] - l[0]) > 1.5 * (x1a - x0a) else (l, q) for l, q in own]
        own = [(l, q) for l, q in own if l[2] > l[0]]
        mine, quads = [l for l, _ in own], [q for _, q in own]
        if mine:
            read = ''.join(l['text'] for l, o in zip(lines, owner) if o == k)
            b['read_lines'] = list(mine)  # (what the OCR read: line pitch is measured on these only)
            b['read_texts'] = [l['text'] for l, o in zip(lines, owner) if o == k][:len(mine)]
            virt = tilted_gaps(quads, b.get('source') or '', read)
            if virt is None:
                extra = unread_bands(b['box'], mine, b.get('source') or '', read)
                quads += [None] * len(extra)
            else:
                # (tilted handwriting: the upright bands between its lines would hold the lines themselves)
                extra = [quad_box(q) for q in virt]
                b['virtual'] = list(range(len(mine), len(mine) + len(virt)))
                quads += virt
            mine += extra
            b['ai_box'] = b['box']; b['box'] = ocr.union(mine); b['lines'] = mine
            if any(quads):
                b['quads'] = quads
    # (a line the AI's boxes held is lettering even when the OCR is unsure of its letters)
    left = [l for j, (l, o) in enumerate(zip(lines, owner)) if o < 0 and l['conf'] >= (0.5 if j in inside else 0.7) and len(l['text'].strip()) >= 2]
    for g in ocr.group_lines(left):
        blocks.append({'box': g['box'], 'lines': [l['box'] for l in g['lines']], 'kind': 'bubble', 'role': 'dialogue',
                       'source': ' '.join(l['text'] for l in g['lines']), 'ocr_only': True, 'ocr_src': [l['text'] for l in g['lines']]})
    if left:
        log(f'warning: {len(left)} OCR line(s) outside every AI block: erased, without translation')


def split_by_lobes(b, gray):
    """A block whose read lines sit side by side in different balloons or in the lobes of a chain of balloons
    (balloon_lobes: Fire Punch p067's «...D... ...DIE?» beside «...YOU...», p013's «YOU EAT, LUNA.» beside «MEH...»,
    one block: a balloon came out empty or both texts in one), split by balloon: each part the original's lines that
    go with its read lines, in the order that best matches what the OCR read in each (a line of marks alone goes
    with the words after it). -> [blocks] or None."""
    import difflib, itertools
    rl = b.get('read_lines') or []
    src = str(b.get('source') or '').split('\n')
    words = [k for k, l in enumerate(src) if re.search(r'\w', l)]
    if b.get('kind') not in ('bubble', 'thought') or len(rl) < 2 or len(words) != len(rl):
        return None
    keys = balloon_lobes(gray, rl)
    if keys is None:
        return None
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    if len(groups) > 3:
        return None
    tx = b.get('read_texts') or []
    norm = lambda t: re.sub(r'[^0-9A-Z]', '', str(t or '').upper())
    best = None
    for perm in itertools.permutations(groups.values()):
        # (the original's words lines given out to the balloons in this order, each as many as it has read lines)
        cuts, at = [], 0
        for g_ in perm:
            cuts.append(words[at:at + len(g_)]); at += len(g_)
        score = 0.0
        for g_, ws in zip(perm, cuts):
            got = norm(''.join(tx[i] for i in g_ if i < len(tx)))
            want = norm(''.join(src[w] for w in ws))
            score += difflib.SequenceMatcher(None, got, want).ratio() if got or want else 0
        if best is None or score > best[0]:
            best = (score, perm, cuts)
    _, perm, cuts = best
    # (each line of the original its part: a words line the part it was given to, a line of marks the next one's)
    part = {w: j for j, ws in enumerate(cuts) for w in ws}
    owner = [part.get(k, next((part[w] for w in words if w > k), len(cuts) - 1)) for k in range(len(src))]
    out = []
    for j, g_ in enumerate(perm):
        idx = [k for k in range(len(src)) if owner[k] == j]
        ls = sorted((rl[i] for i in g_), key=lambda l: l[1])
        bx = [min(l[0] for l in ls), min(l[1] for l in ls), max(l[2] for l in ls), max(l[3] for l in ls)]
        nb = {k_: v for k_, v in b.items() if k_ not in (*LANGS, 'quads', 'virtual')}
        nb.update(box=bx, ai_box=bx, lines=ls, read_lines=ls, read_texts=[tx[i] for i in g_ if i < len(tx)], source='\n'.join(src[k] for k in idx))
        out.append(nb)
    # (every line of the original given out once)
    if sum(len(x['source'].split('\n')) for x in out) != len(src):
        return None
    return out


def split_side_groups(b):
    """A balloon's lines in two groups side by side, one under the other with no gap: the first lines over to one side,
    the rest to the other, no column shared (p056's double balloon: I'M A / BLESSED. up right, I CAN ... NOTHING. down
    left, read as one block and lettered as one text across both lobes). -> [two blocks] or None. Each the original's
    lines that go with its read lines (one line of the original to a read line)."""
    rl = b.get('read_lines') or []
    src = [l for l in str(b.get('source') or '').split('\n') if l.strip()]
    if b.get('kind') not in ('bubble', 'thought') or len(rl) < 3 or len(src) != len(rl):
        return None
    order = sorted(range(len(rl)), key=lambda i: rl[i][1])
    lh = float(np.median([l[3] - l[1] for l in rl]))
    for k in range(1, len(order)):
        A, B = order[:k], order[k:]
        ax0, ax1 = min(rl[i][0] for i in A), max(rl[i][2] for i in A)
        bx0, bx1 = min(rl[i][0] for i in B), max(rl[i][2] for i in B)
        apart = ax0 >= bx1 - 0.15 * lh or bx0 >= ax1 - 0.15 * lh
        # (and each group's lines centred about their own middle, a lobe's text: not a ragged block's short lines)
        if apart and abs((ax0 + ax1) - (bx0 + bx1)) / 2 >= 0.6 * min(ax1 - ax0, bx1 - bx0):
            out = []
            for ix in (A, B):
                ls = [rl[i] for i in ix]
                bx = [min(l[0] for l in ls), min(l[1] for l in ls), max(l[2] for l in ls), max(l[3] for l in ls)]
                nb = {k_: v for k_, v in b.items() if k_ not in (*LANGS, 'quads', 'virtual')}
                tx = b.get('read_texts') or []
                nb.update(box=bx, ai_box=bx, lines=ls, read_lines=ls, read_texts=[tx[i] for i in ix if i < len(tx)],
                          source='\n'.join(src[i] for i in sorted(ix)))
                out.append(nb)
            return out
    return None


def split_across_balloons(blocks, gray, log=print):
    """A block whose OCR lines sit in two balloons, or in two lobes of a joined one (the reading took "THE START, AT
    LEAST." and the lobe under it as one: SBR p121 left the small lobe empty and both texts in the big one), is split
    in two at its widest gap between lines, each half with its part of the original text, translated afterwards."""
    norm_ = lambda t: re.sub(r'[^0-9A-Z]', '', (t or '').upper())
    out = []
    for b in blocks:
        rl, tx = b.get('read_lines') or [], b.get('read_texts') or []
        if len(rl) < 2 or len(tx) != len(rl) or not b.get('source'):
            out.append(b); continue
        order = sorted(range(len(rl)), key=lambda i: rl[i][1])
        lh = float(np.median([l[3] - l[1] for l in rl]))
        gap, k = max((rl[order[j + 1]][1] - rl[order[j]][3], j) for j in range(len(order) - 1))
        got = split_by_lobes(b, gray) or split_side_groups(b)
        if got:
            out += got
            log(f'a block over {len(got)} balloons split: ' + ' / '.join(repr(g['source'][:20]) for g in got))
            continue
        box = lambda ix: [min(rl[i][0] for i in ix), min(rl[i][1] for i in ix), max(rl[i][2] for i in ix), max(rl[i][3] for i in ix)]
        # (the widest gap first, then narrower ones down to a third of a line: a little balloon touching the big one,
        # Fire Punch c003 p098's «WAH...» over «THAT'S...», sits close above it, in a white of its own)
        found = None
        for gap_, k_ in sorted(((rl[order[j + 1]][1] - rl[order[j]][3], j) for j in range(len(order) - 1)), reverse=True):
            if gap_ < 0.3 * lh:
                break
            A_, B_ = order[:k_ + 1], order[k_ + 1:]
            ra, rb = region_for_box(gray, box(A_)), region_for_box(gray, box(B_))
            mid = lambda bx: ((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2)
            holds = lambda r, bx: (lambda q, m: q[2] <= m[0] <= q[3] and q[0] <= m[1] <= q[1])(bbox_of(r), mid(bx))
            # (two whites; or one part's white, found, not holding the other part's middle)
            apart = (ra is not None and rb is not None and bbox_of(ra) != bbox_of(rb)) or (ra is not None and not holds(ra, box(B_))) or (rb is not None and not holds(rb, box(A_)))
            # or two lobes of one joined balloon (no line between them: one white region): a wide gap and the second
            # group off to one side, as each lobe's lettering is centred in its own lobe
            ba, bb_ = box(A_), box(B_)
            # (1.3 lines apart and off to one side: p103's «STEW» and «AND» are 1.4 apart, each centred in its lobe)
            lobes = k_ == k and gap_ >= 1.3 * lh and abs((ba[0] + ba[2]) - (bb_[0] + bb_[2])) / 2 >= 0.25 * max(ba[2] - ba[0], bb_[2] - bb_[0])
            if apart or lobes:
                found = (A_, B_)
                break
        if not found:
            out.append(b); continue
        A, B = found
        # the original text cut where the first half's letters (as the OCR read them) run out
        want = len(norm_(''.join(tx[i] for i in A)))
        words, got, cut = b['source'].replace('\n', ' \n ').split(' '), 0, None
        for j, w in enumerate(words):
            got += len(norm_(w))
            if got >= want:
                cut = j + 1; break
        if not cut or cut >= len(words):
            out.append(b); continue
        texts = [' '.join(words[:cut]), ' '.join(words[cut:])]
        texts = ['\n'.join(x.strip() for x in t.replace(' \n ', '\n').split('\n') if x.strip()) for t in texts]
        for ix, src in zip((A, B), texts):
            nb = {k_: v for k_, v in b.items() if k_ not in LANGS}
            bx = box(ix)
            nb.update(box=bx, ai_box=bx, lines=[rl[i] for i in ix], read_lines=[rl[i] for i in ix], read_texts=[tx[i] for i in ix], source=src)
            out.append(nb)
        log(f'a block over two balloons split in two: {texts[0][:30]!r} / {texts[1][:30]!r}')
    return out


def read_cache_path(project, ch, pg):
    return os.path.join(proj_dir(project), '.capikoma', 'cache', 'read', ch, f'{pg}.json')


def read_windows(W, H):
    """The parts of a page the AI reads one at a time, as x ranges: a page as wide as a spread (wider than 1.2 x its
    height) by halves that overlap a little at the gutter, any other page whole."""
    if W <= 1.2 * H:
        return [(0, W)]
    ov = int(W * 0.04)
    return [(0, W // 2 + ov), (W // 2 - ov, W)]


def merge_window_blocks(parts):
    """The blocks read in each window, as one list: a block read twice (in both halves' overlap) is kept once, from
    the window where it sits further from the cut. parts = [(x0, x1, blocks with page-px boxes)]."""
    out = []
    W = max(x1 for _, x1, _ in parts)
    for x0, x1, blocks in parts:
        for b in blocks:
            bx0, by0, bx1, by1 = b['box']
            room = min(bx0 - x0 if x0 > 0 else 1e9, x1 - bx1 if x1 < W else 1e9)  # to the window's cut, not the page's edge
            twin = None
            for o in out:
                ox0, oy0, ox1, oy1 = o[1]['box']
                iw, ih = min(bx1, ox1) - max(bx0, ox0), min(by1, oy1) - max(by0, oy0)
                if iw > 0 and ih > 0 and iw * ih >= 0.3 * min((bx1 - bx0) * (by1 - by0), (ox1 - ox0) * (oy1 - oy0)):
                    twin = o; break
            if twin is None:
                out.append([room, b])
            elif room > twin[0]:
                twin[0], twin[1] = room, b
    return [b for _, b in out]


VISION_PROMPT = """This is one manga page. List every piece of lettering a scanlation team must replace: speech balloons, thoughts, narration boxes, titles, chapter headers, notes, signs, map labels, captions drawn over the art, and sound words written inside balloons. {sfx} A label or sign in the drawing is lettering (kind "free"): list it with its box. A name drawn as a big sign or logo (a character's or a place's name) stays as drawn: when such a sign mixes a name with words to translate ("ASTON MACHAN HERE"), the block is only those words, with their own box. Lettering printed on a drawn object that reads the same in any language (the title on a book's cover, a brand, a logo) and a printed page drawn as background (a dictionary entry, a newspaper, a page of a book) are part of the drawing: leave them out, unless a balloon or caption reads them aloud. Handwriting a character writes (a note, a letter, a diary page) is lettering. Balloons drawn over a sign are blocks of their own. The page number printed in a margin or corner (a lone number like "43") is not lettering: leave it out. A small balloon holding only punctuation ("...", "!", "?!") is a block of its own, its text as written. Every balloon is a block of its own, even one that only continues another's word or holds a single letter ("BRO..." / "...THER" / "...O..." in three balloons are three blocks).

For each block give its box (the lettering itself, in pixels of this image), what kind it is, the font role, and the original text exactly as written (its line breaks as \\n).{roles}{hint}"""

READ_TRANSLATE_PROMPT = """You translate the lettering of this manga page (attached) for a scanlation team, into {langs}.

{quality}

The page's texts in reading order (number, kind/role, original text):
{items}

For each number give its translations: capitals like the original lettering, correct punctuation (¡ ¿ in Spanish), and
line breaks (\\n) that make a balanced block for the balloon shape. Read the neighbouring texts before translating a
line: a sentence split over two balloons is translated as one, split in reading order; a word cut across balloons gives its Spanish parts in the order of the original word's parts (the balloon with "...THER" takes the part after "BRO..."'s), wherever the balloons sit. If the original is already
English, en keeps its meaning in the team's own words."""

# which model does each AI step (a Claude id, or or:<provider>/<model> through OpenRouter): measured on the bench of
# approved pages, 2026-10-29. The vision reading blocks the page (fast Opus); the translation runs beside the clean.
# Bench (5 approved pages): vision Sonnet = Opus on coverage and text (US$0.015 vs 0.06 fast); translation Gemini 4
# 9.13 vs Opus 9.03 by blind judges (a third of the price); check Sonnet 9-10/14 defects vs Opus 8-9 (half), Gemini 4
# only 6-7 with 9-10 false alarms; mask review Gemini 4 agrees with Opus on 4/5 pages (a third).
VISION_MODEL = os.environ.get('CAPIKOMA_VISION_MODEL', 'claude-sonnet-5-5')
TRANSLATE_MODEL = os.environ.get('CAPIKOMA_TRANSLATE_MODEL', 'or:google/gemini-4-argon')
CHECK_MODEL = os.environ.get('CAPIKOMA_CHECK_MODEL', 'claude-sonnet-5-5')
REVIEW_MODEL = os.environ.get('CAPIKOMA_REVIEW_MODEL', 'or:google/gemini-4-argon')
ECON_REVIEW_MODEL = os.environ.get('CAPIKOMA_ECON_REVIEW_MODEL', 'or:google/gemini-3.5-flash-lite')
# the font pick is the code's (deterministic: the same page gets the same fonts every time; the AI's pick among close
# candidates changed from run to run). CAPIKOMA_FONTS_MODEL=<model> brings back an AI pick among the code's three.
FONTS_MODEL = os.environ.get('CAPIKOMA_FONTS_MODEL', '')
# Opus reviews the cheap translation (only the texts to change come back: ~US$0.015 a page, beside Manga LaMa)
REVIEW_TRANSLATION_MODEL = os.environ.get('CAPIKOMA_REVIEW_TRANSLATION_MODEL', 'claude-opus-5-5')
# Económico's translator: DeepSeek Flash, US$0.003 a page against Gemini 4's 0.015 (blind judges 8.77 against 9.13)
ECON_TRANSLATE_MODEL = os.environ.get('CAPIKOMA_ECON_TRANSLATE_MODEL', 'deepseek-flash')
FALLBACK_MODEL = 'claude-opus-5-5'


def vision_schema():
    """READ_SCHEMA with no translations: what the mask needs."""
    return read_schema([])


def roles_hint(project):
    """The work's own lettering roles (what each role's tag is used for), for the reading to
    name each block's role as the team does (SBR letters its pants HAA as "thought"; read as "sound" they took the
    work's sound-in-balloon font)."""
    rows, seen = [], set()
    for t in work_tags(project) if project else []:
        if t.get('role') in seen:
            continue
        seen.add(t.get('role'))
        if t.get('usage'):
            rows.append(f"- {t['role']}: {t['usage']}" + (f" ({t['notes']})" if t.get('notes') else ''))
    return ('\nThe font role of a block is the one this work uses for that kind of lettering:\n' + '\n'.join(rows)) if rows else ''


# the reading translates too (one call: 6-7 s with Opus, where Sonnet's reading, Gemini's translation and Opus's review
# of it took 20 s a page on the page's critical path; read+ES judged 9.0 against 9.13 for the two steps, 2026-11-17).
# Blocks the code splits or joins after the reading (their original text changed) are translated by translate_blocks.
READ_TRANSLATES = os.environ.get('CAPIKOMA_READ_TRANSLATES', '1') != '0'
FEW_LEFT = 3  # texts the reading left untranslated that Opus translates alone, with no review call


def read_translates():
    """Whether the reading translates too: the scan's mode Rápido (Económico: Sonnet reads, Gemini translates, Opus
    reviews; ~12 s slower a page, half the AI's price)."""
    import prompts
    return READ_TRANSLATES and prompts.mode() != 'economico'
READ_TRANSLATE_MODEL = os.environ.get('CAPIKOMA_READ_TRANSLATE_MODEL', 'claude-opus-5-5')
VISION_TR_TAIL = """the original text exactly as written (its line breaks as \\n), and its translation into {langs}. Write translations in capitals like the original lettering, with correct punctuation (¡ ¿ in Spanish), and put line breaks (\\n) that make a balanced block for the balloon shape. Read the neighbouring texts before translating a line: a sentence split over two balloons is translated as one, split in reading order; a word cut across balloons gives its Spanish parts in the order of the original word's parts (the balloon with "...THER" takes the part after "BRO..."'s), wherever the balloons sit.

{quality}

The work's rules are given above (translation decisions, style per language, glossary: use these terms exactly)."""


def ai_vision(img_path, hint='', rl=None, project=None, langs=()):
    """The vision half of the reading: boxes, kind, role and original text, and with `langs` (READ_TRANSLATES) each
    block's translation into them in the same call. -> (blocks, usage)."""
    import llmcall, yaml
    prompt = VISION_PROMPT.format(sfx=sfx_rule(rl), roles=roles_hint(project), hint=hint)
    if langs and read_translates():
        head = 'and the original text exactly as written (its line breaks as \\n).'
        assert head in VISION_PROMPT
        prompt = VISION_PROMPT.replace(head, VISION_TR_TAIL).format(sfx=sfx_rule(rl), roles=roles_hint(project), hint=hint,
                                                                    langs=', '.join(LANG_NAMES[l] for l in langs), quality=translating_rules())
        rl_ = dict(rl or {})
        if isinstance(rl_.get('estilo'), dict):
            rl_['estilo'] = {l: v for l, v in rl_['estilo'].items() if l in langs}
        rules = READ_RULES + yaml.safe_dump({k: rl_[k] for k in ('obra', 'traduccion', 'estilo', 'glosario', 'voces') if k in rl_}, allow_unicode=True, sort_keys=False)[:40000]
        got, usage = llmcall.call(READ_TRANSLATE_MODEL, [img_path], prompt, read_schema(list(langs)), effort=os.environ.get('CAPIKOMA_AI_EFFORT', 'low'),
                                  fast=True, cached_prefix=rules)
        for b in got['blocks']:
            b['_tr_src'] = b.get('source') or ''
        return got['blocks'], usage
    got, usage = llmcall.call(VISION_MODEL, [img_path], prompt, vision_schema(),
                              effort=os.environ.get('CAPIKOMA_AI_EFFORT', 'low'), fast=True)
    return got['blocks'], usage


def keep_read_translations(blocks, langs):
    """The reading's own translations kept only on blocks whose original text is still the one it translated (a block
    the code split, joined or read again goes to translate_blocks), in the original's case. -> (kept, dropped)."""
    kept = dropped = 0
    for b in blocks:
        src = b.pop('_tr_src', None)
        if src is None:
            continue
        if src != (b.get('source') or ''):
            dropped += 1
            for l in langs:
                b.pop(l, None)
        else:
            kept += 1
            for l in langs:
                if b.get(l):
                    b[l] = match_case(b.get('source') or '', b[l])
    return kept, dropped


def opening_marks(blocks, log=print):
    """A Spanish question or exclamation with its closing mark and no opening one (p067's «...MUERES?»): its ¿ or ¡
    put where its sentence starts, past the leading dots. Only when no other text on the page opened one that closes
    here (a sentence split over balloons opens in the first and closes in the last)."""
    for op, cl in (('¿', '?'), ('¡', '!')):
        open_ = any(str(b.get('es') or '').count(op) > str(b.get('es') or '').count(cl) for b in blocks)
        # (a word split over balloons opened with its first syllable, p041's «¿LU...» / «...NA?»: its end is no restart)
        syl_ = any(re.fullmatch(r'[.…\s]*' + re.escape(op) + r'\w{1,3}[.…\s-]*', str(b.get('es') or '')) for b in blocks)
        for b in blocks:
            t = str(b.get('es') or '')
            if cl not in t or op in t:
                continue
            # (a stammered restart, dots and one word, asks on its own even inside a split question: the owner's
            # p067 «...¿MUE-RES?» after «¿POR QUÉ... NO...»)
            if open_ and (syl_ or not re.fullmatch(r'[.…\s]*\w+[' + re.escape(cl) + r']+', t)):
                continue
            # (the last sentence before the closing mark: after an earlier sentence's end, past dots and spaces)
            k = t.index(cl)
            head = t[:k]
            m = list(re.finditer(r'[.?!…](?=\s*\w)', head))
            st = m[-1].end() if m and not re.fullmatch(r'[.…\s]*', head[:m[-1].end()]) else 0
            st += len(re.match(r'[.…\s]*', head[st:]).group(0))
            if st >= k or not re.match(r'\w', head[st:]):
                continue
            b['es'] = t[:st] + op + t[st:]
            log(f'es: {op} put in {b["es"][:30]!r}')


def split_sound_marks(blocks, log=print):
    """A sound cut over two items opens its ¡ in the first and closes it in the second, the sound nearest it: that
    one's own ¡ goes (p041's ¡PL / ¡AF! for FL / UMP; the owner's ¡PL / AF!). Its nearest only: p022's ¡BL went
    with AM!, not with ¡CRUNCH! further on."""
    snd = [b for b in blocks if b.get('role') == 'sound' and b.get('es')]
    for b in snd:
        # (a sound kept as the raw's letters keeps the raw's marks too: none on p056's FSS / SSS, the owner's)
        src_, t_ = str(b.get('source') or ''), str(b['es'])
        if re.sub(r'\W', '', src_).upper() == re.sub(r'\W', '', t_).upper() and not re.search(r'[!¡?¿]', src_) and re.search(r'[!¡]', t_):
            b['es'] = re.sub(r'[!¡]', '', t_)
    for b in snd:
        # (a piece's dash at its ends is no letter: p048's ¡BA- / A / DU / M!; the owner's BA / A / DU / M)
        t_ = str(b['es'])
        if re.search(r'\w', t_) and re.search(r'^[-‐–]|[-‐–]$', t_.strip()):
            b['es'] = re.sub(r'^[-‐–]+|[-‐–]+$', '', t_.strip())
    for b in snd:
        # (a sound's marks at its ends only: two pieces joined read p056's ¡TO¡C!)
        t = str(b['es'])
        core = t.strip('¡!¿?')
        if '¡' in core or '!' in core:
            lead, tail = t[:len(t) - len(t.lstrip('¡¿'))], t[len(t.rstrip('!?')):]
            b['es'] = lead + core.replace('¡', '').replace('!', '') + tail
    mid = lambda b: ((b['box'][0] + b['box'][2]) / 2, (b['box'][1] + b['box'][3]) / 2)
    # (a sound in a chain of more pieces, some only a mark, p048's ¡BA / - / DUM / !: its pieces as they are; the
    # rule below made ¡BA! of its first and last)
    if any(re.fullmatch(r'[\W_]+', str(b['es'])) for b in snd):
        return
    # (two short pieces with no marks, p056's T / OC for TH / uMP: one sound, ¡TOC! whole in the bigger, as the owner's)
    # (not in a chain whose ends carry the marks, p048's ¡B / A / DU / M!)
    if len(snd) >= 2 and not any(re.search(r'[¡!]', str(x['es'])) for x in snd):
        for a in snd:
            ta = str(a['es'])
            if a.get('es') == '' or re.search(r'[¡!¿?]', ta) or not re.fullmatch(r'\w{1,2}', ta):
                continue
            rest_ = [b for b in snd if b is not a and b.get('es') and not re.search(r'[¡!¿?]', str(b['es'])) and re.fullmatch(r'\w{1,3}', str(b['es']))]
            if not rest_:
                continue
            ax, ay = mid(a)
            b = min(rest_, key=lambda o: (mid(o)[0] - ax) ** 2 + (mid(o)[1] - ay) ** 2)
            first, second = (a, b) if (mid(a)[1], mid(a)[0]) <= (mid(b)[1], mid(b)[0]) else (b, a)
            # (the raw's own order: the piece read first is the word's start; TH is read before uMP whatever their place)
            if str(first.get('source') or '').upper().startswith(('UMP', 'MP', 'P')) and not str(second.get('source') or '').upper().startswith(('UMP', 'MP', 'P')):
                first, second = second, first
            whole = str(first['es']) + str(second['es'])
            if len(whole) > 4:
                continue
            ux0, uy0 = min(a['box'][0], b['box'][0]), min(a['box'][1], b['box'][1])
            ux1, uy1 = max(a['box'][2], b['box'][2]), max(a['box'][3], b['box'][3])
            d_ = lambda p, q: float(np.hypot(mid(p)[0] - mid(q)[0], mid(p)[1] - mid(q)[1]))
            if any(c is not a and c is not b and ((ux0 <= mid(c)[0] <= ux1 and uy0 <= mid(c)[1] <= uy1) or d_(a, c) + d_(c, b) <= 1.3 * d_(a, b))
                   for c in blocks if c.get('role') == 'sound'):
                continue
            area = lambda o: (o['box'][2] - o['box'][0]) * (o['box'][3] - o['box'][1])
            big, small = (a, b) if area(a) >= area(b) else (b, a)
            big['es'], small['es'] = '¡' + whole + '!', ''
            big['whole_sound'] = True
            log(f"es: '¡{whole}!' whole in its bigger item (two pieces with no marks)")
            break
    for a in snd:
        ta = str(a['es'])
        if not (ta.startswith('¡') and '!' not in ta):
            continue
        # (among the sounds that close one: p056's ¡T went with FSS, the nearest, and ¡OC! kept its own ¡)
        others = [b for b in snd if b is not a and str(b['es']).endswith('!')]
        if not others:
            continue
        ax, ay = mid(a)
        b = min(others, key=lambda o: (mid(o)[0] - ax) ** 2 + (mid(o)[1] - ay) ** 2)
        tb = str(b['es'])
        if tb.startswith('¡') and tb.endswith('!'):
            b['es'] = tb[1:]
            log(f'es: ¡ left to {ta!r}: {b["es"]!r}')
        whole = ta + str(b['es'])
        # (a chain with pieces between them, p048's ¡B / A / DU / M!: its pieces stay as they are; whole it read ¡BM!)
        ux0, uy0 = min(a['box'][0], b['box'][0]), min(a['box'][1], b['box'][1])
        ux1, uy1 = max(a['box'][2], b['box'][2]), max(a['box'][3], b['box'][3])
        d_ = lambda p, q: float(np.hypot(mid(p)[0] - mid(q)[0], mid(p)[1] - mid(q)[1]))
        between = any(c is not a and c is not b and ((ux0 <= mid(c)[0] <= ux1 and uy0 <= mid(c)[1] <= uy1)
                                                     or d_(a, c) + d_(c, b) <= 1.3 * d_(a, b))
                      for c in blocks if c.get('role') == 'sound')
        if len(re.sub(r'[^\w]', '', whole)) <= 4 and not between:
            # (short, it goes whole in the bigger of its two items and the other is only cleaned: the owner's rule,
            # p056's ¡TOC! where the raw has TH / UMP; split it read ¡T / OC!)
            area = lambda o: (o['box'][2] - o['box'][0]) * (o['box'][3] - o['box'][1])
            big, small = (a, b) if area(a) >= area(b) else (b, a)
            big['es'], small['es'] = whole, ''
            big['whole_sound'] = True
            log(f'es: {whole!r} whole in its bigger item')


def roomier_twins(blocks, langs, log=print):
    """Balloons with the same original (p042's two «...O...», the end of BRO-THER-O-O) whose translations differ in
    length (NO and O, the end of HER-MA-NO-O): the longer one goes to the roomier balloon. Either way is as faithful,
    and the translator put NO in the narrow balloon at 24 px beside the big one's O at 57."""
    norm = lambda t: re.sub(r'\s+', ' ', str(t or '')).strip().upper()
    groups = {}
    for b in blocks:
        if b.get('kind') in ('bubble', 'thought') and b.get('source'):
            groups.setdefault(norm(b['source']), []).append(b)
    for src, bs in groups.items():
        if len(bs) < 2:
            continue
        for l in langs:
            ts = [b.get(l) for b in bs]
            if not all(ts) or len({norm(t) for t in ts}) < 2:
                continue
            room = sorted(bs, key=lambda b: -(b['box'][2] - b['box'][0]) * (b['box'][3] - b['box'][1]))
            long_ = sorted(ts, key=lambda t: -len(re.sub(r'[^\w]', '', t)))
            if [b.get(l) for b in room] != long_:
                for b, t in zip(room, long_):
                    b[l] = t
                log(f'{l}: twins of {src[:20]!r} given out by room: ' + ' / '.join(repr(t[:12]) for t in long_))


def translate_blocks(blocks, rl, langs, img_path, log=print):
    """The translation half: every block without its texts in `langs` translated in one call (the page image for
    context, the work's rules cached), by TRANSLATE_MODEL, else FALLBACK_MODEL. Fills the blocks. -> [usage]."""
    import llmcall, yaml
    todo = [b for b in blocks if b.get('source') and not all(b.get(l) for l in langs)]
    if not todo or not langs:
        return []
    order = reading_order([b['box'] for b in todo])
    items = '\n'.join(f"{n}: [{todo[i].get('kind')}/{todo[i].get('role')}] {todo[i]['source']!r}" for n, i in enumerate(order, 1))
    # the style rules of these languages only (Gemini stacked a Spanish HAA one letter per line, the English rule)
    rl_ = dict(rl)
    if isinstance(rl.get('estilo'), dict):
        rl_['estilo'] = {l: v for l, v in rl['estilo'].items() if l in langs}
    rules = READ_RULES + yaml.safe_dump({k: rl_[k] for k in ('obra', 'traduccion', 'estilo', 'glosario', 'voces') if k in rl_}, allow_unicode=True, sort_keys=False)[:40000]
    schema = {'type': 'object', 'additionalProperties': False, 'required': ['items'], 'properties': {'items': {'type': 'array', 'items': {
        'type': 'object', 'additionalProperties': False, 'required': ['n'] + list(langs),
        'properties': {'n': {'type': 'integer'}, **{l: {'type': 'string'} for l in langs}}}}}}
    prompt = READ_TRANSLATE_PROMPT.format(langs=', '.join(LANG_NAMES[l] for l in langs), quality=translating_rules(), items=items)
    usages = []
    # (a few texts left by a reading that translated the rest: Opus at once, its own review; Gemini's call and Opus's
    # review of it took 10 s for 2 texts)
    few = read_translates() and len(todo) <= FEW_LEFT and len(todo) < len([b for b in blocks if b.get('source')])
    import prompts
    econ = prompts.mode() == 'economico'
    first = READ_TRANSLATE_MODEL if few else (ECON_TRANSLATE_MODEL if econ else TRANSLATE_MODEL)
    for model in dict.fromkeys([first, FALLBACK_MODEL] if not few else [first]):
        try:
            got, usage = llmcall.call(model, [img_path], prompt, schema, effort='low', fast=few, cached_prefix=rules, max_tokens=8000)
            usages.append(usage)
            by = {int(x['n']): x for x in got.get('items', [])}
            for n, i in enumerate(order, 1):
                for l in langs:
                    if by.get(n, {}).get(l):
                        todo[i][l] = by[n][l]
            log(f'translated {len(by)} of {len(todo)} texts ({model})')
            if len(by) >= len(todo):
                break
        except Exception as e:  # noqa: BLE001
            log(f'translation with {model} failed ({e})')
    for n, i in enumerate(order, 1):
        for l in langs:
            todo[i][l] = match_case(todo[i].get('source') or '', todo[i].get(l) or '')
    # (Económico: Opus reviews only what the program flags, a negation lost or two originals read the same: most pages
    # pay no review)
    if REVIEW_TRANSLATION_MODEL and REVIEW_TRANSLATION_MODEL != TRANSLATE_MODEL and not few and (not econ or translation_suspects([todo[i] for i in order], langs)):
        usages += review_translations(todo, order, langs, rules, img_path, log)
    return usages


def review_translations(todo, order, langs, rules, img_path, log=print, model=None):
    """A second pair of eyes (REVIEW_TRANSLATION_MODEL, Opus): the page, the originals and the translations; it
    answers only the texts to change (a misspelt word, a wrong meaning, a line left in English, a broken name,
    letters stacked one per line). Changes the blocks in place. -> [usage]."""
    import llmcall
    REVIEW_TRANSLATION_MODEL_ = model or REVIEW_TRANSLATION_MODEL
    usage = None
    listing = '\n'.join(f"{n}: [{todo[i].get('kind')}/{todo[i].get('role')}] {todo[i]['source']!r}\n" +
                        '\n'.join(f"   {l}: {todo[i].get(l, '')!r}" for l in langs) for n, i in enumerate(order, 1))
    sus = translation_suspects([todo[i] for i in order], langs)
    if sus:
        listing += '\n\nA program flagged these: look at each closely and fix it unless it is right as it is:\n' + '\n'.join(sus)
    rschema = {'type': 'object', 'additionalProperties': False, 'required': ['fixes'], 'properties': {'fixes': {'type': 'array', 'items': {
        'type': 'object', 'additionalProperties': False, 'required': ['n', 'lang', 'text', 'why'],
        'properties': {'n': {'type': 'integer'}, 'lang': {'type': 'string', 'enum': list(langs)},
                       'text': {'type': 'string'}, 'why': {'type': 'string'}}}}}}
    trace(stage='translate', state='review', total=len(order))
    try:
        got, usage = llmcall.call(REVIEW_TRANSLATION_MODEL_, [img_path], TRANSLATION_REVIEW_PROMPT.format(quality=translating_rules(), items=listing),
                                  rschema, effort='low', cached_prefix=rules, max_tokens=4000)

        fixed = []
        for fx in got.get('fixes', []):
            n = int(fx.get('n', 0))
            if 1 <= n <= len(order) and fx.get('lang') in langs and (fx.get('text') or '').strip():
                i = order[n - 1]
                new_ = match_case(todo[i].get('source') or '', fx['text'])
                if new_.split() == (todo[i].get(fx['lang']) or '').split():
                    continue  # the same text ("no change needed" listed anyway)
                todo[i][fx['lang']] = new_
                fixed.append(f"{n}/{fx['lang']}: {fx.get('why', '')[:60]}")
        log(f'translation reviewed ({REVIEW_TRANSLATION_MODEL_}): {len(fixed)} fixed' + (f' {fixed}' if fixed else ''))
        trace(stage='translate', state='reviewed', fixed=len(fixed))
    except Exception as e:  # noqa: BLE001
        log(f'translation review skipped ({e})')
    return [usage] if usage else []


NEG_SRC = re.compile(r"\b(NO|NOT|NEVER|NOTHING|NOBODY|NONE|NO ONE|NOWHERE|NEITHER|NOR|WITHOUT)\b|N'T\b", re.I)
NEG_TR = {'es': re.compile(r"\b(NO|NUNCA|NADA|NADIE|NI|JAMÁS|TAMPOCO|NINGÚN|NINGUNO|NINGUNA|IMPOSIBLE|SIN)\b", re.I),
          'pt': re.compile(r"\b(NÃO|NUNCA|NADA|NINGUÉM|NEM|JAMAIS|TAMPOUCO|NENHUM|NENHUMA|IMPOSSÍVEL|SEM)\b", re.I),
          'en': NEG_SRC}


def translation_suspects(blocks, langs):
    """Translations a program can tell are likely wrong, for the review to look at (numbers in the given order): a
    negation the original doesn't have, or lost (a cut-off "IT..." came back as "NO..."), and two different
    originals translated the same."""
    out = []
    norm = lambda t: re.sub(r'[^0-9A-ZÀ-Ý]', '', (t or '').upper())
    for l in langs:
        neg = NEG_TR.get(l)
        seen = {}
        for n, b in enumerate(blocks, 1):
            src, tr = b.get('source') or '', b.get(l) or ''
            if not src or not tr:
                continue
            if neg is not None and bool(NEG_SRC.search(src)) != bool(neg.search(tr)):
                out.append(f'{n}/{l}: the original {"has" if NEG_SRC.search(src) else "has no"} negation, the translation {"has none" if NEG_SRC.search(src) else "has one"}')
            if b.get('role') == 'sound' and norm(tr) == norm(src) and len(norm(src)) >= 3 and re.search(r'[AEIOU].*[^AEIOUH]', norm(src)):
                out.append(f'{n}/{l}: a sound word left as the original: translate it unless it reads the same in this language')
            k = norm(tr)
            if k and k in seen and norm(blocks[seen[k] - 1].get('source')) != norm(src):
                out.append(f'{n}/{l}: reads the same as {seen[k]}/{l} though their originals differ')
            seen.setdefault(k, n)
    return out


def match_case(source, text):
    """A translation in capitals when its original is lettered in capitals (a stray lowercase word, "ANotajara",
    otherwise reaches the page); left as it is when the original is in lowercase (captions, notes)."""
    letters = [ch for ch in source if ch.isalpha()]
    if letters and sum(ch.isupper() for ch in letters) >= 0.8 * len(letters):
        return text.upper()
    return text


TRANSLATION_REVIEW_PROMPT = """You review a scanlation team's translation of this manga page (attached), as its senior editor.
For each text: its number, kind/role and original, then the translation(s).

{items}

{quality}

List only the texts that must change, with the corrected text: a misspelt or invented word, a wrong meaning in this
scene, a line that is not translated, words left out or added, the glossary or the work's rules not followed, wrong
¡ ¿ or accents. Keep the line breaks (\\n) style. A translation that is fine, even if you would word it otherwise,
is not listed. Also fix the layout of a text: line breaks that leave one letter per line, or a rule meant for
another language applied to this one. No changes: an empty list."""


_PENDING = {}


def save_read(cp, raw, blocks):
    makedirs_for(cp)
    tmp = cp + f'.{os.getpid()}.tmp'
    json.dump({'raw_mtime': os.path.getmtime(raw), 'blocks': blocks}, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False)
    os.replace(tmp, cp); chown(cp)


def wait_translations(project, ch, pg):
    """The reading's translation, started in the background by read_page(background=True), waited for and the
    reading kept."""
    th = _PENDING.get(read_cache_path(project, ch, pg))
    if th is not None:
        th.join()  # (more than one step may wait for it: joining twice is fine)


def join_split_balloons(blocks, gray):
    """Blocks the reading made of one balloon's lines ("HE'S BEEN" / "RUNNING."): one above the other, overlapping
    sideways, close, and inside the same balloon of the raw. Joined in reading order (texts by a line break)."""
    out = []
    for b in sorted(blocks, key=lambda b: b['box'][1]):
        joined = False
        for o in out:
            x0, y0, x1, y1 = b['box']; a0, b0, a1, b1 = o['box']
            lh = min(y1 - y0, b1 - b0)
            side = min(x1, a1) - max(x0, a0)
            if side <= 0.3 * min(x1 - x0, a1 - a0) or y0 - b1 > 0.8 * lh or y0 < b0:
                continue
            ro = region_for_box(gray, o['box']); rb = region_for_box(gray, b['box'])
            if ro is None or rb is None or bbox_of(ro) != bbox_of(rb):
                continue
            o['box'] = [min(a0, x0), b0, max(a1, x1), max(b1, y1)]
            for k in ('source', *LANGS):
                if o.get(k) or b.get(k):
                    o[k] = '\n'.join(t for t in (o.get(k), b.get(k)) if t)
            joined = True
            break
        if not joined:
            out.append(b)
    return out


def drop_duplicates(blocks):
    """A block read twice (the same text, boxes overlapping by most of the smaller): kept once."""
    out = []
    for b in sorted(blocks, key=lambda b: -(b['box'][2] - b['box'][0]) * (b['box'][3] - b['box'][1])):
        x0, y0, x1, y1 = b['box']
        dup = False
        for o in out:
            ix = min(x1, o['box'][2]) - max(x0, o['box'][0]); iy = min(y1, o['box'][3]) - max(y0, o['box'][1])
            small = min((x1 - x0) * (y1 - y0), (o['box'][2] - o['box'][0]) * (o['box'][3] - o['box'][1]))
            if ix > 0 and iy > 0 and ix * iy >= 0.25 * small and \
                    re.sub(r'\W', '', (b.get('source') or '').upper()) == re.sub(r'\W', '', (o.get('source') or '').upper()):
                # the same text read twice with two boxes (one per half of its balloon): one block, both boxes
                o['box'] = [min(o['box'][0], x0), min(o['box'][1], y0), max(o['box'][2], x1), max(o['box'][3], y1)]
                dup = True; break
        if not dup:
            out.append(b)
    return out


def drop_page_numbers(blocks, shape, log=print):
    """The page number printed in a margin (a lone number of 1-3 digits within 8 % of an edge of the page) left out
    of a reading: the prompt says so, and still a "96" was read and lettered over the raw's own."""
    H, W = shape[:2]
    out = []
    for b in blocks:
        bx = b.get('box') or [0, 0, 0, 0]
        cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
        edge = min(cy, H - cy) < 0.08 * H or min(cx, W - cx) < 0.08 * W
        if re.fullmatch(r'\d{1,3}', str(b.get('source') or '').strip()) and edge and not b.get('in_balloon') and b.get('kind') not in BALLOON_KINDS:
            log(f"page number {b['source'].strip()!r} left out of the reading")
            continue
        out.append(b)
    return out


def read_page(project, ch, pg, raw, raw_img, rl, work, log=print, background=False):
    """The AI's one reading of the page (every piece of lettering: box in raw px, role, kind, its text in each
    language). Kept for the raw it was made from, so going on later (clean today, texts tomorrow) costs nothing
    and numbers the fragments the same."""
    cp = read_cache_path(project, ch, pg)
    try:
        d = json.load(open(cp, encoding='utf-8'))
        if d.get('raw_mtime') == os.path.getmtime(raw):
            log(f'AI reading reused ({len(d["blocks"])} blocks)')
            roomier_twins(d['blocks'], LANGS, log)
            opening_marks(d['blocks'], log)
            split_sound_marks(d['blocks'], log)
            return d['blocks']  # (as saved: its numbers are the page's fragments already)
    except Exception:
        pass
    import yaml
    H0, W0 = raw_img.shape[:2]
    ctx = yaml.safe_dump({k: rl[k] for k in ('obra', 'traduccion', 'estilo', 'glosario', 'voces') if k in rl}, allow_unicode=True, sort_keys=False)[:40000]
    # Latin lettering: the OCR's lines go with the reading (and set the boxes after it)
    lines = ocr_lines(project, ch, pg, raw, rl, log)
    parts = []
    # a two-page spread is read by halves: at the size of one page its boxes are as precise as a single page's
    # (read whole, shrunk to the model's size, they came hundreds of px off and erased the wrong places)
    for k, (x0, x1) in enumerate(read_windows(W0, H0)):
        part = raw_img[:, x0:x1]
        f = min(1.0, 1568 / max(H0, x1 - x0)); small = cv2.resize(part, (int((x1 - x0) * f), int(H0 * f)), interpolation=cv2.INTER_AREA) if f < 1 else part
        sp = os.path.join(work, f'read{k}.png'); cv2.imwrite(sp, small)
        mine = [{**l, 'box': [l['box'][0] - x0, l['box'][1], l['box'][2] - x0, l['box'][3]]} for l in lines if x0 <= (l['box'][0] + l['box'][2]) / 2 < x1]
        got, usage = ai_vision(sp, OCR_HINT.format(lines=ocr.prompt_lines(mine, f)) if mine else '', rl, project,
                               langs=work_langs(rl, (rl.get('obra') or {}).get('idioma_base') or 'es'))
        log(f'AI read {len(got)} blocks ({usage})' + (f' in x {x0}-{x1}' if (x0, x1) != (0, W0) else ''))
        log_spend(project, ch, pg, usage, 'auto')
        for b in got:
            b['box'] = [int(round(v / f)) + (x0 if j % 2 == 0 else 0) for j, v in enumerate(b['box'][:4])]
        parts.append((x0, x1, got))
    blocks = merge_window_blocks(parts)
    blocks = drop_duplicates(blocks)
    blocks = join_split_balloons(blocks, cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY))
    blocks = drop_page_numbers(blocks, raw_img.shape, log)
    if lines:
        snap_to_lines(blocks, lines, log)
        blocks = split_across_balloons(blocks, cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY), log)
        blocks = split_side_by_side(blocks, log)
        # what only one of the two saw is looked at again: lines the reading missed, and blocks of the reading with no
        # OCR line at all (stylised lettering, or nothing: a "HAH" invented between two balloons)
        for b in blocks:
            if not b.get('lines') and not b.get('ocr_only'):
                b['unconfirmed'] = True
        for bx in unread_balloons(raw_img, [b['box'] for b in blocks]):
            blocks.append({'box': bx, 'kind': 'bubble', 'role': 'dialogue', 'source': '', 'ocr_only': True, 'in_balloon': True})
        missed = [b for b in blocks if b.get('ocr_only') or b.get('unconfirmed')]
        if missed:
            # a second look, only at what the reading missed: read and translated, so nothing is left empty
            try:
                got, usage = ai_read_missed(raw_img, missed, None, [], work, latin=latin_raw(rl))
                log_spend(project, ch, pg, usage, 'auto')
                for b, g in zip(missed, got):
                    if g and g.get('replace') is False and b.get('unconfirmed') and b.get('role') == 'sound' and re.search(r'\w', str(b.get('source') or '')):
                        # (a sound the reading named, the second look called art: p041's FL stayed in English; the
                        # owner's rule, every sound effect translated)
                        pass
                    elif g and g.get('replace') is False:
                        b['drop'] = True  # part of the art (a name drawn as a sign): not erased
                    elif g and b.get('unconfirmed'):
                        # the reading's own block, confirmed: its text stays, its box as found again (the first one
                        # can be off by a balloon)
                        if g.get('box'):
                            b['box'] = g['box']
                    elif g:
                        b.update({k: v for k, v in g.items() if k in ('kind', 'role', 'source', *LANGS) and v})
                        b.pop('ocr_only', None)
                        if b.pop('in_balloon', None):
                            b['kind'] = 'sound_in_bubble' if b.get('kind') in ('free', 'sound_in_bubble') else 'bubble'  # found in a balloon
                    b.pop('unconfirmed', None)
                copied = copied_reads(blocks, missed)
                copied = split_read_chain(blocks, copied, log)
                joined_ = 0
                for b in copied:
                    b['drop'] = True
                    # lines the OCR read there are that block's own lines the reading's box cut short (an 8-line
                    # caption read as 4): they join it and are erased with it; with no OCR line, it was the art
                    host = next((h for h in blocks if h is not b and not h.get('drop') and h.get('source')
                                 and re.sub(r'[^0-9A-Z]', '', h['source'].upper()) == re.sub(r'[^0-9A-Z]', '', (b.get('source') or '').upper())), None) \
                        or inside_reader(b, blocks, {id(m) for m in missed})
                    # (and only lines whose words are in its text: a dictionary drawn beside a balloon is read by the
                    # OCR too, and is not the balloon's)
                    rt_ = b.get('read_texts') or [b.get('ocr_text') or ''] * len(b.get('lines') or [])
                    if host is not None and b.get('lines') and b.get('ocr_src') is not None:
                        rt_ = b['ocr_src']
                    if host is not None and b.get('lines') and all(line_in_text(t_, host['source']) for t_ in rt_ if t_):
                        host['lines'] = (host.get('lines') or []) + b['lines']
                        host['box'] = ocr.union(host['lines'] + [host['box']])
                        if b.get('quads') or host.get('quads'):
                            host['quads'] = (host.get('quads') or [None] * (len(host['lines']) - len(b['lines']))) + (b.get('quads') or [None] * len(b['lines']))
                        joined_ += 1
                if copied:
                    log(f'missed lettering: {len(copied)} read as the text of another block: {joined_} joined to it (its lines), the rest not erased')
                blocks[:] = [b for b in blocks if not b.get('drop')]
                # (the OCR's line of a page number dropped above came back as a block of its own: out again)
                blocks[:] = drop_page_numbers(blocks, raw_img.shape, log)
                log(f'missed lettering read: {sum(1 for g in got if g and g.get("replace") is not False)} of {len(missed)}'
                    f' ({sum(1 for g in got if g and g.get("replace") is False)} left as art)')
            except Exception as e:  # noqa: BLE001
                log(f'missed lettering not read ({e}): left for the person')
    langs_ = work_langs(rl, (rl.get('obra') or {}).get('idioma_base') or 'es')
    kept_, dropped_ = keep_read_translations(blocks, langs_)
    if kept_ or dropped_:
        log(f'translated with the reading: {kept_} kept, {dropped_} changed after it (translated apart)')
    tr_img = os.path.join(work, 'read0.png')
    # the translation's own copy of the page picture: a run that ends before the texts (Máscara, Limpieza) clears the
    # work folder while the translation still runs beside it, and its review lost the picture ("review skipped")
    import shutil, tempfile
    fd, img_ = tempfile.mkstemp(suffix='.png'); os.close(fd)
    try:
        shutil.copyfile(tr_img, img_)
    except OSError:
        os.unlink(img_); img_ = tr_img

    def _translate():
        todo = [b for b in blocks if b.get('source') and not all(b.get(l) for l in langs_)]
        if todo:
            trace(stage='translate', state='start', langs=langs_, total=len(todo))
        try:
            for u in translate_blocks(blocks, rl, langs_, img_, log):
                log_spend(project, ch, pg, u, 'translate-read')
            # (a translation that copied the raw's line-end hyphen, BLESS-ED → «BENDI- / DO», a word that isn't one:
            # translated again with the raw's word whole, BLESSED; the rule alone, DeepSeek kept doing it)
            hy_ = [b for b in blocks if re.search(r'\w-\n\w', str(b.get('source') or ''))
                   and any(re.search(r'\w-\s*\n\s*\w', str(b.get(l) or '')) for l in langs_)]
            if hy_:
                kept_ = [(b, b['source']) for b in hy_]
                for b in hy_:
                    b['source'] = re.sub(r'(\w)-\n(\w)', r'\1\2', b['source'])
                    for l in langs_:
                        b.pop(l, None)
                try:
                    for u in translate_blocks(blocks, rl, langs_, img_, log):
                        log_spend(project, ch, pg, u, 'translate-read')
                finally:
                    for b, src_ in kept_:
                        b['source'] = src_
                log(f'{len(hy_)} text(s) with a word cut by a hyphen translated again whole')
        finally:
            if img_ != tr_img:
                os.unlink(img_)
        roomier_twins(blocks, langs_, log)
        opening_marks(blocks, log)
        split_sound_marks(blocks, log)
        save_read(cp, raw, blocks)
        if todo:
            # each text in every language, by its number in reading order (the reading's trace numbers them so)
            order_ = reading_order([b['box'] for b in blocks])
            trace(stage='translate', state='done', langs=langs_,
                  texts=[{'n': n, **{l: (blocks[i].get(l) or '')[:300] for l in langs_}} for n, i in enumerate(order_, 1)])
    if background:
        import threading
        th = threading.Thread(target=_translate); th.start()
        _PENDING[cp] = th
    else:
        _translate()
    return blocks


def lettering_masks(img, boxes, s):
    """Each block's lettering, found by code (no AI): the balloon or box its AI box sits in (the white region
    around it) and every dark mark that region encloses, so letters the AI box missed are taken too; marks shared
    by several blocks of one balloon go to the nearest. A block on the art (no closed white region) keeps the ink
    of its box. `boxes` in PSD px. -> one page-size mask per block (or None)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    white = (g > 190).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(white, connectivity=4)
    owner = []
    for (x0, y0, x1, y1) in boxes:
        sub = lab[max(0, y0):y1, max(0, x0):x1]; v = sub[sub > 0]
        L = int(np.bincount(v).argmax()) if len(v) else 0
        if L:
            bx, by, bw, bh, area = st[L]
            # the page's own background, or a region smaller than the text itself: not a balloon
            if area > 0.2 * H * W or bw < (x1 - x0) * 0.8 or bh < (y1 - y0) * 0.8 or bx == 0 or by == 0 or bx + bw >= W or by + bh >= H:
                L = 0
            else:
                # a balloon or a box fills most of its frame (with its letters); a white face, a shirt, a sky
                # between lines doesn't: those keep only the ink of the AI's box
                reg = (lab[by:by + bh, bx:bx + bw] == L).astype(np.uint8)
                inv = np.pad(1 - reg, 1, constant_values=1)
                cv2.floodFill(inv, np.zeros((bh + 4, bw + 4), np.uint8), (0, 0), 2)
                if (inv[1:-1, 1:-1] != 2).sum() < 0.55 * bw * bh:
                    L = 0
        owner.append(L)
    out = [None] * len(boxes)
    for L in set(owner) - {0}:
        bx, by, bw, bh, _ = st[L]
        reg = (lab[by:by + bh, bx:bx + bw] == L).astype(np.uint8)
        inv = np.pad(1 - reg, 1, constant_values=1)
        cv2.floodFill(inv, np.zeros((bh + 4, bw + 4), np.uint8), (0, 0), 2)
        holes = (inv[1:-1, 1:-1] == 1).astype(np.uint8)
        m, hl, hs, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
        mine = [k for k, o in enumerate(owner) if o == L]
        # the letters' usual height here: a mark much taller, or a long line, is a balloon outline or the drawing.
        # Measured on the marks inside the AI's boxes: a region that takes in a light screentone has thousands of
        # dots as holes, and those set the "letter" height to a dot's (every real letter was then left as art)
        def in_boxes(i):
            cx, cy = bx + hs[i, 0] + hs[i, 2] / 2, by + hs[i, 1] + hs[i, 3] / 2
            return any(boxes[k][0] <= cx <= boxes[k][2] and boxes[k][1] <= cy <= boxes[k][3] for k in mine)
        sized = [i for i in range(1, m) if hs[i, 4] >= 6 * s * s]
        hts = sorted(int(hs[i, 3]) for i in sized if in_boxes(i))
        if len(hts) < 3:
            hts = sorted(int(hs[i, 3]) for i in sized)
        # (and dots never set it: p041's «... / O / ...» balloon had six dots and one O, the letter height came out a
        # dot's and the O was left as art)
        if hts:
            big_ = [h for h in hts if h > 0.45 * hts[-1]]
            hts = big_ or hts
        med = hts[(len(hts) * 3) // 4] if hts else 0  # the letters' height (dots and commas pull a median down)
        for i in range(1, m):
            hx, hy, hw, hh, _ = hs[i]
            if hh > 0.45 * bh or hw > 0.9 * bw:
                continue  # art inside the balloon, not a letter
            if med and (hh > 2.6 * med or hw > 8 * med):
                continue
            cx, cy = bx + hx + hw / 2, by + hy + hh / 2
            # far from every AI box of this balloon (more than half its size away): not this text
            if min(max(boxes[k][0] - cx, 0, cx - boxes[k][2]) / max(1, boxes[k][2] - boxes[k][0]) + max(boxes[k][1] - cy, 0, cy - boxes[k][3]) / max(1, boxes[k][3] - boxes[k][1]) for k in mine) > 0.5:
                continue
            def dist(k):
                x0, y0, x1, y1 = boxes[k]
                return max(x0 - cx, 0, cx - x1) + max(y0 - cy, 0, cy - y1)
            k = min(mine, key=dist)
            if out[k] is None:
                out[k] = np.zeros((H, W), np.uint8)
            out[k][by:by + bh, bx:bx + bw][hl == i] = 1
    for k, msk in enumerate(out):
        if msk is not None:
            out[k] = cv2.dilate(msk, np.ones((2 * s + 1, 2 * s + 1), np.uint8))
    return out


REVIEW_SCHEMA = {'type': 'object', 'properties': {'keep': {'type': 'array', 'items': {'type': 'string'}}, 'notes': {'type': 'string'}},
                 'required': ['keep'], 'additionalProperties': False}
REVIEW_PROMPT = '''A program is about to erase the lettering of this manga page so it can be replaced by a translation.
Pale red: plain text it will erase. Strong red inside an orange frame, with a yellow tag (3b = fragment 3, piece b): the
pieces it is unsure about. Some of those may be the drawing: eyes, ears, mouths, cheek or sweat marks, hair, fingers,
folds, speed or panel lines, balloon outlines or tails, small objects. Those must be kept. Pieces that are letters or
punctuation of the texts below (dialogue, captions, sound effects listed) must be erased, even when apart from the rest.
A piece that takes more than the letters (a filled area, a block of background, a logo or emblem drawn into the art) must
be kept too: it is better to leave a text than to erase the drawing.

Texts by fragment:
{texts}

Look at each tagged piece and list the labels of those that are NOT lettering and must be kept (an empty list when
all of them are lettering).'''


def passing_lines(gray, box, s, rows=()):
    """Dark strokes around a block (box in page px) that run far beyond it: panel borders, balloon outlines, the
    drawing's long lines. A page-size uint8 0/1 mask of them (grown by a raw px), to be kept out of the block's
    erase mask. Letters are pieces about the block's size; these reach out of a window twice as large."""
    H, W = gray.shape
    x0, y0, x1, y1 = [int(v) for v in box]
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    X0, Y0, X1, Y1 = max(0, x0 - bw), max(0, y0 - bh), min(W, x1 + bw), min(H, y1 + bh)
    out = np.zeros((H, W), np.uint8)
    win = (gray[Y0:Y1, X0:X1] < 100).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(win, connectivity=8)
    far = np.zeros(n, bool)
    for k in range(1, n):
        cx, cy, cw, chh, _ = st[k]
        # longer than the block in a direction and reaching the window's edge: it goes on past the text
        edge = cx == 0 or cy == 0 or cx + cw >= X1 - X0 or cy + chh >= Y1 - Y0
        far[k] = edge and (chh > 1.5 * bh or cw > 1.5 * bw)
        # a thin horizontal stroke along one of the text's own lines is lettering (dashes), not a border
        if far[k] and chh < 0.6 * bh and any(r[1] <= Y0 + cy + chh / 2 <= r[3] and chh <= (r[3] - r[1]) for r in rows):
            far[k] = False
    if far.any():
        out[Y0:Y1, X0:X1] = cv2.dilate(far[lab].astype(np.uint8), np.ones((2 * s + 1, 2 * s + 1), np.uint8))
    # straight rules (panel borders) the letters touch: one piece with them, so not told apart above (the border under
    # "Shut" was erased with it). Straight runs longer than the block, found by opening with a long thin line
    dark = (gray[Y0:Y1, X0:X1] < 120).astype(np.uint8)
    lh, lv = max(15, int(0.3 * bw)), max(15, int(0.3 * bh))
    rule = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (lh, 1))) | \
        cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, lv)))
    if rule.any():
        # only runs that go on out of the window (or to the page's edge): a letter's long stroke stays inside
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats(rule, connectivity=8)
        ww, wh = X1 - X0, Y1 - Y0
        tol = max(4, int(0.03 * max(ww, wh)))  # (a scan's edge is a little lighter: the rule stops a few px short)
        keep2 = [k for k in range(1, n2) if st2[k, 0] <= tol or st2[k, 1] <= tol or st2[k, 0] + st2[k, 2] >= ww - tol or st2[k, 1] + st2[k, 3] >= wh - tol]
        rule = np.isin(lab2, keep2).astype(np.uint8)
        # (a thin stroke along one of the text's own lines is lettering: dashes, a rule of the caption)
        for r in rows:
            ry0, ry1 = max(0, int(r[1]) - Y0), max(0, int(r[3]) - Y0)
            band = rule[ry0:ry1]
            if band.size and band.sum(1).max() < (X1 - X0):
                band[:] = 0
        out[Y0:Y1, X0:X1] |= cv2.dilate(rule, np.ones((2 * s + 1, 2 * s + 1), np.uint8))
    return out


def _rule_gaps(gray, ink, s):
    """rule_bridges along the rows of a window (`gray`, `ink` its letters, both cut to it): straight dark rules
    (thin, long, reaching the window's side) broken where the letters are, each gap as (rows y0, y1, the last whole
    column before it, the first after it)."""
    hh, ww = gray.shape
    dark = (gray < 120).astype(np.uint8)
    rule = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15 * s, ww // 10), 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(rule, connectivity=8)
    tol = max(4, int(0.03 * ww))
    pieces = [k for k in range(1, n) if st[k, 3] <= 12 * s and (st[k, 0] <= tol or st[k, 0] + st[k, 2] >= ww - tol)]
    near = cv2.dilate((ink > 0).astype(np.uint8), np.ones((5 * s, 5 * s), np.uint8)) > 0
    out = []
    for a in pieces:
        for b in pieces:
            ax0, ay, aw, ah = st[a, :4]; bx0, by, bw, bh = st[b, :4]
            if ax0 + aw >= bx0 or abs((ay + ah / 2) - (by + bh / 2)) > 1.5 * s or min(ay + ah, by + bh) - max(ay, by) < 0.5 * min(ah, bh):
                continue
            # (the next piece along: not one further on)
            if any(k not in (a, b) and st[k, 0] >= ax0 + aw and st[k, 0] + st[k, 2] <= bx0 and abs(st[k, 1] - ay) <= 2 * s for k in pieces):
                continue
            y0, y1 = max(0, min(ay, by) - s), min(hh, max(ay + ah, by + bh) + s)
            thick = int(np.median(dark[y0:y1, ax0:ax0 + aw].sum(0)))
            whole = lambda x: thick <= int(dark[y0:y1, x].sum()) <= thick + s  # noqa: E731 (a rim cutting it: thinner)
            ca = ax0 + aw - 1
            while ca > ax0 and not all(whole(x) for x in range(max(ax0, ca - 2), ca + 1)):
                ca -= 1
            cb = bx0
            while cb < bx0 + bw - 1 and not all(whole(x) for x in range(cb, min(bx0 + bw, cb + 3))):
                cb += 1
            if cb - ca < 2 or cb - ca > 0.6 * ww:
                continue
            # a gap the letters made (they cover most of it), not one the page draws (a balloon over the border)
            if near[y0:y1, ca + 1:cb].any(0).mean() < 0.6:
                continue
            out.append((y0, y1, ca, cb))
    return out


def rule_bridges(img, ink, box, s=1):
    """The straight rules (panel borders, a sign's edge) the letters in `ink` cut, drawn on across them as they run
    on both sides: a letter touching a border ("Shut" on SBR's panel, its white rim cutting the line) was filled
    with the border's piece, and the border stayed broken where the letter had been. Each gap is drawn with the
    rule's own cross-section from its two ends, blended. `box` (page px x0, y0, x1, y1): the letters' block; the
    rules are looked for in a window three times as large. -> (page 0/1 mask of the drawn pixels, the image with
    them drawn)."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    X0, Y0, X1, Y1 = max(0, x0 - bw), max(0, y0 - bh), min(W, x1 + bw), min(H, y1 + bh)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    out, mask = img.copy(), np.zeros((H, W), np.uint8)
    for flip in (False, True):
        g, k, o, m = gray[Y0:Y1, X0:X1], ink[Y0:Y1, X0:X1], out[Y0:Y1, X0:X1], mask[Y0:Y1, X0:X1]
        if flip:
            g, k, o, m = g.T, k.T, o.swapaxes(0, 1), m.T
        for ya, yb, ca, cb in _rule_gaps(g, k, s):
            pa, pb = o[ya:yb, ca].astype(np.float32), o[ya:yb, cb].astype(np.float32)
            for x in range(ca + 1, cb):
                t = (x - ca) / (cb - ca)
                o[ya:yb, x] = np.clip(pa * (1 - t) + pb * t + .5, 0, 255).astype(np.uint8)
                m[ya:yb, x] = 1
    return mask, out


def line_rules(gray, lines):
    """Rules drawn as part of a line of lettering ("——September 25, 1890——"): thin dark horizontal strokes at a
    line's middle that touch its box, however far they run (they were left and Manga LaMa drew them on across the
    page). uint8 0/1 page mask (grown a little)."""
    H, W = gray.shape
    out = np.zeros((H, W), np.uint8)
    for x0, y0, x1, y1 in lines:
        h = max(4, y1 - y0)
        Y0, Y1 = max(0, y0), min(H, y1)
        X0, X1 = max(0, x0 - 6 * h), min(W, x1 + 6 * h)
        band = (gray[Y0:Y1, X0:X1] < 100).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(band, connectivity=8)
        for k in range(1, n):
            bx, by, bw, bh, _ = st[k]
            if bh <= 0.35 * h and bw >= 1.2 * h and abs((by + bh / 2) - h / 2) <= 0.3 * h and X0 + bx <= x1 + h and X0 + bx + bw >= x0 - h:
                out[Y0:Y1, X0:X1][lab == k] = 1
    if out.any():
        out = cv2.dilate(out, np.ones((5, 5), np.uint8))
    return out


def lines_zone(lines, shape):
    """The OCR's line boxes (page px) grown by a third of their height: where a line's own marks are. uint8 0/1."""
    z = np.zeros(shape, np.uint8)
    for x0, y0, x1, y1 in lines:
        g = max(2, (y1 - y0) // 3)
        z[max(0, y0 - g):y1 + g, max(0, x0 - g):x1 + g] = 1
    return z


def bbox_of(m, pad=0):
    """(y0, y1, x0, x1) of a mask's nonzero pixels grown by pad and kept inside it, or None (cv2.boundingRect: far
    faster than np.nonzero on a page-size mask)."""
    x, y, w, h = cv2.boundingRect((m > 0).astype(np.uint8))
    if w == 0 or h == 0:
        return None
    H, W = m.shape[:2]
    return max(0, y - pad), min(H, y + h + pad), max(0, x - pad), min(W, x + w + pad)


def mask_pieces(masks, boxes, s, balloon=None, unsure=None):
    """Each fragment's mask split in pieces (its marks grown into words): [(label, n, piece mask, doubtful)].
    Plain text (several letter-sized marks inside the AI's box) and dust are erased without asking; the rest is
    doubtful and goes to Claude. Worked on each mask's own bounding box (page-size dilations made it seconds)."""
    out = []
    for n, msk in enumerate(masks, 1):
        if msk is None:
            continue
        bb = bbox_of(msk)
        if bb is None:
            continue
        m0 = (msk[bb[0]:bb[1], bb[2]:bb[3]] > 0).astype(np.uint8)
        m, lab, st, _ = cv2.connectedComponentsWithStats(m0, connectivity=8)
        hs = sorted(int(st[i, 3]) for i in range(1, m) if st[i, 4] >= 6 * s * s) or [8 * s]
        med = hs[(len(hs) * 3) // 4]
        k = max(3, int(med * 0.6))
        Y0, Y1, X0, X1 = bbox_of(msk, k)
        sub = (msk[Y0:Y1, X0:X1] > 0).astype(np.uint8)
        grown = cv2.dilate(sub, np.ones((k, k), np.uint8))
        g, glab, gst, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
        x0, y0, x1, y1 = boxes[n - 1]
        mx, my = (x1 - x0) * 0.2, (y1 - y0) * 0.2
        for i in range(1, g):
            gx, gy, gw, gh, _ = gst[i]
            loc = (glab[gy:gy + gh, gx:gx + gw] == i) & (sub[gy:gy + gh, gx:gx + gw] > 0)
            if not loc.any():
                continue
            ys, xs = np.nonzero(loc)
            ys = ys + Y0 + gy; xs = xs + X0 + gx
            marks = cv2.connectedComponents(loc.astype(np.uint8), connectivity=8)[0] - 1
            inside = xs.min() >= x0 - mx and xs.max() <= x1 + mx and ys.min() >= y0 - my and ys.max() <= y1 + my
            dust = loc.sum() < (0.35 * med) ** 2
            # text on the drawing is always checked: its ink can take the art around it
            in_balloon = balloon is None or balloon[n - 1]
            doubtful = not dust and not (marks >= 3 and inside and in_balloon)
            piece = np.zeros(msk.shape, bool); piece[Y0 + gy:Y0 + gy + gh, X0 + gx:X0 + gx + gw] = loc
            if unsure is not None and unsure[n - 1] is not None and not dust and (unsure[n - 1][piece] > 0).mean() > 0.5:
                doubtful = True  # mostly a guessed line's ink (`unsure`): Claude says whether it is lettering
            j = len([x for x in out if x[1] == n])
            out.append((f'{n}{chr(97 + j % 26) * (1 + j // 26)}', n, piece, doubtful))
    return out
def ai_review_mask(img, pieces, texts, work):
    """Claude looks at what the code is about to erase and names the pieces that are drawing. -> (labels, usage)."""
    import base64
    H, W = img.shape[:2]
    f = min(1.0, 1568 / max(H, W))
    small = cv2.resize(img, (int(W * f), int(H * f)), interpolation=cv2.INTER_AREA) if f < 1 else img.copy()
    view = small.copy()
    tags = []
    shrink = lambda m: cv2.resize(cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    for label, n, piece, doubtful in pieces:
        pm = shrink(piece)
        if not doubtful:
            view[pm] = (150, 150, 255)  # plain text: pale, no question about it
            continue
        view[pm] = (0, 0, 230)
        ys, xs = np.nonzero(pm)
        if len(xs):
            cv2.rectangle(view, (int(xs.min()) - 3, int(ys.min()) - 3), (int(xs.max()) + 3, int(ys.max()) + 3), (0, 160, 255), 1)
            tags.append((label, int(xs.max()) + 5, int(ys.min())))
    for label, x, y in tags:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        x0, y0 = min(x, view.shape[1] - tw - 6), max(0, y - 2)
        cv2.rectangle(view, (x0, y0), (x0 + tw + 4, y0 + th + 6), (0, 230, 255), -1)
        cv2.putText(view, label, (x0 + 2, y0 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    p = os.path.join(work, 'review.png'); cv2.imwrite(p, view)
    if os.environ.get('CAPIKOMA_DEBUG_DIR'):
        import shutil; shutil.copy(p, os.path.join(os.environ['CAPIKOMA_DEBUG_DIR'], f'review-{len(os.listdir(os.environ["CAPIKOMA_DEBUG_DIR"]))}.png'))
    import llmcall
    import prompts
    # (Económico: Gemini 3.5 Flash-Lite, US$0.0006 a page against 0.0044, agreeing with Opus as often on the bench, 4/5)
    first_ = ECON_REVIEW_MODEL if prompts.mode() == 'economico' else REVIEW_MODEL
    for model in dict.fromkeys([first_, REVIEW_MODEL, FALLBACK_MODEL]):
        try:
            res, usage = llmcall.call(model, [p], REVIEW_PROMPT.format(texts=texts), REVIEW_SCHEMA, effort='low', max_tokens=4000)
            return [str(x) for x in res.get('keep', [])], usage
        except Exception as e:  # noqa: BLE001
            print(f'mask review with {model} failed ({e})', file=sys.stderr)
    return [], {'input': 0, 'output': 0}


def mask_outline(msk, s):
    """The lettering's shape for Capikoma to draw (raw px): the marks grown into words, as a few polygons."""
    bb = bbox_of(msk)
    if bb is None:
        return []
    y0, y1, x0, x1 = bb
    sub = cv2.dilate(msk[y0:y1, x0:x1], np.ones((5 * s, 5 * s), np.uint8))
    cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for cn in sorted(cnts, key=cv2.contourArea, reverse=True)[:24]:
        ap = cv2.approxPolyDP(cn, 1.5 * s, True).reshape(-1, 2)
        if len(ap) >= 3:
            polys.append([[round((x + x0) / s, 1), round((y + y0) / s, 1)] for x, y in ap])
    return polys


def work_text_style(project):
    """The work's lettering style for every text it typesets (rules.yaml obra): `negrita: true` (faux bold) and
    `contorno: <px>` (a white outline, raw px), as typeset.py item options. Both on for new works (the user's review
    of Your Eyes Only: thin letters on translucent balloons and over the drawing were hard to read)."""
    obra = rules(project).get('obra') or {}
    st = {}
    neg = obra.get('negrita')
    if neg is True:
        st['bold'] = True
    elif str(neg).lower() == 'auto':
        st['bold'] = 'auto'  # (per text, by the raw's stroke weight against the font's: type_langs)
    try:
        w = float(obra.get('contorno') or 0)
    except (TypeError, ValueError):
        w = 0
    if w > 0:
        st['stroke'] = {'size': w, 'color': str(obra.get('contorno_color') or '#ffffff')}
    return st


FONT_MARGIN = 0.1  # how much closer in shape another font must be to replace the role's font


def fonts_memory_path(project):
    """The work's decided fonts by lettering style (fontpick.remembered): the same style, the same font, on every page."""
    return os.path.join(proj_dir(project), '.capikoma', 'fonts', 'work.json')


# the picking's rules changed (2: the raw's stroke weight): the pages' saved picks are made again on the next retype
FONTS_VERSION = 7  # (5: decorative faces left out of the picks; 6: a sound in pieces measured on its biggest; 7: the team's sound fonts)


def fonts_path(project, ch, pg):
    return os.path.join(proj_dir(project), '.capikoma', 'fonts', ch, f'{pg}.json')


def ellipse_fits_region(e, reg, s):
    """Whether a fitted ellipse (raw px) is the balloon a flooded region (page px, s per raw px) belongs to: it holds
    most of the region and is not many times its size (a small balloon on a dark ground got a long ellipse of the
    drawing around it, and its HAA was laid out across it, out of the balloon)."""
    if reg is None or not reg.any():
        return True
    em = np.zeros(reg.shape, np.uint8)
    cv2.ellipse(em, (int(e[0] * s), int(e[1] * s)), (int(e[2] * s), int(e[3] * s)), float(e[4]), 0, 360, 1, -1)
    r = reg > 0
    return (em[r] > 0).mean() >= 0.8 and em.sum() <= 3 * r.sum()


def levelled_block(img, b, s):
    """A tilted block (block_tilt) on the page image `img` (s px per raw px) turned level about its middle, with its
    real lines' boxes and its box there (raw px): (image, lines, box), or None."""
    a = block_tilt(b)
    if a is None:
        return None
    virt = set(b.get('virtual') or [])
    qs = [q for k, q in enumerate(b.get('quads') or []) if q and k not in virt]
    if not qs:
        return None
    cx, cy = (b['box'][0] + b['box'][2]) / 2 * s, (b['box'][1] + b['box'][3]) / 2 * s
    M = cv2.getRotationMatrix2D((cx, cy), a, 1.0)
    lv = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    lines = []
    for q in qs:
        pts = np.array(q, np.float64).reshape(-1, 2) * s
        t = pts @ M[:, :2].T + M[:, 2]
        lines.append([int(t[:, 0].min() / s), int(t[:, 1].min() / s), int(np.ceil(t[:, 0].max() / s)), int(np.ceil(t[:, 1].max() / s))])
    box = [min(l[0] for l in lines), min(l[1] for l in lines), max(l[2] for l in lines), max(l[3] for l in lines)]
    return lv, lines, box


def same_text_groups(groups, blocks):
    """Font groups joined when they hold the same words in the same role (a sound effect repeated: two FLIPs a page
    apart, measured one with a screentone's grey rim and one without, took two fonts). `blocks` in the groups'
    order."""
    norm = lambda t: re.sub(r'[^0-9A-Z]', '', (t or '').upper())
    key = lambda k: (blocks[k].get('role'), norm(blocks[k].get('source')))
    out = []
    for g in groups:
        keys = {key(k) for k in g if len(key(k)[1]) >= 2}
        hit = next((o for o in out if keys & {key(k) for k in o if len(key(k)[1]) >= 2}), None)
        if hit is not None:
            hit.extend(g)
        else:
            out.append(list(g))
    return out


def same_text_style(groups, styles, blocks):
    """One style for a sound effect repeated (same words, same role): the colours and outline of its clearest copy,
    the one whose outline stands out most from its letters (one FLIP's white rim was measured grey on a screentone,
    and it came out see-through). In place."""
    norm = lambda t: re.sub(r'[^0-9A-Z]', '', (t or '').upper())
    lum = lambda c: sum(int(c[i:i + 2], 16) for i in (1, 3, 5)) / 3 if isinstance(c, str) and len(c) == 7 else 0
    for g in groups:
        ks = [k for k in g if styles[k] is not None]
        if len(ks) < 2 or len({(blocks[k].get('role'), norm(blocks[k].get('source'))) for k in ks}) != 1:
            continue
        contrast = lambda k: abs(lum((styles[k].get('stroke') or {}).get('color')) - sum(styles[k].get('color') or [0, 0, 0]) / 3) if styles[k].get('stroke') else 0
        best = max(ks, key=contrast)
        for k in ks:
            if k != best:
                styles[k] = dict(styles[k], color=styles[best].get('color'), stroke=styles[best].get('stroke'))


def size_clusters(caps, step=1.25):
    """Indices of `caps` grouped by letter size: sorted, a new group where one is more than `step` times the one
    before (a whisper and a normal balloon are two sizes the raw letters on purpose)."""
    order = sorted(range(len(caps)), key=lambda i: caps[i])
    out = []
    for i in order:
        if out and caps[i] <= step * caps[out[-1][-1]]:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def sound_piece_measure(img, b, s, apart=False):
    """A sound in pieces (joined from the reading, or its thick strokes apart on the art) measured on its biggest
    piece: (fontpick.measure_block's style, that piece's letters) or None."""
    pcs, txs = b.get('pieces'), b.get('piece_texts')
    if not pcs:
        zone = np.zeros(img.shape[:2], np.uint8)
        x0, y0, x1, y1 = b['box']
        cv2.rectangle(zone, (int(x0 - 2) * s, int(y0 - 2) * s), (int(x1 + 2) * s, int(y1 + 2) * s), 255, -1)
        _, pcs = sound_strokes((ink_in_zone(img, zone) > 0).astype(np.uint8), s)
        txs = None
    letters = re.sub(r'\W', '', str(b.get('source') or ''))
    if apart and not b.get('pieces') and len(letters) >= 3 and len(pcs or []) != len(letters):
        # (letters drawn apart over a hatched drawing, joined through it: p055's F S S S S S, measured as one box it
        # took a condensed face for the raw's wide round letters)
        sl_ = solid_letters(img, [v * s for v in b['box'][:4]], len(letters))
        if sl_:
            pcs = [[v / s for v in q[:4]] + [1] for q in sl_]
    if not pcs or len(pcs) < 2:
        return None
    if not txs and len(letters) == len(pcs):
        txs = list(letters)  # (one letter a piece, in the order sound_strokes gives them: left to right)
    k = max(range(len(pcs)), key=lambda k: (pcs[k][2] - pcs[k][0]) * (pcs[k][3] - pcs[k][1]))
    tx = (txs[k] if txs and k < len(txs) else letters[:1]) or ''
    try:
        st = fontpick.measure_block(img, None, [int(v) for v in pcs[k][:4]], s)
    except Exception:  # noqa: BLE001
        return None
    if st is not None:
        # (its stroke weight on the piece's own letters: measured as a line of text, a letter 400 px tall came out
        # at 0.005, lighter than any font, and the tag's thin marker stayed)
        sw = piece_weight(img, pcs[k], s)
        if sw:
            st['sw'] = sw
        st['pieces'] = True
    return (st, tx.upper()) if st is not None and tx.strip() else None


def sound_piece_weight(img, b, s):
    """A sound in pieces' stroke weight (piece_weight) on its biggest piece, or None when it is no sound in pieces."""
    pcs = b.get('pieces')
    if not pcs:
        zone = np.zeros(img.shape[:2], np.uint8)
        x0, y0, x1, y1 = b['box']
        cv2.rectangle(zone, (int(x0 - 2) * s, int(y0 - 2) * s), (int(x1 + 2) * s, int(y1 + 2) * s), 255, -1)
        _, pcs = sound_strokes((ink_in_zone(img, zone) > 0).astype(np.uint8), s)
    if not pcs or len(pcs) < 2:
        return None
    k = max(range(len(pcs)), key=lambda k: (pcs[k][2] - pcs[k][0]) * (pcs[k][3] - pcs[k][1]))
    return piece_weight(img, pcs[k], s)


def piece_weight(img, pb, s=1):
    """A sound piece's stroke weight over its letters' height (fontpick's sw): 2 x area / perimeter of its letters
    (dark or light as piece_letters tells), over the piece's height."""
    m, dark = piece_letters(img, pb, s, want_dark=True)
    if m is None:
        return None
    x0, y0, x1, y1 = [int(v * s) for v in pb[:4]]
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    let = ((g < 110) if dark else (g > 150)).astype(np.uint8) & (m[y0:y1, x0:x1] > 0).astype(np.uint8)
    area = float(let.sum())
    cs, _ = cv2.findContours(let, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    per = float(sum(cv2.arcLength(c_, True) for c_ in cs))
    if area < 50 or per <= 0:
        return None
    return round(2 * area / per / max(1, y1 - y0), 4)


_WORK_FONTS = {}


def work_fonts(project):
    """The font families the work's lettered pages use in its base language, with how many texts each letters
    ({family: count}), read from the pages' layer caches (.capikoma/cache/layers): the team's own palette, its sound fonts among them
    (Fire Punch c001: I Want My TTR!, Face Your Fears, Beelzebrush, BadaBoom...)."""
    root = os.path.join(proj_dir(project), '.capikoma', 'cache', 'layers')
    key = (project, int(os.path.getmtime(root)) if os.path.isdir(root) else 0)
    if key in _WORK_FONTS:
        return _WORK_FONTS[key]
    import collections, glob
    rl = rules(project)
    want = 'lang_' + ((rl.get('obra') or {}).get('idioma_base') or 'es')  # (the base language: the one the team polishes)
    got = collections.Counter()
    made_root = os.path.join(proj_dir(project), '.capikoma', 'made')
    for f in glob.glob(os.path.join(root, '*', '*.json')):
        try:
            d = json.load(open(f, encoding='utf-8'))
            # (only the texts a person or an agent made, as `made` says: the automatic flow's own picks never
            # become the team's palette and feed themselves)
            made = json.load(open(os.path.join(made_root, os.path.basename(os.path.dirname(f)), os.path.basename(f)), encoding='utf-8')).get('layers') or {}
        except Exception:  # noqa: BLE001
            continue
        for g, v in (d.get('groups') or {}).items():
            if g == want:
                for ch in v.get('children') or []:
                    fam = ((ch.get('style') or {}).get('font') or '').strip()
                    if ch.get('kind') == 'Type' and fam and f"{g}/{ch.get('name')}" in made:
                        got[fam.lower()] += 1
    _WORK_FONTS.clear()
    _WORK_FONTS[key] = dict(got)
    return _WORK_FONTS[key]


def pick_fonts(project, ch, pg, raw, blocks, order, langs, base, work, log=print):
    """The step before typesetting: each block's lettering measured on the raw (colour, outline, letter height,
    pitch), blocks lettered alike grouped, three candidate fonts per group found by code among the library's and the
    AI picking one from a sheet. Kept in .capikoma/fonts/<ch>/<pg>.json for this raw and reading (a retype reuses it).
    -> {n: {font, candidates, style, group, by}} (n = fragment number); {} when nothing could be measured."""
    import fontpick
    wait_translations(project, ch, pg)  # (the glyphs every candidate must have are the translations')
    refresh_joined(blocks)
    fp = fonts_path(project, ch, pg)
    boxes = [blocks[i]['box'] for i in order]
    try:
        d = json.load(open(fp, encoding='utf-8'))
        if d.get('raw_mtime') == os.path.getmtime(raw) and d.get('boxes') == boxes and d.get('v') == FONTS_VERSION:
            log(f'fonts reused ({len(d["blocks"])} blocks)')
            return {int(k): v for k, v in d['blocks'].items()}
    except Exception:
        pass
    if os.environ.get('CAPIKOMA_FONTS', '1') == '0':
        return {}
    rl = rules(project)
    raw_img = rd(raw)
    s, img = 1, raw_img
    read = {tuple(l['box']): l['text'] for l in ocr_lines(project, ch, pg, raw, rl, log)}
    trace(stage='fonts', state='start', total=len(order))
    styles, texts = [], []
    for i in order:
        b = blocks[i]
        lv = levelled_block(img, b, s)
        if lv:
            # handwriting at an angle: measured level (its upright line boxes held parts of two lines each)
            st = fontpick.measure_block(lv[0], lv[1], lv[2], s, pitch_lines=lv[1])
            if st is not None:
                st['line'] = min(st['line'], len(b.get('lines') or [1]) - 1)
        else:
            st = fontpick.measure_block(img, b.get('lines'), b['box'], s, pitch_lines=b.get('read_lines'))
        src = b.get('source') or b.get(base) or ''
        # (and a sound kept as the raw's own letters, read as a line or not: p055's FSSSSS)
        same_l_ = re.sub(r'[^A-Z]', '', str(b.get('source') or '').upper())
        keep_ = len(same_l_) >= 3 and re.sub(r'[^A-Z]', '', str(b.get(base) or '').upper()) in ('', same_l_)
        # (the letters looked for apart only in a sound kept as the raw's letters: p041's FL, ¡PL, was measured on two
        # specks of the drawing, white and 38 px, on the owner's GPU run)
        piece = sound_piece_measure(img, b, s, apart=keep_) if b.get('role') == 'sound' and (not b.get('lines') or keep_) else None
        if piece and b.get('kind') == 'free' and (piece[0].get('cap') or 0) < 0.35 * min(b['box'][2] - b['box'][0], b['box'][3] - b['box'][1]):
            # (a sound's letters fill its box: a piece measured far smaller is a speck of the drawing, p041's FL came out
            # white and 31 px in a 148 x 190 box on the owner's GPU run; the box's own measure instead)
            piece = None
        if column_text(b, src) or columns_of(b, src):
            # (letters stacked a line each measure as no line of text: the role's font, the work's shout font for
            # p007's AAAAAAH, not a condensed caption face picked by their shapes)
            st, tx = None, ''
        elif piece:
            # (a sound drawn in pieces across the art: measured on its biggest piece, the box of all of them is mostly
            # the art between: THA-DUMP's heavy brush letters came out in the thin marker)
            st, tx = piece
        elif st is not None and b.get('lines') and st['line'] < len(b['lines']):
            tx = fontpick.line_text(read.get(tuple(b['lines'][st['line']]), ''), src)
        else:
            tx = max(src.upper().split('\n'), key=len) if src else ''
        if st is not None and b.get('kind') in ('bubble', 'thought') and min(st.get('color') or [0, 0, 0]) > 170:
            # (light letters measured in a balloon whose ground is light: a misreading, its letters are the dark ones;
            # p027's «MY NAME IS DOMA» came out white in a dark ring in a display font, unreadable)
            x0_, y0_, x1_, y1_ = [int(v * s) for v in b['box']]
            gb = cv2.cvtColor(img[y0_:y1_, x0_:x1_], cv2.COLOR_BGR2GRAY) if x1_ > x0_ and y1_ > y0_ else None
            if gb is not None and gb.size and float(np.median(gb)) > 200:
                # (its slant and weight were measured on the gaps between the letters too: unknown, the role's font)
                st = dict(st, color=[32, 32, 32], stroke=None, slant=0.0, sw=None)
        if st is not None and not piece and b.get('role') == 'sound' and not b.get('lines'):
            # (a sound in pieces its box's measure can't read: its weight from its biggest piece's own letters, and
            # no ring, the box's 75 px "outline" of BLAM was the panel between its letters)
            pw = sound_piece_weight(img, b, s)
            if pw:
                st = dict(st, sw=pw, stroke=None)
        styles.append(st if st is not None and tx.strip() else None); texts.append(tx)
    groups = fontpick.group_styles(styles)
    if not groups:
        return {}
    # (a sound never shares a font with words: p048's THA-DUMP went with the white outlined captions)
    snd = lambda k: blocks[order[k]].get('role') == 'sound'
    groups = [h for g in groups for h in ([k for k in g if snd(k)], [k for k in g if not snd(k)]) if h]
    # (nor an italic block with upright ones: p007's slanted «I'M FINE!» went upright with the balloons around it)
    ita = lambda k: abs(float((styles[k] or {}).get('slant') or 0)) >= 12
    groups = [h for g in groups for h in ([k for k in g if ita(k)], [k for k in g if not ita(k)]) if h]
    groups = same_text_groups(groups, [blocks[order[k]] for k in range(len(order))])
    same_text_style(groups, styles, [blocks[order[k]] for k in range(len(order))])
    # a group holds one role (a caption and a balloon lettered alike still take their own fonts)
    split = []
    for g in groups:
        by_role = {}
        for k in g:
            by_role.setdefault(blocks[order[k]].get('role'), []).append(k)
        split += list(by_role.values())
    groups = split
    # the texts of one role and one lettering kind (outlined or plain) share their letter height within 20% of
    # their median (the raw letters them alike; noisy measurements on translucent boxes made a page of five sizes)
    fams = {}
    for k, st in enumerate(styles):
        if st:
            fams.setdefault((blocks[order[k]].get('role'), bool(st.get('stroke'))), []).append(k)
    for (role_, _), ks in fams.items():
        # (sounds and shouts keep their own sizes: a pant grows as the raw draws it)
        if len(ks) >= 3 and role_ not in ('sound', 'shout'):
            # captions of a page are lettered at one size exactly; balloons within 20% of the texts lettered at about
            # their size: whispers among themselves, the big balloons among themselves (one median for all of them
            # took Hiyoku Renri's small balloons as the norm, and SHOULD I SAY's 35 px letters came out at 23)
            band = 0.0 if role_ in ('narration', 'note', 'thought') else 0.2
            for grp in size_clusters([styles[k]['cap'] for k in ks]) if band else [list(range(len(ks)))]:
                if len(grp) < (2 if band else 1):
                    continue
                med = float(np.median([styles[ks[j]]['cap'] for j in grp]))
                for j in grp:
                    k = ks[j]
                    c_ = min(max(styles[k]['cap'], (1 - band) * med), (1 + band) * med)
                    if c_ != styles[k]['cap']:
                        f_ = c_ / styles[k]['cap']
                        styles[k] = dict(styles[k], cap=round(c_, 2), pitch=round(styles[k]['pitch'] * f_, 2))
    for g in groups:
        fontpick.harmonize_group(styles, g)
    index = fontpick.feature_index([(fam, p, font_file(p)) for fam, p in font_index()],
                                   os.path.join(ROOT, '.capikoma', 'font-features.json'), log)
    prefer = set(font_roles(project).values()) | {'D:/biblioteca/fuentes/' + str(t['font']).lstrip('/') for t in work_tags(project) if t.get('font')}
    # the work's own fonts first (the team chose them: on the approved pages they are 0.55 alike the fonts used,
    # against 0.33 for the best of the whole library); one from the library only when it is clearly closer (a style
    # the work has not had yet). A style decided on another page of the work takes the same font (work.json).
    work_index = [e for e in index if e[1] in prefer]
    memory = fontpick.load_memory(fonts_memory_path(project))
    roles = font_roles(project)
    # (the families the work's pages letter with, but no words role's: its sound palette)
    used_ = work_fonts(project)
    words_fam = {e[0].lower() for e in index if e[1] in {p_ for r_, p_ in roles.items() if r_ in ('dialogue', 'narration', 'thought', 'note', 'system', 'title')}}
    team_sound = [e for e in index if e[0].lower() in used_ and e[0].lower() not in words_fam and not e[3].get('deco')]
    cands, rows, remembered, group_role = [], [], {}, {}
    # (each role's tag fonts, the work's own choice per kind of text)
    tag_fonts_ = {}
    for t_ in work_tags(project):
        if t_.get('font') and t_.get('role'):
            tag_fonts_.setdefault(t_['role'], set()).add('D:/biblioteca/fuentes/' + str(t_['font']).lstrip('/'))
    for gi, g in enumerate(groups):
        need = ''.join(blocks[order[k]].get(l) or '' for k in g for l in langs)
        members = [(styles[k], texts[k]) for k in g]
        # the reading's role for these texts (shout, thought...)
        rk = max(set(blocks[order[k]].get('role') for k in g), key=lambda r: sum(blocks[order[k]].get('role') == r for k in g))
        group_role[gi] = rk
        # the raw's letters' width (advance per letter over their height, on the measured line): a font far
        # narrower or wider never replaces the role's, nor is remembered for it (an ultra-condensed font won by
        # shape on one page, the work remembered it, and every balloon of the chapter came out as a black strip)
        advs = [styles[k]['width'] / styles[k]['cap'] / len(texts[k]) for k in g if styles[k].get('cap') and len(texts[k] or '') >= 4]
        adv_raw = float(np.median(advs)) if advs else None

        # and the raw's stroke weight: a font heavier than the raw's lettering never takes it (shouts and captions
        # came out in fonts half again as heavy as the raw: thick, blotted, hard to read)
        sw_raw = fontpick.raw_weight([styles[k] for k in g])

        def width_ok(path, adv_raw=adv_raw, sw_raw=sw_raw):
            e_ = next((e for e in index if e[1] == path), None)
            if e_ is None:
                return True
            if adv_raw is not None and not 0.7 <= e_[3]['adv'] / adv_raw <= 1.43:
                return False
            r_ = fontpick.weight_ratio(e_[3]['sw'], sw_raw)
            return r_ is None or r_ <= fontpick.WEIGHT_MAX
        old_font = fontpick.remembered(memory, styles[g[0]], rk)
        if old_font and not width_ok(old_font):
            old_font = None
        # (the team's sound-only fonts letter sounds: a shout in a balloon remembered one from a laugh read as a voice,
        # p058's balloon came out in Face Your Fears' drips)
        sound_only_ = {e[1] for e in team_sound} | {e[1] for e in index if re.search(r'onomatopeya', e[1], re.I)}
        if rk != 'sound' and old_font and (old_font in sound_only_ or re.search(r'onomatopeya', old_font, re.I)):
            old_font = None
        # plain dialogue is the work's dialogue font, the team's most deliberate choice: never another one from
        # memory (a font picked by shape on one page spread over the chapter)
        if rk == 'dialogue' and old_font and old_font != roles.get(rk) and not styles[g[0]].get('stroke'):
            old_font = None
        # the work's fonts of other roles are theirs (YEO's balloons took the titles' font, CCElephantmen, and the
        # work kept it): a font remembered for this role from them is forgotten
        others = {p_ for r_, p_ in roles.items() if r_ != rk and p_ != roles.get(rk)}
        if old_font in others:
            old_font = None
        # a decorative face (letters in banners, outlined) remembered from an automatic pick before they were left
        # out: forgotten, unless the work names it (SBR p026 stayed in a banner font through its memory)
        if old_font and old_font not in prefer and any(e[1] == old_font and e[3].get('deco') for e in index):
            old_font = None
        # (a remembered font outside the role's tags: forgotten, the owner's one font per role)
        if old_font and rk != 'sound' and tag_fonts_:
            ok_tags_ = tag_fonts_.get(rk, set()) | tag_fonts_.get('thought', set()) | (tag_fonts_.get('dialogue', set()) if rk == 'shout' else set())
            if old_font not in ok_tags_:
                old_font = None
        if old_font and old_font in prefer | {e[1] for e in index} and not missing_glyphs(old_font, need):
            cands.append([(1.0, os.path.basename(old_font), old_font)]); remembered[gi] = old_font
            continue
        # plain dialogue in the work's dialogue font whenever it has the BASE language's letters: a translation's
        # letters it lacks (Ã, Õ in Portuguese) are swapped per text for the nearest font in shape when translating;
        # asked of every language, the font was ruled out and a role-less font of the rules (Helvetica) won by shape
        rfd = roles.get('dialogue')
        need_base = ''.join(blocks[order[k]].get(base) or '' for k in g)
        if rk == 'dialogue' and rfd and not styles[g[0]].get('stroke') and os.path.exists(font_file(rfd)) and not missing_glyphs(rfd, need_base) and width_ok(rfd):
            lean_ = fontpick.lean_class([styles[k] for k in g])
            rfde = next((e for e in index if e[1] == rfd), None)
            if rfde is not None and not fontpick.lean_ok(rfde, lean_):
                # (dialogue lettered in italics, the work's dialogue font upright: the work's font of that lean
                # closest in shape, the owner's rule for Fire Punch, "cursiva de la raw = CC Wild Words Int Italic")
                alt = [e for e in work_index if fontpick.lean_ok(e, lean_) and not missing_glyphs(e[1], need_base) and width_ok(e[1]) and not e[3].get('deco')]
                # (the italic tag's font first: the owner's «cursiva de la raw = CC Wild Words Int Italic»)
                alt = [e for e in alt if e[1] in tag_fonts_.get('thought', set())] or alt
                if alt:
                    # (as heavy as the dialogue font: the shouts' Bold Italic won by shape on p022)
                    best_ = max(alt, key=lambda e: fontpick.group_score(members, e) - 0.5 * abs(np.log(max(1e-3, e[3]['sw']) / max(1e-3, rfde[3]['sw']))))
                    cands.append([(1.0, os.path.basename(best_[1]), best_[1])]); remembered[gi] = best_[1]
                    continue
            cands.append([(1.0, os.path.basename(rfd), rfd)]); remembered[gi] = rfd
            continue
        cs = fontpick.group_candidates(members, work_index, need, (), k=3, pool=len(work_index), missing=missing_glyphs)
        # a sound effect is lettered in a sound-effect font: the library's onomatopoeia folders and the comic families
        # (by shape among all fonts it took a Christmas font, a banner font with white letters in black flags, a
        # horror one)
        lib_index = index
        if rk == 'sound':
            lib_index = [e for e in index if re.search(r'onomatopeya', e[1], re.I) or re.search(
                r'komika|wild ?words|badaboom|sean|marker|anime ?ace|cartoon|fighting|boom', os.path.basename(e[1]), re.I)] or index
            cs = [c_ for c_ in cs if any(e[1] == c_[2] for e in lib_index)] or cs
        lib = fontpick.group_candidates(members, lib_index, need, (), k=1, missing=missing_glyphs)
        if lib and lib[0][2] not in {p for _, _, p in cs} and (not cs or lib[0][0] > cs[0][0] + 0.12):
            cs = cs[:2] + lib[:1]
        # the role's font in the work is the default (what the team does): another font only when its shape is
        # clearly closer, and then the AI judges between them. Close scores (most pages) need no AI: the role's font.
        rf = roles.get(rk)
        rfe = next((e for e in index if e[1] == rf), None)
        lean = fontpick.lean_class([styles[k] for k in g])
        if rfe and not fontpick.lean_ok(rfe, lean):
            # the role's font leans otherwise than the raw (YEO's upright captions came out in the italic narration
            # font): the work's font of that lean closest in shape takes its place
            # (never another role's own font but the dialogue's: p017's upright shouts went to the captions' font)
            not_mine = {p_ for r_, p_ in roles.items() if r_ not in (rk, 'dialogue')} - {roles.get('dialogue')}
            alt = [e for e in index if e[1] in prefer and e[1] not in not_mine and fontpick.lean_ok(e, lean) and not missing_glyphs(e[1], need)]
            alt.sort(key=lambda e: -fontpick.group_score(members, e))
            if alt:
                rf, rfe = alt[0][1], alt[0]
        if rfe and not width_ok(rf):
            # the role's font is heavier (or far narrower or wider) than the raw's lettering: the work's font of the
            # right weight closest in shape, else the library's
            alt = [e for e in index if e[1] in prefer and width_ok(e[1]) and fontpick.lean_ok(e, lean) and not missing_glyphs(e[1], need)]
            if not alt:
                alt = [e for e in index if width_ok(e[1]) and fontpick.lean_ok(e, lean) and not missing_glyphs(e[1], need)]
                alt = [e for e in alt if e[1] in {p for _, _, p in fontpick.group_candidates(members, alt, need, (), k=3, missing=missing_glyphs)}]
            alt.sort(key=lambda e: -fontpick.group_score(members, e))
            if alt:
                rf, rfe = alt[0][1], alt[0]
        cs = [c_ for c_ in cs if width_ok(c_[2])] or cs
        if rk != 'sound':
            cs = [c_ for c_ in cs if c_[2] not in sound_only_] or cs
        cs = [c_ for c_ in cs if fontpick.lean_ok(next((e for e in index if e[1] == c_[2]), rfe or index[0]), lean)] or cs
        st0 = styles[g[0]]
        sw_ = [styles[k]['sw'] for k in g if styles[k].get('sw')]
        # a note lettered much thinner than the role's font (handwriting, a pen's line): the library's shapes compete
        # (a diary page came out in a bold sans)
        thin = rk == 'note' and bool(rfe) and bool(sw_) and rfe[3]['sw'] > 1.8 * float(np.median(sw_))
        # outlined, or a light vivid colour (yellow, bright red): a dark red or grey pant is plain lettering of its role
        lab0 = fontpick._lab([list(st0.get('color') or [0, 0, 0])[::-1]])[0]
        # (chroma: red on a yellow box 60, a red caption 87; dark red pants 33-43, grey 8)
        vivid = float(np.hypot(lab0[1] - 128, lab0[2] - 128)) > 55
        stylised = bool(st0.get('stroke')) or vivid or thin
        if rk == 'sound' and team_sound:
            # (the team's own sound fonts, those its lettered pages use that no other role's tag names: by shape;
            # the owner's Fire Punch c001 lettered its sounds in I Want My TTR!, Face Your Fears, BadaBoom...)
            # (as heavy and as wide as the raw's, then the team's habit: a font it letters many sounds in first)
            ok_ = [e for e in team_sound if not missing_glyphs(e[1], need)]
            # (nor much lighter: BLAM's heavy letters came out in a thin hand font, DJB Me and My Shadow Light)
            swv_ = [styles[k]['sw'] for k in g if styles[k].get('sw') and 0.02 <= styles[k]['sw'] <= 0.4]
            sw_ref = sw_raw or (float(np.median(swv_)) if swv_ else None)
            heavy_ok = lambda e: not sw_ref or e[3]['sw'] >= 0.6 * sw_ref
            pool = [e for e in ok_ if fontpick.lean_ok(e, lean) and width_ok(e[1]) and heavy_ok(e)] or \
                [e for e in ok_ if width_ok(e[1]) and heavy_ok(e)] or [e for e in ok_ if heavy_ok(e)] or ok_
            # (a font of its lean as close in shape goes first: p048's slanted FWOOSH, measured wide along its slope,
            # came out in upright Brushed by 0.01; the owner's was I Want My TTR! Condensed. Clearly behind it does
            # not: SNAP's Brushed, the owner's too)
            if pool and not any(fontpick.lean_ok(e, lean) for e in pool):
                top_ = max(fontpick.group_score(members, e) for e in pool)
                lean_ = [e for e in ok_ if fontpick.lean_ok(e, lean) and heavy_ok(e) and fontpick.group_score(members, e) >= top_ - 0.03]
                pool = lean_ or pool
            seen_, cs = set(), []
            for e in sorted(pool, key=lambda e: -(fontpick.group_score(members, e) + 0.04 * np.log1p(used_.get(e[0].lower(), 0)))):
                if os.path.basename(e[1]).lower() not in seen_:
                    seen_.add(os.path.basename(e[1]).lower()); cs.append((fontpick.group_score(members, e), e[0], e[1]))
                if len(cs) == 3:
                    break
            cs = cs or [(fontpick.group_score(members, rfe), rfe[0], rf)] if rfe else cs
        elif thin:
            # handwriting: the library's hand-lettered fonts (the team's notes folder, fonts named for a hand or a
            # pen) compete (among the whole library a western or a horror font won by shape); with the original's
            # small letters, no capitals-only font; its lean; by shape and by stroke weight (the shapes of hand fonts
            # score alike: a heavy marker won over a thin pen). The AI picks among the three by eye.
            lower = any(ch.islower() for k in g for ch in (blocks[order[k]].get('source') or ''))
            hand = [e for e in index if ('/4. Notas' in e[1] or re.search(r'hand|script|writ|marker|(?<![a-z])pen(?![a-z])|sorry|diary|note', os.path.basename(e[1]), re.I))
                    and not missing_glyphs(e[1], need) and fontpick.lean_ok(e, lean) and not (lower and fontpick.caps_only(e[2]))]
            swm = float(np.median(sw_))
            ranked, seen_ = [], set()
            for e in sorted(hand, key=lambda e: -(fontpick.group_score(members, e) - 0.25 * abs(np.log(max(1e-3, e[3]['sw']) / max(1e-3, swm))))):
                if os.path.basename(e[1]).lower() not in seen_:
                    seen_.add(os.path.basename(e[1]).lower()); ranked.append((fontpick.group_score(members, e), e[0], e[1]))
            cs = ranked[:5] or cs
        elif stylised:
            # outlined or coloured lettering: the shapes of the whole library compete (the role's fonts are plain
            # balloon fonts: the yellow shouts came out in a narration font)
            lib3 = fontpick.group_candidates(members, [e for e in lib_index if fontpick.lean_ok(e, lean) and width_ok(e[1])] or lib_index, need, (), k=3, missing=missing_glyphs)
            cs = lib3 or cs
        elif rk == 'sound' and rfe and sw_raw and rfe[3]['sw'] < sw_raw / 1.6:
            # (a sound drawn far heavier than the work's sound font, brush letters across the panel: the library's
            # sound fonts nearest its weight, then its shape; the owner: "mismo peso", never a thin marker for them)
            heavy = [e for e in lib_index if not e[3].get('deco') and fontpick.lean_ok(e, lean) and not missing_glyphs(e[1], need)]
            heavy.sort(key=lambda e: abs(np.log(max(1e-3, e[3]['sw']) / sw_raw)) - 0.3 * fontpick.group_score(members, e))
            seen_, cs = set(), []
            for e in heavy:
                if os.path.basename(e[1]).lower() not in seen_:
                    seen_.add(os.path.basename(e[1]).lower()); cs.append((fontpick.group_score(members, e), e[0], e[1]))
                if len(cs) == 3:
                    break
            cs = cs or [(fontpick.group_score(members, rfe), rfe[0], rf)]
        elif rfe and not missing_glyphs(rf, need):
            rsc = fontpick.group_score(members, rfe)
            # another role's font of the work never takes a role's place by shape (the team chose it for those);
            # the dialogue font, the team's most deliberate choice, gives way only to a much closer one
            # (a font of the work's own tags, the team's choice, gives way only to a much closer one too: Fire Punch
            # p046's italic caption left its CC Wild Words Int Italic for an onomatopoeia font)
            margin = FONT_MARGIN * (2.5 if rk == 'dialogue' else 2 if rf in prefer and rk != 'sound' else 1)
            # (plain dialogue keeps the work's dialogue font: by shape an ultra-condensed font beat it and the balloons
            # turned into black strips; and a sound's font never letters words: the library's ONOMATOPEYAS folder)
            better = [] if rk == 'dialogue' else [c_ for c_ in cs if c_[2] != rf and c_[2] not in others and c_[0] > rsc + margin and width_ok(c_[2])
                                                  and not (rk != 'sound' and re.search(r'onomatopeya', c_[2], re.I))]
            # first the one taken: a font clearly closer in shape than the role's, else the role's
            cs = (better[:1] + [(rsc, rfe[0], rf)] + better[1:2]) if better else [(rsc, rfe[0], rf)]
        # (words take only their role's own tag fonts, the italic tags for italic letters: the owner's one font per
        # role; by shape the chapter's dialogue took six fonts, iwantv2b and Cartoonish among them)
        if rk != 'sound' and cs and tag_fonts_:
            italic_ = abs(float(styles[g[0]].get('slant') or 0)) >= 12
            mine_ = tag_fonts_.get(rk, set()) | (tag_fonts_.get('dialogue', set()) if rk == 'shout' else set())
            if italic_ or rk in ('thought', 'narration'):
                mine_ |= tag_fonts_.get('thought', set())
            mine_ = {f for f in mine_ if f not in sound_only_ and not re.search(r'onomatopeya', f, re.I)}
            if mine_:
                keep_ = [c_ for c_ in cs if c_[2] in mine_]
                if not keep_:
                    best_ = max(mine_, key=lambda f: (fontpick.lean_ok(next((e for e in index if e[1] == f), index[0]), lean),
                                                      fontpick.group_score(members, next((e for e in index if e[1] == f), index[0]))))
                    keep_ = [(0.0, os.path.basename(best_), best_)]
                cs = keep_
        # (whatever way it came, words are never lettered in a sound font: p017's outlined balloon shouts took Face
        # Your Fears by shape among the library; the role's font instead)
        if rk != 'sound' and cs:
            keep_ = [c_ for c_ in cs if c_[2] not in sound_only_ and not re.search(r'onomatopeya', c_[2], re.I)]
            if not keep_:
                rf_ = roles.get(rk) or roles.get('dialogue')
                rfe_ = next((e for e in index if e[1] == rf_), None)
                keep_ = [(fontpick.group_score(members, rfe_) if rfe_ else 0.0, os.path.basename(rf_), rf_)] if rf_ else cs
            cs = keep_
        # (a sound on a slant: its stroke measured across the slope comes out thin, and a thin font won by it, p061's
        # TLINK in Face Your Fears' drips turned to dashes at 72 degrees; among the close ones, the heavier)
        if rk == 'sound' and len(cs) > 1 and any(block_tilt(blocks[order[k]]) is not None for k in g):
            sw_of = lambda c_: next((e[3].get('sw', 0) for e in index if e[1] == c_[2]), 0)  # noqa: E731
            top_ = cs[0][0]
            close_ = [c_ for c_ in cs if c_[0] >= top_ - 0.08]
            heavy_ = max(close_, key=sw_of)
            if heavy_ is not cs[0]:
                cs = [heavy_] + [c_ for c_ in cs if c_ is not heavy_]
        cands.append(cs)
        if len(cs) > 1 and (FONTS_MODEL or thin):
            k0 = max(g, key=lambda k: styles[k]['width'] * styles[k]['cap'])  # the biggest block shows the style best
            lvb = levelled_block(img, blocks[order[k0]], s)
            if lvb:
                # (tilted lettering shown level: one line of it, big enough to see its letters)
                ln_ = lvb[1][min(styles[k0].get('line', 0), len(lvb[1]) - 1)]; m = int((ln_[3] - ln_[1]) * 0.2) + 2
                crop = lvb[0][max(0, (ln_[1] - m) * s):(ln_[3] + m) * s, max(0, (ln_[0] - m) * s):(ln_[2] + m) * s]
            else:
                x0, y0, x1, y1 = blocks[order[k0]]['box']; m = int((y1 - y0) * 0.15) + 2
                crop = img[max(0, (y0 - m) * s):(y1 + m) * s, max(0, (x0 - m) * s):(x1 + m) * s]
            sample = (blocks[order[k0]].get(base) or texts[k0]).split('\n')
            sample = ' '.join(sample)[:28]
            rows.append((gi + 1, crop, [fontpick.draw_sample(font_file(p), sample, styles[k0]) for _, _, p in cs]))
    picks = {}
    if rows:
        sheet = fontpick.pick_sheet(rows, os.path.join(work, 'fonts.png'))
        try:
            picks, usage = fontpick.ai_pick(None, FONTS_MODEL or REVIEW_MODEL, sheet)
            log_spend(project, ch, pg, usage, 'fonts')
        except Exception as e:
            log(f'font pick by the AI skipped ({e}): the best by code is used')
        if os.environ.get('CAPIKOMA_DEBUG_DIR'):
            import shutil; shutil.copy(sheet, os.path.join(os.environ['CAPIKOMA_DEBUG_DIR'], f'{pg}-fonts.png'))
    out = {}
    new_memory = []
    chosen = {}
    for gi, (g, cs) in enumerate(zip(groups, cands)):
        if cs:
            j = picks.get(gi + 1, 0) if len(cs) > 1 else 0
            chosen[gi] = cs[j if j < len(cs) else 0]
    # one font per role and lettering kind on the page: the font of its biggest group (raw pages letter all their
    # captions alike; ours had two fonts among them); a ring splits only sounds (p049's ringed captions took a
    # hand font beside the others' CC Wild Words Int Italic: the owner's rule is one font per role)
    lead = {}
    for gi, g in enumerate(groups):
        if gi in chosen:
            key = (group_role.get(gi), bool(styles[g[0]].get('stroke')) if group_role.get(gi) == 'sound' else None, abs(float(styles[g[0]].get('slant') or 0)) >= 12)
            if key not in lead or len(g) > len(groups[lead[key]]):
                lead[key] = gi
    for gi, g in enumerate(groups):
        if gi in chosen:
            key = (group_role.get(gi), bool(styles[g[0]].get('stroke')) if group_role.get(gi) == 'sound' else None, abs(float(styles[g[0]].get('slant') or 0)) >= 12)
            other = chosen[lead[key]]
            # (a sound font never spreads into a balloon: p058's shout took the laughs' Face Your Fears)
            in_bal_ = any(blocks[order[k]].get('kind') in BALLOON_KINDS for k in g)
            if in_bal_ and other[2] in sound_only_:
                continue
            # (sounds each keep the font of their own look: the owner's p048 letters CRAC in Brushed and FUUUSH in I
            # Want My TTR! Condensed; one for both, FUUUSH came out in Brushed's streaks)
            if group_role.get(gi) == 'sound' and cands[gi] and cands[lead[key]] and cands[gi][0][2] != cands[lead[key]][0][2]:
                continue
            if lead[key] != gi and not missing_glyphs(other[2], ''.join(blocks[order[k]].get(l) or '' for k in g for l in langs)):
                chosen[gi] = other
    # the same words lettered again (a pant HAH the second look named with another role) take the same font
    norm_ = lambda k: re.sub(r'\W', '', (blocks[order[k]].get('source') or '').upper())
    for gi, g in enumerate(groups):
        if gi not in chosen:
            continue
        twin = max((gj for gj, h in enumerate(groups) if gj != gi and gj in chosen and len(h) > len(g)
                    and {norm_(k) for k in g} <= {norm_(k) for k in h}), key=lambda gj: len(groups[gj]), default=None)
        if twin is not None and not (chosen[twin][2] in sound_only_ and any(blocks[order[k]].get('kind') in BALLOON_KINDS for k in g)):
            chosen[gi] = chosen[twin]
    for gi, (g, cs) in enumerate(zip(groups, cands)):
        if not cs:
            continue
        cs = list(cs)
        if chosen[gi] not in cs:
            cs.append(chosen[gi])
        j = cs.index(chosen[gi])
        # (a sound font is remembered for sounds only: the test work's memory took Face Your Fears for its dialogue)
        if gi not in remembered and (group_role.get(gi) == 'sound' or not re.search(r'onomatopeya', cs[j][2], re.I)):
            new_memory.append((styles[g[0]], cs[j][2], group_role.get(gi)))
        for k in g:
            st = {kk: v for kk, v in styles[k].items() if kk not in ('glyph', 'line', 'adv')}
            out[k + 1] = {'font': cs[j][2], 'candidates': [p for _, _, p in cs], 'scores': [round(sc, 3) for sc, _, _ in cs],
                          'text': blocks[order[k]].get('source') or '',
                          'group': gi + 1, 'style': st, 'by': 'work' if gi in remembered else ('ai' if (gi + 1) in picks else 'code')}
        log(f'fonts: group {gi + 1} (fragments {[k + 1 for k in g]}): {os.path.basename(cs[j][2])}'
            f' of {[os.path.basename(p) for _, _, p in cs]}')
    trace(stage='fonts', state='done', groups=[{'n': [k + 1 for k in g], 'font': out[g[0] + 1]['font'], 'candidates': out[g[0] + 1]['candidates']}
                                               for g in groups if g[0] + 1 in out])
    # (a text whose letters could not be measured, p049's «YEAR THREE...» among the captions: the font its role takes
    # on the page, else the role's own; with none it was lettered in a fallback face that drew a «2»)
    import collections as _co
    for k in range(len(order)):
        if k + 1 in out or not (blocks[order[k]].get('source') or blocks[order[k]].get(base)):
            continue
        rk_ = blocks[order[k]].get('role')
        col_ = column_text(blocks[order[k]], blocks[order[k]].get('source') or '') or columns_of(blocks[order[k]], blocks[order[k]].get('source') or '')
        same_ = _co.Counter(v['font'] for kk, v in out.items() if blocks[order[kk - 1]].get('role') == rk_)
        f_ = (same_.most_common(1)[0][0] if same_ and not col_ else None)
        if f_:  # (and that text's look: an empty style lettered it white and tiny)
            twin_ = next(v for kk, v in out.items() if v['font'] == f_ and blocks[order[kk - 1]].get('role') == rk_)
            out[k + 1] = dict(twin_, text=blocks[order[k]].get('source') or '', group=0, by='role')
    if new_memory:
        fontpick.save_memory(fonts_memory_path(project), new_memory); chown(fonts_memory_path(project))
    makedirs_for(fp)
    json.dump({'v': FONTS_VERSION, 'raw_mtime': os.path.getmtime(raw), 'boxes': boxes, 'blocks': {str(k): v for k, v in out.items()}},
              open(fp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    chown(fp)
    return out


def fit_langs(c, project, ch, pg, blocks, order, langs, page_bgr, raw, work, log=print):
    """Each language's texts kept in their balloons (fit_group) on the cleaned page, where each original was; the
    captions laid out to their box already (one size for all of them) are left as they are."""
    s_ = page_scale(page_bgr.shape[1], max(1, rd(raw).shape[1]))
    raw_boxes = {n: [v * s_ for v in blocks[i]['box']] for n, i in enumerate(order, 1)}
    for lang in langs:
        # (a caption not in a box is on the art: no balloon to keep to; p049's were shrunk to 73% for a «balloon» the
        # drawing made round them)
        on_art = {n for n, i in enumerate(order, 1) if blocks[i].get('kind') == 'narration' and n not in _BOXED}
        names = [x['name'] for x in tree(c).get(f'lang_{lang}', {}).get('children', []) if fragment_n(x['name']) not in _BOXED | on_art]
        fit_group(c, project, ch, pg, f'lang_{lang}', work, log, page_img=page_bgr, raw_boxes=raw_boxes, names=names or ['-'])


_BOXED = set()  # fragments laid out to their caption box (type_langs)


def type_langs(c, project, ch, pg, blocks, order, langs, page_png, raw, work, base, log=print, fonts=None, fit=True):
    """The AI reading's texts typeset in each of `langs` (their groups emptied first), each told to Capikoma. Each
    text takes the font and style the fonts step chose for it (pick_fonts), else its role's font."""
    import fontpick
    wait_translations(project, ch, pg)
    refresh_joined(blocks)
    _BOXED.clear()
    roles = font_roles(project)
    style = work_text_style(project)
    if isinstance(fonts, tuple):
        # started in a thread by cmd_auto
        fonts[0].join()
        if 'e' in fonts[1]:
            log(f"fonts step failed ({fonts[1]['e']}): the roles' fonts are used")
        fonts = fonts[1].get('r') or {}
    elif fonts is None:
        fonts = pick_fonts(project, ch, pg, raw, blocks, order, langs, base, work, log)
    used = {}
    page_bgr = rd(page_png)
    page_gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    page_gray = waiting_letters_white(project, ch, pg, page_gray)
    sx_ = page_scale(page_bgr.shape[1], max(1, rd(raw).shape[1]))
    _rug = []

    _rb = []

    def raw_bgr():
        if not _rb:
            _rb.append(rd(raw))
        return _rb[0]

    def raw_up_gray():
        if not _rug:
            g_ = cv2.cvtColor(rd(raw), cv2.COLOR_BGR2GRAY)
            _rug.append(cv2.resize(g_, (page_gray.shape[1], page_gray.shape[0]), interpolation=cv2.INTER_LINEAR) if sx_ > 1 else g_)
        return _rug[0]
    for lang in langs:
        for x in tree(c).get(f'lang_{lang}', {}).get('children', []):
            c.run('layer.select', layer=x['id']); c.run('layer.delete')
        items = []
        for i in order:
            b = blocks[i]
            role = b.get('role') if b.get('role') in roles else 'dialogue'
            used.setdefault(role, roles[role])
            it = {'box': b['box'], 'text': b.get(lang) or b.get(base) or '', 'font': roles[role], **style}
            fe = fonts.get(len(items) + 1)
            if fe:
                it.update(fontpick.item_style(fe, font_file(fe['font'])))
                # a letter height no line of it could have (measured on a screentone's dots: FLIP came out 4 px):
                # the size of the OCR's lines instead
                rl_ = b.get('read_lines') or b.get('lines') or []
                qh_ = [ocr.quad_frame(q)[3] for q in (b.get('quads') or []) if q and len(q) == 8]
                # (a tilted line's upright box is far taller than its letters: its own height, from its quad)
                lh_ = float(np.median(qh_)) if qh_ else float(np.median([l[3] - l[1] for l in rl_])) if rl_ else 0
                cap_ = ((fe.get('style') or {}).get('cap') or 0)
                if lh_ and it.get('size') and cap_ < 0.3 * lh_:
                    it['size'] = round(0.7 * lh_ / fontpick.cap_ratio(font_file(it['font'])), 2)
                    it.pop('leading', None)
            src_l = str(b.get('source') or '').split('\n')
            if len(src_l) >= 2 and src_l[0].rstrip().endswith(':') and ':' in it['text'] and '\n' not in it['text'].split(':', 1)[0]:
                # (a title's line ends at its colon as the raw's: PROLOGUE: / THE FLAME-COVERED MAN, the owner's p068)
                head_, tail_ = it['text'].split(':', 1)
                it.update(text=head_ + ':\n' + ' '.join(tail_.split()), keep_breaks=True)
            tl_ = [l.strip() for l in str(it['text'] or '').split('\n')]
            if (b.get('kind') in ('bubble', 'thought') and len(tl_) == len(src_l) >= 3 and any(re.fullmatch(r'[.…·]+', l) for l in tl_)
                    and all(len(l.replace('.', '')) <= 3 for l in tl_)):
                # (a balloon the raw letters ... / O / ...: its lines kept as they are; laid out afresh it came out
                # «... / O ...» at half the size in p042's narrow balloons)
                it['keep_breaks'] = True
            if b.get('kind') in ('bubble', 'thought') and not it.get('keep_breaks') and '\n' in (it['text'] or '') and not columns_of(b, it['text']):
                # (a balloon's lines laid out afresh like the raw's: the translation's breaks were the AI's guess,
                # and typeset kept to them at a smaller size; p020's balloons came out from 17 to 26 px)
                it['text'] = ' '.join(re.sub(r'(\w)-\n(\w)', r'\1\2', it['text']).split())  # (a word cut at a line's end whole again)
            if b.get('kind') in ('bubble', 'thought') and not it.get('keep_breaks'):
                # (a word between its dots, «...MA...», in pieces the layout can break: one unbreakable word ran out
                # of p041's narrow balloon)
                # (its lines joined first: «...A / ...» read with its dots on the word's line came out at the box's 79 px)
                # (one word only: «...DESPUÉS DE QUE LLEGARON...» lost its spaces and came out as one word at 11 px)
                one_w_ = len(re.findall(r'[^\s.…]+', it['text'] or '')) == 1
                m_ = re.fullmatch(r'([.…]+)([^\s.…]+)([.…]+)', re.sub(r'\s+', '', it['text'] or '')) if one_w_ else None
                if m_:
                    x0b_, y0b_, x1b_, y1b_ = [int(v) for v in b['box']]
                    lh_ = None
                    if (y1b_ - y0b_) >= 1.3 * (x1b_ - x0b_):
                        # (a tall balloon: a line each as the raw's dots over and under, at its letter's own height, the
                        # tallest mark inside that isn't its outline: measured on the balloon's box it came out 113 px)
                        # (in the box and a margin: a box tight to the letters cut them off the measure, and p067's
                        # «...MUE...» took its dots' height, 13 px)
                        mg_ = int(0.3 * (x1b_ - x0b_)) + 4
                        g_ = cv2.cvtColor(rd(raw), cv2.COLOR_BGR2GRAY)[max(0, y0b_ - mg_):y1b_ + mg_, max(0, x0b_ - mg_):x1b_ + mg_]
                        nn_, _, st_, _ = cv2.connectedComponentsWithStats((g_ < 100).astype(np.uint8), 8)
                        hs_ = [st_[c, 3] for c in range(1, nn_) if st_[c, 3] < 0.45 * g_.shape[0] and st_[c, 2] < 0.6 * g_.shape[1]
                               and st_[c, 0] > 0 and st_[c, 1] > 0 and st_[c, 0] + st_[c, 2] < g_.shape[1] and st_[c, 1] + st_[c, 3] < g_.shape[0]]
                        lh_ = max(hs_) if hs_ else None
                    if lh_ and lh_ >= 10:
                        sz_ = lh_ / (fontpick.cap_ratio(font_file(it['font'])) or 0.7)
                        # (no wider than the balloon lets its word: p067's MUE at the D's height did not fit at all)
                        # (the balloon's white across the box's middle rows, between its outlines)
                        gr_ = cv2.cvtColor(rd(raw), cv2.COLOR_BGR2GRAY)
                        cxb_ = (x0b_ + x1b_) // 2
                        ws_ = []
                        for yy_ in range(y0b_ + (y1b_ - y0b_) // 3, y1b_ - (y1b_ - y0b_) // 3, 3):
                            row_ = gr_[yy_] < 100
                            l_ = cxb_
                            while l_ > 0 and not row_[l_ - 1:l_ + 1].all():
                                l_ -= 1
                            r_ = cxb_
                            while r_ < len(row_) - 1 and not row_[r_:r_ + 2].all():
                                r_ += 1
                            ws_.append(r_ - l_)
                        cw_ = max(1.2 * (x1b_ - x0b_), float(np.median(ws_)) if ws_ else 0.0)
                        cw_ = min(cw_, 4.0 * (x1b_ - x0b_))
                        try:
                            from PIL import ImageFont
                            ww_ = ImageFont.truetype(font_file(it['font']), 100).getlength(m_.group(2)) / 100
                            if ww_ > 0:
                                sz_ = min(sz_, 0.85 * cw_ / ww_)
                        except Exception:  # noqa: BLE001
                            pass
                        it.update(text='\n'.join(m_.groups()), keep_breaks=True, lock=True, leading=1.0, dots_word=True, col_words=True,
                                  size=round(sz_, 1))
                    else:
                        it['text'] = ' '.join(m_.groups())
            if b.get('whole_sound'):
                # (a short sound set whole in one of its raw's two pieces: inside that piece, never over a balloon by it;
                # p041's ¡PLAF! covered the O! of «...¡NO!»)
                it.update(gx=0, gy=int(0.1 * (b['box'][3] - b['box'][1])), width=round(0.95 * (b['box'][2] - b['box'][0]), 1))
                # (as wide as the raw's letters, not the reading's box: p041's box ran past the panel's diagonal border and
                # ¡PLAF! went over into the next panel)
                try:
                    rl_w = letters_run(rd(raw), [int(v) for v in b['box']], letters=True) or []
                    if len(rl_w) >= 2:
                        lx0 = min(q[0] - q[2] / 2 for q in rl_w); lx1 = max(q[0] + q[2] / 2 for q in rl_w)
                        if lx1 - lx0 > 20:
                            it.update(width=round(min(float(it['width']), 1.05 * (lx1 - lx0)), 1), cx=round((lx0 + lx1) / 2, 1))
                except Exception:  # noqa: BLE001
                    pass
                # (and no wider than that piece at its size: at 302 px the whole ¡PLAF! ran over «...¡NO!» again)
                try:
                    from PIL import ImageFont
                    sz0_ = float(it.get('size') or 0)
                    if sz0_ > 0:
                        tw_ = ImageFont.truetype(font_file(it['font']), 100).getlength(str(it['text'] or '').replace('\n', '')) / 100 * sz0_
                        if tw_ > float(it['width']):
                            it['size'] = round(sz0_ * float(it['width']) / tw_, 1)
                except Exception:  # noqa: BLE001
                    pass
            if not fe and b.get('role') == 'sound' and not it.get('size'):
                # (a sound the fonts step couldn't measure, its letters at a slant: as tall as its letters, the OCR
                # line's short side or a share of its box; p006's THOK came out at the default 14 px)
                rl_ = b.get('read_lines') or b.get('lines') or []
                lh_ = float(np.median([min(l[2] - l[0], l[3] - l[1]) for l in rl_])) if rl_ else 0.6 * min(b['box'][2] - b['box'][0], b['box'][3] - b['box'][1])
                it['size'] = round(0.85 * lh_ / (fontpick.cap_ratio(font_file(it['font'])) or 0.7), 1)
                # (and its letters' colour, dark or light as the raw's, ringed in the other; its default came out white
                # on the white page)
                _, dk_ = piece_letters(rd(raw), [int(v) for v in b['box']], 1, want_dark=True)
                if dk_ is not None:
                    it['color'] = [0, 0, 0] if dk_ else [255, 255, 255]
                    it['stroke'] = {'size': round(max(2.0, 0.06 * lh_), 1), 'color': '#ffffff' if dk_ else '#000000'}
            # (a balloon the raw letters a letter a line, P / L / E / A / S / E / ..., its translation of a few words:
            # a word a line and its dots on one of their own, the column's shape; «POR / FAVOR...» came out 22 px
            # against the owner's 27)
            src_c_ = [l for l in str(b.get('source') or '').split('\n') if l.strip()]
            wds_ = str(it['text'] or '').split()
            if (b.get('kind') in ('bubble', 'thought') and len(src_c_) >= 4 and all(len(re.sub(r'\W', '', l)) <= 1 for l in src_c_)
                    and 2 <= len(wds_) <= 3 and not it.get('keep_breaks')):
                m_d = re.match(r'^(.*?)([.…]+)$', wds_[-1])
                lines_ = wds_[:-1] + ([m_d.group(1), m_d.group(2)] if m_d and m_d.group(1) else [wds_[-1]])
                it.update(text='\n'.join(lines_), keep_breaks=True, col_words=True)
            col_ = None if it.pop('dots_word', None) else column_text(b, it['text'])
            if col_:
                # (a shout lettered as a column, a letter a line, stays a column, its ¡ ! too: the owner's rule 4,
                # Fire Punch p067's A/A/H! came out as a tiny ¡AAH! across the narrow balloon)
                # (its letters as wide as the raw's column: a letter's width is about its height)
                # (and its letters a line each in the column's height: ¡AYYYYY! has a letter more than OWWWWW!)
                cw_, ch_ = b['box'][2] - b['box'][0], b['box'][3] - b['box'][1]
                if b.get('kind') in BALLOON_KINDS:
                    # (a balloon's column has the balloon's height, not the raw's box: p013's ¡¿MMF?! came out tiny)
                    ch_ = 1.6 * ch_
                # (a letter a line kept to its column's sides: p042's little balloon has a gap at a corner, the flood went out into
                # the white drawing beside it and its O came out 19 px off to one side)
                one_ = all(len(re.sub(r'\W', '', l)) <= 1 for l in str(b.get('source') or '').split('\n'))
                it.update(text=col_, keep_breaks=True, width=round(cw_ * 1.2, 2), leading=1.0, **({'gx': max(4, int(0.2 * cw_))} if one_ else {}),
                          gy=int((0.35 if b.get('kind') in BALLOON_KINDS else 0.1) * ch_),
                          size=round(min(0.8 * cw_ / (fontpick.cap_ratio(font_file(it['font'])) or 0.7), 1.15 * ch_ / max(1, col_.count('\n') + 1)), 1))
            tilt_ = block_tilt(b)
            tall_ = (b['box'][3] - b['box'][1]) > 2 * (b['box'][2] - b['box'][0])
            # (a sound or shout on the art the OCR read a part of: as wide as its box, not that part; p057's laugh
            # read only HA!, 91 px for ¡JA JA JAJAJA!, set at half the size)
            if (b.get('role') in ('sound', 'shout') and b.get('kind') not in BALLOON_KINDS and b.get('lines')
                    and not it.get('keep_breaks') and not tall_):
                lw_ = max(l[2] for l in b['lines']) - min(l[0] for l in b['lines'])
                bw_ = b['box'][2] - b['box'][0]
                if lw_ < 0.5 * bw_:
                    it['width'] = round(max(float(it.get('width') or 0), 1.1 * bw_), 2)
                    it['free'] = True  # (on the art: it may spread sideways as a letterer lets it)
            if b.get('grown'):
                # (a sound grown over the rest of its letters: as tall as they are, p006's ¡TOC! came out at half THOK)
                gh_ = 0.8 * max(q[3] - q[1] for q in b['grown'])
                sz_ = round(0.8 * gh_ / (fontpick.cap_ratio(font_file(it['font'])) or 0.7), 1)
                if sz_ > float(it.get('size') or 0):
                    it['size'] = sz_; it.pop('leading', None)
                # (and as wide as its letters run, not the OCR's line: p057's laugh read only HA!, 91 px for
                # ¡JA JA JAJAJA!, set at half the size)
                if not it.get('keep_breaks'):
                    gw_ = max(q[2] for q in b['grown']) - min(q[0] for q in b['grown'])
                    it['width'] = round(max(float(it.get('width') or 0), 1.15 * gw_), 2)
            # (a grown sound's letters stand up along their row, p006's THOK: lettered upright, as the owner did)
            if b.get('role') == 'sound' and not b.get('grown') and ((tilt_ is None and not b.get('lines')) or (tall_ and not it.get('keep_breaks'))):
                # (a box grown over the rest of its letters: their row's angle, the OCR's line was a part of it)
                tilt_ = sound_tilt(raw_bgr(), b) or tilt_
            if tilt_ is not None and (not it.get('rotate') or abs(tilt_) > abs(float(it['rotate'])) + 5):
                # handwriting at an angle (the OCR's tilted lines), a sound drawn on a slant (its letters' row): lettered
                # at its angle; the fonts step's few degrees lose to it (p048's FWOOSH at 31° came out at 4.7°)
                it['rotate'] = tilt_
                if b.get('role') == 'sound' and abs(tilt_) >= 20:
                    # (laid out level, then turned: its line as long as the box's diagonal, not its upright width;
                    # p061's steep PLINKs came out at half the raw's size)
                    bw_, bh_ = b['box'][2] - b['box'][0], b['box'][3] - b['box'][1]
                    dg_ = float(np.hypot(bw_, bh_)) * 0.9
                    it.update(width=round(dg_, 1), gx=int(max(it.get('gx') or 0, (dg_ - bw_) / 2)), gy=int(max(it.get('gy') or 0, (dg_ - bh_) / 2, 0)))
            if not it['text']:
                # lettering only the OCR saw (no translation): erased, its text is the person's
                log(f'warning: {lang} fragment {len(items) + 1}: no text to typeset (OCR only: {(b.get("source") or "")[:60]!r})')
            cxy_ = ((b['box'][0] + b['box'][2]) / 2 * sx_, (b['box'][1] + b['box'][3]) / 2 * sx_)
            # (on the page being typeset, else on the raw: the quick fill beside Manga LaMa hides some boxes)
            bpx_ = [v * sx_ for v in b['box']]
            reg_ = region_for_box(page_gray, bpx_)
            if reg_ is None:
                reg_ = region_for_box(raw_up_gray(), bpx_)
            in_bal = reg_ is not None
            if not in_bal and b.get('kind') in ('bubble', 'thought'):
                # a balloon with a thin, light outline (the flood leaks out of it, or its rim isn't dark enough): its
                # ellipse fitted to the outline, when one is drawn round the text (ESO... came out as free text, small)
                e0_ = find_balloon(raw_bgr(), (b['box'][0] + b['box'][2]) / 2, (b['box'][1] + b['box'][3]) / 2)
                bx_ = b['box']
                if e0_ and e0_.get('ellipse') and np.pi * e0_['ellipse'][2] * e0_['ellipse'][3] >= 1.2 * (bx_[2] - bx_[0]) * (bx_[3] - bx_[1]):
                    reg_ = np.zeros(page_gray.shape, np.uint8)
                    e_ = e0_['ellipse']
                    cv2.ellipse(reg_, (int(e_[0] * sx_), int(e_[1] * sx_)), (int(e_[2] * sx_), int(e_[3] * sx_)), float(e_[4]), 0, 360, 1, -1)
                    in_bal = True
            if in_bal:
                # (a balloon is bigger than its text: a region smaller than the box is the letters' own outline,
                # FLIP's white rim, and the text shrank to fit inside it)
                y0_, y1_, x0_, x1_ = bbox_of(reg_)
                if (x1_ - x0_) * (y1_ - y0_) < 1.2 * (bpx_[2] - bpx_[0]) * (bpx_[3] - bpx_[1]):
                    in_bal = False
            if in_bal and b.get('kind') == 'narration':
                # (a region many times the text is the panel's ground around a caption drawn on it, not its box:
                # a white caption on a black panel was laid out over the face beside it)
                y0_, y1_, x0_, x1_ = bbox_of(reg_)
                bw_, bh_ = (b['box'][2] - b['box'][0]) * sx_, (b['box'][3] - b['box'][1]) * sx_
                if (x1_ - x0_) * (y1_ - y0_) > 3 * max(1, bw_ * bh_) and ((x1_ - x0_) > 1.6 * bw_ or (y1_ - y0_) > 1.6 * bh_):
                    in_bal = False
                # (and a region that fills little of its box is the letters' own white ring on the drawing, not a caption
                # box: p049's «TO DISTRACT MYSELF» on the dark ground was laid out small inside its halo)
                elif (reg_[y0_:y1_, x0_:x1_] > 0).mean() < 0.75:
                    in_bal = False
                else:
                    # (a caption box is light paper in the raw too: one the clean made, Manga LaMa's white over the
                    # tone where ringed letters were, is no box; p049's «TO DISTRACT MYSELF» was set small inside it)
                    rg_ = cv2.cvtColor(raw_bgr(), cv2.COLOR_BGR2GRAY)
                    bx0_, by0_, bx1_, by1_ = [int(v) for v in b['box']]
                    zone_ = rg_[max(0, by0_):by1_, max(0, bx0_):bx1_]
                    if zone_.size and (zone_ > 200).mean() < 0.55:
                        in_bal = False
            if b.get('kind') == 'narration' and in_bal:
                # a caption box: the text fills the box (a little inside its edges) as the original does, not the
                # rectangle of the original's letters (a longer translation came out half the size)
                y0_, y1_, x0_, x1_ = bbox_of(reg_)
                mx_, my_ = 0.08 * (x1_ - x0_), 0.05 * (y1_ - y0_)
                _BOXED.add(len(items) + 1)
                it.update(box=[int((x0_ + mx_) / sx_), int((y0_ + my_) / sx_), int((x1_ - mx_) / sx_), int((y1_ - my_) / sx_)],
                          area='box', gx=0, gy=0, shape='box', width=round((x1_ - x0_ - 2 * mx_) / sx_, 2),
                          # the translation's breaks were the AI's guess for the English box: laid out afresh to the box
                          text=' '.join((it['text'] or '').split()))
            elif b.get('kind') in ('free', 'title', 'note', 'narration') and not (in_bal and b.get('kind') == 'free'):
                # (a "free" text the reading saw in a balloon, a small HAH, is centred in its balloon)
                it['free'] = True
                # its line may be a little wider than the original's (another font's letters are wider: FLIP came out
                # at 20 pt for want of three pixels)
                it['width'] = round(max(it.get('width') or 0, b['box'][2] - b['box'][0]) * 1.2, 2)
                if (b.get('source') or '').count('\n') >= 2 and (it['text'] or '').count('\n') >= 2:
                    it['keep_breaks'] = True  # a caption of several lines (date / time / place) keeps them
            elif not in_bal:
                it['no_outline'] = True  # typeset.py lays it out free when its flooded area can't hold it
                # a caption on the art may be as wide as its original's box and a little more (the translation is
                # usually longer: kept to the original's widest line it broke into a column of single words)
                bw_ = b['box'][2] - b['box'][0]
                it['width'] = round(max(it.get('width') or 0, bw_) * 1.15, 2)
                if b.get('lines'):
                    # the OCR's box is the lettering itself, which usually fills its box already: no room to grow
                    # sideways (the 8 px default put the longer translation on the box's border)
                    it['gx'] = 0
            if in_bal and it.get('area') != 'box' and not it.get('free'):
                # its balloon's ellipse, when one is drawn around it: in a see-through balloon the flood stops at the
                # drawing behind (BUENOS DÍAS came out small and cut, BUE-NOS), the ellipse holds the whole inside
                bx_ = b['box']
                e_ = find_balloon(raw_bgr(), (bx_[0] + bx_[2]) / 2, (bx_[1] + bx_[3]) / 2)
                # (a balloon is bigger than its text: an ellipse smaller than the box is the letters' own outline,
                # FLIP's white rim, and the text shrank to fit inside it)
                if e_ and e_.get('ellipse') and np.pi * e_['ellipse'][2] * e_['ellipse'][3] >= 1.2 * (bx_[2] - bx_[0]) * (bx_[3] - bx_[1]) \
                        and ellipse_fits_region(e_['ellipse'], reg_, sx_):
                    it['ellipse'] = e_['ellipse']
                    # see-through: the flood found much less than the balloon drawn (the drawing shows inside it)
                    ea_ = np.pi * e_['ellipse'][2] * e_['ellipse'][3] * sx_ * sx_
                    it['_see_through'] = reg_ is not None and float(reg_.sum()) < 0.6 * ea_
            if it.get('bold') == 'auto':
                # faux bold by the raw's own weight: only when its lettering is clearly heavier than the font, at a
                # size that takes it. By place (on the drawing, see-through balloons) it set Hiyoku Renri's small
                # dialogue heavy and blotted, unlike the raw ("ni se puede leer")
                fe_ = fonts.get(len(items) + 1) or {}
                it['bold'] = fontpick.bold_by_weight(font_file(it['font']), fe_.get('style'), it.get('size'))
                # (never in a balloon: the owner's balloons are one weight, «no bold abuse»; p013's shout came out heavy
                # beside the rest)
                if b.get('kind') in BALLOON_KINDS:
                    it['bold'] = False
            it.pop('_see_through', None)
            col_ = it.get('color')
            if isinstance(col_, (list, tuple)) and len(col_) >= 3 and min(col_[:3]) > 200 and isinstance(it.get('stroke'), dict) \
                    and str(it['stroke'].get('color') or '').lower() in ('#ffffff', '#fff', 'white'):
                # (light letters on a dark ground take a dark ring, never the work's white one: p049's white captions on
                # the night came out as white blobs; the owner's are white in a black ring)
                it['stroke'] = dict(it['stroke'], color='#000000')
            # (a balloon lettered a letter to a line, P / L / E / A / S / E, its translation in words: as wide as the
            # balloon and on its middle, not on the raw's one-letter column by its edge; p056's «POR FAVOR...» came out
            # tiny on one line)
            src_l_ = [l for l in str(b.get('source') or '').split('\n') if l.strip()]
            # (a word to words, PLEASE → POR FAVOR; an interjection, MMPH, stays the column it is)
            if (in_bal and len(src_l_) >= 4 and all(len(re.sub(r'\W', '', l)) <= 1 for l in src_l_)
                    and ' ' in str(it.get('text') or '').strip()
                    and not column_text(b, it.get('text')) and reg_ is not None and reg_.any()):
                # (the balloon's own width on the column's middle row, the white run there: its region's bounds took
                # the art beside it)
                g_ = cv2.cvtColor(raw_bgr(), cv2.COLOR_BGR2GRAY)
                ccx_, ccy_ = int((b['box'][0] + b['box'][2]) / 2), int((b['box'][1] + b['box'][3]) / 2)
                row_ = g_[ccy_] > 200
                l_, r_ = ccx_, ccx_
                while l_ > 0 and row_[l_ - 1]:
                    l_ -= 1
                while r_ < len(row_) - 1 and row_[r_ + 1]:
                    r_ += 1
                if r_ - l_ > 2 * (b['box'][2] - b['box'][0]):
                    # (and a size of its own: the one measured on the column was its whole height, 107 px)
                    it.update(width=round(0.85 * (r_ - l_), 2), cx=round((l_ + r_) / 2, 1), size=round(0.29 * (r_ - l_), 1))
                    it.pop('keep_breaks', None); it.pop('leading', None)
            src_n_ = [l for l in str(b.get('source') or '').split('\n') if l.strip()]
            # (two lines too: p067's ... / DIE? as the owner's «... / ¿MUE-RES?», «MUERES?» whole came out 24 px)
            # (and a balloon whose raw cuts words itself, SOME- / THING, PRE- / CIOUS!: the owner's p020 cuts «VALIO-SO»
            # there and keeps the size; whole words came out 18 px against 25. Short lines alone are no reason: p013's
            # and p055's balloons came out cut on every other line)
            if in_bal and not column_text(b, it.get('text')) and (
                    (len(src_n_) >= 2 and max(len(l.strip(' .…')) for l in src_n_) <= 5) or any(re.search(r'\w-$', l.strip()) for l in src_n_[:-1])):
                # (its dots not counted: p067's ... / ...DIE? read so on the owner's GPU run came out one small line)
                it['narrow'] = True
            it['_reg'] = reg_ if in_bal and it.get('area') != 'box' and not it.get('free') else None
            if in_bal and b.get('kind') in ('bubble', 'thought') and it.get('area') != 'box' and not it.get('free'):
                # (the balloon the last check keeps the text in, fit_in_balloon's: typeset's flood can run into a balloon
                # joined to it and lay the words out wider than this one; the check then shrank p013's HERMANO to 69%)
                br_ = balloon_region(page_gray, *cxy_)
                if br_ is not None:
                    by0_, by1_, bx0_, bx1_ = bbox_of(br_)
                    if bx0_ <= cxy_[0] <= bx1_ and by0_ <= cxy_[1] <= by1_:
                        it['clip'] = [round(bx0_ / sx_, 1), round(by0_ / sx_, 1), round(bx1_ / sx_, 1), round(by1_ / sx_, 1)]
                        # (a small text in a big balloon may spread to most of it: the owner found p061's «¿POR QUÉ NO
                        # DISPARAS?» at 15 px «muy pequeño», set at the raw's own small width)
                        cw_b = it['clip'][2] - it['clip'][0]
                        # (a reading's box taller than its balloon, p056's PLEASE column ran 180 px past the balloon's
                        # bottom: the text centred on the balloon, not on the box; the owner: «no está centrado»)
                        # (measured on the clean page down the box's middle column: the white run its middle sits in)
                        try:
                            gp_ = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
                            mx_ = int((b['box'][0] + b['box'][2]) / 2 * sx_)
                            my_ = int((b['box'][1] + b['box'][3]) / 2 * sx_)
                            colv = gp_[:, max(0, mx_ - 3):mx_ + 4].min(axis=1) if 0 <= mx_ < gp_.shape[1] else None
                            if colv is not None and colv[my_] > 150:
                                t_ = my_
                                while t_ > 0 and colv[t_ - 1] > 100:
                                    t_ -= 1
                                u_ = my_
                                while u_ < len(colv) - 1 and colv[u_ + 1] > 100:
                                    u_ += 1
                                if (b['box'][3] - b['box'][1]) * sx_ > 1.1 * (u_ - t_) and u_ - t_ > 40:
                                    it['cy'] = round((t_ + u_) / 2 / sx_, 1)
                        except Exception:  # noqa: BLE001
                            pass
                        if it.get('width') and float(it['width']) < 0.6 * cw_b and not it.get('narrow') and not it.get('keep_breaks'):
                            it['width'] = round(0.75 * cw_b, 1)
            items.append(it)
        # (two texts in one balloon, a double balloon the flood can't cut at a neck: each its own side, typeset's
        # own_side; Fire Punch p013's «NECESITASSON FUERTES»)
        for k, it in enumerate(items):
            r_ = it.get('_reg')
            if r_ is None:
                continue
            for j, o in enumerate(items):
                if j == k or not o.get('text') or o.get('free') or o.get('area') == 'box':
                    continue
                cx_, cy_ = int((o['box'][0] + o['box'][2]) / 2 * sx_), int((o['box'][1] + o['box'][3]) / 2 * sx_)
                if 0 <= cy_ < r_.shape[0] and 0 <= cx_ < r_.shape[1] and r_[cy_, cx_]:
                    it.setdefault('mates', []).append([float(v) for v in o['box']])
        for it in items:
            it.pop('_reg', None)
        trace(stage='type', lang=lang, state='start', total=len(items), base=lang == base)
        # (a laugh drawn as one run on the art, AH HA HAHAHA!: one word of as many JA as the raw's HAs, as the owner's
        # ¡JAJAJAJAJA! of p057; «¡JA, JA, JAJAJA!» with its commas and spaces set at half the size)
        if lang == 'es':
            for n_, i in enumerate(order, 1):
                b = blocks[i]; it = items[n_ - 1]; src_ = str(b.get('source') or '').upper()
                if (b.get('kind') not in BALLOON_KINDS and b.get('role') in ('sound', 'shout') and it.get('text')
                        and re.fullmatch(r'[AH\s!¡.-]+', src_) and len(re.findall(r'HA|AH', src_)) >= 2
                        and re.fullmatch(r'[¡!JA,\s.-]+', it['text'].upper())):
                    it['text'] = '¡' + 'JA' * len(re.findall(r'HA|AH', src_)) + '!'
        # (a sound lettered in pieces across the art: its translation in as many pieces, each where the raw's piece
        # is and as tall as it; Fire Punch's BLAM and THA-DUMP were one word over the whole panel)
        in_pieces = {}
        for n_, i in enumerate(order, 1):
            b = blocks[i]; it = items[n_ - 1]
            cols = columns_of(b, it.get('text'))
            if cols:
                # (shouts lettered in columns side by side, GUUH! beside OOOH!: each line of the translation its own
                # column where the raw's is, right to left as the page reads; the owner's p007)
                cr = fontpick.cap_ratio(font_file(it['font'])) or 0.7
                subs = []
                for bx, t in cols:
                    cw_ = bx[2] - bx[0]
                    subs.append(dict(it, box=[int(v) for v in bx], text='\n'.join(re.sub(r'\s+', '', t)), keep_breaks=True, free=True, gx=int(0.2 * cw_),
                                     gy=int(0.1 * (bx[3] - bx[1])), width=round(cw_ * 1.2, 1), size=round(0.8 * cw_ / cr, 1), leading=1.0))
                in_pieces[n_] = subs
                continue
            # (a sound kept as the raw's own letters goes by pieces even when the OCR read it as a line: p055's FSSSSS)
            src_l_ = re.sub(r'[^A-Z]', '', str(b.get('source') or '').upper())
            same_ = len(src_l_) >= 3 and re.sub(r'[^A-Z]', '', str(it.get('text') or '').upper()) == src_l_
            if b.get('role') != 'sound' or (b.get('lines') and not b.get('pieces') and not same_) or not it.get('text'):
                continue
            pcs = b.get('pieces') if b.get('piece_texts') else None
            # (pieces found on the page while its clean goes on are rough, B and L A M as two on the owner's GPU run:
            # found again on the raw's own letters)
            if pcs is None:
                bx = b['box']; rimg = rd(raw)
                zone = np.zeros(rimg.shape[:2], np.uint8)
                cv2.rectangle(zone, (int(bx[0]) - 2, int(bx[1]) - 2), (int(bx[2]) + 2, int(bx[3]) + 2), 255, -1)
                _, pcs = sound_strokes((ink_in_zone(rimg, zone) > 0).astype(np.uint8), 1)
            if pcs and b.get('piece_texts'):
                # (the reading's boxes of its pieces are rough, two overlapped over p023's R R: each one's own letters' box)
                rimg0 = rd(raw)
                tight = []
                for pb in pcs:
                    m_ = piece_letters(rimg0, [int(v) for v in pb[:4]], 1)
                    if m_ is not None and m_.any():
                        ys_, xs_ = np.nonzero(m_)
                        tight.append([int(xs_.min()), int(ys_.min()), int(xs_.max()), int(ys_.max())] + list(pb[4:]))
                    else:
                        tight.append(list(pb))
                pcs = tight
            # (a sound drawn a letter to a piece, PLINK or YANK across the art: one word, not a letter of the translation
            # scattered on each, p055's ¡P / L / I / N / C! and p054's T / I; the owner's are whole words)
            # (unless the translation is the raw's own letters, one to a piece: p055's F S S S S S each where the raw
            # draws it, as the owner copies it; joined it came out one FSSSSS line over the drawing)
            if same_ and len(pcs or []) != len(src_l_):
                pcs = solid_letters(rd(raw), b['box'], len(src_l_)) or pcs
            if same_ and pcs and len(pcs) == len(src_l_) >= 3:
                # (letters on one line are a word set at a slant, PLINK down the glass: one word along them; apart
                # only when they leave the line, p055's F S S S S S staggered; p056's ¡P / L / I / N / K! came out a
                # letter each and tiny)
                c_ = np.array([((q[0] + q[2]) / 2, (q[1] + q[3]) / 2) for q in pcs], np.float32)
                hm_ = float(np.median([q[3] - q[1] for q in pcs])) or 1.0
                c0_ = c_ - c_.mean(axis=0)
                _, sv_, _ = np.linalg.svd(c0_, full_matrices=False)
                if sv_[-1] / np.sqrt(len(c_)) < 0.25 * hm_:
                    same_ = False
            if same_ and pcs and len(pcs) != len(src_l_):
                continue
            if pcs and len(pcs) >= 3 and all((len(q) > 4 and q[4] == 1) for q in pcs) and not b.get('piece_texts') and not same_:
                # (close together, a word in a row; BLAM's letters far apart across the panel keep their places)
                srt_ = sorted(pcs, key=lambda q: (q[0] + q[2]) / 2)
                gaps_ = [max(0.0, srt_[k + 1][0] - srt_[k][2]) for k in range(len(srt_) - 1)]
                mh_ = float(np.median([q[3] - q[1] for q in srt_]))
                if max(gaps_) < 1.0 * mh_:
                    continue
            cut = split_sound(b.get('source'), it['text'], pcs or [])
            # (a short sound set whole in one of its pieces, split_sound_marks: whole there; joined again with its other
            # piece it was cut back into p056's ¡T / OC!)
            wm_ = [x for x in (b.get('piece_of') or []) if x.get('whole_sound') and x.get(lang)]
            if wm_ and not any(x.get(lang) for x in b['piece_of'] if x is not wm_[0]):
                cut = [([int(v) for v in wm_[0]['box']], str(wm_[0][lang]))]
            elif b.get('piece_of') and len(b['piece_of']) >= 2 and all(re.search(r'\w', str(x.get(lang) or '')) for x in b['piece_of']):
                # (each piece translated on its own: its own text there; shared out again by letters, p048's
                # ¡BA / DU / M! came out ¡BA / D / UM!)
                cut = [([int(v) for v in x['box']], str(x[lang]).strip()) for x in b['piece_of']]
            # (a laugh drawn in pieces, AH / HA / HA / HA!: each piece its JA where the raw has it, the translation's
            # share would leave some HAs with no letters, p058's right side came out JA ¡JA! for HA HA HA!)
            pt_ = b.get('piece_texts') or []
            # (an all-laugh sound, AH HA HA ... HA!: a JA on each of the raw's own groups, whatever pieces the reading made)
            lg_ = laugh_groups(rd(raw), b['box']) if lang == 'es' and re.fullmatch(r'[AH\s!¡.-]+', str(b.get('source') or '').upper()) \
                and re.search(r'HA|AH', str(b.get('source') or '').upper()) else []
            laugh_ = lang == 'es' and re.fullmatch(r'[AH\s!¡.-]+', str(b.get('source') or '').upper()) and re.search(r'HA|AH', str(b.get('source') or '').upper())
            if laugh_ and not lg_:
                continue  # (a laugh drawn as one run: one ¡JAJAJA!, its pieces scattered p057's into ¡JA JA / JAJAJA! / !)
            if lg_:
                cut = [([int(v) for v in bx_], ('¡' if j_ == 0 else '') + 'JA' + ('!' if j_ == len(lg_) - 1 else '')) for j_, bx_ in enumerate(lg_)]
            elif lang == 'es' and pcs and len(pt_) == len(pcs) and len(pcs) >= 2 \
                    and all(re.fullmatch(r'[¡!]*(?:HA|AH|JA)+[!.]*', str(t_).upper()) for t_ in pt_) and re.search(r'J', it['text'].upper()):
                parts_ = [re.sub(r'(?:HA|AH)', 'JA', re.sub(r'[¡!.]', '', str(t_).upper())) for t_ in pt_]
                order_ = sorted(range(len(pcs)), key=lambda k_: (pcs[k_][0] + pcs[k_][2]) / 2)
                cut = []
                rimg_w = rd(raw)
                for j_, k_ in enumerate(order_):
                    # (a piece over two of the raw's HAs, apart: a JA each, p058's right side came out JA'A)
                    wg_ = word_groups(rimg_w, pcs[k_])
                    if len(wg_) > 1 and len(re.findall('JA', parts_[k_])) <= 1:
                        cut += [(bx_, 'JA') for bx_ in wg_]
                    else:
                        cut.append(([int(v) for v in pcs[k_][:4]], parts_[k_]))
                cut = [(bx_, ('¡' if j_ == 0 else '') + p_.strip('¡!') + ('!' if j_ == len(cut) - 1 else '')) for j_, (bx_, p_) in enumerate(cut)]
            if same_ and pcs and len(pcs) == len(src_l_):
                # (the raw's own letters, one to each of its pieces: p055's F S S S S S)
                cut = [([int(v) for v in q[:4]], l_) for q, l_ in zip(sorted(pcs, key=lambda q: q[0]), src_l_)]
                # (in the candidate whose letters are as wide as the raw's: the condensed marker made its round S thin)
                # (as heavy too, the share of its box the ink fills, and as upright: among the group's candidates, else the
                # library's onomatopoeia fonts; p055's solid upright S came out a brush texture, then an italic)
                cands_ = list((fonts.get(n_) or {}).get('candidates') or [])
                g_ = cv2.cvtColor(rd(raw), cv2.COLOR_BGR2GRAY)
                ch_ = max(set(src_l_), key=src_l_.count)
                want_ = np.median([letter_look(g_[int(q[1]):int(q[3]), int(q[0]):int(q[2])] < 90) for q in pcs], axis=0)
                def far_(f_):
                    lk_ = glyph_look(f_, ch_)
                    if lk_ is None or missing_glyphs(f_, src_l_):
                        return None
                    return abs(np.log(max(0.05, lk_[0]) / max(0.05, want_[0]))) + 2 * abs(lk_[1] - want_[1]) + abs(lk_[2] - want_[2])
                best_ = min(((d_, f_) for f_ in cands_ for d_ in [far_(f_)] if d_ is not None), default=None)
                if best_ is None or best_[0] > 0.4:
                    # (the library only when none of the team's is close: p056's FSS kept the team's brush)
                    lib_ = min(((d_, f_) for f_ in sound_library_fonts() if f_ not in cands_ for d_ in [far_(f_)] if d_ is not None), default=None)
                    if lib_ and (best_ is None or lib_[0] < best_[0] - 0.1):
                        best_ = lib_
                if best_ and best_[1] != it.get('font'):
                    log(f'{lang} fragment {n_}: {os.path.basename(best_[1])} for its letters as wide as the raw\'s')
                    it['font'] = best_[1]
            if not cut:
                continue
            cr = fontpick.cap_ratio(font_file(it['font'])) or 0.7
            subs = []
            # (the pieces' own colour, the raw's letters' ink; the block's measured look (a ring, a turn) was of the
            # whole panel, BLAM's came out white letters in an 84 px black ring)
            rimg_ = rd(raw)
            for k_ in ('stroke', 'rotate', 'skew'):
                it.pop(k_, None)
            for bx, part in cut:
                # (its letters dark or light as the raw's, ringed in the other: DU's white letters on the black panel
                # came out black on black)
                _, dk_ = piece_letters(rimg_, bx, 1, want_dark=True)
                if lg_:
                    dk_ = True  # (a laugh's groups are the raw's dark strokes: tight boxes read them as light, p058)
                it.pop('stroke', None)
                if dk_ is not None:
                    it['color'] = [0, 0, 0] if dk_ else [255, 255, 255]
                    it['stroke'] = {'size': round(max(2.0, 0.05 * (bx[3] - bx[1])), 1), 'color': '#ffffff' if dk_ else '#000000'}
                h_ = bx[3] - bx[1]; w_ = bx[2] - bx[0]
                # (as tall as the raw's piece; a slanted letter's box is taller than the letter)
                subs.append(dict(it, box=[int(v) for v in bx], text=part, size=round(0.85 * min(h_, 1.6 * w_ / max(1, len(part.strip('¡¿!?')))) / cr, 1),
                                 free=True, gx=int(0.5 * w_ + 0.3 * h_ * len(part)), gy=int(0.15 * h_), width=round(w_ * 1.5 + 0.9 * h_ * len(part), 1), keep_breaks=False))
                subs[-1].pop('leading', None)
            if same_ and len(subs) == len(src_l_) >= 3:
                # (the raw's letters one to a piece start at one size, the median's: two of p055's S came out a third smaller)
                md_ = float(np.median([x['size'] for x in subs])) / 0.85  # (as tall as the raw's letter, as the owner's)
                for x in subs:
                    # (at its piece's middle: measured on the hatching under it, two came out a letter lower and smaller)
                    x.update(size=round(md_, 1), cx=round((x['box'][0] + x['box'][2]) / 2, 1), cy=round((x['box'][1] + x['box'][3]) / 2, 1))
            in_pieces[n_] = subs
        steps = typeset_items(project, ch, pg, lang, items, page_png, raw, work)
        # (a text locked at its raw's size that doesn't fit: a step smaller each time, never left out; p067's «...MUE...»
        # at the D's height did not fit its corner of the balloon and the balloon came out empty)
        for k, it in enumerate(items):
            if steps[k].get('error') and it.get('lock') and it.get('size') and it.get('text'):
                for f_ in (0.85, 0.7, 0.55):
                    st2 = typeset_items(project, ch, pg, lang, [dict(it, size=round(float(it['size']) * f_, 1))], page_png, raw, work)[0]
                    if not st2.get('error'):
                        steps[k] = st2
                        log(f'{lang} fragment {k + 1}: set at {f_:.0%} of its size to fit')
                        break
        piece_steps = {n_: typeset_items(project, ch, pg, lang, subs, page_png, raw, work) for n_, subs in in_pieces.items()}
        _BOXED.update(in_pieces)
        # the page's captions at one size: their median, each laid out again at it (locked); one the median doesn't fit
        # keeps its own (the smallest set them all: one narrow «...HAMBRE...» box left p057's captions unreadable)
        caps_ = [k for k, it in enumerate(items) if it.get('shape') == 'box' and it.get('area') == 'box' and not steps[k].get('error')]
        if len(caps_) >= 2:
            med_ = float(np.median([steps[k]['size'] for k in caps_]))
            odd_ = [k for k in caps_ if abs(steps[k]['size'] - med_) > 0.04 * med_]
            if odd_:
                again_ = typeset_items(project, ch, pg, lang, [dict(items[k], size=round(med_, 2), lock=True) for k in odd_], page_png, raw, work)
                for k, st2 in zip(odd_, again_):
                    if not st2.get('error'):
                        steps[k] = st2; items[k] = dict(items[k], size=round(med_, 2), lock=True)
                log(f'{lang}: captions set at one size ({med_:.1f} pt) where it fits')
        # (the page's captions on the art at one size too, the median's: p049's came out from 22 to 37 pt, the owner's
        # are all one size; one stays smaller only where the median doesn't fit)
        art_ = [k for k, it in enumerate(items) if it.get('free') and blocks[order[k]].get('kind') == 'narration'
                and (k + 1) not in in_pieces and not steps[k].get('error') and it.get('text')]
        if len(art_) >= 3:
            med_a = float(np.median([steps[k]['size'] for k in art_]))
            low_ = [k for k in art_ if steps[k]['size'] < 0.92 * med_a]
            if low_:
                again_a = typeset_items(project, ch, pg, lang, [dict(items[k], size=round(med_a, 2)) for k in low_], page_png, raw, work)
                for k, st2 in zip(low_, again_a):
                    if not st2.get('error') and st2['size'] > steps[k]['size']:
                        steps[k] = st2
                log(f'{lang}: {len(low_)} caption(s) on the art set again at the page\'s size ({med_a:.1f})')
        # (the page's balloons of one role and font at one size, the median's, as a letterer sets a tag: the owner's
        # "para los globos del mismo tipo el mismo tamaño"; one stays smaller only where the median doesn't fit)
        by_ = {}
        for k, it in enumerate(items):
            if (n_ := k + 1) in in_pieces or steps[k].get('error') or not it.get('text') or it.get('free') or it.get('area') == 'box' or it.get('keep_breaks'):
                continue
            b_ = blocks[order[k]]
            # (every balloon of one font together, shouts too: the owner's balloons of a page are one size)
            if b_.get('kind') in ('bubble', 'thought') and b_.get('role') in ('dialogue', 'thought', 'whisper', 'shout'):
                by_.setdefault(it.get('font'), []).append(k)
        # (the page's balloons laid out a word or a letter a line, columns, at one size too: the owner's p041 had
        # «...MA...» at 82 among 33 to 54, too big and touching its balloon; p056's «POR / FAVOR / ...» at 37 among 28s.
        # Their size: the other balloons' of the font, else theirs together)
        cols_ = {}
        for k, it in enumerate(items):
            b_ = blocks[order[k]]
            if (it.get('col_words') or it.get('keep_breaks')) and b_.get('kind') in ('bubble', 'thought') and not steps[k].get('error') \
                    and it.get('text') and (k + 1) not in in_pieces and b_.get('role') != 'sound':
                cols_.setdefault(it.get('font'), []).append(k)
        for f_, cks in cols_.items():
            ref_ = [steps[k]['size'] for k in by_.get(f_, [])] or [steps[k]['size'] for k in cks]
            if len(ref_) < 2:
                continue
            med_c = float(np.median(ref_))
            for k in cks:
                sz_ = steps[k]['size']
                if sz_ > 1.15 * med_c or sz_ < 0.8 * med_c:
                    st3 = typeset_items(project, ch, pg, lang, [dict(items[k], size=round(med_c, 2), lock=True)], page_png, raw, work)[0]
                    if not st3.get('error'):
                        steps[k] = st3
        for ks in by_.values():
            if len(ks) < 3:
                continue
            # (the size most of them reach, the upper quarter's: the median pulled the balloons with room back to the
            # cramped ones' size, p027's «MI NOMBRE ES DOMA.» small in its big balloon; one that can't reach it keeps its own)
            med = float(np.percentile([steps[k]['size'] for k in ks], 50))
            # (only the ones short of it come up: a big balloon keeps its bigger text, the owner's p028 BEHEMDORG)
            odd = [k for k in ks if steps[k]['size'] < 0.92 * med]
            if not odd:
                continue
            # (at that size exactly: let grow, p027's «MI NOMBRE ES DOMA.» came back at 39 against the page's 30 and was
            # thrown out, left at 27; one it doesn't fit keeps its own)
            # (its lines as wide and as many as the balloon lets them, not the raw's text: p013's «ARTICULACIONES» at the
            # page's size is wider than the English line was, in a balloon with room to spare, and stayed at 19 against 26)
            # (at the page's size, else a little under it: p013's «¡ESTÁS DELICIOSO, HERMANO!» doesn't take 25.5 in its
            # narrow balloon and stayed at 19 when 23 fits)
            todo_ = list(odd)
            for f_ in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65):
                if not todo_:
                    break
                # (as wide as its balloon lets, not only the raw's text: p061's small «WHY AREN'T YOU SHOOTING?» in a big
                # balloon stayed at 15 against the page's 28, the owner: «muy pequeño»)
                wide_ = lambda it_: max(float(it_.get('width') or 0) * 1.35, 0.75 * (it_['clip'][2] - it_['clip'][0]) if it_.get('clip') else 0)  # noqa: E731
                again = typeset_items(project, ch, pg, lang, [dict(items[k], size=round(med * f_, 2), lock=True, tight=True,
                                                                   **({'width': round(wide_(items[k]), 1)} if items[k].get('width') else {}),
                                                                   **({'gy': max(int(items[k].get('gy') or 0), int(0.45 * ((items[k]['clip'][3] - items[k]['clip'][1]) - (items[k]['box'][3] - items[k]['box'][1]))))}
                                                                      if items[k].get('clip') else {})) for k in todo_], page_png, raw, work)
                left_ = []
                for k, st2 in zip(todo_, again):
                    # (not at the price of a word cut in two: «NECESI-TAS» at the page's size; it keeps its own)
                    # (a cut the text didn't have, never for the page's size: p013's ARTICULACIONES, DELICIOSO; a narrow
                    # balloon takes it, the owner's VALIO-SO, TAM-BIÉN: whole, p013's came out tiny)
                    cut_ = any(str(l).endswith('-') for l in st2.get('lines') or []) and not any(str(l).endswith('-') for l in steps[k].get('lines') or []) \
                        and not items[k].get('narrow')
                    if not st2.get('error') and not cut_ and abs(st2['size'] - med) < abs(steps[k]['size'] - med):
                        steps[k] = st2
                    elif st2.get('error') or cut_:
                        left_.append(k)
                todo_ = left_
            log(f'{lang}: {len(odd)} balloon(s) set again at the page\'s size ({med:.1f})')
        if os.environ.get('CAPIKOMA_SIZES'):
            for n, st_ in enumerate(steps, 1):
                log(f'SIZE {n} {blocks[order[n - 1]].get("role")} {st_.get("size")} {"|".join(st_.get("lines") or [])[:60]}')
        for n, st_ in enumerate(steps, 1):
            if not items[n - 1]['text']:
                continue
            if st_.get('error'):
                log(f'{lang} fragment {n}: {st_["error"]}'); continue
            if n in piece_steps and any(p_.get('error') for p_ in piece_steps[n]):
                log(f'{lang} fragment {n}: its pieces failed ({[p_.get("error") for p_ in piece_steps[n] if p_.get("error")][0]}): lettered whole')
            if n in piece_steps and not any(p_.get('error') for p_ in piece_steps[n]):
                for k_, p_ in enumerate(piece_steps[n], 1):
                    add_text(c, tree(c)[f'lang_{lang}']['id'], p_['steps'], f'fragment_{n}_{k_}')
                log(f'{lang} fragment {n}: a sound in {len(piece_steps[n])} pieces ({" / ".join(x["text"] for x in in_pieces[n])})')
                trace(stage='type', lang=lang, n=n, box=blocks[order[n - 1]]['box'], text=(items[n - 1]['text'] or '')[:400])
                continue
            add_text(c, tree(c)[f'lang_{lang}']['id'], st_['steps'], f'fragment_{n}_1')
            trace(stage='type', lang=lang, n=n, box=blocks[order[n - 1]]['box'], text=(items[n - 1]['text'] or '')[:400])
        if fit:
            fit_langs(c, project, ch, pg, blocks, order, [lang], page_bgr, raw, work, log)
        if lang == base:
            import script
            added = script.learn_fonts(proj_dir(project), used)
            if added:
                log(f'fonts kept in the tags: {added}')
                trace(stage='fonts', added=added)


SFX_SCHEMA = {'type': 'object', 'properties': {'layers': {'type': 'array', 'items': {'type': 'object', 'properties': {
    'layer': {'type': 'string'}, 'box': {'type': 'array', 'items': {'type': 'number'}}, 'angle': {'type': 'number'}},
    'required': ['layer', 'box', 'angle'], 'additionalProperties': False}}}, 'required': ['layers'], 'additionalProperties': False}
SFX_PROMPT = """Each image is one ORIGINAL sound effect drawn on a manga page (image 1, image 2, ... in order). We translated
it and letter the translation where the original's letters sit, one text layer per piece listed below with the image it
belongs to (and that image's size in pixels) and the original letters it replaces. For each layer give the box the
ORIGINAL letters it replaces fill in its image, as [x0, y0, x1, y1] in pixels of that image (tight around those letters
only, inside the image), and the angle of their baseline in degrees (0 upright, + turned clockwise, -90 to 90). Layers: {layers}"""


def letters_run(img, box, letters=False):
    """The angle (degrees, + clockwise) a sound's letters run along inside `box` of the raw: the line through the
    middles of its big strokes (each letter's own lean left out, which the ink's principal axis took: p062's FLOP
    of leaning letters going down to the right read -70); None with fewer than two letters. `letters`: the letters
    themselves instead, [(middle x, middle y, w, h)] left to right (raw px)."""
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    g = img[y0:y1, x0:x1]
    if g.size == 0:
        return None
    g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY) if g.ndim == 3 else g
    ink = (g < 90).astype(np.uint8)
    # (the letters' solid strokes: the drawing's lines, the tone's dots and the panel border opened away; ink_in_zone
    # took p062's art under the border and left out the F and L above it)
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    r = min(25, max(2, int(0.5 * np.percentile(dist[dist > 0], 95)))) if (dist > 0).any() else 2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, k)
    n, _lab, st, cen = cv2.connectedComponentsWithStats(ink, 8)
    if n < 3:
        return None
    big = st[1:, cv2.CC_STAT_AREA].max()
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.2 * big]
    if len(keep) < 2:
        return None
    if letters:
        # (letter-sized marks only: the drawing's strokes left by the opening, p055's thin folds of the trousers, out)
        mh, mw = float(np.median(st[keep, 3])), float(np.median(st[keep, 2]))
        keep0 = keep
        keep = [i for i in keep if 0.6 * mh <= st[i, 3] <= 1.7 * mh and st[i, 2] >= 0.4 * mw]
        if letters == 'mask':  # (their pixels, the opening's radius given back, as a page mask)
            # (and a narrow solid mark as tall as them, an ! : p057's laugh kept its ! in English; a fold of the
            # drawing runs on a slant and fills little of its box)
            narrow = [i for i in keep0 if i not in keep and 0.6 * mh <= st[i, 3] <= 1.7 * mh
                      and st[i, cv2.CC_STAT_AREA] >= 0.5 * st[i, 2] * st[i, 3]]
            keep = keep + narrow
            m = np.zeros(img.shape[:2], np.uint8)
            if keep:
                sub = np.isin(_lab, keep).astype(np.uint8)
                sub = cv2.dilate(sub, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) & (g < 90).astype(np.uint8)
                if narrow:  # (the ! 's dot under it, a mark too small to keep: p057 kept it)
                    nm_ = np.isin(_lab, narrow).astype(np.uint8)
                    down = cv2.dilate(nm_, np.ones((int(0.6 * mh) | 1, 2 * r + 1), np.uint8))  # (up and down: its thin tip, its dot)
                    sub |= down & (g < 90).astype(np.uint8)
                m[y0:y0 + sub.shape[0], x0:x0 + sub.shape[1]] = sub
            return m, len(keep)
        return sorted([(x0 + float(cen[i][0]), y0 + float(cen[i][1]), float(st[i, 2]), float(st[i, 3])) for i in keep])
    pts, wts = cen[keep].astype(np.float64), st[keep, cv2.CC_STAT_AREA].astype(np.float64)
    m = (pts * wts[:, None]).sum(0) / wts.sum()
    d = pts - m
    cov = (d * wts[:, None]).T @ d / wts.sum()
    w, v = np.linalg.eigh(cov)
    vx, vy = v[0, 1], v[1, 1]
    if vx < 0:
        vx, vy = -vx, -vy
    return float(max(-88.0, min(88.0, np.degrees(np.arctan2(vy, vx)))))


def sounds_in_panels(c, blocks, order, langs, raw, s, log=print):
    """Each sound's layers kept inside the panel its raw letters are in, as far as the raw's own letters reach (the
    owner, 2026-11-20: «el sfx no puede salir del panel si en el original no sale del panel»): shrunk to fit, then
    moved in."""
    import agent
    rimg = rd(raw)
    t = tree(c)
    for lang in langs:
        layers = {x['name']: x for x in t.get(f'lang_{lang}', {}).get('children', []) if x.get('kind') == 'Type'}
        for n, i in enumerate(order, 1):
            b = blocks[i]
            if b.get('role') != 'sound':
                continue
            x0, y0, x1, y1 = [float(v) for v in b['box']]
            cx_, cy_ = (x0 + x1) / 2, (y0 + y1) / 2
            pn = agent.find_panel(rimg, cx_, cy_)
            if not pn:
                # (its middle on dark drawing, p041's UMP: other points of it, the panel that holds its middle)
                for fx, fy in ((.25, .25), (.75, .25), (.25, .75), (.75, .75), (.5, .15), (.5, .85), (.15, .5), (.85, .5)):
                    q = agent.find_panel(rimg, x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy)
                    if q and q['box'][0] <= cx_ <= q['box'][2] and q['box'][1] <= cy_ <= q['box'][3]:
                        pn = q
                        break
            if not pn:
                continue
            P = [float(v) for v in pn['box']]
            # (as far as the raw's letters really go past it, their ink outside the border, no further; the reading's
            # box ran 10 px past p010's border where BOMP stays inside, and ¡POM! went out)
            gray_ = cv2.cvtColor(rimg, cv2.COLOR_BGR2GRAY)
            def past(xa, ya, xb, yb):
                xa, ya, xb, yb = [int(max(0, v)) for v in (xa, ya, xb, yb)]
                z = gray_[ya:yb, xa:xb]
                return z.size > 0 and (z < 100).mean() > 0.02
            m = 4.0
            A = [P[0] + m, P[1] + m, P[2] - m, P[3] - m]
            if x0 < P[0] - 6 and past(x0, y0, P[0] - 6, y1): A[0] = x0
            if y0 < P[1] - 6 and past(x0, y0, x1, P[1] - 6): A[1] = y0
            if x1 > P[2] + 6 and past(P[2] + 6, y0, x1, y1): A[2] = x1
            if y1 > P[3] + 6 and past(x0, P[3] + 6, x1, y1): A[3] = y1
            # (and off the balloons beside it: p010's ¡POM! began inside the «...» balloon, the owner: «sigue tapando
            # el globo»)
            for ob in blocks:
                if ob.get('kind') not in BALLOON_KINDS or ob is b:
                    continue
                reg_b = region_for_box_of(gray_, [int(v) for v in ob['box']])
                if reg_b is None:
                    continue
                ys_b, xs_b = np.nonzero(reg_b)
                R = [float(xs_b.min()), float(ys_b.min()), float(xs_b.max()), float(ys_b.max())]
                if R[2] < A[0] or R[0] > A[2] or R[3] < A[1] or R[1] > A[3]:
                    continue
                if R[2] - R[0] > 0.6 * (P[2] - P[0]) and R[3] - R[1] > 0.6 * (P[3] - P[1]):
                    continue  # (a region as big as the panel: no balloon)
                if R[2] <= cx_:
                    A[0] = max(A[0], R[2] + 4)
                elif R[0] >= cx_:
                    A[2] = min(A[2], R[0] - 4)
                elif R[3] <= cy_:
                    A[1] = max(A[1], R[3] + 4)
                elif R[1] >= cy_:
                    A[3] = min(A[3], R[1] - 4)
            if A[2] - A[0] < 20 or A[3] - A[1] < 20:
                continue
            for nm in [nm for nm in layers if fragment_n(nm) == n]:
                lid = layers[nm]['id']
                inf = c.run('type.info', layer=lid) or {}
                bb = inf.get('bounds') or [0, 0, 0, 0]
                B = [v / s for v in bb]
                if B[2] - B[0] < 1 or (B[0] >= A[0] - 1 and B[1] >= A[1] - 1 and B[2] <= A[2] + 1 and B[3] <= A[3] + 1):
                    continue
                sc = min(1.0, (A[2] - A[0]) / (B[2] - B[0]), (A[3] - A[1]) / (B[3] - B[1]))
                if sc < 0.98:
                    tr = inf.get('transform') or [1, 0, 0, 1, 0, 0]
                    cx_, cy_ = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
                    c.run('type.edit', layer=lid, transform=[tr[0] * sc, tr[1] * sc, tr[2] * sc, tr[3] * sc,
                                                             cx_ + (tr[4] - cx_) * sc, cy_ + (tr[5] - cy_) * sc])
                    inf = c.run('type.info', layer=lid) or {}
                    bb = inf.get('bounds') or bb
                    B = [v / s for v in bb]
                dx = (A[0] - B[0]) if B[0] < A[0] else (A[2] - B[2]) if B[2] > A[2] else 0.0
                dy = (A[1] - B[1]) if B[1] < A[1] else (A[3] - B[3]) if B[3] > A[3] else 0.0
                if dx or dy:
                    c.run('type.edit', layer=lid, move=[dx * s, dy * s])
                log(f'  {lang}/{nm}: kept inside its panel (scale {sc:.2f}, moved {dx:.0f},{dy:.0f})')


def sfx_review(c, project, ch, pg, blocks, order, lang, raw, work, s, log=print):
    """The work's optional sound effects look (Ajustes, Retoque de SFX con IA): a vision model marks where each sound
    drawn in pieces or on a slant has its letters in the raw (a box and an angle per our layer); the code then fits each
    layer in its box, turned like the raw. Asking the model for moves and scales directly put them off the panel.
    The owner's Fire Punch c001: BLAM, THOK, FLOP and the laughs, which no rule set like the raw."""
    import agent, math
    rimg = rd(raw)
    t = tree(c)
    layers = {x['name']: x for x in t.get(f'lang_{lang}', {}).get('children', []) if x.get('kind') == 'Type'}
    want = []
    for n, i in enumerate(order, 1):
        b = blocks[i]
        if b.get('role') != 'sound':
            continue
        # (a short sound set whole in one of its pieces stays there: spread over both, p056's ¡TOC! read ¡T ... OC!)
        if b.get('whole_sound') or any(x.get('whole_sound') for x in b.get('piece_of') or []):
            continue
        names = [nm for nm in layers if fragment_n(nm) == n]
        if names and (b.get('pieces') or b.get('grown') or len(names) > 1 or block_tilt(b) is not None or sound_tilt(rimg, b) is not None):
            want.append((n, b, names))
    if not want:
        return
    imgs, listing, crop = [], [], {}
    for k, (n, b, names) in enumerate(want, 1):
        x0, y0, x1, y1 = [int(v) for v in b['box']]
        m = int(0.25 * max(x1 - x0, y1 - y0)) + 20
        X0, Y0, X1, Y1 = max(0, x0 - m), max(0, y0 - m), min(rimg.shape[1], x1 + m), min(rimg.shape[0], y1 + m)
        # (at most 1000 px and its size told: Claude gave pixels where 0-1000 was asked, p022's ¡P set past the panel)
        f_ = min(1.0, 1000.0 / max(X1 - X0, Y1 - Y0))
        cimg = cv2.resize(rimg[Y0:Y1, X0:X1], None, fx=f_, fy=f_, interpolation=cv2.INTER_AREA) if f_ < 1 else rimg[Y0:Y1, X0:X1]
        ip = os.path.join(work, f'sfx-{k}.png'); cv2.imwrite(ip, cimg)
        imgs.append(ip)
        for nm in names:
            inf = c.run('type.info', layer=layers[nm]['id']) or {}
            crop[nm] = (X0, Y0, cimg.shape[1], cimg.shape[0], f_, [x0 - m // 2, y0 - m // 2, x1 + m // 2, y1 + m // 2])
            listing.append(f"{nm}: image {k} ({cimg.shape[1]}x{cimg.shape[0]} px), sound «{b.get('source') or ''}», this layer letters «{(inf.get('text') or '').replace(chr(13), ' ')}»")
    trace(stage='sfx', state='start', total=len(want))
    import llmcall
    got, usage = llmcall.call(VISION_MODEL, imgs, SFX_PROMPT.format(layers='; '.join(listing)), SFX_SCHEMA, effort='low', max_tokens=3000)
    log_spend(project, ch, pg, usage, 'sfx')
    fixed = set()
    for f in (got or {}).get('layers') or []:
        nm, bx = f.get('layer'), f.get('box') or []
        if nm not in layers or nm not in crop or len(bx) != 4:
            continue
        X0, Y0, cw, chh, f_, sb = crop[nm]
        bx = [min(float(cw), max(0.0, float(bx[0]))), min(float(chh), max(0.0, float(bx[1]))), min(float(cw), max(0.0, float(bx[2]))), min(float(chh), max(0.0, float(bx[3])))]
        tx0, ty0, tx1, ty1 = X0 + bx[0] / f_, Y0 + bx[1] / f_, X0 + bx[2] / f_, Y0 + bx[3] / f_
        if tx1 - tx0 < 4 or ty1 - ty0 < 4:
            continue
        # (a box mostly off the sound's own: the model's misread, left as the rules set it)
        ix = max(0.0, min(tx1, sb[2]) - max(tx0, sb[0])) * max(0.0, min(ty1, sb[3]) - max(ty0, sb[1]))
        if ix < 0.6 * (tx1 - tx0) * (ty1 - ty0):
            log(f'  {nm}: box {[round(v) for v in (tx0, ty0, tx1, ty1)]} off the sound, left as set')
            continue
        # (the angle the raw's letters run along in that box, from their middles: the model's guess only for one
        # letter; it said -20 for p062's FLOP running down to the right)
        # (a piece of two letters keeps them upright like the raw's steps, p022's BL and AM: only a run of three or
        # more is turned along its line; the model's lean, at most 25 degrees, otherwise)
        lid = layers[nm]['id']
        txt = (c.run('type.info', layer=lid) or {}).get('text') or ''
        # (one line only: a column of stacked letters, p054's FSSSSS, runs down because it is stacked, not turned)
        one_line = len([x for x in re.split(r'[\r\n]+', txt) if x.strip()]) <= 1
        if re.fullmatch(r'[¡!]*(?:JA)+[!]*', txt.strip().upper()):
            continue  # (a laugh's JA set on the raw's own HA by its strokes: already where and as big as it)
        if not one_line:
            continue  # (a column or a stacked sound is column_text's, already like the raw: scaled, its letters ran into each other)
        tilt = letters_run(rimg, [tx0, ty0, tx1, ty1]) if sum(ch_.isalnum() for ch_ in txt) >= 3 else None
        ang = tilt if tilt is not None else max(-25.0, min(25.0, float(f.get('angle') or 0)))
        lid = layers[nm]['id']
        inf = c.run('type.info', layer=lid) or {}
        tr = inf.get('transform') or [1, 0, 0, 1, 0, 0]
        bb = inf.get('bounds') or [0, 0, 0, 0]
        # (a box far from where the layer stands: another piece's letters, p058's left JAJA was sent onto the right HAs)
        lx_, ly_ = (bb[0] + bb[2]) / 2 / s, (bb[1] + bb[3]) / 2 / s
        reach_ = max((bb[2] - bb[0]) / s, (bb[3] - bb[1]) / s, tx1 - tx0, ty1 - ty0)
        if math.hypot((tx0 + tx1) / 2 - lx_, (ty0 + ty1) / 2 - ly_) > 0.9 * reach_:
            log(f'  {nm}: box {[round(v) for v in (tx0, ty0, tx1, ty1)]} far from the layer, left as set')
            continue
        cur = math.degrees(math.atan2(tr[1], tr[0]))
        if abs(cur) >= 0.5:  # (upright first: its own width and height)
            c.run('type.edit', layer=lid, transform=agent.rotate_about(tr, -cur, (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2))
            inf = c.run('type.info', layer=lid) or {}
            bb = inf.get('bounds') or bb
        w, h = (bb[2] - bb[0]) / s, (bb[3] - bb[1]) / s  # (type.info's bounds: [x0, y0, x1, y1])
        if w < 1 or h < 1:
            continue
        st = ((inf.get('runs') or [{}])[0] or {}).get('style') or {}
        pt0 = float(st.get('size_pt') or 0)
        # a steep run of letters (p062's FLOP down the panel): its letters upright, each a step down, as the raw and
        # the owner's ¡PLOF! have them; turned whole it read as a word lying on its side
        # (as many letters as the raw's, each at its raw letter's height: p055's FSSSSS waving along the floor)
        al_ = [k_ for k_, ch_ in enumerate(txt) if ch_.isalnum()]
        rl_ = letters_run(rimg, [tx0, ty0, tx1, ty1], letters=True) or []
        # (a word running down nearly upright, PLINK beside the glass: the whole word turned along it, the owner's rule
        # of 2026-11-19; as steps its letters came out tiny, ¡T / L / I / N / K!)
        steep_ = tilt is not None and abs(ang) >= 55
        if len(al_) >= 3 and len(rl_) >= 3 and abs(len(rl_) - len(al_)) <= 2 and not steep_:
            mh_ = float(np.median([q[3] for q in rl_]))
            # (a letter more or less than the raw's, FSSSSS for FSSSSSS: the heights read along the raw's run)
            ys_ = list(np.interp(np.linspace(0, len(rl_) - 1, len(al_)), np.arange(len(rl_)), [q[1] for q in rl_]))
            # (letters along a straight slope, p061's third PLINK: on that line, evenly; each at its measured height
            # the I jumped above its neighbours and the word fell apart. A wave, FSSSSS, keeps its heights)
            rx_, ry_ = np.array([q[0] for q in rl_], float), np.array([q[1] for q in rl_], float)
            if np.ptp(rx_) > 0:
                k1_, k0_ = np.polyfit(rx_, ry_, 1)
                if np.abs(ry_ - (k1_ * rx_ + k0_)).max() < 0.35 * mh_:
                    xs_ = np.interp(np.linspace(0, len(rl_) - 1, len(al_)), np.arange(len(rl_)), rx_)
                    ys_ = list(k1_ * xs_ + k0_)
            if max(ys_) - min(ys_) > 0.3 * mh_:
                sc = min(3.0, max(0.4, min(mh_ / (0.72 * h), 1.35 * (tx1 - tx0) / w)))
                if pt0 and abs(sc - 1) >= 0.04:
                    c.run('type.setStyle', layer=lid, size=round(pt0 * sc, 2))
                ppt = float(inf.get('pxPerPt') or 1)
                # (spread over the raw's letters' span: p055's S's came out bunched)
                want_w = (rl_[-1][0] - rl_[0][0]) + float(np.median([q[2] for q in rl_]))
                size_px = pt0 * sc * ppt / s if pt0 else 0
                if size_px and len(txt) > 1 and want_w > 1.08 * w * sc:
                    trk = (0.95 * want_w - w * sc) / len(txt) / size_px * 1000  # (the tracking follows the last letter too)
                    c.run('type.setStyle', layer=lid, tracking=round(min(600.0, trk), 1))
                my_ = float(np.mean(ys_))
                shift = {k_: -(y_ - my_) for k_, y_ in zip(al_, ys_)}
                last = shift[al_[0]]
                for k_ in range(len(txt)):
                    last = shift.get(k_, last if k_ > al_[0] else shift[al_[0]])
                    c.run('type.setStyle', layer=lid, range=[k_, k_ + 1], baselineShift=round(last * s / ppt, 2))
                inf = c.run('type.info', layer=lid) or {}
                bb = inf.get('bounds') or bb
                cx, cy = float(np.mean([q[0] for q in rl_])) * s, (ty0 + ty1) / 2 * s
                c.run('type.edit', layer=lid, move=[cx - (bb[0] + bb[2]) / 2, cy - (bb[1] + bb[3]) / 2])
                fixed.add(fragment_n(nm))
                log(f'  {nm}: box {[round(v) for v in (tx0, ty0, tx1, ty1)]} letters at the raw\'s heights, scale {sc:.2f}')
                continue
        stair = tilt is not None and 25 <= abs(ang) < 55 and len(txt.strip()) >= 3
        if stair:
            n_ = len(txt)
            sc = min(3.0, max(0.4, min(1.35 * (tx1 - tx0) / w, 0.45 * (ty1 - ty0) / h)))  # (the letters as big as the raw's, a little past its box)
            if pt0 and abs(sc - 1) >= 0.04:
                c.run('type.setStyle', layer=lid, size=round(pt0 * sc, 2))
            ppt = float(inf.get('pxPerPt') or 1)
            step = max(0.0, (ty1 - ty0) - h * sc) / max(1, n_ - 1)  # (raw px a letter)
            for k_ in range(n_):
                d_ = (k_ if ang > 0 else (n_ - 1 - k_)) * step
                c.run('type.setStyle', layer=lid, range=[k_, k_ + 1], baselineShift=round(-d_ * s / ppt, 2))
            inf = c.run('type.info', layer=lid) or {}
            bb = inf.get('bounds') or bb
            cx, cy = (tx0 + tx1) / 2 * s, (ty0 + ty1) / 2 * s
            c.run('type.edit', layer=lid, move=[cx - (bb[0] + bb[2]) / 2, cy - (bb[1] + bb[3]) / 2])
            fixed.add(fragment_n(nm))
            log(f'  {nm}: box {[round(v) for v in (tx0, ty0, tx1, ty1)]} in steps of {step:.0f} px, scale {sc:.2f}')
            continue
        r = math.radians(ang); co, si = abs(math.cos(r)), abs(math.sin(r))
        sc = min((tx1 - tx0) / (w * co + h * si), (ty1 - ty0) / (w * si + h * co))
        # (a one-letter piece only a little: p054's column read as F / S / S pieces came out three times as big; a
        # short one a little more: p058's JA came out 2.6 times as big)
        sc = min(1.5, max(0.7, sc)) if len(al_) <= 1 else min(1.6, max(0.6, sc)) if len(al_) <= 3 else min(3.0, max(0.4, sc))
        if pt0 and abs(sc - 1) >= 0.04:
            lead0 = st.get('leading')
            c.run('type.setStyle', layer=lid, size=round(pt0 * sc, 2), **({'leading': round(float(lead0) * sc, 2)} if isinstance(lead0, (int, float)) and lead0 else {}))
            inf = c.run('type.info', layer=lid) or {}
            bb = inf.get('bounds') or bb
        cx, cy = (tx0 + tx1) / 2 * s, (ty0 + ty1) / 2 * s
        c.run('type.edit', layer=lid, move=[cx - (bb[0] + bb[2]) / 2, cy - (bb[1] + bb[3]) / 2])
        if abs(ang) >= 2:
            inf = c.run('type.info', layer=lid) or {}
            c.run('type.edit', layer=lid, transform=agent.rotate_about(inf.get('transform') or [1, 0, 0, 1, 0, 0], ang, cx, cy))
        fixed.add(fragment_n(nm))
        log(f'  {nm}: box {[round(v) for v in (tx0, ty0, tx1, ty1)]} angle {ang:.0f} scale {sc:.2f}')
    trace(stage='sfx', state='done', fixed=len(fixed))
    log(f'sound effects look: {len(fixed)} of {len(want)} sound(s) set again like the raw')


def cmd_auto(project, ch, pg, until='all', log=print):
    """The machine does the page, up to `until` (upscale · clean · all), step by step (each told to Capikoma with
    trace() so it can be watched), skipping what the page already has: upscale the raw (or not, when the chapter
    came upscaled); one AI call reads and translates its lettering; each fragment cleaned: its mask found by code
    (every mark inside the balloon the AI pointed at), then a computed fill or Manga LaMa; the texts typeset in the
    base language and then in the others. The human corrects in Capikoma."""
    # (the AI clients' modules loaded while the page opens: importing anthropic took 1.4-2 s of the reading)
    import threading
    threading.Thread(target=lambda: [__import__(m) for m in ('anthropic', 'llmcall')], daemon=True).start()
    parts = (until or 'all').split(',')
    until, local = (parts[0] if parts[0] in UNTIL else 'all'), 'local' in parts[1:]
    redo = 'redo' in parts[1:]
    # the person's plan: `noclean` they clean the page themselves (the AI goes on to the texts over their clean),
    # `nocheck` no final check
    noclean, nocheck = 'noclean' in parts[1:], 'nocheck' in parts[1:]
    sfx_ai = 'sfxai' in parts[1:]
    # `review` a thorough final review that leaves its comments, `fix` the agent then applies every open comment
    review_f, fix_f = 'review' in parts[1:], 'fix' in parts[1:]
    missing = []
    bill = (project, ch, pg)
    deferred = [] if local else None
    defer_inks = []  # (the letters a PC's Manga LaMa will clean: filled quickly for the texts' layout meanwhile)
    P = proj_dir(project); raw = raw_path(project, ch, pg)
    raw_img = rd(raw); H0, W0 = raw_img.shape[:2]
    wdir = os.path.join(P, '.capikoma', 'work'); makedirs_for(os.path.join(wdir, 'x'))
    work = tempfile.mkdtemp(prefix=f'auto-{pg}-', dir=wdir)
    rl = rules(project)
    base = (rl.get('obra') or {}).get('idioma_base') or 'es'
    langs = work_langs(rl, base)
    psd = psd_path(project, ch, pg)
    if not os.path.exists(psd):
        raise SystemExit('the page has no PSD yet: its init makes it (queued at import)')
    with Capi(P) as c:
        # (the base is the init's, or the upscale's that landed as a rebase: never made here)
        open_psd(c, psd); t = tree(c)
        trace(stage='upscale', state='skip', why='psd')
        if redo and until == 'all':
            # the whole page again from a new reading, on the same base (the upscale is kept): the reading, the mask,
            # the clean, the fonts picked and every language go (the version before stays in the history: revertible)
            for pth in (read_cache_path(project, ch, pg), mask_path(project, ch, pg), fonts_path(project, ch, pg)):
                if os.path.exists(pth):
                    os.remove(pth)
            for g in ['clean'] + [f'lang_{l}' for l in LANGS]:
                for x in t.get(g, {}).get('children', []):
                    c.run('layer.select', layer=x['id']); c.run('layer.delete')
            t = tree(c)
            pending_update(project, ch, pg, clear=True)
            log('redo: reading, mask, clean and texts made again')
        if redo and until == 'clean':
            # done again from scratch (the version before stays in the history: revertible), the letters marked again
            # too: the mask is the clean's own, made fresh for it (not a step the person keeps)
            if os.path.exists(mask_path(project, ch, pg)):
                os.remove(mask_path(project, ch, pg))
            for x in t.get('clean', {}).get('children', []):
                c.run('layer.select', layer=x['id']); c.run('layer.delete')
            t = tree(c)
        in_base_ = base_inside(raw)[1]
        clean_done = bool(t.get('clean', {}).get('children')) or bool(in_base_)
        texts_done = bool(t.get(f'lang_{base}', {}).get('children'))
        # the mask file: what the clean erases; `mask` makes (or remakes) it and stops; a clean uses it when it is
        # there (the person may have corrected it), else makes it on the way
        mask_file = load_mask(project, ch, pg)
        do_mask = until == 'mask'
        do_clean = until in ('clean', 'all') and not noclean and (not clean_done or (mask_file is not None and mask_pending(mask_file, [x['name'] for x in t.get('clean', {}).get('children', [])] + in_base_)))
        do_texts = until == 'all' and not texts_done
        # texts there and some language empty: those are translated from the base language's texts
        missing = [l for l in langs if l != base and not t.get(f'lang_{l}', {}).get('children')] if until == 'all' and texts_done else []
        if not do_mask and not do_clean and not do_texts and not missing:
            import shutil; shutil.rmtree(work, ignore_errors=True)
            if not (review_f or fix_f):
                log('nothing to do: the page already has these steps')
                trace(stage='done')
                return
            # a finished page: only its review and the agent's fixes
            trace(stage='plan', steps=[k for k, on in (('review', review_f), ('fix', fix_f)) if on])
            c.close()
            if review_f:
                import agent
                agent.review_page(project, ch, pg, None, log)
            if fix_f:
                cmd_edit(project, ch, pg, [{'op': 'ai_fix'}], by='ai', log=log)
            trace(stage='done')
            return
        from_file = do_clean and not do_mask and mask_file is not None
        # what this run does, for Capikoma's list of steps
        reading = do_mask or do_texts or (do_clean and not from_file)
        trace(stage='plan', steps=[k for k, on in (
            ('read', reading), ('translate', reading or bool(missing)), ('mask', do_mask or do_clean), ('clean', do_clean),
            ('fonts', do_texts), ('type', do_texts or bool(missing)), ('fit', do_texts and do_clean), ('save', True),
            ('check', do_texts and not nocheck and os.environ.get('CAPIKOMA_CHECK', '1') != '0'),
            ('review', review_f), ('fix', fix_f)) if on])
        if do_mask or do_texts or (do_clean and not from_file):
            # 2. reading: one AI call finds every piece of lettering (and translates it); kept for later
            trace(stage='read', state='start')
            blocks = read_page(project, ch, pg, raw, raw_img, rl, work, log, background=True)
            for b in blocks:
                b.pop('pieces', None)  # (in place: the reading's translation, still coming, lands in these dicts)
            gray_r = cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY)
            # (every box within the page; one read past its edge, p031's «...» at x 1758 of 1725, failed the page)
            Hr_, Wr_ = raw_img.shape[:2]
            for b in blocks:
                x0_, y0_, x1_, y1_ = b['box']
                b['box'] = [max(0, min(x0_, Wr_ - 2)), max(0, min(y0_, Hr_ - 2)), max(1, min(x1_, Wr_ - 1)), max(1, min(y1_, Hr_ - 1))]
            blocks = [b for b in blocks if b['box'][2] - b['box'][0] >= 4 and b['box'][3] - b['box'][1] >= 4]
            blocks = words_as_pieces(lines_as_pieces(join_sound_pieces(grow_sound_boxes(join_stacked_lines(drop_covering_sounds(blocks, log), gray_r), raw_img), gray_r)), raw_img)
            # (a voice drawn on the art, AAAAAAH / OWWWWW / UUH: a shout, lettered in the shouts' font, not a sound's)
            for b in blocks:
                if b.get('role') == 'sound' and not b.get('pieces') and re.fullmatch(r'[AEIOUWHY!?¡¿.\s-]{2,}', str(b.get('source') or '').upper()) and re.search(r'[AEIOU]', str(b.get('source') or '').upper()):
                    b['role'] = 'shout'
            # (the work's own title drawn on the page (p069's FIRE PUNCH logo) is a name: kept as drawn)
            ttl_ = re.sub(r'\W', '', str((rules(project).get('obra') or {}).get('titulo') or '')).upper()
            logo_ = [b for b in blocks if ttl_ and re.sub(r'\W', '', str(b.get('source') or '')).upper() == ttl_]
            if logo_:
                log(f'the work\'s title kept as drawn: {logo_[0].get("source")!r}')
                blocks = [b for b in blocks if b not in logo_]
            # (a sound of one letter drawn over and over reads the same in Spanish (p023's R R R, a ZZZ): the raw's
            # drawing kept, neither cleaned nor lettered again)
            # (and a lone letter, the V of that VRRR: what it would say alone is nothing)
            lt_ = lambda b: re.sub(r'\W', '', str(b.get('source') or '')).upper()
            same_ = [b for b in blocks if b.get('role') == 'sound' and lt_(b) and (
                (len(lt_(b)) == 1 and not b.get('pieces')) or (len(set(lt_(b))) == 1 and lt_(b)[0] in 'RZMN'))]
            # (a page number the reading took for lettering: digits alone in a note or free text, p056's «55»)
            same_ += [b for b in blocks if b not in same_ and b.get('role') in ('note', 'narration', 'sound') and re.fullmatch(r'\d{1,3}', str(b.get('source') or '').strip())]
            if same_:
                log(f'{len(same_)} sound(s) of one letter kept as drawn: ' + ', '.join(repr(b.get('source')) for b in same_))
                blocks = [b for b in blocks if b not in same_]
            order = reading_order([b['box'] for b in blocks])
            trace(stage='read', state='done', blocks=[{'n': n, 'box': blocks[i]['box'], 'role': blocks[i].get('role'), 'kind': blocks[i].get('kind'),
                                                        'text': blocks[i].get(base, '')} for n, i in enumerate(order, 1)])
        fonts_job, texts_early = None, False
        if do_texts:
            # the fonts step needs only the raw and the reading: it runs while the mask and the clean are made
            import threading
            fj = {}

            def _fonts():
                try:
                    fj['r'] = pick_fonts(project, ch, pg, raw, blocks, order, langs, base, work, log)
                except Exception as e:  # noqa: BLE001
                    fj['e'] = e
            fth = threading.Thread(target=_fonts); fth.start()
            fonts_job = (fth, fj)
        s = page_scale(c.inspect()['width'], W0)
        img = composite(c, work)
        # 3. the mask: by code from the reading, checked by Claude; kept as a file the person can correct
        if do_mask or (do_clean and not from_file):
            trace(stage='clean', state='all', total=len(order))
            masks = lettering_masks(img, [[v * s for v in blocks[i]['box']] for i in order], s)
            # the OCR's lines (Latin lettering): their letters are the mask, found on any ground (a translucent
            # balloon or box has no white region for lettering_masks)
            gray_ = None
            ocr_masks = {}
            unsure = [None] * len(order)  # ink of lines the OCR didn't read (guessed): always Claude's to check
            ocr_letters = {}
            for n, i in enumerate(order, 1):
                if blocks[i].get('lines'):
                    gray_ = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if gray_ is None else gray_
                    lb = [[v * s for v in l] for l in blocks[i]['lines']]
                    qd = [[v * s for v in q] if q else None for q in (blocks[i].get('quads') or [])]
                    virt = set(blocks[i].get('virtual') or [])
                    real = [k for k in range(len(lb)) if k not in virt]
                    om = (ocr.letter_mask(gray_, [lb[k] for k in real], quads=[qd[k] if k < len(qd) else None for k in real]) > 0).astype(np.uint8)
                    on_art = masks[n - 1] is None  # (no balloon or box around it)
                    # (a line the OCR skipped between two it read, upright text: the letters in the gap where a line of
                    # the text goes; p036's «TO PRAY», touching the road's edge, stayed between «...WAS» and «TO GOD.»)
                    src_n_ = len([l for l in str(blocks[i].get('source') or '').split('\n') if l.strip()])
                    if not virt and len(real) >= 2 and src_n_ > len(real):
                        ls_ = sorted((lb[k] for k in real), key=lambda l: l[1])
                        lhs_ = float(np.median([l[3] - l[1] for l in ls_]))
                        xa_, xb_ = min(l[0] for l in ls_) - 0.3 * lhs_, max(l[2] for l in ls_) + 0.3 * lhs_
                        for a_, b_ in zip(ls_, ls_[1:]):
                            if b_[1] - a_[3] >= 0.7 * lhs_:
                                gap_ = [max(0, int(xa_)), int(a_[3]) + 1, int(xb_), max(int(a_[3]) + 2, int(b_[1]) - 1)]
                                om |= (ocr.letter_mask(gray_, [gap_]) > 0).astype(np.uint8)
                    # (and a line the OCR read in part, «RAY» of «TO PRAY»: the rest of its row inside the AI's box)
                    ab_ = blocks[i].get('ai_box')
                    if ab_ and real:
                        rows_ = []
                        for k in real:
                            l_ = lb[k]
                            lh__ = l_[3] - l_[1]
                            x0__, x1__ = int(ab_[0] * s - 0.2 * lh__), int(ab_[2] * s + 0.2 * lh__)
                            if (l_[0] - x0__) > 0.8 * lh__ or (x1__ - l_[2]) > 0.8 * lh__:
                                rows_.append([max(0, x0__), int(l_[1]), x1__, int(l_[3])])
                        if rows_:
                            om |= (ocr.letter_mask(gray_, rows_) > 0).astype(np.uint8)
                    ocr_letters[n - 1] = om.copy()  # (the lines' own letters, before the balloon's marks join)
                    guess = None
                    if virt:
                        # a line the OCR skipped between tilted lines: stretched to its ink, its letters checked by Claude
                        vq = [ocr.extend_quad(gray_, qd[k]) for k in sorted(virt) if k < len(qd) and qd[k]]
                        if vq:
                            guess = (ocr.letter_mask(gray_, [quad_box(q) for q in vq], quads=vq) > 0).astype(np.uint8) & (1 - om)
                    if masks[n - 1] is not None:
                        # the balloon's marks right around the OCR's lines go too: the whole of a styled letter (a
                        # coloured fill, a drop shadow: SBR's yellow shouts left ghosts), not its far marks (a box's
                        # shaded corner, which the balloon finder also takes)
                        zone_ = lines_zone([lb[k] for k in real], img.shape[:2])
                        ab = blocks[i].get('ai_box')
                        if ab:
                            # the AI's box grown by a line (a "..." line under the last one the OCR read)
                            # (a letter's height: a column's line is as tall as the column, its letters as its width;
                            # the AAAAAAH column of p007 grew the zone 650 px and took the face's hair and eyes)
                            lh_ = int(np.median([min(l[3] - l[1], l[2] - l[0]) for l in lb])) if lb else 0
                            # (a line and a half: a «...» a line's gap under the last one, p056's under PLEASE, stayed)
                            ext_ = int(1.6 * lh_)
                            zone_[max(0, ab[1] * s - ext_):ab[3] * s + ext_, max(0, ab[0] * s):ab[2] * s] = 1
                        om |= masks[n - 1] & zone_
                    om |= line_rules(gray_, [lb[k] for k in real])
                    if masks[n - 1] is not None and blocks[i].get('kind') in BALLOON_KINDS:
                        # (in a balloon, the small dark marks inside a line the OCR read are its punctuation: the
                        # letter filter took p056's «...» under PLEASE for specks and left them)
                        for k in real:
                            x0_, y0_, x1_, y1_ = [int(v) for v in lb[k]]
                            sub_ = (gray_[max(0, y0_):y1_, max(0, x0_):x1_] < 110).astype(np.uint8)
                            if not sub_.size:
                                continue
                            nn_, lab_, st_, _ = cv2.connectedComponentsWithStats(sub_, 8)
                            lim_ = max(4, 0.35 * min(x1_ - x0_, y1_ - y0_))
                            keep_ = [c for c in range(1, nn_) if st_[c, 2] <= lim_ and st_[c, 3] <= lim_
                                     and st_[c, 0] > 0 and st_[c, 1] > 0 and st_[c, 0] + st_[c, 2] < sub_.shape[1] and st_[c, 1] + st_[c, 3] < sub_.shape[0]]
                            if keep_:
                                dots_ = cv2.dilate(np.isin(lab_, keep_).astype(np.uint8), np.ones((5, 5), np.uint8))
                                om[max(0, y0_):y1_, max(0, x0_):x1_] |= dots_
                                # (letters for sure: drop_strays took them for specks)
                                ocr_letters[n - 1][max(0, y0_):y1_, max(0, x0_):x1_] |= dots_
                    if on_art and blocks[i].get('role') == 'sound':
                        # a sound effect on the art (white letters ringed in black, letters over screentone): the
                        # whole of each line's lettering, outline and fill, a little grown; its letter mask took
                        # pieces (Hiyoku Renri: half a SNAP, a PANIC, the Taps left on the page). Remove with AI
                        # redraws the drawing under it.
                        whole = np.zeros_like(om)
                        for k in real:
                            q_ = qd[k] if k < len(qd) and qd[k] and len(qd[k]) == 8 else None
                            if q_:
                                cv2.fillPoly(whole, [np.array(q_, np.float32).reshape(-1, 2).astype(np.int32)], 1)
                            else:
                                whole[int(lb[k][1]):int(lb[k][3]), int(lb[k][0]):int(lb[k][2])] = 1
                        lh_ = int(np.median([min(l[3] - l[1], l[2] - l[0]) for l in lb])) if lb else 10
                        g_ = max(3, int(0.15 * lh_)) | 1
                        om |= cv2.dilate(whole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g_, g_)))
                    ocr_masks[n - 1] = om
                    masks[n - 1] = om
                    if guess is not None and guess.any():
                        masks[n - 1] = om | guess
                        unsure[n - 1] = guess
            # (a line the OCR read whose letters the mask hardly takes, letters touching the drawing: p036's «...MY» and
            # «IT» over the art stayed in English; its ink in its box goes)
            gray_l = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            for n, i in enumerate(order, 1):
                if masks[n - 1] is None:
                    continue
                for l in blocks[i].get('read_lines') or []:
                    x0l, y0l, x1l, y1l = [int(v * s) for v in l]
                    sub = gray_l[y0l:y1l, x0l:x1l]
                    if not sub.size:
                        continue
                    dark = (sub < 110).astype(np.uint8)
                    if dark.sum() < 30:
                        continue
                    got_ = masks[n - 1][y0l:y1l, x0l:x1l] > 0
                    if float((got_ & (dark > 0)).sum()) < 0.3 * float(dark.sum()):
                        add = cv2.dilate(dark, np.ones((3, 3), np.uint8))
                        masks[n - 1][y0l:y1l, x0l:x1l] |= add
            # (the reading has more lines than the OCR read: the missing one above or below its box, p036's «...MY» and
            # «IT» heading their captions, stayed in English; letter-like ink in a line's band there goes too)
            for n, i in enumerate(order, 1):
                b_ = blocks[i]; rl_ = b_.get('read_lines') or []
                srcl = [l for l in str(b_.get('source') or '').split('\n') if l.strip()]
                if b_.get('role') == 'sound' or not rl_ or len(srcl) <= len(rl_) or masks[n - 1] is None:
                    continue
                lh_ = float(np.median([l[3] - l[1] for l in rl_]))
                x0b, y0b, x1b, y1b = [float(v) for v in b_['box']]
                for zy0, zy1 in ((y0b - 1.4 * lh_, y0b - 2), (y1b + 2, y1b + 1.4 * lh_)):
                    Z = [int(max(0, x0b) * s), int(max(0, zy0) * s), int(x1b * s), int(max(0, zy1) * s)]
                    sub = gray_l[Z[1]:Z[3], Z[0]:Z[2]]
                    if sub.size == 0:
                        continue
                    dark = (sub < 110).astype(np.uint8)
                    nl_, lab_, st_, _ = cv2.connectedComponentsWithStats(dark, 8)
                    # (letters: pieces no taller than a line, not touching the band's ends, at least two of them)
                    lets = [k for k in range(1, nl_) if 0.3 * lh_ * s <= st_[k, 3] <= 1.2 * lh_ * s and st_[k, 0] > 0 and st_[k, 0] + st_[k, 2] < dark.shape[1]]
                    if len(lets) >= 2:
                        # (and the marks with them on their row, the dots of a «...MY»)
                        ly0, ly1 = min(st_[k, 1] for k in lets), max(st_[k, 1] + st_[k, 3] for k in lets)
                        lets += [k for k in range(1, nl_) if k not in lets and st_[k, 3] < 0.3 * lh_ * s and st_[k, 1] >= ly0 - 2 and st_[k, 1] + st_[k, 3] <= ly1 + 2
                                 and st_[k, 0] > 0 and st_[k, 0] + st_[k, 2] < dark.shape[1]]
                        add = np.isin(lab_, lets).astype(np.uint8)
                        masks[n - 1][Z[1]:Z[3], Z[0]:Z[2]] |= cv2.dilate(add, np.ones((3, 3), np.uint8))
            # sure lettering (a balloon's marks, the OCR's letters): erased without asking Claude
            balloon = [m is not None for m in masks]
            # every fragment's mask, as it will be erased: the box's ink and the balloon's marks
            for n, i in enumerate(order, 1):
                x0, y0, x1, y1 = blocks[i]['box']
                zone = np.zeros(img.shape[:2], np.uint8)
                cv2.rectangle(zone, ((x0 - 2) * s, (y0 - 2) * s), ((x1 + 2) * s, (y1 + 2) * s), 255, -1)
                # in a balloon or a box: only the marks it encloses (the AI's box often reaches a face beside it);
                # on the art: the ink of the box
                if blocks[i].get('role') == 'sound' and blocks[i].get('lines') and not blocks[i].get('grown'):
                    # (a sound the OCR read part of, THOK's OK: the rest of its letters in its box go too, by their strokes)
                    sm_ = piece_letters(img, [int(v) for v in blocks[i]['box']], s)
                    if sm_ is not None:
                        masks[n - 1] = sm_ if masks[n - 1] is None else (masks[n - 1] | sm_)
                if (blocks[i].get('pieces') and masks[n - 1] is None) or blocks[i].get('grown'):
                    # (a sound read in pieces, joined: each piece's letters, not the art between them)
                    pm_ = np.zeros(img.shape[:2], np.uint8)
                    for pb in blocks[i].get('pieces') or blocks[i]['grown']:
                        z_ = np.zeros(img.shape[:2], np.uint8)
                        cv2.rectangle(z_, (int(pb[0] - 2) * s, int(pb[1] - 2) * s), (int(pb[2] + 2) * s, int(pb[3] + 2) * s), 255, -1)
                        sm_ = piece_letters(img, pb, s)
                        pm_ |= sm_ if sm_ is not None else (ink_in_zone(img, z_) > 0).astype(np.uint8)
                    # (grown over their dark rim: a rim left, Manga LaMa drew p006's T and H back from it)
                    pm_ = cv2.dilate(pm_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * s + 1, 4 * s + 1)))
                    masks[n - 1] = pm_ if masks[n - 1] is None else (masks[n - 1] | pm_)
                if masks[n - 1] is None:
                    masks[n - 1] = (ink_in_zone(img, zone) > 0).astype(np.uint8)
                    if blocks[i].get('role') == 'sound' and not blocks[i].get('lines'):
                        # (a sound's letters on the art with no line read: its thick strokes alone, the drawing kept)
                        sm_, pcs_ = sound_strokes(masks[n - 1], s, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
                        if sm_ is not None:
                            masks[n - 1] = sm_
                            blocks[i]['pieces'] = pcs_
                elif blocks[i].get('role') == 'sound' and blocks[i].get('kind') == 'free' and not blocks[i].get('lines') and not blocks[i].get('pieces'):
                    # (and when the lettering mask found part of them: their thick strokes added, p041's FL kept 142 px
                    # of its L's 4000 and the L stayed in English under ¡PL)
                    sm_, pcs_ = sound_strokes((ink_in_zone(img, zone) > 0).astype(np.uint8), s, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
                    if sm_ is not None:
                        masks[n - 1] = masks[n - 1] | sm_
            # (letters ringed in white on a dark drawing, p055's FSSSSS on the trousers: the strokes took the hatching
            # too and Manga LaMa wiped the trousers; the letter-sized marks alone, with their ring)
            for n, i in enumerate(order, 1):
                if s != 1 or blocks[i].get('role') != 'sound' or blocks[i].get('kind') in BALLOON_KINDS or masks[n - 1] is None:
                    continue
                lm_ = letters_run(img, blocks[i]['box'], letters='mask')
                nl_ = len(re.sub(r'\W', '', str(blocks[i].get('source') or '')))
                if (lm_ is not None and lm_[1] >= 2 and abs(lm_[1] - nl_) <= 2 and masks[n - 1].sum() > 2.5 * lm_[0].sum() > 0
                        and (lm_[0] & masks[n - 1]).sum() >= 0.8 * lm_[0].sum()):
                    keep_ = lm_[0].astype(np.uint8)
                    # (the run's letters can miss some: p048's FWOOSH kept F and W in English; the box's other marks as
                    # thick and as tall as its letters go too, the thin drawing stays)
                    ink_ = ((cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 110) & (masks[n - 1] > 0)).astype(np.uint8)
                    dt_ = cv2.distanceTransform(ink_ | keep_, cv2.DIST_L2, 3)
                    nk_, lk_, sk_, _ = cv2.connectedComponentsWithStats(keep_)
                    if nk_ > 1:
                        big_ = [k for k in range(1, nk_) if sk_[k, 4] >= 0.2 * sk_[1:, 4].max()]
                        thick_ = float(np.median([dt_[lk_ == k].max() for k in big_]))
                        tall_ = float(sk_[big_, 3].max())
                        # (past the read box too, by most of a letter: p048's SNAP read from below its S and N kept them)
                        m_ = int(0.6 * tall_)
                        bx0, by0, bx1, by1 = [int(v) for v in blocks[i]['box']]
                        zone_ = np.zeros_like(ink_)
                        zone_[max(0, by0 - m_):by1 + m_, max(0, bx0 - m_):bx1 + m_] = 1
                        ink_ = ((cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 110) & ((masks[n - 1] > 0) | (zone_ > 0))).astype(np.uint8)
                        dt_ = cv2.distanceTransform(ink_ | keep_, cv2.DIST_L2, 3)
                        amax_ = float(sk_[big_, 4].max())
                        no_, lo_, so_, _ = cv2.connectedComponentsWithStats(ink_ & (1 - cv2.dilate(keep_, np.ones((5, 5), np.uint8))))
                        # (and each letter's own thick strokes past where the run cut it: p048's H kept its feet)
                        r_ = max(1, int(0.6 * thick_))
                        solid_ = cv2.morphologyEx(ink_, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1)))
                        g_ = max(3, int(0.3 * tall_))
                        keep_ |= solid_ & cv2.dilate(keep_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g_ + 1, 2 * g_ + 1)))
                        # (and a small thick piece touching a letter whole: the H's foot past a hairline of white stayed)
                        ns_, ls_, ss_, _ = cv2.connectedComponentsWithStats(solid_)
                        near_ = cv2.dilate(keep_, np.ones((7, 7), np.uint8)) > 0
                        for k in set(np.unique(ls_[near_ & (solid_ > 0)])) - {0}:
                            if ss_[k, 3] <= 0.6 * tall_ and ss_[k, 2] <= 0.6 * tall_:
                                keep_[ls_ == k] = 1
                        ky_, kx_ = np.nonzero(lm_[0])  # (the run's own letters: what joined them above doesn't widen it)
                        for k in range(1, no_):
                            cx_, cy_ = so_[k, 0] + so_[k, 2] / 2, so_[k, 1] + so_[k, 3] / 2
                            # (beyond the run's ends only: among its letters it is p055's hatched trousers)
                            if kx_.min() <= cx_ <= kx_.max() and ky_.min() <= cy_ <= ky_.max():
                                continue
                            if 0.5 * tall_ <= so_[k, 3] <= 1.6 * tall_ and so_[k, 2] <= 1.6 * tall_ and so_[k, 4] <= 3 * amax_ and dt_[lo_ == k].max() >= 0.7 * thick_:
                                keep_[lo_ == k] = 1
                    masks[n - 1] = cv2.dilate(keep_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
                    if (n - 1) in ocr_masks:  # (the review gives the OCR's letters back: these, not its whole lines)
                        ocr_masks[n - 1] = masks[n - 1]
                    log(f'fragment {n}: the sound\'s letters alone cleaned, the drawing under them kept')
            # (a laugh: each of the raw's groups goes, the ones no reading named too; p058's middle HA stayed under
            # its JA)
            for n, i in enumerate(order, 1):
                src_ = str(blocks[i].get('source') or '').upper()
                if (s == 1 and blocks[i].get('kind') not in BALLOON_KINDS and masks[n - 1] is not None
                        and re.fullmatch(r'[AH\s!¡.-]+', src_) and re.search(r'HA|AH', src_)):
                    for gb_ in laugh_groups(img, blocks[i]['box']):
                        # (the group's whole box and a margin: its letters' thick white ring stayed as ghosts on the tone)
                        mg_ = int(0.35 * (gb_[3] - gb_[1])) + 8
                        gx0_, gy0_ = max(0, int(gb_[0]) - mg_), max(0, int(gb_[1]) - mg_)
                        gx1_, gy1_ = min(img.shape[1], int(gb_[2]) + mg_), min(img.shape[0], int(gb_[3]) + mg_)
                        masks[n - 1][gy0_:gy1_, gx0_:gx1_] = 1
                        if (n - 1) in ocr_masks:
                            ocr_masks[n - 1] = ocr_masks[n - 1] | masks[n - 1]
            # Claude checks it: pieces of the drawing (eyes, ears, lines...) are taken out of the masks
            pieces = mask_pieces(masks, [[v * s for v in blocks[i]['box']] for i in order], s, balloon, unsure)
            # (a sound's or shout's letters the OCR read or the strokes found are sure: the mask review took p054's
            # S S S and p006's TH for the drawing and left them in English)
            sure_ = {n for n, i in enumerate(order, 1) if blocks[i].get('role') in ('sound', 'shout')
                     and (blocks[i].get('lines') or blocks[i].get('pieces') or blocks[i].get('grown'))}
            # (and a balloon lettered a letter a line, ... / O / ...: all its marks are letters; the review kept p042's O)
            sure_ |= {n for n, i in enumerate(order, 1) if blocks[i].get('kind') in BALLOON_KINDS and vertical_lines(blocks[i]) == []}
            # (or a balloon of dots and one short word, «...O...» however read: its O is the letter; the review kept p041's)
            sure_ |= {n for n, i in enumerate(order, 1) if blocks[i].get('kind') in BALLOON_KINDS
                      and re.fullmatch(r'[.…]+[^\W_]{1,3}[?!]*[.…]*|[.…]*[^\W_]{1,3}[?!]*[.…]+', re.sub(r'\s+', '', str(blocks[i].get('source') or '')))}
            # (and a sound on the art no line was read of: its mask is its thick strokes (sound_strokes), its letters; the
            # review kept p041's FL's L as drawing and it stayed in English under ¡PL)
            sure_ |= {n for n, i in enumerate(order, 1) if blocks[i].get('role') == 'sound' and blocks[i].get('kind') == 'free' and not blocks[i].get('lines')}
            pieces = [(lab, n, pc, d and n not in sure_) for lab, n, pc, d in pieces]

            # (and in a balloon, a mark the size of a dot by its text is punctuation: the review took p056's «...» under
            # PLEASE for the drawing and left it)
            def dot_(n, pc):
                b_ = blocks[order[n - 1]]
                if b_.get('kind') not in BALLOON_KINDS or not b_.get('lines'):
                    return False
                lh_ = float(np.median([min(l[2] - l[0], l[3] - l[1]) for l in b_['lines']])) * s
                x_, y_, w_, h_ = cv2.boundingRect(pc.astype(np.uint8))
                bx_ = [v * s for v in b_['box']]
                near_ = bx_[0] - lh_ <= x_ and x_ + w_ <= bx_[2] + lh_ and bx_[1] - 2 * lh_ <= y_ and y_ + h_ <= bx_[3] + 2 * lh_
                return near_ and h_ <= 0.6 * lh_ and w_ <= 2.5 * lh_  # (a «...» is wide and short)
            pieces = [(lab, n, pc, d and not dot_(n, pc)) for lab, n, pc, d in pieces]

            # (and in a balloon, a piece in the middle of its read lines is its letters: the review took p022's
            # «OH LORD» for the drawing and it stayed in English under «OH, SEÑOR»)
            def in_lines_(n, pc):
                b_ = blocks[order[n - 1]]
                if b_.get('kind') not in BALLOON_KINDS:
                    return False
                ls_ = b_.get('read_lines') or b_.get('lines') or []
                if not ls_:
                    return False
                x_, y_, w_, h_ = cv2.boundingRect(pc.astype(np.uint8))
                cx_, cy_ = (x_ + w_ / 2) / s, (y_ + h_ / 2) / s
                return any(l[0] <= cx_ <= l[2] and l[1] <= cy_ <= l[3] for l in ls_) and w_ / s <= (max(l[2] for l in ls_) - min(l[0] for l in ls_)) * 1.1
            pieces = [(lab, n, pc, d and not in_lines_(n, pc)) for lab, n, pc, d in pieces]
            gray_ = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if gray_ is None else gray_
            passing = {n: passing_lines(gray_, [v * s for v in blocks[i]['box']], s, [[v * s for v in l] for l in blocks[i].get('read_lines') or []])
                       for n, i in enumerate(order, 1)}

            def finish_review(keep):
                # a balloon's or a box's lettering is never left whole: that is the text to replace
                # (and a sound effect of a Latin-alphabet raw: lettering to replace; the review took GRR and SHOUT,
                # outlined letters on the drawing, for the drawing and left them in English)
                sfx_ = latin_raw(rules(project))
                protect = [balloon[n - 1] or (blocks[i].get('kind') in BALLOON_KINDS) or (sfx_ and blocks[i].get('role') == 'sound')
                           for n, i in enumerate(order, 1)]
                kept, ignored = apply_review(masks, pieces, keep, balloon, protect)
                # the OCR's letters are lettering for sure: what the review took out of them goes back
                for k, om in ocr_masks.items():
                    masks[k] = om if masks[k] is None else (masks[k] | om)
                cut_passing()
                log(f'mask review: kept {kept} piece(s) of the drawing {sorted(set(keep))}' + (f'; ignored for the balloons {ignored}' if ignored else ''))
                trace(stage='review', state='done', kept=kept, labels=sorted(set(keep)), ignored=ignored)
                return [{'label': lab, 'n': n, 'poly': (mask_outline(pc.astype(np.uint8), s) or [[]])[0]} for lab, n, pc, d in pieces if d and lab in keep and n not in ignored]

            def cut_passing():
                # lines that only pass by a text (a panel border, a balloon outline) are never erased: the masks,
                # grown round the letters, reached them and the clean cut a gap through which the balloon leaked
                for n in passing:
                    b_ = blocks[order[n - 1]]
                    if b_.get('grown') or b_.get('pieces') or (b_.get('role') == 'sound' and b_.get('kind') == 'free' and not b_.get('lines')):
                        continue  # (a sound's big strokes found as its letters: p006's T and H, p041's FL's L running out of its box, are no passing lines)
                    if masks[n - 1] is not None and masks[n - 1].any():
                        cut_ = passing[n]
                        if (n - 1) in ocr_letters:
                            # (the letters the OCR read stay even where a line of the drawing runs through them:
                            # handwriting at an angle, the pen's tip on its last letter; p036's «TO PRAY» over the
                            # road's edge stayed as «TO P  Y» under «REZAR»)
                            cut_ = cut_ & (1 - ocr_letters[n - 1])
                        masks[n - 1] = masks[n - 1] & (1 - cut_)
                # and a fragment's small pieces off its text's ground (a speck of the drawing beside a balloon: a
                # braid, a fold) are not erased: they marked the art for Manga LaMa to redraw
                for k_, m_ in enumerate(masks):
                    if blocks[order[k_]].get('grown') or blocks[order[k_]].get('pieces'):
                        continue
                    if m_ is not None and m_.any():
                        masks[k_], dropped_ = drop_strays(img, m_, ocr_letters.get(k_))
                        if dropped_:
                            log(f'fragment {k_ + 1}: {dropped_} speck(s) off the text\'s ground left as drawn')
            kept_pieces, spec = [], None
            if any(p[3] for p in pieces):
                trace(stage='review', state='start', pieces=sum(1 for p in pieces if p[3]))
                texts = '\n'.join(f"{n}: [{blocks[i].get('role') or ''}] {(blocks[i].get(rl_src(rl)) or blocks[i].get(base) or '')[:160]}" for n, i in enumerate(order, 1))
                if do_clean and not do_mask and deferred is None:
                    # the review runs while Manga LaMa cleans with the masks as they are (it keeps nothing on most
                    # pages); the fragments it changes are cleaned again afterwards
                    import threading
                    rv = {}

                    def _review():
                        try:
                            rv['r'] = ai_review_mask(img, pieces, texts, work)
                        except Exception as e:  # noqa: BLE001
                            rv['e'] = e
                    th = threading.Thread(target=_review); th.start()
                    spec = (th, rv)
                else:
                    try:
                        keep, usage = ai_review_mask(img, pieces, texts, work)
                        log_spend(project, ch, pg, usage, 'mask-review')
                    except Exception as e:
                        keep = []
                        log(f'mask review skipped: {e}')
                    kept_pieces = finish_review(keep)
            cut_passing()
            if spec:
                spec = spec + ([None if m is None else m.copy() for m in masks],)
            if os.environ.get('CAPIKOMA_DEBUG_DIR'):
                # the exact pixels the clean will erase, over the page (for tuning the mask by hand)
                dbg = img.copy()
                for m_ in masks:
                    if m_ is not None:
                        dbg[m_ > 0] = (dbg[m_ > 0] * 0.4 + np.array([0, 0, 255]) * 0.6).astype(np.uint8)
                cv2.imwrite(os.path.join(os.environ['CAPIKOMA_DEBUG_DIR'], f'{pg}-mask.png'), dbg)
            # what the clean erases, for the person to see and correct (raw px shapes)
            def write_mask_file(kept_pieces, prev):
                return save_mask(project, ch, pg, {
                    'source': 'ai',
                    'fragments': [{'n': n, 'kind': blocks[i].get('kind') or '', 'role': blocks[i].get('role') or '', 'text': (blocks[i].get('source') or blocks[i].get(base) or '')[:400], 'translation': (blocks[i].get(base) or '')[:400],
                                   'method': 'auto', 'shapes': mask_shapes(masks[n - 1], s) if masks[n - 1] is not None else []} for n, i in enumerate(order, 1)],
                    'review': {'kept': kept_pieces}, 'cleaned': (prev or {}).get('cleaned') or {}})
            mask_file = write_mask_file(kept_pieces, mask_file)
            trace(stage='mask', state='done', fragments=sum(1 for f in mask_file['fragments'] if f['shapes']), kept=len(kept_pieces))
        if do_mask:
            import shutil; shutil.rmtree(work, ignore_errors=True)
            cmd_render(project, ch, pg, log=log)
            trace(stage='done')
            return
        # 4. cleaning, fragment by fragment, from the mask: the method by what is around each one
        if do_clean and from_file:
            # the file's shapes (the person may have moved, added or removed zones): fragments not cleaned yet, or
            # whose shapes changed since
            todo = mask_pending(mask_file, [x['name'] for x in t.get('clean', {}).get('children', [])] + in_base_)
            file_todo = []
            trace(stage='mask', state='file', fragments=len(mask_file['fragments']), todo=len(todo))
            trace(stage='clean', state='all', total=len(todo))
            for f in todo:
                n = int(f['n'])
                for old in [x for x in tree(c).get('clean', {}).get('children', []) if fragment_n(x['name']) == n]:
                    c.run('layer.select', layer=old['id']); c.run('layer.delete')
                ink = zone_mask(f['shapes'], s, img.shape[:2])
                if not ink.any():
                    continue
                if deferred is not None or f.get('method') == 'fill':
                    # the browser redraws it, or the person asked for a computed fill on this one
                    _, filled = clean_zone(c, tree(c), img, ink, n, 1, work, f.get('method') if f.get('method') == 'fill' else 'ai', log, ink=ink, poly=mask_outline(ink, s), bill=bill, defer=deferred)
                    if deferred is not None:
                        defer_inks.append((n, (ink > 0).astype(np.uint8)))
                    img = filled if filled is not None else img
                else:
                    file_todo.append((n, (ink > 0).astype(np.uint8)))
                mask_file['cleaned'][str(n)] = f['shapes']
            if file_todo:
                img = lama_many(c, tree(c), img, file_todo, work, log, bill)
            save_mask(project, ch, pg, mask_file)
        elif do_clean:
            taken = np.zeros(img.shape[:2], np.uint8)
            todo_l = []
            img0_ = img
            for n, i in enumerate(order, 1):
                x0, y0, x1, y1 = blocks[i]['box']
                pad = 2
                zone = np.zeros(img.shape[:2], np.uint8)
                cv2.rectangle(zone, ((x0 - pad) * s, (y0 - pad) * s), ((x1 + pad) * s, (y1 + pad) * s), 255, -1)
                ink = (masks[n - 1] > 0).astype(np.uint8) & (1 - taken)
                if not ink.any():
                    trace(stage='clean', n=n, k=1, method='lama', state='done', box=None, poly=[])
                    continue
                taken |= ink
                # never a line passing by (a panel border, a balloon outline): LaMa would redraw it smudged
                # (a sound's own big strokes are no passing lines: THOK's T and H stayed in English on the owner's GPU run)
                if blocks[i].get('role') != 'sound':
                    ink = ink & (1 - passing_lines(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), [(x0 - pad) * s, (y0 - pad) * s, (x1 + pad) * s, (y1 + pad) * s], s,
                                                   [[v * s for v in l] for l in blocks[i].get('read_lines') or []]))
                # (a flat one filled here at once even when the AI clean goes to a PC's worker)
                got = flat_piece(img, ink)
                if got is not None:
                    # (every word on a flat ground: filled now, no AI)
                    piece, px_, py_ = got
                    name = f'fragment_{n}_1'
                    png = os.path.join(work, f'{name}.png'); cv2.imwrite(png, piece)
                    add_raster(c, t['clean']['id'], png, int(px_), int(py_), name)
                    a_ = piece[..., 3:4].astype(np.float32) / 255
                    hh_, ww_ = piece.shape[:2]
                    img = img.copy() if img is img0_ else img
                    img[py_:py_ + hh_, px_:px_ + ww_] = (piece[..., :3] * a_ + img[py_:py_ + hh_, px_:px_ + ww_] * (1 - a_)).astype(np.uint8)
                    log(f'{name}: flat fill')
                    trace(stage='clean', n=n, k=1, method='fill', state='done', box=[int(px_), int(py_), int(ww_), int(hh_)])
                elif deferred is not None:
                    _, filled = clean_zone(c, tree(c), img, zone, n, 1, work, 'ai', log, ink=ink * 255, poly=mask_outline(ink, s), bill=bill, defer=deferred,
                                           **({'keep': np.zeros(img.shape[:2], np.uint8)} if blocks[i].get('role') == 'sound' else {}))
                    defer_inks.append((n, (ink > 0).astype(np.uint8)))
                else:
                    todo_l.append((n, ink))
                mask_file['cleaned'][str(n)] = next((f['shapes'] for f in mask_file['fragments'] if f['n'] == n), [])
            img0 = img
            lama = lama_start(c, img, todo_l, work) if todo_l else None
            if lama is not None and do_texts:
                # the texts are laid out while Manga LaMa runs, on the page with its letters filled in quickly (their
                # layout only needs each balloon's inside); the LaMa layers come in under them afterwards
                quick = img.copy()
                for n_, ink_ in todo_l:
                    bb_ = bbox_of(ink_, 8)
                    if bb_ is None:
                        continue
                    y0_, y1_, x0_, x1_ = bb_
                    # the same zone Manga LaMa repaints (the letters' rims too: a rim left behind stopped the flood)
                    zone_ = cv2.dilate((ink_[y0_:y1_, x0_:x1_] > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
                    quick[y0_:y1_, x0_:x1_] = quick_fill(quick[y0_:y1_, x0_:x1_], zone_)
                page_png = os.path.join(work, 'page.png'); cv2.imwrite(page_png, quick)
                live_preview(project, ch, pg, quick, 'quick')
                if os.environ.get('CAPIKOMA_DEBUG_DIR'):
                    cv2.imwrite(os.path.join(os.environ['CAPIKOMA_DEBUG_DIR'], f'{pg}-quick.png'), quick)
                # (laid out now, kept in their balloons once the real clean is in: the quick fill smudges small ones)
                type_langs(c, project, ch, pg, blocks, order, langs, page_png, raw, work, base, log, fonts=fonts_job, fit=False)
                texts_early = True
            img = lama_finish(c, tree(c), img, lama, log, bill)
            if lama is not None:
                live_preview(project, ch, pg, img, 'clean')
            if texts_early:
                trace(stage='fit', state='start')
                fit_langs(c, project, ch, pg, blocks, order, langs, img, raw, work, log)
                trace(stage='fit', state='done')
            if spec:
                th, rv, before = spec
                th.join()
                keep, usage = rv.get('r', ([], None))
                if usage:
                    log_spend(project, ch, pg, usage, 'mask-review')
                if 'e' in rv:
                    log(f"mask review skipped: {rv['e']}")
                kept_pieces = finish_review(keep)
                changed = [n for n in range(1, len(order) + 1) if not (
                    (masks[n - 1] is None and before[n - 1] is None) or
                    (masks[n - 1] is not None and before[n - 1] is not None and np.array_equal(masks[n - 1], before[n - 1])))]
                if changed:
                    # cleaned again from the page before the clean, with the reviewed masks
                    tt = tree(c)
                    for x in tt.get('clean', {}).get('children', []):
                        if fragment_n(x['name']) in changed:
                            c.run('layer.select', layer=x['id']); c.run('layer.delete')
                    redo, others = [], np.zeros(img.shape[:2], np.uint8)
                    for n in range(1, len(order) + 1):
                        m_ = masks[n - 1]
                        if m_ is None or not m_.any():
                            continue
                        if n in changed:
                            ink = (m_ > 0).astype(np.uint8) & (1 - others)
                            if ink.any():
                                redo.append((n, ink))
                        others |= (m_ > 0).astype(np.uint8)
                    log(f'mask review changed fragments {changed}: cleaned again')
                    lama_many(c, tree(c), img0, redo, work, log, bill)
                    img = composite(c, work)
                mask_file = write_mask_file(kept_pieces, mask_file)
            save_mask(project, ch, pg, mask_file)
        elif until not in ('upscale', 'mask'):
            trace(stage='clean', state='skip')
        # 4. the texts: the base language first, then the others (unless laid out already, beside Manga LaMa)
        if do_texts and texts_early:
            pass
        elif do_texts:
            lay = img
            if defer_inks:
                # (the letters waiting for the PC's Manga LaMa are still on the page: the texts laid out on it quickly
                # filled, its balloons' insides whole; on the raw's letters the flood stopped and every text came out
                # small, Fire Punch c001 on the owner's GPU)
                lay = img.copy()
                for n_, ink_ in defer_inks:
                    bb_ = bbox_of(ink_, 8)
                    if bb_ is None:
                        continue
                    y0_, y1_, x0_, x1_ = bb_
                    zone_ = cv2.dilate((ink_[y0_:y1_, x0_:x1_] > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
                    # (the ground around the letters, one colour: a balloon's white whole for the layout's flood; the
                    # quick fill's smudges cut it and the texts came out half size on the owner's GPU run)
                    ring_ = (cv2.dilate(zone_.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~zone_
                    sub_ = lay[y0_:y1_, x0_:x1_]
                    if ring_.any():
                        sub_[zone_] = np.median(sub_[ring_], axis=0).astype(np.uint8)
                    else:
                        sub_[:] = quick_fill(sub_, zone_)
            page_png = os.path.join(work, 'page.png'); cv2.imwrite(page_png, lay)
            type_langs(c, project, ch, pg, blocks, order, langs, page_png, raw, work, base, log, fonts=fonts_job)
            if clean_done:
                # the clean was there before: its layers on no text take the texts' numbers (not those waiting)
                try:
                    wait_ = [x['name'] for x in json.load(open(pending_path(project, ch, pg), encoding='utf-8'))]
                except Exception:  # noqa: BLE001 (none waiting)
                    wait_ = []
                match_fragments(c, log, waiting=wait_)
        elif until == 'all' and not missing:
            trace(stage='type', state='skip')
        if do_texts and sfx_ai:
            try:
                sfx_review(c, project, ch, pg, blocks, order, base, raw, work, s, log)
            except Exception as e:  # noqa: BLE001 (a second look: the page stands without it)
                log(f'sound effects look skipped: {e}')
        if do_texts:
            try:
                sounds_in_panels(c, blocks, order, langs, raw, s, log)
            except Exception as e:  # noqa: BLE001
                log(f'sounds kept in their panels skipped: {e}')
        if do_clean or do_texts:
            trace(stage='save')
            save_page(c, project, ch, pg, 'ai')
    # a new clean: what waited for the browser was of the old one
    if do_clean:
        pending_update(project, ch, pg, add=deferred or [], clear=True)
    if deferred:
        trace(stage='redraw', state='waiting', names=[d['name'] for d in deferred])
    if missing:
        # the texts were there: the empty languages come from them (an AI call with the texts only)
        import shutil; shutil.rmtree(work, ignore_errors=True)
        cmd_translate(project, ch, pg, ','.join(missing))
        return
    import shutil; shutil.rmtree(work, ignore_errors=True)
    trace(stage='render', state='start')
    cmd_render(project, ch, pg, log=log)
    if do_texts and not nocheck and os.environ.get('CAPIKOMA_CHECK', '1') != '0':
        trace(stage='check', state='start')
        check_page(project, ch, pg, None, log)
    if review_f:
        import agent
        agent.review_page(project, ch, pg, None, log)
    if fix_f:
        trace(stage='agent', state='queued')
        cmd_edit(project, ch, pg, [{'op': 'ai_fix'}], by='ai', log=log)
    trace(stage='done')


# ---------------------------------------------------------------- languages from the base one

# ---- highlights: runs of a text in another colour or weight (a name, a shout inside a line); they travel to the
# other languages as ⟦k|…⟧ marks around the words, which the AI puts around the words that translate them

HL_RE = re.compile(r'⟦(\d+)\|(.*?)⟧', re.S)


def hex_color(st):
    c = (st.get('color') or {}).get('c') or [0, 0, 0]
    return '#%02x%02x%02x' % tuple(max(0, min(255, int(round(v * 255)))) for v in c[:3])


def highlights(info):
    """A text's highlighted runs: (marked text, [style keys for type.edit runs, one per k]). The base style is the
    longest run's; a run differing in colour, weight, italic, font or size is a highlight. No runs: (text, [])."""
    text = info.get('text') or ''
    runs = info.get('runs') or []
    if len(runs) < 2:
        return text, []
    def key(st):
        return (hex_color(st), bool(st.get('faux_bold')), bool(st.get('italic')), st.get('font_family'), st.get('font_style'), round(st.get('size_pt') or 0, 1))
    # the base style: the one covering most characters
    total = {}
    for r in runs:
        total[key(r['style'])] = total.get(key(r['style']), 0) + max(0, r['end'] - r['start'])
    bk = max(total, key=total.get)
    bst = next(r['style'] for r in runs if key(r['style']) == bk)
    styles, spans = [], []
    for r in runs:
        st = r['style']; k = key(st)
        if k == bk or r['end'] <= r['start']:
            continue
        if k not in styles:
            styles.append(k)
        n = styles.index(k) + 1
        if spans and spans[-1][2] == n and spans[-1][1] == r['start']:
            spans[-1] = (spans[-1][0], r['end'], n)
        else:
            spans.append((r['start'], r['end'], n))
    if not spans:
        return text, []
    out, pos = [], 0
    for a, b, n in spans:
        out.append(text[pos:a]); out.append(f'⟦{n}|{text[a:b]}⟧'); pos = b
    out.append(text[pos:])
    keys = []
    for k in styles:
        color, bold, italic, fam, fst, size = k
        d = {'color': color, 'fauxBold': bold, 'italic': italic}
        if fam and fam != bst.get('font_family'):
            d['font'] = fam
        if fst and fst != bst.get('font_style'):
            d['fontStyle'] = fst
        if size and bst.get('size_pt') and abs(size - bst['size_pt']) > 0.5:
            d['sizeRatio'] = size / bst['size_pt']
        keys.append(d)
    return ''.join(out), keys


def unmark(marked):
    """A marked text -> (plain text, [(start, end, k)]) with char offsets in the plain text."""
    plain, spans, pos = [], [], 0
    cur = 0
    for m in HL_RE.finditer(marked):
        plain.append(marked[pos:m.start()]); cur += m.start() - pos
        inner = m.group(2)
        spans.append((cur, cur + len(inner), int(m.group(1))))
        plain.append(inner); cur += len(inner); pos = m.end()
    plain.append(marked[pos:])
    return ''.join(plain), spans


def apply_highlights(c, layer, spans, keys):
    """The highlight runs put on a text layer (`spans` from unmark, `keys` from highlights)."""
    if not spans or not keys:
        return
    info = c.run('type.info', layer=layer)
    base_pt = (((info.get('runs') or [{}])[0] or {}).get('style') or {}).get('size_pt')
    n = len(info.get('text') or '')
    runs = []
    for a, b, k in spans:
        if not (1 <= k <= len(keys)) or a >= b or a >= n:
            continue
        d = {kk: v for kk, v in keys[k - 1].items() if kk != 'sizeRatio'}
        if 'sizeRatio' in keys[k - 1] and base_pt:
            d['size'] = round(base_pt * keys[k - 1]['sizeRatio'], 2)
        runs.append({'start': a, 'end': min(b, n), **d})
    if runs:
        c.run('type.edit', layer=layer, runs=runs)


HIGHLIGHT_PROMPT = """Below are lettering texts of one manga page: the {base} text has some words wrapped in ⟦k|…⟧ marks (lettering in another colour or weight), and its translations into {targets} have none. For each id, return every translation EXACTLY as given (same words, same line breaks), only adding the ⟦k|…⟧ marks around the words that render the marked {base} words, with the same k. Mark nothing else.

Texts:
{texts}"""


def ai_mark_highlights(items, base, targets):
    """`items`: [{'id', base: marked text, <lang>: plain translation…}] -> {id: {lang: marked translation}}."""
    client = ai_client()
    names = {'es': 'Spanish (Latin American)', 'en': 'English', 'pt': 'Portuguese (Brazilian)'}
    schema = {'type': 'object', 'additionalProperties': False, 'required': ['items'], 'properties': {'items': {'type': 'array', 'items': {
        'type': 'object', 'additionalProperties': False, 'required': ['id', *targets],
        'properties': {'id': {'type': 'string'}, **{t: {'type': 'string'} for t in targets}}}}}}
    body = '\n'.join(json.dumps(it, ensure_ascii=False) for it in items)
    resp = client.beta.messages.create(
        model=os.environ.get('CAPIKOMA_AI_MODEL', 'claude-opus-5-5'), max_tokens=8000,
        betas=['server-side-fallback-2026-07-01'], fallbacks='default',
        output_config={'effort': 'low', 'format': {'type': 'json_schema', 'schema': schema}},
        messages=[{'role': 'user', 'content': HIGHLIGHT_PROMPT.format(base=names.get(base, base), targets=', '.join(names.get(t, t) for t in targets), texts=body)}])
    if resp.stop_reason == 'refusal':
        raise SystemExit('the model declined these texts')
    text = next(b.text for b in resp.content if b.type == 'text')
    return {it['id']: it for it in json.loads(text)['items']}, usage_of(resp)


def carry_highlights(c, t, base, langs, names=None, log=print):
    """The highlights of the base language's texts put on the same texts of `langs` (already translated): one AI
    call places the marks on the existing translations, which are not changed otherwise. -> (texts done, usage)."""
    src = [l for l in t.get(f'lang_{base}', {}).get('children', []) if l['kind'] == 'Type' and (not names or l['name'] in names)]
    items, keys_of = [], {}
    for l in src:
        info = c.run('type.info', layer=l['id'])
        marked, keys = highlights(info)
        if not keys:
            continue
        it = {'id': l['name'], base: marked}
        for lang in langs:
            d = next((x for x in t.get(f'lang_{lang}', {}).get('children', []) if x['name'] == l['name'] and x['kind'] == 'Type'), None)
            if d:
                it[lang] = c.run('type.info', layer=d['id']).get('text', '')
        if len(it) > 2:
            items.append(it); keys_of[l['name']] = keys
    if not items:
        return 0, None
    out, usage = ai_mark_highlights(items, base, langs)
    done = 0
    for it in items:
        res = out.get(it['id']) or {}
        for lang in langs:
            if lang not in it or not res.get(lang):
                continue
            plain, spans = unmark(res[lang])
            if plain != it[lang]:
                log(f'{lang} {it["id"]}: the marked text differs from the layer; highlights skipped'); continue
            d = next(x for x in t[f'lang_{lang}']['children'] if x['name'] == it['id'])
            apply_highlights(c, d['id'], spans, keys_of[it['id']]); done += 1
    return done, usage


TRANSLATE_PROMPT = """These are the lettering texts of one manga page in {base} (the scanlation team's own translation, already reviewed). Translate each one into {targets} for the same team.

Follow the work's rules below (translation notes, style per language, glossary): they win over anything else.

{quality}

Translate the meaning in context, reading the neighbouring texts first; a sentence split across two balloons stays split in the same order. Keep the line breaks: the same number of lines or fewer, and no line wider than the {base} line it replaces (prefer shorter synonyms). Keep emphasis marks, ellipses and the casing style of each text. Words wrapped in ⟦k|…⟧ are highlighted lettering (another colour or weight): in each translation wrap the words that render them in the same ⟦k|…⟧, and nothing else. Return one item per id, with every target language.

Work rules:
{context}

Texts (reading order):
{texts}"""


def ai_translate(texts, base, targets, context):
    client = ai_client()
    names = {'es': 'Spanish (Latin American)', 'en': 'English', 'pt': 'Portuguese (Brazilian)'}
    schema = {'type': 'object', 'additionalProperties': False, 'required': ['items'], 'properties': {'items': {'type': 'array', 'items': {
        'type': 'object', 'additionalProperties': False, 'required': ['id', *targets],
        'properties': {'id': {'type': 'string'}, **{t: {'type': 'string'} for t in targets}}}}}}
    body = '\n'.join(json.dumps({'id': i, base: t}, ensure_ascii=False) for i, t in texts)
    resp = client.beta.messages.create(
        model=os.environ.get('CAPIKOMA_AI_MODEL', 'claude-opus-5-5'),
        max_tokens=16000,
        betas=['server-side-fallback-2026-07-01'],
        fallbacks='default',
        output_config={'effort': os.environ.get('CAPIKOMA_AI_EFFORT', 'medium'), 'format': {'type': 'json_schema', 'schema': schema}},
        messages=[{'role': 'user', 'content': TRANSLATE_PROMPT.format(quality=translating_rules(), base=names.get(base, base), targets=', '.join(names.get(t, t) for t in targets),
                                                                     context=context or '(none)', texts=body)}])
    if resp.stop_reason == 'refusal':
        raise SystemExit('the model declined this page')
    text = next(b.text for b in resp.content if b.type == 'text')
    return {it['id']: it for it in json.loads(text)['items']}, usage_of(resp)


def cmd_translate(project, ch, pg, only=None, log=print):
    """The languages still empty on a page, from the base one (rules.yaml obra.idioma_base, else es): one AI call
    with only its texts, then each base text layer is copied into the language's group (same place, font, size,
    style and fragment name) with the translation in it, made smaller if it came out wider than the original.
    Languages that already have texts are left alone (CAPIKOMA_REDO=1 or `redo` in `only` redoes them). `only`:
    the languages to do (comma-separated), else every empty one."""
    import yaml
    rl = rules(project)
    obra = rl.get('obra') or {}
    base = obra.get('idioma_base') or 'es'
    langs = [l for l in (obra.get('idiomas') or LANGS) if l in LANGS]
    want = [x for x in (only or '').split(',') if x]
    redo = os.environ.get('CAPIKOMA_REDO') == '1' or 'redo' in want
    want = [x for x in want if x != 'redo']
    if want:
        langs = [l for l in langs if l in want]
    P = proj_dir(project)
    wdir = os.path.join(P, '.capikoma', 'work'); makedirs_for(os.path.join(wdir, 'x'))
    work = tempfile.mkdtemp(prefix=f'tr-{pg}-', dir=wdir)
    # (the page's session is let go while the AI translates: the clean and the other steps go on with it meanwhile)
    with Capi(P) as c:
        c.call('doc.open', path=psd_path(project, ch, pg))
        t = tree(c)
        src = [l for l in t.get(f'lang_{base}', {}).get('children', []) if l['kind'] == 'Type']
        targets = [l for l in langs if l != base and f'lang_{l}' in t and (redo or not t[f'lang_{l}']['children'])]
        doc_h = (c.inspect() or {}).get('height') or 0
        if not src:
            log(f'no {base} texts on this page: nothing to translate'); return
        if not targets:
            log('every language already has its texts'); return
        texts = []
        for l in src:
            info = c.run('type.info', layer=l['id'])
            l['info'] = info
            marked, l['hl'] = highlights(info)
            texts.append((l['name'], marked))
    ctx = yaml.safe_dump({k: rl[k] for k in ('obra', 'traduccion', 'estilo', 'glosario', 'voces') if k in rl}, allow_unicode=True, sort_keys=False)
    trace(stage='translate', state='start', langs=targets)
    out, usage = ai_translate(texts, base, targets, ctx[:40000])
    log(f'AI translated {len(out)} texts to {", ".join(targets)} ({usage})')
    log_spend(project, ch, pg, usage, 'translate')
    with Capi(P) as c:
        c.call('doc.open', path=psd_path(project, ch, pg))
        # the base texts as they are now (by name: someone may have worked on the page meanwhile)
        now = {l['name']: l for l in tree(c).get(f'lang_{base}', {}).get('children', []) if l['kind'] == 'Type'}
        src = [dict(l, id=now[l['name']]['id']) for l in src if l['name'] in now]
        for lang in targets:
            trace(stage='type', lang=lang, state='start', total=len(src), base=False)
            g = f'lang_{lang}'
            if redo:
                for old in tree(c)[g]['children']:
                    c.run('layer.select', layer=old['id']); c.run('layer.delete')
            # bottom-up, so the group ends in the base group's order (each move puts the layer on top)
            for l in reversed(src):
                tr = (out.get(l['name']) or {}).get(lang)
                if not tr:
                    log(f'{lang} {l["name"]}: no translation'); continue
                c.run('layer.select', layer=l['id'])
                nid = c.run('layer.duplicate')['layer']
                c.run('layer.moveTo', layer=nid, target=tree(c)[g]['id'], position='into')
                c.run('layer.setProps', layer=nid, name=l['name'], visible=True)
                plain, spans = unmark(tr)
                c.run('type.edit', layer=nid, text=plain)
                switch_font_if_missing(c, project, nid, plain, log)
                # laid out again where the base text is (a big title lettered over the art keeps the base's layout)
                tsz = (((l['info'].get('runs') or [{}])[0] or {}).get('style') or {}).get('size_pt') or 0
                refit = refit_like(c, nid, l['info'], plain, log) if not spans and not is_title(tsz, l['info'].get('pxPerPt'), doc_h) else None
                apply_highlights(c, nid, spans, l['hl'])
                nm = FRAG.match(l['name'] or '')
                trace(stage='type', lang=lang, n=int(nm.group(1)) if nm else None, psdbox=l['info'].get('bounds'))
                b0, b1 = l['info'].get('bounds'), c.run('type.info', layer=nid).get('bounds')
                if b0 and b1 and not refit:
                    w0, w1 = b0[2] - b0[0], b1[2] - b1[0]
                    h0, h1 = b0[3] - b0[1], b1[3] - b1[1]
                    k = min(w0 / w1 if w1 > w0 * 1.04 else 1, h0 / h1 if h1 > h0 * 1.04 else 1)
                    if k < 1:
                        runs = l['info'].get('runs') or [{}]
                        pt = ((runs[0] or {}).get('style') or {}).get('size_pt')
                        if pt:
                            c.run('type.setStyle', layer=nid, size=round(pt * max(k, 0.7), 2))
                            log(f'{lang} {l["name"]}: {round(max(k, 0.7) * 100)}% to fit')
            # inside the balloons, whatever the base language's size allowed
            fit_group(c, project, ch, pg, g, work, log)
        trace(stage='save')
        save_page(c, project, ch, pg, 'ai')
    import shutil; shutil.rmtree(work, ignore_errors=True)
    # the translation as each language's guion (when it has none): in reading order, the base guion's tags
    import script
    fn = lambda name: int(FRAG.match(name).group(1)) if FRAG.match(name or '') else 10 ** 6
    base_tags = {e.get('n'): e.get('tag') for e in (script.stored(P, ch, pg, base) or {}).get('entries') or []}
    for lang in targets:
        rows = [{'tag': base_tags.get(fn(l['name'])) or 'TEXTO', 'text': unmark((out.get(l['name']) or {}).get(lang) or '')[0],
                 'n': fn(l['name']) if fn(l['name']) < 10 ** 6 else None, 'layer': f'lang_{lang}/{l["name"]}'} for l in sorted(src, key=lambda l: fn(l['name']))]
        if script.write_new(P, ch, pg, lang, rows):
            log(f'{lang}: its guion written from the translation ({len(rows)} entries)')
    cmd_render(project, ch, pg, log=log)
    if os.environ.get('CAPIKOMA_CHECK', '1') != '0':
        check_page(project, ch, pg, targets, log)
    trace(stage='done')


# ---------------------------------------------------------------- browser editor kit

def kit_path(project, ch, pg):
    return os.path.join(proj_dir(project), '.capikoma', 'cache', 'kit', ch, f'{pg}.psd')


def cmd_kit(project, ch, pg):
    """The page PSD without its pixels: the lang_* groups as they are (real type layers, styles) and an empty
    clean group for retouches, about 1 MB. The browser opens it in Capishot over the clean view (a JPEG) and
    sends it back; merge_kit puts its layers in the page PSD."""
    psd, out = psd_path(project, ch, pg), kit_path(project, ch, pg)
    # the kit carries the PSD's own mtime: valid only for exactly that PSD (a PSD written while a kit was being made
    # must not leave the older kit looking newer)
    for _ in range(3):
        m0 = os.path.getmtime(psd)
        if os.path.exists(out) and os.path.getmtime(out) == m0:
            return out
        _make_kit(project, psd, out)
        os.utime(out, (m0, m0))
        if os.path.getmtime(psd) == m0:
            return out
    return out


def _make_kit(project, psd, out):
    makedirs_for(out)
    with Capi(proj_dir(project)) as c:
        c.call('doc.open', path=psd)
        t = tree(c)
        for ch_ in t['clean']['children']:
            c.run('layer.select', layer=ch_['id']); c.run('layer.delete')
        c.run('layer.select', layer=t['base']['id']); c.run('layer.delete')
        t = tree(c)
        for g in GROUPS:
            if g in t:
                c.run('layer.setProps', layer=t[g]['id'], visible=True)
        tmp = out + f'.{os.getpid()}.tmp.psd'
        c.call('doc.save', path=tmp)
    os.replace(tmp, out); chown(out)


NOTES_SCHEMA = {'type': 'object', 'properties': {'changes': {'type': 'array', 'items': {'type': 'object', 'properties': {
    'note': {'type': 'string'}, 'layer': {'type': 'string'}, 'text': {'type': 'string'}, 'reply': {'type': 'string'}},
    'required': ['note', 'layer', 'text', 'reply'], 'additionalProperties': False}}}, 'required': ['changes'], 'additionalProperties': False}
NOTES_PROMPT = """Review comments on the lettering of one manga page of a scanlation team. Each comment points at an area and
says what is wrong; with it come the texts in that area (layer name, language, current text, and the base-language text
it translates when there is one). Solve each comment by rewriting those texts: wording, punctuation, casing. Keep the
line-break style and about the same length. When a comment can't be solved by changing words (it is about the drawing,
the cleaning, the font, the size or the place), return the text unchanged and say so in the reply. Replies in Spanish,
one short sentence on what was done.

Work rules (translation notes, style, glossary):
{context}

Comments and texts (JSON):
{items}"""


# ---- the final check: Claude looks at each language's finished page and says what a reviewer would: lettering
# of the original left untranslated, texts touching or crossing a border, highlights lost. Each finding becomes a
# comment on the page (its step), where the person (or "Resolver con IA") deals with it.

CHECK_SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['findings'], 'properties': {'findings': {'type': 'array', 'items': {
    'type': 'object', 'additionalProperties': False, 'required': ['kind', 'box', 'text'],
    'properties': {'kind': {'type': 'string', 'enum': ['untranslated', 'touches_border', 'overflow', 'highlight_lost', 'other']},
                   'box': {'type': 'array', 'items': {'type': 'number'}, 'description': 'x0,y0,x1,y1 in pixels of this image'},
                   'text': {'type': 'string', 'description': 'what is wrong, in Spanish, short'}}}}}}

CHECK_PROMPT = """You are the final reviewer of one finished manga page of a scanlation team, translated into {lang}. The original lettering was in {source}. Look at it as a reader would and list only real problems:
- untranslated: lettering of the original ({source}) still visible that a reader is meant to read: balloon text, captions, signs, labels, map labels, chapter titles. {sfx_check} Proper names, numbers and units that read the same in both languages are not a problem, nor are breaths, sighs, gasps and interjections that are written the same way in {lang} (HAA, AH, UGH, HMM, EH), nor a sound word the team left as it was, nor lettering that is part of the drawing (a printed page, a dictionary or newspaper drawn in the background, a title on a book's cover).
- touches_border: a text whose letters touch or cross the outline of its balloon or box, or a panel border.
- overflow: a text that spills out of its balloon.
- highlight_lost: only when a base text list is given: words highlighted there (⟦…⟧) whose translation is not highlighted in this page.
- other: anything else a reader would notice (a leftover piece of erased text, a text over the drawing in the wrong place). Character names, titles and the team's wording are its own choices: never report them, nor spelling you merely find odd.
Give each problem's box in pixels of this image and a short note in Spanish. No problems: an empty list. Do not invent problems; a text that merely sits close to its balloon's edge is fine, a text set at an angle like the original's (handwriting, a sign) is right, and a text on the art where the original's was is in its place.
{base_texts}"""


CHECK_LOOKS = int(os.environ.get('CAPIKOMA_CHECK_LOOKS', '2'))  # independent looks of the check; findings kept when all agree


def agreed_findings(looks):
    """The findings every look reported at about the same place (boxes overlapping or their middles close; a look
    may name the kind otherwise), each once, from the first look. One look alone: its findings."""
    if len(looks) < 2:
        return looks[0] if looks else []
    def near(a, b):
        ax0, ay0, ax1, ay1 = a['box']; bx0, by0, bx1, by1 = b['box']
        ov = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
        mid = np.hypot((ax0 + ax1 - bx0 - bx1) / 2, (ay0 + ay1 - by0 - by1) / 2)
        size = max(ax1 - ax0, ay1 - ay0, bx1 - bx0, by1 - by0, 1)
        return ov > 0 or mid < 0.5 * size
    out = []
    for f in looks[0]:
        if all(any(near(f, g) for g in other) for other in looks[1:]):
            out.append(f)
    return out


def ai_check_page(img, lang, source, base_marked=None):
    """One language's rendered page looked at by Claude; a spread (wider than tall) is looked at as two pages, so the
    letters are big enough to judge. -> (findings with boxes in PSD px, usage)."""
    H, W = img.shape[:2]
    parts = [(0, W)] if W <= 1.3 * H else [(0, int(W * 0.55)), (int(W * 0.45), W)]
    out, usage = [], {'input': 0, 'output': 0}
    for x0, x1 in parts:
        # two looks at once, and only what both saw is kept: one look reported different things run to run (a
        # sign's text "untranslated" once, a balloon "touching its edge" the next), most of them not there
        import threading
        res_ = [None, None]

        def _look(k):
            try:
                res_[k] = ai_check_image(img[:, x0:x1], lang, source, base_marked)
            except Exception as e:  # noqa: BLE001
                res_[k] = e
        ths = [threading.Thread(target=_look, args=(k,)) for k in range(CHECK_LOOKS)]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        ok_ = [r for r in res_[:CHECK_LOOKS] if not isinstance(r, Exception) and r is not None]
        if not ok_:
            raise res_[0] if isinstance(res_[0], Exception) else RuntimeError('check failed')
        for _, u in ok_:
            usage['input'] += u['input']; usage['output'] += u['output']
            for k in ('speed', 'model'):
                if u.get(k):
                    usage[k] = u[k]  # (fast mode: priced at 2x; another provider's model)
            if 'usd' in u:
                usage['usd'] = usage.get('usd', 0) + u['usd']  # (OpenRouter reports its own cost)
        fds = agreed_findings([f for f, _ in ok_])
        for fd in fds:
            b = fd['box']; fd['box'] = [b[0] + x0, b[1], b[2] + x0, b[3]]
            # a finding of the overlap is kept once
            if not any(abs(o['box'][0] - fd['box'][0]) < 40 and abs(o['box'][1] - fd['box'][1]) < 40 and o['kind'] == fd['kind'] for o in out):
                out.append(fd)
    return out, usage


def ai_check_image(img, lang, source, base_marked=None):
    """One picture looked at by Claude (see ai_check_page). -> (findings with boxes in the picture's px, usage)."""
    import base64
    H, W = img.shape[:2]
    f = min(1.0, 1568 / max(H, W))
    small = cv2.resize(img, (int(W * f), int(H * f)), interpolation=cv2.INTER_AREA) if f < 1 else img
    p = tempfile.mktemp(suffix='.png'); cv2.imwrite(p, small, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    names = {'es': 'Spanish', 'en': 'English', 'pt': 'Portuguese', 'ja': 'Japanese'}
    bt = ''
    if base_marked:
        bt = 'Base language texts with their highlights marked ⟦k|…⟧ (only the marked words matter):\n' + '\n'.join(f'- {t}' for t in base_marked)
    if lang == source:
        bt = f'The original lettering was in {names.get(source, source)} too, so this page is in the same language: never report "untranslated".\n' + bt
    import llmcall
    sfx_check = (f'Sound effects written in {names.get(source, source)} words (SHOUT, RUMBLE, Munch, tap) count too, even '
                 'small or stylised over the drawing; Japanese drawn ones are fine.') if source in ocr.LATIN else \
        'Stylised sound effects drawn into the art are fine, list those only if they sit inside a balloon.'
    prompt = CHECK_PROMPT.format(lang=names.get(lang, lang), source=names.get(source, source), base_texts=bt, sfx_check=sfx_check)
    sh = small.shape
    res, usage = None, None
    for model in dict.fromkeys([CHECK_MODEL, FALLBACK_MODEL]):
        try:
            res, usage = llmcall.call(model, [p], prompt, CHECK_SCHEMA, effort='low', max_tokens=4000)
            break
        except Exception as e:  # noqa: BLE001
            print(f'check with {model} failed ({e})', file=sys.stderr)
    os.unlink(p)
    if res is None:
        return [], {'input': 0, 'output': 0}
    # Gemini's boxes come on a 0-1000 grid
    gx, gy = (sh[1] / 1000, sh[0] / 1000) if llmcall.normalized_boxes(usage.get('model', '')) else (1, 1)
    out = []
    for fd in res.get('findings', []):
        b = fd.get('box') or []
        if len(b) != 4:
            continue
        out.append({'kind': fd['kind'], 'text': fd.get('text') or fd['kind'], 'box': [b[0] * gx / f, b[1] * gy / f, b[2] * gx / f, b[3] * gy / f]})
    return out, usage


def check_page(project, ch, pg, langs=None, log=print):
    """The finished page checked per language (the rendered views); findings become open comments of the page's
    step (`texts` for the base language, `tr:xx` for the others), replacing the ones an earlier check left. The
    views must be rendered. -> {lang: n findings}."""
    rl = rules(project); obra = rl.get('obra') or {}
    base = obra.get('idioma_base') or 'es'
    source = obra.get('idioma_origen') or 'en'
    langs = [l for l in (langs or obra.get('idiomas') or LANGS) if l in LANGS]
    base_marked = None
    out = {}
    new_notes, checked = [], []
    import time
    now = int(time.time() * 1000)
    for lang in langs:
        f = os.path.join(proj_dir(project), '.capikoma', 'render', lang, ch, f'{pg}.png')
        img = cv2.imread(f)
        if img is None:
            log(f'check {lang}: no render'); continue
        if lang != base and base_marked is None:
            # the base texts with their highlights, from the PSD (once)
            base_marked = []
            with Capi(proj_dir(project)) as c:
                c.call('doc.open', path=psd_path(project, ch, pg))
                for l in tree(c).get(f'lang_{base}', {}).get('children', []):
                    if l['kind'] == 'Type':
                        marked, keys = highlights(c.run('type.info', layer=l['id']))
                        if keys:
                            base_marked.append(marked)
        findings, usage = ai_check_page(img, lang, source, base_marked if lang != base else None)
        log_spend(project, ch, pg, usage, 'check')
        H, W = img.shape[:2]
        step = 'texts' if lang == base else f'tr:{lang}'
        checked.append(lang)
        for i, fd in enumerate(findings):
            x0, y0, x1, y1 = fd['box']
            rect = [max(0, x0 / W), max(0, y0 / H), min(1, (x1 - x0) / W), min(1, (y1 - y0) / H)]
            kind_es = {'untranslated': 'Sin traducir', 'touches_border': 'Toca el borde', 'overflow': 'Se sale del globo', 'highlight_lost': 'Resaltado perdido', 'other': 'Revisar'}[fd['kind']]
            new_notes.append({'id': f'n{now + i}{lang}', 'chapter': ch, 'page': pg, 'layer': lang, 'step': step, 'rect': rect,
                                  'text': f'{kind_es}: {fd["text"]}', 'status': 'open', 'reply': '', 'author': 'check', 'created': now, 'updated': now})
        out[lang] = len(findings)
        log(f'check {lang}: {len(findings)} finding(s)' + (': ' + '; '.join(fd['text'][:60] for fd in findings) if findings else ''))
        trace(stage='check', lang=lang, findings=len(findings))

    def change(data):
        # an earlier check's open comments of the languages checked go; this one's come in
        data['notes'] = [n for n in data['notes'] if not (n.get('chapter') == ch and n.get('page') == pg and n.get('author') == 'check'
                                                          and n.get('layer') in checked and n.get('status') == 'open')] + new_notes
    notes_update(project, change)
    return out


def notes_update(project, change):
    """notes.json changed under a lock, read again inside it: `change(data)` edits it in place and its return is
    returned. Several jobs run at once (different pages of one work): each writes only its own change."""
    import fcntl
    path = os.path.join(proj_dir(project), '.capikoma', 'notes.json')
    makedirs_for(path)
    with open(path + '.lock', 'a') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            data = json.load(open(path, encoding='utf-8'))
        except Exception:
            data = {'notes': []}
        data.setdefault('notes', [])
        r = change(data)
        tmp = path + f'.{os.getpid()}.tmp'
        json.dump(data, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
        os.replace(tmp, path); chown(path)
        return r


def close_check_notes(project, ch, pg, langs, reply='De la versión anterior: los textos se rehicieron.'):
    """The final review's open comments of a page in these languages, closed: they were about texts that are gone
    (a person's comments stay). -> how many."""
    import time
    now = int(time.time() * 1000)

    def change(data):
        n = 0
        for x in data['notes']:
            if x.get('chapter') == ch and x.get('page') == pg and x.get('author') == 'check' and x.get('status') == 'open' and x.get('layer') in langs:
                x.update(status='dismissed', reply=reply, updated=now); n += 1
        return n
    return notes_update(project, change)


def note_lang(n, base):
    """The language a comment is about: its step (texts = the base language, tr:xx) or the column it was drawn on."""
    st = n.get('step') or ''
    if st == 'texts':
        return base
    if st.startswith('tr:'):
        return st[3:]
    return n.get('layer') if n.get('layer') in LANGS else None


def address_notes(c, project, ch, pg, ids=None, log=print, after=None):
    """The open comments of the page about its texts, solved by Claude (the texts under each one rewritten); the
    comments are marked done with what was done, or answered when words can't solve them. `after`: a list the
    marking goes to, to run once the PSD is saved (a failed save leaves the comments open)."""
    import base64, yaml
    path = os.path.join(proj_dir(project), '.capikoma', 'notes.json')
    try:
        data = json.load(open(path, encoding='utf-8'))
    except Exception:
        return 0
    rl = rules(project)
    base = (rl.get('obra') or {}).get('idioma_base') or 'es'
    t = tree(c); doc = c.inspect(); W, H = doc['width'], doc['height']
    todo = [n for n in data.get('notes', []) if n.get('chapter') == ch and n.get('page') == pg and n.get('status') == 'open' and (not ids or n['id'] in ids)]
    items, layer_ids = [], {}
    for n in todo:
        lang = note_lang(n, base)
        if not lang:
            continue
        x, y, w, h = n['rect']
        R = (x * W, y * H, (x + w) * W, (y + h) * H)
        kids = [k for k in t.get(f'lang_{lang}', {}).get('children', []) if k.get('kind') == 'Type' and k.get('bounds')]
        def hit(b):
            return b[0] < R[2] and b[0] + b[2] > R[0] and b[1] < R[3] and b[1] + b[3] > R[1]
        near = [k for k in kids if hit(k['bounds'])] or sorted(kids, key=lambda k: abs(k['bounds'][0] + k['bounds'][2] / 2 - (R[0] + R[2]) / 2) + abs(k['bounds'][1] + k['bounds'][3] / 2 - (R[1] + R[3]) / 2))[:1]
        texts = []
        for k in near:
            cur = (c.run('type.info', layer=k['id']) or {}).get('text', '')
            src = next((bk for bk in t.get(f'lang_{base}', {}).get('children', []) if bk['name'] == k['name']), None) if lang != base else None
            texts.append({'layer': k['name'], 'text': cur, **({'base_text': (c.run('type.info', layer=src['id']) or {}).get('text', '')} if src else {})})
            layer_ids[(lang, k['name'])] = k['id']
        items.append({'note': n['id'], 'comment': n['text'], 'lang': lang, 'texts': texts})
    if not items:
        return 0
    ctx = yaml.safe_dump({k: rl[k] for k in ('obra', 'traduccion', 'estilo', 'glosario', 'voces') if k in rl}, allow_unicode=True, sort_keys=False)
    client = ai_client()
    resp = client.beta.messages.create(
        model=os.environ.get('CAPIKOMA_AI_MODEL', 'claude-opus-5-5'), max_tokens=8000,
        betas=['server-side-fallback-2026-07-01'], fallbacks='default',
        output_config={'effort': os.environ.get('CAPIKOMA_AI_EFFORT', 'medium'), 'format': {'type': 'json_schema', 'schema': NOTES_SCHEMA}},
        messages=[{'role': 'user', 'content': NOTES_PROMPT.format(context=ctx[:30000], items=json.dumps(items, ensure_ascii=False))}])
    log_spend(project, ch, pg, usage_of(resp), 'notes')
    if resp.stop_reason == 'refusal':
        raise SystemExit('the model declined these comments')
    changes = json.loads(next(b.text for b in resp.content if b.type == 'text')).get('changes', [])
    lang_of = {i['note']: i['lang'] for i in items}
    done, replies = set(), {}
    for ch_ in changes:
        lang = lang_of.get(ch_['note'])
        lid = layer_ids.get((lang, ch_['layer']))
        old = next((tx['text'] for i in items if i['note'] == ch_['note'] for tx in i['texts'] if tx['layer'] == ch_['layer']), None)
        replies.setdefault(ch_['note'], []).append(ch_.get('reply', ''))
        if lid is not None and ch_.get('text') and ch_['text'] != old:
            c.run('type.edit', layer=lid, text=ch_['text'])
            done.add(ch_['note'])
    def mark():
        # the comments, marked (written back the way the server keeps them, read again under the lock)
        import time
        now = int(time.time() * 1000)

        def change(data):
            for n in data['notes']:
                if n['id'] in replies:
                    n['reply'] = ' '.join(r for r in replies[n['id']] if r).strip() or n.get('reply', '')
                    if n['id'] in done:
                        n['status'] = 'done'
                    n['updated'] = now
        notes_update(project, change)
    if after is None:
        mark()
    else:
        after.append(mark)
    return len(done)


def compact_map(ns):
    """Fragment numbers in use -> the contiguous ones (1..n in the same order), only those that change."""
    return {n: i for i, n in enumerate(sorted(set(ns)), 1) if n != i}


def compact_fragments(c, log=print, keep=(), waiting=()):
    """A fragment number no group uses any more (its clean and its texts deleted) is closed up: every layer
    `fragment_N_K` of every group takes the contiguous number, so clean and texts keep matching. `keep`: numbers in
    use elsewhere (the page's mask, the reading's texts: a text cleaned before any other has its number, not 1).
    Returns the renames {old name: new name}."""
    t = tree(c)
    layers = [ch for g in GROUPS for ch in t.get(g, {}).get('children', []) if FRAG.match(ch['name'] or '')]
    wait_ns = [int(m.group(1)) for nm in waiting for m in [FRAG.match(nm or '')] if m]
    mp = compact_map([int(FRAG.match(ch['name']).group(1)) for ch in layers] + [int(n) for n in keep] + wait_ns)
    renames = {}
    # ascending: a number's new value is below it and already free (the smaller ones moved first)
    for ch in sorted(layers, key=lambda ch: int(FRAG.match(ch['name']).group(1))):
        n, k = FRAG.match(ch['name']).groups()
        if int(n) in mp:
            new = f'fragment_{mp[int(n)]}_{k}'
            c.run('layer.setProps', layer=ch['id'], name=new)
            renames[ch['name']] = new
    # the names waiting for Manga LaMa move with their number too (pending_rename takes them)
    for nm in waiting:
        m = FRAG.match(nm or '')
        if m and int(m.group(1)) in mp:
            renames[nm] = f'fragment_{mp[int(m.group(1))]}_{m.group(2)}'
    if renames:
        # (each move said: whoever names layers next, an agent, must use the new names)
        moved = sorted({(a, b) for a, b in ((n, mp[n]) for n in mp)})
        log(f"fragment numbers closed up: {', '.join(f'{a} -> {b}' for a, b in moved)} (every group's fragment_N_K renamed; read the page again before naming layers)")
    return renames


def pending_rename(project, ch, pg, renames):
    """The fragments waiting for the browser follow their layers' new names (and so do their uploads)."""
    if not renames:
        return
    p = pending_path(project, ch, pg)
    try:
        cur = json.load(open(p, encoding='utf-8'))
    except Exception:
        cur = []
    for x in cur:
        if x['name'] in renames:
            x['name'] = renames[x['name']]
            m = FRAG.match(x['name'])
            x['n'], x['k'] = int(m.group(1)), int(m.group(2))
    if cur:
        tmp = p + f'.{os.getpid()}.tmp'
        json.dump(cur, open(tmp, 'w', encoding='utf-8'))
        os.replace(tmp, p); chown(p)
    d = redraw_dir(project, ch, pg)
    if os.path.isdir(d):
        # ascending by old number: the target name is free (its layer moved before)
        for old, new in sorted(renames.items(), key=lambda kv: int(FRAG.match(kv[0]).group(1))):
            src = os.path.join(d, old + '.png')
            if os.path.exists(src):
                os.replace(src, os.path.join(d, new + '.png'))


def match_fragments(c, log=print, waiting=()):
    """Renames each clean layer after the text it sits on (the base language's, else any): clean/fragment_N_K
    then has the same N as its text in every language."""
    t = tree(c)
    texts = [ch for g in ['lang_es', 'lang_en', 'lang_pt'] for ch in t.get(g, {}).get('children', []) if FRAG.match(ch['name'] or '') and ch.get('bounds')]
    def overlap(a, b):
        w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]); h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
        return max(w, 0) * max(h, 0)
    # only a clean whose number no text has is renamed: one already named after a text stays (an agent's or a
    # person's next edit names it; renaming them all sent edits to another text), and so do retouches and the cleans
    # waiting for Manga LaMa (their name is their place in the wait)
    text_ns = {int(FRAG.match(x['name']).group(1)) for x in texts}
    have = [x['name'] for x in t.get('clean', {}).get('children', [])] + list(waiting)
    used = {}
    for nm in have:
        m = FRAG.match(nm or '')
        if m:
            used[int(m.group(1))] = max(used.get(int(m.group(1)), 0), int(m.group(2)))
    plan = []
    for ch in t.get('clean', {}).get('children', []):
        m = FRAG.match(ch['name'] or '')
        if not m or int(m.group(1)) in text_ns or ch['name'] in waiting:
            continue
        b = ch.get('bounds')
        best = max(texts, key=lambda x: overlap(b, x['bounds']), default=None) if b else None
        if not best or overlap(b, best['bounds']) <= 0:
            continue
        n = int(FRAG.match(best['name']).group(1))
        used[n] = used.get(n, 0) + 1
        plan.append((ch, f'fragment_{n}_{used[n]}'))
    # (the new names take K after every name in use: none is taken twice)
    changed = 0
    for ch, name in plan:
        if ch['name'] != name:
            c.run('layer.setProps', layer=ch['id'], name=name); changed += 1
    log(f'clean layers renumbered after their texts: {changed} changed')


def kit_layer_plan(page_kids, kit_kids, changed, gone):
    """What a per-layer save does in one group (realtime phase 4: two editors on other layers never overwrite each
    other): the layers named in `changed` come from the kit (`kit_kids`, top first) by name, each in the place of the
    page's layer of that name, or a new one next to its kit neighbour that the page has (below the one above it,
    above the one below it, else on top of the group); `gone` go. Every other layer of the page stays as it is.
    -> [('delete', name) | ('put', kit_id, name, anchor name or None, 'replace'|'below'|'above'|'into')]."""
    on_page = {k['name'] for k in page_kids}
    changed, gone = set(changed or []), set(gone or []) - set(changed or [])
    out = [('delete', n) for n in [k['name'] for k in page_kids] if n in gone]
    names = [k['name'] for k in kit_kids]
    kept = lambda n: n in on_page and n not in gone or n in changed
    for i, k in enumerate(kit_kids):
        if k['name'] not in changed:
            continue
        if k['name'] in on_page:
            out.append(('put', k['id'], k['name'], k['name'], 'replace'))
            continue
        up = next((n for n in reversed(names[:i]) if kept(n)), None)
        down = next((n for n in names[i + 1:] if n in on_page and n not in gone), None)
        out.append(('put', k['id'], k['name'], up, 'below') if up else ('put', k['id'], k['name'], down, 'above') if down else ('put', k['id'], k['name'], None, 'into'))
    return out


def merge_kit(c, kit, layers, log=print, offsets=None):
    """Brings the editor's changed layers into the open page PSD: `layers` ({group: {changed: [names], gone:
    [names]}}, the x-kit-layers header) names the layers of each group the browser changed or made (taken from the
    kit by name, kit_layer_plan) and the ones it deleted; every other layer of the page stays as it is (realtime
    phase 4: two editors on other layers never overwrite each other). Layers without a standard name get the next
    fragment number. `offsets` ({group: [x, y]}) is where each group sat in the browser (the page's columns side by
    side): taken back out here. Returns the groups it took (the views to render again follow them)."""
    offsets = offsets or {}
    if not os.path.exists(kit):
        raise SystemExit('kit not found')
    page_t = tree(c)
    c.call('doc.open', path=os.path.abspath(kit))
    kit_t = tree(c)
    sess = c.call('session.list')
    docs = sess.get('documents') if isinstance(sess, dict) else sess
    kit_i = next((i for i, d in enumerate(docs) if os.path.basename(str(d.get('path') or d.get('name') or '')) == os.path.basename(kit)), len(docs) - 1)
    page_i = 0 if kit_i != 0 else 1
    nums = [int(m.group(1)) for g in GROUPS for ch_ in page_t.get(g, {}).get('children', []) for m in [FRAG.match(ch_['name'] or '')] if m]
    nxt = [max(nums, default=0) + 1]

    def fix_name(name):
        if FRAG.match(name or ''):
            return name
        n = f'fragment_{nxt[0]}_1'; nxt[0] += 1
        return n

    moved, took = 0, []
    # per layer: only the layers the editor changed, by name; the rest of each group is left as it is
    for g, want in layers.items():
        if g == 'base' or g not in GROUPS or g not in page_t or g not in kit_t and not (want or {}).get('gone'):
            continue
        took.append(g)
        ox, oy = (offsets.get(g) or [0, 0])[:2]
        for act in kit_layer_plan(page_t[g]['children'],
                                  (kit_t.get(g) or {}).get('children', []), (want or {}).get('changed'), (want or {}).get('gone')):
            c.call('doc.select', index=page_i)
            pt = tree(c)
            by_name = {ch_['name']: ch_ for ch_ in pt[g]['children']}
            if act[0] == 'delete':
                if act[1] in by_name:
                    c.run('layer.select', layer=by_name[act[1]]['id']); c.run('layer.delete')
                continue
            _, kid, name, anchor, how = act
            ids_before = set(_all_ids(c.inspect()['layers']))
            c.call('doc.select', index=kit_i)
            c.run('layer.copyToDocument', document=page_i, layers=[kid], offset=[-int(ox), -int(oy)])
            c.call('doc.select', index=page_i)
            new = [l for l in _flat(c.inspect()['layers']) if l['id'] not in ids_before]
            if not new:
                continue
            nid, old = new[0]['id'], by_name.get(name)
            c.run('layer.setProps', layer=nid, name=fix_name(name))
            if how == 'replace' and old:
                c.run('layer.moveTo', layer=nid, target=old['id'], position='above')
                c.run('layer.setProps', layer=old['id'], locked=False)
                c.run('layer.select', layer=old['id']); c.run('layer.delete')
            elif anchor in by_name:
                c.run('layer.moveTo', layer=nid, target=by_name[anchor]['id'], position=how)
            else:
                c.run('layer.moveTo', layer=nid, target=pt[g]['id'], position='into')
            moved += 1
    c.call('doc.select', index=kit_i)
    c.call('doc.close', index=kit_i)
    c.call('doc.select', index=0)
    log(f'merged {moved} layers from the browser (per layer: {", ".join(took) or "none"})')
    return took


def _flat(layers):
    out = []
    for l in layers:
        out.append(l); out += _flat(l.get('children') or [])
    return out


def _all_ids(layers):
    return [l['id'] for l in _flat(layers)]


def main(argv):
    if len(argv) < 4 or argv[0] not in ('init', 'migrate', 'render', 'validate', 'layers', 'edit', 'auto', 'translate', 'restore', 'kit', 'flush', 'live', 'agent-tool', 'agent-catalog', 'agent-items', 'agent-fit'):
        sys.exit(__doc__)
    cmd, project, ch, pg = argv[:4]
    # (the AI settings of the work's scan: its mode and its own prompts, prompts.py)
    import prompts
    prompts.use_work(proj_dir(project))
    try:
        if cmd == 'render':
            cmd_render(project, ch, pg, argv[4:] or None)
        elif cmd == 'edit':
            src = argv[4] if len(argv) > 4 else '-'
            ops = json.load(sys.stdin if src == '-' else open(src, encoding='utf-8'))
            cmd_edit(project, ch, pg, ops, by=os.environ.get('CAPIKOMA_BY', 'human'))
        elif cmd == 'clean-pieces':
            # (the mask model on the page's clean, ahead of the review that asks for it: 43 s of CPU after each new
            # clean, now while the agent writes its guion; the server starts it after a clean)
            import textmask
            img = cv2.imread(render_path(project, 'clean', ch, pg))
            raw_ = cv2.imread(raw_path(project, ch, pg))
            if img is not None and raw_ is not None and page_pieces(project, ch, pg) is not None:
                textmask.of_clean(proj_dir(project), ch, pg, img, (raw_.shape[1], raw_.shape[0]), chown=chown)
        elif cmd == 'restore':
            cmd_restore(project, ch, pg, argv[4])
        elif cmd == 'translate':
            cmd_translate(project, ch, pg, argv[4] if len(argv) > 4 else None)
        elif cmd == 'auto':
            if os.environ.get('CAPIKOMA_PROFILE'):
                import cProfile
                cProfile.runctx("cmd_auto(project, ch, pg, argv[4] if len(argv) > 4 else 'all')", globals(), locals(), os.environ['CAPIKOMA_PROFILE'])
            else:
                cmd_auto(project, ch, pg, argv[4] if len(argv) > 4 else 'all')
        elif cmd == 'kit':
            print(cmd_kit(project, ch, pg))
        elif cmd == 'agent-catalog':
            # the agent's tools (name, what it does, its input) for the agent API's index
            import agent
            print(json.dumps(agent.OUTSIDE_TOOLS, ensure_ascii=False))
        elif cmd == 'agent-items':
            # a chapter's guide: the items of the pages (a JSON list in), from this one process
            # (by the module flow reads: this file as __main__ is another copy, and the raw's kept measures went to it)
            import page as read_by
            print(json.dumps(read_by.detect_read(project, ch, json.load(sys.stdin)), ensure_ascii=False))
        elif cmd == 'agent-fit':
            # a guion's entries that won't fit at the raw's letter height ({lang, pages: {page: [{n, tag, text}]}} in), from this one process, no document
            import flow
            req = json.load(sys.stdin)
            print(json.dumps(flow.fit_pages(project, ch, req['lang'], req['pages']), ensure_ascii=False))
        elif cmd == 'agent-tool':
            # a measuring tool of the browser's agent (JSON in, JSON out): find_balloon, match_font, find_fonts
            import agent
            req = json.load(sys.stdin)
            print(json.dumps(agent.server_tool(project, ch, pg, req['name'], req.get('args') or {}), ensure_ascii=False))
        else:
            globals()[f'cmd_{cmd}'](project, ch, pg)
    except CapiError as e:
        sys.exit(f'capishot: {e}')
    except capi.PageLost as e:
        # (the words a person reads in the job's row, as they are: jobs.rs run_child)
        print(f'@@capikoma-said {e}', flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main(sys.argv[1:])
