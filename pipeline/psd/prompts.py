"""A scan's (or Group's) own AI settings: the mode of the automatic flow and the prompts it changed.

Kept in `<root>/.capikoma/prompts/<scan>.json` (a Group's scan is negative, groups.rs), written by the server
(prompts.rs): {"mode": "rapido" | "economico", "prompts": {<kind>: text}}. A kind not there uses Capikoma's default.
Every job knows its work, and the work its scan (`<work>/.capikoma/scan.json`): `use_work` at a job's start makes the
settings of that work's scan the ones `mode()` and `text()` answer.

Kinds:
- `traduccion`: how to translate (the studio's rules, translating.md): the app's Traducir con IA, the automatic flow,
  Capibot and the outside agents' guide all read it.
"""
import json
import os

ROOT = os.environ.get('CAPIKOMA_ROOT', '/data')
MODES = ('rapido', 'economico')
KINDS = ('traduccion',)
MOST = 20000  # characters a prompt may have

_now = {'scan': None, 'settings': {}}


def path_of(scan):
    return os.path.join(ROOT, '.capikoma', 'prompts', f'{int(scan)}.json')


def work_scan(work_dir):
    """The scan of a work (`{"scan": 12}`; a Group `{"group": 3}` is scan -3), or None."""
    try:
        v = json.load(open(os.path.join(work_dir, '.capikoma', 'scan.json'), encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if isinstance(v.get('scan'), int) and v['scan'] > 0:
        return v['scan']
    if isinstance(v.get('group'), int) and v['group'] > 0:
        return -v['group']
    return None


def load(scan):
    """A scan's settings as saved ({} when it has none)."""
    if scan is None:
        return {}
    try:
        d = json.load(open(path_of(scan), encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def use_work(work_dir):
    """The settings of `work_dir`'s scan are the ones answered from now on in this process."""
    scan = work_scan(work_dir)
    _now['scan'], _now['settings'] = scan, load(scan)


def use(settings):
    """Settings given whole (a prompt's test: the text being tried, not the one saved)."""
    _now['scan'], _now['settings'] = None, dict(settings or {})


def mode():
    """Económico unless the scan chose Rápido (the owner, 2026-11-18: cheap first, the best quality kept)."""
    m = _now['settings'].get('mode')
    return m if m in MODES else 'economico'


def text(kind):
    """The scan's own text for `kind`, or None (Capikoma's default)."""
    t = (_now['settings'].get('prompts') or {}).get(kind)
    return t.strip()[:MOST] if isinstance(t, str) and t.strip() else None


SAMPLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'samples', 'prompt-sample.png')


def run_test(req, log=lambda *a: None):
    """A prompt tried on a page (`image`: a path, or none: Capikoma's sample page) as the automatic flow uses it: the
    page read and translated into Spanish with `prompt` as the scan's text of `kind` (none: the default) and `mode`.
    Nothing is saved. -> {items: [{n, kind, source, es}], secs, mode, usage: [the calls' usage]}."""
    import time
    import cv2
    import tempfile
    import page as P
    if req.get('kind', 'traduccion') not in KINDS:
        raise ValueError(f"kind is one of {', '.join(KINDS)}")
    use({'mode': req.get('mode'), 'prompts': {req.get('kind', 'traduccion'): req['prompt']} if (req.get('prompt') or '').strip() else {}})
    src = req.get('image') or SAMPLE
    img = cv2.imread(src)
    if img is None:
        raise ValueError('the image could not be read')
    H, W = img.shape[:2]
    f = min(1.0, 1568 / max(H, W))
    d = tempfile.mkdtemp(prefix='prompt-test-')
    sp = os.path.join(d, 'page.png')
    cv2.imwrite(sp, cv2.resize(img, (int(W * f), int(H * f)), interpolation=cv2.INTER_AREA) if f < 1 else img)
    t = time.time()
    blocks, usage = P.ai_vision(sp, '', {}, None, langs=('es',))
    usages = [usage]
    P.keep_read_translations(blocks, ['es'])
    usages += P.translate_blocks(blocks, {}, ['es'], sp, log)
    order = P.reading_order([b['box'] for b in blocks]) if blocks else []
    items = [{'n': n, 'kind': blocks[i].get('kind') or '', 'source': blocks[i].get('source') or '', 'es': blocks[i].get('es') or ''}
             for n, i in enumerate(order, 1)]
    import shutil
    shutil.rmtree(d, ignore_errors=True)
    return {'items': items, 'secs': round(time.time() - t, 1), 'mode': mode(), 'usage': [u for u in usages if u]}


def defaults():
    """Capikoma's own text of every kind (what a scan's Prompts start from)."""
    import page as P
    return {'traduccion': P.translating_default()}


if __name__ == '__main__':
    import sys
    # (by the module page.py imports: run as a script this file is another copy, and the settings `use` set were
    # not the ones page.py read)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import prompts as M
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'test':
        print(json.dumps(M.run_test(json.load(sys.stdin)), ensure_ascii=False))
    elif cmd == 'defaults':
        print(json.dumps(M.defaults(), ensure_ascii=False))
    else:
        sys.exit('prompts.py test|defaults (JSON in on stdin for test)')
