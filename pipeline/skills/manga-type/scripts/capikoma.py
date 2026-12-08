"""Agent side of Capikoma's per-project state (<root>/<project>/.capikoma/).

  capikoma.py notes  <project> [chapter] [--all]   open notes (all statuses with --all), rect in raw px
  capikoma.py done   <project> <id> "<reply>"      mark a note done and say what was fixed
  capikoma.py review <project> <chapter>           per-page approval state (only the user approves)
  capikoma.py psd    <project> <chapter> [page] [lang]  PSDs the user edited by hand: never re-render those
  capikoma.py snap   <project> <chapter> <page> <mask|type_xx>  keep the current JSON in the history before editing it

Capikoma re-reads these files on every request and writes them atomically, so editing them here is safe.
"""
import json, os, sys, time, tempfile, shutil
from pathlib import Path

ROOT = Path(os.environ.get('CAPIKOMA_ROOT', 'D:/biblioteca'))


def state(project):
    return ROOT / project / '.capikoma'


def read(path, default):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError, ValueError):
        return default


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def now():
    return int(time.time() * 1000)


def raw_size(project, chapter, page):
    for ext in ('jpg', 'png', 'webp', 'jpeg'):
        p = ROOT / project / 'raw' / chapter / f'{page}.{ext}'
        if p.exists():
            from PIL import Image
            with Image.open(p) as im:
                return im.size
    return None


def cmd_notes(project, chapter=None, *flags):
    if chapter == '--all':
        chapter, flags = None, ('--all',)
    notes = read(state(project) / 'notes.json', {'notes': []})['notes']
    shown = 0
    for n in notes:
        if chapter and n['chapter'] != chapter:
            continue
        if n['status'] != 'open' and '--all' not in flags:
            continue
        x, y, w, h = n['rect']
        size = raw_size(project, n['chapter'], n['page'])
        where = (f'raw px {round(x*size[0])},{round(y*size[1])} {round(w*size[0])}x{round(h*size[1])}'
                 if size else f'frac {x:.3f},{y:.3f} {w:.3f}x{h:.3f}')
        print(f"{n['id']}  {n['chapter']} {n['page']} [{n['layer']}] {n['status']}  {where}\n    {n['text']}")
        if n.get('reply'):
            print(f"    -> {n['reply']}")
        shown += 1
    print(f'{shown} note(s)')


def cmd_done(project, note_id, reply, status='done'):
    path = state(project) / 'notes.json'
    f = read(path, {'notes': []})
    for n in f['notes']:
        if n['id'] == note_id:
            n['status'], n['reply'], n['updated'] = status, reply, now()
            write(path, f)
            print(f'{note_id}: {status}')
            return
    sys.exit(f'unknown note {note_id}')


def cmd_review(project, chapter):
    pages = read(state(project) / 'review.json', {'pages': {}})['pages'].get(chapter, {})
    if not pages:
        print('nothing reviewed yet')
    for pg in sorted(pages):
        print(pg, '  '.join(f'{k}={v}' for k, v in sorted(pages[pg].items())))


def mtime_ms(p):
    try:
        return int(p.stat().st_mtime * 1000)
    except FileNotFoundError:
        return None


def hand_edited(project, chapter, page, lang, db):
    base = ROOT / project / f'type_{lang}' / chapter
    psd = mtime_ms(base / f'{page}.psd')
    if psd is None:
        return False
    rec = db.get(f'{chapter}/{page}/{lang}')
    if rec is not None:
        return abs(psd - rec) > 1500
    png = mtime_ms(base / f'{page}.png') or 0
    return psd > png + 2000


def cmd_psd(project, chapter, page=None, lang=None):
    db = read(state(project) / 'psd.json', {})
    langs = [lang] if lang else sorted(d.name[5:] for d in (ROOT / project).glob('type_*') if d.is_dir())
    hits = []
    for lg in langs:
        d = ROOT / project / f'type_{lg}' / chapter
        pages = [page] if page else sorted(p.stem for p in d.glob('*.psd'))
        hits += [f'{pg}/{lg}' for pg in pages if hand_edited(project, chapter, pg, lg, db)]
    print('hand-edited (compile PSD -> PNG only, never re-render from JSON):' if hits else 'no hand-edited PSDs')
    for h in hits:
        print(' ', h)


def cmd_snap(project, chapter, page, kind):
    src = ROOT / project / ('boxes' if kind == 'mask' else kind) / chapter / f'{page}.json'
    if not src.exists():
        print(f'{src} does not exist yet, nothing to keep')
        return
    dst = state(project) / 'history' / chapter / page / f'{kind}@{now()}@ai-cli.json'
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    print(dst)


CMDS = {'notes': cmd_notes, 'done': cmd_done, 'review': cmd_review, 'psd': cmd_psd, 'snap': cmd_snap,
        'dismiss': lambda p, i, r: cmd_done(p, i, r, 'dismissed')}

if __name__ == '__main__':
    if len(sys.argv) < 3 or sys.argv[1] not in CMDS:
        sys.exit(__doc__)
    CMDS[sys.argv[1]](*sys.argv[2:])
