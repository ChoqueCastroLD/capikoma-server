"""A page's guion (web/script.js's twin, same cases: testdata/script_cases.json): the translation in reading order, an
entry per balloon or text, entries separated by blank lines, line breaks inside one kept. Its first line may start
with `TAG: ` (the work's tag, matched without case or accents; an unknown tag in capitals with no digit kept as written); no tag is
TEXTO. lines starting `#` or `//` are comments, `Página 3` lines start a page. And how the pipeline letters from it: the page's stored
guion (`.capikoma/script/<ch>/<pg>.<lang>.json`, src/script.rs) and the work's tags (`.capikoma/tags.json`)."""
import json
import os
import re
import unicodedata

DEFAULT_TAGS = ['TEXTO', 'GRITO', 'NARRACION', 'PENSAMIENTO', 'NOTA', 'SFX', 'TITULO', 'SISTEMA']
PAGE_RE = re.compile(r'^(?:page|p[aá]gina|pag|p[aá]g\.?|pg\.?|p)\s*0*(\d+)\s*[:.\-]?$', re.I)
TAG_RE = re.compile(r'^(?=[^:]*[^\W\d_])((?:[^\W\d_]|[0-9])(?:[^\W\d_]|[0-9]| ){0,39}?)\s*:\s*(.*)$')


def norm_tag(s):
    """A tag's name to compare: capitals, no accents, single spaces."""
    s = ''.join(c for c in unicodedata.normalize('NFD', str(s or '')) if not unicodedata.combining(c))
    return re.sub(r'\s+', ' ', s.upper()).strip()


def unescaped(line):
    """A line's words: `\\#` and `\\//` at its start are the literal characters."""
    return line[1:] if line.startswith('\\#') or line.startswith('\\//') else line


def parse(text, tags=DEFAULT_TAGS):
    """The guion read into entries [{tag, text, note, page, line, unknown}] in order. Each entry's pin (its item) is
    never in the text: the stored guion keeps it beside its words (`entries[].item`)."""
    known = {norm_tag(t): t for t in tags}
    out, page, cur = [], None, None

    def end():
        nonlocal cur
        if cur and cur['lines']:
            out.append({'tag': cur['tag'], 'text': '\n'.join(cur['lines']), 'note': False, 'page': cur['page'], 'line': cur['line'], 'unknown': cur['unknown']})
        cur = None
    for i, raw in enumerate(str(text or '').replace('\r\n', '\n').replace('\r', '\n').split('\n')):
        line = raw.strip()
        if not line:
            end(); continue
        pm = PAGE_RE.match(line)
        if pm:
            end(); page = int(pm.group(1)); continue
        # (in the middle of an entry it is skipped: adding a comment never splits an entry)
        if line.startswith('#') or line.startswith('//'):
            out.append({'tag': '', 'text': re.sub(r'^(#+|//)\s*', '', line), 'note': True, 'page': page, 'line': i, 'unknown': False}); continue
        if cur:
            cur['lines'].append(unescaped(line)); continue
        cur = {'tag': 'TEXTO', 'lines': [], 'page': page, 'line': i, 'unknown': False}
        tm = TAG_RE.match(line)
        name = re.sub(r'\s+', ' ', tm.group(1).strip()) if tm else ''
        if name and len(name.split(' ')) <= 3 and (norm_tag(name) in known or (name == name.upper() and not re.search(r'[0-9]', name))):
            cur['tag'] = known.get(norm_tag(name), name)
            cur['unknown'] = norm_tag(name) not in known
            if tm.group(2).strip():
                cur['lines'].append(unescaped(tm.group(2).strip()))
            continue
        cur['lines'].append(unescaped(line))
    end()
    return out


# ---- the stored guion, for the pipeline (src/script.rs writes it)

# the tags a work starts with: their role and font (src/script.rs DEFAULT_TAGS)
TAG_DEFAULTS = (('TEXTO', 'dialogue', '1. Diálogos Principales/NewWildWordsRoman.TTF'),
                ('GRITO', 'shout', 'Fuentes Para Manga & Comic/CC Wild Words Int Bold Italic.ttf'),
                ('NARRACION', 'narration', 'Fuentes Para Manga & Comic/CCMegaCityDowntown-Bold.ttf'),
                ('PENSAMIENTO', 'thought', 'Fuentes Para Manga & Comic/CC Wild Words Int Italic.ttf'),
                ('NOTA', 'note', 'Fuentes CON TILDE/Avenir Next Rounded W01 Bold.ttf'),
                ('SFX', 'sound', 'Fuentes CON TILDE/KGMissKindyMarker.ttf'),
                ('TITULO', 'title', 'Fuentes Para Manga & Comic/CCElephantmen-Regular.otf'),
                ('SISTEMA', 'system', 'Fuentes CON TILDE/Roboto-Medium.ttf'))
ROLES = ('dialogue', 'shout', 'narration', 'thought', 'note', 'sound', 'title', 'system')


def tags_path(work_dir):
    return os.path.join(work_dir, '.capikoma', 'tags.json')


def tags(work_dir):
    """The work's tags ([{name, role, font, size, case, ...}]): saved, else the defaults. The one source of a role's font."""
    try:
        saved = json.load(open(tags_path(work_dir), encoding='utf-8'))['tags']
        # (tags saved before SISTEMA was a default have it too: src/script.rs with_system)
        if not any(t.get('role') == 'system' for t in saved):
            names = {norm_tag(t.get('name')) for t in saved}
            name = next(n for n in ['SISTEMA'] + [f'SISTEMA {i}' for i in range(2, 99)] if norm_tag(n) not in names)
            saved = saved + [{'name': name, 'role': 'system', 'font': TAG_DEFAULTS[7][2], 'soft_font': True, 'size': 'auto', 'color': '#000000', 'align': 'center', 'case': 'como está'}]
        return saved
    except Exception:  # noqa: BLE001 (none saved)
        return [{'name': n, 'role': r, 'font': f, 'soft_font': True, 'size': 'auto', 'color': '#000000', 'align': 'center', 'case': 'como está'} for n, r, f in TAG_DEFAULTS]


def role_fonts(work_dir):
    """role -> font file: the first tag of each role that has one, else TEXTO's (src/script.rs role_fonts)."""
    return fonts_by_role(tags(work_dir))


def fonts_by_role(tag_list):
    first = lambda r: next((t['font'] for t in tag_list if t.get('role') == r and t.get('font')), None)
    texto = first('dialogue') or TAG_DEFAULTS[0][2]
    return {r: first(r) or texto for r in ROLES}


def learn_fonts(work_dir, used):
    """A work with no tags of its own keeps the fonts its first typesetting chose per role ({role: font file}). -> what it took."""
    if os.path.exists(tags_path(work_dir)):
        return []
    fresh = [dict(t, font=str(used.get(t['role']) or t['font']).split('/fuentes/', 1)[-1]) for t in tags(work_dir)]
    os.makedirs(os.path.dirname(tags_path(work_dir)), exist_ok=True)
    tmp = tags_path(work_dir) + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump({'tags': fresh}, f, ensure_ascii=False, indent=2)
    os.replace(tmp, tags_path(work_dir))
    return [{'rol': r, 'fuente': str(f).split('/fuentes/', 1)[-1]} for r, f in used.items()]


MARK_RE = re.compile(r'(?<![\w*])(\*{1,3})(?=[^\s*])(.+?)(?<=[^\s*])\1(?![\w*])', re.S)


def split_marks(text):
    """A guion entry's words with its marks taken out: **bold**, *italic*, ***both***, as a letterer's script marks
    them. -> (the words to letter, [{words, bold, italic}]). Asterisks with no pair stay (a sound «*CENSORED*» has
    its pair: it is italic, as written)."""
    marks = []

    def one(m):
        k = len(m.group(1))
        marks.append({'words': m.group(2), 'bold': k >= 2, 'italic': k in (1, 3)})
        return m.group(2)
    return MARK_RE.sub(one, str(text or '')), marks


def stored(work_dir, ch, pg, lang):
    """The page's guion in `lang` as kept ({text, version, entries: [{id, tag, text, n?, layer?, item?, edited?}], gone?: [{layer, n?, ...}]}), or None.
    `item`: the entry's pin. Each entry's words come without their marks (split_marks), `marks` beside them."""
    try:
        s = json.load(open(os.path.join(work_dir, '.capikoma', 'script', ch, f'{pg}.{lang}.json'), encoding='utf-8'))
    except Exception:  # noqa: BLE001 (no guion for this page)
        return None
    for e in s.get('entries') or []:
        if '*' in str(e.get('text') or ''):
            e['text'], mk = split_marks(e['text'])
            if mk:
                e['marks'] = mk
    return s


def order_path(work_dir, ch, pg):
    return os.path.join(work_dir, '.capikoma', 'detect', ch, f'{pg}.order.json')


def write_order(work_dir, ch, pg, items):
    """detect's items to letter in reading order ({n, box, kind, lh, room?, text?}, raw px), for src/script.rs: the k-th
    entry of the guion goes to the k-th of them, a click in one's box places an entry in it, and `text` (the OCR's) tells
    the raw's words left in a translation."""
    rows = [{'n': it['n'], 'box': [round(float(v), 1) for v in it['box']], 'kind': it.get('kind') or '',
             'lh': (it.get('hint') or {}).get('letter_height'), **({'room': it['room']} if it.get('room') else {}),
             **({'text': it['text']} if it.get('text') and it['text'] != '[?]' else {})}
            for it in items if not it.get('in_art')]
    p = order_path(work_dir, ch, pg)
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        old = json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None
        if old != {'items': rows}:
            tmp = p + f'.{os.getpid()}.tmp'
            json.dump({'items': rows}, open(tmp, 'w', encoding='utf-8'))
            os.replace(tmp, p)
    except (OSError, ValueError):
        pass


def entries_by_item(work_dir, ch, pg, lang):
    """The guion's entries with the item each goes to, as src/script.rs `links` has them: [(entry, n or None, placed)]. A placed
    entry keeps its item, or none as point text; the rest take the items left in reading order."""
    s = stored(work_dir, ch, pg, lang)
    if not s:
        return []
    try:
        order = json.load(open(order_path(work_dir, ch, pg), encoding='utf-8'))['items']
    except Exception:  # noqa: BLE001 (detect not run yet)
        order = []
    # (an entry pinned to an item takes it; one pinned to an item that takes none (in_art, rejected) none)
    entries = s.get('entries') or []
    ns = {it['n'] for it in order}
    # (a text whose entry left the guion is still on the page: its item is taken)
    taken = {e['n'] if e.get('n') is not None else e.get('item') for e in entries} - {None}
    taken |= {g['n'] for g in s.get('gone') or [] if g.get('n') is not None}
    free = iter([it['n'] for it in order if it['n'] not in taken])
    out = []
    for e in entries:
        placed = e.get('n') is not None or bool(e.get('layer'))
        n = e.get('n') if placed else (e['item'] if e['item'] in ns else None) if e.get('item') is not None else next(free, None)
        out.append((e, n, placed))
    return out


def letter_items(work_dir, ch, pg, lang):
    """The guion's entries as page_auto / letter_items take them: [{n, text, role, font?, size?, look?}] (the words cased
    by their tag, never the tag itself; an entry with no item yet, or placed by hand, left out). [] when the page has
    no guion. `look`: its tag's, when someone saved one there (tag_from_text, Guardar en): it wins over the raw's."""
    by_name = {norm_tag(t['name']): t for t in tags(work_dir)}
    out = []
    for e, n, placed in entries_by_item(work_dir, ch, pg, lang):
        if not placed and n is not None and str(e.get('text') or '').strip():
            out.append(entry_row(e, n, by_name))
    return out


def placed_items(work_dir, ch, pg, lang):
    """The guion's entries already lettered (placed on their item), as letter_items has the rest: a translation done
    again leaves them pointing at letters in the old words (auto.stale_typed)."""
    by_name = {norm_tag(t['name']): t for t in tags(work_dir)}
    return [entry_row(e, n, by_name) for e, n, placed in entries_by_item(work_dir, ch, pg, lang)
            if placed and n is not None and str(e.get('text') or '').strip()]


def entry_row(e, n, by_name):
    """An entry ({tag, text}) as lettering takes it: {n, text, tag, role?, font?, size?, look?}, from its tag (`by_name`: the work's tags by norm_tag)."""
    text = str(e.get('text') or '').strip()
    t = by_name.get(norm_tag(e.get('tag'))) or {}
    row = {'n': int(n), 'text': text.upper() if t.get('case') == 'MAYÚSCULAS' else text, 'tag': str(e.get('tag') or '')}
    if t.get('role'):
        row['role'] = t['role']
    # (a soft font is the role's: letterfit reads it as that, and takes another when the raw's letters are clearly another form)
    if t.get('font') and not t.get('soft_font'):
        row['font'] = t['font']
    if isinstance(t.get('size'), (int, float)):
        row['size'] = t['size']
    if t.get('look'):
        row['look'] = True
    if e.get('marks'):
        row['marks'] = e['marks']
    return row


def item_tags(work_dir, ch, pg, lang):
    """Each item's tag in the guion, lettered or not: {n: its entry's tag's name}."""
    return {int(n): str(e.get('tag') or 'TEXTO') for e, n, _ in entries_by_item(work_dir, ch, pg, lang) if n is not None}


def text_of(rows):
    """A guion's text from (tag, words) rows: `TAG: words`, an entry per row, a blank line between."""
    return '\n\n'.join(f'{tag}: {words.strip()}' for tag, words in rows if words.strip())


def write_new(work_dir, ch, pg, lang, rows, by='ai'):
    """A page's guion in `lang` made from a tool's texts ([{tag, text, n, layer}] in reading order), when the page has
    none yet (a person's or an agent's guion is never replaced). -> whether it was written."""
    if stored(work_dir, ch, pg, lang) or not rows:
        return False
    import time
    rows = [r for r in rows if str(r.get('text') or '').strip()]
    entries = [{'id': f'e{i + 1}', 'tag': r.get('tag') or 'TEXTO', 'text': str(r['text']).strip(),
                **({'n': r['n']} if r.get('n') is not None else {}), **({'layer': r['layer']} if r.get('layer') else {})} for i, r in enumerate(rows)]
    s = {'text': text_of([(e['tag'], e['text']) for e in entries]), 'version': 1, 'by': by, 'at': int(time.time() * 1000), 'next': len(entries), 'entries': entries}
    p = os.path.join(work_dir, '.capikoma', 'script', ch, f'{pg}.{lang}.json')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + f'.{os.getpid()}.tmp'
    json.dump(s, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    os.replace(tmp, p)
    return True
