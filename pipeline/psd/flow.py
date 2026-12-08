"""An outside agent's page in a few calls: detect's items by their number, cleaned and lettered server-side.

Every tool takes `n`, the number `measure detect` gives an item, which is also the N of every layer made for it
(clean/fragment_N_K, lang_xx/fragment_N_K: page.item_numbers). On top of the agent's tools (agent.py):

- clean_items {items: [n...] | "all"}: each item down the free cleaning ladder, one after the other (bubble_clean,
  then a fill from a plain ground, then erase: plain parts filled, the drawing left for Manga LaMa on the person's
  GPU or browser, never here), each checked on the clean view (letters left?) and shown to the page's viewers as it
  lands; one answer per item: the method, ok / left / waiting for Manga LaMa, and what to do when it failed.
- letter_items {lang, items: [{n, text}]}: the agent's translations set in their items: the work's font for the
  item's role, the raw's letter height, lines broken to the balloon's shape, centred in it, the raw's colour and
  outline when they can be trusted; one answer per item with the CHECKs to fix (edit_text {n}).

Coordinates are raw px, as in agent.py."""
import json
import os
import functools
import re
import zlib

import cv2
import numpy as np

import hints
import page as P
import textmask
import layout
import ocr

FIRST_TOOLS = ('page_auto', 'type_auto', 'clean_items', 'letter_items')
# tools whose `n` names a text of the item (its layer in the language); the rest take its place on the page
NAME_TOOLS = ('tag_from_text', 'edit_text', 'center_in_balloon', 'center_on_original', 'delete_text', 'fade', 'clip_to_panel', 'translate_text', 'text_perspective', 'text_shape', 'text_style')
PLACE_TOOLS = ('bubble_clean', 'clean_zone', 'erase', 'erase_preview', 'add_text', 'reletter', 'compare', 'look', 'find_balloon', 'match_font', 'redo_clean')
LEFT_OK = 0.03  # a clean is done when at most this share of the item's letters is left


def base_lang(project):
    return (P.rules(project).get('obra') or {}).get('idioma_base') or 'es'


def line_pad(box, k, W=None, H=None):
    """A line of letters grown by `k` of its letters' height: its short side (a column of letters one under the other is tall: grown by its length, Fire Punch
    p002's "AAAAAH!" column took 97 px of the boy's hair beside it). -> pad's box."""
    return pad(box, 0, max(3.0, k * min(float(box[2]) - float(box[0]), float(box[3]) - float(box[1]))), W, H)


def pad(box, k=0.12, least=3, W=None, H=None):
    """A raw-px box grown on every side by `k` of its height (at least `least` px), kept on the page."""
    x0, y0, x1, y1 = [float(v) for v in box]
    m = max(least, k * (y1 - y0))
    out = [x0 - m, y0 - m, x1 + m, y1 + m]
    if W is not None:
        out = [max(0.0, out[0]), max(0.0, out[1]), min(float(W), out[2]), min(float(H), out[3])]
    return [round(v) for v in out]


# ---------------------------------------------------------------- the items

def items_of(pg_):
    """detect's items of the page by n (detect cached for the raw: no model runs again), once per job."""
    if getattr(pg_, '_items', None) is None:
        d = P.detect_page(pg_.project, pg_.ch, pg_.pg, log=lambda *a: None)
        pg_._items = {int(it['n']): it for it in d['items']}
        mark_mates(getattr(pg_, 'raw', None), pg_._items)
        pg_._rejected = {int(r['n']) for r in d.get('rejected') or [] if r.get('n') is not None}
    return pg_._items


def mark_mates(raw, its):
    """Each balloon item's `mates`: the text boxes of the other items whose letters sit in the same balloon (a double
    balloon read as two items), so that its room is its own part of the balloon (balloon_inside): Fire Punch p061's
    «PARECE QUE NO TIENE FRÍO» took the whole double balloon and ran over «ES UN BENDECIDO»."""
    if raw is None:
        return
    balloons = [it for it in its.values() if it.get('kind') == 'balloon' and it.get('text_box')]
    for it in balloons:
        it.pop('mates', None)
    for it in balloons:
        try:
            m = per_item('inside', raw, it, lambda: balloon_inside_of(raw, it))
        except Exception:  # noqa: BLE001
            continue
        if m is None:
            continue
        H, W = m.shape[:2]
        for o in balloons:
            if o is it:
                continue
            cx, cy = int((o['text_box'][0] + o['text_box'][2]) / 2), int((o['text_box'][1] + o['text_box'][3]) / 2)
            if 0 <= cy < H and 0 <= cx < W and m[cy, cx]:
                it.setdefault('mates', []).append([float(v) for v in o['text_box']])


def split_for_mates(m, it):
    """A shared balloon's inside cut to the item's own part: the side of each mate's bisector its letters are on."""
    if m is None or not it.get('mates'):
        return m
    H, W = m.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    tb = it['text_box']
    ax, ay = (tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2
    keep = m.copy()
    for b in it['mates']:
        bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        # (nearer its own letters' middle than the mate's, with 3 px left between the two parts)
        d = (xx - (ax + bx) / 2) * (ax - bx) + (yy - (ay + by) / 2) * (ay - by)
        keep &= d > 3 * max(1e-6, float(np.hypot(ax - bx, ay - by)))
    return keep if keep.any() else m


def item(pg_, n):
    its = items_of(pg_)
    n = int(n)
    if n in its:
        return its[n]
    if n in pg_._rejected:
        raise ValueError(f'item {n} was rejected (not lettering): measure detect {{"unreject":[{n}]}} puts it back')
    raise ValueError(f'detect has no item {n} on this page (items: {sorted(its)})')


def layer_tilt(pg_, lang, n):
    """Item `n`'s first text layer's turn and lean (degrees, + clockwise; + top to the right, as letter_items'
    rotate and skew: its transform read as a lean, then a turn, agent.skew_about then rotate_about). -> (angle,
    skew) or None (no text)."""
    names = text_names(pg_, lang, n)
    if not names:
        return None
    lid = P.find(P.tree(pg_.c), f'lang_{lang}', names[0])['id']
    a, b, c, d = ((pg_.c.run('type.info', layer=lid) or {}).get('transform') or [1, 0, 0, 1, 0, 0])[:4]
    return tilt_of(a, b, c, d)


def tilt_of(a, b, c, d):
    """A transform's 2x2 part [a c; b d] as (turn, lean) degrees: R(turn) times a lean of k = tan(lean) (x - k y)."""
    t = float(np.arctan2(b, a))
    co, si = np.cos(t), np.sin(t)
    return round(float(np.degrees(t)), 1), round(float(np.degrees(np.arctan2(-(co * c + si * d), co * a + si * b))), 1)


def text_names(pg_, lang, n):
    """The text layers of item `n` in a language, in order (fragment_n_1 first)."""
    names = [x['name'] for x in P.tree(pg_.c).get(f'lang_{lang}', {}).get('children', []) if x.get('kind') == 'Type' and P.fragment_n(x['name']) == int(n)]
    return sorted(names, key=lambda s: int(P.FRAG.match(s).group(2)))


def mark_words(pg_, lang, name, marks):
    """A text's words set apart as its guion marks them (script.split_marks: **bold**, *italic*): each mark's words
    found in the layer's text (any spacing or line break between them, any case) and set in a real bold or italic face
    (marked_face). -> the marks not set, with why."""
    lay = P.find(P.tree(pg_.c), f'lang_{lang}', name)
    if not lay or not marks:
        return []
    now = (pg_.c.run('type.info', layer=lay['id']) or {}).get('text') or ''
    miss = []
    for m in marks:
        ws = str(m.get('words') or '').split()
        hit = re.search(r'\s+'.join(re.escape(w) for w in ws), now, re.I) if ws else None
        if not hit:
            miss.append(m.get('words'))
            continue
        run = next((r for r in (pg_.c.run('type.info', layer=lay['id']) or {}).get('runs') or [] if r.get('start', 0) <= hit.start() < r.get('end', 0)), {})
        face = marked_face((run.get('style') or {}).get('font_family') or '', bool(m.get('bold')), bool(m.get('italic')))
        # (a real face, never a faux one (Capishot draws none): the family's own, or the closest family's; Fire Punch's
        # New Wild Words has no italic and its *VERDADERA* came out upright)
        if not face:
            miss.append(f"{m.get('words')} (the library has no {'bold ' if m.get('bold') else ''}{'italic ' if m.get('italic') else ''}face near {(run.get('style') or {}).get('font_family')})")
            continue
        pg_.c.run('type.setStyle', layer=lay['id'], range=[hit.start(), hit.end()], font=face[0], fontStyle=face[1])
    return miss


@functools.lru_cache(maxsize=1)
def library_faces():
    """Every (family, face) of the library's manifest (fuentes/manifest.txt), read once: library_face read and parsed
    it for each of 1800 fonts, a marked word cost a minute (Fire Punch c007's type_auto, 23 s to 1:42)."""
    try:
        lines = open(os.path.join(os.environ.get('MANGAS_DIR', P.ROOT), 'fuentes', 'manifest.txt'), encoding='utf-8').read().splitlines()
    except OSError:
        return ()
    rows = [[x.strip() for x in ln.split('|')] for ln in lines if ln.strip() and not ln.lstrip().startswith('#')]
    style = {os.path.splitext(os.path.basename(r[2].replace('\\', '/')))[0].lower(): r[1] for r in rows if len(r) >= 3 and r[0]}
    # (the family as Capishot knows the file, font_index's: the manifest's «Wild Words» for «Wild Wods Italic.ttf» it didn't)
    out = set()
    for fam, pth in P.font_index():
        st = style.get(os.path.splitext(os.path.basename(str(pth).replace('\\', '/')))[0].lower())
        if st is not None:
            out.add((fam, st))
    return tuple(sorted(out))


MARK_SKIP = {'new', 'cc', 'int', 'bb', 'dk', 'pro', 'std', 'regular', 'roman'}


@functools.lru_cache(maxsize=256)
def marked_face(family, bold, italic):
    """The library face a marked word takes: the family's own Bold / Italic / Bold Italic, else the one of the family
    nearest by name (New Wild Words: Wild Words Italic). -> (family, style) or None."""
    if not family or not (bold or italic):
        return None
    words = lambda f: {w for w in re.split(r'[^a-z0-9]+', f.lower()) if w and w not in MARK_SKIP}
    core = words(family)
    want = lambda st: ('bold' in st.lower()) == bold and ('italic' in st.lower() or 'oblique' in st.lower()) == italic
    best = None
    for fam, st in library_faces():
        full = f'{fam} {st}'
        if not want(full) or not core <= words(fam) | words(st):
            continue
        rank = (fam != family, len(words(fam) - core), len(fam))
        if best is None or rank < best[0]:
            best = (rank, (fam, st))
    return best[1] if best else None


def guion_marks(pg_, lang):
    """Every lettered entry's marks of the page's guion in `lang` set on its texts (after letter_items, type_auto,
    page_auto: the owner's **bold** and *italic* in the guion; Fire Punch c007's *VERDADERO* came out with its
    asterisks). -> how many texts took marks."""
    import script
    done = 0
    for e, n, _ in script.entries_by_item(P.proj_dir(pg_.project), pg_.ch, pg_.pg, lang):
        if n is None or not e.get('marks'):
            continue
        for nm in text_names(pg_, lang, n)[:1]:
            mark_words(pg_, lang, nm, e['marks'])
            done += 1
    return done


def sound_like_base(pg_, base, lg, n):
    """A sound's text in `lg` set as its base text is: its font and face, colour and effects (its outline, halo,
    shadow), and no bigger: Fire Punch c007 p187's PT «PÁ» came out in DJB Annalise and bigger, its «AM» without the
    raw's black outline its ES had."""
    b_ = text_names(pg_, base, n)
    t_ = text_names(pg_, lg, n)
    if not b_ or not t_:
        return
    src = next((x for x in pg_.texts(base) if x['name'] == b_[0]), None)
    dst = next((x for x in pg_.texts(lg) if x['name'] == t_[0]), None)
    if not src or not dst:
        return
    tree = P.tree(pg_.c)
    sid = P.find(tree, f'lang_{base}', b_[0])['id']
    did = P.find(tree, f'lang_{lg}', t_[0])['id']
    edit = {'lang': lg, 'name': t_[0], 'color': src['color']}
    if (src.get('font'), src.get('fontStyle')) != (dst.get('font'), dst.get('fontStyle')):
        edit['font'] = f"{src['font']} {src['fontStyle']}".strip()
    if dst.get('size') and src.get('size') and dst['size'] > src['size']:
        edit['size'] = src['size']
    try:
        call(pg_, 'edit_text', edit, '')
    except ValueError:
        # (a family whose face is in its name, «Wild Words Italic» «Italic»: the family alone)
        if 'font' not in edit:
            raise
        call(pg_, 'edit_text', dict(edit, font=src['font']), '')
    node = next((x for x in P.walk_layers(pg_.c.call('doc.inspect', textStyle=True).get('layers') or []) if x.get('id') == sid), {})
    fx = [{'kind': e.get('id'), 'params': {}, 'fx': e.get('fx')} for e in (node.get('effects') or {}).get('items') or [] if e.get('fx')]
    pg_.c.run('layer.layerStyle.replace', layer=did, effects=fx)


def replicate(pg_, a, by=''):
    """POST replicate as a tool (the Fire Punch testers called it inside tools and it wasn't one). -> words."""
    import script
    langs = [a['to']] if isinstance(a.get('to'), str) else list(a.get('to') or [])
    base = base_lang(pg_.project)
    said = []
    for lg in langs:
        if lg == base or lg not in pg_.langs:
            raise ValueError(f"replicate: {lg} is not another language of this work ({', '.join(x for x in pg_.langs if x != base)})")
        n_ok, done_names = 0, set()
        for e, n, _ in script.entries_by_item(P.proj_dir(pg_.project), pg_.ch, pg_.pg, lg):
            if n is None or not str(e.get('text') or '').strip() or not text_names(pg_, base, n):
                continue
            call(pg_, 'translate_text', {'n': int(n), 'lang': lg, 'text': e['text']}, by)
            done_names.add(text_names(pg_, base, n)[0])
            n_ok += 1
            if (items_of(pg_).get(int(n)) or {}).get('sfx'):
                sound_like_base(pg_, base, lg, int(n))
        # (the base's texts no guion entry made, add_text's «¡BA», «BL»: copied as they are, the agent re-added them by
        # hand in PT and EN, Fire Punch c007 p187)
        have = {x['name'] for x in pg_.texts(lg)}
        loose = [x['name'] for x in pg_.texts(base) if x['name'] not in have and x['name'] not in done_names and str(x.get('text') or '').strip()]
        for nm in loose:
            pg_.do({'op': 'letter_like', 'lang': lg, 'name': nm, 'text': next(x['text'] for x in pg_.texts(base) if x['name'] == nm), 'keep_layout': True})
        if not n_ok and not loose:
            raise ValueError(f'replicate: the page has no {lg} guion with entries on lettered items: PUT script?lang={lg} first')
        said.append(f'{lg}: {n_ok} texts' + (f', {len(loose)} copied as the base has them ({", ".join(loose)}: no guion entry, translate them if they need it)' if loose else ''))
    if a.get('finish'):
        call(pg_, 'polish', {'langs': langs}, by)
        for lg in langs:
            call(pg_, 'fix_all', {'lang': lg}, by)
    for lg in langs:
        guion_marks(pg_, lg)
    return 'replicated ' + '; '.join(said) + ('; polished and fixed' if a.get('finish') else '') + ' (langs_sheet to look at them)'


def clean_names(pg_, n):
    """The clean layers of item `n`, and its cleans still waiting for Manga LaMa."""
    done = [x['name'] for x in pg_.cleans() if P.fragment_n(x['name']) == int(n)]
    return done, sorted(w for w in pg_.waiting() if P.fragment_n(w) == int(n))


HALO_MARGIN = 0.6  # letter heights: a balloon's light region past its letters on no side by more than this ...
HALO_LIGHT = 0.7   # ... and under this share of it light (balloons 0.8 and up): the letters' own outline, no balloon


def item_region(raw, it):
    """An item's balloon as the raw draws it (page.own_region: its light region, kept to the item's own balloon), or
    None when that light is the letters' own outline on the art (letters_halo)."""
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    reg = P.own_region(g, [int(v) for v in it['text_box']], it.get('balloon_box'))
    return None if reg is not None and letters_halo(g, reg, it) else reg


def halo_only(raw, it):
    """Whether a balloon item has no balloon but its letters' white outline on the art (letters_halo)."""
    def make():
        g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        reg = P.own_region(g, [int(v) for v in it['text_box']], it.get('balloon_box'))
        return reg is not None and letters_halo(g, reg, it)
    return per_item('halo', raw, it, make)


def letters_halo(g, reg, it):
    """Whether a balloon item's light region `reg` is its letters' white outline joined up on a tone, not a balloon:
    it hugs the letters (HALO_MARGIN) and the tone between them fills much of it (HALO_LIGHT). Hiyoku p010's «YET I
    HAVE NO MEMORY…» on the stripes: that ragged outline was its room, 5 lines of 3 to 9 letters, and the Spanish went
    in at 73%, one small line in bot4's run."""
    tb = [float(v) for v in it['text_box']]
    lh = float((it.get('hint') or {}).get('letter_height') or 0) or (tb[3] - tb[1]) / max(1, len(it.get('lines') or []) or 1)
    y0, y1, x0, x1 = P.bbox_of(reg)
    if max(tb[0] - x0, tb[1] - y0, x1 - tb[2], y1 - tb[3]) > HALO_MARGIN * lh:
        return False
    filled = reg.astype(np.uint8).copy()
    cs, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, cs, -1, 1, -1)
    return float((g[filled > 0] >= 200).mean()) < HALO_LIGHT


def text_area(pg_, it):
    """Where an item's text goes (raw px): a balloon's inside (its light region, as the raw draws it, else the
    balloon's box), or the letters' own block on the art, a little bigger."""
    if it.get('system'):
        return [int(v) for v in it['box']]  # (a system window's section: its part of the window, P.system_windows)
    if it['kind'] == 'balloon':
        reg = item_region(pg_.raw, it)
        area = [int(v) for v in (it.get('balloon_box') or it['box'])]
        if reg is not None:
            y0, y1, x0, x1 = P.bbox_of(reg)
            if x1 - x0 >= it['text_box'][2] - it['text_box'][0] and y1 - y0 >= it['text_box'][3] - it['text_box'][1]:
                area = [int(x0), int(y0), int(x1), int(y1)]
        if it.get('mark'):
            # (right of a caption's icon: yeo p002's "PROBEMOS UNAS COSAS…" was centred over its horseshoe)
            area[0] = max(area[0], int(it['text_box'][0]))
        return area
    return pad(it['text_box'], 0.15, 4, pg_.W, pg_.H)


CAPTION_MARGIN = (1.0, 2.0)  # sizes: a caption box's margin the raw's letters keep, kept from (under it, the box's
                             # padding pick_lines' room keeps) and up to


def caption_area(raw, it, area, size, inside=None):
    """A caption box's room for its lines (raw px, in its `area`): centred where they are centred (centre_ref, the
    raw's letters' middle), as far from its sides as the raw's letters keep on their nearer side (CAPTION_MARGIN).
    Planned on the whole box, H2b-5's "¿Y SI ME PONGO UN DISFRAZ…" went in one line and, centred on the raw's
    letters after the icon, ran from the box's left border to its slant. -> the area itself when the raw's letters
    are not measured or keep no more than the box's padding."""
    if inside is None:
        inside = balloon_inside(raw, it)
    got = raw_letters_box(raw, it, inside) if inside is not None else None
    if not got or not size:
        return area
    cx = (got[0] + got[2]) / 2
    keep = min(got[0] - area[0], area[2] - got[2], CAPTION_MARGIN[1] * size)
    if keep < CAPTION_MARGIN[0] * size:
        return area
    # (the room pick_lines takes in a box is BOX_ROOM of it: the box as much wider, a line as wide as the raw's fits)
    half = (min(cx - area[0], area[2] - cx) - keep) / BOX_ROOM
    if half <= 0 or 2 * half >= area[2] - area[0]:
        return area
    return [int(round(cx - half)), area[1], int(round(cx + half)), area[3]]


def item_input(pg_, name, a):
    """A tool's input with `n` (detect's item) turned into what the tool takes: its letters' box, its zone, its
    balloon's inside, its text's name, its number (`fragment`). What the input gives itself is kept. ai_mask takes `n` itself
    (its item's pieces): popped, a change of a held mask by `grow` changed nothing."""
    if a.get('n') is None or name == 'ai_mask':
        return a
    a = dict(a)
    n = int(a.pop('n'))
    base = base_lang(pg_.project)
    if name in NAME_TOOLS:
        lang = a.setdefault('lang', base)
        # (translate_text names the base text it translates)
        where = base if name == 'translate_text' else lang
        if 'name' not in a:
            names = text_names(pg_, where, n)
            if not names:
                raise ValueError(f'item {n} has no text in {where} yet: letter_items (or add_text {{"n": {n}, "text": …}}) first')
            a['name'] = names[0]
        return a
    if name == 'redo_clean':
        if 'name' not in a:
            done, _ = clean_names(pg_, n)
            if not done:
                raise ValueError(f'item {n} has no clean layer to redo: clean_items {{"items":[{n}]}}')
            a['name'] = done[0]
        return a
    it = item(pg_, n)
    tb = it['text_box']
    if name == 'bubble_clean':
        if a.get('x') is None:
            a.setdefault('box', list(tb))
        a.setdefault('fragment', n)
    elif name in ('clean_zone', 'erase', 'erase_preview'):
        if name == 'clean_zone':
            if not a.get('box'):
                a.setdefault('shapes', [pad(tb, 0.12, 3, pg_.W, pg_.H)])
        else:
            a.setdefault('shapes', [pad(b, 0.15, 3, pg_.W, pg_.H) for b in it.get('lines') or []] or [pad(tb, 0.12, 3, pg_.W, pg_.H)])
        if name != 'erase_preview':
            a.setdefault('fragment', n)
    elif name == 'add_text':
        a.setdefault('lang', base)
        a.setdefault('box', text_area(pg_, it))
        a.setdefault('fragment', n)
        lh = (it.get('hint') or {}).get('letter_height')
        if lh and not a.get('size'):
            a.setdefault('letter_height', lh)
        if it['kind'] != 'balloon':
            a.setdefault('free', True)
    elif name == 'reletter':
        a.setdefault('lang', base)
        a.setdefault('box', list(tb))
        a.setdefault('fragment', n)
    elif name in ('compare', 'look'):
        a.setdefault('view', base if name == 'compare' else 'raw')
        a.setdefault('box', pad(it['box'], 0.1, 16, pg_.W, pg_.H))
    elif name == 'find_balloon':
        a.setdefault('x', (tb[0] + tb[2]) / 2); a.setdefault('y', (tb[1] + tb[3]) / 2)
    elif name == 'match_font':
        a.setdefault('box', list(tb)); a.setdefault('text', (it.get('text') or '').replace(P.UNREAD, ''))
    return a


def measure_args(project, ch, pg, name, args):
    """A measuring tool's arguments (agent.server_tool) with `n`: the item's letters box, its middle, its lines.
    detect and ai_mask take `n` themselves (ai_mask {"n": 7} lost it for a box it reads not, and failed)."""
    if args.get('n') is None or name in ('detect', 'ai_mask', 'review'):
        return args
    d = P.detect_page(project, ch, pg, log=lambda *a: None)
    it = next((x for x in d['items'] if int(x['n']) == int(args['n'])), None)
    if it is None:
        raise ValueError(f"detect has no item {args['n']} on this page")
    k = float(args.get('scale') or 1)
    tb = [v * k for v in it['text_box']]
    a = {x: y for x, y in args.items() if x != 'n'}
    if name in ('find_balloon', 'find_panel'):
        a.setdefault('x', (tb[0] + tb[2]) / 2); a.setdefault('y', (tb[1] + tb[3]) / 2)
    elif name == 'erase_preview':
        a.setdefault('shapes', [pad([v * k for v in b], 0.15, 3) for b in it.get('lines') or []] or [pad(tb, 0.12, 3)])
    else:
        if name == 'match_font' and 'box' not in a and not it.get('sfx') and it.get('lines'):
            a['lines'] = [[round(v * k) for v in b] for b in it['lines']]  # (its box measured line by line)
        a.setdefault('box', [round(v) for v in tb])
        if name in ('match_font', 'font_samples'):
            a.setdefault('text', (it.get('text') or '').replace(P.UNREAD, ''))
            if it.get('sfx'):
                a.setdefault('sfx', True)  # (a sound effect: its stroke against the SFX, script and brush fonts)
    return a


# ---------------------------------------------------------------- cleaning, down the ladder

def ladder_order(kind, plain, sfx=False, see=False):
    """The free tools to try on an item, cheapest first: bubble_clean in a balloon or on a plain ground, a fill from
    the ground when it is plain. On the drawing its AI mask from the mask model's pieces (mask), and erase only where it
    has no piece for them; letters on a see-through ground (`see`) to a mask of their own (mask), no fill before it."""
    if see:
        return ['mask']
    out = []
    if (kind == 'balloon' or plain) and not (sfx and not plain):
        out.append('bubble_clean')
    if plain:
        out += ['fill', 'erase']
    else:
        out += ['mask', 'erase']
    return out


# a see-through ground: its texture (Your Eyes Only's balloons and boxes 7.6 to 46; plain and gradient balloons of the
# other pages 2 at most), pale (their saturation 0; SBR's yellow box 244), nothing dark away from the letters (0.015 at
# most of its inside; an ellipse run onto SBR's drawing 0.06 and more)
SEE_RES, SEE_SAT, SEE_STRAY = 6.0, 60, 0.03
SEE_STRAY_BOX = 0.12  # (a box lets more through than an ellipse can run onto: yeo p016's window frames behind "IT MIGHT BE…", which went to bubble_clean's gradient)
SEE_FAINT = 2.0  # (fainter still: no look at all)
SEE_NEAR = 5.0  # (the quick look first, the ground half a letter around its letters: yeo's see-through ones 12 to 45, every other 3.7 at most but one)
RIM_WHITE, RIM_OF = 248, 0.15  # (the letters' white rim there: its grey and its width, of a letter's height)
SEE_AWAY_PX = 300  # (the ground away from its letters measured on its own from this many px: SBR's small "H…" balloon 427)
# (that ground's texture: SBR's plain "HEY…" 0.7 and "H…" 1.8 (its JPEG's ring); yeo p001's translucent caption box
# "I FIRST BECAME AWARE…" 3.3, the drawing faint at its ends; under 6 it went to bubble_clean, whose gradient smeared it)
SEE_AWAY_RES = 2.6


def see_through(raw, it):
    """Whether an item's letters lie on a see-through balloon or box (a translucent white over the drawing, the
    drawing seen through it): the ground left inside its balloon (its ellipse, else its box) or around its letters on
    the art, once the dark letters and their rims are out, is light and has the drawing's texture (90th percentile of
    its distance to its own blur, SEE_RES), which a plain or a gradient balloon has not. A fill on it leaves flat white
    patches and grey ghosts of the letters; bubble_clean takes it for a gradient. Remembered. -> None, or
    {zone (page mask where its letters are), region (its balloon's or box's inside), ellipse (or None), level (the darkest the translucent white lets the
    drawing be: the letters on it are darker), res}."""
    # (remembered by the raw's pixels, not the image: review reads the raw again each round, and a balloon the
    # quick look lets through costs find_balloon, most of a second)
    key = (raw.shape, hash(raw[::16, ::16].tobytes()), it['kind'], int(it.get('n') or 0), tuple(round(float(v), 2) for v in it['text_box']),
           tuple(float(v) for v in it.get('balloon_box') or ()), tuple(tuple(b) for b in it.get('lines') or ()))
    if key not in _SEE:
        if len(_SEE) > 256:
            _SEE.clear()
        _SEE[key] = see_through_of(raw, it)
    return _SEE[key]


_SEE = {}


def ground_texture(g, G, sg):
    """How much a ground (`G`, bool mask of the grey page `g`) varies about its own blur: the 90th percentile of
    the distance, the blur made of the ground alone (sigma `sg`), in a window around it."""
    ys, xs = np.nonzero(G)
    m = int(3 * sg) + 1
    y0, y1, x0, x1 = max(0, ys.min() - m), min(g.shape[0], ys.max() + m + 1), max(0, xs.min() - m), min(g.shape[1], xs.max() + m + 1)
    c, w = g[y0:y1, x0:x1].astype(np.float32), G[y0:y1, x0:x1].astype(np.float32)
    sm = cv2.GaussianBlur(c * w, (0, 0), sg) / np.maximum(1e-3, cv2.GaussianBlur(w, (0, 0), sg))
    return float(np.percentile(np.abs(c - sm)[w > 0], 90))


def see_through_of(raw, it):
    H, W = raw.shape[:2]
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    tb = [int(round(v)) for v in it['text_box']]
    hs = [b[3] - b[1] for b in it.get('lines') or [] if len(b) == 4]
    lh = float(np.median(hs)) if hs else float((it.get('hint') or {}).get('letter_height') or 30)
    ell, bb = None, it.get('balloon_box')
    if it.get('sfx'):
        return None
    k = int(max(5, 0.4 * lh)) | 1
    sg = max(3.0, 0.6 * lh)
    # (a quick look first, half a letter around the letters: a plain ground there is no see-through one, and the
    # balloon's ellipse is not looked for; every item of a page was 0.6 s more of the clean and as much of review)
    x0, y0, x1, y1 = pad(tb, 0, int(0.5 * lh), W, H)
    c = g[y0:y1, x0:x1]
    G0 = cv2.dilate((c < 110).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) == 0
    if G0.sum() < 300 or float(np.median(cv2.cvtColor(raw[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)[..., 1][G0])) > SEE_SAT:
        return None
    near_tex = ground_texture(c, G0, sg)
    if near_tex < SEE_FAINT:
        return None
    # (what the look alone can't tell has to show a white veil across its outline: veil_of. Faint drawing behind it, or letters in a thick
    # outline of the other tone: those on the art with no outline of their own go to their own mask (outlined_ink), Death Note p002's
    # narration over a building had a 287k px block; yeo p001's "THIS PHENOMENON", p016's "I HAVEN'T SEEN HER" have a frame)
    must_veil = near_tex < SEE_NEAR or outlined_ink(raw, it) is not None
    region = np.zeros((H, W), np.uint8)
    zone = np.zeros((H, W), np.uint8)
    th = 0
    e = P.find_balloon(raw, (tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2)
    el = (e or {}).get('ellipse')
    if el and it['kind'] != 'balloon':
        # (lettering detect put on the art that a drawn balloon holds whole, "....YEAH." in a see-through balloon over a
        # sign, its dots past detect's box: that balloon)
        c_, s_ = np.cos(np.radians(el[4])), np.sin(np.radians(el[4]))
        inside = all((((x - el[0]) * c_ + (y - el[1]) * s_) / el[2]) ** 2 + ((-(x - el[0]) * s_ + (y - el[1]) * c_) / el[3]) ** 2 <= 1.1
                     for x in (tb[0], tb[2]) for y in (tb[1], tb[3]))
        el = el if inside and np.pi * el[2] * el[3] <= 12 * max(1, (tb[2] - tb[0]) * (tb[3] - tb[1])) else None
    if el:
        # (an ellipse narrower than the letters' lines or shorter than their block is their own outline, a caption
        # box's corners: its box then; the text box is no measure, a sign's line OCR read with the balloon's widened it)
        ws = [b[2] - b[0] for b in it.get('lines') or [] if len(b) == 4]
        lw = float(np.median(ws)) if ws else float(tb[2] - tb[0])
        if 2 * el[2] >= 0.9 * lw and 2 * el[3] >= 0.9 * min(tb[3] - tb[1], sum(hs) or tb[3] - tb[1]) and \
                (not bb or (el[0] - el[2] >= bb[0] - 0.1 * (bb[2] - bb[0]) and el[0] + el[2] <= bb[2] + 0.1 * (bb[2] - bb[0]))):
            ell = [float(v) for v in el]
            th = P.outline_style(raw, ell)[0]
            m = th + 3
            cv2.ellipse(region, (int(round(ell[0])), int(round(ell[1]))), (max(1, int(ell[2] - m)), max(1, int(ell[3] - m))), ell[4], 0, 360, 1, -1)
            zone |= region
    if ell is None:
        if bb:
            x0, y0, x1, y1 = [int(round(v)) for v in bb]
            mx, my = int(0.06 * (x1 - x0)), int(0.04 * (y1 - y0))
            region[max(0, y0 + my):y1 - my, max(0, x0 + mx):x1 - mx] = 1
        x0, y0, x1, y1 = pad(tb, 0, max(3, int(0.25 * lh)), W, H)
        zone[y0:y1, x0:x1] = 1
        if not bb:
            region |= zone
        # (a caption's letters run over its box's edge: the box and the letters' own block)
        zone |= region
    dark = ((g < 110) & (region > 0)).astype(np.uint8)
    near = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    G = (region > 0) & (near == 0)
    if G.sum() < 2000:
        return None
    res = ground_texture(g, G, sg)
    gv = g[G].astype(np.float32)
    # (a translucent white is pale: a yellow box is a ground of its own; and nothing behind it stays dark: dark marks
    # away from the letters are the drawing itself, an ellipse that ran past the balloon onto an arm)
    hsv = cv2.cvtColor(raw[G.any(1)][:, G.any(0)], cv2.COLOR_BGR2HSV)[..., 1]
    sat = float(np.median(hsv[G[G.any(1)][:, G.any(0)]]))
    x0, y0, x1, y1 = pad(tb, 0, max(3, int(0.5 * lh)), W, H)
    off = dark.copy(); off[y0:y1, x0:x1] = 0
    stray = float(off.sum()) / max(1.0, float(region.sum()))
    level = float(np.clip(np.percentile(gv, 1) - 35, 60, 110))
    st = {'zone': zone > 0, 'region': region > 0, 'ellipse': ell, 'th': th, 'level': level, 'res': round(res, 1), 'lh': lh}
    # (the drawing shows through the whole balloon, away from its letters too: pale letters, under the dark cut, on
    # a plain white balloon were all its texture, SBR's greyish-pink "HEY…" 11.3 there and 0.7 away)
    # (and away from its outline, whose edge a JPEG rings: "H…"'s balloon 1.8 without it)
    A = G & (cv2.erode(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0); A[y0:y1, x0:x1] = False
    if must_veil or res < SEE_RES or float(gv.mean()) < 150 or sat > SEE_SAT or stray > (SEE_STRAY if ell else SEE_STRAY_BOX) or \
            (A.sum() >= SEE_AWAY_PX and ground_texture(g, A, sg) < SEE_AWAY_RES):
        return st if sat <= SEE_SAT and veil_of(raw, st, near > 0, VEIL_SURE) else None
    return st


def see_through_ink(raw, it, st):
    """The letters of an item on a see-through ground (see_through's `st`): the marks in its zone darker than
    anything the translucent white lets through (the drawing, a sign's letters seen through it stay), less long
    straight runs (a box's edge) and marks much taller than a letter or apart from its letters. -> bool page mask."""
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    lh = st['lh']
    H, W = g.shape
    d = (g < st['level']) & st['zone']
    # (a box's edge: found past the zone, where it runs on whole, and drawn on along itself over the letters that
    # cross it; inside the zone alone the letters' rims cut it into pieces shorter than a rule)
    L = int(max(30, 2 * lh))
    ys, xs = np.nonzero(st['zone'])
    X0, Y0 = max(0, int(xs.min()) - 3 * L), max(0, int(ys.min()) - 3 * L)
    X1, Y1 = min(W, int(xs.max()) + 3 * L), min(H, int(ys.max()) + 3 * L)
    win = (g[Y0:Y1, X0:X1] < st['level']).astype(np.uint8)
    rules = np.zeros(win.shape, np.uint8)
    for kk in ((L, 1), (1, L)):
        r_ = cv2.morphologyEx(win, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, kk))
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(r_, connectivity=8)
        thin = np.zeros(n_, bool); thin[1:] = np.minimum(st_[1:, 2], st_[1:, 3]) <= 12
        rules |= cv2.dilate(thin[lab_].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (kk[0] + 4, 5) if kk[1] == 1 else (5, kk[1] + 4)))
    d[Y0:Y1, X0:X1] &= rules == 0
    n_, lab, stt, _ = cv2.connectedComponentsWithStats(d.astype(np.uint8), connectivity=8)
    if n_ <= 1:
        return d
    x0, y0, x1, y1 = pad(it['text_box'], 0, max(3, int(0.3 * lh)), W, H)
    ok = stt[:, cv2.CC_STAT_HEIGHT] <= 2.2 * lh
    if st['ellipse'] is None:
        # (inside a balloon's ellipse every dark mark is its lettering, the dots before detect's box too)
        ok &= (stt[:, 0] < x1) & (stt[:, 0] + stt[:, 2] > x0) & (stt[:, 1] < y1) & (stt[:, 1] + stt[:, 3] > y0)
    if st['ellipse'] is None and it.get('lines'):
        # (a box's corners hold the drawing, not lightened past its edge: only marks on the letters' lines, or
        # between two of them, a line the OCR missed)
        on = np.zeros(n_, bool)
        for b in it['lines']:
            a0, b0, a1, b1 = pad(b, 0, max(3, int(0.35 * lh)), W, H)
            on |= (stt[:, 0] < a1) & (stt[:, 0] + stt[:, 2] > a0) & (stt[:, 1] < b1) & (stt[:, 1] + stt[:, 3] > b0)
        ok &= on
    # (a letter's strokes are thick; a line of the drawing dark enough to pass, a jacket's stripes, a pocket's
    # outline beside a box, is a pen's width)
    dt = cv2.distanceTransform(d.astype(np.uint8), cv2.DIST_L2, 3)
    wide = np.zeros(n_, np.float32)
    np.maximum.at(wide, lab.ravel(), dt.ravel())
    ok &= wide >= max(2.0, 0.045 * lh)
    # (a letter has light all round it, its white rim or the translucent white; the drawing past a box's edge, the
    # dark sea beside a caption, has its own greys)
    lab_ok = ok[lab]
    if lab_ok.any():
        ring = (cv2.dilate(lab_ok.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~(cv2.dilate(lab_ok.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        near_ = cv2.dilate(lab.astype(np.float32) * lab_ok, np.ones((7, 7), np.uint8)).astype(np.int32)
        light = g > max(170.0, st['level'] + 60)
        tot = np.bincount(near_[ring], minlength=n_)
        lit = np.bincount(near_[ring & light], minlength=n_)
        ok &= lit >= 0.6 * np.maximum(1, tot)
    ok[0] = False
    ink = ok[lab]
    return ink | line_letters(g, it, st, ink)


def outline_band(g, e, th):
    """A balloon's outline as drawn on the grey page `g`: its ellipse `e` grown or shrunk by the few px that put the
    most dark under a line `th` thick (a fit is a few px off the line: yeo's ACQUAINTANCE balloon 3 px inside it, and
    its band ran over the E beside it), that line 2 px wider. -> uint8 page mask."""
    H, W = g.shape
    t = max(2, int(round(th)))
    R = max(e[2], e[3]) + 12
    X0, Y0, X1, Y1 = max(0, int(e[0] - R)), max(0, int(e[1] - R)), min(W, int(e[0] + R) + 1), min(H, int(e[1] + R) + 1)
    dark = g[Y0:Y1, X0:X1] < 110
    c = (int(round(e[0])) - X0, int(round(e[1])) - Y0)

    def ring(dl, w):
        m = np.zeros(dark.shape, np.uint8)
        cv2.ellipse(m, c, (max(1, int(round(e[2] + dl))), max(1, int(round(e[3] + dl)))), e[4], 0, 360, 1, w)
        return m
    best = max(range(-6, 7), key=lambda dl: (int((dark & (ring(dl, t) > 0)).sum()), -abs(dl)))
    band = np.zeros((H, W), np.uint8)
    band[Y0:Y1, X0:X1] = ring(best, t + 2)
    return band


def line_letters(g, it, st, ink):
    """The letters on an item's OCR lines wherever they are, also past its balloon's ellipse or its box's edge (yeo's
    "ACQUAINTANCE", wider than its balloon, letters across the rim; "APPRECIATION"'s A past its caption's box, on the
    art): the dark marks (st's level) within each line's box, its balloon's outline out, that the window holds whole
    (the drawing there runs on past it) and that have light all round (their white rim). Thin ones too (the "I" of a
    light font, 4 px). -> bool page mask."""
    H, W = g.shape
    lh = st['lh']
    out = np.zeros((H, W), bool)
    cut = outline_band(g, st['ellipse'], st.get('th') or 0) > 0 if st['ellipse'] else None
    for b in it.get('lines') or []:
        if len(b) != 4:
            continue
        x0, y0, x1, y1 = pad(b, 0, 0, W, H)
        mx, my = int(max(3, 0.3 * lh)), int(max(2, 0.12 * lh))
        X0, Y0, X1, Y1 = max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my)
        c = g[Y0:Y1, X0:X1]
        d = c < st['level']
        if cut is not None:
            d &= ~cut[Y0:Y1, X0:X1]
        n_, lab, stt, _ = cv2.connectedComponentsWithStats(d.astype(np.uint8), connectivity=8)
        if n_ <= 1:
            continue
        w_, h_ = X1 - X0, Y1 - Y0
        whole = (stt[:, 0] > 0) & (stt[:, 1] > 0) & (stt[:, 0] + stt[:, 2] < w_) & (stt[:, 1] + stt[:, 3] < h_)
        # (no height asked: a letter's pieces either side of the outline are short arcs, the C's of ACQUAINTANCE)
        ok = whole & (stt[:, cv2.CC_STAT_AREA] >= 0.03 * lh * lh)
        ok[0] = False
        if not ok.any():
            continue
        lab_ok = ok[lab].astype(np.uint8)
        ring = (cv2.dilate(lab_ok, np.ones((7, 7), np.uint8)) > 0) & ~(cv2.dilate(lab_ok, np.ones((3, 3), np.uint8)) > 0)
        if cut is not None:
            ring &= ~cut[Y0:Y1, X0:X1]  # (a letter across the outline: its pieces touch the line)
        near_ = cv2.dilate((lab * lab_ok).astype(np.float32), np.ones((7, 7), np.uint8)).astype(np.int32)
        light = c > max(170.0, st['level'] + 60)
        tot = np.bincount(near_[ring], minlength=n_)
        lit = np.bincount(near_[ring & light], minlength=n_)
        ok &= lit >= 0.6 * np.maximum(1, tot)
        # (from the letters found inside, along the line: each next one less than half a letter from one taken)
        got = ok & (np.bincount(lab[ink[Y0:Y1, X0:X1]], minlength=n_) > 0)
        gap = 0.5 * lh
        while True:
            a0, a1 = stt[got, 0], stt[got, 0] + stt[got, 2]
            if not len(a0):
                break
            nxt = ok & ~got & np.array([bool(((stt[j, 0] - a1 < gap) & (a0 - (stt[j, 0] + stt[j, 2]) < gap)).any()) for j in range(n_)])
            if not nxt.any():
                break
            got |= nxt
        out[Y0:Y1, X0:X1] |= got[lab]
    return out


def see_through_rim(raw, ink, st):
    """The white rim around letters on a see-through ground: the near-white (RIM_WHITE) next to them, within RIM_OF
    of a letter's height (Your Eyes Only's: 2 to 5 px of 255 on a translucent 216 to 253), joined to them. Left out of
    Manga LaMa's mask, its white came back as letter-shaped blotches. -> bool page mask (the letters and their rim)."""
    if not ink.any():
        return ink
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    k = 2 * int(round(max(4.0, RIM_OF * st['lh']))) + 1
    near = cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    got = ink | (near & (g >= RIM_WHITE))
    n_, lab = cv2.connectedComponents(got.astype(np.uint8), connectivity=8)
    on = np.unique(lab[ink])
    return np.isin(lab, on[on > 0])


def took_art(pg_, it):
    """The drawing a clean took away beside item `it` (review.art_damage on the clean view now, the places near its
    box): -> its px, or 0."""
    import review
    b = it.get('box') or it['text_box']
    try:
        items = list(items_of(pg_).values())
        # (the page's letter zone once per job, and the damage measured round the item alone: the whole page's, twice
        # an item, was most of a plain balloon's 5 to 23 s clean, Fire Punch c007 p168's 8 balloons in 95 s)
        key = len(P.load_aimasks(pg_.project, pg_.ch, pg_.pg)['masks'])
        z = pg_.__dict__.get('_art_zone')
        if not z or z[0] != key:
            z = (key, review.letter_zones(pg_.project, pg_.ch, pg_.pg, P.raw_path(pg_.project, pg_.ch, pg_.pg), pg_.raw.shape[:2], items))
            pg_.__dict__['_art_zone'] = z
        zone = z[1]
        H, W = pg_.raw.shape[:2]
        clean = pg_.view('clean')
        if clean.shape[:2] != (H, W):
            clean = cv2.resize(clean, (W, H), interpolation=cv2.INTER_AREA)
        m = max(40, int(0.3 * max(b[2] - b[0], b[3] - b[1])))
        x0, y0, x1, y1 = max(0, int(b[0]) - m), max(0, int(b[1]) - m), min(W, int(b[2]) + m), min(H, int(b[3]) + m)
        dmg = review.art_damage(pg_.raw[y0:y1, x0:x1], clean[y0:y1, x0:x1], zone[y0:y1, x0:x1], [], P.raw_enlarged(pg_.project, pg_.ch, pg_.pg))
        dmg = [dict(d, box=[d['box'][0] + x0, d['box'][1] + y0, d['box'][2] + x0, d['box'][3] + y0]) for d in dmg]
    except (Exception, SystemExit):  # noqa: BLE001 (no check: the rung as it went)
        return 0
    near = [d for d in dmg if d['box'][0] <= b[2] + 20 and b[0] - 20 <= d['box'][2] and d['box'][1] <= b[3] + 20 and b[1] - 20 <= d['box'][3]]
    return sum(d['px'] for d in near)


def ladder_next(order, tried, result):
    """The next tool after `tried` (the last one tried) answered `result`: ok (the letters are gone) and waiting
    (Manga LaMa has the rest) end the ladder; refused, left (letters still there) and failed go one down.
    -> the tool's name, or None when the ladder is done or spent."""
    if result in ('ok', 'waiting'):
        return None
    i = order.index(tried) if tried in order else -1
    return order[i + 1] if i + 1 < len(order) else None


GROUND_OWN, GROUND_RING = 0.6, 0.25  # ground_of: the box's own colour over its ring's when it fills this share of the box and this of the ring


def ground_of(raw, box):
    """The colour around a box on the raw (BGR, the median of a ring just outside it) and how much the ring
    varies (its 90th percentile distance to that colour)."""
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    # (a narrow ring: a wide one around a tall block reached the gutter's white past a yellow box)
    m = int(np.clip(0.1 * min(x1 - x0, y1 - y0), 4, 10))
    X0, Y0, X1, Y1 = max(0, x0 - m), max(0, y0 - m), min(W, x1 + m), min(H, y1 + m)
    ring = np.ones((Y1 - Y0, X1 - X0), bool)
    ring[max(0, y0 - Y0):max(0, y1 - Y0), max(0, x0 - X0):max(0, x1 - X0)] = False
    px = raw[Y0:Y1, X0:X1][ring].reshape(-1, 3).astype(np.float32)
    if not len(px):
        return np.array([255, 255, 255], np.float32), 0.0
    # the most frequent colour (a ring half on a yellow box, half on a face and its white has no median colour), its
    # own pixels then: a ring that runs over the drawing beside a balloon's letters measured the drawing too, and every
    # letter passed for ground
    q = (px // 32).astype(np.int32)
    keys = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
    top = np.bincount(keys).argmax()
    # (a box held tight between two panel borders, H2-3's translator note in its white strip: the ring ran over the
    # borders' black and the note was set white on white. The box's own colour where it fills most of the box and the
    # ring has it too is the ground)
    qi = (raw[max(0, y0):min(H, y1), max(0, x0):min(W, x1)].reshape(-1, 3) // 32).astype(np.int32)
    if len(qi):
        ki = np.bincount(qi[:, 0] * 64 + qi[:, 1] * 8 + qi[:, 2], minlength=512)
        own = int(ki.argmax())
        if own != top and ki[own] >= GROUND_OWN * len(qi) and (keys == own).mean() >= GROUND_RING:
            top = own
    g = np.median(px[keys == top], 0)
    d = np.abs(px - g).max(1)
    near = px[d <= 40]
    if len(near) >= 0.3 * len(px):
        g = np.median(near, 0)
        return g, float(np.percentile(np.abs(near - g).max(1), 90))
    return g, float(np.percentile(d, 90))


_PER_ITEM = {}


def per_item(what, raw, it, make):
    """A measure of an item on the raw, made once per raw image and item (letter_items, its checks and review ask
    balloon_inside and item_ground of the same item a dozen times each: 3 s of a 12-item page). The answer is
    shared: never changed in place."""
    key = (what, id(raw), raw.shape, it['kind'], int(it.get('n') or 0), tuple(round(float(v), 2) for v in it['text_box']),
           tuple(float(v) for v in it.get('balloon_box') or ()), tuple(tuple(b) for b in it.get('mates') or ()))
    got = _PER_ITEM.get(key)
    if got is not None and got[0] is raw:
        return got[1]
    if len(_PER_ITEM) > 256:
        _PER_ITEM.clear()
    v = make()
    _PER_ITEM[key] = (raw, v)
    return v


def balloon_inside(raw, it):
    """A balloon item's inside as a page mask (its light region with the holes of its letters filled, 2 px in from
    its outline), or None (no balloon found, or one many times its letters: a white panel). Remembered (per_item)."""
    if it['kind'] != 'balloon':
        return None
    m = per_item('inside', raw, it, lambda: balloon_inside_of(raw, it))
    return per_item('inside_own', raw, it, lambda: split_for_mates(m, it)) if it.get('mates') else m


def balloon_inside_of(raw, it):
    reg = item_region(raw, it)
    if reg is None:
        return None
    tb = it['text_box']
    y0, y1, x0, x1 = P.bbox_of(reg)
    if (x1 - x0) * (y1 - y0) > 40 * max(1, (tb[2] - tb[0]) * (tb[3] - tb[1])):
        return None
    filled = lines_in(reg, it)
    cs, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, cs, -1, 1, -1)
    return cv2.erode(filled, np.ones((5, 5), np.uint8)) > 0


def lines_in(reg, it):
    """A balloon's light region with its raw letters' lines in it (uint8 0/1): a line that runs from the outline across
    the balloon leaves no hole to fill but a bay open to the outline (Fire Punch p001's «BROTH-» from its left edge:
    the room at its rows was nothing, no layout fitted, and «...¡HERMANO!» was set on one line past the balloon)."""
    filled = reg.astype(np.uint8).copy()
    H, W = filled.shape[:2]
    for b in it.get('lines') or []:
        x0, y0, x1, y1 = [int(round(float(v))) for v in b[:4]]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 > x0 and y1 > y0 and reg[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2].any():
            filled[y0:y1, x0:x1] = 1
    return filled


_ROOMS = {}


def room_inside(raw, it):
    """Where an item's letters may go as the raw draws them (page mask, 2 px in from the outline): its balloon's
    inside (balloon_inside), or, for lettering detect put on the art, the light region holding its letters when the
    drawing closes it around them (a balloon the page's edge cuts, read as no balloon: f4's "THAT REMINDS ME", whose
    Spanish ran over the outline onto the hair where the balloon narrows); None for a SFX, lettering on the drawing
    itself, or a light region many times its letters (a white panel)."""
    if it['kind'] == 'balloon':
        return balloon_inside(raw, it)
    if it.get('sfx'):
        return None
    tb = [int(round(v)) for v in it['text_box']]
    key = (id(raw), raw.shape, int(it.get('n') or 0), tuple(tb))
    if key in _ROOMS:
        return _ROOMS[key]
    if len(_ROOMS) > 64:
        _ROOMS.clear()
    got = None
    reg = item_region(raw, it)
    if reg is not None:
        y0, y1, x0, x1 = P.bbox_of(reg)
        if (x1 - x0) * (y1 - y0) <= 12 * max(1, (tb[2] - tb[0]) * (tb[3] - tb[1])):
            filled = reg.astype(np.uint8).copy()
            cs, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(filled, cs, -1, 1, -1)
            # (the letters inside it, all of them: a light patch beside a word on the art holds part of it)
            H, W = filled.shape
            box = filled[max(0, tb[1]):min(H, tb[3]), max(0, tb[0]):min(W, tb[2])]
            if box.size and box.mean() >= 0.97:
                got = cv2.erode(filled, np.ones((5, 5), np.uint8)) > 0
    _ROOMS[key] = got
    return got


def balloon_cut(raw, it, inside=None):
    """Whether an item's text is centred on the raw's letters rather than its balloon's middle: no closed balloon
    around it (lettering on the art, an open balloon), or one the page's edge or a panel's border cuts (its middle
    is not where a letterer puts the text): its inside runs straight along one or two sides of its box (an oval
    touches its box at a point; a caption box, along all four). One answer for letter_items, its CHECK,
    center_in_balloon and review."""
    if it['kind'] != 'balloon':
        return True
    inside = balloon_inside(raw, it) if inside is None else inside
    if inside is None:
        return True
    H, W = raw.shape[:2]
    y0, y1, x0, x1 = P.bbox_of(inside)
    if x0 <= 10 or y0 <= 10 or x1 >= W - 11 or y1 >= H - 11:
        return True
    m = inside[y0:y1 + 1, x0:x1 + 1]
    h, w = m.shape
    if h < 8 or w < 8:
        return False
    sides = [m[:, :3].any(1).mean(), m[:, -3:].any(1).mean(), m[:3].any(0).mean(), m[-3:].any(0).mean()]
    straight = sum(1 for v in sides if v >= 0.4)
    return 1 <= straight <= 2


def centre_ref(raw, it, inside=None):
    """Where an item's text is centred: the raw's letters' middle (raw px) when they are inside its balloon
    (raw_letters_box: where the raw's letterer put them, "CIERTO…" high and right like "RIGHT…" in a balloon the
    page cuts), or with no closed balloon around them (balloon_cut); None for the closed balloon's middle (as much
    space to the outline above as below, left as right) when the raw has no letters there (a new text)."""
    if it['kind'] == 'balloon' and inside is None:
        inside = balloon_inside(raw, it)
    # (a closed balloon: its middle by the room around the letters, always. The raw's letters' middle left our
    # lines, shaped otherwise, nearer one side of the outline: the owner on Fire Punch c010 called them off centre)
    if it['kind'] == 'balloon' and inside is not None and not balloon_cut(raw, it, inside):
        return None
    got = raw_letters_box(raw, it, inside) if inside is not None else None
    if got:
        return (got[0] + got[2]) / 2, (got[1] + got[3]) / 2
    if not balloon_cut(raw, it, inside):
        return None
    tb = it['text_box']
    return (tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2


def raw_letters_box(raw, it, inside):
    """The raw's letters' ink box inside an item's balloon (`inside`, balloon_inside), raw px: the pixels far from
    its ground in its letters' box (the OCR's lines miss the "…" under "RIGHT"), specks left out; None when there
    are none, or they are not inside the balloon (an item whose box is not its balloon's)."""
    H, W = raw.shape[:2]
    tb = it['text_box']
    pad = 4
    x0, y0, x1, y1 = max(0, int(tb[0]) - pad), max(0, int(tb[1]) - pad), min(W, int(np.ceil(tb[2])) + pad), min(H, int(np.ceil(tb[3])) + pad)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    core = cv2.erode(inside[y0:y1, x0:x1].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if core.sum() < 0.3 * (x1 - x0) * (y1 - y0) and core.sum() < 0.5 * inside.sum():
        return None
    ground, spread = item_ground(raw, it, inside)
    ink = (np.abs(raw[y0:y1, x0:x1].astype(np.int16) - np.asarray(ground, np.int16)).max(2) > max(60, spread + 25)) & core
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 6]
    ls = it.get('lines') or []
    if ls:
        # (near the OCR's lines, a line's height around them at most: a see-through balloon shows the drawing's
        # strokes past its letters, and L6-5's "PARECE QUE NADIE…" was centred 53 px under the raw's block)
        lh = float(np.median([b[3] - b[1] for b in ls]))
        bx = [min(b[0] for b in ls) - lh - x0, min(b[1] for b in ls) - lh - y0, max(b[2] for b in ls) + lh - x0, max(b[3] for b in ls) + lh - y0]
        keep = [i for i in keep if st[i, 0] >= bx[0] and st[i, 1] >= bx[1] and st[i, 0] + st[i, 2] <= bx[2] and st[i, 1] + st[i, 3] <= bx[3]]
    if not keep or sum(st[i, cv2.CC_STAT_AREA] for i in keep) < 40:
        return None
    bx0 = min(st[i, 0] for i in keep); by0 = min(st[i, 1] for i in keep)
    bx1 = max(st[i, 0] + st[i, 2] for i in keep); by1 = max(st[i, 1] + st[i, 3] for i in keep)
    got = [x0 + int(bx0), y0 + int(by0), x0 + int(bx1), y0 + int(by1)]
    if ls:
        # (letters that run into the outline: their hole opens onto the balloon's outside and is not filled, the ink
        # found only what stands clear of it, H2-1's "MESS / AWAY!!" whose "!!" touch it the dots of "!!" alone, and
        # "¡TRAS- / TEA!!" was centred on them, low and over the outline: the OCR's lines with it then)
        lb = [min(b[0] for b in ls), min(b[1] for b in ls), max(b[2] for b in ls), max(b[3] for b in ls)]
        if (got[2] - got[0]) * (got[3] - got[1]) < 0.5 * (lb[2] - lb[0]) * (lb[3] - lb[1]):
            got = [min(got[0], lb[0]), min(got[1], lb[1]), max(got[2], lb[2]), max(got[3], lb[3])]
    return got


def centre_item(pg_, lang, name, lid, it):
    """Text `name` of item `it` centred on centre_ref: its balloon's middle (agent's centre_by_margins), or its
    letters' middle on the raw's letters' middle (their left edge on the raw's when its lines are left_aligned); a sound's
    one line where the raw's word starts (sound_start). -> (dx, dy) raw px moved, or None."""
    if it.get('sfx') and '\n' not in str((pg_.c.run('type.info', layer=lid) or {}).get('text') or '\n').strip().replace('\r', '\n'):
        got = sound_start(pg_, lid, it)
        if got is not None:
            return got if got != (0, 0) else None
    ref = centre_ref(pg_.raw, it)
    if ref is None:
        return pg_.centre_by_margins(lang, name, lid)
    b = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
    if not b:
        return None
    dx, dy = ref[0] - (b[0] + b[2]) / 2 / pg_.s, ref[1] - (b[1] + b[3]) / 2 / pg_.s
    if left_aligned(it):
        # (lines set left like the raw's: their left edge on the raw's, H2-3's note after its arrow)
        dx = ink_left(pg_.raw, it['text_box']) - b[0] / pg_.s
    # (never off the page: a balloon the page cuts has its middle past the edge, and q10's 11 lines centred there
    # lost their first line over the top)
    dx, dy = on_page(dx, [v / pg_.s for v in b], pg_.W, 0), on_page(dy, [v / pg_.s for v in b], pg_.H, 1)
    if abs(dx) < 1 and abs(dy) < 1:
        return None
    pg_.c.run('type.edit', layer=lid, move=[dx * pg_.s, dy * pg_.s])
    return round(dx), round(dy)


WORD_LONG = 1.3  # a word's ink this many times longer along its axis than across it: its axis is its turn


def word_axis(raw, box):
    """The raw's word in `box` along its axis (sfxfit.letters_mask's ink, its principal direction; level for ink no longer
    than tall, "SMEK" stepping down): -> (its start, the unit vector it runs along rightwards, its length, its ink box) in
    raw px, or None."""
    import sfxfit
    got = sfxfit.letters_mask(raw, box)
    if not got:
        return None
    m, (ax, ay), _ = got
    ys, xs = np.nonzero(m)
    if len(xs) < 20:
        return None
    pts = np.stack([xs + ax, ys + ay], 1).astype(float)
    mu = pts.mean(0)
    u = np.linalg.svd(pts - mu, full_matrices=False)[2][0]
    u = u if u[0] >= 0 else -u
    v = np.array([-u[1], u[0]])
    pu, pv = (pts - mu) @ u, (pts - mu) @ v
    if np.ptp(pu) < WORD_LONG * np.ptp(pv):
        u, v = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        pu, pv = (pts - mu) @ u, (pts - mu) @ v
    start = mu + u * pu.min() + v * (pv.min() + pv.max()) / 2
    return start, u, float(np.ptp(pu)), [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]


def turned_length(bounds, u):
    """The length of a turned line along `u` from its upright bounds (a rectangle w x h turned to u: W = w|c| + h|s|,
    H = w|s| + h|c|), or None near 45° where the two can't be told apart."""
    c, s = abs(float(u[0])), abs(float(u[1]))
    d = c * c - s * s
    if d < 0.3:
        return None
    return ((bounds[2] - bounds[0]) * c - (bounds[3] - bounds[1]) * s) / d


def sound_start(pg_, lid, it):
    """A sound's one line set where the raw's word starts, along its axis (Fire Punch p010's ¡FRUF!, longer than "SWF",
    was centred on it and ran right of it, and before that past the panel's left edge), then inside its panel as far
    as the raw's own word is. -> (dx, dy) raw px moved, or None."""
    import agent
    ax = word_axis(pg_.raw, it['text_box'])
    b = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
    if not ax or not b:
        return None
    start, u, _, ink = ax
    b = [v / pg_.s for v in b]
    w = turned_length(b, u)
    if not w or w <= 0:
        return None
    want = start + u * w / 2
    dx, dy = want[0] - (b[0] + b[2]) / 2, want[1] - (b[1] + b[3]) / 2
    pn = agent.find_panel(pg_.raw, (ink[0] + ink[2]) / 2, (ink[1] + ink[3]) / 2)
    if pn:
        p = pn['box']
        room = [min(p[0] + PANEL_CLEAR, ink[0]), min(p[1] + PANEL_CLEAR, ink[1]), max(p[2] - PANEL_CLEAR, ink[2]), max(p[3] - PANEL_CLEAR, ink[3])]
        dx, dy = inside_by(dx, b[0], b[2], room[0], room[2]), inside_by(dy, b[1], b[3], room[1], room[3])
    dx, dy = on_page(dx, b, pg_.W, 0), on_page(dy, b, pg_.H, 1)
    if abs(dx) >= 1 or abs(dy) >= 1:
        pg_.c.run('type.edit', layer=lid, move=[dx * pg_.s, dy * pg_.s])
    return round(dx), round(dy)


def inside_by(d, a, b, lo, hi):
    """A move `d` of a span [a, b] kept within [lo, hi] (centred on it when it is wider)."""
    if b - a >= hi - lo:
        return (lo + hi) / 2 - (a + b) / 2
    return float(np.clip(d, lo - a, hi - b))


def crossing(pg_, lang, name, it):
    """How far text `name` of item `it` crosses its balloon's outline and its panel's border now, as its CHECKs
    measure (letterfit.item_issues): {'outline': px of its letters on or past the outline (0 under the antialias
    touch letterfit.crosses lets go), 'panel': px past the panel's border (a balloon's text: none, review's rule),
    'pb': the panel's box, 'doc': its document bounds (put_back)}."""
    import letterfit
    lid = P.find(P.tree(pg_.c), f'lang_{lang}', name)['id']
    doc = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
    t = next((x for x in pg_.texts(lang) if x['name'] == name), {})
    got = {'outline': 0, 'panel': 0, 'pb': None, 'doc': doc}
    roomed = room_inside(pg_.raw, it) is not None
    b = pg_.balloon_ink(lang, name, it) if it['kind'] == 'balloon' or roomed else None
    if roomed and (b is None or b.get('ink') is None):
        b = letterfit.room_ink(pg_, lang, name, it) or b
    if b and b.get('ink') is not None and letterfit.crosses(b, letterfit.raw_fit(pg_, it)):
        got['outline'] = letterfit.outline_cross(b)[1]
    if t.get('bounds') and it['kind'] != 'balloon':
        x0, y0, x1, y1 = t['bounds']
        pb = panel_cross(pg_.raw, t['bounds'], it['text_box'], t.get('rotation') or 0)
        if pb:
            got['pb'] = pb
            got['panel'] = int(max(pb[0] - x0, x1 - pb[2], pb[1] - y0, y1 - pb[3], 0))
    return got


def worse_crossing(before, after):
    """What a move made worse, said with its measure ('' when nothing): its letters across the panel's border or
    the balloon's outline further than before it (a text that crossed already may move out of it)."""
    if after['panel'] > before['panel'] + 2:
        return f"puts its letters {after['panel']} px across the panel's border (panel {after['pb']}; {before['panel']} px before)"
    if after['outline'] > max(8, 1.2 * before['outline']):
        return f"puts {after['outline']} px of its letters on or past the balloon's outline ({before['outline']} px before)"
    return ''


def put_back(pg_, lang, name, before):
    """Text `name` moved back to where it was (crossing's document bounds)."""
    lid = P.find(P.tree(pg_.c), f'lang_{lang}', name)['id']
    now = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
    if before['doc'] and now:
        pg_.c.run('type.edit', layer=lid, move=[before['doc'][0] - now[0], before['doc'][1] - now[1]])


def ink_left(raw, box):
    """The left edge (raw px) of the letters' ink in `box`: OCR's box ran 6 px past H2-3's note's quote towards its
    arrow, and the text set there touched the arrow. A piece the box's left edge cuts (the drawn mark beside them)
    is no letter. The box's own edge when it holds no ink."""
    x0, y0, x1, y1 = [int(round(float(v))) for v in box]
    g = cv2.cvtColor(raw[max(0, y0):y1, max(0, x0):x1], cv2.COLOR_BGR2GRAY)
    if g.size == 0:
        return float(box[0])
    ink = (g < min(160, cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    xs = [st[i, 0] for i in range(1, n) if st[i, 0] > 0 and st[i, 4] >= 2]
    return float(max(0, x0) + min(xs)) if xs else float(box[0])


def on_page(d, b, side, k, margin=2):
    """A move `d` (raw px) along axis `k` (0: x, 1: y) of a text with bounds `b` (raw px) kept from taking it past
    the page's edges (`side`: its width or height), as far as it moved; a text already past them is not pushed
    further out."""
    lo, hi = b[k], b[k + 2]
    if d < 0 and lo + d < margin:
        d = min(0.0, margin - lo)
    if d > 0 and hi + d > side - margin:
        d = max(0.0, side - margin - hi)
    return d


def item_ground(raw, it, inside=None):
    """An item's ground (BGR) and spread, as ground_of: for a balloon, its own inside (`inside`, balloon_inside; the
    letters left out): a text that fills a small balloon has the drawing all around its box. Remembered (per_item)
    for its own balloon_inside."""
    own = balloon_inside(raw, it)
    if inside is None or inside is own:
        return per_item('ground', raw, it, lambda: item_ground_of(raw, it, own))
    return item_ground_of(raw, it, inside)


def item_ground_of(raw, it, inside):
    if inside is not None:
        # (its letters are in it too: the colours near the most common one are the ground)
        px = raw[inside].reshape(-1, 3).astype(np.float32)
        if len(px) >= 30:
            g = np.median(px, 0)
            near = px[np.abs(px - g).max(1) <= 40]
            if len(near) >= 0.5 * len(px):
                g = np.median(near, 0)
                return g, float(np.percentile(np.abs(near - g).max(1), 90))
    return ground_of(raw, it['text_box'])


def ink_height(raw, box, ground, spread=0.0, inside=None, join=2):
    """The raw's letter height in a box (raw px), measured: the runs of rows holding letters (far from the ground),
    their median height; None when there are no clear rows (detect's hint read 22-46 px on 10 px pants). Runs `join`
    rows apart or closer are one line."""
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    crop = raw[max(0, y0):min(H, y1), max(0, x0):min(W, x1)].astype(np.int16)
    if crop.size == 0:
        return None
    ink = np.abs(crop - np.asarray(ground, np.int16)).max(2) > max(60, spread + 25)
    if inside is not None:
        ink &= inside[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    rows = ink.sum(1) >= max(2, 0.02 * ink.shape[1])
    runs, a = [], None
    for i, on in enumerate(list(rows) + [False]):
        if on and a is None:
            a = i
        elif not on and a is not None:
            runs.append([a, i]); a = None
    # (a gap of a row or two is the same line: the soft middle of an E)
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= join:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    hs = sorted(b - a for a, b in merged if b - a >= 4)
    return float(hs[len(hs) // 2]) if hs else None


def plain_ground(raw, box):
    """Whether the letters of a box sit on a plain ground (a balloon's white, a flat or gradient box): a fill does
    them, no AI. page.flat_enough on the ring around the box, or the narrow ring just around the letters of one flat
    colour (a tiny white balloon on dark art: the wider ring reached its outline and the drawing)."""
    m = np.zeros(raw.shape[:2], np.uint8)
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    m[max(0, y0):y1, max(0, x0):x1] = 255
    return P.flat_enough(raw, m) or ring_flat(raw, box)


def balloon_plain(raw, box, balloon_box=None):
    """Whether the balloon holding a box's letters is plain inside: its light region (page.own_region, the
    letters left out) of one colour, and no bigger than a balloon (a white panel is no balloon to fill)."""
    reg = P.own_region(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), [int(v) for v in box], balloon_box)
    if reg is None:
        return False
    y0, y1, x0, x1 = P.bbox_of(reg)
    bw, bh = [max(1, int(v)) for v in (box[2] - box[0], box[3] - box[1])]
    if (x1 - x0) * (y1 - y0) > 40 * bw * bh:
        return False
    # (2 px in: the letters' and the outline's soft edges belong to them)
    px = raw[cv2.erode(reg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0].reshape(-1, 3).astype(np.float32)
    if len(px) < 30:
        return False
    g = np.median(px, 0)
    return float((np.abs(px - g).max(1) <= 30).mean()) >= 0.9


def ring_flat(raw, box, share=0.85, most=18):
    """Whether the narrow ring around a box (ground_of's) is one flat colour: `share` of it within 40 of the ground,
    and those within `most` of it."""
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    m = int(np.clip(0.1 * min(x1 - x0, y1 - y0), 4, 10))
    X0, Y0, X1, Y1 = max(0, x0 - m), max(0, y0 - m), min(W, x1 + m), min(H, y1 + m)
    ring = np.ones((Y1 - Y0, X1 - X0), bool)
    ring[max(0, y0 - Y0):max(0, y1 - Y0), max(0, x0 - X0):max(0, x1 - X0)] = False
    px = raw[Y0:Y1, X0:X1][ring].reshape(-1, 3).astype(np.float32)
    if len(px) < 30:
        return False
    g, spread = ground_of(raw, box)
    return float((np.abs(px - g).max(1) <= 40).mean()) >= share and spread <= most


def thin_rules(mask, L):
    """The thin straight runs of a bool mask (horizontal or vertical, at least `L` px long, at most 12 thick), grown
    by 2 px: panel borders, a sign's edge. -> bool mask."""
    u8 = mask.astype(np.uint8)
    rule = cv2.morphologyEx(u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1))) | \
        cv2.morphologyEx(u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, L)))
    if not rule.any():
        return np.zeros(mask.shape, bool)
    n, lab, st, _ = cv2.connectedComponentsWithStats(rule, connectivity=8)
    thin = np.zeros(n, bool); thin[1:] = np.minimum(st[1:, 2], st[1:, 3]) <= 12
    return cv2.dilate(thin[lab].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


def off_rules(raw, box, at):
    """A fix's box (raw px) kept off a panel border: a long straight dark rule across it between one of its sides and
    `at` (what is to fix inside it) moves that side to just inside the rule. CMP4-sonnet's mask from review's box over
    SPLASH took the panel border above it, and a call went on a new one. -> [x0, y0, x1, y1]."""
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return [x0, y0, x1, y1]
    d = (cv2.cvtColor(raw[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) < 110).astype(np.uint8)
    # (a rule: long straight runs, dark over most of the box's width or height, letters crossing it here and there;
    # a letter's stem is neither)
    hr = cv2.morphologyEx(d, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, int(0.3 * (x1 - x0))), 1))).mean(1) >= 0.7
    vr = cv2.morphologyEx(d, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, int(0.3 * (y1 - y0)))))).mean(0) >= 0.7
    ax0, ay0, ax1, ay1 = [int(round(v)) for v in at]

    def past(on, a, b, step):
        # (the rule nearest `b` from `a` on, a run of rows or columns, and the first one past its whole width)
        i, got = a, None
        while 0 <= i - (y0 if on is hr else x0) < len(on) and (i < b if step > 0 else i > b):
            if on[i - (y0 if on is hr else x0)]:
                got = i
            i += step
        if got is None:
            return a
        while 0 <= got - (y0 if on is hr else x0) < len(on) and on[got - (y0 if on is hr else x0)]:
            got += step
        return got + 2 * step
    # (a rule may run on into what is to fix, letters across a border: the side goes past the rule's whole width)
    out = [past(vr, x0, ax0 + (ax1 - ax0) // 2, 1), past(hr, y0, ay0 + (ay1 - ay0) // 2, 1),
           past(vr, x1 - 1, ax0 + (ax1 - ax0) // 2, -1) + 1, past(hr, y1 - 1, ay0 + (ay1 - ay0) // 2, -1) + 1]
    return [int(v) for v in out] if out[2] - out[0] >= 4 and out[3] - out[1] >= 4 else [x0, y0, x1, y1]


def letters_left(raw, clean, box, ground=None, spread=0.0):
    """How much of the raw's lettering in `box` (raw px) the clean view still shows: the letters are the raw's pixels
    far from the ground around them; one is left when the clean is still far from that ground there (the letter as
    it was, or a stain a fill left). What runs on out of the box (the drawing beside the letters, a balloon's outline
    the letters touch) is no letter left. -> (share left, px left, the box of what is left, raw px, or None)."""
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return 0.0, 0, None
    if ground is None:
        ground, spread = ground_of(raw, box)
    m = 8
    X0, Y0, X1, Y1 = max(0, x0 - m), max(0, y0 - m), min(W, x1 + m), min(H, y1 + m)
    a = raw[Y0:Y1, X0:X1].astype(np.int16)
    b = clean[Y0:Y1, X0:X1].astype(np.int16)
    g = np.asarray(ground, np.int16)
    letters = np.abs(a - g).max(2) > max(60, spread + 25)
    # (a panel border through the box is no letter: thin straight runs longer than most strokes, on the raw and on the
    # clean, where a fill drew it on across the letters that cut it. One running on to the page's edge was "left",
    # and the ladder went on to erase the drawing round it)
    L = int(max(30, 0.6 * min(x1 - x0, y1 - y0)))
    letters &= ~thin_rules(letters, L)
    # (nor a drawn mark beside them, far taller than they are: yeo p002's horseshoe icon in its caption, kept by
    # bubble_clean, was "left" and the fill after erased it)
    marks = P.bubble_marks(cv2.cvtColor(raw[Y0:Y1, X0:X1], cv2.COLOR_BGR2GRAY), np.ones(letters.shape, bool))
    if marks is not None:
        letters &= ~marks
    left = letters & (np.abs(b - g).max(2) > max(40, spread + 15))
    left &= ~thin_rules(np.abs(b - g).max(2) > max(40, spread + 15), L)
    inner = np.zeros(left.shape, bool)
    inner[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = True
    far = np.zeros(left.shape, bool)  # (more than 4 px out of the box)
    far[:, :] = True
    far[max(0, y0 - Y0 - 4):y1 - Y0 + 4, max(0, x0 - X0 - 4):x1 - X0 + 4] = False
    n_, lab = cv2.connectedComponents(left.astype(np.uint8), connectivity=8)
    if n_ > 1:
        out_ = np.unique(lab[far & left])
        left[np.isin(lab, out_[out_ > 0])] = False
    left &= inner
    total = int((letters & inner).sum())
    k = int(left.sum())
    if not total:
        return 0.0, 0, None
    ys, xs = np.nonzero(left)
    at = [int(xs.min()) + X0 - 3, int(ys.min()) + Y0 - 3, int(xs.max()) + X0 + 4, int(ys.max()) + Y0 + 4] if k else None
    return k / total, k, at


def run_rung(pg_, rung, it, at=None):
    """One tool of the ladder on an item -> (its answer, refused: whether it changed nothing)."""
    n, tb = int(it['n']), it['text_box']
    try:
        if rung == 'mask':
            # (a step that finds nothing goes on to the next: a grey narration over a sky or a gradient read as a see-through
            # ground with no letters on it, and the text was left uncleaned and lettered over, una obra de prueba p006 and some 50 more,
            # where ai_mask from letters found them)
            said = see_through_mask(pg_, it) if see_through(pg_.raw, it) is not None else None
            if said is None or said == NO_SEE_THROUGH:
                said = pieces_proposed(pg_, it)
            if said == NO_PIECES:
                said = letters_proposed(pg_, it)
            return said, True
        if rung == 'bubble_clean':
            out = pg_.run('bubble_clean', {'box': list(tb), 'fragment': n})
        elif rung == 'fill':
            # (on the art, lines apart are filled apart: the box of Fire Punch p002's two columns held the boy's face between them)
            ls = it.get('lines') or []
            zone = [line_pad(b, 0.15, pg_.W, pg_.H) for b in ls] if not at and it['kind'] != 'balloon' and len(ls) > 1 else [pad(at or tb, 0.12, 3, pg_.W, pg_.H)]
            out = pg_.run('clean_zone', {'shapes': zone, 'method': 'fill', 'fragment': n, **inside_of(pg_, it, whole=True)})
            if 'drawing outside the letters' in str(out) and len(zone) == 1 and ls and not at:
                # (the box held the balloon's edge or the drawing: its lines alone, as tight as the letters; Fire Punch p001's
                # «...BROTH-ER!» in a balloon open onto a tone, its box over the outline, was left whole)
                out = pg_.run('clean_zone', {'shapes': [line_pad(b, 0.15, pg_.W, pg_.H) for b in ls], 'method': 'fill', 'fragment': n, **inside_of(pg_, it, whole=True)})
        else:
            shapes = [line_pad(b, 0.15, pg_.W, pg_.H) for b in it.get('lines') or []] or [pad(tb, 0.12, 3, pg_.W, pg_.H)]
            if P.tilted_zone(it):
                # (tilted lines: their own quads, a little grown; the upright box of q13's long diary line held the
                # hand, the pen and the next panel's edge)
                shapes = [P.grown_quad(q) for q in it['quads']]
            out = pg_.run('erase', {'shapes': shapes, 'fragment': n, **({'method': 'ai'} if it.get('sfx') and not plain_ground(pg_.raw, tb) else {}),
                                    **inside_of(pg_, it)})
    except BaseException as e:  # noqa: BLE001 (an op's SystemExit too)
        if isinstance(e, KeyboardInterrupt):
            raise
        return str(e), True
    return out, str(out).startswith(('not done', 'nothing changed'))


INSIDE_HOLDS = 0.9  # (an inside a fill keeps to holds this share of its item's text box, `whole`)


def inside_of(pg_, it, whole=False):
    """The `inside` a fill of an item's letters keeps to (room_inside's outline, raw px): {} for lettering with no
    closed room (a SFX, letters on the art). L3-2's "YOU'RE PERCEPTIVE…", its letters touching the balloon's outline,
    was filled white with the outline and the green coat past it. `whole`: only an inside that holds the item's
    letters (INSIDE_HOLDS of its text box; facil p002's "MESS AWAY!!" had one round a corner of them, the rest left)."""
    m = room_inside(pg_.raw, it)
    if m is not None and whole:
        x0, y0, x1, y1 = [int(round(v)) for v in it['text_box']]
        part = m[max(0, y0):y1, max(0, x0):x1]
        if not part.size or part.mean() < INSIDE_HOLDS:
            return {}
    return {'inside': P.mask_shapes(m.astype(np.uint8) * 255, 1)} if m is not None else {}


# veil_of: a frame's dark and how far it may lie from the guessed region; the band read on each side of the edge (px), its evenness,
# a drawing's dark enough out there to say how much it fades, pairs needed, how near they read the fit, the share that must, a veil's b
VEIL_FRAME_DARK, VEIL_FRAME_REACH, VEIL_FRAME_W = 90, 70, 8
VEIL_BAND, VEIL_STD, VEIL_OUT_DARK, VEIL_PAIRS, VEIL_NEAR, VEIL_AGREE = (7, 23), 6, 200, 30, 5, 0.5
VEIL_B = (0.08, 0.7)
VEIL_SURE = 30  # (the span when only the veil says it is see-through)


def see_through_hole(m, keep, s=1):
    """From a see-through item's letters and rim `m` (uint8): the hole Manga LaMa fills (grown past the rim's fringe, its lines
    joined and holes filled, the balloon's outline with it: cut at the outline, the letters across it stay and it copies them
    in a row of bits) and what lands of it (the letters, 7 px more, the outline's own line the raw's). -> (hole, land), uint8 0/255."""
    el = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    on = (m > 0).astype(np.uint8)
    hole = cv2.morphologyEx(cv2.dilate(on, el(17 * s)), cv2.MORPH_CLOSE, el(41 * s))
    cn, _ = cv2.findContours(hole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hole = cv2.drawContours(np.zeros(m.shape, np.uint8), cn, -1, 1, -1)
    land = cv2.dilate(on, el(15 * s))
    if keep is not None:
        land = land & (keep == 0).astype(np.uint8)
    return hole * 255, land * 255


def veil_box(g, st):
    """A see-through box's inside (st's region is a guess from the text's box): past its frame, the long dark line on each side
    within reach of the region's edge. -> [x0, y0, x1, y1], inclusive, or None when a side has no frame."""
    ys, xs = np.nonzero(st['region'])
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    d = g < VEIL_FRAME_DARK
    cols, rows = set(np.nonzero(d[y0:y1].mean(0) > 0.5)[0].tolist()), set(np.nonzero(d[:, x0:x1].mean(1) > 0.5)[0].tolist())

    def inner(on, v, step):
        near = [i for i in on if abs(i - v) < VEIL_FRAME_REACH]
        if not near:
            return None
        i = min(near, key=lambda c: abs(c - v))
        while i + step in on:
            i += step
        return i + step
    box = [inner(cols, x0, 1), inner(rows, y0, 1), inner(cols, x1, -1), inner(rows, y1, -1)]
    return None if None in box or box[2] - box[0] < 40 or box[3] - box[1] < 40 else box


def veil_edge(st, box):
    """Points just inside a veil's edge, their outward normals and how far the far side of its outline lies from them.
    -> (N x 2 points, N x 2 normals, width)."""
    if box is not None:
        x0, y0, x1, y1 = box
        xs_, ys_ = np.arange(x0, x1 + 1, dtype=np.float32), np.arange(y0, y1 + 1, dtype=np.float32)
        pts = np.vstack([np.c_[np.full_like(ys_, x0), ys_], np.c_[np.full_like(ys_, x1), ys_], np.c_[xs_, np.full_like(xs_, y0)], np.c_[xs_, np.full_like(xs_, y1)]])
        nor = np.vstack([np.tile((-1, 0), (len(ys_), 1)), np.tile((1, 0), (len(ys_), 1)), np.tile((0, -1), (len(xs_), 1)), np.tile((0, 1), (len(xs_), 1))]).astype(np.float32)
        return pts, nor, VEIL_FRAME_W
    cx, cy, rx, ry, ang = st['ellipse']
    m = (st.get('th') or 0) + 3
    t = np.arange(0, 2 * np.pi, 1.5 / max(rx, ry), dtype=np.float32)
    ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    ex, ey = (rx - m) * np.cos(t), (ry - m) * np.sin(t)
    nx, ny = np.cos(t) / rx, np.sin(t) / ry
    ln = np.maximum(1e-6, np.hypot(nx, ny))
    nx, ny = nx / ln, ny / ln
    return np.c_[cx + ex * ca - ey * sa, cy + ex * sa + ey * ca], np.c_[nx * ca - ny * sa, nx * sa + ny * ca], 2 * m


def veil_of(raw, st, ink, span=0):
    """How white a see-through balloon or box lies over the drawing: read(x) = a + b * drawing(x), from what lies on both sides of
    its edge, each pair of points on one line of the drawing across its outline. The letters' place (`ink`, their rim in it) out.
    -> {a, b, box or ellipse} (raw px), or None: no outline to read it across, too few agreeing pairs (a drawing with no contrast
    out there to say how much it fades, or no white veil: a tinted box). `span`: the tones out there those that agree must cover (a
    plain grey balloon beside one flat tone agrees on any veil)."""
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = g.shape
    box = None if st['ellipse'] else veil_box(g, st)
    if box is None and not st['ellipse']:
        return None
    pts, nor, w = veil_edge(st, box)
    d = np.arange(*VEIL_BAND, dtype=np.float32)[:, None, None]
    # (a point past the page reads its edge: left out by the distance below)
    inn, out = pts[None] - nor[None] * d, pts[None] + nor[None] * (d + w)
    at = lambda v: (np.clip(np.rint(v[..., 1]).astype(int), 0, H - 1), np.clip(np.rint(v[..., 0]).astype(int), 0, W - 1))
    on_page = ((out >= 0) & (out < np.array([W, H]))).all(2).all(0)
    near = cv2.dilate(ink.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    vi, vo = g[at(inn)], g[at(out)]
    ok = on_page & ~near[at(inn)].any(0) & (vi.std(0) < VEIL_STD) & (vo.std(0) < VEIL_STD + 2)
    A, B = np.median(vo, 0)[ok], np.median(vi, 0)[ok]
    # (white over the drawing, so one number: white stays white, a = 255 (1 - b); the drawing's whites out there say nothing about it)
    on = A < VEIL_OUT_DARK
    A, B = A[on], B[on]
    if len(A) < VEIL_PAIRS:
        return None
    bs = np.arange(VEIL_B[0], VEIL_B[1], 0.005)
    hits = (np.abs(B[None] - (255 * (1 - bs[:, None]) + bs[:, None] * A[None])) < VEIL_NEAR).sum(1)
    i = int(np.argmax(hits))
    if hits[i] < VEIL_AGREE * len(A):
        return None
    b_ = float(bs[i])
    fit = A[np.abs(B - (255 * (1 - b_) + b_ * A)) < VEIL_NEAR]
    if span and np.percentile(fit, 95) - np.percentile(fit, 5) < span:
        return None
    a_ = 255 * (1 - b_)
    v = {'a': round(float(a_), 2), 'b': round(float(b_), 4)}
    return {**v, 'box': box} if box else {**v, 'ellipse': [float(x) for x in st['ellipse'][:4]] + [float(st['ellipse'][4])], 'in': float((st.get('th') or 0) + 3)}


def veil_cut(raw, it, st, keep, s=1, letters=None):
    """What Manga LaMa gets on a see-through ground with its veil known (veil_of): the letters and their rim, a little more, each
    line's gaps left: at the drawing's true contrast it reads what runs under them from those gaps, line by line and at full
    size, where a wide hole (see_through_hole) makes it invent. `letters`: the mask model's pieces, else see_through_ink. -> (hole, land, veil), uint8 0/255; None when
    the veil isn't known."""
    ink = see_through_rim(raw, see_through_ink(raw, it, st) if letters is None or not letters.any() else letters, st)
    veil = veil_of(raw, st, ink) if ink.any() else None
    if veil is None:
        return None
    H, W = ink.shape
    big = cv2.resize(ink.astype(np.uint8), (W * s, H * s), interpolation=cv2.INTER_NEAREST) if s != 1 else ink.astype(np.uint8)
    land = cv2.dilate(big, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7 * s, 7 * s)))
    if keep is not None:
        land = land & (keep == 0).astype(np.uint8)
    cn, _ = cv2.findContours(land, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hole = cv2.drawContours(np.zeros(land.shape, np.uint8), cn, -1, 1, -1)
    if s != 1:
        veil = P.veil_scaled(veil, s)
    return hole * 255, land * 255, veil


NO_SEE_THROUGH = 'nothing changed: no letters found on its see-through ground'
NO_PIECES = 'nothing changed: the mask model has no piece for its letters'


def see_through_mask(pg_, it):
    """The AI mask of an item on a see-through ground (see_through): its letters (see_through_ink) under Manga LaMa's
    brush, their white rim in it, the balloon's outline out of it; proposed (pg_.proposed), nothing changed on the
    page. Manga LaMa draws the translucent white over the drawing again where the letters were. -> what it did."""
    st = see_through(pg_.raw, it)
    got, owned = pieces_of(pg_)
    letters = got.mask([i for i, n in owned.items() if n == int(it['n'])]) & (cv2.dilate(st['region'].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) if st and got is not None else None
    ink = see_through_rim(pg_.raw, see_through_ink(pg_.raw, it, st) if letters is None or not letters.any() else letters, st) if st else None
    if ink is None or not ink.any():
        return NO_SEE_THROUGH
    s = pg_.s
    H, W = pg_.H * s, pg_.W * s
    big = cv2.resize(ink.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) if s != 1 else ink.astype(np.uint8)
    keep = None
    if st['ellipse']:
        # (the outline's own line only, not outline_keep's 9 px band: the letters across the rim right beside it
        # go, left there Manga LaMa grew a row of letter bits from them)
        g = cv2.cvtColor(pg_.raw, cv2.COLOR_BGR2GRAY)
        line = (outline_band(g, st['ellipse'], st.get('th') or 0) > 0) & (g < 110)
        line = cv2.dilate(line.astype(np.uint8), np.ones((3, 3), np.uint8))
        keep = cv2.resize(line, (W, H), interpolation=cv2.INTER_NEAREST) if s != 1 else line
    m = P.aimask_brush(big, s, keep, 3)
    # (on a mask tight on them Manga LaMa grows the rim back as white letters, and the wide hole it needs comes back as a smooth
    # zone: so it sees a wide hole, and only the letters and their rim take its pixels; the drawing between lines stays the raw's)
    # (with the veil known: veil_cut instead)
    cut = veil_cut(pg_.raw, it, st, keep, s, letters)
    hole, land = cut[:2] if cut else see_through_hole(m, keep, s)
    meta = P.aimask_save(pg_.project, pg_.ch, pg_.pg, hole, s, getattr(pg_, 'by', '') or 'agent', P.SEE_THROUGH_SOURCE, int(it['n']))
    P.aimask_land_save(pg_.project, pg_.ch, pg_.pg, meta, land, cut[2] if cut else None)
    # (the balloon's or box's inside, for lettering to measure its room as if the letters were gone: page.waiting_letters_white)
    ys, xs = np.nonzero(st['region'])
    P.aimask_mark(pg_.project, pg_.ch, pg_.pg, meta['id'], room={'s': s, **({'ellipse': st['ellipse']} if st['ellipse'] else
                  {'box': [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]})})
    pg_.proposed = [meta['id']]
    return (f"nothing changed: its letters lie on a see-through ground (the drawing seen through a translucent white, texture "
            f"{st['res']}): a fill leaves patches and ghosts, so they are proposed as AI mask {meta['id']} for Manga LaMa: "
            + ("it works on the drawing with the white taken off, and only the letters and their rim take its pixels, with the white put back" if cut else
               "it fills that wide hole and only the letters and their rim take its pixels") + ", the drawing between them stays the raw's")


def outlined_ink(raw, it, letters=False):
    """The letters of an item on the art outlined in the other tone (dark letters in a thick white outline over
    clouds or a window grid, Death Note p010's narrations; hint.stroke), with their outline: the letters are the
    marks of their tone the outline closes off from the ground (none touches the box's edge), the outline whatever
    lies within its width of them. The drawing round them stays out: erase's lettering_mask took the dark sky's
    dots for letters, and its brush made one block of the box (a smear after Manga LaMa). None when it is no such
    lettering or its letters are not found that way. `letters`: the letters alone, no outline (their weight and lean
    measured clean of the ground: letterfit.measure_item). -> bool mask (raw px) or None."""
    h = it.get('hint') or {}
    st = h.get('stroke') or {}
    if it['kind'] == 'balloon' or it.get('sfx') or not st.get('color') or not h.get('color'):
        return None
    tone = lambda c: int(c[1:3], 16) * 0.299 + int(c[3:5], 16) * 0.587 + int(c[5:7], 16) * 0.114
    dark = tone(h['color']) < 128
    if dark == (tone(st['color']) < 128):
        return None
    H, W = raw.shape[:2]
    sw = max(2.0, float(st.get('width') or 4))
    lh = float(h.get('letter_height') or 30)
    x0, y0, x1, y1 = pad(it['text_box'], 0, int(2 * sw + 4), W, H)
    g = cv2.cvtColor(raw[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    tm = ((g < 110) if dark else (g > 200)).astype(np.uint8)
    n_, lab, stt, _ = cv2.connectedComponentsWithStats(tm, connectivity=8)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    inl = np.zeros(tm.shape, bool)
    near = np.zeros(tm.shape, bool)
    m_ = int(0.3 * lh)
    for b in it.get('lines') or [it['text_box']]:
        inl[max(0, int(b[1]) - y0):max(0, int(b[3]) - y0), max(0, int(b[0]) - x0):max(0, int(b[2]) - x0)] = True
        near[max(0, int(b[1]) - y0 - m_):max(0, int(b[3]) - y0 + m_), max(0, int(b[0]) - x0 - m_):max(0, int(b[2]) - x0 + m_)] = True
    cx, cy = (stt[:, 0] + stt[:, 2] // 2).clip(0, tm.shape[1] - 1), (stt[:, 1] + stt[:, 3] // 2).clip(0, tm.shape[0] - 1)
    # (a letter's middle lies on its line: the drawing the outline closes off too, the towers' tops over Death Note
    # p002's narration, lies beside them)
    keep_ = [k for k in range(1, n_) if k not in edge and stt[k, 4] >= (0.12 * lh) ** 2 and near[cy[k], cx[k]]]
    # (small marks close together are an ellipsis, or a window grid behind: p002's windows by
    # "IN..THE WORLD..." were taken for its dots and masked)
    small = [k for k in keep_ if stt[k, 3] < 0.4 * lh]
    if small:
        k_ = int(0.25 * lh) | 1
        sl = cv2.dilate(np.isin(lab, small).astype(np.uint8), np.ones((k_, k_), np.uint8))
        nc, lc, sc, _ = cv2.connectedComponentsWithStats(sl, connectivity=8)
        of = np.array([lc[cy[k], cx[k]] for k in small])
        many = np.bincount(of, minlength=nc)
        # (an ellipsis is three or four marks, one line high, a letter or two wide)
        grid = (sc[:, 3] - k_ > 0.6 * lh) | (sc[:, 2] - k_ > 1.5 * lh) | (many > 4)
        drop = {k for k, c in zip(small, of) if grid[c]}
        keep_ = [k for k in keep_ if k not in drop]
    if not keep_:
        return None
    let = np.isin(lab, keep_)
    # (the letters' share of the marks of their tone in the lines: the rest is the ground; a letter run into it
    # through a break in its outline is lost, and so is the whole item: erase as before)
    if let[inl].sum() < 0.5 * (tm.astype(bool) & inl).sum() or let.sum() < 0.05 * inl.sum():
        return None
    if letters:
        out = np.zeros((H, W), bool)
        out[y0:y1, x0:x1] = let
        return out
    r = int(round(sw)) + 2
    disc = lambda r_: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1))
    # (the outline is its own tone round them, within its width: every px that near was one block of the dense
    # narration over Death Note p002's building; the wall's screentone windows, a grey once blurred, stay out)
    gb = cv2.blur(g, (3, 3))
    other = (gb > 215) if dark else (gb < 60)
    ink = ((cv2.dilate(let.astype(np.uint8), disc(r)) > 0) & other | (cv2.dilate(let.astype(np.uint8), disc(3)) > 0)).astype(np.uint8)
    # (the outline's spikes past its width, at the letters' tips: its tone joined to it, half as far again at most)
    far = (((g > 200) if dark else (g < 110)) & other & (cv2.dilate(let.astype(np.uint8), disc(int(1.5 * r))) > 0)).astype(np.uint8) | ink
    n2, lab2 = cv2.connectedComponents(far, connectivity=8)
    ink = np.isin(lab2, np.unique(lab2[ink > 0])) & (far > 0)
    # (the screentone's white dots it took there: one solid edge, not a speckled one)
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, disc(3)) > 0
    # (what the fused outlines of two lines close off, smaller than a letter, goes too: Manga LaMa filled round
    # p002's bits of sky and window and they stayed as specks in its fill, the person's "rayones")
    cn, hi = cv2.findContours(ink.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    isl = [c for c, h_ in zip(cn, hi[0] if hi is not None else []) if h_[3] >= 0 and cv2.contourArea(c) < lh * lh]
    if isl:
        fill = np.zeros(ink.shape, np.uint8)
        cv2.drawContours(fill, isl, -1, 1, cv2.FILLED)
        ink |= fill > 0
    if ink.mean() > 0.75:
        return None  # (one block of the box: not letters in their outline)
    out = np.zeros((H, W), bool)
    out[y0:y1, x0:x1] = ink
    return brushed(raw, out, dark, lh)


def outlined_fills(raw, it):
    """The fills of an item's letters drawn light in a dark outline on the art (outlined_fill_ink): the light shapes
    the outline closes off (none touching the crop's edge, mostly in the box, their outline ending a few px out: a
    white glint in the hair is dark all round; a small one in no big one's rows, a white streak in the hair, left
    out). -> (fills (0/1, the crop's), the outline's width (px), the crop (x0, y0, x1, y1), its grey, its dark (0/1))
    or None when the item is no such lettering."""
    if it['kind'] == 'balloon':
        return None
    H, W = raw.shape[:2]
    tb = [int(round(v)) for v in it['text_box']]
    p = max(8, int(0.3 * (tb[3] - tb[1])))
    x0, y0, x1, y1 = max(0, tb[0] - p), max(0, tb[1] - p), min(W, tb[2] + p), min(H, tb[3] + p)
    g = cv2.cvtColor(raw[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    dark = (cv2.medianBlur(g, 3) < 128).astype(np.uint8)
    n_, lab, st, _ = cv2.connectedComponentsWithStats(1 - dark, connectivity=4)
    inb = np.zeros(g.shape, bool)
    inb[tb[1] - y0:tb[3] - y0, tb[0] - x0:tb[2] - x0] = True
    disc = lambda r_: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1))
    fills, ends, cand = np.zeros(g.shape, np.uint8), [], []
    for i in range(1, n_):
        x, y, w, h, a = st[i]
        if a < 30 or x == 0 or y == 0 or x + w >= g.shape[1] or y + h >= g.shape[0]:
            continue
        comp = (lab == i).astype(np.uint8)
        if (inb & (comp > 0)).sum() < 0.8 * a:
            continue
        # (the outline: dark right round it, over within 6 px)
        prev, end = comp, None
        for k in range(1, 7):
            d = cv2.dilate(comp, disc(k))
            ring = (d > 0) & (prev == 0)
            prev = d
            fr = float(dark[ring].mean()) if ring.any() else 0.0
            if k <= 2 and fr < 0.9:
                break
            if k > 2 and fr < 0.65:
                end = k
                break
        if end is None:
            continue
        cand.append((i, end))
    # (a small one in no big one's rows beside it is the drawing: a white streak in the hair under the H)
    big = max((st[i, 4] for i, _ in cand), default=0)
    for i, end in cand:
        x, y, w, h, a = st[i]
        if a < 0.3 * big:
            by = [j for j, _ in cand if st[j, 4] >= 0.3 * big and st[j, 0] <= x + w and x <= st[j, 0] + st[j, 2]]
            if not any(min(y + h, st[j, 1] + st[j, 3]) - max(y, st[j, 1]) >= 0.5 * h for j in by):
                continue
        fills[lab == i] = 1
        ends.append(end)
    # (a word: its letters' fills most of the box's light, at least a letter's worth of them)
    if len(ends) < 1 or fills.sum() < 0.15 * inb.sum() or fills.sum() < 600:
        return None
    return fills, int(np.median(ends)), (x0, y0, x1, y1), g, dark


def haloed_ink(raw, it):
    """An item's dark letters in a white halo over screentone or drawing (QP4 dn p001's "FLIP": black letters in a
    white ring on the tone), whole: the light ring round them that reaches the letters' box and stands clear of the
    tone (its light dots are small pieces, the ring one big one), filled, the letters inside it, and 2 px past it.
    None when there is no such ring. -> bool mask (raw px) or None."""
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in it['text_box']]
    p = max(10, int(0.6 * (y1 - y0)))  # (room round the box for the whole ring)
    X0, Y0, X1, Y1 = max(0, x0 - p), max(0, y0 - p), min(W, x1 + p), min(H, y1 + p)
    g = cv2.cvtColor(raw[Y0:Y1, X0:X1], cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw[Y0:Y1, X0:X1]
    light = (g > 200).astype(np.uint8)
    # (the tone's light dots join each other only diagonally: an opening by 3 px leaves the ring, a stroke wide)
    light = cv2.morphologyEx(light, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n_, lab, st, _ = cv2.connectedComponentsWithStats(light, connectivity=4)
    box_a = max(1, (x1 - x0) * (y1 - y0))
    best = None
    for i in range(1, n_):
        bx, by, bw, bh, a = st[i]
        # (a ring round the letters: about their box, never the panel's white beyond it, nor a dot of tone)
        if a < 0.08 * box_a or bw * bh > 2.5 * box_a or bx == 0 or by == 0 or bx + bw >= X1 - X0 or by + bh >= Y1 - Y0:
            continue
        if bw < 0.6 * (x1 - x0) or bh < 0.6 * (y1 - y0):
            continue
        if best is None or a > st[best][4]:
            best = i
    if best is None:
        return None
    ring = (lab == best).astype(np.uint8)
    cn, _ = cv2.findContours(ring, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    whole = np.zeros_like(ring)
    cv2.drawContours(whole, cn, -1, 1, cv2.FILLED)
    # (the letters inside it, dark: the ring is round letters, not a white shape of the drawing)
    if float(((g < 100) & (whole > 0) & (ring == 0)).sum()) < 0.15 * float(whole.sum()):
        return None
    whole = cv2.dilate(whole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    out = np.zeros((H, W), bool)
    out[Y0:Y1, X0:X1] = whole > 0
    return out


def outlined_fill_ink(raw, it):
    """The letters of an item on the art drawn light in a dark outline over the drawing (CMP4's SFX "SPLASH": white
    letters in a black outline across a drawn water splash and hair), with their outline: the letters' fills
    (outlined_fills), the outline the dark within its width of them. The drawing stays out: the brush of the letters'
    ink took the panel border over it and the hair beside it, and Manga LaMa redrew the wing and left raw letters by
    it. None when the item is no such lettering. -> bool mask (raw px) or None."""
    got = outlined_fills(raw, it)
    if got is None:
        return None
    fills, w, (x0, y0, x1, y1), g, dark = got
    H, W = raw.shape[:2]
    tb = [int(round(v)) for v in it['text_box']]
    disc = lambda r_: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1))
    # (the outline: the dark within its width of them, and the dark between them and the light ground round them
    # thin enough to be their outline, thicker on a shadowed side: the H's right edge and the S's left arc stayed)
    to_fill = cv2.distanceTransform((1 - fills).astype(np.uint8), cv2.DIST_L2, 3)
    to_ground = cv2.distanceTransform(((dark > 0) | (fills > 0)).astype(np.uint8), cv2.DIST_L2, 3)
    thin = (dark > 0) & (to_fill <= 2 * w + 3) & (to_fill + to_ground <= 3 * w + 4) & ~thin_rules(dark > 0, int(0.5 * (tb[2] - tb[0])))
    ink = (fills > 0) | ((cv2.dilate(fills, disc(w + 1)) > 0) & (dark > 0)) | thin
    # (the outline's soft edge, its grey followed out 3 px, a margin past it, and the counters and gaps it closes
    # off: a mask ending on the grey of the H's edge, Manga LaMa drew it on as a stroke)
    soft = (g < 220).astype(np.uint8)
    ink = ink.astype(np.uint8)
    for _ in range(3):
        ink = ink | (cv2.dilate(ink, disc(1)) & soft)
    ink = cv2.dilate(ink, disc(5))
    cn, hi = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = [c for c, h_ in zip(cn, hi[0] if hi is not None else []) if h_[3] >= 0 and cv2.contourArea(c) < 0.05 * (tb[2] - tb[0]) * (tb[3] - tb[1])]
    if holes:
        cv2.drawContours(ink, holes, -1, 1, cv2.FILLED)
    out = np.zeros((H, W), bool)
    out[y0:y1, x0:x1] = ink > 0
    return out


# How far an outline's fringe and halo are followed past it (px), the margin added round them, and how much lighter
# (darker for light letters) than the ground round them a px of the halo is
HALO_MAX, HALO_MARGIN, HALO_TONE = 12, 3, 25
BUSY_STD = 20.0  # grey levels: a ground this varied round a letter (blurred past a screentone's dots) is a drawing


def ground_tone(g, m, k=41):
    """The ground's tone round a mask: the mean of what lies out of it (and 14 px more) within k px, wider windows
    where none lies that near. `g` gray, `m` bool. -> float array like g."""
    out = (cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))) == 0).astype(np.float32)
    gf = g.astype(np.float32)
    acc, wt = np.zeros_like(gf), np.zeros_like(gf)
    for kk in (k, 2 * k + 1, 4 * k + 1):
        s, w = cv2.blur(gf * out, (kk, kk)), cv2.blur(out, (kk, kk))
        put = (wt < 0.05) & (w > 0.05)
        acc[put], wt[put] = s[put], w[put]
    return np.where(wt > 0.05, acc / np.maximum(wt, 1e-6), float(gf.mean()))


def busy_ground(gb, ink, gr):
    """Where the ground round lettering is a drawing (a window grid, the art's lines), not a plain or screened
    tone: its grey (blurred past a screentone's dots: `gb`, the letters, their outline and halo `ink` set to the
    ground's tone `gr`) varies past BUSY_STD within a few px. -> bool mask like gb."""
    g = np.where(ink > 0, np.float32(gr), gb.astype(np.float32))
    mu = cv2.blur(g, (15, 15))
    sd = np.sqrt(np.maximum(cv2.blur(g * g, (15, 15)) - mu * mu, 0))
    return cv2.dilate((sd > BUSY_STD).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


def brushed(raw, ink, dark, lh):
    """Outlined letters' mask as a hand brushes it: the letters and their outline (`ink`), the outline's antialiased
    fringe and halo with them (what is lighter than the ground round it, darker for light letters, joined to it,
    HALO_MAX px at most), HALO_MARGIN px more, its small gaps and holes filled, one smooth edge. The mask that stopped
    at the outline's edge left its fringe, and Manga LaMa drew white strokes and smears from it over Death Note
    p002's sky ("se ven bordes blancos"). On a drawing (busy_ground: the building's window grid under p002's
    narration) none of it grows: the letters and their outline, HALO_MARGIN px more, its gaps the drawing's (the
    block brushed whole blurred the windows between the letters). -> bool mask like ink."""
    H, W = ink.shape
    ys, xs = np.nonzero(ink)
    p = HALO_MAX + HALO_MARGIN + 60
    x0, y0, x1, y1 = max(0, xs.min() - p), max(0, ys.min() - p), min(W, xs.max() + 1 + p), min(H, ys.max() + 1 + p)
    g = cv2.cvtColor(raw[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    m = ink[y0:y1, x0:x1]
    gr = ground_tone(g, m)
    gb = cv2.blur(g, (5, 5)).astype(np.float32)
    halo = (gb > gr + HALO_TONE) if dark else (gb < gr - HALO_TONE)
    busy = busy_ground(gb, (m > 0) | halo, gr)
    halo = (halo & ~busy).astype(np.uint8)
    disc = lambda r_: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1))
    cur = m.astype(np.uint8)
    for _ in range(HALO_MAX):
        nx = (cv2.dilate(cur, disc(1)) & halo) | cur
        if (nx == cur).all():
            break
        cur = nx
    cur = cv2.dilate(cur, disc(HALO_MARGIN))
    tight = cur.copy()
    cur = cv2.morphologyEx(cur, cv2.MORPH_CLOSE, disc(max(3, int(0.12 * lh))))
    # (a hole smaller than two letters is a bit of ground the lines close off: brushed too, unless it is drawing)
    cn, hi = cv2.findContours(cur, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = [c for c, h_ in zip(cn, hi[0] if hi is not None else []) if h_[3] >= 0 and cv2.contourArea(c) < 2 * lh * lh]
    if holes:
        cv2.drawContours(cur, holes, -1, 1, cv2.FILLED)
    cur = np.where(busy, tight, cur).astype(np.uint8)
    out = np.zeros((H, W), bool)
    out[y0:y1, x0:x1] = cv2.GaussianBlur(cur.astype(np.float32), (0, 0), 2.0) > 0.3
    return out


def pieces_ink(got, it, its):
    """An item's own pieces with no contour, for a see-through ground's rim to grow from: bool, raw px."""
    owned = textmask.owners(got, its)
    return got.mask([i for i, n in owned.items() if n == int(it['n'])])


def pieces_of(pg_):
    """The page's pieces from the mask model (textmask.Pieces), and whose each is, once per job. -> (pieces or None, {id: n})."""
    if getattr(pg_, '_pieces', None) is None:
        got = P.page_pieces(pg_.project, pg_.ch, pg_.pg)
        pg_._pieces = (got, textmask.owners(got, list(items_of(pg_).values())) if got is not None else {})
    return pg_._pieces


def item_pieces(pg_, it, grow=None):
    """An item's mask from the model's pieces, in its own zone, without the pieces that are another item's: bool, raw px, or None (no model here, no piece for it)."""
    got, owned = pieces_of(pg_)
    if got is None:
        return None
    # (once per job: a sign's mask asks for each of its words' again per word)
    memo = pg_.__dict__.setdefault('_item_pieces', {})
    key = (int(it['n']), grow)
    if key not in memo:
        memo[key] = textmask.item_mask(got, it, owned, grow, pg_.raw)
    return memo[key]


def to_psd(pg_, m):
    """A raw-px bool mask at the PSD's size, uint8 0/1."""
    s = pg_.s
    m = m.astype(np.uint8)
    return cv2.resize(m, (pg_.W * s, pg_.H * s), interpolation=cv2.INTER_NEAREST) if s != 1 else m


def pieces_proposed(pg_, it):
    """The AI mask of an item on the drawing, from the model's pieces: proposed (pg_.proposed), nothing changed on the page. -> what it did."""
    m = item_pieces(pg_, it, enlarged_grow(pg_, it))
    if m is None or not m.any():
        return NO_PIECES
    meta = P.aimask_save(pg_.project, pg_.ch, pg_.pg, to_psd(pg_, m) * 255, pg_.s, getattr(pg_, 'by', '') or 'agent', 'pieces', int(it['n']))
    pg_.proposed = [meta['id']]
    return f"nothing changed: its letters lie on the drawing, a fill leaves flat patches, so they are proposed as AI mask {meta['id']} for Manga LaMa"


def enlarged_grow(pg_, it):
    """An item's contour on a raw enlarged with pixel blocks: the default grow taken that many times, its letters' halo
    of blocks is part of them (a mask of the letters alone left it and Manga LaMa drew letters again from it,
    una obra de prueba p003, p011, p012). -> px, or None (the default) on any other raw."""
    big = P.raw_enlarged(pg_.project, pg_.ch, pg_.pg)
    return max(textmask.item_grow(pg_.raw.shape, it), round(3 * big)) if big else None


def letters_proposed(pg_, it):
    """The AI mask of an item from the letters Capikoma's code finds in its lines (ai_mask's from "letters"), when neither the
    see-through ground nor the mask model found them: proposed (pg_.proposed), nothing changed on the page. -> what it did."""
    ls = it.get('lines') or [it['text_box']]
    zone = np.zeros((pg_.H, pg_.W), np.uint8)
    for b in ls:
        x0, y0, x1, y1 = pad(b, 0.15, 3, pg_.W, pg_.H)
        zone[int(y0):int(y1), int(x0):int(x1)] = 255
    lh = float((it.get('hint') or {}).get('letter_height') or (it['text_box'][3] - it['text_box'][1]))
    big = P.raw_enlarged(pg_.project, pg_.ch, pg_.pg)
    m = P.aimask_letters(pg_.raw, zone, 1, None, round(3 * big) if big else 3, only=(list(it['text_box']), lh))
    if not m.any():
        return 'nothing changed: no letters found there by the see-through ground, the mask model or the code: ai_mask with shapes over them'
    meta = P.aimask_save(pg_.project, pg_.ch, pg_.pg, to_psd(pg_, m > 0) * 255, pg_.s, getattr(pg_, 'by', '') or 'agent', 'letters', int(it['n']))
    pg_.proposed = [meta['id']]
    return f"nothing changed: its letters lie on the drawing, so the letters Capikoma's code finds there are proposed as AI mask {meta['id']} for Manga LaMa"


NEXT_LEFT = ('look at it (compare with view clean and its box); letters on a plain ground: clean_zone {"n": %d, "shapes": [box], '
             '"method": "fill"} on what is left; on the drawing or screentone: erase {"n": %d, "method": "ai"}')


def sign_ink(pg_, it):
    """A sign's letters (raw px): the model's pieces that are its own, the part behind see-through balloons too, with no contour. -> bool mask."""
    got, owned = pieces_of(pg_)
    if got is None:
        return np.zeros((pg_.H, pg_.W), bool)
    return got.mask([i for i, n in owned.items() if n == int(it['n'])])


def sign_cleaned(pg_, it, by=''):
    """A drawn sign, whole, as one AI mask: its words (the model's pieces, what it missed of them beside them) and whatever is lettered over it (the balloons in front), so Manga
    LaMa fills it all in one run: masks apart each saw the others' letters and drew them back, with marks where they cross a balloon's outline. Its balloons' letters go with it,
    their items told (`sign_mask`). -> clean_item's row."""
    n = int(it['n'])
    got, owned = pieces_of(pg_)
    its = items_of(pg_)
    words = [o for o in its.values() if o.get('sign')]
    done = (getattr(pg_, '_sign_mask', None) or {}).get(n)
    if done:
        return {'n': n, 'method': None, 'tried': ['mask'], 'state': 'mask_proposed', 'in_mask': done, 'note': f"with the sign, in its AI mask {done}"}
    own = item_pieces(pg_, it)
    ms = [m_ for m_ in (item_pieces(pg_, o) for o in words) if m_ is not None] if got is not None and own is not None else []
    if not ms:
        return {'n': n, 'state': 'failed', 'method': None, 'tried': ['mask'], 'said': ['the mask model has no piece for its letters'],
                'next': f'text_pieces, then ai_mask {{"n":{n},"pieces":[…]}} or {{"n":{n},"strokes":[…]}}: paint them, then ai_remove'}
    # (the words of one sign: those that reach this one's, a letter or two apart; a page's other panel has its own)
    lh = max(textmask.letter_height(o) for o in words)
    k = max(3, int(3 * lh)) | 1
    _, lab = cv2.connectedComponents(textmask.within(np.logical_or.reduce(ms), k).astype(np.uint8), connectivity=8)
    here = lab == lab[own][0]
    words = [o for o, m_ in ((o, item_pieces(pg_, o)) for o in words) if m_ is not None and (m_ & here).any()]
    m = np.logical_or.reduce([item_pieces(pg_, o) for o in words])
    m = m | textmask.grow_mask(textmask.ink_near(pg_.raw, m, lh) | textmask.gaps_of(pg_.raw, m, lh), textmask.item_grow(m.shape, it))
    covered = {int(o['n']) for o in words}
    for o in its.values():
        o_n = int(o['n'])
        if o_n in covered or not o.get('text_box') or clean_names(pg_, o_n)[0] or clean_names(pg_, o_n)[1]:
            continue
        x0, y0, x1, y1 = [int(v) for v in o['text_box']]
        if m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)].any():
            own = item_pieces(pg_, o)
            if own is not None:
                m = m | own
                covered.add(o_n)
    m = textmask.grow_mask(m)
    meta = P.aimask_save(pg_.project, pg_.ch, pg_.pg, to_psd(pg_, m) * 255, pg_.s, getattr(pg_, 'by', '') or by, 'pieces', n)
    # (whose letters it holds, for review, a redo and the fragments' words)
    P.aimask_mark(pg_.project, pg_.ch, pg_.pg, meta['id'], covers=sorted(covered | {n}))
    pg_._sign_mask = {**(getattr(pg_, '_sign_mask', None) or {}), **{c: meta['id'] for c in covered - {n}}}
    return {'n': n, 'method': None, 'tried': ['mask'], 'state': 'mask_proposed', 'masks': [meta['id']], 'next': f'ai_remove {{"mask":"{meta["id"]}"}} (the whole sign, and the letters over it)'}


def clean_item(pg_, it, redo=False, by=''):
    """One item down the ladder, checked after each tool on the clean view; shown to the page's viewers when it
    lands. -> {n, state (ok | left | waiting_lama | skipped | failed), method, tried, left, box, next}."""
    n, tb = int(it['n']), it['text_box']
    if n in P.items_in_base(P.raw_path(pg_.project, pg_.ch, pg_.pg)):
        return {'n': n, 'state': 'skipped', 'note': "its clean is part of the base now (the page was upscaled from its clean view): it can't be redone on its own; go over it with clean_zone if it needs it"}
    done, waits = clean_names(pg_, n)
    if (done or waits or it.get('cleaned')) and not redo:
        return {'n': n, 'state': 'skipped', 'note': f"cleaned already ({', '.join(done + waits + list(it.get('cleaned') or [])) or 'here'}): redo: true cleans it again"}
    if redo:
        shared = sign_mask_of(pg_, n)
        if shared or it.get('sign'):
            return sign_again(pg_, it, shared, by)
        same = same_mask_again(pg_, it, done + waits)
        if same:
            return same
    # (and the cleans detect sees at its place under another number: an older numbering's; a number still an item's is that item's, a sign's mask under a balloon lettered over it took the whole sign with it)
    here = [x['name'] for x in pg_.cleans()]
    for nm in dict.fromkeys(done + waits + [c for c in it.get('cleaned') or [] if c in here and P.fragment_n(c) not in items_of(pg_)]) if redo else []:
        pg_.run('remove_clean', {'name': nm})
    P.trace(stage='agent', state='tool', tool='clean_items', box=[int(v) for v in tb], name=f'fragment_{n}_1', by=by)
    if it.get('sign') or n in (getattr(pg_, '_sign_mask', None) or {}):
        return sign_cleaned(pg_, it, by)
    plain = plain_ground(pg_.raw, tb) or (it['kind'] == 'balloon' and balloon_plain(pg_.raw, tb, it.get('balloon_box')))
    ground, spread = item_ground(pg_.raw, it)
    order = ladder_order(it['kind'], plain, it.get('sfx'), see_through(pg_.raw, it) is not None)
    rung, tried, said, why, at = order[0], [], [], [], None
    state, left, img = 'failed', None, None
    done_by = None  # (the last tool that changed something: a refusal after it leaves its result as it is)

    def judge(w0):
        img_ = pg_.view('clean')
        new_w = sorted(x for x in set(pg_.waiting()) - w0 if P.fragment_n(x) == n)
        left_ = letters_left(pg_.raw, img_, tb, ground, spread)
        # (what waits for Manga LaMa still shows the raw: only the rest is judged)
        return img_, left_, 'waiting' if new_w else 'ok' if left_[0] <= LEFT_OK else 'left'
    masks = []
    while rung:
        w0 = set(pg_.waiting())
        had, art0 = set(clean_names(pg_, n)[0]), took_art(pg_, it)
        pg_.proposed = []
        out, refused = run_rung(pg_, rung, it, at)
        # (Manga LaMa is never queued here: the part it needs comes back as an AI mask for the agent to check)
        masks = list(getattr(pg_, 'proposed', []) or []) or masks
        tried.append(rung)
        said.append(f'{rung}: {str(out)[:200]}')
        # (a rung whose clean took the drawing around the letters away is taken back and counts as refused: Hiyoku
        # p021's spiky thought balloon, bubble_clean took its hatching and Okabe's hair)
        lost = 0 if refused else took_art(pg_, it) - art0
        if lost >= 60:
            for nm in set(clean_names(pg_, n)[0]) - had:
                pg_.run('remove_clean', {'name': nm})
            out, refused = f'took {lost} px of the drawing around the letters away: taken back', True
        if refused:
            why.append(f'{rung}: {str(out)[:120]}')
            step = 'refused'
        else:
            img, left, state = judge(w0)
            done_by, step = rung, state
            at = left[2] if state == 'left' else at
        # (a mask proposed: Manga LaMa's, nothing more to try)
        rung = None if rung == 'mask' and masks else ladder_next(order, rung, step)
    if state == 'left' and at and img is not None and tried[-1] != 'fill':
        # a few marks left on a plain ground (a seam between two zones): one fill on them
        m = np.zeros(img.shape[:2], np.uint8)
        m[max(0, at[1]):at[3], max(0, at[0]):at[2]] = 255
        if P.flat_enough(img, m):
            w0 = set(pg_.waiting())
            out, refused = run_rung(pg_, 'fill', it, at)
            tried.append('fill')
            if not refused:
                img, left, state = judge(w0)
                done_by = 'fill'
    if img is not None:
        P.live_preview(pg_.project, pg_.ch, pg_.pg, img, 'quick')
    got = {'n': n, 'method': done_by, 'tried': tried, **({'refused': why} if why else {})}
    if masks and state != 'ok' and redo:
        # (redo: its clean is gone, so its mask runs: left as a draft the raw's letters stayed under the text, p2's Haiku; `undo`, ai_mask delete take it back)
        for m0 in masks:
            call(pg_, 'ai_remove', {'mask': m0}, by)
        return {**got, 'state': 'waiting_lama', 'masks': masks, 'note': f"its old clean went and its new mask {', '.join(masks)} is queued for Manga LaMa: wait for it, nothing more to call"}
    if masks and state != 'ok':
        m0 = masks[0]
        return {**got, 'state': 'mask_proposed', 'masks': masks,
                'next': (f'check the AI mask: POST measure {{"name":"ai_mask","args":{{"mask":"{m0}"}}}} shows it in red (on every letter, '
                         f'its outline and halo, on nothing else); fix it with "strokes" and "mode": "add" or "subtract"; then POST tools '
                         f'ai_remove {{"mask":"{m0}"}} (Manga LaMa on a GPU worker of the team)')}
    if state == 'ok':
        return {**got, 'state': 'ok', 'left': round(left[0], 3)}
    if state == 'waiting':
        nobody = getattr(pg_.do, 'gpu_workers', None) == 0
        return {**got, 'state': 'waiting_lama', 'note': 'the plain parts are filled; the part on the drawing waits for Manga LaMa on a GPU worker of the team'
                + (" (NOBODY CAN REDRAW IT NOW: no GPU worker is connected; tell the person to open the Capikoma app on a PC with its GPU "
                   'worker on (Configuración, PCs con GPU))' if nobody else ': judge it later, do not erase it again')}
    if state == 'left':
        return {**got, 'state': 'left', 'left': round(left[0], 3), 'box': left[2], 'next': NEXT_LEFT % (n, n)}
    return {**got, 'state': 'failed', 'said': said[-3:], 'next': f'look at it (view raw, its box); not lettering: measure detect {{"reject":[{n}]}}; else erase {{"n": {n}, "method": "ai"}}'}


UNCHANGED = "nothing changed: its mask came out the same, pixel for pixel, and Manga LaMa would draw the same from it"


def sign_mask_of(pg_, n):
    """The queued mask of a sign that holds item `n`'s letters with others' (sign_cleaned's `covers`): its record, or None."""
    masks = [m for m in P.load_aimasks(pg_.project, pg_.ch, pg_.pg)['masks'].values() if m.get('state') == 'queued' and int(n) in (m.get('covers') or ())]
    return max(masks, key=lambda m: m.get('queued') or 0, default=None)


def sign_again(pg_, it, shared, by=''):
    """A redo of a sign, or of an item lettered over one: the sign's one mask made again. The same pixels: nothing touched. Others: the old clean off and the new mask queued, so no
    letters stay with no clean (a mask left as a draft: yeo p001's m22, known only by a later review). -> clean_item's row."""
    n = int(it['n'])
    if (getattr(pg_, '_sign_mask', None) or {}).get(n):
        return {'n': n, 'method': None, 'tried': ['mask'], 'state': 'waiting_lama', 'in_mask': pg_._sign_mask[n], 'note': f"with the sign, in its AI mask {pg_._sign_mask[n]}"}
    if shared and shared['id'] in pg_.__dict__.setdefault('_sign_same', set()):
        return {'n': n, 'method': None, 'tried': ['mask'], 'state': 'unchanged', 'note': f"{UNCHANGED} (the sign's {shared['id']}, {shared.get('name')}): no round"}
    owner = items_of(pg_).get(int(shared['n'])) if shared else it
    if owner is None or not owner.get('sign'):
        owner = it
    row = sign_cleaned(pg_, owner, by)
    new = (row.get('masks') or [None])[0]
    if not new:
        return dict(row, n=n)
    if shared and P.aimask_same(pg_.project, pg_.ch, pg_.pg, new, shared['id']):
        P.aimask_delete(pg_.project, pg_.ch, pg_.pg, new)
        # (the draft's word to the others it holds goes with it)
        pg_._sign_mask = {}
        pg_._sign_same.add(shared['id'])
        return {'n': n, 'method': None, 'tried': ['mask'], 'state': 'unchanged', 'note': f"{UNCHANGED} (the sign's {shared['id']}, {shared.get('name')}): no round; what's left is for your note, or a dismiss"}
    for c in sorted({int(owner['n']), n, *((shared or {}).get('covers') or ())}):
        for nm in sum(clean_names(pg_, c), []):
            pg_.run('remove_clean', {'name': nm})
    call(pg_, 'ai_remove', {'mask': new}, by)
    note = f"its old clean went and the sign's new mask {new} is queued for Manga LaMa: wait for it, nothing more to call"
    return {'n': n, 'method': None, 'tried': ['mask'], 'state': 'waiting_lama', 'masks': [new], 'note': note}


def same_mask_again(pg_, it, names):
    """A redo of an item whose clean or wait came from an AI mask, when that mask would come out the same: its row, with the page untouched (a redo review asked for changed nothing and
    cost a round). None when it wouldn't, or the clean isn't a mask's. Tried on a draft, thrown away either way."""
    masks = P.load_aimasks(pg_.project, pg_.ch, pg_.pg)['masks'].values()
    old = next((m for m in masks if m.get('state') == 'queued' and m.get('name') in names), None)
    if old is None:
        return None
    pg_.proposed = []
    _, refused = run_rung(pg_, 'mask', it)
    new = (getattr(pg_, 'proposed', None) or [None])[0]
    pg_.proposed = []
    if not new or not refused:
        return None
    same = P.aimask_same(pg_.project, pg_.ch, pg_.pg, new, old['id'])
    P.aimask_delete(pg_.project, pg_.ch, pg_.pg, new)
    if not same:
        return None
    return {'n': int(it['n']), 'method': None, 'tried': ['mask'], 'state': 'unchanged', 'note': f"{UNCHANGED} ({old['id']}, {old.get('name')}): no round; what's left is for your note, or a dismiss"}


def no_clean_yet(pg_, a):
    """clean_items asked by number for items none of which has a clean: it mends a page, no new fix (a text left over the raw's letters
    isn't left there for want of a round)."""
    want = a.get('items')
    return isinstance(want, list) and bool(want) and not any(clean_names(pg_, n)[0] for n in want)


def note_meant(pg_, name, a):
    """An agent's own call that clears on purpose, kept for review's lost_art: the shapes of its erase or clean_zone, the mask it queued."""
    import review
    if name == 'ai_remove' and a.get('mask'):
        review.meant_note(pg_.project, pg_.ch, pg_.pg, mask=a['mask'])
    elif name in ('erase', 'clean_zone') and a.get('shapes'):
        boxes = []
        for sh in a['shapes']:
            v = [float(c) for pt in sh for c in (pt if isinstance(pt, (list, tuple)) else [pt])]
            if len(v) == 4:
                boxes.append(v)
            elif len(v) >= 6:
                boxes.append([min(v[0::2]), min(v[1::2]), max(v[0::2]), max(v[1::2])])
        review.meant_note(pg_.project, pg_.ch, pg_.pg, boxes=boxes)


SFX_WORDS = ('sfx', 'onomatop', 'efectos de sonido', 'efecto de sonido', 'sound effect', 'efeitos sonoros', 'sonidos dibujados')
SFX_OTHER_SCRIPT = ('japon', 'japanese', 'japonê', 'kana', 'corean', 'korean', 'chin')
SFX_NO = ('no se traduc', 'no traduc', 'not translat', "don't translat", 'do not translat', 'não se traduz', 'nao se traduz',
          'se dejan', 'se deja', 'se quedan', 'se queda', 'stay as drawn', 'left as drawn', 'keep them', 'ficam')
SFX_YES = ('se traduc', 'traducir', 'translat', 'traduz')


def sfx_policy(rl):
    """Whether the work's sound effects are lettering to replace, from its rules (rules.yaml): `obra.sfx` or `sfx`
    (traducir | dejar, translate | keep), else a line of `traduccion`, `notas` or the base language's `estilo` about
    sound effects (one about the drawing's Japanese or Korean ones says nothing of a raw lettered in its own
    alphabet), else: translated when the raw is lettered in a Latin alphabet (its SFX are words a reader reads), left
    as drawn otherwise. -> (translate: bool, why: the rule or the default, in short)."""
    rl = rl or {}
    obra = rl.get('obra') or {}
    v = obra.get('sfx', rl.get('sfx'))
    if isinstance(v, bool):
        return v, f'the rules: sfx {v}'
    if isinstance(v, str) and v.strip():
        low = v.strip().lower()
        if low.startswith(('dejar', 'keep', 'no', 'mantener', 'manter', 'nota')):
            return False, f'the rules: sfx {v}'
        if low.startswith(('traduc', 'translat', 'traduz', 'si', 'sí', 'yes')):
            return True, f'the rules: sfx {v}'
    base = obra.get('idioma_base') or 'es'
    lines = []
    for key in ('traduccion', 'notas'):
        x = rl.get(key)
        lines += [str(y) for y in x] if isinstance(x, list) else [str(x)] if isinstance(x, str) else []
    est = (rl.get('estilo') or {}).get(base) if isinstance(rl.get('estilo'), dict) else None
    lines += [str(y) for y in est] if isinstance(est, list) else []
    latin = P.latin_raw(rl)
    for ln in lines:
        low = ln.lower()
        if not any(w in low for w in SFX_WORDS):
            continue
        if latin and any(w in low for w in SFX_OTHER_SCRIPT):
            continue  # (the drawing's kana: not the raw's own lettered SFX)
        if any(w in low for w in SFX_NO):
            return False, f'the rules: "{ln.strip()[:120]}"'
        if any(w in low for w in SFX_YES):
            return True, f'the rules: "{ln.strip()[:120]}"'
    if latin:
        return True, "the default: the raw is lettered in a Latin alphabet, its sound effects are words a reader reads"
    return False, "the default: the raw's sound effects are drawn in another script, left as drawn"


def propose_unsure(pg_, it, by=''):
    """A proposal of detect's on the art (sure: false) under "all": nothing changed on the page, its AI mask made
    from its letters (a draft, Manga LaMa not run) for the agent to look at and queue, or the item rejected in detect
    (f4: the SFX "Shut" came back skipped with no mask, and the agent spent calls making one). -> clean_item's row:
    state mask_proposed, sure false, or skipped when no letters are found."""
    n = int(it['n'])
    done, waits = clean_names(pg_, n)
    if done or waits or it.get('cleaned'):
        return {'n': n, 'state': 'skipped', 'note': f"cleaned already ({', '.join(done + waits + list(it.get('cleaned') or [])) or 'here'}): redo: true cleans it again"}
    m_ = item_pieces(pg_, it, enlarged_grow(pg_, it))
    if m_ is None or not m_.any():
        return {'n': n, 'state': 'skipped', 'sure': False, 'note': 'a proposal (sure: false), no piece of the mask model for it: look at it on view raw; '
                f'lettering: clean_items {{"items":[{n}]}}; not lettering: measure detect {{"reject":[{n}]}}'}
    meta = P.aimask_save(pg_.project, pg_.ch, pg_.pg, to_psd(pg_, m_) * 255, pg_.s, getattr(pg_, 'by', '') or by, 'pieces', n)
    m0 = meta['id']
    return {'n': n, 'state': 'mask_proposed', 'sure': False, 'masks': [m0], 'method': None, 'tried': [],
            'note': 'detect is not sure it is lettering (sure: false): nothing changed on the page, its AI mask is ready',
            'next': (f'look: POST measure {{"name":"ai_mask","args":{{"mask":"{m0}"}}}} (red on its letters, their outline and halo, nothing '
                     f'else). Lettering: fix it with "strokes" and "mode" if needed, ai_remove {{"mask":"{m0}"}} and letter it; not lettering: '
                     f'measure detect {{"reject":[{n}]}}')}


def art_kept(pg_, items):
    """An agent's items (page_auto's [{n, text}]) less those detect marks drawn in the art (`in_art`: a logo on an
    object, a printed page), unless the item says "in_art": true. -> (items to do, [{n, in_art}] kept as drawn)."""
    its = items_of(pg_)
    do, kept = [], []
    for e in items:
        it = its.get(int(e['n'])) or {}
        if it.get('in_art') and e.get('in_art') is not True:
            kept.append({'n': int(e['n']), 'in_art': it['in_art'], 'note': 'it stays as drawn (not cleaned, not lettered): give "in_art": true on the item to replace it'})
        else:
            do.append(e)
    return do, kept


def note_clean_asked(pg_, ns):
    """The items a clean was asked of, kept in review's memory: its checks of a clean are theirs (review.clean_owed)."""
    import review
    mem = review.memo(pg_.project, pg_.ch, pg_.pg)
    mem['clean_asked'] = sorted(set(mem.get('clean_asked') or ()) | ns)
    review.memo_save(pg_.project, pg_.ch, pg_.pg, mem)


def queue_masks(pg_, rows, given, by, hold=False):
    """Every AI mask `rows` (clean_items') proposed queued for Manga LaMa, an unsure item's only when the agent gave it a text (`given`);
    with `hold` (Máxima calidad) none is queued: each is held for the agent's look (maskcheck). -> (the masks queued, the unsure ones left, the held ones)."""
    queued, unsure, held = [], [], []
    for r in sorted(rows, key=lambda x: int(x['n'])):
        n = int(r['n'])
        # (lettered over a sign: gone in the sign's mask)
        if r.get('in_mask'):
            r['state'] = 'held' if hold else 'waiting_lama'
        for m in r.get('masks') or []:
            if r.get('sure') is False and n not in given:
                unsure.append({'n': n, 'mask': m})
                continue
            if hold:
                # (page_auto again: the item's mask held before goes, one mask an item waits for its look, not two for Manga LaMa)
                import maskcheck
                for old in maskcheck.held(pg_.project, pg_.ch, pg_.pg):
                    if old.get('n') == n and old['id'] != m:
                        P.aimask_delete(pg_.project, pg_.ch, pg_.pg, old['id'])
                P.aimask_mark(pg_.project, pg_.ch, pg_.pg, m, held=True)
                held.append({'n': n, 'mask': m})
                r['state'] = 'held'
                continue
            try:
                call(pg_, 'ai_remove', {'mask': m}, by)
                queued.append({'n': n, 'mask': m})
                r['state'] = 'waiting_lama'
            except Exception as ex:  # noqa: BLE001
                r.setdefault('said', []).append(f'ai_remove {m}: {ex}'[:300])
    return queued, unsure, held


def held_said(held):
    """page_auto's and a chapter clean's words for the masks held for a look (Máxima calidad)."""
    if not held:
        return ''
    import maskcheck
    return (f", {len(held)} AI masks held for your look before Manga LaMa ({', '.join(h['mask'] for h in held)}): `vchmasks` (a chapter) or "
            f"POST measure masks (a page) shows them, masks_decide decides them; nobody deciding, they are queued at `done` or after {maskcheck.HELD_WAIT} min")


def clean_items(pg_, a, by=''):
    """Items cleaned one after the other (`items`: their numbers, or "all"; `except`: numbers left out of "all"),
    each checked. Lettering detect marks drawn in the art (`in_art`) stays unless `in_art` is true (or lists it). "all" takes the sound effects too when the work's rules translate them (sfx_policy); a proposal
    (sure: false) on the art comes back with its AI mask ready and nothing changed (propose_unsure), one in a balloon
    is left for the agent to look at, unless detect sees a small closed balloon with letters there (`lettering`):
    cleaned like a sure one. Every AI mask the items need is proposed in this one call, listed together, so
    the agent checks and queues them at once and Manga LaMa works while it letters. -> JSON text."""
    its = items_of(pg_)
    want = a.get('items', 'all')
    every = want in ('all', None, [])
    note_clean_asked(pg_, {int(n) for n in its} if every else {int(n) for n in want})
    but = {int(n) for n in a.get('except') or []}
    sfx_on, sfx_why = sfx_policy(P.rules(pg_.project))
    todo = [it for it in its.values() if int(it['n']) not in but] if every else [item(pg_, n) for n in want]
    art_ok = a.get('in_art')
    rows = []
    # (a sign first: what is lettered over it goes in its one mask)
    todo.sort(key=lambda it: not it.get('sign'))
    for it in todo:
        if it.get('in_art') and not (art_ok is True or (isinstance(art_ok, list) and int(it['n']) in {int(x) for x in art_ok})):
            # (a title or logo printed on the drawing, a printed page: it stays unless the agent asks for it)
            rows.append({'n': int(it['n']), 'state': 'skipped', 'in_art': it['in_art'],
                         'note': f"drawn in the art ({it['in_art']}): it stays as drawn; to replace it anyway, clean_items {{\"items\":[{int(it['n'])}],\"in_art\":true}}"})
            continue
        if every and it.get('sign'):
            # (a drawn sign's word goes from the clean whatever it says, a name too, and comes back lettered)
            rows.append(clean_item(pg_, it, bool(a.get('redo')), by))
            continue
        if every and it.get('sure') is False and it['kind'] != 'balloon' and (sfx_on or not it.get('sfx')):
            rows.append(propose_unsure(pg_, it, by))
            continue
        if every and it.get('sure') is False and it.get('lettering') and not (it.get('sfx') and not sfx_on):
            # (a small closed light balloon with ink inside: lettering, cleaned like a sure one, never left raw)
            try:
                rows.append(dict(clean_item(pg_, it, bool(a.get('redo')), by), lettering=True))
            except BaseException as e:  # noqa: BLE001
                if isinstance(e, KeyboardInterrupt):
                    raise
                rows.append({'n': int(it['n']), 'state': 'failed', 'lettering': True, 'said': [str(e)[:300]]})
            continue
        if every and (it.get('sure') is False or (it.get('sfx') and not sfx_on)):
            # (a proposal may be the drawing, a sound effect may stay as drawn: cleaned only when named)
            why = f"a sound effect the work keeps as drawn ({sfx_why}): clean it by its number if it is to be replaced" if it.get('sfx') and it.get('sure') is not False else \
                'a proposal (sure: false): look at it on view raw, and clean it by its number if it is lettering'
            rows.append({'n': int(it['n']), 'state': 'skipped', 'note': why})
            continue
        try:
            rows.append(clean_item(pg_, it, bool(a.get('redo')), by))
        except BaseException as e:  # noqa: BLE001
            if isinstance(e, KeyboardInterrupt):
                raise
            rows.append({'n': int(it['n']), 'state': 'failed', 'said': [str(e)[:300]]})
    count = {s: sum(1 for r in rows if r['state'] == s) for s in ('ok', 'left', 'mask_proposed', 'waiting_lama', 'unchanged', 'skipped', 'failed')}
    summary = counted = ', '.join(f'{v} {k}' for k, v in count.items() if v) or 'nothing to clean'
    # (only a mask left a draft is said to wait for a call)
    masks = [m for r in rows if r['state'] == 'mask_proposed' for m in r.get('masks') or []]
    if masks:
        summary += f": {', '.join(masks)} made and NOT queued, nothing comes of them until ai_remove"
    out = {'summary': summary, 'counts': counted, 'items': rows}
    if every:
        out['sfx'] = {'cleaned': sfx_on, 'why': sfx_why}
    # (a chapter's clean: its sure masks queued here, as page_auto does; no agent looks at each of a chapter's masks first)
    if a.get('queue'):
        out['queued'], out['unsure_masks'], held = queue_masks(pg_, rows, (), by, bool(a.get('hold')))
        out['counts'] = ', '.join(f'{v} {s}' for s, v in ((s, sum(1 for r in rows if r['state'] == s)) for s in ('ok', 'left', 'mask_proposed', 'waiting_lama', 'held', 'unchanged', 'skipped', 'failed')) if v)
        out['summary'] = f"{out['counts']}: {len(out['queued'])} masks queued for Manga LaMa" + (f", {len(out['unsure_masks'])} unsure ones left, look at them first" if out['unsure_masks'] else '') + held_said(held)
        if held:
            out['held'] = held
        return json.dumps(out, ensure_ascii=False)
    if masks:
        out['masks'] = masks
        out['next'] = (f'now, before lettering: POST measure ai_mask {{"mask": id}} for each of {", ".join(masks)} (red on every letter, its outline '
                       'and halo, nothing else; fix with strokes and mode add | subtract), then ONE POST tools with an ai_remove {"mask": id} '
                       'call for each: Manga LaMa works on them while you letter')
    return json.dumps(out, ensure_ascii=False)


# ---------------------------------------------------------------- lettering

def item_role(it, page_lh=None, boxed=False, raw=None):
    """The work's font role for an item (its tags' role): a sound effect's `sound`, a caption box's
    `narration`, letters much taller than the page's balloons or an exclamation a little taller `shout`, else
    `dialogue`; a caption on the art (art_caption) as tall as the balloons' is a `narration` too. A side column
    (side_column) and lettering in small letters (mixed_case, on the `raw` given) are a `note`."""
    if it.get('system'):
        return 'system'  # (a system window's section, P.system_windows: the work's SISTEMA tag, a plain sans)
    if it.get('text_box') and side_column(it, ''):
        return 'note'  # (page furniture down the margin, never a sound: a plain font, letterfit.column_hint)
    if it.get('sfx'):
        return 'sound'
    if it.get('hand') or mixed_case(it, raw):
        return 'note'  # (handwriting, or a note in small letters: a font that has them, letterfit.hand_hint)
    if boxed:
        return 'narration'
    lh = (it.get('hint') or {}).get('letter_height')
    text = (it.get('text') or '').strip()
    if lh and page_lh and (lh >= 1.3 * page_lh or (text.endswith('!') and lh >= 1.12 * page_lh)):
        return 'shout'
    return 'narration' if art_caption(it) else 'dialogue'


MIXED_LOW = 4      # small letters the OCR read in an item, at least, for lettering in small letters and capitals
MIXED_SHARE = 0.4  # ... this share of its letters at least (a stray "l" for an "I" in capitals is not)
MIXED_TILT = 3.0   # ... its lines level, tilted this many degrees at most


def mixed_case(it, raw=None):
    """Whether the raw's lettering (not a sound's) is in small letters and capitals by the OCR's read: H2-3's
    translator's note "Cola from "One Scout Prevails"", set in New Wild Words, capitals only. Its font is one with
    small letters and the translation keeps its case. Its lines level: a diary's tilted lines on the art (Death Note
    p001's "I was bullied by") are handwriting, detect's `hand`; a tilted caption outlined on the art (outlined_caption,
    on the `raw` given: H2-1's white "Excitement" in a thick black outline) is not."""
    if it.get('sfx'):
        return False
    if any(abs(ocr.quad_frame(q)[4]) > MIXED_TILT for q in it.get('quads') or []) and not (raw is not None and outlined_caption(raw, it)):
        return False
    t = [c for c in str(it.get('text') or '').replace(P.UNREAD, '') if c.isalpha()]
    lo = sum(c.islower() for c in t)
    return lo >= MIXED_LOW and lo >= MIXED_SHARE * len(t)


def translatable(it, raw=None):
    """Why an item an agent may take for page furniture or a credit is text to translate, or None: a side column down
    the page's margin (H2-3's "Menu.1●END", the chapter's end: «Menú 1 ● FIN»), a translator's note in small letters
    ("Cola from "One Scout Prevails"": «Cola de…»). CMP2's agents rejected both as a signature, a credit; they stayed
    in English on the page. Lettering drawn in the art (in_art) is not."""
    if it.get('in_art') or it.get('kind') == 'balloon':
        return None
    if it.get('text_box') and side_column(it, ''):
        return "a side column down the page's margin (a chapter's «Menu.1●END»): text to translate, stacked like the raw («Menú 1 ● FIN»)"
    if mixed_case(it, raw):
        return "a translator's or editor's note in small letters («Cola from…»): text to translate, its case as the raw («Cola de…»)"
    return None


def sound_effect(it):
    """Whether an item is a sound effect to clean and letter again: on the art (no balloon), not lettering drawn in
    the art, marked sfx or with letters read (CMP3-haiku's "SPLASH", a proposal); in words, or None."""
    if it.get('in_art') or it.get('kind') == 'balloon':
        return None
    read = ''.join(ch for ch in str(it.get('text') or '') if ch.isalpha())
    if not it.get('sfx') and len(read) < 3:
        return None
    return (f"a sound effect{f' («{read}»)' if read else ''}: the clean has no text, a sound effect is cleaned and lettered "
            "again in the raw's style (its look, size, colour, outline and angle), never kept as drawn, the same word too")


def translatable_warning(items, ns, back=None):
    """In words, the items of `ns` (rejected, or left out of page_auto with `except`) that detect marks as text to
    translate (`translate`: a side column, a translator's note) or that are sound effects (sound_effect: the clean
    has no text, CMP3-haiku rejected SPLASH to keep it as drawn), or None: they stay as the raw has them on the page.
    `back`: how such an item comes back (else detect's unreject)."""
    ns = {int(n) for n in ns}
    # (and any lettering detect is sure of: the mask model's letters under it made it sure, Fire Punch p002's "AAAAAH! OWWWWW!" rejected and left)
    hit = [(it, it.get('translate') or sound_effect(it) or ('lettering detect is sure of' if it.get('sure') is True and not it.get('in_art') and re.search(r'[^\W\d_]|\[\?\]', str(it.get('text') or '')) else None))
           for it in items if int(it['n']) in ns]
    hit = [(it, what) for it, what in hit if what]
    if not hit:
        return None
    ids = [int(it['n']) for it, _ in hit]
    return ('; '.join(f"item {it['n']} is {what}" for it, what in hit) + ": left out, it stays as the raw has it on the page; "
            + (back or f'put it back with detect {{"unreject":{json.dumps(ids)}}} and give its text') + ' (only a line of the art, no letters, stays rejected)')


def outlined_caption(raw, it):
    """Whether an item is one line of light letters in a dark outline on the art, not a sound's nor handwriting
    (outlined_height measures their fills: H2-1's white "Excitement" in a thick black outline, tilted)."""
    if it.get('kind') == 'balloon' or it.get('sfx') or it.get('hand') or len(it.get('lines') or []) > 1:
        return False
    return per_item('outlined_caption', raw, it, lambda: outlined_height(raw, it) is not None)


def left_aligned(it):
    """Whether a system window's section starts at its part's left edge (its lines' left edges together, nearer the left side than the
    right), else whether the raw's lines (detect's OCR lines, 2 or more of unlike widths) start at one left edge: H2-3's note's
    two lines after its arrow. Lines as wide, or centred, are not. One line after a caption's icon (detect's `mark`)
    starts where the raw's starts: yeo p002's "MAYBE SOMEONE WILL NOTICE……" right after its horseshoe."""
    ls = it.get('lines') or []
    if it.get('system') and ls and it.get('box'):
        b = it['box']
        lefts = [x[0] for x in ls]
        return max(lefts) - min(lefts) <= ALIGN_NEAR * max(x[2] - x[0] for x in ls) and min(lefts) - b[0] < 0.5 * (b[2] - max(x[2] for x in ls))
    if len(ls) < 2:
        return bool(ls) and bool(it.get('mark'))
    w = max(b[2] - b[0] for b in ls)
    lefts, mids = [b[0] for b in ls], [(b[0] + b[2]) / 2 for b in ls]
    return max(lefts) - min(lefts) <= ALIGN_NEAR * w and max(mids) - min(mids) >= ALIGN_OFF * w


ALIGN_NEAR = 0.08  # the raw's lines' left edges this share of the widest apart at most: left aligned...
ALIGN_OFF = 0.2    # ... when their middles are this share apart at least (centred lines' middles meet)


def art_caption(it):
    """Whether an item is a caption on the art: lettering outlined in the other tone over the drawing, of several
    lines (Death Note p002's "…JAPAN WENT FROM…" and "DOWN TO SIXTH PLACE.", black in a white outline over the sky).
    Its font is the work's for its role (letterfit.group_font), never the library's for another form; a lone
    outlined word on the art (p001's FLAP) is a sound, not a caption."""
    h = it.get('hint') or {}
    if it.get('kind') != 'on_art' or it.get('sfx') or it.get('hand') or not (h.get('stroke') or {}).get('color'):
        return False
    return len(it.get('quads') or [ln for ln in str(it.get('text') or '').splitlines() if ln.strip()]) >= 2


def page_letter_height(items):
    """The page's balloons' letter height (detect's hints, their median), or None."""
    hs = sorted(float((x.get('hint') or {}).get('letter_height')) for x in items if x['kind'] == 'balloon' and (x.get('hint') or {}).get('letter_height'))
    return hs[len(hs) // 2] if hs else None


def boxed(raw, it):
    """Whether an item's balloon is a caption box: its light region fills its bounding box."""
    if it['kind'] != 'balloon':
        return False
    reg = item_region(raw, it)
    if reg is None:
        return False
    y0, y1, x0, x1 = P.bbox_of(reg)
    filled = reg.astype(np.uint8).copy()
    cs, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, cs, -1, 1, -1)
    return float(filled[y0:y1 + 1, x0:x1 + 1].mean()) >= 0.93


def _rgb(hexs):
    h = str(hexs or '').lstrip('#')
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] if len(h) == 6 else None


def blend_of(c, a, b, tol=30):
    """Whether colour `c` is a mix of colours `a` and `b` (15-85% of `a`), within `tol` per channel."""
    c, a, b = [np.asarray(v, np.float32) for v in (c, a, b)]
    d = a - b
    t = float(np.dot(c - b, d) / max(1.0, float(np.dot(d, d))))
    return 0.15 <= t <= 0.85 and float(np.abs(b + t * d - c).max()) <= tol


def raw_style(raw, box, ground, inside=None):
    """The letters' colours measured on the raw in `box` (raw px) against their `ground` (BGR): the ink's two main
    colours; when there are two, the one touching the ground is the outline and the one inside it the fill (yellow
    letters outlined in black); one alone is the fill (red letters on a yellow box, no outline).
    -> a hint {color, stroke: {color, width} | None} (detect's shape) or None (too few letters to say)."""
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    crop = raw[max(0, y0):min(H, y1), max(0, x0):min(W, x1)].astype(np.int16)
    if crop.size == 0:
        return None
    g = np.asarray(ground, np.int16)
    dist = np.abs(crop - g).max(2)
    ink = dist > 80
    if inside is not None:
        # (in a balloon: its letters only, not its outline)
        ink &= inside[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    if ink.sum() < 30:
        return None
    px = crop[ink]
    q = (px // 32).astype(np.int32)
    keys = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
    cnt = np.bincount(keys)
    # the bins joined into colours (a yellow's shades fall in several bins), the biggest first
    groups = []
    for k in np.argsort(cnt)[::-1][:16]:
        if cnt[k] < 0.01 * len(px):
            break
        c = np.median(px[keys == k], 0)
        gr = next((x for x in groups if np.abs(c - x[0]).max() <= 60), None)
        if gr is None:
            groups.append([c, [k]])
        else:
            gr[1].append(k)
    cols = []
    for c, ks in groups:
        sel = np.isin(keys, ks)
        if sel.sum() >= 0.12 * len(px):
            # (its more saturated half: thin letters blur into the ground, and their middle is the colour drawn)
            q_ = px[sel]
            sat = q_.max(1) - q_.min(1)
            cols.append((np.median(q_[sat >= np.median(sat)], 0), int(sel.sum())))
    cols.sort(key=lambda x: -x[1])
    if not cols:
        return None
    hexs = lambda c: '#%02x%02x%02x' % tuple(int(v) for v in c[::-1])  # (BGR -> #rrggbb)
    if len(cols) == 1:
        return {'color': hexs(cols[0][0]), 'stroke': None}
    # (a colour between two others, the fill and the ground or the fill and its outline, is their blend at a soft
    # edge, no colour of its own)
    others = lambda x: [o[0] for o in cols if o is not x] + [g]
    cols = [x for x in cols if not any(blend_of(x[0], a_, b_) for i, a_ in enumerate(others(x)) for b_ in others(x)[i + 1:])]
    if not cols:
        return None
    if len(cols) == 1:
        return {'color': hexs(cols[0][0]), 'stroke': None}
    ground_px = (dist < 40).astype(np.uint8)
    # (2 px: the soft edge between an outline and the ground is neither)
    touch = cv2.dilate(ground_px, np.ones((5, 5), np.uint8)) > 0
    parts = []
    for c, _ in cols[:2]:
        m = ink & (np.abs(crop - c).max(2) <= 45)
        parts.append((c, m, float((m & touch).sum()) / max(1, int(m.sum()))))
    (ca, ma, ea), (cb, mb, eb) = sorted(parts, key=lambda p: p[2])
    # (the fill: well inside; the outline: what meets the ground, clearly more of it)
    if ea > 0.1 or eb < max(0.1, 2 * ea):
        return {'color': hexs(cols[0][0]), 'stroke': None}
    width = ring_width(raw, box, ca, cb, g)
    if width is None:
        edge = int((ink & touch).sum())
        width = mb.sum() / max(1, edge) * 2
    return {'color': hexs(ca), 'stroke': {'color': hexs(cb), 'width': float(np.clip(round(width * 2) / 2, 1, 6))}}


RING_REACH = 7  # px past a letter's fill an outline can reach (wider is the drawing beside it)


def ring_width(img, box, fill, edge, ground, reach=RING_REACH):
    """The outline's mean width (px of `img`) around letters filled in `fill` and outlined in `edge` (BGR) on
    `ground`, in `box`: the ring (pixels nearer the outline's colour than the fill's and the ground's, within `reach`
    of a letter's fill) over the fill's perimeter. The midpoints split a scan's soft edges evenly: the outline's solid
    core alone read SBR's laugh's 2.5 px outline as 1.0 px. None when there is no fill to measure."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    p = reach // 2  # (the outline of the box's outer letters)
    c = img[max(0, y0 - p):min(H, y1 + p), max(0, x0 - p):min(W, x1 + p)].astype(np.float32)
    if c.size == 0:
        return None
    F, O, G = [np.asarray(v, np.float32) for v in (fill, edge, ground)]

    def toward(a, b):
        d = b - a
        return (c - a) @ d / max(1.0, float(d @ d))
    fm = ((toward(F, O) < 0.5) & (np.abs(c - F).max(2) < 90)).astype(np.uint8)
    n, cl, st, _ = cv2.connectedComponentsWithStats(fm, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, 4] >= 8
    fm = keep[cl].astype(np.uint8)
    cs, _ = cv2.findContours(fm, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    per = sum(cv2.arcLength(q, True) for q in cs)
    if per < 20:
        return None
    near = cv2.dilate(fm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach - 1, 2 * reach - 1))) > 0
    ring = (toward(O, G) < 0.5) & (toward(O, F) < 0.5) & near & (fm == 0)
    return float(ring.sum()) / per


HOLLOW_HOLES = 0.4  # hollow_style: the fill at least this share of the outline's ink (H1-3's white "SPLASH" 0.8 with
                    # the panel's border through its tops, H2-1's white "Excitement"s 0.47 with the hair and lines
                    # through their box; black letters' counters 0.04-0.23 on the bench pages)


def hollow_style(raw, box, ground):
    """Light letters outlined in a dark ink on a ground of their own colour ("Nyan~" white outlined in black on the
    white page: its ink is only the outline, and was set as black letters): the ink's closed holes (each letter's
    fill) as big as the ink itself or more, a black letter's counters are far smaller.
    The outline's colour is its darkest quarter's (the ink's median took the scan's antialias: f8's "Nyan~" outlined
    in #434343 grey where the raw's is black), its width the ink's (2 area / edge) as on any view, review's too.
    -> a hint {color: the fill's, stroke: {color, width}} or None."""
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    crop = raw[max(0, y0):min(H, y1), max(0, x0):min(W, x1)].astype(np.int16)
    if crop.size == 0:
        return None
    off = np.abs(crop - np.asarray(ground, np.int16)).max(2)
    ink = (off > 80).astype(np.uint8)
    if ink.sum() < 60:
        return None
    cs, hier = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return None
    filled = ink.copy()
    cv2.drawContours(filled, [c for c, h in zip(cs, hier[0]) if h[3] < 0], -1, 1, -1)
    holes = (filled > 0) & (ink == 0)
    if holes.sum() < HOLLOW_HOLES * ink.sum():
        return None
    # (hollow letters each have a hole, and their fill is their ground's; thin letters' counters are holes only in some of
    # them, Death Note's pen letters and a ring round black letters on a tone read "white outlined in black")
    if float(np.abs(np.median(crop[holes].reshape(-1, 3), 0) - np.asarray(ground, np.int16)).max()) > HOLLOW_GROUND:
        return None
    # (pieces with no hole as tall as those with one are letters with no counter: a line of the drawing through the box is none)
    outer = [(cv2.boundingRect(c)[3], hr[2] >= 0) for c, hr in zip(cs, hier[0]) if hr[3] < 0]
    holed = [h_ for h_, has in outer if has]
    mid = float(np.median(holed)) if holed else 0.0
    solid = sum(1 for h_, has in outer if not has and 0.75 * mid <= h_ <= 1.25 * mid)
    if len(holed) + solid >= HOLLOW_FEW and solid > HOLLOW_SOLID * (len(holed) + solid):
        return None
    # (hollow letters each have their hole, an I or an H too: one solid letter as tall as the holed ones is solid
    # lettering whose O, D are its counters; Fire Punch c007 p173's «OH.» set white in a black outline, p167's «I DO!»)
    if holed and len(holed) + solid < HOLLOW_FEW:
        # (a letter, not a stroke of the drawing through the box: as tall as the holed ones and on their line)
        rects = [(cv2.boundingRect(c), hr[2] >= 0) for c, hr in zip(cs, hier[0]) if hr[3] < 0]
        tops = [r[1] for r, has in rects if has]
        bots = [r[1] + r[3] for r, has in rects if has]
        t_, b_ = float(np.median(tops)), float(np.median(bots))
        lined = [r for r, has in rects if not has and abs(r[1] - t_) <= 0.15 * mid and abs(r[1] + r[3] - b_) <= 0.15 * mid]
        if lined:
            return None
    edge = sum(cv2.arcLength(c, True) for c in cs)
    width = float(np.clip(round(2.0 * ink.sum() / max(1.0, edge) * 2) / 2, 1, 8))
    hexs = lambda c: '#%02x%02x%02x' % tuple(int(v) for v in c[::-1])
    core = (ink > 0) & (off >= np.percentile(off[ink > 0], 75))
    return {'color': hexs(np.median(crop[holes].reshape(-1, 3), 0)), 'stroke': {'color': hexs(np.median(crop[core].reshape(-1, 3), 0)), 'width': width}}


HOLLOW_GROUND = 70  # hollow_style: the fill this far from the ground at most
HOLLOW_FEW, HOLLOW_SOLID = 3, 0.4  # ... of 3 letters or more (Fire Punch c007 p167 «I DO!»: I and ! solid beside D and O, black on white; 5 until then), at most this share has none (solid letters: all but A B D O P Q R, about 0.6)


RING_HOLES = 0.3  # ringed_style: the dark letters inside a light ring, at least this share of its area (q15's narration
                  # 0.35 with the hair beside it; a white letter's counters, "DEATH NOTE" on the notebook's cover, 0.2)


def ringed_style(raw, box, pad=None):
    """Dark letters in a light outline on a darker ground (q15's "DEATH NOTE… A NOTE-BOOK OF DEATH!" black in a thick
    white ring on a black panel, its "FLIP"s on a dark tone): the light ink's closed holes, dark, are the letters'
    fill, the light ink about them their outline (on the ground's colour the ink was only the ring, set as white
    letters with none). Measured on the box and a margin (the ring reaches past the letters' box), the ring's width
    its area over the mean of its inner and outer edges. -> a hint {color, stroke: {color, width}} or None."""
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    p = int(pad if pad is not None else max(6, 0.08 * min(x1 - x0, y1 - y0)))
    X0, Y0, X1, Y1 = max(0, x0 - p), max(0, y0 - p), min(W, x1 + p), min(H, y1 + p)
    crop = raw[Y0:Y1, X0:X1]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    light = (gray >= 170).astype(np.uint8)
    # (a tone's dots and the drawing's specks out)
    n, cl, st, _ = cv2.connectedComponentsWithStats(light, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, 4] >= max(40, 0.002 * light.size)
    light = keep[cl].astype(np.uint8)
    if light.sum() < 100:
        return None
    cs, hier = cv2.findContours(light, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return None
    outer = [c for c, h in zip(cs, hier[0]) if h[3] < 0]
    filled = np.zeros_like(light)
    cv2.drawContours(filled, outer, -1, 1, -1)
    holes = (filled > 0) & (light == 0) & (gray < 110)
    rest = filled == 0
    # (a ground darker than the ring about the letters, and no light ground: black letters on a white balloon have
    # the balloon for their "ring")
    if holes.sum() < RING_HOLES * light.sum() or rest.sum() < 0.1 * light.size or float(np.median(gray[rest])) > 120:
        return None
    hole8 = holes.astype(np.uint8)
    hc, _ = cv2.findContours(hole8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    inner = sum(cv2.arcLength(c, True) for c in hc)
    edge = (inner + sum(cv2.arcLength(c, True) for c in outer)) / 2
    width = float(light.sum()) / max(1.0, edge)
    if width < 1:
        return None
    hexs = lambda c: '#%02x%02x%02x' % tuple(int(v) for v in c[::-1])
    import review
    return {'color': hexs(np.median(crop[holes].reshape(-1, 3), 0)),
            'stroke': {'color': hexs(np.median(crop[light > 0].reshape(-1, 3), 0)), 'width': float(np.clip(round(width * 2) / 2, 1, 12))},
            'lean': review.lean(holes)}


def outlined_style(raw, it):
    """ringed_style for letters outlined on the art whose ring runs into a ground of its tone (Death Note p002's right
    narration, half over a white building: no ring of its own to ringed_style, and it was set with no outline beside
    the left one's): outlined_ink finds the letters, detect's hint gives the outline. -> the same hint, or None."""
    st = (it.get('hint') or {}).get('stroke') or {}
    let = outlined_ink(raw, it, letters=True)
    if let is None or not st.get('width'):
        return None
    import review
    return {'color': it['hint']['color'], 'stroke': {'color': st['color'], 'width': float(st['width'])}, 'lean': review.lean(let)}


def ringed_lean(ringed, font_file, text, h):
    """The shear (degrees) a text in a ring takes to lean like the raw's letters (ringed_style's lean, on their
    fill): lean_over."""
    if not ringed or ringed.get('lean') is None:
        return 0.0
    return lean_over(ringed['lean'], font_file, text, h)


def lean_over(target, font_file, text, h):
    """The shear (degrees) a text takes to lean `target` degrees over its font's drawing `text` at `h` px, both by
    review's measure; 0 within sfxfit.LEAN_ADD."""
    import sfxfit
    own = font_lean(font_file, text, h)
    if own is None:
        return 0.0
    d = float(target) - own
    return float(np.clip(d, -sfxfit.LEAN_MAX, sfxfit.LEAN_MAX)) if abs(d) >= sfxfit.LEAN_ADD else 0.0


def font_lean(font_file, text, h):
    """The lean (degrees, review's measure) of a font drawing `text` at `h` px, or None (no text, no font)."""
    import review
    from PIL import Image, ImageDraw, ImageFont
    if not str(text or '').strip():
        return None
    try:
        f = ImageFont.truetype(font_file, max(8, int(round(h))))
    except Exception:  # noqa: BLE001
        return None
    words = ' '.join(text.split())[:40]
    w = int(f.getlength(words)) + 4 * int(h)
    im = Image.new('L', (w, int(3 * h)), 0)
    ImageDraw.Draw(im).text((2 * h, h // 2), words, fill=255, font=f)
    return float(review.lean(np.asarray(im) > 127) or 0.0)


PANEL_CLEAR = 6  # raw px left between a ringed text's outline and its panel's border


def panel_room(raw, it, area, outline=0.0):
    """The room display letters on the art get across: the panel around them, clear of its border by their outline
    and PANEL_CLEAR (q15's "DEATH NOTE… UN CUADERNO DE LA MUERTE!": the block of "A NOTE-BOOK" a little bigger set
    "CUADERNO" at 80% of the raw's size; the layout keeps the block like the raw's). -> the area, as it was without
    a panel."""
    import agent
    tb = it['text_box']
    pn = agent.find_panel(raw, (tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2)
    if not pn:
        return area
    m = PANEL_CLEAR + float(outline or 0)
    b = pn['box']
    got = [int(round(b[0] + m)), max(area[1], int(round(b[1] + m))), int(round(b[2] - m)), min(area[3], int(round(b[3] - m)))]
    if got[3] <= got[1]:
        return area
    # (and short of the drawing the raw's letters keep clear of: "CUADERNO" across the panel ran over the boy's eye)
    # (no narrower than the raw's letters, which may cross a little of it)
    solid = art_solid(raw, it, got)
    cut = False
    if solid is not None:
        cols = np.nonzero(solid.any(0))[0] + got[0]
        right, left = cols[cols >= tb[2]], cols[cols <= tb[0]]
        if len(right) and right.min() - m < got[2]:
            got[2], cut = max(int(round(tb[2])), int(right.min() - m)), True
        if len(left) and left.max() + m > got[0]:
            got[0], cut = min(int(round(tb[0])), int(left.max() + m)), True
    return got if cut or got[2] - got[0] > area[2] - area[0] else area


def line_share(text, font_file, size, width, hscale=100, outline=0.0):
    """The share of `size` (raw px) at which the widest line of `text`, narrowed to `hscale` % and outlined
    `outline` px, keeps within `width` raw px: 1.0 when it does at `size`."""
    from PIL import ImageFont
    try:
        f = ImageFont.truetype(P.font_file(font_file), max(4, int(round(size))))
    except Exception:  # noqa: BLE001
        return 1.0
    # (its letters' ink, as the view shows them: an italic's advances ran 13% wider than q15's "CUADERNO" drawn)
    ink = lambda x: (lambda b: b[2] - b[0])(f.getbbox(drawn(x)) or (0, 0, 0, 0)) if x.strip() else 0
    w = max(ink(x) for x in (text or ' ').split('\n')) * size / max(4, int(round(size))) * hscale / 100
    return float(min(1.0, (width - 2 * outline) / max(1.0, w)))


UNTOUCHED_PX = 0.02  # a line whose box the clean changed this little has no clean
UNDER_SHARE = 0.34  # this share of an item's lines with nothing of the clean on them: the raw's letters are all still there


def lines_untouched(rawv, clean, tb, lines, X0, Y0, k):
    """The share of an item's lines (their boxes, else its letters' box, raw px) with no clean on them: their pixels the
    same as the raw's but for a line's UNTOUCHED_PX, where the raw has letters at all. Pixels, not letters found:
    on a see-through ground what looks like a letter is often the drawing, kept on purpose. `rawv`, `clean`: the item's crop at (X0, Y0), k px per raw px."""
    same = np.abs(clean.astype(np.int16) - rawv.astype(np.int16)).max(2) <= 6
    g = cv2.cvtColor(rawv, cv2.COLOR_BGR2GRAY)
    still = seen = 0
    for b in lines if lines and len(lines) >= 2 else [tb]:
        x0, y0, x1, y1 = [max(0, int(round(v * k))) for v in b[:4]]
        sl_ = (slice(max(0, y0 - Y0), max(0, y1 - Y0)), slice(max(0, x0 - X0), max(0, x1 - X0)))
        if same[sl_].size == 0 or int(g[sl_].max()) - int(g[sl_].min()) < 60:
            continue
        seen += 1
        still += 1 - float(same[sl_].mean()) < UNTOUCHED_PX
    return round(still / seen, 3) if seen else 0.0


def letters_intact(rawv, clean, it, k=1.0):
    """Whether the clean view still shows item `it`'s letters as the raw does (nothing took them, or it waits for Manga LaMa)."""
    H, W = rawv.shape[:2]
    tb = [float(v) for v in it['text_box']]
    x0, y0, x1, y1 = max(0, int(tb[0] * k)), max(0, int(tb[1] * k)), min(W, int(tb[2] * k) + 1), min(H, int(tb[3] * k) + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    return lines_untouched(rawv[y0:y1, x0:x1], clean[y0:y1, x0:x1], tb, it.get('lines'), x0, y0, k) >= UNDER_SHARE


LETTERS_OUT_ITEM, LETTERS_OUT_CROP = {}, {}  # (letters_out's, for this job's process: its page's raw doesn't change in it)


def letters_out(view, raw1, items, k=1.0):
    """`view` (px: k per raw px) with the raw's letters of `items` taken out: the ground lettering measures a text on, the
    same whether its balloon was cleaned or not. Never saved, never on the page; no AI: on a plain ground its colour, else
    a quick fill from around the letters. -> the picture."""
    out = view.copy()
    H, W = view.shape[:2]
    H1, W1 = raw1.shape[:2]
    rawk = zlib.crc32(raw1)
    for it in items:
        tb = [float(v) for v in it['text_box']]
        lh = float((it.get('hint') or {}).get('letter_height') or (tb[3] - tb[1]))
        grow = np.ones((int(2 * k) * 2 + 1,) * 2, np.uint8)
        # (a page's lettering asks for this after each text: what the raw says of an item, and a crop that hasn't changed, once)
        known = LETTERS_OUT_ITEM.get((rawk, it.get('n'), tuple(tb)))
        if known is None:
            ins = balloon_inside(raw1, it) if it['kind'] == 'balloon' else None
            flat = plain_ground(raw1, tb) or (it['kind'] == 'balloon' and balloon_plain(raw1, tb, it.get('balloon_box')))
            known = LETTERS_OUT_ITEM[(rawk, it.get('n'), tuple(tb))] = (ins, flat, *item_ground(raw1, it))
        ins, flat, g0, spread = known
        # (only around its letters' lines: an outline or a drawing in the item's box stays)
        for b in (it.get('lines') if len(it.get('lines') or []) >= 2 else None) or [tb]:
            a0, b0, a1, b1 = [int(v) for v in pad([float(v) for v in b[:4]], 0.0, max(3, int(0.2 * lh)), W1, H1)]
            x0, y0, x1, y1 = int(a0 * k), int(b0 * k), min(W, int(a1 * k)), min(H, int(b1 * k))
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            crop = out[y0:y1, x0:x1]
            inside = None if ins is None else cv2.resize(ins[b0:b1, a0:a1].astype(np.uint8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST) > 0
            if flat:
                # (every pixel off the ground: the letters and their antialiasing)
                m = np.abs(crop.astype(np.int16) - np.asarray(g0, np.int16)).max(2) > max(20, spread + 10)
                m = cv2.dilate(m.astype(np.uint8), grow) > 0
                if inside is not None:
                    m &= inside
                crop[m] = np.asarray(g0, np.uint8)
                continue
            seen = (rawk, it.get('n'), a0, b0, a1, b1, k, zlib.crc32(crop.tobytes()))
            done = LETTERS_OUT_CROP.get(seen)
            if done is None:
                m = P.lettering_mask(crop, np.ones(crop.shape[:2], np.uint8), max(1, int(round(k)))) > 0
                if inside is not None:
                    m &= inside
                m = cv2.dilate(m.astype(np.uint8), grow)
                done = LETTERS_OUT_CROP[seen] = cv2.inpaint(crop, m, 3, cv2.INPAINT_TELEA) if m.any() else crop.copy()
            out[y0:y1, x0:x1] = done
    return out


def over_ground(ink, ground):
    """A language's texts alone (BGRA at any size, the group shown over nothing) composed on `ground`. -> BGR."""
    H, W = ground.shape[:2]
    if ink.shape[:2] != (H, W):
        # (the texts' box only, at the ink's scale, taken to the ground's: premultiplied, as the whole page was)
        h_, w_ = ink.shape[:2]
        ys, xs = np.nonzero(ink[:, :, 3])
        out = ground.copy()
        if not len(xs):
            return out
        fy, fx = H / h_, W / w_
        g = int(np.ceil(max(1 / fx, 1 / fy))) + 1
        iy0, iy1, ix0, ix1 = max(0, ys.min() - g), min(h_, ys.max() + 1 + g), max(0, xs.min() - g), min(w_, xs.max() + 1 + g)
        y0, y1 = int(np.floor(iy0 * fy)), min(H, int(np.ceil(iy1 * fy)))
        x0, x1 = int(np.floor(ix0 * fx)), min(W, int(np.ceil(ix1 * fx)))
        # (the crop's edges on the ink's px that land on whole ground px: its ends taken from the whole page's grid)
        iy0, iy1, ix0, ix1 = y0 / fy, y1 / fy, x0 / fx, x1 / fx
        k = ink[int(np.floor(iy0)):int(np.ceil(iy1)), int(np.floor(ix0)):int(np.ceil(ix1))]
        a = k[:, :, 3:4].astype(np.float32) / 255.0
        pre = cv2.resize(k[:, :, :3].astype(np.float32) * a, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        a = cv2.resize(a, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        a = a[:, :, None] if a.ndim == 2 else a
        out[y0:y1, x0:x1] = np.clip(pre + ground[y0:y1, x0:x1].astype(np.float32) * (1 - a), 0, 255).astype(np.uint8)
        return out
    out = ground.copy()
    # (only where the texts draw: the whole page in float took 1.3 s a review, Fire Punch c007 p177)
    ys, xs = np.nonzero(ink[:, :, 3])
    if not len(xs):
        return out
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    k = ink[y0:y1, x0:x1]
    a = k[:, :, 3:4].astype(np.float32) / 255.0
    out[y0:y1, x0:x1] = np.clip(k[:, :, :3].astype(np.float32) * a + ground[y0:y1, x0:x1].astype(np.float32) * (1 - a), 0, 255).astype(np.uint8)
    return out


def ink_width(pg_, lang, bounds, pad=30):
    """The width (raw px) of what a text draws on the `lang` view around its bounds (raw px), its outline with it:
    where the view differs from the clean page's. 0 when nothing does."""
    H, W = pg_.raw.shape[:2]
    x0, y0, x1, y1 = max(0, int(bounds[0]) - pad), max(0, int(bounds[1]) - pad), min(W, int(bounds[2]) + pad), min(H, int(bounds[3]) + pad)
    if x1 <= x0 or y1 <= y0:
        return 0
    clean = pg_.ground_gray()
    lv = cv2.cvtColor(pg_.type_box(lang, (x0, y0, x1, y1)), cv2.COLOR_BGR2GRAY)
    cols = np.nonzero((np.abs(lv.astype(np.int16) - clean[y0:y1, x0:x1]) > 40).sum(0) >= 2)[0]
    return int(cols[-1] - cols[0] + 1) if len(cols) else 0


ART_SOLID = 31  # raw px across a light part of the drawing on a dark panel keeps (a face; not a lock of hair)


def art_solid(raw, it, box):
    """The drawing's solid parts in `box` (raw px) around an item on the art: away from its ground (item_ground) and
    ART_SOLID across or more (a face drawn light on a black panel; the hair's thin lines are not), the raw's letters'
    boxes left out. -> a bool mask of the box, or None when there are none."""
    import letterfit
    x0, y0, x1, y1 = [int(v) for v in box]
    if x1 <= x0 or y1 <= y0:
        return None
    ground, spread = item_ground(raw, it, None)
    d = (np.abs(raw[y0:y1, x0:x1].astype(np.int16) - np.asarray(ground, np.int16)).max(2) > max(80, spread + 25)).astype(np.uint8)
    for b in letterfit.letter_boxes(it) + [[int(round(v)) for v in it['text_box']]]:
        d[max(0, b[1] - 4 - y0):max(0, b[3] + 4 - y0), max(0, b[0] - 4 - x0):max(0, b[2] + 4 - x0)] = 0
    d = cv2.morphologyEx(d, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ART_SOLID, ART_SOLID))) > 0
    return d if d.any() else None


OUTLINE_AA = 0.5  # raw px a stroke shows thinner than set (its inner edge antialiased over the fill: 2.5 measured 2.0)


def sfx_outline(raw, it):
    """A sound effect's light letters outlined in a dark ink, with a light halo past it, on a ground of another grey
    (hints.outlined_letters: q12's white "Tap"s in a 2 px #464646 outline and a white halo on a dark screentone):
    -> {color: their fill, stroke: {size, color, halo?: {size, color}}} or None."""
    got = hints.outlined_letters(raw, it['text_box'])
    if not got:
        return None
    p, _, rgb = got
    each = p.get('each') or []
    if not each or float(np.median([e['level'] for e in each])) < 200 or not p.get('width'):
        return None
    hexs = lambda c: '#%02x%02x%02x' % tuple(int(round(v)) for v in c)
    # (the outline's colour: detect's hint's, else the ring's darkest tenth: a 2 px line on a scan reads as the
    # ground's grey at its middle, #464646 for a black one)
    px = rgb[p['ring']]
    lum = px @ np.array([0.299, 0.587, 0.114])
    ring = ((it.get('hint') or {}).get('stroke') or {}).get('color') or hexs(np.median(px[lum <= np.percentile(lum, 10)], 0))
    fill = np.median(rgb[p['fill'] > 0], 0)
    w = float(p['width'])
    st = {'size': outline_size(w), 'color': ring}
    if sum(1 for e in each if e['halo']) * 2 > len(each):
        st['halo'] = {'size': round(max(1.0, 0.6 * w), 1), 'color': hexs(fill)}
    return {'color': hexs(fill), 'stroke': st}


def outline_size(width):
    """The stroke size (raw px) that shows an outline `width` wide as hollow_style measures it."""
    return round(float(width) + OUTLINE_AA, 1)


def item_style(hint, ground_rgb):
    """The raw's letter colour and outline for add_text when they can be trusted (detect's hints misread some):
    a fill that stands out from the ground and is a colour (red on yellow), or light on a dark ground; an outline
    only when it differs from both the fill and the ground (a white "outline" on a white balloon is none). Black
    letters keep the work's own black. -> {color?, stroke?}."""
    out = {}
    if not hint:
        return out
    g = [float(v) for v in ground_rgb]

    def far(a, b):
        return max(abs(float(x) - float(y)) for x, y in zip(a, b))

    def luma(c):
        return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
    col = _rgb(hint.get('color'))
    st = hint.get('stroke') or None
    sc = _rgb(st.get('color')) if st else None
    if sc and float(st.get('width') or st.get('size') or 0) >= 1 and far(sc, g) >= 60 and (col is None or far(sc, col) >= 150):
        out['stroke'] = {'size': round(float(st.get('width') or st.get('size')), 1), 'color': st['color']}
    if col and far(col, g) >= 110 and (max(col) - min(col) >= 55 or (luma(col) > 200 and luma(g) < 90) or 'stroke' in out):
        out['color'] = '#%02x%02x%02x' % tuple(col)
    return out


SOFT = '\u00ad'  # a token's end where its word may be broken with a hyphen (a syllable's: shown only at a line's end)
VOWELS, STRONG = set('aeiouáéíóúü'), set('aeoáéíóú')
# (two consonants that start a syllable together, "TRES", "PLAN"; ch, ll, rr are one)
ONSETS = {'bl', 'br', 'cl', 'cr', 'dr', 'fl', 'fr', 'gl', 'gr', 'kl', 'kr', 'pl', 'pr', 'tr', 'tl'}


HYPHEN_KEEP = 4  # letters a word keeps on each side of a hyphen
HYPHEN_RAW = 3   # ... where the raw breaks a word itself («BROTH- / ER!»: «¡HER- / MANO!»)


def syllable_cuts(word, keep=None):
    """Where a Spanish word may be broken with a hyphen at the end of a line, between its syllables ("TODOS…" ->
    [2]: "TO-" / "DOS…"): V-CV, VC-CV, two consonants that start a syllable together kept ("O-TRO"), ch ll rr one,
    vowels side by side never apart, even in hiatus (the RAE's: "TENÍ- / AMOS" reads badly); at least two letters on each side (no "A-" nor
    "-O"), its marks ("¡", "…!") never alone. `keep`: the letters each side keeps at least (HYPHEN_KEEP: what we break;
    fewer: what is a cut at a syllable at all). -> indices into `word`."""
    keep = keep or HYPHEN_KEEP
    m = re.match(r'^([^\w]*)([^\W\d_]+)([^\w]*)$', word)
    # (a shout that breaks nowhere else: its last syllable keeps a letter less, its marks make the line as long,
    # "¡TRAS- / TEA!!" in H2-1's small balloon of two lines, set on one at 70% of the raw's size)
    tail = keep - 1 if m and re.search(r'[!?]', m.group(3)) else keep
    if not m or len(m.group(2)) < keep + tail:
        return []
    lead, core = len(m.group(1)), m.group(2).lower()
    # the word in units: a vowel, or a consonant (ch, ll, rr as one)
    units, i = [], 0
    while i < len(core):
        u = core[i:i + 2] if core[i:i + 2] in ('ch', 'll', 'rr') else core[i]
        units.append((i, u))
        i += len(u)
    vow = [u in VOWELS for _, u in units]
    cuts = []
    k = 0
    while k < len(units):
        if not vow[k]:
            k += 1
            continue
        j = k
        while j + 1 < len(units) and vow[j + 1]:
            j += 1
        c = j + 1
        while c < len(units) and not vow[c]:
            c += 1
        if c >= len(units):
            break
        cons = [u for _, u in units[j + 1:c]]
        n = len(cons)
        at = j + 1 if n <= 1 else (j + 1 if n == 2 and ''.join(cons) in ONSETS else
                                   j + 2 if n == 2 or (n == 3 and ''.join(cons[1:]) in ONSETS) else j + 3)
        cuts.append(units[at][0])
        k = c
    L = len(core)
    # (never 3 letters or fewer alone on a line: "CUA- / DERNO", "MUER- / TE!" read badly)
    got = [x for x in sorted(set(cuts)) if keep <= x <= L - keep]
    return [lead + x for x in (got or [x for x in sorted(set(cuts)) if keep <= x <= L - tail])]


def tokens(text, dots=False, syllables=False):
    """A text's words for line breaking, a compound's parts apart ("FARIS-CHAN?" -> "FARIS-", "CHAN?"): a letterer
    breaks a line at its own hyphen, as the raw does; with `dots` (the raw's last line its dots alone, "RIGHT / …")
    the last word's trailing ellipsis apart too ("CIERTO…" -> "CIERTO", "…"); with `syllables` (the raw breaks a word
    with a hyphen, "EVERY- / ONE…") a word's syllables apart too, each but its last ending in SOFT ("TO\u00ad",
    "DOS…"). -> (tokens, glue: whether each goes on its token before with no space when on the same line)."""
    out, glue = [], []
    # (a text with a compound of its own, "Faris-chan": the raw's hyphen is that compound's, no word broken else)
    keep = HYPHEN_RAW if syllables == 'raw' else None
    syllables = syllables and not re.search(r'[^\W\d_]{2}-[^\W\d_]', text)
    for w in text.split():
        # (a leading ellipsis its own token, glued: «...» over «¡HER-» / «MANO!» like the raw's «...» / «BROTH-» / «ER!»)
        lead = re.match(r'^(…|\.\.\.)(?=[^\s.…])', w)
        if lead:
            out.append(lead.group(1)); glue.append(False)
            w = w[len(lead.group(1)):]
        parts = [p for p in re.split(r'(?<=[^\W\d_]{2}-)(?=[^\W\d_])', w) if p]
        for k, p in enumerate(parts):
            cuts = syllable_cuts(p, keep) if syllables else []
            for q, (a, b) in enumerate(zip([0] + cuts, cuts + [len(p)])):
                out.append(p[a:b] + (SOFT if b < len(p) else ''))
                glue.append(k > 0 or q > 0 or bool(lead and k == 0 and q == 0))
    m = re.match(r'^(.*\w[^.…]*)(…|\.\.\.)$', out[-1]) if dots and out else None
    if m:
        out[-1:] = [m.group(1), m.group(2)]
        glue.append(True)
    return out, glue


def join_line(words, glue, i, j):
    """Tokens i..j as a line: a syllable's SOFT a hyphen at the line's end, nothing inside it."""
    s = ''.join((w if (k == i or glue[k]) else ' ' + w) for k, w in enumerate(words[i:j], i))
    return (s[:-1] + '-' if s.endswith(SOFT) else s).replace(SOFT, '')


def drawn(token):
    """A token as drawn when it ends a line (its SOFT a hyphen): what its width is measured on."""
    return token.replace(SOFT, '-')


SYLLABLE = 0.3  # pick_lines' cost for a word broken between its syllables (the raw broke one with a hyphen)


BOX_ROOM = 0.94  # of a box's width, pick_lines' room for a line in it
BLOCKY = 0.3     # pick_lines' cost for 3 lines or more whose first or last is as wide as the widest middle one
DIP = 0.4        # pick_lines' cost for each middle line shorter than both its neighbours («CAFÉ PARA / TOGATA / TAMBIÉN»)
DIAMOND = 0.35   # how much shorter pick_lines wants a balloon's first and last lines than its middle ones: a letterer's
                 # lozenge (short-long-long-short), never a block of lines all as wide, which reads as set left or
                 # justified (the owner on Fire Punch c010 p026: «TOGATA, / ¿POR QUÉ / ESTÁS / DESNUDA?» in a tall oval)


def pick_lines(words, widths, space, pitch, w, h, n_raw=1, shape='oval', rooms=None, glue=None, block=None, like=None):
    """The text's words broken into lines as a letterer would in a balloon `w` x `h` (raw px; `pitch` a line's
    height, `widths` each word's): every line within the balloon's room at its row (an ellipse's, or the whole width
    for a box; `rooms(n)`: each row's room for n lines measured on the balloon itself, or None when n don't fit),
    the block shaped like the balloon (short-long-short in an oval, as its rooms), no short word alone on a line.
    The block like the raw's: `block` (the raw's letters' width and height, raw px) its widest line and its height
    as close to the raw's as the words let (not a thin column where the raw is wide), else as many lines as the raw
    had (`n_raw`). `glue`: tokens that go on the one before with no space (a compound's part after its hyphen: a
    break there is allowed). `like`: the raw's line structure (raw_lines): its breaks after a comma or an ellipsis,
    its short last word alone (its number of lines: the block's height, as the raw's). -> the lines, or None."""
    N = len(words)
    if not N:
        return None
    glue = glue or [False] * N
    best = None
    for n in range(1, N + 1):
        if n * pitch > h * 1.02:
            break
        rows = [(k + 0.5 - n / 2) * pitch for k in range(n)]
        u = [abs(k + 0.5 - n / 2) / (n / 2) for k in range(n)]
        if rooms is not None:
            room = rooms(n)
            if not room or min(room) <= 0:
                continue
            # (the balloon's rooms, drawn in to a lozenge: a tall oval's rows are all about as wide)
            prof = [r / max(room) * (1 - DIAMOND * x ** 1.5) for r, x in zip(room, u)]
        elif shape == 'box':
            room = [BOX_ROOM * w] * n
            prof = [1.0] * n
        else:
            # (the row's farthest edge from the middle: the line's corners stay inside the ellipse)
            room = [0.94 * w * float(np.sqrt(max(0.0, 1 - ((abs(y) + pitch / 2) / (h / 2)) ** 2))) for y in rows]
            prof = [1 - 0.45 * x ** 1.5 for x in u]
        total = sum(widths) + space * sum(1 for g in glue[1:] if not g) - space * (n - 1)
        tg = [max(1.0, total / n * p / (sum(prof) / n)) for p in prof]
        dp = np.full((n + 1, N + 1), np.inf); dp[0, 0] = 0; back = {}
        for k in range(1, n + 1):
            for j in range(1, N + 1):
                lw = 0.0
                for i in range(j - 1, -1, -1):
                    lw += widths[i] + (space if i < j - 1 and not glue[i + 1] else 0.0)
                    if lw > room[k - 1]:
                        break
                    if dp[k - 1, i] == np.inf:
                        continue
                    if words[j - 1].endswith(SOFT) and i > 0 and words[i - 1].endswith(SOFT) and all(glue[x] for x in range(i + 1, j)):
                        # (a word broken twice, "AGRA- / DECI- / MIENTO": one hyphen a word at most)
                        continue
                    lone =n > 1 and j - i == 1 and len(words[i]) <= 3 and not (like and (like['tag'] or like.get('dots')) and j == N) \
                        and not words[i].endswith(SOFT) and not glue[i] and not (like and like.get('lead_dots') and i == 0 and set(words[0]) <= set('.…'))
                    # (a break at a compound's hyphen: allowed, a little less good than between words; between a
                    # word's syllables, less good still)
                    at_hyphen = j < N and glue[j]
                    c = dp[k - 1, i] + ((tg[k - 1] - lw) / tg[k - 1]) ** 2 + (0.6 if lone else 0) \
                        + ((SYLLABLE if words[j - 1].endswith(SOFT) else 0.1) if at_hyphen else 0)
                    if like:
                        c += unlike_line(words, glue, i, j, N, like)
                    if c < dp[k, j]:
                        dp[k, j] = c; back[k, j] = i
        if dp[n, N] == np.inf:
            continue
        lines, j = [], N
        for k in range(n, 0, -1):
            i = back[k, j]; lines.insert(0, (i, j)); j = i
        if block and block[0] > 0 and block[1] > 0:
            # (the block's width and height against the raw's: a longer translation takes some of each)
            wide = max(sum(widths[i:j]) + space * sum(1 for x in range(i + 1, j) if not glue[x]) for i, j in lines)
            cost = dp[n, N] / n + 1.0 * abs(np.log(wide / block[0])) + 0.6 * abs(np.log(n * pitch / block[1]))
        else:
            cost = dp[n, N] / n + 0.25 * abs(n - max(1, n_raw))
        got = [join_line(words, glue, i, j) for i, j in lines]
        if n >= 3 and rooms is not None:
            # (no block: in a balloon a middle line is the widest, the first and last shorter, else it reads as set left)
            lw_ = [sum(widths[i:j]) + space * sum(1 for x in range(i + 1, j) if not glue[x]) for i, j in lines]
            if max(lw_[0], lw_[-1]) >= 0.92 * max(lw_[1:-1]):
                cost += BLOCKY
            # (a line shorter than both its neighbours: the edges zigzag, no lozenge)
            cost += DIP * sum(1 for k_ in range(1, n - 1) if lw_[k_] < 0.92 * lw_[k_ - 1] and lw_[k_] < 0.92 * lw_[k_ + 1])
        # (what review would call unlike the raw's lines, its own test: a layout it passes when the room has one)
        cost += UNLIKE * len(unlike_lines(got, like))
        if best is None or cost < best[0]:
            best = (cost, got)
    return best[1] if best else None


ONE_LINE_LEAST = 0.8  # of the raw's size, the least a one-line raw's text in a box is set at on one line, before it is broken


def one_line(text, font_path, size, area):
    """The biggest share of `size` (raw px), 1 down to ONE_LINE_LEAST, `text` fits on one line in the box `area`
    (raw px) at, or None: H2b-5's "QUIZÁ ALGUIEN SE DÉ CUENTA......" in its one-line caption was set on two."""
    from PIL import ImageFont
    k = 1.0
    while k >= ONE_LINE_LEAST - 1e-6:
        sz = size * k
        try:
            f = ImageFont.truetype(P.font_file(font_path), max(4, int(round(sz))))
        except Exception:  # noqa: BLE001
            return None
        # (as pick_lines measures a line: a little wider than drawn, in a box's room)
        if f.getlength(text) * 1.06 * sz / max(4, int(round(sz))) <= BOX_ROOM * (area[2] - area[0]) and sz * 1.2 <= area[3] - area[1]:
            return k
        k = round(k - 0.05, 2)
    return None


def broken_text(text, font_path, size, area, n_raw, shape, leading=1.15, least=0.7, block=None, like=None, rooms_of=None, syllables=False, or_none=False):
    """`text` with its line breaks chosen by pick_lines in `area` (raw px), at `size` (raw px) or, when no break
    fits there, the biggest size down to `least` of it where one does (a word was cut with a hyphen, "MALDI-CIÓN",
    when the layout found no room for it). `rooms_of(pitch, size)`: the rooms measured on the balloon's drawn shape
    (letterfit.rooms_on), tried first at `size` (a planned room is stricter than the drawn letters: where it holds
    none, the shapes below, and settle's CHECK on the view breaks the lines to the drawn shape when they reach the
    outline); `syllables`: a long word broken between its Spanish syllables when its words whole fit no size down to
    letterfit.hyphen_floor of `size`. -> (text, size: None when kept at `size`); the text as given when it has its own breaks
    or nothing fits (`or_none`: None when nothing fits). A box's text the raw set on one line (`n_raw` 1) stays one line down
    to ONE_LINE_LEAST of `size` before it is broken."""
    if '\n' in text:
        return text, None
    if n_raw == 1 and shape == 'box' and not rooms_of:
        k = one_line(text, font_path, size, area)
        if k:
            return text, (None if k == 1.0 else round(size * k, 1))
    if like and like.get('hyphen'):
        # (the raw's hyphen copied only when no layout fits without it: a word broken is a letterer's last resort)
        got = broken_text(text, font_path, size, area, n_raw, shape, leading, least, block, dict(like, hyphen=False), rooms_of,
                          syllables=syllables, or_none=True)
        if got:
            return got
    elif syllables:
        # (a word broken at a syllable, "AGRADECI- / MIENTO", before the whole text is set smaller than about the raw's)
        import letterfit
        # (a whole word on its line is a layout too: "PATÉTICO." fitted at 0.8 and was cut all the same)
        got = broken_text(text, font_path, size, area, n_raw, shape, leading, min(max(least, letterfit.HYPHEN_BEFORE), letterfit.hyphen_floor(text)), block, like, rooms_of, or_none=True)
        if got:
            return got
    from PIL import ImageFont
    words, glue = tokens(text, dots=bool(like and like.get('dots')), syllables=bool(syllables or (like and like.get('hyphen'))))
    lone, stop = [], None
    # (the drawn shape when there is one; an oval; a balloon that is no oval, a box with a face in it, as a box)
    for shp in (['drawn'] if rooms_of else []) + list(dict.fromkeys([shape, 'box'])):
        k = 1.0
        while k >= (1.0 if shp == 'drawn' else least) - 1e-6:
            sz = size * k
            try:
                f = ImageFont.truetype(P.font_file(font_path), max(4, int(round(sz))))
            except Exception:  # noqa: BLE001
                return text, None
            # (a little wider than drawn: the faux bold and the outline the work may add; PIL's size is whole px)
            r = sz / max(4, int(round(sz)))
            ws = [f.getlength(drawn(x)) * 1.06 * r for x in words]
            if shp == 'drawn':
                # (no line past the drawn outline: a cut balloon narrows where the art comes in)
                got = pick_lines(words, ws, f.getlength(' ') * r, sz * leading, area[2] - area[0], 10 ** 6, n_raw, 'box',
                                 rooms=rooms_of(sz * leading, sz), glue=glue, block=block, like=like)
            else:
                got = pick_lines(words, ws, f.getlength(' ') * r, sz * leading, area[2] - area[0], area[3] - area[1], n_raw, shp, glue=glue, block=block, like=like)
            if got and shp == 'drawn':
                if not lone_word(got[:-1] if like and like['tag'] else got):
                    return '\n'.join(got), None
            elif got:
                one = ('\n'.join(got), (None if k == 1.0 else round(sz, 1)))
                # (a short word alone on a line: a size or two smaller without one is better; the last, alone as the raw's)
                if not lone_word(got[:-1] if like and like['tag'] else got):
                    return one
                lone.append((abs(len(got) - n_raw), -k, one))
                if stop is None:
                    stop = k - 0.1
                elif k <= stop + 1e-6:
                    break
            k = round(k - 0.05, 2)
        if lone:
            # (every try a size or two down keeps a short word alone: the one with about the raw's number of lines,
            # the bigger of those; yeo p001's 11-line caption took 14 lines at the raw's size, 12 at 90% of it)
            return min(lone, key=lambda x: x[:2])[2]
    return None if or_none else (text, None)


SHORT_IN = (0.9, 0.6)  # the share of a short word's box (width, height) its letters fill, its corners kept inside
SHORT_LEAST = 0.6      # ... shrunk to this share of its size at most


SFX_ROOM = 1.1  # a sound effect's word on the art: room this much over its width at the raw's size


def sfx_room(it, area, text, font, size, hscale=100, raw=None):
    """The room of a sound effect's one word on the art: as wide as the word draws at the raw's size (`size`, its
    font narrowed to `hscale` %), SFX_ROOM over, from where the raw's word starts (word_axis on `raw`; else about the
    raw's middle), never narrower than `area` (QP2's dn p001 "FLAP" over the raw's "FLIP", its A wider than the I,
    fitted into the raw's 86 px and set at 70% of its 66 px letters). -> the area."""
    from PIL import ImageFont
    try:
        w = ImageFont.truetype(font, max(8, int(round(size)))).getlength(text.strip()) * hscale / 100 * SFX_ROOM
    except Exception:  # noqa: BLE001
        return area
    if w <= area[2] - area[0]:
        return area
    ax = word_axis(raw, it['text_box']) if raw is not None else None
    if ax:
        # (Fire Punch p010's ¡FRUF!, longer than "SWF", centred on it ran past the panel's left edge and was shrunk to 60%)
        return [int(round(ax[0][0])), area[1], int(round(ax[0][0] + w)), area[3]]
    cx = (area[0] + area[2]) / 2
    return [int(round(cx - w / 2)), area[1], int(round(cx + w / 2)), area[3]]


def short_fit(inside, cx, cy, w, h, angle, skew=0.0):
    """The share of its size a short word w x h raw px about (cx, cy), turned `angle` and leaned `skew` degrees,
    takes for its letters' box (SHORT_IN of it) to lie inside its balloon (`inside`); 1 when it does."""
    H, W = inside.shape[:2]
    a, t = np.radians(angle), np.tan(np.radians(skew))

    def holds(k):
        hw, hh = k * w * SHORT_IN[0] / 2, k * h * SHORT_IN[1] / 2
        for dx, dy in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh), (0, -hh), (0, hh)):
            dx -= t * dy
            x, y = cx + dx * np.cos(a) - dy * np.sin(a), cy + dx * np.sin(a) + dy * np.cos(a)
            if not (0 <= int(x) < W and 0 <= int(y) < H and inside[int(y), int(x)]):
                return False
        return True
    k = 1.0
    while k > SHORT_LEAST and not holds(k):
        k = round(k - 0.04, 2)
    return k


def stacked(text):
    """Whether a text is letters one under the other ("H / A / A")."""
    ls = [x.strip() for x in str(text or '').split('\n')]
    return len(ls) >= 2 and max(len(x) for x in ls) <= 3


def short_word(text):
    """A text of one short word ("H…", "EH…", "¡NO!"): set as one line, not laid out."""
    return '\n' not in text and len(text.split()) == 1 and len(text.strip('¡!¿?.,…')) <= 3


COLUMN_TALL = 5.0   # letters on the art in one block this many times taller than wide: a column, one letter under the other
COLUMN_PITCH = (0.5, 2.0)  # ... its letters' pitch (its height over the letters it holds) this share of its width


def column_lines(text):
    """A text stacked one letter under the other, evenly as the raw's (a space no line: "Menú 1 ● FIN" set an empty
    line before the "●" and FIN, a gap the raw's "Menu.1●END" has not, and its letters crowded); a stop or a comma
    beside the letter before it, as the raw's "u." has it: on a line of its own, the dot over the "1" read "i")."""
    out = []
    # (an ellipsis a line of its own, as the raw's "…" under its letters: "HAAH..." gave "H..." on its last line)
    for ch in ''.join(text.replace('...', '…').split()):
        if ch in '.,:;' and out:
            out[-1] += ch
        else:
            out.append(ch)
    return out


def side_column(it, text):
    """Whether an item is letters stacked one under the other on the art (a chapter's "Menu.1●END" down the page's
    margin): one block far taller than wide, its letters about as tall as it is wide. The layout set it as one line
    across the art, small; the agent's text stacked by hand ran off the page."""
    if it['kind'] == 'balloon' or len(it.get('quads') or []) > 1 or (it.get('hint') or {}).get('vertical'):
        return False
    x0, y0, x1, y1 = [float(v) for v in it['text_box']]
    w, h = x1 - x0, y1 - y0
    k = len(''.join((it.get('text') or text).split()))
    return w >= 8 and h >= COLUMN_TALL * w and k >= 3 and COLUMN_PITCH[0] * w <= h / k <= COLUMN_PITCH[1] * w


STACK_TALL = 2.5  # a line of letters this many times taller than wide, its letters about as tall as it is wide: one letter under the other


def raw_columns(it):
    """The raw's columns of letters one under the other, a glyph a line, or None: a side column's block (side_column), or each line
    detect read far taller than wide with its letters about as tall as the line is wide (Fire Punch p012's "WHAT?" down a thin balloon,
    p002's "AAAAAH!" and "OWWWWW!" side by side on the art). Letters of a Latin alphabet only: another script's lines run down by
    nature. -> [box per column, in reading order]."""
    if not it.get('text_box'):
        return None
    if side_column(it, ''):
        return [[float(v) for v in it['text_box']]]
    ls = it.get('lines') or []
    words = [w for w in str(it.get('text') or '').split('\n') if w.strip()]
    if len(ls) == 1 and len(words) == 1 and re.search(r'(\.{2,}|…)$', words[0].strip()):
        # (one column: its marks read in the ink past the OCR's line (detect's read_marks) are in it too: Fire Punch p002's
        # "HAAH..." read on "HAAH" alone was 7 glyphs on 4 letters' length, too close for a column, and lettered across, small)
        tb = [float(v) for v in it['text_box']]
        ls = [[ls[0][0], min(float(ls[0][1]), tb[1]), ls[0][2], max(float(ls[0][3]), tb[3])]]
    # (a line turned on its side reads tall too: its letters lie across it)
    if not ls or len(words) != len(ls) or len(it.get('quads') or []) > len(ls) or (it.get('hint') or {}).get('vertical') or abs(float((it.get('hint') or {}).get('angle') or 0)) > 60:
        return None
    for b, w in zip(ls, words):
        k = len(''.join(w.split()))
        bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
        # (digits too: a column misread, Fire Punch p003's "HELLOOO!" read "1000773")
        if P.UNREAD in w or P.CJK.search(w) or not re.search(r'[A-Za-z0-9]', w) or k < 2 or bw < 8 or bh < STACK_TALL * bw \
                or not COLUMN_PITCH[0] * bw <= bh / k <= COLUMN_PITCH[1] * bw:
            return None
    return [[float(v) for v in b] for b in ls]


def column_parts(text, n):
    """A text for `n` columns: its lines when it has n of them; else split after its ¡…! ¿…? and …; else its words in n parts. -> [text]."""
    if n <= 1:
        return [''.join(text.split('\n')) if stacked(text) else text]
    ls = [x for x in text.split('\n') if x.strip()]
    if len(ls) == n:
        return ls
    flat = ' '.join(text.split())
    cut = [x for x in re.split(r'(?<=[!?…])\s+', flat) if x]
    if len(cut) == n:
        return cut
    ws = flat.split()
    k = -(-len(ws) // n)
    parts = [' '.join(ws[i:i + k]) for i in range(0, len(ws), k)]
    return parts + [''] * (n - len(parts))


def column_span(it, col, text, raw_word, H):
    """The height a column's stack takes: each letter at the raw's pitch (its column over its letters), within its balloon or the page (`H`). -> raw px."""
    room = it.get('box') if it['kind'] == 'balloon' and it.get('box') else [0, 0, 0, H]
    return min((col[3] - col[1]) * len(column_lines(text)) / max(1, len(column_lines(raw_word))), 0.94 * (room[3] - room[1]))


def stacked_like_raw(it, text, e):
    """The columns a text is stacked in like the raw's (raw_columns), or None: the guion's own breaks win unless they are letters
    one under the other already, a box asked is the agent's layout. -> [box per column]."""
    if e.get('box'):
        return None
    cols = raw_columns(it)
    if not cols:
        return None
    if '\n' in text.strip() and not stacked(text) and len([x for x in text.split('\n') if x.strip()]) != len(cols):
        return None
    return cols


def raw_dot(raw, box):
    """The diameter (raw px) of the round solid mark in a side column's raw (its "●"), or None: the biggest of its
    ink's pieces about as tall as wide that fills most of its square."""
    x0, y0, x1, y1 = [int(round(float(v))) for v in box]
    g = cv2.cvtColor(raw[max(0, y0):y1, max(0, x0):x1], cv2.COLOR_BGR2GRAY)
    if g.size == 0:
        return None
    ink = (g < min(160, cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    round_ = [max(st[i, 2], st[i, 3]) for i in range(1, n) if min(st[i, 2], st[i, 3]) >= 0.8 * max(st[i, 2], st[i, 3])
              and st[i, 4] >= 0.65 * st[i, 2] * st[i, 3] and st[i, 2] >= 0.4 * (x1 - x0)]
    return float(max(round_)) if round_ else None


def dots_only(text):
    """Whether a text is punctuation dots only ("……", "...", "・・・"): a silence the raw draws as dots."""
    t = ''.join(str(text).split())
    return bool(t) and all(c in '.…・·' for c in t)


SQUARE_DOT = 0.9  # a dot's ink this much of its box or more: a square (Meatloaf Sketched 2 1.0; round dots 0.73-0.8)


def square_dots(font):
    """Whether a font draws its period as a square (a sketch font's "." and "…"): a silence of dots in it is a row of
    squares. Unknown font or no period: False."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        f = ImageFont.truetype(P.font_file(font), 200)
    except Exception:  # noqa: BLE001
        return False
    im = Image.new('L', (300, 300), 0)
    ImageDraw.Draw(im).text((50, 20), '.', 255, font=f)
    n, _, st, _ = cv2.connectedComponentsWithStats((np.asarray(im) > 127).astype(np.uint8))
    ps = [st[i] for i in range(1, n) if st[i, 4] >= 20]
    return len(ps) == 1 and ps[0][4] >= SQUARE_DOT * ps[0][2] * ps[0][3]


def raw_dots(raw, it):
    """The raw's dots in an item (a silent balloon's "……"): {n, d (their diameter, raw px), vertical (they run
    down), box (raw px)}, or None: its ink's round pieces about as big as each other, two at least."""
    x0, y0, x1, y1 = [int(round(float(v))) for v in pad(it['text_box'], 0.15, 4, raw.shape[1], raw.shape[0])]
    g = cv2.cvtColor(raw[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    if g.size == 0:
        return None
    ink = (g < min(160, cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(ink, connectivity=8)
    # (a piece the crop cuts is the balloon's outline, not a dot)
    inner = [i for i in range(1, n) if st[i, 0] > 0 and st[i, 1] > 0 and st[i, 0] + st[i, 2] < g.shape[1] and st[i, 1] + st[i, 3] < g.shape[0]]
    ps = [i for i in inner if st[i, 4] >= 6 and min(st[i, 2], st[i, 3]) >= 0.6 * max(st[i, 2], st[i, 3])
          and st[i, 4] >= 0.5 * st[i, 2] * st[i, 3]]
    if len(ps) < 2:
        return None
    d = float(np.median([max(st[i, 2], st[i, 3]) for i in ps]))
    ps = [i for i in ps if 0.5 * d <= max(st[i, 2], st[i, 3]) <= 2 * d]
    if len(ps) < 2 or len(ps) < 0.8 * len(inner):
        return None  # (other ink there: letters, not dots alone)
    xs, ys = [cen[i][0] for i in ps], [cen[i][1] for i in ps]
    box = [x0 + min(st[i, 0] for i in ps), y0 + min(st[i, 1] for i in ps),
           x0 + max(st[i, 0] + st[i, 2] for i in ps), y0 + max(st[i, 1] + st[i, 3] for i in ps)]
    # (their rows, and their colour: SBR's grey dots were set black, two rows as one)
    dark = np.isin(cv2.connectedComponents(ink, connectivity=8)[1], ps)
    c = np.median(raw[y0:y1, x0:x1][dark & (g <= np.percentile(g[dark], 40))].reshape(-1, 3), 0)
    tops = sorted(ys)
    rows = 1 + sum(1 for a_, b_ in zip(tops, tops[1:]) if b_ - a_ > 1.5 * d)
    return {'n': len(ps), 'd': d, 'vertical': bool(np.ptp(ys) > np.ptp(xs)), 'box': [float(v) for v in box], 'rows': rows, 'color': '#%02x%02x%02x' % tuple(int(v) for v in c[::-1])}


def dots_item(pg_, lang, it, text, ff, st, dots):
    """A silence of dots set like the raw's (raw_dots): as many dots, as big, down the balloon when the raw's run down,
    over the raw's dots (CMP2: "……" set as 3 dots of size 7 across, invisible, where the raw has 6 down). -> (layer
    id, name, size)."""
    g, _ = outline_box(ff, '.')
    size = round(dots['d'] / max(1e-3, (g[3] - g[1]) / 100), 1)
    lines = ['.'] * dots['n'] if dots['vertical'] else text.split('\n') if '\n' in text else [text]
    if not dots['vertical'] and len(lines) == 1 and dots.get('rows', 1) > 1:
        lines = ['.' * (dots['n'] // dots['rows'])] * dots['rows']
    x0, y0, x1, y1 = dots['box']
    lid, name = pg_.point_text(lang, '\n'.join(lines), ff, size, dots.get('color') or st.get('color') or '#000000', int(it['n']), st.get('stroke'), box=it['text_box'])

    def info():
        inf = pg_.c.run('type.info', layer=lid) or {}
        return inf, [v / pg_.s for v in inf.get('bounds') or [0, 0, 0, 0]]
    inf, b = info()
    if len(lines) > 1:
        # (the dots' pitch the raw's span: its first row's top to its last one's bottom)
        size_pt = float((((inf.get('runs') or [{}])[0] or {}).get('style') or {}).get('size_pt') or size * pg_.s / (inf.get('pxPerPt') or 1.0))
        pitch = (y1 - y0 - dots['d']) / (len(lines) - 1)
        pg_.c.run('type.setStyle', layer=lid, leading=round(size_pt * pitch / size, 2))
        inf, b = info()
    dx, dy = (x0 + x1 - b[0] - b[2]) / 2, (y0 + y1 - b[1] - b[3]) / 2
    pg_.c.run('type.edit', layer=lid, move=[dx * pg_.s, dy * pg_.s])
    return lid, name, size


def outline_box(font, ch):
    """A glyph's ink box from its outline, per 100 px of size, y down from the ascent as PIL's getbbox, and the ascent
    (PIL's own box of Champagne & Limousines' "●" was 60 px tall for the 46 its outline and Capishot draw). -> (box, ascent)."""
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.ttLib import TTFont
    f = TTFont(P.font_file(font), fontNumber=0, lazy=True)
    k, asc = 100 / f['head'].unitsPerEm, f['hhea'].ascent
    gs = f.getGlyphSet()
    pen = BoundsPen(gs)
    gs[f.getBestCmap()[ord(ch)]].draw(pen)
    x0, y0, x1, y1 = pen.bounds or (0, 0, 0, 0)
    return (x0 * k, (asc - y1) * k, x1 * k, (asc - y0) * k), asc * k


def column_item(pg_, lang, it, text, ff, st, size=None, span=None):
    """A side column's text set like the raw's (side_column): its letters stacked, each as wide as the column lets
    and as tall as its pitch (or `size`, asked), the stack from the top of the raw's block to its bottom, on the
    block's middle and never nearer the page's edge than the raw's letters (CMP3-haiku's N 3 px from it). A mark its font lacks (the raw's "●") is drawn in a font that has it, as big as the raw's
    (raw_dot), not swapped for a small "•". `span`: the stack's height when not the block's (a translation of more letters than the raw's, each at the raw's pitch). -> (layer id, name, size)."""
    from PIL import ImageFont
    import agent
    import fontpick
    x0, y0, x1, y1 = [float(v) for v in it['text_box']]
    w, h = x1 - x0, float(span or y1 - y0)
    # (each mark the font lacks: a font that has it, else the font's own stand-in)
    other = {}
    for ch in P.missing_glyphs(ff, text):
        alt = P.covered_font(pg_.project, ff, ch, log=lambda *a: None)
        if alt != ff and not P.missing_glyphs(alt, ch):
            other[ch] = alt
        else:
            text = text.replace(ch, P.stand_in_marks(ff, ch))
    lines = column_lines(text)
    f = ImageFont.truetype(P.font_file(ff), 100)
    # (its widest letter, a stop beside one hanging out as the raw's does)
    wide = max([(f.getbbox(ch[0])[2] - f.getbbox(ch[0])[0]) / 100 for ch in lines if ch and ch[0] not in other] or [0.6])
    pitch = h / len(lines)
    size = round(float(size) if size else min(w / wide, 0.9 * pitch / fontpick.cap_ratio(P.font_file(ff))), 1)
    lid, name = pg_.point_text(lang, '\n'.join(lines), ff, size, st.get('color') or '#000000', int(it['n']), st.get('stroke'), box=it['text_box'])

    def info():
        inf = pg_.c.run('type.info', layer=lid) or {}
        return inf, [v / pg_.s for v in inf.get('bounds') or [0, 0, 0, 0]]
    inf, b = info()
    size_pt = float((((inf.get('runs') or [{}])[0] or {}).get('style') or {}).get('size_pt') or size * pg_.s / (inf.get('pxPerPt') or 1.0))
    if other:
        dot = raw_dot(pg_.raw, it['text_box'])
        runs, shifts, flat = [], [], '\n'.join(lines)
        for k, ch in enumerate(flat):
            if ch in other:
                fam, sty = agent.served_font(other[ch])
                g, asc = outline_box(other[ch], ch)
                # (as tall as the raw's round mark, its ink's height: a font's "●" box may run wider than its ink;
                # without one, as wide as the letters)
                d = dot or wide * size
                k_ = d / max(1e-3, (g[3] - g[1]) / 100 * size)
                runs.append({'start': k, 'end': k + 1, 'font': fam, 'fontStyle': sty, 'size': round(size_pt * k_, 2)})
                # (its middle on the letters' middle, as the raw's sits between them: on the baseline it rose into
                # the letter over it)
                up = fontpick.cap_ratio(P.font_file(ff)) * size / 2 - (asc - (g[1] + g[3]) / 2) / 100 * size * k_
                shifts.append((k, round(up * size_pt / size, 2)))
        pg_.c.run('type.edit', layer=lid, runs=runs)
        for k, up in shifts:
            if abs(up) >= 0.1:
                pg_.c.run('type.nudge', layer=lid, range=[k, k + 1], baselineShift=up)
        inf, b = info()
    if len(lines) > 1:
        # (the lines' pitch that spans the raw's block: its first letter's top to its last letter's bottom)
        pg_.c.run('type.setStyle', layer=lid, leading=round(size_pt * pitch / size, 2))
        inf, b = info()
        g = (b[3] - b[1]) - (len(lines) - 1) * pitch
        if b[3] > b[1] and abs((b[3] - b[1]) - h) > 1.5 and h > g > 0:
            pg_.c.run('type.setStyle', layer=lid, leading=round(size_pt * (h - g) / (len(lines) - 1) / size, 2))
            inf, b = info()
    dx, dy = (x0 + x1 - b[0] - b[2]) / 2, (y0 + y1 - b[1] - b[3]) / 2
    # (as far from the page's edges as the raw's letters, up to half a letter)
    keep = lambda lo, hi: max(2.0, min(lo, hi, 0.5 * size))
    dx, dy = on_page(dx, b, pg_.W, 0, keep(x0, pg_.W - x1)), on_page(dy, b, pg_.H, 1, keep(y0, pg_.H - y1))
    pg_.c.run('type.edit', layer=lid, move=[dx * pg_.s, dy * pg_.s])
    return lid, name, size


PAUSE = (',', ';', '…', '...')
QUOTES = '"“”«»„'


def raw_lines(it):
    """The raw's line structure for an item, from detect's OCR lines (its text, a line each): {n: its lines, pause:
    it breaks after its commas and ellipses ("IN FARIS, / NYA?"), tag: its last line a short word alone ("NYA?",
    "ALL!"), dots: its last line its dots alone ("RIGHT / …")}, or None (no lines read). One line read in a letters'
    box reaching well below it: a line of dots the OCR left unread (f6's "RIGHT" over its "…")."""
    ls = [l.strip() for l in str(it.get('text') or '').split('\n') if l.strip()]
    n = len(it.get('lines') or []) or len(ls)
    if n == 1 and ls and it.get('lines') and it.get('text_box'):
        b_, tb = it['lines'][0], it['text_box']
        if tb[3] - b_[3] >= 0.6 * (b_[3] - b_[1]):
            return {'n': 2, 'pause': False, 'tag': False, 'dots': True}
    if not ls or n < 2:
        return None
    if len(ls) != n:
        return {'n': n, 'pause': False, 'tag': False}
    pause = any(l.endswith(PAUSE) for l in ls[:-1])
    tag = len(ls[-1].split()) == 1 and 0 < len(ls[-1].strip('¡!¿?.,…~-')) <= 4
    # (a word broken with a hyphen at a line's end, "EVERY- / ONE…": a translation's word may be broken so too)
    hy = any(re.search(r'[^\W\d_]{2}-$', l) and re.match(r'^[^\W\d_]', b) for l, b in zip(ls, ls[1:]))
    # (a quoted title whole on one of its lines, "Cola from / "One Scout Prevails"": the translation's kept whole too)
    qs = [sum(l.count(q) for q in QUOTES) for l in ls]
    quoted = max(qs) >= 2 and all(q % 2 == 0 for q in qs)
    return {'n': n, 'pause': pause, 'tag': tag, **({'dots': True} if set(ls[-1]) <= set('.…· ') else {}), **({'hyphen': True} if hy else {}),
            **({'lead_dots': True} if set(ls[0]) <= set('.…· ') else {}),
            **({'quoted': True} if quoted else {})}


LINES_OFF = 2  # lines more or fewer than the raw's (as the OCR read them), when the raw has 4 or more: review's "lines"
UNLIKE = 1.0   # pick_lines' cost for each way review would call a layout's lines unlike the raw's (unlike_lines)


def most_lines(words):
    """The most lines a text's words take with no short word (3 letters or less) alone on one: "¡NO ME ATRAPASTE!"
    is one line, not "¡NO / ME / ATRAPASTE!"; two short words together are a line ("VOY A")."""
    short = [len(w.strip('¡!¿?.,…~-')) <= 3 for w in words]
    best = [0] + [-1] * len(words)
    for i in range(1, len(words) + 1):
        for j in range(i):
            if best[j] >= 0 and (i - j > 1 or not short[j]):
                best[i] = max(best[i], best[j] + 1)
    return max(1, best[-1])


LONE_RULE = re.compile(r'palabra corta sola|short word alone|palavra curta sozinha', re.I)


def avoids_lone_word(project):
    """Whether the work's rules (rules.yaml typeo) say to avoid a short word alone on a line (SBR's: "Evitar una
    palabra corta sola en una línea")."""
    ty = (P.rules(project) or {}).get('typeo') or []
    return any(LONE_RULE.search(str(x)) for x in (ty if isinstance(ty, list) else [ty]))


def unlike_lines(lines, like, lone=False):
    """How a text's lines are unlike the raw's line structure (raw_lines), as review says it: commas or ellipses
    inside lines (two or more; one, "JAJA, ES", may be the best the words allow) where the raw breaks after its own,
    the raw's last short word ("NYA?") alone and the text's last word not, a quoted title broken where the raw keeps
    its own whole, LINES_OFF lines more or fewer (than the raw's, or than the text's words when it has fewer). With `lone`
    (the work's rules avoid a short word alone on a line) never more lines than the words take without one: the
    raw's 9 lines for "¡NO ME ATRAPASTE! ¡JUSTO CUANDO TE QUITÉ EL DINERO!" left "¡NO / ME" and "TE", "EL" alone.
    -> [what differs]."""
    lines = [l.strip() for l in lines if l.strip()]
    if not like or not lines:
        return []
    out = []
    if like['pause']:
        mid = [w for l in lines for w in l.split()[:-1] if w.endswith(PAUSE)]
        if len(mid) >= 2:
            out.append(f'"{mid[0]}", "{mid[1]}" inside lines where the raw breaks after its commas and ellipses')
    if like['tag'] and len(lines) > 1 and len(lines[-1].split()) > 1 and len(lines[-1].split()[-1].strip('¡!¿?.,…~-')) <= 6:
        out.append(f'"{lines[-1].split()[-1]}" not alone on the last line as the raw\'s last word')
    if like.get('quoted'):
        cut = [l for k, l in enumerate(lines[:-1]) if in_quotes(lines[:k + 1])]
        if cut:
            out.append(f'a quoted title broken after "{cut[0].split()[-1]}" where the raw keeps its own whole on one line')
    words = ' '.join(lines).split()
    # (never more lines than the text has words: q12's "¡No puedo arrastrarlos a esto, nya!" was asked the raw's 8)
    want = min(like['n'], max(len(lines), most_lines(words))) if lone else min(like['n'], len(words))
    # (the raw's lines more than the words: about a word a line, one fewer from five words up; q8's "¡HASTA LUEGO, /
    # KYOUMA!" for the raw's 4 is too few)
    off = len(lines) < want - (1 if want >= 5 else 0) if want < like['n'] and not lone else abs(len(lines) - want) >= LINES_OFF
    if like['n'] >= 4 and off:
        out.append(f'{len(lines)} lines where the raw has {like["n"]}' + ('' if want >= like['n'] else f' (its words take {want} with no short word alone)'
                                                                          if lone else f' (its {want} words take {want} at most)'))
    return out


def unlike_line(words, glue, i, j, N, like):
    """How unlike the raw's line structure (raw_lines) a line of words[i:j] is, for pick_lines: a comma or an
    ellipsis inside it where the raw breaks after its own, the text's last words together where the raw sets its
    last short word alone, a break inside a quoted title the raw keeps whole."""
    c = 0.0
    if like['pause']:
        c += 0.5 * sum(1 for x in range(i, j - 1) if words[x].endswith(PAUSE) and not glue[x + 1])
    if like['tag'] and j == N and j - i > 1:
        c += 0.6
    if like.get('dots') and j == N and j - i > 1 and set(words[-1]) <= set('.…'):
        # (the raw's dots on their own last line)
        c += 0.6
    if like.get('lead_dots') and i == 0 and j - i > 1 and set(words[0]) <= set('.…'):
        # (the raw's dots on their own first line, «...» over «BROTH-»)
        c += 0.6
    if like.get('quoted') and j < N and in_quotes(words[:j]):
        # (a break inside a quoted title the raw keeps whole: only when no layout fits it whole)
        c += QUOTE_BREAK
    return c


QUOTE_BREAK = 5.0  # pick_lines' cost of a break inside a quoted title the raw keeps whole on one line


def in_quotes(words):
    """Whether a quote opened in `words` is still open after them ("de", '"One' -> True)."""
    return sum(w.count(q) for w in words for q in QUOTES) % 2 == 1


def lone_word(lines):
    """Whether a line of several holds a short word (3 letters or less) alone (a word's part broken with a hyphen,
    "TO-" over "DOS…", is none)."""
    return len(lines) > 1 and any(len(l.split()) == 1 and len(l.strip('¡!¿?.,…')) <= 3 and not l.rstrip().endswith('-')
                                  and not (k and lines[k - 1].rstrip().endswith('-')) for k, l in enumerate(lines))


def turned_corners(bounds, angle=0.0):
    """The corners of a text turned by `angle` (degrees) whose bounds (raw px, level) are `bounds`: its own box's,
    not its bounds' (a "Clac" turned 16° filled its bounds' corners with nothing). -> [(x, y)] x 4."""
    x0, y0, x1, y1 = [float(v) for v in bounds]
    t = np.radians(float(angle or 0))
    c, s = abs(np.cos(t)), abs(np.sin(t))
    W, H = x1 - x0, y1 - y0
    if abs(angle or 0) < 1 or c * c - s * s < 0.2:
        return [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
    w, h = max(0.0, (W * c - H * s) / (c * c - s * s)), max(0.0, (H * c - W * s) / (c * c - s * s))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ct, st = np.cos(t), np.sin(t)
    return [(cx + dx * ct - dy * st, cy + dx * st + dy * ct) for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (-w / 2, h / 2), (w / 2, h / 2))]


def frame_keep(raw, bounds, own, size):
    """Whether lettering on the art (`bounds`, its outline with it; raw px) comes nearer its panel's border than the
    raw's own letters there (`own`, their box) do, side by side: as near as the raw's, no nearer than PANEL_CLEAR,
    and never kept further than its letters' `size` (a raw in the panel's middle asks no more). H2c-4's
    "ESPERANZA" in an 8 px gap to the frame where the raw's "COUNTRY" keeps 43. -> (its gap, the raw's, the move
    (dx, dy) that keeps it) or None."""
    import agent
    x0, y0, x1, y1 = bounds
    pn = agent.find_panel(raw, (x0 + x1) / 2, (y0 + y1) / 2)
    if not pn:
        return None
    b = pn['box']
    need = [max(PANEL_CLEAR, min(float(size), g)) for g in (own[0] - b[0], own[1] - b[1], b[2] - own[2], b[3] - own[3])]
    gap = [x0 - b[0], y0 - b[1], b[2] - x1, b[3] - y1]
    worst = min(range(4), key=lambda i: gap[i] - need[i])
    if gap[worst] >= need[worst] - 1:
        return None
    # (both sides short, wider than the room: the middle between them)
    dx = (max(0.0, need[0] - gap[0]) - max(0.0, need[2] - gap[2])) / (2 if gap[0] < need[0] and gap[2] < need[2] else 1)
    dy = (max(0.0, need[1] - gap[1]) - max(0.0, need[3] - gap[3])) / (2 if gap[1] < need[1] and gap[3] < need[3] else 1)
    return round(gap[worst]), round(need[worst]), (round(dx), round(dy))


def panel_cross(raw, bounds, own=None, angle=0.0):
    """Whether a text's bounds (raw px; turned by `angle`, its own box's corners) reach out of the panel around its
    middle further than the raw's own lettering there (`own`, its box: a raw that letters up to the border is
    followed): the panel's box, or None."""
    import agent
    x0, y0, x1, y1 = bounds
    pn = agent.find_panel(raw, (x0 + x1) / 2, (y0 + y1) / 2)
    if not pn:
        return None
    poly = np.array(pn['polygon'], np.float32).reshape(-1, 2)

    def worst(b, a=0.0):
        return min(cv2.pointPolygonTest(poly, (float(x), float(y)), True) for x, y in turned_corners(b, a))
    w = worst(bounds, angle)
    if w >= -2 or (own is not None and w >= worst(own) - 3):
        return None
    return pn['box']


def lines_overlap(rects, least=1.0):
    """Pairs of consecutive lines (document rectangles, top to bottom) whose ink overlaps: [(k, k + 1)]."""
    rs = sorted(rects, key=lambda r: r[1])
    return [(k, k + 1) for k in range(len(rs) - 1) if rs[k + 1][1] < rs[k][3] - least]


UNITS = ("size: the font's size, raw px (what edit_text and add_text take); letter_height: its capitals' height, raw "
         "px, what the raw's letters measure (letter_height = size x the font's capital ratio, about 0.75-0.9)")


FILL_CHROMA = 80  # fill_height: a fill this far between its channels (max - min) is coloured, not black, white or grey


def fill_height(raw, box, hint):
    """(raw: BGR) The height (raw px) of coloured letters outlined in black (detect's hint: a saturated colour and a stroke):
    the median of the rows of their fill's colour in `box`, line by line; None for other letters or too few rows."""
    col, stroke = hint.get('color'), hint.get('stroke')
    if not col or not stroke or len(str(col)) != 7:
        return None
    bgr = np.array([int(col[i:i + 2], 16) for i in (5, 3, 1)], float)
    if bgr.max() - bgr.min() < FILL_CHROMA:
        return None
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    c = np.asarray(raw[max(0, y0):max(0, y1), max(0, x0):max(0, x1), :3], float)
    if not c.size:
        return None
    m = np.abs(c - bgr).max(axis=2) < 60
    rows = np.concatenate([(m.sum(1) > 2), [False]])
    runs, s = [], None
    for i, v in enumerate(rows):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append(i - s)
            s = None
    runs = [r for r in runs if r >= 4]
    return float(np.median(runs)) if runs else None


SHADOW_MIN = 1.0  # raw px: fill_shadow's outline this much wider on one side than the other is a shadow cast that way


def fill_shadow(raw, box, color, ink):
    """(raw: BGR) Coloured letters (fill `color`) outlined in `ink` with a shadow of the ink offset to one side (SBR's
    yellow "YOU'D BE DEAD NOW!": a 2 px black outline, 3 and 5 px on its right and bottom): from the fill's edges, the
    ink's runs to the ground each way (a run ending on another letter's fill is the gap between them, not counted).
    -> {outline: the thin sides' width, distance, angle (Photoshop's: the light's, the shadow falls away from it),
    color} (raw px, degrees) or None (an even outline, too few edges, a black or grey fill)."""
    def bgr(h):
        return np.array([int(h[i:i + 2], 16) for i in (5, 3, 1)], float)
    if not color or not ink or len(str(color)) != 7 or len(str(ink)) != 7:
        return None
    f, k = bgr(color), bgr(ink)
    if f.max() - f.min() < FILL_CHROMA:
        return None
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    c = np.asarray(raw[max(0, y0):max(0, y1), max(0, x0):max(0, x1), :3], float)
    if not c.size:
        return None
    fill, dark = np.abs(c - f).max(axis=2) < 60, np.abs(c - k).max(axis=2) < 70
    H, W = fill.shape
    ys, xs = np.nonzero(fill)
    med = {}
    for name, dy, dx in (('r', 0, 1), ('l', 0, -1), ('d', 1, 0), ('u', -1, 0)):
        out = []
        for y, x in zip(ys, xs):
            ny, nx, n = y + dy, x + dx, 0
            if not (0 <= ny < H and 0 <= nx < W) or fill[ny, nx]:
                continue
            while 0 <= ny < H and 0 <= nx < W and dark[ny, nx]:
                ny, nx, n = ny + dy, nx + dx, n + 1
            if n and 0 <= ny < H and 0 <= nx < W and not fill[ny, nx]:
                out.append(n)
        if len(out) < 15:
            return None
        med[name] = float(np.median(out))
    dx, dy = med['r'] - med['l'], med['d'] - med['u']
    d = float(np.hypot(dx, dy))
    if d < SHADOW_MIN:
        return None
    return {'outline': min(med.values()), 'distance': round(d, 1), 'angle': round(float(np.degrees(np.arctan2(dy, -dx)))),
            'color': '#%02x%02x%02x' % tuple(int(v) for v in np.median(c[dark], 0)[::-1])}


def outlined_height(raw, it):
    """The height of a one-line item's light letters in a dark outline (their fills' tall letters, sfxfit's measure),
    turned level by the hint's angle: raw px, or None when its letters are not outlined."""
    import sfxfit
    try:
        got = sfxfit.raw_stroke(raw, it['text_box'], float((it.get('hint') or {}).get('angle') or 0))
    except Exception:  # noqa: BLE001
        return None
    return round(float(got[0]['h']), 1) if got and got[1] else None


SOUND_PART, SOUND_FILL, SOUND_LEVEL = 0.5, 0.85, 10.0  # a level sound's letters measured under this share of its box's height: this share of it


def climbs(m, lh):
    """Whether a sound's letters (a mask) run up or down a slope: three or more letters of its letters' height `lh` whose middles spread
    two letters or more both across and down (a lone big letter read in parts is none). -> bool."""
    n, _, st, cen = cv2.connectedComponentsWithStats((np.asarray(m) > 0).astype(np.uint8), connectivity=8)
    # (letters: about its letters' height and not thin, a hatching's strokes beside a big letter are none)
    mid = [cen[i] for i in range(1, n) if 0.6 * lh <= st[i, cv2.CC_STAT_HEIGHT] <= 1.6 * lh and st[i, cv2.CC_STAT_WIDTH] >= 0.35 * st[i, cv2.CC_STAT_HEIGHT]]
    if len(mid) < 3:
        return False
    xs, ys = [c[0] for c in mid], [c[1] for c in mid]
    return max(xs) - min(xs) >= 2 * lh and max(ys) - min(ys) >= 2 * lh


def sound_height(raw, it, log=lambda *a: None):
    """A sound's letter height on the raw (raw px) as lettering aims it and review judges it: its letters measured, detect's hint where the measure
    read a part of them. -> px or None."""
    lh = float((it.get('hint') or {}).get('letter_height') or 0) or None
    # (a SFX's tall letters measured on the raw: detect's hint read 82 px on a "Nyan~" of 49, outlined in white)
    import sfxfit
    try:
        got = sfxfit.measure(raw, it)
    except Exception as ex:  # noqa: BLE001
        log(f'sfx measure: {ex}')
        got = None
    if got:
        # (its letters' median, like the raw's ink: the measure's tall letters' height read a big first letter)
        lh = round(got['letters_h'], 1) if not lh or abs(lh - got['stroke']['h']) > 0.3 * got['stroke']['h'] else min(lh, round(got['letters_h'], 1))
    tbh = float(it['text_box'][3] - it['text_box'][1])
    h0 = float((it.get('hint') or {}).get('letter_height') or 0)
    # (a word up a slope fills a tall box with small letters: Fire Punch p019's VROOOM, 55 px letters in a 305 px box, set at 222)
    if lh and len(it.get('lines') or []) <= 1 and lh < SOUND_PART * tbh and not (got and climbs(got['mask'], got['letters_h'])):
        # (a measure that read a part of the letters: Fire Punch p010's white "BOP" outlined on the hair, 19 px read on its 50 px letters, set as a
        # tiny ¡PAF!; detect's height when it fills the box like letters, else a level word's letters fill most of their box)
        if SOUND_PART * tbh <= h0 <= tbh:
            lh = h0
        elif abs(float((it.get('hint') or {}).get('angle') or 0)) < SOUND_LEVEL:
            lh = round(SOUND_FILL * tbh, 1)
    return lh


def raw_height(pg_, it, role, inside, ground, spread):
    """The raw's letter height for an item (its capitals, raw px) and whether it is sure: detect's hint, a SFX's
    letters measured on the raw, the rows of a balloon's letters. -> (height or None, sure)."""
    lh = float((it.get('hint') or {}).get('letter_height') or 0) or None
    if it.get('hand'):
        # (handwriting at an angle: its capitals measured on its longest line turned level; the hint, on the block's
        # upright box, read 158 px on 40 px letters)
        import letterfit
        m = letterfit.hand_measure(pg_.raw, it)
        if m and m[0].get('cap'):
            return round(float(m[0]['cap']), 1), True
    if it.get('sfx') or role == 'sound':
        lh = sound_height(pg_.raw, it, pg_.log)
    elif it['kind'] != 'balloon' and len(it.get('lines') or []) <= 1:
        # (a caption's light letters in a dark outline on the art, H1-1's "Excitement" under a わい: the hint read the
        # whole outlined word, 54 px on 25 px letters, and the word was set at half the raw's width; their fills
        # measured, turned level by the hint's angle)
        # (black letters with no outline of their own are none: the holes of c6 p007's "TOP" read as its fills, 30 px on 50)
        got = outlined_height(pg_.raw, it) if (it.get('hint') or {}).get('color') != '#000000' or (it.get('hint') or {}).get('stroke') else None
        if got and (not lh or got < 0.8 * lh):
            return got, True
    read = hints.line_capitals(pg_.raw, it) if not (it.get('sfx') or role == 'sound') else None
    if read:
        return read
    # (no line to read, or none that reads: the rows in its box and the hint; a hint far too big gives way to the rows,
    # 22-46 px read on 10 px pants, and it is sure only when the two agree)
    seen = ink_height(pg_.raw, it['text_box'], ground, spread, inside) if inside is not None and not it.get('lines') else None
    sure = False
    if not seen and lh and not it.get('sfx') and it['kind'] != 'balloon':
        # (coloured letters outlined in black, read by detect as lettering on the art: SBR's yellow "YOU'D BE DEAD
        # NOW!" in a white balloon; their fill's rows measured, the hint sure when they agree)
        got = fill_height(pg_.raw, it['text_box'], (it.get('hint') or {}))
        sure = bool(got and abs(got - lh) <= 0.3 * got)
    if seen:
        if not lh or seen < 0.7 * lh:
            lh, sure = seen, bool(lh)
        elif lh < 0.5 * seen:
            # (a hint far too small, q15's 5 px on "IT…"'s 30 px capitals: set at 6 px in its balloon; the rows' height
            # aimed at, not sure enough to call a text small)
            lh = seen
        elif abs(lh - seen) <= 0.3 * seen:
            sure = True
            # (the hint reads small heavy letters short: 11 px on SBR's 12 px capitals, whose rows run 13 with their
            # soft rims; taken up to the rows less a rim, at most a few %: a "!" over the capitals is no capital)
            lh = max(lh, min(seen - 1.0, INK_OVER_HINT * lh))
            if seen - lh > max(3.0, 0.2 * seen):
                # (short by far more than a rim: the hint read the strokes' middle of heavy marker letters, facil p002's
                # "I DON'T MIND." 30 px on 41 px capitals, set small and light ("NO ME IMPORTA." regular by the raw's heavy))
                lh = seen - 1.0
    return (round(lh, 1) if lh else None), sure


def asked(v, role):
    """A page-level letter_height or size (a number, or {role: number}) for a role, or None."""
    if isinstance(v, dict):
        v = v.get(role)
    try:
        return float(v) if v not in (None, '') and float(v) > 0 else None
    except (TypeError, ValueError):
        return None


def bold_policy(pg_, it, ff, size):
    """Faux bold for an item's text, by the work's rules (rules.yaml obra.negrita): true, every text; auto, only a
    text read over the drawing or a see-through balloon; else (and on a plain balloon) only when the raw's strokes
    are clearly heavier than the font's (fontpick.bold_by_weight). -> (bold, why)."""
    neg = (P.rules(pg_.project).get('obra') or {}).get('negrita')
    if neg is True:
        return True, "the work's rules: negrita true (every text)"
    tb = it['text_box']
    plain = plain_ground(pg_.raw, tb) or (it['kind'] == 'balloon' and balloon_plain(pg_.raw, tb, it.get('balloon_box')))
    auto = str(neg).lower() == 'auto'
    if auto and not plain:
        return True, "the work's rules: negrita auto, and it is read over the drawing or a see-through balloon"
    try:
        import fontpick
        import letterfit
        m = letterfit.measure_item(pg_.raw, it)
        if m and size and fontpick.bold_by_weight(P.font_file(ff), m[0], size):
            return True, "the raw's strokes are clearly heavier than the font's"
    except Exception as ex:  # noqa: BLE001
        pg_.log(f'bold: {ex}')
    return False, ("the work's rules: negrita auto, on a plain balloon or ground: no bold" if auto else
                   "no bold: the raw's strokes are no heavier than the font's")


def raw_block(it):
    """The raw's letters' block for an item: (width, height) raw px, from the OCR's lines (else its letters' box)."""
    ls = it.get('lines') or []
    if ls:
        return max(b[2] - b[0] for b in ls), max(b[3] for b in ls) - min(b[1] for b in ls)
    tb = it['text_box']
    return tb[2] - tb[0], tb[3] - tb[1]


# the raw's line pitch kept within these many capitals' heights (its lines' tops a capital and a little apart at
# least: SBR's outlined shouts run 1.17; a pitch read past two lines is a measure gone wrong)
PITCH_CAPS = (1.15, 2.0)
INK_OVER_HINT = 1.06


def outline_between(it, outline, raw_lh, size):
    """The outline (raw px) a text's lines keep clear of each other's letters: its own, or less where the raw's lines
    stand closer than their letters and outlines (their outlines merge between the lines, as the raw's do): Hiyoku
    p010's white-outlined thoughts on the stripes, 36 px apart for 30 px letters, came out 53 px apart."""
    tops = sorted(float(b[1]) for b in it.get('lines') or [])
    gaps = [b_ - a_ for a_, b_ in zip(tops, tops[1:])]
    if not outline or not gaps or not raw_lh or not size:
        return float(outline or 0)
    return float(min(outline, max(0.0, float(np.median(gaps)) - float(raw_lh) - 0.1 * float(size))))


def raw_leading(it, size, capr=None):
    """The leading (pitch over `size`) the raw's lines have, from its OCR lines' tops, kept within PITCH_CAPS of
    the font's capitals (`capr`, cap height over size; the bounds in the size's own terms took Comix Loud, whose
    capitals stand 1.56 of its size, to half the raw's pitch): 1.15 without them."""
    ls = sorted((b for b in it.get('lines') or [] if len(b) == 4), key=lambda b: b[1])
    if len(ls) < 2 or not size:
        return 1.15
    # (the tops' pitch, or the middles' when wider: an OCR line's top can stand above its ink, Fire Punch c007 p172's
    # «BECAUSE!» 5 px, and its 31 px for the raw's 34 set pt's «P...» dots on «PORQUE»)
    pitch = max(float(np.median([b[1] - a[1] for a, b in zip(ls, ls[1:])])),
                float(np.median([(b[1] + b[3] - a[1] - a[3]) / 2 for a, b in zip(ls, ls[1:])])))
    k = float(capr) if capr else 0.8
    return float(np.clip(pitch / size, PITCH_CAPS[0] * k, PITCH_CAPS[1] * k))


ROOM_SAMPLE = 'NO PUEDE SER, ¿QUÉ ESTÁ PASANDO AQUÍ? ¡ESPERA UN MOMENTO!'  # a Spanish line: its letters' mean advance
ROOM_LINE = 0.9  # of a balloon's inside across a line's middle, the room a line takes (its letters clear of the outline)
ROOM_TILT = 10  # degrees: lettering tilted past it gets no room said
ROOM_FULL = 0.8  # of lines × chars, the letters a block of them holds (its lines broken between words)
ROOM_SIZE = 0.9  # of the raw's size, the least page_auto sets a text at before saying it is wider than the room


def item_room(raw, it, hint=None):
    """The room an item's translation has at the raw's letter size, before translating (QP3 yeo p002 and facil p002
    shortened in round 1, after page_auto's "N % wider"): {lines, chars} (up to `lines` lines of about `chars`
    letters each, spaces and marks counted; a text of more than ROOM_FULL of their product is set smaller than the
    raw's) in the item's font (detect's hint, its hscale), the lines at the raw's
    pitch. A balloon: its inside, each line as wide as the inside is at its middle; else the raw's letters' block a
    little wider, as many lines as the raw's. None without the raw's letter height or a font, for a sound effect or
    tilted lettering."""
    from PIL import ImageFont
    import fontpick
    lh = float((it.get('hint') or {}).get('letter_height') or 0)
    ff = (hint or {}).get('font_file')
    # (a sound effect or tilted lettering is drawn to its place, not broken into a block's lines)
    if lh <= 0 or not ff or it.get('sfx') or abs(float((it.get('hint') or {}).get('angle') or 0)) > ROOM_TILT:
        return None
    path = P.font_file(ff)
    try:
        f = ImageFont.truetype(path, 100)
    except Exception:  # noqa: BLE001 (a font gone: no room said)
        return None
    capr = fontpick.cap_ratio(path)
    size = lh / capr
    sample = ROOM_SAMPLE.capitalize() if mixed_case(it) else ROOM_SAMPLE
    adv = f.getlength(sample) / len(sample) * ROOM_SIZE * size / 100 * float((hint or {}).get('hscale') or 100) / 100
    pitch = raw_leading(it, size, capr) * size
    n_raw = max(1, len(it.get('lines') or []))
    inside = balloon_inside(raw, it) if raw is not None else None
    if inside is None:
        tb = it['text_box']
        return {'lines': n_raw, 'chars': max(1, int(BOX_ROOM * 1.15 * (tb[2] - tb[0]) / adv))}
    rows = np.nonzero(inside.any(1))[0]
    y0, y1 = int(rows.min()), int(rows.max()) + 1
    lines = max(1, int((y1 - y0 - lh) // pitch) + 1)
    # (the block centred in the inside: each line's room where its middle runs, the narrowest of them said)
    top = (y0 + y1) / 2 - (lines - 1) * pitch / 2
    widths = [int(inside[min(y1 - 1, max(y0, int(top + k * pitch)))].sum()) for k in range(lines)]
    # (as many lines as the room for one of `chars` letters each, from the middle out: a tall balloon's tip holds few)
    while lines > n_raw and min(widths) * ROOM_LINE < 0.5 * max(widths) * ROOM_LINE:
        lines -= 1
        top = (y0 + y1) / 2 - (lines - 1) * pitch / 2
        widths = [int(inside[min(y1 - 1, max(y0, int(top + k * pitch)))].sum()) for k in range(lines)]
    return {'lines': lines, 'chars': max(1, int(float(np.median(widths)) * ROOM_LINE / adv))}


def hand_pitch(it):
    """The pitch of a handwriting item's lines across their tilt (raw px, the OCR's quads' middles along the
    normal: their upright tops overlap), or None."""
    fr = [ocr.quad_frame(q) for q in it.get('quads') or [] if q and len(q) == 8]
    if len(fr) < 2:
        return None
    a = np.radians(float(np.median([f[4] for f in fr])))
    o = sorted(-f[0] * np.sin(a) + f[1] * np.cos(a) for f in fr)
    steps = [b - a_ for a_, b in zip(o, o[1:]) if b - a_ > 0.5 * float(np.median([f[3] for f in fr]))]
    return float(np.median(steps)) if steps else None


def hand_lines(text, it):
    """A handwriting translation given on one line broken as the raw's lines run: as many lines as the raw's, each
    as long (in letters) as its share of the raw's lines' lengths along their tilt (the quads'; q13's diary in 4
    lines), words kept whole. -> the text with its breaks, or the text as given (forced already, or one line)."""
    words = text.split()
    fr = [ocr.quad_frame(q) for q in it.get('quads') or [] if q and len(q) == 8]
    n = min(len(fr), len(words))
    if '\n' in text or n < 2:
        return text
    want = np.cumsum([f[2] for f in fr][:n]) / sum(f[2] for f in fr[:n])
    lens = np.cumsum([len(w) + 1 for w in words]) / sum(len(w) + 1 for w in words)
    cuts, j = [], 0
    for k in range(n - 1):
        # (the word whose end is nearest the raw's share, leaving a word for each line still to come)
        lo, hi = j, len(words) - (n - 1 - k) - 1
        j = min(range(lo, hi + 1), key=lambda i: abs(lens[i] - want[k])) if hi >= lo else lo
        cuts.append(j)
        j += 1
    out, a = [], 0
    for c in cuts + [len(words) - 1]:
        out.append(' '.join(words[a:c + 1])); a = c + 1
    return '\n'.join(out)


def same_family(a, b):
    """Whether two library fonts are faces of one family (letterfit.family_key, one inside the other: "New Wild
    Words" and "CC Wild Words Int Italic")."""
    import agent
    import letterfit
    try:
        ka, kb = (letterfit.family_key(agent.served_font(f)[0]) for f in (a, b))
    except Exception:  # noqa: BLE001
        return False
    ka, kb = ka.replace('cc ', ''), kb.replace('cc ', '')
    return bool(ka and kb and (ka in kb or kb in ka))


def kept_role(t, roles, guess):
    """The role an item lettered again keeps: the work's role (its tags' role) whose font its text layer `t`
    is set in, `guess` (item_role's) when that is one of them or the layer is in a font of no role's."""
    def served(x):
        try:
            f = P.library_face(str(x).replace('D:/biblioteca/fuentes/', ''))
            return tuple(f[:2]) if f else None
        except Exception:  # noqa: BLE001 (a font the library can't read: no role of it)
            return None
    have = (t['font'], t.get('fontStyle') or '') if t and t.get('font') else None
    got = [r for r, x in roles.items() if have and x and served(x) == have]
    return guess if not got or guess in got else got[0]


def sign_behind(pg_, it):
    """The see-through balloons and boxes in front of a sign's piece: [(polygon, raw px, density %)]: its letters show through them grey."""
    x0, y0, x1, y1 = it['text_box']
    out = []
    for o in items_of(pg_).values():
        b = o.get('balloon_box') or o.get('box')
        if int(o['n']) == int(it['n']) or o['kind'] != 'balloon' or o.get('sign') or not b or b[0] >= x1 or b[2] <= x0 or b[1] >= y1 or b[3] <= y0:
            continue
        st = see_through(pg_.raw, o)
        if st is None or not st.get('ellipse'):
            continue
        cx, cy, rx, ry, ang = st['ellipse'][:5]
        pts = cv2.ellipse2Poly((int(cx), int(cy)), (int(rx), int(ry)), int(ang), 0, 360, 6)
        veil = veil_of(pg_.raw, st, see_through_ink(pg_.raw, o, st))
        out.append(([float(v) for v in pts.reshape(-1)], [cx, cy, rx, ry, ang], round(100 * (1 - veil['b'])) if veil else 75))
    return out


def sign_angle(raw, it, ink):
    """A sign's angle from its letters: the line through their feet, the median of its lines'; detect's hint when they tell nothing. -> degrees or None."""
    import sfxfit
    got = []
    for b in it.get('lines') or [it['text_box']]:
        f = sfxfit.baseline_angle(raw, b, ink)
        if f:
            got.append(f['angle'])
    return float(np.median(got)) if got else (it.get('hint') or {}).get('angle')


def sign_colour(raw, ink, behind, hint):
    """A sign's colour: its letters' where nothing is in front of them, read dark end of their ink (a thin grey letter comes out grey, not black). -> #rrggbb or `hint`."""
    m = ink.copy()
    for poly, _, _ in behind:
        pts = np.array(poly, float).reshape(-1, 2).astype(np.int32)
        hide = np.zeros(m.shape, np.uint8)
        cv2.fillPoly(hide, [pts], 1)
        m &= hide == 0
    # (the letters' own inside: their rim is antialiased toward the ground)
    m = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if m.sum() < 30:
        return hint
    px = raw[m].astype(float)
    return '#%02x%02x%02x' % tuple(int(round(v)) for v in np.median(px, 0)[::-1])


def page_sign_face(pg_):
    """One face for the page's signs, read from all their letters together, once per job: read piece by piece, yeo p001's "ON" and "MA" came out two faces beside one another."""
    if getattr(pg_, '_sign_face', None) is None:
        signs = [o for o in items_of(pg_).values() if o.get('sign')]
        inks = [sign_ink(pg_, o) for o in signs]
        ink = np.logical_or.reduce(inks) if inks else np.zeros((pg_.H, pg_.W), bool)
        hs = [float((o.get('hint') or {}).get('letter_height') or 0) for o in signs]
        pg_._sign_face = sign_face(pg_, float(np.median(hs)) if hs else 0.0, ink)
    return pg_._sign_face


def sign_face(pg_, lh, ink):
    """The work's lettering face nearest a sign's strokes among its roles' (`lh`: its letters' height): nothing in the library reads a
    brush's sign well enough to pick by shape, p2's Computerfont; the loud role when the strokes can't be measured."""
    import fontpick
    roles = P.font_roles(pg_.project)
    loud = str(roles.get('shout') or roles['dialogue']).replace('D:/biblioteca/fuentes/', '')
    if not lh or ink.sum() < 100:
        return loud
    dist = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3)
    # (the stroke's width over the letters' height, as the fonts' weights are)
    sw = 2 * float(np.percentile(dist[ink], 90)) / lh
    best, near = loud, None
    for f in {str(v).replace('D:/biblioteca/fuentes/', '') for k_, v in roles.items() if k_ in ('dialogue', 'shout', 'narration', 'thought') and v}:
        try:
            w = fontpick.font_weight(P.font_file(f))
        except BaseException:  # noqa: BLE001 (a font the library lacks is a SystemExit)
            continue
        if w and (near is None or abs(w - sw) < near):
            best, near = f, abs(w - sw)
    return best


def kept_size(now_lh, raw_lh, words, was_words):
    """Whether new words stay at the size their text stands at: one over the raw's letters was asked for; words as long or longer don't fit better. Shorter
    ones under the raw's size go back to it: the text was only as small as its old words needed."""
    if not raw_lh or now_lh > 1.05 * raw_lh:
        return True
    return len(' '.join(str(words).split())) >= len(' '.join(str(was_words or '').split()))


def sign_height(pg_, it):
    """A page's signs' letters' height: all their pieces', the taller of them (a letter a balloon cuts is a low piece), one for all, once per job: an OCR line is as tall as its turn makes it, and read word
    by word yeo p001's sign had ASTON at 1.31 of the raw's, running into a bigger ACHAN and a small AQUÍ. Too few pieces: the item's own line."""
    if getattr(pg_, '_sign_height', None) is None:
        got, owned = pieces_of(pg_)
        signs = {int(o['n']) for o in items_of(pg_).values() if o.get('sign')}
        hs = [p['box'][3] - p['box'][1] for p in got.pieces if owned.get(int(p['id'])) in signs and p['area'] >= textmask.LEFT_AREA] if got is not None else []
        pg_._sign_height = float(np.percentile(hs, 75)) if len(hs) >= SIGN_PIECES else 0.0
    return pg_._sign_height or (it.get('hint') or {}).get('letter_height')


SIGN_PIECES = 4


def solid_ink(raw, ink):
    """Whether a sign's letters are one tone inside (the model's pieces hold no fill and outline): what looked hollow in their box was the ground and the word beside them, yeo p001's black "ON" set white in a black ring."""
    core = cv2.erode(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if core.sum() < 30:
        return False
    lo, hi = np.percentile(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)[core], [10, 90])
    return bool(hi - lo < SOLID_SPREAD)


SOLID_SPREAD = 40


def right_aligned(it, angle):
    """Whether a sign's lines end at one right edge, their turn taken off, and start apart: "MA" over "HERE" keeps to the right, away from the word before it. Its lines' box otherwise: centred."""
    ls = it.get('lines') or []
    if len(ls) < 2:
        return False
    t = np.tan(np.radians(float(angle or 0)))
    y0 = (ls[0][1] + ls[0][3]) / 2
    right = [b[2] + ((b[1] + b[3]) / 2 - y0) * t for b in ls]
    left = [b[0] + ((b[1] + b[3]) / 2 - y0) * t for b in ls]
    w = max(b[2] - b[0] for b in ls)
    return max(right) - min(right) <= ALIGN_NEAR * w and max(left) - min(left) >= ALIGN_OFF * w


def sign_lettered(pg_, lang, it, e, page_lh, page):
    """A piece of a sign drawn in the art, best effort in one go: the page's one face for its signs (page_sign_face), the raw's letters' height, colour and angle
    (sign_angle), its lines, seen grey through the see-through balloons in front of it as the raw draws it. An agent's choices win. -> letter_item's row."""
    hint = it.get('hint') or {}
    behind = sign_behind(pg_, it)
    ink = sign_ink(pg_, it)
    got = {'font': page_sign_face(pg_), 'role': 'shout', 'bold': False}
    for k_, v in (('letter_height', sign_height(pg_, it)), ('rotate', sign_angle(pg_.raw, it, ink)), ('color', sign_colour(pg_.raw, ink, behind, hint.get('color')))):
        if v is not None:
            got[k_] = v
    # (its lines as the raw has them: one word to a line when there are as many)
    words = str(e.get('text') or '').split()
    if e.get('text') and '\n' not in str(e['text']) and len(it.get('lines') or []) >= 2 and len(words) == len(it['lines']):
        e = dict(e, text='\n'.join(words))
    r = letter_item(pg_, lang, dict(it, sign=None, sfx=None, solid=solid_ink(pg_.raw, ink), right=right_aligned(it, got.get('rotate'))), {**got, **e}, page_lh, page)
    if r.get('name') and e.get('behind') is not False:
        for poly, _, dens in sign_behind(pg_, it):
            r['behind'] = pg_.run('fade', {'lang': lang, 'name': r['name'].split('/', 1)[-1], 'shapes': [poly], 'density': dens})
    return r


def lettering_look(pg_, it, e, text, page_lh, page, now=None):
    """What letter_item measures before it sets anything, for an item's words `text`: its role, font, width and the size it aims at. No document needed
    (fit_item asks the same). -> {bx, role, ff, fh, h0, text, inside, ground, spread, capr, raw_lh, sure, want_size, want_lh, lh, size_why}."""
    n = int(it['n'])
    bx = boxed(pg_.raw, it)
    roles = P.font_roles(pg_.project)
    # (lettered again: the role its layer is set in kept unless another is asked; a letter_height alone turned QP2's
    # dn p002 item 1 from shout to narration, another face, in italics)
    role = e.get('role') or kept_role(now, roles, item_role(dict(it, kind=it.get('role_as') or it['kind']), page_lh, bx, pg_.raw))
    ff = str(roles.get(role) or roles['dialogue']).replace('D:/biblioteca/fuentes/', '')
    # the font closest to the raw's letters (letterfit: the role's unless another is clearly closer; a SFX on the art:
    # the library's SFX font closest to the raw's stroke, drawing this text), or the agent's
    # (a sign: its role's face; the sound effects' ranking gave yeo's "AQUÍ" a poster face)
    fh = font_hint_of(pg_, it, role) if not e.get('font') and not it.get('sign') else None
    if fh and e.get('role') and not fh.get('sfx') and not fh.get('hand') and P.font_file(fh['font_file']) != P.font_file(ff) and \
            role == 'shout' and P.font_file(str(roles.get('dialogue') or '')) == P.font_file(fh['font_file']) and \
            not same_family(fh['font_file'], ff):
        # (a shout given, the guion's GRITO, never set in the dialogue's face (a narration may be: yeo p001's
        # upright captions went to the narration font's italic): its own kept, fit by size and lines in
        # it; QP3 facil p001's GRITO set in the dialogue face, "the shout font is wider than the raw's letters". Another
        # display face the raw's letters call for stays, SBR's shouts in CCMegaCity, and so does its family's italic)
        fh = None
    if fh and not fh.get('role_font') and not fh.get('sfx') and not fh.get('heavy') and not fh.get('hand') and measure_wrong(fh, it, group_measures(pg_, fh)):
        # (its line measured far off the item's letters, 16 px on 32 px capitals: a measure gone wrong, not another
        # form of letters; Komika Title Wide set in a dialogue balloon. A heavier font by the fill's weight is not
        # of that measure: SBR's outlined "YOU'D BE DEAD NOW!" measured 26 px for its 17)
        fh = None
    if fh and not e.get('font') and not it.get('sfx') and not fh.get('hand'):
        fh = hint_kept(fh, it, text, roles.get(role) or roles['dialogue'], page)
    if not fh and not e.get('font') and not it.get('sfx') and role != 'sound':
        fh = heavy_font(pg_, it, role, ff, text) if it['kind'] == 'balloon' and not it.get('lines') else None
    # (a side column's marks in ones its font has, "●" as "•": the shape's pick kept for its letters)
    # (a quote or dash it lacks set in one it has: a font is short only of what it has no stand-in for; KGRedHands' "<<"
    # for «» sent the note to the role's round bold sans)
    lacks = lambda f: P.missing_glyphs(f, P.stand_in_marks(f, text))
    if fh and (fh.get('heavy') or fh.get('next')) is not None and lacks(fh['font_file']):
        # (a heavier font that lacks letters of this text, "…": the next one as heavy that has them; a side column's,
        # the next closest)
        alt = next((f for f in fh.get('heavy') or fh['next'] if os.path.exists(P.font_file(f)) and not lacks(f)), None)
        fh = dict(fh, font_file=alt, hscale=None) if alt else fh
    if not e.get('font') and sounding(it, role):
        # (picked again drawing this text: the hint drew the raw's word as read, "Top" took an upright font)
        fh = sfx_hint(pg_, it, text) or fh
    if e.get('font'):
        import agent
        ff = agent._font_file_of(e['font']) or ff
    elif fh and P.font_file(fh['font_file']) != P.font_file(ff) and os.path.exists(P.font_file(fh['font_file'])) \
            and not lacks(fh['font_file']):
        ff = fh['font_file']
    if dots_only(text) and square_dots(ff):
        # (a silence of dots in a font whose dot is a square: the role's font, else the dialogue's, else the fallback;
        # review's role fix "thought" set CMP4-sonnet's "……" in Meatloaf Sketched 2, a row of squares)
        ff = next((str(f).replace('D:/biblioteca/fuentes/', '') for f in (roles.get(role), roles['dialogue'], P.FALLBACK_FONT)
                   if f and os.path.exists(P.font_file(f)) and not square_dots(f)), ff)
    h0 = int(e.get('hscale') or (fh or {}).get('hscale') or 100) if P.font_file(ff) == P.font_file((fh or {}).get('font_file') or ff) else 100
    if e.get('was_hscale'):
        h0 = int(e['was_hscale'])
    elif not e.get('hscale') and not it.get('sfx') and not it.get('hand') and role != 'sound' and not (fh or {}).get('heavy'):
        # (the page's balloons and captions lettered in one font are one width: L6-5's "ESTE FENÓMENO…" at 100% among
        # captions narrowed to 92 read bolder)
        h0 = page_hscale(pg_, ff) or h0
    # (the face of its family that leans like the raw's letters: the work's or the tag's font kept, this text in its
    # upright or its italic face, as review would send it)
    lean_skew = None
    if lean_free(pg_, it, e, role, text):
        got = face_for(pg_, it, ff, text)
        if got:
            import agent
            ff, lean_skew = agent._font_file_of(got[0]), got[1]
    # (quotes and dashes the font lacks, or draws as "<<", in ones it has: CMP3-sonnet's «One Scout Prevails»; a
    # side column's "●" drawn in a font that has it instead, as big as the raw's, never a small "•")
    if not side_column(it, text):
        text = P.stand_in_marks(ff, text)
        # (what it still lacks is drawn as nothing: said with the item, never silent. An agent's SFX font without «¡»
        # left «TOC!» on Fire Punch c002 and nobody was told)
        gone = P.missing_glyphs(ff, text)
        if gone:
            LACKS[int(it['n'])] = gone
    inside = balloon_inside(pg_.raw, it)
    ground, spread = item_ground(pg_.raw, it, inside)
    import fontpick
    capr = fontpick.cap_ratio(P.font_file(ff))
    raw_lh, sure = raw_height(pg_, it, role, inside, ground, spread)
    # the size asked (the item's, else the call's for its role or for all), in either unit; else the raw's letters'
    want_size, want_lh = asked(e.get('size'), role), asked(e.get('letter_height'), role)
    if not want_size and not want_lh:
        want_size, want_lh = asked(page.get('size'), role), asked(page.get('letter_height'), role)
    lh, size_why = raw_lh, "the raw's letters"
    if (page.get('alike') or {}).get(n):
        # (alike on the raw, one size on the page: each one's measure differs by a few px)
        lh = page['alike'][n]
    if lh and stacked(text):
        # (letters stacked: the raw's measure took the column for a letter, SBR's "H / A / A" set at 2.8 times)
        lh = min(lh, (it['text_box'][3] - it['text_box'][1]) / (text.count('\n') + 1) / 1.15)
    if e.get('was_size') and not want_size and not want_lh and kept_size(e['was_size'] * capr, lh, text, e.get('was_words')):
        # (new words for a text someone sized: at that size, what it stands at, as far as they fit)
        want_size = e['was_size']
    if want_size:
        lh, sure, size_why = want_size * capr, True, 'your size'
    elif want_lh:
        lh, sure, size_why = want_lh, True, 'your letter_height'
    return {'bx': bx, 'role': role, 'ff': ff, 'fh': fh, 'h0': h0, 'text': text, 'inside': inside, 'ground': ground, 'spread': spread, 'capr': capr, 'raw_lh': raw_lh, 'sure': sure,
            'want_size': want_size, 'want_lh': want_lh, 'lh': lh, 'size_why': size_why, 'lean_skew': lean_skew}


def lean_free(pg_, it, e, role, text):
    """Whether an item's face is lettering's to lean like the raw (face_for): its font the work's, its tag's or its
    alike group's (`like_raw`), never one the agent or a fix named, nor its own skew; words in balloons and captions,
    no sound, sign, handwriting or letters stacked (review reads a column's lean apart)."""
    if it.get('sfx') or it.get('sign') or it.get('hand') or role == 'sound' or e.get('skew') is not None or stacked(text) or side_column(it, text) or tall_column(it):
        return False
    return not e.get('font') or bool(e.get('like_raw')) or tag_font(pg_, e.get('tag')) == P.font_file(e['font'])


TALL_COLUMN = 2.5  # an item's text box this many times taller than wide: letters one under the other (Fire Punch's are 2.9 to 4.4; its tallest block of words 2.4)


def tall_column(it):
    """Whether an item's letters stand in a column far taller than wide (Fire Punch p003's "HELLOOO!" down its balloon,
    read with no words): a lean no measure reads (review.lean takes each letter's, a column's few read anything)."""
    tb = it.get('text_box') or [0, 0, 0, 0]
    return tb[3] - tb[1] >= TALL_COLUMN * max(1, tb[2] - tb[0])


def tag_font(pg_, tag):
    """The font file of the work's tag `tag` (the guion's), or None."""
    if not tag:
        return None
    import script
    memo = pg_.__dict__.setdefault('_tag_fonts', {})
    if not memo:
        import agent
        for t in script.tags(P.proj_dir(pg_.project)):
            try:
                memo[script.norm_tag(t['name'])] = P.font_file(agent._font_file_of(t['font'])) if t.get('font') else None
            except ValueError:
                memo[script.norm_tag(t['name'])] = None
        memo.setdefault('', None)
    return memo.get(script.norm_tag(tag))


def face_for(pg_, it, ff, text):
    """review.face_like_raw for an item's raw letters (review.raw_lean, once a job) and font `ff` drawing `text`:
    (face's file name, skew) or None."""
    import review
    leans = pg_.__dict__.setdefault('_raw_leans', {})
    n = int(it['n'])
    if n not in leans:
        try:
            leans[n] = review.raw_lean(pg_.raw, it)
        except Exception as ex:  # noqa: BLE001
            pg_.log(f'raw lean {n}: {ex}')
            leans[n] = None
    try:
        import letterfit
        alt = (letterfit.font_hints(pg_.project, pg_.ch, pg_.pg, list(items_of(pg_).values()), raw=pg_.raw).get(letterfit.item_key(it)) or {}).get('family')
    except Exception:  # noqa: BLE001
        alt = None
    return review.face_like_raw(ff, review.raw_words(it) or review.LEAN_WORD, leans[n], alt)


DISPLAY_LETTERS = 40  # letters at most of display letters in a ring (q15's «A NOTE-BOOK OF DEATH!», «INFINITE.»): more are a block of words


def display_ring(it, ringed):
    """Whether ringed letters are display words set across their panel (panel_room), not a block of words kept to the
    raw's lines: Hiyoku p010's hundred-letter «SO IN SHORT…» on the stripes went across the panel, centred under the
    raw's and onto the next block."""
    return bool(ringed) and len(re.sub(r'[^A-Za-z0-9]', '', str(it.get('text') or ''))) <= DISPLAY_LETTERS


def item_ring(pg_, it, ground):
    """Letters on the art outlined like the raw's. -> (on the art?, hollow_style or the ring's, ringed)."""
    on_art = bool(it.get('sfx') or it['kind'] != 'balloon') and not it.get('hand') and not it.get('solid')
    hollow = hollow_style(pg_.raw, it['text_box'], ground) if on_art else None
    ringed = (ringed_style(pg_.raw, it['text_box']) or outlined_style(pg_.raw, it)) if on_art and not hollow else None
    return on_art, hollow or ringed, ringed


def lettering_room(pg_, it, e, lang, role, ff, text, lh, want_size, capr, h0, bx, ringed, inside, area):
    """The lines letter_item breaks a text to: the size it aims at and the room, as flow.broken_text and letterfit.plan take them. No document needed.
    -> (aim, area, n_raw, shape, rooms_of, block, lead, text, wblock, like, syl)."""
    aim = round(want_size or lh / capr, 1) if lh else None
    if aim and not e.get('box') and (it.get('sfx') or role == 'sound') and len(text.split()) == 1:
        area = sfx_room(it, area, text, P.font_file(ff), aim, h0, pg_.raw)
    if bx and not e.get('box') and not ringed:
        # (a caption box's lines keep the raw's margin: after its icon, before its slant)
        area = caption_area(pg_.raw, it, area, aim, inside)
    n_raw = len(it.get('lines') or []) or (max(1, round((it['text_box'][3] - it['text_box'][1]) / (1.6 * lh))) if lh else 1)
    shape = 'box' if bx or it['kind'] != 'balloon' or balloon_cut(pg_.raw, it, inside) else 'oval'
    # a balloon the page or its panel cuts, or one detect read as lettering on the art: its lines broken to its drawn
    # shape row by row (as a box, f4's "PROBLEMA." ran over its outline onto the hair where it narrows); a closed
    # oval keeps its ellipse
    room = room_inside(pg_.raw, it) if shape == 'box' and not bx and not e.get('box') else None
    import letterfit
    rooms_of = letterfit.rooms_on(pg_, it, room) if room is not None else None
    block = raw_block(it) if not (it.get('sfx') or role == 'sound') else None
    # the line pitch the raw's lines have (its OCR lines' tops), as the layout's leading (pitch / size): left to the
    # layout, the pitch was measured from the whole balloon, and "RIGHT" over its dots gave "ASÍ" and "ES…" a blank
    # line between them
    lead = raw_leading(it, aim, capr)
    if it.get('hand') and aim and hand_pitch(it):
        # (handwriting: its lines' pitch across their tilt, wider than a balloon's; its lines broken as the raw's run)
        lead = float(np.clip(hand_pitch(it) / aim, 1.05, 2.2))
        text = hand_lines(text, it)
    # (the words measured at full width: a font narrowed to h0 % takes a block as much wider)
    wblock = (block[0] * 100 / h0, block[1]) if block else None
    # (its lines like the raw's: breaks after its commas, its short last word alone; not a SFX's)
    like = raw_lines(it) if block else None
    if like and like.get('hyphen') and lang != 'es':
        # (a word broken between its syllables by Spanish's rules only)
        like = dict(like, hyphen=False)
    # (Spanish: a long word that fits no line at the raw's size broken at a syllable, never a SFX's)
    syl = lang == 'es' and bool(block) and not it.get('hand')
    return aim, area, n_raw, shape, rooms_of, block, lead, text, wblock, like, syl


class NoDoc:
    """A page as lettering's measures read it before anything is set: its raw and its items, no document (fit_items)."""

    def __init__(self, project, ch, pg, lang):
        self.project, self.ch, self.pg, self.langs = project, ch, pg, [lang]
        self.raw = P.raw_image(P.raw_path(project, ch, pg))
        self.H, self.W = self.raw.shape[:2]
        self.s = 1

    def log(self, *a):
        pass

    def texts(self, lang):
        return []


FIT_ALARM = 0.74   # of the raw's letter height: no layout fits a text from here up, narrowed as far as lettering would, and it is said at the guion's write (at letterfit's SIZE_ALARM, 0.76, 22% of those were set fine; here 1 of 14: scripts/fit-bench.py)
FIT_AT = 0.9       # ... "fit at about the raw's size", letterfit.MIN_SIZE: a text cut to fit at this was lettered at 0.88 on the median, 1 of 14 under SIZE_ALARM (at 0.85: 0.81, 2 of 14), the page's view asks a little more than the planners
FIT_WORDS = (2, 8)  # ... from these words and letters: fewer leave nothing to cut


def fit_size(pg_, it, words, room):
    """The biggest of the sizes lettering's two planners fit `words` at, or None when neither does: flow.broken_text, what letter_item sets first, and letterfit.plan_ladder, settle's and
    rebroken's. The first measures at full width, the second narrows, so a low number from one alone is often wrong: both must agree."""
    import letterfit
    ff, aim, sure, h0, area, n_raw, shape, rooms_of, lead, wblock, like, syl = room
    got = None if '\n' in words else broken_text(words, ff, aim, area, n_raw, shape, leading=lead, block=wblock, like=like, rooms_of=rooms_of, syllables=syl, or_none=True)
    first = (got[1] or aim) if got else None
    if first and first >= FIT_AT * aim:
        return first
    # (its own lines first; rebroken takes them apart when that sets it bigger)
    plans = [letterfit.plan_ladder(pg_, it, ' '.join(words.split()), ff, aim, sure, h0, lead=lead, syllables=syl)]
    if '\n' in words:
        plans.append(letterfit.plan_ladder(pg_, it, words, ff, aim, sure, h0, forced=True, lead=lead))
    return max([first or 0] + [p['size'] for p in plans if p]) or None


def fit_item(pg_, lang, it, e, page_lh, page):
    """Whether an entry fits its item at the raw's letter height, before anything is set: letter_item's own font, aim and room, its planners, no document. A sign's or sound's words, a size someone
    asked for, a few letters or letters set apart ("G R E E") aren't asked to shorten. -> None, or {n, of_raw (what it fits at, None: nothing), letters, fit (letters that fit at FIT_AT of the raw's)}."""
    text = str(e.get('text') or '').strip()
    plain = ' '.join(text.split())
    words = plain.split()
    if len(words) < FIT_WORDS[0] or len(plain) < FIT_WORDS[1] or max(map(len, words)) < 2 or it.get('sign') or it.get('in_art') or it.get('sfx') or it.get('hand') or e.get('box') or e.get('size') or e.get('letter_height') \
            or dots_only(text) or short_word(text) or stacked(text) or side_column(it, text) or stacked_like_raw(it, text, e):
        return None
    c = lettering_look(pg_, it, e, text, page_lh, page)
    ff, h0, lh, capr, raw_lh = c['ff'], c['h0'], c['lh'], c['capr'], c['raw_lh']
    # (the raw's height measured surely, as review's size asks: an unsure one read 38 px on Hiyoku's 22 px letters, and "3 of 30 letters" on a line a person approved)
    if not lh or not raw_lh or not c['sure'] or c['role'] == 'sound':
        return None
    area = [int(v) for v in text_area(pg_, it)]
    _, _, ringed = item_ring(pg_, it, c['ground'])
    if display_ring(it, ringed):
        area = panel_room(pg_.raw, it, area, 0)
    aim, area, n_raw, shape, rooms_of, _, lead, body, wblock, like, syl = lettering_room(pg_, it, e, lang, c['role'], ff, c['text'], lh, c['want_size'], capr, h0, c['bx'], ringed, c['inside'], area)
    room = (ff, aim, c['sure'], h0, area, n_raw, shape, rooms_of, lead, wblock, like, syl)
    size = fit_size(pg_, it, body if '\n' in body else ' '.join(body.split()), room)
    if size and size * capr / raw_lh >= FIT_ALARM:
        return None
    # (as many of its letters as fit at about the raw's size, cut anywhere: by whole words "¡¡EH!! ¡¿CAFE~?!" read 6 of 16 where the raw's own 12 fit. Not even its first word: the room is what's wrong, no line of words)
    ok = lambda k: (fit_size(pg_, it, plain[:k].strip(), room) or 0) >= FIT_AT * aim
    lo, hi = len(words[0]), len(plain) - 1
    if not ok(lo):
        return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return {'n': int(it['n']), 'of_raw': round(size * capr / raw_lh, 2) if size else None, 'letters': len(plain), 'fit': len(plain[:lo].strip())}


def fit_items(project, ch, pg, lang, entries):
    """The entries of a page's guion ([{n, text, role?, font?, size?}], as script.letter_items) that won't fit at the raw's letter height (fit_item), as far as the page was read. -> [fit_item's]."""
    pg_ = NoDoc(project, ch, pg, lang)
    its = items_of(pg_)
    page_lh = page_letter_height(its.values())
    page = {'no_hint': lone_hints(pg_, entries), 'alike': alike_heights(pg_, entries, lang)} if len(entries) >= ALIKE_LEAST else {}
    out = []
    for e in entries:
        it = its.get(int(e['n']))
        try:
            got = fit_item(pg_, lang, it, e, page_lh, page) if it else None
        except Exception as ex:  # noqa: BLE001 (no number said, the guion stands)
            pg_.log(f"fit {e['n']}: {ex}")
            got = None
        if got:
            out.append(got)
    return out


def fit_pages(project, ch, lang, pages):
    """fit_items of a chapter's guion as it is being written: `pages` {page: [{n, tag, text}]}, the words not yet stored, each read by its tag. -> {page: [fit_item's]}, pages with none left out; a page
    not read yet or gone says nothing."""
    import script
    by_name = {script.norm_tag(t['name']): t for t in script.tags(P.proj_dir(project))}
    out = {}
    for pg, entries in pages.items():
        try:
            got = fit_items(project, ch, pg, lang, [script.entry_row(e, e['n'], by_name) for e in entries])
        except Exception:  # noqa: BLE001
            got = None
        if got:
            out[pg] = got
    return out


def whole_word(pg_, it):
    """A big sound drawn solid as the raw draws it whole (textmask.solid_word, its halo off): its letters' box and
    height, where detect read part of it (Fire Punch p001's THOK read as its OK: ¡TOC! was centred on the OK, past the
    panel's border, at 72% of the letters' size). -> the item, as it was when there is no such word."""
    word = textmask.solid_word(pg_.raw, it)
    if word is None:
        return it
    halo = 2 * max(3, int(round(textmask.WORD_HALO * textmask.letter_height(it)))) + 1
    core = cv2.erode(word.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (halo, halo)))
    bb = P.bbox_of(core)
    if bb is None:
        return it
    y0, y1, x0, x1 = bb
    tb = [float(min(x0, it['text_box'][0])), float(min(y0, it['text_box'][1])), float(max(x1, it['text_box'][2])), float(max(y1, it['text_box'][3]))]
    if tb == [float(v) for v in it['text_box']]:
        return it
    return dict(it, text_box=tb, lines=[tb], quads=[], box=[min(a, b) for a, b in zip(tb[:2], it['box'][:2])] + [max(a, b) for a, b in zip(tb[2:], it['box'][2:])])


# the marks an item's font has no glyph for, found while its look is chosen (lettering_look): letter_item says them
LACKS = {}


def letter_item(pg_, lang, it, e, page_lh, page=None, keep=False):
    """letter_one's result, with what the font couldn't draw: `glyphs_missing` and a note saying so."""
    n = int(it['n'])
    LACKS.pop(n, None)
    r = letter_one(pg_, lang, it, e, page_lh, page, keep)
    gone = LACKS.pop(n, None)
    if gone and isinstance(r, dict) and r.get('state') not in ('skipped', 'failed'):
        r['glyphs_missing'] = gone
        said = f"its font has no glyph for {' '.join(gone)}: they are not drawn. Give a font that has them (match_font, the role's font) or write it without them"
        r['note'] = f"{r['note']}; {said}" if r.get('note') else said
    return r


def letter_one(pg_, lang, it, e, page_lh, page=None, keep=False):
    """One item's translation set in it (see the module). -> {n, name, role, size, letter_height, raw_letter_height,
    of_raw, lines, bold, checks}. `page`: the call's own letter_height / size for every item (or per role). `keep`: its
    texts already set kept (a scattered sound's next letter)."""
    page = page or {}
    if it.get('sign') and e.get('role') != 'sound':
        return sign_lettered(pg_, lang, it, e, page_lh, page)
    n = int(it['n'])
    text = str(e.get('text') or '').strip()
    if not text:
        return {'n': n, 'state': 'skipped', 'note': 'no text given'}
    if e.get('role') == 'sound' and (not it.get('sfx') or it.get('sign') or it['kind'] == 'balloon'):
        # (the guion's SFX is a sound on the art whatever detect read: Fire Punch p010's "SMEK" in a white halo on the hair, read as a
        # balloon, came out white, turned 30° and out of its panel)
        it = dict(it, kind='on_art', sfx=True, sign=None)
    parts = scattered(pg_, it, text) if it.get('sfx') and not e.get('box') and not it.get('scattered') else None
    if parts:
        # (a sound's letters apart, one text each where it sits, its size and turn: Fire Punch p018's growl, two "R" in two panels, set "R R" in the gutter)
        rows = [letter_item(pg_, lang, p_, dict(e, text=w), page_lh, page, keep=i > 0) for i, (p_, w) in enumerate(parts)]
        return dict(rows[0], parts=[{k: r.get(k) for k in ('name', 'size', 'bounds', 'state')} for r in rows],
                    checks=[c for r in rows for c in r.get('checks') or []], state='check' if any(r.get('state') == 'check' for r in rows) else rows[0].get('state'))
    if it.get('sfx') and not e.get('box'):
        text = laugh_stack(it, text) or text
        it = whole_word(pg_, it)
    # (lettered again: its turn and lean kept unless asked anew, QP1's sbr p001 item 13 lost its 22° lean to a new text)
    was = layer_tilt(pg_, lang, n)
    now = next((x for x in pg_.texts(lang) if x['name'] in text_names(pg_, lang, n)[:1]), {})
    old = now if was else {}
    for nm in ([] if keep else text_names(pg_, lang, n)):
        pg_.do({'op': 'delete', 'group': f'lang_{lang}', 'name': nm})
    P.trace(stage='agent', state='tool', tool='letter_items', box=[int(v) for v in it['text_box']], lang=lang, name=f'fragment_{n}_1')
    if it.get('sfx') and side_column(it, text):
        # (a side column detect took for a sound, "Menu.1●END" down the margin: page furniture, set in a plain font)
        it = dict(it, sfx=None)
    if it['kind'] == 'balloon' and ((it.get('hint') or {}).get('stroke') and ringed_style(pg_.raw, it['text_box']) or halo_only(pg_.raw, it)):
        # (dark letters in a ring on a tone, read as a balloon by the ring: Hiyoku's "INFINITE." set in the ring's room at 60%; its words keep a balloon's role.
        # Their white outline alone, no balloon (letters_halo): Hiyoku p010's «YET I HAVE NO MEMORY…», set in one small line. A block of lines
        # where its lines are, not the layout model's box, a third taller than them on «SO IN SHORT…», whose Spanish sank onto the next block)
        block_ = len(it.get('lines') or []) >= 3
        it = dict(it, kind='on_art', role_as='balloon', text_box=[float(v) for v in ocr.union(it['lines'])] if block_ else it['text_box'])
    hint = it.get('hint') or {}
    c = lettering_look(pg_, it, e, text, page_lh, page, now)
    bx, role, ff, fh, h0, text, inside, ground, spread, capr, raw_lh, sure, want_size, want_lh, lh, size_why = (c[k] for k in (
        'bx', 'role', 'ff', 'fh', 'h0', 'text', 'inside', 'ground', 'spread', 'capr', 'raw_lh', 'sure', 'want_size', 'want_lh', 'lh', 'size_why'))
    # (the letters' colours measured on the raw; detect's hint only when there are too few letters to measure)
    # (handwriting is a pen's ink, never outlined: a ruled page's lines hold light stripes that read as hollow letters,
    # DN p001's diary set white in a black ring)
    on_art, hollow, ringed = item_ring(pg_, it, ground)
    if hollow:
        # (light letters outlined like the raw's, or dark ones in a light ring on a dark ground: its fill, and its
        # outline as wide on the view)
        st = {'color': hollow['color'], 'stroke': {'size': outline_size(hollow['stroke']['width']), 'color': hollow['stroke']['color']}}
    else:
        st = item_style(raw_style(pg_.raw, it['text_box'], ground, inside) or hint, ground[::-1])
        if on_art and not st.get('stroke') and len(it.get('lines') or []) >= 2:
            # (the art inside the whole block's box took its colours: its first line's letters alone, SBR's green "GYAHAHA" in black over the man, set black)
            first = raw_style(pg_.raw, pad(it['lines'][0], 0.1, 2, pg_.W, pg_.H), ground, inside)
            if first and first.get('stroke'):
                st = item_style(first, ground[::-1])
        if it.get('sfx') and not st.get('stroke'):
            # (a sound effect's light letters in a thin dark outline and a light halo on a screentone: q12's "Tap"s
            # were set white with none, the outline about the ground's grey to raw_style)
            st = dict(st, **(sfx_outline(pg_.raw, it) or {}))
    if sounding(it, role):
        st = sound_contrast(pg_.raw, it, st, ground, lh, ground_under(pg_.ground_gray(), it['text_box']))
    if (st.get('stroke') or {}).get('size') and not it.get('sfx'):
        # (coloured letters in a black outline cast down and to the right, a 3D look: SBR's yellow "YOU'D BE DEAD NOW!"
        # were set with the thin outline alone)
        sh = fill_shadow(pg_.raw, it['text_box'], st.get('color'), st['stroke'].get('color'))
        if sh:
            st = dict(st, stroke=dict(st['stroke'], shadow={k: sh[k] for k in ('distance', 'angle', 'color')}))
    dots = raw_dots(pg_.raw, it) if not e.get('box') and not (want_size or want_lh) and dots_only(text) else None
    if dots:
        # (a silence of dots: as many, as big and the way the raw's run, never letters' size)
        lid, name, size = dots_item(pg_, lang, it, text, ff, st, dots)
        got = next((x for x in pg_.texts(lang) if x['name'] == name), {})
        return {'n': n, 'name': f'lang_{lang}/{name}', 'role': role, 'font': os.path.basename(ff), 'font_why': "the work's font for its role",
                'size': got.get('size') or size, 'raw_letter_height': raw_lh, 'dots': {k: dots[k] for k in ('n', 'vertical')},
                'lines': dots['n'] if dots['vertical'] else 1, 'bounds': got.get('bounds'), **({'style': st} if st else {}), 'state': 'ok', 'checks': []}
    cols = stacked_like_raw(it, text, e)
    if cols:
        # (letters one under the other like the raw's, a glyph a line, ¡ ¿ ! ? and … too: a side column down the margin, a word down a thin
        # balloon at the raw's pitch, never one line across it (Fire Punch p012's "¿QUÉ?", "¡BASTA!" small); a size asked, stacked at it)
        side = side_column(it, text)
        raws = [w for w in str(it.get('text') or '').split('\n') if w.strip()]
        names, size = [], None
        for i, (b, part) in enumerate(zip(cols, column_parts(text, len(cols)))):
            if not part.strip():
                continue
            span = None if side else column_span(it, b, part, raws[i] if i < len(raws) else part, pg_.H)
            lid, name, size = column_item(pg_, lang, dict(it, text_box=b), part, ff, st, want_size or (want_lh / capr if want_lh else None), span)
            names.append(name)
        got = next((x for x in pg_.texts(lang) if x['name'] == names[0]), {}) if names else {}
        why = (fh or {}).get('why') if fh and P.font_file(fh['font_file']) == P.font_file(ff) else ('your font' if e.get('font') else "the work's font for its role")
        return {'n': n, 'name': f'lang_{lang}/{names[0]}' if names else None, 'role': role, 'font': os.path.basename(ff), 'font_why': why,
                'size': got.get('size') or size, 'raw_letter_height': raw_lh, 'stacked': True, 'lines': len(column_lines(text)),
                **({'columns': len(names)} if len(names) > 1 else {}),
                'bounds': got.get('bounds'), **({'style': st} if st else {}), 'state': 'ok' if names else 'skipped', 'checks': []}
    area = [int(v) for v in e.get('box') or text_area(pg_, it)]
    if display_ring(it, ringed) and not it.get('sfx') and not e.get('box'):
        # (display letters in a ring on a dark panel: across it, at the raw's size, clear of its border)
        area = panel_room(pg_.raw, it, area, (st.get('stroke') or {}).get('size'))
    occ = None
    if e.get('occlude') == 'like_raw':
        # (hidden where the raw's drawing covers its letters: the whole word set at the raw's size, past the edge too)
        import sfxfit
        occ = sfxfit.occluder(pg_.raw, it['text_box'], lh)
        if occ and not e.get('box'):
            reach = int(4 * (lh or (it['text_box'][3] - it['text_box'][1])))
            k = {'left': 0, 'top': 1, 'right': 2, 'bottom': 3}[occ['side']]
            area[k] = max(0, area[k] - reach) if k < 2 else min((pg_.W, pg_.H)[k - 2], area[k] + reach)
    aim, area, n_raw, shape, rooms_of, block, lead, text, wblock, like, syl = lettering_room(pg_, it, e, lang, role, ff, text, lh, want_size, capr, h0, bx, ringed, inside, area)
    body, smaller = broken_text(text, ff, aim, area, n_raw, shape, leading=lead, block=wblock, like=like, rooms_of=rooms_of, syllables=syl) if aim else (text, None)
    import letterfit
    box, fill = area, False
    if display_ring(it, ringed) and not it.get('sfx') and not e.get('box') and aim:
        # (display letters on a panel the drawing narrows (panel_room): narrowed to MIN_HSCALE before smaller than
        # SIZE_LOW of the raw's, q15's "CUADERNO" between the panel's border and the boy's face; typeset fits the
        # lines at full width and h0 narrows them after, so on a box as much wider, around its middle)
        ol = float((st.get('stroke') or {}).get('size') or 0)
        k = line_share(body, ff, smaller or aim, area[2] - area[0], h0, ol) * (smaller or aim) / aim if '\n' in body else 0.0
        if k < letterfit.SIZE_LOW:
            # (its lines broken on the box narrowing makes room for, then as big as its widest line lets: the
            # layout's own margin took "CUADERNO" to 65%, unbroken, and typeset ran it over the face)
            hs = min(h0, letterfit.MIN_HSCALE)
            cx, hw = (area[0] + area[2]) / 2, (area[2] - area[0]) * 50 / hs
            b2, _ = broken_text(text, ff, aim, [int(round(cx - hw)), area[1], int(round(cx + hw)), area[3]], n_raw, shape,
                                leading=lead, block=block, like=like, least=0.5)
            k2 = line_share(b2, ff, aim, area[2] - area[0], hs, ol) if '\n' in b2 else 0.0
            if k2 > k:
                body, h0, fill = b2, hs, k2 < 1.0
                smaller = None if k2 >= 1.0 else round(aim * k2, 1)
        if h0 < 100:
            cx, hw = (area[0] + area[2]) / 2, (area[2] - area[0]) * 50 / h0
            box = [int(round(cx - hw)), area[1], int(round(cx + hw)), area[3]]
    add = {'lang': lang, 'box': box, 'text': body, 'role': role, 'fragment': n, 'font_file': ff, 'leading': round(lead, 3), **st,
           **({'align': 'left'} if it.get('hand') or left_aligned(it) else {'align': 'right'} if it.get('right') else {})}
    # faux bold by the work's rules and the raw's strokes, never by eye (f3's page: bold on every white balloon)
    bold, bold_why = (bool(e['bold']), 'yours') if e.get('bold') is not None else (False, 'no bold: an outline does its weight') if hollow else bold_policy(pg_, it, ff, aim)
    add['bold'] = bold
    if smaller:
        add.update(size=smaller, lock=True)
    elif lh:
        add['letter_height'] = lh
    if it['kind'] != 'balloon':
        add['free'] = True
    angle, angle_why = item_angle(pg_, it, e, role)
    if was and e.get('rotate') is None and abs(was[0]) >= 0.5:
        angle, angle_why = was[0], 'kept: the angle its text had before'
    if angle:
        add['rotate'] = angle
    lean = 0.0
    if (it.get('sfx') or ringed) and not e.get('font') and e.get('skew') is None:
        # (a sound effect leaned like the raw's letters where its font stands more upright than they lean; display
        # letters in a ring too, q15's "DEATH NOTE…" leaning 12° set upright)
        import sfxfit
        lean = sfxfit.lean_add(pg_.raw, it, P.font_file(ff), text) if it.get('sfx') else \
            ringed_lean(ringed, P.font_file(ff), text, aim or 40)
    if not lean and c.get('lean_skew'):
        # (what its face leaves of the raw's lean)
        lean = c['lean_skew']
    if was and e.get('skew') is None and not lean and abs(was[1]) >= 0.5 and old.get('font') and \
            P.font_file(ff) == P.font_file(text_font(old)):
        # (the lean it had in the font it keeps; another font asked leans its own way)
        lean = was[1]
    if e.get('skew') is not None or lean:
        add['skew'] = round(float(e['skew'] if e.get('skew') is not None else lean), 1)
    if short_word(text) and aim and inside is not None:
        # (a word of a few letters, "H…": the layout lost it in a corner at half its size; one line at the raw's
        # size, on the balloon's middle)
        lid, nm = pg_.point_text(lang, text, ff, smaller or aim, st.get('color') or '#000000', n, st.get('stroke'), box=area)
        ys, xs = np.nonzero(inside[max(0, area[1]):area[3], max(0, area[0]):area[2]])
        cx, cy = float(xs.mean()) + max(0, area[0]), float(ys.mean()) + max(0, area[1])
        b_ = (pg_.c.run('type.info', layer=lid) or {}).get('bounds') or [0, 0, 0, 0]
        k = short_fit(inside, cx, cy, (b_[2] - b_[0]) / pg_.s, (b_[3] - b_[1]) / pg_.s, float(angle or 0), float(add.get('skew') or 0))
        if k < 1:
            # (as big as its balloon holds it turned: H2-2's "HAA" 6 at the raw's size ran out of its narrow tilted one)
            smaller = round((smaller or aim) * k, 1)
            pg_.do({'op': 'text', 'group': f'lang_{lang}', 'name': nm, 'size': smaller})
            b_ = (pg_.c.run('type.info', layer=lid) or {}).get('bounds') or [0, 0, 0, 0]
        pg_.c.run('type.edit', layer=lid, move=[cx * pg_.s - (b_[0] + b_[2]) / 2, cy * pg_.s - (b_[1] + b_[3]) / 2])
        if angle or add.get('skew'):
            # (leaned, then turned, about its middle like add_text's skew and rotate: H2-2's breath balloons' "HAA"
            # stayed level and upright)
            import agent
            t_ = (pg_.c.run('type.info', layer=lid) or {}).get('transform') or [1, 0, 0, 1, 0, 0]
            t_ = agent.skew_about(t_, float(add.get('skew') or 0), cx * pg_.s, cy * pg_.s)
            pg_.c.run('type.edit', layer=lid, transform=agent.rotate_about(t_, float(angle or 0), cx * pg_.s, cy * pg_.s))
    else:
        pg_._run('add_text', add)
    names = text_names(pg_, lang, n)
    if not names:
        return {'n': n, 'state': 'failed', 'note': 'the text was not added'}
    name = names[-1]
    lid = P.find(P.tree(pg_.c), f'lang_{lang}', name)['id']
    if (st.get('stroke') or {}).get('halo') or (st.get('stroke') or {}).get('shadow'):
        # (typeset sets the outline alone: its halo with it, the outline over it; its shadow under it)
        pg_.do({'op': 'text', 'group': f'lang_{lang}', 'name': name, 'stroke': st['stroke']})
    if h0 < 100:
        pg_.do({'op': 'text', 'group': f'lang_{lang}', 'name': name, 'hscale': h0})
    if fill and smaller:
        # (as big as the room lets it as drawn, up to the raw's size: its letters and outline on the view, the font
        # measured wider than it draws)
        b_ = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
        w = ink_width(pg_, lang, [v / pg_.s for v in b_]) if b_ else 0
        if w > 0:
            grow = round(min(aim, smaller * (area[2] - area[0]) / w) * 2) / 2
            if grow > smaller + 0.5:
                letterfit.apply(pg_, lang, name, lid, it, body, grow, h0, area, outline_between(it, float((st.get('stroke') or {}).get('size') or 0), raw_lh, aim) * pg_.s)
                smaller = grow
    moved = None
    if not e.get('box') and e.get('occlude') != 'like_raw':
        moved = centre_item(pg_, lang, name, lid, it)
    # its CHECKs fixed here, in a letterer's order (letterfit.settle); what no try fixed is answered
    got = next((x for x in pg_.texts(lang) if x['name'] == name), {})
    forced = '\n' in text or short_word(text)
    ctx = {'text': text if forced else ' '.join(text.split()), 'forced': forced, 'font_file': ff, 'aim': aim, 'sure': sure, 'hscale': h0,
           'n_raw': n_raw, 'area': area, 'block': block, 'leading': lead, 'like': like, 'outline': float((st.get('stroke') or {}).get('size') or 0),
           'syllables': syl, 'width_asked': bool(e.get('hscale'))}
    ctx['between'] = outline_between(it, ctx['outline'], raw_lh, aim)
    pg_.__dict__.setdefault('_outline', {})[name] = ctx['outline']
    fit = letterfit.settle(pg_, lang, name, it, ctx)
    if not short_word(text) and aim and not e.get('box') and e.get('occlude') != 'like_raw':
        fit = rebroken(pg_, lang, name, lid, it, ctx, fit)
        if not want_size and not want_lh:
            fit = no_speck(pg_, lang, name, lid, it, ctx, fit)
    if add.get('skew'):
        # (its lines upright again on the size and leading the fit chose, about where the fit left them: H2c-4's
        # leaned narration walked right, line by line, onto the panel's frame)
        P.upright_lines(pg_.c, lid)
    b0 = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
    if close_dots(pg_, lid, ff):
        # (its letters' middle kept where it was, then the balloon's middle again)
        P.upright_lines(pg_.c, lid)
        b1 = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
        if b0 and b1:
            pg_.c.run('type.edit', layer=lid, move=[(b0[0] + b0[2] - b1[0] - b1[2]) / 2, (b0[1] + b0[3] - b1[1] - b1[3]) / 2])
        if not e.get('box') and e.get('occlude') != 'like_raw':
            moved = centre_item(pg_, lang, name, lid, it) or moved
    occluded = occlude_text(pg_, lang, name, lid, it, occ) if e.get('occlude') == 'like_raw' else None
    if aim and not e.get('box') and not (want_size or want_lh) and not occ and (it.get('sfx') or (n_raw == 1 and '\n' not in body)):
        block_cap(pg_, lang, name, lid, it, aim, it.get('sfx'), BLOCK_CAP if it.get('sfx') or inside is None else BLOCK_CAP_ROOM)
        if it.get('sfx') and '\n' not in text:
            fitted = sound_fit(pg_, lang, name, lid, it, aim)
            if fitted:
                moved = fitted[1:]
    got = next((x for x in pg_.texts(lang) if x['name'] == name), {})
    checks = fit['checks']
    if checks and fit['tried']:
        checks.append(f"CHECK {name}: tried here: {'; '.join(fit['tried'][-6:])}. Fix with edit_text {{\"n\": {n}, …}} "
                      "(shorter words, text with \\n and point, size, hscale >= 85, dx/dy), then look")
    inf = pg_.c.run('type.info', layer=lid) or {}
    st_ = ((inf.get('runs') or [{}])[0] or {}).get('style') or {}
    hs_now = round(float(st_.get('horizontal_scale') or 1) * (100 if float(st_.get('horizontal_scale') or 1) <= 3 else 1))
    if aim and got.get('size') and got['size'] < letterfit.MIN_SIZE * aim - 0.15:
        if letterfit.too_small(got['size'], aim, sure):
            # (review calls it small by the same measure and limit: a CHECK, its fix a shorter translation, never a
            # size that takes it out of its balloon)
            fit.pop('note', None)
            checks.append(f"CHECK {name}: size {got['size']} raw px, {round(got['size'] / aim * 100)}% of the size aimed at ({size_why}), under "
                          f"{round(letterfit.SIZE_ALARM * 100)}%: no bigger size fits this text here. Fix: "
                          + letterfit.shorter_said(n, got['size'], aim, letterfit.plan_ladder(pg_, it, ' '.join(text.split()), ff, aim, sure, h0),
                                                   letterfit.room_letters(pg_, it, text, ff, aim, h0)))
        elif not fit.get('note'):
            # (under MIN_SIZE of the size aimed at, not under SIZE_LOW or aimed at less surely: said)
            fit['note'] = (f"size {got['size']} raw px, {round(got['size'] / aim * 100)}% of the size aimed at ({size_why}"
                           + ('' if sure else ", as far as the raw's letters could be measured")
                           + "): what fits this text in the balloon; a shorter translation would be bigger")
    why = (fh or {}).get('why') if fh and P.font_file(fh['font_file']) == P.font_file(ff) else ('your font' if e.get('font') else "the work's font for its role")
    if c.get('lean_skew') is not None:
        why = f"{'leaning' if P.font_leans(P.font_file(ff)) else 'upright'} like the raw's letters: the face of its family that does"
    if e.get('font') and sounding(it, role):
        # (the agent's own font for a sound effect: the pick for the raw's stroke said beside it, f8's Dummyboy, 0.83, over
        # Humbucker Nasty, 0.51)
        ph = sfx_hint(pg_, it, text)
        if ph and P.font_file(ph['font_file']) != P.font_file(ff):
            mine = next((x for x in ph.get('top') or [] if P.font_file(x[2]) == P.font_file(ff)), None)
            why = (f"your font" + (f" ({mine[1]} off the raw's stroke, its weight {mine[3]} of the raw's)" if mine and len(mine) > 3 else '')
                   + f"; the pick for the raw's stroke is {ph['family']} ({ph['score']} off): use it unless yours is clearly closer to the eye")
    lh_now = round(got['size'] * capr, 1) if got.get('size') else None
    return {'n': n, 'name': f'lang_{lang}/{name}', 'role': role, 'font': os.path.basename(ff), 'font_why': why, 'size': got.get('size'),
            'letter_height': lh_now, 'raw_letter_height': raw_lh, **({'of_raw': round(lh_now / raw_lh, 2)} if lh_now and raw_lh else {}),
            **({'size_from': size_why} if size_why != "the raw's letters" else {}), 'bold': bold, 'bold_why': bold_why,
            **({'hscale': hs_now} if hs_now and hs_now != 100 else {}),
            'lines': (got.get('text') or '').count('\n') + 1, 'bounds': got.get('bounds'), **({'centred_by': list(moved)} if moved else {}),
            **({'style': st} if st else {}), **({'angle': angle, 'angle_why': angle_why} if angle_why else {}),
            **({'skew': add['skew']} if add.get('skew') else {}),
            **({'occluded': occluded} if occluded else {}), **({'note': fit['note']} if fit.get('note') else {}),
            'state': 'check' if checks else 'ok', 'checks': checks, **({'tried': fit['tried']} if fit['tried'] and (checks or fit.get('note')) else {})}


BLOCK_CAP = (1.3, 1.2)  # a sound effect's or a one-line text's block on the art over the raw's letters' (width, height), at most
BLOCK_CAP_ROOM = (2.0, 1.2)  # ... a one-line text in a balloon, where a longer translation has room to run
BLOCK_CAP_LEAST = (0.6, 0.45)  # ... shrunk to this share at most (a text; a sound effect)


def block_cap(pg_, lang, name, lid, it, aim, sfx=False, cap=BLOCK_CAP):
    """A text on the art no bigger than the raw's letters' block, about its own middle: small letters measured by their
    tall ones set a "Zas" for "Swip" 2.6 times the human's, a "¿quién?" for "who" 5 times as wide."""
    b = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
    t = next((x for x in pg_.texts(lang) if x['name'] == name), {})
    tb = it['text_box']
    # (one line as it ended: settle may have broken it, and a block of lines has its balloon to fit)
    if not b or not t.get('size') or (not sfx and '\n' in (t.get('text') or '')):
        return
    w, h = (b[2] - b[0]) / pg_.s, (b[3] - b[1]) / pg_.s
    # (a sound's one word: its height alone, sound_fit gives it its room on the raw's letters)
    wide = float('inf') if sfx and '\n' not in (t.get('text') or '') else cap[0] * (tb[2] - tb[0])
    k = max(w / max(1.0, wide), h / max(1.0, cap[1] * (tb[3] - tb[1])))
    if k <= 1.02:
        return
    size = round(max(t['size'] / k, BLOCK_CAP_LEAST[1 if sfx else 0] * aim), 1)
    if size >= t['size']:
        return
    pg_.do({'op': 'text', 'group': f'lang_{lang}', 'name': name, 'size': size})
    b2 = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
    if b2:
        pg_.c.run('type.edit', layer=lid, move=[(b[0] + b[2] - b2[0] - b2[2]) / 2, (b[1] + b[3] - b2[1] - b2[3]) / 2])
    if sfx:
        centre_item(pg_, lang, name, lid, it)


SOUND_MARGIN = 0.3  # a sound's room: the raw's letters (closed over their gaps) and this many letter heights of empty ground round them
SOUND_LEAST = 0.7   # ... a longer word shrunk to this share at most to fit there before it spills
SOUND_LAST = 0.6    # ... and to this share at most to keep its spill off the drawing
SOUND_SPILL = 0.06  # ... its box this share out of that room at most: it fits
SOUND_ART = 0.01    # ... and this share of it on the drawing at most
SOUND_CLEAR = 0.1   # its letters' height kept clear of the drawing
SOUND_SLOPE = 8.0   # degrees the raw word's long axis is off a sound's turn: tried along it too
DRAWING_STD = 20.0  # grey levels a ground varies within 15 px, blurred past a screentone's dots: the drawing's lines (an eye, a hand), not an empty ground


def drawing(gray):
    """Where a ground is the drawing (a face's eyes and nose, a hand's outline, a panel's border), not an empty one (a flat or screened tone, a black
    mass of hair): its grey, blurred past a screentone's dots, varies past DRAWING_STD within a few px. -> bool mask like gray."""
    gb = cv2.blur(gray, (5, 5)).astype(np.float32)
    mu = cv2.blur(gb, (15, 15))
    sd = np.sqrt(np.maximum(cv2.blur(gb * gb, (15, 15)) - mu * mu, 0))
    return cv2.morphologyEx((sd > DRAWING_STD).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0


TOOK = 40  # grey levels a clean is off the raw: what it took of the raw's letters


def took(raw_g, clean_g, box):
    """What a clean took of the raw's letters in their box (grey views of one crop, box in its px): the measure of outlined letters reads their fills
    alone, Fire Punch p010's white "BOP" outlined on the hair. -> bool mask like the views."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    z = np.zeros(raw_g.shape, bool)
    z[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    d = np.abs(cv2.blur(raw_g, (3, 3)).astype(np.int16) - cv2.blur(clean_g, (3, 3)).astype(np.int16)) > TOOK
    return cv2.morphologyEx((d & z).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def sound_core(ink, lh, art):
    """A sound's room: where the raw's letters were (`ink`, bool; closed over the gaps between them) and SOUND_MARGIN of their height (`lh`) round
    them on empty ground (`art`: drawing's). -> bool mask like ink."""
    k = max(3, int(lh)) | 1
    shut = textmask.round_morph(ink, 'close', k)
    r = max(1, int(SOUND_MARGIN * lh))
    near = textmask.round_morph(shut, 'dilate', 2 * r + 1)
    return shut | (near & ~art)


def box_poly(c, u, w, h):
    """A turned box's corners: middle `c`, running along unit `u`, w long and h across."""
    v = np.array([-u[1], u[0]])
    return np.array([c + u * a * w / 2 + v * b * h / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], np.float32)


def others_room(items, it, at, shape, clear):
    """Where the page's other texts are (bool, a crop of `shape` from raw px `at`): each balloon's ellipse in its box, each other item's words'
    box, `clear` px round them: what a sound never lies over."""
    out = np.zeros(shape, np.uint8)
    x0, y0 = at
    for o in items:
        if o is it or o.get('n') == it.get('n'):
            continue
        bb = o.get('balloon_box')
        if bb:
            cx, cy = (bb[0] + bb[2]) / 2 - x0, (bb[1] + bb[3]) / 2 - y0
            cv2.ellipse(out, (int(cx), int(cy)), (int((bb[2] - bb[0]) / 2 + clear), int((bb[3] - bb[1]) / 2 + clear)), 0, 0, 360, 1, -1)
        tb = o.get('text_box')
        if tb:
            cv2.rectangle(out, (int(tb[0] - x0 - clear), int(tb[1] - y0 - clear)), (int(tb[2] - x0 + clear), int(tb[3] - y0 + clear)), 1, -1)
    return out > 0


def letters_row(m):
    """The slope (degrees, + clockwise) of the line along a word's letters' tops, when it has three letters apart at
    least, each a good share of the tallest: a word stepping down letter by letter (Fire Punch p001's THOK, its letters
    upright, its row 25° down) whose ink's long axis is a letter's own. -> degrees or None."""
    n, _, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n < 4:
        return None
    top = st[1:, cv2.CC_STAT_HEIGHT].max()
    big = st[1:, cv2.CC_STAT_AREA].max()
    ok = [i for i in range(1, n) if st[i, cv2.CC_STAT_HEIGHT] >= 0.5 * top and st[i, cv2.CC_STAT_AREA] >= 0.2 * big]
    if len(ok) < 3:
        return None
    # (along their tops: a word's foot may be cut by the page or its panel, THOK's T and H run off the page)
    xs, ys = cen[ok, 0], st[ok, cv2.CC_STAT_TOP].astype(float)
    if np.ptp(xs) < 0.5 * top:
        return None
    return float(np.degrees(np.arctan(np.polyfit(xs, ys, 1)[0])))


def solid_place(pg_, lang, name, lid, t, b, ang, w, h, pts, row):
    """A big sound drawn solid, its whole word cleaned: its translation laid over the word's own place, the room its
    letters left, along their row (letters_row, when it is off its turn) and as long as the word at most, centred on it
    (sound_fit's search for room round it set THOK's ¡TOC! level on the hatching beside it, then over the drawing above).
    `pts`: the raw word's ink (raw px), `b`, `w`, `h`, `ang`: the text's bounds, length, height and turn as set. -> (share of
    its size, dx, dy)."""
    import agent
    a_ = row if row is not None and abs(row - ang) >= SOUND_SLOPE and abs(row) <= 60 else ang
    u = np.array([np.cos(np.radians(a_)), np.sin(np.radians(a_))])
    v = np.array([-u[1], u[0]])
    pu, pv = pts @ u, pts @ v
    long_, tall_ = float(np.ptp(pu)), float(np.ptp(pv))
    k_ = float(min(1.0, SOLID_FILL * long_ / max(1.0, w), SOLID_FILL * tall_ / max(1.0, h)))
    c = u * (pu.min() + pu.max()) / 2 + v * (pv.min() + pv.max()) / 2
    if k_ < 0.99:
        pg_.do({'op': 'text', 'group': f'lang_{lang}', 'name': name, 'size': round(t['size'] * k_, 1)})
    if abs(a_ - ang) >= 0.5:
        b1 = (pg_.c.run('type.info', layer=lid) or {})
        bb = b1.get('bounds') or [0, 0, 0, 0]
        pg_.c.run('type.edit', layer=lid, transform=agent.rotate_about(b1.get('transform') or [1, 0, 0, 1, 0, 0], a_ - ang, (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2))
    b2 = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
    if not b2:
        return None
    b2 = [x / pg_.s for x in b2]
    dx, dy = c[0] - (b2[0] + b2[2]) / 2, c[1] - (b2[1] + b2[3]) / 2
    dx, dy = on_page(dx, b2, pg_.W, 0), on_page(dy, b2, pg_.H, 1)
    if abs(dx) >= 1 or abs(dy) >= 1:
        pg_.c.run('type.edit', layer=lid, move=[dx * pg_.s, dy * pg_.s])
    return round(k_, 2), round(float(dx)), round(float(dy))


SOLID_FILL = 0.95  # solid_place: a big sound's translation this share of its raw word's length (and height) at most


def sound_panel(raw, m, ax, ay):
    """The panel a sound's letters (`m`, 0/1 at (ax, ay), raw px) lie in: found from their middle, or from the light just round
    them when their middle is ink (THOK's H: none was found, and ¡TOC! went past the panel's border). -> agent.find_panel's or None."""
    import agent
    cx, cy = ax + m.shape[1] / 2, ay + m.shape[0] / 2
    pn = agent.find_panel(raw, cx, cy)
    if pn:
        return pn
    g = cv2.cvtColor(raw[ay:ay + m.shape[0], ax:ax + m.shape[1]], cv2.COLOR_BGR2GRAY)
    m8 = (m > 0).astype(np.uint8)
    ring = (cv2.dilate(m8, np.ones((15, 15), np.uint8)) > 0) & (cv2.dilate(m8, np.ones((5, 5), np.uint8)) == 0) & (g >= 200)
    ys, xs = np.nonzero(ring)
    if not len(xs):
        return None
    # (the light points nearest the middle first, a few of them)
    order = np.argsort((xs + ax - cx) ** 2 + (ys + ay - cy) ** 2)
    for i in order[::max(1, len(order) // 6)][:6]:
        pn = agent.find_panel(raw, float(xs[i] + ax), float(ys[i] + ay))
        if pn:
            b = pn['box']
            if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]:
                return pn
    return None


def sound_fit(pg_, lang, name, lid, it, aim):
    """A sound's one word kept where the raw's letters were (sound_core): no face, eye or hand under it (Fire Punch p010's ¡MUAK! across the boy's
    eye, ¡FRUF! onto the hand, set 2.5 times the raw word's width). Placed from where the raw's word starts, level or along the raw word's own slope
    ("SMEK" stepping down the hair; a word of three letters at least: one letter's long axis is its shape); a longer word shrinks, to SOUND_LEAST of the size aimed at (`aim`) at most, to fit there; past that it spills
    only on empty ground, as little of the drawing under it as can be. -> (share of its size, dx, dy) or None (no measure)."""
    import sfxfit
    import agent
    t = next((x for x in pg_.texts(lang) if x['name'] == name), {})
    b = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
    if not b or not t.get('size') or '\n' in (t.get('text') or ''):
        return None
    got = sfxfit.letters_mask(pg_.raw, it['text_box'])
    if not got:
        return None
    m, (ax, ay), _ = got
    b = [v / pg_.s for v in b]
    ang = float(t.get('rotation') or 0)
    cs = turned_corners(b, ang)
    tu = np.array(cs[1], float) - np.array(cs[0], float)
    w = float(np.hypot(*tu))
    h = float(np.hypot(*(np.array(cs[2], float) - np.array(cs[0], float))))
    if w < 4 or h < 4 or m.sum() < 20:
        return None
    lh = float(((sfxfit.measure(pg_.raw, it) or {}).get('stroke') or {}).get('h') or h)
    # (the crop: the raw's word and a word as long again round it)
    reach = int(max(w, h) + 2 * lh)
    X0, Y0 = max(0, int(ax - reach)), max(0, int(ay - reach))
    X1, Y1 = min(pg_.W, int(ax + m.shape[1] + reach)), min(pg_.H, int(ay + m.shape[0] + reach))
    ink = np.zeros((Y1 - Y0, X1 - X0), bool)
    ink[ay - Y0:ay - Y0 + m.shape[0], ax - X0:ax - X0 + m.shape[1]] = m > 0
    letters = ink.copy()
    ground = pg_.ground_gray()[Y0:Y1, X0:X1]
    ink |= took(cv2.cvtColor(pg_.raw[Y0:Y1, X0:X1], cv2.COLOR_BGR2GRAY), ground, [v - o for v, o in zip(it['text_box'], (X0, Y0, X0, Y0))])
    # (a little clear of the drawing: an "!" set against the boy's eye)
    cl_ = max(3, int(SOUND_CLEAR * lh)) | 1
    art = textmask.round_morph(drawing(ground), 'dilate', cl_) & ~ink
    pn = sound_panel(pg_.raw, m, ax, ay)
    if pn:
        # (past its panel's border is never room, unless the raw's own word crosses it)
        inside = np.zeros(art.shape, np.uint8)
        cv2.fillPoly(inside, [(np.array(pn['polygon'], np.int32).reshape(-1, 2) - [X0, Y0]).astype(np.int32)], 1)
        art |= (cv2.erode(inside, np.ones((2 * PANEL_CLEAR + 1,) * 2, np.uint8)) == 0) & ~ink
    # (another item's balloon or words are never room, however empty the clean left them: FP p005's ¡POM! over the next balloon's "...BUENO.")
    art |= others_room(items_of(pg_).values(), it, (X0, Y0), art.shape, cl_) & ~ink
    core = sound_core(ink, lh, art)
    # (a spill stays by the raw's letters: past a letter's height from their room is as bad as the drawing, a face's flat cheek too)
    r_ = int(lh) | 1
    near = textmask.round_morph(core, 'dilate', 2 * r_ + 1)
    q = max(1, int(lh / 16))
    hq, wq = (Y1 - Y0) // q, (X1 - X0) // q
    sm = lambda a: cv2.resize(a.astype(np.float32), (wq, hq), interpolation=cv2.INTER_AREA)
    maps = [sm(~core), sm(art & ~core), sm(art | ~near)]
    # (its own letters and outline as drawn, over the ground under them)
    bi = [int(v) for v in b]
    view = pg_.type_box(lang, bi)
    under = pg_.ground_gray()[bi[1]:bi[3], bi[0]:bi[2]]
    gv = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY) if view.ndim == 3 else view
    if gv.shape != under.shape or not gv.size:
        return None
    glyph = (np.abs(gv.astype(np.int16) - under.astype(np.int16)) > 30).astype(np.float32)
    if glyph.sum() < 20:
        return None
    # (the raw word's own letters for its slope and start: what the clean took round them may be a redrawn patch of the drawing)
    ys, xs = np.nonzero(letters)
    pts = np.stack([xs, ys], 1).astype(float)
    mid = pts.mean(0)
    if textmask.solid_word(pg_.raw, it) is not None:
        return solid_place(pg_, lang, name, lid, t, b, ang, w, h, pts + [X0, Y0], letters_row(letters))

    def turns():
        # (its own turn; the raw word's slope when it has one its turn hasn't: its letters' row, then its ink's long axis)
        yield ang, tu / w
        row = letters_row(letters)
        if row is not None and abs(row - ang) >= SOUND_SLOPE and abs(row) <= 60 and len(re.sub(r'\W', '', t.get('text') or '')) >= 3:
            yield row, np.array([np.cos(np.radians(row)), np.sin(np.radians(row))])
        d = np.linalg.svd(pts - mid, full_matrices=False)[2][0]
        d = d if d[0] >= 0 else -d
        a_w = float(np.degrees(np.arctan2(d[1], d[0])))
        if abs(a_w - ang) >= SOUND_SLOPE and abs(a_w) <= 60 and len(re.sub(r'\W', '', t.get('text') or '')) >= 3:
            yield a_w, d

    def shares(a_, k_):
        # (each of the maps' share under its letters, its middle at each px of the crop (crop px / q), turned by a_ - its turn and k_ its size)
        g = cv2.resize(glyph, None, fx=k_ / q, fy=k_ / q, interpolation=cv2.INTER_AREA)
        if abs(a_ - ang) >= 0.5:
            hh, ww = g.shape
            side = int(np.hypot(hh, ww)) + 2
            g = cv2.copyMakeBorder(g, (side - hh) // 2, side - hh - (side - hh) // 2, (side - ww) // 2, side - ww - (side - ww) // 2, cv2.BORDER_CONSTANT, value=0)
            g = cv2.warpAffine(g, cv2.getRotationMatrix2D((side / 2, side / 2), -(a_ - ang), 1.0), (side, side))
        if g.sum() < 1:
            return None
        g = g / g.sum()
        ph, pw = g.shape[0] // 2 + 1, g.shape[1] // 2 + 1
        # (past the crop is no room)
        return [cv2.filter2D(cv2.copyMakeBorder(m_, ph, ph, pw, pw, cv2.BORDER_CONSTANT, value=1.0), -1, g)[ph:ph + hq, pw:pw + wq] for m_ in maps]

    def nearest(ok, u, k_):
        # (of the places `ok`, the one nearest where the raw's word starts, its start there)
        p_ = (pts - mid) @ u
        want = (mid + u * p_.min() + u * w * k_ / 2) / q
        yy, xx = np.nonzero(ok)
        if not len(xx):
            return None
        i = int(np.argmin((xx - want[0]) ** 2 + (yy - want[1]) ** 2))
        return np.array([xx[i], yy[i]], float) * q, float(np.hypot(xx[i] - want[0], yy[i] - want[1])) * q
    least = min(1.0, SOUND_LEAST * aim / t['size']) if aim else 1.0
    ks = [k_ for k_ in np.arange(1.0, 0.0, -0.05) if k_ >= least - 1e-6] or [1.0]
    best = None
    for k_ in ks:
        # (the biggest it fits at; of its turns that fit at that size, the one set nearest where the raw's word starts: THOK's
        # ¡TOC! fitted level only far right of its letters, past the panel, and along their row where they are)
        for a_, u in turns():
            sh = shares(a_, k_)
            got = nearest((sh[0] <= SOUND_SPILL) & (sh[1] <= SOUND_ART), u, k_) if sh else None
            if got and (best is None or got[1] < best[3] - q):
                best = (k_, a_, got[0], got[1])
        if best:
            break
    if best is None:
        # (it doesn't fit there even at its least: spilled on the empty ground by the raw's letters, as little of the drawing under it as can be)
        # (a little smaller first, SOUND_LAST of the size aimed at, where that keeps it off the drawing)
        tries = []
        for k_ in [ks[-1]] + [ks[-1] - d_ for d_ in (0.05, 0.1) if aim and t['size'] * (ks[-1] - d_) >= SOUND_LAST * aim - 1e-6]:
            for a_, u in turns():
                sh = shares(a_, k_)
                if sh:
                    low = sh[2] <= sh[2].min() + 0.005
                    got = nearest(low & (sh[0] <= sh[0][low].min() + 0.02), u, k_)
                    if got:
                        tries.append((float(sh[2].min()), -k_, got[1], (k_, a_, got[0], got[1])))
            if tries and min(x[0] for x in tries) <= SOUND_ART:
                break
        if not tries:
            return None
        best = min(tries, key=lambda x: (x[0] > SOUND_ART, x[1] if min(y[0] for y in tries) <= SOUND_ART else 0, x[0], x[2]))[3]
    k_, a_, c, _ = best
    if k_ < 0.99:
        pg_.do({'op': 'text', 'group': f'lang_{lang}', 'name': name, 'size': round(t['size'] * k_, 1)})
    if abs(a_ - ang) >= 0.5:
        b1 = (pg_.c.run('type.info', layer=lid) or {})
        bb = b1.get('bounds') or [0, 0, 0, 0]
        pg_.c.run('type.edit', layer=lid, transform=agent.rotate_about(b1.get('transform') or [1, 0, 0, 1, 0, 0], a_ - ang, (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2))
    b2 = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
    if not b2:
        return None
    b2 = [x / pg_.s for x in b2]
    dx, dy = c[0] + X0 - (b2[0] + b2[2]) / 2, c[1] + Y0 - (b2[1] + b2[3]) / 2
    dx, dy = on_page(dx, b2, pg_.W, 0), on_page(dy, b2, pg_.H, 1)
    if abs(dx) >= 1 or abs(dy) >= 1:
        pg_.c.run('type.edit', layer=lid, move=[dx * pg_.s, dy * pg_.s])
    return round(float(k_), 2), round(float(dx)), round(float(dy))


SPECK = 0.5  # of the size aimed at: under this a text is a speck, however it fits


def no_speck(pg_, lang, name, lid, it, ctx, fit):
    """A text no layout fits in a room detect read too narrow ("¡SAN DIEGO! ¡NUEVA YORK!" in one line at a fifth of the raw's
    letters): at this share of them, in lines, on a room half as big again; review says if it crosses."""
    import letterfit
    t = next((x for x in pg_.texts(lang) if x['name'] == name), {})
    aim, area = ctx['aim'], ctx['area']
    if not t.get('size') or t['size'] >= SPECK * aim or len(ctx['text'].split()) < 2:
        return fit
    cx, cy, hw, hh = (area[0] + area[2]) / 2, (area[1] + area[3]) / 2, 0.8 * (area[2] - area[0]), 0.8 * (area[3] - area[1])
    wide = [int(cx - hw), int(cy - hh), int(cx + hw), int(cy + hh)]
    size = round(SPECK * aim, 1)
    body, _ = broken_text(' '.join(ctx['text'].split()), ctx['font_file'], size, wide, ctx.get('n_raw') or 3, 'box', leading=ctx.get('leading') or 1.15)
    if '\n' not in body:
        return fit
    letterfit.apply(pg_, lang, name, lid, it, body, size, ctx.get('hscale') or 100, wide, float(ctx.get('between', ctx.get('outline')) or 0) * pg_.s)
    centre_item(pg_, lang, name, lid, it)
    fit = dict(fit, note=f"size {size} raw px, {round(100 * SPECK)}% of the size aimed at, in lines past what detect read as its room: look at it")
    return fit


def laugh_stack(it, text):
    """A sound effect's one word the raw stacks in three lines or more, broken at its syllables like them ("FU- / WA- / HA- /
    HA!!": set whole across the art, turned): its lines, or None."""
    ls, tb = it.get('lines') or [], it['text_box']
    if '\n' in text or len(text.split()) != 1 or len(ls) < 3 or tb[3] - tb[1] < 1.2 * (tb[2] - tb[0]):
        return None
    cuts = syllable_cuts(text, 2)
    if len(cuts) < 2:
        return None
    parts = [text[a:b] for a, b in zip([0] + cuts, cuts + [len(text)])]
    return '\n'.join(p + '-' for p in parts[:-1]) + '\n' + parts[-1]


def achromatic(color):
    """Whether a hint's colour is black, white or a grey."""
    # (no colour read: not known to be, SBR's red "¡SAN DIEGO!" has none and its narrow heavy face fits its balloon)
    if not color:
        return False
    try:
        c = _rgb(color)
    except Exception:  # noqa: BLE001
        return False
    return max(c) - min(c) < FILL_CHROMA


def hint_kept(fh, it, text, role_font, page):
    """A font hint letter_item takes for words, or None for the role's font. A work's texts are in its fonts, a typesetter
    changes one with a reason: Hiyoku's narration went to Wurmics Bravo and Astounder Squared, "as heavy" as black letters
    measured with their ring; AKHBAR for letters the raw's words have and these don't; one balloon of six to its own face."""
    same = P.font_file(fh['font_file']) == P.font_file(role_font)
    if same:
        return fh
    if fh.get('heavy') and achromatic((it.get('hint') or {}).get('color')):
        return None
    if 'lacks letters' in str(fh.get('why')) and not P.missing_glyphs(role_font, P.stand_in_marks(role_font, text)):
        return None
    if int(it['n']) in (page.get('no_hint') or ()):
        return None
    return fh


ALIKE_LH = 1.12  # the raw's letter heights within this of each other, on a page, in one role: one size
ALIKE_LEAST = 3  # ... texts at least


def lone_hints(pg_, items):
    """The texts whose font hint is theirs alone among three or more of a role on the page: {n}. One kind, one face; the
    coloured heavy lettering a raw sets apart keeps its own."""
    its = items_of(pg_)
    page_lh = page_letter_height(its.values())
    picks = {}
    for e in items:
        it = its.get(int(e['n'])) if e.get('n') is not None else None
        if not it or it.get('sfx') or it.get('sign') or it.get('hand') or e.get('font') or short_word(str(e.get('text') or '')):
            continue
        role = e.get('role') or item_role(it, page_lh, boxed(pg_.raw, it), pg_.raw)
        fh = font_hint_of(pg_, it, role)
        if not (fh and fh.get('heavy') and not achromatic((it.get('hint') or {}).get('color'))):
            picks.setdefault(role, []).append((int(e['n']), P.font_file(fh['font_file']) if fh and not fh.get('hand') else None))
    out = set()
    for g in picks.values():
        if len(g) >= ALIKE_LEAST:
            out |= {n for n, f in g if f and sum(1 for _, o in g if o == f) * 2 < len(g)}
    return out


def alike_heights(pg_, items, lang):
    """One letter height for the texts a page's raw letters alike, by role: {n: height}. Same kind, same size, as a
    typesetter's; a balloon or two apart stays its own."""
    its, rows = items_of(pg_), {}
    page_lh = page_letter_height(its.values())
    roles = P.font_roles(pg_.project)
    for e in items:
        it = its.get(int(e['n'])) if e.get('n') is not None else None
        if not it or it.get('sfx') or it.get('sign') or it.get('hand') or it['kind'] != 'balloon' or e.get('size') or e.get('letter_height') or short_word(str(e.get('text') or '')):
            continue
        role = e.get('role') or item_role(it, page_lh, boxed(pg_.raw, it), pg_.raw)
        inside = balloon_inside(pg_.raw, it)
        ground, spread = item_ground(pg_.raw, it, inside)
        lh, sure = raw_height(pg_, it, role, inside, ground, spread)
        if lh and sure and role in roles:
            rows.setdefault(role, []).append((float(lh), int(e['n'])))
    out = {}
    for g in rows.values():
        g.sort()
        i = 0
        while i < len(g):
            j = i
            while j + 1 < len(g) and g[j + 1][0] <= ALIKE_LH * g[i][0]:
                j += 1
            if j - i + 1 >= ALIKE_LEAST:
                mid = float(np.median([x[0] for x in g[i:j + 1]]))
                out.update({x[1]: mid for x in g[i:j + 1]})
            i = j + 1
    return out


def hscale_of(pg_, lid):
    """A text layer's letter width, % (Capishot answers a share or a percentage)."""
    st = (((pg_.c.run('type.info', layer=lid) or {}).get('runs') or [{}])[0] or {}).get('style') or {}
    v = float(st.get('horizontal_scale') or 1)
    return round(v * (100 if v <= 3 else 1))


def rebroken(pg_, lang, name, lid, it, ctx, fit):
    """A text that ended under MIN_SIZE of the size aimed at or as a thin column (what review rejects, letterfit.thin),
    its lines the agent's or the first layout's, set again broken to the room like the raw's when letter_items'
    ladder plans that bigger or wider (letterfit.plan_ladder, review's fixes) and the view shows no more CHECKs; else
    as it was (f8: "¿QUÉ…?" on a first line where the room narrows, the text narrowed to 85 and small). -> settle's
    answer."""
    import letterfit
    t = next((x for x in pg_.texts(lang) if x['name'] == name), {})
    aim, sure = ctx['aim'], ctx['sure']
    if not t.get('size') or not t.get('bounds'):
        return fit
    small = bool(sure) and t['size'] < letterfit.MIN_SIZE * aim - 0.15
    n_t = (t.get('text') or '').count('\n') + 1
    seen = letterfit.block_share(t['bounds'], it)
    was_thin = bool(ctx.get('block')) and letterfit.thin(*seen, n_t)
    if not (small or was_thin):
        return fit
    # (letters stacked one under the other are the stack's lines, not a text to break again)
    if stacked(ctx['text']):
        return fit
    one = ' '.join(ctx['text'].split())
    # (its lines like the raw's when a size near the raw's has them, as review's plan: yeo p001's 12-line caption,
    # like the raw's 11, went back to 14 at the raw's size)
    p = letterfit.plan_ladder(pg_, it, one, ctx['font_file'], aim, sure, ctx.get('hscale') or 100, like_only=True, syllables=ctx.get('syllables'))
    if not p or p['low']:
        p = letterfit.plan_ladder(pg_, it, one, ctx['font_file'], aim, sure, ctx.get('hscale') or 100, syllables=ctx.get('syllables'))
    keep = dict(t, hscale=hscale_of(pg_, lid))
    if not p or not (p['size'] > t['size'] + 0.05 or (was_thin and letterfit.wider(p, it, keep, ctx['font_file'], seen[0]))):
        return fit
    # (a word cut only to set it bigger, when it fits whole at what a typesetter shrinks to)
    if t['size'] >= letterfit.hyphen_floor(one) * aim - 0.15 and re.search(r'[^\W\d_]-\n', p['text']) and not re.search(r'[^\W\d_]-\n', t.get('text') or ''):
        return fit
    ol = float(ctx.get('between', ctx.get('outline')) or 0) * pg_.s
    letterfit.apply(pg_, lang, name, lid, it, p['text'], p['size'], p['hscale'], ctx['area'], ol)
    fit2 = letterfit.settle(pg_, lang, name, it, dict(ctx, text=one, forced=False))
    t2 = next((x for x in pg_.texts(lang) if x['name'] == name), {})
    thin2 = letterfit.thin(*letterfit.block_share(t2['bounds'], it), (t2.get('text') or '').count('\n') + 1) if t2.get('bounds') else True
    if t2.get('size') and len(fit2['checks']) <= len(fit['checks']) and (t2['size'] > t['size'] + 0.05 or (was_thin and not thin2 and t2['size'] >= t['size'] - 0.05)):
        why = 'smaller than the raw\'s letters' if small else 'a thin column where the raw\'s block is wide'
        fit2['note'] = (f"{'your line breaks' if ctx['forced'] else 'its first lines'} made it {why} (size {t['size']}); broken again to the balloon's shape like the raw's, "
                        f"size {t2['size']}" + (f"; {fit2['note']}" if fit2.get('note') else ''))
        return fit2
    # (theirs back, where it was)
    letterfit.apply(pg_, lang, name, lid, it, keep['text'], keep['size'], keep['hscale'], ctx['area'], ol)
    b1 = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
    b0 = keep['bounds']
    if b1:
        pg_.c.run('type.edit', layer=lid, move=[(b0[0] + b0[2]) / 2 * pg_.s - (b1[0] + b1[2]) / 2, (b0[1] + b0[3]) / 2 * pg_.s - (b1[1] + b1[3]) / 2])
    return fit


def occlude_text(pg_, lang, name, lid, it, occ, anchor=True):
    """A text hidden where the raw's drawing covers the item's letters (sfxfit.occluder's `occ`): set on the side
    they show (`anchor`: its letters' edge where the raw's start, their middle at theirs), then faded to nothing past
    the edge. -> {side, edge, hidden (the fade's answer), look (the box to compare)} or what was found."""
    if not occ:
        return {'hidden': "nothing in the raw covers its letters (no edge where they stop short against the drawing): not hidden"}
    b = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
    L = occ['letters']
    if anchor and b:
        s = pg_.s
        bx = [v / s for v in b]
        dx = (L[0] - bx[0]) if occ['side'] == 'right' else (L[2] - bx[2]) if occ['side'] == 'left' else ((L[0] + L[2]) - (bx[0] + bx[2])) / 2
        dy = (L[1] - bx[1]) if occ['side'] == 'bottom' else (L[3] - bx[3]) if occ['side'] == 'top' else ((L[1] + L[3]) - (bx[1] + bx[3])) / 2
        pg_.c.run('type.edit', layer=lid, move=[dx * s, dy * s])
    # (a drawing's edge is sharp: a hard mask, its outline cut with it; the fade's soft edge left a white rim on the
    # wall, and the outline drawn along the cut read as a fade, q14)
    said = pg_.run('fade', {'lang': lang, 'name': name, 'shapes': [occ['polygon']], 'density': 100, 'hard': True})
    t = next((x for x in pg_.texts(lang) if x['name'] == name), {})
    bb = t.get('bounds') or L
    pad = 0.3 * max(bb[2] - bb[0], bb[3] - bb[1])
    look = [int(max(0, min(bb[0], L[0]) - pad)), int(max(0, min(bb[1], L[1]) - pad)), int(min(pg_.W, max(bb[2], L[2]) + pad)), int(min(pg_.H, max(bb[3], L[3]) + pad))]
    return {'side': occ['side'], 'edge': occ['edge'], 'hidden': said if isinstance(said, str) else 'faded',
            'look': f"compare bx={','.join(str(v) for v in look)} (view {lang}): the raw and this text side by side"}


def occlude(pg_, a):
    """The occlude tool: an item's text in `lang` hidden like the raw (occlude_text), where it is now."""
    import sfxfit
    lang = a.get('lang') or base_lang(pg_.project)
    it = item(pg_, a['n'])
    names = text_names(pg_, lang, int(it['n']))
    if not names:
        raise ValueError(f"item {it['n']} has no text in {lang}: letter it first (letter_items with occlude \"like_raw\")")
    lid = P.find(P.tree(pg_.c), f'lang_{lang}', names[-1])['id']
    lh = float((it.get('hint') or {}).get('letter_height') or 0) or None
    got = occlude_text(pg_, lang, names[-1], lid, it, sfxfit.occluder(pg_.raw, it['text_box'], lh), anchor=bool(a.get('anchor')))
    # (in words, the API's `said`: a JSON with no summary answered empty, CMP2's Opus didn't know if it did anything)
    said = (f"hid lang_{lang}/{names[-1]} where the raw's drawing covers its letters (the cover on its {got['side']}); "
            f"{got['look']}" if got.get('side') else f"nothing changed: {got['hidden']}")
    return json.dumps({'summary': said, 'n': it['n'], 'name': f'lang_{lang}/{names[-1]}', **got}, ensure_ascii=False)


DOTS = set('.…·‥ ')


def close_dots(pg_, lid, ff):
    """A line of dots alone ("…" under "CIERTO") set as near the line above as a line's gap: at the text's leading
    it hung a line of capitals below them, and centred, the text sat low in its balloon. -> True when moved."""
    inf = pg_.c.run('type.info', layer=lid) or {}
    text, lines = inf.get('text') or '', inf.get('lines') or []
    st = ((inf.get('runs') or [{}])[0] or {}).get('style') or {}
    size, lead = float(st.get('size_pt') or 0), float(st.get('leading_pt') or 0)
    if len(lines) < 2 or not size:
        return False
    import fontpick
    capr = fontpick.cap_ratio(P.font_file(ff))
    lead = lead or 1.15 * size
    # (the gap above a line of capitals is its leading less their height; a dot stands a fifth of their height)
    close = round(max(0.3 * size, lead - capr * size + 0.2 * capr * size), 2)
    done = False
    for ln in lines[1:]:
        s_, e_ = int(ln['start']), int(ln['end'])
        if text[s_:e_].strip() and set(text[s_:e_].strip('\n')) <= DOTS:
            pg_.c.run('type.setStyle', layer=lid, range=[s_, e_], leading=close)
            done = True
    return done


BALLOON_TILT = 8  # degrees: a balloon's lines tilted past this are lettered turned like them (review's balloon angle check)
FOOT_TILT = 8     # degrees: a row of letters whose feet lie on a line this steep is turned like it
LINE_TILT = 5     # degrees: one short line of small letters (sfxfit.line_angle, sure) tilted past this is turned like it


def item_angle(pg_, it, e, role):
    """The angle an item is lettered at (degrees, + clockwise): the agent's `rotate`; for a SFX or lettering on the
    art, the raw's letters' when their estimates agree (sfxfit.raw_angle; a tilted "Shut" came out as an upright
    "Clac"), detect's hint when there are too few letters to measure; a balloon's lines' when clearly tilted; one
    line of small letters (a breath balloon's "HAH") like its raw's (line_tilt); level otherwise. -> (angle, why or None)."""
    if e.get('rotate') is not None:
        return float(e['rotate']), 'yours'
    if it.get('hand') and it.get('quads'):
        t = P.block_tilt(it)
        if t is not None:
            return t, "the raw's handwritten lines' (the OCR's lines, tilted alike)"
    if it['kind'] == 'balloon' and not it.get('sfx') and role != 'sound':
        # (a balloon's lines clearly tilted alike, as far as review calls a balloon's angle off: turned like them, as
        # a SFX is; a few degrees of the OCR's quads on level lettering stay level)
        t = P.block_tilt(it) if it.get('quads') else None
        if t is not None and abs(t) >= BALLOON_TILT:
            return t, "the raw's lines' (the OCR's lines, tilted alike)"
        return line_tilt(pg_, it) or (0.0, None)
    import sfxfit
    try:
        m = sfxfit.raw_angle(pg_.raw, it['text_box'])
    except Exception as ex:  # noqa: BLE001
        pg_.log(f'raw angle: {ex}')
        m = None
    # (a word's feet on one straight line beat a guess of its band's: a printed word on a turned card or a score sheet)
    # (one row of letters, what its feet can say; a block's stair of lines reads as a slope)
    tb_ = it['text_box']
    one = '\n' not in str(it.get('text') or '').strip() and len(it.get('lines') or []) <= 1 and len(str(it.get('text') or '').strip()) >= 4 and tb_[2] - tb_[0] >= 1.2 * (tb_[3] - tb_[1])
    foot = sfxfit.baseline_angle(pg_.raw, tb_) if one else None
    if foot and foot['letters'] >= sfxfit.BASE_LEAST and 2 * foot['letters'] >= foot['of'] and abs(foot['angle']) >= FOOT_TILT:
        return foot['angle'], f"the raw's letters' feet ({foot['letters']} of {foot['of']} on one line)"
    if m and m['sure']:
        return m['angle'], f"the raw's letters' (their baseline, band and rows: {', '.join(str(v) for v in m['estimates'])})"
    if not it.get('sfx') and len(it.get('quads') or it.get('lines') or []) <= 1:
        # (a caption's light letters in a thick dark outline: measured on their fills, H2-1's "Excitement" tilted 10°
        # came out level, the outline's ink unsure)
        try:
            f = sfxfit.fill_angle(pg_.raw, it['text_box'])
        except Exception as ex:  # noqa: BLE001
            pg_.log(f'fill angle: {ex}')
            f = None
        if f and f['sure']:
            return f['angle'], f"the raw's outlined letters' (their fills' band, rows and baseline: {', '.join(str(v) for v in f['estimates'])})"
    if m is None and not it.get('sfx'):
        got = line_tilt(pg_, it)
        if got:
            return got
    hint = it.get('hint') or {}
    if m is None and hint.get('angle') and abs(float(hint['angle'])) >= 5 and it.get('sfx'):
        return float(hint['angle']), "detect's hint (too few letters to measure)"
    if not m:
        return 0.0, None
    if max(abs(v) for v in m['estimates']) < sfxfit.SNAP_DEG:
        return 0.0, "level, like the raw's letters"
    return 0.0, f"level: the raw's letters are not clearly tilted (their estimates disagree: {', '.join(str(v) for v in m['estimates'])})"


def line_tilt(pg_, it):
    """A one-line item's small letters' angle when the raw's are clearly tilted (sfxfit.line_angle, sure, past
    LINE_TILT: the breath balloons' "HAH", each at its own angle, came out level as "HAA"). -> (angle, why) or None."""
    if len(it.get('quads') or []) > 1 or pg_.raw is None:
        return None
    import sfxfit
    try:
        m = sfxfit.line_angle(pg_.raw, it['text_box'])
    except Exception as ex:  # noqa: BLE001
        pg_.log(f'line angle: {ex}')
        return None
    if not m or not m['sure'] or abs(m['angle']) < LINE_TILT:
        return None
    # (level feet under a band that leans: Hiyoku's "HUH?" came out at -9)
    foot = sfxfit.baseline_angle(pg_.raw, it['text_box'])
    if foot and abs(foot['angle']) < LINE_TILT and foot['letters'] >= 3:
        return None
    return m['angle'], f"the raw's letters' (their band, rows and bottom: {', '.join(str(v) for v in m['estimates'])})"


SOUND_LIGHT = 160  # a sound's fill this light or more is light (luminance 0-255)
SOUND_RING = 0.08                   # its outline added for contrast: this share of its letters' height wide


def lum(hex_):
    """A colour's luminance (0-255) from '#rrggbb', or None."""
    try:
        r, g, b = (int(str(hex_)[i:i + 2], 16) for i in (1, 3, 5))
    except (TypeError, ValueError):
        return None
    return 0.299 * r + 0.587 * g + 0.114 * b


SOUND_SEEN = 80  # luminance a sound's fill (or its outline) differs from the ground under it at least: it reads


def unread(st, g):
    """The share of a ground (luminances, an array) letters styled `st` don't read on: their fill within SOUND_SEEN of it, and an outline, if they
    have one off their fill, within it too."""
    g = np.asarray(g, float).ravel()
    fill = lum(st.get('color'))
    if fill is None or not g.size:
        return 0.0
    bad = np.abs(g - fill) < SOUND_SEEN
    ring = st.get('stroke') or {}
    o = lum(ring.get('color')) if float(ring.get('size') or 0) > 0 else None
    if o is not None and abs(o - fill) >= SOUND_SEEN:
        bad &= np.abs(g - o) < SOUND_SEEN
    return float(bad.mean())


def legible(st, g):
    """Whether letters styled `st` read on a ground of luminance `g`."""
    return unread(st, [g]) == 0


SOUND_UNREAD = 0.3  # of the clean under a sound, this share it doesn't read on: an outline for it


def ground_under(img, box):
    """A view's luminances (BGR or grey, raw px) in a box, blurred past a screentone's dots: an array, or None."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    a = img[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    if not a.size:
        return None
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    return cv2.blur(a, (5, 5))


SCATTER = 0.5  # a sound's letters (the model's pieces) a jump of this share of their width and of their height apart, both: scattered, not a word


def scattered(pg_, it, text):
    """A sound's letters scattered over the page (each its own piece of the mask model, two in a row a jump across and down apart: not one word, its
    letters stepping, nor a column), and the text's words one each, or its one short word for each (a growl's "R"). -> [(item for the letter, word)] in
    reading order, or None."""
    got, owned = pieces_of(pg_)
    if got is None:
        return None
    ps = [got.by_id[i] for i, n_ in owned.items() if n_ == int(it['n']) and i in got.by_id]
    ps = [p for p in ps if p['score'] >= textmask.SIGN_NEAR_SCORE]
    if len(ps) < 2:
        return None
    tall = max(p['box'][3] - p['box'][1] for p in ps)
    ps = sorted((p for p in ps if p['box'][3] - p['box'][1] >= 0.5 * tall), key=lambda p: (p['box'][1] + p['box'][3]) / 2)
    words = text.split()
    if len(words) == 1 and len(re.sub(r'\W', '', words[0])) <= 2:
        words = words * len(ps)
    if len(ps) < 2 or len(words) != len(ps):
        return None
    for a, b in zip(ps, ps[1:]):
        w_ = (a['box'][2] - a['box'][0] + b['box'][2] - b['box'][0]) / 2
        h_ = (a['box'][3] - a['box'][1] + b['box'][3] - b['box'][1]) / 2
        if abs((a['box'][0] + a['box'][2] - b['box'][0] - b['box'][2]) / 2) < SCATTER * w_ or abs((a['box'][1] + a['box'][3] - b['box'][1] - b['box'][3]) / 2) < SCATTER * h_:
            return None
    out = []
    for p, w in zip(ps, words):
        b = [float(v) for v in p['box']]
        out.append((dict(it, scattered=True, text_box=b, box=b, lines=[b], quads=[], text=w, hint=dict(it.get('hint') or {}, letter_height=b[3] - b[1], angle=None)), w))
    return out


def sound_contrast(raw, it, st, ground, lh, under=None):
    """A sound's fill and outline (`st`) read against anything under it: letters the raw draws in dark ink keep a dark fill (Fire Punch p010's black
    "SMEK" in a white halo was set white from the halo); letters that don't read on the raw's ground (`ground`, BGR) or on SOUND_UNREAD of the clean's
    (`under`, its luminances: Haiku's white ¡MUAC! on hair the clean made light) take an outline of the other tone, OUTLINE_SIZE of their height. -> the style."""
    import sfxfit
    st = dict(st)
    try:
        m = sfxfit.measure(raw, it)
    except Exception:  # noqa: BLE001
        m = None
    fill = lum(st.get('color'))
    if m and not m['outlined'] and fill is not None and fill >= SOUND_LIGHT and not st.get('stroke'):
        st['color'] = '#000000'
        fill = 0.0
    if fill is None:
        return st
    g = float(np.dot(np.asarray(ground, float)[:3][::-1], (0.299, 0.587, 0.114))) if ground is not None else 255.0
    if fill >= SOUND_LIGHT and not (st.get('stroke') or {}).get('size'):
        # (light letters with nothing round them never: a page's light changes under them)
        st['stroke'] = {'size': outline_size(max(2.0, SOUND_RING * float(lh or 0))), 'color': '#000000'}
    for bad in (not legible(st, g), under is not None and unread(st, under) > SOUND_UNREAD):
        if bad:
            st['stroke'] = {'size': max(float((st.get('stroke') or {}).get('size') or 0), outline_size(max(2.0, SOUND_RING * float(lh or 0)))),
                            'color': '#000000' if fill >= 128 else '#ffffff'}
    return st


def guion_role(pg_, lang, n):
    """The role of item `n`'s entry in the page's guion by its tag (placed by hand or not), or None."""
    import script
    wd = P.proj_dir(pg_.project)
    by_name = {script.norm_tag(t['name']): t for t in script.tags(wd)}
    e = next((e for e, k, _ in script.entries_by_item(wd, pg_.ch, pg_.pg, lang) if k is not None and int(k) == int(n)), None)
    return (by_name.get(script.norm_tag(e.get('tag'))) or {}).get('role') if e else None


def sounding(it, role):
    """Whether an item is lettered as a sound: the guion's SFX, whatever detect read it as (Fire Punch p010's brush "SWF" read as a sign, "SMEK" on the hair
    as a balloon: set in the dialogue's face and the role's marker), or detect's sound effect that isn't a sign's word."""
    return role == 'sound' or bool(it.get('sfx') and not it.get('sign'))


def sfx_hint(pg_, it, text):
    """The SFX font for an item drawing `text` (letterfit.sfx_hints over the page's SFX lettered like it; once a job
    for an item and a text)."""
    import letterfit
    memo = pg_.__dict__.setdefault('_sfx_hints', {})
    key = (int(it['n']), str(text))
    if key in memo:
        return memo[key]
    try:
        index, _ = letterfit.font_index_and_need(pg_.project)
        # (the owner's palette straight from the raw's stroke, no scoring of the library's 1800 fonts: 12 s of a
        # 2-item page's 21 s of lettering, Fire Punch c007 p187)
        import sfxfit
        m = sfxfit.measure(pg_.raw, it) if it.get('text_box') else None
        if m and m.get('stroke'):
            st = m['stroke']
            quick = palette_hint(pg_, {'raw': {k: v for k, v in st.items() if isinstance(v, (int, float))}, 'sfx': True, 'close': True, 'score': 0.0, 'top': []}, index)
            if quick and quick.get('family') and not P.missing_glyphs(quick['file'], str(text or '')):
                memo[key] = quick
                return quick
        sfx = [x for x in items_of(pg_).values() if x.get('sfx') or x['n'] == it['n']]
        got = letterfit.sfx_hints(pg_.raw, sfx, P.font_roles(pg_.project), index, pg_.log, text=text, only=it['n'])
    except Exception as ex:  # noqa: BLE001
        pg_.log(f'sfx font: {ex}')
        return None
    memo[key] = palette_hint(pg_, next((h for x, h in got if x['n'] == it['n']), None), index)
    return memo[key]


# the owner's sound faces on the approved Fire Punch c005 and c006: thick brush letters in BadaBoom BB (sw 0.136 and
# 0.142), thin ones in one face a chapter (c005 Wild Words Italic, c006 CCDaveGibbonsLower); the measure's own pick
# matched none of the 32. A chapter with none yet: the lean (right: Wild Words Italic, else CCDaveGibbonsLower: 22 of 28)
SFX_THICK = 0.12  # the raw's stroke over its letter height from here up: a thick brush
SFX_PALETTE = {'thick': ('BadaBoom BB',), 'lean': ('Wild Words Italic',), 'upright': ('CCDaveGibbonsLowerW00-Rg',)}


def palette_hint(pg_, h, index):
    """A sound's hint (sfxfit.sfx_font's) set in the owner's palette: thick, BadaBoom BB; thin, the chapter's own sound
    face (the most used of the palette on its other pages), else by the raw's lean. The measure's hint when the library
    has none of them. -> hint."""
    if not h or not h.get('raw'):
        return h
    sw, slant = float(h['raw'].get('sw') or 0), float(h['raw'].get('slant') or 0)
    by_fam = {}
    for e in index:
        by_fam.setdefault(e[0], e)
    pick = None
    if sw >= SFX_THICK:
        pick = next((f for f in SFX_PALETTE['thick'] if f in by_fam), None)
    else:
        thin = [f for k in ('lean', 'upright') for f in SFX_PALETTE[k] if f in by_fam]
        used = chapter_faces(pg_, thin)
        pick = max(used, key=used.get) if used else next((f for f in SFX_PALETTE['lean' if slant > 0 else 'upright'] if f in by_fam), None)
    if not pick:
        return h
    e = by_fam[pick]
    return dict(h, family=e[0], face='', font_file=str(e[1]).replace('\\', '/').split('/fuentes/', 1)[-1], file=e[2],
                why=f"the owner's sound face for {'thick brush' if sw >= SFX_THICK else 'thin'} letters (stroke {sw:.3f} of their height, lean {slant:+.0f}°)"
                    + ('; the chapter\'s own' if sw < SFX_THICK and chapter_faces(pg_, [pick]) else ''))


def chapter_faces(pg_, fams):
    """How many texts of the base language on the chapter's other pages are set in each of `fams`. -> {family: n}."""
    memo = pg_.__dict__.setdefault('_chapter_faces', {})
    key = tuple(fams)
    if key in memo:
        return memo[key]
    out = {}
    base = f'lang_{base_lang(pg_.project)}'
    d = os.path.join(P.proj_dir(pg_.project), '.capikoma', 'cache', 'layers', pg_.ch)
    for f in os.listdir(d) if os.path.isdir(d) else []:
        if not f.endswith('.json') or f[:-5] == pg_.pg:
            continue
        try:
            g = json.load(open(os.path.join(d, f), encoding='utf-8')).get('groups') or {}
        except (OSError, ValueError):
            continue
        for x in (g.get(base) or {}).get('children') or []:
            fam = (x.get('style') or {}).get('font')
            if fam in fams:
                out[fam] = out.get(fam, 0) + 1
    memo[key] = out
    return out


def font_hint_of(pg_, it, role):
    """letterfit's font hint for an item (cached per page with detect's), when it was made for this role."""
    try:
        import letterfit
        h = letterfit.font_hints(pg_.project, pg_.ch, pg_.pg, list(items_of(pg_).values()), raw=pg_.raw).get(letterfit.item_key(it))
    except Exception as e:  # noqa: BLE001
        pg_.log(f'font hint: {e}')
        return None
    if not h or h.get('role') == role or h.get('sfx'):
        return h
    # (the agent said another role: the same group of the raw's lettering, against that role's font)
    memo = pg_.__dict__.setdefault('_role_hints', {})
    key = (tuple(h.get('group') or [it['n']]), role)
    if key not in memo:
        try:
            memo[key] = letterfit.hint_for_role(pg_.project, pg_.raw, [items_of(pg_)[k] for k in key[0] if k in items_of(pg_)], role)
        except Exception as e:  # noqa: BLE001
            pg_.log(f'font hint: {e}')
            memo[key] = None
    return memo[key]


MEASURE_OFF = 0.3  # a font hint's line this far (log) from detect's letters of its item: one of them measured wrong


def measure_off(mh, ih):
    """Whether a font hint's line height (`mh`) is far off detect's letters of its item (`ih`); None when one is unknown."""
    return abs(np.log(float(mh) / float(ih))) > MEASURE_OFF if mh and ih else None


def measure_wrong(fh, it, group):
    """Whether item `it`'s font hint `fh` rests on a measure gone wrong: its line far off detect's letters of it, and
    so for most of the group lettered alike with it (`group`: [(hint's height, detect's)] of its members). The group's
    font was picked from all its members' letters: one or two whose detect read smaller letters keep it (yeo p002's
    captions 3 and 4, 29 px on detect's 18.5, set in the narration font's italic beside their upright twins)."""
    if not measure_off(((fh or {}).get('raw') or {}).get('letter_height'), (it.get('hint') or {}).get('letter_height')):
        return False
    seen = [o for o in (measure_off(a, b) for a, b in group) if o is not None] or [True]
    return 2 * sum(seen) > len(seen)


def group_measures(pg_, fh):
    """[(font hint's line height, detect's letters)] of the items in font hint `fh`'s group (page's cached hints)."""
    try:
        import letterfit
        hints = letterfit.font_hints(pg_.project, pg_.ch, pg_.pg, list(items_of(pg_).values()), raw=pg_.raw)
    except Exception as e:  # noqa: BLE001
        pg_.log(f'font hint: {e}')
        return []
    its = items_of(pg_)
    out = []
    for k in fh.get('group') or []:
        m = its.get(int(k))
        if m:
            out.append((((hints.get(letterfit.item_key(m)) or {}).get('raw') or {}).get('letter_height'), (m.get('hint') or {}).get('letter_height')))
    return out


def page_hscale(pg_, ff):
    """The width (hscale %) most of the page's lettering in font `ff` takes by its font hints (balloons and captions,
    no SFX nor handwriting; an item with no hint counts as the font's own 100), or None when none is in it."""
    try:
        import letterfit
        hints = letterfit.font_hints(pg_.project, pg_.ch, pg_.pg, list(items_of(pg_).values()), raw=pg_.raw)
    except Exception as e:  # noqa: BLE001
        pg_.log(f'font hint: {e}')
        return None
    rej = getattr(pg_, '_rejected', None) or set()
    votes = {}
    for it in items_of(pg_).values():
        h = hints.get(letterfit.item_key(it))
        if it.get('sfx') or it.get('hand') or int(it['n']) in rej or not h or h.get('sfx') or h.get('heavy') is not None:
            continue
        if P.font_file(h.get('font_file') or '') == P.font_file(ff):
            hs = int(h.get('hscale') or 100)
            votes[hs] = votes.get(hs, 0) + 1
    # (the most items; between as many, the narrower: a font narrowed like the raw's)
    return max(votes, key=lambda k: (votes[k], -k)) if votes else None


HEAVY_PICK = 1.15  # a balloon's letters' fill this much over its role's font's strokes: a heavier font (no OCR line)


def heavy_font(pg_, it, role, ff, text=''):
    """A font for a balloon the OCR read no line of (no font hint, letterfit's needs one), when its letters' fill
    (letterfit.fill_weight) is clearly heavier than its role's font: the library's lettering font of the same form
    (width, lean) whose strokes are nearest the fill's, within letterfit.HEAVY_NEAR (q15's "DEATH: BEING DEAD… TO
    DIE…" set in Latin Anime Ice, 0.130 against the raw's 0.157, visibly lighter: on the view it measured 0.116).
    -> a font hint, or None."""
    import fontpick
    import letterfit
    try:
        fw = letterfit.fill_weight(pg_.raw, it)
        mine = fontpick.font_features(P.font_file(ff)) or {}
        if not fw or not mine.get('sw') or fw <= HEAVY_PICK * mine['sw']:
            return None
        index, need = letterfit.font_index_and_need(pg_.project, pg_.log)
    except Exception as ex:  # noqa: BLE001
        pg_.log(f'heavy font: {ex}')
        return None
    work = {P.font_file(p) for p in P.font_roles(pg_.project).values()}
    near = []
    for fam, path, fp, f in index:
        if not f or not f.get('sw') or not any(d in str(path).lower() for d in letterfit.SPEECH_DIRS) or fp in work and fp != P.font_file(ff):
            continue
        d = abs(np.log(f['sw'] / fw))
        if f['sw'] <= 1.1 * mine['sw'] or d > np.log(letterfit.HEAVY_NEAR) or abs(float(f.get('slant') or 0) - float(mine.get('slant') or 0)) > 6 \
                or abs(np.log(f['adv'] / mine['adv'])) > 0.15 or P.missing_glyphs(path, need + text):
            continue
        near.append((2.0 * d + 1.5 * abs(np.log(f['adv'] / mine['adv'])), fam, path))
    if not near:
        return None
    _, fam, path = min(near)
    return {'family': fam, 'font_file': str(path).replace('\\', '/').split('/fuentes/', 1)[-1], 'role': role, 'role_font': False,
            'raw': {'fill_weight': round(fw, 3)},
            'why': f"the raw's letters are heavier than its role's font (their fill's weight {fw:.3f} against its {mine['sw']:.3f}); {fam} is as heavy, of its form"}


RELETTER_KEYS = {'n', 'text', 'lang', 'font', 'size', 'letter_height', 'bold', 'hscale', 'role'}


def text_font(t):
    """A text layer's font as a library file: its family in its own face (the family alone took another of its
    files: OpenSans-Semibold came back OpenSans-BoldItalic), else the family."""
    import agent
    # (no face said is the regular one: Fire Punch q3s p012's "CCVictorySpeech" with no style came back its Bold Italic,
    # and page_auto set a whole page's balloons in it)
    face = lambda v: str(v or '').strip().lower() or 'regular'
    for fam, p in P.font_index():
        if fam == t['font'] and face(agent.served_font(p)[1]) == face(t.get('fontStyle')):
            return str(p).replace(chr(92), '/').split('/fuentes/', 1)[-1]
    return t['font']


COLUMN_KEYS = {'text', 'size', 'letter_height', 'point', 'leading'}


def column_of(pg_, a):
    """Whether edit_text's item `n` is a side column lettered stacked (side_column, its text there)."""
    lang = a.get('lang') or base_lang(pg_.project)
    if not text_names(pg_, lang, a['n']):
        return False
    it = item(pg_, a['n'])
    return side_column(it, str(a.get('text') or it.get('text') or ''))


def reletters(a):
    """Whether an edit_text is a new text alone for item `n` (and what letter_items takes with it), its lines left to
    the layout: letter_items letters it again, as edit_text on its point text kept the old lines' breaks."""
    t = a.get('text')
    return a.get('n') is not None and isinstance(t, str) and t.strip() != '' and '\n' not in t and not a.get('point') \
        and not a.get('name') and set(a) <= RELETTER_KEYS


def words_kept(e, t):
    """edit_text's new words for letter_item, with what its text `t` (pg_.texts' row) has that it wasn't asked to change: its font, bold and width, and
    the size it stands at, for letter_item to weigh against the raw's (was_size)."""
    e = dict(e)
    if t.get('font') and not e.get('font'):
        e['font'] = text_font(t)
    if e.get('bold') is None:
        e['bold'] = bool(t.get('bold'))
    if not e.get('hscale') and t.get('hscale'):
        # (pg_.texts multiplies Capishot's share, and Capishot may answer a percentage: hscale_of)
        e['was_hscale'] = t['hscale'] / 100 if t['hscale'] > 400 else t['hscale']
    if not e.get('size') and not e.get('letter_height') and t.get('size'):
        e['was_size'], e['was_words'] = t['size'], t.get('text') or ''
    return e


def bound_to_place(pg_, a):
    """Whether item n's text is bound to where it is by what lettering it again would lose (a mask from fade or clip_to_panel, a perspective, a shape): its words
    change in place. A sign's mask comes back with it (sign_lettered)."""
    lang = a.get('lang') or base_lang(pg_.project)
    nm = text_names(pg_, lang, a['n'])[0]
    row = next((x for x in (P.layer_tree(pg_.c).get(f'lang_{lang}') or {}).get('children', []) if x.get('name') == nm), {})
    if row.get('shape') == 'path' or (row.get('mask') and not item(pg_, a['n']).get('sign')):
        return True
    node = next((x for x in P.walk_layers(pg_.c.call('doc.inspect', textStyle=True).get('layers') or []) if x.get('name') == nm and x.get('id') == row.get('id')), {})
    return bool(((node.get('text') or {}).get('style') or {}).get('perspective'))


def place_back(pg_, lang, name, it, before):
    """A text lettered again goes back to the middle it had (someone may have moved it there), unless that puts it across its balloon or panel."""
    lid = P.find(P.tree(pg_.c), f'lang_{lang}', name)['id']
    now = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
    was = before.get('doc')
    if not now or not was:
        return
    d = [(was[0] + was[2] - now[0] - now[2]) / 2, (was[1] + was[3] - now[1] - now[3]) / 2]
    if abs(d[0]) / pg_.s < 2 and abs(d[1]) / pg_.s < 2:
        return
    placed = crossing(pg_, lang, name, it)
    pg_.c.run('type.edit', layer=lid, move=d)
    if worse_crossing(placed, crossing(pg_, lang, name, it)):
        pg_.c.run('type.edit', layer=lid, move=[-d[0], -d[1]])


def alike_groups(pg_):
    """The page's balloons and captions lettered alike in the raw (one font hint group, no SFX nor handwriting):
    {n: [the group's item numbers]} for groups of two or more."""
    try:
        import letterfit
        its = items_of(pg_)
        hints = letterfit.font_hints(pg_.project, pg_.ch, pg_.pg, list(its.values()), raw=pg_.raw)
    except Exception as e:  # noqa: BLE001
        pg_.log(f'font hint: {e}')
        return {}
    rej = getattr(pg_, '_rejected', None) or set()
    out = {}
    for it in its.values():
        h = hints.get(letterfit.item_key(it)) or {}
        g = sorted({int(k) for k in h.get('group') or [] if int(k) in its and int(k) not in rej
                    and not its[int(k)].get('sfx') and not its[int(k)].get('hand')})
        if len(g) > 1 and int(it['n']) in g and not h.get('sfx'):
            out[int(it['n'])] = g
    return out


def same_look(pg_, m, t, face):
    """Whether item m's text `t` (pg_.texts' row) is set in its alike group's `face`: that face, or the face of its family
    that leans like this member's raw letters (face_for: one look, Fire Punch q3d p010's leaning "OKAY!" in Wild Words
    Italic among upright balloons in New Wild Words)."""
    import agent
    mine = P.font_file(text_font(t))
    if mine == P.font_file(face):
        return True
    words = ' '.join(str(t.get('text') or '').split())
    try:
        got = face_for(pg_, item(pg_, m), face, words) if lean_free(pg_, item(pg_, m), {'font': face, 'like_raw': True}, None, words) else None
        return bool(got) and mine == P.font_file(agent._font_file_of(got[0]))
    except (KeyError, ValueError):
        # (an item without its measures: another face is another look, as before)
        return False


def most(vals):
    """The value most of `vals` have (between as many, the first's)."""
    vals = list(vals)
    # (none: None, Fire Punch c005 p140's guion of one entry among sounds with no text crashed type_auto)
    return max(vals, key=lambda v: (vals.count(v), -vals.index(v))) if vals else None


def set_alone(pg_, given):
    """The items the agent set apart from their alike group (`alone: true` on its letter_items item or edit_text;
    `alone: false` puts it back), remembered for the page (review's memo) -> the page's set of them."""
    import review
    m = review.memo(pg_.project, pg_.ch, pg_.pg)
    alone = set(m.get('alone') or ())
    now = (alone | {n for n, e in given.items() if e.get('alone') is True}) - {n for n, e in given.items() if e.get('alone') is False}
    if now != alone:
        m['alone'] = sorted(now)
        review.memo_save(pg_.project, pg_.ch, pg_.pg, m)
    return now


def refusal_said(m, e0, g, face, bold, hs, done='stays'):
    """What an alike group's member asked another look alone is answered (alike_after, alike_refusal)."""
    asked = ', '.join(f"{k} {e0[k]}" for k in ('font', 'bold', 'hscale') if e0.get(k) is not None)
    many = 's' * (len(g) > 2)
    whole = ','.join('{"n":%d,"font":…}' % o for o in g)
    return (f"NOT TAKEN for item {m} ({asked}): it is lettered alike in the raw with item{many} {', '.join(str(o) for o in g if o != m)}, "
            f"so it {done} like {'them' if many else 'it'} ({os.path.basename(face)}, bold {str(bold).lower()}, hscale {hs}). "
            f'Either the whole group in one call (letter_items {{"items":[{whole}]}}), '
            f'or "alone": true on item {m} (it alone, the others kept)')


def file_family(path):
    """A font file's family, its face words taken off its name («NewWildWordsRoman.TTF», «NewWildWordsItalic.ttf»: newwildwords)."""
    k = re.sub(r'[\s_-]', '', os.path.splitext(os.path.basename(str(path)))[0].lower())
    while True:
        k2 = re.sub(r'(bolditalic|italic|oblique|regular|roman|bold|rg|it)$', '', k)
        if k2 == k or not k2:
            return k
        k = k2


def alike_refusal(pg_, a):
    """An edit_text's font, bold or width for one member of an alike group (not set `alone`) that differs from the
    group's look: its NOT TAKEN, said before anything is done ('' else). Applied, then set back by alike_after, it was
    lettered again at another size: LQ6 dn p001's FLAP grew by half on a refused font."""
    import agent
    lang = a.get('lang') or base_lang(pg_.project)
    m = int(a['n'])
    if a.get('alone') is not None or m in set_alone(pg_, {}) or not text_names(pg_, lang, m):
        return ''
    g = [o for o in alike_groups(pg_).get(m) or [] if o not in set_alone(pg_, {})]
    tx = {x['name']: x for x in pg_.texts(lang)}
    now = {o: tx[text_names(pg_, lang, o)[0]] for o in g if o != m and text_names(pg_, lang, o)}
    if not now:
        return ''
    face = most([text_font(t) for t in now.values()])
    bold = most([bool(t.get('bold')) for t in now.values()])
    hs = most([int(t.get('hscale') or 100) for t in now.values()])
    try:
        want = P.font_file(agent._font_file_of(a['font'])) if a.get('font') is not None else None
        off = want is not None and want != P.font_file(face)
    except ValueError:
        return ''
    # (the item's guion tag names that font: the tag decides, not the raw's look; Fire Punch's new MONOLOGO tag was
    # refused on the page it was made for, its items lettered alike with dialogue)
    if want is not None and not (a.get('bold') is not None or a.get('hscale') is not None):
        import script
        tag = (a.get('tag') or script.item_tags(P.proj_dir(pg_.project), pg_.ch, pg_.pg, lang).get(m))
        if tag and tag_font(pg_, tag) == want:
            return ''
    # (the group's family in its italic or upright face: the item's own lean, as review asks for it; Fire Punch c007
    # p177's «OH!» leaning in the raw was refused its italic for sharing the dialogue's look)
    if off and want is not None and a.get('bold') is None and a.get('hscale') is None and file_family(want) == file_family(P.font_file(face)):
        return ''
    off = off or (a.get('bold') is not None and bool(a['bold']) != bold) or (a.get('hscale') is not None and int(a['hscale']) != hs)
    return refusal_said(m, a, g, face, bold, hs) if off else ''


def alike_after(pg_, lang, rows, given, font=None):
    """Items lettered alike in the raw set alike: one face, faux bold and width (hscale) per group, decided once.
    Members lettered before this call (not in `rows`) are the group's look; a call that letters them all (page_auto's
    first) takes its members' most common. A font, bold or hscale the agent gives every member of the group alike
    is the group's (`given`: {n: its input}; `font`: the call's); one given some of them only is not, said in their
    row's note (QP3 facil p002's two "Júbilo" re-lettered one by one ended in two faces and sizes; yeo p001's
    "EN ESE MOMENTO…" the only caption without bold, its alike captions at hscale 85 to 92). The width is the one
    most of the group took; a member at another is lettered again at it, fit by size and lines, never narrowed."""
    import agent
    if getattr(pg_, '_one_item', False):
        return rows
    alone = set_alone(pg_, given)
    groups = {n: [m for m in g if m not in alone] for n, g in alike_groups(pg_).items() if n not in alone}
    by_n = {int(r['n']): r for r in rows if r.get('n') is not None and r.get('state') in ('ok', 'check')}
    seen = set()
    for n in sorted(by_n):
        g = groups.get(n)
        if not g or tuple(g) in seen:
            continue
        seen.add(tuple(g))
        tx = {x['name']: x for x in pg_.texts(lang)}
        now = {m: tx[text_names(pg_, lang, m)[0]] for m in g if text_names(pg_, lang, m)}
        if len(now) < 2:
            continue
        ref = [m for m in now if m not in by_n] or list(now)

        def asked_all(k, conv=lambda v: v):
            vs = [given[m].get(k, font if k == 'font' else None) if m in given else None for m in now]
            return conv(vs[0]) if all(v is not None for v in vs) and len({json.dumps(conv(v)) for v in vs}) == 1 else None
        try:
            face = asked_all('font', agent._font_file_of)
        except ValueError:
            face = None
        face = face or most([text_font(now[m]) for m in ref])
        same = lambda m: same_look(pg_, m, now[m], face)
        bold = asked_all('bold', bool)
        if bold is None:
            bold = most([bool(now[m].get('bold')) for m in ref])
        hs = asked_all('hscale', int)
        if hs is None:
            # (the width most of them took, the raw's by their font hint; one narrowed to fit is set at it, smaller)
            ws = sorted((int(now[m].get('hscale') or 100) for m in now if same(m)), reverse=True) or [100]
            hs = most(ws)  # (between as many, the wider: SBR p001's pair at 85 and 100 set at 85 came out half the size)
        others = lambda m: ', '.join(str(o) for o in g if o != m)
        pg_.log(f"alike {g}: {os.path.basename(face)}, bold {bold}, hscale {hs} (from {sorted(ref)}: "
                + ', '.join(f"{m} {os.path.basename(text_font(t))} {'B' if t.get('bold') else '-'} {t.get('hscale')}" for m, t in now.items()) + ')')
        for m, t in now.items():
            r, e0 = by_n.get(m), given.get(m) or {}
            if r is not None and ((e0.get('font') and P.font_file(agent._font_file_of(e0['font'])) != P.font_file(face))
                                  or (e0.get('bold') is not None and bool(e0['bold']) != bold)
                                  or (e0.get('hscale') and int(e0['hscale']) != hs)):
                r['refused'] = refusal_said(m, e0, g, face, bold, hs, 'was set')
            if not same(m) or int(t.get('hscale') or 100) != hs:
                # (another face or width: lettered again, its lines broken again at the group's width (fit by size
                # only), as many as the raw's when they fit)
                # (its turn and lean with it: the ones asked, else the ones it has; letter_item keeps a lean only in the
                # face it had, and m9c's sbr p002 item 9 asked skew 26 came back in the group's face at 0°)
                tilt = layer_tilt(pg_, lang, m) or (0.0, 0.0)
                keep = {k: v for k, v in (('rotate', tilt[0]), ('skew', tilt[1])) if abs(v) >= 0.5}
                e = {'n': m, 'text': ' '.join(t['text'].split()), **keep,
                     **{k: v for k, v in (given.get(m) or {}).items() if k in RELETTER_KEYS - {'lang'} | {'skew', 'rotate'} and v is not None},
                     **({} if same(m) else {'font': face, 'like_raw': True}), 'bold': bold, 'hscale': hs}
                # (its face kept by its font hint when it has it: a font given drops the hint's lean and width)
                got = letter_item(pg_, lang, item(pg_, m), e, page_letter_height(items_of(pg_).values()))
                was_w, was_n = int(t.get('hscale') or 100), t['text'].count('\n') + 1
                if same(m) and was_w < hs and (got.get('lines') or 0) > was_n:
                    # (wider at the group's width broke into more lines than it had narrower, unlike the raw's: kept
                    # at its own width, said by review as a note; yeo p002's one-line caption went to two)
                    got = letter_item(pg_, lang, item(pg_, m), dict(e, hscale=was_w), page_letter_height(items_of(pg_).values()))
                if r is not None:
                    # (its NOT TAKEN said still: m9c's agent never read why its font was not set)
                    kept = {k: r[k] for k in ('note', 'refused') if r.get(k)}
                    r.clear()
                    r.update(got, **kept)
                t = next((x for x in pg_.texts(lang) if x['name'] in text_names(pg_, lang, m)[:1]), t)
            if bool(t.get('bold')) != bold and text_names(pg_, lang, m):
                # (faux bold as the group's; set on the layer once lettered: a re-lettered caption came out without it)
                nm = text_names(pg_, lang, m)[0]
                pg_.do({'op': 'text', 'group': f'lang_{lang}', 'name': nm, 'bold': bold})
                centre_item(pg_, lang, nm, P.find(P.tree(pg_.c), f'lang_{lang}', nm)['id'], item(pg_, m))
                if r is not None:
                    r['bold'] = bold
            if r is not None:
                r['alike'] = {'items': g, 'font': os.path.basename(face), 'bold': bold, 'hscale': hs}
    return rows


SCATTER_NARROW = 60   # a scattered word's letter narrowed to its raw letter's box, to this hscale at most
SCATTER_FILL = 0.97   # ... and this share of that box's height
SCATTER_WIDE = 1.1    # ... its width past the box's by this at most
SCATTER_NEAR = 4.0    # letters of one word: their middles this many heights of the taller one apart at most


def one_letter(text):
    """Whether a text is one letter (its marks aside): a letter of a word drawn apart, B / L / A / M."""
    return len(re.sub(r'[\W_]', '', str(text or ''))) == 1


def scattered_words(members):
    """The words whose letters detect read as an item each: `members` {n: text_box} of the page's one-letter sounds,
    chained by how near they are (SCATTER_NEAR). -> [[n…]] of two letters or more."""
    left, out = sorted(members), []
    while left:
        g, grew = [left.pop(0)], True
        while grew:
            grew = False
            for n in list(left):
                b = members[n]
                for m in g:
                    a = members[m]
                    reach = SCATTER_NEAR * max(a[3] - a[1], b[3] - b[1])
                    if np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2) <= reach:
                        g.append(n); left.remove(n); grew = True
                        break
        if len(g) >= 2:
            out.append(sorted(g))
    return out


def glyph_shape(font, ch):
    """A letter's ink in a font, as width over height; None when it can't be drawn."""
    try:
        from PIL import ImageFont
        x0, y0, x1, y1 = ImageFont.truetype(P.font_file(font), 400).getbbox(ch)
        return (x1 - x0) / (y1 - y0) if y1 > y0 and x1 > x0 else None
    except Exception:  # noqa: BLE001
        return None


def scattered_face(faces, letters):
    """The one face for a word's letters drawn apart: of the faces its letters were picked (`faces`), the one whose
    letters are shaped most like the raw's (`letters`: [(letter, box width / height)]), so they fill the raw's places
    least narrowed. -> the face, or None."""
    best = None
    for f in dict.fromkeys(faces):
        off = [abs(np.log(g / max(1e-3, shape))) for ch, shape in letters for g in [glyph_shape(f, ch)] if g]
        if len(off) == len(letters) and (best is None or sum(off) < best[0]):
            best = (sum(off), f)
    return best[1] if best else None


def scatter_fit(w, h, bw, bh):
    """A letter of `w` x `h` set in its raw letter's box `bw` x `bh`: as tall as it, narrowed when it is wider, then
    smaller. -> (share of its size, hscale % of its own)."""
    k = SCATTER_FILL * bh / max(1.0, h)
    over = (w * k) / max(1.0, SCATTER_WIDE * bw)
    if over <= 1:
        return k, 100
    hs = max(SCATTER_NARROW, int(100 / over))
    return k * min(1.0, 100 / (over * hs)), hs


def scattered_now(pg_, lang):
    """The page's one-letter sounds as lettered now, and the words they make. -> ({n: its text's name}, [[n…]])."""
    its = items_of(pg_)
    tx = {x['name']: x for x in pg_.texts(lang)}
    now = {}
    for n, it in its.items():
        names = text_names(pg_, lang, n)
        if len(names) == 1 and it.get('sfx') and it['kind'] != 'balloon' and one_letter(tx.get(names[0], {}).get('text')):
            now[n] = names[0]
    return now, scattered_words({n: its[n]['text_box'] for n in now})


def scattered_after(pg_, lang, rows, given, font=None):
    """A sound whose letters detect read as an item each (Fire Punch p017's BLAM across a panel: B set at a quarter of
    its height in a brush face, L in a marker, A over the M, each fitted alone to the room round it): one word, so one
    face for all its letters, and each letter where the raw's is, as tall as it, narrowed to its place. A letter the
    agent gave a size keeps it."""
    import agent
    if getattr(pg_, '_one_item', False):
        return rows
    its = items_of(pg_)
    tx = {x['name']: x for x in pg_.texts(lang)}
    now, words = scattered_now(pg_, lang)
    by_n = {int(r['n']): r for r in rows if r.get('n') is not None and r.get('state') in ('ok', 'check')}
    for g in words:
        if not any(n in by_n for n in g):
            continue
        shape = lambda n: (its[n]['text_box'][2] - its[n]['text_box'][0]) / max(1.0, its[n]['text_box'][3] - its[n]['text_box'][1])
        letter = lambda n: re.sub(r'[\W_]', '', tx[now[n]]['text'])
        asked = [agent._font_file_of(e['font']) for e in ([given.get(n) or {} for n in g] if not font else [{'font': font}]) if e.get('font')]
        face = (asked[0] if asked and len(set(asked)) == 1 and (font or len(asked) == len(g)) else None) \
            or scattered_face([text_font(tx[now[n]]) for n in g] + [str(x[2]).replace(chr(92), '/').split('/fuentes/', 1)[-1] for n in g
                                                                     for x in (sfx_hint(pg_, its[n], letter(n)) or {}).get('top') or []],
                              [(letter(n), shape(n)) for n in g])
        if not face:
            continue
        pg_.log(f"scattered {g}: {os.path.basename(face)} for {''.join(letter(n) for n in g)}")
        for n in g:
            t, it = tx[now[n]], its[n]
            if (given.get(n) or {}).get('size'):
                continue
            if P.font_file(text_font(t)) != P.font_file(face):
                pg_.do({'op': 'text', 'group': f'lang_{lang}', 'name': now[n], 'font': face, 'hscale': 100})
            lid = P.find(P.tree(pg_.c), f'lang_{lang}', now[n])['id']
            b = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
            t = next((x for x in pg_.texts(lang) if x['name'] == now[n]), t)
            if not b or not t.get('size'):
                continue
            tb = it['text_box']
            k, hs = scatter_fit((b[2] - b[0]) / pg_.s, (b[3] - b[1]) / pg_.s, tb[2] - tb[0], tb[3] - tb[1])
            hs = int(round(int(t.get('hscale') or 100) * hs / 100))
            pg_.do({'op': 'text', 'group': f'lang_{lang}', 'name': now[n], 'size': round(t['size'] * k, 1), 'hscale': hs})
            b = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
            if b:
                dx, dy = (tb[0] + tb[2]) / 2 - (b[0] + b[2]) / 2 / pg_.s, (tb[1] + tb[3]) / 2 - (b[1] + b[3]) / 2 / pg_.s
                if abs(dx) >= 1 or abs(dy) >= 1:
                    pg_.c.run('type.edit', layer=lid, move=[dx * pg_.s, dy * pg_.s])
            r = by_n.get(n)
            if r is not None:
                got = next((x for x in pg_.texts(lang) if x['name'] == now[n]), {})
                r.update(size=got.get('size', r.get('size')), hscale=hs, font=os.path.basename(face), state='ok', checks=[],
                         scattered={'items': g, 'font': os.path.basename(face), 'said': 'one word drawn letter by letter: one face, each letter in its raw letter\'s place'})
    return rows


def sounds_in_panel(pg_, lang, rows):
    """Each sound just lettered kept inside its raw letters' panel: moved in by what it runs past the panel's edge
    (Fire Punch c007 p187's «AM», three rounds of edit_text and still on the panel's border). Where it is bigger than
    the panel the side it starts on wins."""
    import agent
    for r in rows:
        if r.get('state') not in ('ok', 'check') or r.get('n') is None:
            continue
        it = items_of(pg_).get(int(r['n']))
        if not it or not (it.get('sfx') or it.get('kind') == 'on_art'):
            continue
        tb = it.get('text_box') or it.get('box')
        try:
            pan = agent.find_panel(pg_.raw, (tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2)
        except Exception:  # noqa: BLE001 (no panel read: as it is)
            pan = None
        if not pan or not pan.get('box'):
            continue
        px0, py0, px1, py1 = pan['box']
        if tb[0] < px0 - 2 or tb[1] < py0 - 2 or tb[2] > px1 + 2 or tb[3] > py1 + 2:
            continue  # (the raw's own letters cross the panel: so may ours)
        for nm in text_names(pg_, lang, int(r['n'])):
            b = next((x.get('bounds') for x in pg_.texts(lang) if x['name'] == nm), None)
            if not b:
                continue
            m = 4
            dx = (px0 + m - b[0]) if b[0] < px0 + m else (px1 - m - b[2]) if b[2] > px1 - m else 0
            dy = (py0 + m - b[1]) if b[1] < py0 + m else (py1 - m - b[3]) if b[3] > py1 - m else 0
            if dx or dy:
                lid = P.find(P.tree(pg_.c), f'lang_{lang}', nm)['id']
                pg_.c.run('type.edit', layer=lid, move=[dx * pg_.s, dy * pg_.s])
                pg_.log(f'{lang}/{nm}: moved {dx:+.0f}, {dy:+.0f} raw px inside its panel')


def letter_items(pg_, a, by=''):
    """The agent's translations set in their items, one after the other. -> JSON text."""
    lang = a.get('lang') or base_lang(pg_.project)
    if lang not in pg_.langs:
        raise ValueError(f'lang must be one of {pg_.langs}')
    its = items_of(pg_)
    page_lh = page_letter_height(its.values())
    page = {k: a[k] for k in ('letter_height', 'size') if a.get(k) is not None}
    rows = []
    # (no items given: the page's guion, its entries by item with their tag's role and font)
    import script
    guion = script.letter_items(P.proj_dir(pg_.project), pg_.ch, pg_.pg, lang)
    if len(a.get('items') or guion) >= ALIKE_LEAST:
        pg_.__dict__['_page_look'] = {'no_hint': lone_hints(pg_, a.get('items') or guion), 'alike': alike_heights(pg_, a.get('items') or guion, lang)}
    # (one item lettered again, review's fix: the page's look it was lettered in)
    look = pg_.__dict__.get('_page_look') or {}
    page['no_hint'] = look.get('no_hint')
    if not page.get('size') and not page.get('letter_height'):
        page['alike'] = look.get('alike')
    for e in a.get('items') or guion:
        if a.get('items') and e.get('n') is not None and e.get('text') is None:
            # (an item without its text: the guion's, else the words it is lettered with now; the call's font for
            # those that name none; QP1's sbr p002 lost a round to "missing text" with the font given once on top)
            g = next((r for r in guion if r['n'] == int(e['n'])), None)
            now = next((x['text'] for x in pg_.texts(lang) if x['name'] in text_names(pg_, lang, e['n'])[:1]), None)
            t = (g or {}).get('text') or (' '.join(now.split()) if now else None)
            e = dict(e, **({'text': t} if t else {}))
        if a.get('items') and e.get('n') is not None and not e.get('role') and guion_role(pg_, lang, int(e['n'])) == 'sound':
            # (the guion's SFX: lettered as a sound whatever detect read it as, a sign's word or a balloon; Fire Punch p010's "SWF" went
            # to the sign's face)
            e = dict(e, role='sound')
        if a.get('font') and not e.get('font'):
            e = dict(e, font=a['font'])
        miss = [k for k in ('n', 'text') if e.get(k) is None]
        if miss:
            rows.append({'n': e.get('n'), 'state': 'failed', 'note': f"missing {', '.join(miss)} (each item takes n and text; no guion entry or text for it)"})
            continue
        try:
            rows.append(letter_item(pg_, lang, item(pg_, e['n']), e, page_lh, page))
        except BaseException as ex:  # noqa: BLE001
            if isinstance(ex, KeyboardInterrupt):
                raise
            rows.append({'n': e.get('n'), 'state': 'failed', 'note': str(ex)[:300]})
        # (each text as it is lettered: whoever has the page open sees it land)
        tell = getattr(getattr(pg_, 'do', None), 'tell', None)
        if tell:
            tell()
    given = {int(e['n']): e for e in a.get('items') or [] if e.get('n') is not None}
    alike_after(pg_, lang, rows, given, a.get('font'))
    scattered_after(pg_, lang, rows, given, a.get('font'))
    sounds_in_panel(pg_, lang, rows)
    # (a tag someone saved a look in: its texts take it, over what lettering read from the raw)
    import textform
    textform.forget_left(pg_, [r['n'] for r in rows if r.get('state') in ('ok', 'check') and r.get('n') is not None])
    for r in rows:
        if r.get('state') in ('ok', 'check') and r.get('n') is not None:
            try:
                if textform.apply_look(pg_, lang, r['n']):
                    r['look'] = 'its tag\'s'
            except Exception as ex:  # noqa: BLE001
                pg_.log(f"letter_items: its tag's look on {r['n']}: {ex}")
    k = sum(1 for r in rows if r.get('state') == 'check')
    refused = ' '.join(r['refused'] for r in rows if r.get('refused'))
    summary = (f"{refused} " if refused else '') + f"{sum(1 for r in rows if r.get('state') in ('ok', 'check'))} lettered, {k} with CHECKs to fix (edit_text {{\"n\": …}})" + \
        (f", {sum(1 for r in rows if r.get('note') and r.get('state') in ('ok', 'check'))} with a note (read it)"
         if any(r.get('note') and r.get('state') in ('ok', 'check') for r in rows) else '') + \
        (f", {sum(1 for r in rows if r.get('state') == 'failed')} failed" if any(r.get('state') == 'failed' for r in rows) else '')
    # the raw's letter height per role (the median of its items'), to choose one size per role in the next call
    by_role = {}
    for r in rows:
        if r.get('raw_letter_height') and r.get('role'):
            by_role.setdefault(r['role'], {})[str(r['n'])] = r['raw_letter_height']
    raw_lh = {k: {'median': round(float(np.median(list(v.values()))), 1), 'items': v} for k, v in by_role.items()}
    return json.dumps({'summary': summary, 'units': UNITS, 'raw_letter_height': raw_lh, 'items': rows}, ensure_ascii=False)


# ---------------------------------------------------------------- the tools' entry

def own_only(pg_, a, name, by):
    """remove_clean or delete_text from a token without Borrar: what it made itself on this page it may take back, anyone else's not.
    -> the refusal, or None."""
    if getattr(pg_, 'may_delete', True):
        return None
    made = P.made_load(pg_.project, pg_.ch, pg_.pg)['layers']
    if name == 'remove_clean':
        group = 'clean'
        names = [a['name'].split('/', 1)[-1]] if a.get('name') else clean_names(pg_, a['n'])[0] if a.get('n') is not None else []
    else:
        lang = a.get('lang') or base_lang(pg_.project)
        group = f'lang_{lang}'
        names = [a['name']] if a.get('name') else text_names(pg_, lang, a['n']) if a.get('n') is not None else []
    theirs = [n for n in names if made.get(f'{group}/{n}') != by]
    if not theirs:
        return None
    raise ValueError(f"{', '.join(theirs)} was not made by this token: taking back someone else's work needs the permission «Borrar». What you made yourself you may take back; "
                     "to go over this one, clean_items {\"items\":[n],\"redo\":true} or letter_items, or ask the person, in plain words, to turn it on for this token")


def undo(pg_, a, by):
    """Takes back a token's own last change of a group. -> what it did."""
    what = a.get('what') or 'clean'
    if what not in ('clean', 'texts'):
        raise ValueError('what is clean or texts')
    g = 'clean' if what == 'clean' else f"lang_{a.get('lang') or base_lang(pg_.project)}"
    last = P.made_load(pg_.project, pg_.ch, pg_.pg)['last'].get(g)
    if last != by and not getattr(pg_, 'may_delete', True):
        raise ValueError(f"the last change of {g} here was not yours ({last or 'made outside the API'}): only the person takes that back (Revertir in the app), or a token with the permission «Borrar»")
    op = {'op': 'revert', 'group': g}
    if a.get('n') is not None:
        op['n'] = int(a['n'])
    pg_.do(op)
    return f"took back the last change of {g}{' for item ' + str(a['n']) if a.get('n') is not None else ''}: that group is as it was before it. Look to check; undo again goes one step further back"


BLOB_LUM = 70      # an outline this close in luminance to its letters' fill makes them one blob
BLOB_STROKE = 0.2  # ... or an outline this share of the letters' size or wider


def blob_refusal(name, a):
    """Why a lettering call's colours would set its letters as one blob, or None: an outline of the letters' own tone, or one so thick it
    swallows them (hy3's Hiyoku p021: the right «tap» lettered as a black square, its letters under a black outline)."""
    rows = [x for x in a.get('items') or [] if isinstance(x, dict)] if name == 'letter_items' else [a] if name in ('edit_text', 'add_text', 'text_style') else []
    for x in rows:
        st = x.get('stroke') if isinstance(x.get('stroke'), dict) else None
        size_ = float((st or {}).get('size') or 0)
        if not st or size_ <= 0:
            continue
        fill, ring = lum(x.get('color')), lum(st.get('color'))
        who = f"item {x['n']}'s" if x.get('n') is not None else "the text's"
        if fill is not None and ring is not None and abs(fill - ring) < BLOB_LUM:
            return (f"NOT TAKEN: {who} outline {st.get('color')} is the tone of its letters {x.get('color')}: they would read as one blob. "
                    "Give the outline the other tone (light letters in a dark outline, or the reverse), or no outline")
        if x.get('size') and size_ >= BLOB_STROKE * float(x['size']):
            return f"NOT TAKEN: {who} outline of {size_:g} px swallows letters of size {float(x['size']):g}: at most {BLOB_STROKE * float(x['size']):.0f} px"
    return None


def untag_words(pg_, name, a):
    """A known tag at the start of the words an agent letters («TEXTO: ¡TE LO DIJE!», the guion's line copied into
    `text`) comes off: a tag is never words on the page (bot7: Hiyoku p010 item 3). Changes `a` in place."""
    if name not in ('edit_text', 'letter_items'):
        return
    try:
        names = {str(t.get('name') if isinstance(t, dict) else t).strip().upper() for t in P.work_tags(pg_.project) or []}
    except Exception:  # noqa: BLE001 (no tags: nothing to take off)
        return
    names.discard('')

    def off(text):
        if not isinstance(text, str):
            return text
        while True:
            m = re.match(r'\s*([^\W\d_][\w ]{0,39}?)\s*:\s*', text)
            if not m or m.group(1).strip().upper() not in names:
                return text
            text = text[m.end():]

    if name == 'edit_text' and 'text' in a:
        a['text'] = off(a['text'])
    for r in a.get('items') or [] if name == 'letter_items' else []:
        if isinstance(r, dict) and 'text' in r:
            r['text'] = off(r['text'])


def call(pg_, name, a, by=''):
    """One tool call of an outside agent: clean_items, letter_items, remove_clean {n} (all its cleans), or any agent
    tool with `n` for its item. -> the tool's answer. An edit_text's font, bold or width on an item lettered alike
    with others holds for the group only (alike_after), said after its answer."""
    blob = blob_refusal(name, a)
    if blob:
        return blob
    untag_words(pg_, name, a)
    if name == 'edit_text' and a.get('n') is not None and not a.get('name') and any(a.get(k) is not None for k in ('font', 'bold', 'hscale')):
        no = alike_refusal(pg_, a)
        if no:
            return no
    if name == 'undo':
        return undo(pg_, a, by)
    if name in ('remove_clean', 'delete_text'):
        own_only(pg_, a, name, by)
    got = call_one(pg_, name, a, by)
    if name == 'edit_text' and a.get('n') is not None and not a.get('name') and any(a.get(k) is not None for k in ('font', 'bold', 'hscale')):
        lang = a.get('lang') or base_lang(pg_.project)
        if text_names(pg_, lang, a['n']):
            rows = [{'n': int(a['n']), 'state': 'ok'}]
            alike_after(pg_, lang, rows, {int(a['n']): a})
            if rows[0].get('refused'):
                got = f"{rows[0]['refused']}. {got}"
    if name in ('edit_text', 'text_style') and a.get('n') is not None and not str(got).startswith('NOT TAKEN'):
        import textform
        left = textform.left_tag_note(pg_, a.get('lang') or base_lang(pg_.project), a['n'], a)
        if left and isinstance(got, str) and got.lstrip().startswith('{'):
            try:
                got = json.dumps(dict(json.loads(got), left_tag=left), ensure_ascii=False)
            except ValueError:
                got += ' ' + left
        elif left and isinstance(got, str):
            got += ' ' + left
    if isinstance(got, str) and "crosses the panel's border" in got and "off the raw's letters' middle" in got and a.get('n') is not None:
        got += (f" Those two CHECKs are one place: the raw's wins. center_in_balloon {{\"n\":{int(a['n'])}}} first; if it then still crosses, make it smaller and centre it again; "
                "don't move it by the border's numbers.")
    leans = skew_on_lean(pg_, name, a)
    if leans and isinstance(got, str):
        got += ' ' + leans
    elif leans and isinstance(got, dict):
        got['note'] = ' '.join(v for v in (got.get('note'), leans) if v)
    return got


def guion_words(pg_, name, a):
    """edit_text's new words, for the server to put in the item's guion entry when the call is over (src/script.rs words_from_text). -> {n, text, lang} or None
    (no words, no item, or one of an item's several texts: the entry says all of them)."""
    if name != 'edit_text' or a.get('text') is None:
        return None
    n = a['n'] if a.get('n') is not None else P.fragment_n(str(a.get('name') or '').split('/')[-1])
    lang = a.get('lang') or base_lang(pg_.project)
    if n is None or len(text_names(pg_, lang, n)) != 1:
        return None
    return {'n': int(n), 'text': str(a['text']), 'lang': lang}


def face_leans(t):
    """Whether a text's face (pg_.texts' row) leans: its file italic or oblique (page.font_leans), or its style says so."""
    import agent
    try:
        ff = agent._font_file_of(text_font(t))
    except ValueError:
        ff = None
    return bool(ff and P.font_leans(P.font_file(ff))) or bool(re.search(r'italic|oblique', t.get('fontStyle') or '', re.I))


def skew_on_lean(pg_, name, a):
    """What an agent's skew on a face that leans already (an italic) is said with: its lean and the face's own add up
    (LQ6's dn p001 agent set skew 14 on an italic face and over-tilted item 5). '' when none."""
    if name == 'letter_items':
        asks = [(r.get('n'), r.get('skew')) for r in a.get('items') or [] if isinstance(r, dict)]
    elif name == 'edit_text':
        asks = [(a.get('n'), a.get('skew'))]
    else:
        return ''
    lang = a.get('lang') or base_lang(pg_.project)
    said = []
    for n, sk in asks:
        if n is None or not sk or not text_names(pg_, lang, n):
            continue
        t = next((x for x in pg_.texts(lang) if x['name'] == text_names(pg_, lang, n)[0]), {})
        fam = ' '.join(v for v in (t.get('font'), t.get('fontStyle')) if v)
        if t.get('font') and face_leans(t):
            said.append(f"Note: item {n}'s face {fam} leans already (an italic); skew {sk} adds to its own lean: "
                        f"measure the lean on the crop against the raw's (an upright face takes the raw's lean as skew)")
    return ' '.join(said)


def call_one(pg_, name, a, by=''):
    if name in ('text_perspective', 'text_shape', 'text_style', 'tag_from_text'):
        import textform
        b = item_input(pg_, name, dict(a))
        b.setdefault('lang', base_lang(pg_.project))
        return {'text_perspective': textform.perspective, 'text_shape': textform.shape, 'text_style': textform.style, 'tag_from_text': textform.tag_from_text}[name](pg_, b)
    if name == 'clean_items':
        return clean_items(pg_, a, by)
    if name == 'letter_items':
        return letter_items(pg_, a, by)
    if name == 'occlude':
        return occlude(pg_, a)
    if name == 'page_auto':
        import auto
        return auto.page_auto(pg_, a, by)
    if name == 'masks_decide':
        import maskcheck
        return maskcheck.decide(pg_, a, by)
    if name == 'type_auto':
        import auto
        return auto.type_auto(pg_, a, by)
    if name == 'review':
        import auto
        return auto.review_tool(pg_, a, by)
    if name == 'fix_all':
        return fix_all(pg_, a, by)
    if name == 'replicate':
        return replicate(pg_, a, by)
    if name in ('find_text', 'clean_selection'):
        import selection
        got = selection.find_text(pg_, a) if name == 'find_text' else selection.clean_selection(pg_, a, by)
        return json.dumps(got, ensure_ascii=False)
    if name == 'remove_clean' and a.get('n') is not None and not a.get('name'):
        # (its clean layers only: a mask queued for Manga LaMa stays queued, CMP's Haiku undid a bad clean_zone and
        # lost its m3 with it; a wait goes only by its own name)
        done, waits = clean_names(pg_, a['n'])
        kept = f"; kept waiting for Manga LaMa: {', '.join(waits)} (remove_clean {{\"name\":\"…\"}} takes one off)" if waits else ''
        if not done:
            return f"nothing changed: item {a['n']} has no clean layer" + kept
        for nm in done:
            pg_.run('remove_clean', {'name': nm})
        return f"removed {', '.join(done)} (the raw shows there again)" + kept
    if name == 'center_in_balloon' and a.get('n') is not None and not a.get('balloon_middle') and (a.get('lang') or base_lang(pg_.project)) == base_lang(pg_.project):
        # (the same middle as letter_items, its CHECK and review: centre_ref; a ping-pong between two references before)
        # (inside the room letter_items measures for it, never a middle guessed beyond it: LQ6's agents moved sbr p001's
        # item 13 30 px across its narrow tilted balloon's outline and yeo p001's 16 122 px into the art with it)
        it = item(pg_, a['n'])
        b = item_input(pg_, name, dict(a))
        if room_inside(pg_.raw, it) is None:
            return (f"NOT MOVED: item {a['n']} has no closed room around its letters as the raw draws them (lettering on the "
                    "drawing, an open balloon or a sound): center_on_original puts it where the raw's letters were, edit_text dx/dy by hand")
        lid = P.find(P.tree(pg_.c), f"lang_{b['lang']}", b['name'])['id']
        ref = centre_ref(pg_.raw, it)
        before = crossing(pg_, b['lang'], b['name'], it)
        got = centre_item(pg_, b['lang'], b['name'], lid, it)
        where = "the balloon's middle" if ref is None else "the raw's letters' middle (where the raw's letterer put them)"
        if not got:
            return f'centred already on {where}'
        worse = worse_crossing(before, crossing(pg_, b['lang'], b['name'], it))
        if worse:
            put_back(pg_, b['lang'], b['name'], before)
            return (f"NOT TAKEN: centred on {where} (dx {got[0]}, dy {got[1]}) {worse}; it stays where it was: "
                    "make it smaller (size) or break it into more lines (text with \\n, point), then center_in_balloon again")
        return f'moved by {got[0]}, {got[1]} raw px to {where}'
    if name == 'edit_text' and a.get('n') is not None and not a.get('name') and (a.get('dx') or a.get('dy')) and \
            not set(a) - {'n', 'lang', 'dx', 'dy'} and text_names(pg_, a.get('lang') or base_lang(pg_.project), a['n']):
        # (a move alone that puts the text across its panel's border or its balloon's outline is not taken, said with
        # the measure: LQ6's dn p001 agent pushed item 5 dx -129 across the panel border and spent its last round blind)
        lang = a.get('lang') or base_lang(pg_.project)
        it = item(pg_, a['n'])
        nm = text_names(pg_, lang, a['n'])[0]
        before = crossing(pg_, lang, nm, it)
        got = pg_.run(name, filled_input(pg_, name, item_input(pg_, name, dict(a))))
        worse = worse_crossing(before, crossing(pg_, lang, nm, it))
        if worse:
            put_back(pg_, lang, nm, before)
            return f"NOT TAKEN: edit_text dx {a.get('dx') or 0}, dy {a.get('dy') or 0} {worse}; it stays where it was"
        return got
    if name == 'edit_text' and a.get('n') is not None and not a.get('name') and set(a) & COLUMN_KEYS and column_of(pg_, a):
        # (a side column's words, size, lines or leading: stacked again like the raw's, at the size asked; edit_text on
        # its point text flattened it with `text` and broke its leading with `point` lines, CMP3-opus every round)
        lang = a.get('lang') or base_lang(pg_.project)
        t = next((x for x in pg_.texts(lang) if x['name'] == text_names(pg_, lang, a['n'])[0]), {})
        e = {k: v for k, v in a.items() if k in RELETTER_KEYS - {'lang'}}
        e['text'] = ''.join(str(a.get('text') or t.get('text') or '').split('\n'))
        if t.get('font') and not e.get('font'):
            e['font'] = text_font(t)
        r = letter_item(pg_, lang, item(pg_, a['n']), e, page_letter_height(items_of(pg_).values()))
        rest = {k: v for k, v in a.items() if k not in RELETTER_KEYS | COLUMN_KEYS}
        if rest:
            call(pg_, 'edit_text', dict(rest, n=a['n'], lang=lang), by)
        return 'done: stacked like the raw\'s ' + json.dumps({k: r.get(k) for k in ('name', 'font', 'size', 'lines', 'bounds', 'state')}, ensure_ascii=False)
    if name == 'edit_text' and reletters(a) and text_names(pg_, a.get('lang') or base_lang(pg_.project), a['n']) and not bound_to_place(pg_, a):
        # a new text alone (no lines of its own): lettered again by letter_items, its lines broken like the raw's
        # block in its balloon (the point text letter_items made kept its lines: L4-5's "COMO PENSÉ, NO SIRVE." went
        # into one line across its see-through balloon and the sign behind it); all it had but its words stays
        # (SBR p001: "¡MALDITO!" lost the bold letter_items had just given it, a round lost to review's no)
        import textform
        lang = a.get('lang') or base_lang(pg_.project)
        nm = text_names(pg_, lang, a['n'])[0]
        t = next((x for x in pg_.texts(lang) if x['name'] == nm), {})
        was = textform.look_now(pg_, lang, nm)
        before = crossing(pg_, lang, nm, item(pg_, a['n']))
        r = letter_item(pg_, lang, item(pg_, a['n']), words_kept({k: v for k, v in a.items() if k != 'lang'}, t), page_letter_height(items_of(pg_).values()))
        if r.get('name'):
            nm = r['name'].split('/', 1)[-1]
            textform.look_back(pg_, lang, nm, was)
            place_back(pg_, lang, nm, item(pg_, a['n']), before)
        return 'done: ' + json.dumps({k: r.get(k) for k in ('name', 'font', 'size', 'lines', 'bounds', 'state')}, ensure_ascii=False) + \
            ''.join(' ' + c for c in r.get('checks') or []) + (f" Note: {r['note']}" if r.get('note') else '')
    if name == 'edit_text' and a.get('font') and a.get('n') is not None and a.get('size') in (None, '') and a.get('letter_height') is None:
        # (another font, its letters as tall as they are: the size its capitals keep their height at; CMP4-sonnet's
        # SPLASH went to size 51 in CrashLanding BB)
        import agent
        import fontpick
        b = item_input(pg_, name, dict(a))
        t = next((x for x in pg_.texts(b.get('lang') or base_lang(pg_.project)) if x['name'] == b.get('name')), {})
        try:
            old, new = agent._font_file_of(text_font(t)) if t.get('font') else None, agent._font_file_of(a['font'])
        except ValueError:
            old = new = None
        if old and new and t.get('size'):
            a = dict(a, size=round(float(t['size']) * fontpick.cap_ratio(P.font_file(old)) / fontpick.cap_ratio(P.font_file(new)), 1))
    if name == 'edit_text' and a.get('letter_height') is not None:
        # (the capitals' height, as the raw's letters measure: the size it takes in the text's font)
        a = dict(a)
        lh = float(a.pop('letter_height'))
        b = item_input(pg_, name, dict(a)) if a.get('n') is not None else a
        lang = b.get('lang') or base_lang(pg_.project)
        if not a.get('size'):
            import agent
            import fontpick
            t = next((x for x in pg_.texts(lang) if x['name'] == b['name']), {})
            fam = a.get('font') or t.get('font')
            try:
                ff = agent._font_file_of(fam) if fam else None
            except ValueError:
                ff = None
            ff = ff or P.font_roles(pg_.project)['dialogue']
            a['size'] = round(lh / fontpick.cap_ratio(P.font_file(ff)), 1)
    out = pg_.run(name, filled_input(pg_, name, item_input(pg_, name, a)))
    return new_lines_centred(pg_, a, out) if name == 'edit_text' else out


OFF_RAW_CHECK = re.compile(r" CHECK \S+: off the raw's letters' middle [^:]*: edit_text dx [-\d.]+, dy [-\d.]+ \(or center_in_balloon\) puts it there\.")


def new_lines_centred(pg_, a, out):
    """An edit_text's own lines for item n, with no place of its own: on the middle center_in_balloon takes (t6 sbr p001's new lines stood
    16 px low, and centring them cost a round of three). Where it can't be centred, the answer stays as it was. -> the answer."""
    if a.get('n') is None or a.get('name') or not isinstance(a.get('text'), str) or not isinstance(out, str) or not out.startswith('done'):
        return out
    if any(a.get(k) is not None for k in ('dx', 'dy', 'x', 'y', 'box')):
        return out
    said = call(pg_, 'center_in_balloon', {'n': a['n'], **({'lang': a['lang']} if a.get('lang') else {})})
    if not isinstance(said, str) or said.startswith(('NOT', 'nothing', 'not ')):
        return out
    return OFF_RAW_CHECK.sub('', out) + f' ({said})'


def filled_input(pg_, name, a):
    """An agent tool's input with `lang` the work's base language when the tool needs one and it is not given (H1-1's
    add_text without it failed with a bare 'lang'); translate_text's is the language it translates to, never guessed."""
    import agent
    sch = next((t['input_schema'] for t in agent.TOOLS if t['name'] == name), None)
    if sch is None or name == 'translate_text' or 'lang' not in (sch.get('required') or []) or a.get('lang'):
        return a
    return dict(a, lang=base_lang(pg_.project))


N_PROP = {'type': 'integer', 'description': "detect's item number (its fragment number): the tool takes the item's box, zone, balloon or text from it"}

FLOW_TOOLS = [
    {'name': 'page_auto', 'description': 'The whole page in one call, once you translated it: clean_items "all" (the sound effects and the '
     'texts that read the same too: the clean keeps no text), every AI mask it proposes queued for Manga LaMa at once (an unsure item\'s '
     'too when you give its text), letter_items with your texts, review, review\'s fixes that need no new words (lines like the raw\'s, size, '
     'bold, angle, font and italic, colour, outline, the middle: each item re-lettered by letter_items with them, kept only when review '
     'finds it better), up to 5 rounds; saved once. Answers ONE verdict (bueno, no, or pendiente: only Manga LaMa still to land), '
     'warning (an item marked `translate` you left out with except), left: the items with problems still, each with what, why and its exact '
     'fix (mostly "a shorter translation": words that do not fit like the raw\'s), items: each item\'s font, size, lines, `wider` (your '
     'text wider than the raw\'s room at its size, by how much: shorten it with your first fixes) and `look` (the OCR missed part of the raw '
     'there, [?]: look at its raw crop before trusting your translation), waiting_lama: the items '
     'Manga LaMa still has to redraw (it lands by itself on a GPU worker of the team), proposals: detect\'s unsure items you gave no text '
     'for, left as the raw has them (no problem: detect {"reject":[…]} clears them for everyone), rejected: the items detect has rejected, '
     'a half-hidden sound effect (detect\'s partial) hidden like the raw by itself, fixed, items (font, size, lines, clean), times and '
     'one picture of every item raw | yours (image_url) and the whole page raw | yours (page_url).',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['items'], 'properties': {
         'lang': {'type': 'string', 'description': "default: the work's base language"},
         'items': {'type': 'array', 'items': {'type': 'object', 'required': ['n', 'text'], 'properties': {
             'n': {'type': 'integer'}, 'text': {'type': 'string', 'description': 'your translation; \\n only to force a break'},
             'role': {'type': 'string'}, 'font': {'type': 'string'}, 'size': {'type': 'number'}, 'letter_height': {'type': 'number'},
             'rotate': {'type': 'number'}, 'bold': {'type': 'boolean'}, 'hscale': {'type': 'number'},
             'occlude': {'type': 'string', 'enum': ['like_raw']}}}, 'description': "every item's translation (letter_items' items)"},
         'retype': {'type': 'boolean', 'description': 'letter again the items already typed (they stay as they are, kept_typed, unless you name them in items)'},
         'except': {'type': 'array', 'items': {'type': 'integer'}, 'description': 'items not to clean (not lettering: better, reject them in detect); an item detect marks `translate` (a side column, a translator\'s note) is text: it warns'},
         'letter_height': {'anyOf': [{'type': 'number'}, {'type': 'object'}], 'description': "letter_items' letter_height (per role)"},
         'size': {'anyOf': [{'type': 'number'}, {'type': 'object'}], 'description': "letter_items' size (per role)"}}}},
    {'name': 'type_auto', 'description': 'Only the type, in one call, on a page in any state: page_auto without its clean. letter_items with your texts '
     '(the guion, or items), review, review\'s fixes, up to 5 rounds; saved once. It never changes the clean layers, never queues Manga LaMa, never '
     'upscales: the page\'s language layer over the base, the raw\'s letters still under it, is the result. A text already typed stays as it is '
     '(kept_typed), unless you name it in items or give retype:true. Answers verdict, type (bueno | no: the type alone), clean (hecha | parcial | '
     'pendiente), clean_pending, left, items (font, size, lines), times, image_url (each item, its letters measured as if the raw\'s were gone) and '
     'dim_url (the whole page with the base dimmed behind the text).',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'properties': {
         'lang': {'type': 'string'}, 'retype': {'type': 'boolean', 'description': 'letter again what is already typed'},
         'items': {'type': 'array', 'items': {'type': 'object', 'required': ['n', 'text'], 'properties': {
             'n': {'type': 'integer'}, 'text': {'type': 'string', 'description': 'your translation; \\n only to force a break'},
             'role': {'type': 'string'}, 'font': {'type': 'string'}, 'size': {'type': 'number'}, 'letter_height': {'type': 'number'},
             'rotate': {'type': 'number'}, 'bold': {'type': 'boolean'}, 'hscale': {'type': 'number'},
             'occlude': {'type': 'string', 'enum': ['like_raw']}}}, 'description': "letter_items' items (default: the guion)"},
         'except': {'type': 'array', 'items': {'type': 'integer'}},
         'letter_height': {'anyOf': [{'type': 'number'}, {'type': 'object'}], 'description': "letter_items' letter_height (per role)"},
         'size': {'anyOf': [{'type': 'number'}, {'type': 'object'}], 'description': "letter_items' size (per role)"}}}},
    {'name': 'review', 'description': 'review in this same call, after the calls before it (your fixes): the page against the raw item by '
     'item. One round of the quality recipe (one call of fixes ending with review; at most 10, it says "ronda N de 10"). Answers ONE verdict: '
     'bueno, no (left: each item with its problems, what, why and the exact fix; a fix already tried says so in `tried`) or pendiente '
     '(only Manga LaMa still to land, by itself), waiting_lama, one picture of the items (image_url) and the whole page (page_url). It '
     'remembers the page: the fixes it gave, the items it passed (not opened again while their lettering does not change), the false '
     'alarms set aside with `dismiss` (kept for everyone on the page). End your one call of fixes with it.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'properties': {
         'reopen': {'type': 'boolean', 'description': 'true: the rounds of fixes start again from 0 (a page that needs more work than the rounds gave: the owner wants it right)'},
         'lang': {'type': 'string'}, 'items': {'type': 'array', 'items': {'type': 'integer'}, 'description': 'only these (default all)'},
         'dismiss': {'type': 'array', 'items': {'type': 'object', 'required': ['n', 'kind', 'why'], 'properties': {
             'n': {'type': 'integer'}, 'kind': {'type': 'string', 'description': "the problem's kind (leftover, size, …)"},
             'why': {'type': 'string', 'description': 'what it is instead: "the hair\'s own white, not letters"'}}},
             'description': 'false alarms you checked up close, set aside for good'}}}},
    {'name': 'clean_items', 'description': 'Clean detect\'s items one after the other, on the server and free: each goes down its ladder '
     '(bubble_clean, then a fill from a plain ground, then erase: plain parts filled, the drawing left for Manga LaMa on a GPU worker of the '
     'team), is checked on the clean view (letters left?) and shows on the page as it lands. Answers per item: method, state (ok, left: '
     'letters still there with their box, mask_proposed: an AI mask to check and queue with ai_remove (sure: false: a proposal of detect\'s '
     'on the art, nothing changed: queue it if it is lettering, else reject it in detect), waiting_lama, skipped: cleaned already, a '
     'proposal in a balloon or a sound effect the work keeps, failed) and next: what to do; `masks`: every AI mask proposed. items: their '
     'numbers, or "all"; queue: true: its sure masks queued at once, as a chapter\'s clean does.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'properties': {
         'items': {'description': '[n, ...] or "all" (the sound effects too when the work\'s rules translate them)', 'anyOf': [{'type': 'array', 'items': {'type': 'integer'}}, {'type': 'string', 'enum': ['all']}]},
         'except': {'type': 'array', 'items': {'type': 'integer'}, 'description': 'items left out of "all" (cleaned later by number). '
                    'The clean has no text at all: a text that reads the same in your language (a "Nyan~", a name) is cleaned too and lettered again'},
         'redo': {'type': 'boolean', 'description': 'clean items again: their cleans go first, an AI mask it needs is queued at once'}}}},
    {'name': 'letter_items', 'description': 'Letter your translations in detect\'s items in one call: each in its item\'s font_hint (the work\'s '
     'font for its role, dialogue, shout, narration, sound, unless another is clearly closer to the raw\'s letters), at the raw\'s letter '
     'size, its lines broken like the raw\'s block (about as wide and as many lines; at a compound\'s own hyphen, FARIS-CHAN, when needed), '
     'centred (a closed balloon\'s middle; a balloon cut by the page or its panel, or open: the raw\'s letters\' middle), in the raw\'s colour '
     'and outline, faux bold only as the work\'s rules say (negrita) or where the raw\'s strokes are clearly heavier (bold, bold_why). A text '
     'that reads the same in your language (a name, a "Nyan~") is lettered again with the same text, like the raw. It fixes its own CHECKs '
     'before answering (lines broken again, nudged, a little smaller down to 90% of the size aimed at, narrowed to hscale 85; smaller only '
     'with a note). Units, in every input and answer: size = the font\'s size, raw px; letter_height = its capitals\' height, raw px (what the '
     'raw\'s letters measure). Answers per item: font and why, size, letter_height, raw_letter_height, of_raw (letter_height over the '
     'raw\'s), bold and why, the CHECKs it could not fix; and raw_letter_height per role (the median of its items\'), to set one size per '
     'role in the next call.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['items'], 'properties': {
         'lang': {'type': 'string', 'description': "default: the work's base language"},
         'letter_height': {'description': "for every item, or per role ({\"dialogue\": 29}): the capitals' height, raw px (an item's own "
                           "size or letter_height comes first; default: each item's raw letters)", 'anyOf': [{'type': 'number'}, {'type': 'object'}]},
         'size': {'description': "for every item, or per role ({\"dialogue\": 33}): the font's size, raw px", 'anyOf': [{'type': 'number'}, {'type': 'object'}]},
         'font': {'type': 'string', 'description': "for every item that names none: a library family or file"},
         'items': {'type': 'array', 'items': {'type': 'object', 'required': ['n'], 'properties': {
             'n': {'type': 'integer'}, 'text': {'type': 'string', 'description': 'your translation; \\n only to force a break (default: the '
                                                 "guion's entry for the item, else the words it is lettered with now)"},
             'role': {'type': 'string', 'description': 'dialogue, shout, thought, narration, note, sound, title: overrides the guess'},
             'font': {'type': 'string', 'description': "a library family or file: overrides the item's font_hint"},
             'hscale': {'type': 'number', 'description': 'letter width % (85-100; default the font_hint\'s)'},
             'rotate': {'type': 'number', 'description': "degrees, + clockwise (default: a SFX or art lettering takes the raw's "
                        "letters' angle when it is sure, answered as angle)"},
             'skew': {'type': 'number', 'description': "degrees the letters lean past their font's own, + top to the right (a SFX "
                      "whose raw letters look more italic than its font; default: a SFX leans by what the raw's measure past the font's)"},
             'occlude': {'type': 'string', 'enum': ['like_raw'], 'description': "a SFX the raw's drawing half hides (a wall, a "
                         "character in front): the whole word set at the raw's size and hidden exactly past the edge where the raw's "
                         "letters stop, answered as occluded with a compare box"},
             'letter_height': {'type': 'number', 'description': "its capitals' height, raw px (default: the raw's letters', measured)"},
             'size': {'type': 'number', 'description': "the font's size, raw px (instead of letter_height)"},
             'bold': {'type': 'boolean', 'description': "faux bold (default: the work's rules, negrita, and the raw's strokes)"},
             'box': {'type': 'array', 'items': {'type': 'number'}, 'description': 'where it goes, raw px (default the balloon\'s inside)'}}}}}}},
    {'name': 'text_perspective', 'description': 'A text\'s real perspective, as the app\'s Perspectiva: its letters drawn in four corners, still editable '
     'type. For lettering on a surface seen at an angle (a sign, a poster, a wall) whose raw lines converge; rotate and skew only turn or lean it, '
     'this makes one end smaller. Not for a plain balloon or a text that is only tilted (edit_text rotate). corners: four [x, y], raw px, clockwise from '
     'the top left, any shape (Libre); or edge (top, right, bottom, left) and by: that edge wider by that many raw px on each side, narrower when '
     'negative (Perspectiva, in pairs), the frame being the flat text\'s; flat: true takes it off. Each call starts from the flat text, so give the '
     'final corners, not a step (detect\'s quads say where the raw\'s lines lie). Set words, size and font first. Answers bounds_raw, corners, flat_box and '
     'look: the compare call to check it.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'properties': {
         'lang': {'type': 'string'}, 'name': {'type': 'string'},
         'corners': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}}, 'description': '[[x, y] x 4], raw px, clockwise from the top left'},
         'edge': {'type': 'string', 'enum': ['top', 'right', 'bottom', 'left']}, 'by': {'type': 'number', 'description': 'raw px on each side of the edge; negative: narrower'},
         'flat': {'type': 'boolean'}}}},
    {'name': 'text_shape', 'description': 'What a text\'s lines wrap in, as the app\'s Forma: point (Sin ajuste: lines break only at your \\n; what it shows now stays), '
     'box (Caja), ellipse (Elipse, for a round balloon) or free (Libre: points, a contour; a balloon of odd shape, or a text flowing round something). '
     'The size stays: the words re-wrap. box or ellipse: box [x0, y0, x1, y1], raw px (default: round its letters, grown till all show). free: points [[x, y]...], raw px. '
     'A wrapping shape hyphenates in the text\'s language. letter_items sets its own lines like the raw\'s: use this only when those can\'t take the balloon\'s form. '
     'Answers shape, lines, hidden_letters (what does not fit: it is not drawn), look.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['shape'], 'properties': {
         'lang': {'type': 'string'}, 'name': {'type': 'string'}, 'shape': {'type': 'string', 'enum': ['point', 'box', 'ellipse', 'free']},
         'box': {'type': 'array', 'items': {'type': 'number'}}, 'points': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}}}}}},
    {'name': 'text_style', 'description': 'The style of a text\'s words, as the app\'s type panel, only what you say and nothing re-fitted: word (the first time it is '
     'written; nth for a later one) or range [start, end] for those words alone, none for all. For a stressed word bold or in another colour like the raw\'s; tracking, '
     'alignment, capitals. font, size (raw px), color, bold and italic (faux), tracking (1/1000 em), leading (share of the size), hscale and vscale (%), baseline '
     '(normal, superscript, subscript), caps (normal, small, all), underline, strike; of the whole text: align (left, center, right, justify) and tag (the work\'s tag\'s look: '
     'font, colour, outline, align, case), gradient and shadow. To change words, fit or move: edit_text. Answers runs (each part\'s style) and look.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'properties': {
         'lang': {'type': 'string'}, 'name': {'type': 'string'}, 'word': {'type': 'string'}, 'nth': {'type': 'integer'},
         'gradient': {'type': ['object', 'null'], 'description': 'the whole text\'s fill instead of its colour: {"kind": "linear", "angle": 90, "stops": [[0, "#ffdd33"], [1, "#ff6600"]]}; kind radial '
                      'goes from the centre out; angle 0 left to right, 90 bottom to top; null back to its colour',
                      'properties': {'kind': {'type': 'string', 'enum': ['linear', 'radial']}, 'angle': {'type': 'number'}, 'stops': {'type': 'array', 'items': {'type': 'array'}}}},
         'shadow': {'type': ['object', 'null'], 'description': 'the whole text\'s shadow, cast by the letters and their outline: {"color": "#cc0000", "angle": 135, "distance": 6, "blur": 0, "spread": 0, "opacity": 100}; '
                    'raw px; angle of the light as in Photoshop, 135 falls down and to the right; blur 0 is a hard edge, spread (%) only acts with a blur; null removes it',
                    'properties': {'color': {'type': 'string'}, 'angle': {'type': 'number'}, 'distance': {'type': 'number'}, 'blur': {'type': 'number'}, 'spread': {'type': 'number'}, 'opacity': {'type': 'number'}}},
         'range': {'type': 'array', 'items': {'type': 'integer'}}, 'font': {'type': 'string'}, 'size': {'type': 'number'}, 'color': {'type': 'string'},
         'bold': {'type': 'boolean'}, 'italic': {'type': 'boolean'}, 'tracking': {'type': 'number'}, 'leading': {'type': 'number'}, 'hscale': {'type': 'number'},
         'vscale': {'type': 'number'}, 'baseline': {'type': 'string', 'enum': ['normal', 'superscript', 'subscript']}, 'caps': {'type': 'string', 'enum': ['normal', 'small', 'all']},
         'underline': {'type': 'boolean'}, 'strike': {'type': 'boolean'}, 'align': {'type': 'string', 'enum': ['left', 'center', 'right', 'justify']}, 'tag': {'type': 'string'}}}},
    {'name': 'tag_from_text', 'description': 'A text\'s whole look saved in a tag of the work, a new one or one it has, as the app\'s Guardar en: font and face, fill or gradient, outline, '
     'shadow, caps, bold, italic, alignment, a leading set by hand. The texts that follow the tag, on this page and the work\'s, take the change, each but for what is its own, and later pages are lettered '
     'in it with no call. The text\'s guion entry says that tag from then on. size: "auto" (like the raw\'s letters), "this" (this text\'s), or a number; none: the tag\'s rule as it is. '
     'role for a new tag: dialogue, shout, narration, thought, note, sound, title (none: its entry\'s tag\'s). Costs no round. Answers followed: how many took it, here and on other pages.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['tag'], 'properties': {
         'n': {'type': 'integer'}, 'name': {'type': 'string'}, 'lang': {'type': 'string'}, 'tag': {'type': 'string'}, 'role': {'type': 'string'}, 'size': {}}}},
    {'name': 'occlude', 'description': 'Hide an item\'s text where the raw\'s drawing covers its letters (a "Ta" whose "p" is '
     'behind a wall): measured on the raw, the edge along which its letters stop short against the drawing, and the text faded to '
     'nothing past it. Answers the edge, the side and a compare box to look at; "nothing covers" when the raw\'s letters are whole.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['n'], 'properties': {
         'n': {'type': 'integer'}, 'lang': {'type': 'string'},
         'anchor': {'type': 'boolean', 'description': 'also move the text so it starts where the raw\'s letters show (default false)'}}}},
]
# (one pass of a page's clean and Replicar tipeo inside tools: after the ones agents reach for first)
FLOW_TOOLS += [
    {'name': 'replicate', 'description': 'Replicar tipeo inside a tools call: each entry of those languages\' guion lettered like the base '
     'text of its item (translate_text), its *marks* set; finish: true then polish of them all and fix_all of each. The same as POST replicate.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['to'], 'properties': {
         'to': {'anyOf': [{'type': 'string'}, {'type': 'array', 'items': {'type': 'string'}}]}, 'finish': {'type': 'boolean'}}}},
    {'name': 'find_text', 'description': 'The page\'s text found by Shin3 (Limpieza\'s Buscar texto con IA), as blocks: id, box (raw px), px, '
     'its item n, the way to clean it (globo: a closed plain balloon; relleno: plain paper around; color: one flat colour; ia: on the '
     'drawing, Manga LaMa) and why; and the page with each block boxed in its method\'s colour (image). The first step of a page\'s '
     'clean: look, then clean_selection with what you set right.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'properties': {}}},
    {'name': 'clean_selection', 'description': 'find_text\'s blocks cleaned in ONE call, as you set them: keep "all" or [ids], drop [ids] '
     '(not text), methods {id: globo|relleno|color|ia} (a plain balloon to globo, a sound on the drawing to ia), add [{box, method, n?}] '
     'for what it missed. Globo, relleno and color at once on the server; the ia blocks queued for Manga LaMa together. Then review.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'properties': {
         'keep': {'anyOf': [{'type': 'string', 'enum': ['all']}, {'type': 'array', 'items': {'type': 'string'}}]},
         'drop': {'type': 'array', 'items': {'type': 'string'}},
         'methods': {'type': 'object', 'additionalProperties': {'type': 'string', 'enum': ['globo', 'relleno', 'color', 'ia']}},
         'add': {'type': 'array', 'items': {'type': 'object', 'properties': {'box': {'type': 'array', 'items': {'type': 'number'}},
                                                                             'method': {'type': 'string'}, 'n': {'type': 'integer'}}}}}}},
]


def extend_tools(tools):
    """The agent's tool list with `n` on every tool about an item (what it named becomes optional) and the two
    item tools first."""
    for t in tools:
        if t['name'] in NAME_TOOLS + PLACE_TOOLS + ('remove_clean',):
            sch = t['input_schema']
            sch.setdefault('properties', {})['n'] = N_PROP
            keep = {'lang', 'text'} if t['name'] == 'translate_text' else {'text', 'method'}
            if sch.get('required'):
                sch['required'] = [r for r in sch['required'] if r in keep]
    names = {t['name'] for t in tools}
    return [t for t in FLOW_TOOLS if t['name'] not in names] + tools


# (the fixes fix_all applies by itself: a place, a size, a spacing; a clean, a translation or a font stay the agent's)
FIX_ALL_TOOLS = ('edit_text', 'center_in_balloon', 'center_on_original', 'polish')


def fix_all(pg_, a, by=''):
    """review's own fixes applied in one call (the Fire Punch letterer read each one and called it by hand, page after
    page): review the language, run every fix that is one of FIX_ALL_TOOLS with its exact arguments, review again, at
    most two rounds. -> what was applied and what is left, as review says it."""
    import auto
    lang = a.get('lang') or base_lang(pg_.project)
    done, skipped = [], []
    rv, fresh = None, False
    for _round in range(2):
        rv, fresh = json.loads(auto.review_tool(pg_, {'lang': lang}, by)), True
        todo = []
        for e in rv.get('left') or []:
            # (centring last: a size or leading moves the block, and a centring that moved nothing took item 9's
            # turn while its size waited, Fire Punch c007 p172's pt)
            for p_ in sorted(e.get('problems') or [], key=lambda p_: p_.get('kind') == 'off_centre'):
                # (a fix's call, then its words: «edit_text {…}, lines broken again» was read as none, Fire Punch c007 p172's pt size)
                m = re.match(r'\s*([a-z_]+)\s+(\{.*?\})(?:\s|$|[(,;:])', str(p_.get('fix') or ''))
                if not m:
                    continue
                if m.group(1) not in FIX_ALL_TOOLS:
                    skipped.append(f"item {e.get('n')} {p_['kind']}: {p_['fix'][:120]}")
                    continue
                try:
                    args = json.loads(m.group(2))
                except ValueError:
                    continue
                if '…' in m.group(2):
                    continue
                args.setdefault('lang', lang)
                todo.append((e.get('n'), p_['kind'], m.group(1), args))
                break  # (one fix an item a round: the next is measured again after it)
        if not todo:
            break
        fresh = False
        for n, kind, tool, args in todo:
            try:
                said = call(pg_, tool, args, by)
                done.append(f"item {n} {kind}: {tool} {json.dumps(args, ensure_ascii=False)} -> {str(said)[:100]}")
            except Exception as e:  # noqa: BLE001
                done.append(f"item {n} {kind}: {tool} failed: {e}")
    # (reviewed again only after a change: a review is the slow part, the letterer's pages took 10 minutes)
    if not fresh:
        rv = json.loads(auto.review_tool(pg_, {'lang': lang}, by))
    return json.dumps({'applied': done, 'for_you': sorted(set(skipped)), 'summary': rv.get('summary'), 'left': rv.get('left')}, ensure_ascii=False)
