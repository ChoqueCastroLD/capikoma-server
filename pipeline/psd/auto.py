"""page_auto: a page done in one call after the agent translated it (the agent API's one-minute path).

clean_items "all" -> every AI mask it proposed queued for Manga LaMa at once (a mask made from detect's letters is
good: approved; an unsure item's too when the agent gave a text for it), or held for the agent's look with `hold` (Máxima calidad: maskcheck) -> letter_items -> review, in this same
session, on the views as the session has them (no save, no render between) -> review's fixes that one call can do,
given to letter_items for their item (its own checks settle them) or done as review says (a colour, an outline, a
move to the middle) -> review again on those items; an item that came out no better goes back to how it was.
Bounded (ROUNDS). The page is saved once, by the job, at its end. -> {verdict, items left with their problems and
exact fix, waiting_lama, the review's picture, times}.

type_auto is the same call with the clean left out (clean_step): the page's text over the raw's letters, on a page in
any state; it never touches the clean layers, queues Manga LaMa or changes the page's size. Either of them leaves a text
already typed as it is, unless it is asked to (`items` naming it, `retype`)."""
import difflib, json, math, os, re, threading, time

import cv2

import page as P
import flow
import letterfit
import script

ROUNDS = 3
# the problems one call fixes, how bad each is (an item is kept as fixed only when its sum goes down)
WEIGHT = {'outline_cross': 4, 'panel_cross': 4, 'duplicate': 4, 'cut': 3, 'untouched': 3, 'leftover': 3, 'no_text': 3, 'hidden': 3, 'invisible': 3, 'whole': 3,
          'size': 2, 'lines': 1, 'block': 1, 'off_centre': 1, 'angle': 1, 'bold': 1, 'font': 1, 'colour': 1, 'outline': 1, 'shadow': 1,
          'hyphen': 1, 'stain': 2, 'blur': 2, 'error': 1}
# (review's words for a problem only time fixes: Manga LaMa on a worker)
WAITS = ('waiting',)
# letter_items' input an item takes from review's fix (edit_text's names for them; a text with its lines, review's
# plan, is set with them as given)
LETTER_KEYS = {'size': 'size', 'letter_height': 'letter_height', 'bold': 'bold', 'font': 'font', 'hscale': 'hscale', 'role': 'role',
               'text': 'text'}
EDIT_KEYS = {'color', 'stroke', 'angle', 'dx', 'dy', 'italic', 'leading'}


def sketched(v):
    """Whether a call's input holds a sketch for the agent: a value that is only "…" (its words to choose, "…\\n…"),
    or "…" for a number or a shape; a text with an ellipsis in it ("¿Q-QUÉ…?") is words."""
    if isinstance(v, dict):
        return any(sketched(x) for x in v.values())
    if isinstance(v, list):
        return any(sketched(x) for x in v)
    # (and "<the closest>", "<its pick>": a value for the agent to choose)
    return isinstance(v, str) and bool(v.strip()) and (not v.replace('…', '').replace('\n', '').strip() or bool(re.fullmatch(r'<[^<>]+>', v.strip())))


def calls_in(fix):
    """The tool calls a review fix names, in order, each `name {json}`: [(name, input)]; one with a sketch in it
    (sketched) is for the agent, not a call."""
    out = []
    dec = json.JSONDecoder()
    for m in re.finditer(r'\b(edit_text|center_in_balloon|letter_items|match_font|fade|clip_to_panel)\s+(?=\{)', fix or ''):
        try:
            v, _ = dec.raw_decode(fix, m.end())
        except ValueError:
            # ("dx":… is no JSON: a sketch)
            continue
        # (letter_items' "text":"…" is the agent's text, kept as it is: the rest of it is the call)
        bare = dict(v, items=[{k: x for k, x in e.items() if k != 'text'} for e in v.get('items') or [] if isinstance(e, dict)]) \
            if isinstance(v, dict) and m.group(1) == 'letter_items' else v
        # (match_font's "new_text":"…" is the agent's words too: page_auto's pick draws them)
        if isinstance(bare, dict) and m.group(1) == 'match_font':
            bare = {k: x for k, x in bare.items() if k != 'new_text'}
        if isinstance(v, dict) and not sketched(bare):
            out.append((m.group(1), v))
    return out


def plan_fix(n, problems, cur, pick=None, depth=1):
    """What one round does for item n from its review problems: (letter_items' new input or None, [edit calls]).
    `cur`: the item's letter_items input now. A problem's first `depth` calls that are whole (no "…") are taken (the
    next rung of its fix when the first came out no better: outline_cross's "center_in_balloon; if it still crosses:
    edit_text size, then center_in_balloon"); match_font's is its pick (`pick(n)`: a family or None), set as the
    item's font."""
    new, edits = dict(cur), []
    for p in problems:
        if p['kind'] in WAITS:
            continue
        fix = str(p.get('fix') or '')
        # (a fix's other way, "center_in_balloon (or edit_text dx, dy)", is its next rung alone, not after the first)
        calls = calls_in(fix.split('(or ', 1)[1])[:depth - 1] if depth > 1 and '(or ' in fix else calls_in(fix)[:depth]
        for name, v in calls:
            if name == 'edit_text' and int(v.get('n', -1)) == n:
                lk = {k: v[k] for k in v if k in LETTER_KEYS}
                if lk:
                    if 'size' in lk:
                        new.pop('letter_height', None)
                    if 'letter_height' in lk:
                        new.pop('size', None)
                    new.update({LETTER_KEYS[k]: x for k, x in lk.items()})
                ek = {k: v[k] for k in v if k in EDIT_KEYS}
                if ek:
                    edits.append(('edit_text', {'n': n, **ek}))
            elif name == 'center_in_balloon' and int(v.get('n', -1)) == n:
                edits.append(('center_in_balloon', dict(v)))
            elif name == 'match_font' and int(v.get('n', -1)) == n and pick:
                fam = pick(n)
                if fam:
                    new['font'] = fam
            elif name == 'letter_items':
                for e in v.get('items') or []:
                    if int(e.get('n', -1)) == n:
                        new.update({k: x for k, x in e.items() if k not in ('n', 'text')})
    return (new if new != cur else None), edits


def own_face(problems, cur, new):
    """review's lean fix again in the font the item has (its "in its own face: skew" for a face that leans), or None."""
    for p in problems:
        m = re.search(r'in its own face: skew (-?[\d.]+)', str(p.get('fix') or ''))
        if p['kind'] == 'font' and m and new:
            e = dict(new, skew=float(m.group(1)))
            e.pop('font', None)
            return dict(e, **({'font': cur['font']} if cur.get('font') else {}))
    return None


FACE_OFF = 1.2  # a tag's font this much lighter or heavier than the raw's letters (review's weight, the tag's texts' median): a face of its family as heavy


def tag_fonts(items, groups):
    """The items whose guion tag chose their font (script.entry_row: a tag's font that isn't its role's): {n: its font}. Each is
    set apart (`alone`) from an alike group of the raw that holds another font's items, so no group's face takes it (the
    letterer's bug 6: una obra de prueba's RELATO narrations, Lora by their tag, came out in six faces). `groups`: flow.alike_groups."""
    held = {int(e['n']): e['font'] for e in items if e.get('tag') and e.get('font')}
    for e in items:
        n = int(e['n'])
        if n in held and any(held.get(m) != held[n] for m in groups.get(n) or [] if m != n):
            e['alone'] = True
    return held


def family_of(font, index):
    """A font's family key (letterfit.family_key) by its file or name in the feature index, or None."""
    import agent
    try:
        f = P.font_file(agent._font_file_of(font))
    except (ValueError, SystemExit):
        return None
    return next((letterfit.family_key(e[0]) for e in index if P.font_file(e[1]) == f), None)


def hold_font(new, now, index):
    """letter_items' new input for an item whose tag chose its font: a fix's font of another family is not taken (the tag's
    stays, `now`'s), one of its family is (a face as heavy as the raw's). -> the input."""
    if not new or not new.get('font') or not now.get('font') or new['font'] == now['font']:
        return new
    if family_of(new['font'], index) and family_of(new['font'], index) == family_of(now['font'], index):
        return new
    return dict(new, font=now['font'])


def family_face(index, font, ratio=None, want=None):
    """The face of `font`'s family (same lean) whose strokes are as heavy as the raw's letters: `want` their weight as the font
    index measures a font's (fontpick's sw), or `ratio` the text's weight over the raw's as review measured it; None when the
    font's own face is as close. -> its file under fuentes/."""
    import agent
    import numpy as np
    try:
        cur = P.font_file(agent._font_file_of(font))
    except (ValueError, SystemExit):
        return None
    me = next((e for e in index if P.font_file(e[1]) == cur and e[3].get('sw')), None)
    if not me or not (ratio or want):
        return None
    want, fam, lean = want or me[3]['sw'] / ratio, letterfit.family_key(me[0]), float(me[3].get('slant') or 0)
    faces = [e for e in index if letterfit.family_key(e[0]) == fam and e[3].get('sw') and abs(float(e[3].get('slant') or 0) - lean) < 4]
    off = lambda e: abs(float(np.log(e[3]['sw'] / want)))
    best = min(faces, key=off)
    if P.font_file(best[1]) == cur or off(me) <= np.log(FACE_OFF) or off(best) >= 0.7 * off(me):
        return None
    return str(best[1]).replace('\\', '/').split('/fuentes/', 1)[-1]


def raw_faces(pg_, items, held, index):
    """Each tag's chosen font in the face of its family as heavy as the raw's letters, by their weight as letterfit measured
    them on the raw (its font hints, cached per page), before lettering: the letterer's bug 7, review said Lora-Bold was 0.94
    of the raw's weight and Regular 0.4, and page_auto left it to a fix per page. Every text of the tag on the page takes the
    face its texts' median says. -> {n: the face set}."""
    import statistics
    its = flow.items_of(pg_)
    try:
        hints_ = letterfit.font_hints(pg_.project, pg_.ch, pg_.pg, list(its.values()), raw=pg_.raw)
    except Exception as ex:  # noqa: BLE001
        pg_.log(f'page_auto: font hints: {ex}')
        return {}
    done = {}
    for font in sorted(set(held.values())):
        ns = [n for n, f in held.items() if f == font and n in its]
        ws = [h['raw']['weight'] for h in (hints_.get(letterfit.item_key(its[n])) or {} for n in ns) if (h.get('raw') or {}).get('weight')]
        face = family_face(index, font, want=statistics.median(ws)) if ws else None
        if not face:
            continue
        pg_.log(f"page_auto: {font} in {face}, as heavy as the raw's letters ({statistics.median(ws):.3f} of their height)")
        for e in items:
            if int(e['n']) in ns:
                e['font'] = held[int(e['n'])] = done[int(e['n'])] = face
    return done


def tag_faces(pg_, lang, held, inputs, known, index, by):
    """Each tag's chosen font in the face of its family as heavy as the raw's letters, by review's first measure of its texts on
    the page (their median), before any round (the letterer's bug 7: review said Lora-Bold was 0.94 of the raw's weight and
    Regular 0.4, and page_auto left it to a fix per page). -> {n: the face set}."""
    import statistics
    done = {}
    for font in sorted(set(held.values())):
        ns = [n for n, f in held.items() if f == font and n in inputs]
        rs = [me['weight'] / me['raw_weight'] for me in (((known.get(n) or {}).get('measures') or {}) for n in ns) if me.get('weight') and me.get('raw_weight')]
        if rs:
            pg_.log(f'page_auto: {font} at {statistics.median(rs):.2f} of the raw\'s weight ({len(rs)} of its {len(ns)} texts measured)')
        if not rs or 1 / FACE_OFF <= statistics.median(rs) <= FACE_OFF:
            continue
        face = family_face(index, font, statistics.median(rs))
        if not face:
            continue
        pg_.log(f'page_auto: {font} in {face}, as heavy as the raw\'s letters ({statistics.median(rs):.2f} of their weight)')
        for n in ns:
            e = dict(inputs[n], font=face)
            got = set_item(pg_, lang, e, [], by)
            if got.get('state') in ('ok', 'check'):
                inputs[n], held[n], done[n] = e, face, face
    return done


def font_pick(pg_, n, words=''):
    """match_font's pick for item n drawing the agent's `words`: a sound effect's for its stroke (agent.sfx_match),
    else the closest by shape (agent.match_font); None when it measures nothing."""
    import agent
    it = flow.item(pg_, n)
    read = (it.get('text') or '').replace(P.UNREAD, '')
    try:
        if it.get('sfx'):
            return agent.sfx_match(pg_.project, pg_.raw, it['text_box'], read, words)['pick']['family']
        return (agent.match_font(pg_.raw, it['text_box'], read, words, it.get('lines'))['fonts'] or [{}])[0].get('family')
    except Exception as ex:  # noqa: BLE001
        pg_.log(f'page_auto: match_font {n}: {ex}')
        return None


def like_input(pg_, n, words, lrow, cur):
    """letter_items' input that sets item n's `words` in lines like the raw's (letterfit.plan_ladder, like_only, at the
    raw's leading) at the smallest size and width letter_items and review still call the raw's (SIZE_LOW, MIN_HSCALE),
    for review's "lines" whose fix is a shorter translation: tried once before it is the agent's (q3-q8's item 4,
    "6 lines vs 9" every run, 8 lines like the raw's fit at 85% narrowed to 85). `lrow`: letter_items' row of it;
    `cur`: its input now. -> the input or None (no such plan)."""
    import fontpick
    import letterfit
    ff = next((p for _, p in P.font_index() if os.path.basename(str(p)) == lrow.get('font')), None)
    if not ff or not lrow.get('raw_letter_height') or not str(words or '').strip():
        return None
    try:
        aim = round(float(lrow['raw_letter_height']) / fontpick.cap_ratio(P.font_file(ff)), 1)
        p = letterfit.plan_ladder(pg_, flow.item(pg_, n), letterfit.unbroken(words), ff, aim, True, 100, like_only=True)
    except Exception as ex:  # noqa: BLE001
        pg_.log(f'page_auto: lines like the raw {n}: {ex}')
        return None
    if not p or p['low']:
        return None
    e = {k: v for k, v in cur.items() if k not in ('letter_height', 'size', 'hscale')}
    return dict(e, text=p['text'], size=p['size'], **({'hscale': p['hscale']} if p['hscale'] != 100 else {}))


def new_cut(text, was):
    """Whether lines given for a text cut a word its words had whole."""
    return bool(re.search(r'[^\W\d_]-\n', str(text or ''))) and not re.search(r'[^\W\d_]-\n', str(was or ''))


def bigger_plans(pg_, lang, inputs, lrows, words, by):
    """Texts letter_items left under letterfit.SIZE_LOW of the raw's letters that a layout of whole words fits bigger: set so
    here, no round spent (review stays quiet down to SIZE_ALARM, what a person passes; its fix used to find these)."""
    import fontpick
    import letterfit
    its = flow.items_of(pg_)
    done = []
    for n, e in inputs.items():
        r, it = lrows.get(n) or {}, its.get(n) or {}
        if not r.get('of_raw') or r['of_raw'] >= letterfit.SIZE_LOW or r.get('state') != 'ok' or not it or it.get('sfx') or it.get('sign') or it.get('hand') \
                or e.get('size') or e.get('letter_height') or e.get('hscale') or '\n' in str(words.get(n) or ''):
            continue
        ff = next((p for _, p in P.font_index() if os.path.basename(str(p)) == r.get('font')), None)
        if not ff:
            continue
        try:
            aim = round(float(r['raw_letter_height']) / fontpick.cap_ratio(P.font_file(ff)), 1)
            p = letterfit.plan_ladder(pg_, flow.item(pg_, n), letterfit.unbroken(words[n]), ff, aim, True, 100)
        except Exception as ex:  # noqa: BLE001
            pg_.log(f'page_auto: bigger {n}: {ex}')
            continue
        if not p or p['low'] or p['size'] <= float(r.get('size') or 0) + 0.05:
            continue
        e2 = dict(e, text=p['text'], size=p['size'], **({'hscale': p['hscale']} if p['hscale'] != 100 else {}))
        kept = keep(pg_, lang, n)
        got = set_item(pg_, lang, e2, [], by)
        if got.get('state') == 'ok' and not got.get('checks') and float(got.get('size') or 0) > float(r.get('size') or 0) + 0.05:
            inputs[n], lrows[n] = e2, got
            drop(pg_, lang, kept)
            done.append(n)
        elif kept is not None:
            restore(pg_, lang, n, kept)
    return done


def shorter_only(problems):
    """Whether review's "lines" is left to a shorter translation (its fix no call)."""
    return any(p['kind'] == 'lines' and str(p.get('fix') or '').startswith('a shorter') for p in problems)


def prefetch(pg_, items):
    """What letter_items measures on the raw alone for the agent's sound effects (their angle and stroke, the
    library's SFX fonts drawing their text: a second a page), done while clean_items waits on Capishot: its answers
    are memoized (flow.sfx_hint, sfxfit's)."""
    try:
        import sfxfit
        its = flow.items_of(pg_)
        for e in items:
            it = its.get(int(e['n']))
            if not it or not it.get('sfx'):
                continue
            sfxfit.raw_angle(pg_.raw, it['text_box'])
            sfxfit.measure(pg_.raw, it)
            flow.sfx_hint(pg_, it, str(e.get('text') or '').strip())
    except Exception as ex:  # noqa: BLE001
        pg_.log(f'page_auto: prefetch: {ex}')


def hidden_like_raw(pg_, items):
    """The agent's sound effects detect found half hidden (`partial`: a "Ta" whose "p" is behind a wall) set with
    letter_items' occlude "like_raw" when the raw's drawing has an edge across their letters (sfxfit.occluder): the
    whole word lettered, hidden past the edge like the raw (q12's third "Tap" was set whole over the wall). An item
    given its own box or occlude is as given. -> the items' numbers set so."""
    import sfxfit
    its = flow.items_of(pg_)
    out = []
    for e in items:
        it = its.get(int(e['n']))
        if not it or not it.get('partial') or not it.get('sfx') or e.get('box') or 'occlude' in e:
            continue
        try:
            if sfxfit.occluder(pg_.raw, it['text_box'], (it.get('hint') or {}).get('letter_height')):
                e['occlude'] = 'like_raw'
                out.append(int(e['n']))
        except Exception as ex:  # noqa: BLE001
            pg_.log(f'page_auto: occluder {e["n"]}: {ex}')
    return out


def badness(row):
    """How bad an item's review row is (WEIGHT over its problems, Manga LaMa's waiting aside)."""
    return sum(WEIGHT.get(p['kind'], 1) for p in row.get('problems') or [] if p['kind'] not in WAITS)


class Views:
    """The page's views as this session has them, for review: the raw's (rendered once, it never changes), the
    clean (rendered once: after the clean, page_auto changes only the language's texts) and the language's,
    rendered again after each change; `ink`, the language's texts alone with their alpha, asked for only by a page
    with the raw's letters still under a text."""

    def __init__(self, pg_, lang):
        self.pg_, self.lang = pg_, lang
        self.raw = P.raw_look(pg_.project, pg_.ch, pg_.pg)
        self.clean = None
        self.ground = {}

    def now(self):
        c = self.pg_.c
        t = P.tree(c)
        out = {'raw': self.raw, 'clean': self.clean}
        try:
            for v in ('clean', self.lang):
                if out.get(v) is not None:
                    continue
                P.set_views(c, t, set(P.VIEWS[v]))
                p = os.path.join(self.pg_.work, f'auto-{v}.ppm')
                c.call('doc.save', path=p)
                out[v] = cv2.imread(p)
        finally:
            P.set_views(c, t, set(P.GROUPS))
        if self.clean is not out['clean']:
            self.ground.clear()
        self.clean = out['clean']
        out['ink'], out['ground'] = self.ink, self.ground
        return out

    def ink(self):
        c = self.pg_.c
        p = os.path.join(self.pg_.work, 'auto-ink.png')
        P.render_view(c, {f'lang_{self.lang}'}, p)
        return cv2.imread(p, cv2.IMREAD_UNCHANGED)


KEEP = 'auto_keep_{n}_{k}'  # (no fragment's name: letter_items and review never take it for the item's text)


def keep(pg_, lang, n):
    """Item n's text layers as they are, copied and hidden before a try: [(the copy's name, the layer's name)]."""
    c = pg_.c
    out = []
    for k, nm in enumerate(flow.text_names(pg_, lang, n)):
        try:
            c.run('layer.select', layer=P.find(P.tree(c), f'lang_{lang}', nm)['id'])
            nid = c.run('layer.duplicate')['layer']
            c.run('layer.setProps', layer=nid, name=KEEP.format(n=n, k=k), visible=False)
            out.append((KEEP.format(n=n, k=k), nm))
        except Exception as ex:  # noqa: BLE001
            pg_.log(f'page_auto: keep {nm}: {ex}')
            drop(pg_, lang, out)
            return None
    return out


def drop(pg_, lang, kept):
    """The hidden copies (keep's) deleted."""
    for cp, _ in kept or []:
        try:
            pg_.do({'op': 'delete', 'group': f'lang_{lang}', 'name': cp})
        except BaseException as ex:  # noqa: BLE001 (a missing layer is a SystemExit)
            pg_.log(f'page_auto: drop {cp}: {ex}')


def restore(pg_, lang, n, kept):
    """Item n back as it was before a try: its text layers now deleted, the hidden copies (keep's) shown under their
    names again (no letter_items again: a second's settle with its renders, for each try that came out no better)."""
    for nm in flow.text_names(pg_, lang, n):
        pg_.do({'op': 'delete', 'group': f'lang_{lang}', 'name': nm})
    c = pg_.c
    for cp, nm in kept:
        c.run('layer.setProps', layer=P.find(P.tree(c), f'lang_{lang}', cp)['id'], name=nm, visible=True)


def review_now(pg_, views, lang, items=None, image=False, texts=None, rows=None):
    """review.review on the session as it is now: its views, its layers, what waits for Manga LaMa in it; `texts`:
    the agent's words per item (a word the layout cut is planned again whole); `rows`: an earlier review's rows
    of it, kept for the items not in `items` (its own rows come back in 'rows')."""
    import copy
    import review
    wait = pg_.do.waiting_entries() if getattr(pg_.do, 'waiting_entries', None) else None
    # (the same document reviewed again is the same answer: langs_sheet after replicate's fix_all reviewed each language
    # a second time, 9 s of Fire Punch c007 p174's block 0; a change to the session, or Manga LaMa landing, is another)
    # (what this review looks at of the session: its language's group, the base's (sizes are compared to it), the clean
    # and the raw's: another language's change leaves it as it was, Fire Punch c007 p177's langs_sheet reviewed ES
    # again after replicate's PT and EN)
    now = None
    if getattr(pg_, 'c', None) is not None and hasattr(pg_.c, 'inspect'):
        try:
            mine = {f'lang_{lang}', f'lang_{flow.base_lang(pg_.project)}'}
            now = json.dumps([l for l in pg_.c.inspect().get('layers') or [] if not str(l.get('name') or '').startswith('lang_') or l.get('name') in mine],
                             sort_keys=True, default=str)
        except Exception:  # noqa: BLE001 (no inspect: no memo)
            now = None
    key = None
    if now is not None and texts is None and rows is None:
        # (what review reads besides the session: the dismisses, detect's items and rejects, the guion's words)
        mt = lambda p_: os.path.getmtime(p_) if os.path.exists(p_) else 0
        outside = [review.memo(pg_.project, pg_.ch, pg_.pg).get('dismissed'), mt(P.detect_path(pg_.project, pg_.ch, pg_.pg)),
                   mt(P.detect_nums_path(pg_.project, pg_.ch, pg_.pg)),
                   mt(os.path.join(P.proj_dir(pg_.project), '.capikoma', 'script', pg_.ch, f'{pg_.pg}.{lang}.json'))]
        key = json.dumps([lang, now, items, bool(image), wait, outside], sort_keys=True, default=str)
        memo = pg_.__dict__.setdefault('_reviews', {})
        if key in memo:
            return copy.deepcopy(memo[key])
    got = review.review(pg_.project, pg_.ch, pg_.pg, {'lang': lang, 'items': items, 'image': image, 'views': views.now(),
                                                       'groups': P.layer_tree(pg_.c), 'waiting': wait, 'texts': texts,
                                                       'rows': rows, 'keep_rows': True, 'since': getattr(pg_, 'since', None)})
    # (the raw's lean as review read it, on its own view of the raw's letters: the face lettering takes for an item
    # from here on (flow.face_for) is the one review judges by; q3d p010's "OKAY!" reads upright on the raw alone)
    leans = pg_.__dict__.setdefault('_raw_leans', {})
    for r in got.get('rows') or []:
        rl = (r.get('measures') or {}).get('raw_lean')
        if rl is not None:
            leans[int(r['n'])] = float(rl)
    if key is not None:
        pg_._reviews[key] = copy.deepcopy(got)
    return got


def near(rows, ns):
    """The items whose crop (review's rows) meets one of items `ns`' crops, these included: what a change to them
    may change for review (a text beside another's)."""
    box = {int(r['n']): r.get('crop') for r in rows}
    hit = lambda a, b: bool(a and b) and a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
    return sorted({m for m in box for n in ns if m == n or hit(box[m], box.get(n))})


def set_item(pg_, lang, e, edits, by):
    """An item lettered from its input, then its edits. -> letter_items' row of it. (Review's fix for one item, its
    alike group left as it is: kept only when review finds it better; the group set back to one look undid QP1's sbr
    fixes round after round.)"""
    pg_.__dict__['_one_item'] = True
    try:
        got = json.loads(flow.letter_items(pg_, {'lang': lang, 'items': [e]}, by))
        for name, v in edits:
            try:
                flow.call(pg_, name, dict(v, lang=lang), by)
            except Exception as ex:  # noqa: BLE001
                pg_.log(f'page_auto: {name} {v} failed: {ex}')
    finally:
        pg_.__dict__['_one_item'] = False
    return (got.get('items') or [{}])[0]


def one_face(pg_, views, lang, words, cur, known, fixed, changed):
    """Each group of items lettered alike in the raw (flow.alike_groups) in one face after review's fixes, which set
    one item at a time (set_item) and may give one member a face of its own (LQ5/fix78's sbr p002 "HAA" 5 in HundredWatt
    BB beside 7 in the group's DJB): the face a kept fix gave a member, tried on the whole group and kept when review
    finds the group no worse; else the group's own (flow.alike_after, the members not fixed are its look)."""
    alone = flow.set_alone(pg_, {})
    seen = set()
    for g in flow.alike_groups(pg_).values():
        g = tuple(m for m in g if m not in alone)
        if g in seen or len(g) < 2:
            continue
        seen.add(g)
        tx = {x['name']: x for x in pg_.texts(lang)}
        face = {m: flow.text_font(tx[flow.text_names(pg_, lang, m)[0]]) for m in g if flow.text_names(pg_, lang, m)}
        if len(face) < 2:
            continue  # (fewer than two lettered: no group look to keep, Fire Punch c005 p140's sounds with no text)
        base = flow.most([P.font_file(v) for v in face.values()])
        if all(flow.same_look(pg_, m, tx[flow.text_names(pg_, lang, m)[0]], base) for m in face):
            # (one look: each in the group's face, or in the face of its family that leans like its raw letters)
            continue
        # (a member's own face of the group's family, leaning like its raw letters, is no new face for the others)
        new = [face[m] for m in face if any(f['n'] == m and f['input'].get('font') for f in fixed) and not flow.same_look(pg_, m, tx[flow.text_names(pg_, lang, m)[0]], base)]
        before = sum(badness(cur[m]) for m in face if m in cur)
        for k, f in enumerate(([new[0]] if new else []) + [None]):
            kept = {m: keep(pg_, lang, m) for m in face} if f else {}
            rows = [{'n': m, 'state': 'ok'} for m in face if not f and m in changed] or [{'n': m, 'state': 'ok'} for m in face]
            flow.alike_after(pg_, lang, rows, {m: {'n': m, 'font': f} for m in face} if f else {})
            rv = review_now(pg_, views, lang, items=sorted(face), texts=words)
            after, after_rows = {int(r['n']): r for r in rv['items']}, {int(r['n']): r for r in rv['rows']}
            if f and sum(badness(after[m]) for m in face if m in after) > before:
                for m, kp in kept.items():
                    try:
                        restore(pg_, lang, m, kp)
                    except BaseException as ex:  # noqa: BLE001 (a missing layer is a SystemExit)
                        pg_.log(f'page_auto: restore {m}: {ex}')
                continue
            for kp in kept.values():
                drop(pg_, lang, kp)
            for m in face:
                cur[m], known[m] = after.get(m, cur.get(m)), after_rows.get(m, known.get(m))
                changed.add(m)
            pg_.log(f"page_auto: alike {list(face)} in one face ({os.path.basename(f) if f else 'the group'}'s)")
            fixed.append({'n': min(face), 'round': 'alike', 'was': ['font'], 'input': {'font': os.path.basename(f) if f else 'the group\'s'},
                          'edits': [], 'like': sorted(face)})
            break


def one_look(pg_, views, lang, words, final, inputs, edits, lrows, cur, known, fixed, kept_back, changed, by, held=()):
    """review's "consistency" on the page (items lettered alike in the raw set in other faces, bold or widths) done as
    it says, its one call for the group, each member from its own input (its kept fixes) in the group's look, its own
    face of that family leaning like its raw letters: kept when review finds the group no worse and of one look (Fire
    Punch q3d p012's balloon in SequentialistBB among New Wild Words ones). A fix through the guion's tags is the
    agent's, and so is a group holding a text whose tag chose its font (`held`, tag_fonts). -> whether anything was kept."""
    done, kept_any = set(), False
    for p in final.get('page') or []:
        if p['kind'] != 'consistency' or p.get('severity', 'blocker') != 'blocker' or 'vput' in str(p.get('fix')):
            continue
        calls = [v for name, v in calls_in(p.get('fix')) if name == 'letter_items']
        group = [e for e in (calls[0].get('items') or []) if isinstance(e, dict)] if calls else []
        ms = [int(e['n']) for e in group]
        # (a sound among them is the guion's SFX: lettered as a sound, never in the balloons' face)
        if len(ms) < 2 or any(m not in inputs or m in done or m in held or inputs[m].get('role') == 'sound' or (flow.items_of(pg_).get(m) or {}).get('sfx') for m in ms):
            continue
        done |= set(ms)
        before = sum(badness(cur[m]) for m in ms if m in cur)
        kept = {m: keep(pg_, lang, m) for m in ms}
        got = {}
        for e in group:
            m = int(e['n'])
            e2 = dict(inputs[m], **{k: v for k, v in e.items() if k in ('font', 'bold', 'hscale')}, like_raw=True)
            e2.pop('skew', None)
            got[m] = (e2, set_item(pg_, lang, e2, edits[m], by))
        rv = review_now(pg_, views, lang, items=near(list(known.values()), ms), texts=words, rows=list(known.values()))
        after, after_rows = {int(r['n']): r for r in rv['items']}, {int(r['n']): r for r in rv['rows']}
        # (a member kept narrower so its lines stay the raw's is a note, as review grades it)
        still = any(q['kind'] == 'consistency' and q.get('severity', 'blocker') == 'blocker' and set(q.get('items') or []) & set(ms) for q in rv.get('page') or [])
        if not still and sum(badness(after.get(m, cur.get(m, {}))) for m in ms) <= before:
            for m in ms:
                inputs[m], lrows[m] = got[m][0], got[m][1] or lrows.get(m)
                cur[m], known[m] = after.get(m, cur.get(m)), after_rows.get(m, known.get(m))
                changed.add(m)
                drop(pg_, lang, kept[m])
            fixed.append({'n': min(ms), 'round': 'alike', 'was': ['consistency'], 'input': {k: v for k, v in group[0].items() if k != 'n'}, 'edits': [], 'like': ms})
            kept_any = True
            continue
        kept_back.append({'n': min(ms), 'round': 'alike', 'tried': {k: v for k, v in group[0].items() if k != 'n'}, 'edits': [], 'like': ms,
                          'said': sorted({q['kind'] for m in ms for q in (after.get(m) or {}).get('problems') or []} | ({'consistency'} if still else set())),
                          'fails': [f"{m} {q['kind']}: {q.get('measure')}" for m in ms for q in (after.get(m) or {}).get('problems') or [] if q.get('measure')]
                          + [f"consistency: {q.get('measure')}" for q in rv.get('page') or [] if q['kind'] == 'consistency' and set(q.get('items') or []) & set(ms)]})
        for m, kp in kept.items():
            try:
                if kp is None:
                    raise ValueError('no copy kept')
                restore(pg_, lang, m, kp)
            except BaseException as ex:  # noqa: BLE001 (a missing layer is a SystemExit)
                pg_.log(f'page_auto: restore {m}: {ex}; lettered again')
                drop(pg_, lang, kp)
                set_item(pg_, lang, inputs[m], edits[m], by)
                changed.add(m)
    return kept_any


TWIN_HEIGHT = 0.12  # raw letter heights within this share of each other: lettered alike
TWIN_READ = 0.75  # the raw's words as the OCR read them this alike (difflib's ratio)


def twins(items, words, rows, lrows):
    """Sound effects (on the art) lettered alike in the raw: the same words given for them, the raw's words alike when
    read (TWIN_READ), their letters as tall within TWIN_HEIGHT (q15's two "FLIP"s, set as SecretOrigins 125 and Kennebunkport 61
    after review's fixes). Each group's lead is the one review likes best (then the first): [(lead, [the others])]."""
    groups = {}
    for n, w in words.items():
        it = items.get(n)
        lr = lrows.get(n) or {}
        lh = float(((it or {}).get('hint') or {}).get('letter_height') or 0)
        # (a word of its own read as a balloon by the halo round it: Hiyoku's two "Fuish" in two fonts and colours)
        one_word = it and it['kind'] == 'balloon' and len(w.split()) == 1 and len(w) <= 8
        if not it or (it['kind'] == 'balloon' and not one_word) or not lh or not lr.get('font') or not lr.get('size') or lr.get('state') not in ('ok', 'check'):
            continue
        groups.setdefault(' '.join(w.upper().split()), []).append((n, lh, ' '.join(str(it.get('text') or '').upper().split())))
    out = []
    for g in groups.values():
        while len(g) > 1:
            g.sort(key=lambda x: x[0])
            lead_h, lead_t = g[0][1], g[0][2]
            # (the raw's words alike as the OCR read them: "FLP" for one "FLIP")
            same = [x for x in g if abs(math.log(x[1] / lead_h)) <= TWIN_HEIGHT and difflib.SequenceMatcher(None, x[2], lead_t).ratio() >= TWIN_READ]
            g = [x for x in g if x not in same]
            if len(same) > 1:
                ns = sorted((x[0] for x in same), key=lambda m: (badness(rows[m]) if m in rows else 99, m))
                out.append((ns[0], ns[1:]))
    return out


def like_twin(row):
    """The input that sets an item like its twin's letter_items row: its font, size, width and lean."""
    return {'font': row['font'], 'size': row['size'], **({'hscale': row['hscale']} if row.get('hscale') else {}),
            'skew': row.get('skew') or 0.0}


def left_of(final,given=None, lrows=None, back=None, unsure=None):
    """What a review leaves to fix, by item, with review's exact fix (Manga LaMa's waiting aside: it lands by itself),
    and the items waiting for it. `given`: the items the agent gave a text for; `lrows`: letter_items' rows (CHECKs);
    `back`: page_auto's tries that came out no better (said, so the same call is not made again); `unsure`: detect's
    proposals (sure: false) the agent gave no text for: left untouched they are no problem (q12's 6 and 7, lines of
    the art), said apart (proposals_of). -> (left, waits)."""
    left, waits = [], []
    for r in final['items']:
        n = int(r['n'])
        # (review's minor problems are notes, no reason for a "no")
        pr = [p for p in r.get('problems') or [] if p['kind'] not in WAITS and p.get('severity', 'blocker') == 'blocker']
        if any(p['kind'] in WAITS for p in r.get('problems') or []):
            waits.append(n)
        if pr and n in (unsure or ()) and all(p['kind'] == 'untouched' for p in pr):
            continue
        if pr:
            lr = (lrows or {}).get(n) or {}
            tried = [b for b in back or [] if b['n'] == n]
            left.append({'n': n, 'problems': [{'kind': p['kind'], 'measure': p['measure'], 'why': p.get('why'), 'fix': shorter_fix(n, p, tried),
                                               **({'tried': p['tried']} if p.get('tried') else {})} for p in pr],
                         **({'checks': lr['checks']} if lr.get('checks') else {}),
                         **({'tried': '; '.join(tried_said(b) for b in tried)} if tried else {}),
                         **({'note': 'not lettered (no text given): lettering, give its text; not lettering, measure detect {"reject":[%d]}' % n}
                            if given is not None and n not in given and not r.get('note') else {})})
    for p in final.get('page') or []:
        if p['kind'] in WAITS:
            waits += p.get('masks') or []
            continue
        if p.get('severity', 'blocker') != 'blocker':
            # (a note: an alike item kept at its own width so its lines stay the raw's)
            continue
        left.append({'n': None, 'problems': [{'kind': p['kind'], 'measure': p['measure'], 'why': p.get('why'), 'fix': p['fix']}]})
    return left, waits


GROUP_KEYS = {'font', 'bold', 'hscale'}


def group_fix(fix, g):
    """Review's fix for one member of an alike group, its font, bold or width: the whole group's, the one call the group's rule takes
    (flow.alike_refusal; review proposed it and edit_text answered NOT TAKEN). -> the fix."""
    for name, v in calls_in(fix)[:1]:
        # (a size beside them is that one item's: letter_items fits each at its own. sbr p001's item 2: font, size and width, refused)
        keys = {k: x for k, x in v.items() if k in GROUP_KEYS} if name == 'edit_text' else {}
        if keys:
            call = json.dumps({'items': [{'n': o, **keys} for o in g]}, ensure_ascii=False)
            return f'letter_items {call} (items {", ".join(map(str, g))} are lettered alike in the raw: one look for all; only one of them: "alone": true on it)'
    return fix


def group_fixes(pg_, left):
    """`left` with no fix the alike group's rule would refuse."""
    try:
        groups, alone = flow.alike_groups(pg_), flow.set_alone(pg_, {})
    except Exception as ex:  # noqa: BLE001
        pg_.log(f'group_fixes: {ex}')
        return left
    for e in left:
        g = [o for o in groups.get(e['n']) or [] if o not in alone]
        if len(g) > 1 and e['n'] not in alone:
            for p in e['problems']:
                if p.get('fix'):
                    p['fix'] = group_fix(p['fix'], g)
    return left


def minors_of(final):
    """What review notes and passes (`severity: minor`): the picture shows them too, so the answer says they're no reason for a no. -> rows."""
    return [{'n': int(r['n']), 'kind': p['kind'], 'measure': p.get('measure')} for r in final['items'] for p in r.get('problems') or []
            if p['kind'] not in WAITS and p.get('severity', 'blocker') != 'blocker']


def what_left(e):
    """One entry of `left` in words: the item and its problems' kinds."""
    return f"{'the page' if e['n'] is None else 'item %d' % e['n']}: {', '.join(p['kind'] for p in e['problems'])}"


def untranslated(its, given, left):
    """detect's proposals that are small balloons with letters (`lettering`: cleaned by page_auto all the same) the
    agent gave no text for: in `left`, to translate (an empty balloon on the page; one review has more to say of, its
    note says so). -> the rows to add."""
    fix = 'translate it: letter_items {"items":[{"n":%d,"text":"…"}]}'
    what = lambda it: it.get('translate') or 'a small balloon with letters (detect unsure of it, cleaned)'
    todo = lambda it: it.get('lettering') or it.get('translate')
    for e in left:
        if e['n'] in its and todo(its[e['n']]) and e['n'] not in given:
            e['note'] = what(its[e['n']]) + ': ' + fix % e['n']
    have = {e['n'] for e in left}
    return [{'n': n, 'problems': [{'kind': 'untranslated', 'measure': f'{what(it)}, and no text given', 'why': 'it stays in the raw\'s language on the page',
                                   'fix': fix % n}]}
            for n, it in sorted(its.items()) if todo(it) and n not in given and n not in have]


def proposals_of(final, unsure, its=None):
    """detect's proposals the agent gave no text for, left as the raw has them (left_of's `unsure`): None, or what
    they are and the one call that clears them for everyone. A piece of a sign is no proposal to reject: it takes its words, the OCR's if none are given."""
    ns = sorted(int(r['n']) for r in final['items'] if int(r['n']) in (unsure or ())
                and all(p['kind'] == 'untouched' for p in r.get('problems') or []) and not ((its or {}).get(int(r['n'])) or {}).get('sign'))
    if not ns:
        return None
    return {'n': ns, 'said': (f"detect's proposals (sure: false) you gave no text for: not cleaned, not lettered, as the raw has them; "
                              f"not lettering (a line of the art): detect {{\"reject\":{json.dumps(ns)}}} clears them for everyone and "
                              "answers which it rejected; lettering: page_auto again with their text")}


# (problems of words and their room: when review's own plan for them was set and came out no better, other words)
FIT_KINDS = ('size', 'lines', 'block', 'hyphen', 'outline_cross')


def shorter_fix(n, p, tried):
    """A problem's fix as `left` gives it: review's, or, for words that do not fit their room (FIT_KINDS) whose
    exact fix page_auto already set and review still called no better, a shorter translation."""
    if p['kind'] not in FIT_KINDS or not tried or not calls_in(p.get('fix')) or str(p.get('fix')).startswith('a shorter'):
        return p['fix']
    return (f'a shorter translation: letter_items {{"items":[{{"n":{n},"text":"…"}}]}} with fewer or shorter words (page_auto set '
            f"review's fix, {p['fix'][:160]}, and review still said {', '.join(tried[-1]['said']) or 'no'}: these words do not fit here "
            "like the raw's)")


def tried_said(b):
    """A try of page_auto's that came out no better (its kept_back row), in words."""
    calls = [f"letter_items {json.dumps(b['tried'], ensure_ascii=False)}"] if len(b['tried']) > 1 else []
    calls += [f"{e['name']} {json.dumps(e['input'], ensure_ascii=False)}" for e in b['edits']]
    return (f"page_auto tried {' then '.join(calls) or 'it'} (review's fix, its lines as planned): no better, review then said "
            f"{'; '.join(b.get('fails') or b['said']) or 'nothing'}; it is back as it was: "
            + (f"review's fix now: {b['do']} (if that is the one tried: other words)" if b.get('do') else 'another fix or other words'))


# (problem kinds of the clean or of a text missing: an item review passed is opened again for them, its lettering aside)
CLEAN_KINDS = ('leftover', 'stain', 'blur', 'outside', 'untouched', 'untranslated', 'waiting', 'see_through', 'ghost')
# (and lettering that runs across where the raw stacks a letter a line: no measure's jitter, a passed item kept it on every Fire Punch page; a sound
# on a face, or without contrast on the final page)
REOPEN_KINDS = CLEAN_KINDS + ('stack', 'covers_art', 'contrast')


def lettering_sig(pg_, lang, n):
    """An item's lettering as it is now (its text layers' names and bounds): what review passed, to tell it unchanged."""
    kids = P.tree(pg_.c).get(f'lang_{lang}', {}).get('children', [])
    return json.dumps([[x['name'], x.get('bounds')] for x in kids if x.get('kind') == 'Type' and P.fragment_n(x['name']) == int(n)])


def remember(pg_, lang, final, left, fresh=False, back=None, by='', solo=False):
    """review's memory of the page (review.memo) after a review in a job: `fresh` (page_auto) starts the rounds again
    (page_auto and its own review are round 0; a round is a call of fixes that changed the page, review.spend_round,
    never a review); the fixes it gave kept (said `tried` when given again), the items it passed kept with their
    lettering, and an item passed whose lettering did not change since not opened again for its lettering (CMP2: each
    review reopened closed items). `back`: page_auto's tries that came out no better, kept as tried; `by`: who ran
    page_auto (the rounds are theirs: review.rounds_over). -> (left, round)."""
    import review
    m = review.memo(pg_.project, pg_.ch, pg_.pg)
    if fresh:
        m.update(round=0, round_at=int(time.time() * 1000), proposed={}, accepted={}, over=0, by=str(by or ''), solo=bool(solo))
    m.pop('sig', None)
    rnd = m['round']
    out = []
    for e in left:
        n = e['n']
        acc = m['accepted'].get(str(n)) if n is not None else None
        if acc and acc['sig'] == lettering_sig(pg_, lang, n):
            e = dict(e, problems=[p for p in e['problems'] if p['kind'] in REOPEN_KINDS])
            if not e['problems']:
                continue
        out.append(e)
    rows = {int(r['n']): r for r in final['items']}
    for n, r in rows.items():
        for p in r.get('problems') or []:
            m['proposed'].setdefault(review.tried_key(n, p['kind'], lang, flow.base_lang(pg_.project)), {'fix': p.get('fix'), 'measure': p.get('measure'), 'round': rnd,
                                                          'by': 'page_auto' if fresh and n in (back or ()) else 'review'})
        if r.get('ok') and str(n) not in m['accepted']:
            m['accepted'][str(n)] = {'round': rnd, 'sig': lettering_sig(pg_, lang, n)}
    review.memo_save(pg_.project, pg_.ch, pg_.pg, m)
    return out, rnd


def text_names_of(pg_, lang, n):
    """Item n's text layers in the language (flow.text_names; none on a page without that group yet)."""
    try:
        return flow.text_names(pg_, lang, n)
    except Exception:  # noqa: BLE001
        return []


def verdict_said(left, waits):
    """page_auto's and review's one verdict: "no" with something in `left`, "pendiente" (de Manga LaMa) with only its
    masks to land, else "bueno"."""
    import review
    return review.verdict_of(['x'] * bool(left) + [review.WAITING] * bool(waits))


def round_said(rnd, over=0):
    """The quality recipe's round, in words: the last, its fixes are over; past it (`over`: the calls refused since),
    the overrun said."""
    import review
    stop = 'the rounds are over: no more fixes (they are refused), reply with what is left (each item, its fix and why)'
    if rnd > review.ROUNDS or over:
        return (f'{review.round_left(rnd)}: past the last round'
                + (f', {over} call{"s" * (over > 1)} of fixes after it refused' if over else '') + f'; {stop}')
    if rnd == review.ROUNDS:
        return f'{review.round_left(rnd)}, the last: {stop}'
    if rnd == 0:
        return f'{review.round_left(0)}: its own fixes spent none of yours (a review or a dismiss is no round); your next call of fixes that changes the page is ronda 1'
    return f'{review.round_left(rnd)} (a call of fixes that changed the page is one round; a failed or refused one, or one in which nothing was taken, is none)'


def review_tool(pg_, a, by=''):
    """review in the job, after the calls before it (the agent's fixes, one call): the same answer as page_auto's
    end, without saving first. -> JSON text."""
    lang = a.get('lang') or flow.base_lang(pg_.project)
    import review
    if a.get('reopen'):
        # (the rounds open again: a hard stop left Fire Punch c008 p189 without its second BLAM, the owner wanting it right)
        m_ = review.memo(pg_.project, pg_.ch, pg_.pg)
        m_.update(round=0, over=0)
        review.memo_save(pg_.project, pg_.ch, pg_.pg, m_)
    dismissed, held = review.dismiss(pg_.project, pg_.ch, pg_.pg, a['dismiss'], by) if a.get('dismiss') else (None, [])
    final = review_now(pg_, Views(pg_, lang), lang, items=a.get('items'), image=True)
    # (detect's proposals no one lettered, untouched as the raw has them: apart, as page_auto says them)
    its = flow.items_of(pg_)
    lettered = {n for n in its if text_names_of(pg_, lang, n)}
    # (one lettered since is no proposal left as the raw has it: CMP3-sonnet's 3 and 5 said so after their lettering)
    unsure = {n for n, it in its.items() if it.get('sure') is False and not it.get('translate') and not it.get('lettering') and n not in lettered}
    left, waits = left_of(final, unsure=unsure)
    # (text to translate still without its words, a side column, a note: "no", as page_auto says it)
    left += untranslated(its, lettered, left)
    left, rnd = remember(pg_, lang, final, group_fixes(pg_, left))
    props = proposals_of(final, unsure, its)
    verdict = verdict_said(left, waits)
    mem = review.memo(pg_.project, pg_.ch, pg_.pg)
    over = mem.get('over') or 0
    # (only the type: how the clean stands was said once, by type_auto)
    solo = mem.get('solo') and final['clean'] == 'pendiente'
    minors = minors_of(final)
    out = {'summary': f"{verdict}: {len(final['items'])} items reviewed, {len(left)} with problems left"
           + (f" ({'; '.join(what_left(e) for e in left)})" if left else '')
           + (f", {len(waits)} waiting for Manga LaMa ({review.LAMA_WAIT})" if waits else '')
           + (f"; Manga LaMa just landed on {', '.join(str(n) for n in final['landed'])}: measured on their new clean now" if final.get('landed') else '')
           + (f"; past the {review.ROUNDS} rounds (ronda {rnd})" + (f", {over} call{'s' * (over > 1)} of fixes refused" if over else '')
              if rnd > review.ROUNDS or over else '')
           + (f"; {len(minors)} minor note{'s' * (len(minors) > 1)} in the picture, no reason for a no" if minors else '')
           + ('' if solo else f"; {review.parts_said(review.type_verdict(left), final['clean'], final.get('clean_pending'), waiting_lama_of(final))}"),
           'verdict': verdict, 'type': review.type_verdict(left), **({'only_type': True} if solo else {'clean': final['clean'], **({'clean_pending': final['clean_pending']} if final.get('clean_pending') else {})}),
           'round': round_said(rnd, over), 'rounds_left': max(0, review.ROUNDS - rnd), 'left': left, **({'minor': minors} if minors else {}), 'waiting_lama': waits,
           **({'landed': final['landed']} if final.get('landed') else {}),
           **({'dismissed': dismissed} if dismissed is not None else {}),
           **({'not_dismissed': review.held_said(held, final.get('rows'), lang)} if held else {}),
           **({'descartado': final['descartado']} if final.get('descartado') else {}),
           **({'proposals': props} if props else {}), **({'rejected': sorted(pg_._rejected)} if getattr(pg_, '_rejected', None) else {})}
    import textform
    off = textform.off_tag(pg_.project, pg_.ch, pg_.pg, lang, P.layer_tree(pg_.c))
    if off:
        out['off_tag'] = off
    if final.get('image'):
        out['image'] = final['image']
    return json.dumps(out, ensure_ascii=False)


def waiting_lama_of(rev):
    """The items a review said wait for Manga LaMa."""
    import review
    return [int(r['n']) for r in rev.get('items') or [] if any(p.get('kind') == review.WAITING for p in r.get('problems') or [])]


def pause(pg_):
    """Between two of page_auto's steps: the page's session let go to whoever waits for it (a translator's edit_text,
    the tabs' live ops), page.py cmd_edit's `do.pause`; the clean view rendered again after it (a clean_zone may have
    come meanwhile). -> whether it was let go."""
    f = getattr(pg_.do, 'pause', None)
    if not (f and f()):
        return False
    pg_._clean_view = None
    return True


WIDE_OF_RAW = letterfit.SIZE_ALARM  # an item lettered under this share of the raw's letter height, review's `size`: its text wider than the raw's room


def room_said(lr, words=None, sign=False):
    """An item whose text only fits under the raw's size, said with how much wider than the raw's room it is at the
    raw's size (QP1's sbr p001: "¡MALDICIÓN!" cost a round found by review), and by how many letters; a block's area goes with the size's square.
    The guion's `too_long` said what the planners see before lettering; this is for what only the page's view found (of 50 such texts on the bench, 47). -> {wider} or {}."""
    k = lr.get('of_raw')
    if not k or k >= WIDE_OF_RAW:
        return {}
    plain = ' '.join(str(words or '').split())
    n = len(plain)
    fits = max(1, n - max(1, round(n * (1 - k * k))))
    if n and (' ' not in plain or sign):
        # (one word has nothing to cut: DN p001's FLAP spent a round on it; nor have a sign's words: yeo p001's "MA AQUÍ" asked for fewer)
        cut = f"about {fits} of its {n} letters fit: a shorter word if there is one, else it stays at this size and that's fine"
    else:
        cut = f"about {fits} of its {n} letters fit: cut about {n - fits}, those that add nothing, the same meaning, and it keeps the raw's size; with your first fixes" if n else "cut words, with your first fixes"
    return {'wider': f"your text is about {round((1 / k - 1) * 100)}% wider than the raw's room at the raw's letter size (set at {round(k * 100)}% of it): {cut}"}


def unread_said(it):
    """An item whose OCR has a line it could not read ("[?]"), said with the raw's crop to look at before translating
    (QP1's facil p002: "MESS AWAY!!" read with a [?], translated freely, the crop never opened). -> {look} or {}."""
    if not it or P.UNREAD not in str(it.get('text') or ''):
        return {}
    b = [int(v) for v in it.get('box') or it['text_box']]
    return {'look': f"the OCR could not read part of it ([?] in its text): look at its raw crop (GET view with view=raw&box="
                    f"{','.join(str(v) for v in b)}) and check your translation against the raw's words"}


def clean_step(pg_, a, items, given, but, by):
    """page_auto's clean: clean_items "all", every AI mask it proposed queued, or held for the agent's look (`hold`, Máxima calidad).
    -> (its rows by item, its summary, the masks queued, the unsure ones left, the held ones, the thread measuring meanwhile what
    letter_items will on the raw alone)."""
    # (detect's items read here first: the thread reads them, it never runs detect beside clean_items)
    flow.items_of(pg_)
    pre = threading.Thread(target=prefetch, args=(pg_, items), daemon=True)
    pre.start()
    cl = json.loads(flow.clean_items(pg_, {'items': 'all', 'except': but, 'in_art': [int(e['n']) for e in items if e.get('in_art') is True]}, by))
    rows = {int(r['n']): r for r in cl['items']}
    # (an unsure item in a balloon is skipped by "all": the agent's text for it says it is lettering)
    again = [n for n, r in rows.items() if n in given and r['state'] == 'skipped' and 'sure: false' in str(r.get('note'))]
    if again:
        for r in json.loads(flow.clean_items(pg_, {'items': again}, by))['items']:
            rows[int(r['n'])] = r
    queued, unsure_masks, held = flow.queue_masks(pg_, list(rows.values()), given, by, bool(a.get('hold')))
    return rows, cl['counts'], queued, unsure_masks, held, pre


def page_auto(pg_, a, by=''):
    """The page cleaned, lettered with the agent's texts, reviewed and fixed (see the module). -> JSON text."""
    return run_page(pg_, a, by, True)


def type_auto(pg_, a, by=''):
    """The page lettered with the agent's texts, reviewed and fixed, with no clean: page_auto minus clean_step. -> JSON text."""
    return run_page(pg_, a, by, False)


ONE_SIZE_ROLES = ('dialogue', 'thought', 'narration', 'note', 'whisper')
ONE_SIZE_OFF = 0.12  # an item's raw letter height this far from its role's median: lettered again at the median


def one_size(raw_lh):
    """letter_items' `raw_letter_height` ({role: {median, items: {n: height}}}) -> (the items lettered off their role's
    size, {role: median} for the roles that keep one size). Sounds, shouts and titles keep the raw's own sizes."""
    med = {r: v['median'] for r, v in raw_lh.items() if r in ONE_SIZE_ROLES and v.get('median')}
    odd = sorted(int(n) for r, v in raw_lh.items() if r in med for n, h in (v.get('items') or {}).items()
                 if h and abs(float(h) - med[r]) > ONE_SIZE_OFF * med[r])
    return odd, med


def same_words(a, b):
    """Two texts with the same words, whatever their line breaks, hyphens, case and spacing."""
    return re.sub(r'\W+', '', (a or '').casefold()) == re.sub(r'\W+', '', (b or '').casefold())


def stale_typed(pg_, lang, items, typed):
    """The placed guion entries (`items`) whose letters say other words than the entry now (the guion translated again), marked stale."""
    try:
        now = {x['name']: x.get('text') or '' for x in pg_.texts(lang)}
    except Exception:  # noqa: BLE001
        return []
    out = []
    for e in items:
        n = int(e['n'])
        if n in typed:
            said = ' '.join(now.get(m, '') for m in text_names_of(pg_, lang, n))
            if said.strip() and not same_words(said, e.get('text')):
                out.append(dict(e, stale=True))
    return out


def run_page(pg_, a, by, clean):
    t0 = time.time()
    times = {}
    tool = 'page_auto' if clean else 'type_auto'
    lang = a.get('lang') or flow.base_lang(pg_.project)
    if lang not in pg_.langs:
        raise ValueError(f'lang must be one of {pg_.langs}')
    # (no items given: the page's guion, its entries by item with their tag's role and font)
    items = [dict(e) for e in a.get('items') or script.letter_items(P.proj_dir(pg_.project), pg_.ch, pg_.pg, lang) if str(e.get('text') or '').strip()]
    typed = {n for n in flow.items_of(pg_) if text_names_of(pg_, lang, n)}
    if not items and not typed:
        raise ValueError('no guion for this page in ' + lang + ': PUT script first (the translation in reading order, a TAG: per entry), or items: [{"n": 1, "text": "…"}, …]')
    # (what a person or an agent already typed stays as it is, unless it is asked for by name or with retype)
    # (one typed in other words than the guion's says now, a translation done again: lettered again with the new ones;
    # the owner's sbr c5 p026 kept DeepSeek's "LA MOUNTAIN" after Gemini's guion and Letrear el guion)
    # (retype: the placed ones too, letter_items leaves them out, and a retype on a lettered page lettered nothing)
    if not a.get('items'):
        have = {int(e['n']) for e in items}
        placed = [e for e in script.placed_items(P.proj_dir(pg_.project), pg_.ch, pg_.pg, lang) if int(e['n']) not in have]
        items += placed if a.get('retype') else stale_typed(pg_, lang, placed, typed)
    asked = {int(e['n']) for e in items} if a.get('items') or a.get('retype') else {int(e['n']) for e in items if e.get('stale')}
    kept_typed = sorted(typed - asked)
    items = [{k: v for k, v in e.items() if k != 'stale'} for e in items if int(e['n']) not in kept_typed]
    items, in_art = flow.art_kept(pg_, items)
    # (a sign's words go from the clean: with no words given they come back as the OCR read them, best effort)
    if clean:
        sayit = {int(e['n']) for e in items} | typed
        items += [{'n': n, 'text': it['text']} for n, it in flow.items_of(pg_).items() if it.get('sign') and n not in sayit and n not in {int(x) for x in a.get('except') or []} and str(it.get('text') or '').strip()]
    # (a sign's words as the page's loud lettering: the sound effects' ranking gave it a poster face, Í and all)
    for e in items:
        if (flow.items_of(pg_).get(int(e['n'])) or {}).get('sign') and not e.get('role'):
            e['role'] = 'shout'
    given = {int(e['n']) for e in items} | typed
    held = tag_fonts(items, flow.alike_groups(pg_))
    index = letterfit.font_index_and_need(pg_.project)[0] if held else []
    if held:
        raw_faces(pg_, items, held, index)
    words = {int(e['n']): str(e['text']) for e in items}
    but = sorted(int(n) for n in a.get('except') or [])
    warn = flow.translatable_warning(flow.items_of(pg_).values(), but, f'{tool} again without it in `except`, with its text')
    page_opts = {k: a[k] for k in ('letter_height', 'size') if a.get(k) is not None}

    # 1. clean, every proposed AI mask queued; meanwhile what letter_items will measure on the raw alone
    rows, cl_said, queued, unsure_masks, held_masks, pre = clean_step(pg_, a, items, given, but, by) if clean else ({}, '', [], [], [], None)
    times['clean'] = round(time.time() - t0, 1)
    pause(pg_)

    # 2. lettered (a half-hidden sound effect hidden like the raw)
    hidden = hidden_like_raw(pg_, items)
    if pre:
        pre.join()
    t1 = time.time()
    li = json.loads(flow.letter_items(pg_, {'lang': lang, 'items': items, **page_opts}, by)) if items else {'items': []}
    lrows = {int(r['n']): r for r in li['items'] if r.get('n') is not None}
    # (one size per kind of text: the balloons of one role at their role's median letter height, as a team letters
    # them; each measured on its own raw came out at its own size, small and big side by side. A balloon too small
    # for it still shrinks to fit)
    if not page_opts:
        odd, med = one_size(li.get('raw_letter_height') or {})
        if odd:
            page_opts = {'letter_height': med}
            li2 = json.loads(flow.letter_items(pg_, {'lang': lang, 'items': [e for e in items if int(e['n']) in odd], **page_opts}, by))
            lrows.update({int(r['n']): r for r in li2['items'] if r.get('n') is not None})
    # (each item's input as letter_items took it, the page's size per role in it)
    inputs = {}
    for e in items:
        n = int(e['n'])
        e2 = dict(e)
        for k, v in page_opts.items():
            if e2.get('size') is None and e2.get('letter_height') is None:
                role = (lrows.get(n) or {}).get('role')
                x = v.get(role) if isinstance(v, dict) else v
                if x is not None:
                    e2[k] = x
        inputs[n] = e2
    edits = {n: [] for n in inputs}
    bigger_plans(pg_, lang, inputs, lrows, words, by)
    times['letter'] = round(time.time() - t1, 1)
    pause(pg_)

    # 3. reviewed, its fixes done, reviewed again (bounded)
    t2 = time.time()
    # (its rounds start again here, as remember says at its end: the fixes given before this call are no "tried" to
    # this one; a page_auto again over an agent's rounds had review's fixes turned "a mano" and tried none of them)
    import review
    m = review.memo(pg_.project, pg_.ch, pg_.pg)
    if m.get('proposed') or m.get('accepted'):
        m.update(proposed={}, accepted={})
        review.memo_save(pg_.project, pg_.ch, pg_.pg, m)
    views = Views(pg_, lang)
    rev = review_now(pg_, views, lang, texts=words)
    # (a computed fill that came out a blur: cleaned again, now by Manga LaMa, the mask queued, once)
    blur = [int(r['n']) for r in rev['items'] if any(p.get('redo') for p in r['problems'])] if clean else []
    if blur:
        for r in json.loads(flow.clean_items(pg_, {'items': blur, 'redo': True}, by))['items']:
            rows[int(r['n'])] = r
            q2, _, h2 = flow.queue_masks(pg_, [dict(r, sure=True)], (), by, bool(a.get('hold')))
            queued += q2
            held_masks += h2
            r['state'] = 'held' if h2 else 'waiting_lama' if q2 else r['state']
        rev = review_now(pg_, views, lang, texts=words)
    if held and tag_faces(pg_, lang, held, inputs, {int(r['n']): r for r in rev['rows']}, index, by):
        rev = review_now(pg_, views, lang, texts=words)
    cur = {int(r['n']): r for r in rev['items']}
    known = {int(r['n']): r for r in rev['rows']}
    fixed, kept_back, tried, picks, changed, later = [], [], {}, {}, set(), {}

    def pick(m):
        # (match_font run once an item, when a fix asks for it)
        if m not in picks:
            picks[m] = font_pick(pg_, m, words.get(m))
        return picks[m]
    # (a word drawn letter by letter is set as one, flow.scattered_after: a fix of one letter alone gave BLAM four faces)
    apart = {m for g in flow.scattered_now(pg_, lang)[1] for m in g}
    for rnd in range(ROUNDS):
        plans = {}
        for n, r in cur.items():
            if n in apart:
                continue
            # (a minor problem too: its fix tried as before, the verdict alone passes it)
            # (nor a sign's piece: best effort, a measure against a brush's letters sent it to Computerfont)
            if not r['problems'] or n not in inputs or flow.items_of(pg_).get(n, {}).get('sign'):
                continue
            # (review's fixes for it now; then those of its last try that came out no better, measured on that try:
            # q3d p010's shout tried in its hint's family name, CCVictorySpeech, came back leaning, and that review's
            # exact face, CCVictorySpeech-Bold, was never tried)
            # (a try's own review fixes go on top of that try: q3d p010's "¡TOC!" set white came back without its
            # outline, set outlined came back black; both at once is the raw's)
            for (probs, base, ed0), depth in [(q, d) for q in [(r['problems'], inputs[n], [])] + ([later[n]] if later.get(n) else []) for d in (1, 2, 3)]:
                new, ed = plan_fix(n, probs, base, pick=pick, depth=depth)
                new = new if new is not None or base == inputs[n] else dict(base)
                if n in held:
                    new = hold_font(new, inputs[n], index)
                ed = ed0 + [x for x in ed if x not in ed0]
                if new and flow.stacked(inputs[n].get('text')):
                    # (letters one under the other stay so)
                    new = dict(new, text=inputs[n]['text'])
                if new and new_cut(new.get('text'), inputs[n].get('text')):
                    # (no word cut to make a block wider or a text bigger: letter_items cuts one when nothing else fits)
                    new = {k: v for k, v in new.items() if k != 'text'}
                key = json.dumps([new, ed], sort_keys=True, ensure_ascii=False)
                if key in tried.get(n, set()):
                    # (its family's leaning face came back no better: the font it has, leaned as much as the raw)
                    new = own_face(probs, inputs[n], new) or new
                    if n in held:
                        new = hold_font(new, inputs[n], index)
                    key = json.dumps([new, ed], sort_keys=True, ensure_ascii=False)
                if (new is not None or ed) and key not in tried.get(n, set()):
                    break
            if shorter_only(r['problems']) and 'like' not in tried.setdefault(n, set()):
                # (the raw's lines at the smallest size like the raw's, once, before review's other fixes: those
                # keep the lines it has)
                like = like_input(pg_, n, words.get(n), lrows.get(n) or {}, inputs[n])
                if like:
                    new, ed, key = like, [], 'like'
            if (new is not None or ed) and key not in tried.setdefault(n, set()):
                tried[n].add(key)
                plans[n] = (new or inputs[n], ed, new is None)
        if not plans:
            break
        # (each try kept aside first: one that comes out no better is shown again as it was, not lettered again)
        kept = {n: keep(pg_, lang, n) for n in plans}
        was_text = {x['name']: x.get('text') for x in pg_.texts(lang)}
        got = {}
        for n, (e, ed, only_edits) in plans.items():
            if only_edits:
                # (review's moves and colours on the item as it is: it is already lettered from its input and edits)
                got[n] = lrows.get(n) or {}
                for name, v in ed:
                    try:
                        flow.call(pg_, name, dict(v, lang=lang), by)
                    except Exception as ex:  # noqa: BLE001
                        pg_.log(f'page_auto: {name} {v} failed: {ex}')
            else:
                got[n] = set_item(pg_, lang, e, edits[n] + ed, by)
        rv = review_now(pg_, views, lang, items=sorted(plans), texts=words)
        after, after_rows = {int(r['n']): r for r in rv['items']}, {int(r['n']): r for r in rv['rows']}
        back = []
        for n, (e, ed, _) in plans.items():
            # (a fix that came out with a word cut isn't one, whatever its measures: "PATÉ- / TICO." for a block's width)
            names_ = flow.text_names(pg_, lang, n)
            now_ = next((x.get('text') for x in pg_.texts(lang) if names_ and x['name'] == names_[0]), '')
            if n in after and badness(after[n]) < badness(cur[n]) and not new_cut(now_, was_text.get(names_[0]) if names_ else ''):
                fixed.append({'n': n, 'round': rnd + 1, 'was': [p['kind'] for p in cur[n]['problems']],
                              'input': {k: v for k, v in e.items() if k != 'text'}, 'edits': [{'name': x, 'input': v} for x, v in ed]})
                inputs[n], edits[n] = e, edits[n] + ed
                cur[n], known[n] = after[n], after_rows[n]
                lrows[n] = got[n] or lrows.get(n)
                changed.add(n)
                later.pop(n, None)
                drop(pg_, lang, kept[n])
            else:
                back.append(n)
                if (after.get(n) or {}).get('problems'):
                    later[n] = (after[n]['problems'], e, list(ed))
        for n in back:
            # (no better: as it was)
            try:
                if kept[n] is None:
                    raise ValueError('no copy kept')
                restore(pg_, lang, n, kept[n])
            except BaseException as ex:  # noqa: BLE001 (a missing layer is a SystemExit)
                pg_.log(f'page_auto: restore {n}: {ex}; lettered again')
                drop(pg_, lang, kept[n])
                set_item(pg_, lang, inputs[n], edits[n], by)
                changed.add(n)
            kept_back.append({'n': n, 'round': rnd + 1, 'tried': {k: v for k, v in plans[n][0].items() if k != 'text'},
                              'edits': [{'name': x, 'input': v} for x, v in plans[n][1]], 'said': [p['kind'] for p in after.get(n, {}).get('problems') or []],
                              # (what still fails, measured, and what to do: QP3's sbr p001 item 2 said "block" alone)
                              'fails': [f"{p['kind']}: {p.get('measure')}" for p in after.get(n, {}).get('problems') or [] if p.get('measure')],
                              **({'do': next(p['fix'] for p in after[n]['problems'] if p.get('fix'))}
                                 if any(p.get('fix') for p in after.get(n, {}).get('problems') or []) else {})})
        # (never while a try's copies are kept aside: someone else would see them as texts of the page)
        if pause(pg_):
            views.clean = None
        # (a round with nothing kept goes on: the tries that came out no better have their next rung, or their
        # review's own fix, still to try; none left ends the rounds above)
    # (sound effects lettered alike in the raw set alike: review's fixes picked each its own font and size)
    for lead, ns in twins(flow.items_of(pg_), words, cur, lrows):
        e0 = like_twin(lrows[lead])
        group = list(ns)
        for _ in range(2):
            for n in group:
                e = dict(inputs[n], **e0)
                got = set_item(pg_, lang, e, [], by)
                inputs[n], edits[n], lrows[n] = e, [], got or lrows.get(n)
                changed.add(n)
                fixed[:] = [f for f in fixed if not (f['n'] == n and f['round'] == 'alike')]
                fixed.append({'n': n, 'round': 'alike', 'was': ['font', 'size'], 'input': {k: v for k, v in e.items() if k != 'text'},
                              'edits': [], 'like': lead})
            # (one that its room set smaller: the whole group at that size, the lead too)
            least = min(float((lrows.get(n) or {}).get('size') or e0['size']) for n in [lead] + ns)
            if least >= e0['size'] - 0.5:
                break
            e0, group = dict(e0, size=least), [lead] + ns
    one_face(pg_, views, lang, words, cur, known, fixed, changed)
    if pause(pg_):
        views.clean = None
    # (measured again: what was changed, and the items beside them; the others, and those shown again as they were,
    # as their last review)
    final = review_now(pg_, views, lang, items=near(list(known.values()), changed), image=True, texts=words, rows=list(known.values()))
    if one_look(pg_, views, lang, words, final, inputs, edits, lrows, cur, known, fixed, kept_back, changed, by, held):
        final = review_now(pg_, views, lang, items=near(list(known.values()), changed), image=True, texts=words, rows=list(known.values()))
    final.pop('rows', None)
    times['review'] = round(time.time() - t2, 1)

    its = flow.items_of(pg_)
    unsure = {n for n, it in its.items() if it.get('sure') is False and n not in given and not it.get('lettering') and not it.get('translate')}
    left, waits = left_of(final, given, lrows, kept_back, unsure)
    left += untranslated(its, given, left)
    left, _ = remember(pg_, lang, final, group_fixes(pg_, left), fresh=True, back={b['n'] for b in kept_back}, by=by, solo=not clean)
    props = proposals_of(final, unsure, its)
    verdict = verdict_said(left, waits)
    lettered = sum(1 for r in li['items'] if r.get('state') in ('ok', 'check'))
    import review
    did = f"{len(rows)} items cleaned ({cl_said}), {len(queued)} AI masks queued for Manga LaMa{flow.held_said(held_masks)}, " if clean else ''
    # (a held mask's item waits for a look first: held_said says it, not Manga LaMa's wait)
    looked = {int(r['n']) for r in final['items'] if any('held for your look' in str(p.get('measure')) for p in r.get('problems') or [])}
    lama_only = [w for w in waits if w not in looked and not str(w).endswith(' (held)')]
    keptw = f"{len(kept_typed)} kept as they were typed ({', '.join(map(str, kept_typed))}; `retype`:true letters them again), " if kept_typed else ''
    type_v, clean_v = review.type_verdict(left), final['clean']
    summary = (f"{verdict}: {did}{lettered} lettered, {keptw}"
               f"{len(fixed)} fixed after review, {len(left)} with problems left" + (f" ({'; '.join(what_left(e) for e in left)})" if left else '')
               + (f", {len(lama_only)} waiting for Manga LaMa ({review.LAMA_WAIT})" if lama_only else '')
               + f"; {review.parts_said(type_v, clean_v, final.get('clean_pending'), waiting_lama_of(final))}")
    times['total'] = round(time.time() - t0, 1)
    out = {'summary': summary, 'verdict': verdict, 'type': type_v, 'clean': clean_v, **({'clean_pending': final['clean_pending']} if final.get('clean_pending') else {}),
           'round': round_said(0), 'rounds_left': review.ROUNDS,
           **({'warning': warn} if warn else {}), 'left': left, **({'minor': minors_of(final)} if minors_of(final) else {}), **({'kept_typed': kept_typed} if kept_typed else {}),
           'waiting_lama': waits, 'queued': queued, **({"held": held_masks} if held_masks else {}), **({'unsure_masks': unsure_masks} if unsure_masks else {}),
           **({'proposals': props} if props else {}), **({'hidden_like_raw': hidden} if hidden else {}),
           **({'rejected': sorted(pg_._rejected)} if getattr(pg_, '_rejected', None) else {}),
           'fixed': fixed, **({'kept_back': kept_back} if kept_back else {}), **({'in_art': in_art} if in_art else {}),
           'items': [{'n': int(r['n']), 'ok': r['ok'] or all(p['kind'] in WAITS for p in r.get('problems') or []),
                      **{k: (lrows.get(int(r['n'])) or {}).get(k) for k in ('font', 'size', 'lines', 'state') if (lrows.get(int(r['n'])) or {}).get(k) is not None},
                      **room_said(lrows.get(int(r['n'])) or {}, words.get(int(r['n'])), bool((its.get(int(r['n'])) or {}).get('sign'))), **unread_said(its.get(int(r['n']))),
                      **({'clean': (rows.get(int(r['n'])) or {}).get('state')} if clean else {})} for r in final['items']],
           'times': times}
    if final.get('image'):
        out['image'] = final['image']
    return json.dumps(out, ensure_ascii=False)
