"""The AI over a finished page, after the person (or the AI) made it:

- review_page: a thorough final review (REVIEW_FINAL_MODEL, Opus): each language's render beside the raw, and the
  clean beside the raw; every problem it finds becomes an open comment of its step (author `ai-review`).
- fix_notes: the open comments of a page fixed by an agent (AGENT_MODEL, Opus) with full control of the page, inside
  one edit session (page.py cmd_edit, op `ai_fix`): it looks at any view or region, lists and edits texts (text, font,
  size, colour, place, line spacing), adds and deletes texts, cleans zones, redoes cleans, fits texts to their balloons,
  and marks each comment done with what it did (or answers why not). The PSD is saved once, at the end.

Coordinates for the model are raw px (the raw's own size), as page.py's edit ops take them."""
import base64, copy, json, os, re, tempfile, time

import cv2
import numpy as np

import page as P
import textmask
import layout
import flow

REVIEW_FINAL_MODEL = os.environ.get('CAPIKOMA_REVIEW_FINAL_MODEL', 'claude-opus-5-5')
AGENT_MODEL = os.environ.get('CAPIKOMA_AGENT_MODEL', 'claude-opus-5-5')
AGENT_TURNS = int(os.environ.get('CAPIKOMA_AGENT_TURNS', '80'))
SHOW = 1100  # longest side of a picture shown to the model (each picture is re-read every turn after it)

KINDS_ES = {'leftover_text': 'Texto original sin borrar', 'smudge': 'Mancha de limpieza', 'art_erased': 'Dibujo borrado',
            'untranslated': 'Sin traducir', 'translation': 'Traducción', 'typo': 'Ortografía', 'outside_balloon': 'Se sale del globo',
            'size': 'Tamaño', 'font': 'Fuente', 'position': 'Posición', 'line_breaks': 'Cortes de línea', 'line_spacing': 'Interlineado',
            'consistency': 'Consistencia', 'missing_text': 'Falta un texto', 'other': 'Revisar'}



def where_of(e):
    """Where an exception came from, for whoever reads the tool's answer: the traceback's last line in Capikoma's own
    code (file:line and its code), and its type when the words alone don't say it ("float division by zero")."""
    import traceback
    tb = [f for f in traceback.extract_tb(e.__traceback__) if '/pipeline/' in f.filename.replace('\\', '/')] or traceback.extract_tb(e.__traceback__)
    if not tb:
        return ''
    f = tb[-1]
    return f' ({type(e).__name__} at {os.path.basename(f.filename)}:{f.lineno} `{(f.line or "").strip()[:160]}`)'

def _b64(img, q=88):
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.standard_b64encode(buf.tobytes()).decode()


def _img_block(img):
    return {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg', 'data': _b64(img)}}


def _fit(img, side=SHOW):
    H, W = img.shape[:2]
    f = min(1.0, side / max(H, W))
    return (cv2.resize(img, (int(W * f), int(H * f)), interpolation=cv2.INTER_AREA) if f < 1 else img), f


REBREAK_BELOW = 0.98  # a translation under this share of its base text's size is broken into lines again (taken only when bigger)


def _font_file_of(name):
    """A font of the library by its family name or file name -> its path under fuentes/ (as add_text takes it)."""
    n = os.path.basename(str(name)).lower()
    rel = lambda p: str(p).replace(chr(92), '/').split('/fuentes/', 1)[-1]
    for fam, p in P.font_index():
        if fam.lower() == n or os.path.basename(p).lower() == n or os.path.splitext(os.path.basename(p))[0].lower() == n:
            return rel(p)
    # the same font under another of its names (Capishot calls it "Latin Anime Ace", fontTools "Anime Ace")
    key = lambda t: re.sub(r'[^0-9a-z]', '', t.lower())
    k = key(n)
    near = [(len(fam), p) for fam, p in P.font_index() if key(fam) and (key(fam) in k or k in key(fam))]
    if near:
        return rel(max(near)[1])
    raise ValueError(f'no font {name!r} in the library: use find_fonts or match_font')


def served_font(ff):
    """A library font as Capishot names it: (family, style). The served fonts' family (PIL's name for a file with
    several inside, "Anime Ace", was drawn in a fallback face) and the file's own face (SBR's "CC Wild Words Int Bold
    Italic.ttf" was drawn in its Italic, planned and measured in the Bold Italic)."""
    from PIL import ImageFont
    try:
        fam = P.library_family(ff)
        face = P.library_face(ff)
        return fam, P.served_style(fam, face[1] if face else None) or ImageFont.truetype(P.font_file(ff), 100).getname()[1]
    except SystemExit:
        return ImageFont.truetype(P.font_file(ff), 100).getname()


def rotate_about(t, deg, cx, cy):
    """A text's transform [a,b,c,d,e,f] (x' = a x + c y + e) turned `deg` (+ = clockwise on the page) around (cx, cy)."""
    import math
    r = math.radians(deg); co, si = math.cos(r), math.sin(r)
    a1, b1, c1, d1, e1, f1 = co, si, -si, co, cx - co * cx + si * cy, cy - si * cx - co * cy
    a2, b2, c2, d2, e2, f2 = t
    return [a1 * a2 + c1 * b2, b1 * a2 + d1 * b2, a1 * c2 + c1 * d2, b1 * c2 + d1 * d2, a1 * e2 + c1 * f2 + e1, b1 * e2 + d1 * f2 + f1]


def skew_about(t, deg, cx, cy):
    """A text's transform [a,b,c,d,e,f] leaned `deg` (+ = its top to the right, typeset's skew) about (cx, cy)."""
    import math
    k = math.tan(math.radians(deg))
    a2, b2, c2, d2, e2, f2 = t
    return [a2 - k * b2, b2, c2 - k * d2, d2, e2 - k * f2 + k * cy, f2]


def edit_op(lang, a):
    """edit_text's page op: only the fields given change. Lines given as point text keep the size and leading the
    text has (f7: a new text with point was fitted to its balloon, 28.2 where it was 32, its leading with it); a
    text that no longer fits is said by its CHECK, not shrunk."""
    op = {'op': 'text', 'group': f'lang_{lang}', **{k: v for k, v in a.items() if k not in ('lang', 'rotate', 'angle', 'marked', 'align')}}
    if op.get('point') and 'text' in op and op.get('size') in (None, ''):
        op['nofit'] = True
    return op


ANGLE_OFF = 5.0  # degrees a SFX may differ from the raw's letters' sure angle before edit_text says so


def line_corners(info):
    """Each laid-out line of a type layer as its four corners on the document, turned with the text (page.line_rects'
    lines before their box is taken): [[(x, y) * 4]]."""
    tr = info.get('transform') or [1, 0, 0, 1, 0, 0]
    out = []
    for ln in info.get('lines') or []:
        top, bottom = ln['baseline'] - 0.74 * ln['ascent'], ln['baseline'] + 0.5 * ln['descent']
        out.append([(tr[0] * x + tr[2] * y + tr[4], tr[1] * x + tr[3] * y + tr[5]) for x, y in ((ln['x0'], top), (ln['x1'], top), (ln['x1'], bottom), (ln['x0'], bottom))])
    return out


def panel_outline(polygon):
    """A panel's polygon (find_panel's flat [x, y, ...]) to test points against: its hull when it crosses itself
    (a SFX over the border made one run back and forth through the panel, and its letters read 30 px outside)."""
    p = np.array(polygon, np.float32).reshape(-1, 2)
    n = len(p)

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # (the edge before, sharing a corner)
            c, d = p[j], p[(j + 1) % n]
            if cross(a, b, c) * cross(a, b, d) < 0 and cross(c, d, a) * cross(c, d, b) < 0:
                return cv2.convexHull(p)
    return p


def text_angle(info):
    """A type layer's angle (degrees, + = clockwise on the page) from its transform."""
    tf = info.get('transform') or [1, 0, 0, 1, 0, 0]
    return float(np.degrees(np.arctan2(tf[1], tf[0])))


def _rgb(hexs):
    h = hexs.lstrip('#')
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] if len(h) == 6 else hexs


def _poly(sh):
    """A rectangle [x0,y0,x1,y1] or an ellipse [cx,cy,rx,ry,angle] (as find_balloon gives it) as a polygon."""
    if len(sh) == 5:
        cx, cy, rx, ry, ang = sh
        return [int(v) for p in cv2.ellipse2Poly((int(cx), int(cy)), (int(rx), int(ry)), int(round(ang)), 0, 360, 10) for v in p]
    if len(sh) == 4:
        x0, y0, x1, y1 = sh
        return [x0, y0, x1, y0, x1, y1, x0, y1]
    return sh


def _text_of(resp):
    return next((b.text for b in resp.content if b.type == 'text'), '')


# ---------------------------------------------------------------- the final review

REVIEW_SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['findings'], 'properties': {'findings': {'type': 'array', 'items': {
    'type': 'object', 'additionalProperties': False, 'required': ['kind', 'severity', 'fragment', 'box', 'text'],
    'properties': {
        'kind': {'type': 'string', 'enum': list(KINDS_ES)},
        'severity': {'type': 'string', 'enum': ['high', 'medium', 'low']},
        'fragment': {'type': 'integer', 'description': 'the text\'s number in the list, 0 if none'},
        'box': {'type': 'array', 'items': {'type': 'integer'}, 'description': 'x0,y0,x1,y1 in pixels of the second picture'},
        'text': {'type': 'string', 'description': 'what is wrong and how to fix it, in Spanish, one or two sentences'}}}}}}

REVIEW_PROMPT = """You are the senior editor of a scanlation team doing the final review of one manga page before it is published.
The first picture is the RAW (the original page). The second is our finished page in {lang}{clean_note}. Both are the same page at the same scale.

Our texts on this page, by number (fragment) in reading order:
{texts}

{rules}
Compare them closely, balloon by balloon, and list EVERY real problem a reader or the team lead would notice:
- leftover_text: original lettering (or part of it: a letter, a dash, a dot) still visible; smudge: a blotch, a grey patch or a repeated texture where letters were erased; art_erased: lines or art of the drawing erased or broken (a balloon outline, a face, a panel border).
- untranslated, missing_text (a text of the raw with nothing in our page), translation (wrong meaning, unnatural, does not follow the rules or glossary), typo (spelling, accents, ¡ ¿).
- outside_balloon (a text crossing its balloon's outline when in the raw it does not), size (too big, too small, or different from texts of the same kind), font (does not match the raw's style: italic, bold, a shout's font, a caption's font), position (not centred in its balloon, off from where the raw has it), line_breaks (a word cut badly, one-word lines, unbalanced shape), line_spacing (lines too tight or too loose), consistency (the same kind of text lettered differently on the page).
Judge the typesetting against the RAW: the same place, a similar size and style, inside the balloon if the raw is inside.
For each finding: the kind, how serious (high: a reader notices at once; medium: the team lead would fix it; low: polish), the text's number (0 if none), its box in pixels of the second picture, and what is wrong and how to fix it in Spanish (concrete: "subir el tamaño a la altura de los otros diálogos", "quitar el guion que quedó a la izquierda").
Do not report things that are fine. A big sound effect drawn as art is not lettering to translate. No problems: an empty list."""


def _page_texts(project, ch, pg, langs):
    """{lang: [(n, text)]} from the PSD's text layers."""
    out = {}
    with P.Capi(P.proj_dir(project)) as c:
        c.call('doc.open', path=P.psd_path(project, ch, pg))
        t = P.tree(c)
        for l in langs:
            rows = []
            for k in t.get(f'lang_{l}', {}).get('children', []):
                if k.get('kind') == 'Type':
                    n = P.fragment_n(k['name'])
                    rows.append((n or 0, ((c.run('type.info', layer=k['id']) or {}).get('text') or '').replace('\r', '\n')))
            out[l] = sorted(rows)
    return out


def review_page(project, ch, pg, langs=None, log=print):
    """The final review: every language of the page beside the raw (the base language's look also judges the clean).
    Its findings replace the open `ai-review` comments of the page. Needs fresh renders. -> {lang: n findings}."""
    import yaml
    rl = P.rules(project); obra = rl.get('obra') or {}
    base = obra.get('idioma_base') or 'es'
    langs = [l for l in (langs or P.work_langs(rl, base)) if l in P.LANGS]
    raw = cv2.imread(P.raw_path(project, ch, pg))
    texts = _page_texts(project, ch, pg, langs)
    rules_txt = yaml.safe_dump({k: rl[k] for k in ('traduccion', 'estilo', 'glosario', 'voces') if k in rl}, allow_unicode=True, sort_keys=False)[:12000]
    names = {'es': 'Spanish', 'en': 'English', 'pt': 'Portuguese'}
    now = int(time.time() * 1000)
    new_notes, out = [], {}
    client = P.ai_client()
    for lang in langs:
        img = cv2.imread(P.render_path(project, lang, ch, pg))
        if img is None or raw is None:
            log(f'review {lang}: no render'); continue
        H, W = img.shape[:2]
        rawr = cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA if raw.shape[1] > W else cv2.INTER_CUBIC)
        # a spread is looked at in two halves, so the letters are big enough to judge
        parts = [(0, W)] if W <= 1.3 * H else [(0, int(W * 0.55)), (int(W * 0.45), W)]
        found = []
        trace_lang = lang
        P.trace(stage='review_final', state='start', lang=trace_lang)
        for x0, x1 in parts:
            a, f = _fit(rawr[:, x0:x1]); b, _ = _fit(img[:, x0:x1])
            prompt = REVIEW_PROMPT.format(lang=names.get(lang, lang), clean_note=' (its clean, under the texts, is judged here too)' if lang == base else '',
                                          texts='\n'.join(f'{n}: {tx!r}' for n, tx in texts.get(lang, [])) or '(none)',
                                          rules=f"The work's rules:\n{rules_txt}\n" if rules_txt.strip() else '')
            try:
                resp = client.beta.messages.create(
                    model=REVIEW_FINAL_MODEL, max_tokens=12000, betas=['server-side-fallback-2026-07-01'], fallbacks='default',
                    thinking={'type': 'adaptive'},
                    output_config={'effort': os.environ.get('CAPIKOMA_REVIEW_FINAL_EFFORT', 'high'), 'format': {'type': 'json_schema', 'schema': REVIEW_SCHEMA}},
                    messages=[{'role': 'user', 'content': [_img_block(a), _img_block(b), {'type': 'text', 'text': prompt}]}])
            except Exception as e:  # noqa: BLE001
                log(f'review {lang} failed: {e}'); continue
            P.log_spend(project, ch, pg, dict(P.usage_of(resp), model=REVIEW_FINAL_MODEL), 'review-final')
            if resp.stop_reason == 'refusal':
                log(f'review {lang}: the model declined'); continue
            for fd in json.loads(_text_of(resp) or '{}').get('findings', []):
                bx = fd.get('box') or []
                if len(bx) != 4:
                    continue
                box = [bx[0] / f + x0, bx[1] / f, bx[2] / f + x0, bx[3] / f]
                if not any(abs(o['box'][0] - box[0]) < 30 and abs(o['box'][1] - box[1]) < 30 and o['kind'] == fd['kind'] for o in found):
                    found.append(dict(fd, box=box))
        # the clean's findings go to the clean step (once: from the base language's look)
        for i, fd in enumerate(found):
            x0_, y0_, x1_, y1_ = fd['box']
            rect = [max(0, x0_ / W), max(0, y0_ / H), min(1, max(1, x1_ - x0_) / W), min(1, max(1, y1_ - y0_) / H)]
            on_clean = fd['kind'] in ('leftover_text', 'smudge', 'art_erased')
            if on_clean and lang != base:
                continue
            step = 'clean' if on_clean else ('texts' if lang == base else f'tr:{lang}')
            sev = {'high': '', 'medium': '', 'low': ' (detalle)'}[fd['severity']]
            new_notes.append({'id': f'r{now + i}{lang}', 'chapter': ch, 'page': pg, 'layer': 'clean' if on_clean else lang, 'step': step, 'rect': rect,
                              'text': f"{KINDS_ES.get(fd['kind'], 'Revisar')}{sev}: {fd['text']}", 'status': 'open', 'reply': '', 'author': 'ai-review',
                              'severity': fd['severity'], 'fragment': fd.get('fragment') or None, 'created': now, 'updated': now})
        out[lang] = len(found)
        log(f'final review {lang}: {len(found)} finding(s)' + (': ' + '; '.join(fd['text'][:70] for fd in found[:12]) if found else ''))
        P.trace(stage='review_final', state='done', lang=trace_lang, findings=len(found))
    reviewed = set(out)

    def change(data):
        data['notes'] = [n for n in data['notes'] if not (n.get('chapter') == ch and n.get('page') == pg and n.get('author') == 'ai-review'
                                                          and n.get('status') == 'open' and (n.get('layer') in reviewed or n.get('layer') == 'clean'))] + new_notes
    P.notes_update(project, change)
    return out


# ---------------------------------------------------------------- the agent that applies the comments

def prune_images(messages, keep=3, most=7):
    """The older pictures of the conversation replaced by a word once there are too many, in one batch (the prompt
    cache holds until the next one): a page's 40 turns cost US$0.98, nearly all re-reading old pictures. -> how many."""
    where = []
    for m in messages:
        if not isinstance(m.get('content'), list):
            continue
        for b in m['content']:
            if isinstance(b, dict) and b.get('type') == 'image':
                where.append((m['content'], b))
            if isinstance(b, dict) and b.get('type') == 'tool_result' and isinstance(b.get('content'), list):
                where += [(b['content'], x) for x in b['content'] if isinstance(x, dict) and x.get('type') == 'image']
    if len(where) <= most:
        return 0
    old = where[:len(where) - keep]
    for arr, b in old:
        arr[arr.index(b)] = {'type': 'text', 'text': '(an earlier picture, no longer shown)'}
    # an edited history unbinds every thinking block of the conversation (a 400 "bound to a different conversation"):
    # they go, the answers and tool calls stay
    for m in messages:
        if m.get('role') == 'assistant' and isinstance(m.get('content'), list):
            m['content'] = [b for b in m['content'] if _btype(b) not in ('thinking', 'redacted_thinking')]
    return len(old)


def _btype(b):
    return b.get('type') if isinstance(b, dict) else getattr(b, 'type', None)


TOOLS = [
    {'name': 'look', 'description': 'See the page as it is now. view: "raw" (the original), "clean" (without our texts) or a language code '
     '(our page in that language). box: optional raw-px region [x0,y0,x1,y1] to zoom in (give some margin around a balloon). '
     'Look before and after each change to check it.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['view'], 'properties': {
         'view': {'type': 'string'}, 'box': {'type': 'array', 'items': {'type': 'number'}}}}},
    {'name': 'list_texts', 'description': 'The text layers of a language: name (fragment_N_K), text, font family and its face (fontStyle: Italic, Bold Italic...), size (the font\'s size, raw px), '
     'colour, bold, and bounds [x0,y0,x1,y1] in raw px; a text in perspective also its corners and flat_frame (raw px).',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['lang'], 'properties': {'lang': {'type': 'string'}}}},
    {'name': 'edit_text', 'description': 'Change one text layer. Only the fields given change. text: the new text (\\n for line breaks; it is '
     'kept inside its balloon afterwards unless nofit; with point its size and leading stay as they are, a CHECK says when it no longer '
     'fits). font: a font family name from find_fonts, a family and face ("CC Wild Words Int Bold '
     'Italic") or a font file of the library (that face; the answer says the face applied). size: the font\'s size, raw px; '
     'letter_height: its capitals\' height, raw px, as the raw\'s letters measure (turned into the size for its font). '
     'color: "#rrggbb". dx, dy: move in raw px (a move alone that puts the letters across the panel\'s border or the balloon\'s outline further than before is not taken: NOT TAKEN, with the measure). leading: line pitch as a share of the size (1.15 tight, 1.3 loose; lines never touch: '
     'a leading too tight for the accents is raised, and said). bold: true/false. '
     'point: true to break lines only where the text has \\n. stroke: its outline (and halo).',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['lang', 'name'], 'properties': {
         'lang': {'type': 'string'}, 'name': {'type': 'string'}, 'text': {'type': 'string'}, 'font': {'type': 'string'},
         'size': {'type': 'number', 'description': "the font's size, raw px"},
         'letter_height': {'type': 'number', 'description': "its capitals' height, raw px (what the raw's letters measure): the size is set from it"},
         'color': {'type': 'string'}, 'dx': {'type': 'number'}, 'dy': {'type': 'number'},
         'leading': {'type': 'number'}, 'bold': {'type': 'boolean'}, 'point': {'type': 'boolean'}, 'nofit': {'type': 'boolean'},
         'alone': {'type': 'boolean', 'description': 'set apart from the items lettered alike with it (its font, bold, width its own); false puts it back'},
         'hscale': {'type': 'number', 'description': 'letter width in % (100 = the font as drawn; 85 narrows a wide font to fit its balloon)'},
         'rotate': {'type': 'number', 'description': 'degrees to add, + = clockwise, around its middle'},
         'center': {'type': 'array', 'items': {'type': 'number'}, 'description': 'raw px [x, y]: the middle of its block goes there (without it, the middle it had is kept whatever changes)'},
         'align': {'type': 'string', 'enum': ['center', 'left', 'right'], 'description': 'its lines\' alignment (a balloon\'s are centred), its middle kept where it was'},
         'marked': {'type': 'object', 'additionalProperties': False, 'required': ['words'], 'properties': {
             'words': {'type': 'array', 'items': {'type': 'string'}}, 'italic': {'type': 'boolean'}, 'bold': {'type': 'boolean'}},
             'description': 'words of the text set apart as the raw sets them (its REAL in italics: {"words":["VERDADERA"],"italic":true}); the rest stays as it is'},
         'angle': {'type': 'number', 'description': 'the angle to end at (degrees, + = clockwise; 0 = level), whatever it is now (page shows style.rotation)'},
         'stroke': {'type': ['object', 'boolean', 'null'], 'description': 'the outline, replacing the one it has: size in raw px (0 removes it), color; halo: a second '
                    'outline outside it (false, null or {"size": 0} take every outline off; raw px beyond the outline, color; white letters outlined in black with a white rim: '
                    '{"size": 2, "color": "#000000", "halo": {"size": 2, "color": "#ffffff"}}); shadow: the outline cast to one side, solid '
                    '(raw px, angle of the light as in Photoshop: 120 casts it down and a little right, distance 0 removes it; '
                    'yellow letters in a black outline with a 3D shadow: {"size": 2, "color": "#000000", "shadow": {"distance": 2.2, "angle": 117, "color": "#000000"}})',
                    'properties': {'size': {'type': 'number'}, 'color': {'type': 'string'},
                                   'halo': {'type': 'object', 'properties': {'size': {'type': 'number'}, 'color': {'type': 'string'}}},
                                   'shadow': {'type': 'object', 'properties': {'distance': {'type': 'number'}, 'angle': {'type': 'number'},
                                                                               'color': {'type': 'string'}}}}}}}},
    {'name': 'add_text', 'description': 'A new text in a language, laid out in a raw-px box [x0,y0,x1,y1] (where it goes). role: dialogue, '
     'shout, thought, narration, note, sound, title (the work\'s font for it) unless font_file is given (from match_font or find_fonts). '
     'fragment: its number (default: the clean under its box, done or waiting for Manga LaMa, so the clean and the text share it). size: letter size in raw px; lock: keep exactly that size; without size, '
     'it aims at the raw\'s letters (letter_height, else detect\'s hint there) and goes smaller only when that does not fit. color "#rrggbb"; '
     'stroke {"size": raw px, "color": "#rrggbb"} for outlined letters; rotate: degrees (+ = clockwise; use the value match_font measures); '
     'bold; width: line measure in raw px; free: true for lettering on the art or a sign (not kept inside a balloon).',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['lang', 'box', 'text'], 'properties': {
         'lang': {'type': 'string'}, 'box': {'type': 'array', 'items': {'type': 'number'}}, 'text': {'type': 'string'},
         'role': {'type': 'string'}, 'fragment': {'type': 'integer'}, 'size': {'type': 'number'}, 'lock': {'type': 'boolean'},
         'letter_height': {'type': 'number', 'description': 'the raw\'s letter height there (raw px: detect\'s hint, match_font\'s measured)'},
         'font': {'type': 'string', 'description': 'a font family name (find_fonts, match_font)'}, 'font_file': {'type': 'string'}, 'color': {'type': 'string'}, 'rotate': {'type': 'number'}, 'bold': {'type': 'boolean'},
         'width': {'type': 'number'}, 'free': {'type': 'boolean'}, 'leading': {'type': 'number'},
         'stroke': {'type': 'object', 'properties': {'size': {'type': 'number'}, 'color': {'type': 'string'}}}}}},
    {'name': 'match_font', 'description': 'Measure lettering of the RAW in a raw-px box (one word or line of a sign, a shout...) and find the '
     'library fonts that look most like it, by their shapes: its colour, outline, letter height, rotation and lean, and five fonts that differ, closest first '
     '(family, font_file and size for add_text so the letters are as tall; close in words; of_work: the work already uses it; lacks: which of n, a with its accent, the inverted marks it has not; '
     'text_style: goes as it is to text_style, then tag_from_text keeps it; stroke: for edit_text). text: what is written there in the raw; new_text: what we will write '
     '(the fonts must have its letters).',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['box', 'text'], 'properties': {
         'box': {'type': 'array', 'items': {'type': 'number'}}, 'text': {'type': 'string'}, 'new_text': {'type': 'string'}}}},
    {'name': 'fade', 'description': 'A text seen through a translucent balloon (a sign or title the raw draws behind a see-through balloon): '
     'inside the shapes (raw-px polygons [x,y,x,y,...] or rectangles [x0,y0,x1,y1]: use the polygon find_balloon gives) the text layer is '
     'faded to `density` % (65: grey as in a typical scan; 100: hidden: the part of a sound effect behind the drawing, a wall or a '
     'character in front of it, the shapes along the drawing\'s edge; with hard: true, its edge sharp and the outline cut with it). Do it last, once the text is in its final place (a moved text '
     'keeps its old mask: fade again). It answers how much of the text the shapes cover.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['lang', 'name', 'shapes'], 'properties': {
         'lang': {'type': 'string'}, 'name': {'type': 'string'}, 'shapes': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}}},
         'density': {'type': 'number'}, 'hard': {'type': 'boolean'}}}},
    {'name': 'find_balloon', 'description': 'The balloon around a raw-px point (inside it), also a see-through one over a sign: its ellipse '
     '[cx,cy,rx,ry,angle], its outline as a polygon (for fade or clean_zone) and its box. Use it instead of guessing a balloon\'s shape.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['x', 'y'], 'properties': {'x': {'type': 'number'}, 'y': {'type': 'number'}}}},
    {'name': 'undo', 'description': 'Take back the last change you made on this page: `clean` (default) or `texts` of a language (`lang`), the whole last step of that group, or only item `n`\'s layers with n. Called again it goes one step further back. Only your own last change there; somebody else\'s after yours: ask the person.',
     'input_schema': {'type': 'object', 'properties': {'what': {'type': 'string', 'enum': ['clean', 'texts']}, 'lang': {'type': 'string'}, 'n': {'type': 'integer'}}}},
    {'name': 'remove_clean', 'description': 'Delete one clean layer by name (fragment_N_K or mi_limpieza; "clean/" before it is fine): the raw shows there again. To bring '
     'back art a clean erased by mistake (a sign behind a balloon); then clean_zone again only what must go.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['name'], 'properties': {'name': {'type': 'string'}}}},
    {'name': 'delete_text', 'description': 'Delete one text layer of a language.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['lang', 'name'], 'properties': {
         'lang': {'type': 'string'}, 'name': {'type': 'string'}}}},
    {'name': 'clean_zone', 'description': 'Erase what is in a zone of the page (leftover original letters, a dash, a smudge). shapes: raw-px '
     'rectangles [x0,y0,x1,y1] or polygons [x,y,x,y,...], tight around what must go (the marks inside are erased, the rest kept). '
     'method: "fill" (the plain colour around, no AI: on a white balloon; coloured letters with an outline on a plain ground, yellow '
     'outlined in black, red on flat yellow: every mark off the ground goes), "auto" (that fill when the ground is plain), "ai" (Manga '
     'LaMa: it is NOT run; the answer gives an AI mask proposed from the letters in the zone: check it with ai_mask, then ai_remove), '
     '"pattern" (no AI: a ground that repeats, a window grid, tiles, a fence, copied a whole number of periods from around; what '
     'repeats nothing comes back as a proposed AI mask; `auto` tries it first by itself), "content" (no AI: Capishot\'s content-aware fill, pieces of what lies around: a '
     'background with no period, fine grain or cloud; it breaks on a drawing with lines or a see-through balloon: compare it). '
     '"flat" (no AI: the WHOLE shape painted the plain colour around it, nothing inside kept: a closed white caption box or a solid black band '
     'where "fill" left grey ghosts of the letters; the shape just inside the box\'s border, never over drawing). '
     'fragment: the text\'s number, if it belongs to one.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'properties': {
         'shapes': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}}, 'description': 'raw px: [[x0,y0,x1,y1]] or [[x,y,x,y,...]]'},
         'box': {'type': 'array', 'items': {'type': 'number'}, 'description': 'one rectangle [x0,y0,x1,y1], raw px, instead of shapes'},
         'method': {'type': 'string', 'enum': ['ai', 'fill', 'flat', 'auto', 'pattern', 'content']},
         'fragment': {'type': 'integer'}}}},
    {'name': 'reletter', 'description': 'Letter a word or line of the art again, like the raw (a sign, a building\'s name at an angle, a label, '
     'a note): the raw\'s lettering in box (raw px, the original word) is measured (letter height, rotation, colour, outline) and the new '
     'text is laid there, the same size, angle and colour, centred on the original, in font (give the same font to every word of one sign; '
     'without it the closest font of the library). behind: the ellipses (find_balloon) of see-through balloons covering it: those parts '
     'are faded grey like the raw. Erase the original lettering first (erase). One call per line; then compare.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['lang', 'box', 'text'], 'properties': {
         'name': {'type': 'string', 'description': 'the layer\'s name: in another language, the base text it translates (lang_es/fragment_3_1 -> fragment_3_1); one there of that name is replaced'},
         'lang': {'type': 'string'}, 'box': {'type': 'array', 'items': {'type': 'number'}}, 'text': {'type': 'string'},
         'original': {'type': 'string', 'description': 'what the raw says there (in measure_box)'}, 'font': {'type': 'string'},
         'measure_box': {'type': 'array', 'items': {'type': 'number'}, 'description': 'a tight box around one clear word of the original line, '
                         'free of balloons and other lines (its letters give the height, angle and colour); default box'},
         'letter_height': {'type': 'number', 'description': 'the capitals\' height in raw px, to override the measured one'},
         'slant': {'type': 'number', 'description': 'degrees: lean the letters more (+) or less (-) than the font draws them, to match the raw'},
         'fit_width': {'type': 'boolean', 'description': 'stretch or narrow the letters (horizontal scale 60-160%) so the line is as wide as box, '
                       'the original line: for a sign whose new words must fill the same space'},
         'rotate': {'type': 'number', 'description': 'the angle (degrees, + clockwise) for this line: give every line of one sign the same angle, '
                    'the one line_angle measures on its longest line; default: measured on box'},
         'color': {'type': 'string', 'description': 'only to change the measured one (a word wholly behind a balloon measures grey)'},
         'stroke': {'type': 'object', 'description': 'the outline, raw px and colour (white letters outlined in black: color #ffffff, stroke {size, color: "#000000"}); default: the measured one',
                    'properties': {'size': {'type': 'number'}, 'color': {'type': 'string'}}},
         'behind': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}}}, 'density': {'type': 'number'},
         'fragment': {'type': 'integer'}}}},
    {'name': 'center_on_original', 'description': 'Put a balloon text back where the raw\'s lettering is (the middle of its original '
     'letters, from the page\'s mask): the first fix for a text that sits off-centre or over the drawing; works in open and merged balloons.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['lang', 'name'], 'properties': {
         'lang': {'type': 'string'}, 'name': {'type': 'string'}}}},
    {'name': 'center_in_balloon', 'description': 'Centre a text in its balloon. With n (detect\'s item): on the one reference letter_items, its '
     'CHECK and review use: a closed balloon\'s middle (as much space to its outline above the letters as below, left as right), or the '
     'raw\'s letters\' middle when the balloon is cut by the page or its panel, always inside the room it measures for the lettering: '
     'with no closed room around the letters (on the drawing, an open balloon, a sound) it moves nothing and says so (NOT MOVED), and a '
     'centre that would put the letters across the outline further is put back (NOT TAKEN, with the measure). With a name only: where the original lettering '
     'was (the page\'s record of it), or with balloon_middle the balloon\'s own middle (else as find_balloon finds it). A text of '
     'another language than the base goes on its base text\'s middle (center the base one first). A move longer than 1.5 times '
     'the text is refused (another balloon was found): move it with edit_text dx/dy then.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['lang', 'name'], 'properties': {
         'balloon_middle': {'type': 'boolean', 'description': 'the balloon\'s own middle instead of where the original lettering was'}, 'lang': {'type': 'string'}, 'name': {'type': 'string'}}}},
    {'name': 'clip_to_panel', 'description': 'Hide what a text has outside its panel (a sign the panel border crops, as the raw does): a '
     'vector mask with the panel\'s shape (found around the text\'s middle). reletter does it by itself when the text crosses the border.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['lang', 'name'], 'properties': {
         'lang': {'type': 'string'}, 'name': {'type': 'string'}}}},
    {'name': 'erase_preview', 'description': 'What erase would take, without doing it: the zone with every letter it finds in red (dark letters, '
     'grey letters a see-through balloon shows, light letters on a dark ground, white letters outlined in black on screentone: fill and '
     'outline as one letter) and the kept outlines in green. Check it before erase: '
     'red on every letter to replace and on nothing else.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['shapes'], 'properties': {
         'shapes': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}}, 'description': 'the zone: raw-px rectangles or polygons'},
         'keep': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}}, 'description': 'outline polygons to keep (find_balloon of every balloon crossing the zone)'}}}},
    {'name': 'copy_texts', 'description': 'Many base texts copied into other languages in one call, each exactly as the base lays it '
     'out (font, size, colours, outline, angle, place): a sound lettered letter by letter (17 BRUM) to pt and en at once. names: the '
     'base texts (fragment_N_K); to: the languages; texts (optional): {name: {lang: words}} for a word that changes, else the base\'s '
     'words. That language\'s texts of the same names are replaced.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['names', 'to'], 'properties': {
         'names': {'type': 'array', 'items': {'type': 'string'}}, 'to': {'type': 'array', 'items': {'type': 'string'}},
         'texts': {'type': 'object', 'additionalProperties': {'type': 'object', 'additionalProperties': {'type': 'string'}}}}}},
    {'name': 'translate_text', 'description': 'Write one text in another language of the work, as a letterer would: a copy of the BASE '
     'language\'s text of that name (its font, size, colours, outline, rotation and place), with your words, laid out again where the '
     'base text is. Replaces that language\'s text of the same name. The way to letter EN and PT from ES. name: the base text\'s name '
     '(fragment_N_K); lang: en, pt...; text: the translation. With \\n the lines break exactly there, at the base\'s size (smaller '
     'only if wider than the base); without, it is laid out to fill the base\'s place. A short text (4 letters or less: a SFX letter, '
     '"...") keeps the base\'s size, angle and outline as they are. keep_layout: true for big titles or art lettering you want '
     'exactly as the base is laid out. Centred on the base text.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['name', 'lang'], 'properties': {
         'name': {'type': 'string'}, 'lang': {'type': 'string'}, 'text': {'type': 'string'}, 'keep_layout': {'type': 'boolean'},
         'from_raw': {'type': 'boolean', 'description': 'the raw\'s own words as its text, its lines broken where the raw\'s are: for the '
                      'language the raw is in (English on an English raw is the official text, never a translation of ours)'},
         'bold': {'type': 'array', 'items': {'type': 'string'}, 'description': 'the words of your text set like the base\'s words in bold or another '
                  'face («LEÑA» bold in ES: ["LENHA"] in PT); the answer says the base\'s when you leave them out'}}}},
    {'name': 'bubble_clean', 'description': 'Take the text out of ONE closed plain balloon (white, a flat colour or a smooth gradient '
     'inside), without AI and at once: Capishot\'s Bubble Text Remover. box: where its original text is (raw px [x0,y0,x1,y1], the '
     'letters only; the white just outside them is where it looks for the balloon), or x, y: a point in the balloon\'s white (not on '
     'a letter). Only the letters are painted over with the balloon\'s own background; the outline is never touched. The first choice '
     'for speech balloons and narration boxes. The job fails, changing nothing, when screentone, a drawing or a texture is inside '
     '(notPlain) or the balloon is open (it runs off the page or into the panel): then clean_zone fill (plain ground) or erase. '
     'Its answer checks the result: the letters gone, or how much is left and the box to clean_zone fill. fragment: the text\'s '
     'number (default: the text there).',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'properties': {
         'box': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4},
         'x': {'type': 'number'}, 'y': {'type': 'number'}, 'fragment': {'type': 'integer'},
         'tolerance': {'type': 'integer', 'description': '1-255: how far from the background a pixel counts as a letter (default: from the balloon\'s noise)'}}}},
    {'name': 'erase', 'description': 'Erase every letter inside the zone, as erase_preview shows it: for a sign, a label, a building\'s '
     'lettering, a note, the letters seen through a see-through balloon. keep: the balloons crossing the zone, as their ellipses from '
     'find_balloon (their outline is erased with the letters and drawn again as it was) or polygons (their dark line is kept). Long straight '
     'lines (a sign\'s edge, a panel border) stay. fragment: the number of the text it belongs to. Letters on a plain ground are filled from '
     'it at once (no AI); the rest is NOT sent to Manga LaMa: the answer gives an AI mask proposed from those letters, to check with '
     'ai_mask and queue with ai_remove. method "ai": all of it proposed for Manga LaMa (screentone, hatching, a drawing a fill would '
     'whiten; a sound effect over screentone: one zone per word, method ai).',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['shapes'], 'properties': {
         'shapes': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}}},
         'keep': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}}}, 'fragment': {'type': 'integer'},
         'method': {'type': 'string', 'enum': ['auto', 'ai']}}}},
    {'name': 'ai_mask', 'description': 'Make or change an AI mask: exactly what Manga LaMa will remove and redraw (nothing runs yet). '
     'Use it for lettering over art, screentone, a dark ground, a sound effect: after bubble_clean and the fill (no AI) could not do it. '
     'n alone: the pieces of the mask model that are its letters. pieces: ids from text_pieces, "all" or "suggested", with shapes and strokes added. '
     'from "pieces": the pieces in the zone (shapes, strokes or n give it); from "letters": what Capikoma\'s code finds there, for what the model missed; '
     'otherwise shapes (raw-px rectangles or polygons) and strokes ([{points: [[x,y],...], size}], a round brush, raw px) are '
     'the mask as painted. mask: the id of one to change (an erase or clean_zone answer proposes one), mode "add" (default then) or '
     '"subtract"; "new" replaces it. Answers the mask\'s id, its px and box, and a picture: the mask in red over the raw (left) and the '
     'clean view (right). Check it: red on every letter to remove, their outline and halo too, and on nothing else (no balloon line, no '
     'face, no panel border); fix it with strokes and add/subtract until it is right, then ai_remove.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'properties': {
         'mask': {'type': 'string', 'description': 'an AI mask of this page to change or look at (m1, m2...)'},
         'n': {'type': 'integer', 'description': "detect's item number: its zone (its lines), and its number for the clean layer"},
         'pieces': {'description': 'the mask model\'s pieces: ids from text_pieces, "all" or "suggested"'},
         'from': {'type': 'string', 'enum': ['pieces', 'letters', 'thick', 'paint'], 'description': 'thick: only a thick sound\'s letters stuck to the drawing (hair, hatching, balloon outlines left out) and a 5 px halo, inside n, shapes or strokes'},
         'shapes': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}}},
         'strokes': {'type': 'array', 'items': {'type': 'object', 'required': ['points'], 'properties': {
             'points': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}}}, 'size': {'type': 'number', 'description': 'raw px, default 12'}}}},
         'mode': {'type': 'string', 'enum': ['new', 'add', 'subtract']},
         'delete': {'type': 'boolean', 'description': 'with mask: throw that draft away (one that covers the drawing); a queued one stays'},
         'keep': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}}, 'description': 'with from letters: outlines kept out of it (find_balloon polygons or ellipses)'},
         'grow': {'type': 'number', 'description': 'raw px past the letters (default: the page\'s, a quarter of a letter on an item, 3 with from letters)'},
         'fragment': {'type': 'integer', 'description': 'the text\'s number its clean layer takes'}}}},
    {'name': 'ai_remove', 'description': 'Run Manga LaMa on an AI mask you checked (ai_mask): it queues it, it does not delete it. Queue an AI mask you checked (ai_mask) for Manga LaMa: Capishot\'s Remove tool redraws exactly '
     'that mask on a GPU worker of the team (the person\'s browser or PC, never the server, free), as its own clean layer '
     '(clean/fragment_N_K); until it comes back the raw shows there (page: waiting_lama). The same mask queued again replaces its result.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['mask'], 'properties': {'mask': {'type': 'string'}}}},
    {'name': 'masks_decide', 'description': 'Máxima calidad: the AI masks page_auto held for your look (POST measure masks shows them), decided in one call. '
     'masks: {"m3": "ok" (queued for Manga LaMa), "m4": "no" (not text: thrown away, the art stays), "m5": a change, answered with its new picture: '
     '{"add": [piece ids], "out": [piece ids], "strokes": [{points, size}] added, "erase": [strokes] taken out, "grow": raw px of contour (its item\'s pieces again), '
     '"from": "letters" (the code\'s letters of its item added)}}; rest "ok": every held one not named, queued.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'properties': {
         'masks': {'type': 'object', 'description': 'mask id -> "ok", "no" or a change'},
         'rest': {'type': 'string', 'enum': ['ok']}}}},
    {'name': 'compare', 'description': 'The raw and our page side by side for a raw-px box (one picture): to judge position, size, font, rotation '
     'and the clean against the original. view: our language (or clean).',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['view', 'box'], 'properties': {'view': {'type': 'string'}, 'box': {'type': 'array', 'items': {'type': 'number'}}}}},
    {'name': 'langs_sheet', 'description': 'The review sheet of every language: a row per text of the page, the raw and each language of the '
     'work cropped at the same place side by side (raw | es | en | pt), its name on the row. To check the copies in other languages '
     'against the base at once: alignment, size, lines, marks, missing letters. names: only those texts (fragment_N_K), else all; '
     'items: [n, …] those items\' texts; crops: [[x0,y0,x1,y1], …] raw px boxes instead; views: the columns, e.g. ["raw","clean","es"]. '
     'One picture for what would be several zooms.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'properties': {
         'names': {'type': 'array', 'items': {'type': 'string'}}, 'items': {'type': 'array', 'items': {'type': 'integer'}},
         'crops': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}}}, 'views': {'type': 'array', 'items': {'type': 'string'}}}}},
    {'name': 'redo_clean', 'description': 'Do one clean layer (clean/fragment_N_K) again over the same zone, with "fill" (no AI) or "ai" (the '
     'layer goes and an AI mask is proposed for it: check it with ai_mask, queue it with ai_remove). For a smudge or a bad redraw. '
     'list_cleans gives the names.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['name', 'method'], 'properties': {
         'name': {'type': 'string'}, 'method': {'type': 'string', 'enum': ['ai', 'fill']}}}},
    {'name': 'list_cleans', 'description': 'The clean layers: name and bounds in raw px.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'properties': {}}},
    {'name': 'fix_all', 'description': 'review\'s own fixes applied in one call: reviews the language, runs every fix that is a place, '
     'a size or a spacing (edit_text, center_in_balloon, center_on_original, polish) with its exact arguments, reviews again, two rounds at most. '
     'Answers what it applied, what is left for you (a clean, a translation, a font) and review\'s summary. After polish, instead of '
     'calling each fix by hand.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'properties': {'lang': {'type': 'string'}}}},
    {'name': 'polish', 'description': 'The page\'s texts finished in one call, every language asked (all of the work\'s by default): each '
     'text of several lines centred and its lines at least 1.1 times its size apart (set to 1.2 when closer, 1.05 down a column of single letters; a spacing of 1.1 to 1.35 kept); the base language\'s '
     'straight texts on the middle of the raw\'s letters they replace, the other languages\' on their base text\'s middle; then each '
     'language reviewed, and what is still wrong said per text with its fix. The one call after lettering and after translating: '
     'no other leading, centring or alignment passes are needed. A turned or warped text (a sound) keeps its place.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'properties': {
         'langs': {'type': 'array', 'items': {'type': 'string'}}, 'names': {'type': 'array', 'items': {'type': 'string'}}}}},
    {'name': 'fit', 'description': 'Keep every text of a language inside its balloon (centres, then shrinks what overflows when the raw is inside).',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['lang'], 'properties': {'lang': {'type': 'string'}}}},
    {'name': 'find_fonts', 'description': 'Font families of the library whose name contains the query (case-insensitive), and the work\'s font '
     'for each role. Use the exact family name in edit_text. `lacks`: the families with no glyph for some of á é í ó ú ñ ¡ ¿ (which ones): never '
     'for a text with those letters.',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'properties': {'query': {'type': 'string'}}}},
    {'name': 'resolve', 'description': 'Close a comment: done=true when it is fixed (reply: what you did, in Spanish, short), done=false when it '
     'cannot or should not be fixed (reply: why, in Spanish).',
     'input_schema': {'type': 'object', 'additionalProperties': False, 'required': ['id', 'done', 'reply'], 'properties': {
         'id': {'type': 'string'}, 'done': {'type': 'boolean'}, 'reply': {'type': 'string'}}}},
]

# the outside agent's tools (the agent API's catalog): the item tools and `n`, detect's item number, on the tools
# about an item (Capikoma's own agent keeps TOOLS: it runs them without flow.call)
OUTSIDE_TOOLS = flow.extend_tools(json.loads(json.dumps(TOOLS)))

AGENT_PROMPT = """You are the lead letterer of a scanlation team with full control of one manga page in our editor. The page is a PSD: the raw at the bottom, a clean layer per erased text, and our texts per language ({langs}; {base} is the base, the others are translated from it).
Fix every open comment below. Work like a careful professional:
1. For each comment, look at the raw and at our page there (zoom in with a box), and list the texts if you need names or sizes.
2. Make the change with the tools, then look again to check it is right and nothing else broke. If not, adjust.
3. Close each comment with resolve (done=true and what you did; or done=false and why, for example when the comment is wrong or it needs an artist).
The typesetting must look like the RAW: same place, similar letter size and style (italic, bold, shout fonts), inside the balloon when the raw is inside, balanced line breaks, consistent sizes and fonts for texts of the same kind. Translations follow the work's rules and glossary. Don't change what no comment asks for, unless it is plainly broken and in the same balloon.
{playbook}
All coordinates are raw px (the raw is {W}x{H}). When every comment is resolved, answer with a one-paragraph summary in Spanish and stop.

The work's rules:
{rules}

Open comments (id, step, where in raw px [x0,y0,x1,y1], text):
{notes}"""


PLAYBOOK = """How a professional letterer works, whatever the page:
- Balloon texts keep the font the page's fonts step chose (the other balloons of the same kind use it): change one only when the raw's lettering in that balloon clearly differs (check with match_font), never to a title or narration font. Keep them inside their balloon, centred where the raw's lettering is (center_on_original when one sits off-centre; center_in_balloon only in a closed balloon), sized like the raw's.
- Lettering that is part of the art (a sign, a shop or building name, lettering on a wall at an angle, a label, a poster, a note or a letter, a screen): find ALL of it in the raw, including words that stay the same (names) and parts seen through see-through balloons or half hidden. If any of it is translated, re-letter the whole thing so it has one consistent font: (1) find_balloon for every balloon crossing it; erase_preview on the zone of all its letters with keep = those balloons; red must be on every letter (black and grey) and on nothing else; then erase (the part on the drawing comes back as a proposed AI mask: ai_mask shows it, fix it with strokes until red covers exactly the letters, then ai_remove). (2) match_font on its clearest word to choose one font for the whole thing: the same lean (italic or upright) and weight as the raw's, not a heavier one. (3) one angle for the whole sign (line_angle on its longest line) and reletter each line with that font and that rotate: box = where the original line was, measure_box = a tight box around one clear word of it away from balloons, behind = the see-through balloons over it; names that stay are lettered again too. Lessons from real pages: the erase zone holds every letter of the sign and any balloon text inside it, keep = every balloon crossing it; delete_text the old texts the automatic flow put over a sign; line_angle on each line (a box around ONE line) and their mean for every line of the sign; measure_box around a clear, complete word (not cut by the panel border, not crossing a balloon); reletter box = the WHOLE original line, fit_width; balloon texts as tall as the raw's (match_font letter_height; size about letter_height / 0.8, leading 1.2), then center_in_balloon. (4) compare on its box; adjust with edit_text (dx/dy, size, rotate) until it sits like the raw: the same angle as the raw's line, nothing outside the panel (reletter clips it to the panel; clip_to_panel for other texts).
- A sound effect half hidden behind the drawing (a wall, a character in front of it): letter the whole word where the raw has it, then fade with shapes = the drawing in front (along its edge) and density 100, so the word ends there as in the raw; compare.
- After any erase or clean, look closely: no dots, dashes or ghost letters left, no white patch over art, balloon outlines and panel borders whole. Fix leftovers with erase on that spot (method "fill" only on a plain white balloon); Manga LaMa only through an AI mask you checked (ai_mask, then ai_remove). Art a clean erased by mistake comes back with remove_clean.
- Work in few rounds, every independent tool of a round called together in one turn (each turn costs): (1) find out: look at the page, list_texts, find_balloon for every balloon involved, match_font, all at once; (2) act: every erase, then every reletter/edit/center/fade, together; (3) check: compare the places you changed, together; (4) fix what is off, together; (5) resolve every comment in one turn. At most two fix rounds per detail. A balloon from find_balloon can be given as its ellipse [cx,cy,rx,ry,angle] wherever a shape or a keep outline is asked."""


class _Page:
    """What the agent's tools act on: the open edit session (`c`), its op runner (`do`) and the page."""

    def __init__(self, c, do, project, ch, pg, work, langs, log):
        self.c, self.do, self.project, self.ch, self.pg, self.work, self.langs, self.log = c, do, project, ch, pg, work, langs, log
        self.raw = cv2.imread(P.raw_path(project, ch, pg))
        self.H, self.W = self.raw.shape[:2]
        self.s = P.page_scale(self.c.inspect()['width'], self.W)  # (a page not a whole number of times its raw: a Scale)
        self.resolved = {}
        self.by = 'agente Capikoma'  # (who the AI masks it makes are by: run_calls names the outside agent)
        self.proposed = []  # the AI masks the last clean tool proposed instead of running Manga LaMa (clean_items reads it)
        self.since = time.time() * 1000  # (ms: a Manga LaMa result logged after it is not in this session: review says it waiting)

    _clean_view = None  # (the clean view, the raw's letters out where they are still on it, gray: rendered once per job for the balloon checks)
    _ground = None  # (the same in colour, when letters were taken out of it: type_box composes the texts on it)

    def view(self, view):
        if view == 'raw':
            return self.raw
        groups = self.groups(view)
        # (rendered again only when the document changed since: a tool's own check and the clean ladder's judge
        # looked at the same clean view)
        memo = self.__dict__.setdefault('_views', {})
        now = getattr(self.c, 'changes', None)
        if now is not None and view in memo and memo[view][0] == now:
            return memo[view][1].copy()
        p = os.path.join(self.work, 'look.ppm')
        P.render_view(self.c, groups, p)
        img = cv2.imread(p)
        img = cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_AREA) if img.shape[1] != self.W else img
        if now is not None:
            memo[view] = (now, img)
            img = img.copy()
        return img

    def ground_gray(self):
        """What a text is measured against: the clean view, with the raw's letters taken out (flow.letters_out) where no
        clean took them, so a text measures the same on a page never cleaned. Gray, raw px."""
        if self._clean_view is None:
            import flow
            clean = self.view('clean')
            intact = [it for it in flow.items_of(self).values() if flow.letters_intact(self.raw, clean, it)]
            self._ground = flow.letters_out(clean, self.raw, intact) if intact else None
            self._clean_view = cv2.cvtColor(clean if self._ground is None else self._ground, cv2.COLOR_BGR2GRAY)
        return self._clean_view

    def type_box(self, lang, box):
        """view_box of a language's view for measuring its texts: over ground_gray's ground."""
        self.ground_gray()
        if self._ground is None:
            return self.view_box(lang, box)
        import flow
        x0, y0, x1, y1 = [int(v) for v in box]
        k = self.c.inspect()['width'] / self.W
        p = os.path.join(self.work, 'look-ink.png')
        P.render_view(self.c, {f'lang_{lang}'}, p, [round(x0 * k), round(y0 * k), round(x1 * k), round(y1 * k)])
        return flow.over_ground(cv2.imread(p, cv2.IMREAD_UNCHANGED), self._ground[y0:y1, x0:x1])

    def groups(self, view):
        if view != 'clean' and view not in self.langs:
            raise ValueError(f'view must be raw, clean or one of {self.langs}')
        return {'base', 'clean'} | ({f'lang_{view}'} if view in self.langs else set())

    def view_box(self, view, box):
        """view(view)[y0:y1, x0:x1] (`box` raw px, inside the page): the view's own when it is rendered for the
        document as it is, else that box of the PSD alone (a balloon's checks at x2: 0.04 s against 0.25 s for the
        page; the same pixels, the PSD's box shrunk as the view is)."""
        x0, y0, x1, y1 = [int(v) for v in box]
        if view == 'raw':
            return self.raw[y0:y1, x0:x1].copy()
        memo = self.__dict__.setdefault('_views', {})
        now = getattr(self.c, 'changes', None)
        if now is not None and view in memo and memo[view][0] == now:
            return memo[view][1][y0:y1, x0:x1].copy()
        boxes = self.__dict__.setdefault('_boxes', {})
        key = (view, x0, y0, x1, y1)
        if now is not None and boxes.get(key, (None,))[0] == now:
            return boxes[key][1].copy()
        k = self.c.inspect()['width'] / self.W
        p = os.path.join(self.work, 'look-box.png')
        P.render_view(self.c, self.groups(view), p, [round(x0 * k), round(y0 * k), round(x1 * k), round(y1 * k)])
        img = cv2.imread(p)
        if img.shape[:2] != (y1 - y0, x1 - x0):
            img = cv2.resize(img, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        if now is not None:
            boxes.clear()  # (one state of the document at a time)
            boxes[key] = (now, img)
            img = img.copy()
        return img

    def art_in(self, shapes):
        """The drawing inside clean_zone's `shapes` (raw px) that isn't where letters are (review.letter_zones): the
        raw's dark ink there, when there's enough of it to be art. -> {px, box} or None."""
        import review
        m = np.zeros((self.H, self.W), np.uint8)
        for sh in shapes:
            v = [int(round(x)) for x in sh]
            if len(v) == 4:
                cv2.rectangle(m, (v[0], v[1]), (v[2], v[3]), 1, -1)
            elif len(v) >= 6:
                cv2.fillPoly(m, [np.array(v, np.int32).reshape(-1, 2)], 1)
        zone = review.letter_zones(self.project, self.ch, self.pg, P.raw_path(self.project, self.ch, self.pg), (self.H, self.W), list(flow.items_of(self).values()))
        g = cv2.cvtColor(self.raw, cv2.COLOR_BGR2GRAY)
        # (a flat black ground isn't art: white hollow letters on solid black, Fire Punch c003 p107's BL, were refused a
        # fill that paints them with that black. The zone's dark is the ground when it is most of the zone and even)
        inz = (m > 0) & ~zone
        if inz.sum() > 0:
            dark = g[inz] < review.DAMAGE_DARK
            if dark.mean() >= 0.6 and float(np.std(g[inz][dark])) < 18:
                return None
        art = (m > 0) & (g < review.DAMAGE_DARK) & ~zone
        px = int(art.sum())
        if px < 2 * review.DAMAGE_PX:
            return None
        ys, xs = np.nonzero(art)
        return {'px': px, 'box': [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]}

    def dark_left(self, shapes):
        """The raw's dark pixels inside `shapes` (raw px) the clean view still shows as they were: letters a clean
        missed. -> {px, box} or None (a few stray pixels are none)."""
        m = np.zeros((self.H, self.W), np.uint8)
        for sh in shapes:
            v = [int(round(x)) for x in sh]
            if len(v) == 4:
                cv2.rectangle(m, (v[0], v[1]), (v[2], v[3]), 1, -1)
            elif len(v) >= 6:
                cv2.fillPoly(m, [np.array(v, np.int32).reshape(-1, 2)], 1)
        m = cv2.erode(m, np.ones((3, 3), np.uint8))
        try:
            cl = self.view('clean')
        except Exception:  # noqa: BLE001 (no clean view: nothing to say)
            return None
        if cl is None or cl.shape[:2] != self.raw.shape[:2]:
            return None
        g = cv2.cvtColor(self.raw, cv2.COLOR_BGR2GRAY)
        same = np.abs(cl.astype(np.int16) - self.raw.astype(np.int16)).max(2) < 12
        left = (m > 0) & (g < 90) & same
        px = int(left.sum())
        if px < max(40, 0.02 * int(m.sum())):
            return None
        ys, xs = np.nonzero(left)
        return {'px': px, 'box': [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]}

    def full_clean(self):
        """The clean view (base and cleans) at the PSD's size: what Manga LaMa redraws on."""
        t = P.tree(self.c)
        P.set_views(self.c, t, {'base', 'clean'})
        p = os.path.join(self.work, 'clean-full.ppm')
        try:
            self.c.call('doc.save', path=p)
        finally:
            P.set_views(self.c, t, set(P.GROUPS))
        return cv2.imread(p)

    def look(self, view, box=None):
        img = self.view(view)
        x0, y0, x1, y1 = 0, 0, self.W, self.H
        if box and len(box) == 4:
            x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
            x1, y1 = min(self.W, int(box[2])), min(self.H, int(box[3]))
            if x1 - x0 < 8 or y1 - y0 < 8:
                raise ValueError('the box is empty or outside the page')
        crop, f = _fit(img[y0:y1, x0:x1], SHOW if box else 1300)
        return [_img_block(crop), {'type': 'text', 'text': f'{view}, raw px [{x0},{y0},{x1},{y1}] shown at x{f:.2f}'}]

    def point_text(self, lang, text, ff, size, color, fragment=None, stroke=None, name=None, box=None):
        """One line made directly in Capishot (a sign's line never wraps, nor fails to fit): the font as Capishot names
        it (the served fonts' family: PIL's name for a file with several inside, "Anime Ace", was drawn in a fallback
        face), `size` the letter size in raw px; `name`: the layer's name (the base language's text it translates; one
        there of that name is replaced); `box` (raw px): where it goes, the clean under it giving its number when
        none is given. -> (layer id, name)."""
        fam, style = served_font(ff)
        t = P.tree(self.c)
        g = t[f'lang_{lang}']
        if name and P.FRAG.match(name):
            for old in [x for x in g['children'] if x['name'] == name]:
                self.c.run('layer.select', layer=old['id']); self.c.run('layer.delete')
            t = P.tree(self.c); g = t[f'lang_{lang}']
        else:
            wait = self.do.waiting_entries() if getattr(self.do, 'waiting_entries', None) else []
            N = int(fragment or (box and P.clean_spot_n(t, [v * self.s for v in box], wait)) or P.next_n(t, [w.get('name') for w in wait]))
            name = f'fragment_{N}_{P.next_k(t, f"lang_{lang}", N)}'
        self.c.run('layer.select', layer=g['id'])
        lid = self.c.run('type.create', x=0, y=int((size or 40) * self.s), text=text, font=fam, fontStyle=style,
                         size=float(size or 40) * self.s, color=color, align='center', name=name)['layer']
        self.c.run('layer.moveTo', layer=lid, target=g['id'], position='into')
        if stroke:
            self.c.run('layer.select', layer=lid)
            self.c.run('layer.layerStyle.stroke', size=float(stroke.get('size') or 2) * self.s, color=stroke.get('color') or '#ffffff', position='outside', add=True)
        return lid, name

    def reletter(self, lang, a):
        import fontpick
        box = [int(v) for v in a['box']]
        mbox = [int(v) for v in (a.get('measure_box') or box)]
        tilt = float(a['rotate']) if a.get('rotate') is not None else line_tilt(self.raw, box)
        m = sign_font(level(self.raw, mbox, tilt or 0), mbox, a.get('original') or a['text'], a['text'])
        meas = m['measured']
        if a.get('font'):
            ff = _font_file_of(a['font'])
        elif m['fonts']:
            ff = m['fonts'][0]['font_file']
        else:
            raise ValueError('no font of the library has these letters')
        capr = fontpick.cap_ratio(P.font_file(ff))
        wm = word_metrics(self.raw, mbox)
        cap = float(a['letter_height']) if a.get('letter_height') else (meas.get('letter_height') or (wm[0] if wm else None))
        cap_note = ''
        if not a.get('letter_height') and mbox != box and cap:
            # the whole line measured too: a measure_box on a word the panel's edge cuts read its letters short
            try:
                ml = measured_of(level(self.raw, box, tilt or 0), box)[1].get('letter_height')
            except ValueError:
                ml = None
            if ml and ml > 1.25 * cap and ml <= 0.95 * (box[3] - box[1]):
                cap_note = f' Capitals measured {round(cap)} px on measure_box and {round(ml)} px on the whole line: the line\'s taken (letter_height overrides).'
                cap = ml
        size = round(cap / capr, 1) if cap and capr else None
        if wm and not a.get('color') and not meas.get('stroke'):
            # (outlined letters: the measure's fill colour; the word's darkest ink is their outline)
            a = dict(a, color=wm[1])
        x0, y0, x1, y1 = box
        cx, cy, w = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0
        # one line, centred on the original word (a longer translation reaches out as the sign allows)
        rot = float(tilt if tilt is not None else (meas.get('rotate') or 0))
        color = a.get('color') or meas.get('color') or '#000000'
        lid, name = self.point_text(lang, a['text'], ff, size, color, a.get('fragment'), a.get('stroke') or meas.get('stroke'), a.get('name'), box)
        op = {'color': color}
        # laid out level, then set exactly on the original: as wide as it (fit_width), its middle on the original's
        # middle, turned around itself
        inf = self.c.run('type.info', layer=lid) or {}
        b = inf.get('bounds') or [0, 0, 0, 0]
        if a.get('fit_width') and b[2] > b[0]:
            # the original line's length along its own tilt: its upright box is that length's projection plus its
            # letters' height leaned over (box width W = L cos t + h sin t)
            import math
            t_ = math.radians(abs(float(tilt or 0)))
            want = max(0.3 * (x1 - x0), ((x1 - x0) - (cap or 0) * math.sin(t_)) / max(0.5, math.cos(t_))) * self.s
            hs = float(np.clip(want / (b[2] - b[0]) * 100, 60, 160))
            self.c.run('type.setStyle', layer=lid, horizontalScale=round(hs, 1))
            inf = self.c.run('type.info', layer=lid) or {}
            b = inf.get('bounds') or b
        dx, dy = cx * self.s - (b[0] + b[2]) / 2, cy * self.s - (b[1] + b[3]) / 2
        self.c.run('type.edit', layer=lid, move=[dx, dy])
        slant = a.get('slant')
        lean_note = ''
        if slant is None:
            # the raw's lean against the font's, measured alike on the same words (the original's, drawn in the
            # font): their letters' own biases cancel, and the difference is applied (an italic font on an upright
            # sign leaned too much). A lean at the measure's limit (24) is no measure: the whole line's then
            raw_leans = [float(meas['lean'])] if meas.get('lean') is not None else []
            if mbox != box:
                try:
                    ml_ = measured_of(level(self.raw, box, tilt or 0), box)[1].get('lean')
                    if ml_ is not None:
                        raw_leans.append(float(ml_))
                except ValueError:
                    pass
            raw_leans = [v for v in raw_leans if abs(v) < 22]
            words = (a.get('original') or a['text']).upper().replace('\n', ' ')
            from PIL import ImageFont
            gl = fontpick.render(ImageFont.truetype(P.font_file(ff), 100), words)
            fl = fontpick.slant_of(gl > 0) if gl is not None else None
            # (the font drawn clean measures true, an italic up to its limit: only the raw's is doubted)
            if raw_leans and fl is not None:
                rl_ = raw_leans[0]
                diff = rl_ - fl
                if abs(diff) >= 4:
                    slant = float(np.clip(diff, -25, 25))
                    lean_note = f' Leaned {slant:+.0f}° to match the raw (raw {rl_:+.0f}°, the font {fl:+.0f}° on the same words; slant overrides).'
        if slant:
            a = dict(a, slant=slant)
            # the letters leaned more (+) or less (-) than the font draws them, around the line's middle
            import math
            inf = self.c.run('type.info', layer=lid) or {}
            t0 = inf.get('transform') or [1, 0, 0, 1, 0, 0]
            k_ = math.tan(math.radians(float(a['slant'])))
            S = [1, 0, -k_, 1, k_ * cy * self.s, 0]
            self.c.run('type.edit', layer=lid, transform=[S[0] * t0[0] + S[2] * t0[1], S[1] * t0[0] + S[3] * t0[1], S[0] * t0[2] + S[2] * t0[3],
                                                           S[1] * t0[2] + S[3] * t0[3], S[0] * t0[4] + S[2] * t0[5] + S[4], S[1] * t0[4] + S[3] * t0[5] + S[5]])
        if rot:
            inf = self.c.run('type.info', layer=lid) or {}
            self.c.run('type.edit', layer=lid, transform=rotate_about(inf.get('transform') or [1, 0, 0, 1, 0, 0], rot, cx * self.s, cy * self.s))
        note = ''
        if a.get('behind'):
            dens = a.get('density') or behind_density(self.raw, box, [_poly(x) for x in a['behind']]) or 65
            note = ' ' + self.run('fade', {'lang': lang, 'name': name, 'shapes': a['behind'], 'density': dens}) + f' (density {dens}, as the raw shows it)'
        cl = self.clip(lang, name, force=False)
        if cl:
            note += ' ' + cl + '.'
        return (f"lettered {name} in {os.path.basename(ff)}: font size {size} px (capitals {round(cap or 0)} px tall), rotated {rot}, colour {op['color']}, "
                f"centred on the original." + cap_note + lean_note + note + ' (compare to check)')

    def clip(self, lang, name, force=True):
        """The text `name` clipped to its panel (a vector mask), when it reaches out of it (or always, `force`)."""
        lid = P.find(P.tree(self.c), f'lang_{lang}', name)['id']
        b = (self.c.run('type.info', layer=lid) or {}).get('bounds') or []
        if len(b) != 4:
            return 'no bounds'
        cx, cy = (b[0] + b[2]) / 2 / self.s, (b[1] + b[3]) / 2 / self.s
        pn = find_panel(self.raw, cx, cy)
        if not pn:
            return ('no panel border around it: nothing to clip (an edge of the drawing, a screen or a paper, is no panel: '
                    'fade with shapes = the part to hide, density 100)')
        poly = np.array(pn['polygon'], np.float32).reshape(-1, 2)
        out = any(cv2.pointPolygonTest(poly, (float(x) / self.s, float(y) / self.s), False) < 0 for x, y in ((b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3])))
        if not out and not force:
            return ''
        if not out:
            return (f"the text is inside its panel {pn['box']}: nothing to clip (to hide it behind an edge of the drawing, "
                    "fade with shapes = the part to hide, density 100)")
        try:
            self.c.run('layer.vectorMask.delete', layer=lid)
        except Exception:  # noqa: BLE001 (none yet)
            pass
        self.c.run('layer.vectorMask.add', layer=lid, path=panel_path(pn['polygon'], self.s))
        return f"clipped to its panel {pn['box']}"

    def compare(self, view, box):
        x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
        x1, y1 = min(self.W, int(box[2])), min(self.H, int(box[3]))
        if x1 - x0 < 8 or y1 - y0 < 8:
            raise ValueError('the box is empty or outside the page')
        a, b = self.raw[y0:y1, x0:x1], self.view(view)[y0:y1, x0:x1]
        gap = np.full((a.shape[0], 8, 3), 255, np.uint8)
        both, f = _fit(np.hstack([a, gap, b]), 1300)
        return [_img_block(both), {'type': 'text', 'text': f'left: raw, right: our {view}; raw px [{x0},{y0},{x1},{y1}] shown at x{f:.2f}'}]

    def rebreak_to_base(self, a, got):
        """A translation letter_like set smaller than its base text (its base's lines kept, the words shrunk into them)
        broken into lines again on its balloon at the base's size: Fire Punch c007 p181's PT and p187's PT balloon (36 on
        the raw, under 34) came small and touching the outline. Applied when the plan is bigger. -> the size set, or None."""
        import letterfit
        base_ = next((x for x in self.texts(flow.base_lang(self.project)) if x['name'] == a['name']), None)
        it = flow.items_of(self).get(P.fragment_n(a['name']) or -1) or {}
        if not base_ or not got or it.get('sfx') or it.get('kind') != 'balloon' or not base_.get('size') or not got.get('size'):
            return None
        if got['size'] >= REBREAK_BELOW * base_['size']:
            return None
        try:
            ff = _font_file_of(f"{got['font']} {got.get('fontStyle') or ''}".strip())
        except ValueError:
            try:
                ff = _font_file_of(got['font'])
            except ValueError:
                return None
        try:
            p_ = letterfit.best_plan(self, it, a['text'], ff, float(base_['size']))
        except Exception:  # noqa: BLE001 (a plan that fails leaves letter_like's)
            return None
        if not p_ or p_['size'] <= got['size'] + 0.5:
            return None
        size = round(min(float(p_['size']), float(base_['size'])), 1)
        flow.call(self, 'edit_text', {'lang': a['lang'], 'name': a['name'], 'text': p_['text'], 'size': size, 'point': True,
                                      'font': f"{got['font']} {got.get('fontStyle') or ''}".strip(),
                                      **({'hscale': p_['hscale']} if p_.get('hscale') and p_['hscale'] != (got.get('hscale') or 100) else {})}, '')
        return size

    def langs_sheet(self, names=None, items=None, crops=None, views=None):
        """A row per text: the raw and each language cropped at the union of that name's boxes in every language; or a row
        per item (`items`, their texts' names) or per raw px box (`crops`); `views` the columns (raw, clean, es, pt…). One
        picture for what took the Fire Punch testers 2 to 5 zooms a page. -> JSON with image."""
        if items:
            names = [n_ for it_ in items for lg_ in self.langs for n_ in flow.text_names(self, lg_, int(it_))] or ['-']
        boxes = {}
        for k_, b_ in enumerate(crops or []):
            if isinstance(b_, (list, tuple)) and len(b_) == 4:
                boxes[f'crop {k_ + 1}'] = [float(v) for v in b_]
        for lg in self.langs if not crops else []:
            for t in self.texts(lg):
                if t.get('bounds') and (not names or t['name'] in names):
                    b = boxes.setdefault(t['name'], list(t['bounds']))
                    b[:] = [min(b[0], t['bounds'][0]), min(b[1], t['bounds'][1]), max(b[2], t['bounds'][2]), max(b[3], t['bounds'][3])]
        want = [v_ for v_ in (views or ['raw'] + list(self.langs)) if v_ in ('raw', 'clean') or v_ in self.langs]
        # (what `done` would hold the page for, said here, each language's: the Fire Punch testers' agents learnt of a
        # size or a leading only at done's 409, one round late)
        held, warns = {}, []
        try:
            import auto
            for lg in [v_ for v_ in want if v_ in self.langs]:
                rv = auto.review_now(self, auto.Views(self, lg), lg)
                for r in rv.get('items') or []:
                    for p_ in r.get('problems') or []:
                        if p_.get('kind') in SHEET_KINDS and p_.get('severity', 'blocker') == 'blocker':
                            held.setdefault(lg, []).append({'n': r.get('n'), 'kind': p_['kind'], 'measure': str(p_.get('measure'))[:120], 'fix': str(p_.get('fix'))[:200]})
                # (the page's warnings with a place, each a row of its own, large: Fire Punch c007 p177's agent dismissed
                # text_left on items 6 and 7 twice without looking at them)
                for p_ in rv.get('page') or []:
                    m_ = re.search(r'\[(\d+(?:\.\d+)?), (\d+(?:\.\d+)?), (\d+(?:\.\d+)?), (\d+(?:\.\d+)?)\]', str(p_.get('measure') or ''))
                    if p_.get('kind') in SHEET_WARN and m_ and len(warns) < SHEET_WARN_MOST:
                        b_ = [float(v) for v in m_.groups()]
                        if not any(w_['box'] == b_ for w_ in warns):
                            warns.append({'kind': p_['kind'], 'box': b_, 'measure': str(p_.get('measure'))[:160], 'fix': str(p_.get('fix'))[:200]})
        except Exception as e:  # noqa: BLE001 (a sheet without them is still a sheet)
            self.log(f'langs_sheet review: {e}')
        for k_, w_ in enumerate(warns):
            boxes[f"{w_['kind']} {k_ + 1}"] = list(w_['box'])
        if warns and not views and 'clean' not in want:
            want.insert(1, 'clean')
        if not boxes:
            raise ValueError('no texts on this page' + (f' named {names}' if names else ''))
        views = [(v_, self.raw if v_ == 'raw' else self.view(v_)) for v_ in want]
        rows, H_ROW = [], 150
        for nm, b in sorted(boxes.items(), key=lambda kv: (kv[1][1], -kv[1][0])):
            m = 0.15 * max(b[2] - b[0], b[3] - b[1]) + 6
            x0, y0, x1, y1 = max(0, int(b[0] - m)), max(0, int(b[1] - m)), min(self.W, int(b[2] + m)), min(self.H, int(b[3] + m))
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            f = H_ROW / (y1 - y0)
            cells = []
            for lg, im in views:
                c_ = cv2.resize(im[y0:y1, x0:x1], (max(1, int((x1 - x0) * f)), H_ROW), interpolation=cv2.INTER_AREA)
                head = np.full((18, c_.shape[1], 3), 255, np.uint8)
                cv2.putText(head, lg, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
                cells += [np.vstack([head, c_]), np.full((H_ROW + 18, 6, 3), 200, np.uint8)]
            row = np.hstack(cells[:-1])
            lab = np.full((16, row.shape[1], 3), 235, np.uint8)
            cv2.putText(lab, f'{nm}  raw px [{x0},{y0},{x1},{y1}]', (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
            rows.append(np.vstack([lab, row]))
        W_ = max(r.shape[1] for r in rows)
        rows = [np.hstack([r, np.full((r.shape[0], W_ - r.shape[1], 3), 255, np.uint8)]) for r in rows]
        # (one picture, its rows one under the other: the API gives it as image_url; pictures in a list of blocks were lost
        # on the way and the Fire Punch letterer never saw one)
        sheet = np.vstack(rows)
        if sheet.shape[1] > 1600:
            f = 1600 / sheet.shape[1]
            sheet = cv2.resize(sheet, (1600, max(1, int(sheet.shape[0] * f))), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode('.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        import base64
        n_held = sum(len(v_) for v_ in held.values())
        return json.dumps({'said': f"{len(rows)} rows: {' | '.join(v_ for v_, _ in views)} at the same place; image_url is the sheet"
                                   + (f"; {len(warns)} warnings of the page, each a row named by its kind (raw | clean |…): look at each before any dismiss, in `warnings`" if warns else '')
                                   + (f"; {n_held} problems done would hold the page for, in `held` (fix them in one call: fix_all does the sizes, leading and alignment)" if n_held else '; nothing done would hold'),
                           'texts': len(rows), 'image': base64.b64encode(jpg.tobytes()).decode(), **({'held': held} if held else {}),
                           **({'warnings': warns} if warns else {})})

    def polish(self, langs, names=None):
        """Every text of `langs` finished: lines centred and spaced for their size, straight ones placed (the base on its
        raw letters' middle, the others on their base text's), then each language reviewed. -> words."""
        base = flow.base_lang(self.project)
        said = []
        order = [base] + [l for l in langs if l != base] if base in langs else list(langs)
        for lg in order:
            t = P.tree(self.c)
            kids = [x for x in t.get(f'lang_{lg}', {}).get('children', []) if x.get('kind') == 'Type' and (not names or x['name'] in names)]
            straight, spaced = [], 0
            for x in kids:
                inf = self.c.run('type.info', layer=x['id']) or {}
                text = (inf.get('text') or '').replace('\r', '\n')
                tf = inf.get('transform') or [1, 0, 0, 1]
                turned = abs(tf[1]) > 0.02 or abs(tf[2]) > 0.02 or bool(inf.get('warp'))
                lines = [l for l in text.split('\n')]
                st = ((inf.get('runs') or [{}])[0] or {}).get('style') or {}
                if len(lines) > 1 and st.get('size_pt'):
                    column = all(len(l.strip()) <= 2 for l in lines)
                    # (lines too close brought to 1.2 times the size; a spacing already a letterer's, 1.1 to 1.35, kept:
                    # review measures it against the raw's, and polish set 1.2 over a raw's 1.15, the two at odds)
                    have = (st.get('leading_pt') or 0) / st['size_pt']
                    k = 1.05 if column else (1.2 if not 1.1 <= have <= 1.35 else None)
                    style = {'align': 'center', 'startIndent': 0, 'endIndent': 0, 'firstLineIndent': 0}
                    if k is not None:
                        style['leading'] = round(st['size_pt'] * k, 2)
                    self.c.run('type.setStyle', layer=x['id'], range=[0, len(text)], **style)
                    if turned:
                        P.upright_lines(self.c, x['id'], 'center')
                    # (its middle kept where it was: the spacing grows or shrinks the block about it)
                    b0, b1 = inf.get('bounds'), (self.c.run('type.info', layer=x['id']) or {}).get('bounds')
                    if b0 and b1:
                        self.c.run('type.edit', layer=x['id'], move=[(b0[0] + b0[2]) / 2 - (b1[0] + b1[2]) / 2, (b0[1] + b0[3]) / 2 - (b1[1] + b1[3]) / 2])
                    spaced += 1
                if not turned:
                    straight.append(x['name'])
            moved = 0
            if straight and lg == base:
                self.do({'op': 'recenter', 'langs': [lg], 'names': straight, 'min': 0})
                moved = len(straight)
            elif straight:
                bt = {x['name']: x for x in P.tree(self.c).get(f'lang_{base}', {}).get('children', []) if x.get('kind') == 'Type'}
                for x in [x for x in P.tree(self.c).get(f'lang_{lg}', {}).get('children', []) if x['name'] in straight and x['name'] in bt]:
                    b = (self.c.run('type.info', layer=x['id']) or {}).get('bounds')
                    tb = (self.c.run('type.info', layer=bt[x['name']]['id']) or {}).get('bounds')
                    if b and tb:
                        dx, dy = (tb[0] + tb[2]) / 2 - (b[0] + b[2]) / 2, (tb[1] + tb[3]) / 2 - (b[1] + b[3]) / 2
                        if abs(dx) + abs(dy) >= 1:
                            self.c.run('type.edit', layer=x['id'], move=[dx, dy])
                            moved += 1
            said.append(f'{lg}: {spaced} texts spaced and centred, {moved} placed' + ('' if lg == base else f' on their {base} text'))
        return '; '.join(said) + '. Then review each language (review {"lang":…}) to see what is still wrong, with its fix'

    def texts(self, lang):
        # (the same session unchanged answers the same: a block 0 asked it 410 times, a type.info for each text each time,
        # most of Fire Punch c007 p177's 8396 calls to Capishot)
        now = getattr(self.c, 'changes', None)
        memo = self.__dict__.setdefault('_texts', {})
        if now is not None and isinstance(now, int) and memo.get(lang, (None,))[0] == now:
            return copy.deepcopy(memo[lang][1])
        out = self.texts_now(lang)
        if now is not None and isinstance(now, int) and getattr(self.c, 'changes', None) == now:
            memo[lang] = (now, copy.deepcopy(out))
        return out

    def texts_now(self, lang):
        out = []
        fx = P.layer_effects(self.c)
        for k in P.tree(self.c).get(f'lang_{lang}', {}).get('children', []):
            if k.get('kind') != 'Type':
                continue
            nst = sum(1 for e in fx.get(k['id']) or [] if e.get('kind') == 'Stroke')
            inf = self.c.run('type.info', layer=k['id']) or {}
            st = ((inf.get('runs') or [{}])[0] or {}).get('style') or {}
            col = (st.get('color') or {}).get('c') or [0, 0, 0]
            b = inf.get('bounds') or []
            out.append({'name': k['name'], 'text': (inf.get('text') or '').replace('\r', '\n'), 'font': st.get('font_family'),
                        'fontStyle': st.get('font_style') or '', 'size': round((st.get('size_pt') or 0) * (inf.get('pxPerPt') or 1) / self.s, 1),
                        'color': '#%02x%02x%02x' % tuple(int(round(v * 255)) for v in col[:3]), 'bold': bool(st.get('faux_bold')),
                        'hscale': int(round(float(st.get('horizontal_scale') or 1) * 100)),
                        'bounds': [round(v / self.s) for v in b] if len(b) == 4 else None})
            tf = inf.get('transform') or [1, 0, 0, 1, 0, 0]
            ang = round(float(np.degrees(np.arctan2(tf[1], tf[0]))), 1)
            if abs(ang) >= 0.1:
                out[-1]['rotation'] = ang
            if nst:
                out[-1]['outlines'] = nst  # (2: an outline and a halo)
            if out[-1]['bounds']:
                bb_ = out[-1]['bounds']
                out[-1]['center'] = [round((bb_[0] + bb_[2]) / 2), round((bb_[1] + bb_[3]) / 2)]
        return out

    def cleans(self):
        return [{'name': k['name'], 'bounds': [round(k['bounds'][0] / self.s), round(k['bounds'][1] / self.s), round((k['bounds'][0] + k['bounds'][2]) / self.s),
                                               round((k['bounds'][1] + k['bounds'][3]) / self.s)] if k.get('bounds') else None}
                for k in P.tree(self.c).get('clean', {}).get('children', [])]

    def letters_left(self, box):
        """How much of a balloon's lettering is still dark in the clean view: the balloon's inside (the light region
        holding `box`, raw px, its outline left out) in the raw against the clean. -> (share left, px left, the box of
        what is left) or None when no balloon holds the box."""
        g_raw = cv2.cvtColor(self.raw, cv2.COLOR_BGR2GRAY)
        reg = P.region_for_box(g_raw, [int(v) for v in box])
        if reg is None:
            return None
        reg = reg.astype(np.uint8)
        filled = reg.copy()
        cs, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(filled, cs, -1, 1, -1)
        inside = cv2.erode(filled, np.ones((7, 7), np.uint8)) > 0
        before = int(((g_raw < 110) & inside).sum())
        ys, xs = np.nonzero(inside)
        if not len(ys):
            return 0.0, 0, box
        X0, Y0, X1, Y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        g_cl = cv2.cvtColor(self.view_box('clean', (X0, Y0, X1, Y1)), cv2.COLOR_BGR2GRAY)
        rest = (g_cl < 110) & inside[Y0:Y1, X0:X1]
        n = int(rest.sum())
        if not before:
            return 0.0, n, box
        ys, xs = np.nonzero(rest)
        rb = [int(xs.min()) + X0 - 4, int(ys.min()) + Y0 - 4, int(xs.max()) + X0 + 5, int(ys.max()) + Y0 + 5] if n else box
        return n / before, n, rb

    def clean_said(self, b_l, b_w, verb, op=None):
        """What a clean made, from the clean layers and the waiting names before it: the layers filled now, and the
        parts that wait for Manga LaMa (an agent saw only "erased", and found the queue later in `page`); and the AI
        masks it proposed instead of running Manga LaMa (`op`'s `proposed`)."""
        new_l = [k['name'] for k in P.tree(self.c).get('clean', {}).get('children', []) if k['id'] not in b_l]
        new_w = sorted(self.waiting() - b_w)
        self.proposed = list((op or {}).get('proposed') or [])
        ids = [] if (op or {}).get('approve') else self.proposed
        if ids:
            first = f'{verb}: ' + ', '.join(f'clean/{x} (done now, no AI)' for x in new_l) + '. ' if new_l else ''
            kept = f'clean/{op["kept"]} stays on the page until that mask lands. ' if (op or {}).get('kept') else ''
            return (f'{first}{kept}Manga LaMa NOT run: the part it needs is proposed as AI mask {", ".join(ids)}. Check it: ai_mask '
                    f'{{"mask": "{ids[0]}"}} shows it in red over the raw and the clean view (fix it with strokes or shapes, mode add or '
                    f'subtract); then ai_remove {{"mask": "{ids[0]}"}} queues it for a GPU worker of the team')
        if not new_l and not new_w:
            # (a fill that found nothing to fill, e.g. white letters on black for a white ground) said, not "cleaned"
            return "nothing changed: the zone had nothing this method cleans (white letters on black: try method ai, or a tighter zone)"
        out = f'{verb}: ' + ', '.join([f'clean/{x} (done now)' for x in new_l] + [f'{x} (waits for Manga LaMa on a GPU worker, a PC or a browser: the raw shows there until then)' for x in new_w])
        out += ' (look or compare to check)'
        if new_w and getattr(self.do, 'gpu_workers', None) == 0:
            out += ('. NOBODY CAN REDRAW IT NOW: no GPU worker is connected. Tell the person to open the Capikoma app on a PC with its GPU '
                    "worker on (Configuración, PCs con GPU), and pause the Manga LaMa work until they say to go "
                    'on (the parts that need no GPU you may keep doing)')
        return out

    def waiting(self):
        if getattr(self.do, 'waiting', None):
            return set(self.do.waiting())
        try:
            return {x['name'] for x in json.load(open(P.pending_path(self.project, self.ch, self.pg), encoding='utf-8'))}
        except Exception:  # noqa: BLE001 (none waiting)
            return set()

    @staticmethod
    def face_said(asked, got):
        """Whether the face asked for (a family and face, "CC Wild Words Int Bold Italic", or a font file) is the one the
        text is set in, as Capishot has it: ' Face: …' (applied) or what it is instead; '' for a bare family."""
        want = P.library_face(asked) if asked else None
        if not want or not got:
            return ''
        fam, sty = got.get('font') or '', got.get('fontStyle') or ''
        if fam == want[0] and sty.lower() == (want[1] or '').lower():
            return f' Face: {fam} {sty} (applied).'
        return (f" CHECK face: asked {want[0]} {want[1]}, the text is set in {fam} {sty or '(no face)'}: give the family and the face "
                f"exactly as find_fonts and the library name them, or its font file")

    def fonts(self, query=''):
        return find_fonts(self.project, query)

    def detect_letter_height(self, box):
        """The letter height detect measured on the raw for the lettering inside a raw-px box (its cache of this raw;
        detect never runs here): the item whose letters lie most inside the box; None."""
        items = P.detect_cached_items(self.project, self.ch, self.pg)
        if items is None:
            return None
        best = max(((layout.part_in(it['text_box'], box), it) for it in items if (it.get('hint') or {}).get('letter_height')
                    and not it['hint'].get('vertical')), key=lambda x: x[0], default=(0, None))
        return best[1]['hint']['letter_height'] if best[0] >= 0.5 else None

    def match_font(self, box, text, new_text=''):
        return match_font(self.project, self.ch, self.pg, self.raw, box, new_text)

    def run(self, name, a):
        """One tool call -> its result content (text or image blocks); a text placed or changed is checked against its
        balloon (an agent's look missed letters over the outline)."""
        before = {x['name'] for x in self.texts(a['lang'])} if name == 'add_text' and a.get('lang') in self.langs else None
        out = self._run(name, a)
        if name in P.CLEAN_TOOLS:
            self._clean_view = None
        if name in ('add_text', 'edit_text', 'center_in_balloon', 'translate_text', 'reletter') and isinstance(out, str):
            lang = a.get('lang')
            names = [x['name'] for x in self.texts(lang) if x['name'] not in before] if before is not None else [a.get('name')]
            for n in [n for n in names if n]:
                # lines on top of each other are never left (fixed here, said); then what a letterer checks
                out += self.unoverlap(lang, n) + self.lettering_notes(lang, n, clipped=name == 'reletter')
                # (a free text is on the art by its maker's word: no balloon to keep inside)
                if not (name == 'add_text' and a.get('free')):
                    out += self.fit_note(lang, n)
        return out

    def face_path(self, family, style):
        """The library's font file of a family and face (fuentes/manifest.txt), else the family's first; None."""
        try:
            rows = [[x.strip() for x in ln.split('|')] for ln in open(os.path.join(os.environ.get('MANGAS_DIR', P.ROOT), 'fuentes', 'manifest.txt'), encoding='utf-8')
                    if ln.strip() and not ln.lstrip().startswith('#')]
        except OSError:
            rows = []
        rel = next((r[2] for r in rows if len(r) >= 3 and r[0] == family and (r[1] or 'Regular').lower() == (style or 'Regular').lower()), None)
        if rel and rel.startswith('fonts/'):
            return P.font_file('D:/biblioteca/fuentes/' + rel[len('fonts/'):])
        got = next((p_ for f_, p_ in P.font_index() if f_ == family), None)
        return P.font_file(got) if got else None

    def unoverlap(self, lang, name, outline=0.0):
        """Text `name`'s lines kept off each other: each line's real ink (its accented capitals, a ¡ or a Q below the
        line, measured in its font, and its `outline`, document px, on both) against the next one's at the line
        pitch it has; lines that touch get the leading that keeps them a little apart, centred where the text was.
        -> '' or what was done (raw px)."""
        try:
            lid = P.find(P.tree(self.c), f'lang_{lang}', name)['id']
        except SystemExit:
            return ''
        inf = self.c.run('type.info', layer=lid) or {}
        lines, text = inf.get('lines') or [], inf.get('text') or ''
        st = ((inf.get('runs') or [{}])[0] or {}).get('style') or {}
        if len(lines) < 2 or not st.get('size_pt'):
            return ''
        ff = self.face_path(st.get('font_family'), st.get('font_style'))
        if not ff or not os.path.exists(ff):
            return ''
        from PIL import ImageFont
        ppt = inf.get('pxPerPt') or 1.0
        px = float(st['size_pt']) * ppt
        try:
            font = ImageFont.truetype(ff, max(4, int(round(px))))
        except OSError:
            return ''
        k = px / max(4, int(round(px))) * float(st.get('vertical_scale') or 1)
        hs = float(st.get('horizontal_scale') or 1)
        kx = px / max(4, int(round(px))) * (hs / 100 if hs > 3 else hs)
        # (a tenth of the size clear: at 6% an accent nearly touched the line above, "cramped"; outlined letters' fills
        # an outline apart: two lines' outlines meet as the raw's do, SBR's yellow shouts; counted twice, their lines
        # stood far apart)
        gap = 0.1 * px + float(outline)
        ink = [glyph_columns(font, text[ln['start']:ln['end']].replace('\r', '').replace('\n', ''), float(ln.get('x0') or 0), k, kx, gap / 2)
               for ln in lines]
        worst, need = 0.0, 0.0
        for i in range(len(lines) - 1):
            a_, b_ = ink[i], ink[i + 1]
            # (only where a letter stands over another: a comma ending a line and an accent starting the next are far
            # apart; the lines' whole extents set New Wild Words' accented lines 1.6 capitals apart, the raw's 1.17)
            both = [x for x in a_ if x in b_]
            if not both:
                continue
            pitch = float(lines[i + 1]['baseline']) - float(lines[i]['baseline'])
            want = max(a_[x][1] - b_[x][0] for x in both) + gap
            if pitch > 0 and want > pitch:
                worst, need = max(worst, want - pitch), max(need, want / pitch)
        if not need:
            return ''
        lead = st.get('leading_pt') or (float(lines[1]['baseline']) - float(lines[0]['baseline'])) / ppt
        new = round(float(lead) * need + 0.5, 2)
        b0 = inf.get('bounds')
        self.c.run('type.setStyle', layer=lid, leading=new)
        P.upright_lines(self.c, lid)
        b1 = (self.c.run('type.info', layer=lid) or {}).get('bounds')
        if b0 and b1:
            self.c.run('type.edit', layer=lid, move=[(b0[0] + b0[2] - b1[0] - b1[2]) / 2, (b0[1] + b0[3] - b1[1] - b1[3]) / 2])
        over = max(0.0, worst - gap)
        said = f'overlapped by {round(over / self.s, 1)} raw px' if over > 0.5 * self.s else 'touched'
        return (f' Fixed {name}: its lines {said} (leading too tight for its accents and marks): leading '
                f'{round(new / float(st["size_pt"]), 2)} of the size now, a tenth of it clear between lines, centred where it was.')

    def lettering_notes(self, lang, name, clipped=False):
        """What a letterer checks on text `name` besides its balloon: its lines out of the panel (the border, not only
        a balloon's outline), a Spanish question or exclamation without its
        opening mark. -> '' or CHECK lines."""
        t = next((x for x in self.texts(lang) if x['name'] == name), None)
        if not t or not t.get('bounds'):
            return ''
        out = ''
        if lang == 'es':
            miss = opening_marks(t.get('text') or '')
            if miss:
                out += (f" CHECK {name}: Spanish opens what it asks or shouts: {' and '.join(miss)} missing ({t['text']!r}): "
                        "edit_text text with them (¿…?, ¡…!, ¡¿…?!).")
        lr = None
        lay = next((x for x in P.tree(self.c).get(f'lang_{lang}', {}).get('children', []) if x['name'] == name), None)
        if lay and not clipped and not lay.get('vector_mask'):
            inf = self.c.run('type.info', layer=lay['id']) or {}
            # (each line's own corners, turned with the text: the box around a turned line reached 35 px past a
            # border the SFX's letters did not cross)
            lr = [[(x / self.s, y / self.s) for x, y in q] for q in line_corners(inf)]
            b = t['bounds']
            pn = find_panel(self.raw, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2) if lr else None
            if pn:
                poly = panel_outline(pn['polygon'])
                far, sides = 0.0, set()
                px0, py0, px1, py1 = pn['box']
                for q in lr:
                    for x, y in q:
                        d = -cv2.pointPolygonTest(poly, (float(x), float(y)), True)
                        if d > 2:
                            far = max(far, d)
                            sides.add('right' if x >= (px0 + px1) / 2 else 'left')
                # (as far out as the raw's own letters is like the raw: a raw lettered up to the border is followed)
                it = self.item_of(name)
                if far and it:
                    rx0, ry0, rx1, ry1 = it['text_box']
                    raw_far = max(-cv2.pointPolygonTest(poly, (float(x), float(y)), True) for x, y in ((rx0, ry0), (rx1, ry0), (rx0, ry1), (rx1, ry1)))
                    if far <= raw_far + 3:
                        far = 0.0
                if far:
                    out += (f" CHECK {name}: crosses the panel's border ({', '.join(sorted(sides))}) by {round(far)} raw px (panel {pn['box']}): "
                            "move it inside (edit_text dx), make it smaller or break it into more lines; clip_to_panel only where "
                            "the raw's own lettering runs under the border.")
        # (letters against the raw's height: review's one measure (its size problem, of_raw), not a second one here:
        # CMP2's CHECK read SPLASH's raw 70 px from detect's hint where review measured 50.5)
        return out

    def angle_note(self, lang, name):
        """A sound effect or art lettering at another angle than the raw's letters (when they are sure, as
        letter_items sets it): '' or a CHECK saying the raw's (an agent turned "Clac" from the raw's 16 to 8 by eye)."""
        it = self.item_of(name)
        if not it or (it['kind'] == 'balloon' and not it.get('sfx')):
            return ''
        try:
            lid = P.find(P.tree(self.c), f'lang_{lang}', name)['id']
            now = text_angle(self.c.run('type.info', layer=lid) or {})
            import sfxfit
            m = sfxfit.raw_angle(self.raw, it['text_box'])
        except (SystemExit, Exception):  # noqa: BLE001 (no such layer, letters too few)
            return ''
        if not m or not m['sure'] or abs(now - m['angle']) <= ANGLE_OFF:
            return ''
        return (f" CHECK {name}: at {round(now, 1)} degrees, the raw's letters at {m['angle']} (their estimates "
                f"{', '.join(str(v) for v in m['estimates'])}): edit_text angle {m['angle']} letters it like the raw; "
                "if it hits something, move it (dx/dy) or make it smaller, keeping the angle.")

    def item_of(self, name):
        """detect's item of a text layer (`fragment_n_K`: item n), when detect has run on this raw (never run here;
        its cache holds the items unnumbered: flow.items_of numbers them), or None."""
        n = P.fragment_n(name)
        if n is None:
            return None
        if '_det_ok' not in self.__dict__:
            self._det_ok = P.detect_cached_items(self.project, self.ch, self.pg) is not None
        return flow.items_of(self).get(n) if self._det_ok else None

    def raw_edge(self, name):
        """How far the raw's letters of a text's item are from the page's edge (raw px), or None: a CHECK that asks
        for more room than the raw's own lettering has is a false alarm (the raw's "RIGHT" 2 px from it)."""
        it = self.item_of(name)
        if not it:
            return None
        x0, y0, x1, y1 = it['text_box']
        return int(min(x0, y0, self.W - x1, self.H - y1))

    def balloon_ink(self, lang, name, item=None):
        """Text `name`'s letters (drawn now: its view against the clean) and the closed balloon they sit in on the raw:
        {bounds, edge (px to the page's edge), filled (the balloon, holes filled), inside (it less its outline), ink,
        at (the ink's corner)} or None (no such text, on the art, an open balloon, no letters drawn). `item`: its
        detect item, when it is lettering detect put on the art: its balloon is found from the raw's letters."""
        t = next((x for x in self.texts(lang) if x['name'] == name), None)
        if not t or not t.get('bounds'):
            return None
        x0, y0, x1, y1 = [int(v) for v in t['bounds']]
        got = {'bounds': (x0, y0, x1, y1), 'edge': min(x0, y0, self.W - x1, self.H - y1)}
        if got['edge'] < 14:
            return got
        g_raw = cv2.cvtColor(self.raw, cv2.COLOR_BGR2GRAY)
        # (kept to the item's own balloon: one whose outline is broken at its tail leaks into the panel's white)
        # (the cache's items, unnumbered: no balloon_box found by n, as letter_items and review have been tuned
        # with; item_of's balloon_box moved a balloon cut by the page's edge 13 px off review's middle)
        if '_det_items' not in self.__dict__:
            self._det_items = P.detect_cached_items(self.project, self.ch, self.pg) or []
        it = next((x for x in self._det_items if x.get('n') == P.fragment_n(name)), None)
        # (lettering detect put on the art, in a balloon the page cuts: found from the raw's letters, as its room
        # is: the text's own bounds may straddle the outline it crosses)
        seed = [int(v) for v in item['text_box']] if item and item.get('kind') != 'balloon' else [x0, y0, x1, y1]
        reg = P.own_region(g_raw, seed, (it or {}).get('balloon_box'))
        if reg is None or reg.mean() > 0.06:
            return None  # (on the art, or an open balloon: no outline to keep inside)
        reg = reg.astype(np.uint8)
        filled = reg.copy()
        cs, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(filled, cs, -1, 1, -1)
        inside = cv2.erode(filled, np.ones((9, 9), np.uint8)) > 0
        if not inside[max(0, y0):y1, max(0, x0):x1].any():
            return None
        ground = self.ground_gray()
        X0, Y0, X1, Y1 = max(0, x0 - 4), max(0, y0 - 4), min(self.W, x1 + 4), min(self.H, y1 + 4)
        lv = cv2.cvtColor(self.type_box(lang, (X0, Y0, X1, Y1)), cv2.COLOR_BGR2GRAY)
        ink = np.abs(lv.astype(np.int16) - ground[Y0:Y1, X0:X1]) > 40
        if ink.sum() < 20:
            return None
        if not self.holds(filled, ink, (X0, Y0), (x0, y0, x1, y1)):
            return None
        return {**got, 'filled': filled, 'inside': inside, 'ink': ink, 'at': (X0, Y0)}

    @staticmethod
    def holds(filled, ink, at, bounds):
        """Whether the closed region `filled` (page mask, holes filled) holds a text whose letters are `ink` (a crop
        at `at`) in `bounds`: most of its letters inside it, and it bigger than the text (a free text on the art over
        a light patch, a SFX letter's white, read "100% of its letters cross the balloon's outline")."""
        X0, Y0 = at
        x0, y0, x1, y1 = bounds
        inner = filled[Y0:Y0 + ink.shape[0], X0:X0 + ink.shape[1]][ink[:filled.shape[0] - Y0, :filled.shape[1] - X0]]
        return bool(inner.size) and inner.mean() >= 0.5 and filled.sum() >= 1.2 * (x1 - x0) * (y1 - y0)

    @staticmethod
    def off_centre(filled, ink, at):
        """How far letters sit from their balloon's middle, as a letterer centres a text: the space between them and
        the outline above against below (in their middle column), left against right (in their middle row).
        -> (dx, dy, column span, row span): the move (raw px) that centres them; a span None when the middle is
        outside the balloon."""
        H, W = filled.shape
        ys_, xs_ = np.nonzero(ink)
        tx0, tx1, ty0, ty1 = xs_.min() + at[0], xs_.max() + at[0], ys_.min() + at[1], ys_.max() + at[1]
        tcx, tcy = min(int((tx0 + tx1) / 2), W - 1), min(int((ty0 + ty1) / 2), H - 1)

        def run_at(line, i):  # the stretch of the balloon's inside through `i` along a row or column
            if not line[i]:
                return None
            a_, b_ = i, i
            while a_ > 0 and line[a_ - 1]: a_ -= 1
            while b_ < len(line) - 1 and line[b_ + 1]: b_ += 1
            return a_, b_
        cv_, rv_ = run_at(filled[:, tcx] > 0, tcy), run_at(filled[tcy] > 0, tcx)
        dy_ = round(((cv_[1] - ty1) - (ty0 - cv_[0])) / 2) if cv_ else 0
        dx_ = round(((rv_[1] - tx1) - (tx0 - rv_[0])) / 2) if rv_ else 0
        # (the tightest room on each side, row by row and column by column, not only the middle ones: in a balloon
        # that narrows, a line near its top touched the outline while the middle row looked centred, Fire Punch c010
        # p030's «PUEDES MORIR…» and p033's «¡POR FAVOR, AYÚDENME!»)
        gl, gr, gt, gb = [], [], [], []
        for y in np.unique(ys_):
            row = xs_[ys_ == y] + at[0]; yy = y + at[1]
            if not (0 <= yy < H):
                continue
            r_ = run_at(filled[yy] > 0, min(W - 1, int((row.min() + row.max()) / 2)))
            if r_:
                gl.append(row.min() - r_[0]); gr.append(r_[1] - row.max())
        for x in np.unique(xs_):
            col = ys_[xs_ == x] + at[1]; xx = x + at[0]
            if not (0 <= xx < W):
                continue
            c_ = run_at(filled[:, xx] > 0, min(H - 1, int((col.min() + col.max()) / 2)))
            if c_:
                gt.append(col.min() - c_[0]); gb.append(c_[1] - col.max())
        if rv_ and gl and gr:
            dx_ = round((min(gr) - min(gl)) / 2)
        if cv_ and gt and gb:
            dy_ = round((min(gb) - min(gt)) / 2)
        return dx_, dy_, cv_, rv_

    def centre_by_margins(self, lang, name, lid, rounds=3):
        """Text `name` moved to its closed balloon's middle by off_centre (what fit_note checks), measured again after
        each move (a round balloon's span changes with the column): -> (dx, dy) raw px moved, or None (no closed
        balloon around its letters)."""
        mx = my = 0
        for _ in range(rounds):
            b = self.balloon_ink(lang, name)
            if not b or b['edge'] < 14:
                break
            dx, dy, cv_, rv_ = self.off_centre(b['filled'], b['ink'], b['at'])
            if not cv_ and not rv_:
                break
            dx, dy = (dx if rv_ else 0), (dy if cv_ else 0)
            if abs(dx) <= 1 and abs(dy) <= 1:
                return mx, my
            self.c.run('type.edit', layer=lid, move=[dx * self.s, dy * self.s])
            mx, my = mx + dx, my + dy
        return (mx, my) if mx or my else None

    def fit_note(self, lang, name):
        """Whether text `name`'s letters stay inside the balloon it sits in (its outline left a few px clear): '' or
        what crosses it, where and by how much, and what to do."""
        b = self.balloon_ink(lang, name)
        if not b:
            return ''
        edge = b['edge']
        import letterfit
        it = letterfit.item_of(self, name)
        short = letterfit.edge_short(b['bounds'], self.W, self.H, letterfit.edge_room(self, it) if it else (14,) * 4)
        if short:
            # (an open balloon cut by the page's edge: its letters must keep clear of the edge and its outline)
            edge, lim = short[:2]
            return (f" CHECK {name}: {max(0, edge)} raw px from the page's edge: move it inward (edit_text dx/dy) or make it smaller; "
                    f"a balloon cut by the page keeps its letters inside, {lim} px at least, as near as the raw's.")
        # (on the raw's letters' middle when the raw has letters there, as letter_items and review: flow.centre_ref)
        by_raw = bool(it) and flow.centre_ref(self.raw, it) is not None
        raw_off = letterfit.off_raw(self, it, name, b) if by_raw else None
        raw_off = raw_off and f" CHECK {raw_off[1]}: edit_text dx {raw_off[2][0]}, dy {raw_off[2][1]} (or center_in_balloon) puts it there."
        if edge < 14:
            return raw_off or ''
        x0, y0, x1, y1 = b['bounds']
        ink, (X0, Y0) = b['ink'], b['at']
        out = ink & ~b['inside'][Y0:Y0 + ink.shape[0], X0:X0 + ink.shape[1]]
        # off-centre: the space between the text and the outline above against below it, left against right
        dx_, dy_, cv_, rv_ = self.off_centre(b['filled'], ink, b['at'])
        off = raw_off or ''
        if not by_raw and ((cv_ and abs(dy_) > max(10, 0.04 * (cv_[1] - cv_[0]))) or (rv_ and abs(dx_) > max(10, 0.04 * (rv_[1] - rv_[0])))):
            off = (f" CHECK {name}: off the balloon's middle (more space on one side): edit_text dx {dx_}, dy {dy_} centres it "
                   f"(or center_in_balloon balloon_middle), unless the raw's lettering sits off-centre there.")
        if not letterfit.crosses(b):
            return off  # (a touch by the letters' antialias is no crossing)
        ys, xs = np.nonzero(out)
        cx, cy = (x0 + x1) / 2 - X0, (y0 + y1) / 2 - Y0
        sides = []
        if xs.min() < cx - 0.25 * (x1 - x0): sides.append('left')
        if xs.max() > cx + 0.25 * (x1 - x0): sides.append('right')
        if ys.min() < cy - 0.25 * (y1 - y0): sides.append('top')
        if ys.max() > cy + 0.25 * (y1 - y0): sides.append('bottom')
        return (f" CHECK {name}: {round(out.sum() / ink.sum() * 100)}% of its letters cross the balloon's outline ({', '.join(sides) or 'edge'}; "
                f"raw px {[int(xs.min() + X0), int(ys.min() + Y0), int(xs.max() + X0), int(ys.max() + Y0)]}): move it the other way (edit_text dx/dy), "
                f"make it smaller (size) or break it into more lines (text with \\n, point), then look.") + off

    def _run(self, name, a):
        lang = a.get('lang')
        if lang is not None and lang not in self.langs:
            raise ValueError(f'lang must be one of {self.langs}')
        if name == 'look':
            return self.look(a['view'], a.get('box'))
        if name == 'list_texts':
            import textform
            return json.dumps(textform.with_corners(self.c, self.texts(lang), self.s, lang), ensure_ascii=False)
        if name == 'list_cleans':
            return json.dumps(self.cleans(), ensure_ascii=False)
        if name == 'find_fonts':
            return json.dumps(self.fonts(a.get('query', '')), ensure_ascii=False)
        if name == 'edit_text':
            op = edit_op(lang, a)
            # (its middle kept: a new size, leading or words grew the block down and right from its top left, out of its
            # balloon and off centre, the owner's ask «ancla = centro»; `center` (raw px) puts that middle there)
            mid0 = None
            if not any(a.get(k) is not None for k in ('dx', 'dy', 'x', 'y', 'move', 'box')):
                b0_ = next((x.get('bounds') for x in self.texts(lang) if x['name'] == a.get('name')), None)
                mid0 = [(b0_[0] + b0_[2]) / 2, (b0_[1] + b0_[3]) / 2] if b0_ else None
            if isinstance(a.get('center'), list) and len(a['center']) == 2:
                mid0 = [float(v) for v in a['center']]
            op.pop('center', None)
            if len(op) > 3:
                self.do(op)
            if mid0 is not None:
                b1_ = next((x.get('bounds') for x in self.texts(lang) if x['name'] == a.get('name')), None)
                if b1_:
                    d_ = [mid0[0] - (b1_[0] + b1_[2]) / 2, mid0[1] - (b1_[1] + b1_[3]) / 2]
                    if abs(d_[0]) > 0.5 or abs(d_[1]) > 0.5:
                        lid_ = P.find(P.tree(self.c), f'lang_{lang}', a['name'])['id']
                        self.c.run('type.edit', layer=lid_, move=[d_[0] * self.s, d_[1] * self.s])
            if a.get('rotate') or a.get('angle') is not None:
                lid = P.find(P.tree(self.c), f'lang_{lang}', a['name'])['id']
                inf = self.c.run('type.info', layer=lid) or {}
                b = inf.get('bounds') or [0, 0, 0, 0]
                tf = inf.get('transform') or [1, 0, 0, 1, 0, 0]
                # (angle: to that angle from the one it has; rotate: by that much)
                turn = float(a['angle']) - float(np.degrees(np.arctan2(tf[1], tf[0]))) if a.get('angle') is not None else float(a['rotate'])
                self.c.run('type.edit', layer=lid, transform=rotate_about(tf, turn, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
            if a.get('align'):
                # (lines set left in a balloon, centred again where the block was: Fire Punch c007 p166, p170)
                lid = P.find(P.tree(self.c), f'lang_{lang}', a['name'])['id']
                inf0 = self.c.run('type.info', layer=lid) or {}
                b0 = inf0.get('bounds')
                self.c.run('type.setStyle', layer=lid, range=[0, len(inf0.get('text') or '')], align=str(a['align']), startIndent=0, endIndent=0, firstLineIndent=0)
                b1 = (self.c.run('type.info', layer=lid) or {}).get('bounds')
                if b0 and b1:
                    self.c.run('type.edit', layer=lid, move=[(b0[0] + b0[2]) / 2 - (b1[0] + b1[2]) / 2, (b0[1] + b0[3]) / 2 - (b1[1] + b1[3]) / 2])
            if a.get('marked'):
                # (a word set apart as the raw's: Fire Punch c007 p167's «REAL» in italics came out upright)
                mk = a['marked']
                lid = P.find(P.tree(self.c), f'lang_{lang}', a['name'])['id']
                now_ = ((self.c.run('type.info', layer=lid) or {}).get('text') or '')
                italic_ = mk.get('italic') if mk.get('italic') is not None else not mk.get('bold')
                miss = flow.mark_words(self, lang, a['name'], [{'words': str(w_), 'bold': bool(mk.get('bold')), 'italic': bool(italic_)} for w_ in mk.get('words') or []])
                if miss:
                    raise ValueError(f"marked: not set: {'; '.join(str(x) for x in miss)} (the words as they are written in «{now_}»)")
            got = next((x for x in self.texts(lang) if x['name'] == a['name']), {})
            return ('done: ' + json.dumps(got, ensure_ascii=False) + (self.face_said(a['font'], got) if a.get('font') else '') + self.angle_note(lang, a['name'])
                    + glyphs_said(got.get('font') or a.get('font') or '', got.get('text') or a.get('text') or ''))
        if name == 'add_text':
            before = {x['name'] for x in self.texts(lang)}
            op = {'op': 'add_text', 'group': f'lang_{lang}', **{k: v for k, v in a.items() if k != 'font'}}
            if a.get('font') and not a.get('font_file'):
                op['font_file'] = _font_file_of(a['font'])
            if op.get('font_file') and not os.path.exists(P.font_file(op['font_file'])):
                op['font_file'] = _font_file_of(op['font_file'])
            if isinstance(op.get('color'), str):
                op['color'] = _rgb(op['color'])
            # the raw's letter height known (given, from detect's hint or match_font, else detect's hint of the item
            # under the box): the size its capitals are that tall in this font, kept unless it does not fit (left to
            # itself the layout went to 24-30 where the raw's lettering is 31-36)
            lh, said = op.pop('letter_height', None), ''
            src = 'your letter_height'
            if not lh and not a.get('size'):
                lh, src = self.detect_letter_height(a['box']), "detect's hint for the lettering there"
            aim = None
            if lh and not a.get('size'):
                import fontpick
                ff = op.get('font_file') or P.font_roles(self.project).get(a.get('role') or 'dialogue') or P.font_roles(self.project)['dialogue']
                capr = fontpick.cap_ratio(P.font_file(ff))
                aim = round(float(lh) / capr, 1)
                op.update(size=aim, lock=True)
                said = f" Aimed at size {aim} (letter height {round(float(lh), 1)} raw px, {src}, over this font's capitals, {capr:.2f} of its size)"
            # (past Capishot's size limit at this page's scale: made at the limit and scaled up after, the Fire Punch
            # letterer's 330 raw px sound at 4x failed «size must be between 0.1 and 1296 pt»)
            over = None
            if op.get('size') and float(op['size']) * self.s > P.PT_MAX:
                over = float(op['size']) * self.s / P.PT_MAX
                op['size'] = round(P.PT_MAX / self.s, 2)
            try:
                try:
                    self.do(op)
                except BaseException as e:  # noqa: BLE001
                    if aim is None or isinstance(e, KeyboardInterrupt) or 'does not fit' not in str(e):
                        raise
                    # (not at that size: smaller, as the layout fits it)
                    op.pop('lock', None)
                    self.do(op)
            except BaseException as e:  # noqa: BLE001
                if isinstance(e, KeyboardInterrupt) or 'does not fit' not in str(e):
                    raise
                if not op.get('font_file'):
                    raise ValueError(f"{e}: without lock it takes the biggest size that fits; or give a bigger box (the balloon's whole inside)") from None
                # (a loose word the layout won't place, a sign's: one line in the middle of its box, as asked)
                x0, y0, x1, y1 = [float(v) for v in a['box']]
                col = a.get('color') or '#000000'
                lid, nm = self.point_text(lang, a['text'], op['font_file'], a.get('size') or (y1 - y0) * 0.7, col, a.get('fragment'), a.get('stroke'), box=a['box'])
                b = (self.c.run('type.info', layer=lid) or {}).get('bounds') or [0, 0, 0, 0]
                self.c.run('type.edit', layer=lid, move=[(x0 + x1) / 2 * self.s - (b[0] + b[2]) / 2, (y0 + y1) / 2 * self.s - (b[1] + b[3]) / 2])
                if a.get('rotate'):
                    inf = self.c.run('type.info', layer=lid) or {}
                    self.c.run('type.edit', layer=lid, transform=rotate_about(inf.get('transform') or [1, 0, 0, 1, 0, 0], float(a['rotate']), (x0 + x1) / 2 * self.s, (y0 + y1) / 2 * self.s))
            new = [x for x in self.texts(lang) if x['name'] not in before]
            if over and len(new) == 1:
                lid = P.find(P.tree(self.c), f'lang_{lang}', new[0]['name'])['id']
                inf = self.c.run('type.info', layer=lid) or {}
                t0 = inf.get('transform') or [1, 0, 0, 1, 0, 0]
                bx = inf.get('bounds') or [v * self.s for v in a['box']]
                cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
                self.c.run('type.edit', layer=lid, transform=[t0[0] * over, t0[1] * over, t0[2] * over, t0[3] * over,
                                                               cx + (t0[4] - cx) * over, cy + (t0[5] - cy) * over])
                said += f" Made at Capishot's biggest size ({P.PT_MAX} pt at this page's scale) and scaled {over:.2f}x up to the size asked."
                new = [x for x in self.texts(lang) if x['name'] not in before]
            b0 = [float(v) for v in a['box']]
            lines_ = a['text'].split('\n')
            # (the box laid out the words joined: a narrow box for a stacked SFX gave 5 px letters) the size its lines
            # fill the box with
            est = min((b0[3] - b0[1]) / (len(lines_) * 1.2), (b0[2] - b0[0]) / max(1, max(len(x) for x in lines_) * 0.62))
            small = not a.get('size') and not aim and (new[0].get('size') or 0) < 0.7 * est if len(new) == 1 else False
            if '\n' in a['text'] and len(new) == 1 and (new[0]['text'].strip() != a['text'].strip() or small):
                # the lines as written (a stacked SFX "Z\nU\nU\nP", a caption broken by hand): point text, centred
                # in the box; its width had broken them again
                op_ = {'op': 'text', 'group': f'lang_{lang}', 'name': new[0]['name'], 'text': a['text'], 'point': True}
                if small:
                    op_['size'] = round(est, 1)
                self.do(op_)
                got = next((x for x in self.texts(lang) if x['name'] == new[0]['name']), None)
                if got and got.get('bounds') and got.get('size'):
                    # (written lines wider or taller than the box: smaller, to fit it; a line of 385 px went into a
                    # balloon of 187)
                    gb = got['bounds']
                    k = min((b0[2] - b0[0]) / max(1, gb[2] - gb[0]), (b0[3] - b0[1]) / max(1, gb[3] - gb[1]))
                    if k < 0.95:
                        self.do({'op': 'text', 'group': f'lang_{lang}', 'name': new[0]['name'], 'size': round(got['size'] * k, 1)})
                got = next((x for x in self.texts(lang) if x['name'] == new[0]['name']), None)
                if got and b0 and got.get('bounds'):
                    b1 = got['bounds']
                    lid = P.find(P.tree(self.c), f'lang_{lang}', new[0]['name'])['id']
                    self.c.run('type.edit', layer=lid, move=[((b0[0] + b0[2]) - (b1[0] + b1[2])) / 2 * self.s, ((b0[1] + b0[3]) - (b1[1] + b1[3])) / 2 * self.s])
                new = [x for x in self.texts(lang) if x['name'] not in before]
            tiny = [x for x in new if (x.get('size') or 99) < 14]
            warn = (f" Warning: size {tiny[0]['size']} raw px is small for reading: the box is too small for this text (give the "
                    f"balloon's whole inside, or fewer words), or set size with edit_text.") if tiny else ''
            if aim and len(new) == 1 and new[0].get('size'):
                said += ': it fits at that size.' if new[0]['size'] >= aim - 0.5 else f": it did not fit at that size, {new[0]['size']} does."
            face = ''.join(self.face_said(a.get('font_file') or a['font'], x) for x in new[:1]) if a.get('font') or a.get('font_file') else ''
            return 'added: ' + json.dumps(new, ensure_ascii=False) + warn + said + face
        if name == 'delete_text':
            self.do({'op': 'delete', 'group': f'lang_{lang}', 'name': a['name']})
            return 'deleted'
        if name == 'clean_zone':
            a = dict(a, shapes=zone_shapes(a))
            # (a fill for an item in a balloon keeps to its inside: review's leftover box, a rectangle, took the round
            # outline of QP2's sbr p001 item 2 with it)
            n_ = a.get('fragment') or a.get('n')
            if n_ and not a.get('inside') and a.get('method', 'auto') in ('fill', 'auto') and flow.items_of(self).get(int(n_)):
                a = {**a, **flow.inside_of(self, flow.items_of(self)[int(n_)], whole=True)}
            # (a fill over drawing erases it: Hiyoku p021's spiky balloon, filled in a box, took Okabe's hair with it)
            # (flat too: a rectangle across a narrow or double balloon's outline painted its edge away, Fire Punch c005 p130)
            if a.get('method') in ('fill', 'flat') and not a.get('inside'):
                art = self.art_in(a['shapes'])
                if art:
                    return (f"{NOT_TAKEN[0]}: nothing changed: the zone holds drawing outside the letters ({art['px']} px of ink at {art['box']} raw px: "
                            "a balloon's edge, hair, lines), and a fill would erase it. Shapes tight around the letters only, or method \"ai\" "
                            "(an AI mask for Manga LaMa)")
            # (Manga LaMa never on the server: what is on the drawing waits for the person's browser or PC)
            b_l, b_w = {k['id'] for k in P.tree(self.c).get('clean', {}).get('children', [])}, self.waiting()
            # (Manga LaMa only on a mask the agent checked: what needs it comes back as a proposed AI mask; `approve`,
            # clean_items' own, queues it at once)
            op = {'op': 'clean', 'shapes': a['shapes'], 'method': 'whole' if a.get('method') == 'flat' else a.get('method', 'auto'), 'local': True, 'propose': True,
                  **({'fragment': a['fragment']} if a.get('fragment') else {}), **({'approve': True} if a.get('approve') else {}),
                  **({'inside': a['inside']} if a.get('inside') else {})}
            self.do(op)
            said = self.clean_said(b_l, b_w, 'cleaned', op)
            # (checked, not taken at its word: Fire Punch c003 p100's flat zone said «cleaned» with the P still there)
            # (only where the method paints the whole zone: a fill kept to a balloon's inside leaves its outline, rightly)
            paints_all = op['method'] == 'whole' or (op['method'] == 'fill' and not op.get('inside'))
            left = self.dark_left(a['shapes']) if paints_all and said.startswith('cleaned') and not op.get('proposed') else None
            if left:
                said += (f". BUT the raw's dark letters still show in {left['px']} px at {left['box']} raw px (unchanged from the raw): "
                         "the zone missed them. A zone tight around what shows (compare view=clean on that box), or erase there")
            return said
        if name == 'redo_clean':
            b_l, b_w = {k['id'] for k in P.tree(self.c).get('clean', {}).get('children', [])}, self.waiting()
            op = {'op': 'reclean', 'name': a['name'].split('/', 1)[-1], 'method': a['method'], 'local': True, 'propose': True}
            self.do(op)
            return self.clean_said(b_l, b_w, 'done', op) if op.get('proposed') else 'done (look to check)'
        if name == 'ai_mask' and a.get('delete'):
            return P.aimask_delete(self.project, self.ch, self.pg, a['mask'])
        if name == 'ai_mask':
            meta, pic, text = P.aimask_make(self.project, self.ch, self.pg, self.raw, self.full_clean(), a, self.by)
            crop, _ = _fit(pic, 1400)
            return [_img_block(crop), {'type': 'text', 'text': text}]
        if name == 'ai_remove':
            too = None if a.get('force') else (P.aimask_too_wide(self.project, self.ch, self.pg, str(a['mask']), [i['text_box'] for i in flow.items_of(self).values()])
                                                or P.aimask_too_deep(self.project, self.ch, self.pg, str(a['mask']), self.raw))
            if too:
                raise ValueError(too)
            b_l, b_w = {k['id'] for k in P.tree(self.c).get('clean', {}).get('children', [])}, self.waiting()
            self.do({'op': 'ai_remove', 'mask': str(a['mask'])})
            return self.clean_said(b_l, b_w, f"queued AI mask {a['mask']}")
        if name == 'match_font':
            return json.dumps(self.match_font(a['box'], a['text'], a.get('new_text') or ''), ensure_ascii=False)
        if name == 'find_balloon':
            got = find_balloon(self.raw, float(a['x']), float(a['y']), P.detect_balloon_at(self.project, self.ch, self.pg, float(a['x']), float(a['y'])))
            return json.dumps(got) if got else 'no balloon found around that point'
        if name == 'fade':
            shapes = [_poly(sh) for sh in a['shapes']]
            t = next((x for x in self.texts(lang) if x['name'] == a['name']), None)
            if not t or not t.get('bounds'):
                raise ValueError(f"no text {a['name']} in {lang}")
            # (a fresh mask: an older one, from where the text was before, goes)
            lid = P.find(P.tree(self.c), f'lang_{lang}', a['name'])['id']
            try:
                self.c.run('layer.layerMask.delete', layer=lid)
            except Exception:  # noqa: BLE001 (no mask yet)
                pass
            self.do({'op': 'fade', 'group': f'lang_{lang}', 'name': a['name'], 'shapes': shapes, 'density': a.get('density', 65),
                     **({'feather': float(a['feather'])} if a.get('feather') is not None else {}), **({'hard': True} if a.get('hard') else {})})
            x0, y0, x1, y1 = t['bounds']
            m = np.zeros((self.H, self.W), np.uint8)
            for sh in shapes:
                if len(sh) >= 6:
                    cv2.fillPoly(m, [np.array(sh, np.int32).reshape(-1, 2)], 1)
            cov = m[max(0, y0):y1, max(0, x0):x1].mean() if x1 > x0 and y1 > y0 else 0
            return 'faded: the shapes cover %d%% of the text box %s (look to check)' % (round(cov * 100), t['bounds'])
        if name == 'remove_clean':
            self.do({'op': 'delete', 'group': 'clean', 'name': a['name'].split('/', 1)[-1]})
            return 'removed (a clean layer: the raw shows there again; or a clean waiting for Manga LaMa: off the wait). Look to check'
        if name == 'reletter':
            return self.reletter(lang, a)
        if name == 'clip_to_panel':
            return self.clip(lang, a['name'])
        if name == 'center_on_original':
            self.do({'op': 'recenter', 'langs': [lang], 'names': [a['name']], 'min': 0})
            return 'centred on the original lettering (look to check)'
        if name == 'center_in_balloon':
            lid = P.find(P.tree(self.c), f'lang_{lang}', a['name'])['id']
            b = (self.c.run('type.info', layer=lid) or {}).get('bounds') or []
            if len(b) != 4:
                raise ValueError('the text has no bounds')
            tx, ty = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            # where the original lettering was (the mask, else its clean layers): the middle a letterer uses; a
            # balloon's fitted ellipse took two joined balloons, or a big one's tail, for its middle
            n_ = P.fragment_n(a['name'])
            base_l = (P.rules(self.project).get('obra') or {}).get('idioma_base') or 'es'
            far = 1.5 * max(b[2] - b[0], b[3] - b[1])
            if lang != base_l and not a.get('balloon_middle'):
                # another language: on its base text's middle (the base is placed already; the clean's record can span
                # two balloons)
                tw_ = next((x for x in P.tree(self.c).get(f'lang_{base_l}', {}).get('children', []) if x['name'] == a['name'] and x['kind'] == 'Type'), None)
                tb = (self.c.run('type.info', layer=tw_['id']) or {}).get('bounds') if tw_ else None
                if tb:
                    mx, my = (tb[0] + tb[2]) / 2 - tx, (tb[1] + tb[3]) / 2 - ty
                    self.c.run('type.edit', layer=lid, move=[mx, my])
                    return f"moved by {round(mx / self.s)}, {round(my / self.s)} raw px onto its {base_l} text's middle"
            ob = P.fragment_box(self.project, self.ch, self.pg, P.tree(self.c), n_, self.s) if n_ else None
            if not ob and n_:
                # (no clean yet: where the raw's letters are, detect's)
                ob = (flow.items_of(self).get(n_) or {}).get('text_box')
            tw0, th0 = (b[2] - b[0]) / self.s, (b[3] - b[1]) / self.s
            if ob and ((ob[2] - ob[0]) > 2.5 * max(tw0, 20) or (ob[3] - ob[1]) > 2.5 * max(th0, 20) or (ob[3] - ob[1]) < 0.6 * th0):
                ob = None  # (the cleans of that number spread over several balloons: their middle is in none)
            if ob and ((((ob[0] + ob[2]) / 2 * self.s - tx) ** 2 + ((ob[1] + ob[3]) / 2 * self.s - ty) ** 2) ** 0.5 > far):
                ob = None  # (another text's lettering under that number: the balloon's own middle instead)
            if ob and not a.get('balloon_middle'):
                ox, oy = (ob[0] + ob[2]) / 2 * self.s, (ob[1] + ob[3]) / 2 * self.s
                self.c.run('type.edit', layer=lid, move=[ox - tx, oy - ty])
                return f"moved by {round((ox - tx) / self.s)}, {round((oy - ty) / self.s)} raw px onto the original lettering's middle (balloon_middle: true for the balloon's own)"
            # the balloon's middle as the CHECK after it measures it (as much space to the outline above as below, left
            # as right): a fitted ellipse's middle, pulled by a tail or a flat side, left the text 38 px off it
            got = self.centre_by_margins(lang, a['name'], lid)
            if got is not None:
                return f"moved by {got[0]}, {got[1]} raw px to the balloon's middle (as much space to its outline above as below, left as right)"
            bl = find_balloon(self.raw, tx / self.s, ty / self.s)
            tw, th_ = (b[2] - b[0]) / self.s, (b[3] - b[1]) / self.s
            if bl and bl['ellipse'] and np.pi * bl['ellipse'][2] * bl['ellipse'][3] > 8 * max(1, tw * th_):
                # (an ellipse many times the text is the drawing around it, half a page: the text went to another
                # balloon) the light region the text sits in instead
                reg = P.region_for_box(cv2.cvtColor(self.raw, cv2.COLOR_BGR2GRAY), [b[0] / self.s, b[1] / self.s, b[2] / self.s, b[3] / self.s])
                if reg is None:
                    raise ValueError('no balloon found around the text (only the drawing around it)')
                y0_, y1_, x0_, x1_ = P.bbox_of(reg)
                bl = {'ellipse': None, 'box': [x0_, y0_, x1_, y1_]}
            if not bl:
                raise ValueError('no balloon found around the text')
            e = bl['ellipse']
            bx, by = ((e[0], e[1]) if e else ((bl['box'][0] + bl['box'][2]) / 2, (bl['box'][1] + bl['box'][3]) / 2))
            mx, my = bx * self.s - tx, by * self.s - ty
            if (mx * mx + my * my) ** 0.5 > 1.5 * max(b[2] - b[0], b[3] - b[1]):
                # (a move longer than the text itself: the balloon found is another, or two joined)
                raise ValueError(f'the balloon found is too far ({round(mx / self.s)}, {round(my / self.s)} raw px): move it with edit_text dx/dy')
            self.c.run('type.edit', layer=lid, move=[mx, my])
            return f'moved by {round(mx / self.s)}, {round(my / self.s)} raw px to the balloon\'s middle'
        if name == 'erase_preview':
            img = self.view('clean')
            shapes = [_poly(x) if len(x) == 5 else x for x in a['shapes']]
            out = erase_preview(img, shapes, [_poly(x) for x in a.get('keep') or []])
            out[1]['text'] += cleans_words(P.tree(self.c), P.zone_mask(shapes, 1, img.shape[:2]) > 0, self.s)
            return out
        if name == 'copy_texts':
            # (one call for what took the Fire Punch letterer a minute a layer: 17 sounds to pt and en, 20 min a page)
            base_ = flow.base_lang(self.project)
            have = {x['name']: x for x in self.texts(base_)}
            miss = [n_ for n_ in a['names'] if n_ not in have]
            if miss:
                raise ValueError(f"copy_texts: no {base_} text {', '.join(miss)} (list_texts names them)")
            done_ = []
            for lg in a['to']:
                if lg == base_ or lg not in self.langs:
                    raise ValueError(f"copy_texts: {lg} is not another language of this work ({', '.join(x for x in self.langs if x != base_)})")
                for n_ in a['names']:
                    words = ((a.get('texts') or {}).get(n_) or {}).get(lg) or have[n_].get('text') or ''
                    self.do({'op': 'letter_like', 'lang': lg, 'name': n_, 'text': words, 'keep_layout': True})
                    done_.append(f'{lg}/{n_}')
            return f"copied as the base lays them out: {', '.join(done_)} (langs_sheet to look at them all)"
        if name == 'translate_text':
            if a.get('from_raw'):
                # (the raw's own words, lines as the raw breaks them: English on an English raw is the official text; the
                # Fire Punch letterer's own English broke lines unlike the raw's, and review said so page after page)
                it = flow.items_of(self).get(P.fragment_n(a['name']) or -1) or {}
                tb = it.get('text_box')
                raw_t = ''
                # (the page's reading kept, its words spaced as written: detect's own lines may run words together)
                try:
                    blocks = json.load(open(P.read_cache_path(self.project, self.ch, self.pg), encoding='utf-8')).get('blocks') or []
                except (OSError, ValueError):
                    blocks = []
                if tb and blocks:
                    ov = lambda b: max(0, min(b[2], tb[2]) - max(b[0], tb[0])) * max(0, min(b[3], tb[3]) - max(b[1], tb[1]))
                    best = max(blocks, key=lambda b: ov(b.get('box') or [0, 0, 0, 0]))
                    if ov(best.get('box') or [0, 0, 0, 0]) > 0.3 * max(1, (tb[2] - tb[0]) * (tb[3] - tb[1])):
                        raw_t = str(best.get('source') or '').strip()
                if (not raw_t or P.UNREAD in raw_t) and it.get('text'):
                    # (no AI reading of the page: detect's own reading of the item, when its words are spaced; the Fire
                    # Punch letterers' c007 tests had none, and EN failed on every page)
                    d_t = str(it['text']).strip()
                    if d_t and P.UNREAD not in d_t and '?' != d_t and all(len(w.strip('!?.,…-\'"')) <= 12 for w in d_t.split()):
                        raw_t = d_t
                if not raw_t or P.UNREAD in raw_t:
                    raise ValueError(f"{a['name']}: the page has no reading of the raw's words for it here: give text yourself, the raw's words, "
                                     'its lines broken where the raw breaks them')
                a = {**a, 'text': raw_t}
            if not a.get('text'):
                raise ValueError('translate_text needs text, or from_raw: true')
            import script
            plain_, marks_ = script.split_marks(a['text'])
            a = {**a, 'text': plain_}
            # (a column, a letter a line, stays one when its words come in a line: Fire Punch c007 p181's «¡IVÁN!» lost it)
            base_t = next((x.get('text') or '' for x in self.texts(flow.base_lang(self.project)) if x['name'] == a['name']), '')
            bl_ = [l for l in base_t.split('\n') if l.strip()]
            if '\n' not in a['text'] and len(bl_) >= 3 and all(len(l.strip()) <= 2 for l in bl_):
                a = {**a, 'text': '\n'.join(ch for ch in a['text'] if not ch.isspace())}
            self.do({'op': 'letter_like', 'lang': a['lang'], 'name': a['name'], 'text': a['text'], **({'keep_layout': True} if a.get('keep_layout') else {}),
                     **({'bold': [str(w) for w in a['bold'] if str(w).strip()]} if a.get('bold') else {})})
            got = next((x for x in self.texts(a['lang']) if x['name'] == a['name']), {})
            refit_ = self.rebreak_to_base(a, got) if not a.get('keep_layout') else None
            if refit_:
                got = next((x for x in self.texts(a['lang']) if x['name'] == a['name']), {})
            miss_ = flow.mark_words(self, a['lang'], a['name'], marks_) if marks_ else []
            got = next((x for x in self.texts(a['lang']) if x['name'] == a['name']), {})
            said = f"{a['lang']} {a['name']}: lettered like the base text: {json.dumps(got, ensure_ascii=False)} (compare view={a['lang']} to check; a font other than the base's means it lacked a letter of your text)"
            # (the base's words in bold or another face: said, so the same words of the translation are set so too)
            if miss_:
                said += f". Not set apart: {'; '.join(miss_)}"
            marked = P.marked_words(self.c, flow.base_lang(self.project), a["name"])
            if marked and not a.get('bold'):
                said += f". The base sets {', '.join('«' + w + '»' for w in marked)} apart (bold or another face): call again with \"bold\": [the same words in your text]"
            return said
        if name == 'bubble_clean':
            # a refusal (screentone or art inside, an open balloon) changes nothing: said, and the other calls go on
            b_l = {k['id'] for k in P.tree(self.c).get('clean', {}).get('children', [])}
            try:
                self.do({'op': 'bubble_clean', **{k: a[k] for k in ('box', 'x', 'y', 'fragment', 'tolerance') if a.get(k) is not None}})
            except SystemExit as e:
                if 'plain ground, use clean_zone' in str(e):
                    return f'not done, nothing changed: {e}'
                return f'not done, nothing changed: {e}. Next: clean_zone method fill on the text\'s box (paints the letters with the balloon\'s own colour, no AI); over screentone or art, erase'
            new = [k for k in P.tree(self.c).get('clean', {}).get('children', []) if k['id'] not in b_l and k.get('bounds')]
            if not new:
                # (Capishot found no letters around those points: a clean balloon, an open one whose white runs on, or a box
                # off the letters)
                return ('nothing changed: no letters found there (the balloon is clean already, or open, or the box is not on its '
                        'letters). Look at compare?view=clean&box=…: letters still there: clean_zone method fill on the box')
            box = a.get('box')
            if not box and new:
                k = new[0]['bounds']  # (the tree's [x, y, w, h], document px: where the letters were)
                box = [k[0] / self.s, k[1] / self.s, (k[0] + k[2]) / self.s, (k[1] + k[3]) / self.s]
            left = self.letters_left(box) if box else None
            if left is None:
                return 'done, not checked (no closed balloon around the box to measure): look at compare?view=clean&box=…'
            if left[0] <= 0.03:
                return f"done, checked: the balloon's letters are gone ({left[1]} dark px left inside, {round(left[0] * 100)}% of the lettering)"
            return (f"done but letters are left: {left[1]} dark px inside the balloon, {round(left[0] * 100)}% of the lettering (letters touching "
                    f"the outline, or a smudge). Next: clean_zone method fill on box {[round(v) for v in left[2]]} (no AI), then look")
        if name == 'erase':
            keep = a.get('keep') or []
            b_l, b_w = {k['id'] for k in P.tree(self.c).get('clean', {}).get('children', [])}, self.waiting()
            op = {'op': 'erase', 'shapes': [_poly(x) if len(x) == 5 else x for x in a['shapes']], 'keep': [x for x in keep if len(x) != 5],
                  'ellipses': [x for x in keep if len(x) == 5], **({'fragment': a['fragment']} if a.get('fragment') else {}),
                  **({'method': 'ai'} if a.get('method') == 'ai' else {}), 'propose': True, **({'approve': True} if a.get('approve') else {}),
                  **({'inside': a['inside']} if a.get('inside') else {})}
            self.do(op)
            return self.clean_said(b_l, b_w, 'erased', op)
        if name == 'compare':
            return self.compare(a['view'], a['box'])
        if name == 'langs_sheet':
            return self.langs_sheet(a.get('names'), a.get('items'), a.get('crops'), a.get('views'))
        if name == 'fit':
            self.do({'op': 'fit', 'langs': [lang]})
            return 'fitted'
        if name == 'polish':
            return self.polish(a.get('langs') or self.langs, a.get('names'))
        if name == 'resolve':
            self.resolved[a['id']] = (bool(a['done']), a.get('reply', ''))
            return 'noted'
        raise ValueError(f'unknown tool {name}')


def zone_shapes(a):
    """clean_zone's shapes: `shapes`, or one `box` (CMP2's agents sent a box and read only "missing shapes"); else
    the format in words. Raw px, as every agent coordinate."""
    sh = a.get('shapes') or ([a['box']] if a.get('box') else None)
    if not sh or not all(isinstance(s, (list, tuple)) and len(s) >= 4 and all(isinstance(v, (int, float)) for v in s) for s in sh):
        raise ValueError('clean_zone needs the zone, raw px: "box": [x0, y0, x1, y1], or "shapes": [[x0, y0, x1, y1], …] '
                         '(rectangles) or [[x, y, x, y, …]] (polygons); e.g. {"n": 5, "box": [414, 1069, 538, 1152], "method": "fill"}')
    return [list(s) for s in sh]


def opening_marks(text):
    """The Spanish opening marks a text lacks: a ? or ! (a run of them, \"?!\" too) closing what no ¿ or ¡ before it
    opened (an ellipsis inside one is no end: "¡NO... ME DIGAS!"). -> ['¿', '¡'] as missing, [] when it is right."""
    miss, open_ = [], {'?': 0, '!': 0}
    pair = {'?': '¿', '!': '¡'}
    prev = ''
    for ch in text:
        if ch in '¿¡':
            open_['?' if ch == '¿' else '!'] += 1
        elif ch in '?!':
            if ch != prev:  # (a run "!!" closes one)
                if open_[ch]:
                    open_[ch] -= 1
                elif pair[ch] not in miss:
                    miss.append(pair[ch])
        prev = ch if ch in '?!' else ('' if not ch.isspace() else prev)
    return miss


def _zone_of(pg_, a):
    """The zone a call works on, for the person following: what it names, else its item's letters. Raw px."""
    z = a.get('box') or (a.get('shapes') or [None])[0]
    if z is None and a.get('n') is not None:
        try:
            import flow
            return [int(v) for v in flow.item(pg_, a['n'])['text_box']]
        except Exception:  # noqa: BLE001
            return None
    return z


def layer_names(pg_):
    """The page's cleans and texts, and what waits for Manga LaMa, as group/name. -> set."""
    t = P.tree(pg_.c)
    got = {f"{g}/{x['name']}" for g, v in t.items() if g == 'clean' or g.startswith('lang_') for x in v.get('children', [])}
    return got | {f'clean/{n}' for n in pg_.waiting()}


# (fields an outside agent's call may give: the tool's schema's, and these read before it, the item's number and a move)
FIELDS_CHECKED = ('edit_text', 'add_text', 'letter_items', 'type_auto', 'replicate', 'clean_selection', 'translate_text', 'copy_texts')
FIELDS_ANY = {'n', 'lang', 'name', 'x', 'y', 'move', 'box', 'skew', 'langs'}
FIELD_SAID = {'outline': 'stroke', 'stroke_color': 'stroke', 'stroke_width': 'stroke', 'colour': 'color', 'fill': 'color',
              'font_size': 'size', 'line_height': 'leading', 'italic': 'font', 'width_scale': 'hscale', 'rotation': 'angle'}


def unknown_fields(name, a):
    """A call's fields its tool doesn't take, said with the ones it does: edit_text took «outline» and did nothing, two
    rounds of Fire Punch c007 p177 gone. -> the error, or None."""
    if name not in FIELDS_CHECKED:
        return None
    t = next((t for t in TOOLS + list(getattr(flow, 'FLOW_TOOLS', [])) if t['name'] == name), None)
    props = set(((t or {}).get('input_schema') or {}).get('properties') or {})
    if not props:
        return None
    bad = sorted(k for k in a if k not in props and k not in FIELDS_ANY)
    if not bad:
        return None
    said = '; '.join(f'«{k}» is «{FIELD_SAID[k]}»' for k in bad if FIELD_SAID.get(k) in props)
    return (f"not done: {name} has no field {', '.join(bad)}" + (f' ({said})' if said else '') +
            f"; its fields: {', '.join(sorted(props | ({'n'} if 'name' in props else set())))}" +
            (f'; a call that works: {EXAMPLES[name]}' if name in EXAMPLES else ''))


def run_calls(c, do, project, ch, pg, work, calls, log=print, by='', may_delete=True):
    """The agent's tools run one after another as listed ({name, input}), without a model (an outside agent through
    the agent API, tests). Each is traced (the page's viewers see where it works) and a failure doesn't stop the rest.
    -> [{name, ok, result}] (a picture's caption only: the API's view endpoint gives pictures)."""
    rl = P.rules(project); base = (rl.get('obra') or {}).get('idioma_base') or 'es'
    pg_ = _Page(c, do, project, ch, pg, work, P.work_langs(rl, base), log)
    pg_.by = by or pg_.by
    pg_.may_delete = may_delete
    out_ = []
    spent = False
    before = layer_names(pg_) if c is not None and by else None
    P.trace(stage='agent', state='start', notes=0, by=by)
    import script as _script
    typed_marks = []  # ((lang, n or None, name or None), marks): words an agent typed marked, styled at the end
    for k in calls:
        a = font_named(dict(k.get('input') or k.get('args') or {}))
        # (an agent's **bold** / *italic* in a text it gives: off the letters, styled after; «*REAL*» came out with its
        # asterisks from edit_text, Fire Punch c007 p167)
        if k['name'] in ('edit_text', 'add_text', 'reletter') and '*' in str(a.get('text') or ''):
            a['text'], mk_ = _script.split_marks(a['text'])
            if mk_:
                typed_marks.append(((str(a.get('lang') or base), a.get('n'), a.get('name')), mk_))
        if k['name'] == 'letter_items':
            its_ = []
            for it_ in a.get('items') or []:
                if isinstance(it_, dict) and '*' in str(it_.get('text') or ''):
                    t_, mk_ = _script.split_marks(it_['text'])
                    it_ = dict(it_, text=t_)
                    if mk_:
                        typed_marks.append(((str(a.get('lang') or base), it_.get('n'), None), mk_))
                its_.append(it_)
            if its_:
                a['items'] = its_
        bad_ = unknown_fields(k['name'], a)
        if bad_:
            out_.append({'name': k['name'], 'ok': False, 'result': bad_})
            log(f"tool {k['name']}: {bad_[:300]}")
            continue
        P.trace(stage='agent', state='tool', tool=k['name'], box=_zone_of(pg_, a), lang=a.get('lang'), name=a.get('name'), by=by)
        try:
            # (past the quality recipe's last round, what changes the page is refused: review.rounds_over; the call
            # whose round this is goes on)
            import review
            # (queueing a mask already checked or taking back a change is no new fix: a page isn't left broken for want of a round)
            # (nor is taking back a clean that took art away, and cleaning that piece again: never left for want of a round)
            # (taking a text off and cleaning again are no rounds: the Fire Punch testers' agents ran out of them with a
            # copy to delete and a clean to redo, p183)
            free = k['name'] in READ_TOOLS or k['name'] in FREE_TOOLS or (k['name'] == 'clean_items' and flow.no_clean_yet(pg_, a)) \
                or (k['name'] in DAMAGE_MENDS and bool(review.memo(project, ch, pg).get('damage')))
            out = None if free or spent else review.rounds_over(project, ch, pg, by)
            refused = out is not None
            # (what the call did to the document, a tool that answers words can't be taken at its word)
            whole = k['name'] in ('page_auto', 'type_auto')
            was = doc_print(c) if c is not None and not (free or refused or whole) else None
            # (detect's item numbers, `n`, and the item tools: flow.py)
            out = out or flow.call(pg_, k['name'], a, by)
            if not refused:
                flow.note_meant(pg_, k['name'], a)
            text = out if isinstance(out, str) else ' '.join(b.get('text', '') for b in out if isinstance(b, dict) and b.get('type') == 'text')
            took = None if was is None else doc_print(c) != was
            kept_out = text.startswith(NOT_TAKEN)
            if not (spent or refused or free or whole or took is False or kept_out or text.startswith(REFUSED)):
                # (the call's first change: its round, said on it; one that failed or changed nothing is none)
                rnd = review.spend_round(project, ch, pg, by)
                if rnd is not None:
                    spent = True
                    text += f' ({review.round_left(rnd)})'
            # (a change refused isn't a call that went well: edit_text's `ok` with NOT TAKEN inside was read as done)
            words = flow.guion_words(pg_, k['name'], a) if not refused and took is not False and not text.startswith(REFUSED) else None
            # (refused past the last round: never ok, it changed nothing; edit_text answered ok:true with its bounds, Fire Punch c010)
            out_.append({'name': k['name'], 'ok': not (refused or kept_out or (took is False and 'NOT TAKEN' in text)), 'result': text, **({'took': False} if took is False else {}), **({'guion_words': words} if words else {})})
            log(f"tool {k['name']}: {text[:300]}")
            # (what this call changed told to the open tabs now, not with the whole list at its end: a 68 s list of
            # find_text, clean_selection, type_auto on Fire Punch c008 p188 showed nothing to the owner following it;
            # the last call's part goes with the job's end)
            tell_ = getattr(do, 'tell', None)
            if tell_ and k is not calls[-1] and k['name'] not in READ_TOOLS and not refused and took is not False:
                try:
                    tell_()
                except Exception as e_:  # noqa: BLE001 (a part not told comes with the end)
                    log(f'tell after {k["name"]}: {e_}')
        except BaseException as e:  # noqa: BLE001 (an op's SystemExit too)
            if isinstance(e, KeyboardInterrupt):
                raise
            # (a KeyError says only the key: 'lang'; a shape error answers with a call that works)
            msg = f"{k['name']}: missing {e}" if isinstance(e, KeyError) else str(e) + ('' if isinstance(e, SystemExit) else where_of(e))
            if isinstance(e, (KeyError, TypeError, AttributeError)) and k['name'] in EXAMPLES:
                msg += f"; a call that works: {EXAMPLES[k['name']]}"
            out_.append({'name': k['name'], 'ok': False, 'result': msg})
            log(f"tool {k['name']} failed: {msg}")
    # (the guion's **bold** and *italic* on the texts its entries made: once per language lettered in these calls)
    # (polish's `langs` too: replicate's finish polished PT and EN after their marks, and «DE VERDADE», «REAL» came out
    # upright, Fire Punch c007 p167)
    marked = set()
    for k, o in zip(calls, out_):
        a_ = k.get('input') or k.get('args') or {}
        if o.get('ok') and k['name'] in MARK_TOOLS:
            marked |= {str(x) for x in a_.get('langs') or []} if k['name'] == 'polish' and a_.get('langs') else \
                set(pg_.langs) if k['name'] == 'polish' else {str(a_.get('lang') or base)}
            marked |= {str(x) for x in a_.get('to') or []} if k['name'] == 'copy_texts' else set()
    for lg in sorted(marked):
        try:
            flow.guion_marks(pg_, lg)
        except Exception as e:  # noqa: BLE001 (a mark not set is no failed call)
            log(f'guion marks {lg}: {e}')
    for (lg, n_, nm_), mk_ in typed_marks:
        try:
            names_ = [nm_] if nm_ else flow.text_names(pg_, lg, n_)[:1] if n_ is not None else []
            for x_ in names_:
                miss_ = flow.mark_words(pg_, lg, x_, mk_)
                if miss_:
                    log(f'marks of {lg}/{x_} not set: {miss_}')
        except Exception as e:  # noqa: BLE001
            log(f'typed marks {lg}: {e}')
    # (a clean that took art away: said with the call that cleaned last, where and how much, for the agent to take back
    # itself: Hiyoku p021's spiky balloon took Okabe's hair and nobody undid it)
    cleaned = [o for o in out_ if o['ok'] and (o['name'] in P.CLEAN_TOOLS or o['name'] == 'undo') and o.get('took') is not False]
    if cleaned and c is not None:
        import review
        try:
            zone = review.letter_zones(project, ch, pg, P.raw_path(project, ch, pg), pg_.raw.shape[:2], list(flow.items_of(pg_).values()))
            dmg = review.damage_kept(project, ch, pg, review.art_damage(pg_.raw, pg_.view('clean'), zone, list(flow.items_of(pg_).values()),
                                                                          P.raw_enlarged(project, ch, pg)))
        except (Exception, SystemExit) as e:  # noqa: BLE001 (a check that failed is said, never a failed call)
            log(f'art damage check: {e}')
            dmg = None
        was = []
        if dmg is not None:
            # (kept for the page: mending it costs no round until it's gone)
            m = review.memo(project, ch, pg)
            was = m.get('damage') or []
            if was or dmg:
                m['damage'] = dmg
                review.memo_save(project, ch, pg, m)
        if dmg:
            o = cleaned[-1]
            o['damage'] = dmg
            # (never «ok» with art taken: Fire Punch c005's clean_items said ok over an eaten head and face; only for
            # damage this call made: one there before it, elsewhere, held every ai_remove of p135 after it)
            near = lambda b, c: not (b[2] < c[0] - 8 or c[2] < b[0] - 8 or b[3] < c[1] - 8 or c[3] < b[1] - 8)
            if any(not any(near(d['box'], w['box']) for w in was) for d in dmg):
                o['ok'] = False
            if isinstance(o['result'], str):
                o['result'] += review.damage_said(dmg)
            log(f'art damage: {dmg}')
    if before is not None:
        # (who made what: its own it may take back without Borrar, flow.own_only)
        now = layer_names(pg_)
        new = now - before
        gone = before - now
        if new or gone or any(o['ok'] and o['name'] not in READ_TOOLS and o['name'] != 'undo' for o in out_):
            changed = {x.split('/')[0] for x in new | gone} or {'clean' if o['name'] in P.CLEAN_TOOLS else f'lang_{base}' for o in out_ if o['ok'] and o['name'] not in READ_TOOLS and o['name'] != 'undo'}
            P.made_note(project, ch, pg, by, new, changed)
    P.trace(stage='agent', state='done', fixed=sum(1 for o in out_ if o['ok']), total=len(out_), by=by)
    return out_


# a call that works, for the tools agents call most: said with a shape error (QP2 lost calls to "missing 'items'")
EXAMPLES = {
    'review': '{"name":"review"} (input optional: {"items":[3,5]}, {"dismiss":[{"n":5,"kind":"leftover","why":"…"}]})',
    'edit_text': '{"name":"edit_text","input":{"n":3,"font":"Komika Hand Bold Italic","size":21,"dx":-4}}',
    'text_perspective': '{"name":"text_perspective","input":{"n":3,"corners":[[100,50],[300,60],[310,120],[90,110]]}}',
    'text_shape': '{"name":"text_shape","input":{"n":3,"shape":"ellipse"}}',
    'text_style': '{"name":"text_style","input":{"n":3,"word":"NUNCA","bold":true}}',
    'tag_from_text': '{"name":"tag_from_text","input":{"n":3,"tag":"GRITO"}}',
    'letter_items': '{"name":"letter_items","input":{"items":[{"n":3,"text":"¡HOLA!","font":"New Era Casual Bold"}]}}',
    'clean_zone': '{"name":"clean_zone","input":{"n":5,"box":[414,1069,538,1152],"method":"fill"}}',
    'clean_items': '{"name":"clean_items","input":{"items":[3,5]}}',
    'center_in_balloon': '{"name":"center_in_balloon","input":{"n":3}}',
    'remove_clean': '{"name":"remove_clean","input":{"n":3}}',
    'ai_remove': '{"name":"ai_remove","input":{"mask":"m1"}}',
    'masks_decide': '{"name":"masks_decide","input":{"masks":{"m3":"ok","m4":{"out":[7]}}}}',
}


def font_named(a):
    """A tool's input with a font given as an object ({"family": …, "face" or "style": …}) as the name the tools
    take ("Komika Hand Bold Italic"), its items' too (QP2's facil p001: "font \"{'family': …}\" is not in the library")."""
    def name(v):
        if isinstance(v, dict) and v.get('family'):
            return ' '.join(str(x) for x in (v['family'], v.get('face') or v.get('style')) if x)
        return v
    if 'font' in a:
        a['font'] = name(a['font'])
    if isinstance(a.get('font'), str) and isinstance(a.get('face'), str):
        # (the face beside the family: sbr p002's {"font": "New Era Casual", "face": "Bold"})
        a['font'] = f"{a['font']} {a.pop('face')}"
    if isinstance(a.get('items'), list):
        a['items'] = [dict(x, font=name(x['font'])) if isinstance(x, dict) and 'font' in x else x for x in a['items']]
    return a


# tools that only look or measure, and the answers of a tool that refused (it changed nothing, it says so)
# what takes back or cleans again a clean that took art away (free while the page has damage)
DAMAGE_MENDS = ('undo', 'remove_clean', 'clean_items', 'clean_zone', 'erase', 'bubble_clean', 'redo_clean')
SHEET_WARN = ('text_left', 'art_lost', 'leftover')  # the page's warnings langs_sheet shows as rows of their own
SHEET_WARN_MOST = 6
SHEET_KINDS = ('outline_cross', 'align', 'leading', 'marks', 'lines', 'size', 'art_lost')  # what langs_sheet says of each language (src/agentapi.rs DONE_BLOCKERS and size)
FREE_TOOLS = {'ai_remove', 'masks_decide', 'undo', 'delete_text', 'remove_clean', 'find_text', 'clean_selection', 'bubble_clean', 'clean_zone', 'erase', 'redo_clean'}
MARK_TOOLS = {'letter_items', 'type_auto', 'page_auto', 'reletter', 'fix_all', 'polish', 'translate_text', 'copy_texts'}
READ_TOOLS = {'find_text', 'look', 'list_texts', 'list_cleans', 'find_fonts', 'match_font', 'find_balloon', 'erase_preview', 'compare', 'langs_sheet', 'resolve', 'ai_mask', 'text_pieces', 'masks', 'review', 'tag_from_text', 'status'}
REFUSED = ('not done', 'nothing changed')
# (what a tool answers when it put things back: no round, and no `ok`. center_in_balloon's put_back leaves the document's print moved)
NOT_TAKEN = ('NOT TAKEN', 'NOT MOVED')


def changed_nothing(results):
    """Whether run_calls' results say the page is as it was: every call looked, refused or failed (a failure may
    have changed something before it: doc_print says)."""
    return all(r['name'] in READ_TOOLS or not r['ok'] or str(r['result']).startswith(REFUSED) for r in results)


def doc_print(c):
    """What the PSD holds, without what views toggle (visibility): its layers, their bounds and masks, and each
    text's words and style. Equal before and after a job: nothing to save."""
    t = P.tree(c)
    # (an outline, a shadow: t6 sbr p001's edit_text of a stroke answered "nothing changed" and left the guion behind)
    fx = {n.get('id'): n.get('effects') for n in P.walk_layers(c.inspect()['layers'])}
    out = {}
    for g, v in t.items():
        rows = []
        for k in v.get('children', []):
            row = {x: y for x, y in k.items() if x != 'visible'}
            if fx.get(k.get('id')):
                row['effects'] = fx[k['id']]
            if k.get('kind') == 'Type':
                inf = c.run('type.info', layer=k['id']) or {}
                row['type'] = {x: inf.get(x) for x in ('text', 'runs', 'transform', 'bounds')}
            rows.append(row)
        out[g] = {**{x: y for x, y in v.items() if x not in ('visible', 'children')}, 'children': rows}
    return json.dumps(rounded(out), sort_keys=True, default=str)


def rounded(v):
    """Numbers as a PSD keeps them: a colour read back from its file differs in the 7th decimal from the same colour just set, and that's no change."""
    if isinstance(v, float):
        return round(v, 3)
    if isinstance(v, dict):
        return {k: rounded(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [rounded(x) for x in v]
    return v


BLOCKED = re.compile(r'^(doc\.|file\.|session\.|app\.|prefs\.|window\.|document\.(close|open|new))')
# image models never run on the server (the person's browser or PC does them: erase / clean_zone ai leave them waiting)
IMAGE_AI = re.compile(r'^(ai\.|edit\.(inpaintAi|removeAi|generativeFill|generativeFillVariant)$|image\.upscaleAi$|select\.(subject|sky|object|detectText)$)')


def run_capishot(c, commands, log=print, by=''):
    """Capishot commands run on the page's PSD as given ({command, params}), for an outside agent: whatever Capishot
    can do, except closing, opening or saving documents and the app's settings (the PSD is saved by the edit). The
    first one that fails stops the rest (the next would act on whatever layer or selection was left active).
    -> [{command, ok, result}]."""
    out = []
    made = set()  # (the layers this call made: their ids are good for its next commands)
    for i, k in enumerate(commands):
        cmd, params = str(k.get('command') or ''), dict(k.get('params') or {})
        P.trace(stage='agent', state='tool', tool='capishot', name=cmd, by=by)
        try:
            if BLOCKED.match(cmd):
                raise ValueError('not allowed through the agent API')
            # (a layer by a number from an earlier call: the page's session is opened again after a while or a deploy and
            # its numbers go to other layers; Fire Punch c003 p100's skewed BZ moved by an agent's move of a straight text)
            nums = [params.get(key) for key in LAYER_KEYS if isinstance(params.get(key), int)] + [v for v in params.get('layers') or [] if isinstance(v, int)]
            old = [v for v in nums if v not in made]
            if old:
                raise ValueError(f'layer {old[0]} by its number: numbers change when the page\'s session opens again, so they may now be another '
                                 'layer. Name it "group/name" (lang_es/fragment_5_1); a number only for a layer made earlier in this same call')
            if IMAGE_AI.match(cmd) or (cmd == 'paint.remove' and params.get('ai')):
                raise ValueError('an image model never runs on the server: make an AI mask (ai_mask), check it, and queue it with ai_remove, '
                                 'which waits for the person\'s browser or PC')
            t = P.tree(c)
            for key in LAYER_KEYS:
                if key in params:
                    params[key] = _layer_id(t, params[key])
            if isinstance(params.get('layers'), list):
                params['layers'] = [_layer_id(t, v) for v in params['layers']]
            # (layer.select by a "group/name" name: the layer it names)
            if cmd == 'layer.select' and isinstance(params.get('name'), str) and '/' in params['name']:
                params['layer'] = _layer_id(t, params.pop('name'))
            if cmd.startswith('type.') and isinstance(params.get('font'), str) and params['font']:
                # the family Capishot knows (a file name of the rules, another name inside the file) in a face the
                # library serves: an unknown family is drawn in a fallback face, silently
                params['font'] = P.library_family(params['font'])
                sty = P.served_style(params['font'], params.get('fontStyle'))
                if sty:
                    params['fontStyle'] = sty
            # (type.edit center [x, y], document px: the text's middle put there, absolute, by its frame: a move on a skewed
            # text goes in its own axes, and letterers worked it out by hand)
            if cmd == 'type.edit' and isinstance(params.get('layer'), int) and params.get('center'):
                want = params.pop('center')
                inf = c.run('type.info', layer=params['layer']) or {}
                b, tf = inf.get('bounds'), list(inf.get('transform') or [1, 0, 0, 1, 0, 0])
                if not b or len(tf) != 6:
                    raise ValueError('the layer has no frame to place (not a text?)')
                tf[4] += float(want[0]) - (b[0] + b[2]) / 2
                tf[5] += float(want[1]) - (b[1] + b[3]) / 2
                params['transform'] = tf
            # (a size change keeps its lines spaced for the new size and its middle where it was: lines grown without it
            # ran into each other, and letterers set every leading again by hand)
            resize = cmd == 'type.setStyle' and 'size' in params and 'leading' not in params and isinstance(params.get('layer'), int)
            inf0 = (c.run('type.info', layer=params['layer']) or {}) if resize else None
            r = c.run(cmd, **params)
            if resize:
                text = (inf0.get('text') or '').replace('\r', '\n')
                st0 = ((inf0.get('runs') or [{}])[0] or {}).get('style') or {}
                inf1 = c.run('type.info', layer=params['layer']) or {}
                st1 = ((inf1.get('runs') or [{}])[0] or {}).get('style') or {}
                if '\n' in text and st1.get('size_pt'):
                    column = all(len(l.strip()) <= 2 for l in text.split('\n'))
                    k = 1.05 if column else min(1.35, max(1.1, (st0['leading_pt'] / st0['size_pt']) if st0.get('leading_pt') and st0.get('size_pt') else 1.2))
                    c.run('type.setStyle', layer=params['layer'], range=[0, len(text)], leading=round(st1['size_pt'] * k, 2))
                b0, b1 = inf0.get('bounds'), (c.run('type.info', layer=params['layer']) or {}).get('bounds')
                if b0 and b1:
                    c.run('type.edit', layer=params['layer'], move=[(b0[0] + b0[2]) / 2 - (b1[0] + b1[2]) / 2, (b0[1] + b0[3]) / 2 - (b1[1] + b1[3]) / 2])
            if isinstance(r, dict):
                made.update(v for key in ('layer', 'id', 'layerId') if isinstance(v := r.get(key), int))
            out.append({'command': cmd, 'ok': True, 'result': r})
            log(f'capishot {cmd}: ok')
        except Exception as e:  # noqa: BLE001
            out.append({'command': cmd, 'ok': False, 'result': str(e)})
            log(f'capishot {cmd} failed: {e}')
            out += [{'command': str(x.get('command') or ''), 'ok': False, 'result': 'not run: an earlier command failed'} for x in commands[i + 1:]]
            break
    return out


LAYER_KEYS = ('layer', 'target', 'reference', 'source')


def _layer_id(t, v):
    """A layer given as "group/name" (lang_es/fragment_5_1), or a bare name found in one group only: its id (ids are
    the session's own, names repeat across groups). Anything else as it is."""
    if not isinstance(v, str):
        return v
    if '/' in v:
        g, nm = v.split('/', 1)
        if g in t:
            return P.find(t, g, nm)['id']
        return v
    hits = [x['id'] for gr in t.values() for x in gr.get('children', []) if x.get('name') == v]
    return hits[0] if len(hits) == 1 else v


DS_PRICE = (0.30, 1.20)  # DeepSeek V4.1 Flash, USD per million tokens in/out (peak hours; off-peak is half)


def agent_client(model):
    """The agent's model: Claude (`claude-…`) or DeepSeek (`ds:<model>`, through its Anthropic-compatible API)."""
    if str(model).startswith('ds:'):
        import anthropic
        import unpaid
        unpaid.check()
        return anthropic.Anthropic(base_url=os.environ.get('CAPIKOMA_DEEPSEEK_BASE') or 'https://api.deepseek.com/anthropic',
                                   api_key=os.environ.get('DEEPSEEK_API_KEY') or open(os.path.join(P.ROOT, '.deepseek_key'), encoding='utf-8').read().strip())
    return P.ai_client()


def agent_turn(client, model, messages):
    """One turn of the agent with its tools. Claude Opus/Sonnet: adaptive thinking, the prompt cache, the refusal
    fallback; Haiku: no fallback beta; DeepSeek: the plain call its compatible API takes."""
    if str(model).startswith('ds:'):
        return client.messages.create(model=model[3:], max_tokens=16000, tools=TOOLS, messages=messages)
    effort = {'effort': os.environ.get('CAPIKOMA_AGENT_EFFORT', 'medium')}
    if model.startswith('claude-haiku'):
        return client.messages.create(model=model, max_tokens=16000, thinking={'type': 'adaptive'}, output_config=effort,
                                      tools=TOOLS, messages=messages, extra_body={'cache_control': {'type': 'ephemeral'}})
    return client.beta.messages.create(model=model, max_tokens=16000, betas=['server-side-fallback-2026-07-01'], fallbacks='default',
                                       thinking={'type': 'adaptive'}, output_config=effort, tools=TOOLS, messages=messages,
                                       extra_body={'cache_control': {'type': 'ephemeral'}})


def turn_usage(resp, model):
    """A turn's tokens for ai-spend.jsonl; DeepSeek's priced here (Capikoma's prices are Claude's)."""
    u = P.usage_of(resp)
    if str(model).startswith('ds:'):
        return dict(u, model=model, usd=(u.get('input', 0) * DS_PRICE[0] + u.get('output', 0) * DS_PRICE[1] + u.get('cache_read', 0) * DS_PRICE[0] * 0.1) / 1e6)
    return dict(u, model=model)


def fix_notes(c, do, project, ch, pg, work, ids=None, log=print, after=None):
    """The page's open comments (`ids`, else all) fixed by the agent in the open edit session. The comments it
    resolved are marked once the PSD is saved (`after`). -> how many it fixed."""
    import yaml
    rl = P.rules(project); base = (rl.get('obra') or {}).get('idioma_base') or 'es'
    langs = P.work_langs(rl, base)
    path = os.path.join(P.proj_dir(project), '.capikoma', 'notes.json')
    try:
        notes = json.load(open(path, encoding='utf-8')).get('notes', [])
    except Exception:  # noqa: BLE001
        notes = []
    todo = [n for n in notes if n.get('chapter') == ch and n.get('page') == pg and n.get('status') == 'open' and (not ids or n['id'] in ids)]
    if not todo:
        log('ai fix: no open comments')
        return 0
    pg_ = _Page(c, do, project, ch, pg, work, langs, log)
    W, H = pg_.W, pg_.H
    listing = '\n'.join(f"- {n['id']} [{n.get('step') or n.get('layer') or ''}] [{round(n['rect'][0] * W)},{round(n['rect'][1] * H)},"
                        f"{round((n['rect'][0] + n['rect'][2]) * W)},{round((n['rect'][1] + n['rect'][3]) * H)}] {n.get('text', '')}"
                        for n in todo if n.get('rect'))
    listing += ''.join(f"\n- {n['id']} [{n.get('step') or ''}] (whole page) {n.get('text', '')}" for n in todo if not n.get('rect'))
    rules_txt = yaml.safe_dump({k: rl[k] for k in ('obra', 'traduccion', 'estilo', 'glosario', 'voces') if k in rl}, allow_unicode=True, sort_keys=False)[:20000]
    prompt = AGENT_PROMPT.format(langs=', '.join(langs), base=base, W=W, H=H, rules=rules_txt, notes=listing, playbook=PLAYBOOK)
    first, _ = _fit(pg_.view(base))
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': prompt}, {'type': 'text', 'text': f'Our page in {base} now:'}, _img_block(first)]}]
    client = agent_client(AGENT_MODEL)
    P.trace(stage='agent', state='start', notes=len(todo))
    summary = ''
    for turn in range(AGENT_TURNS):
        prune_images(messages)
        try:
            resp = agent_turn(client, AGENT_MODEL, messages)
        except Exception as e:  # noqa: BLE001
            # what was done so far stays (the PSD is saved): the comments it didn't close stay open
            log(f'ai fix: the model stopped answering ({str(e)[:300]}): what it did is kept')
            break
        P.log_spend(project, ch, pg, turn_usage(resp, AGENT_MODEL), 'ai-fix')
        messages.append({'role': 'assistant', 'content': resp.content})
        if resp.stop_reason == 'refusal':
            log('ai fix: the model declined'); break
        if resp.stop_reason == 'pause_turn':
            continue
        uses = [b for b in resp.content if b.type == 'tool_use']
        if not uses:
            summary = _text_of(resp)
            break
        results = []
        for u in uses:
            a = dict(u.input or {})
            P.trace(stage='agent', state='tool', tool=u.name, box=a.get('box') or (a.get('shapes') or [None])[0], lang=a.get('lang'), name=a.get('name'), note=a.get('id'))
            try:
                out = pg_.run(u.name, a)
                log(f'ai fix: {u.name} {json.dumps(a, ensure_ascii=False)[:220]}' + (f' -> {out[:160]}' if isinstance(out, str) else ''))
                results.append({'type': 'tool_result', 'tool_use_id': u.id, 'content': out})
            except BaseException as e:  # noqa: BLE001 (an op's SystemExit too: told to the model, the session goes on)
                if isinstance(e, KeyboardInterrupt):
                    raise
                log(f'ai fix: {u.name} failed: {e}')
                results.append({'type': 'tool_result', 'tool_use_id': u.id, 'content': f'Error: {e}', 'is_error': True})
        left = [n['id'] for n in todo if n['id'] not in pg_.resolved]
        results.append({'type': 'text', 'text': f'(turn {turn + 1} of {AGENT_TURNS}; comments not resolved yet: {", ".join(left) or "none"})'})
        messages.append({'role': 'user', 'content': results})
    else:
        log('ai fix: out of turns')
    fixed = sum(1 for d, _ in pg_.resolved.values() if d)
    log(f'ai fix: {fixed} of {len(todo)} comment(s) fixed' + (f'. {summary.strip()[:400]}' if summary else ''))
    P.trace(stage='agent', state='done', fixed=fixed, total=len(todo))
    resolved = dict(pg_.resolved)

    def mark():
        now = int(time.time() * 1000)

        def change(data):
            for n in data['notes']:
                if n['id'] in resolved:
                    done, reply = resolved[n['id']]
                    n['reply'] = ('IA: ' + reply).strip()
                    n['status'] = 'done' if done else n.get('status', 'open')
                    n['updated'] = now
        P.notes_update(project, change)
    if after is None:
        mark()
    else:
        after.append(mark)
    return fixed


def glyph_columns(font, line, x0, k=1.0, kx=1.0, pad=0.0):
    """A line's ink column by column (document px from `x0`, each letter at its advance, `pad` px wider on both
    sides): {column: (top, bottom)} about its baseline, px (`k`, `kx`: the size's and the width's scale over the
    face's). Empty for a blank line."""
    out = {}
    for i, ch in enumerate(line):
        if not ch.strip():
            continue
        b = font.getbbox(ch, anchor='ls')
        if not b or b[2] <= b[0]:
            continue
        at = x0 + font.getlength(line[:i]) * kx
        for x in range(int(np.floor(at + b[0] * kx - pad)), int(np.ceil(at + b[2] * kx + pad)) + 1):
            t, d = out.get(x, (0.0, 0.0))
            out[x] = (min(t, b[1] * k), max(d, b[3] * k))
    return out


def word_metrics(raw, box):
    """A word of the raw's art lettering in a raw-px box: the height of its letters (the tallest run of inked rows,
    so a line above or below caught in the box doesn't count) and the colour of its darkest strokes (a word
    half behind a see-through balloon is grey there, its own colour where it is free). -> (height, '#rrggbb') or None."""
    x0, y0, x1, y1 = [int(v) for v in box]
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    zone = np.zeros((H, W), np.uint8); zone[y0:y1, x0:x1] = 1
    m = P.lettering_mask(raw, zone, 1)
    # the rows the line's letters fill: the longest run of rows with much ink (a balloon outline crossing the box
    # adds a few px to every row, a line above or below is another run)
    rows = m[y0:y1, x0:x1].sum(1).astype(np.float32)
    if rows.max() <= 0:
        return None
    on = rows >= 0.25 * rows.max()
    best, run = 0, 0
    for v in on:
        run = run + 1 if v else 0
        best = max(best, run)
    letters = [best]
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    ink = g[m > 0]
    dark = np.percentile(ink, 8) if len(ink) else 0
    pick = raw[(m > 0) & (g <= dark + 6)]
    col = np.median(pick, 0) if len(pick) else np.array([0, 0, 0])
    return float(np.median(letters)), '#%02x%02x%02x' % (int(col[2]), int(col[1]), int(col[0]))


def find_panel(raw, x, y):
    """The panel around a raw-px point: the page's light gutter is what joins the page's edge through light pixels
    (the panels' border lines, thickened a little, close it); the panel is the rest around the point, as a polygon.
    A page with black gutters (a flashback, a collage) the same way, dark for light. None when the point has no panel
    border around it (art that bleeds to the page's edge)."""
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw
    got = _find_panel(g, x, y)
    H, W = g.shape
    m_ = max(2, int(0.02 * min(H, W)))
    rim = np.concatenate([g[:m_].ravel(), g[-m_:].ravel(), g[:, :m_].ravel(), g[:, -m_:].ravel()])
    if got is None and np.median(rim) < 60:
        # (black gutters: a light border line around each panel, or none; only on a page whose edge is black, else
        # dark art bleeding off the page made a white balloon its "panel")
        got = _find_panel(255 - g, x, y)
    return got


_PANELS = {}


def _find_panel(g, x, y):
    H, W = g.shape
    # (the page's panels labelled once, each panel's polygon found once: a block 0 asked it 77 times, 12 s of Fire
    # Punch c007 p177's)
    import hashlib
    h = hashlib.sha1(np.ascontiguousarray(g[::7, ::7]).tobytes() + bytes(str(g.shape), 'ascii')).hexdigest()
    if h not in _PANELS:
        if len(_PANELS) > 8:
            _PANELS.clear()
        _PANELS[h] = (layout.panel_labels(g), {})
    (lab2, panels), done = _PANELS[h]
    k = lab2[int(np.clip(y, 0, H - 1)), int(np.clip(x, 0, W - 1))]
    if k not in panels:
        return None  # (the gutter, the whole page or a speck)
    if k not in done:
        done[k] = _panel_of(g, lab2, k)
    return dict(done[k]) if done[k] is not None else None


def _panel_of(g, lab2, k):
    comp = (lab2 == k).astype(np.uint8)
    # inside the border line, not at its outer edge (a clipped text drew over the border: black on black): the dark
    # pixels joined to the panel's edge within a narrow band are the border line, and go
    band = comp & (1 - cv2.erode(comp, np.ones((25, 25), np.uint8)))
    dark = ((g < 110) & (band > 0)).astype(np.uint8)
    edge = comp ^ cv2.erode(comp, np.ones((11, 11), np.uint8))  # (the gutter stops a few px before the line: its dark was grown)
    n3, lab3 = cv2.connectedComponents(dark, connectivity=8)
    touching = np.unique(lab3[(edge > 0) & (dark > 0)])
    line = np.isin(lab3, touching[touching > 0]).astype(np.uint8)
    comp = comp & (1 - cv2.dilate(line, np.ones((3, 3), np.uint8)))
    cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 0.004 * cv2.arcLength(c, True), True)[:, 0, :]
    return {'polygon': [int(v) for p in c for v in p], 'box': [int(c[:, 0].min()), int(c[:, 1].min()), int(c[:, 0].max()), int(c[:, 1].max())]}


def panel_path(poly, s=1):
    """A polygon (raw px) as the path of a Capishot vector mask (document px)."""
    return {'subpaths': [{'closed': True, 'knots': [[poly[i] * s, poly[i + 1] * s] for i in range(0, len(poly) - 1, 2)]}]}


def behind_density(raw, box, polys):
    """How much a see-through balloon hides the lettering behind it in the raw: the grey of the letters inside the
    balloons against the dark of the same line's letters outside them. -> the fade density (30-90 %) or None."""
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    zone = np.zeros((H, W), np.uint8); zone[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 1
    m = P.lettering_mask(raw, zone, 1) > 0
    inside = np.zeros((H, W), np.uint8)
    for p in polys:
        if len(p) >= 6:
            cv2.fillPoly(inside, [np.array(p, np.int32).reshape(-1, 2)], 1)
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gin, gout = g[m & (inside > 0)], g[m & (inside == 0)]
    if len(gout) < 50:
        return None
    b = float(np.percentile(gout, 30))
    # inside, only the letters clearly lighter than outside are the sign seen through (a balloon's own text is dark)
    gin = gin[gin > b + 40]
    if len(gin) < 50:
        return None
    a = float(np.median(gin))
    seen = (255 - a) / max(1.0, 255 - b)
    return int(round(float(np.clip(100 * (1 - seen), 30, 90))))


def level(raw, box, tilt):
    """The raw turned so the lettering around `box` is level (its letters then measure their own height, not the
    height of a slanted word)."""
    if not tilt:
        return raw
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    M = cv2.getRotationMatrix2D((cx, cy), float(tilt), 1.0)
    return cv2.warpAffine(raw, M, (raw.shape[1], raw.shape[0]), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))


def line_tilt(raw, box):
    """The angle of the art lettering in a raw-px box (+ = clockwise, as typeset.py rotates): the angle that makes
    the rows of its letters sharpest (the projection profile, the classic deskew; italics don't sway it), on its big
    letters only (a balloon's small text or a dot caught in the box doesn't count). None with too little lettering."""
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 20 or y1 - y0 < 10:
        return None
    zone = np.zeros((H, W), np.uint8); zone[y0:y1, x0:x1] = 1
    m = P.lettering_mask(raw, zone, 1)[y0:y1, x0:x1]
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2:
        return None
    hs = st[1:, cv2.CC_STAT_HEIGHT]
    big = np.percentile(hs, 90)
    keep = np.zeros(n, bool); keep[1:] = (hs >= 0.5 * big) & (st[1:, cv2.CC_STAT_AREA] >= 30)
    m = keep[lab].astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) < 200 or np.ptp(xs) < 2 * big:
        return None
    pts = np.stack([xs - xs.mean(), ys - ys.mean()], 1).astype(np.float32)
    best = (-1.0, 0.0)
    for deg in np.arange(-25, 25.01, 0.5):
        t = np.radians(deg)
        # rows after turning the letters back by `deg`
        r = (-pts[:, 0] * np.sin(t) + pts[:, 1] * np.cos(t))
        hist = np.bincount((r - r.min()).astype(int))
        score = float((hist.astype(np.float64) ** 2).sum())
        if score > best[0]:
            best = (score, deg)
    return round(float(best[1]), 1)


def erase_preview(img, shapes, keep, s=1):
    """erase's mask on the page `img` (shapes and keep in its px / s): an overlay of the zone (letters red, kept
    outlines green) and how many letter pixels. -> content blocks."""
    H, W = img.shape[:2]
    zone = P.zone_mask([[v for v in sh] for sh in shapes], s, img.shape[:2])
    zone = (zone > 0).astype(np.uint8)
    keepm = P.outline_keep([[v * s for v in p] for p in keep], img.shape, s, img)
    m = P.lettering_mask(img, zone, s, keepm)
    bb = P.bbox_of(zone, 20 * s)
    if bb is None:
        raise ValueError('the zone is empty')
    y0, y1, x0, x1 = bb
    ov = img.copy()
    ov[m > 0] = (ov[m > 0] * 0.25 + np.array([0, 0, 255]) * 0.75).astype(np.uint8)
    ov[keepm > 0] = (0, 190, 0)
    cnts, _ = cv2.findContours(zone, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ov, cnts, -1, (255, 120, 0), max(1, s))
    crop, f = _fit(ov[y0:y1, x0:x1], 1400)
    if max(crop.shape[:2]) < 1000:
        # (a small zone enlarged: at x1 a stroke of the drawing in red was too small to see)
        g_ = min(4.0, 1000 / max(crop.shape[:2]))
        crop = cv2.resize(crop, (int(crop.shape[1] * g_), int(crop.shape[0] * g_)), interpolation=cv2.INTER_NEAREST)
        f *= g_
    return [_img_block(crop), {'type': 'text', 'text': f'{int(m.sum() / (s * s))} letter px in red, zone outlined in blue; the picture starts at raw px '
                                                      f'({x0 // s}, {y0 // s}) and shows it at x{f / s:.3f}: a point (x, y) of it is raw px '
                                                      f'({x0 // s} + x / {f / s:.3f}, {y0 // s} + y / {f / s:.3f})'}]


def cleans_words(t, zone, sc=1):
    """What an erase of `zone` (a mask in px of `sc` document px each) does to the earlier cleans of tree `t`, in
    words: the ones it removes first, the ones it touches and keeps."""
    t = {'clean': {'children': [dict(x, bounds=[v / sc for v in x['bounds']]) for x in (t.get('clean') or {}).get('children', []) if x.get('bounds')]}}
    got = P.zone_cleans(t, zone)
    go = [f"clean/{x['name']}" for x, part in got if part >= P.ZONE_CLEAN_IN]
    stay = [f"clean/{x['name']} ({round(part * 100)}% in)" for x, part in got if part < P.ZONE_CLEAN_IN]
    out = ''
    if go:
        out += '. Removed first (earlier cleans inside the zone: what they erased shows again unless the zone takes it): ' + ', '.join(go)
    if stay:
        out += '. Touched but kept (mostly outside the zone): ' + ', '.join(stay)
    return out


FONTS_SHOWN = 5  # match_font's options


def measured_of(raw, box, lines=None):
    """The raw's lettering in a raw-px box measured (fontpick.measure_block, on the item's OCR `lines` when given). A letter
    height that can't be (taller than a line or the box) is no measure: None, said in `note`. -> (its style, its words)."""
    import fontpick
    x0, y0, x1, y1 = [int(v) for v in box]
    tilt = line_tilt(raw, [x0, y0, x1, y1])
    if tilt and abs(tilt) > 3:
        # (measured level: a tilted word's letters read taller than they are, and reletter, which levels, gave
        # another height for the same lettering)
        raw = level(raw, [x0, y0, x1, y1], tilt)
    # (a block measured line by line: QP2's dn p002 item 1, 12 lines measured as one, read 967 px)
    st = fontpick.measure_block(raw, [[int(v) for v in b] for b in lines] if lines else None, [x0, y0, x1, y1], 1)
    if st is None:
        raise ValueError('no lettering found in that box')
    room = line_room(raw, st, lines, [x0, y0, x1, y1])
    if st.get('cap') and st['cap'] > room:
        st = dict(st, cap=None, note=f"sin medida: the letters read {st['cap']:.0f} px, taller than {room:.0f} px (a line of the block, "
                                     'or the box): measure one line (its box), or take review\'s raw_letter_height')
    col = '#%02x%02x%02x' % tuple(st['color']) if st.get('color') else None
    if not st.get('stroke'):
        # (plain letters: their colour as letter_items reads it, on the strokes' core against the box's ground (hints.stroke_core);
        # the letters' shapes measured here read white letters on black as #020202, their ground, in a soft raw: bug 10)
        import hints
        h = hints.typography(raw, [x0, y0, x1, y1])
        if h and h.get('color') and not h.get('stroke'):
            col = h['color']
    return st, {'color': col, 'stroke': st.get('stroke'), 'letter_height': st.get('cap') or None,
                'rotate': tilt if tilt and abs(tilt) > 3 else st.get('rotate'), 'lean': round(st.get('slant') or 0, 1),
                **({'note': st['note']} if st.get('note') else {})}


def sign_font(raw, box, text, new_text='', lines=None):
    """A sign's measures on a level picture (reletter, letter_plan), and the fonts closest by them (fontpick.candidates), the
    ones with every letter of `new_text`. Capishot's finder reads a file of the base, not a picture turned here."""
    import fontpick
    st, measured = measured_of(raw, box, lines)
    index = fontpick.feature_index([(fam, p, P.font_file(p)) for fam, p in P.font_index()],
                                   os.path.join(P.ROOT, '.capikoma', 'font-features.json'), lambda *_: None)
    got = fontpick.candidates(st, (text or '').upper().replace('\n', ' '), index, new_text, k=6, missing=P.missing_glyphs)
    return {'measured': measured, 'fonts': [{'family': fam, 'font_file': str(path).replace('\\', '/').split('/fuentes/', 1)[-1]} for _, fam, path in got]}


def match_font(project, ch, pg, raw, box, new_text='', lines=None):
    """match_font's answer: the raw's lettering measured, and Capishot's finder on that zone of the raw: by shapes alone, no
    model and no OCR, the same zone gives the same list. The work's fonts count as closer and say so; those without every letter
    of `new_text` stay out; each option's `text_style` goes as it is to text_style, its `stroke` to edit_text."""
    import fontfind
    x0, y0, x1, y1 = [int(v) for v in box]
    try:
        measured = measured_of(raw, box, lines)[1]
    except ValueError:
        measured = {}
    under = lambda f: str(f).replace('\\', '/').split('/fuentes/', 1)[-1]
    roles = {under(f) for f in P.font_roles(project).values() if f}
    ours = sorted({fam for fam, path in P.font_index() if under(path) in roles})
    got = fontfind.find(P.ROOT, {'path': P.raw_path(project, ch, pg), 'rect': [x0, y0, x1 - x0, y1 - y0], 'k': fontfind.ASKED, 'prefer': ours})
    options = [o for o in got['options'] if not (new_text and o.get('file') and P.missing_glyphs(o['file'], new_text))]
    if not options and not measured:
        raise ValueError('no lettering found in that box')
    options, form = by_form(raw, [x0, y0, x1, y1], options)
    if form:
        measured = dict(measured, form=form)
    fonts = [fontfind.agent_option(o, o['family'] in ours) for o in options[:FONTS_SHOWN]]
    said = ['the box holds lettering of several sizes: these are for the largest'] if options and options[0].get('mixed') else []
    if form and options and not any(o.get('form') == form for o in options[:FONTS_SHOWN]):
        said.append(f"the raw's letters are {form} and none of these is: the library has few {form} faces (find_fonts), take the closest by eye")
    return {'measured': measured, 'fonts': fonts, **({'said': '; '.join(said)} if said else {})}


def by_form(raw, box, options):
    """match_font's options with the raw's form of letters first: serif or sans (fontpick.serif_share on the box's lettering),
    told apart before weight; Capishot's finder ranks by shape and weight and gave Alex Ross's Trajan-like narration Kenyan
    Coffee, Impact and Revenger BB (the letterer's bug 8). A form it can't read leaves the order as it is. -> (options, form)."""
    import fontpick
    x0, y0, x1, y1 = box
    H, W = raw.shape[:2]
    zone = np.zeros((H, W), np.uint8)
    zone[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = 1
    form = fontpick.serif_class(fontpick.serif_share(P.lettering_mask(raw, zone, 1) > 0))
    if not form:
        return options, None
    for o in options:
        o['form'] = fontpick.font_serif(o['file']) if o.get('file') else None
    return sorted(options, key=lambda o: 0 if o['form'] == form else 1 if o['form'] is None else 2), form


LINE_ROOM = 1.25  # a letter height past this many of its lines' median height (or past their pitch) is no measure
PIECE_ROOM = 1.6  # ... or past this many of its letters' own height (their pieces')


def line_room(raw, st, lines, box):
    """The tallest letter height a block can measure: its box's height, a line's (the OCR lines' median height,
    LINE_ROOM over), the pitch of the lines measure_block found when they are several, and PIECE_ROOM times its
    letters' pieces' height (a box of 12 lines with no lines given read as one 967 px line)."""
    import review
    room = float(box[3] - box[1])
    if lines:
        room = min(room, LINE_ROOM * float(np.median([b[3] - b[1] for b in lines])))
    if (st.get('lines') or 0) > 1 and st.get('pitch'):
        room = min(room, float(st['pitch']))
    H, W = raw.shape[:2]
    zone = np.zeros((H, W), np.uint8)
    zone[max(0, box[1]):min(H, box[3]), max(0, box[0]):min(W, box[2])] = 1
    lh = review.letter_height(P.lettering_mask(raw, zone, 1) > 0)
    if lh:
        room = min(room, PIECE_ROOM * float(lh))
    return room


def fontfind_scaled(f, k):
    """An option of match_font in the sizes the caller's box is in."""
    out = dict(f, size=round(f['size'] * k, 1))
    st = out['text_style'] = dict(f['text_style'], size=round(f['text_style']['size'] * k, 1))
    if st.get('shadow'):
        st['shadow'] = dict(st['shadow'], distance=round(st['shadow']['distance'] * k, 1))
    if out.get('stroke'):
        out['stroke'] = dict(out['stroke'], size=round(out['stroke']['size'] * k, 1))
    return out


def sfx_match(project, raw, box, read='', new_text='', top=8, ch=None, pg=None):
    """match_font for a sound effect: the raw's stroke in a box (sfxfit.measure: its evenness, weight and lean, the
    word levelled by its angle) against the library's SFX fonts, and its script, marker and brush fonts with small
    letters when the raw has them (sfxfit.sfx_font), drawn with `new_text`; each with its score (lower is closer) and
    whether it is a match (`close`); none close is said, not hidden."""
    import fontpick
    import letterfit
    import sfxfit
    m = sfxfit.measure(raw, {'text_box': [int(v) for v in box], 'text': read})
    if not m:
        raise ValueError('no lettering found in that box')
    index, _ = letterfit.font_index_and_need(project)
    sound = P.font_roles(project).get('sound')
    h = sfxfit.sfx_font([m], new_text or m['read'] or 'Tap', index, P.font_file(sound) if sound else None, P.missing_glyphs, top=top)
    if not h:
        raise ValueError('no SFX, script or brush font of the library draws that text')
    st, a = m['stroke'], m['angle'] or {}
    fonts = []
    for fam, sc, rel, wt in h['top']:
        capr = fontpick.cap_ratio(P.font_file(rel))
        fonts.append({'family': fam, 'font_file': rel, 'score': sc, 'close': sc <= sfxfit.CLOSE, 'weight': wt,
                      'size': round(st['h'] / capr, 1) if capr else None})
    stroke = 'a brush, thick and thin' if sfxfit.brush(st) else 'an even stroke (a marker)'
    # (the owner's palette first, as letter_items and type_auto pick it: an agent's match_font took DJB Almost Perfect
    # and Brushed Traveler where lettering had set the palette's face, Fire Punch c007 p177)
    if ch and pg:
        import types
        pg_ = types.SimpleNamespace(project=project, ch=ch, pg=pg)
        pal = flow.palette_hint(pg_, {'raw': {'sw': st['sw'], 'slant': st['slant']}, 'family': None}, index)
        if pal and pal.get('family'):
            capr = fontpick.cap_ratio(P.font_file(pal['font_file']))
            fonts = [{'family': pal['family'], 'font_file': pal['font_file'], 'score': None, 'close': True, 'weight': None,
                      'size': round(st['h'] / capr, 1) if capr else None, 'palette': pal.get('why')}] + [f for f in fonts if f['family'] != pal['family']]
    top = fonts[0]
    # (the pick first, with its score and why: f8's agent took Dummyboy, 0.83, over Humbucker Nasty, 0.51, read as
    # "none is a match: take the one that looks most like it")
    pick = dict(top, why=top['palette'] + '; the same as lettering sets it' if top.get('palette') else
                (f"the nearest of the library to the raw's stroke, {stroke} leaning {round(st['slant'])}°: {top['score']} off, its weight "
                 f"{top['weight']} of the raw's, {sfxfit.weight_said(top['weight'])}"
                 + (f"; a match ({sfxfit.CLOSE} or less)" if h['close'] else f"; none of the library is a match ({sfxfit.CLOSE} or less), this is still the nearest")))
    return {'pick': pick, 'measured': {'letter_height': round(st['h'], 1), 'angle': a.get('angle'), 'angle_sure': a.get('sure', False),
                                       'stroke': stroke, 'weight': round(st['sw'], 3),
                                       'lean': round(st['slant'], 1), 'outlined': m['outlined'], 'small_letters': sfxfit.raw_lower([m])},
            'fonts': fonts, 'close': h['close'],
            'said': (f"use {top['family']}, {pick['why']}. Keep it unless font_samples shows one clearly closer in stroke, weight and "
                     "form; a lighter, thinner one never is. The others follow by score (lower is closer), each with its weight over the "
                     "raw's (under 0.7 much lighter)")}


def find_fonts(project, query=''):
    q = (query or '').lower()
    # by family, or by the file's name (the rules name files: "Latin Anime Ice" is the family Latin Anime Ace)
    fams = sorted({f for f, p in P.font_index() if q in f.lower() or q in os.path.basename(str(p)).lower()})
    fam_of = {P.font_file(p): f for f, p in P.font_index()}
    roles = {r: fam_of.get(P.font_file(p), os.path.splitext(os.path.basename(p))[0]) for r, p in P.font_roles(project).items()}
    files = {}
    for f, fp in P.font_index():
        files.setdefault(f, fp)
    lacks = {f: m for f in fams[:40] for m in [lacks_spanish(str(files.get(f, '')))] if m}
    out = {'matches': fams[:40], 'more': max(0, len(fams) - 40), 'work_roles': roles}
    if lacks:
        out['lacks'] = lacks
        out['lacks_said'] = 'these have no glyph for the letters said: never for a text that has them (Spanish and Portuguese need á é í ó ú ñ ¡ ¿)'
    return out


def glyphs_said(family, text):
    """A CHECK when the text has letters its font has no glyph for (they'd show as another font's, or not at all)."""
    miss = P.font_lacks_for(family, text)
    return f" CHECK font: {family} has no glyph for {' '.join(miss)}, which this text has: another font (find_fonts says them in `lacks`)" if miss else ''


def lacks_spanish(path):
    return P.font_lacks(path)


FONT_SAMPLES = 10  # fonts in one font_samples picture


def items_map(img, items, rejected=()):
    """The raw (BGR) with every item's letters box in red and its number beside it (a rejected one in grey), at most
    1600 px a side -> the picture."""
    k = min(1.0, 1600 / max(img.shape[:2]))
    out = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    fs = max(0.6, out.shape[1] / 1100)
    for it, colour in [(x, (150, 150, 150)) for x in rejected if x.get('text_box') and x.get('n') is not None] + [(x, (0, 0, 230)) for x in items]:
        x0, y0, x1, y1 = [int(v * k) for v in it['text_box']]
        cv2.rectangle(out, (x0, y0), (x1, y1), colour, 2)
        label = str(it['n'])
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        lx, ly = max(0, x0 - 2), max(th + 6, y0 - 4)
        cv2.rectangle(out, (lx, ly - th - 6), (lx + tw + 8, ly + 2), colour, -1)
        cv2.putText(out, label, (lx + 4, ly - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def reject_said(got, reject, unreject):
    """detect's reject / unreject answered in words from the page after it (detect_reject's `got`): which items are
    rejected now, for everyone on the page, and how each comes back."""
    out_n = sorted(int(r['n']) for r in got.get('rejected') or [] if r.get('n') is not None)
    rj, un = sorted(int(n) for n in reject), sorted(int(n) for n in unreject)
    said = []
    if rj:
        said.append(f"rejected {', '.join(map(str, rj))}: not lettering, for everyone on the page (not cleaned, not lettered; review flags letters of theirs left on the clean); "
                    f"detect {{\"unreject\":{json.dumps(rj)}}} puts them back")
    if un:
        said.append(f"put back {', '.join(map(str, un))}: lettering again")
    return '; '.join(said) + f". Rejected now: {', '.join(map(str, out_n)) or 'none'}"


def server_tool(project, ch, pg, name, args):
    """A measuring tool for the browser's agent (page.py agent-tool): coordinates in document px, `scale` = document
    px per raw px."""
    k = float(args.get('scale') or 1)
    if name == 'review':
        # the page judged against the raw, item by item, read-only (review.py): its verdict, each problem's fix, one picture
        import review
        # (a dismiss here is kept too: QP2's dn p002 got `dismissed: []`, the false alarm never set aside)
        dismissed, held = review.dismiss(project, ch, pg, args['dismiss'], str(args.get('by') or 'agent')) if args.get('dismiss') else (None, [])
        out = review.review(project, ch, pg, dict(args, items=args.get('items') or ([args['n']] if args.get('n') is not None else None), keep_rows=True))
        rows = out.pop('rows', None)
        if dismissed is not None:
            out['dismissed'] = dismissed
        if held:
            out['not_dismissed'] = review.held_said(held, rows, args.get('lang') or flow.base_lang(project))
        return out
    args = flow.measure_args(project, ch, pg, name, args)
    if name == 'detect':
        # the page's balloons and lettering found by code and the small layout model (no cost), raw px: an outside
        # agent's first look; `reject` / `unreject` mark items as no lettering for everyone on the page
        if args.get('reject') or args.get('unreject'):
            warn = flow.translatable_warning(P.detect_page(project, ch, pg, log=lambda *a: None)['items'], args.get('reject') or ())
            got = P.detect_reject(project, ch, pg, args.get('reject') or (), args.get('unreject') or (), by=str(args.get('by') or 'agent')[:60], log=lambda *a: None)
            # (said first: q12's agent could not tell from detect's whole page that its reject was kept)
            return {'done': reject_said(got, args.get('reject') or (), args.get('unreject') or ()), **({'warning': warn} if warn else {}), **got}
        if args.get('split') or args.get('unsplit'):
            sp = args.get('split') or {}
            got = P.detect_split(project, ch, pg, sp.get('n'), sp.get('boxes') or (), sp.get('texts') or (), args.get('unsplit') or (), by=str(args.get('by') or 'agent')[:60], log=lambda *a: None)
            new = next((it.get('split') for it in got['items'] if sp and int(it['n']) == int(sp.get('n', -1))), None)
            said = (f"item {sp['n']} is {len(sp['boxes'])} items now: {sp['n']} (the first box) and {new} (the others, in order), each with its own entry, clean and text. " if sp else '') \
                + (f"splits of {list(args.get('unsplit'))} taken back. " if args.get('unsplit') else '') + 'Every other n stays; {"unsplit":[n]} takes a split back'
            return {'done': said, **got}
        if args.get('merge') or args.get('unmerge'):
            got = P.detect_merge(project, ch, pg, args.get('merge') or (), args.get('unmerge') or (), by=str(args.get('by') or 'agent')[:60], log=lambda *a: None)
            m = [int(n) for n in args.get('merge') or ()]
            said = (f"items {m} are one now, item {m[0]} (its box their union, its words theirs in order): one entry of the guion, one clean, one text. " if m else '') \
                + (f"merges of {list(args.get('unmerge'))} taken back. " if args.get('unmerge') else '') + 'Every other n stays; {"unmerge":[n]} takes a merge back'
            return {'done': said, **got}
        fresh = not os.path.exists(os.path.join(P.proj_dir(project), '.capikoma', 'detect', ch, f'{pg}.order.json'))
        got = P.detect_page(project, ch, pg, log=lambda *a: None)
        if fresh:
            # (the page's first reading: a title over its narration read as one item is two; a split a person takes back
            # stays taken back)
            for n_, boxes_ in P.height_splits(got['items']):
                try:
                    got = P.detect_split(project, ch, pg, n_, boxes_, (), (), by='auto', log=lambda *a: None)
                except ValueError:
                    pass
        if args.get('map'):
            # (the raw with each item's letters box and its number on it: which item is which at one look)
            got = {**got, 'image': _b64(items_map(cv2.imread(P.raw_path(project, ch, pg)), got['items'], got.get('rejected') or []))}
        return got
    raw = cv2.imread(P.raw_path(project, ch, pg))
    if name == 'find_balloon':
        # (inside the balloon the layout model saw there, when detect ran on this raw)
        x_, y_ = float(args['x']) / k, float(args['y']) / k
        got = find_balloon(raw, x_, y_, P.detect_balloon_at(project, ch, pg, x_, y_))
        if got:
            got = {'ellipse': [round(v * k) for v in got['ellipse'][:4]] + got['ellipse'][4:] if got['ellipse'] else None,
                   'polygon': [round(v * k) for v in got['polygon']], 'box': [round(v * k) for v in got['box']],
                   **({'note': got['note']} if got.get('note') else {})}
        return got
    if name == 'match_font' and args.get('sfx'):
        got = sfx_match(project, raw, [v / k for v in args['box']], args.get('text') or '', args.get('new_text') or '', ch=ch, pg=pg)
        got['measured']['letter_height'] = round(got['measured']['letter_height'] * k, 1)
        for f in got['fonts']:
            f['size'] = round(f['size'] * k, 1) if f.get('size') else None
        got['pick']['size'] = got['fonts'][0]['size']
        return got
    if name == 'match_font':
        got = match_font(project, ch, pg, raw, [v / k for v in args['box']], args.get('new_text') or '',
                         [[v / k for v in b] for b in args['lines']] if args.get('lines') else None)
        m = got['measured']
        if m.get('letter_height'):
            m['letter_height'] = round(m['letter_height'] * k, 1)
        if m.get('stroke'):
            m['stroke'] = dict(m['stroke'], size=round(m['stroke'].get('size', 0) * k, 1))
        got['fonts'] = [fontfind_scaled(f, k) for f in got['fonts']]
        # (the first of them said as the pick, as a sound's match_font does: an agent reading `pick` found None here
        # and took it for "no font", Fire Punch c002's PUM and ¡TOC!)
        if got['fonts']:
            top = got['fonts'][0]
            got['pick'] = dict(top, why="the closest of the library by the shape of the raw's letters" + ("; one of the work's fonts" if top.get('of_work') else '')
                               + ('' if top.get('close') in (True, 'close', 'very close') else '; none is close: for a sound, ask again with "sfx": true'))
        else:
            got['pick'] = None
            got['said'] = '; '.join(x for x in [got.get('said'), 'no font of the library is near these letters'
                                                + (' and has every letter of new_text' if args.get('new_text') else '') + ': for a sound ask again with "sfx": true, else keep the role\'s font'] if x)
        return got
    if name == 'find_fonts':
        return find_fonts(project, args.get('query', ''))
    if name == 'letter_plan':
        # reletter's measures for the browser: the font (given, or the closest), its size, angle, colour, outline
        import fontpick
        box = [v / k for v in (args.get('measure_box') or args['box'])]
        tilt = float(args['rotate']) if args.get('rotate') is not None else line_tilt(raw, [v / k for v in args['box']])
        m = sign_font(level(raw, box, tilt or 0), box, args.get('original') or args.get('text') or '', args.get('text') or '')
        ff = _font_file_of(args['font']) if args.get('font') else (m['fonts'][0]['font_file'] if m['fonts'] else None)
        if not ff:
            raise ValueError('no font of the library has these letters')
        from PIL import ImageFont
        fam, style = ImageFont.truetype(P.font_file(ff), 100).getname()  # (as Capishot names it, like typeset.py)
        capr = fontpick.cap_ratio(P.font_file(ff))
        me = m['measured']
        wm = word_metrics(raw, box)
        cap = me.get('letter_height') or (wm[0] if wm else None)
        return {'font': fam, 'fontStyle': style, 'font_file': ff, 'size': round(cap / capr * k, 1) if cap and capr else None,
                'rotate': tilt if tilt is not None else (me.get('rotate') or 0), 'color': wm[1] if wm else me.get('color'), 'stroke': dict(me['stroke'], size=round(me['stroke'].get('size', 0) * k, 1)) if me.get('stroke') else None}
    if name == 'font_samples':
        # the raw's lettering (levelled) above the candidate fonts writing the new text: to choose with the eyes
        import fontpick
        from PIL import Image, ImageDraw
        box = [v / k for v in args['box']]
        tilt = line_tilt(raw, box) or 0
        lv = level(raw, box, tilt)
        x0, y0, x1, y1 = [int(v) for v in box]
        crop = lv[max(0, y0):y1, max(0, x0):x1]
        scores, note = {}, ''
        if args.get('fonts'):
            names = args['fonts']
        elif args.get('sfx'):
            # (a sound effect: the SFX, script and brush fonts nearest its stroke, each with its score)
            sm = sfx_match(project, raw, box, args.get('text') or '', args.get('new_text') or '', top=FONT_SAMPLES)
            names = [f['family'] for f in sm['fonts']]
            scores = {f['family']: f['score'] for f in sm['fonts']}
            note = ' ' + sm['said'] + '.'
        else:
            names = [f['family'] for f in match_font(project, ch, pg, raw, box, args.get('new_text') or '')['fonts']]
        rows = [crop]
        labels = ['raw']
        left = []
        for nm in names:
            if len(labels) > FONT_SAMPLES:
                left.append(f'{nm} (more than {FONT_SAMPLES} in one picture: ask again)')
                continue
            try:
                ff = _font_file_of(nm)
                rows.append(fontpick.draw_sample(P.font_file(ff), args.get('new_text') or args.get('text') or 'AaBb', {'color': [0, 0, 0]}, h=max(40, y1 - y0)))
                # (a name found by likeness says which font it is)
                fam = next((f for f, p_ in P.font_index() if str(p_).replace(chr(92), '/').endswith(ff)), ff)
                miss = [c for c in P.font_lacks(P.font_file(ff)).split() if c in (args.get('new_text') or '')]
                labels.append((nm if fam.lower() == str(nm).lower() else f'{nm} (= {fam})') + (f' {scores[nm]}' if nm in scores else '')
                              + (f" (NO GLYPH for {' '.join(miss)}: not for this text)" if miss else '')
                              + (' (the pick)' if scores and len(labels) == 1 else ''))
            except Exception as e:  # noqa: BLE001
                left.append(f'{nm} ({e})')
        w = max(r.shape[1] for r in rows)
        out = []
        for r, lb in zip(rows, labels):
            band = np.full((26, w, 3), 235, np.uint8)
            im = Image.fromarray(band); ImageDraw.Draw(im).text((6, 6), lb[:80], fill=(0, 0, 0)); band = np.array(im)
            pad = np.full((r.shape[0], w - r.shape[1], 3), 255, np.uint8)
            out += [band, np.hstack([r, pad])]
        sheet, _ = _fit(np.vstack(out), 1200)
        return {'image': _b64(sheet), 'text': 'the raw first, then each font: ' + ', '.join(labels[1:]) + ('. Not shown: ' + '; '.join(left) if left else '') + note}
    if name == 'line_angle':
        return {'angle': line_tilt(raw, [v / k for v in args['box']])}
    if name == 'find_panel':
        got = find_panel(raw, float(args['x']) / k, float(args['y']) / k)
        return {'polygon': [round(v * k) for v in got['polygon']], 'box': [round(v * k) for v in got['box']]} if got else None
    if name == 'erase_preview':
        # on the clean view as saved (document px): the shapes and outlines come in document px already
        img = cv2.imread(P.render_path(project, 'clean', ch, pg))
        if img is None:
            raise ValueError('the page has no clean view yet')
        if args.get('fresh', True):
            # erase removes the earlier cleans of its zone first: what it takes is what the raw has there
            img = cv2.resize(raw, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC) if raw.shape[:2] != img.shape[:2] else raw.copy()
        if args.get('raw'):
            # (the agent API works in raw px: the view at the raw's size)
            img = cv2.resize(img, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_AREA)
            args = dict(args, shapes=[_poly(x) if len(x) == 5 else x for x in args['shapes']], keep=[_poly(x) for x in args.get('keep') or []])
        out = erase_preview(img, args['shapes'], args.get('keep') or [], 1)
        text = out[1]['text']
        if args.get('fresh', True):
            text += cleans_words(P.cached_groups(project, ch, pg) or {}, P.zone_mask(args['shapes'], 1, img.shape[:2]) > 0,
                                 (cv2.imread(P.render_path(project, 'clean', ch, pg)).shape[1] / img.shape[1]) if args.get('raw') else 1)
        return {'image': out[0]['source']['data'], 'text': text}
    if name == 'masks':
        # Máxima calidad: the masks page_auto holds for a look, each with its picture and its doubts
        import maskcheck
        return maskcheck.sheet(project, ch, pg, [str(i) for i in args['ids']] if args.get('ids') else None)
    if name == 'text_pieces':
        # the mask model's pieces of text: listed, and their picture
        got = P.page_pieces(project, ch, pg)
        if got is None:
            raise ValueError('the mask model is not available here')
        items = [it for it in P.detect_page(project, ch, pg, log=lambda *a: None).get('items') or [] if it.get('text_box')]
        rows = textmask.listing(got, items)
        pic, f = P.pieces_picture(raw, got, rows, args.get('box'))
        pic, _ = _fit(pic, 1800)
        return {'image': _b64(pic), 'pieces': rows, 'device': got.device,
                'text': f"{len(rows)} pieces of text the mask model found, no item's: {sum('item' not in r for r in rows)}. Green suggested, orange doubted (mostly art, but a big sign's fragments too); each has its id, `box` limits the picture. It also marks art: look, then ai_mask {{\"pieces\":[ids],\"n\":item}}, with strokes for what it missed, then ai_remove."}
    if name == 'ai_mask' and args.get('delete'):
        if not args.get('mask'):
            raise ValueError('delete: give the draft mask\'s id, {"mask": "m2", "delete": true}')
        return {'done': P.aimask_delete(project, ch, pg, args['mask']), 'mask': args['mask']}
    if name == 'ai_mask':
        # an AI mask made or changed (kept with the page, by its maker) on the clean view as saved, and shown
        clean = cv2.imread(P.render_path(project, 'clean', ch, pg))
        if clean is None:
            raise ValueError('the page has no clean view yet')
        if not args.get('raw') and k != 1:
            # (the browser's agent works in document px)
            def sc(v):
                return [sc(x) for x in v] if isinstance(v, list) else v / k
            args = dict(args, **{key: sc(args[key]) for key in ('shapes', 'keep') if args.get(key)},
                        **({'strokes': [dict(st, points=sc(st.get('points') or []), **({'size': st['size'] / k} if st.get('size') else {})) for st in args['strokes']]} if args.get('strokes') else {}))
        meta, pic, text = P.aimask_make(project, ch, pg, raw, clean, args, str(args.get('by') or 'agent')[:60])
        pic, _ = _fit(pic, 1400)
        return {'image': _b64(pic), 'text': text, 'mask': meta['id'], 'px': meta['px'], 'box': meta['box'], 'state': meta['state'], 'n': meta.get('n')}
    raise ValueError(f'unknown tool {name}')


find_balloon = P.find_balloon  # (in page.py: the automatic typesetting uses it too)
