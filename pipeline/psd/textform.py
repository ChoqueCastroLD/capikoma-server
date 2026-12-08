"""A text's form and style as the app's type panel gives them, for an outside agent: its corners (Perspectiva, Libre), the
shape its lines wrap in (Sin ajuste, Caja, Elipse, Libre) and the style of its words (one word's too, a tag's, tracking,
alignment, capitals). All raw px; each still editable type, told to whoever has the page open as a person's change is
(page.tell_op), each answering what it did and the box to compare."""
import json, re

import numpy as np

import page as P

KAPPA = 0.5522847498
EDGES = ('top', 'right', 'bottom', 'left')


def box_quad(b):
    """[x0, y0, x1, y1] as its corners, clockwise from the top left."""
    return [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]


def edge_quad(b, edge, by):
    """Perspectiva, the corners in pairs: the frame `b` with one edge `by` wider on each side (narrower when negative),
    the other as it was."""
    q = box_quad(b)
    if edge not in EDGES:
        raise ValueError(f'edge is one of {", ".join(EDGES)}')
    (i, j), axis = {'top': ((0, 1), 0), 'right': ((1, 2), 1), 'bottom': ((3, 2), 0), 'left': ((0, 3), 1)}[edge]
    q[i][axis] -= by
    q[j][axis] += by
    return q


def bad_quad(q):
    """Why four corners can't be a text's (crossing, turned the other way, no area): words, or None."""
    p = np.array(q, np.float64)
    if p.shape != (4, 2):
        return 'corners are four [x, y]: top left, top right, bottom right, bottom left'
    e = [p[(i + 1) % 4] - p[i] for i in range(4)]
    cross = [float(e[i][0] * e[(i + 1) % 4][1] - e[i][1] * e[(i + 1) % 4][0]) for i in range(4)]
    if min(cross) <= 0:
        return 'the corners must go clockwise from the top left, and not cross'
    return None


def ellipse_knots(b):
    """An ellipse in the box [x0, y0, x1, y1], four smooth points (the app's textshape.rs)."""
    cx, cy, rx, ry = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) / 2, (b[3] - b[1]) / 2
    kx, ky = rx * KAPPA, ry * KAPPA
    k = lambda a, i, o: {'anchor': a, 'in': i, 'out': o, 'smooth': True}
    return [k([cx, b[1]], [cx - kx, b[1]], [cx + kx, b[1]]), k([b[2], cy], [b[2], cy - ky], [b[2], cy + ky]),
            k([cx, b[3]], [cx + kx, b[3]], [cx - kx, b[3]]), k([b[0], cy], [b[0], cy + ky], [b[0], cy - ky])]


def word_range(text, word, nth=1):
    """Where the `nth` time `word` is written in the text, ignoring case: [start, end] in characters. Not there: says what
    the text has."""
    at = [m.start() for m in re.finditer(re.escape(word), text, re.I)]
    if len(at) < max(1, nth):
        raise ValueError(f'«{word}» is not in this text ({len(at)} found): it says {json.dumps(text, ensure_ascii=False)}')
    return [at[max(1, nth) - 1], at[max(1, nth) - 1] + len(word)]


def hidden_letters(info):
    """Letters a shape leaves out, past its last line."""
    chars = len(info.get('text') or '')
    return max(0, chars - max((int(ln.get('end') or 0) for ln in info.get('lines') or []), default=0))


def soft_breaks(text, lines):
    """The text with the lines its wrap made as real line breaks (Sin ajuste keeps what it showed)."""
    out, last = [], 0
    for ln in lines:
        s, e = int(ln.get('start') or 0), int(ln.get('end') or 0)
        out.append(text[s:e].rstrip(' \n'))
        last = e
    return '\n'.join(out) + ('' if last >= len(text) else text[last:])


def _layer(pg_, a):
    lang, name = a['lang'], a.get('name')
    if not name:
        raise ValueError('say which text: n (its item) or name')
    t = P.find(P.tree(pg_.c), f'lang_{lang}', name)
    if t is None:
        raise ValueError(f'no text {name} in lang_{lang}')
    return lang, name, t


def _said(pg_, lang, lid, **more):
    """What a change answers: the letters as drawn now, raw px, and the box to look at."""
    s = pg_.s
    info = pg_.c.run('type.info', layer=lid) or {}
    b = info.get('bounds') or [0, 0, 0, 0]
    raw = [round(v / s, 1) for v in b]
    m = 20
    box = [max(0, round(raw[0] - m)), max(0, round(raw[1] - m)), min(pg_.W, round(raw[2] + m)), min(pg_.H, round(raw[3] + m))]
    out = {'bounds_raw': raw, 'still_type': True, 'look': f'compare?view={lang}&box={",".join(str(v) for v in box)}', **more}
    if raw[0] < -1 or raw[1] < -1 or raw[2] > pg_.W + 1 or raw[3] > pg_.H + 1:
        out['note'] = f"its letters leave the page ({pg_.W} x {pg_.H}): bring them in"
    return out, info


def with_corners(c, texts, s, lang):
    """list_texts' rows, those in perspective with their corners (top left, clockwise) and flat_frame [x0, y0, x1, y1] (the
    frame the corners map, in the text's own space), raw px: what text_perspective's corners read back."""
    group = next((l for l in c.call('doc.inspect', textStyle=True).get('layers') or [] if l.get('name') == f'lang_{lang}'), {})
    said = {n.get('name'): ((n.get('text') or {}).get('style') or {}).get('perspective') for n in group.get('children') or []}
    for t in texts:
        ps = said.get(t.get('name'))
        if ps:
            t['corners'] = [[round(x / s, 1), round(y / s, 1)] for x, y in ps['quad']]
            t['flat_frame'] = [round(v / s, 1) for v in ps['frame']]
    return texts


def perspective(pg_, a):
    """text_perspective: corners (Libre), edge + by (Perspectiva, in pairs), or flat."""
    lang, name, t = _layer(pg_, a)
    c, s = pg_.c, pg_.s
    path = f'lang_{lang}/{name}'
    corners = a.get('corners')
    if corners is not None:
        no = bad_quad(corners)
        if no:
            raise ValueError(no)
    elif not a.get('flat') and not a.get('edge'):
        raise ValueError('say corners [[x, y] x 4], or edge and by, or flat: true')
    # (flat first: its frame is what the numbers start from, whatever it had before)
    drawn = box_quad([float(v) for v in (c.run('type.info', layer=t['id']) or {}).get('bounds') or [0, 0, 1, 1]])
    P.apply_live(c, {'layer': path, 'kind': 'props', 'data': {'perspective': {'quad': drawn, 'flat': True}}})
    b = (c.run('type.info', layer=t['id']) or {}).get('bounds') or [0, 0, 0, 0]
    b = [float(v) for v in b]
    was = box_quad(b)
    if a.get('flat'):
        P.tell_op({'layer': path, 'kind': 'props', 'data': {'perspective': {'quad': was, 'flat': True}}})
        out, _ = _said(pg_, lang, t['id'], perspective='none')
        return json.dumps(out, ensure_ascii=False)
    q = [[float(x) * s, float(y) * s] for x, y in corners] if corners is not None else edge_quad(b, a['edge'], float(a.get('by') or 0) * s)
    no = bad_quad(q)
    if no:
        raise ValueError(f'by is too much for this text: {no}')
    ps = {'quad': q}
    P.apply_live(c, {'layer': path, 'kind': 'props', 'data': {'perspective': ps}})
    P.tell_op({'layer': path, 'kind': 'props', 'data': {'perspective': ps}})
    out, _ = _said(pg_, lang, t['id'], perspective='corners' if corners is not None else 'pairs',
                   corners=[[round(x / s, 1), round(y / s, 1)] for x, y in q], flat_box=[round(v / s, 1) for v in b])
    return json.dumps(out, ensure_ascii=False)


def _frame_box(info):
    """The letters' box in the text's own space (a turned text's box turns with it), as [x0, y0, x1, y1], and its matrix."""
    tf = (info.get('transform') or [1, 0, 0, 1, 0, 0])[:6]
    a, b, c_, d, e, f = [float(v) for v in tf]
    det = a * d - b * c_
    x0, y0, x1, y1 = [float(v) for v in info.get('bounds') or [0, 0, 0, 0]]
    pts = []
    for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        dx, dy = x - e, y - f
        pts.append(((d * dx - c_ * dy) / det, (a * dy - b * dx) / det) if det else (dx, dy))
    return [min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)], (a, b, c_, d, e, f)


def shape(pg_, a):
    """text_shape: point (Sin ajuste), box (Caja), ellipse (Elipse), free (Libre, its points)."""
    lang, name, t = _layer(pg_, a)
    c, s, lid = pg_.c, pg_.s, t['id']
    path = f'lang_{lang}/{name}'
    want = a.get('shape')
    if want not in ('point', 'box', 'ellipse', 'free'):
        raise ValueError('shape is point, box, ellipse or free')
    info = c.run('type.info', layer=lid) or {}
    tb, (ma, mb, mc, md, me, mf) = _frame_box(info)
    doc = lambda x, y: [ma * x + mc * y + me, mb * x + md * y + mf]
    given = [float(v) * s for v in a['box']] if a.get('box') else None
    before = [float(v) for v in info.get('bounds') or [0, 0, 0, 0]]
    tell = lambda kind, data: P.tell_op({'layer': path, 'kind': kind, 'data': data})
    if want == 'point':
        text = soft_breaks(info.get('text') or '', info.get('lines') or [])
        if text != info.get('text'):
            c.run('type.edit', layer=lid, text=text)
            tell('text', {'text': text})
        c.run('type.setStyle', layer=lid, hyphenate=False)
        tell('style', {'hyphenate': False})
        al = ((info.get('paragraphs') or [{}])[0].get('style') or {}).get('align')
        ax = tb[2] if al == 'Right' else tb[0] if al in (None, 'Left') else (tb[0] + tb[2]) / 2
        p = doc(ax, tb[1])
        c.run('type.edit', layer=lid, point=p)
        tell('props', {'point': p})
    else:
        # (in Caja a word is cut at the edge; in an Elipse or Libre, only one wider than its line)
        q = {'hyphenate': True, 'language': lang, 'hyphenateMinWord': None if want == 'box' else 99}
        c.run('type.setStyle', layer=lid, **q)
        tell('style', q)
    if want == 'box':
        mx, my = (tb[2] - tb[0]) * 0.03, (tb[3] - tb[1]) * 0.03
        o = doc(tb[0] - mx, tb[1] - my)
        bx = [round(given[0]), round(given[1]), round(given[2] - given[0]), round(given[3] - given[1])] if given else \
            [round(o[0]), round(o[1]), max(1, round(tb[2] - tb[0] + 2 * mx)), max(1, round(tb[3] - tb[1] + 2 * my))]
        if bx[2] < 1 or bx[3] < 1:
            raise ValueError('box is [x0, y0, x1, y1], raw px')
        c.run('type.edit', layer=lid, box=bx)
        tell('props', {'box': bx})
    elif want in ('ellipse', 'free'):
        pts = a.get('points')
        if want == 'free' and pts is not None and len(pts) < 3:
            raise ValueError('points are 3 or more [x, y], raw px, the contour in order')
        # (what doesn't fit in a shape is hidden: as big as it takes for every letter, unless you said where)
        for grow in ((1.0,) if given or pts else (1.1, 1.25, 1.42, 1.6, 1.8, 2.1, 2.5, 3.0)):
            if pts:
                knots = [[float(x) * s, float(y) * s] for x, y in pts]
            elif given:
                knots = ellipse_knots(given) if want == 'ellipse' else box_quad(given)
            else:
                cx, cy, rx, ry = (tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2, (tb[2] - tb[0]) / 2 * grow, (tb[3] - tb[1]) / 2 * grow
                e = [cx - rx, cy - ry, cx + rx, cy + ry]
                k0 = ellipse_knots(e) if want == 'ellipse' else box_quad(e)
                knots = [{**k, 'anchor': doc(*k['anchor']), 'in': doc(*k['in']), 'out': doc(*k['out'])} for k in k0] if want == 'ellipse' else [doc(*p) for p in k0]
            c.run('type.edit', layer=lid, path={'subpaths': [{'closed': True, 'knots': knots}]}, vertical='center')
            if not hidden_letters(c.run('type.info', layer=lid) or {}):
                break
        tell('props', {'area': knots})
    if want in ('point', 'box') and not given:
        # (its words where they were)
        now = [float(v) for v in (c.run('type.info', layer=lid) or {}).get('bounds') or before]
        d = [(before[0] + before[2] - now[0] - now[2]) / 2, (before[1] + before[3] - now[1] - now[3]) / 2]
        if abs(d[0]) >= 1 or abs(d[1]) >= 1:
            c.run('type.edit', layer=lid, move=d)
            tell('props', {'dx': d[0], 'dy': d[1]})
    out, now = _said(pg_, lang, lid, shape=want)
    out['lines'] = [(now.get('text') or '')[int(ln.get('start') or 0):int(ln.get('end') or 0)].rstrip('\n') for ln in now.get('lines') or []]
    left = hidden_letters(now)
    if left:
        out['hidden_letters'] = left
        out['note'] = f"{left} letters don't fit in this shape and are hidden: make it bigger or the letters smaller"
    return json.dumps(out, ensure_ascii=False)


STYLE_KEYS = {'bold': 'fauxBold', 'italic': 'fauxItalic', 'tracking': 'tracking', 'hscale': 'horizontalScale', 'vscale': 'verticalScale',
              'color': 'color', 'underline': 'underline', 'strike': 'strikethrough', 'baseline': 'baseline', 'caps': 'caps'}


def tag_of(project, name):
    """A tag of the work (script.py): None when it isn't there."""
    import script
    norm = lambda s: re.sub(r'\W', '', str(s)).casefold()
    return next((t for t in script.tags(P.proj_dir(project)) if norm(t.get('name')) == norm(name)), None)


def fill_said(g):
    """text_style's `gradient` as an op says it: {kind, angle, stops: [[0..1, "#rrggbb"], ...]}; null: back to its colour."""
    if not g:
        return None
    stops = sorted([float(at), str(h).lower()] for at, h in g.get('stops') or [])
    if len(stops) < 2 or not all(0 <= at <= 1 and re.fullmatch(r'#[0-9a-f]{6}', h) for at, h in stops):
        raise ValueError('gradient: at least two stops, [[0, "#ffcc00"], [1, "#ff3300"]]: where (0 to 1) and which colour')
    kind = g.get('kind') or 'linear'
    if kind not in ('linear', 'radial'):
        raise ValueError('gradient: kind is linear or radial')
    return {'kind': kind, 'angle': float(g.get('angle', 90)), 'stops': stops}


def shadow_said(sh, s):
    """text_style's `shadow` as an op says it, its px the page's (`s`: raw px to the page's); null: none."""
    if not sh:
        return None
    return {'color': sh.get('color') or '#000000', 'opacity': float(sh.get('opacity', 100)), 'angle': float(sh.get('angle', 135)),
            'distance': float(sh.get('distance') or 0) * s, 'blur': float(sh.get('blur') or 0) * s, 'spread': float(sh.get('spread') or 0)}


# ---------------------------------------------------------------- a tag's look, as textstyle.rs has it

PLAIN_TAG = {'font': 'Inter', 'size': 12.0, 'color': '#000000', 'stroke': {'color': '#ffffff', 'width': 0.0}, 'align': 'center', 'case': 'como está'}
CAPS = 'MAYÚSCULAS'


def tag_keys(t):
    """What a tag says of a text's characters, as type.setStyle's keys (textstyle.rs tag_keys)."""
    import agent
    k = {}
    f = t.get('font')
    if f:
        try:
            k['font'], face = agent.served_font(f)
            if face:
                k['fontStyle'] = face
        except (SystemExit, OSError):
            k['font'] = f
    k.update({'color': t.get('color') or '#000000', 'fauxBold': bool(t.get('bold')), 'fauxItalic': bool(t.get('italic')), 'caps': 'all' if t.get('case') == CAPS else 'normal'})
    return k


def tag_stroke(t):
    """A tag's outline as a change says it (a width of 0: none; textstyle.rs tag_stroke, stroke_said)."""
    st = t.get('stroke') or {}
    w = float(st.get('width') or 0)
    return {'width': w, 'color': st.get('color') or '#ffffff'} if w > 0 else {'width': 0.0, 'color': '#ffffff'}


def tag_change(old, new):
    """What a change of a tag from `old` to `new` asks of its texts, a `style` op's data (textstyle.rs tag_change, the app's
    Guardar en): the keys that changed, and in `from` what they said: only what still says that follows."""
    a, b = tag_keys(old), tag_keys(new)
    to, fr = {}, {}
    for k, v in b.items():
        if a.get(k) != v:
            to[k], fr[k] = v, a.get(k)
    if 'font' in to and 'fontStyle' not in to:
        to['fontStyle'] = 'Regular'
    x, y = old.get('size'), new.get('size')
    if isinstance(x, (int, float)) and isinstance(y, (int, float)) and abs(x - y) > 0.001:
        to['size'], fr['size'] = round(float(y), 3), round(float(x), 3)
    al = lambda t: t.get('align') or 'center'
    if al(old) != al(new):
        to['align'], fr['align'] = al(new), al(old)
    if tag_stroke(old) != tag_stroke(new):
        to['stroke'], fr['stroke'] = tag_stroke(new), tag_stroke(old)
    for k in ('gradient', 'shadow'):
        if (old.get(k) or None) != (new.get(k) or None):
            to[k], fr[k] = new.get(k) or None, old.get(k) or None
    return dict(to, **{'from': fr}) if to else {}


def look_of(row, node, old):
    """A tag with a text's whole look: `row`, its row in layer_tree; `node`, its doc.inspect one; `old`, the tag as it is or {}."""
    st = row.get('style') or {}
    fam = next((p for f, p in P.font_index() if f == st.get('font') and same_face(p, st.get('fontStyle'))), None) or next((p for f, p in P.font_index() if f == st.get('font')), None)
    file = str(fam).replace(chr(92), '/').split('/fuentes/', 1)[-1] if fam else st.get('font') or ''
    out = dict(old, font=file, soft_font=False, color=st.get('color') or '#000000', bold=bool(st.get('fauxBold')), italic=bool(st.get('fauxItalic')),
               align=st.get('align') or 'center', case=CAPS if st.get('caps') == 'allcaps' or st.get('caps') == 'all' else (old.get('case') or 'como está'), look=True)
    # (a font unchanged stays the file it was: two files may share a family)
    if old.get('font') and tag_keys(old).get('font') == st.get('font') and tag_keys(old).get('fontStyle') == st.get('fontStyle'):
        out['font'] = old['font']
    have = P.stroke_of(node)
    out['stroke'] = {'width': float(have['width']), 'color': have['color']} if have else {'width': 0.0, 'color': '#ffffff'}
    for k in ('gradient', 'shadow'):
        out.pop(k, None)
        if st.get(k):
            out[k] = st[k]
    return out


def same_face(path, face):
    """Whether a library file is that face of its family."""
    import agent
    try:
        return agent.served_font(path)[1] == (face or '')
    except (SystemExit, OSError):
        return False


def followers(pg_, lang, name, change, skip):
    """This page's texts that say tag `name` and would take `change` (page.follow_text's rule), `skip` apart. -> their item numbers."""
    import flow
    import script
    c, out = pg_.c, []
    nodes = None
    for n, tag in script.item_tags(P.proj_dir(pg_.project), pg_.ch, pg_.pg, lang).items():
        if script.norm_tag(tag) != script.norm_tag(name):
            continue
        for nm in flow.text_names(pg_, lang, n):
            t = P.find(P.tree(c), f'lang_{lang}', nm)
            if nm == skip or t is None:
                continue
            info = c.run('type.info', layer=t['id']) or {}
            span = lambda r: (int(r.get('start', 0)), int(r.get('end', 0)))
            runs = [(*span(r), P.char_style_keys(r.get('style') or {})) for r in info.get('runs') or []]
            paras = [(*span(r), {'align': P.LIVE_ALIGN.get((r.get('style') or {}).get('align'), 'left')}) for r in info.get('paragraphs') or []]
            hit = bool(P.follow_parts(len(info.get('text') or ''), runs, paras, change))
            if not hit and any(k in change for k in ('stroke', 'gradient', 'shadow')):
                nodes = nodes if nodes is not None else {x.get('id'): x for x in P.walk_layers(c.call('doc.inspect', textStyle=True).get('layers') or [])}
                node = nodes.get(t['id']) or {}
                hit = ('stroke' in change and P.stroke_follows(P.stroke_of(node), (change.get('from') or {}).get('stroke'))) \
                    or any(k in change and P.fx_follows(node, k, (change.get('from') or {}).get(k)) for k in ('gradient', 'shadow'))
            if hit:
                out.append(n)
    return sorted(set(out))


def tag_from_text(pg_, a):
    """A text's whole look saved in a tag of the work, new or not (the app's Guardar en, Nueva etiqueta). The server writes the tag
    and sends its change to the texts that follow it, when this call ends (src/projectcfg.rs tag_saved); the PSD doesn't change here."""
    import review
    lang, name, t = _layer(pg_, a)
    tag = str(a.get('tag') or '').strip()
    if not tag:
        raise ValueError('say which tag: tag, the name of one of the work\'s or of a new one (GET tags lists them)')
    c = pg_.c
    row = next((x for x in (P.layer_tree(c).get(f'lang_{lang}') or {}).get('children', []) if x.get('name') == name), None)
    node = next((x for x in P.walk_layers(c.call('doc.inspect', textStyle=True).get('layers') or []) if x.get('id') == t['id']), {})
    if row is None or (row.get('kind') != 'Type'):
        raise ValueError(f'{name} is no text')
    was = tag_of(pg_.project, tag)
    old = was or dict(PLAIN_TAG, name=tag)
    n = P.fragment_n(name)
    role = a.get('role') or (was or {}).get('role') or role_of_entry(pg_, lang, n) or 'dialogue'
    new = look_of(row, node, dict(old, name=(was or {}).get('name') or tag, role=role))
    size = a.get('size')
    if size == 'auto':
        new['size'] = 'auto'
    elif size == 'this':
        new['size'] = float(row['style'].get('size') or 0)
    elif isinstance(size, (int, float)) and not isinstance(size, bool):
        new['size'] = float(size)
    else:
        new['size'] = (was or {}).get('size', 'auto')
    m = review.memo(pg_.project, pg_.ch, pg_.pg)
    if 'leading' in (m.get('off_tag') or {}).get(str(n), []):
        inf = c.run('type.info', layer=t['id']) or {}
        st = ((inf.get('runs') or [{}])[0] or {}).get('style') or {}
        if st.get('leading_pt') and st.get('size_pt'):
            new['leading'] = round(float(st['leading_pt']) / float(st['size_pt']), 3)
    change = tag_change(old, new)
    here = followers(pg_, lang, new['name'], change, name) if change else []
    if (m.get('off_tag') or {}).pop(str(n), None) is not None:
        review.memo_save(pg_.project, pg_.ch, pg_.pg, m)
    look = {k: new.get(k) for k in ('font', 'size', 'color', 'stroke', 'gradient', 'shadow', 'align', 'case', 'bold', 'italic', 'leading') if new.get(k) not in (None, False)}
    return json.dumps({'summary': f"{new['name']} {'updated' if was else 'made'} from {name}", 'tag': new['name'], 'look': look, 'followed_here': here,
                       'tag_save': {'tag': new, 'change': change, 'layer': f'lang_{lang}/{name}', 'lang': lang}}, ensure_ascii=False)


def role_of_entry(pg_, lang, n):
    """The role of the tag item n's entry says."""
    import script
    if n is None:
        return None
    tag = script.item_tags(P.proj_dir(pg_.project), pg_.ch, pg_.pg, lang).get(int(n))
    return (tag_of(pg_.project, tag) or {}).get('role') if tag else None


# what a text keeps of its tag's look when it's asked for: a saved tag's look wins over the raw's in lettering
OFF_KEYS = {'font': 'font', 'bold': 'fauxBold', 'italic': 'fauxItalic', 'color': 'color', 'caps': 'caps', 'stroke': 'stroke', 'gradient': 'gradient', 'shadow': 'shadow', 'align': 'align', 'leading': 'leading'}


def off_keys(row, tag):
    """What differs from its tag in a text's row of layer_tree, in the words an agent reads (textstyle.rs what_differs, the size apart)."""
    st, want, out = row.get('style') or {}, tag_keys(tag), []
    # (a soft font is only the role's: lettering takes another when the raw's letters are another form, and that's no leaving it)
    if want.get('font') and not tag.get('soft_font') and P.font_key(st.get('font')) != P.font_key(want['font']):
        out.append('font')
    if not P.near_color(str(st.get('color') or '#000000'), want['color']):
        out.append('color')
    if bool(st.get('fauxBold')) != want['fauxBold']:
        out.append('bold')
    if bool(st.get('fauxItalic')) != want['fauxItalic']:
        out.append('italic')
    for k in ('gradient', 'shadow'):
        if bool(st.get(k)) != bool(tag.get(k)):
            out.append(k)
    if (st.get('align') or 'center') != (tag.get('align') or 'center'):
        out.append('align')
    return out


def off_said(row, tag, what):
    """What off_keys found, in words: "bold: the tag no, this text yes"."""
    st, want, out = (row or {}).get('style') or {}, tag_keys(tag), []
    yes = lambda v: 'yes' if v else 'no'
    for k in what:
        if k == 'font':
            out.append(f"font: the tag {want.get('font')}, this text {st.get('font')}")
        elif k == 'color':
            out.append(f"colour: the tag {want.get('color')}, this text {st.get('color')}")
        elif k == 'bold':
            out.append(f"bold: the tag {yes(want.get('fauxBold'))}, this text {yes(st.get('fauxBold'))}")
        elif k == 'italic':
            out.append(f"italic: the tag {yes(want.get('fauxItalic'))}, this text {yes(st.get('fauxItalic'))}")
        elif k == 'align':
            out.append(f"alignment: the tag {tag.get('align') or 'center'}, this text {st.get('align') or 'center'}")
        else:
            out.append(f'{k}: changed on this text')
    return ', '.join(out)


def off_tag(project, ch, pg, lang, groups):
    """The texts that left their tag, as the app's mark says it: those someone restyled (a person, edit_text, text_style) that differ from
    it. -> {count, items: [{n, tag, what}], said} or None."""
    import flow
    import review
    import script
    work = P.proj_dir(project)
    own = (review.memo(project, ch, pg).get('off_tag') or {})
    rows = {}
    for e, n, _ in script.entries_by_item(work, ch, pg, lang):
        if n is not None and (e.get('styled') or str(n) in own):
            rows[int(n)] = e.get('tag') or 'TEXTO'
    if not rows:
        return None
    kids = {x.get('name'): x for x in (groups.get(f'lang_{lang}') or {}).get('children', []) if x.get('kind') == 'Type'}
    out = []
    for n, tag in sorted(rows.items()):
        t = tag_of(project, tag)
        row = next((x for nm, x in kids.items() if P.fragment_n(nm) == n), None)
        what = off_keys(row, t) if t and row else []
        # (what a layer's row doesn't say, by who changed it)
        what += [k for k in own.get(str(n), []) if k in ('stroke', 'caps', 'leading') and k not in what]
        if what:
            out.append({'n': n, 'tag': t['name'], 'what': what, 'differs': off_said(row, t, what), 'save': f'tag_from_text {{"n":{n},"tag":"{t["name"]}"}}'})
    if not out:
        return None
    each = '; '.join(f"item {x['n']} left {x['tag']} ({x['differs']})" for x in out)
    return {'count': len(out), 'items': out, 'said': f"{each}. No problem if it's an exception, nothing to do; it matters only if that kind of text should look so: its other texts and later pages "
            f"keep the tag's look unless its `save` call makes this the tag's ({out[0]['save']})"}


def left_tag_note(pg_, lang, n, a):
    """A change of a text's look with edit_text or text_style: noted for review's count, and the one call that saves it in its tag. -> the words or ''."""
    import flow
    import review
    import script
    own = [k for k in ('font', 'bold', 'italic', 'color', 'stroke', 'gradient', 'shadow', 'caps', 'align', 'leading') if k in a]
    if n is None or not own or a.get('tag') or a.get('word') or a.get('range'):
        return ''
    tag = script.item_tags(P.proj_dir(pg_.project), pg_.ch, pg_.pg, lang).get(int(n))
    if not tag or not flow.text_names(pg_, lang, n):
        return ''
    m = review.memo(pg_.project, pg_.ch, pg_.pg)
    got = m.setdefault('off_tag', {}).setdefault(str(n), [])
    got.extend(k for k in own if k not in got)
    review.memo_save(pg_.project, pg_.ch, pg_.pg, m)
    return (f"This text left its tag {tag} ({', '.join(own)}): fine for an exception; for every text of that kind, here and on later pages, "
            f'tag_from_text {{"n":{int(n)},"tag":"{tag}"}} saves it there.')


def look_now(pg_, lang, name):
    """What a text's look says beyond its font and size, for look_back after it's lettered again."""
    c = pg_.c
    lid = P.find(P.tree(c), f'lang_{lang}', name)['id']
    keys = P.char_style_keys(((((c.run('type.info', layer=lid) or {}).get('runs') or [{}])[0] or {}).get('style') or {}))
    row = next((x for x in (P.layer_tree(c).get(f'lang_{lang}') or {}).get('children', []) if x.get('name') == name), {})
    node = next((x for x in P.walk_layers(c.call('doc.inspect', textStyle=True).get('layers') or []) if x.get('id') == lid), {})
    rs = row.get('style') or {}
    have = P.stroke_of(node)
    return {**{k: keys.get(k) for k in ('color', 'fauxBold', 'fauxItalic', 'caps', 'tracking', 'verticalScale', 'baselineShift', 'underline', 'strikethrough')},
            'align': rs.get('align') or 'center', 'stroke': {'width': float(have['width']), 'color': have['color']} if have else None, 'gradient': rs.get('gradient') or None, 'shadow': rs.get('shadow') or None}


def look_changes(was, now):
    """What look_now said before and doesn't now. -> {key: its value then}."""
    out = {}
    for k, v in was.items():
        w = now.get(k)
        if k == 'color':
            if v and w and not P.near_color(str(v), str(w)):
                out[k] = v
        elif k in ('tracking', 'verticalScale', 'baselineShift'):
            if abs(float(v or 0) - float(w or 0)) > 0.01:
                out[k] = v if v is not None else 0
        elif k == 'stroke':
            if (v or {}).get('color') != (w or {}).get('color') or abs(float((v or {}).get('width') or 0) - float((w or {}).get('width') or 0)) > 0.05:
                out[k] = v
        elif v != w:
            out[k] = v
    return out


def look_back(pg_, lang, name, was):
    """A text lettered again takes back what it had (look_now), where lettering read something else from the raw."""
    c = pg_.c
    lid = P.find(P.tree(c), f'lang_{lang}', name)['id']
    path = f'lang_{lang}/{name}'
    back = look_changes(was, look_now(pg_, lang, name))
    keys = {k: v for k, v in back.items() if k not in ('stroke', 'gradient', 'shadow', 'align')}
    if keys:
        c.run('type.setStyle', layer=lid, **keys)
        P.tell_op({'layer': path, 'kind': 'style', 'data': keys})
    if 'stroke' in back:
        st = back['stroke'] or {'width': 0.0, 'color': '#ffffff'}
        P.set_outline(c, lid, {'size': st['width'], 'color': st['color']}, 1)
        P.tell_op({'layer': path, 'kind': 'style', 'data': {'stroke': st}})
    fx = {k: back[k] for k in ('gradient', 'shadow') if k in back}
    if fx:
        if any(k in fx for k in ('gradient', 'shadow', 'stroke2', 'glow')):
            P.set_text_fx(c, lid, fx)
        P.set_text_layer(c, lid, fx)
        P.tell_op({'layer': path, 'kind': 'style', 'data': fx})
    if 'align' in back:
        c.run('type.setStyle', layer=lid, align=back['align'])
        P.tell_op({'layer': path, 'kind': 'style', 'data': {'align': back['align']}})
    return back


def forget_left(pg_, ns):
    """Items lettered again: what was changed on them by hand is gone with it."""
    import review
    m = review.memo(pg_.project, pg_.ch, pg_.pg)
    if any((m.get('off_tag') or {}).pop(str(n), None) is not None for n in list(ns)):
        review.memo_save(pg_.project, pg_.ch, pg_.pg, m)


def apply_look(pg_, lang, n):
    """Item n's text takes its tag's saved look, what lettering doesn't read from the raw then: colour, outline, fill, shadow, bold, italic, case, alignment, leading."""
    import flow
    import script
    tag = script.item_tags(P.proj_dir(pg_.project), pg_.ch, pg_.pg, lang).get(int(n))
    tg = tag_of(pg_.project, tag) if tag else None
    if not tg or not tg.get('look'):
        return False
    for nm in flow.text_names(pg_, lang, n):
        style(pg_, {'lang': lang, 'name': nm, 'tag': tag, 'look_only': True, **({'leading': tg['leading']} if tg.get('leading') else {})})
    return True


def style(pg_, a):
    """text_style: the style of its words, all or some, only what's said; no re-fit."""
    lang, name, t = _layer(pg_, a)
    c, s, lid = pg_.c, pg_.s, t['id']
    path = f'lang_{lang}/{name}'
    info = c.run('type.info', layer=lid) or {}
    text = info.get('text') or ''
    keys = {STYLE_KEYS[k]: a[k] for k in STYLE_KEYS if a.get(k) is not None}
    for k in ('hscale', 'vscale'):
        if a.get(k) is not None and not 10 <= float(a[k]) <= 400:
            raise ValueError(f'{k} is a share in %: 100 is the font as drawn')
    if a.get('size') is not None:
        keys['size'] = float(a['size']) * s / float(info.get('pxPerPt') or 1)
    if a.get('leading') is not None:
        base = keys.get('size') or ((info.get('runs') or [{}])[0].get('style') or {}).get('size_pt') or 0
        keys['leading'] = float(a['leading']) * float(base)
    if a.get('font'):
        keys['font'] = P.library_family(a['font'])
    stroke, fx = None, {}
    tag = a.get('tag')
    if tag:
        tg = tag_of(pg_.project, tag)
        if tg is None:
            raise ValueError(f'the work has no tag «{tag}» (GET tags lists them; PUT tags makes one)')
        keys.update({'color': tg.get('color') or '#000000', 'fauxBold': bool(tg.get('bold')), 'fauxItalic': bool(tg.get('italic')),
                     'caps': 'all' if tg.get('case') == 'MAYÚSCULAS' else 'normal'})
        # (`look_only`: lettering set its font and size already, fitted)
        if tg.get('font') and not a.get('look_only'):
            keys['font'] = P.library_family(tg['font'])
        if isinstance(tg.get('size'), (int, float)) and not a.get('look_only'):
            keys['size'] = float(tg['size'])
        stroke = tg.get('stroke')
        # (a tag says all of them: one it doesn't have goes)
        fx = {'gradient': tg.get('gradient'), 'shadow': tg.get('shadow'), 'stroke2': tg.get('stroke2') or {'width': 0, 'color': '#000000'}, 'glow': tg.get('glow'),
              'opacity': float(tg['opacity']) if isinstance(tg.get('opacity'), (int, float)) else 100.0, 'orientation': 'vertical' if tg.get('vertical') else 'horizontal'}
    if 'gradient' in a:
        fx['gradient'] = fill_said(a['gradient'])
    if 'shadow' in a:
        fx['shadow'] = shadow_said(a['shadow'], s)
    align = a.get('align') or (tag and tg.get('align'))
    word, rng = a.get('word'), a.get('range')
    if word:
        rng = word_range(text, word, int(a.get('nth') or 1))
    if rng is not None:
        if not (isinstance(rng, list) and len(rng) == 2 and 0 <= rng[0] < rng[1] <= len(text)):
            raise ValueError(f'range is [start, end] in characters; this text has {len(text)}')
        if align or stroke or tag or fx:
            raise ValueError('align, an outline, a gradient, a shadow and a tag are of the whole text: without word or range')
        keys['range'] = [int(rng[0]), int(rng[1])]
    if not keys and not align and not stroke and not fx:
        raise ValueError('nothing to change: say font, size, color, bold, italic, tracking, leading, hscale, vscale, baseline, caps, underline, strike, align, gradient, shadow or tag')
    before = [float(v) for v in info.get('bounds') or [0, 0, 0, 0]]
    if len(keys) > ('range' in keys):
        c.run('type.setStyle', layer=lid, **keys)
        P.tell_op({'layer': path, 'kind': 'style', 'data': keys})
    if stroke:
        st = {'width': float(stroke.get('width') or 0), 'color': stroke.get('color') or '#ffffff'}
        P.set_outline(c, lid, {'size': st['width'], 'color': st['color']}, 1)
        P.tell_op({'layer': path, 'kind': 'style', 'data': {'stroke': st}})
    if fx:
        P.set_text_fx(c, lid, fx)
        P.tell_op({'layer': path, 'kind': 'style', 'data': fx})
    if align:
        c.run('type.setStyle', layer=lid, align=align)
        P.tell_op({'layer': path, 'kind': 'style', 'data': {'align': align}})
        # (a point text hangs from its anchor: the block stays where it was)
        now = [float(v) for v in (c.run('type.info', layer=lid) or {}).get('bounds') or before]
        d = [(before[0] + before[2] - now[0] - now[2]) / 2, 0.0]
        if abs(d[0]) >= 1:
            c.run('type.edit', layer=lid, move=d)
            P.tell_op({'layer': path, 'kind': 'props', 'data': {'dx': d[0], 'dy': 0}})
    now = c.run('type.info', layer=lid) or {}
    runs = [{'text': (now.get('text') or '')[int(r['start']):int(r['end'])], 'font': r['style'].get('font_family'), 'size_raw': round(float(r['style'].get('size_pt') or 0) / s, 1),
             'bold': r['style'].get('faux_bold'), 'italic': r['style'].get('faux_italic'), 'tracking': r['style'].get('tracking'), 'caps': r['style'].get('caps')}
            for r in now.get('runs') or []]
    out, _ = _said(pg_, lang, lid, runs=runs)
    if tag:
        out['note'] = "its look took the tag's; the tag of its guion entry stays: PUT script changes that"
    return json.dumps(out, ensure_ascii=False)
