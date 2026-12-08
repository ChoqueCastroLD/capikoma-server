"""letter_items' own finishing (flow.py): the font closest to the raw for each item, and the ladder that clears a
lettered item's CHECKs before letter_items answers.

- font_hints: each of detect's items' lettering measured on the raw (fontpick: weight, width, lean, the shape of its
  longest line) against the work's role fonts (its tags) and the library's closest fonts. The role's font
  stays unless another is clearly closer to the raw (FONT_MARGIN); a font wider than the raw's letters gets an
  hscale (at least 85). Cached per page by the raw's mtime and the rules' fonts; detect's items carry it as
  `font_hint`.
- settle: a lettered item's checks (the balloon's outline, the panel's border, the page's edge, off-centre, much
  smaller than the raw, lines touching, a hyphen) fixed in a letterer's order: lines broken again to the balloon's
  own shape (its inside, row by row), centred and nudged away from the outline, a size smaller in small steps (not
  under MIN_SIZE of the raw's letters without saying so), a wide font narrowed (hscale >= 85). Each try is planned on
  the balloon's mask first (no render) and the ones that fit are checked on the real view. Only what no try fixed is
  answered, with what was tried. A touch of the outline by the letters' antialias is no CHECK (outline_cross).

Coordinates are raw px."""
import hashlib
import json
import os
import re

import cv2
import numpy as np

import page as P

FONT_MARGIN = 0.3  # how much closer to the raw (score) a font must be than the role's to be taken instead
WORK_MARGIN = 0.2  # (another of the work's own role fonts: a smaller margin)
FONT_POOL = 40  # the library's fonts closest by measures, compared by shape
MIN_HSCALE = 85
MIN_SIZE = 0.9  # of the raw's letter height: smaller only when nothing else fits, and said (the person: "within ~10%")
LAST_SIZE = 0.72  # never smaller than this when said
SOFT_CROSS = 0.025  # letters within the outline's margin up to this share: antialias, no CHECK
CLEAR_RAW = 12  # px the raw's letters keep from their outline from which a text crowding it is a CHECK
CLEAR_NEAR = 3  # px from the outline (its inner edge): letters this close are on it, where the raw's keep CLEAR_RAW (f3's "CAFÉ." 4-6 px from an oval's bottom was judged good)
HINT_V = 24  # (24: dialogue keeps the work's TEXTO font's form (no italic or wide swap); 23: a one-line item the OCR read too little of measured, in the group it is lettered like, and a solid SFX never in a hollow face; 22: a hand font's accents read at the raw's letter height, its stroke weight picks; 21: a ruled page's diary is handwriting, not outlined letters; 20: a tilted outlined caption in small letters a note, in the role's font; 19: side columns in a plain font, small letters in a font that has them; 18: captions on the art keep the work's font for their role; 17: outlined letters on the art measured on their letters alone; 16: the lean by review's measure, outlined captions not handwriting; 15: coloured heavy lettering in sharp display fonts, one group across roles)
# the library's hand-lettered fonts: the team's notes folder, fonts named for a hand, a pen or a diary (outlined and
# hollow faces are none)
HAND_NAME = re.compile(r'hand|script|writ|penman|(?<![a-z])pen(?![a-z])|sorry|diary|song', re.I)
HAND_NOT = re.compile(r'outline|open|onomatop|sfx', re.I)
# a hand font's accents read at the lettering size when their marks (fontpick.accent_marks) hold this much ink of the
# font size² and are this long of the letters' height: WrittenInTheStars' 1.2% and 0.24 vanished on dn p001's diary
# at 40 px, Patrick Hand's 1.3% and 0.32 and Seans Other Hand's 2.9% and 0.42 read
ACCENT_INK = 0.012
ACCENT_LEN = 0.28
HAND_LH = 40  # px: the letter height a hand font's accents are judged at when the raw's isn't measured
HAND_WEIGHT = 3.0  # a hand font's stroke weight off the raw's (log) against its shape score: the weight picks
SOUND_DIRS = ('onomatopeya', 'sfx')  # library folders of sound-effect fonts: for sounds only
SPEECH_DIRS = ('diálogos', 'dialogos', 'comic')  # library folders of lettering fonts: a heavier font for speech from these


# ---------------------------------------------------------------- the font closest to the raw

def hint_path(project, ch, pg):
    return os.path.join(P.proj_dir(project), '.capikoma', 'detect', ch, f'{pg}.fonts.json')


def clean_ocr(text):
    """An OCR line fit to draw for a shape comparison: capitals, no unread marks; '' when too little is left."""
    t = re.sub(r'\[\?\]', '', str(text or '')).upper().strip()
    return t if len(re.sub(r'[^A-ZÁÉÍÓÚÑÜ]', '', t)) >= 2 else ''


def item_line(it):
    """An item's longest line read by the OCR and its box: (text, box) or None."""
    texts = [clean_ocr(x) for x in str(it.get('text') or '').split('\n')]
    boxes = it.get('lines') or []
    if len(texts) == len(boxes):
        pairs = [(t, b) for t, b in zip(texts, boxes) if t]
    elif len(boxes) == 1 and texts and any(texts):
        pairs = [(' '.join(t for t in texts if t), boxes[0])]
    else:
        pairs = []
    if not pairs:
        return None
    return max(pairs, key=lambda p: p[1][2] - p[1][0])



def drawn(fp, text, h, capr):
    """`text` drawn in a font with capitals `h` px tall: a tight binary image, or None."""
    import fontpick
    from PIL import ImageFont
    try:
        return fontpick.render(ImageFont.truetype(fp, max(8, int(round(h / capr)))), text)
    except Exception:  # noqa: BLE001
        return None


def overlap(glyph, im):
    """How much of the raw's line `glyph` and a drawn line `im` (stretched to its box) cover each other (1 = same)."""
    h, w = glyph.shape
    rs = cv2.resize(im * 255, (w, h), interpolation=cv2.INTER_AREA) > 127
    a, b = cv2.dilate(glyph, np.ones((3, 3), np.uint8)) > 0, glyph > 0
    return float(((rs & a).sum() + (rs & b).sum()) / max(1, rs.sum() + b.sum()))


# the scan's blur thickens the raw's strokes: the fonts the teams chose sit at ~0.8 of its measured weight (fontpick)
SCAN_WEIGHT = 0.8
BOLD_UNDER = 0.65  # a font this much lighter than the raw's letters (after the scan's blur) is set in faux bold
OWN_RING = 1.5  # an outline this many times the letters' strokes, at least: an outline (on_own_ground), not their contour
MIN_CAP = 9  # raw px: smaller letters measure too roughly to change a font
FORM_OFF = 0.3  # a font's width and lean this far from the raw's (font_score's form): another form of letters
HEAVY_FONT = 1.33  # the raw's letters' fill this much heavier than the font's strokes: a heavier font of the same form
# (fill_weight: SBR's laugh and panel 2's yellow shouts 1.4-1.9 times New Wild Words, its plain dialogue 1.1-1.2,
# pruebas-facil's 1.1-1.2)
HEAVY_NEAR = 1.2  # the heavier font's strokes within this of the raw's
HEAVY_SPLIT = 1.12  # a group's heavy members' fills this much over its others' at least: two letterings
LEAN_SPLIT = 18.0  # degrees between a group's leaning members and its upright ones: two letterings
# a font's corners (corner_sharpness): from this its letters end in sharp corners, under it rounded ones (Common Comic
# Bold 0.004, Astounder Round 0.004, CCSignLanguage 0.007, VTC Komika 0.011; CCMegaCity Heavy 0.021, BadaBoom 0.025,
# Revenger Strong 0.027, Impact 0.025)
SHARP = 0.015
INK_CHROMA = 60  # a fill's channels this far apart: coloured lettering (SBR's red and yellow shouts), not black or grey


def font_score(members, fp, feat, hscale=100):
    """How close a font (`feat`: fontpick features) narrowed to `hscale` % draws a group's lettering (`members`:
    [(style, line text)]), higher the closer: the width of each line in it against the raw's at the same letter
    height (condensed or wide: weighs the most), the lean (past a few degrees), the strokes' weight, and the shapes'
    overlap. -> (score, the raw's width over the font's)."""
    wrs, ovs = [], []
    for st, t in members:
        g = st['glyph']
        im = drawn(fp, t, g.shape[0], feat['capr'])
        if im is None:
            return -9.0, 1.0
        fw = im.shape[1] * hscale / 100
        wrs.append((g.shape[1] / g.shape[0]) / max(1e-3, fw / im.shape[0]))
        ovs.append(overlap(g, im))
    wr = float(np.exp(np.median(np.log(wrs))))
    sl = float(np.median([member_lean(st) for st, _ in members]))
    # (letters outlined on their own ground are ringed on the art: the typesetter leans them like the raw's,
    # flow.ringed_lean, up to sfxfit.LEAN_MAX; a font's own lean is no other form for them)
    free = 0.0
    if all(st.get('own_ground') for st, _ in members):
        import sfxfit
        free = sfxfit.LEAN_MAX
    form = 3.0 * abs(np.log(wr)) + max(0.0, abs(float(feat.get('slant') or 0) - sl) - 6 - free) / 10.0
    sc = -form + 0.5 * float(np.mean(ovs))
    aim = aim_weight(members)
    if aim and feat.get('sw'):
        sc -= 0.5 * abs(np.log(max(1e-3, feat['sw']) / max(1e-3, aim)))
    return float(sc), wr, float(form)


def aim_weight(members):
    """The stroke weight a font's (font_features' sw) is compared to for a group's lettering: their fill's, measured
    as a font's, for letters outlined on their own ground (fill_weight: Death Note p001's caption 0.14, Wild Words
    Italic's 0.144 the same way, where 0.8 of fontpick's 0.142 took SanDiego's 0.108 for it), else fontpick's less
    the scan's thickening (SCAN_WEIGHT). None when none tells."""
    if members and all(st.get('own_ground') and st.get('fill_sw') for st, _ in members):
        return float(np.median([st['fill_sw'] for st, _ in members]))
    sws = [st['sw'] for st, _ in members if st.get('sw')]
    return SCAN_WEIGHT * float(np.median(sws)) if sws else None


def best_width(members, fp, feat):
    """A font's score at its best width for a group: as drawn, or narrowed (92, 85) when the raw's letters are
    narrower. -> (score, hscale, the raw's width over the font's as drawn, form: how far its width and lean are)."""
    sc, wr, form = font_score(members, fp, feat)
    best = (sc, 100, wr, form)
    if wr < 0.98:
        for h in (92, MIN_HSCALE):
            sc_, _, form_ = font_score(members, fp, feat, h)
            if sc_ > best[0] + 0.01:
                best = (sc_, h, wr, form_)
    return best


_SHARPNESS = {}


def corner_sharpness(fp, ref='KMNVWZAEX'):
    """How sharp a font's corners are: the share of its letters' edge a disk a third of their half stroke wide
    can't reach (an opening cuts a sharp corner, a rounded one keeps it), per edge px. 0 when it can't draw."""
    if (fp, ref) in _SHARPNESS:
        return _SHARPNESS[fp, ref]
    from PIL import Image, ImageDraw, ImageFont
    v = 0.0
    try:
        f = ImageFont.truetype(fp, 120)
        bb = f.getbbox(ref)
        im = Image.new('L', (bb[2] - bb[0] + 40, bb[3] - bb[1] + 40), 0)
        ImageDraw.Draw(im).text((20 - bb[0], 20 - bb[1]), ref, font=f, fill=255)
        a = (np.asarray(im) > 127).astype(np.uint8)
        dt = cv2.distanceTransform(a, cv2.DIST_L2, 5)
        if a.sum() > 0:
            r = max(2, int(round(0.3 * np.percentile(dt[dt > 0], 95))))
            op = cv2.morphologyEx(a, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
            cs, _ = cv2.findContours(a, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            v = float(a.sum() - op.sum()) / max(1.0, sum(cv2.arcLength(c, True) for c in cs) * r)
    except Exception:  # noqa: BLE001
        v = 0.0
    _SHARPNESS[fp, ref] = v
    return v


def display_ink(st):
    """A measured lettering (fontpick style) of a display's: outlined, or in a colour (not black, white or grey)."""
    c = st.get('color')
    return bool(st.get('stroke')) or bool(c) and max(c) - min(c) >= INK_CHROMA


def plausible(members, fp, capr):
    """A group's members whose measured line can be the OCR's text at all (the raw's width over the work's
    dialogue font's within 0.45-2.2): an outline network or a cut line read as letters is left out."""
    out = []
    for st, t in members:
        im = drawn(fp, t, st['glyph'].shape[0], capr)
        if im is not None and 0.45 <= (st['glyph'].shape[1] / st['glyph'].shape[0]) / (im.shape[1] / im.shape[0]) <= 2.2:
            out.append((st, t))
    return out


def measure_item(raw, it):
    """An item's lettering on the raw, its longest line read by the OCR: (fontpick style, line text) or None. A
    single line the OCR read too little of to draw ('' text: a tilted "HAH" read "H") is measured all the same, so
    it joins the group it is lettered like (LQ5's sbr p002: its "HAH" balloons read "H" or "A" had no hint and came
    out in three faces); the group's font is drawn on its members with text (plausible)."""
    import fontpick
    got = item_line(it) or (('', (it.get('lines') or [None])[0]) if len(it.get('lines') or []) == 1 else None)
    if not got:
        return None
    text, box = got
    try:
        st = fontpick.measure_block(raw, [box], box, 1)
    except Exception:  # noqa: BLE001
        return None
    if not st or st.get('glyph') is None or st['glyph'].shape[0] < 6:
        return None
    try:
        st['fill_sw'] = fill_weight(raw, it, st)
    except Exception:  # noqa: BLE001
        st['fill_sw'] = None
    try:
        outlined_letters(raw, it, box, st)
    except Exception:  # noqa: BLE001
        pass
    return st, text


def outlined_letters(raw, it, box, st):
    """Letters outlined on textured art (flow.outlined_ink: black in a thick white outline over the sky): `st`'s
    glyph, weight and lean measured again on the letters alone. On the colours of the box the sky's dots were
    letter pieces and the counters' screentone a speckle: Death Note p002's heavy comic italic read 0.106 of its
    height (its strokes 0.2) and 0.06 by its fill, and Raleway Italic was taken for it."""
    import flow
    import fontpick
    let = flow.outlined_ink(raw, it, letters=True)
    if let is None:
        return
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    sub = let[max(0, y0):y1, max(0, x0):x1].astype(np.uint8)
    # (its letters, as tall as half its capitals at least: the dots of an ellipsis and the sky's specks the outline
    # closes off are no measure of their strokes)
    n, lab, cs, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
    sub = (cs[:, 3] >= 0.5 * float(st.get('cap') or 0))[lab] & (lab > 0)
    ys, xs = np.nonzero(sub)
    if len(ys) < 30:
        return
    g = sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)
    s_ = fontpick._ink_stats(g)
    if not s_ or not st.get('cap') or s_['sw'] / float(st['cap']) < (st.get('sw') or 0):
        # (lighter on the letters alone: they lost pieces there, Death Note p001's thin hand-drawn FLAP)
        return
    h = it.get('hint') or {}
    st.update(glyph=g, sw=s_['sw'] / float(st['cap']), fill_sw=round(s_['sw'] / float(st['cap']), 4), slant=s_['slant'], outlined_art=True)
    st.setdefault('stroke', {'size': float(h['stroke'].get('width') or 4), 'color': h['stroke']['color']})


def fill_weight(raw, it, style=None):
    """The raw's letters' stroke weight (2 area / perimeter over their height, as fontpick.font_features measures a
    font) on their fill: the pixels nearer the letters' colour than their outline's, or the ground's when they have
    none. The midpoint splits the scan's soft edges evenly, so small black letters do not read heavier for their
    blur (fontpick's measure read SBR's plain dialogue as heavy as its yellow display shouts, and outlined letters
    by their fill's opened core). Their height: the letters' pieces' (a letter in an outline is one piece). None
    when it can't tell (too few letters, smaller than MIN_CAP). `style`: fontpick's measure of the item's line, for
    letters of the ground's own colour in an outline (on_own_ground), marked own_ground then."""
    import flow
    inside = flow.balloon_inside(raw, it)
    ground, _ = flow.item_ground(raw, it, inside)
    rs = flow.raw_style(raw, it['text_box'], ground, inside)
    if not rs:
        return None
    own = on_own_ground(rs, style, ground)
    if own:
        rs = own
    F = np.asarray(flow._rgb(rs['color'])[::-1], np.float32)
    O = np.asarray(flow._rgb(rs['stroke']['color'])[::-1], np.float32) if rs.get('stroke') else np.asarray(ground, np.float32)
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in it['text_box']]
    if own:
        # (read past the outline: the fill's pieces that reach that edge are the ground)
        pad = int(round(float(rs['stroke'].get('size') or 4))) + 4
        x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    c = raw[y0:y1, x0:x1].astype(np.float32)
    if c.size == 0:
        return None
    d = O - F
    t = (c - F) @ d / max(1.0, float(d @ d))
    m = ((t < 0.5) & (np.abs(F + t[..., None] * d - c).max(2) < 60)).astype(np.uint8)
    if inside is not None:
        m &= inside[y0:y1, x0:x1].astype(np.uint8)
    n, cl, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, 4] >= 6
    if own:
        h_, w_ = m.shape
        keep[1:] &= (st[1:, 0] > 0) & (st[1:, 1] > 0) & (st[1:, 0] + st[1:, 2] < w_) & (st[1:, 1] + st[1:, 3] < h_)
    if not keep.any() or st[1:, 4][keep[1:]].sum() < 30:
        return None
    if own and style.get('cap'):
        # (its letters alone, one piece each in the outline, about as tall as fontpick's letters: the black between
        # the white hair strands beside Death Note p001's caption, slivers 85-92 px tall by its 55 px letters, read it
        # 0.106 of their height, 0.14 the letters, and the dots of its "…")
        keep[1:] &= (st[1:, 3] >= 0.6 * float(style['cap'])) & (st[1:, 3] <= 1.3 * float(style['cap']))
        if not keep.any():
            return None
        style['own_ground'] = True
    hts = st[1:, 3][keep[1:]]
    cap = float(np.median(hts[hts >= 0.6 * np.percentile(hts, 90)]))
    if cap < MIN_CAP:
        return None
    m = keep[cl].astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return round(2.0 * float(m.sum()) / max(1.0, sum(cv2.arcLength(q, True) for q in cs)) / cap, 4)


def on_own_ground(rs, style, ground):
    """flow.raw_style's reading `rs` of letters outlined in a colour and filled with the ground's own (Death Note
    p001's black caption, white-outlined on a black panel), corrected by fontpick's measure of its line (`style`): raw_style
    reads the outline as the letters, no outline, and their fill weight read 0.308 of their height for a medium face (its
    letters 0.14): a heavy condensed face was set for them. Only an outline clearly thicker than the letters' strokes
    (OWN_RING): the thin black contour of hollow letters (its FLIPs, white on the white ground) is their letters.
    -> raw_style's style with fontpick's colours, or None."""
    if not style or not style.get('stroke') or rs.get('stroke') or not style.get('color'):
        return None
    if float(style['stroke'].get('size') or 0) < OWN_RING * float(style.get('sw') or 1) * float(style.get('cap') or 1e9):
        return None
    fill = np.asarray(style['color'][:3], np.float32)[::-1]
    if float(np.abs(fill - np.asarray(ground, np.float32)).max()) >= 60:
        return None
    return dict(rs, color='#%02x%02x%02x' % tuple(int(v) for v in style['color'][:3]), stroke=dict(style['stroke']))


def member_lean(st):
    """A line's lean (degrees, + leaning right) by review's measure on its letters, the one that judges the text set
    in its font (fontpick's slant read H1-1's upright balloons 16-20°, and Wild Words Italic was picked for them and
    called leaning where the raw's stand); fontpick's slant when review's can't tell."""
    if '_lean' not in st:
        import review
        try:
            lt = review.lean(np.asarray(st['glyph']) > 0)
        except Exception:  # noqa: BLE001
            lt = None
        st['_lean'] = float(lt) if lt is not None else float(st.get('slant') or 0.0)
    return st['_lean']


def group_font(members, role, roles, index, need='', sound=False, caption=False):
    """The font for a group of items lettered alike (`members`: [(style, line text)]), all in `role`: the role's
    font unless one of the work's other fonts, or of the library's closest, draws them clearly closer. Captions on
    the art (`caption`, flow.art_caption, and a note's one outlined line, flow.outlined_caption) keep the role's font,
    the work's rules', in the face of its family as heavy as the raw's letters.
    -> {family, face, font_file, role, role_font, score, role_score, hscale?, why, raw} or None."""
    from PIL import ImageFont
    import fontpick
    ref = P.font_file(roles['dialogue'])
    members = plausible(members, ref, fontpick.cap_ratio(ref))
    if not members:
        return None
    text = ' '.join(t for _, t in members)
    by_path = {P.font_file(e[1]): e for e in index}
    work = {}
    for r, p in roles.items():
        work.setdefault(P.font_file(p), r)
    sws = [st['sw'] for st, _ in members if st.get('sw')]
    sw = aim_weight(members)
    sl = float(np.median([member_lean(st) for st, _ in members]))
    adv =float(np.median([st['glyph'].shape[1] / st['glyph'].shape[0] / max(1, len(re.sub(r'\s', '', t)) + 0.35 * t.count(' ')) for st, t in members]))

    def dist(f, w=sw):
        d = abs(np.log(max(1e-3, f['sw']) / max(1e-3, w))) * 2.0 if w else 0
        return d + abs(f['slant'] - sl) / 8.0 + abs(np.log(f['adv'] / max(1e-3, adv))) * 1.5

    # (a worn face only for worn letters: CCElephantmenAged, its holes read as light as Death Note p001's clean medium
    # comic italic, was set for it)
    clean = not any(fontpick.specks(st['glyph'], len(re.sub(r'\s', '', t))) > fontpick.WORN for st, t in members)

    def pool_of(w, n=FONT_POOL, ok=lambda e: True):
        out = []
        for e in sorted(index, key=lambda e: dist(e[3], w)):
            if len(out) >= n:
                break
            if not ok(e):
                continue
            if not sound and any(s in str(e[1]).lower() for s in SOUND_DIRS):
                continue
            if P.font_file(e[1]) in work or P.missing_glyphs(e[1], need + text):
                continue
            if clean and fontpick.worn(e[2]):
                continue
            out.append(e)
        return out
    pool = pool_of(sw)
    mine = P.font_file(roles.get(role) or roles['dialogue'])
    # the work's fonts, and the other faces of the role's family (the upright bold of an italic shout font): a
    # letterer's first choices
    kin = [fp for fp, e in by_path.items() if mine in by_path and fp not in work and family_key(e[0]) == family_key(by_path[mine][0])]
    scored = []
    for fp in list(work) + kin:
        if fp in by_path and not P.missing_glyphs(by_path[fp][1], need + text):
            scored.append((*best_width(members, fp, by_path[fp][3]), by_path[fp], True))
    for e in pool:
        scored.append((*best_width(members, e[2], e[3]), e, False))
    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])
    own = next((x for x in scored if P.font_file(x[4][1]) == mine), None)
    pick, why = own, None
    if own is None:
        pick, why = scored[0], "the role's font lacks letters here"
    elif not caption and role != 'dialogue' and own[3] > FORM_OFF and float(np.median([st['cap'] for st, _ in members])) >= MIN_CAP:
        # (dialogue keeps the work's TEXTO font: Fire Punch c005's balloons came out in Roboto, Tough As Nails,
        # CCGeekSpeak and an italic where the raw stands, page by page; the owner wants one dialogue face)
        # the role's font is another form than the raw's letters (wide where they are condensed, slanted where they
        # stand): one of the work's other fonts that is not, else the library's, each clearly closer. Weight and
        # shape alone never change a font (the scan's blur thickens every stroke)
        ok = [x for x in scored if x is not own and x[3] <= FORM_OFF]
        work_ = [x for x in ok if x[5] and x[0] >= own[0] + WORK_MARGIN]
        lib = [x for x in ok if not x[5] and x[0] >= max([own[0]] + [w[0] for w in work_]) + FONT_MARGIN]
        if all(st.get('outlined_art') and st.get('fill_sw') for st, _ in members):
            # (display lettering, outlined on the art: a lettering font as heavy, near enough; Raleway Italic, a
            # thin plain sans, was taken for Death Note p002's heavy comic italic for its lean)
            fw_ = float(np.median([st['fill_sw'] for st, _ in members]))
            lib = [x for x in lib if any(d in str(x[4][1]).lower() for d in SPEECH_DIRS) and x[4][3].get('sw', 0) >= fw_ / HEAVY_NEAR]
        # (of the work's, the page's own dialogue font first: "the page's default font", in its rules)
        work_.sort(key=lambda x: P.font_file(x[4][1]) != ref)
        alt = (lib or work_ or [None])[0]
        if alt:
            pick = alt
            why = (f"the {role} font is {form_said(own[2], own[4][3]['slant'], sl)}; "
                   + (f"the work's {work[P.font_file(alt[4][1])]} font" if P.font_file(alt[4][1]) in work else
                      (f'{alt[4][0]}, another face of its family' if alt[5] else f'{alt[4][0]}, from the library'))
                   + f" is closer ({alt[0]:.2f} against {own[0]:.2f})")
    fws = [st['fill_sw'] for st, _ in members if st.get('fill_sw')]
    fw = float(np.median(fws)) if fws else None
    heavy = None
    if fw and pick[4][3].get('sw') and fw > HEAVY_FONT * pick[4][3]['sw']:
        # the raw's letters clearly heavier than the font's (their fill: an outline is set apart): the closest font
        # of the same form (width, lean) as heavy as they are, never faux bold by eye (SBR's yellow display shouts,
        # 1.4-1.9 times New Wild Words). Of the work's own fonts only its speech ones (a narration, note or sound
        # font is for those); the library's closest to that weight scored too
        speech = {P.font_file(p) for r, p in roles.items() if r in ('dialogue', 'shout', role)}
        seen = {P.font_file(x[4][1]) for x in scored}
        # display lettering this heavy (SBR's red shouts on yellow, its yellow outlined ones) is aggressive:
        # the library's sharp cornered display fonts only, a rounded comic face (Common Comic Bold, Comix Loud) read
        # soft against it ("no reflejan la agresividad")
        display = all(display_ink(st) for st, _ in members)
        sharp = lambda e: corner_sharpness(e[2]) >= SHARP
        more = [(*best_width(members, e[2], e[3]), e, False) for e in pool_of(fw) if P.font_file(e[1]) not in seen]
        if display:
            seen |= {P.font_file(x[4][1]) for x in more}
            more += [(*best_width(members, e[2], e[3]), e, False) for e in pool_of(fw, FONT_POOL, lambda e: P.font_file(e[1]) not in seen and sharp(e))]
        old = sw

        def at_fw(x):
            # (font_score's weight term on the fill's weight instead of the blurred one)
            f_ = x[4][3]['sw']
            return x[0] + (0.5 * abs(np.log(f_ / old)) if old else 0) - 0.5 * abs(np.log(f_ / fw))
        # (the library's lettering fonts only: a general display face, Killer Elephant, set panel 2's small yellow
        # shout as a black blot)
        lettering = lambda x: x[5] or any(d in str(x[4][1]).lower() for d in SPEECH_DIRS)
        formed = lambda x: x[3] <= FORM_OFF
        if caption and own:
            # (a caption on the art: a heavier face of the rules' font's family only, of its form whatever the raw's)
            lettering = lambda x: family_key(x[4][0]) == family_key(own[4][0])
            formed = lambda x: True
            more = []
        near = [x for x in scored + more if lettering(x) and formed(x) and x[4][3].get('sw') and abs(np.log(x[4][3]['sw'] / fw)) <= np.log(HEAVY_NEAR)
                and (not x[5] or P.font_file(x[4][1]) in speech or P.font_file(x[4][1]) not in work) and at_fw(x) > at_fw(pick)]
        if display and any(sharp(x[4]) for x in near):
            near = [x for x in near if sharp(x[4])]
        near.sort(key=lambda x: -at_fw(x))
        if near:
            heavy = (pick[4][3]['sw'], near[0][4][3]['sw'], [str(x[4][1]).replace('\\', '/').split('/fuentes/', 1)[-1] for x in near[1:4]])
            why = (f"the raw's letters are heavier than {pick[4][0]} (their fill's weight {fw:.3f} against its {heavy[0]:.3f}); "
                   f"{near[0][4][0]} is as heavy ({heavy[1]:.3f})")
            pick = near[0]
    light = aim_weight(members) if all(st.get('own_ground') for st, _ in members) else None
    if not heavy and light and pick[4][3].get('sw') and pick[4][3]['sw'] > HEAVY_NEAR * light:
        # the font clearly heavier than the raw's letters, their weight measured as a font's (on their own ground):
        # a lighter face of its family of the same form, as heavy as they are (Death Note p001's caption, 0.14 of
        # its height, set in Wild Words Bold Italic's 0.183 where its Italic is 0.144)
        fam = family_key(pick[4][0])
        faces = [(*best_width(members, e[2], e[3]), e, P.font_file(e[1]) in work) for e in index
                 if family_key(e[0]) == fam and e[3].get('sw') and P.font_file(e[1]) != P.font_file(pick[4][1])
                 and abs(np.log(e[3]['sw'] / light)) <= np.log(HEAVY_NEAR) and not P.missing_glyphs(e[1], need + text)]
        faces = [x for x in faces if x[3] <= FORM_OFF]
        if faces:
            # (the work's own face first: its rules' narration font, CC Wild Words Int Italic)
            lighter = max(faces, key=lambda x: (x[5], x[0]))
            why = (f"{os.path.basename(pick[4][2])} is heavier than the raw's letters (its {pick[4][3]['sw']:.3f} against their "
                   f"{light:.3f}); {os.path.basename(lighter[4][2])}, a lighter face of its family, is as heavy ({lighter[4][3]['sw']:.3f})")
            pick = lighter
    sc, hs, wr, _, e, _ = pick
    try:
        face = ImageFont.truetype(e[2], 20).getname()[1]
    except Exception:  # noqa: BLE001
        face = ''
    out = {'family': e[0], 'face': face, 'font_file': str(e[1]).replace('\\', '/').split('/fuentes/', 1)[-1],
           'role': role, 'role_font': P.font_file(e[1]) == mine, 'score': round(sc, 3),
           'role_score': round(own[0], 3) if own else None,
           'raw': {'weight': round(float(np.median(sws)), 3) if sws else None, 'lean': round(sl, 1), 'width': round(adv, 3),
                   'fill_weight': round(fw, 3) if fw else None},
           'top': [[x[4][0], round(x[0], 3), x[1]] for x in scored[:4]],
           'width': round(wr, 2)}
    if hs < 100:
        out['hscale'] = hs
    if heavy:
        # (the next ones as heavy, for a text the pick lacks letters of: "…", "¡")
        out['heavy'] = heavy[2]
    if pick is not own and not heavy and sws and e[3].get('sw') and e[3]['sw'] < BOLD_UNDER * sw:
        # (a lighter font taken for another form: faux bold, as the rules say, where the raw is visibly heavier)
        out['bold'] = True
    out['why'] = why or ("the work's font for its role" + (f', narrowed to {hs}% like the raw' if hs < 100 else ''))
    return out


def form_said(wr, font_slant, raw_slant):
    """What sets a font's letters apart from the raw's, in words: "wider than the raw's letters (their width 0.63
    of its), slanted where they stand"."""
    out = []
    if wr < 0.88:
        out.append(f"wider than the raw's letters (their width {wr:.2f} of its)")
    elif wr > 1.14:
        out.append(f"narrower than the raw's letters (their width {wr:.2f} of its)")
    if abs(float(font_slant) - float(raw_slant)) > 12:
        if abs(font_slant) > abs(raw_slant):
            out.append('slanted where they stand upright' if abs(raw_slant) < 6 else "more slanted than the raw's letters")
        else:
            out.append('upright where they lean' if abs(font_slant) < 6 else "less slanted than the raw's letters")
    return ', '.join(out) or "another form than the raw's letters"


def family_key(fam):
    """A family's name without its face words ("CC Wild Words Int Bold Italic" -> "cc wild words")."""
    return re.sub(r'\s+', ' ', re.sub(r'\b(bold|italic|regular|heavy|light|black|medium|int|oblique|ital|bd|it|roman|new)\b', ' ', str(fam).lower())).strip()


def font_groups(raw, items, roles_of):
    """detect's items with lettering to measure, grouped by role and lettering style (fontpick.same_style):
    Display lettering alike (outlined or coloured) is one group whatever its role (SBR's red "YOU LISTENING TO ME"
    read as dialogue, its red "YOU DIDN'T CATCH ME!" as a shout: one font in the raw), in the shout's role when one is.
    -> [(role, [(item, style, line text)])]."""
    import fontpick
    groups = []
    for it in items:
        m = measure_item(raw, it)
        if not m:
            continue
        role = roles_of(it)
        for i, (r, g) in enumerate(groups):
            if (r == role or display_ink(g[0][1]) and display_ink(m[0])) and fontpick.same_style(g[0][1], m[0]):
                g.append((it, *m))
                if r != role and 'shout' in (r, role):
                    groups[i] = ('shout', g)
                break
        else:
            groups.append((role, [(it, *m)]))
    return groups


def heavy_split(g, feat):
    """A group lettered alike (font_groups') split where some of its members' fills are clearly heavier than the
    role's font (HEAVY_FONT over its strokes, `feat`: its fontpick features) and the others are not: SBR's bold
    "STOP IT!" balloons and its plain ones had one font by their median (the blur's weight groups them). -> [group]."""
    sw = (feat or {}).get('sw')
    if not sw or len(g) < 2:
        return [g]
    fw = lambda x: x[1].get('fill_sw') or 0
    heavy = [x for x in g if fw(x) > HEAVY_FONT * sw]
    light = [x for x in g if x not in heavy]
    # (apart by a margin: members about the bar are one lettering)
    if not heavy or not light or min(fw(x) for x in heavy) < HEAVY_SPLIT * max(fw(x) for x in light):
        return lean_split(g)
    return lean_split(heavy) + lean_split(light)


def lean_split(g):
    """A group lettered alike split where its members' leans part by LEAN_SPLIT degrees or more (SBR's italic "I'M
    GONNA STALK YOU" and its upright "STOP IT!", one weight, one font upright for both). -> [group]."""
    sl = sorted(g, key=lambda x: x[1].get('slant') or 0.0)
    gaps = [(sl[i + 1][1].get('slant') or 0.0) - (sl[i][1].get('slant') or 0.0) for i in range(len(sl) - 1)]
    if not gaps or max(gaps) < LEAN_SPLIT:
        return [g]
    i = int(np.argmax(gaps)) + 1
    return lean_split(sl[i:]) + lean_split(sl[:i])


def hints_key(project, raw_file):
    roles = P.font_roles(project)
    return hashlib.sha1(json.dumps([HINT_V, os.path.getmtime(raw_file), sorted(roles.items()), FONT_MARGIN, FONT_POOL]).encode()).hexdigest()


def item_key(it):
    """An item's key in the page's font hints: its number and its letters' box (a renumbered item is another)."""
    return f"{it['n']}@" + ','.join(str(int(round(float(v)))) for v in it['text_box'])


def font_hints(project, ch, pg, items, raw=None, page_lh=None, log=lambda *a: None, raw_file=None):
    """font_hint for detect's items ({n, kind, text, lines, ...}), cached per page. -> {item_key: hint | None}."""
    import flow
    rf = raw_file or P.raw_path(project, ch, pg)
    key = hints_key(project, rf)
    cp = hint_path(project, ch, pg)
    try:
        got = json.load(open(cp, encoding='utf-8'))
        if got.get('key') == key and all(item_key(it) in got['hints'] for it in items):
            return got['hints']
        hints_ = got['hints'] if got.get('key') == key else {}
    except Exception:  # noqa: BLE001
        hints_ = {}
    raw = cv2.imread(rf) if raw is None else raw
    roles = P.font_roles(project)
    index, need = font_index_and_need(project, log)
    if page_lh is None:
        page_lh = flow.page_letter_height(items)
    todo = [it for it in items if item_key(it) not in hints_]
    # (a SFX on the art: the library's SFX font closest to the raw's stroke, the page's SFX lettered alike in one;
    # by its lines' shape against the work's fonts, a cursive brush "Tap" got the round marker of sounds in balloons)
    # (a side column, "Menu.1●END" down the margin: page furniture, never a sound; a plain font by its letters' shape)
    for it in [x for x in todo if flow.side_column(x, '')]:
        try:
            h = column_hint(raw, it, index, need)
        except Exception as e:  # noqa: BLE001
            log(f'column font: {e}')
            h = None
        hints_[item_key(it)] = dict(h, group=[it['n']]) if h else None
    todo = [it for it in todo if item_key(it) not in hints_]
    for it, h in sfx_hints(raw, [it for it in todo if it.get('sfx')], roles, index, log):
        hints_[item_key(it)] = h
    todo = [it for it in todo if item_key(it) not in hints_]
    for it in [x for x in todo if x.get('hand') or flow.mixed_case(x)]:
        try:
            h = hand_hint(raw, it, roles, index, need)
        except Exception as e:  # noqa: BLE001
            log(f'hand font: {e}')
            h = None
        if h:
            hints_[item_key(it)] = dict(h, group=[it['n']])
    todo = [it for it in todo if item_key(it) not in hints_]

    def roles_of(it):
        return flow.item_role(it, page_lh, flow.boxed(raw, it) if it.get('kind') == 'balloon' else False, raw)
    by_path = {P.font_file(e[1]): e for e in index}
    for role, g in [(r, part) for r, g in font_groups(raw, todo, roles_of)
                    for part in heavy_split(g, (by_path.get(P.font_file(roles.get(r) or roles['dialogue'])) or [None] * 4)[3])]:
        try:
            h = group_font([(st, t) for _, st, t in g], role, roles, index, need, sound=role == 'sound' or any(it.get('sfx') for it, _, _ in g),
                           caption=all(flow.art_caption(it) or (role == 'note' and flow.outlined_caption(raw, it)) for it, _, _ in g))
        except Exception as e:  # noqa: BLE001
            log(f'font hint: {e}')
            h = None
        for it, st, _ in g:
            hints_[item_key(it)] = dict(h, raw=dict(h['raw'], letter_height=st.get('cap')), group=[x[0]['n'] for x in g]) if h else None
    for it in todo:
        hints_.setdefault(item_key(it), None)
    try:
        P.makedirs_for(cp)
        tmp = cp + f'.{os.getpid()}.tmp'
        json.dump({'key': key, 'hints': hints_}, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False)
        os.replace(tmp, cp); P.chown(cp)
    except OSError:
        pass
    return hints_


def sfx_hints(raw, items, roles, index, log=lambda *a: None, text=None, only=None):
    """font_hint for SFX items (sfxfit.sfx_font per group lettered alike), drawn with `text` or the raw's word as
    the OCR read it (else "Tap"); `only`: the group of that item's number alone. -> [(item, hint or None)]."""
    import sfxfit
    out = []
    try:
        gs = sfxfit.groups(raw, items)
    except Exception as e:  # noqa: BLE001
        log(f'sfx font: {e}')
        return out
    sound = P.font_file(roles['sound']) if roles.get('sound') else None
    for g in gs:
        if only is not None and all(int(x['n']) != int(only) for x, _ in g):
            continue
        ms = [m for _, m in g]
        sample = text or next((m['read'] for m in ms if m['read']), '') or 'Tap'
        try:
            h = sfxfit.sfx_font(ms, sample, index, sound, P.missing_glyphs)
        except Exception as e:  # noqa: BLE001
            log(f'sfx font: {e}')
            h = None
        for it, m in g:
            out.append((it, dict(h, role='sound', role_font=P.font_file(h['file']) == sound, group=[x['n'] for x, _ in g]) if h else None))
    return out


def font_index_and_need(project, log=lambda *a: None):
    """The library's fonts with their features (fontpick, cached), and the letters the work's base language needs."""
    import fontpick
    index = fontpick.feature_index([(fam, p, P.font_file(p)) for fam, p in P.font_index()],
                                   os.path.join(P.ROOT, '.capikoma', 'font-features.json'), log)
    rl = P.rules(project)
    need = 'ÁÉÍÓÚÑ¡¿' if ((rl.get('obra') or {}).get('idioma_base') or 'es') == 'es' else ''
    return index, need


def case_need(need, lower):
    """The letters a font must have for lettering in small letters too (`lower`): the base language's capitals and
    their small ones and ü (QP2's dn p001 diary, in mixed case, was picked by Í and Á alone)."""
    return need + need.lower() + ('üÜ' if need else '') if lower else need


def hand_font(path):
    """Whether a font (its file or family name) is one of the library's hand-lettered fonts (HAND_NAME)."""
    p = str(path or '').replace('\\', '/')
    return (bool(re.search(r'(^|/)4\. Notas', p)) or bool(HAND_NAME.search(os.path.basename(p)))) and not HAND_NOT.search(p)


def accents_read(e, letter_h, lower=True):
    """Whether a font's accents (index entry `e`) read at a letter height of `letter_h` px (ACCENT_INK, ACCENT_LEN)."""
    import fontpick
    ink, length = fontpick.accent_marks(e[2], letter_h, e[3].get('capr') or 0.7, lower)
    return ink >= ACCENT_INK and length >= ACCENT_LEN


def hand_measure(raw, it):
    """A handwriting item's longest read line measured level (its quad turned about its middle: an upright box of
    a tilted line held parts of two lines, 157 px "letters"), its text as written, small letters kept.
    -> (fontpick style, text) or None."""
    import fontpick
    import ocr
    texts, lines = str(it.get('text') or '').split('\n'), it.get('lines') or []
    quads = it.get('quads') or [None] * len(lines)
    pairs = [(t.strip(), q, b) for t, q, b in zip(texts, quads, lines) if t.strip() and P.UNREAD not in t] if len(texts) == len(lines) else []
    if not pairs:
        return None
    t, q, box = max(pairs, key=lambda p: len(p[0]))
    img = raw
    if q:
        cx, cy, _, _, ang = ocr.quad_frame(q)
        M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        img = cv2.warpAffine(raw, M, (raw.shape[1], raw.shape[0]), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        pts = np.array(q, np.float64).reshape(-1, 2) @ M[:, :2].T + M[:, 2]
        box = [int(pts[:, 0].min()), int(pts[:, 1].min()), int(np.ceil(pts[:, 0].max())), int(np.ceil(pts[:, 1].max()))]
    try:
        st = fontpick.measure_block(img, [box], box, 1)
    except Exception:  # noqa: BLE001
        return None
    return (st, t) if st and st.get('glyph') is not None and st['glyph'].shape[0] >= 6 else None


def hand_hint(raw, it, roles, index, need=''):
    """font_hint for handwriting a character wrote (detect's `hand`: a diary's lines, a note): the work's own
    handwriting font when its rules give one (rol handwriting), else the library's hand-lettered font closest to the
    raw's letters by shape and stroke weight, with small letters when the raw has them (q13's diary lines came out in
    the comic dialogue font, in capitals). -> hint (role note, hand true) or None."""
    import fontpick
    from PIL import ImageFont
    m = hand_measure(raw, it)
    text = (it.get('text') or '').replace(P.UNREAD, '')
    lower = any(c.islower() for c in text)
    need = case_need(need, lower)
    own = roles.get('handwriting')
    if own and os.path.exists(P.font_file(own)) and not P.missing_glyphs(own, need):
        e = next((x for x in index if P.font_file(x[1]) == P.font_file(own)), None)
        return {'family': e[0] if e else os.path.basename(own), 'face': '', 'font_file': str(own).replace('D:/biblioteca/fuentes/', ''), 'role': 'note',
                'role_font': True, 'hand': True, 'score': None, 'raw': {}, 'why': "handwriting: the work's handwriting font"}
    cands = [e for e in index if hand_font(e[1]) and not P.missing_glyphs(e[1], need + text) and not (lower and fontpick.caps_only(e[2]))]
    if not cands:
        return None
    # (a font whose accents don't read at the raw's letter height is no diary's font for Spanish: WrittenInTheStars'
    # í is a 0.24-letter tick, "Sufrí" read "Sufri" in QP3's dn p001; the base language's accents, none for others)
    if need:
        lh = (m[0].get('cap') if m else None) or HAND_LH
        read = [e for e in cands if accents_read(e, lh, lower)]
        cands = read or cands
    members = [m] if m else []
    sw = m[0].get('sw') if m else None
    seen, ranked = set(), []
    for e in cands:
        k = os.path.basename(e[1]).lower()
        if k in seen:
            continue
        seen.add(k)
        sc, hs = (best_width(members, e[2], e[3])[:2] if members else (0.0, 100))
        # (hand fonts' shapes score alike: a heavy marker won over a thin pen; the stroke weight closest to the raw's
        # picks, the shape among fonts as heavy)
        w = abs(np.log(max(1e-3, e[3].get('sw') or 1e-3) / max(1e-3, sw * SCAN_WEIGHT))) if sw and e[3].get('sw') else 0.0
        ranked.append((sc - HAND_WEIGHT * w, hs, e))
    ranked.sort(key=lambda x: -x[0])
    sc, hs, e = ranked[0]
    try:
        face = ImageFont.truetype(e[2], 20).getname()[1]
    except Exception:  # noqa: BLE001
        face = ''
    out = {'family': e[0], 'face': face, 'font_file': str(e[1]).replace('\\', '/').split('/fuentes/', 1)[-1], 'role': 'note', 'role_font': False,
           'hand': True, 'score': round(float(sc), 3), 'raw': {'weight': round(float(sw), 3) if sw else None, 'letter_height': m[0].get('cap') if m else None},
           'top': [[x[2][0], round(float(x[0]), 3)] for x in ranked[:4]],
           'why': "handwriting: the library's hand-lettered font closest to the raw's letters" + (', with small letters like the raw' if lower else '')}
    if hs < 100:
        out['hscale'] = hs
    return out


def column_letters(raw, it):
    """A side column's letters (flow.side_column) laid side by side as one line, bottoms level, on white, those the
    OCR read as letters at its start and its end (H2-3's "Menu`iOEND": "Menu" and "END", its ".1●" misread):
    (BGR image, its line's box, their text) or None. Its stack is one tall glyph, no measure of a font's shape."""
    x0, y0, x1, y1 = [int(round(float(v))) for v in it['text_box']]
    g = cv2.cvtColor(raw[max(0, y0):y1, max(0, x0):x1], cv2.COLOR_BGR2GRAY)
    if g.size == 0:
        return None
    ink = g < min(160, cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    rows = ink.any(axis=1)
    runs, i = [], 0
    while i < len(rows):
        if rows[i]:
            j = i
            while j < len(rows) and rows[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    read = re.sub(r'\s', '', str(it.get('text') or '').replace(P.UNREAD, ''))
    pre, suf = re.match(r'[^\W\d_]*', read).group(), re.search(r'[^\W\d_]*$', read).group()
    if len(pre) + len(suf) > len(runs) or len(pre) == len(read):
        pre, suf = (read, '') if len(read) == len(runs) else ('', '')
    if len(pre) + len(suf) < 3:
        return None
    runs = runs[:len(pre)] + (runs[-len(suf):] if suf else [])
    hmax, gap = max(b - a for a, b in runs), max(2, (x1 - x0) // 6)
    parts = []
    for a, b in runs:
        cs = np.nonzero(ink[a:b].any(axis=0))[0]
        parts.append(g[a:b, cs[0]:cs[-1] + 1])
    m = 10
    W = sum(p.shape[1] for p in parts) + gap * (len(parts) - 1) + 2 * m
    img = np.full((hmax + 2 * m, W), 255, np.uint8)
    x = m
    for p in parts:
        img[m + hmax - p.shape[0]:m + hmax, x:x + p.shape[1]] = p
        x += p.shape[1] + gap
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), [m, m, W - m, m + hmax], pre + suf


def column_hint(raw, it, index, need=''):
    """font_hint for a side column (flow.side_column: H2-3's "Menu.1●END" stacked down the margin), page furniture,
    never a sound: its letters measured laid in one line (column_letters), the library's plain font closest to them by
    shape, no SFX nor hand-lettered font, one with small letters when the raw has them (the SFX marker's "1" read
    "l"). -> hint (role note) or None."""
    import fontpick
    from PIL import ImageFont
    got = column_letters(raw, it)
    if not got:
        return None
    img, box, text = got
    st = fontpick.measure_block(img, [box], box, 1)
    if not st or st.get('glyph') is None or not st.get('sw'):
        return None
    lower = any(c.islower() for c in text)
    need = case_need(need, lower)
    sw, sl = st['sw'] * SCAN_WEIGHT, float(st.get('slant') or 0.0)
    cands = [e for e in index if e[3] and e[3].get('sw') and not any(d in str(e[1]).lower() for d in SOUND_DIRS) and not hand_font(e[1])
             and not P.missing_glyphs(e[1], need + text) and not (lower and fontpick.caps_only(e[2]))]
    cands.sort(key=lambda e: 2.0 * abs(np.log(e[3]['sw'] / sw)) + abs(float(e[3].get('slant') or 0) - sl) / 8.0)
    ranked = sorted(((*best_width([(st, text)], e[2], e[3]), e) for e in cands[:FONT_POOL]), key=lambda x: -x[0])
    if not ranked:
        return None
    sc, hs, _, _, e = ranked[0]
    try:
        face = ImageFont.truetype(e[2], 20).getname()[1]
    except Exception:  # noqa: BLE001
        face = ''
    out = {'family': e[0], 'face': face, 'font_file': str(e[1]).replace('\\', '/').split('/fuentes/', 1)[-1], 'role': 'note', 'role_font': False,
           'score': round(float(sc), 3), 'raw': {'weight': round(float(st['sw']), 3), 'lean': round(sl, 1), 'letter_height': st.get('cap')},
           'top': [[x[4][0], round(float(x[0]), 3)] for x in ranked[:4]],
           'why': "a side column (page furniture): the library's plain font closest to the raw's letters",
           # (the next closest, for a text the pick lacks marks of: the translation's "●")
           'next': [str(x[4][1]).replace('\\', '/').split('/fuentes/', 1)[-1] for x in ranked[1:FONT_POOL]]}
    if hs < 100:
        out['hscale'] = hs
    return out


def hint_for_role(project, raw, items, role):
    """font_hint for a group of items lettered alike (`items`) in a role the agent gave (not the one guessed)."""
    members = [m for m in (measure_item(raw, it) for it in items) if m]
    if not members:
        return None
    index, need = font_index_and_need(project)
    import flow
    h = group_font(members, role, P.font_roles(project), index, need, sound=role == 'sound',
                   caption=all(flow.art_caption(it) or (role == 'note' and flow.outlined_caption(raw, it)) for it in items))
    return dict(h, group=[it['n'] for it in items]) if h else None


def brief_hint(h):
    """A font hint as detect's items carry it: {family, face, hscale?, bold?, role, role_font, why}."""
    return {k: h[k] for k in ('family', 'face', 'hscale', 'bold', 'role', 'role_font', 'why') if k in h}


# ---------------------------------------------------------------- a lettered item's CHECKs fixed before answering

def outline_cross(b):
    """How a text's letters meet its balloon's outline (agent.balloon_ink's `b`): (share of its letters within
    the outline's margin, 4 px, letters on the outline itself or past it: px)."""
    ink, (X0, Y0) = b['ink'], b['at']
    h, w = ink.shape
    inside = b['inside'][Y0:Y0 + h, X0:X0 + w]
    near = ink[:inside.shape[0], :inside.shape[1]] & ~inside
    core = cv2.erode(b['filled'].astype(np.uint8), np.ones((3, 3), np.uint8))[Y0:Y0 + h, X0:X0 + w] > 0
    on = ink[:core.shape[0], :core.shape[1]] & ~core
    return float(near.sum()) / max(1, int(ink.sum())), int(on.sum())


def crosses(b, raw=None):
    """Whether a text's letters cross its balloon's outline: on it or past it, or a clear share within its margin.
    A touch by the letters' antialias (a few px, 1-2 % of them in the margin) is none, nor about what the raw's own
    letters do there (`raw`: raw_fit; a tiny balloon lettered to its outline; a see-through box whose letters run
    past the light the art leaves in it, as far again as review allows)."""
    share, on = outline_cross(b)
    n = int(b['ink'].sum())
    tight = bool(raw) and raw['clear'] < 4
    out = 2 * float((raw or {}).get('out') or 0)
    return on >= max(out * n, max(8, 0.03 * n) if tight else max(4, 0.002 * n)) or share > SOFT_CROSS + (1.5 * raw['share'] if raw else 0.0) + out


def crowds(b, rf):
    """A text's letters crowding its balloon's outline where the raw's keep clear of it (raw_fit's clear at least
    CLEAR_RAW): f4's "¿VA TODO BIEN?" touched the outline of a balloon the page cuts, onto the hair, where the raw's
    letters kept 14 px and more; no CHECK by crosses (22 px on it, under its threshold). -> (px of its letters within
    CLEAR_NEAR of the outline or past it, the nearest's distance px, their box raw px, how far they must move to
    clear it px) or None: none, or the raw's letters come as close."""
    if not rf or rf['clear'] < CLEAR_RAW or b.get('ink') is None:
        return None
    ink, (X0, Y0) = b['ink'], b['at']
    f = b['filled'][Y0:Y0 + ink.shape[0], X0:X0 + ink.shape[1]].astype(np.uint8)
    ink = ink[:f.shape[0], :f.shape[1]]
    # (from the outline's inner edge; the page's edge, past which a cut balloon runs on, is none)
    dt = cv2.distanceTransform(np.pad(f, 1, constant_values=1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    near = ink & (dt < CLEAR_NEAR)
    if not near.any():
        return None
    ys, xs = np.nonzero(near)
    # (a letter on the outline or past it goes as far back as it is out, then CLEAR_NEAR in)
    out = cv2.distanceTransform(np.pad(1 - f, 1, constant_values=0), cv2.DIST_L2, 3)[1:-1, 1:-1]
    depth = float((CLEAR_NEAR - dt[near] + out[near]).max())
    return int(near.sum()), float(dt[ink].min()), [int(xs.min() + X0), int(ys.min() + Y0), int(xs.max() + X0), int(ys.max() + Y0)], depth


def crowded(got, n):
    """Whether crowds' answer is a CHECK: more than a few px of the letters (antialias), against their count `n`."""
    return bool(got) and got[0] > max(6, 0.001 * n)


def raw_fit(pg_, it):
    """How close the raw's own letters come to their balloon's outline: {clear: px from the outline (their nearest,
    a low percentile), share: of them within the 4 px margin} or None (no balloon, too few letters). A letterer
    who filled a tiny balloon to its outline is followed."""
    memo = pg_.__dict__.setdefault('_raw_fit', {})
    if it['n'] in memo:
        return memo[it['n']]
    import flow
    got = None
    inside = flow.room_inside(pg_.raw, it)
    if inside is not None:
        ground, spread = flow.item_ground(pg_.raw, it, inside)
        x0, y0, x1, y1 = [int(round(v)) for v in it['text_box']]
        H, W = inside.shape
        x0, y0, x1, y1 = max(0, x0 - 2), max(0, y0 - 2), min(W, x1 + 2), min(H, y1 + 2)
        crop = pg_.raw[y0:y1, x0:x1].astype(np.int16)
        ink = (np.abs(crop - np.asarray(ground, np.int16)).max(2) > max(80, spread + 25)) & inside[y0:y1, x0:x1]
        if ink.sum() >= 20:
            # (inside is 2 px in from the outline)
            dt = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 3)[y0:y1, x0:x1][ink] + 2
            got = {'clear': float(np.percentile(dt, 3)), 'share': float((dt < 4).mean()), 'out': raw_out(inside, letter_boxes(it))}
    memo[it['n']] = got
    return got


RAW_OUT_MIN = 0.01  # the raw's lines' share past their room under this: their boxes' slack, none
RAW_OUT_MAX = 0.05  # and counted up to this (a sign behind a see-through balloon is no line of its)


def raw_out(inside, boxes):
    """The share of the raw's lines (`boxes`, raw px) past their room (`inside`, 2 px in from the outline), on the
    rows the room has: 0 under RAW_OUT_MIN, at most RAW_OUT_MAX. A see-through box's room is the light the art leaves
    in it, and its letters run past it (L6-5's "AT THAT TIME…" by up to 17 px)."""
    big = cv2.dilate(inside.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ln = np.zeros(inside.shape, bool)
    for x0, y0, x1, y1 in boxes:
        ln[max(0, y0):y1, max(0, x0):x1] = True
    ln &= big.any(1)[:, None]
    out = float((ln & ~big).sum()) / max(1, int(ln.sum()))
    return 0.0 if out < RAW_OUT_MIN else min(out, RAW_OUT_MAX)


def balloon_rooms(inside, cx, cy, pitch, ink_h=None, whole=False):
    """rooms(n) for flow.pick_lines on a balloon's own inside (page mask): each of n lines' room, centred at (cx,
    cy) (raw px), as wide as the inside runs both ways from cx on every row of the line's letters (`whole`: the
    row's whole run through cx, the line centred on it); None when a line falls out of it."""
    H, W = inside.shape
    ink_h = ink_h or 0.8 * pitch
    xi = int(round(min(max(cx, 0), W - 1)))
    runs = row_runs(inside, xi, whole)

    def rooms(n):
        out = []
        for k in range(n):
            mid = cy + (k + 0.5 - n / 2) * pitch
            y0, y1 = int(np.floor(mid - ink_h / 2)), int(np.ceil(mid + ink_h / 2))
            if y0 < 0 or y1 >= H:
                return None
            out.append(float(runs[y0:y1 + 1].min()))
        return out
    return rooms


_RUNS = {}


def row_runs(inside, xi, whole=False):
    """Each row's room around column xi on a mask: twice the inside's run from xi to its nearer end (`whole`: the
    run's whole length through xi; 0 where xi is outside), all rows at once and once per mask (pick_lines asked it
    100 000 times a page, row by row)."""
    key = (id(inside), xi, whole)
    got = _RUNS.get(key)
    if got is not None and got[0] is inside:
        return got[1]
    m = np.asarray(inside, bool)
    left, right = m[:, xi::-1], m[:, xi:]
    # (the first pixel off the inside each way; the row's end when there is none)
    to_a = np.where(left.all(1), left.shape[1], left.argmin(1)) - 1
    to_b = np.where(right.all(1), right.shape[1], right.argmin(1)) - 1
    runs = np.where(m[:, xi], (to_a + to_b + 1.0) if whole else 2.0 * np.minimum(to_a, to_b), 0.0)
    if len(_RUNS) > 64:
        _RUNS.clear()
    _RUNS[key] = (inside, runs)
    return runs


def rooms_on(pg_, it, inside):
    """rooms_of(pitch, size) for plan and flow.broken_text on an item's room (flow.room_inside, page mask): each
    line's room measured row by row on the drawn shape, around the middle its text is centred on (a cut balloon's is
    the raw's letters', flow.centre_ref), as far from the outline as the checks keep. None when it has no middle."""
    import flow
    mid = flow.centre_ref(pg_.raw, it, inside) or balloon_middle(inside, it.get('balloon_box') or it['box'])
    if not mid:
        return None
    rf = raw_fit(pg_, it)
    # (a closed balloon's lines keep 4 px, as before, around its middle; the wider margin is for a cut one, its lines
    # centred on the raw's letters)
    cut = flow.balloon_cut(pg_.raw, it, inside) if it['kind'] == 'balloon' else True
    cores = {}

    def rooms_of(pitch, size, tight=False):
        # (inside is 2 px in from the outline already; `tight`: each row's whole run on it, see plan)
        if tight:
            return balloon_rooms(inside, mid[0], mid[1], pitch, 0.95 * size, whole=True)
        m = int(round(keep_clear(rf, size) if cut else keep_clear(rf, 0))) - 2
        if m not in cores:
            cores[m] = cv2.erode(inside.astype(np.uint8), np.ones((2 * m + 1, 2 * m + 1), np.uint8)) > 0 if m > 0 else inside
        return balloon_rooms(cores[m], mid[0], mid[1], pitch, 0.95 * size)
    return rooms_of


def keep_clear(rf, size):
    """How far (raw px) a text's lines keep from its balloon's outline at `size`: 4 px, as close as the raw's own
    letters came (2 px at least); where the raw's keep well clear (raw_fit), half as far as they do, up to a quarter
    of the size (a letterer's margin in a balloon the page cuts: f4's lines ran 1-9 px from the outline where the
    raw's kept 14 and more). `size` 0: the 4 px alone."""
    base = min(4.0, max(2.0, rf['clear'] if rf else 4.0))
    if rf and rf['clear'] >= 8:
        return max(base, min(0.5 * rf['clear'], 0.25 * size))
    return base


def balloon_middle(inside, box=None):
    """Where a text sits centred in a balloon's inside (page mask; `box` limits it to the item's balloon): the
    middle of its widest row's run and of the column's run there. -> (cx, cy) raw px or None."""
    m = inside
    if box is not None:
        m = np.zeros_like(inside)
        x0, y0, x1, y1 = [int(v) for v in box]
        m[max(0, y0):y1, max(0, x0):x1] = inside[max(0, y0):y1, max(0, x0):x1]
    ys, xs = np.nonzero(m)
    if not len(xs):
        return None
    cx, cy = float(xs.mean()), float(ys.mean())
    col = np.nonzero(m[:, int(cx)])[0]
    if len(col):
        cy = (col.min() + col.max()) / 2
    row = np.nonzero(m[int(cy)])[0]
    if len(row):
        cx = (row.min() + row.max()) / 2
    return cx, cy


def plan(text, forced, font_path, size, hscale, rooms_of, area, n_raw, leading=1.15, block=None, like=None, tight=False, syllables=False):
    """The lines for `text` at `size` (raw px) and `hscale` %, planned on the balloon (`rooms_of(pitch)` -> rooms,
    see balloon_rooms) or in `area` as a box: the text's own lines when `forced` (each must fit its row), else
    flow.pick_lines. `tight`: measured as drawn on each row's whole run, 2 px off the outline (a narrowed try that
    fits no other way, SBR's "CARRERA!" where the raw's longest word had 5 letters: the view's check says whether it
    does); `syllables`: a long word may be broken between its Spanish syllables when no layout fits it whole (as when
    the raw breaks one). -> the text broken into lines, or None when it does not fit."""
    import flow
    from PIL import ImageFont
    try:
        f = ImageFont.truetype(P.font_file(font_path), max(4, int(round(size))))
    except Exception:  # noqa: BLE001
        return None
    r = size / max(4, int(round(size))) * hscale / 100
    pitch = size * leading
    # (a little wider than drawn: the faux bold and the outline the work may add)
    wid = lambda t: f.getlength(flow.drawn(t)) * (1.02 if tight else 1.06) * r
    rooms = (rooms_of(pitch, size, tight) if tight else rooms_of(pitch, size)) if rooms_of else None
    w, h = area[2] - area[0], area[3] - area[1]
    if forced:
        lines = text.split('\n')
        room = rooms(len(lines)) if rooms else ([0.94 * w] * len(lines) if len(lines) * pitch <= h * 1.02 else None)
        if not room or any(wid(l) > rm for l, rm in zip(lines, room)):
            return None
        return text
    # (words whole first: a word broken with a hyphen only when no layout fits without, the raw's hyphen or not)
    for syl in ([False, True] if syllables or (like and like.get('hyphen')) else [False]):
        words, glue = flow.tokens(text, dots=bool(like and like.get('dots')), syllables=syl and ('raw' if like and like.get('hyphen') else True))
        got = flow.pick_lines(words, [wid(x) for x in words], f.getlength(' ') * r, pitch, w, h, n_raw, 'box', rooms=rooms, glue=glue, block=block, like=like)
        if got:
            return '\n'.join(got)
    return None


# ---------------------------------------------------------------- one measure for letter_items and review
# (f8: letter_items set a text at 90% of the raw's letters, narrowed to 85, and review called it small and a thin
# column, its fix size 34.2 taking the text out of its balloon: both now judge by these, and review's fixes are
# planned by the same ladder)

SIZE_LOW = 0.85   # of_raw under this: smaller than the raw's letters, a CHECK and review's "size" (f3's "¿Q-QUÉ?" at 0.86
                  # was judged good; the ladder aims at MIN_SIZE before narrowing and says what it sets between them)
SIZE_HIGH = 1.15  # of_raw past this: bigger than the raw's letters
SIZE_ALARM = 0.76  # of_raw under this: a CHECK and review's "size" (the person's marks: 0.73 and 0.75 too small, 0.77 up good; approved pages' median is 0.9). The ladder still aims at the raw's and MIN_SIZE: between this and SIZE_LOW it is said, not chased
SIZE_OVER = 1.3    # of_raw past this: review's "size" (approved pages: 1.26 at the 98th)
NARROW = 0.8      # a block's width over the raw's, in 3 lines or more: a thin column
TALL = 1.3        # its height over the raw's, no wider than the raw's (0.9)


def small(size, aim, sure=True):
    """Whether a text set at `size` is smaller than the raw's letters (`aim`, the size they call for): under SIZE_LOW
    of it, when the raw's height was measured surely (letter_items' CHECK, review's "size")."""
    return bool(sure and aim and size < SIZE_LOW * aim - 0.15)


def of_raw(size, capr, raw_lh):
    """A text's letter height over the raw's: its font's capitals at `size` (raw px) against the raw's letters as
    flow.raw_height measures them (what letter_items aims at)."""
    return float(size) * float(capr) / float(raw_lh)


def too_small(size, aim, sure=True):
    """Whether a text set at `size` is too small to pass (SIZE_ALARM of `aim`): letter_items' CHECK, review's "size"."""
    return bool(sure and aim and size < SIZE_ALARM * aim - 0.15)


def block_share(bounds, it):
    """A text's block (its bounds, raw px [x0, y0, x1, y1]) against the raw's letters': the OCR's widest line, the
    span of its lines (or the letters' box, when taller: a line of dots the OCR missed). -> (width, height)."""
    tb, ls = it['text_box'], it.get('lines') or []
    w_r = max((b[2] - b[0] for b in ls), default=tb[2] - tb[0]) or 1
    h_r = max((max(b[3] for b in ls) - min(b[1] for b in ls)) if ls else 0, tb[3] - tb[1]) or 1
    return (bounds[2] - bounds[0]) / w_r, (bounds[3] - bounds[1]) / h_r


def thin(wid, hei, n_lines):
    """Whether a block (block_share) is a thin column where the raw's letters fill their balloon wider."""
    return (wid < NARROW and n_lines >= 3) or (hei > TALL and wid < 0.9)


class RawPage:
    """What a plan reads of a page, the raw alone (review's, no PSD open): rooms_on, raw_fit, flow.text_area."""

    def __init__(self, raw, log=lambda *a: None):
        self.raw, self.log = raw, log
        self.H, self.W = raw.shape[:2]


def layer_leading(text, font_file, size, height):
    """The leading (pitch over size) a text's layer has, from its bounds' height (raw px): its lines' pitch less the
    first line's ink above its baseline and the last one's below. None for one line or no font."""
    from PIL import ImageFont
    lines = [l for l in str(text or '').split('\n') if l.strip()]
    if len(lines) < 2 or not size or not height:
        return None
    try:
        f = ImageFont.truetype(P.font_file(font_file), max(4, int(round(size))))
    except Exception:  # noqa: BLE001
        return None
    r = size / max(4, int(round(size)))
    top, bot = -f.getbbox(lines[0], anchor='ls')[1] * r, f.getbbox(lines[-1], anchor='ls')[3] * r
    return max(0.8, (float(height) - top - bot) / (len(lines) - 1) / size)


def lines_leading(text, font_file, size, hscale=100, outline=0.0):
    """The least leading (pitch over size) a text's lines take kept off each other as unoverlap keeps them: each
    letter a tenth of the size and an outline clear of the one over it, the lines centred. None for one line."""
    from PIL import ImageFont
    import agent
    lines = [l for l in str(text or '').split('\n') if l.strip()]
    if len(lines) < 2 or not size:
        return None
    try:
        f = ImageFont.truetype(P.font_file(font_file), max(4, int(round(size))))
    except Exception:  # noqa: BLE001
        return None
    k = size / max(4, int(round(size)))
    kx = k * hscale / 100
    gap = 0.1 * size + float(outline)
    cols = [agent.glyph_columns(f, l, -f.getlength(l) * kx / 2, k, kx, gap / 2) for l in lines]
    need = [max([a[x][1] - b[x][0] for x in a if x in b] or [0]) + gap for a, b in zip(cols, cols[1:])]
    return max(need) / size


def plan_ladder(pg_, it, text, font_file, aim, sure=True, h0=100, forced=False, lead=None, like_only=False, syllables=False):
    """letter_items' ladder (sizes_to_try, plan) for `text` in item `it`, planned on its room without a render:
    the first try that fits, from the size aimed at (`aim`, raw px) down; its lines at the raw's leading, or `lead`
    when wider (a layer's own, its accents kept apart); `like_only`: the first whose lines review calls like the
    raw's (flow.unlike_lines: a size smaller where that sets the raw's last word alone). -> {size,
    hscale, text (its lines), width (its block's share of the raw's), low (under MIN_SIZE)} or None."""
    import flow
    room = flow.room_inside(pg_.raw, it)
    rooms_of = rooms_on(pg_, it, room) if room is not None else None
    area = flow.text_area(pg_, it)
    n_raw = len(it.get('lines') or []) or 1
    import fontpick
    lead = max(flow.raw_leading(it, aim, fontpick.cap_ratio(P.font_file(font_file))), lead or 0)
    block = flow.raw_block(it) if not it.get('sfx') else None
    like = flow.raw_lines(it) if block else None
    for size, hs, low, syl in hyphen_first(sizes_to_try(aim, aim, sure, h0 < 100, h0), aim, syllables, text):
        body = plan(text, forced, font_file, size, hs, rooms_of, area, n_raw, leading=lead, block=block, like=like, syllables=syl)
        if body is None and hs <= MIN_HSCALE:
            body = plan(text, forced, font_file, size, hs, rooms_of, area, n_raw, leading=lead, block=block, like=like, tight=True, syllables=syl)
        if body is None or (like_only and flow.unlike_lines(body.split('\n'), like)):
            continue
        return {'size': size, 'hscale': hs, 'text': body, 'width': planned_width(it, body, font_file, size, hs),
                'low': small(size, aim, sure)}
    return None


def planned_width(it, text, font_file, size, hscale=100):
    """A text's block width (its widest line, in its font at `size` and `hscale`) over the raw's (block_share): the
    measure a plan and the text it would replace are compared by (the view's bounds differ from a font's advances)."""
    from PIL import ImageFont
    try:
        f = ImageFont.truetype(P.font_file(font_file), max(4, int(round(size))))
    except Exception:  # noqa: BLE001
        return 0.0
    wide = max(f.getlength(x) for x in (text or ' ').split('\n')) * size / max(4, int(round(size))) * hscale / 100
    x0 = it['text_box'][0]
    return round(block_share([x0, 0, x0 + wide, 1], it)[0], 2)


def wider(p, it, now, font_file, seen):
    """Whether a plan (plan_ladder's) sets a text (`now`: {text, size, hscale}; `seen`: its block's width as the view
    shows it, block_share) as a block no longer thin and clearly wider than it is, at no smaller size: the plan's
    width taken to the view's measure by the text's own (a font's advances are wider than its letters' bounds)."""
    if not p or p['low'] or p['size'] < now['size'] - 0.05:
        return False
    cur = planned_width(it, now['text'], font_file, now['size'], now.get('hscale') or 100)
    return p['width'] > cur + 0.03 and p['width'] * seen / max(1e-3, cur) >= NARROW


OWN_LINES_LEAST = 0.88  # best_plan: the text's own lines, as many as the raw's, kept at this share of the biggest plan's size or more


def best_plan(pg_, it, text, font_file, aim, sure=True, h0=100, lead=None, syllables=False):
    """The bigger of plan_ladder's two plans for a text: its own lines kept (when it has some) and broken again to
    the room like the raw's (its lines as review calls like the raw's when a size near the raw's has them).
    -> plan_ladder's answer or None."""
    like = plan_ladder(pg_, it, unbroken(text), font_file, aim, sure, h0, lead=lead, like_only=True, syllables=syllables)
    got = [like if like and not like['low'] else plan_ladder(pg_, it, unbroken(text), font_file, aim, sure, h0, lead=lead, syllables=syllables)]
    if '\n' in text.strip():
        got.append(plan_ladder(pg_, it, text.strip(), font_file, aim, sure, h0, forced=True, lead=lead))
    got = [g for g in got if g]
    if not got:
        return None
    best = max(got, key=lambda g: (g['size'], g['hscale'], g['width'] >= NARROW))
    # (the text's own lines, as many as the raw's, kept when they fit near as big: Fire Punch c007 p177's guion «¡DOS
    # CHICOS / NO PUEDEN / TENER SEXO!» for the raw's 3 lines was set in 5, a little bigger)
    n_raw = len(it.get('lines') or [])
    own = got[-1] if '\n' in text.strip() and len(got) > 1 else None
    if own and own is not best and n_raw >= 2 and len([l for l in own['text'].split('\n') if l.strip()]) == n_raw \
            and not own['low'] and own['size'] >= OWN_LINES_LEAST * best['size']:
        return own
    return best


def unbroken(text):
    """A text's lines joined again as written: a compound broken at its own hyphen ("¡NYA-" over "JA JA,") rejoined
    without a space, as letter_items took it."""
    out = ''
    for line in [l.strip() for l in str(text or '').split('\n') if l.strip()]:
        out += line if not out or re.search(r'[^\W\d_]-$', out) else ' ' + line
    return out


def plan_call(n, p, now=None):
    """A plan as the tool calls that set it: edit_text its lines, size and width (what differs from `now`: {text,
    size, hscale}), then center_in_balloon."""
    now = now or {}
    a = {'n': n}
    if p['text'] != (now.get('text') or '').strip():
        a.update(text=p['text'], point=True)
    a['size'] = p['size']
    if p['hscale'] != (now.get('hscale') or 100):
        a['hscale'] = p['hscale']
    return f'edit_text {json.dumps(a, ensure_ascii=False)}, then center_in_balloon {{"n":{n}}}'


def shorter_said(n, size, aim, p=None, room=None):
    """The fix when no size near the raw's fits a text: a shorter translation (letter_items' CHECK and review say
    the same), as long as `room` (room_letters: its lines and letters a line at the raw's size) says."""
    most = f"; this text fits at most size {p['size']} here ({round(p['size'] / aim * 100)}% of {aim})" if p else ''
    return (f'a shorter translation, as short as the raw\'s lines where its room narrows: letter_items {{"items":[{{"n":{n},"text":"…"}}]}} '
            f'(size {size} is {round(size / aim * 100)}% of the {aim} the raw\'s letters call for{most}{room_said(room)}); no bigger size fits, so when no shorter words say it, '
            f'leave it: review {{"dismiss":[{{"n":{n},"kind":"size","why":"…","anyway":true}}]}}')


def room_said(room):
    """room_letters' answer as said to the agent: how many letters each line holds at the raw's size."""
    if not room:
        return ''
    each = room['each']
    lines = f"1 line of {each[0]} letters" if len(each) == 1 else f"{len(each)} lines of {', '.join(map(str, each))} letters"
    return f"; at the raw's size this room holds {lines}, about {sum(each)} in all, no word longer than {max(each)}"


def room_letters(pg_, it, text, font_file, aim, h0=100):
    """How long a translation fits an item's room at the raw's size (`aim`, raw px, at `h0` %): the raw's lines (or
    fewer, when the room is too short for them) on the drawn room, at the raw's leading, and the letters of the
    text's own width each holds (L2-2's "¡DEMO-/NIOS!" in a "DAMN!" balloon: a shorter word, of as many letters).
    -> {each: letters a line, top to bottom} or None."""
    import flow
    import fontpick
    from PIL import ImageFont
    room = flow.room_inside(pg_.raw, it)
    rooms_of = rooms_on(pg_, it, room) if room is not None else None
    chars = [c for c in flow.drawn(str(text or '')) if not c.isspace()] or list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
    if not rooms_of or not aim:
        return None
    try:
        f = ImageFont.truetype(P.font_file(font_file), max(4, int(round(aim))))
        lead = flow.raw_leading(it, aim, fontpick.cap_ratio(P.font_file(font_file)))
    except Exception:  # noqa: BLE001
        return None
    # (a letter as wide as the text's own on average, a little wider as plan draws them)
    adv = sum(f.getlength(c) for c in chars) / len(chars) * aim / max(4, int(round(aim))) * h0 / 100 * 1.06
    rooms = None
    for k in range(max(1, len(it.get('lines') or [])), 0, -1):
        rooms = rooms_of(aim * lead, aim)(k)
        if rooms and min(rooms) >= adv:
            break
        rooms = None
    if not rooms or adv <= 0:
        return None
    return {'each': [int(r // adv) for r in rooms]}


def room_ink(pg_, lang, name, it):
    """balloon_ink's answer on the item's room as review measures it (flow.room_inside, 2 px in from the outline),
    for a balloon whose region balloon_ink could not close (f8's item 11, an oval open to the panel's white at its
    tail: no CHECK where review saw "CAFÉ." on its outline). -> {bounds, edge, filled, inside, ink, at} or None."""
    import flow
    t = next((x for x in pg_.texts(lang) if x['name'] == name), None)
    room = flow.room_inside(pg_.raw, it)
    if not t or not t.get('bounds') or room is None:
        return None
    x0, y0, x1, y1 = [int(v) for v in t['bounds']]
    filled = cv2.dilate(room.astype(np.uint8), np.ones((5, 5), np.uint8))
    clean = pg_.ground_gray()
    X0, Y0, X1, Y1 = max(0, x0 - 4), max(0, y0 - 4), min(pg_.W, x1 + 4), min(pg_.H, y1 + 4)
    lv = cv2.cvtColor(pg_.type_box(lang, (X0, Y0, X1, Y1)), cv2.COLOR_BGR2GRAY)
    ink = np.abs(lv.astype(np.int16) - clean[Y0:Y1, X0:X1]) > 40
    if ink.sum() < 20:
        return None
    return {'bounds': (x0, y0, x1, y1), 'edge': min(x0, y0, pg_.W - x1, pg_.H - y1), 'filled': filled,
            'inside': cv2.erode(filled, np.ones((9, 9), np.uint8)) > 0, 'ink': ink, 'at': (X0, Y0)}


def letter_boxes(it):
    """The raw's letters' boxes of an item, raw px: its OCR lines (its box may take in the drawing beside them),
    else its letters' box."""
    return [[int(round(v)) for v in b] for b in (it.get('lines') or [it['text_box']])]


ART_KEEP = 0.9  # share of the raw's letters' distance to the drawing an open text keeps at least


def art_clear(raw, it, reach):
    """The distance (raw px) to the drawing around an item lettered on the open page: the drawing, the pixels far
    from its ground within `reach` of its letters' box, the raw's letters' box left out. -> (the distance field,
    its corner) or None."""
    import flow
    H, W = raw.shape[:2]
    tb = [int(round(v)) for v in it['text_box']]
    X0, Y0, X1, Y1 = max(0, tb[0] - reach), max(0, tb[1] - reach), min(W, tb[2] + reach), min(H, tb[3] + reach)
    ground, spread = flow.item_ground(raw, it, None)
    d = (np.abs(raw[Y0:Y1, X0:X1].astype(np.int16) - np.asarray(ground, np.int16)).max(2) > max(80, spread + 25)).astype(np.uint8)
    for b in letter_boxes(it):
        d[max(0, b[1] - 4 - Y0):max(0, b[3] + 4 - Y0), max(0, b[0] - 4 - X0):max(0, b[2] + 4 - X0)] = 0
    # (a screentone's dots closed into its patch; specks of the scan are no drawing)
    d = cv2.morphologyEx(d, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(d, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 30
    d = keep[lab]
    if not d.any():
        return None
    return cv2.distanceTransform((~d).astype(np.uint8), cv2.DIST_L2, 3), (X0, Y0)


def art_keep(raw, it):
    """The raw's letters' distance to the drawing around an item lettered on the open page (art_clear; a low
    percentile of their pixels'), when at least CLEAR_RAW. -> (the distance field, its corner, the raw's distance)
    or None."""
    import flow
    tb = [int(round(v)) for v in it['text_box']]
    got = art_clear(raw, it, int(max(tb[2] - tb[0], tb[3] - tb[1]) * 0.6))
    if got is None:
        return None
    dt, (X0, Y0) = got
    h, w = dt.shape
    ground, spread = flow.item_ground(raw, it, None)
    ds = []
    for b in letter_boxes(it):
        rc = raw[b[1]:b[3], b[0]:b[2]].astype(np.int16)
        ry, rx = np.nonzero(np.abs(rc - np.asarray(ground, np.int16)).max(2) > max(80, spread + 25))
        ds.append(dt[np.clip(ry + b[1] - Y0, 0, h - 1), np.clip(rx + b[0] - X0, 0, w - 1)])
    ds = np.concatenate(ds) if ds else np.zeros(0)
    if len(ds) < 20:
        return None
    raw_c = float(np.percentile(ds, 3))
    return (dt, (X0, Y0), raw_c) if raw_c >= CLEAR_RAW else None


def art_dist(keep, xs, ys, dx=0.0, dy=0.0):
    """How far letters (their pixels xs, ys, raw px), moved by (dx, dy), keep from the drawing (art_keep's field):
    a low percentile of theirs."""
    dt, (X0, Y0), _ = keep
    h, w = dt.shape
    return float(np.percentile(dt[np.clip(np.round(ys + dy).astype(int) - Y0, 0, h - 1), np.clip(np.round(xs + dx).astype(int) - X0, 0, w - 1)], 3))


def art_crowds(pg_, lang, name, it):
    """A text lettered on the open page (a balloon detect found no outline of: q15's "NO… NO PUEDE SER…" left of a
    face) nearer the drawing than ART_KEEP of the raw's letters' distance to it (art_keep). -> (its distance px, the
    raw's, the move away (dx, dy) raw px) or None."""
    t = next((x for x in pg_.texts(lang) if x['name'] == name), None)
    if not t or not t.get('bounds'):
        return None
    keep = art_keep(pg_.raw, it)
    if keep is None:
        return None
    dt, (X0, Y0), raw_c = keep
    h, w = dt.shape
    clean = pg_.ground_gray()
    x0, y0, x1, y1 = [int(v) for v in t['bounds']]
    x0, y0, x1, y1 = max(x0, X0, 0), max(y0, Y0, 0), min(x1, X0 + w, pg_.W), min(y1, Y0 + h, pg_.H)
    if x1 <= x0 or y1 <= y0:
        return None
    lv = cv2.cvtColor(pg_.type_box(lang, (x0, y0, x1, y1)), cv2.COLOR_BGR2GRAY)
    ty, tx = np.nonzero(np.abs(lv.astype(np.int16) - clean[y0:y1, x0:x1]) > 40)
    if len(ty) < 20:
        return None
    dd = dt[ty + y0 - Y0, tx + x0 - X0]
    ours = float(np.percentile(dd, 3))
    if ours >= ART_KEEP * raw_c:
        return None
    # (away from the drawing's nearest part, as far as the raw's letters keep)
    near = dd <= np.percentile(dd, 3)
    gy, gx = np.gradient(dt)
    vx, vy = float(gx[ty[near] + y0 - Y0, tx[near] + x0 - X0].mean()), float(gy[ty[near] + y0 - Y0, tx[near] + x0 - X0].mean())
    nrm = max(1e-3, np.hypot(vx, vy))
    step = raw_c * ART_KEEP - ours + 2
    return ours, raw_c, (int(round(step * vx / nrm)), int(round(step * vy / nrm)))


def item_issues(pg_, lang, name, it, aim, sure, text):
    """What a letterer would still fix on a lettered item: [(kind, CHECK text, move)]: kinds edge, outline, off,
    panel, onto (another item's letters), small, hyphen, overlap; `move` the (dx, dy) raw px that would fix it when a move can."""
    import flow
    out = []
    t = next((x for x in pg_.texts(lang) if x['name'] == name), {})
    # (lettering detect put on the art in a light region the drawing closes, a balloon the page's edge cuts, keeps
    # inside its outline too: flow.room_inside)
    roomed = flow.room_inside(pg_.raw, it) is not None
    b = pg_.balloon_ink(lang, name, it) if it['kind'] == 'balloon' or roomed else None
    if (b is None and it['kind'] == 'balloon') or (roomed and (b is None or b.get('ink') is None)):
        # (its room's own outline when balloon_ink measures no ink there: q10's 11 lines in a balloon the page cuts
        # ran 35 px under it, unchecked)
        b = room_ink(pg_, lang, name, it) or b
    if b is None and it['kind'] == 'balloon':
        ac = art_crowds(pg_, lang, name, it)
        if ac:
            out.append(('outline', f"{name}: its letters come within {round(ac[0])} px of the drawing, where the raw's keep "
                        f"{round(ac[1])} px", ac[2]))
    short = b and edge_short(b['bounds'], pg_.W, pg_.H, edge_room(pg_, it))
    if short:
        d, lim, mv = short
        out.append(('edge', f"{name}: {max(0, d)} raw px from the page's edge (a balloon cut by the page keeps its letters "
                    f"inside, {lim} px at least: as near as the raw's)", mv))
    elif b and b.get('ink') is None and b['edge'] < 14:
        # (nearer the page's edge than balloon_ink measures a balloon, as the raw's letters are: on their middle)
        off = off_raw(pg_, it, name, b)
        if off:
            out.append(off)
    elif b and b.get('ink') is not None:
        share, on = outline_cross(b)
        rf = raw_fit(pg_, it)
        if crosses(b, rf):
            ink, (X0, Y0) = b['ink'], b['at']
            hh, ww = ink.shape
            outm = ink & ~b['inside'][Y0:Y0 + hh, X0:X0 + ww]
            ys, xs = np.nonzero(outm)
            iy, ix = np.nonzero(ink)
            # (away from where it crosses, by its depth: a few px)
            dx, dy = float(ix.mean() - xs.mean()), float(iy.mean() - ys.mean())
            nrm = max(1e-3, np.hypot(dx, dy))
            step = 3
            mv = (int(round(step * dx / nrm)), int(round(step * dy / nrm)))
            out.append(('outline', f"{name}: {round(share * 100)}% of its letters cross the balloon's outline ({on} px on it; raw px "
                        f"{[int(xs.min() + X0), int(ys.min() + Y0), int(xs.max() + X0), int(ys.max() + Y0)]})", mv))
        elif crowded(cw := crowds(b, rf), int(b['ink'].sum())):
            near, dmin, at, depth = cw
            ink, (X0, Y0) = b['ink'], b['at']
            iy, ix = np.nonzero(ink)
            # (away from where it comes close, as far as it must)
            dx, dy = float(ix.mean() + X0 - (at[0] + at[2]) / 2), float(iy.mean() + Y0 - (at[1] + at[3]) / 2)
            nrm = max(1e-3, np.hypot(dx, dy))
            step = int(np.ceil(depth)) + 1
            mv = (int(round(step * dx / nrm)), int(round(step * dy / nrm)))
            out.append(('outline', f"{name}: its letters come within {round(dmin)} px of the balloon's outline ({near} px of them, raw px {at}), "
                        f"where the raw's letters keep {round(rf['clear'])} px: on the art beyond it to the eye", mv))
        ref = flow.centre_ref(pg_.raw, it)
        if ref is None:
            dx_, dy_, cv_, rv_ = pg_.off_centre(b['filled'], b['ink'], b['at'])
            if (cv_ and abs(dy_) > max(10, 0.04 * (cv_[1] - cv_[0]))) or (rv_ and abs(dx_) > max(10, 0.04 * (rv_[1] - rv_[0]))):
                out.append(('off', f"{name}: off the balloon's middle by dx {dx_}, dy {dy_} raw px", (dx_ if rv_ else 0, dy_ if cv_ else 0)))
        else:
            off = off_raw(pg_, it, name, b)
            if off:
                out.append(off)
    if t.get('bounds') and it['kind'] != 'balloon':
        # (a balloon's text keeps inside its outline, the check above: a balloon may cross into the next panel as
        # drawn, and the panels found around it are rough; review judges it so too)
        # (its outline with it, and a margin: q15's "CUADERNO" in an 11 px white ring touched the panel's edge)
        ol = float(pg_.__dict__.get('_outline', {}).get(name) or 0) + 2
        bo = [t['bounds'][0] - ol, t['bounds'][1] - ol, t['bounds'][2] + ol, t['bounds'][3] + ol]
        pb = flow.panel_cross(pg_.raw, bo, it['text_box'], t.get('rotation') or 0)
        if pb:
            x0, y0, x1, y1 = bo
            mv = (pb[0] + 3 - x0 if x0 < pb[0] + 3 else (pb[2] - 3 - x1 if x1 > pb[2] - 3 else 0), pb[1] + 3 - y0 if y0 < pb[1] + 3 else (pb[3] - 3 - y1 if y1 > pb[3] - 3 else 0))
            out.append(('panel', f"{name}: it crosses the panel border (panel {pb})", mv))
        else:
            fk = flow.frame_keep(pg_.raw, bo, it['text_box'], t.get('size') or aim or 0) if not t.get('rotation') else None
            if fk:
                out.append(('panel', f"{name}: {fk[0]} raw px from the panel's border, where the raw's letters keep {fk[1]}", fk[2]))
    if t.get('bounds'):
        # (a balloon's too: two texts of one double balloon, Fire Punch p061's «PARECE QUE NO TIENE FRÍO» over «ES UN
        # BENDECIDO», each kept inside the outline they share and so never said)
        ol = float(pg_.__dict__.get('_outline', {}).get(name) or 0) + 2
        hit = onto_other(pg_, it, [t['bounds'][0] - ol, t['bounds'][1] - ol, t['bounds'][2] + ol, t['bounds'][3] + ol])
        if hit:
            out.append(('onto', f"{name}: it runs onto item {hit[0]}'s letters (raw px {hit[1]}), where the raw's keep clear of them", None))
    if sure and aim and t.get('size') and t['size'] < MIN_SIZE * aim - 0.15:
        out.append(('small', f"{name}: size {t['size']} raw px, the raw's letters call for {aim} ({round(t['size'] / aim * 100)}%)", None))
    # (Spanish: a long word broken between its syllables is a letterer's, not a cut word)
    syl = lang == 'es' and not it.get('sfx')
    keep = flow.HYPHEN_RAW if syl and (flow.raw_lines(it) or {}).get('hyphen') else None
    cut = [l for l in (t.get('text') or '').split('\n') if l.rstrip().endswith('-') and not own_hyphen(l.split()[-1], text, syl, keep)]
    if cut:
        out.append(('hyphen', f"{name}: a word is cut with a hyphen ({cut[0].split()[-1]})", None))
    try:
        lid = P.find(P.tree(pg_.c), f'lang_{lang}', name)['id']
        over = flow.lines_overlap(P.line_rects(pg_.c.run('type.info', layer=lid) or {}))
    except SystemExit:
        over = []
    if over:
        out.append(('overlap', f"{name}: lines {over[0][0] + 1} and {over[0][1] + 1} touch each other", None))
    return out


def onto_other(pg_, it, bo):
    """Another item whose raw lines a text's bounds `bo` (raw px, its outline in) cover, where the item's own raw lines
    don't (onto_lines, on the page's items). -> (n, its lines' box) or None."""
    import flow
    try:
        its = flow.items_of(pg_)
    except Exception:  # noqa: BLE001
        return None
    return onto_lines(its, it, bo)


def onto_lines(its, it, bo):
    """Another item of `its` ({n: item}) whose raw lines a text's bounds `bo` (raw px) cover, where the item's own raw
    lines don't: Hiyoku p010's two thought blocks on the stripes, each at the raw's size and its accents' leading, ran
    into each other. letter_items' CHECK and review's "onto". -> (n, its lines' box) or None."""
    own = [float(v) for v in ocr_union(it.get('lines')) or it['text_box']]
    for n, o in its.items():
        if n == int(it['n']) or not o.get('lines') or o.get('in_art'):
            continue
        b = ocr_union(o['lines'])
        if min(bo[2], b[2]) - max(bo[0], b[0]) < 4 or min(bo[3], b[3]) - max(bo[1], b[1]) < 4:
            continue
        if min(own[2], b[2]) - max(own[0], b[0]) > 0 and min(own[3], b[3]) - max(own[1], b[1]) > 0:
            continue  # (the raw's own lines meet there: so may the text)
        return n, [int(v) for v in b]
    return None


def ocr_union(lines):
    """The box around OCR line boxes (x0, y0, x1, y1), or None."""
    ls = [b for b in lines or [] if len(b) == 4]
    return [min(b[0] for b in ls), min(b[1] for b in ls), max(b[2] for b in ls), max(b[3] for b in ls)] if ls else None


def item_of(pg_, name):
    """Detect's item a text `name` (fragment_<n>_k) letters (flow.items_of), or None."""
    import flow
    n = P.fragment_n(name)
    try:
        return flow.items_of(pg_).get(n) if n is not None else None
    except Exception:  # noqa: BLE001
        return None


def edge_room(pg_, it):
    """How near each of the page's edges a text may come (raw px, left top right bottom): 14, or as near as the
    raw's own letters come to that edge (a balloon the page cuts, "RIGHT…" 6 px from it), 3 at least. Side by
    side: q10's "THAT REMINDS ME" 8 px from the right edge let its 10 lines run up to 6 px from the top, where the
    raw's keep 31."""
    tb = it['text_box']
    return tuple(14 if d >= 16 else int(max(3, d - 2)) for d in (tb[0], tb[1], pg_.W - tb[2], pg_.H - tb[3]))


def edge_short(bounds, W, H, lim):
    """A text's box `bounds` nearer a page's edge than edge_room's `lim` for it: (its px to that edge, that side's
    lim, the (dx, dy) raw px that take it back to every lim) or None."""
    x0, y0, x1, y1 = bounds
    d = (x0, y0, W - x1, H - y1)
    near = [i for i in range(4) if d[i] < lim[i]]
    if not near:
        return None
    i = min(near, key=lambda i: d[i] - lim[i])
    mv = (lim[0] - x0 if d[0] < lim[0] else (d[2] - lim[2] if d[2] < lim[2] else 0),
          lim[1] - y0 if d[1] < lim[1] else (d[3] - lim[3] if d[3] < lim[3] else 0))
    return d[i], lim[i], mv


def off_raw(pg_, it, name, b):
    """The 'off' issue of a text whose reference is the raw's letters' middle (flow.centre_ref; `b` its
    balloon_ink): off by more than a tenth of their block's side (6 px at least, 10 px past its 6 % as before),
    review's measure, or None. -> (kind, CHECK text, move)."""
    import flow
    ref = flow.centre_ref(pg_.raw, it)
    if ref is None:
        return None
    x0, y0, x1, y1 = b['bounds']
    # (as far as the page lets it go: a text at the page's edge is as centred as it can be, q10's tall block in a
    # balloon the page cuts)
    dx_ = round(flow.on_page(ref[0] - (x0 + x1) / 2, [x0, y0, x1, y1], pg_.W, 0))
    dy_ = round(flow.on_page(ref[1] - (y0 + y1) / 2, [x0, y0, x1, y1], pg_.H, 1))
    ins = flow.balloon_inside(pg_.raw, it)
    rb = (flow.raw_letters_box(pg_.raw, it, ins) if ins is not None else None) or it['text_box']
    tx = max(6.0, min(max(10, 0.06 * (x1 - x0)), 0.1 * (rb[2] - rb[0])))
    ty = max(6.0, min(max(10, 0.06 * (y1 - y0)), 0.1 * (rb[3] - rb[1])))
    if abs(dx_) > tx or abs(dy_) > ty:
        return ('off', f"{name}: off the raw's letters' middle by dx {dx_}, dy {dy_} raw px (centred where the raw's letters are)", (dx_, dy_))
    return None


def own_hyphen(part, text, syllables=False, keep=None):
    """Whether a line's last word ending in a hyphen is the text's own (a compound broken at its hyphen, "FARIS-"
    of "FARIS-CHAN"), not a word cut by the layout ("MALDI-"); with `syllables` (the raw breaks a word with a hyphen
    too, "EVERY- / ONE…") a word broken between its syllables as the raw's is ("TO-" of "TODOS…"); `keep`: the letters a
    side keeps at least, flow.syllable_cuts'."""
    import flow
    if any(w == part or (w.startswith(part) and len(w) > len(part)) for w in text.split()):
        return True
    head = part[:-1]
    return syllables and any(w.startswith(head) and len(head) in flow.syllable_cuts(w, keep) for w in text.split())


def ctx_like(it):
    """The raw's line structure for an item (flow.raw_lines), None for a sound effect's."""
    import flow
    return None if not it or it.get('sfx') else flow.raw_lines(it)


def badness(iss):
    """How bad a set of issues is, for keeping the best try: crossing the outline, panel or page first."""
    w = {'outline': 4, 'panel': 4, 'edge': 4, 'overlap': 3, 'onto': 3, 'hyphen': 3, 'small': 2, 'off': 1}
    return sum(w.get(k, 1) for k, _, _ in iss)


def try_move(pg_, lang, name, lid, it, aim, sure, text, iss, said):
    """The issues' moves (away from the outline, inside the panel or the page) tried, kept when they fix more than
    they break. The outline's up to three in a row, each from where the last left it (f3's "¿Q-QUÉ?": 3 px off the
    line its "?" still sat on it, and the move was undone). -> the issues after."""
    for kind in ('edge', 'panel', 'outline'):
        cur, moved = iss, [0, 0]
        for _ in range(3 if kind == 'outline' else 1):
            mv = next((m for k, _, m in cur if k == kind and m and (m[0] or m[1])), None)
            if not mv:
                break
            pg_.c.run('type.edit', layer=lid, move=[mv[0] * pg_.s, mv[1] * pg_.s])
            moved = [moved[0] + mv[0], moved[1] + mv[1]]
            cur = item_issues(pg_, lang, name, it, aim, sure, text)
            if badness(cur) < badness(iss):
                break
        if not (moved[0] or moved[1]):
            continue
        if badness(cur) < badness(iss):
            said.append(f'moved {moved[0]:+.0f}, {moved[1]:+.0f} px ({kind})')
            iss = cur
        else:
            pg_.c.run('type.edit', layer=lid, move=[-moved[0] * pg_.s, -moved[1] * pg_.s])
    return iss


def sizes_to_try(start, aim, sure, wide, h0, fixed=False):
    """The ladder's tries, in a letterer's order: [(size raw px, hscale %, said)]: the size it has (or the raw's)
    with its lines broken again, then smaller in 4 % steps down to MIN_SIZE of the raw's (narrowed at each step
    first when the font is wider than the raw's letters), then narrowed, then down to LAST_SIZE (said)."""
    base = aim if (aim and sure) else start
    floor = MIN_SIZE * base if (aim and sure) else 0.8 * start
    # (`fixed`: the width asked, its group's: smaller only, never narrowed)
    hs = [h0] + ([] if fixed else [h for h in (92, MIN_HSCALE) if h < h0])
    out, k = [], 1.0
    while base * k >= floor - 1e-6:
        for h in (hs if wide else hs[:1]):
            out.append((round(base * k, 1), h, False))
        k = round(k - 0.04, 2)
    if not wide:
        out += [(round(floor, 1), h, False) for h in hs[1:]]
    last = LAST_SIZE * base if (aim and sure) else 0.7 * start
    s_ = floor * 0.95
    # (the smallest size review and letter_items call the raw's, narrowest, tried before any under it: q3-q8's item 4,
    # "¿Q-QUÉ…?" over 8 lines like the raw's 9, fit at 85% narrowed to 85, where the 5% steps went 87.4% then 83%)
    low = float(np.ceil(SIZE_LOW * base * 10 - 1e-6)) / 10 if (aim and sure) else None
    while s_ >= last - 1e-6:
        if low and s_ < low - 0.05 and low < floor - 0.05:
            out.append((low, hs[-1], True))
            low = None
        out.append((round(s_, 1), hs[-1], True))
        s_ *= 0.95
    return out


HYPHEN_BEFORE = 0.8  # of the size aimed at: a long word broken at a syllable before the text is set smaller than this, a hyphen being a typesetter's last resort (approved pages: "PATÉTICO." and "¿MIEMBROS" whole at 0.8-0.85, where 0.95 cut 32 words they kept)


HYPHEN_ONE_WORD = 0.72  # ... a text of one word: a balloon's whole text cut in two, "PATÉ- / TICO.", only when smaller won't do


def hyphen_floor(text):
    """The share of the size aimed at a text goes down to with its words whole."""
    return HYPHEN_ONE_WORD if len(str(text or '').split()) == 1 else HYPHEN_BEFORE


def hyphen_first(tries, aim, syllables, text=''):
    """sizes_to_try's tries in the order a letterer breaks a word: [(size, hscale, said, syllables)]: its words
    whole down to HYPHEN_BEFORE of the size aimed at, then from the top again with a long word that fits no line
    broken at a Spanish syllable ("AGRADECI- / MIENTO") before any smaller (`syllables`; else words whole alone)."""
    if not syllables:
        return [(s, h, low, False) for s, h, low in tries]
    near = [(s, h, low, False) for s, h, low in tries if aim and s >= hyphen_floor(text) * aim - 0.05]
    return near + [(s, h, low, True) for s, h, low in tries]


def settle(pg_, lang, name, it, ctx):
    """Item `it`'s text `name`, lettered, with its issues fixed in a letterer's order (see the module): each try
    planned on the balloon's own shape (no render) and checked on the view when it fits; the best kept.
    ctx: {text, forced, font_file, aim, sure, hscale, n_raw, area, outline (raw px)}. -> {checks: [CHECK ...], tried: [...],
    note?: said when smaller than MIN_SIZE of the raw's letters}."""
    import flow
    text, aim, sure = ctx['text'], ctx.get('aim'), ctx.get('sure')
    lid = P.find(P.tree(pg_.c), f'lang_{lang}', name)['id']
    said = []
    ol = float(ctx.get('between', ctx.get('outline')) or 0) * pg_.s
    pg_.unoverlap(lang, name, ol)
    iss = item_issues(pg_, lang, name, it, aim, sure, text)
    if any(k == 'off' for k, _, _ in iss) and it['kind'] == 'balloon':
        flow.centre_item(pg_, lang, name, lid, it)
        iss = item_issues(pg_, lang, name, it, aim, sure, text)
    if iss:
        iss = try_move(pg_, lang, name, lid, it, aim, sure, text, iss, said)
    if not iss:
        return {'checks': [], 'tried': said}
    t0 = next((x for x in pg_.texts(lang) if x['name'] == name), {})
    cur = {'text': t0.get('text'), 'size': t0.get('size'), 'hscale': ctx.get('hscale') or 100}
    best = (badness(iss), -(cur['size'] or 0), dict(cur), iss)
    inside = balloon_inside_page(pg_, it)
    # (its lines' rooms on the balloon's own shape, row by row)
    rooms_of = rooms_on(pg_, it, inside) if inside is not None else None
    area = ctx['area']
    wide = (ctx.get('hscale') or 100) < 100
    renders, like, unlike = 0, ctx.get('like'), False
    tries = sizes_to_try(cur['size'] or aim or 12, aim, sure, wide, ctx.get('hscale') or 100, bool(ctx.get('width_asked')))
    for size, hs, low, syl in hyphen_first(tries, aim or cur['size'], ctx.get('syllables'), text):
        if renders >= MAX_TRIES:
            break
        for tight in ([False, True] if hs <= MIN_HSCALE else [False]):
            body = plan(text, ctx['forced'], ctx['font_file'], size, hs, rooms_of, area, ctx.get('n_raw') or 1, leading=ctx.get('leading') or 1.15, block=ctx.get('block'), like=ctx.get('like'), tight=tight, syllables=syl)
            if body is not None:
                break
        if body is None or (unlike and (low or flow.unlike_lines(body.split('\n'), like))):
            continue
        renders += 1
        apply(pg_, lang, name, lid, it, body, size, hs, area, ol)
        iss = item_issues(pg_, lang, name, it, aim, sure, text)
        if iss:
            iss = try_move(pg_, lang, name, lid, it, aim, sure, text, iss, said)
        said.append(f"size {size}{'' if hs == 100 else f', hscale {hs}'}, {body.count(chr(10)) + 1} lines: "
                    + (', '.join(sorted({k for k, _, _ in iss})) or 'fits'))
        if low:
            # (under MIN_SIZE on purpose: nothing bigger fitted; said in a note, no CHECK)
            iss = [x for x in iss if x[0] != 'small']
        if badness(iss) < best[0] or (badness(iss) == best[0] and size > -best[1]):
            best = (badness(iss), -size, {'text': body, 'size': size, 'hscale': hs}, iss)
        if not iss and not low and like and not ctx['forced'] and flow.unlike_lines(body.split('\n'), like):
            # (it fits, its lines unlike the raw's (review's "lines"): a size down to MIN_SIZE with lines like the raw's
            # before it, the planned ones alone rendered; yeo p001's 11-line caption fitted at the raw's size in 14
            # lines narrowed to 85, in 12 at 90% of it)
            unlike = True
            continue
        if not iss:
            note = (f"size {size} raw px, {round(size / aim * 100)}% of the size aimed at: no bigger size fits this text in the balloon "
                    f"(tried down from {round(MIN_SIZE * 100)}%, narrowed to {hs}%); a shorter translation would be bigger") if low and aim else None
            return {'checks': [], 'tried': said, **({'note': note} if note else {})}
    if not renders:
        # (no try fitted the balloon's measured shape, a tiny one lettered to its outline: its own lines, smaller,
        # checked on the view all the same)
        for size in sorted({round(MIN_SIZE * (aim or cur['size'] or 12), 1), round(LAST_SIZE * (aim or cur['size'] or 12), 1)}, reverse=True):
            # (its lines planned in the balloon's box all the same, broken like the raw's, never one line past the
            # balloon: Fire Punch p001's «...¡HERMANO!» went out whole over the outline)
            body = (None if ctx['forced'] else plan(text, False, ctx['font_file'], size, cur['hscale'], None, area, ctx.get('n_raw') or 1,
                                                     leading=ctx.get('leading') or 1.15, block=ctx.get('block'), like=ctx.get('like'),
                                                     syllables=bool(ctx.get('syllables')))) or cur['text'] or text
            apply(pg_, lang, name, lid, it, body, size, cur['hscale'], area, ol)
            iss = item_issues(pg_, lang, name, it, aim, sure, text)
            iss = [x for x in iss if x[0] != 'small']
            said.append(f"size {size} (the balloon's shape measured no room): " + (', '.join(sorted({k for k, _, _ in iss})) or 'fits'))
            if badness(iss) < best[0]:
                best = (badness(iss), -size, {'text': body, 'size': size, 'hscale': cur['hscale']}, iss)
            if not iss:
                return {'checks': [], 'tried': said, 'note': f"size {size} raw px, {round(size / (aim or size) * 100)}% of the size aimed at: "
                        "no bigger size fits this text in the balloon"}
        # (the size the raw's own room plans for it, between those two steps: facil p002's «NO ME IMPORTA» kept 68% of the
        # raw's letters with 81% planned)
        p = plan_ladder(pg_, it, text, ctx['font_file'], aim, sure, ctx.get('hscale') or 100, ctx['forced']) if aim else None
        if p and p['size'] > -best[1]:
            apply(pg_, lang, name, lid, it, p['text'], p['size'], p['hscale'], area, ol)
            iss = [x for x in item_issues(pg_, lang, name, it, aim, sure, text) if x[0] != 'small']
            said.append(f"size {p['size']} (the raw's room): " + (', '.join(sorted({k for k, _, _ in iss})) or 'fits'))
            if badness(iss) <= best[0]:
                best = (badness(iss), -p['size'], {'text': p['text'], 'size': p['size'], 'hscale': p['hscale']}, iss)
    _, _, keep, iss = best
    t1 = next((x for x in pg_.texts(lang) if x['name'] == name), {})
    if (t1.get('text'), t1.get('size')) != (keep['text'], keep['size']):
        apply(pg_, lang, name, lid, it, keep['text'], keep['size'], keep['hscale'], area, ol)
        iss = try_move(pg_, lang, name, lid, it, aim, sure, text, item_issues(pg_, lang, name, it, aim, sure, text), [])
    return {'checks': [f'CHECK {m}' for _, m, _ in iss], 'tried': said}


MAX_TRIES = 7  # renders of the ladder per item at most (each try is checked on the page's view)


def balloon_inside_page(pg_, it):
    import flow
    return flow.room_inside(pg_.raw, it)


def apply(pg_, lang, name, lid, it, body, size, hscale, area, outline=0.0):
    """One try set on the text: its lines (point text), size and width; centred in its balloon (or where it was)."""
    b0 = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
    pg_.do({'op': 'text', 'group': f'lang_{lang}', 'name': name, 'text': body, 'point': True, 'size': size, 'hscale': hscale})
    b1 = (pg_.c.run('type.info', layer=lid) or {}).get('bounds')
    if b0 and b1:
        pg_.c.run('type.edit', layer=lid, move=[(b0[0] + b0[2] - b1[0] - b1[2]) / 2, (b0[1] + b0[3] - b1[1] - b1[3]) / 2])
    pg_.unoverlap(lang, name, outline)
    if it['kind'] == 'balloon' or (not it.get('sfx') and len(it.get('lines') or []) >= 3):
        # (a block of lines on the art too, on the raw's letters' middle: Hiyoku p010's «SO IN SHORT…» kept the middle of its first try, taller,
        # and every smaller one ran onto the block under it all the same)
        import flow
        flow.centre_item(pg_, lang, name, lid, it)
