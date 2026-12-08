"""Fonts for a page's texts, chosen before typesetting: each block's lettering measured on the raw (colour, outline,
letter height, line pitch, stroke weight, slant, width), three candidate fonts of the library found by code (the
closest by those features, then by the shape of the block's own words drawn in each), and the AI picking one of the
three per block from a sheet (the raw beside the candidates). The typesetter gets the font and the style ready."""
import functools
import base64, difflib, json, os, re
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import hints

REF = 'HAMBURGEFONTSIVQXZ'
# how many of the library's fonts closest in measures (weight, lean, width) are compared by shape: deterministic and
# free, ~1 ms a font a word
POOL = int(os.environ.get('CAPIKOMA_FONT_POOL') or 200)
FEATURE_VERSION = 2


# ---------------------------------------------------------------- measuring lettering (raw or rendered)

def _ink_stats(glyph):
    """Weight, slant and the letters' height of a binary glyph image (uint8 0/1, one line or more): stroke width
    (2 x area / perimeter) and slant (degrees, + = leaning right), both independent of the size."""
    a = float(glyph.sum())
    if a < 20:
        return None
    cnts, _ = cv2.findContours(glyph.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    per = sum(cv2.arcLength(c, True) for c in cnts)
    sw = 2 * a / max(per, 1.0)
    return {'sw': sw, 'slant': slant_of(glyph)}


def slant_of(glyph):
    """The shear (degrees) that stands the strokes upright: the one whose column profile is sharpest."""
    ys, xs = np.nonzero(glyph)
    if len(xs) < 20:
        return 0.0
    yc = ys.mean()
    best, ba = -1, 0.0
    for ang in np.arange(-24, 24.1, 2):
        t = np.tan(np.radians(ang))
        sx = np.round(xs + (ys - yc) * t).astype(int)
        h = np.bincount(sx - sx.min())
        v = float((h.astype(np.float64) ** 2).sum())
        if v > best:
            best, ba = v, ang
    return float(ba)


def line_angle(glyph):
    """A line of lettering's tilt (degrees, + = clockwise, as typeset.py's rotate): the straight line through the
    middle of each column's ink, weighted by its ink. 0 for a line too short to tell."""
    h, w = glyph.shape
    if w < 1.4 * h or glyph.sum() < 30:  # (a short word counts: a tilted HAH is 1.5 times as wide as tall)
        return 0.0
    cols = glyph.sum(0).astype(np.float64)
    keep = cols > 0
    if keep.sum() < 10:
        return 0.0
    ys = np.arange(h, dtype=np.float64)[:, None]
    mid = (glyph * ys).sum(0)[keep] / cols[keep]
    xs = np.arange(w, dtype=np.float64)[keep]
    slope = np.polyfit(xs, mid, 1, w=cols[keep])[0]
    return float(np.degrees(np.arctan(slope)))


# a worn face's specks a letter, at least: the holes and bits smaller than a counter (CCElephantmenAged's 9-11, an inline
# face's cuts 1.3 (CC Slaphappy Open), a clean face's and a scan's letters' 0-0.2)
WORN = 3.0


def specks(glyph, letters):
    """Holes and bits of ink smaller than a counter (1.2 % of the letters' height squared) in a binary line image, a
    letter: a worn face's texture."""
    g = (np.asarray(glyph) > 0).astype(np.uint8)
    small = 0.012 * g.shape[0] ** 2
    nb, _, sb, _ = cv2.connectedComponentsWithStats(np.pad(1 - g, 1, constant_values=1), connectivity=4)
    ni, _, si, _ = cv2.connectedComponentsWithStats(g, connectivity=8)
    return (int((sb[2:, 4] < small).sum()) + int((si[1:, 4] < small).sum())) / max(1, letters)


@functools.lru_cache(maxsize=1024)
def worn(path, cap=54):
    """A font whose letters are worn (an aged, distressed face: specks over WORN a letter on REF)."""
    try:
        f = ImageFont.truetype(path, max(8, int(round(cap / cap_ratio(path)))))
        im = render(f, REF)
    except Exception:  # noqa: BLE001
        return False
    return im is not None and specks(im, len(REF)) > WORN


HOLLOW = 0.65  # background closed inside 'HLTI' (no counters of their own) per ink px: outline, shaded, lined faces
BOXED_FILL = 0.75  # letters' pieces this full of their box, with a hole in them: letters cut out of banners or bars


def decorative(glyph):
    """A face drawn for decoration, not for lettering, on 'HLTI' rendered: hollow (outline, shaded, inline, lined
    paper) or boxed (each letter cut out of a filled banner or bar). The automatic picks leave them out."""
    if glyph is None or not glyph.any():
        return False
    inv = np.pad((1 - glyph).astype(np.uint8), 1, constant_values=1)
    n, lab = cv2.connectedComponents(inv, connectivity=4)
    outside = lab[0, 0]
    holes = float(((lab > 0) & (lab != outside)).sum()) / glyph.sum()
    if holes > HOLLOW:
        return True
    k, _, st, _ = cv2.connectedComponentsWithStats(glyph.astype(np.uint8), connectivity=8)
    fills = [st[i, cv2.CC_STAT_AREA] / (st[i, 2] * st[i, 3]) for i in range(1, k) if st[i, 2] * st[i, 3] > 100]
    return bool(fills and float(np.median(fills)) > BOXED_FILL and holes > 0.02)


def font_features(path, cap=100):
    """A font's features on REF at a cap height of `cap` px: stroke/cap, slant, advance per letter/cap, and its
    cap ratio (cap height / size). None when it can't draw REF."""
    try:
        f = ImageFont.truetype(path, 100)
        bb = f.getbbox('H')
        capr = (bb[3] - bb[1]) / 100
        if capr <= 0.2:
            return None
        size = int(round(cap / capr))
        f = ImageFont.truetype(path, size)
        im = render(f, REF)
    except Exception:
        return None
    if im is None:
        return None
    st = _ink_stats(im)
    if not st:
        return None
    return {'sw': st['sw'] / cap, 'slant': st['slant'], 'adv': im.shape[1] / cap / len(REF), 'capr': capr,
            'deco': bool(decorative(render(f, 'HLTI')))}


def render(font, text, stroke=0):
    """`text` (one line) drawn black on white in `font` -> tight binary image (uint8 0/1), or None."""
    try:
        bb = font.getbbox(text, stroke_width=stroke)
    except Exception:
        return None
    w, h = bb[2] - bb[0] + 4, bb[3] - bb[1] + 4
    if w <= 4 or h <= 4 or w > 20000 or h > 4000:
        return None
    im = Image.new('L', (w, h), 0)
    ImageDraw.Draw(im).text((2 - bb[0], 2 - bb[1]), text, fill=255, font=font, stroke_width=stroke, stroke_fill=255)
    a = np.array(im) > 127
    ys, xs = np.nonzero(a)
    if not len(xs):
        return None
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)


def feature_index(fonts, cache_path, log=print):
    """Features of every library font [(family, path as typeset takes it, file)], cached by file and mtime."""
    try:
        cache = json.load(open(cache_path, encoding='utf-8'))
        if cache.get('v') != FEATURE_VERSION:
            cache = {}
    except Exception:
        cache = {}
    feats = cache.get('fonts', {})
    out, new = [], 0
    for fam, path, fp in fonts:
        try:
            mt = os.path.getmtime(fp)
        except OSError:
            continue
        k = path
        if k not in feats or feats[k].get('mtime') != mt:
            feats[k] = {'mtime': mt, 'f': font_features(fp)}
            new += 1
        if feats[k]['f']:
            out.append((fam, path, fp, feats[k]['f']))
    if new:
        log(f'font features: {new} new font(s) measured')
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        tmp = cache_path + f'.{os.getpid()}.tmp'
        json.dump({'v': FEATURE_VERSION, 'fonts': feats}, open(tmp, 'w', encoding='utf-8'))
        os.replace(tmp, cache_path)
    return out


def _lab(bgr):
    return cv2.cvtColor(np.asarray(bgr, np.uint8).reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)


def ground_of(lab, lh):
    """The colour the letters sit on (Lab), found inside the lettering's own box: the flat colour that still covers
    the most after an erosion a third of a line wide. A balloon's inside is wide; a letter's fill (a yellow shout's)
    is a stroke wide and goes. (The ring around the box was the drawing around a tiny balloon: the balloon itself
    then read as a white letter, typeset white on white.)"""
    q = np.round(lab / 10).astype(np.int16)
    keys = q[..., 0].astype(np.int32) * 10000 + q[..., 1].astype(np.int32) * 100 + q[..., 2]
    vals, counts = np.unique(keys, return_counts=True)
    k = max(1, int(lh / 3)) | 1
    # (a block read as one line: a kernel hundreds of px wide took seconds a call; the same count on a smaller mask)
    f = max(1, k // 15)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ((k // f) | 1,) * 2)
    best, best_n = None, -1
    for v in vals[np.argsort(counts)[::-1][:4]]:
        m = (keys == v).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))  # JPEG speckle
        n = int(cv2.erode(m if f == 1 else cv2.resize(m, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_NEAREST), ker).sum())
        if n > best_n:
            best, best_n = m, n
    if best is None or best.sum() == 0:
        return np.median(lab.reshape(-1, 3), 0)
    return np.median(lab[best > 0], 0)


OUTLINE_MOST = 0.35  # an outline (letters of the ground's colour inside it) no thicker than this share of the line's height


def measure_block(img, lines, box, s, pitch_lines=None):
    """A block's lettering on the page image (BGR, page px; `lines` the OCR's line boxes and `box` the block's, raw
    px; s = page px per raw px) -> style dict (raw px): color (RGB of the letters' fill), stroke ({size, color}) when
    the letters are outlined, cap (letter height without the outline), pitch (line to line), width (of the widest
    line), sw/slant (weight, lean), glyph (binary image of the longest line, for comparing fonts), line_text index.
    None when no lettering is found."""
    H, W = img.shape[:2]
    rows = lines or [box]
    hs = sorted(b[3] - b[1] for b in rows)
    lh = hs[len(hs) // 2] * s
    x0, y0, x1, y1 = [v * s for v in (min(b[0] for b in rows), min(b[1] for b in rows), max(b[2] for b in rows), max(b[3] for b in rows))]
    g = max(2, int(lh * 0.15))
    X0, Y0, X1, Y1 = max(0, x0 - g), max(0, y0 - g), min(W, x1 + g), min(H, y1 + g)
    crop = img[Y0:Y1, X0:X1]
    if crop.size == 0:
        return None
    ol = hints.outlined_letters(img, [x0, y0, x1, y1], s)
    if ol:
        # light letters outlined in black over a tone (a SFX "Tap"): measured on their fill; on the box's colours the
        # tone's grey was the letters, outlined 58 px thick, turned 22 degrees
        p, (OX, OY), rgb = ol
        out = {'color': [int(v) for v in np.median(rgb[p['fill'] > 0], 0)],
               'stroke': {'size': round(p['width'] / s, 2), 'color': '#%02x%02x%02x' % tuple(int(v) for v in hints.ring_core(rgb, p['ring'] > 0))}}
        got = _shape_stats(out, p['fill'], rows, OX, OY, s, hs, lines, pitch_lines)
        h = hints.outlined_height(p['fill'])
        if got and h and len(rows) == 1:
            # (one word: its tall letters' height; the rows' band ran from the T's top to the p's tail)
            if got.get('sw'):
                got['sw'] *= got['cap'] * s / h
            got['cap'] = round(h / s, 2)
        if got:
            # (the tilt and the lean of a few big letters: level unless clearly tilted, the lean on the fill set level)
            ang, vert = hints.outlined_angle(p['fill'] > 0)
            f8 = (p['fill'] > 0).astype(np.uint8) * 255
            if ang and not vert:
                f8 = cv2.warpAffine(f8, cv2.getRotationMatrix2D((f8.shape[1] / 2, f8.shape[0] / 2), ang, 1.0), f8.shape[::-1], flags=cv2.INTER_NEAREST)
            got['rotate'] = round(ang, 1) if not vert else 0.0
            got['slant'] = slant_of(f8 > 0)
        return got
    lab = _lab(crop.reshape(-1, 3)).reshape(crop.shape)
    bg_lab = ground_of(lab, lh)
    de = np.linalg.norm(lab - bg_lab, axis=2)
    inl = np.zeros(crop.shape[:2], bool)
    for b in rows:
        bx0, by0, bx1, by1 = [v * s - o for v, o in zip(b, (X0, Y0, X0, Y0))]
        inl[max(0, by0 - g):by1 + g, max(0, bx0 - g):bx1 + g] = True
    ink = ((de > 35) & inl).astype(np.uint8)
    ink0 = ink.copy()  # (before its pieces are sorted: an outline network may reach the drawing beside it)
    n, cl, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(n, bool)
    # specks out (outlined letters of stacked lines touch each other: no limit on a piece's height), and pieces that
    # reach the crop's edge: a tiny balloon's outline or the drawing (it read the HAA of a small balloon as black)
    hh_, ww_ = ink.shape
    keep[1:] = st[1:, 4] >= 6 * s
    edge = (st[:, 0] == 0) | (st[:, 1] == 0) | (st[:, 0] + st[:, 2] >= ww_) | (st[:, 1] + st[:, 3] >= hh_)
    if (keep & ~edge).any():
        keep &= ~edge
    ink = keep[cl].astype(np.uint8)
    if ink.sum() < 30 * s:
        return None
    body = ground_filled_letters(ink0, lab, bg_lab, lh)
    if body is not None:
        ring_ = ink0.astype(bool) & ~body.astype(bool)
        # (an outline this thick for the line's height is not one: yellow letters outlined in brown, their outlines
        # touching, read as white letters in a 19 px brown outline on SBR p071)
        if ring_.any() and float(np.percentile(cv2.distanceTransform(ink0, cv2.DIST_L2, 3)[ring_], 90)) * 2 > OUTLINE_MOST * lh:
            body = None
    if body is not None:
        ink = ink0
        # letters in the ground's own colour inside a light outline (black letters outlined in white on a black
        # panel): the letters are the outline's enclosed bodies; measured on the outline alone they were hollow
        # and the closest font was a horror font
        to_rgb_ = lambda c: [int(v) for v in cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_LAB2BGR)[0, 0][::-1]]
        ring = ink.astype(bool) & ~body.astype(bool)
        # (the ring's width: twice the distance to its edge along its middle; the median over the whole ring read
        # half of it)
        w_ = float(np.percentile(cv2.distanceTransform(ink, cv2.DIST_L2, 3)[ring], 90)) * 2 if ring.any() else 2.0
        out = {'color': to_rgb_(bg_lab), 'stroke': {'size': round(w_ / s, 2), 'color': '#%02x%02x%02x' % tuple(to_rgb_(np.median(lab[ring], axis=0)))}}
        return _shape_stats(out, body, rows, X0, Y0, s, hs, lines, pitch_lines)
    px = lab[ink > 0]
    # two colours (a fill inside an outline) or one
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, lbl, cen = cv2.kmeans(px, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    lbl = lbl.ravel()
    share = np.bincount(lbl, minlength=2) / len(lbl)
    dt = cv2.distanceTransform(ink, cv2.DIST_L2, 3)[ink > 0]
    inner = [float(np.median(dt[lbl == k])) if (lbl == k).any() else 0 for k in range(2)]
    # outlined: two colours, both far from the ground (a plain letter's anti-aliased rim is between the letter and
    # the ground), one inside the other, the ring at least a raw px thick
    far_bg = min(np.linalg.norm(c - bg_lab) for c in cen)
    outlined = min(share) >= 0.18 and np.linalg.norm(cen[0] - cen[1]) >= 45 and far_bg >= 55 and abs(inner[0] - inner[1]) >= 0.6
    to_rgb = lambda c: [int(v) for v in cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_LAB2BGR)[0, 0][::-1]]
    out = {}
    fill_k = int(np.argmax(inner)); edge_k = 1 - fill_k
    if outlined:
        cnts, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        per = max(1.0, sum(cv2.arcLength(c, True) for c in cnts))
        fill = np.zeros(ink.shape, np.uint8); fill[ink > 0] = (lbl == fill_k)
        w = ring_width(ink, fill, min(float((lbl == edge_k).sum()) / per, 2 * float(np.median(dt[lbl == edge_k]))))
        outlined = w >= 1.25 * s  # thinner is the anti-aliased rim against a gradient
    if outlined:
        # a letter's fill stays within its line: a "fill" spanning lines is the box behind the letters (a
        # translucent caption's white read as the fill of black letters, typeset white on white)
        fm = np.zeros(ink.shape, np.uint8); fm[ink > 0] = (lbl == fill_k)
        nf, _, fst, _ = cv2.connectedComponentsWithStats(fm, connectivity=8)
        if nf > 1:
            big = fst[1:, 3] > 1.6 * lh
            if fst[1:, 4][big].sum() >= 0.3 * fst[1:, 4].sum():
                outlined = False
    if outlined:
        fill = np.zeros(ink.shape, np.uint8); fill[ink > 0] = (lbl == fill_k)
        out['color'] = core_color(lab, fill, to_rgb(cen[fill_k]))
        out['stroke'] = {'size': round(w / s, 2), 'color': '#%02x%02x%02x' % tuple(to_rgb(cen[edge_k]))}
        # the letters are their fill: the outlines join them into one blob
        glyph = cv2.morphologyEx(fill, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    else:
        far = int(np.argmax([np.linalg.norm(c - bg_lab) for c in cen]))
        letters = np.zeros(ink.shape, np.uint8); letters[ink > 0] = (lbl == far)
        out['color'] = core_color(lab, letters, to_rgb(cen[far]))
        glyph = ink
    return _shape_stats(out, glyph, rows, X0, Y0, s, hs, lines, pitch_lines)


def _shape_stats(out, glyph, rows, X0, Y0, s, hs, lines, pitch_lines):
    """measure_block's measures of the letters' shape `glyph` (crop mask): height, pitch, width, weight, lean, tilt."""
    # per line: the letters' rows (height without the outline) and extent
    caps, tops, widths, line_glyphs = [], [], [], []
    for b in rows:
        bx0, by0, bx1, by1 = [v * s - o for v, o in zip(b, (X0, Y0, X0, Y0))]
        sub = glyph[max(0, by0):by1, max(0, bx0):bx1]
        ys, xs = np.nonzero(sub)
        if len(ys) < 10:
            continue
        # the letters' band: rows holding near half the line's busiest row (accents, commas and the next line's
        # letters reaching into this line's box aside)
        cnt = sub.sum(1)
        # (a low bar: italic stems are thin, a high one kept only the H's crossbar and halved the size; the next
        # line reaching in is cut by the pitch and OCR-height limits below)
        band = np.flatnonzero(cnt >= 0.15 * cnt.max())
        caps.append(float(band[-1] - band[0] + 1)); tops.append(max(0, by0) + band[0])
        widths.append(float(xs.max() - xs.min() + 1))
        line_glyphs.append(sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    if not caps:
        return None
    cap = float(np.median(caps))
    pl = pitch_lines if pitch_lines is not None else lines
    if pl and len(pl) > 1:
        # line to line from the OCR's line boxes (their middles; the lines it read, not the bands added for unread
        # ones, which doubled "LO SÉ / POR LAS"'s pitch): the letters' bands of touching outlined lines ran into each
        # other and read half the pitch
        mids = sorted((b[1] + b[3]) / 2 for b in pl)
        lh_ = float(np.median([b[3] - b[1] for b in pl]))
        # two lines read with unread ones between ("I CAN" ... "TRACKS"): the gap counts as that many lines
        steps = [d / max(1, round(d / (1.35 * lh_))) for d in np.diff(mids)]
        pitch = float(np.median(steps)) * s
    else:
        pitch = float(np.median(np.diff(sorted(tops)))) if len(tops) > 1 else cap * 1.3
    if len(tops) > 1:
        cap = min(cap, pitch * 0.92)  # letters taller than the line pitch would overlap: the band took more
    if lines:
        cap = min(cap, float(hs[-1] * s))  # nor taller than the OCR's tallest line (a balloon's outline joined the band)
    st_ = _ink_stats(glyph)
    longest = int(np.argmax(widths))
    # the tilt of the lettering: each line's own, kept when they agree (a single word too: a tilted HAH)
    angs = [line_angle(gl) for gl in line_glyphs]
    angs = [a for a in angs if a]
    rot = 0.0
    if angs and max(angs) - min(angs) < 6:
        rot = float(np.median(angs))
        rot = rot if abs(rot) >= 3 else 0.0
    out['rotate'] = round(rot, 1)
    # the lean, measured on each line set level first (a tilted word read as leaning)
    sl = []
    for gl, a in zip(line_glyphs, [line_angle(g) for g in line_glyphs]):
        g8 = (gl > 0).astype(np.uint8) * 255
        if a:
            hh, ww = g8.shape
            M = cv2.getRotationMatrix2D((ww / 2, hh / 2), a, 1.0)
            g8 = cv2.warpAffine(g8, M, (ww, hh), flags=cv2.INTER_NEAREST)
        if (g8 > 0).sum() >= 30:
            sl.append(slant_of(g8 > 0))
    lean = float(np.median(sl)) if sl else None
    out.update(cap=round(cap / s, 2), pitch=round(pitch / s, 2), width=round(max(widths) / s, 2),
               sw=(st_['sw'] / cap) if st_ else None, slant=lean if lean is not None else (st_['slant'] if st_ else 0.0),
               adv=None, glyph=line_glyphs[longest], line=longest, lines=len(caps))
    return out


def ground_filled_letters(ink, lab, bg_lab, lh=None):
    """Letters filled with the ground's colour inside a light outline: the outline's enclosed regions (one level
    in: the letters' bodies; the counters sit inside a second outline ring, one level further, and stay open), when
    they are large next to the outline itself (a plain letter's counters are a small share of it). uint8 mask or
    None."""
    if not ink.any():
        return None
    L_ink, L_bg = float(np.median(lab[ink > 0][:, 0])), float(bg_lab[0])
    dark = L_ink < L_bg - 60
    if L_ink < L_bg + 60 and not dark:
        return None  # (an outline lighter or darker than the ground only)
    cnts, hier = cv2.findContours(ink, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return None
    hier = hier[0]
    depth = []
    for i in range(len(cnts)):
        d, p = 0, hier[i][3]
        while p >= 0:
            d += 1; p = hier[p][3]
        depth.append(d)
    body = np.zeros(ink.shape, np.uint8)
    # (one call per level, not one per contour: 15 000 calls were 11 s of a page's review, Fire Punch c007 p177)
    for lv, val in ((1, 1), (2, 0)):
        sel = [cnts[i] for i in range(len(cnts)) if depth[i] % 4 == lv]
        if sel:
            cv2.drawContours(body, sel, -1, val, -1)
    body &= (ink == 0).astype(np.uint8)
    # letter-sized bodies only (not the gaps between outlines, nor a region the drawing closes)
    n, lb, st, _ = cv2.connectedComponentsWithStats(body, connectivity=8)
    hh, ww = body.shape
    ok = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        edge = x == 0 or y == 0 or x + w >= ww or y + h >= hh
        ok[i] = not edge and (lh is None or 0.3 * lh <= h <= 1.3 * lh) and a >= 20
    body = ok[lb].astype(np.uint8)
    nb = int(ok.sum())
    letters_ink = cv2.dilate(body, np.ones((7, 7), np.uint8)) & ink
    if nb < 2 or body.sum() < 0.45 * max(1, letters_ink.sum()):
        return None
    if dark:
        # white letters in a dark outline on a light ground (a SFX over the art): the bodies are letter-shaped (a T,
        # an H, an O's ring). Plain dark letters enclose only their counters (B O D), round or half-round blobs
        cs, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        sol = [cv2.contourArea(c) / max(1.0, cv2.contourArea(cv2.convexHull(c))) for c in cs]
        if not sol or sum(1 for v in sol if v < 0.85) < 0.5 * len(sol):
            return None
    return body


_CAPS_ONLY = {}


def caps_only(path):
    """A font whose small letters are capitals too (or small capitals): its a and e as tall as its A and E."""
    if path not in _CAPS_ONLY:
        try:
            f = ImageFont.truetype(path, 100)
            h = lambda c: (lambda b: b[3] - b[1])(f.getbbox(c))
            _CAPS_ONLY[path] = h('a') > 0.85 * h('A') and h('e') > 0.85 * h('E')
        except Exception:
            _CAPS_ONLY[path] = False
    return _CAPS_ONLY[path]


def ring_width(ink, fill, most):
    """The outline's thickness (px): how far the fill must grow to take in most of the outline's pixels (a drop
    shadow on one side is the rest, and counting it made the outline twice as thick). At most `most` (the ring's mean)."""
    edge = ink & (1 - fill)
    tot = float(edge.sum())
    for r in range(1, int(most) + 2):
        grown = cv2.dilate(fill, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        if (grown & edge).sum() >= 0.95 * tot:
            return float(min(r, most))
    return float(most)


def core_color(lab, m, default):
    """The colour of the inside of a letter mask (its pixels away from the edges: the rims mix with the outline
    and the ground, and their mean read a bright yellow as ochre). RGB."""
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
    inner = dt >= max(1.5, 0.5 * float(dt.max()))
    if inner.sum() < 10:
        return default
    c = np.median(lab[inner], 0)
    return [int(v) for v in cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_LAB2BGR)[0, 0][::-1]]


def line_text(ocr_text, source):
    """The words of `source` (the AI's reading, with its spaces) that an OCR line read (it drops spaces, misreads
    a letter): the source span best aligned with it. The OCR text itself when nothing aligns."""
    src = re.sub(r'\s+', ' ', (source or '').upper()).strip()
    pos = [i for i, ch in enumerate(src) if ch != ' ']
    a = ''.join(src[i] for i in pos)
    b = re.sub(r'\s+', '', (ocr_text or '').upper())
    if not a or not b:
        return (ocr_text or '').upper()
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    blocks = [m for m in sm.get_matching_blocks() if m.size]
    if not blocks or sum(m.size for m in blocks) < 0.5 * len(b):
        return (ocr_text or '').upper()
    i0 = blocks[0].a - blocks[0].b
    i1 = blocks[-1].a + blocks[-1].size + (len(b) - blocks[-1].b - blocks[-1].size)
    i0, i1 = max(0, i0), min(len(a), i1)
    return src[pos[i0]:pos[i1 - 1] + 1]


# ---------------------------------------------------------------- candidates



BLANK_CACHE = os.path.join(os.environ.get('CAPIKOMA_ROOT') or os.environ.get('VISORIA_ROOT') or '/data', '.capikoma', 'font-blank.json')
_BLANK_DISK = None


def _blank_disk():
    global _BLANK_DISK
    if _BLANK_DISK is None:
        import atexit
        atexit.register(lambda: _BLANK_DISK and _blank_save(True))
        try:
            _BLANK_DISK = json.load(open(BLANK_CACHE, encoding='utf-8'))
        except Exception:
            _BLANK_DISK = {}
    return _BLANK_DISK


_BLANK_SAVED = [0.0]


def _blank_save(force=False):
    import time
    if not force and time.time() - _BLANK_SAVED[0] < 2:
        return
    _BLANK_SAVED[0] = time.time()
    try:
        os.makedirs(os.path.dirname(BLANK_CACHE), exist_ok=True)
        tmp = BLANK_CACHE + f'.{os.getpid()}.tmp'
        json.dump(_BLANK_DISK, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False)
        os.replace(tmp, BLANK_CACHE)
    except OSError:
        pass


def blank_glyphs(font_path, text):
    """The characters of `text` a font draws as nothing (some fonts map Á or Ñ to an empty glyph: the cmap says the
    letter is there and the page shows a gap). Spaces aside. Kept per font and character on disk (font-blank.json,
    by the file's mtime): a page's fonts step drew every character of its texts in hundreds of fonts, the font
    opened again for each one, 4.4 of its 7 s."""
    chars = sorted({c for c in text if not c.isspace()})
    if not chars:
        return ''
    try:
        mt = str(os.path.getmtime(font_path))
    except OSError:
        return ''.join(chars)
    disk = _blank_disk()
    rec = disk.get(font_path)
    if not rec or rec.get('mtime') != mt:
        rec = disk[font_path] = {'mtime': mt, 'blank': '', 'seen': ''}
    todo = [c for c in chars if c not in rec['seen']]
    if todo:
        try:
            f = ImageFont.truetype(font_path, 48)
        except Exception:
            f = None
        for ch in todo:
            if f is None:
                blank = True
            else:
                im = Image.new('L', (96, 96), 0)
                ImageDraw.Draw(im).text((16, 8), ch, fill=255, font=f)
                blank = not np.asarray(im).any()
            rec['seen'] += ch
            rec['blank'] += ch if blank else ''
        _blank_save()
    return ''.join(c for c in chars if c in rec['blank'])


_ACCENT = {}


def accent_marks(font_path, letter_h, capr, lower=True):
    """How a font's accents draw at a letter height of `letter_h` px (`capr` its cap ratio): the marks of á é ó ú
    (Á É Ó Ú for capitals) above their letters, their ink (antialiased) over the font size² and their length (the
    mark's diagonal) over the letter height. -> (ink, length), (0, 0) for a font without them. Cached."""
    s = max(6, int(round(letter_h / max(1e-3, capr))))
    k = (font_path, s, lower)
    if k not in _ACCENT:
        out = []
        try:
            f = ImageFont.truetype(font_path, s)
            for a, b in zip('áéóú' if lower else 'ÁÉÓÚ', 'aeou' if lower else 'AEOU'):
                ims = []
                for ch in (a, b):
                    im = Image.new('L', (4 * s, 4 * s), 0)
                    ImageDraw.Draw(im).text((s, s), ch, fill=255, font=f)
                    ims.append(np.asarray(im, np.float32) / 255)
                rows = np.nonzero(ims[1].any(axis=1))[0]
                m = ims[0][:max(0, rows[0] - 1)] if len(rows) else ims[0][:0]
                ys, xs = np.nonzero(m > 0.5)
                out.append((float(m.sum()) / s / s, float(np.hypot(np.ptp(ys) + 1, np.ptp(xs) + 1)) / max(1.0, letter_h) if len(ys) else 0.0))
        except Exception:
            out = []
        _ACCENT[k] = (float(np.mean([o[0] for o in out])), float(np.mean([o[1] for o in out]))) if out else (0.0, 0.0)
    return _ACCENT[k]


_ASCII = {}


def ascii_guillemets(font_path, text):
    """The guillemets of `text` a font draws as its "<<" / ">>" (as tall, as wide, the same ink: KGRedHands' «One
    Scout Prevails» read <<One Scout Prevails>> in CMP3-sonnet's note); a real «'s chevrons are smaller. Cached."""
    out = ''
    for ch, pair in (('«', '<<'), ('»', '>>')):
        if ch not in text:
            continue
        k = (font_path, ch)
        if k not in _ASCII:
            try:
                f = ImageFont.truetype(font_path, 100)
                a, b = render(f, ch), render(f, pair)
                same = a is not None and b is not None and abs(np.log(a.shape[0] / b.shape[0])) < 0.1 and abs(np.log(a.shape[1] / b.shape[1])) < 0.25
                if same:
                    br = cv2.resize(b.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                    same = (a.astype(bool) & br).sum() / max(1, (a.astype(bool) | br).sum()) >= 0.6
                _ASCII[k] = bool(same)
            except Exception:
                _ASCII[k] = False
        out += ch if _ASCII[k] else ''
    return out


@functools.lru_cache(maxsize=4096)
def _font(path, size):
    return ImageFont.truetype(path, size)


_SCORES = {}


def shape_score(glyph, font_path, text, capr):
    """How alike the raw's line (binary, its letters' height = glyph rows) and `text` drawn in a font are: the
    overlap of the two shapes at the same size (1 = same), less the difference of their widths. Kept per glyph,
    font and text (a group's candidates scored each font again on each member: 6 s a page's fonts)."""
    import zlib
    key = (glyph.shape, zlib.crc32(np.ascontiguousarray(glyph).tobytes()), font_path, text, capr)
    if key not in _SCORES:
        if len(_SCORES) > 50000:
            _SCORES.clear()
        _SCORES[key] = _shape_score(glyph, font_path, text, capr)
    return _SCORES[key]


def _shape_score(glyph, font_path, text, capr):
    h, w = glyph.shape
    try:
        f = _font(font_path, max(8, int(round(h / capr))))
    except Exception:
        return -1.0
    im = render(f, text)
    if im is None:
        return -1.0
    aspect = abs(np.log((im.shape[1] / im.shape[0]) / (w / h)))
    rs = cv2.resize(im * 255, (w, h), interpolation=cv2.INTER_AREA) > 127
    a, b = cv2.dilate(glyph, np.ones((3, 3), np.uint8)) > 0, glyph > 0
    inter = (rs & a).sum() + (rs & b).sum()
    union = rs.sum() + b.sum()
    return float(inter / max(1, union)) - 0.6 * aspect


def candidates(style, text, index, need, prefer=(), k=3, pool=POOL, missing=lambda path, text: ''):
    """Three fonts for a block (distinct families): the `pool` closest by features (weight, lean, width), plus the
    work's own fonts (`prefer`), ranked by shape_score on the block's longest line `text`. `need` = characters every
    candidate must have (the translations'); `missing(path, text)` = the characters a font lacks.
    -> [(score, family, path)]."""
    missing_glyphs = missing
    sw, sl = style.get('sw'), style.get('slant') or 0.0
    g = style['glyph']
    adv = g.shape[1] / g.shape[0] / max(1, len(re.sub(r'\s', '', text)) + 0.35 * text.count(' '))
    def dist(f):
        d = abs(np.log(max(1e-3, f['sw']) / max(1e-3, sw))) * 2.0 if sw else 0
        d += abs(f['slant'] - sl) / 8.0
        d += abs(np.log(f['adv'] / max(1e-3, adv))) * 1.5
        return d
    # (decorative faces only when the work names them)
    ranked = sorted((e for e in index if not e[3].get('deco')), key=lambda e: dist(e[3]))
    chosen, seen = [], set()
    for e in ranked:
        if len(chosen) >= pool:
            break
        if missing_glyphs(e[1], need + text) or blank_glyphs(e[2], need + text):
            continue
        chosen.append(e)
    for e in index:
        if e[1] in prefer and e not in chosen and not missing_glyphs(e[1], need + text) and not blank_glyphs(e[2], need + text):
            chosen.append(e)
    scored = sorted(((shape_score(g, e[2], text, e[3]['capr']), e[0], e[1], e[2], e[3]['capr']) for e in chosen), reverse=True)
    out, looks = [], []
    for sc, fam, path, fp, capr in scored:
        key = re.sub(r'\s*(bold|italic|regular|heavy|light|black|medium|int|oblique|ital|\bbd\b|\bit\b)\s*', ' ', fam.lower()).strip()
        if key in seen:
            continue
        # the same letters under another name (a font file copied with a new family name): one of them
        try:
            look = render(ImageFont.truetype(fp, 60), text)
        except Exception:
            look = None
        if look is not None and any(alike(look, o) for o in looks):
            continue
        seen.add(key); out.append((sc, fam, path)); looks.append(look)
        if len(out) == k:
            break
    return out


def alike(a, b, most=0.9):
    """Two renders of the same text that are the same letters (IoU at one size above `most`)."""
    if a is None or b is None or abs(np.log((a.shape[1] / a.shape[0]) / (b.shape[1] / b.shape[0]))) > 0.05:
        return False
    rb = cv2.resize(b * 255, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA) > 127
    aa = a > 0
    return (aa & rb).sum() / max(1, (aa | rb).sum()) >= most


# ---------------------------------------------------------------- the AI's pick

PICK_SCHEMA = {'type': 'object', 'properties': {'picks': {'type': 'array', 'items': {
    'type': 'object', 'properties': {'n': {'type': 'integer'}, 'pick': {'type': 'string', 'enum': ['A', 'B', 'C', 'D', 'E']}},
    'required': ['n', 'pick'], 'additionalProperties': False}}}, 'required': ['picks'], 'additionalProperties': False}

PICK_PROMPT = '''Each row of this sheet is one piece of lettering of a manga page: its number, then the ORIGINAL lettering
cut from the page (set level), then candidates A, B, C (and D, E on some rows): the translation drawn in different
fonts, in the colours measured on the original. For each row pick the candidate whose letterforms look most like the original's: hand-lettered or typed,
weight, width, slant, roundness, the feel of the strokes. Ignore the words and their length; judge the letter shapes.
Rows whose originals share one lettering style should get the same font when it is among their candidates.'''


def pick_sheet(rows, path):
    """The sheet the AI judges: per row its number, the raw crop and the three candidates. rows = [(n, crop BGR,
    [BGR renders])]."""
    H = 110
    pad = 12
    def fit(im, h=H, maxw=420):
        f = min(h / im.shape[0], maxw / im.shape[1])
        return cv2.resize(im, (max(1, int(im.shape[1] * f)), max(1, int(im.shape[0] * f))), interpolation=cv2.INTER_AREA)
    lines = []
    for n, crop, rends in rows:
        cells = [fit(crop)] + [fit(r) for r in rends]
        W = 60 + sum(c.shape[1] + 50 for c in cells)
        row = np.full((H + 2 * pad, W, 3), 255, np.uint8)
        cv2.putText(row, str(n), (8, H // 2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        x = 60
        for j, c in enumerate(cells):
            if j:
                cv2.putText(row, 'ABCDE'[j - 1], (x, H // 2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 0, 0), 2)
                x += 30
            row[pad:pad + c.shape[0], x:x + c.shape[1]] = c
            cv2.rectangle(row, (x - 2, pad - 2), (x + c.shape[1] + 1, pad + c.shape[0] + 1), (180, 180, 180), 1)
            x += c.shape[1] + 20
        lines.append(row)
    W = max(r.shape[1] for r in lines)
    sheet = np.vstack([np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0)), constant_values=255) for r in lines])
    f = min(1.0, 1568 / max(sheet.shape[:2]))
    if f < 1:
        sheet = cv2.resize(sheet, (int(sheet.shape[1] * f), int(sheet.shape[0] * f)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, sheet)
    return path


def draw_sample(font_path, text, style, h=90):
    """`text` (lines joined) drawn in a font, in the style's colours, on a light ground: a candidate's cell."""
    capr = 0.7
    try:
        f = ImageFont.truetype(font_path, 100); bb = f.getbbox('H'); capr = max(0.2, (bb[3] - bb[1]) / 100)
    except Exception:
        pass
    size = max(10, int(h * 0.42 / capr))
    f = ImageFont.truetype(font_path, size)
    sw = int(round((style.get('stroke') or {}).get('size', 0) / max(1e-3, style.get('cap') or 1) * size * capr))
    txt = text.replace('\n', ' ')
    bb = f.getbbox(txt, stroke_width=sw)
    W, Hh = bb[2] - bb[0] + 20, bb[3] - bb[1] + 20
    fill = tuple(style.get('color') or (0, 0, 0))
    stc = (style.get('stroke') or {}).get('color')
    bg = (255, 255, 255) if sum(fill) < 600 or stc else (60, 60, 60)
    im = Image.new('RGB', (max(20, W), max(20, Hh)), bg)
    ImageDraw.Draw(im).text((10 - bb[0], 10 - bb[1]), txt, font=f, fill=fill, stroke_width=sw,
                            stroke_fill=tuple(int(stc[i:i + 2], 16) for i in (1, 3, 5)) if stc and sw else None)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def ai_pick(client, model, sheet_path):
    """The AI's pick per row of the sheet (llmcall: Claude or OpenRouter). -> ({row: candidate index}, usage)."""
    import llmcall
    res, usage = llmcall.call(model, [sheet_path], PICK_PROMPT, PICK_SCHEMA, effort='low', max_tokens=2000)
    return {int(p['n']): 'ABCDE'.index(p['pick']) for p in res.get('picks', [])}, usage


# ---------------------------------------------------------------- one page

def same_style(a, b):
    """Two blocks lettered alike (one font for both): both outlined or both plain, letter heights within 1.5x
    (1.8x outlined) and stroke weights within a third."""
    if bool(a.get('stroke')) != bool(b.get('stroke')):
        return False
    # plain letters of clearly other colours (dark red pants, grey whispers) are other lettering
    if not a.get('stroke') and np.linalg.norm(_lab([a['color'][::-1]])[0] - _lab([b['color'][::-1]])[0]) > 35:
        return False
    # the colour is each block's own (an orange and a yellow shout share their font); outlined shouts of one
    # page share it across sizes too (the big laugh and the balloons around it)
    if max(a['cap'], b['cap']) > (1.8 if a.get('stroke') else 1.5) * min(a['cap'], b['cap']):
        return False
    if a.get('sw') and b.get('sw') and max(a['sw'], b['sw']) > 1.35 * min(a['sw'], b['sw']):
        return False
    return True


def group_styles(styles):
    """Blocks with one lettering style together: [[block indices]] (blocks without a style alone)."""
    groups = []
    for i, st in enumerate(styles):
        if st is None:
            continue
        for g in groups:
            if same_style(styles[g[0]], st):
                g.append(i); break
        else:
            groups.append([i])
    return groups


def harmonize_group(styles, group):
    """A group's member measured far smaller than the group (under 60% of its usual letter height: a bad OCR box, a
    piece of the drawing) takes the group's usual height and colour, in place."""
    if len(group) < 3:
        return
    caps = sorted(styles[k]['cap'] for k in group)
    usual = caps[len(caps) // 2]
    ref = min(group, key=lambda k: abs(styles[k]['cap'] - usual))
    for k in group:
        if styles[k]['cap'] < 0.6 * usual:
            styles[k] = dict(styles[k], cap=styles[ref]['cap'], color=styles[ref]['color'], pitch=styles[ref]['pitch'])
            if styles[ref].get('stroke'):
                styles[k]['stroke'] = styles[ref]['stroke']


def group_candidates(members, index, need, prefer=(), k=3, pool=POOL, missing=lambda path, text: ''):
    """Candidates for a group: [(style, line text)] of its blocks; each block's own pool, every font scored on
    every block's line, ranked by the mean. -> [(score, family, path)]."""
    found = {}
    for st, text in members:
        for _, fam, path in candidates(st, text, index, need, prefer, k=k * 4, pool=pool, missing=missing):
            found[path] = fam
    by_path = {e[1]: e for e in index}
    scored = []
    for path, fam in found.items():
        e = by_path[path]
        sc = float(np.mean([shape_score(st['glyph'], e[2], text, e[3]['capr']) for st, text in members]))
        scored.append((sc, fam, path, e[2]))
    scored.sort(reverse=True)
    out, looks, seen = [], [], set()
    probe = members[0][1]
    for sc, fam, path, fp in scored:
        key = re.sub(r'\s*(bold|italic|regular|heavy|light|black|medium|int|oblique|ital|\bbd\b|\bit\b)\s*', ' ', fam.lower()).strip()
        if key in seen:
            continue
        try:
            look = render(ImageFont.truetype(fp, 60), probe)
        except Exception:
            look = None
        if look is not None and any(alike(look, o) for o in looks):
            continue
        seen.add(key); out.append((sc, fam, path)); looks.append(look)
        if len(out) == k:
            break
    return out


def lean_class(styles):
    """'italic', 'upright' or None (can't tell) for a group's lettering: the median lean of its blocks."""
    v = [abs(st.get('slant')) for st in styles if st and st.get('slant') is not None]
    if not v:
        return None
    m = float(np.median(v))
    return 'italic' if abs(m) >= 10 else ('upright' if abs(m) <= 5 else None)


def lean_ok(entry, cls):
    """A font (index entry) that leans as the lettering does."""
    if cls is None:
        return True
    sl = abs(entry[3]['slant'])
    return sl >= 8 if cls == 'italic' else sl <= 6


def group_score(members, entry):
    """shape_score of one font (an index entry) over a group's blocks, averaged."""
    return float(np.mean([shape_score(st['glyph'], entry[2], text, entry[3]['capr']) for st, text in members]))


CAPS = 'HEBDNRTAMSOU'


@functools.lru_cache(maxsize=512)
def cap_ratio(path):
    """Cap height / size of a font: its capitals' median height on a 100 pt face (a hand-lettered face's H can stand
    over its other letters: New Wild Words' 0.86 against 0.80, and its letters were set 7 % under the raw's)."""
    try:
        f = ImageFont.truetype(path, 100)
        hs = [b[3] - b[1] for b in (f.getbbox(ch) for ch in CAPS) if b and b[3] > b[1]]
        return max(0.2, float(np.median(hs)) / 100) if hs else 0.7
    except Exception:
        return 0.7


# stroke weight of a font against the raw's lettering (stroke / letter height, font over raw). The scan's blur thickens
# the raw's strokes: the fonts the teams chose sit at ~0.8 of it (Hiyoku Renri's dialogue font 0.79, SBR's alike).
# A font past WEIGHT_MAX is heavier than the raw's lettering (CCGeekSpeak 1.32, Avenir Rounded Bold 1.49, MegaCity Bold
# 1.6: the user's "so thick it deforms the letter"); faux bold only below BOLD_BELOW (the raw clearly heavier).
WEIGHT_MAX = 1.1
BOLD_BELOW = 0.6


def raw_weight(styles):
    """The raw's stroke weight (stroke / letter height) for some blocks' measured styles: the median of the plain
    ones (no outline: an outline's measure is another thing) within sane bounds. None when none can tell."""
    v = [st['sw'] for st in styles if st and st.get('sw') and not st.get('stroke') and 0.05 <= st['sw'] <= 0.3]
    return float(np.median(v)) if v else None


def weight_ratio(font_sw, raw_sw):
    """A font's stroke weight over the raw's (None when either is unknown)."""
    if not font_sw or not raw_sw:
        return None
    return font_sw / raw_sw


_FONT_SW = {}


def font_weight(font_file):
    """A font file's stroke weight (font_features' sw), cached."""
    if font_file not in _FONT_SW:
        f = font_features(font_file) if font_file and os.path.exists(font_file) else None
        _FONT_SW[font_file] = f['sw'] if f else None
    return _FONT_SW[font_file]


def bold_by_weight(font_file, style, size):
    """Faux bold for a text, by its raw's weight: only when the raw's lettering is clearly heavier than the font
    (BOLD_BELOW) and the letters are big enough to take it (at 14 px faux bold fills the counters: the user's
    "deforms the letter")."""
    if not style or style.get('stroke') or not size or size < 18:
        return False
    r = weight_ratio(font_weight(font_file), raw_weight([style]))
    return r is not None and r < BOLD_BELOW


PITCH_MIN = 1.2  # line pitch / letter height, at least (the approved pages go from 1.24 to 1.67: the raw's own, kept)


def item_style(entry, font_path):
    """typeset.py item options from a block's fonts entry: font, colour, outline, size and leading (raw px) so the
    letters are as tall as the original's."""
    st = entry.get('style') or {}
    it = {'font': entry['font']}
    if st.get('color'):
        it['color'] = st['color']
    if st.get('stroke'):
        it['stroke'] = st['stroke']
    if st.get('cap') and re.search(r'[0-9A-Za-zÀ-ÿ]', entry.get('text') or 'x'):
        # (a text of dots alone has no letter height to copy: typeset.py sizes it from its neighbours)
        capr = cap_ratio(font_path)
        size = st['cap'] / capr
        it['size'] = round(size, 2)
        if (st.get('lines') or 1) > 1 and st.get('pitch'):
            # the raw's line pitch over its letter height, kept sane (1 = lines touching, 2 = a blank line between),
            # then in the font's size units (a font whose capitals are 1.56 x its size, Comix Loud, came out with lines
            # touching when the limit was on pitch / size)
            # outlined letters need their outlines' room too (lines of yellow shouts ran into each other)
            # the raw's own pitch (the approved pages keep it: SBR 1.24-1.47, YEO 1.67), a wrong measure aside (YEO's
            # lines set on top of each other came from a pitch measured at half)
            lo = PITCH_MIN + (2.2 * st['stroke']['size'] / st['cap'] if st.get('stroke') else 0)
            it['leading'] = round(max(lo, min(2.2, st['pitch'] / st['cap'])) * capr, 3)
    if st.get('width'):
        it['width'] = st['width']
    if st.get('rotate'):
        it['rotate'] = st['rotate']
    return it


# ---------------------------------------------------------------- the work's memory of its fonts

def _sig(st, role=None):
    return {'outlined': bool(st.get('stroke')), 'color': list(st.get('color') or [0, 0, 0]), 'cap': st.get('cap'),
            'sw': st.get('sw'), 'slant': st.get('slant') or 0.0, 'role': role}


def load_memory(path):
    try:
        return json.load(open(path, encoding='utf-8')).get('styles', [])
    except Exception:
        return []


def remembered(memory, st, role=None):
    """The font a style alike this one got on another page of the work (the same role in the reading, lettered
    alike, the same colour, the same lean), or None. (By colour alone a dark red sound took a black dialogue's.)"""
    if not st:
        return None
    me = _sig(st, role)
    best = None
    for e in memory:
        o = {'stroke': e['outlined'] or None, 'color': e['color'], 'cap': e['cap'], 'sw': e['sw']}
        if not same_style({'stroke': me['outlined'] or None, 'color': me['color'], 'cap': me['cap'], 'sw': me['sw']}, o):
            continue
        if abs((e.get('slant') or 0) - me['slant']) > 8:
            continue
        if np.linalg.norm(_lab([e['color'][::-1]])[0] - _lab([me['color'][::-1]])[0]) > 20:
            continue
        if e.get('role') != me['role']:
            continue
        best = e['font']; break
    return best


def save_memory(path, new):
    """[(style, font, role)] added to the work's memory (kept to the last 200 styles), written atomically."""
    mem = load_memory(path)
    mem += [dict(_sig(st, role), font=f) for st, f, role in new if st]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f'.{os.getpid()}.tmp'
    json.dump({'styles': mem[-200:]}, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False)
    os.replace(tmp, path)


SERIF_STEM = 0.7     # serif_share: a column of a letter's ink this share of its height long is a stem
SERIF_FOOT = 0.3     # ... an end whose ink reaches past the stem by this share of its width on both sides has a serif
SERIF_YES = 0.45     # ... this share of the stems' ends with one: serif lettering
SERIF_NO = 0.2       # ... this share or less: sans
SERIF_FOOT_MOST = 2.5  # ... and by no more than this many widths a side (a T's bar, an E's arm are no foot)
SERIF_LETTERS = 'HKMNPR'


def serif_share(mask):
    """The share of the letters' vertical stems whose top or bottom end spreads to both sides (a serif's foot, a slab), by
    the mask's pieces as tall as its capitals: Trajan's or Garamond's capitals near 1, a sans' near 0. An L's or an E's bar
    reaches one way only, a U's curve one way, a T's bar too far. None with no stem to read (a few round letters, a brush). Pure numpy."""
    m = np.asarray(mask, bool)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n < 2:
        return None
    hs = st[1:, cv2.CC_STAT_HEIGHT]
    tall = np.percentile(hs, 90)
    ends = feet = 0
    for i in range(1, n):
        x, y, w, h = st[i, :4]
        if h < 0.6 * tall or h < 10:
            continue
        c = lab[y:y + h, x:x + w] == i
        # (each column's longest run of ink: a stem's columns run most of the letter's height)
        runs = np.zeros(w, int)
        for j in range(w):
            col = np.concatenate([[0], c[:, j].astype(np.int8), [0]])
            d = np.flatnonzero(np.diff(col))
            runs[j] = int((d[1::2] - d[::2]).max()) if len(d) else 0
        on = runs >= SERIF_STEM * h
        j = 0
        while j < w:
            if not on[j]:
                j += 1
                continue
            k = j
            while k + 1 < w and on[k + 1]:
                k += 1
            sw = k - j + 1
            ys = np.flatnonzero(c[:, j:k + 1].any(1))
            band = max(1, int(round(0.08 * h)))
            for rows in (range(ys[0], ys[0] + band), range(ys[-1] - band + 1, ys[-1] + 1)):
                left = right = 0
                for r in rows:
                    row = c[r]
                    a = j
                    while a > 0 and row[a - 1]:
                        a -= 1
                    b = k
                    while b + 1 < w and row[b + 1]:
                        b += 1
                    left, right = max(left, j - a), max(right, b - k)
                ends += 1
                feet += int(min(left, right) >= max(1.5, SERIF_FOOT * sw) and max(left, right) <= SERIF_FOOT_MOST * sw)
            j = k + 1
    return feet / ends if ends >= 4 else None


def serif_class(share):
    """'serif', 'sans' or None (between, or nothing read) for a serif_share."""
    return None if share is None else 'serif' if share >= SERIF_YES else 'sans' if share <= SERIF_NO else None


@functools.lru_cache(maxsize=4096)
def font_serif(path):
    """A font's serif_class on its capitals HKMNPR drawn 120 px tall, or None when it can't be drawn."""
    try:
        f = ImageFont.truetype(str(path), 120)
        x0, y0, x1, y1 = f.getbbox(SERIF_LETTERS)
        im = Image.new('L', (x1 - x0 + 40, y1 - y0 + 40), 0)
        ImageDraw.Draw(im).text((20 - x0, 20 - y0), ' '.join(SERIF_LETTERS), font=f, fill=255)
    except Exception:  # noqa: BLE001
        return None
    return serif_class(serif_share(np.asarray(im) > 127))
