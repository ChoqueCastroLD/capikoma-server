"""letter_items' sound effects and art lettering like the raw's (flow.py), measured on the raw's own letters:

- raw_angle: the angle of the raw's letters (a tilted "Shut" lettered upright came out as "Clac" level), from four
  estimates that must agree (the band their baseline makes, the rows' profile, the line through their bottoms and
  through their middles); a panel border or a long line through the box is left out first. Only when sure.
- sfx_font: the library's sound-effect font closest to the raw's stroke (its lean, its weight against its height, how
  much the stroke's width changes: a brush against a marker), drawn with the translation itself; never the dialogue
  font (a cursive brush "Tap" got a round upright marker).
- occluder: where the raw's drawing covers its letters (a "Ta" cut by a wall in front of it): the edge along which
  the letters stop short, and the side past it, as a polygon to hide the new letters there (fade 100).

Coordinates are raw px; angles in degrees, + clockwise (as typeset.py and add_text's rotate)."""
import glob
import json
import os
import re

import cv2
import numpy as np

import hints

SNAP_DEG = 4.0      # a tilt under this is level
AGREE_DEG = 8.0     # the estimates' spread at most, to be sure
SOUND_DIRS = ('onomatopeya', 'sfx')
READ_SURE = 0.5     # a SFX's word as the OCR read it drawn this alike in some font: read right


# ---------------------------------------------------------------- the raw's letters

def haloed_letters(raw, box):
    """Dark letters in a white halo over screentone (dn p001's "FLIP"): the dark inside the ring, its rim off (the
    tone's dots it was grown over). -> (0/1 mask, (x, y) of its corner) or None."""
    import flow
    hal = flow.haloed_ink(raw, {'text_box': list(box)})
    if hal is None:
        return None
    inner = cv2.erode(hal.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw
    m = ((inner > 0) & (g < 110)).astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) < 60:
        return None
    return cleaned(m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]), (int(xs.min()), int(ys.min()))


def letters_mask(raw, box):
    """The raw's letters in a box: dark letters in a white halo on screentone (their ink, never the halo: it read
    as light letters outlined, "FLIP" weighed on its thin ring), light letters outlined in a dark colour (a SFX on
    screentone: their fill), else the dark ink on a light ground, with long straight lines (a panel border) and
    specks left out. -> (0/1 mask, (x, y) of its corner, outlined) or None."""
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    got = haloed_letters(raw, [x0, y0, x1, y1])
    if got:
        return got[0], got[1], False
    try:
        got = hints.outlined_letters(raw, [x0, y0, x1, y1])
    except Exception:  # noqa: BLE001
        got = None
    if got:
        p, at, _ = got
        return cleaned(p['fill']), at, True
    import flow
    it = {'kind': 'on_art', 'text_box': [x0, y0, x1, y1]}
    got = None if flow.plain_ground(raw, it['text_box']) else flow.outlined_fills(raw, it)
    if got:
        # (light letters in a dark outline across the drawing on a light ground, CMP4's "SPLASH": their fills; the
        # ink was their outline and the hair, a thin brush's stroke, and a spiky serif was its font)
        fills, _, (X0, Y0, _, _), _, _ = got
        return cleaned(fills), (X0, Y0), True
    g =cv2.cvtColor(raw[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw[y0:y1, x0:x1]
    rim = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    ground = float(np.median(rim))
    if ground < 150:
        got = light_letters(g)
        return (got[0], (x0, y0), got[1]) if got is not None else None
    return cleaned(g < min(110.0, ground - 70)), (x0, y0), False


SOLID_DARK = 110    # (the ink of letters in a halo)
LIGHT_FILL = 190    # a dark ground's light: a halo or letters this light at least...
LIGHT_SHARE = 0.04  # ... this share of the box at least, none of it on the box's edge (the ground's own light)
HALO_INK = 0.25     # dark within the light's outline this share of it: dark letters in a white halo, the dark their ink


def light_letters(g):
    """Letters a dark ground holds in light (the box's grey `g`): dark letters in a white halo (Fire Punch p010's black "SMEK" ringed in
    white on the hair: their ink, inside the halo), else light letters outlined in dark (their fill). The light that doesn't reach the
    box's edge only. -> (0/1 mask, outlined) or None."""
    m = (g >= LIGHT_FILL).astype(np.uint8)
    n, lab = cv2.connectedComponents(m, connectivity=8)
    if n < 2:
        return None
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    m[np.isin(lab, edge)] = 0
    if m.sum() < LIGHT_SHARE * m.size:
        return None
    filled = m.copy()
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(filled, cnts, -1, 1, cv2.FILLED)
    ink = filled & (g < SOLID_DARK).astype(np.uint8)
    if ink.sum() >= HALO_INK * filled.sum():
        return cleaned(ink), False
    return cleaned(m), True


def cleaned(m):
    """A letters mask without a long level line (a panel border through the box, its pieces between letters) and
    specks: the parts at least a third of the tallest's height. (Not upright lines: a letter's stem runs the box's
    height in a tight box.)"""
    m = (np.asarray(m) > 0).astype(np.uint8)
    H, W = m.shape
    line = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, W // 2), 1)))
    if line.any():
        m = m & (1 - (cv2.dilate(line, np.ones((5, 5), np.uint8)) > 0).astype(np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2:
        return m
    top = st[1:, cv2.CC_STAT_HEIGHT].max()
    keep = np.zeros(n, bool)
    keep[1:] = (st[1:, cv2.CC_STAT_HEIGHT] >= 0.3 * top) & (st[1:, cv2.CC_STAT_AREA] >= 40) & \
        (st[1:, cv2.CC_STAT_HEIGHT] >= 0.25 * st[1:, cv2.CC_STAT_WIDTH])
    return keep[lab].astype(np.uint8)


# ---------------------------------------------------------------- the letters' angle

def angle_estimates(m):
    """Four estimates of a word's angle from its letters (0/1 mask, one line): the angle that makes the narrowest
    band of its ink (5-95%), the sharpest rows' profile, the line through the letters' bottoms and through their
    middles. -> [degrees] (fewer when it has too few letters)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n < 3:
        return []
    ys, xs = np.nonzero(m)
    xs, ys = xs.astype(np.float64), ys.astype(np.float64)
    if len(xs) > 4000:
        k = np.random.default_rng(0).choice(len(xs), 4000, replace=False)
        xs, ys = xs[k], ys[k]
    out = profile_estimates(xs, ys)
    cx = st[1:, 0] + st[1:, 2] / 2.0
    if np.ptp(cx) > 0:
        for y in (st[1:, 1] + st[1:, 3], st[1:, 1] + st[1:, 3] / 2.0):
            out.append(float(np.degrees(np.arctan(np.polyfit(cx, y.astype(np.float64), 1)[0]))))
    return out


def profile_estimates(xs, ys):
    """angle_estimates' two of the ink's points as a whole: the angle that makes the narrowest band of it (5-95%),
    and the sharpest rows' profile. -> [degrees, degrees]"""
    xs, ys = xs - xs.mean(), ys - ys.mean()
    band, sharp = [], []
    for d in np.arange(-30, 30.01, 0.5):
        t = np.radians(d)
        r = ys * np.cos(t) - xs * np.sin(t)
        band.append((float(np.percentile(r, 95) - np.percentile(r, 5)), float(d)))
        h = np.bincount((r - r.min()).astype(np.int64)).astype(np.float64)
        sharp.append((-float((h * h).sum()), float(d)))
    return [min(band)[1], min(sharp)[1]]


def baseline(m):
    """The line the letters stand on (0/1 mask, one line): of the lines through two letters' bottoms, the one most
    letters' bottoms lie on (a descender, the p of "Tap", lies off it), refit through those, when they span at least
    as far as the letters are tall (two letters side by side make no line). -> degrees or None."""
    n, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n < 3:
        return None
    cx = (st[1:, 0] + st[1:, 2] / 2.0).astype(np.float64)
    by = (st[1:, 1] + st[1:, 3]).astype(np.float64)
    h = float(np.percentile(st[1:, 3], 90))
    tol = max(2.0, 0.08 * h)
    best = None
    for i in range(len(cx)):
        for j in range(i + 1, len(cx)):
            if abs(cx[j] - cx[i]) < 1:
                continue
            k = (by[j] - by[i]) / (cx[j] - cx[i])
            on = np.abs(by - (by[i] + k * (cx - cx[i]))) <= tol
            key = (int(on.sum()), -abs(k))
            if best is None or key > best[0]:
                best = (key, on)
    if best is None or best[0][0] < 2:
        return None
    on = best[1]
    if np.ptp(cx[on]) < 1.0 * h and on.sum() < 3:
        return None
    return float(np.degrees(np.arctan(np.polyfit(cx[on], by[on], 1)[0])))


_MEMO = {}


def memo_key(raw, box, *more):
    """A raw measure's key: the box and its pixels (letter_items, review and the angle check measure the same box
    of the same raw, each read on its own)."""
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    crop = raw[max(0, y0):max(0, min(H, y1)), max(0, x0):max(0, min(W, x1))]
    return (x0, y0, x1, y1, raw.shape, hash(np.ascontiguousarray(crop).tobytes())) + more


def memoized(name, raw, box, make, *more):
    """make() once for a raw's box (memo_key), kept for the process (a job: one page)."""
    k = (name,) + memo_key(raw, box, *more)
    if k not in _MEMO:
        if len(_MEMO) > 256:
            _MEMO.clear()
        _MEMO[k] = make()
    v = _MEMO[k]
    return dict(v) if isinstance(v, dict) else v


def raw_angle(raw, box):
    """The angle of the raw's lettering in a box (one line: a SFX, a sign's word), when its estimates agree.
    -> {angle (0 when level or unsure), sure, estimates, outlined} or None (too few letters to tell)."""
    return memoized('angle', raw, box, lambda: measure_angle(raw, box))


def line_angle(raw, box):
    """The angle of a line of small letters on a light ground (a balloon's "HAH" a few px tall, its letters run
    together), when its estimates agree: the ink in the box grown by a margin, less what touches the margin (the
    balloon's outline, the art round it); the band and rows' profile of that ink, and the line along its bottom.
    raw_angle lost such letters to the balloon's outline caught in the box, or had too few pieces to measure.
    -> as raw_angle, or None (no light ground, too little ink, no line)."""
    return memoized('line_angle', raw, box, lambda: measure_line_angle(raw, box))


def fill_angle(raw, box):
    """The angle of a line of light letters outlined in ink on a light ground (H2-1's white "Excitement" in a thick
    black outline, tilted 10°), measured on their fills (outlined_fill) in the box grown by a tenth of its height (the
    outline the tight box cut, its fills open; more takes in the art round it): raw_angle read the outline's ink, its
    small letters' band level against its baseline, and was unsure. -> as raw_angle, or None
    (not such letters)."""
    return memoized('fill_angle', raw, box, lambda: measure_fill_angle(raw, box))


def measure_fill_angle(raw, box):
    """fill_angle, measured."""
    x0, y0, x1, y1 = [int(v) for v in box]
    p = max(3, int(round(0.1 * (y1 - y0))))
    got = letters_mask(raw, [x0 - p, y0 - p, x1 + p, y1 + p])
    if not got or got[2]:
        return None
    m, ok = outlined_fill(got[0])
    if not ok or m.sum() < 200:
        return None
    est = angle_estimates(m)
    base = baseline(m)
    if len(est) < 2 or base is None:
        return None
    near = est[:2] + [base]
    med = float(np.median(near))
    sure = max(near) - min(near) <= AGREE_DEG and abs(med) >= SNAP_DEG and all(np.sign(e) == np.sign(med) for e in near)
    return {'angle': round(med * 2) / 2 if sure else 0.0, 'sure': bool(sure), 'estimates': [round(e, 1) for e in near], 'outlined': True}


BASE_LEAST = 4  # letters on one straight baseline, at least, for it to say the line's angle (3 when they are all there are)


def baseline_angle(raw, box, ink=None):
    """The angle of a straight line of letters from their feet: the most letters whose bottoms lie on one line, a printed word on
    a turned card (Death Note's PRIESTESS at 25, read level) or level letters whose band leans (Hiyoku's HUH? at -9). `ink`: the letters,
    a bool mask of the page, when the ground alone doesn't tell them. -> {angle, letters, of} or None (too few letters on a line)."""
    x0, y0, x1, y1 = [max(0, int(v)) for v in box[:4]]
    if ink is not None:
        m = ink[y0:y1, x0:x1].astype(np.uint8)
    else:
        g = cv2.cvtColor(raw[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        if g.size < 100:
            return None
        ground = np.bincount(g.ravel() // 16, minlength=16).argmax() * 16 + 8
        m = (np.abs(g.astype(np.int16) - int(ground)) > 60).astype(np.uint8)
    H, W = m.shape
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    c = [st[i] for i in range(1, n) if st[i][4] >= 12 and st[i][2] < 0.8 * W and st[i][3] < 0.95 * H]
    if len(c) < 3:
        return None
    hm = float(np.median([x[3] for x in c]))
    c = [x for x in c if x[3] >= 0.6 * hm]
    if len(c) < 3:
        return None
    p = np.array([[x[0] + x[2] / 2, x[1] + x[3]] for x in c], float)
    best, most = None, 0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            dx = p[j, 0] - p[i, 0]
            if abs(dx) < hm or abs((p[j, 1] - p[i, 1]) / dx) > 1.2:
                continue
            on = np.abs(p[:, 1] - p[i, 1] - (p[j, 1] - p[i, 1]) / dx * (p[:, 0] - p[i, 0])) < 0.2 * hm
            if on.sum() > most:
                best, most = on, int(on.sum())
    if best is None or (most < BASE_LEAST and most < len(c)) or most < 3:
        return None
    # (other rows of letters around it: a block's stair of lines reads as a slope)
    s_ = np.polyfit(p[best, 0], p[best, 1], 1)
    if (np.abs(p[:, 1] - np.polyval(s_, p[:, 0])) > 1.3 * hm).sum() > 0.25 * len(c):
        return None
    return {'angle': round(float(np.degrees(np.arctan(np.polyfit(p[best, 0], p[best, 1], 1)[0]))), 1), 'letters': most, 'of': len(c)}


def measure_line_angle(raw, box):
    """line_angle, measured."""
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    p = max(3, int(round(0.3 * (y1 - y0))))
    x0, y0, x1, y1 = max(0, x0 - p), max(0, y0 - p), min(W, x1 + p), min(H, y1 + p)
    if x1 - x0 < 12 or y1 - y0 < 8:
        return None
    g = cv2.cvtColor(raw[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw[y0:y1, x0:x1]
    ground = float(np.percentile(g, 90))
    if ground < 150:
        return None
    n, lab, st, _ = cv2.connectedComponentsWithStats((g < ground - 60).astype(np.uint8), connectivity=8)
    gh, gw = g.shape
    edge = (st[:, 0] == 0) | (st[:, 1] == 0) | (st[:, 0] + st[:, 2] >= gw) | (st[:, 1] + st[:, 3] >= gh)
    inner = ~edge
    inner[0] = False
    if not inner.any():
        return None
    # (the letters: the pieces at least half the tallest's height; a plain ground only, the rest specks: screentone's
    # dots round DN p001's outlined "FLIP", level, measured it turned)
    tall = st[:, cv2.CC_STAT_HEIGHT] >= 0.5 * st[inner, cv2.CC_STAT_HEIGHT].max()
    keep = inner & tall & (st[:, cv2.CC_STAT_AREA] >= 4)
    if st[inner & ~keep, cv2.CC_STAT_AREA].sum() > 0.15 * st[keep, cv2.CC_STAT_AREA].sum():
        return None
    ys, xs = np.nonzero(keep[lab])
    if len(xs) < 40 or np.ptp(xs) < 1.2 * (np.ptp(ys) + 1):
        return None
    xs, ys = xs.astype(np.float64), ys.astype(np.float64)
    near = profile_estimates(xs, ys)
    # (the line along the ink's bottom: each column's lowest ink, refit through the columns near the first fit)
    cols = np.unique(xs)
    bot = np.array([ys[xs == c].max() for c in cols])
    k = np.polyfit(cols, bot, 1)
    on = np.abs(bot - np.polyval(k, cols)) <= max(1.5, 0.15 * (np.ptp(ys) + 1))
    if on.sum() >= 3 and np.ptp(cols[on]) > 0:
        k = np.polyfit(cols[on], bot[on], 1)
    near.append(float(np.degrees(np.arctan(k[0]))))
    med = float(np.median(near))
    sure = max(near) - min(near) <= AGREE_DEG and abs(med) >= SNAP_DEG and all(np.sign(e) == np.sign(med) for e in near)
    return {'angle': round(med * 2) / 2 if sure else 0.0, 'sure': bool(sure), 'estimates': [round(e, 1) for e in near], 'outlined': False}


def measure_angle(raw, box):
    """raw_angle, measured."""
    got = letters_mask(raw, box)
    if not got:
        return None
    m, _, outlined = got
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 3 or m.sum() < 200:
        return None
    ys, xs = np.nonzero(m)
    if np.ptp(xs) < 1.2 * np.ptp(ys) and n < 4:
        return None  # (a letter or two stacked: no line to measure)
    est = angle_estimates(m)
    if len(est) < 3:
        return None
    # (sure only on a baseline the band and the rows' profile agree with: a short word's capital, x-height and
    # descender, "Tap", made every other estimate say 30 degrees for a level word)
    base = baseline(m)
    near = est[:2] + ([base] if base is not None else [])
    med = float(np.median(near))
    sure = base is not None and max(near) - min(near) <= AGREE_DEG and abs(med) >= SNAP_DEG and all(np.sign(e) == np.sign(med) for e in near)
    return {'angle': round(med * 2) / 2 if sure else 0.0, 'sure': bool(sure), 'estimates': [round(e, 1) for e in near], 'outlined': outlined}


# ---------------------------------------------------------------- the font closest to the raw's stroke

def stroke_of(m):
    """A lettering's stroke, independent of its size (0/1 mask, level): weight (2 x area / perimeter over the tall
    letters' height), lean (fontpick.slant_of, + leaning right) and contrast (how much the stroke's width changes
    along it, the spread of the widths on its ridge over their mean: a brush's thick and thin, a marker's even).
    -> {sw, slant, contrast, h} or None."""
    import fontpick
    m = (np.asarray(m) > 0).astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) < 60:
        return None
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    h = float(np.percentile(st[1:, cv2.CC_STAT_HEIGHT], 90)) if n > 1 else float(m.shape[0])
    s = fontpick._ink_stats(m)
    if not s or h < 6:
        return None
    dt = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ridge = (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8))) & (m > 0) & (dt >= 1.5)
    w = 2 * dt[ridge]
    con = float(np.std(w) / max(1e-3, np.mean(w))) if len(w) > 10 else 0.0
    # (specks: a grunge font's splatter, a dry brush's flecks, none on a clean brush's letters)
    specks = int(((st[1:, cv2.CC_STAT_AREA] < 0.01 * m.sum()) & (st[1:, cv2.CC_STAT_AREA] >= 2)).sum()) if n > 1 else 0
    # (how heavy it looks: the share of the word's box that is ink; the stroke's width alone rated battlebreath as heavy
    # as dn p001's "FLIP" though it looks lighter)
    cover = float(m.sum()) / float(m.size)
    return {'sw': float(s['sw']) / h, 'slant': float(s['slant']), 'contrast': con, 'h': h, 'specks': specks, 'cover': cover}


def outlined_fill(m):
    """Light letters outlined in ink on a light ground ("Nyan~" white with a black outline on a white panel): the
    ink is their outline; their fills are what it encloses. -> (the fills (0/1), True), or (the mask, False)."""
    m = (np.asarray(m) > 0).astype(np.uint8)
    inv = np.pad(1 - m, 1, constant_values=1)
    cv2.floodFill(inv, None, (0, 0), 2)
    holes = (inv[1:-1, 1:-1] == 1).astype(np.uint8)
    return (holes, True) if holes.sum() > 0.5 * m.sum() else (m, False)


DENSE = 0.4  # letters this share of their box in ink or more look heavy by it, whatever their stroke: Fire Punch p001's condensed "THOK" (0.48),
             # its stroke as wide as Go Boom!'s whose round "¡TOC!" covers half as much and read hollow


def raw_stroke(raw, box, angle=0.0):
    """stroke_of the raw's letters in a box, turned level by `angle`: -> ({sw, slant, contrast, h, specks}, outlined, the level mask) or None."""
    got = letters_mask(raw, box)
    if not got:
        return None
    m, _, outlined = got
    if not outlined:
        m, outlined = outlined_fill(m)
    if angle:
        H, W = m.shape
        m = cv2.warpAffine(np.pad(m, 20), cv2.getRotationMatrix2D((W / 2 + 20, H / 2 + 20), angle, 1.0), (W + 40, H + 40), flags=cv2.INTER_NEAREST)
    st = stroke_of(m)
    ys, xs = np.nonzero(m)
    across = len(xs) and np.ptp(xs) >= np.ptp(ys)
    if st and not haloed_letters(raw, box) and not (st['cover'] >= DENSE and across):
        # (the ink share weighs letters in a halo or dense ones across only: a plain brush's "Shut" (0.29) took a heavier face by it, facil p001;
        # a column's narrow box is dense by its shape, Fire Punch p002's stacked "HFFF!" against "¡HFFF!" drawn across)
        st.pop('cover', None)
    return (st, outlined, m) if st else None


_DRAWN = {}


_DISK = {'loaded': False, 'new': {}}


def _strokes_file():
    import page as P
    return os.path.join(P.ROOT, '.capikoma', 'cache', 'sfx-strokes.json')


def _strokes_save():
    """The strokes measured in this process added to the disk's (another job's written meanwhile kept)."""
    if not _DISK['new']:
        return
    try:
        p = _strokes_file()
        os.makedirs(os.path.dirname(p), exist_ok=True)
        try:
            have = json.load(open(p, encoding='utf-8'))
        except (OSError, ValueError):
            have = {}
        have.update(_DISK['new'])
        tmp = f'{p}.{os.getpid()}.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(have, f)
        os.replace(tmp, p)
        _DISK['new'] = {}
    except OSError:
        pass


def font_stroke(fp, text, h):
    """stroke_of `text` drawn in a font with its tall letters about `h` px (cached, on disk too: each job is a process
    of its own, and sfx_match measured 1090 of them again on every call, 12 s of Fire Punch c007 p187's type_auto)."""
    import fontpick
    from PIL import ImageFont
    k = (fp, text, int(h) // 4)
    if k in _DRAWN:
        return _DRAWN[k]
    if not _DISK['loaded']:
        _DISK['loaded'] = True
        try:
            for key, v in json.load(open(_strokes_file(), encoding='utf-8')).items():
                f_, t_, h_ = json.loads(key)
                _DRAWN[(f_, t_, h_)] = v
        except (OSError, ValueError, TypeError):
            pass
        import atexit
        atexit.register(_strokes_save)
        if k in _DRAWN:
            return _DRAWN[k]
    try:
        im = fontpick.render(ImageFont.truetype(fp, max(8, int(round(h / fontpick.cap_ratio(fp))))), text)
        _DRAWN[k] = stroke_of(im) if im is not None else None
    except Exception:  # noqa: BLE001
        _DRAWN[k] = None
    _DISK['new'][json.dumps([fp, text, int(h) // 4], ensure_ascii=False)] = _DRAWN[k]
    return _DRAWN[k]


SCAN_WEIGHT = 0.85  # the scan's blur thickens the raw's dark strokes (an outlined letter's fill is thinned by it)


def stroke_distance(f, r, outlined=False):
    """How far a font's stroke is from the raw's (stroke_of both): the lean (6 degrees a unit), the weight (as a
    ratio) and the contrast; an even pen's stroke where the raw's is a brush's counts more than a brush's thicker
    and thinner than the raw's (q7's "¡Clac!" in Gilles' Comic Font, 0.13, for the brush "Shut", 0.23)."""
    dc = f['contrast'] - r['contrast']
    return (abs(f['slant'] - r['slant']) / 6.0 + 2.0 * abs(np.log(weight_of(f, r, outlined)))
            + (3.0 * dc if dc >= 0 or outlined or not brush(r) else 8.0 * -dc) + 0.25 * max(0, f.get('specks', 0) - r.get('specks', 0)))


BRUSH = 0.2   # a lettering's stroke contrast (stroke_of) from this up: a brush's thick and thin (the raw's "Shut" 0.23;
              # a round pen or marker font 0.04-0.18: Gilles' Comic Font 0.13, Dummyboy 0.17)
PLAIN = 0.8   # a font's contrast under this share of a brush raw's: an even pen's, not a brush's


def brush(r):
    """Whether a lettering's stroke (stroke_of) is a brush's, thick and thin."""
    return float(r.get('contrast') or 0) >= BRUSH


def plain_for(f, r, outlined=False):
    """Whether a font's stroke (stroke_of) is an even pen's where the raw's (stroke_of) is a brush's (ink letters:
    an outlined letter's fill is no stroke, "Nyan~"'s measured 0.2 and lost Dear Santa)."""
    return not outlined and brush(r) and float(f.get('contrast') or 0) < PLAIN * float(r['contrast'])


def weight_of(f, r, outlined=False):
    """A stroke's weight over the raw's (stroke_of both): the share of the word's box in ink, the font's drawing the
    raw's own word when read (`cover`), else the stroke's width (the raw's scan thickening counted): under 1 lighter,
    over 1 heavier."""
    if f.get('cover') and r.get('cover'):
        return float(f['cover']) / float(r['cover'])
    return float(f['sw']) / max(1e-3, (1.0 if outlined else SCAN_WEIGHT) * float(r['sw']))


WEIGHT_NEAR, WEIGHT_PEN = 0.85, 8.0  # sfx_font: a stroke under this share of the raw's weight costs this much a log step
LIGHT, HEAVY = 0.7, 2.0  # a stroke's weight over the raw's (weight_of) past these: another brush (review says so; f4's
                         # "Cierra" in Debut Studio read 1.77 for "Shut" and looks as heavy)


def weight_said(w):
    """A weight (weight_of) in words."""
    return 'much lighter than the raw\'s' if w < LIGHT else 'much heavier than the raw\'s' if w > HEAVY else 'about the raw\'s weight'


SOUND_SHELF = re.compile(r'(^|/)\d+\.\s*onomatopeya', re.I)  # the library's numbered sound folder, "5. Onomatopeyas": its sound faces


def on_shelf(path):
    """Whether a font (its library path) is on the library's own sound shelf (SOUND_SHELF)."""
    return bool(SOUND_SHELF.search(str(path).replace('\\', '/')))


# the comic letterer's own faces a team sets sounds in, wherever the library keeps them: the owner's approved Fire Punch
# c005 and c006 set thick brush sounds in Badaboom BB, thin upright ones in CCDaveGibbons narrowed, thin leaning ones in
# Wild Words Italic; none of them under a sound folder, never offered, and p178's WOOF! came out in a thin condensed face
SOUND_COMIC = re.compile(r'bada ?boom|dave ?gibbons|wild ?wo?r?ds', re.I)


def sound_fonts(index, extra=()):
    """The library's sound-effect fonts (index entries (family, path, file, features) under an onomatopoeia or SFX
    folder, and SOUND_COMIC's faces), and `extra` files (the work's sound font)."""
    keep = [e for e in index if any(s in str(e[1]).lower() for s in SOUND_DIRS) or SOUND_COMIC.search(f'{e[0]} {e[1]}')]
    seen = {e[2] for e in keep}
    return keep + [e for e in index if e[2] in extra and e[2] not in seen]


# a script, marker or brush font by its family or file name ("Permanent Marker", "LEVIBRUSH", "Bad Script",
# "SeanHand", "CCWallScrawler"; "OpenSans" is not a pen, "American Typewriter" no hand)
SCRIPT_NAME = re.compile(r'script|marker|brush|hand(?!le)|felt|sharpie|scrawl|scribbl|(?<!type)writ|cursiv|graffiti|calligr|signat|(?<![a-z])pen(?![a-z])', re.I)


def script_fonts(index):
    """The library's script, marker and brush fonts that have small letters (by their name; any folder): what a raw
    SFX lettered in lowercase is drawn with (a quick thin marker "Shut" got a grunge capitals font from the SFX
    folders)."""
    return [e for e in index if (SCRIPT_NAME.search(e[0]) or SCRIPT_NAME.search(os.path.basename(str(e[1])))) and not capitals_only(e[2])]


def raw_lower(members):
    """Whether the raw's SFX are lettered in small letters, as the OCR read them ("Shut", "tmys" for it)."""
    return any(any(c.islower() for c in m['read']) for m in members if m.get('read'))


CLOSE = 0.5  # a SFX font this near the raw's stroke (stroke_distance less the word's likeness) or nearer is a match


def word_shape(m, fp, word):
    """How alike the raw's word (level 0/1 mask) and `word` drawn in a font are (fontpick.shape_score: the shapes'
    overlap less their widths' difference), or None when the word can't be what the raw says (OCR misread)."""
    import fontpick
    ys, xs = np.nonzero(m)
    if not len(xs) or not word:
        return None
    g = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)
    return fontpick.shape_score(g, fp, word, fontpick.cap_ratio(fp))


def plausible_read(read):
    """The OCR's reading of a SFX when it can be its word (letters only, 2-14 of them): else ''."""
    read = ' '.join(str(read or '').split())
    return read if 2 <= len(read) <= 14 and read.replace(' ', '').isalpha() else ''


LEAN_ADD = 4.0   # degrees the raw's letters lean past the font's drawing the same words: leaned by the difference
LEAN_MAX = 20.0


def lean_add(raw, it, font_file, text):
    """The lean (degrees, + top to the right) a sound effect's text takes over its font's own to lean like the raw's
    letters: their lean (stroke_of's, on the raw's level letters) less the font's drawing `text` at their height,
    both measured alike (q12's italic "Tap"s set upright); 0 when within LEAN_ADD or unmeasured."""
    m = measure(raw, it)
    if not m or not text.strip():
        return 0.0
    f = font_stroke(font_file, text, m['stroke']['h'])
    if not f:
        return 0.0
    d = float(m['stroke']['slant']) - float(f['slant'])
    return float(np.clip(d, -LEAN_MAX, LEAN_MAX)) if abs(d) >= LEAN_ADD else 0.0


def measure(raw, it):
    """A SFX item's lettering on the raw: {angle (raw_angle's, None when unmeasured), stroke, outlined, mask, read}
    or None."""
    return memoized('measure', raw, it['text_box'], lambda: measured(raw, it), str(it.get('text') or ''))


def measured(raw, it):
    """measure, measured."""
    a = raw_angle(raw, it['text_box'])
    got = raw_stroke(raw, it['text_box'], a['angle'] if a else 0.0)
    if not got:
        return None
    return {'angle': a, 'stroke': got[0], 'outlined': got[1], 'mask': got[2], 'read': plausible_read(it.get('text')),
            'letters_h': letters_height(got[2]) or got[0]['h']}


def letters_height(m):
    """A word's letters' height as the eye takes it (level 0/1 mask): its letters' median, the ones half the tallest's at least (a "!" dot, a
    speck none). Fire Punch p010's "SWF" has a big S (115 px) over its W (104) and F (87): set at the S's, ¡FRUF! stood taller than the raw.
    -> px or None."""
    m = (np.asarray(m) > 0).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2:
        return None
    big = st[1:][st[1:, cv2.CC_STAT_AREA] >= 0.02 * max(1, int(m.sum()))]
    hs = big[:, cv2.CC_STAT_HEIGHT].astype(float)
    hs = hs[hs >= 0.5 * hs.max()] if len(hs) else hs
    return float(np.median(hs)) if len(hs) else None


def alike(a, b):
    """Two SFX of a page lettered alike (measure's): both outlined or both ink, their letters as tall within a
    third (a "Ta" cut by a wall measures another stroke than its whole "Tap"s)."""
    ha, hb = a['stroke']['h'], b['stroke']['h']
    return a['outlined'] == b['outlined'] and max(ha, hb) <= 1.35 * min(ha, hb)


def groups(raw, items):
    """A page's SFX items grouped by lettering (alike): -> [[(item, measure)]], the biggest letters first."""
    out = []
    for it in items:
        m = measure(raw, it)
        if not m:
            continue
        g = next((g for g in out if alike(g[0][1], m)), None)
        (g.append((it, m)) if g is not None else out.append([(it, m)]))
    for g in out:
        g.sort(key=lambda x: -x[1]['stroke']['h'] * x[1]['mask'].sum())
    return out


_HOLLOW = {}


def hollow_face(fp):
    """Whether a font draws its letters as outlines (a hollow or double-outlined face): its "HIL", letters with no
    counters in a solid face, enclose holes."""
    if fp not in _HOLLOW:
        import fontpick
        from PIL import ImageFont
        try:
            im = fontpick.render(ImageFont.truetype(fp, 100), 'HIL')
        except Exception:  # noqa: BLE001
            im = None
        if im is None:
            _HOLLOW[fp] = False
        else:
            ink = np.pad(im.astype(np.uint8), 1)
            out = ink.copy()
            cv2.floodFill(out, None, (0, 0), 1)
            _HOLLOW[fp] = bool((out == 0).sum() >= 0.05 * ink.sum())
    return _HOLLOW[fp]


def sfx_font(members, text, index, work_sound=None, missing=lambda path, text: '', top=4):
    """The sound-effect font of the library closest to a group of the raw's SFX lettered alike (`members`: measure's,
    weighed by their ink) by their stroke (lean, weight, contrast, no specks) and the shape of the raw's word drawn
    in each where the OCR read it right; with `text` drawn in each (the translation: a font with no small letters is
    left out for a text that has them, one lacking a letter too). Never the dialogue font: the library's
    onomatopoeia and SFX folders, and the work's sound font; for a raw lettered in small letters, the library's
    script, marker and brush fonts that have them too (script_fonts). -> {family, face, font_file, file, why, score,
    close (the best is a match: score <= CLOSE), top ([family, score, file, weight_of] the closest first), raw} or None."""
    import fontpick
    if not members or not str(text or '').strip():
        return None
    t = ' '.join(str(text).split())
    small = raw_lower(members)
    lower = small or any(c.islower() for c in t)
    ws = np.array([float(m['mask'].sum()) for m in members])
    ws = ws / max(1.0, ws.sum())
    scored = []
    pool = sound_fonts(index, (work_sound,) if work_sound else ())
    if small:
        seen = {e[2] for e in pool}
        pool += [e for e in script_fonts(index) if e[2] not in seen]
    solid = not any(m['outlined'] for m in members)
    for e in pool:
        if (lower and capitals_only(e[2])) or (small and small_capitals(e[2])) or missing(e[1], t) or fontpick.blank_glyphs(e[2], t):
            continue
        if solid and hollow_face(e[2]):
            # (a raw drawn in solid strokes is never set in a face drawn as outlines: LQ5's facil p001 "Clac", a solid
            # brush, was sent to DJB Me and My Shadow's hollow double outline)
            continue
        fs = [font_stroke(e[2], t, m['stroke']['h']) for m in members]
        # (its ink share on the raw's own word where the OCR read it: FLIP's I and FLAP's A fill their boxes otherwise)
        fs = [dict(f, cover=(font_stroke(e[2], m['read'], m['stroke']['h']) or f).get('cover')) if f and m['read'] else f for f, m in zip(fs, members)]
        if all(fs):
            scored.append([float(sum(w * stroke_distance(f, m['stroke'], m['outlined']) for w, f, m in zip(ws, fs, members))), e,
                           float(sum(w * weight_of(f, m['stroke'], m['outlined']) for w, f, m in zip(ws, fs, members)))])
    if not scored:
        return None
    # (a brush raw is never set in an even pen: those only when the library has nothing else that draws the text)
    # (the comic letterer's own faces stay: the owner's choice for brush sounds, SOUND_COMIC)
    pen = {id(x) for x in scored if not SOUND_COMIC.search(f'{x[1][0]} {x[1][1]}')
           and all(plain_for(f, m['stroke'], m['outlined']) for f, m in zip([font_stroke(x[1][2], t, m['stroke']['h']) for m in members], members))}
    if len(pen) < len(scored):
        scored = [x for x in scored if id(x) not in pen]
    # (the library's own sound shelf first, and the work's sound font: the other sound folder's display faces only when none of
    # them draws the text; Fire Punch p010's "BOP" went to Polyhedral LC BB, its "SMEK" to a horror face)
    shelf = [x for x in scored if on_shelf(x[1][1]) or SOUND_COMIC.search(f'{x[1][0]} {x[1][1]}') or (work_sound and x[1][2] == work_sound)]
    if shelf:
        # (unless the shelf's nearest is another weight than the raw's and another folder has one of its weight: Fire Punch p001's
        # condensed "THOK" got Go Boom!'s round "¡TOC!", half its ink, that read hollow; AwayFont draws it as THOK is drawn. Its capitals
        # drawn apart from its small letters: a face of one case there, aaaiight! fat, set Opus's "CHAC" as "chac")
        # (and only where the raw's weight is its ink share: a stroke read on letters run together, p005's BOMP, opened it to a grunge face)
        near = min(shelf, key=lambda x: x[0])
        scored = shelf if LIGHT <= near[2] <= HEAVY or not all(m['stroke'].get('cover') for m in members) else \
            shelf + [x for x in scored if x not in shelf and LIGHT <= x[2] <= HEAVY and (small or not capitals_only(x[1][2]))]
    scored.sort(key=lambda x: x[0])
    for w, m in zip(ws, members):
        if not m['read']:
            continue
        # (the raw's own word drawn in each: a misread word draws nothing like it in any, and is left out, its best
        # under READ_SURE: "tmys" for "Shut" 0.48 at best, "Tap", "Nyan" 0.55-0.67; then the closest by stroke gain)
        sh = {id(x): word_shape(m['mask'], x[1][2], m['read']) for x in scored}
        if max((v for v in sh.values() if v is not None), default=0) >= READ_SURE:
            for x in scored[:40]:
                x[0] -= 1.5 * w * max(0.0, sh[id(x)] or 0.0)
    # (a stroke much lighter than the raw's is another brush, whatever its shape: p178's WOOF!, a thick black brush, set
    # in a thin condensed face; a heavier one is nearer the look than a lighter one)
    for x in scored:
        if x[2] and x[2] < WEIGHT_NEAR:
            x[0] += WEIGHT_PEN * float(np.log(WEIGHT_NEAR / x[2]))
    scored.sort(key=lambda x: x[0])
    # (one row per family: a font copied in two folders)
    scored = [x for i, x in enumerate(scored) if all(y[1][0] != x[1][0] for y in scored[:i])]
    d, e = scored[0][:2]
    try:
        from PIL import ImageFont
        face = ImageFont.truetype(e[2], 20).getname()[1]
    except Exception:  # noqa: BLE001
        face = ''
    r = members[0]['stroke']
    said = ('a brush, thick and thin' if brush(r) else 'an even stroke') + \
        (f", leaning {'right' if r['slant'] > 0 else 'left'}" if abs(r['slant']) >= 5 else ', upright')
    mine = next((x for x in scored if work_sound and x[1][2] == work_sound), None)
    close = bool(d <= CLOSE)
    return {'family': e[0], 'face': face, 'font_file': str(e[1]).replace('\\', '/').split('/fuentes/', 1)[-1], 'file': e[2],
            'score': round(float(d), 2), 'close': close, 'top': [[x[1][0], round(float(x[0]), 2), font_rel(x[1][1]), round(x[2], 2)] for x in scored[:top]],
            'raw': {k: round(v, 3) for k, v in r.items()}, 'sfx': True,
            'why': (f"the library's {'SFX, script, marker or brush' if small else 'sound shelf' if on_shelf(e[1]) else 'SFX'} font closest to the raw's stroke ({said}"
                    + (', small letters' if small else '') + f"; {d:.2f} off"
                    + (f", the work's sound font {mine[0]:.2f}" if mine and mine is not scored[0] else '') + ')'
                    + ('' if close else f"; none of the library is close (a match is {CLOSE} or less): the nearest, not a match"))}


def font_rel(path):
    """A font's path as the library names it (under fuentes/)."""
    return str(path).replace('\\', '/').split('/fuentes/', 1)[-1]


_CAPS = {}
CAPS_ALIKE = 0.68


def capitals_only(fp):
    """A font whose small letters are capitals (fontpick.caps_only) or small capitals: its a, e, g and r drawn
    like its A, E, G and R, brought to one size and a little grown ("Tac" came out "TAC")."""
    import fontpick
    if fp not in _CAPS:
        _CAPS[fp] = fontpick.caps_only(fp)
        if not _CAPS[fp]:
            try:
                from PIL import ImageFont
                f = ImageFont.truetype(fp, 100)
                a, b = fontpick.render(f, 'aegr'), fontpick.render(f, 'AEGR')
                if a is not None and b is not None:
                    a = cv2.dilate((cv2.resize(a * 255, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    b = cv2.dilate(b.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    _CAPS[fp] = bool((a & b).sum() / max(1, (a | b).sum()) >= CAPS_ALIKE)
            except Exception:  # noqa: BLE001
                pass
    return _CAPS[fp]


_SMALLCAPS = {}
ASCENDER = 1.1  # a font's tall small letters (b d h k l) over its short ones (a c e …): under this, no small letters
                # of a hand (fonts with them 1.15 and up; Humbucker Nasty 0.99, Big Fish 1.04: capitals drawn small)


def small_capitals(fp):
    """A font whose small letters are its capitals drawn smaller (no b, d, h, k, l taller than its a, c, e…):
    Humbucker Nasty's arrowed capitals took q1's brush "Shut" as "Clac", where the raw's small letters rise and
    fall. False when unmeasured."""
    if fp not in _SMALLCAPS:
        _SMALLCAPS[fp] = False
        try:
            from PIL import ImageFont
            f = ImageFont.truetype(fp, 100)
            hs = lambda s: float(np.median([f.getbbox(c)[3] - f.getbbox(c)[1] for c in s]))
            short = hs('acemnorsuvwxz')
            _SMALLCAPS[fp] = bool(short > 0 and hs('bdhkl') / short < ASCENDER)
        except Exception:  # noqa: BLE001
            pass
    return _SMALLCAPS[fp]


# ---------------------------------------------------------------- where the raw's drawing covers its letters

def letter_shapes(raw, box, grow):
    """The raw's letters' whole shapes (an outlined letter's fill and outline; dark ink a little grown, its holes
    filled) in a box grown by `grow` px: -> (0/1 mask, (x, y) of its corner) or None."""
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    big = [max(0, x0 - grow), max(0, y0 - grow), min(W, x1 + grow), min(H, y1 + grow)]
    try:
        got = hints.outlined_letters(raw, [x0, y0, x1, y1])
    except Exception:  # noqa: BLE001
        got = None
    if got:
        p, (X0, Y0), _ = got
        m = np.zeros((big[3] - big[1], big[2] - big[0]), np.uint8)
        src = p['mask'].astype(np.uint8)
        ax, ay = X0 - big[0], Y0 - big[1]
        sy0, sx0 = max(0, -ay), max(0, -ax)
        h_, w_ = min(src.shape[0] - sy0, m.shape[0] - max(0, ay)), min(src.shape[1] - sx0, m.shape[1] - max(0, ax))
        m[max(0, ay):max(0, ay) + h_, max(0, ax):max(0, ax) + w_] = src[sy0:sy0 + h_, sx0:sx0 + w_]
        return m, (big[0], big[1])
    got = letters_mask(raw, [x0, y0, x1, y1])
    if not got or got[2]:
        # (light letters each closed in its own outline across the drawing, CMP4's "SPLASH": nothing cuts them; the
        # panel border along their tops was taken for a cover, and the H was cut)
        return None
    ink, (ix, iy), _ = got
    m = np.zeros((big[3] - big[1], big[2] - big[0]), np.uint8)
    m[iy - big[1]:iy - big[1] + ink.shape[0], ix - big[0]:ix - big[0] + ink.shape[1]] = ink
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    inv = np.pad(1 - m, 1, constant_values=1)
    cv2.floodFill(inv, None, (0, 0), 2)
    return (m | (inv[1:-1, 1:-1] == 1)).astype(np.uint8), (big[0], big[1])


def clip_half(poly, p0, p1, keep_side):
    """A polygon [(x, y)] cut by the line p0-p1, the part on `keep_side` (the sign of the cross product)."""
    def side(q):
        return (p1[0] - p0[0]) * (q[1] - p0[1]) - (p1[1] - p0[1]) * (q[0] - p0[0])
    out = []
    for i, a in enumerate(poly):
        b = poly[(i + 1) % len(poly)]
        sa, sb = side(a) * keep_side, side(b) * keep_side
        if sa >= 0:
            out.append(a)
        if (sa >= 0) != (sb >= 0):
            t = sa / (sa - sb)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def occluder(raw, box, lh=None):
    """Where the raw's drawing covers its letters in a box (a "Ta" whose "p" is behind a wall): the letters' shapes
    end along a straight edge against something unlike their ground (smoothed: a screentone is its grey) for at
    least a third of their height. -> {side (left, right, top, bottom: where the cover is), edge [[x, y], [x, y]],
    letters [x0, y0, x1, y1] (what shows of them), polygon (the half past the edge, in a window around the box,
    raw px)} or None (nothing covers them)."""
    x0, y0, x1, y1 = [int(v) for v in box]
    lh = float(lh or (y1 - y0))
    got = letter_shapes(raw, box, int(max(12, 0.5 * lh)))
    if not got:
        return None
    m, (X0, Y0) = got
    if m.sum() < 100:
        return None
    H, W = raw.shape[:2]
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw
    g = cv2.GaussianBlur(g[Y0:Y0 + m.shape[0], X0:X0 + m.shape[1]], (0, 0), 2.0).astype(np.float32)
    ring = (cv2.dilate(m, np.ones((9, 9), np.uint8)) > 0) & (m == 0)
    if ring.sum() < 20:
        return None
    ground = float(np.median(g[ring]))
    other = ((np.abs(g - ground) > 40) & (m == 0)).astype(np.uint8)
    # (a solid thing, not a letter's halo or a thin line: the cover is as wide as a stroke at least)
    k = max(5, int(0.12 * lh))
    other = cv2.morphologyEx(other, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    # the letters' edge pixels with the cover right past them
    edge = (m > 0) & (cv2.dilate(other.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    ys, xs = np.nonzero(edge)
    if len(xs) < max(8, 0.3 * lh):
        return None
    cx, cy = np.nonzero(m)[1].mean(), np.nonzero(m)[0].mean()
    best = None
    for side, sel in (('right', xs > cx), ('left', xs < cx), ('bottom', ys > cy), ('top', ys < cy)):
        if sel.sum() < max(8, 0.3 * lh):
            continue
        a, b = (ys[sel], xs[sel]) if side in ('right', 'left') else (xs[sel], ys[sel])
        if np.ptp(a) < 0.3 * lh:
            continue
        k, c0 = np.polyfit(a.astype(np.float64), b.astype(np.float64), 1)
        res = np.abs(b - (k * a + c0))
        on = res <= 2.5
        # (a straight run: most of the contact on one line, steeper than 45 degrees off the side's)
        if on.mean() < 0.7 or abs(k) > 1.0 or np.ptp(a[on]) < 0.3 * lh:
            continue
        if best is None or on.sum() > best[0]:
            best = (int(on.sum()), side, k, c0, a[on])
    if best is None:
        return None
    _, side, k, c0, a = best
    # (the edge where the cover starts: the letters' halo ends a few px short of it)
    sgn = 1 if side in ('right', 'bottom') else -1
    gaps = []
    for v in a[::max(1, len(a) // 30)]:
        u0 = k * v + c0
        for d in range(0, 12):
            u = int(round(u0 + sgn * d))
            yy, xx = (int(v), u) if side in ('right', 'left') else (u, int(v))
            if 0 <= yy < other.shape[0] and 0 <= xx < other.shape[1] and other[yy, xx]:
                gaps.append(d)
                break
    if gaps:
        c0 += sgn * float(np.median(gaps))
    # the edge's ends across the window, page px; the half past it, away from the letters
    pad = 4 * lh
    win = [(max(0.0, x0 - pad), max(0.0, y0 - pad)), (min(W, x1 + pad), max(0.0, y0 - pad)), (min(W, x1 + pad), min(H, y1 + pad)), (max(0.0, x0 - pad), min(H, y1 + pad))]
    if side in ('right', 'left'):
        p0 = (k * (win[0][1] - Y0) + c0 + X0, win[0][1]); p1 = (k * (win[2][1] - Y0) + c0 + X0, win[2][1])
    else:
        p0 = (win[0][0], k * (win[0][0] - X0) + c0 + Y0); p1 = (win[1][0], k * (win[1][0] - X0) + c0 + Y0)

    def sd(q):
        return (p1[0] - p0[0]) * (q[1] - p0[1]) - (p1[1] - p0[1]) * (q[0] - p0[0])
    letters_side = np.sign(sd((cx + X0, cy + Y0))) or 1.0
    poly = clip_half(win, p0, p1, -letters_side)
    if len(poly) < 3:
        return None
    lys, lxs = np.nonzero(m)
    return {'side': side, 'edge': [[round(float(p0[0]), 1), round(float(p0[1]), 1)], [round(float(p1[0]), 1), round(float(p1[1]), 1)]],
            'letters': [int(lxs.min() + X0), int(lys.min() + Y0), int(lxs.max() + X0 + 1), int(lys.max() + Y0 + 1)],
            'polygon': [round(float(v), 1) for q in poly for v in q]}
