"""Typography hints for a piece of lettering of the raw, by code (no model), ported from Koharu's detection stage:
its angle and whether it is written in columns (projection profiles of its letter mask over +-45 degrees), the
colour of its letters and their outline (an outline is a colour band that *encloses* another colour, measured
across that band), and the height of its letters. They are hints for add_text / reletter (`color`, `stroke`,
`rotate`), to confirm by eye. Pure (numpy/cv2), unit-tested."""
import cv2
import numpy as np

SNAP_DEG = 3.0          # an angle under this is level
STEP_DEG = 0.5
HALF_STEPS = 90         # +-45 degrees
MARGIN = 2              # px around the box taken as its ground
MIN_DIST2 = 32 * 32     # colours closer than this are one
MIN_STROKE = 2          # an outline thinner than this is anti-aliasing
STROKE_DIST2 = 72 * 72  # an outline and its fill this unlike the ground at least, or LUM_STEP lighter or darker (a
LUM_STEP = 28           # JPEG's chroma halo around red letters on yellow is neither: it read as their light fill)
STROKE_COVER = 0.6      # and all round its fill: this share of the fill's rim is the band
NEUTRAL = 48            # a colour whose channels spread less than this is grey: snapped to black or white
TILT_SURE = 1.25        # a tilt only when its rows are this much sharper than level ones


def snap_color(c):
    """Dark and light greys as pure black and white (a letterer's colours, not the scan's); a colour stays as it is
    (yellow letters read white, red ones black)."""
    if max(int(v) for v in c[:3]) - min(int(v) for v in c[:3]) > NEUTRAL:
        return [int(v) for v in c]
    lum = 54 * int(c[0]) + 183 * int(c[1]) + 19 * int(c[2])
    if lum <= 64 * 256:
        return [0, 0, 0]
    if lum >= 191 * 256:
        return [255, 255, 255]
    return [int(v) for v in c]


def hexc(c):
    return '#%02x%02x%02x' % tuple(int(v) for v in c)


def dist2(a, b):
    return int(sum((int(x) - int(y)) ** 2 for x, y in zip(a, b)))


def between(c, a, b, tol=24.0):
    """Whether colour c lies on the way from a to b (an anti-aliased edge between them, not a colour of its own)."""
    a, b, c = np.array(a, float), np.array(b, float), np.array(c, float)
    d = b - a
    L = float(d @ d)
    if L <= 1e-9:
        return False
    t = float((c - a) @ d) / L
    if not 0 <= t <= 1:
        return False
    e = c - (a + d * t)
    return float(e @ e) <= tol * tol * 3


def unlike(a, b):
    """Whether two colours are clearly two (far apart, or one clearly lighter), not one smeared by the scan."""
    w = np.array([0.299, 0.587, 0.114])
    return dist2(a, b) >= STROKE_DIST2 or abs(float(np.dot(np.array(a, float), w) - np.dot(np.array(b, float), w))) >= LUM_STEP


def on_way(px, a, b, tol=24.0):
    """between for many colours (N x 3) at once -> bool array."""
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    L = float(d @ d)
    if L <= 1e-9:
        return np.zeros(len(px), bool)
    t = ((px - a) @ d) / L
    e = px - (a + t[:, None] * d)
    return (t >= 0) & (t <= 1) & ((e * e).sum(1) <= tol * tol * 3)


def angle_of(mask, vertical_ok=True):
    """(degrees, vertical) of the letters in a 0/1 mask: the angle that makes the profile across its lines sharpest
    (rows for horizontal text, columns for vertical), +- 45 degrees in 0.5 steps, level within 3 degrees; + is
    clockwise (as typeset.py rotates). In columns when the gaps are between columns, not between lines (the
    sharpness alone took a narrow block of centred lines, and one line's letters, for columns); never when not
    `vertical_ok` (a Latin-script raw)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 30:
        return 0.0, False
    if len(xs) > 3000:
        # (a sample is as sharp a profile, and quicker)
        k = np.random.default_rng(0).choice(len(xs), 3000, replace=False)
        xs, ys = xs[k], ys[k]
    px, py = (xs - xs.mean()).astype(np.float32), (ys - ys.mean()).astype(np.float32)
    n = float(len(xs))

    def spread(r):
        # (each point split between its two bins: whole bins alias at a slant, 45 degrees looked sharpest)
        r = r - r.min(); i = r.astype(np.int64); f = r - i
        return np.bincount(i, 1 - f, len(i) and i.max() + 2) + np.bincount(i + 1, f, len(i) and i.max() + 2)

    def profiles(deg):
        t = np.radians(deg); s_, c_ = np.sin(t), np.cos(t)
        return spread(py * c_ - px * s_), spread(px * c_ + py * s_)

    def scores(deg):
        h, v = profiles(deg)
        return float((h * h).sum()) / n, float((v * v).sum()) / n
    # (coarse to fine: 2 degree steps, then 0.5 around the best of each; as sharp as every 0.5 step, 3x quicker)
    lim = HALF_STEPS * STEP_DEG
    coarse = {d: scores(d) for d in np.arange(-lim, lim + 0.01, 2.0)}
    best_h, best_v = (-1.0, 0.0), (-1.0, 0.0)
    for j, pick in ((0, 'h'), (1, 'v')):
        d0 = max(coarse, key=lambda d: coarse[d][j])
        for d in np.arange(max(-lim, d0 - 1.5), min(lim, d0 + 1.5) + 0.01, STEP_DEG):
            sc = coarse[d][j] if d in coarse else scores(d)[j]
            if pick == 'h' and sc > best_h[0]:
                best_h = (sc, float(d))
            if pick == 'v' and sc > best_v[0]:
                best_v = (sc, float(d))
    # the gaps of each profile: empty bands between lines (rows) or between columns
    h, _ = profiles(best_h[1]); _, v = profiles(best_v[1])

    def gaps(p):
        on = p > 0.05 * p.max()
        idx = np.flatnonzero(on)
        if len(idx) < 2:
            return 0.0, 1
        inner = on[idx[0]:idx[-1] + 1]
        runs = int((np.diff(inner.astype(np.int8)) == 1).sum()) + 1
        return float((~inner).mean()), runs
    eh, nh = gaps(h); ev, nv = gaps(v)
    if not vertical_ok:
        vertical = False
    elif nh == 1 and np.ptp(xs) > np.ptp(ys):
        vertical = False  # (one line)
    elif nv == 1 and np.ptp(ys) > np.ptp(xs):
        vertical = True  # (one column)
    else:
        vertical = ev > eh + 0.05
    a = best_v[1] if vertical else best_h[1]
    return (0.0 if abs(a) < SNAP_DEG else float(a)), bool(vertical)


def sharpness(mask, deg):
    """How sharp the rows' profile of a 0/1 mask is turned back by `deg` (angle_of's measure, rows only)."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return 0.0
    t = np.radians(deg)
    r = (ys - ys.mean()) * np.cos(t) - (xs - xs.mean()) * np.sin(t)
    h = np.bincount((r - r.min()).astype(np.int64)).astype(np.float64)
    return float((h * h).sum()) / len(xs)


def runs_of(on):
    """(start, length) of the runs of True in a 1-D bool array."""
    d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(int(a), int(b - a)) for a, b in zip(st, en)]


def letter_size(mask, vertical):
    """The height of the letters (the width of a column for vertical text): the median line of the profile across
    the lines, a line being a run over a twentieth of the peak (a quarter of it cut a short line under a wide one,
    "YOU" under "PERCEP-", into its strokes: 12 px for letters of 28); a run half as tall again as the others (or the
    only one, when that splits it in parts of a third of it or more) is lines touching, split where it falls under a
    quarter of its own peak."""
    prof = mask.sum(1 if not vertical else 0).astype(np.float64)
    if prof.max() <= 0:
        return None
    segs = runs_of(prof >= max(1.0, 0.05 * prof.max()))
    ref = float(np.median([n for _, n in segs if n >= 3] or [0]))
    runs = []
    for a, n in segs:
        sub = []
        if len(segs) == 1 or n > 1.5 * ref:
            seg = prof[a:a + n]
            sub = [k for _, k in runs_of(seg >= 0.25 * seg.max()) if k >= 3]
        if len(segs) == 1 and sub and min(sub) < 0.3 * n:
            sub = []  # (one line whose strokes thin out in its middle, a stylised word over hatching)
        runs += sub if len(sub) >= 2 else [n]
    runs = [x for x in runs if x >= 3]
    return float(np.median(runs)) if runs else None


def clusters(px, background):
    """Four colour clusters of the pixels (N x 3 RGB), seeded with the ground's colour, the darkest, the lightest and
    the colour farthest from those; k-means for 4 rounds over a palette (the pixels in bins of 8 levels a channel,
    weighed by count: a few hundred colours, not every pixel). -> the 4 centres."""
    q = (px // 8).astype(np.int64)
    key = (q[:, 0] << 10) | (q[:, 1] << 5) | q[:, 2]
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    cols = np.stack([np.bincount(inv, weights=px[:, j], minlength=len(uk)) for j in range(3)], 1) / cnt[:, None]
    w = cnt.astype(np.float64)
    lum = cols @ np.array([0.299, 0.587, 0.114])
    order = np.argsort(lum)
    k = max(4, len(px) // 200)

    def extreme(ix):
        c = np.cumsum(w[ix]); take = ix[:int(np.searchsorted(c, k)) + 1]
        return (cols[take] * w[take, None]).sum(0) / w[take].sum()
    c0 = np.array([background, extreme(order), extreme(order[::-1])], float)
    far = cols[np.argmax(((cols[:, None, :] - c0[None]) ** 2).sum(2).min(1))]
    cs = np.vstack([c0, far[None]])
    for _ in range(4):
        lab = ((cols[:, None, :] - cs[None]) ** 2).sum(2).argmin(1)
        for j in range(4):
            m = lab == j
            if m.any():
                cs[j] = (cols[m] * w[m, None]).sum(0) / w[m].sum()
    return cs


def outline(assign, rgb, bg_i, centres):
    """The best (fill, stroke, width) where a cluster's band encloses another cluster's pixels (they can't reach the
    box's edge without crossing it), both unlike the ground and unlike each other, the stroke not an edge between
    fill and ground, and the fill's mask; None."""
    H, W = assign.shape
    best = None
    background = centres[bg_i]
    for si in range(4):
        sm = (assign == si).astype(np.uint8)
        if si == bg_i or sm.sum() < 8:
            continue
        # what reaches the box's edge without crossing the band
        n, lab = cv2.connectedComponents(1 - sm, connectivity=4)
        on = np.zeros(n, bool); on[np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))] = True; on[0] = False
        outside = on[lab] & (sm == 0)
        n_s, lab_s = cv2.connectedComponents(sm, connectivity=8)
        for fi in range(4):
            if fi == si:
                continue
            # (the centres first: most pairs fail on colour alone, before any topology)
            cf, cs_ = centres[fi], centres[si]
            if dist2(cf, cs_) < MIN_DIST2 or dist2(cf, background) < MIN_DIST2 or dist2(cs_, background) < MIN_DIST2 or between(cs_, cf, background) or between(cf, cs_, background):
                continue
            enclosed = (assign == fi) & ~outside
            if enclosed.sum() < 8:
                continue
            # the band's own pixels: the parts of the stroke cluster that touch the enclosed fill (within 2 px: the
            # scan's soft edge between them is a third colour)
            near = cv2.dilate(enclosed.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            keep = np.zeros(n_s, bool); keep[np.unique(lab_s[near & (sm > 0)])] = True; keep[0] = False
            band = keep[lab_s]
            if band.sum() < 8:
                continue
            fill_c = np.median(rgb[enclosed], 0); stroke_c = np.median(rgb[band], 0)
            con = dist2(fill_c, stroke_c)
            if (con < MIN_DIST2 or not unlike(fill_c, background) or not unlike(stroke_c, background)
                    or between(stroke_c, fill_c, background) or between(fill_c, stroke_c, background)):
                continue
            nf, ns = snap_color(fill_c), snap_color(stroke_c)
            if nf == ns:
                continue
            # an outline goes all round its letters: a few specks of a soft edge's colour beside them are none (red
            # letters on yellow got a white outline 5 px wide, and their counters read as letters at -45 degrees)
            # (the soft edge between fill and band counts as the band)
            rim = (cv2.dilate(enclosed.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~enclosed & (assign != fi)
            if rim.sum() < 8 or ((sm[rim] > 0) | on_way(rgb[rim], fill_c, stroke_c)).mean() < STROKE_COVER:
                continue
            # the width: from the band's outer edge (it touches what is outside) to the fill
            dt = cv2.distanceTransform((~enclosed).astype(np.uint8), cv2.DIST_L2, 3)
            edge = band & (cv2.dilate(outside.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
            d = dt[edge]
            d = d[d > 0]
            if len(d) < 8:
                continue
            w = float(np.median(np.floor(d)))
            if w < MIN_STROKE:
                continue
            # (not capped: the holes of an O enclosed by the letters' own colour are a few px against all the letters)
            score = con * int(enclosed.sum())
            if best is None or score > best[0]:
                best = (score, nf, ns, w, enclosed)
    return best[1:] if best else None


def outlined_light(g, z, s=1, parts=False):
    """Light letters with a dark outline on a mid or dark, often textured ground (a SFX "Tap" in white outlined in
    black over screentone), in a crop `g` (grey) and its zone `z` (bool): each letter's light fill (light after the
    tone's dots are smoothed away, mostly inside the zone, not running out of the crop) with a dark ring a few px
    wide all round that ends (a light letter on a dark ground has no end to it), as thin as a letter's stroke (a dark
    letter's round counter on a white balloon is no letter), on a ground that is not white. -> 0/1 mask of the
    letters' whole shapes (fill + outline, a little room around, small holes filled) or None; with `parts`
    {mask, fill (the letters' light fill alone), ring (their outline), width (the outline's, px of g), each (per
    letter: its fill's box, its outline's width, halo: a light ring outside the outline, weight: its area over its
    length, about its strokes' width, level: its fill's mean grey)}."""
    b = cv2.medianBlur(g, 2 * s + 1)
    light = cv2.morphologyEx((b > 200).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * s + 1, 2 * s + 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(light, connectivity=8)
    H, W = g.shape
    out, ring_ = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    fills, widths, each = [], [], []
    if not (z & (b <= 200)).any():
        return None
    # (the outline is darker than the ground, the halo lighter: measured against the ground's own level, a dark
    # tone read as one long outline)
    gl = float(np.median(b[z & (b <= 200)]))
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 40 * s * s or x == 0 or y == 0 or x + w >= W or y + h >= H:
            continue
        comp = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        if (comp & z[y:y + h, x:x + w]).sum() < 0.5 * a:
            continue
        # (as thin as a stroke against its size: a letter, not a round counter or a balloon's inside)
        if 2 * cv2.distanceTransform(np.pad(comp, 1), cv2.DIST_L2, 3).max() > 0.45 * max(w, h):
            continue
        r = 8 * s
        X0, Y0, X1, Y1 = max(0, x - r - 1), max(0, y - r - 1), min(W, x + w + r + 1), min(H, y + h + r + 1)
        cm = (lab[Y0:Y1, X0:X1] == i).astype(np.uint8)
        gc = g[Y0:Y1, X0:X1]
        prev, med = cm, []
        for step in range(1, r + 1):
            d = cv2.dilate(cm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * step + 1, 2 * step + 1)))
            ring = (d > 0) & (prev == 0)
            prev = d
            med.append(float(np.median(gc[ring])) if ring.any() else gl)
        # the outline: dark next to the fill (past its soft edge), and over within a few px
        near = med[1:2 * s + 2]
        if not near or min(near) > min(120.0, 0.7 * gl):
            continue
        k0 = 1 + int(np.argmin(near))
        ends = [k for k in range(k0 + 1, len(med)) if med[k] >= 0.85 * gl]
        if not ends or ends[0] > 6 * s:
            continue
        # (its width: each ring up to its end as dark as it is against the darkest, and the two soft half edges)
        dmin = min(med[:ends[0]])
        widths.append(1 + sum(float(np.clip((gl - v) / max(1.0, gl - dmin), 0, 1)) for v in med[:ends[0]]))
        ring_[Y0:Y1, X0:X1] |= cv2.dilate(cm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ends[0] + 1, 2 * ends[0] + 1))) & (1 - cm)
        # (a white halo outside the outline, a second stroke, is the letter's too: left, it stayed as a white ghost)
        halo = [k for k in range(ends[0], min(len(med), ends[0] + 3 * s)) if med[k] > gl + 40]
        wd = (halo[-1] + 1 if halo else ends[0]) + s
        each.append({'box': [int(x), int(y), int(x + w), int(y + h)], 'width': widths[-1], 'halo': bool(halo),
                     'weight': float(a) / max(w, h), 'level': float(g[y:y + h, x:x + w][comp > 0].mean())})
        d = cv2.dilate(cm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * wd + 1, 2 * wd + 1)))
        out[Y0:Y1, X0:X1] |= d
        fills.append(i)
    if not fills:
        return None
    # (on a white ground the light parts are its own: outlined light letters show only on a darker one)
    ground = z & (out == 0)
    if ground.sum() < 0.1 * z.sum() or np.median(b[ground]) > 185:
        return None
    if np.median(b[np.isin(lab, fills)]) < np.median(b[ground]) + 50:
        return None
    # the counters inside the letters ("a", "p": tone inside the outline) go with them
    hs, hier = cv2.findContours(out, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for k, cn in enumerate(hs):
        if hier is not None and hier[0][k][3] >= 0 and cv2.contourArea(cn) < 0.15 * out.sum():
            cv2.drawContours(out, hs, k, 1, -1)
    if parts:
        fill = np.isin(lab, fills).astype(np.uint8)
        return {'mask': out, 'fill': fill, 'ring': ring_ & (1 - fill), 'width': float(np.median(widths)), 'each': each}
    return out


def letters_only(m):
    """A letters mask without specks (screentone dots, dust): parts under a fifth of the tallest part's height."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n < 2:
        return m.astype(bool)
    hs = st[1:, cv2.CC_STAT_HEIGHT]
    keep = np.zeros(n, bool); keep[1:] = (hs >= max(4, 0.2 * np.percentile(hs, 95))) & (st[1:, cv2.CC_STAT_AREA] >= 12)
    return keep[lab]


def outlined_letters(img, box, s=1):
    """outlined_light on a box of the image (BGR, its px; s its px per raw px), with room around it (a tight box cut
    the letters' outline and halo): -> (its parts, the crop's corner (x, y), the crop as RGB) or None."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    pad = max(12 * s, int(0.15 * max(x1 - x0, y1 - y0)))
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    crop = img[Y0:Y1, X0:X1]
    if crop.size == 0 or min(x1 - x0, y1 - y0) < 8 * s:
        return None
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    z = np.zeros(g.shape, bool); z[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = True
    p = outlined_light(g, z, s, parts=True)
    if p is None or p['fill'].sum() < 30 * s * s or dark_letters(g, p):
        return None
    rgb =(crop[..., ::-1] if crop.ndim == 3 else np.repeat(crop[..., None], 3, 2)).astype(np.float64)
    return p, (X0, Y0), rgb


HALO_INK = 0.25      # dark within the light's outline this share of it: dark letters in a white halo, the dark their ink
COUNTER_DARK = 0.85  # the band past a light part's outline this dark: a solid letter's counter, not a fill
INK_DARK = 110


def dark_letters(g, p):
    """Whether outlined_light's light "fills" are dark letters' light (grey `g` of its crop): a white halo with the dark
    letters inside it (Fire Punch p010's black "SMEK" ringed in white on the hair) or the counters of solid dark
    letters (p001's "THOK": its O's hole read as the letters, 166 px of letters 360 tall)."""
    f = (p['fill'] > 0).astype(np.uint8)
    filled = f.copy()
    cnts, _ = cv2.findContours(f, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(filled, cnts, -1, 1, cv2.FILLED)
    dark = g < INK_DARK
    if (dark & (filled > 0)).sum() >= HALO_INK * filled.sum():
        return True
    lh = outlined_height(f) or 0
    r1 = int(2 * float(p.get('width') or 1)) + 2
    r2 = r1 + max(4, int(0.15 * lh))
    ring = lambda r: cv2.dilate(f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    band = ring(r2) & ~ring(r1)
    return bool(band.sum() and dark[band].mean() >= COUNTER_DARK)


def ring_core(rgb, ring):
    """An outline's colour (RGB) from its ring's pixels: its darker half, the core (the ring holds its soft edges too,
    and read grey)."""
    px = rgb[ring]
    lum = px @ np.array([0.299, 0.587, 0.114])
    return np.median(px[lum <= np.median(lum)], 0)


def outlined_height(fill):
    """The letters' height of an outlined word from its fills, one per letter: the tall ones' (a capital, a letter
    with a stem; "Tap": the T and the p, not the a); None."""
    n, _, st, _ = cv2.connectedComponentsWithStats(fill.astype(np.uint8), connectivity=8)
    hs = sorted(st[1:, cv2.CC_STAT_HEIGHT][st[1:, cv2.CC_STAT_AREA] >= 30])
    if not hs:
        return None
    tall = [h for h in hs if h >= 0.8 * hs[-1]]
    return float(np.median(tall))


def outlined_angle(fill, vertical_ok=True):
    """angle_of for an outlined word's fills, level unless clearly tilted: a short word's few letters, a T beside an
    a, make no sharp profile at any angle (37 degrees for an upright "Tap"), only a clearly sharper one is a tilt.
    -> (degrees, vertical)."""
    angle, vertical = angle_of(fill.astype(np.uint8), vertical_ok)
    if angle and not vertical and sharpness(fill, angle) < 1.25 * sharpness(fill, 0.0):
        angle = 0.0
    return angle, vertical


def outlined_hint(img, box, vertical_ok=True):
    """typography's hints for light letters outlined in a dark colour on a mid or textured ground (a SFX over
    screentone), measured on the letters' fill (on the box's colours, the tone's dots were the letters: black,
    outlined in white, at -45 degrees, 12 px tall for white letters of 70): None when the box holds none."""
    got = outlined_letters(img, box)
    if not got:
        return None
    p, _, rgb = got
    fill = p['fill'] > 0
    color = snap_color(np.median(rgb[fill], 0))
    stroke = snap_color(ring_core(rgb, p['ring'] > 0))
    angle, vertical = outlined_angle(fill, vertical_ok)
    f8 = fill.astype(np.uint8)
    if angle:
        h_, w_ = f8.shape
        f8 = cv2.warpAffine(f8, cv2.getRotationMatrix2D((w_ / 2, h_ / 2), angle, 1.0), (w_, h_), flags=cv2.INTER_NEAREST)
    lh = outlined_height(f8) if not vertical else letter_size(f8, True)
    return sure({'angle': angle, 'vertical': vertical, 'color': hexc(color), 'stroke': {'color': hexc(stroke), 'width': round(p['width'], 1)},
                 'letter_height': round(lh, 1) if lh else None})


def typography(img, box, vertical_ok=True):
    """Hints for the lettering in a raw-px box of the raw (BGR): its colours first (the ground is the box's rim), then
    the letters (the fill's pixels) give the angle, the direction and the size. -> {angle, vertical, color, stroke
    ({color, width}: only when the letters have one), letter_height (the width of a column when vertical)} or None
    when the box holds no letters; angle 0 unless clearly tilted, a field not measured left out. `vertical_ok` False: never in columns (a Latin-script raw)."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    X0, Y0, X1, Y1 = max(0, x0 - MARGIN), max(0, y0 - MARGIN), min(W, x1 + MARGIN), min(H, y1 + MARGIN)
    if X1 - X0 < 6 or Y1 - Y0 < 6:
        return None
    crop = img[Y0:Y1, X0:X1]
    rgb = (crop[..., ::-1] if crop.ndim == 3 else np.repeat(crop[..., None], 3, 2)).astype(np.float64)
    ol = outlined_hint(img, [x0, y0, x1, y1], vertical_ok)
    if ol:
        return ol
    ring = np.ones(rgb.shape[:2], bool); ring[MARGIN:-MARGIN or None, MARGIN:-MARGIN or None] = False
    background = np.median(rgb[ring], 0)
    px = rgb.reshape(-1, 3)
    centres = clusters(px, background)
    p32, c32 = px.astype(np.float32), centres.astype(np.float32)
    assign = ((p32 * p32).sum(1)[:, None] - 2 * p32 @ c32.T + (c32 * c32).sum(1)[None]).argmin(1).reshape(rgb.shape[:2])
    bg_i = int(np.argmin([dist2(c, background) for c in centres]))
    o = outline(assign, rgb, bg_i, centres)
    if o:
        color, stroke, mask = o[0], {'color': hexc(o[1]), 'width': o[2]}, o[3]
    else:
        stroke, mask = None, None
        # the letters: the cluster most unlike the ground, weighed by how much of the box it takes
        best, color = -1, snap_color(background)
        for j in range(4):
            m = assign == j
            if j == bg_i or m.sum() < 8:
                continue
            sc = dist2(centres[j], background) * min(int(m.sum()), 4096)
            if sc > best:
                best, color, mask = sc, snap_on_ground(stroke_core(rgb, m, background), background), m
    if mask is None:
        return None
    mask = letters_only(mask)
    if mask.sum() < 30:
        return None
    angle, vertical = angle_of(mask, vertical_ok)
    if angle and not vertical and sharpness(mask, angle) < TILT_SURE * sharpness(mask, 0.0):
        angle = 0.0  # (not clearly tilted: level, never a guess)
    m8 = mask.astype(np.uint8)
    if angle:
        # (measured level: a tilted line's letters read taller than they are)
        h_, w_ = m8.shape
        m8 = cv2.warpAffine(m8, cv2.getRotationMatrix2D((w_ / 2, h_ / 2), angle, 1.0), (w_, h_), flags=cv2.INTER_NEAREST)
    lh = letter_size(m8, vertical)
    return sure({'angle': angle, 'vertical': vertical, 'color': hexc(color), 'stroke': stroke, 'letter_height': round(lh, 1) if lh else None})


CORE_TOP = 99          # stroke_core: the letters' farthest from the ground at this percentile...
CORE_NEAR = 0.85       # ... and their pixels at least this share as far: the strokes' core


def stroke_core(rgb, m, background):
    """The letters' colour on their strokes' core (a top-hat against the ground): of the pixels on the letters' side of the
    ground (lighter or darker as they are) on and around the cluster `m`, those about as far from the ground as the farthest
    (CORE_TOP, CORE_NEAR). A blurred or block-enlarged raw mixes its rims with the ground, and the cluster's median read white
    letters on black as #727272 (the letterer's bug 10, una obra de prueba); on clean letters it is their colour as before. RGB."""
    w = np.array([0.299, 0.587, 0.114])
    lum, lb = rgb @ w, float(np.dot(background, w))
    side = 1.0 if float(np.median(lum[m])) >= lb else -1.0
    near = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    on = near & ((lum - lb) * side > 0)
    if on.sum() < 8:
        return np.median(rgb[m], 0)
    d = np.sqrt(((rgb - np.asarray(background, float)) ** 2).sum(2))
    core = on & (d >= CORE_NEAR * np.percentile(d[on], CORE_TOP))
    return np.median(rgb[core], 0) if core.sum() >= 4 else np.median(rgb[m], 0)


GREY_STEP = 60          # snap_on_ground: grey letters this much lighter than a dark grey ground (or darker than a light one)


def snap_on_ground(c, background):
    """snap_color, and grey letters on a black or white ground read as the letterer's white or black: a soft raw never
    keeps its letters' white, and #8c8c8c on black is white letters blurred, not a grey to set (bug 10)."""
    c = snap_color(c)
    neutral = lambda x: max(int(v) for v in x[:3]) - min(int(v) for v in x[:3]) <= NEUTRAL
    if not (neutral(c) and neutral(background)):
        return c
    w = np.array([0.299, 0.587, 0.114])
    lc, lb = float(np.dot(np.asarray(c, float), w)), float(np.dot(np.asarray(background, float), w))
    if lb <= 64 and lc - lb >= GREY_STEP:
        return [255, 255, 255]
    if lb >= 191 and lb - lc >= GREY_STEP:
        return [0, 0, 0]
    return c


def sure(h):
    """A hint with only what was measured: no outline found, no letter height, are left out (not null, not guessed)."""
    return {k: v for k, v in h.items() if v is not None}


LINE_PAD = 0.12         # line_capitals: a line's box this much taller on each side (the OCR's cuts a tall letter's rim), at least 2 px
LINE_INK = 40           # ... letters at least this far from the line's ground
LINE_TILT = 3.0         # ... a line this tilted (its quad's top edge) turned level first
LINE_TALL = 0.6         # ... its pieces at least this share of the tall ones are letters (a dot, a dash, a comma out)
LINE_LOW = 0.45         # ... a height under this share of the line's box is no letter: a ground's dots, a balloon's outline cut up
LINE_MOST = 0.6         # ... sure: this share of the lines read and within LINE_NEAR of their median
LINE_NEAR = 0.15


def line_crop(raw, box, quad=None):
    """A line's pixels (raw: BGR, int16), a little past its box, turned level by its `quad` when tilted. None when too small."""
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    p = max(2, int(LINE_PAD * (y1 - y0)))
    if quad is not None and len(quad) == 8:
        q = np.array(quad, np.float32).reshape(4, 2)
        if abs(np.degrees(np.arctan2(q[1, 1] - q[0, 1], q[1, 0] - q[0, 0]))) > LINE_TILT:
            w, h = int(np.hypot(*(q[1] - q[0]))), int(np.hypot(*(q[3] - q[0])))
            if w < 5 or h < 5:
                return None
            to = np.array([[0, p], [w, p], [w, p + h], [0, p + h]], np.float32)
            return cv2.warpPerspective(raw, cv2.getPerspectiveTransform(q, to), (w, h + 2 * p), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.int16)
    c = raw[max(0, y0 - p):min(H, y1 + p), max(0, x0):min(W, x1)].astype(np.int16)
    return c if c.ndim == 3 and min(c.shape[:2]) >= 5 else None


def line_inks(c):
    """What may be a line's letters in its crop, past Otsu's limit: what stands off the median of its rim, and its darkest (black letters in a white halo on a
    grey ground: yeo p030's KIDDING, off the rim only their halo stands, one block). -> [bool masks]."""
    g = np.median(np.concatenate([c[0], c[-1], c[:, 0], c[:, -1]]), 0)
    d = np.abs(c - g).max(2).astype(np.uint8)
    out = []
    if d.max() >= LINE_INK:
        t, _ = cv2.threshold(d, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        out.append(d > max(t, LINE_INK))
    v = c.max(2).astype(np.uint8)
    if int(v.max()) - int(v.min()) >= LINE_INK:
        t, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        out.append(v <= t)
    return out


def tall_pieces(m):
    """A mask's pieces at least LINE_TALL of the tall ones' height (a dot, a dash, a comma out): their [x, y, w, h], by height."""
    n, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    st = st[1:n]
    st = st[st[:, cv2.CC_STAT_AREA] >= 8]
    if not len(st):
        return st[:, :4]
    st = st[st[:, cv2.CC_STAT_HEIGHT] >= LINE_TALL * np.percentile(st[:, cv2.CC_STAT_HEIGHT], 90)]
    return st[np.argsort(st[:, cv2.CC_STAT_HEIGHT]), :4]


def line_letters(c, low=0.0):
    """A crop's letters as boxes [x, y, w, h], by height: of its readings the one with the most pieces at least `low` tall (a letter is a piece, a halo or a ground one block)."""
    got = [x[x[:, 3] >= low] for x in (tall_pieces(m) for m in line_inks(c))]
    return max(got, key=len, default=np.zeros((0, 4), int))


def line_height(raw, box, quad=None):
    """The letters' height on one line: the median of its tall pieces, at least LINE_LOW of its box. None if not."""
    c = line_crop(raw, box, quad)
    if c is None:
        return None
    got = line_letters(c, LINE_LOW * c.shape[0] / (1 + 2 * LINE_PAD))
    return float(got[len(got) // 2, 3]) if len(got) else None


def line_capitals(raw, it):
    """The raw's letter height for an item (its capitals, raw px): its lines read one by one, so nothing of the line above or of a see-through balloon's art runs into a letter (the hint
    read 17-24 px on yeo's 29-42 px capitals, review's mask the whole block). Not for columns. -> (height, sure), or None where its lines can't be read: lettering
    and review then fall back on flow.raw_height's rows and the hint."""
    if (it.get('hint') or {}).get('vertical'):
        return None
    ls, qs = it.get('lines') or [], it.get('quads') or []
    hs = [line_height(raw, b, qs[i] if len(qs) == len(ls) else None) for i, b in enumerate(ls)]
    hs = [h for h in hs if h]
    if not hs:
        return None
    h = float(np.median(hs))
    near = sum(abs(x - h) <= LINE_NEAR * h for x in hs)
    return round(h, 1), bool(len(hs) >= LINE_MOST * len(ls) and near >= LINE_MOST * len(hs))
