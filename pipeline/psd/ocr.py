"""Latin-script lettering found by OCR (RapidOCR, CPU), for raws whose lettering is already in a Latin alphabet (an
English scanlation, say). The AI's reading gives boxes that are often off by a line or two and misses lines; on
translucent balloons and boxes there is no white region for lettering_masks to follow. The OCR lines are exact: they
set each block's box and its letter mask.

Everything here but read_lines is pure (numpy/cv2) and unit-tested."""
import cv2
import numpy as np

THREADS = 3
LATIN = {'en', 'es', 'pt', 'fr', 'it', 'de', 'id', 'vi', 'pl', 'tr'}


def available():
    try:
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


_engine = None
# Capikoma's own reader of comic lettering (trained on the library's fonts, .bench/ocr/train), when its files are in
# the library's models folder: RapidOCR's lines, read by it. Without them, RapidOCR's own reader.
READER = ('ocr-latin-capikoma.onnx', 'ocr-latin-capikoma.dict.txt')


def reader_files():
    import os
    d = os.path.join(os.environ.get('CAPIKOMA_ROOT', '/data'), 'ai-models')
    rec, keys = (os.path.join(d, f) for f in READER)
    return (rec, keys) if os.path.isfile(rec) and os.path.isfile(keys) else (None, None)


def engine():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        # (not every core: a chapter's pages are read side by side, and 20 at all cores took the machine to a load of 286)
        _engine = RapidOCR(intra_op_num_threads=THREADS, inter_op_num_threads=1)
    return _engine


_own = None


def own_reader():
    """Capikoma's reader, loaded once: (session, its characters as the model counts them), or None without its files."""
    global _own
    if _own is None:
        rec, keys = reader_files()
        if not rec:
            _own = False
        else:
            import onnxruntime as ort
            so = ort.SessionOptions(); so.intra_op_num_threads = THREADS; so.inter_op_num_threads = 1
            chars = [''] + open(keys, encoding='utf-8').read().rstrip('\n').split('\n') + [' ']
            _own = (ort.InferenceSession(rec, so, providers=['CPUExecutionProvider']), chars)
    return _own or None


def own_text(img, quad, reader):
    """A line read by Capikoma's reader: its upright box with a little room, 48 high, as the reader was taught.
    -> (text, how sure), or None for a line too turned for an upright box to hold alone."""
    xs, ys = [p[0] for p in quad], [p[1] for p in quad]
    # (its quad's own lean: past a few degrees the box takes its neighbours in)
    lean = abs(np.degrees(np.arctan2(quad[1][1] - quad[0][1], quad[1][0] - quad[0][0])))
    if min(lean, abs(lean - 180)) > 8:
        return None
    x0, y0, x1, y1 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
    # (a word written down the page, a letter a row, is no line to our reader: RapidOCR's own reading stays)
    if y1 - y0 > 1.2 * (x1 - x0):
        return None
    pad = max(2, (y1 - y0) // 8)
    H, W = img.shape[:2]
    c = img[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)]
    if c.size == 0 or c.shape[0] < 6:
        return None
    if c.ndim == 2:
        c = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
    w = int(min(960, max(16, round(c.shape[1] * 48 / c.shape[0]))))
    x = cv2.resize(c, (w, 48))[:, :, ::-1].astype(np.float32) / 255.0
    sess, chars = reader
    p = sess.run(None, {sess.get_inputs()[0].name: ((x - 0.5) / 0.5).transpose(2, 0, 1)[None]})[0][0]
    out, conf, last = [], [], 0
    for k, v in zip(p.argmax(1), p.max(1)):
        if k != 0 and k != last and k < len(chars):
            out.append(chars[k]); conf.append(float(v))
        last = k
    return ''.join(out).strip(), (sum(conf) / len(conf) if conf else 0.0)


def read(img):
    """RapidOCR's lines of a page, without its turn classifier: that one takes a slanted comic font for a line upside
    down and reads it turned (Fire Punch c002 p072: RUNNING as «NINNNG», LOW ON as «NOMO7»); a line really upside down
    is rarer than an italic font. With Capikoma's reader there, each line it finds is read by it (the spaces between
    words kept, fewer letters wrong on comic fonts), RapidOCR's own reading kept where ours is unsure or reads nothing."""
    res, took = engine()(img, use_cls=False)
    reader = own_reader()
    if not reader or not res:
        return res, took
    pic = cv2.imread(img) if isinstance(img, str) else img
    if pic is None:
        return res, took
    out = []
    for quad, text, conf in res:
        got = own_text(pic, quad, reader)
        if got and got[0] and got[1] >= 0.75:
            out.append((quad, got[0], got[1]))
        else:
            out.append((quad, text, conf))
    return out, took


def read_lines(img_path, min_conf=0.5):
    """Lines of lettering: [{'box': [x0, y0, x1, y1], 'text', 'conf', 'quad': its own quadrilateral (8 numbers)}] in
    the image's px."""
    res, _ = read(img_path)
    out = []
    for quad, text, conf in res or []:
        xs = [p[0] for p in quad]; ys = [p[1] for p in quad]
        if float(conf) >= min_conf and text.strip():
            out.append({'box': [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))], 'text': text, 'conf': round(float(conf), 3),
                        'quad': [int(round(v)) for p in quad for v in p]})
    return out


def read_big(img_path, lines, f=0.5, min_conf=0.6):
    """Big lettering the full-size read missed (a sound effect's outlined letters over screentone: p012's WOOOSH,
    the last HA!! of a stacked laugh): the image read again at `f` of its size, its new lines (big_lines) in the
    image's px, each with 'big': True."""
    img = cv2.imread(img_path)
    res, _ = read(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))
    got = []
    for quad, text, conf in res or []:
        xs = [p[0] / f for p in quad]; ys = [p[1] / f for p in quad]
        got.append({'box': [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))], 'text': text, 'conf': round(float(conf), 3),
                    'quad': [int(round(v / f)) for p in quad for v in p]})
    return big_lines(got, lines, min_conf)


def big_lines(got, lines, min_conf=0.6, big=1.5):
    """The lines of a smaller read (`got`) that are new: sure enough, a word (two characters, a letter among them),
    on none of the full-size read's `lines`, and big (`big` times their median height; any, without them): small
    lines it reads anew are its misreads. -> those lines with 'big': True."""
    hs = sorted(l['box'][3] - l['box'][1] for l in lines)
    least = big * hs[len(hs) // 2] if hs else 0

    def area(b):
        return max(1, (b[2] - b[0]) * (b[3] - b[1]))
    out = []
    for g in got:
        b, t = g['box'], g['text'].strip()
        if g['conf'] < min_conf or len(t) < 2 or not any(ch.isalpha() for ch in t) or b[3] - b[1] < least:
            continue
        if any(max(0, min(b[2], l['box'][2]) - max(b[0], l['box'][0])) * max(0, min(b[3], l['box'][3]) - max(b[1], l['box'][1]))
               > 0.2 * min(area(b), area(l['box'])) for l in lines):
            continue
        out.append(dict(g, big=True))
    return out


def group_lines(lines):
    """Lines stacked in one balloon or box -> blocks [{'box', 'lines': [line, ...]}], top to bottom inside a block.
    Two lines join when the gap between them is under 0.6 of the smaller one's height, they overlap horizontally (or
    their centres are close) and their heights are alike."""
    n = len(lines); par = list(range(n))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            a, b = lines[i]['box'], lines[j]['box']
            ha, hb = a[3] - a[1], b[3] - b[1]
            h = min(ha, hb)
            vgap = max(a[1], b[1]) - min(a[3], b[3])
            hov = min(a[2], b[2]) - max(a[0], b[0])
            ca, cb = (a[0] + a[2]) / 2, (b[0] + b[2]) / 2
            if vgap < 0.6 * h and (hov > 0 or abs(ca - cb) < 0.3 * max(a[2] - a[0], b[2] - b[0])) and max(ha, hb) < 1.8 * h:
                par[f(i)] = f(j)
    groups = {}
    for i in range(n):
        groups.setdefault(f(i), []).append(lines[i])
    out = []
    for ls in groups.values():
        ls = sorted(ls, key=lambda l: l['box'][1])
        out.append({'box': union([l['box'] for l in ls]), 'lines': ls})
    return out


def union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def assign(lines, boxes):
    """Each line's block: the index of the box that holds most of it (at least a third of the line, the box grown by
    half a line height, since the AI's boxes are loose), else -1."""
    out = []
    for l in lines:
        x0, y0, x1, y1 = l['box']
        area = max(1, (x1 - x0) * (y1 - y0)); g = (y1 - y0) // 2
        best, bk = -1, 1 / 3
        for k, (a0, b0, a1, b1) in enumerate(boxes):
            ix = min(x1, a1 + g) - max(x0, a0 - g); iy = min(y1, b1 + g) - max(y0, b0 - g)
            share = max(0, ix) * max(0, iy) / area
            if share > bk:
                best, bk = k, share
        out.append(best)
    return out


def fill_small_holes(m, most):
    """Mask `m` (uint8 0/1) with the holes it encloses filled, those up to `most` px (a letter's inside; a larger
    hole is a balloon or the drawing the marks happen to ring)."""
    inv = np.pad((m == 0).astype(np.uint8), 1, constant_values=1)
    cv2.floodFill(inv, None, (0, 0), 2)
    holes = (inv[1:-1, 1:-1] == 1).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    small = np.zeros(n, bool)
    small[1:] = st[1:, 4] <= most
    return (m > 0).astype(np.uint8) | small[lab].astype(np.uint8)


def quad_frame(q):
    """A line's quadrilateral (RapidOCR: top-left, top-right, bottom-right, bottom-left, 8 numbers) as its middle,
    length, height and angle (degrees, the image's y down: - = rising to the right)."""
    (ax, ay), (bx, by), _, (dx, dy) = [(q[2 * i], q[2 * i + 1]) for i in range(4)]
    ang = float(np.degrees(np.arctan2(by - ay, bx - ax)))
    cx, cy = sum(q[0::2]) / 4, sum(q[1::2]) / 4
    return cx, cy, float(np.hypot(bx - ax, by - ay)), float(np.hypot(dx - ax, dy - ay)), ang


TILTED = 4  # degrees: a line at more than this is levelled for its mask


def extend_quad(gray, q, most=2.0):
    """A guessed line (a quad) stretched along its tilt to where its ink runs out at each end, up to `most` times its
    length on each side: steps of half its height, ink = dark marks (a ruled line along it, dark all across a step,
    is not ink); it stops at the second empty step, a border across it or the page's edge. -> the quad."""
    H, W = gray.shape
    cx, cy, L, h, ang = quad_frame(q)
    a = np.radians(ang)
    d, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    step = max(2.0, h / 2)
    ow, oh = int(L + 2 * most * L) + 2, int(h) + 2
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    M[0, 2] += ow / 2 - cx; M[1, 2] += oh / 2 - cy
    band = cv2.warpAffine(gray, M, (ow, oh), flags=cv2.INTER_LINEAR, borderValue=255) < 110
    # (a row dark across most of the band is a rule along it)
    band[band.mean(axis=1) > 0.6] = False
    inside = cv2.warpAffine(np.full((H, W), 255, np.uint8), M, (ow, oh), flags=cv2.INTER_NEAREST, borderValue=0) > 0

    def reach(sgn):
        t, empty, got = L / 2, 0, L / 2
        while t + step <= L / 2 + most * L:
            x0 = int(ow / 2 + sgn * t) if sgn > 0 else int(ow / 2 - t - step)
            sl = slice(max(0, x0), max(0, x0 + int(step)))
            if not inside[:, sl].any() or not inside[:, sl].all():
                break
            # a panel border across the line (also slanted to it): ink in every row of the step; letters leave
            # rows empty above or below them. The line ends there
            if band[:, sl].size and band[:, sl].any(axis=1).mean() >= 0.98:
                break
            if band[:, sl].mean() > 0.02:
                empty, got = 0, t + step
            else:
                empty += 1
                if empty >= 2:
                    break
            t += step
        return got

    lo, hi = reach(-1), reach(1)
    c = np.array([cx, cy]) + d * (hi - lo) / 2
    Ln = lo + hi
    pts = [c - d * Ln / 2 - n * h / 2, c + d * Ln / 2 - n * h / 2, c + d * Ln / 2 + n * h / 2, c - d * Ln / 2 + n * h / 2]
    return [int(round(v)) for p in pts for v in p]


def letter_mask(gray, boxes, loose=False, quads=None):
    """The letters inside these line boxes (page px), as a page-size uint8 mask (255): strokes darker (or, on a dark
    ground, also lighter) than the local background (a closing as large as half a line), keeping only letter-like
    pieces: not touching the crop's edge (a balloon outline or a panel line crossing it), not taller than the line,
    not a thin rule. `loose`: big lettering that crosses balloons and borders: every dark piece but straight rules.
    `quads`: the lines' own quadrilaterals (or None each), when the OCR gave them: a tilted line (handwriting at an
    angle) is levelled and masked in its own thin band (its upright box held the notebook's ruled lines, which went
    with it). Grown a little so the anti-aliased rim goes too."""
    H, W = gray.shape
    m = np.zeros((H, W), np.uint8)
    hs = []
    for j, (x0, y0, x1, y1) in enumerate(boxes):
        q = quads[j] if quads and j < len(quads) else None
        fr = quad_frame(q) if q and len(q) == 8 else None
        if fr and abs(fr[4]) > TILTED and fr[3] >= 4:
            cx, cy, lw, lh, ang = fr
            h = max(4, int(round(lh))); hs.append(h)
            p = 0 if loose else int(h * 0.25) + 4
            ow, oh = int(round(lw)) + 2 * p, h + 2 * p
            M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
            M[0, 2] += ow / 2 - cx; M[1, 2] += oh / 2 - cy
            g = cv2.warpAffine(gray, M, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            on_page = cv2.warpAffine(np.full((H, W), 255, np.uint8), M, (ow, oh), flags=cv2.INTER_NEAREST, borderValue=0) > 0
            cm = _line_mask(g, (p, p, ow - p, oh - p), h, loose, page=on_page, tilted=True)
            # back onto the page, in the line's upright box (grown by the margin)
            xs, ys = q[0::2], q[1::2]
            BX0, BY0 = max(0, int(min(xs)) - p), max(0, int(min(ys)) - p)
            BX1, BY1 = min(W, int(max(xs)) + p + 1), min(H, int(max(ys)) + p + 1)
            if BX1 <= BX0 or BY1 <= BY0:
                continue
            Mi = cv2.invertAffineTransform(M)
            Mi[0, 2] -= BX0; Mi[1, 2] -= BY0
            m[BY0:BY1, BX0:BX1] |= cv2.warpAffine(cm, Mi, (BX1 - BX0, BY1 - BY0), flags=cv2.INTER_NEAREST)
            continue
        # (a column, a letter a line: its letters are as tall as it is wide; its height took the face's hair and eyes
        # beside Fire Punch p007's AAAAAAH column for letters)
        h = max(4, (x1 - x0) if (y1 - y0) > 1.8 * (x1 - x0) else (y1 - y0)); hs.append(h)
        p = 0 if loose else int(h * 0.25) + 4
        X0, Y0, X1, Y1 = max(0, x0 - p), max(0, y0 - p), min(W, x1 + p), min(H, y1 + p)
        g = gray[Y0:Y1, X0:X1]
        if g.size == 0:
            continue
        # a line at the page's edge: its crop padded past the page (marked off it), so a letter the page cuts is
        # seen cut by the page and not by the crop
        pl, pt, pr, pb = (X0 - (x0 - p)), (Y0 - (y0 - p)), ((x1 + p) - X1), ((y1 + p) - Y1)
        if pl or pt or pr or pb:
            gp = cv2.copyMakeBorder(g, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
            on_page = np.zeros(gp.shape, bool); on_page[pt:pt + g.shape[0], pl:pl + g.shape[1]] = True
            cm = _line_mask(gp, (x0 - X0 + pl, y0 - Y0 + pt, x1 - X0 + pl, y1 - Y0 + pt), h, loose, page=on_page)
            m[Y0:Y1, X0:X1] |= cm[pt:pt + g.shape[0], pl:pl + g.shape[1]]
        else:
            m[Y0:Y1, X0:X1] |= _line_mask(g, (x0 - X0, y0 - Y0, x1 - X0, y1 - Y0), h, loose)
    if hs and m.any():
        d = max(3, int(sorted(hs)[len(hs) // 2] * 0.12))
        x, y, w, h = cv2.boundingRect(m)
        y0, y1, x0, x1 = max(0, y - d), min(H, y + h + d), max(0, x - d), min(W, x + w + d)
        m[y0:y1, x0:x1] = cv2.dilate(m[y0:y1, x0:x1], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1)))
    return m


def _letters(sel, h, dust=0, rules=True, page=None, salvage=None):
    """The letter-like pieces of a line's marks `sel` (its crop): not touching the crop's edge (unless where the page
    ends: `page` = the crop's pixels on the page, a letter cut by the page's edge is still a letter), not taller than
    the line, not a thin rule, not smaller than `dust` px. uint8 0/1."""
    # a rule along the line (a notebook's ruled line the letters sit on) is no letter, and it joined every letter
    # into one piece that reached the crop's edge and was left whole: out before the pieces are told apart
    # (dark rules only: white outlines meeting between two lines on a black panel run along them too)
    along = None
    if rules:
        # (a few degrees either way: the notebook's lines need not run quite along the writing)
        L = max(15, 3 * h)
        along = np.zeros_like(sel)
        for deg in (-6, -3, 0, 3, 6):
            t = np.radians(deg); dy = int(round(np.tan(t) * L / 2))
            k = np.zeros((2 * abs(dy) + 1, L), np.uint8)
            cv2.line(k, (0, abs(dy) - dy), (L - 1, abs(dy) + dy), 1, 1)
            along |= cv2.morphologyEx(sel, cv2.MORPH_OPEN, k)
    if along is not None and along.any():
        sel = sel & (1 - cv2.dilate(along, np.ones((3, 1), np.uint8)))
    nl, lab, st, _ = cv2.connectedComponentsWithStats(sel, 8)
    keep = np.zeros(nl, bool)
    hh, ww = sel.shape
    off = None
    if page is not None and not page.all():
        off = cv2.dilate((page == 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    dropped = []
    for i in range(1, nl):
        x, y, w, hc, a = st[i]
        if (x == 0 or y == 0 or x + w >= ww or y + hc >= hh or hc > 1.25 * h) and a >= dust:
            dropped.append(i)
        if x == 0 or y == 0 or x + w >= ww or y + hc >= hh:
            # (where it reaches the crop's edge, the page ended: the letter goes on past the page)
            edge = np.zeros((hh, ww), bool); edge[0, :] = edge[-1, :] = True; edge[:, 0] = edge[:, -1] = True
            at = (lab == i) & edge
            # (a letter's size: a stroke of the drawing reaching the page's edge is longer)
            if off is None or not off[at].all() or w > 1.2 * h:
                continue
        if hc > 1.25 * h or (min(w, hc) <= 4 and max(w, hc) > 18) or a < dust:
            continue
        if rules and hc <= 0.2 * h and w >= 1.2 * h:
            continue  # long and flat along the line: a piece of a ruled line, not a letter (a dash is shorter)
        if salvage is not None and (x < salvage[0] - 1 or x + w > salvage[2]):
            continue  # past the line's own ends: the drawing it runs into (a pen's tube cut up by the rules)
        keep[i] = True
    if salvage is not None and keep.any():
        # small bits past the first and last real letters are the drawing the line runs into (a pen's tube and its
        # shading cut up by the rules); a dot or a dash between letters stays
        big = [i for i in range(1, nl) if keep[i] and st[i, 4] >= (0.25 * h) ** 2]
        if big:
            lo = min(st[i, 0] for i in big) - 0.3 * h
            hi = max(st[i, 0] + st[i, 2] for i in big) + 0.3 * h
            for i in range(1, nl):
                if keep[i] and st[i, 4] < (0.25 * h) ** 2 and not (lo <= st[i, 0] + st[i, 2] / 2 <= hi):
                    keep[i] = False
    out = keep[lab].astype(np.uint8)
    if salvage is not None and dropped:
        # a letter joined to the drawing beside it by a thin touch (the last letter a pen is still writing, the
        # pen's tip on it): the piece thinned a little comes apart, and a letter-sized part within the line is the
        # letter (grown back within the piece); the rest stays
        bx0, by0, bx1, by1 = salvage
        k3 = np.ones((3, 3), np.uint8)
        # (where the line's own letters are: a part beside them on their band is the next letter, a blob under the
        # line is the drawing's shading)
        ys_, xs_ = np.nonzero(out)
        if not len(ys_):
            return out
        band0, band1 = np.percentile(ys_, 10), np.percentile(ys_, 90)
        for i in dropped:
            if keep[i]:
                continue
            piece = (lab == i).astype(np.uint8)
            thin = cv2.erode(piece, k3, iterations=2)
            m_, l_, s_, _ = cv2.connectedComponentsWithStats(thin, connectivity=8)
            for j in range(1, m_):
                x, y, w, hc, a = s_[j]
                cy_ = y + hc / 2
                near = np.abs(xs_ - (x + w / 2)).min() <= 1.5 * h
                # (inside the line's ends: a part the line's end cuts goes on into the drawing, a pen's tube)
                if (x > bx0 + 1 and x + w < bx1 - 1 and band0 - 0.1 * h <= cy_ <= band1 + 0.1 * h and near
                        and hc <= 1.25 * h and w <= 1.5 * h and a >= max(dust, 6)):
                    grown = cv2.dilate((l_ == j).astype(np.uint8), k3, iterations=3) & piece
                    clip = np.zeros_like(grown); clip[max(0, y - 3):y + hc + 3, max(0, x - 3):x + w + 3] = 1
                    out |= grown & clip  # (its own extent: not on along the drawing it touched)
    return out


def _line_mask(g, box, h, loose, page=None, tilted=False):
    """One line's letters in its crop `g` (the line at `box` inside it, crop px; `h` its height): uint8 255 mask."""
    bx0, by0, bx1, by1 = box
    k = max(5, int(h * 0.45)) | 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    ddiff = cv2.morphologyEx(g, cv2.MORPH_CLOSE, ker).astype(int) - g
    ldiff = g.astype(int) - cv2.morphologyEx(g, cv2.MORPH_OPEN, ker)
    dark, light = ddiff > 30, ldiff > 30
    on_light = np.median(g) > 110
    # the ground right around the line (the crop's band outside its box): black there is white lettering on a
    # black panel, whose letters are the light marks only (the black between them, taken as dark marks too,
    # joined the line into one piece that was left whole: Death Note's "DEATH!")
    # (a side of it: a line in a column of white-outlined lines has its neighbours' white letters above and below)
    # (on the page only: past its edge the crop repeats the edge, a panel's border there)
    # (the half of each side next to the line: black right up to the letters, not a light box's margin with a black
    # panel beyond it)
    pg_ = page if page is not None else np.ones(g.shape, bool)
    ht, hb, hl, hr = by0 // 2, (g.shape[0] - by1) // 2, bx0 // 2, (g.shape[1] - bx1) // 2
    sides = [(g[by0 - ht:by0, :], pg_[by0 - ht:by0, :]), (g[by1:by1 + hb, :], pg_[by1:by1 + hb, :]),
             (g[by0:by1, bx0 - hl:bx0], pg_[by0:by1, bx0 - hl:bx0]), (g[by0:by1, bx1:bx1 + hr], pg_[by0:by1, bx1:bx1 + hr])]
    # a side of solid black (a panel's black ground: median black, most of it dark), not a dark drawing beside a
    # balloon (textured, a few greys up); or the whole ring dark
    solid = any(o.any() and np.median(x[o]) < 12 and (x[o] < 60).mean() >= 0.7 for x, o in sides)
    # (a side of plain light ground, with no dark at all, is the ground the letters sit on: a grey caption box
    # across a black panel has black at its ends, but the letters are dark on the grey)
    plain = any(o.any() and np.median(x[o]) > 120 and (x[o] < 60).mean() < 0.03 for x, o in sides)
    # and light letters (or their outlines) on black are near white: a mid-grey box holds none
    bright = (g[by0:by1, bx0:bx1] > 215).mean() >= 0.15
    solid = solid and bright and not plain
    ring = np.ones(g.shape, bool); ring[by0:by1, bx0:bx1] = False
    on_black = solid or (ring.any() and np.median(g[ring & pg_]) < 60)
    sel = (light if on_black else dark if on_light else (dark | light)).astype(np.uint8)
    if on_black:
        # on black, all that is light in the line is its lettering: also where two letters' white outlines meet,
        # wider than a stroke (left as white specks); within the line only (white-outlined letters touch the light
        # drawing beside them, a face's hair)
        sel |= (g > 215).astype(np.uint8)
        q = max(2, int(h * 0.12))
        only = np.zeros_like(sel); only[max(0, by0 - q):by1 + q, max(0, bx0 - q):bx1 + q] = 1
        sel &= only
    # a blurry or upscaled scan leaves a soft halo around each letter, fainter than the core: it goes too (a fill
    # left it as a ghost), but only right beside the letters, so the box's own gradient stays
    # faint only: a solid dark area beside a letter (a box's shaded corner, the art) is not its halo
    halo = ((ldiff > 10) & (ldiff <= 30)) if on_black else ((ddiff > 10) & (ddiff <= 30)) if on_light else (((ddiff > 10) & (ddiff <= 30)) | ((ldiff > 10) & (ldiff <= 30)))
    r = max(2, int(h * 0.15))
    near = cv2.dilate(sel, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    soft = (halo & (near > 0)).astype(np.uint8)
    if loose:
        # a rule is long and thin: a thick stroke (a big letter's stem) survives a 9x9 opening, a border doesn't
        rules = cv2.morphologyEx(sel, cv2.MORPH_OPEN, np.ones((1, 61), np.uint8)) | cv2.morphologyEx(sel, cv2.MORPH_OPEN, np.ones((61, 1), np.uint8))
        rules &= 1 - cv2.morphologyEx(sel, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        return ((sel > 0) & (rules == 0)).astype(np.uint8) * 255
    # (ruled lines: handwriting at an angle on a notebook; on level lines it split the drawing into letter-size bits)
    core = _letters(sel, h, rules=tilted and not on_black, page=page, salvage=(bx0, by0, bx1, by1) if tilted else None)
    if not core.any() and not on_black and not on_light:
        # dark and light marks together joined the letters with their ground into one piece (black letters outlined
        # in white on a screentone: the second FLIP of Death Note p001): each kind alone, without the tone's dots,
        # and the one that finds the most letter
        alts = [_letters(x.astype(np.uint8), h, dust=max(6, int((0.07 * h) ** 2)), rules=tilted, page=page) for x in (dark, light)]
        core = max(alts, key=lambda c: int(c.sum()))
    # outlined letters (a light or coloured fill inside a dark outline: SBR's yellow shouts): the fill the
    # strokes enclose is the letter too (left, the fill stayed as a ghost of each letter)
    core = fill_small_holes(core, h * h)
    # the halo of the letters kept (not of what was left out: outlines, art)
    near_kept = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return ((core > 0) | ((soft > 0) & (near_kept > 0))).astype(np.uint8) * 255


def prompt_lines(lines, f=1.0):
    """The OCR lines for the AI's reading prompt (boxes scaled by f to the image it sees)."""
    return '\n'.join(f"[{int(l['box'][0] * f)},{int(l['box'][1] * f)},{int(l['box'][2] * f)},{int(l['box'][3] * f)}] {l['text']}" for l in lines)
