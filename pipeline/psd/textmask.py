"""The page's text as the mask model sees it (Capishot's `select.detectText`, on the CPU, seconds a page): every connected
piece of letters it found, kept beside the raw by its mtime, and masks made from them.

The model also marks art and joins art to the letters near it, so nothing here takes a whole group or trusts the
model's `suggested` alone (fit on one page: it drops fragments of a big sign cut by balloons): an item's mask is the
pieces that meet its lines, cut near them; a piece no item meets is said so, for an agent or for detect's sign items.

Capishot answers boxes, not a piece's pixels. A piece is one 8-connected component of the model's mask, so the selection of
all of them at no contour, read back, gives each one's pixels: `labels`, a uint16 picture (0 none, else the piece's id).
A run has its own Capishot, apart from the page's session and its lock."""
import contextlib
import glob
import importlib.util
import json
import os
import re
import time
import zlib

import cv2
import numpy as np

import capi
import hints

try:
    import fcntl
except ImportError:  # (Windows: the server's on Linux, no second run there)
    fcntl = None

V = 3  # (3: Shin3, Capishot 0.13.16's text mask model with its giant mode: masks of the older model are made again)
FILE = 'manga-text-mask-shin3.onnx'
MAX_GROW = 64  # (Capishot's: the most a selection grows)
RUNS = 3  # runs of the model at a time (one page: 12 s alone, 16 s with three, 37 s with six on 14 cores)
DISC_BIG, DISC_ROUND = 25, 0.25  # (within: a disc wider than this is measured by distance, its radius this much over, where dilate's rounded rows reach)


def default_grow(w, h):
    """How far a mask reaches past the letters, Capishot's default (longest side / 180): at 2 px cleaning left smudges, at 10 on an
    1826 px page none."""
    return max(1, min(MAX_GROW, round(max(w, h) / 180)))


def model_file():
    """Where the model is: CAPISHOT_TEXTMASK_MODEL, else the models folder."""
    return os.environ.get('CAPISHOT_TEXTMASK_MODEL') or os.path.join(os.environ.get('PHOTOCRAFT_AI_MODELS') or '', FILE)


def runtime_file():
    """ONNX Runtime for Capishot: PHOTOCRAFT_AI_ONNXRUNTIME, else the library of this Python's onnxruntime (the image has it for detect's
    layout model). None without one."""
    if os.environ.get('PHOTOCRAFT_AI_ONNXRUNTIME'):
        return os.environ['PHOTOCRAFT_AI_ONNXRUNTIME']
    spec = importlib.util.find_spec('onnxruntime')
    if not spec or not spec.origin:
        return None
    got = sorted(glob.glob(os.path.join(os.path.dirname(spec.origin), 'capi', 'libonnxruntime.so*')))
    return got[0] if got else None


def available():
    """Whether the model can run here: its file and ONNX Runtime."""
    return os.path.isfile(model_file()) and bool(runtime_file())


def run_model(image, root):
    """The model on a picture inside `root`, in a Capishot of its own. -> (pieces, labels uint16, device, ms)."""
    # (as plain RGB: an indexed PNG has no room for the alpha the selection is read from)
    img = cv2.imread(image, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'cannot read {image}')
    plain = os.path.join(root, '.capikoma', 'work', f'textmask-in-{os.getpid()}.png')
    os.makedirs(os.path.dirname(plain), exist_ok=True)
    cv2.imwrite(plain, img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    try:
        return run_on(plain, root)
    finally:
        os.remove(plain)


def run_on(image, root):
    """run_model's run, on an RGB picture."""
    with capi.Capi(root, env={'CAPISHOT_TEXTMASK_MODEL': model_file(), 'PHOTOCRAFT_AI_ONNXRUNTIME': runtime_file()}) as c:
        c.call('doc.open', path=image)
        got = c.run('select.detectText')
        pieces = got.get('pieces') or []
        doc = c.call('doc.inspect')
        labels = np.zeros((doc['height'], doc['width']), np.uint16)
        if pieces:
            # (the pieces' pixels: all of them selected, no contour, and that selection as the alpha of a copy of the page)
            c.run('select.textPieces', pieces='all', grow=0)
            c.run('layer.layerMask.revealSelection')
            out = os.path.join(root, '.capikoma', 'work', f'textmask-{os.getpid()}.png')
            os.makedirs(os.path.dirname(out), exist_ok=True)
            try:
                c.call('doc.save', path=out)
                im = cv2.imread(out, cv2.IMREAD_UNCHANGED)
            finally:
                if os.path.exists(out):
                    os.remove(out)
            if im is None or im.ndim < 3 or im.shape[2] < 4:
                raise ValueError('the selection could not be read back')
            labels = labels_of((im[..., 3] > 127).astype(np.uint8), pieces)
    return pieces, labels, got.get('device') or '', got.get('ms')


def labels_of(mask, pieces):
    """Each piece's pixels from the selection of them all: its components, told by box. -> uint16 labels."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    by_box = {(int(st[k, 0]), int(st[k, 1]), int(st[k, 0] + st[k, 2]), int(st[k, 1] + st[k, 3])): k for k in range(1, n)}
    lut = np.zeros(n, np.uint16)
    for p in pieces:
        k = by_box.get(tuple(int(v) for v in p['box']))
        if k is not None:
            lut[k] = int(p['id'])
    return lut[lab]


class Pieces:
    """A page's pieces: `pieces` (id, group, box, area, score, suggested) and their `labels` (uint16, raw px)."""

    def __init__(self, pieces, labels, device='', ms=None):
        self.pieces, self.labels, self.device, self.ms = pieces, labels, device, ms
        self.by_id = {int(p['id']): p for p in pieces}

    def mask(self, ids):
        """The chosen pieces' pixels, bool."""
        lut = np.zeros(max(self.by_id, default=0) + 1, bool)
        for i in ids:
            if int(i) in self.by_id:
                lut[int(i)] = True
        return lut[self.labels]

    def grown(self, ids, grow=None):
        """The chosen pieces with their contour, their holes in, as Capishot's selection: bool."""
        H, W = self.labels.shape
        return grow_mask(self.mask(ids), default_grow(W, H) if grow is None else grow)


def within(m, k):
    """`m` widened by a disc `k` px across, as cv2.dilate with MORPH_ELLIPSE, with no cost for the disc's size: a big sign's disc over a page took seconds a call, a page's
    masks over a minute. Past DISC_BIG the disc's edge is within 2 px of dilate's. -> bool."""
    m8 = m.astype(np.uint8)
    if k <= DISC_BIG:
        return cv2.dilate(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    if not m8.any():
        return np.zeros(m8.shape, bool)
    return cv2.distanceTransform(1 - m8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= k // 2 + DISC_ROUND


def grow_mask(m, grow=0):
    """A bool mask, `grow` px wider, what it closes on all sides filled up to 0.3% of the page (a hole left is a leftover of the
    letter, the worst thing to copy from: Capishot's selection_mask). -> bool."""
    m8 = m.astype(np.uint8)
    if m8.any():
        if grow > 0:
            g = min(int(grow), MAX_GROW)
            m8 = cv2.dilate(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1)))
        cnts, hier = cv2.findContours(m8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        most = 0.003 * m8.size
        for i, cn in enumerate(cnts):
            if hier is not None and hier[0][i][3] >= 0 and cv2.contourArea(cn) <= most:
                cv2.drawContours(m8, [cn], -1, 1, -1)
    return m8 > 0


# ---------------------------------------------------------------- the page's, kept

def cache_paths(root, ch, pg):
    base = os.path.join(root, '.capikoma', 'textmask', ch, pg)
    return base + '.json', base + '.png'


def load(root, ch, pg, raw):
    """The page's pieces if they are of this raw, else None."""
    jp, pp = cache_paths(root, ch, pg)
    try:
        d = json.load(open(jp, encoding='utf-8'))
        if d.get('v') != V or d.get('raw_mtime') != os.path.getmtime(raw):
            return None
        labels = cv2.imread(pp, cv2.IMREAD_UNCHANGED)
    except (OSError, ValueError):
        return None
    if labels is None:
        return None
    return Pieces(d['pieces'], labels, d.get('device') or '', d.get('ms'))


def save(root, ch, pg, raw, got, mtime=None, chown=lambda p: None):
    """Keeps a run's pieces (`mtime`: the raw's when the run began: a raw replaced meanwhile isn't theirs)."""
    jp, pp = cache_paths(root, ch, pg)
    os.makedirs(os.path.dirname(jp), exist_ok=True)
    tmp = f'{pp}.{os.getpid()}.tmp.png'
    cv2.imwrite(tmp, got.labels, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    os.replace(tmp, pp)
    tmp = f'{jp}.{os.getpid()}.tmp'
    json.dump({'v': V, 'raw_mtime': mtime if mtime is not None else os.path.getmtime(raw), 'pieces': got.pieces, 'device': got.device, 'ms': got.ms, 'at': int(time.time())},
              open(tmp, 'w', encoding='utf-8'))
    os.replace(tmp, jp)
    chown(pp); chown(jp)
    return jp, pp


@contextlib.contextmanager
def run_lock(root):
    """At most RUNS of the model at a time in the library, each 1.6 GB at its peak: the first free slot, else the wait for one (by this process's number, so they share out)."""
    fds = []
    for i in range(RUNS):
        try:
            fds.append(os.open(os.path.join(os.path.dirname(root.rstrip('/')), f'.textmask.lock.{i}'), os.O_CREAT | os.O_RDWR, 0o666))
        except OSError:
            pass
    try:
        if fds and fcntl:
            for fd in fds:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    pass
            else:
                fcntl.flock(fds[os.getpid() % len(fds)], fcntl.LOCK_EX)
        yield
    finally:
        for fd in fds:
            os.close(fd)


def of_page(root, ch, pg, raw, log=lambda *a: None, chown=lambda p: None):
    """The page's pieces: kept, or the model run now, apart from the page's lock.
    None when the model can't run here (no file, no runtime, its run failed: said in `log`)."""
    got = load(root, ch, pg, raw)
    if got is not None or not available():
        return got
    with run_lock(root):
        got = load(root, ch, pg, raw)  # (another process's run, while this one waited)
        if got is not None:
            return got
        mtime = os.path.getmtime(raw)
        try:
            pieces, labels, device, ms = run_model(raw, root)
        except (capi.CapiError, OSError, ValueError, TypeError) as e:
            log(f'text mask model: {e}')
            return None
        got = Pieces(pieces, labels, device, ms)
        save(root, ch, pg, raw, got, mtime, chown)
        return got


# ---------------------------------------------------------------- what an item takes

def zone_of(shape, it):
    """Where an item's letters lie: its lines, or quads when tilted, else its text box, bool (raw px)."""
    H, W = shape[:2]
    z = np.zeros((H, W), np.uint8)
    drawn = False
    for q in it.get('quads') or []:
        if len(q) >= 4:
            cv2.fillPoly(z, [np.array(q, np.float32).reshape(-1, 2).astype(np.int32)], 1)
            drawn = True
    for b in it.get('lines') or []:
        z[max(0, int(b[1])):max(0, int(b[3])), max(0, int(b[0])):max(0, int(b[2]))] = 1
        drawn = True
    b = it.get('text_box')
    if not drawn and b:
        z[max(0, int(b[1])):max(0, int(b[3])), max(0, int(b[0])):max(0, int(b[2]))] = 1
    return z > 0


MEET_SHARE = 0.5   # a piece meets an item when this share of its pixels lies in the item's zone...
MEET_PX = 40       # ... and at least this many (a letter's corner counts, an art's edge that grazes the zone doesn't)
CUT_REACH = 0.6    # a piece running on past the zone (art joined to letters) is cut this many letter heights from it


def letter_height(it):
    h = (it.get('hint') or {}).get('letter_height')
    if h:
        return float(h)
    b = it.get('text_box') or [0, 0, 0, 20]
    return max(8.0, float(b[3] - b[1]))


def crop_of(z, k):
    """The box of a page-size bool mask grown by a disc `k` across: (y0, y1, x0, x1), or None when it is empty."""
    ys = np.flatnonzero(z.any(1))
    if not len(ys):
        return None
    xs = np.flatnonzero(z.any(0))
    H, W = z.shape[:2]
    m = k // 2 + 2
    return max(0, ys[0] - m), min(H, ys[-1] + 1 + m), max(0, xs[0] - m), min(W, xs[-1] + 1 + m)


def meets(got, it, reach=None):
    """The pieces an item's letters are made of: most of a piece in its zone (padded by a fifth of a letter), or a piece mostly past it whose
    part in the zone is letters' size. `reach`: a zone of the caller's (bool). -> {id: px in the zone}."""
    lh = letter_height(it)
    z = reach if reach is not None else zone_of(got.labels.shape, it)
    k = max(3, int(0.4 * lh)) | 1
    # (dilated round the zone alone, not the whole page: a page's dilates were 20 s of its review, Fire Punch c007 p177)
    sub = crop_of(z, k)
    if sub is None:
        return {}
    y0, y1, x0, x1 = sub
    pad = cv2.dilate(z[y0:y1, x0:x1].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    ids, counts = np.unique(got.labels[y0:y1, x0:x1][pad], return_counts=True)
    out = {}
    mark = it.get('mark')
    for i, c in zip(ids.tolist(), counts.tolist()):
        p = got.by_id.get(i)
        if not p:
            continue
        # (a caption's icon beside its letters is no letter: the horseshoe of yeo's captions stays)
        if mark and p['box'][0] >= mark[0] - 3 and p['box'][1] >= mark[1] - 3 and p['box'][2] <= mark[2] + 3 and p['box'][3] <= mark[3] + 3:
            continue
        if c >= MEET_PX or c >= MEET_SHARE * p['area']:
            out[i] = c
    return out


def owners(got, items):
    """Whose each piece is, among the items it lies in: the one whose letters are its height (a sign's zone holds the balloon in front of it: "AS I THOUGHT" stays the
    balloon's, HERE's big letters behind it the sign's), the taller of a tie. -> {piece id: item n}."""
    best = {}
    for it in items:
        if not it.get('text_box'):
            continue
        lh = letter_height(it)
        z = zone_of(got.labels.shape, it)
        ids, counts = np.unique(got.labels[z], return_counts=True)
        inside = dict(zip(ids.tolist(), counts.tolist()))
        for i in meets(got, it, z):
            p = got.by_id[i]
            # (first those mostly in its zone: the padding only reaches for a letter's corners)
            fit = (inside.get(i, 0) < 0.5 * p['area'], abs(np.log(max(1.0, p['box'][3] - p['box'][1]) / lh)))
            if i not in best or fit < best[i][0]:
                best[i] = (fit, int(it['n']))
    # (in a balloon's box, a letter's size and sure, no other item's: a line the OCR missed, yeo p016's "IT" over "MIGHT BE…")
    out = {i: n for i, (_, n) in best.items()}
    for it in items:
        if it.get('kind') != 'balloon' or not it.get('text_box'):
            continue
        b, lh = it['text_box'], letter_height(it)
        for p in got.pieces:
            if int(p['id']) not in out and p['score'] >= SIGN_SCORE and p['box'][3] - p['box'][1] <= 1.5 * lh and p['box'][0] >= b[0] and p['box'][1] >= b[1] and p['box'][2] <= b[2] and p['box'][3] <= b[3]:
                out[int(p['id'])] = int(it['n'])
    return out


def item_grow(shape, it):
    """An item's contour: the page's, no wider than a quarter of a letter (a 30 px letter on a 3000 px page: 17 px read as half a letter's room lost to
    Manga LaMa on see-through grounds), 3 px at the least."""
    H, W = shape[:2]
    return int(np.clip(0.25 * letter_height(it), 3, default_grow(W, H)))


def sign_pieces(got, it, owned):
    """A sign's word: its own pieces, the rest of the model's groups they are in and the pieces no item holds next to them, letters' size or less: big letters' fragments
    are small and doubtful (ASTON's AST, past the one line the OCR read as ON). -> ids."""
    lh = letter_height(it)
    n = int(it.get('n', -1))
    z = zone_of(got.labels.shape, it)
    ids = {i for i in meets(got, it, z) if owned is None or owned.get(i) == n}
    groups = {got.by_id[i]['group'] for i in ids}
    free = lambda p: owned is None or owned.get(int(p['id'])) in (None, n)
    ids |= {int(p['id']) for p in got.pieces if p['group'] in groups and free(p) and p['score'] >= SIGN_SCORE and p['box'][3] - p['box'][1] <= 1.5 * lh}
    k = max(3, int(1.5 * lh)) | 1
    while ids:
        near = within(got.mask(ids), k)
        more = {int(p['id']) for p in got.pieces if int(p['id']) not in ids and free(p) and p['score'] >= SIGN_NEAR_SCORE and p['box'][3] - p['box'][1] <= 1.5 * lh
                and near[(p['box'][1] + p['box'][3]) // 2, (p['box'][0] + p['box'][2]) // 2]}
        if not more:
            break
        ids |= more
    return ids


def ink_near(raw, m, lh):
    """Marks of ink a sign's word has beside what the model found (the letters a panel's edge cuts: ASTON's S and T above "ON MA"): dark on a light ground and apart from `m` (a line
    it crosses isn't apart), a letter or smaller and not a speck, on the word's level, each no more than 1.5 letters from it or the marks found before it. -> bool mask of them."""
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw
    dark = (g < 110).astype(np.uint8)
    # (a panel's edge they touch is no part of them)
    run = max(9, int(4 * lh))
    dark &= 1 - (cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, run), np.uint8)) | cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((run, 1), np.uint8)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    if n <= 1 or not m.any():
        return np.zeros(m.shape, bool)
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min() - 3 * lh, xs.max() + 3 * lh, ys.min() - 0.5 * lh, ys.max() + 0.5 * lh
    small = (st[:, cv2.CC_STAT_HEIGHT] <= 1.5 * lh) & (st[:, cv2.CC_STAT_WIDTH] <= 2.5 * lh) & (st[:, cv2.CC_STAT_AREA] >= (0.1 * lh) ** 2) \
        & (st[:, cv2.CC_STAT_LEFT] >= x0) & (st[:, cv2.CC_STAT_LEFT] + st[:, cv2.CC_STAT_WIDTH] <= x1) & (st[:, cv2.CC_STAT_TOP] >= y0) & (st[:, cv2.CC_STAT_TOP] + st[:, cv2.CC_STAT_HEIGHT] <= y1)
    small[np.unique(lab[m])] = False
    small[0] = False
    k = max(3, int(3 * lh)) | 1
    now = m.copy()
    got = np.zeros(n, bool)
    ring_k = np.ones((max(3, int(0.3 * lh)) | 1,) * 2, np.uint8)
    for _ in range(8):
        more = np.zeros(n, bool)
        more[np.unique(lab[within(now, k)])] = True
        more &= small & ~got
        if not more.any():
            break
        for c in np.nonzero(more)[0]:
            x, y, w, h = st[c, :4]
            a, b = max(0, y - 2 * ring_k.shape[0]), max(0, x - 2 * ring_k.shape[0])
            part = (lab[a:y + h + 2 * ring_k.shape[0], b:x + w + 2 * ring_k.shape[0]] == c).astype(np.uint8)
            ring = cv2.dilate(part, ring_k) > 0
            ring &= part == 0
            if float(np.median(g[a:a + part.shape[0], b:b + part.shape[1]][ring])) < 200:
                more[c] = False
        if not more.any():
            break
        got |= more
        now = now | more[lab]
    return got[lab]


def gaps_of(raw, m, lh):
    """What the model left between its pieces of a big word, grey or dark (a letter seen through a balloon, faint): the mask closed by half a letter, only where the page isn't light there."""
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw
    k = max(3, int(0.6 * lh)) | 1
    return (cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0) & ~m & (g < 215)


SOLID_INK = 100     # a sound's letters drawn solid: the raw's ink darker than this...
SOLID_HELD = 0.3    # ... in a mark the model's pieces hold this share of at least (the rest of that letter: THOK's T bar and H's legs, past its pieces)
SOLID_REACH = 0.6   # ... no further than this many letter heights past the item's zone (a letter, never the drawing it touches)


def solid_letters(raw, m, it):
    """A sound's letters drawn solid in ink, whole: each dark mark of the raw that the model's pieces `m` (bool, raw px) hold a good share of, the parts the model
    missed included (Fire Punch p001's THOK: the T's top bar and the H's legs stayed black on the clean beside the new ¡TOC!), within reach of the item. -> bool."""
    if m is None or not m.any():
        return np.zeros(raw.shape[:2], bool)
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw
    n, lab = cv2.connectedComponents((g < SOLID_INK).astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros(m.shape, bool)
    held = np.bincount(lab[m], minlength=n)
    size = np.bincount(lab.ravel(), minlength=n)
    ok = (held >= SOLID_HELD * size) & (held >= MEET_PX)
    ok[0] = False
    k = max(3, int(2 * SOLID_REACH * letter_height(it))) | 1
    near = within(zone_of(m.shape, it) | m, k)
    # (a mark reaching past the item's reach is the drawing the letters touch: none of it)
    ok[np.unique(lab[~near])] = False
    return ok[lab]


WORD_STROKE = 0.04   # solid_word: a letter's stroke at least this share of the letter height across (half of it: its core)...
WORD_SEEK = 1.5      # ... looked for this many letter heights above and below the item's box, twice that beside it (a big sound's box misses parts: detect read THOK's OK)
WORD_GAP = 0.3       # ... a letter this far from the next at most (a radius)
WORD_RING = 0.94     # ... in its light halo: this share of its ring light (Fire Punch's THOK, BLAM and R 0.96-0.99; hair 0.81-0.92, the drawing's dark beside THOK's K 0.67)
WORD_RIM = (5, 11)   # ... that ring, between discs this many px across round the letter (2 to 5 px from it)
WORD_TIPS = 0.25     # ... its thin tips and spikes taken this far from the strokes
WORD_HALO = 0.025    # ... and its light halo, this share of the letter height (3 px at least)
WORD_LEAST = 60      # letter height from which a sound is a big one, drawn in strokes the hatching around can't be


def solid_word(raw, it):
    """A big sound's whole word drawn in solid ink over the drawing, as Manga LaMa's mask (code only, no model): the
    strokes too thick to be hatching (WORD_STROKE) that meet its box, each letter whole (its spikes and tips too), and
    its halo. Fire Punch p001's THOK, black over hatching: `from: letters` found only the O's light counter (the
    letters read as a dark ground), and Manga LaMa on a few pieces left blobs. -> bool (raw px) or None (no such
    strokes: a light or thin lettering, the other paths')."""
    lh = letter_height(it)
    b = it.get('text_box')
    if not b or lh < WORD_LEAST:
        return None
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw
    H, W = g.shape[:2]
    pad = int(WORD_SEEK * lh)
    x0, y0, x1, y1 = max(0, int(b[0]) - 2 * pad), max(0, int(b[1]) - pad), min(W, int(b[2]) + 2 * pad), min(H, int(b[3]) + pad)
    dark = np.zeros((H, W), np.uint8)
    dark[y0:y1, x0:x1] = g[y0:y1, x0:x1] < SOLID_INK
    r = max(4, int(round(WORD_STROKE * lh / 2)))
    disc = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    core = cv2.morphologyEx(dark, cv2.MORPH_OPEN, disc(r))
    n, lab = cv2.connectedComponents(core, connectivity=8)
    if n <= 1:
        return None
    bx = np.zeros((H, W), bool)
    bx[int(b[1]):int(b[3]), int(b[0]):int(b[2])] = True
    ids = [i for i in np.unique(lab[bx & (core > 0)]) if i]
    # (a letter is as tall as a good share of the word's letters: a blot of shadow in the box is not)
    st = cv2.connectedComponentsWithStats(core, connectivity=8)[2]
    gap = 2 * int(WORD_GAP * lh) + 1
    hal = 2 * max(3, int(round(WORD_HALO * lh))) + 1

    def haloed(i):
        # (a letter in its own light halo: a thick stroke of the drawing, hair or a shadow, has lines or tone round it; measured
        # past its antialiased edge)
        me = lab == i
        ring = within(me, WORD_RIM[1]) & ~within(me, WORD_RIM[0]) & ~(dark > 0)
        return ring.any() and float((g[ring] >= 200).mean()) >= WORD_RING
    tall = [i for i in ids if st[i][3] >= 0.3 * lh and haloed(i)]
    if not tall:
        return None
    word = np.isin(lab, tall)
    top = max(st[i][3] for i in tall)
    # (the word's other letters, one beside the next, past a box that holds part of it (detect read THOK's OK), each
    # as tall and in its own light halo: a thick stroke of the drawing has hatching round it)
    for _ in range(8):
        near = within(word, gap)
        more = []
        for i in np.unique(lab[near & (core > 0) & ~word]):
            if not i or st[i][3] < 0.5 * top:
                continue
            if haloed(i):
                more.append(i)
        if not more:
            break
        word = word | np.isin(lab, more)
    # (its spikes and tips, thinner than the strokes: the thin ink joined to the letters, near them)
    rs = max(2, int(round(0.012 * lh)))
    thin = cv2.morphologyEx(dark, cv2.MORPH_OPEN, disc(rs))
    n2, lab2 = cv2.connectedComponents(thin, connectivity=8)
    tips = np.isin(lab2, [i for i in np.unique(lab2[word]) if i]) & within(word, int(WORD_TIPS * lh) | 1)
    word = word | tips
    word = word | (within(word, int(0.06 * lh) | 1) & (dark > 0))
    return within(word, 2 * max(3, int(round(WORD_HALO * lh))) + 1)


MORPH_MOST = 31  # px: a round kernel wider than this is applied on the mask shrunk to it (an elliptic 801 px dilate on a
# sound's crop took 15 s: Fire Punch c007 p187's block 0, 4 min, 3 minutes of them in sound_fit)


def round_morph(mask, op, diam):
    """`mask` (bool) dilated (op 'dilate') or closed ('close') by a disc `diam` px across, on the mask shrunk so the disc is
    at most MORPH_MOST px when it is wider (to a few px of the full-size answer, far under the letter heights it is for). -> bool."""
    diam = max(1, int(diam)) | 1
    m8 = mask.astype(np.uint8)
    f = diam / MORPH_MOST
    if f <= 1.5:
        el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diam, diam))
        return (cv2.dilate(m8, el) if op == 'dilate' else cv2.morphologyEx(m8, cv2.MORPH_CLOSE, el)) > 0
    h, w = m8.shape
    sm = cv2.resize(m8 * 255, (max(1, int(round(w / f))), max(1, int(round(h / f)))), interpolation=cv2.INTER_AREA) > 0
    d = max(1, int(round(diam / f))) | 1
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    sm8 = sm.astype(np.uint8)
    out = cv2.dilate(sm8, el) if op == 'dilate' else cv2.morphologyEx(sm8, cv2.MORPH_CLOSE, el)
    big = cv2.resize(out, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    # (a close keeps what was there: shrinking never takes a letter's own px away)
    return big | mask.astype(bool)


def item_mask(got, it, owned=None, grow=None, raw=None):
    """An item's mask from its pieces (meets; of those `owned` by others, none) with its contour: bool (raw px), or None when no piece meets it. Any part past its letters
    is cut (art the model joined to them); a sign's whole word stays (sign_pieces); a sound's letters drawn solid are taken whole from the `raw` (solid_letters)."""
    if it.get('sign'):
        ids = sign_pieces(got, it, owned)
        if not ids:
            return None
        return grow_mask(got.mask(ids), item_grow(got.labels.shape, it) if grow is None else grow)
    z = zone_of(got.labels.shape, it)
    ids = [i for i in meets(got, it, z) if owned is None or owned.get(i) == int(it.get('n', -1))]
    # (a line the OCR missed: owners)
    lines = [i for i, n in (owned or {}).items() if n == int(it.get('n', -1)) and i not in ids]
    if not ids and not lines:
        return None
    lh = letter_height(it)
    k = max(3, int(2 * CUT_REACH * lh)) | 1
    near = np.zeros(z.shape, bool)
    sub = crop_of(z, k)
    if sub is not None:
        y0, y1, x0, x1 = sub
        near[y0:y1, x0:x1] = round_morph(z[y0:y1, x0:x1], 'dilate', k)
    m = (got.mask(ids) & near) | got.mask(lines)
    if raw is not None and it.get('sfx') and raw.shape[:2] == m.shape:
        m = m | solid_letters(raw, m, it)
        word = solid_word(raw, it)
        if word is not None:
            # (a big sound drawn solid: its whole word with its halo, the model's pieces of it and what they missed)
            return grow_mask(m | word, 0)
    return grow_mask(m, item_grow(got.labels.shape, it) if grow is None else grow)


def listing(got, items=()):
    """The pieces for an agent: id, group, box, area, score, suggested and the item whose letters they are."""
    of = owners(got, items)
    return [{'id': int(p['id']), 'group': int(p['group']), 'box': [int(v) for v in p['box']], 'area': int(p['area']), 'score': round(float(p['score']), 3),
             'suggested': bool(p['suggested']), **({'item': of[int(p['id'])]} if int(p['id']) in of else {})} for p in got.pieces]


# ---------------------------------------------------------------- the clean, read by the same model

LEFT_SCORE, LEFT_AREA = 0.66, 60  # a clean's piece counted: the model's own floor for art, and at least a mark's size
LEFT_ON_RAW = 0.5   # ... with this share of it where the raw's letters were (a letter left, not the drawing it marks everywhere)
LEFT_MOST = 0.5     # ... an item with more of its letters than this still there isn't "left": no clean at all there (a printed screen a person kept), which review says apart
LEFT_GONE = 0.2     # ... unless a piece of it is gone: under this share of it read on the clean


def clean_key(img):
    """What a clean's reading is kept by."""
    # (in steps of 8: the clean the server saved and the one a job renders differ by an antialias, and the reading
    # made ahead after a clean, prefetched, was never found)
    return zlib.crc32((cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA) >> 3).tobytes()) ^ (img.shape[0] << 12) ^ img.shape[1]


def of_clean(root, ch, pg, clean, size, log=lambda *a: None, chown=lambda p: None):
    """The model's pieces on a page's clean at the raw's `size` (w, h), kept while that clean is the same. None where it can't run."""
    if not available():
        return None
    base = os.path.join(root, '.capikoma', 'textmask', 'clean', ch, pg)
    jp, pp = base + '.json', base + '.png'
    img = clean if (clean.shape[1], clean.shape[0]) == tuple(size) else cv2.resize(clean, tuple(size), interpolation=cv2.INTER_AREA)
    key = clean_key(img)
    try:
        d = json.load(open(jp, encoding='utf-8'))
        labels = cv2.imread(pp, cv2.IMREAD_UNCHANGED) if d.get('key') == key and d.get('v') == V else None
        if labels is not None:
            return Pieces(d['pieces'], labels, d.get('device') or '', d.get('ms'))
    except (OSError, ValueError):
        pass
    os.makedirs(os.path.dirname(jp), exist_ok=True)
    tmp = os.path.join(root, '.capikoma', 'work', f'textmask-clean-{os.getpid()}.png')
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    try:
        cv2.imwrite(tmp, img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        with run_lock(root):
            pieces, labels, device, ms = run_model(tmp, root)
    except (capi.CapiError, OSError, ValueError, TypeError) as e:
        log(f'text mask model: {e}')
        return None
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    cv2.imwrite(pp, labels, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    tj = f'{jp}.{os.getpid()}.tmp'
    json.dump({'v': V, 'key': key, 'pieces': pieces, 'device': device, 'ms': ms}, open(tj, 'w', encoding='utf-8'))
    os.replace(tj, jp)
    chown(pp); chown(jp)
    return Pieces(pieces, labels, device, ms)


def left_on_clean(raw_got, clean_got, it, owned):
    """An item's letters still on its clean: the clean's pieces lying on the raw's pieces that are this item's. -> bool mask (raw px), False where none or where most of its letters
    are there (LEFT_MOST)."""
    ids = [i for i, n in owned.items() if n == int(it['n'])]
    if not ids or not clean_got.pieces:
        return None
    mine = raw_got.mask(ids)
    on = np.bincount(clean_got.labels[mine].ravel(), minlength=max(clean_got.by_id, default=0) + 1)
    # (in its lines: art the model marks on the raw and on the clean alike, beside them, stays what it was)
    zone = None if it.get('sign') else zone_of(raw_got.labels.shape, it)
    inz = np.bincount(clean_got.labels[zone].ravel(), minlength=len(on)) if zone is not None else on
    keep = [p['id'] for p in clean_got.pieces if p['score'] >= LEFT_SCORE and p['area'] >= LEFT_AREA and on[int(p['id'])] >= LEFT_ON_RAW * p['area'] and inz[int(p['id'])] >= LEFT_ON_RAW * p['area']]
    if not keep:
        return None
    m = clean_got.mask(keep)
    # (most of them there and none gone: no clean at all; one piece gone is a clean that stopped short, c6 p018's "......EH?" with only its dots taken)
    if (m & mine).sum() > LEFT_MOST * max(1, int(mine.sum())) and not any_gone(raw_got, clean_got, ids):
        return None
    return m


def any_gone(raw_got, clean_got, ids):
    """Whether a piece of the raw's (`ids`) a mark's size at least has left the clean: the model reads almost nothing of the clean where it lay."""
    for i in ids:
        p = raw_got.by_id.get(int(i))
        if p and p['area'] >= LEFT_AREA:
            x0, y0, x1, y1 = [int(v) for v in p['box']]
            mine = raw_got.labels[y0:y1, x0:x1] == int(i)
            if (clean_got.labels[y0:y1, x0:x1][mine] > 0).mean() < LEFT_GONE:
                return True
    return False


UNHELD_SCORE = 0.8  # letters no item holds, left_unheld: the model this sure of them on the clean...
UNHELD_ROW = 4      # ... this many letters in a row (a drawing's marks are one or two)
UNHELD_ALIKE = 0.25  # ... their heights and baselines this close, of a letter's
UNHELD_BEST = (0.5, 1.6)  # ... each this many of the page's letters tall


def left_unheld(raw_got, clean_got, items, owned, lh, raw):
    """Letters of the raw that no item holds and that are still there on the clean: nobody will clean or letter them, the English of a balloon detect never saw. The model's pieces may be whole words, so its
    letters are read on the raw (`raw`, BGR). -> [box of each row]. `items`: all that stand there, an agent's rejected and what stays as drawn too: not those."""
    free = [p for p in raw_got.pieces if int(p['id']) not in owned]
    if not free or not clean_got.pieces or not lh:
        return []
    held = [it['text_box'] for it in items if it.get('text_box')]
    mask = raw_got.mask([p['id'] for p in free])
    on = np.bincount(clean_got.labels[mask].ravel(), minlength=max(clean_got.by_id, default=0) + 1)
    letters = []
    for p in clean_got.pieces:
        b, h = [int(v) for v in p['box']], p['box'][3] - p['box'][1]
        if p['score'] >= UNHELD_SCORE and p['area'] >= LEFT_AREA and on[int(p['id'])] >= LEFT_ON_RAW * p['area'] and UNHELD_BEST[0] * lh <= h <= UNHELD_BEST[1] * lh and \
                not any(b[0] >= t[0] - 3 and b[1] >= t[1] - 3 and b[2] <= t[2] + 3 and b[3] <= t[3] + 3 for t in held):
            c = raw[b[1]:b[3], b[0]:b[2]].astype(np.int16)
            if min(c.shape[:2]) >= 5:
                letters += [[b[0] + x, b[1] + y, b[0] + x + w, b[1] + y + hh] for x, y, w, hh in hints.line_letters(c).tolist()]
    return rows_of(letters)


def rows_of(boxes):
    """Boxes standing in a row as letters do, alike in height and on one baseline, at least UNHELD_ROW of them (a drawing's marks, hair's lights, are of all heights). -> [box of each row]."""
    out, used = [], set()
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][0])
    for i in order:
        if i in used:
            continue
        row, h = [boxes[i]], boxes[i][3] - boxes[i][1]
        for j in order:
            o, r = boxes[j], row[-1]
            if j != i and j not in used and o[0] >= r[0] and o[0] - r[2] <= 1.5 * h and abs(o[3] - r[3]) <= UNHELD_ALIKE * h and abs((o[3] - o[1]) - h) <= UNHELD_ALIKE * h:
                row.append(o)
        if len(row) >= UNHELD_ROW:
            used.update(k for k in order if boxes[k] in row)
            out.append([min(x[0] for x in row), min(x[1] for x in row), max(x[2] for x in row), max(x[3] for x in row)])
    return out


# ---------------------------------------------------------------- signs

SIGN_LINE = 2.0   # a line this many times taller than its item's others is no line of it: a sign's word behind its balloon (yeo p001's HERE read into "AS I THOUGHT…")
SIGN_BIG = 2.0    # pieces this many times the page's letters are a big drawn word's...
SIGN_SCORE = 0.8  # ... this sure of them...
SIGN_FILL = 0.15  # ... and filling this share of their box at least (a balloon's stick, a long line: thin in a tall box)
SIGN_NEAR_SCORE = 0.66  # (a piece beside a sign's word this sure of itself is the word's: the model's own floor for art)


def page_letters(items):
    """The page's letter height: the median of the sure items' lines, or None."""
    hs = sorted(b[3] - b[1] for it in items if it.get('sure') is not False for b in it.get('lines') or [])
    return float(hs[len(hs) // 2]) if hs else None


def big_found(items, lh):
    """The big drawn words detection found, doubting them, in letters: what a sign's next word lies beside (a printed page's headword read into a balloon has none: Death Note's dictionary). -> boxes."""
    return [it['text_box'] for it in items if it.get('text_box') and it.get('sure') is False and letter_height(it) >= SIGN_BIG * lh
            and not re.search(r'[\u3040-\u30ff\u4e00-\u9fff]', str(it.get('text') or ''))]


def beside(box, boxes, reach):
    return any(box[0] < b[2] + reach and box[2] > b[0] - reach and box[1] < b[3] + reach and box[3] > b[1] - reach for b in boxes)


def split_big_lines(items):
    """Lines far taller than the other lines of their balloon, beside a big word found, out on an item of their own, a sign's: `sign`. -> the items, the new ones after them."""
    out, new = [], []
    lh = page_letters(items) or 0
    found = big_found(items, lh) if lh else []
    for it in items:
        ls, qs = it.get('lines') or [], it.get('quads') or []
        words = str(it.get('text') or '').split('\n')
        # (in a balloon: a printed page on the art has its own big headwords, Death Note's dictionary)
        if len(ls) >= 2 and it.get('kind') == 'balloon':
            hs = [b[3] - b[1] for b in ls]
            big = [i for i, h in enumerate(hs) if h >= SIGN_LINE * float(np.median([x for j, x in enumerate(hs) if j != i])) and beside(ls[i], found, 3 * h)]
            if big and len(big) < len(ls):
                keep = [i for i in range(len(ls)) if i not in big]
                at = lambda seq, ks: [seq[i] for i in ks] if len(seq) == len(ls) else []
                box_of = lambda bs: [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]
                rest = dict(it, lines=at(ls, keep), quads=at(qs, keep), text='\n'.join(at(words, keep)) or it.get('text'), text_box=box_of(at(ls, keep)))
                rest['hint'] = dict(it.get('hint') or {}, letter_height=float(np.median([hs[i] for i in keep])))
                out.append(rest)
                for i in big:
                    new.append(sign_item(it, ls[i], at(qs, [i]), words[i] if len(words) == len(ls) else ''))
                continue
        out.append(it)
    return out + new


def sign_item(like, box, quads, text):
    """An item for a sign's word: on the art, sure of being lettering, `sign`; its look measured when it is lettered."""
    box = [float(v) for v in box]
    return {**{k: like[k] for k in ('panel',) if k in like}, 'kind': 'on_art', 'sure': True, 'sign': True, 'box': box, 'text_box': box, 'lines': [box], 'quads': quads,
            'text': text, 'hint': {'letter_height': float(box[3] - box[1])}}


def big_words(got, items):
    """A big drawn word's letters no item holds (a sign's word detection missed: big letters cut by a balloon are small doubtful pieces): pieces SIGN_BIG times
    the page's letters, sure and solid, with the pieces near them. -> [box] of such words."""
    # (a page with no ordinary lettering to measure, only drawn words: a letter about 1.2 % of the page's height, a
    # comic's usual; Fire Punch c003 p107's BL was never proposed)
    lh = page_letters(items) or 0.012 * got.labels.shape[0]
    if not lh:
        return []
    taken = owners(got, [dict(it, n=i) for i, it in enumerate(items) if it.get('text_box')])
    held = [it['box'] for it in items if it.get('box')]
    area = lambda b: max(1, (b[2] - b[0]) * (b[3] - b[1]))
    sure_word = lambda p: p['score'] >= 0.9 and max(p['box'][2] - p['box'][0], p['box'][3] - p['box'][1]) >= 2 * min(p['box'][2] - p['box'][0], p['box'][3] - p['box'][1]) \
        and p['box'][3] - p['box'][1] >= 2 * SIGN_BIG * lh
    # (a sure long word far bigger than the text of the item it was given to isn't that item's: Fire Punch c003 p106's
    # SPLOOTCH went to the little balloon beside it)
    mine = lambda p: int(p['id']) in taken and not (sure_word(p) and area(p['box']) > 3 * area(items[taken[int(p['id'])]].get('text_box') or p['box']))
    free = [p for p in got.pieces if not mine(p) and not any(b[0] <= p['box'][0] and b[1] <= p['box'][1] and b[2] >= p['box'][2] and b[3] >= p['box'][3] for b in held)]
    big = [p for p in free if p['box'][3] - p['box'][1] >= SIGN_BIG * lh and p['score'] >= SIGN_SCORE
           and p['area'] >= SIGN_FILL * (p['box'][2] - p['box'][0]) * (p['box'][3] - p['box'][1])]
    # (only beside a big word detection did find: the sign's next word. Alone it may be a drawn effect in another script, or the gun beside it: SBR p001; text_pieces shows it to an agent)
    words = [it['text_box'] for it in items if it.get('sign')] + big_found(items, lh)
    # (alone too when the model is all but certain of one long drawn word: Fire Punch c003 p106's SPLOOTCH down two
    # panels, one piece of 0.94, never an item)
    # (and a big piece beside such a word is its next letter: p107's L at 0.89 beside its B at 0.94; reached by that
    # word's own letter size, a drawn sound's letters spread as far apart as they are big: p100's P under its Z and A)
    sure = [p['box'] for p in big if sure_word(p)]
    near_sure = lambda q: any(beside(q['box'], [b], 2.5 * (b[3] - b[1])) for b in sure)
    big = [p for p in big if beside(p['box'], words + sure, 3 * lh) or sure_word(p) or (near_sure(p) and p['score'] >= 0.9)]
    if not big:
        return []
    H, W = got.labels.shape
    k = max(3, int(SIGN_BIG * lh)) | 1
    m = cv2.dilate(got.mask([p['id'] for p in big]).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for c in range(1, n):
        # (a piece of the word by any of its pixels in it: a hollow L's box middle is empty, p107's L was left out)
        ps = [p for p in free if (lab[p['box'][1]:p['box'][3], p['box'][0]:p['box'][2]] == c).any()]
        ps = [p for p in ps if p['score'] >= 0.66]
        if ps:
            out.append([min(p['box'][0] for p in ps), min(p['box'][1] for p in ps), max(p['box'][2] for p in ps), max(p['box'][3] for p in ps)])
    return out


UNREAD = '[?]'  # (page.UNREAD)


def sure_letters(items, got, panels=None, gray=None):
    """Detect's doubtful items over letters the mask model is sure of: lettering, never a proposal to leave or reject (Fire Punch p001's huge "THOK" read
    as an unsure "K" and left in the clean, p002's "AAAAAH! OWWWWW!" read as a doubtful balloon and rejected). An item one of whose pieces (not another
    item's) is SIGN_SCORE sure: sure; the word whole, its group's pieces SIGN_NEAR_SCORE sure or more, its text unread (`[?]`) where the reading got a
    part (`read_box`: the reading's, its number kept by it); on the art with letters SIGN_BIG times the page's, a sound (`sfx`); a balloon with no balloon of its own (the layout model's box is the
    panel's white: no balloon_box, it runs to the panel's edges), on the art. A word the reading got whole never grows into a piece many times its size that is
    the drawing's (`gray`: the raw in grey): Hiyoku p012's WOOOSH, one piece with the big drawn ズワ beside it, grew to both, lost its reading and went as drawing.
    `panels`: detect's {id: box}. -> the items (new dicts where changed)."""
    if got is None or not got.pieces:
        return items
    lh = page_letters(items)
    numbered = [dict(it, n=i) for i, it in enumerate(items) if it.get('text_box')]
    taken = owners(got, numbered)
    out = []
    for i, it in enumerate(items):
        if it.get('sure') is not False or not it.get('text_box'):
            out.append(it)
            continue
        mine = [got.by_id[p] for p in meets(got, it) if taken.get(p, i) == i]
        sure = [p for p in mine if p['score'] >= SIGN_SCORE and (not lh or p['box'][3] - p['box'][1] >= 0.5 * lh)]
        if not sure:
            out.append(it)
            continue
        groups = {int(p['group']) for p in sure}
        word = sure + [p for p in got.pieces if int(p['group']) in groups and p not in sure and p['score'] >= SIGN_NEAR_SCORE and taken.get(int(p['id']), i) == i]
        tb = [float(v) for v in it['text_box']]
        if gray is not None and letters_of(it.get('text')) >= 3 and it.get('quads'):
            word = [p for p in word if not (box_area(p['box']) > WORD_GROWN_MOST * box_area(tb) and drawn(got, p, gray))]
        wb = [min([p['box'][0] for p in word] + [tb[0]]), min([p['box'][1] for p in word] + [tb[1]]),
              max([p['box'][2] for p in word] + [tb[2]]), max([p['box'][3] for p in word] + [tb[3]])]
        wb = [float(v) for v in wb]
        new = dict(it, sure=True)
        area = lambda b: max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        if area(wb) > 1.3 * area(tb):
            # (the reading got a part of the word: the word's box, its letters to read on the raw)
            bx = it.get('box') or tb
            new.update(text_box=wb, lines=[wb], quads=[], text=UNREAD, read_box=tb, box=[min(bx[0], wb[0]), min(bx[1], wb[1]), max(bx[2], wb[2]), max(bx[3], wb[3])],
                       hint={**{k: v for k, v in (it.get('hint') or {}).items() if k in ('color', 'stroke')}, 'letter_height': float(min(wb[3] - wb[1], wb[2] - wb[0]))})
        if new.get('kind') == 'balloon' and not new.get('balloon_box') and panel_wide(new.get('box') or tb, panels, it.get('panel')):
            # (its box the letters', no balloon's: a clean over the panel's white took the face beside them)
            new.update(kind='on_art', box=[float(v) for v in new['text_box']], ladder=['erase'])
        # (its letters' height: the model's pieces are letters or words, the reading's may be a stroke of them, p002's 36 px for 79 px letters)
        tall = max(letter_height(new), float(np.median([min(p['box'][3] - p['box'][1], p['box'][2] - p['box'][0]) for p in sure])))
        if new.get('kind') == 'on_art' and lh and tall >= SIGN_BIG * lh:
            new['sfx'] = True
        out.append(new)
    # (doubtful readings of a word grown to it are one item, the bigger: Fire Punch p019's VROOOM was two, lettered twice)
    grown = [x for x in out if x.get('read_box') and x.get('text') == UNREAD]
    area = lambda b: max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    inter = lambda a, b: max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    parts = grown + [x for x in out if x.get('sure') is False and x.get('text_box')]
    twice = [x for x in parts if any(y is not x and area(y['text_box']) >= area(x['text_box']) and inter(x['text_box'], y['text_box']) >= GROWN_SAME * area(x['text_box'])
                                     and (area(y['text_box']) > area(x['text_box']) or out.index(y) < out.index(x)) for y in grown)]
    return [x for x in out if not any(x is t for t in twice)]


GROWN_SAME = 0.8  # a grown item this much inside another grown one is the same word
WORD_GROWN_MOST = 2.5  # a piece this many times a whole reading's box, the drawing's: the word doesn't grow into it


def box_area(b):
    return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))


def letters_of(text):
    """The letters and digits of a reading, its unread marks aside."""
    return sum(c.isalnum() for c in str(text or '').replace(UNREAD, ''))
SOUND_JOIN = 0.3  # two big pieces this share of the shorter's height apart or nearer: one letter


def missed_sounds(items, got):
    """A big sound's letters no item holds, on a page with a big sound found: each its own sound item, unread (Fire Punch p018's growl, four big "R"
    across two panels: the two biggest were never read and stayed in the clean). Pieces SIGN_BIG times the page's letters, SIGN_SCORE sure and solid,
    each letter with the pieces touching it. -> the items, the new ones after them."""
    if got is None or not got.pieces:
        return items
    lh = page_letters(items)
    if not lh or not any(it.get('sfx') and it.get('sure') is not False and it.get('text_box') and letter_height(it) >= SIGN_BIG * lh for it in items):
        return items
    taken = owners(got, [dict(it, n=i) for i, it in enumerate(items) if it.get('text_box')])
    held = [it.get('box') or it['text_box'] for it in items if it.get('box') or it.get('text_box')]
    inside = lambda b, p: b[0] <= p[0] + 2 and b[1] <= p[1] + 2 and b[2] >= p[2] - 2 and b[3] >= p[3] - 2
    free = [p for p in got.pieces if int(p['id']) not in taken and not any(inside(b, p['box']) for b in held)]
    big = [p for p in free if p['box'][3] - p['box'][1] >= SIGN_BIG * lh and p['score'] >= SIGN_SCORE
           and p['area'] >= SIGN_FILL * (p['box'][2] - p['box'][0]) * (p['box'][3] - p['box'][1])]
    # (a letter in two pieces, p017's "M" of "BLAM", 29 px apart; its "A" 57 px from the M, its "B" 77 from the "L")
    def apart(a, b):
        # (px between two pieces' ink)
        x0, y0 = min(a['box'][0], b['box'][0]), min(a['box'][1], b['box'][1])
        x1, y1 = max(a['box'][2], b['box'][2]), max(a['box'][3], b['box'][3])
        ma, mb = (got.mask([q['id']])[y0:y1 + 1, x0:x1 + 1] for q in (a, b))
        if not ma.any() or not mb.any():
            return float('inf')
        return float(cv2.distanceTransform((~ma).astype(np.uint8), cv2.DIST_L2, 3)[mb].min())
    letters = []
    for p in big:
        near = [g for g in letters if any(beside(p['box'], [o['box']], SOUND_JOIN * min(p['box'][3] - p['box'][1], o['box'][3] - o['box'][1]))
                                          and apart(p, o) <= SOUND_JOIN * min(p['box'][3] - p['box'][1], o['box'][3] - o['box'][1]) for o in g)]
        for g in near:
            letters.remove(g)
        letters.append(sum(near, []) + [p])
    new = []
    for g in letters:
        b = [min(o['box'][0] for o in g), min(o['box'][1] for o in g), max(o['box'][2] for o in g), max(o['box'][3] for o in g)]
        for o in free:
            if o['score'] >= SIGN_NEAR_SCORE and beside(o['box'], [b], 2) and o not in big:
                b = [min(b[0], o['box'][0]), min(b[1], o['box'][1]), max(b[2], o['box'][2]), max(b[3], o['box'][3])]
        b = [float(v) for v in b]
        new.append({'kind': 'on_art', 'sure': True, 'sfx': True, 'box': b, 'text_box': b, 'lines': [b], 'quads': [], 'text': UNREAD,
                    'hint': {'letter_height': float(b[3] - b[1])}})
    return items + new


LETTER_EDGE = 0.3  # a letter's own tone fills its piece this much more than the ground just past its edge, at least


def drawn(got, p, gray):
    """Whether a big piece the model is sure of is the drawing's, not a letter: its tone going on past its edge nearly as much as inside, or a
    light piece whose light runs on far past it (a white letter is closed by its outline). Fire Punch p018: the boy's hair, a white "V" between
    black strands the model was 0.9 sure of beside the growl's "R", its white joined to the page's; the R's four fifths ink and a tenth around at
    most, p017's "M" touching hatching 0.9 and 0.4. -> bool."""
    h = p['box'][3] - p['box'][1]
    r, far = max(2, int(0.06 * h)), int(h)
    H, W = gray.shape[:2]
    x0, y0 = max(0, int(p['box'][0]) - far), max(0, int(p['box'][1]) - far)
    x1, y1 = min(W, int(p['box'][2]) + far + 1), min(H, int(p['box'][3]) + far + 1)
    m = (got.labels[y0:y1, x0:x1] == int(p['id'])).astype(np.uint8)
    if not m.any():
        return False
    g = gray[y0:y1, x0:x1]
    inside = m > 0
    ring = (cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0) & ~inside
    dark, light = g < 110, g > 150
    tone = max((dark, light), key=lambda t: t[inside].mean())
    if float(tone[inside].mean()) - (float(tone[ring].mean()) if ring.any() else 0.0) < LETTER_EDGE:
        return True
    if tone is light:
        _, lab = cv2.connectedComponents(light.astype(np.uint8), connectivity=8)
        ids = np.unique(lab[light & inside])
        joined = np.isin(lab, ids[ids > 0])
        q = int(0.25 * h)
        near = np.zeros_like(inside)
        near[max(0, int(p['box'][1]) - y0 - q):int(p['box'][3]) - y0 + q + 1, max(0, int(p['box'][0]) - x0 - q):int(p['box'][2]) - x0 + q + 1] = True
        return int((joined & ~near).sum()) > int((light & inside).sum())
    return False


def letters_only(items, got, gray):
    """Items made of the mask model's pieces alone (no reading: big_words' signs, missed_sounds' sounds) whose big pieces are all the drawing's
    (`drawn`) out: the model's confidence alone makes no letter (p018's hair lettered as a "B"). -> the items left."""
    if got is None or not got.pieces:
        return items
    lh = page_letters(items)
    if not lh:
        return items
    def art(it):
        if not (it.get('sign') or it.get('sfx')) or it.get('quads') or str(it.get('text') or '').strip() not in ('', UNREAD):
            return False
        b = it['text_box']
        ps = [p for p in got.pieces if p['box'][0] >= b[0] - 2 and p['box'][1] >= b[1] - 2 and p['box'][2] <= b[2] + 2 and p['box'][3] <= b[3] + 2
              and p['box'][3] - p['box'][1] >= SIGN_BIG * lh and p['score'] >= SIGN_SCORE]
        return bool(ps) and all(drawn(got, p, gray) for p in ps)
    return [it for it in items if not it.get('text_box') or not art(it)]


def panel_wide(box, panels, pid):
    """Whether a box runs to its panel's edges on two sides or more (a balloon the layout model took in the panel's white). -> bool."""
    pb = (panels or {}).get(str(pid)) if pid is not None else None
    if not pb:
        return False
    g = 0.02 * max(pb[2] - pb[0], pb[3] - pb[1])
    return sum((box[0] <= pb[0] + g, box[1] <= pb[1] + g, box[2] >= pb[2] - g, box[3] >= pb[3] - g)) >= 2


def with_signs(items, got):
    """detect's items with a sign's words: tall lines out of the balloons they were read into, big words no item holds as items of their own."""
    items = split_big_lines(items)
    if got is not None:
        items = items + [sign_item({}, b, [], '') for b in big_words(got, items)]
    return items


LOBE_GAP = 0.9  # split_by_groups: blocks of letters this many letter heights apart (or more) in one balloon item are two
LOBE_LEAST = 0.08  # ... each block at least this share of the item's letters' area


def split_by_groups(items, got):
    """A balloon item whose letters, the mask model's pieces, stand in two blocks clearly apart (a double balloon's lobes,
    or two texts of one balloon: Fire Punch c007 p170's «BUT NOW… INSTEAD OF RUNNING AWAY…» over «UM.», read as one, and
    p135, p141, p161) as two items, each its block's box and its share of the lines, top to bottom (left to right when
    side by side). -> items."""
    if got is None or not items:
        return items
    out = []
    for it in items:
        parts = lobes(it, got) if it.get('kind') == 'balloon' and not it.get('sfx') else lobes(it, got, sounds=True)
        if not parts:
            out.append(it)
            continue
        lines = [x for x in str(it.get('text') or '').split('\n') if x.strip()]
        hs = [b[3] - b[1] for b in parts]
        share = [max(1, round(len(lines) * h / max(1, sum(hs)))) for h in hs] if len(lines) >= len(parts) else [0] * len(parts)
        while sum(share) > len(lines) and max(share) > 1:
            share[share.index(max(share))] -= 1
        at = 0
        for k, b in enumerate(parts):
            take = lines[at:at + share[k]] if k < len(parts) - 1 else lines[at:]
            at += len(take)
            pad = 4
            tb = [b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad]
            one = dict(it, text_box=tb, text='\n'.join(take) if lines else it.get('text'), lobe=k + 1)
            if it.get('lines'):
                one['lines'] = [l for l in it['lines'] if b[1] - pad <= (l[1] + l[3]) / 2 <= b[3] + pad] or None
            out.append(one)
    return out


def lobes(it, got, sounds=False):
    """The item's letters in blocks clearly apart: [box, …] top to bottom (or left to right), or None for one block.
    `sounds`: an item on the art, where one sound's letters stand apart (B Z ZT): two sounds only when their letters are
    of clearly other sizes or run other ways (Fire Punch c007 p177's «ZAP!» down the panel and «ZT» across)."""
    box = it.get('box') or it.get('text_box')
    if not box:
        return None
    ps = [p for p in got.pieces if box[0] <= (p['box'][0] + p['box'][2]) / 2 <= box[2] and box[1] <= (p['box'][1] + p['box'][3]) / 2 <= box[3]]
    if len(ps) < 2:
        return None
    lh = float(np.median([p['box'][3] - p['box'][1] for p in ps]))
    total = sum(p.get('area') or 0 for p in ps) or 1
    for axis in (1, 0):
        ps_ = sorted(ps, key=lambda p: p['box'][axis])
        blocks, cur = [], [ps_[0]]
        far = max(c['box'][axis + 2] for c in cur)
        for p in ps_[1:]:
            if p['box'][axis] - far >= LOBE_GAP * lh * (1 if axis == 1 else 1.5):
                blocks.append(cur)
                cur = [p]
            else:
                cur.append(p)
            far = max(far, p['box'][axis + 2])
        blocks.append(cur)
        least = SOUND_LEAST if sounds else LOBE_LEAST
        if len(blocks) >= 2 and all(sum(p.get('area') or 0 for p in b) >= least * total for b in blocks):
            boxes = [[min(p['box'][0] for p in b), min(p['box'][1] for p in b), max(p['box'][2] for p in b), max(p['box'][3] for p in b)] for b in blocks]
            if sounds:
                hs = [float(np.median([p['box'][3] - p['box'][1] for p in b])) for b in blocks]
                ways = [(bx[3] - bx[1]) > SOUND_TALL * (bx[2] - bx[0]) for bx in boxes]
                if max(hs) < SOUND_OTHER * min(hs) and len(set(ways)) == 1:
                    return None
            return boxes
    return None


SOUND_LEAST = 0.02  # lobes(sounds): a block this share of the item's letters' area at least (ZAP! beside a giant ZT: 5 %)
SOUND_OTHER = 1.6  # lobes(sounds): letters this many times taller in one block than the other: two sounds
SOUND_TALL = 2.5  # ... a block this many times taller than wide runs down: another way than one across

