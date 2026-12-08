"""review: an outside agent's page judged as a letterer would before calling it done, read-only (the raw, the saved
views and the layer list: no PSD opened, no lock). Per detect item n:

- a text in the language for it: the clean has no text at all, and a text that reads the same in the language (a
  character's "Nyan~", a name) is cleaned and lettered again like the raw (no note excuses the raw's letters);
- the raw's letters still showing on the clean (the letters page.lettering_mask finds on the raw that the clean
  left as they were: a fragment an AI mask missed, a word never cleaned) or a cleaning still waiting for Manga LaMa;
- a stain the clean left on a plain ground (a patch off the ground's colour where the letters were);
- a blur the clean left (its fill far less detailed than the ground it stands on: blur_measure; Manga LaMa's band: smear);
- the new lettering against the raw's, both measured the same way, as what changed between the clean and each
  view (the raw's letters: raw - clean; the text: view - clean): letter height (of_raw), how much of the raw's
  letters' extent a sound effect covers (a word cut or hidden too much), angle and lean (a slanted brush SFX set
  upright), weight (faux bold where the raw's strokes are not heavy), the block's shape (a thin column where the raw
  is wide), fill and outline colours, the middle on the same reference letter_items centres on (flow.centre_ref: a
  closed balloon's middle, else the raw's letters' middle), the balloon's outline or the panel's border crossed
  where the raw's letters did not.

Each problem says its measure, why it matters, the exact tool call that fixes it and its severity (severity: a
blocker makes the verdict "no", a minor one is a note the person passes pages with). Thresholds are a letterer's
(tuned on finished pages people judged): a false alarm costs an agent calls as much as a miss costs the page.
Coordinates are raw px."""
import sys
import hashlib
import json
import pickle
import time
import os
import re

import cv2
import numpy as np

import page as P
import textmask
import zlib
import maskcheck
import flow
import letterfit
import sfxfit
import script

# what a letterer lets pass (tuned on pages people judged)
# (words lettered in a balloon or on a ground: letter_items' own measure and limits, letterfit.MIN_SIZE, SIZE_HIGH,
# NARROW, TALL; a sound effect on the art: its letters measured on both views, against these)
# (38 approved pages, .bench/type1: letters 0.71 to 1.14 of the raw's from the 10th to the 95th of them, Spanish being longer; an agent spent rounds on 0.8)
SIZE_LOW, SIZE_HIGH = letterfit.SIZE_ALARM, letterfit.SIZE_OVER  # the text's letter height over the raw's
LEAD_LOOSE = 1.3                  # a text's line pitch this much over the raw's (or what its accents need): its lines far apart
HEAVY = 1.85                      # the text's stroke weight (over its letter height) over the raw's: bold where the raw is not (approved pages: 1.28 at the 95th, its own font up to 1.84)
HEAVY_FAUX = 1.5                  # ... when the weight is added on purpose, faux bold
BOLD_PAGE = 1.2                   # (faux bold this much heavier on most of the page's texts: bold by habit, not like the raw)
OFF_BALLOON = 0.12                # the text off its reference middle, share of the balloon's span (and 10 px; approved pages keep within 0.09 at the 95th)
ART_ON, ART_ON_SHARE = 60, 0.02  # raw px (and share) of a text's letters over the drawing the raw's keep clear of: review's on_art
OFF_BLOCK = 0.2                   # off the raw's letters' middle in a balloon, share of their block's side (and OFF_PX): where they are
OFF_PX = 10.0                     # (a few px off a small block: approved pages have 12 and 19)
LINES_OFF = flow.LINES_OFF        # lines more or fewer than the raw's (as the OCR read them), when the raw has 4 or more
WEIGHT_JOINED = 0.8                # the raw's letters read this share of the sound measure's height or less: its letters ran together
LETTER_BOX = 0.95                  # a sound's letters as tall as their box by lettering's measure: one letter, its height the box's
LETTER_PART = 0.8                  # ... and a reading of it under this share of that: a part of the letter
SOUND_SHORT = 0.3                  # a sound's letters read under this share of their box's height: a part of them, not their height
EXTENT_LOW = 0.6                  # a sound effect's visible extent over the raw's letters' (cut or hidden too much)
ANGLE_OFF = 7.0                   # degrees between the text's tilt and the raw's, when the raw is clearly tilted
LEAN_OFF = 14.0                   # degrees between the letters' lean (italic) and the raw's (approved pages: 14 at the 95th)
LEFT_PX, LEFT_LETTER = 25, 0.1    # the raw's letters left on the clean: px, and a letter's worth (of its height squared)
LEAN_MOST = 30.0                 # degrees a fix leans a text at most (lean's range)
LEAN_SURE = 1.08                  # a lean's profile this much sharper than upright's
FADED = 60                        # on a plain ground: a letter faded but this far off the ground's colour is still left
STAIN_PX = 30                     # a patch off a plain ground's colour where letters were cleaned
GHOST_K, GHOST_D = 1.3, 6         # on a see-through ground: a ghost, edges along the raw's letters this x the ground's (and its px this much over twice it)
FLAT_STD, FLAT_SHARE = 1.2, 0.5   # ... a patch: the clean's local spread under this on this share of the letters' place
MOVED = 0.08                      # ... or this share of the drawing seen through just past the letters repainted (q16's fills 0.1 to 0.25; a redraw 0.02)
LINE_RAW = 40                     # raw px of a straight line the raw draws on both sides of a clean: the drawing continued, no stain
DIFF = 45                         # a pixel changed between two views
OUTLINE_THIN = 0.8                # an outlined SFX's outline this much thinner than the raw's
OUTLINE_LIGHT = 30                # or this much lighter (luma) than the raw's darkest
SMALL_OF = 0.92                   # letters under this share of the raw's height and ...
SMALL_BLOCK = 0.65                # ... a block under this share of the raw's in width and height, or ...
SMALL_SIDE = 0.45                 # ... under this in one of them (the other under 0.9), or ...
SMALL_AREA = 0.6                  # ... its width by its height under this, both short of the raw's (SMALL_FULL): much smaller than the
SMALL_FULL = 0.9                  # raw's block (L3-2's laugh, 0.80 by 0.94 at 0.9; Death Note's 0.99 by 0.69, as wide as the raw's, is not)
OUTSIDE_PX = 50                   # raw px a clean painted past the balloon's inside, on the drawing beyond its outline
RING_THIN = 0.65                  # coloured letters' dark outline this much thinner than the raw's (its mean width: a small text's reads less)
SHADOW_SHORT = 0.5                # coloured letters' outline cast this much shorter than the raw's (none: 0) wants the raw's shadow
LIGHT = 0.72                      # the text's stroke weight (over its letter height) under this share of the raw's: soft letters, a note
LIGHT_BLOCK = 0.6                 # ... a blocker under this (approved pages: 0.63 at the 2nd; an agent chased the note on 8 of 9 pages)
LIGHT_NONSENSE = 0.3              # ... under this the two measures aren't of the same thing (New Wild Words 0.21 of the raw it matches: its fix went bold and over the outline)
FILL_GROUND = 45                  # a read fill this near its ground is no fill
OUT_SHARE = 0.06                  # of a text's letters past its balloon's outline that is a problem (approved pages letter up to it: Hiyoku's HABLANDO? 0.04)
OUT_SHARE_RING = 0.16             # ... when they're outlined: the view's letters take in their halo
NEAR_SHARE = 0.03                 # of its letters within CLEAR_NEAR of the outline, where the raw's keep well clear of it
NEAR_PX = 40
THIN_WIDTH = 0.7                  # a block this share of the raw's width, or less, that a plan makes wider: a thin column (approved pages: 0.73 at the 10th)
# a problem's severity: a blocker makes the verdict "no", a minor one is a note (the person passed pages with it). Tuned
# on the person's verdicts and marks (test_review's gold set: q10 and Death Note PERFECT, SBR, facil and their marks)
SIZE_BLOCK = 0.76                 # letters under this share of the raw's height: "too small" (f3's 0.75, SBR's 0.73; 0.77-0.85 passed)
SIZE_FULL = 0.95                  # ... unless its block is this wide against the raw's: a longer text set smaller, filling its balloon (approved pages: 0.7 in 1.0)
SIZE_THIN = 0.8                   # ... or under this in a block under this share of the raw's width (f3's 0.78 in 0.58)


# ---------------------------------------------------------------- the page as saved

def waiting(project, ch, pg):
    """The page's cleans waiting for Manga LaMa: [{name, box: [x, y, w, h] PSD px, ...}]."""
    try:
        return [x for x in json.load(open(P.pending_path(project, ch, pg), encoding='utf-8')) if x.get('name')]
    except Exception:  # noqa: BLE001
        return []


LAND_LAG = 5000  # ms: a Manga LaMa result logged this long after the clean view was made is not in it (the job that lands one renders first)


def landed_late(project, ch, pg, given, since=None):
    """The page's Manga LaMa results that landed after the clean view review reads was made (a result coming while
    another job had the page: waiting_lama empty, the clean still the raw there; QP3's yeo p001 "no" with six
    leftovers and stains gone a minute later). An edit's own views (`given`) are its session's, opened at `since`
    (ms; none known: none late) -> waiting entries [{name, box}]."""
    try:
        made = (float(since) - LAND_LAG if since else None) if given else os.path.getmtime(P.render_path(project, 'clean', ch, pg)) * 1000
        log = json.load(open(P.lama_log_path(project, ch, pg), encoding='utf-8')) if made is not None else []
    except (OSError, ValueError):
        return []
    # (a result an upscale of the clean view flattened into the base since is in the page, whatever the clean view's
    # time: Kaguya's Pagina 03 said «1 waiting for Manga LaMa» for good after its 2x)
    try:
        base_at, inside = P.base_inside(P.raw_path(project, ch, pg))
    except (Exception, SystemExit):  # noqa: BLE001 (no raw: nothing in a base)
        base_at, inside = 0, []
    in_base = lambda x: x['name'] in inside and float(x.get('at') or 0) <= float(base_at or 0)  # noqa: E731
    return [{'name': x['name'], 'box': x.get('box')} for x in log if x.get('name') and float(x.get('at') or 0) > made + LAND_LAG and not in_base(x)]


def just_landed(rows, mem):
    """The items whose Manga LaMa waited at the last review and no longer does (their clean measured now for the
    first time), and the items waiting now, kept in the memo for the next review. -> [n]."""
    now = sorted({int(r['n']) for r in rows if r.get('_waits')})
    before = mem.get('waiting') or []
    mem['waiting'] = now
    return [n for n in before if n not in now]


def overlap(box_xywh, tb, k):
    """How much of a raw-px box `tb` a PSD-px [x, y, w, h] box covers (0-1)."""
    if not box_xywh or len(box_xywh) != 4:
        return 0.0
    x0, y0, w, h = [float(v) / k for v in box_xywh]
    ix = max(0.0, min(tb[2], x0 + w) - max(tb[0], x0)) * max(0.0, min(tb[3], y0 + h) - max(tb[1], y0))
    return ix / max(1.0, (tb[2] - tb[0]) * (tb[3] - tb[1]))


# ---------------------------------------------------------------- measures on masks

def changed(a, b, zone):
    """The pixels of `zone` (page bool mask) where views `a` and `b` differ."""
    return (np.abs(a.astype(np.int16) - b.astype(np.int16)).max(2) > DIFF) & zone


def box_mask(shape, box):
    m = np.zeros(shape[:2], bool)
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    return m


def bbox(m):
    ys, xs = np.nonzero(m)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def line_kept(raw, clean, ground, thr, at, shape, k):
    """What the clean draws as a straight line of the raw continued through where the letters were: a level or
    upright stretch of ink in the clean, at least LINE_RAW raw px long, along which the raw has that line too where
    the clean changed nothing (f4: Manga LaMa drew the panel's border on through the gap "Shut" had cut in it, read
    as a stain whose fill would cut the border). `raw`, `clean`: the whole views; `at`, `shape`: the item's crop
    (its corner and size), looked at with a line's length around it. -> a mask of the crop."""
    L = max(9, int(round(LINE_RAW * k)))
    X0, Y0 = at
    h, w = shape
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = max(0, X0 - L), max(0, Y0 - L), min(W, X0 + w + L), min(H, Y0 + h + L)
    rw, cw = raw[y0:y1, x0:x1].astype(np.int16), clean[y0:y1, x0:x1].astype(np.int16)
    g = np.asarray(ground, np.int16)
    dc = (np.abs(cw - g).max(2) > thr).astype(np.uint8)
    dr = (np.abs(rw - g).max(2) > thr).astype(np.uint8)
    same = np.abs(cw - rw).max(2) <= DIFF
    out = np.zeros(dc.shape, bool)
    for ker in (np.ones((1, L), np.uint8), np.ones((L, 1), np.uint8)):
        lc = cv2.morphologyEx(dc, cv2.MORPH_OPEN, ker)
        lr = (cv2.morphologyEx(dr, cv2.MORPH_OPEN, ker) > 0) & same
        n, lab = cv2.connectedComponents(lc, connectivity=8)
        if n > 1:
            hit = np.bincount(lab[lr], minlength=n)
            hit[0] = 0
            out |= (hit >= L)[lab]
    out = cv2.dilate(out.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return out[Y0 - y0:Y0 - y0 + h, X0 - x0:X0 + w - x0]


def specks_out(m, least=6):
    """A mask without its specks (a JPEG's noise, an antialiased edge)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= least
    return keep[lab]


def ringed_view(final, tm, color):
    """Whether a text shows on the view as its ring: dark letters (its layer's colour) whose changed pixels are
    light (on a dark ground the fill changes nothing, the ring all)."""
    try:
        dark = sum(int(str(color).lstrip('#')[i:i + 2], 16) for i in (0, 2, 4)) / 3 < 80
    except ValueError:
        return False
    g = final[tm] if final.ndim == 2 else final[tm].mean(1)
    return bool(dark and g.size and float(np.median(g)) > 170)


SMEAR = 0.35  # a fill's detail under this share of the drawing's just outside it is a smear
SMEAR_PX = 1500  # (view px at k 1) least smeared area that is a problem


def fill_region(gone, k=1.0):
    """The whole region a clean filled (its layer's extent): what it changed, closed and its holes filled; a fill
    that left the ground as it was inside (Manga LaMa's white wall between the letters) is still the fill's."""
    c = cv2.morphologyEx(np.asarray(gone).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((int(9 * k) | 1,) * 2, np.uint8))
    cnts, _ = cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(c.shape, np.uint8)
    cv2.drawContours(out, cnts, -1, 1, -1)
    return out > 0


def sharp_steps(g, k=1.0):
    """Where the drawing steps sharply at a window's scale (a window's edge, a pen line: some 150 grey within two
    pixels; a screen tone's dots, finer, are blurred out first: Manga LaMa redraws a tone softer and that is
    tone_rescreen's); a blur keeps the ground's fine energy (its tone redrawn) but loses these."""
    gb = cv2.GaussianBlur(g, (0, 0), 2 * k)
    return cv2.magnitude(cv2.Sobel(gb, cv2.CV_32F, 1, 0), cv2.Sobel(gb, cv2.CV_32F, 0, 1)) > 200 / k


def smear(raw, clean, gone, k=1.0):
    """Where a fill on the drawing came out a blur (Manga LaMa's grey band over DN p002's skyscraper): 48 px tiles of
    the filled region (fill_region) whose detail is far under the drawing's just outside the region: the whole
    neighbourhood's (fine energy and edge density), or the same ground going on behind it, on its row (left and
    right) or its column (above and below), measured in sharp steps (a band of blurred windows inside a large fill
    keeps its tone's fine energy: 0.6 to 0.8 of the city's). Never on flat ground (nothing around to lose), nor one
    drawn on one side only (SBR p001's white panel by a coat). Returns (the smeared pixels, the ground's period
    when it repeats), or (None, None)."""
    reg = fill_region(gone, k)
    if not reg.any():
        return None, None
    g = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32) if clean.ndim == 3 else clean.astype(np.float32)
    gr = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32) if raw.ndim == 3 else raw.astype(np.float32)
    hf = np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.5 * k))
    ed = cv2.Canny(g.astype(np.uint8), 60, 140) > 0
    sh = sharp_steps(g, k)
    busy = cv2.GaussianBlur(hf, (0, 0), 4 * k) > 6  # (the drawing detailed about each pixel)
    # (just outside: the drawing the fill should go on with, past the letters' halo)
    ring = (cv2.dilate(reg.astype(np.uint8), np.ones((int(25 * k) | 1,) * 2, np.uint8)) > 0) & \
        ~(cv2.dilate(reg.astype(np.uint8), np.ones((int(5 * k) | 1,) * 2, np.uint8)) > 0)
    B = int(48 * k)
    H, W = reg.shape
    out = np.zeros(reg.shape, bool)

    def across(rg, sh_, bz):
        """The sharp steps of the ground on both sides of a tile (its row's or its column's ring), the sparser
        side's; None unless both sides are drawn (a ground on one side only goes on nowhere)."""
        got = []
        for r_, s_, b_ in zip(rg, sh_, bz):
            if r_.sum() < 0.25 * B * B / 6 or b_[r_].mean() < 0.6:
                return None
            got.append(float(s_[r_].mean()))
        return min(got) if min(got) >= 0.03 else None

    for y in range(0, H, B):
        for x in range(0, W, B):
            blk = reg[y:y + B, x:x + B]
            if blk.mean() < 0.6:
                continue
            s_in = float(sh[y:y + B, x:x + B][blk].mean())
            # the same ground behind the tile: its row left and right of it, its column above and below
            ry, cx = slice(y, y + B), slice(x, x + B)
            ref = [across((ring[ry, :x], ring[ry, x + B:]), (sh[ry, :x], sh[ry, x + B:]), (busy[ry, :x], busy[ry, x + B:])),
                   across((ring[:y, cx], ring[y + B:, cx]), (sh[:y, cx], sh[y + B:, cx]), (busy[:y, cx], busy[y + B:, cx]))]
            if any(r_ is not None and s_in < SMEAR * r_ for r_ in ref):
                out[y:y + B, x:x + B] |= blk
                continue
            y0, y1, x0, x1 = max(0, y - B), min(H, y + 2 * B), max(0, x - B), min(W, x + 2 * B)
            rg = ring[y0:y1, x0:x1]
            if rg.sum() < 0.05 * rg.size:
                continue
            h_in, h_out = hf[y:y + B, x:x + B][blk].mean(), hf[y0:y1, x0:x1][rg].mean()
            e_in, e_out = ed[y:y + B, x:x + B][blk].mean(), ed[y0:y1, x0:x1][rg].mean()
            if h_out < 6 or e_out < 0.04 or busy[y0:y1, x0:x1][rg].mean() < 0.6:
                continue  # (a flat ground, or one drawn on one side only (a white page by a coat): nothing to lose)
            if h_in < SMEAR * h_out and e_in < SMEAR * e_out:
                out[y:y + B, x:x + B] |= blk
    if out.sum() < SMEAR_PX * k * k:
        return None, None
    near = (cv2.dilate(out.astype(np.uint8), np.ones((int(2 * B) | 1,) * 2, np.uint8)) > 0) & ~reg
    per = P.ground_period(gr, near, 1, int(10 * k), int(64 * k))[0] or P.ground_period(gr, near, 0, int(10 * k), int(64 * k))[0]
    return out, per


BLUR_CUT = 0.5  # a clean's detail over the ground's under this is a blur (calibrated by eye on 304 real pages: .bench/tools1)
BLUR_GROUND = 5.0  # the ground's detail (band energy at a reader's scale) under this has nothing to lose
BLUR_PX = 1500  # (px at a reader's scale, 1500 wide) least smooth area that shows: some 40 x 40
BLUR_FLAT = 60.0  # one colour painted on a ground this faint is the ground (a paper's grain, a scan's halo round letters)


def band_energy(g, k):
    """What the eye reads as detail about each pixel, at a reader's scale (k: page width / 1500): the band between
    sigma 1 and 3, squared, over 9 px. A finer grain is no detail (Manga LaMa's noise on an upscaled page)."""
    hp = cv2.GaussianBlur(g, (0, 0), 1.0 * k) - cv2.GaussianBlur(g, (0, 0), 3.0 * k)
    b = int(9 * k) | 1
    return np.maximum(cv2.boxFilter(hp * hp, -1, (b, b)), 0)


def blur_measure(raw, clean, mask, k=1.0):
    """How much detail a clean's region kept against the ground it stands on. The ground: what the raw has between the
    letters inside the region, its letters taken out (a balloon's white beside art outside it doesn't count); the ring
    around, when the region is tight on them. -> {ratio: inside over ground in amplitude, ground, inside, blob_px (the largest
    smooth zone, at a reader's scale), box (crop px), from_ring, p25, spread, computed (no grain at all: a fill's
    membrane or one colour, not Manga LaMa)} or None (no ground to read)."""
    m = np.asarray(mask).astype(np.uint8)
    if m.sum() < 30:
        return None
    gray = lambda v: cv2.cvtColor(v, cv2.COLOR_BGR2GRAY).astype(np.float32) if v.ndim == 3 else v.astype(np.float32)
    g, gr = gray(clean), gray(raw)
    sq = lambda n: np.ones((int(n * k) | 1,) * 2, np.uint8)
    strokes = (np.abs(gr - g) > 40).astype(np.uint8)
    e = band_energy(g, k)
    er = band_energy(np.where(cv2.dilate(strokes, sq(5)) > 0, g, gr), k)
    away = cv2.dilate(strokes, sq(7)) > 0
    mm = m > 0
    gaps = mm & ~away
    ring = (cv2.dilate(m, sq(25)) > 0) & ~(cv2.dilate(m, sq(5)) > 0) & ~away
    # (a few gaps tight between letters read the letters' own edges: Hiyoku's white balloons, 500 and more)
    from_ring = gaps.sum() < max(150 * k * k, 0.15 * mm.sum())
    ground = ring if from_ring else gaps
    if ground.sum() < 50:
        return None
    gd, inside = float(np.median(er[ground])), float(np.median(e[mm]))
    low = (mm & (e < 0.1225 * max(gd, 1e-3))).astype(np.uint8)
    low = cv2.morphologyEx(low, cv2.MORPH_OPEN, sq(5))
    n, lab, st, _ = cv2.connectedComponentsWithStats(low, 8)
    blob, box, grain = 0, None, None
    if n > 1:
        i = 1 + int(np.argmax(st[1:, 4]))
        blob, box = int(st[i, 4]), [int(st[i, 0]), int(st[i, 1]), int(st[i, 0] + st[i, 2]), int(st[i, 1] + st[i, 3])]
        grain = float(np.sqrt(np.median(e[lab == i])))
    spread = float(np.percentile(g[mm], 95) - np.percentile(g[mm], 5))
    return {'ratio': round(float(np.sqrt(inside / max(gd, 1e-3))), 3), 'ground': round(gd, 1), 'inside': round(inside, 1), 'blob_px': round(blob / (k * k)), 'box': box,
            'from_ring': bool(from_ring), 'p25': round(float(np.percentile(er[ground], 25)), 1), 'spread': round(spread, 1),
            'computed': spread <= 2 or (grain is not None and grain < 0.12)}


def blurred(b):
    """A blur_measure that is a blur: detail on the ground, far less in the clean, over a zone that shows. Not one colour
    on a faint ground, and not a ring only partly drawn (a balloon's outline beside its letters)."""
    return bool(b and b['ground'] >= BLUR_GROUND and b['ratio'] < BLUR_CUT and b['blob_px'] >= BLUR_PX and (not b['from_ring'] or b['p25'] >= BLUR_GROUND)
                and not (b['spread'] <= 2 and b['ground'] < BLUR_FLAT))


SMEAR_TAKE = 0.5  # share of a smear's letters a dry run of the pattern fill must take for review to offer it


def smear_fix(raw, gone, sm, k=1.0):
    """What mends a smear, so the fix sends nowhere it can't go: 'pattern' when a dry run of the guarded pattern fill
    (as clean_zone "pattern" runs it, on the letters there grown 9 px) takes most of them; 'mask' when the letters
    grown a little (ai_mask from letters) are clearly less than what the clean changed there (its mask had too
    much of the drawing to redraw); None otherwise (by hand)."""
    ys, xs = np.nonzero(sm)
    zone = np.zeros(sm.shape, np.uint8); zone[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = 1
    try:
        ink = P.ink_in_zone(raw, zone) > 0
    except ValueError:
        return None
    if not ink.any():
        return None
    s_ = max(1, round(k))
    big = cv2.dilate(ink.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    _, pd = P.pattern_fill(raw, big, s_)
    if pd.sum() >= SMEAR_TAKE * max(1, (big > 0).sum()):
        return 'pattern'
    g_ = int(2 * 3 * k) | 1
    small = cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g_, g_))) > 0
    was = np.asarray(gone).astype(bool) & (zone > 0)
    return 'mask' if small.sum() < 0.7 * max(1, was.sum()) else None


def ring_fill(m):
    """The fill of letters drawn as a ring (a text's wide light outline about a dark fill on a dark ground: what the
    view changed is the ring alone, its rings run together across a line and its lines into one block): the ring's
    holes, or None when they are too few to be the letters."""
    m8 = m.astype(np.uint8)
    cs, hier = cv2.findContours(m8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return None
    filled = np.zeros_like(m8)
    cv2.drawContours(filled, [c for c, h in zip(cs, hier[0]) if h[3] < 0], -1, 1, -1)
    holes = (filled > 0) & (m8 == 0)
    return holes if holes.sum() >= 0.2 * m8.sum() else None


def fill_part(final, tm, style):
    """The pixels of a text's mask `tm` in its fill's colour, when its layer has an outline in another (its letters
    alone: QP2's dn p002 item 1, CC Wild Words Int Bold Italic in a white outline on a light sky, read upright where
    the raw's same letters lean +14°, the outline joining each line into one piece); `tm` otherwise."""
    sk = style.get('stroke') or {}
    if final.ndim != 3 or not float(sk.get('size') or 0) or not sk.get('color') or not style.get('color'):
        return tm
    try:
        fc, oc = (np.array(flow._rgb(c)[::-1], float) for c in (style['color'], sk['color']))
    except (ValueError, TypeError):
        return tm
    if np.abs(fc - oc).max() < 80:
        return tm
    px = final.astype(np.float32)
    got = tm & (np.linalg.norm(px - fc, axis=2) < np.linalg.norm(px - oc, axis=2))
    return got if got.sum() >= 0.2 * tm.sum() else tm


def fill_lean(m, turn=None):
    """The lean of letters drawn as a ring on their fill (ring_fill), in their own frame (own_lean); None when it
    can't tell (q15's "DEATH NOTE…" set leaning 12° was called upright, its rings read)."""
    holes = ring_fill(m)
    return own_lean(holes, turn) if holes is not None else None


def own_lean(m, turn=None):
    """The letters' lean in their own frame: the mask turned level by its tilt (`turn`, + clockwise as mask_tilt;
    None: mask_tilt's), then lean. A text turned with the page leans its turn more on the page (dn p001's diary,
    turned -26° like the raw's, read as leaning -26° against the raw's 0° every pass): the turn is the angle's to
    judge, the lean is the letters' slant along their own lines."""
    turn = mask_tilt(m) if turn is None else turn
    if not turn or m.sum() == 0:
        return lean(m)
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    # (the letters' box in a canvas its turned self fits in)
    d = int(np.ceil(np.hypot(y1 - y0, x1 - x0))) + 4
    c = np.zeros((d, d), np.uint8)
    oy, ox = (d - (y1 - y0)) // 2, (d - (x1 - x0)) // 2
    c[oy:oy + y1 - y0, ox:ox + x1 - x0] = m[y0:y1, x0:x1]
    M = cv2.getRotationMatrix2D((d / 2, d / 2), float(turn), 1.0)
    return lean(cv2.warpAffine(c * 255, M, (d, d), flags=cv2.INTER_NEAREST) > 127)


def raw_lean(raw, it):
    """The lean of an item's letters on the raw (raw px), by review's own measure (own_lean in their tilt) on what
    lettering finds near its text box: what review will call the raw's lean, known before anything is lettered (Fire
    Punch q3d p010's "OKAY!" leaning +24°, set upright in the dialogue's face). None when it can't tell."""
    tb = it.get('text_box')
    if not tb:
        return None
    H, W = raw.shape[:2]
    # (its letters alone: a box much past them takes in the balloon's outline and the tone, and no shear reads sharper; p016's
    # leaning balloons read upright)
    x0, y0, x1, y1 = [int(round(v)) for v in flow.pad(tb, 0.1, 6, W, H)]
    crop = raw[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    zone = np.ones(crop.shape[:2], np.uint8)
    nx0, ny0, nx1, ny1 = flow.pad(tb, 0.02, 2, W, H)
    near = box_mask(crop.shape, [nx0 - x0, ny0 - y0, nx1 - x0, ny1 - y0])
    m = specks_out((P.lettering_mask(crop, zone) > 0) & near, 6)
    if m.sum() < 40:
        return None
    return own_lean(m, mask_tilt(m) or 0)


def lean(m):
    """The letters' lean (italic shear, degrees, + leaning right): the shear that makes each letter's columns
    sharpest (fontpick.slant_of's profile, summed over its pieces, each about its own middle: a block's lines set at
    other places wash a whole-block profile out), 0 unless clearly sharper than upright (an O or a Y make no sharp
    profile at any shear). None with too few letters."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n < 2:
        return None
    hs = st[1:, cv2.CC_STAT_HEIGHT]
    top = np.percentile(hs, 90)
    angs = np.arange(-30, 30.1, 2)
    tans = np.tan(np.radians(angs))[:, None]
    sc = np.zeros(len(angs))
    got = 0
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if h < 0.5 * top or a < 12:
            continue
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        yc = ys.mean()
        # (every shear's columns at once: each angle's row of bins apart from the others)
        sx = np.round(xs[None, :] + (ys[None, :] - yc) * tans).astype(np.int64)
        sx -= sx.min(1, keepdims=True)
        span = int(sx.max()) + 1
        hh = np.bincount((sx + np.arange(len(angs))[:, None] * span).ravel(), minlength=len(angs) * span).reshape(len(angs), span).astype(np.float64)
        sc += (hh * hh).sum(1)
        got += a
    if got < 60:
        return None
    b = int(sc.argmax())
    z = int(np.argmin(np.abs(angs)))
    return float(angs[b]) if sc[b] >= LEAN_SURE * sc[z] else 0.0



def letter_height(m):
    """The letters' height in a mask: the median height of its pieces at least 0.6 of the tall ones' (a dot, a dash,
    an accent out; lines set tight that a row count runs together stay apart). None without letters."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n < 2:
        return None
    hs = st[1:, cv2.CC_STAT_HEIGHT]
    hs = hs[st[1:, cv2.CC_STAT_AREA] >= 12]
    if not len(hs):
        return None
    hs = np.sort(hs[hs >= 0.6 * np.percentile(hs, 90)])
    return float(hs[len(hs) // 2])


def text_heights(pairs, cap, ol):
    """The (text's, raw's) letter heights a text's size is judged on, raw px, against its font's capitals at its
    size (`cap`) with its outline (`ol`) on each side: one taller than them is an accent joined to its capital through
    the outline, or two lines' outlines joined (SBR's yellow "¡PERO QUÉ" read 19 px on 13), its font's capitals
    then (L2-2's laugh at 14 read 31 px, dropped, and no size said against the raw's 35); one of three lines' height
    is the block run together, no letter (q15's ringed narration, upright, read 385 px on 42 and "size 120.8" kept
    its leading fix back); nor half as tall as them (q15's ringed narration at 55 read 19 px, and "size 269" set it
    at 13 px)."""
    out = []
    for a_, b_ in pairs:
        if a_ > 3 * cap + 2 * ol or a_ < 0.5 * cap:
            continue
        out.append((min(a_, cap) if a_ > 1.1 * cap + 2 * ol else a_, b_))
    return out


def stroke(m):
    """The letters' stroke width in a mask (px): twice their area over their edge's length (a stroke w wide and L
    long has w L of area and 2 L of edge). None without letters."""
    if m.sum() < 40:
        return None
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    edge = sum(cv2.arcLength(c, True) for c in cs)
    return 2.0 * float(m.sum()) / edge if edge else None


def line_count(m, lh):
    """The lines of letters in a mask: its runs of rows with letters at least half a letter tall (`lh`, px) apart
    by any gap (a dots' line counts)."""
    rows = m.sum(1) > 0
    runs, a = [], None
    for i, on in enumerate(list(rows) + [False]):
        if on and a is None:
            a = i
        elif not on and a is not None:
            runs.append(i - a)
            a = None
    return sum(1 for r in runs if r >= 0.2 * lh)


def colours(img, m):
    """A mask's letters' fill (its inner part) and edge colour (BGR), and whether the edge is an outline (far from
    the fill)."""
    if m.sum() < 40:
        return None
    dt = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
    mx = float(dt.max())
    core = m & (dt >= max(1.5, 0.6 * mx))
    edge = m & (dt <= max(1.0, 0.3 * mx))
    if core.sum() < 8 or edge.sum() < 8:
        return None
    fill = np.median(img[core].reshape(-1, 3), 0)
    ed = np.median(img[edge].reshape(-1, 3), 0)
    return fill, ed, float(np.abs(fill - ed).max()) > 110


def italic_sibling(family):
    """The library's italic of a family that stands ("New Wild Words" -> "Wild Words Italic": the same name less its
    face words, a file that leans), no bolder than it; None."""
    key = letterfit.family_key(family)
    if not key or P.font_leans_family(family):
        return None
    bold = 'bold' in str(family).lower()
    for fam in sorted({f for f, _ in P.font_index()}, key=len):
        if fam.strip() != str(family).strip() and letterfit.family_key(fam) == key and ('bold' in fam.lower()) == bold and P.font_leans_family(fam):
            return fam
    return None


def weight_words(name):
    """A face's or font file's weight words ("CCDashDecent-BoldItalic" -> {"bold"})."""
    return set(re.findall(r'bold|heavy|light|black|medium|thin', str(name or '').lower()))


def lean_face(family, style, leans):
    """The library's face of `family` at the weight of `style` that leans (`leans`) or stands: its file name, or None
    (CCDashDecent Bold -> CCDashDecent-BoldItalic.ttf)."""
    w = weight_words(style)
    for fam, p in sorted(P.font_index(), key=lambda e: len(os.path.basename(e[1]))):
        if fam == family and weight_words(os.path.basename(p)) == w and P.font_leans(p) == leans:
            return os.path.basename(p)
    return None


def lean_fix(n, lang, family, style, text, l_r, l_t, own=False):
    """The fix for a text upright where the raw's words lean, or leaning where they stand: its family's face that
    leans (or stands) at its weight, then a skew of what is left (letter_items' skew over the face's own lean, both
    by lean's measure): H2-2's breath balloons' "HAH" lean 22-26° where Capishot's faux italic leans about 12°. A
    text in a face that leans already (`own`) leaning short: the skew of the measured gap (QP2's dn p002 item 1 in
    its Italic was sent to the same Italic at -12°). -> fix, or None (no face to stand in: another font)."""
    leans = abs(l_r) > abs(l_t)
    # (a face that leans leans right)
    face = lean_face(family, style, leans) if (l_r > 0 or not leans) and not (own and leans) else None
    try:
        # (its own file is no other face: Go Boom!'s one file draws its letters leaning, "Go Boom!.ttf" sent again every round)
        face = None if face and face == os.path.basename(layer_font_file({'font': family, 'fontStyle': style})) else face
    except (ValueError, SystemExit):
        pass
    if not leans and not face:
        return None
    word = ' '.join(str(text).split()) or 'HAH'
    sk = flow.lean_over(l_r, P.font_file(agent_font(face)), word, 40) if face else \
        float(np.clip(l_r - l_t, -LEAN_MOST, LEAN_MOST))
    if not face and not sk:
        return None
    put = {**({'font': face} if face else {}), **({'skew': round(sk, 1)} if sk else {})}
    bare = float(np.clip(l_r - l_t, -LEAN_MOST, LEAN_MOST))
    # (and the font it has leaned as much, when its face comes back no better: page_auto's next try)
    return (f'letter_items {{"lang":"{lang}","items":[{{"n":{n},"text":"…",{json.dumps(put)[1:-1]}}}]}} '
            f'(leaning {l_r:+.0f}° like the raw\'s{f"; in its own face: skew {round(bare, 1)}" if face and leans else ""})')


def face_like_raw(ff, text, l_r, alt=None):
    """The face of font `ff`'s family that leans like the raw's letters (`l_r`, lean's measure) where `ff` drawing
    `text` leans otherwise, as lean_fix sends it there: CCVictorySpeech-BoldItalic on upright shouts ->
    CCVictorySpeech-Bold, New Wild Words on leaning words -> Wild Words Italic (Fire Punch q3d: 13 of its 29 problems
    left were these); a family with no such face, the face of `alt` (the item's font hint's family) at its weight, where
    review's fix goes next (CC Wild Words Int Bold Italic has no upright: CCVictorySpeech-Bold). -> (its file name, the
    skew left over) or None (they lean alike, or the library has no such face)."""
    if l_r is None or not str(text or '').strip():
        return None
    path = P.font_file(ff)
    l_t = flow.font_lean(path, text, 40)
    if l_t is None or abs(l_t - l_r) <= LEAN_OFF or max(abs(l_r), abs(l_t)) < 6:
        return None
    fam = next((f for f, p in P.font_index() if P.font_file(p) == path), None)
    leans = abs(l_r) > abs(l_t)
    # (a face that leans leans right)
    if not fam or (leans and l_r <= 0):
        return None
    face = lean_face(fam, os.path.basename(path), leans)
    if not face and leans:
        sib = italic_sibling(fam)
        face = os.path.basename(agent_font(sib)) if sib else None
    if not face and alt and alt != fam:
        face = lean_face(alt, os.path.basename(path), leans)
    if not face:
        return None
    # (in the face that leans already, leaning short: that face, the rest by a skew; Fire Punch q3s p016's shout in
    # CCBackBeat-BoldItalic at 8° where the raw's lean 24°)
    sk = flow.lean_over(l_r, P.font_file(agent_font(face)), text, 40)
    return None if face == os.path.basename(path) and not sk else (face, sk)


def hint_face(h):
    """A font hint's face as a font file name (its family and face: layer_font_file), else its family."""
    try:
        return os.path.basename(layer_font_file({'font': h.get('family'), 'fontStyle': h.get('face')}))
    except (ValueError, SystemExit):
        return h.get('family')


FAUX_ITALIC = 12.0  # degrees Capishot's faux italic leans a face by lean's measure
LEAN_WORD = 'HOLA'  # a face's own lean drawn on these when the OCR read no words of the raw's (its "I…"): straight stems, no diagonal


def raw_words(it):
    """The raw's words of an item as the OCR read them, its unread lines out: '' with no letter."""
    w = ' '.join(str(it.get('text') or '').replace(P.UNREAD, ' ').split())
    return w if re.search(r'\w', w) else ''


def set_lean(layer, words, hint=None):
    """The lean a text layer is set with, by lean's measure: its face drawing `words` (the raw's: the letters'
    shapes lean alike in both), its skew and faux italic. None when it can't tell (no words, its font unknown)."""
    st = layer.get('style') or {}
    if not words or st.get('font_known') is False:
        return None
    try:
        ff = P.font_file(layer_font_file(st, hint))
    except (ValueError, SystemExit):
        return None
    own = flow.font_lean(ff, words.upper(), 40)
    if own is None:
        return None
    a, b, c, d = (layer.get('transform') or [1, 0, 0, 1])[:4]
    return own + flow.tilt_of(a, b, c, d)[1] + (FAUX_ITALIC if st.get('fauxItalic') else 0.0)


def agent_font(name):
    """A library font's path by its file name (agent._font_file_of)."""
    import agent
    return agent._font_file_of(name)


def two_tone(img, m):
    """Whether a mask's letters are coloured letters in a dark outline (SBR's yellow ones in black): a tenth of their
    pixels light and coloured (a black letter's soft edge is grey), a quarter dark. Their strokes' weight is the
    outline's and the fill's together: no measure of bold (SBR's item 7 read 3.12 times the raw's, set lighter)."""
    px = img[m > 0].reshape(-1, 3).astype(np.float32)
    if len(px) < 40:
        return False
    lu = px @ np.array([0.114, 0.587, 0.299], np.float32)
    tint = px.max(1) - px.min(1)
    return float(((lu >= 120) & (tint >= 80)).mean()) >= 0.1 and float((lu <= 80).mean()) >= 0.25


def own_fill_like(layer, fill):
    """Whether a text layer's own fill colour (its style's) is the raw's letters' `fill` (BGR): thin yellow letters
    in a thick black outline measure as the outline's mix ("#3a3602" for SBR's "#dad517", set yellow)."""
    c = str((layer.get('style') or {}).get('color') or '')
    if not re.fullmatch(r'#[0-9a-fA-F]{6}', c):
        return False
    own = np.array([int(c[5:7], 16), int(c[3:5], 16), int(c[1:3], 16)], float)
    return abs(luma(own) - luma(fill)) <= 40 and float(np.abs(own - np.asarray(fill, float)).max()) <= 70


def hexc(c):
    return '#%02x%02x%02x' % tuple(int(v) for v in c[::-1])


def luma(c):
    return 0.114 * float(c[0]) + 0.587 * float(c[1]) + 0.299 * float(c[2])


# ---------------------------------------------------------------- one item

def problem(kind, measure, why, fix):
    return {'kind': kind, 'measure': measure, 'why': why, 'fix': fix}


UNDER_SHARE = flow.UNDER_SHARE  # (of an item's lines, its text over them: its clean is missing)
def rules_out(left, br, lh):
    """What's "left" of the letters, less a box's or panel's frame they crossed: long straight dark runs of the raw (yeo p001 item 15, 193 px of
    its frame called letters still there, a blocker through every round)."""
    if not left.any():
        return left
    L = max(30, int(3 * lh))
    dark = (cv2.cvtColor(br.astype(np.uint8), cv2.COLOR_BGR2GRAY) < 110).astype(np.uint8)
    v, h = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((L, 1), np.uint8)), cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, L), np.uint8))
    # (its whole line: the letters' halos cut it in pieces shorter than a rule)
    run = np.zeros(dark.shape, np.uint8)
    run[:, v.sum(0) >= L] = 1
    run[h.sum(1) >= L, :] = 1
    return left & ~(cv2.dilate(run, np.ones((3, 3), np.uint8)) > 0)


def severity(p, me, proposal=False):
    """A problem's severity, from its kind and the item's measures `me`: 'blocker' (the verdict "no") or 'minor' (a
    note). Minor: letters a little under the raw's height (q10's 0.84 and 0.85, PERFECT), a block smaller than the
    raw's with letters about as tall (a shorter translation: q10's "SÍ…" 0.52 as wide), only a line count unlike the
    raw's (q10's 6 lines for 9), a word cut with a hyphen (the person: "hyphen optional"), a cut breath lettered whole
    ("H…" as "HAA…"), one short line level where
    the raw's small letters tilt (H2-2's "HAA", the person: "casi perfecto"), a proposal of detect's left
    as the raw has it. Everything else, and anything unmeasured, is a blocker."""
    k, of = p['kind'], me.get('of_raw')
    if p.get('must'):
        return 'blocker'
    # (a sign is best effort: the person's eye, not a "no" the tools can't lift)
    if me.get('sign') and k not in ('waiting', 'leftover'):
        return 'minor'
    if p.get('stuck') or p.get('at_most'):
        # (its fix tried and the measure as it was: said_tried; letters at the largest size their balloon fits)
        return 'minor'
    if me.get('apart') and k in ('font', 'weight'):
        # (a letter of a word drawn letter by letter, BLAM: its face is the word's, chosen for all its letters; one
        # letter's stroke against it is a note, and its fix sets the whole word)
        return 'minor'
    if k == 'size':
        if of is None or of >= 1:
            return 'blocker'
        thin = (me.get('width') or 1) < SIZE_THIN
        return 'blocker' if of < SIZE_BLOCK or (of < SIZE_THIN and thin) else 'minor'
    if k == 'block':
        return 'blocker' if of is not None and of < SIZE_THIN else 'minor'
    if k == 'lines':
        parts = [x for x in str(p.get('measure') or '').split('; ') if x]
        return 'minor' if parts and all(re.match(r'\d+ lines where the raw has \d+', x) for x in parts) else 'blocker'
    if k == 'weight' and 'raw_weight' in me and me.get('weight'):
        return 'blocker' if me['weight'] / me['raw_weight'] < LIGHT_BLOCK else 'minor'
    if k in ('hyphen', 'breath') or (k == 'angle' and me.get('line_angle')):
        return 'minor'
    if k == 'untouched' and proposal:
        return 'minor'
    return 'blocker'


OFF_PAGE = 1.5  # raw px of a text's bounds past the page's edge that is a problem


def one_place(pr, n, box, W, H):
    """One word per item on where it goes: `off_centre` beside `off_page` or `panel_cross` gave two calls that undid each other (yeo p001's dx -475 and dx 240, SBR's 64 px
    and -34). The raw's place wins: the middle moved there clears the rest, off_centre alone is said; it doesn't, what crosses is said, with the size first."""
    cen = next((p for p in pr if p['kind'] == 'off_centre'), None)
    out = [p for p in pr if p['kind'] in ('off_page', 'panel_cross')]
    if not cen or not out or box is None:
        return
    dx, dy = [int(v) for v in OFF_MOVE.search(cen['fix']).groups()]
    moved_ = [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]
    panel = next((PANEL_BOX.search(p['measure']) for p in out if p['kind'] == 'panel_cross'), None)
    pb = [int(v) for v in panel.group(1).split(',')] if panel else None
    still = moved_[0] < 0 or moved_[1] < 0 or moved_[2] > W or moved_[3] > H or (pb is not None and (moved_[0] < pb[0] or moved_[1] < pb[1] or moved_[2] > pb[2] or moved_[3] > pb[3]))
    if still:
        pr.remove(cen)
        for p in out:
            p['fix'] = f'edit_text {{"n":{n},"size":…}} smaller or text with \\n and point, then center_in_balloon {{"n":{n}}}: at the raw\'s place, where it belongs, it still crosses'
    else:
        for p in out:
            pr.remove(p)
        cen['measure'] += f" (there it also stops running out: {', '.join(p['kind'] for p in out)})"


ONTO_CLEAR = 6  # raw px a text moved off another's letters or text keeps clear of them


def clear_move(tbox, b, W=None, H=None):
    """The shortest move (dx, dy, raw px) that takes the text's bounds `tbox` off the box `b`, ONTO_CLEAR px clear, along
    one axis and inside the page when its size is known; None when every way leaves the page or is longer than the
    text's own side there (then a smaller size or fewer lines, not a move)."""
    ways = [(0, b[1] - ONTO_CLEAR - tbox[3]), (0, b[3] + ONTO_CLEAR - tbox[1]), (b[0] - ONTO_CLEAR - tbox[2], 0), (b[2] + ONTO_CLEAR - tbox[0], 0)]
    ok = []
    for dx, dy in ways:
        if abs(dy) > tbox[3] - tbox[1] or abs(dx) > tbox[2] - tbox[0]:
            continue
        if W is not None and (tbox[0] + dx < 0 or tbox[2] + dx > W or tbox[1] + dy < 0 or tbox[3] + dy > H):
            continue
        ok.append((abs(dx) + abs(dy), round(dx), round(dy)))
    return min(ok)[1:] if ok else None


def onto_fix(n, tbox, b, W=None, H=None):
    """An onto's fix: the exact move clear of `b`, else a smaller size or fewer lines."""
    mv = clear_move(tbox, b, W, H)
    return (f'edit_text {{"n":{n},"dx":{mv[0]},"dy":{mv[1]}}} (clear of raw px {[round(v) for v in b]}), then look' if mv else
            f'edit_text {{"n":{n},"size":…}} smaller or fewer lines, clear of raw px {[round(v) for v in b]}, then look')


def onto_problems(ctx, it, names, tbox):
    """letter_items' CHECK "onto" that settle left unfixed, and one text over another: an item's texts (`tbox`, raw
    px) over another item's raw lines where its own raw lines keep clear of them (letterfit.onto_lines), or over
    another item's text. Hiyoku p010's «SO IN SHORT…» rewritten by Capibot ended on «YET I HAVE…» and review said
    nothing; it was left in a comment. -> problems."""
    if tbox is None or it.get('sfx'):
        return []
    n = int(it['n'])
    its = {int(o['n']): o for o in ctx.get('all_items') or [] if o.get('n') is not None}
    hit = letterfit.onto_lines(its, it, tbox)
    if hit:
        return [problem('onto', f"its text {[round(v) for v in tbox]} runs onto item {hit[0]}'s letters (raw px {hit[1]}), where the raw's keep clear of them",
                        'one text over another', onto_fix(n, tbox, hit[1], *ctx.get('size', (None, None))))]
    k = ctx['k']
    for x in text_layers(ctx['groups'], ctx['lang'], [x.get('name') for x in ((ctx['groups'].get(f"lang_{ctx['lang']}") or {}).get('children') or [])]):
        b0 = x.get('bounds') or []
        if x.get('name') in names or not x.get('visible', True) or len(b0) != 4 or b0[2] <= 0 or b0[3] <= 0:
            continue
        b = [b0[0] / k, b0[1] / k, (b0[0] + b0[2]) / k, (b0[1] + b0[3]) / k]
        w_, h_ = min(tbox[2], b[2]) - max(tbox[0], b[0]), min(tbox[3], b[3]) - max(tbox[1], b[1])
        if w_ >= 4 and h_ >= 4:
            m = P.fragment_n(x['name'])
            return [problem('onto', f"its text {[round(v) for v in tbox]} runs onto {f'item {m}' if m is not None else 'another'}'s text {[round(v) for v in b]} "
                            f"({round(w_)} x {round(h_)} raw px over each other)", 'one text over another', onto_fix(n, tbox, b, *ctx.get('size', (None, None))))]
    return []


with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'english.txt'), encoding='utf-8') as _fh:
    ENGLISH = frozenset(w for line in _fh if not line.startswith('#') for w in line.split())


def words_lower(text):
    """script.rs words_lower: a text's words, lower case, a word the lettering broke over two lines ("PARTI- CIPANTES") one."""
    return [w.lower() for w in re.split(r'[^\w]|[\d_]', ' '.join((text or '').split()).replace('- ', '')) if w]


def english_laugh(text):
    """script.rs english_laugh: a laugh written the English way (HA HA, FU WA HA HA HA, MWAHAHA, HEHE), its words, or None."""
    words = words_lower(text)

    def syl(w):
        k, n = len(w), 0
        while k >= 2 and w[k - 2] == 'h' and w[k - 1] in 'aeoi':
            k, n = k - 2, n + 1
        return n if k == 0 or (k <= 4 and all(c in 'mwbfuan' for c in w[:k])) else 0

    def alone(w):
        return w in ('ha', 'he', 'ho', 'hah', 'heh')
    run = any(alone(a) and alone(b) and a[:2] == b[:2] for a, b in zip(words, words[1:]))
    return ' '.join(w for w in words if alone(w) or syl(w)) if run or any(syl(w) >= 2 for w in words) else None


def english_left(text, raw, names=()):
    """script.rs english_left: the raw's common English words left in a translated text, the work's names apart."""
    on_raw = ''.join(words_lower(raw))
    out = []
    for w in (x.replace('-', '').lower() for x in re.split(r'[^\w-]|[\d_]', ' '.join((text or '').split()).replace('- ', ''))):
        if w and w in ENGLISH and w in on_raw and w not in names and w not in out:
            out.append(w)
    return out


def kept_names(rules, lang):
    """The glossary's words where the term reads the same translated (script.rs names_known's first part)."""
    out = set()
    for g in (rules or {}).get('glosario') or []:
        t = g.get('traduccion')
        t = t.get(lang) if isinstance(t, dict) else t
        o, t = words_lower(str(g.get('original') or '')), words_lower(str(t or ''))
        if o == t:
            out.update(o)
    return out


def english_problems(ctx, it, words):
    """English left in a Spanish text, what the guion's check `english` says, on the page: a laugh the English way
    (Hiyoku p012's FU WA HA HA HA HA!!, Capibot's own edit_text) in any item, the raw's common English words in a
    spoken one. A name or a kept term (the glossary's) is none. -> problems, each a must: a page with English left is
    not finished."""
    if ctx['lang'] != 'es' or not words:
        return []
    n = int(it['n'])
    laugh = english_laugh(words)
    left = [] if laugh or it.get('sfx') else english_left(words, it.get('text') or '', kept_names(ctx.get('rules'), ctx['lang']))
    if not laugh and not left:
        return []
    said = f'a laugh the English way ({laugh}): Spanish laughs with J (¡JA, JA!, ¡FU WA JA JA!, ¡MUAJAJA!, JEJE)' if laugh else f"the raw's English left: {', '.join(left)}"
    p = problem('english', said, 'the reader sees English in a Spanish page',
                f'edit_text {{"n":{n},"text":"<its words in Spanish>"}} (the guion entry follows); a name stays, then add it to the glossary')
    p['must'] = True
    return [p]


OFF_MOVE = re.compile(r'"dx":(-?\d+),"dy":(-?\d+)')
PANEL_BOX = re.compile(r'panel \[([^\]]+)\]')


def off_page(tbox, W, H):
    """A text's bounds (raw px) past the page: {side: the edge it crosses most, by: px, dx, dy: the move back onto
    the page (2 px in), fits: whether it fits the page at all}, or None."""
    if tbox is None:
        return None
    past = {'left': -tbox[0], 'top': -tbox[1], 'right': tbox[2] - W, 'bottom': tbox[3] - H}
    side = max(past, key=past.get)
    if past[side] <= OFF_PAGE:
        return None
    dx = 2 - tbox[0] if tbox[0] < 0 else (W - 2 - tbox[2] if tbox[2] > W else 0)
    dy = 2 - tbox[1] if tbox[1] < 0 else (H - 2 - tbox[3] if tbox[3] > H else 0)
    return {'side': side, 'by': round(past[side]), 'dx': round(dx), 'dy': round(dy),
            'fits': tbox[2] - tbox[0] <= W - 4 and tbox[3] - tbox[1] <= H - 4}


OUT_WAIT = 0.1  # share of a text's letters outside its balloon that is a problem while Manga LaMa waits


def outside_room(raw1, it, cr, shp, k, tm, n):
    """A text whose block leaves its item's balloon (or room: flow.room_inside) where the raw's lines are inside it,
    measured on the text alone while Manga LaMa waits (review_item's own crossing check needs the clean): a problem,
    or None. `tm`: the text's letters in the crop `cr` (raw px) of the views (shape `shp`, k px per raw px)."""
    if tm.sum() < 30 * k * k:
        return None
    inside = flow.balloon_inside(raw1, it) if it['kind'] == 'balloon' else None
    room = inside if inside is not None else flow.room_inside(raw1, it)
    if room is None:
        return None
    # (its holes filled: the light of the balloon has the raw's letters and a see-through balloon's sign as holes)
    room = room.astype(np.uint8)
    cs, _ = cv2.findContours(room, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(room, cs, -1, 1, -1)
    bb = it.get('balloon_box')
    if bb and it['kind'] == 'balloon':
        # (a see-through balloon over a sign: its light found as pieces of a band along the outline, L4-5's 6; the
        # ellipse of detect's balloon box then)
        x0, y0, x1, y1 = [int(round(float(v))) for v in bb]
        oval = np.zeros_like(room)
        cv2.ellipse(oval, ((x0 + x1) // 2, (y0 + y1) // 2), (max(1, (x1 - x0) // 2), max(1, (y1 - y0) // 2)), 0, 0, 360, 1, -1)
        if room.sum() < 0.5 * oval.sum():
            room = oval
    ins = cv2.resize(room[cr[1]:cr[3], cr[0]:cr[2]].astype(np.uint8), (shp[1], shp[0]), interpolation=cv2.INTER_NEAREST)
    filled = cv2.dilate(ins, np.ones((int(6 * k) | 1,) * 2, np.uint8)) > 0
    out_t = int((tm & ~filled).sum())
    if out_t < OUT_WAIT * tm.sum():
        return None
    # (the raw's block: detect's lines of it, not the lettering found around it, a sign's letters behind a see-through
    # balloon and its outline: 42762 px "outside" for 12983 of the text)
    lines = it.get('lines') or [it['text_box']]
    ln = np.zeros(room.shape[:2], bool)
    for x0, y0, x1, y1 in lines:
        ln[int(y0):int(y1), int(x0):int(x1)] = True
    big = cv2.dilate(room, np.ones((13, 13), np.uint8)) > 0
    if ln.sum() and (ln & ~big).sum() > 2 * OUT_WAIT * ln.sum():
        return None  # (the raw's letters leave the balloon too)
    return problem('outline_cross', f'{round(out_t / (k * k))} px of its letters ({round(out_t / tm.sum() * 100)}%) outside the balloon',
                   'its block is not inside its balloon, where the raw\'s is',
                   f'edit_text {{"n":{n},"text":"…"}} with its text alone (lettered again: its lines broken like the raw\'s block, in its balloon)')


def text_layers(groups, lang, names):
    kids = ((groups or {}).get(f'lang_{lang}') or {}).get('children') or []
    return [x for x in kids if x.get('name') in names and x.get('kind') == 'Type']


def steady_angle(ctx, it, a_r):
    """The raw's tilt of an item as the page's first review measured it (memo's `raw_angles`, by item and box): the raw doesn't
    turn, a measure that moved past ANGLE_OFF since is no measure (None: no angle said). Its letters as the clean took them
    change with each clean and read +12° one review and 0° the next, so review sent a level text to +12° and then back (the
    letterer's bug 11, una obra de prueba p030)."""
    seen = ctx.setdefault('raw_angles', {})
    key = f"{int(it['n'])}:{','.join(str(int(round(float(v)))) for v in it['text_box'])}"
    if key not in seen:
        seen[key] = round(float(a_r), 1)
        ctx['raw_angles_new'] = True
        return a_r
    return a_r if abs(float(a_r) - float(seen[key])) <= ANGLE_OFF else None


def mask_tilt(m):
    """A mask's lettering tilt (degrees, + clockwise): agent.line_tilt's projection profile on its big pieces. None
    with too little lettering."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n < 2:
        return None
    hs = st[1:, cv2.CC_STAT_HEIGHT]
    big = np.percentile(hs, 90)
    keep = np.zeros(n, bool)
    keep[1:] = (hs >= 0.5 * big) & (st[1:, cv2.CC_STAT_AREA] >= 30)
    ys, xs = np.nonzero(keep[lab])
    # (lines of a few letters stacked, "ASÍ" over "ES…": their profile tilts any way; a line 4 letters long at least)
    if len(xs) < 100 or np.ptp(xs) < 4 * big:
        return None
    if len(xs) > 6000:
        k = np.random.default_rng(0).choice(len(xs), 6000, replace=False)
        xs, ys = xs[k], ys[k]
    pts = np.stack([xs - xs.mean(), ys - ys.mean()], 1).astype(np.float32)
    best = (-1.0, 0.0)
    for deg in np.arange(-25, 25.01, 1.0):
        t = np.radians(deg)
        r = -pts[:, 0] * np.sin(t) + pts[:, 1] * np.cos(t)
        hist = np.bincount((r - r.min()).astype(int))
        sc = float((hist.astype(np.float64) ** 2).sum())
        if sc > best[0]:
            best = (sc, deg)
    # (the search's end is no peak: no angle to speak of, 15 approved pages' level text read "against the raw's -25°")
    return float(best[1]) if abs(best[1]) < 25 else None


BLOCK_LINE_MAX = 500  # raw px: the tallest line of lettering block_style measures


def block_style(img, m, s):
    """fontpick.measure_block on a crop's lettering (mask `m`: its lines found as runs of rows) -> its style (raw
    px: cap, slant, ...) or None."""
    import fontpick
    bb = bbox(m)
    if bb is None:
        return None
    rows = m.sum(1) > 0
    lines, a = [], None
    for i, on in enumerate(list(rows) + [False]):
        if on and a is None:
            a = i
        elif not on and a is not None:
            if i - a >= 4 * s:
                lines.append([int(bb[0] / s), int(a / s), int(np.ceil(bb[2] / s)), int(np.ceil(i / s))])
            a = None
    # (a "line" that tall is the drawing, on a page with no clean to tell it from the letters: no measure. It took 90 s a try, one
    # page 6 minutes, its erosions as wide as the line)
    if any(b[3] - b[1] > BLOCK_LINE_MAX for b in lines):
        return None
    box = [int(bb[0] / s), int(bb[1] / s), int(np.ceil(bb[2] / s)), int(np.ceil(bb[3] / s))]
    return fontpick.measure_block(img, lines or [box], box, s)


def unstacked(it, layers):
    """Where the raw stacks its letters one under the other (flow.raw_columns: Fire Punch p012's "WHAT?" down a thin balloon) and its texts don't:
    a line of more than one letter across. -> the measure in words, or None."""
    cols = flow.raw_columns(it) if layers else None
    if not cols:
        return None
    wide = [ln for x in layers for ln in str(x.get('text') or '').split('\n') if len(re.sub(r'[.,:;…]', '', ln.strip())) > 1]
    if not wide:
        return None
    return f'{len(wide)} line{"s" if len(wide) > 1 else ""} across ("{wide[0].strip()[:20]}") where the raw has {len(cols)} column{"s" if len(cols) > 1 else ""} of a letter a line'


SOLID_LEFT = 0.06  # a solid mark left of a sound's letter at least this many letter heights across (a bar, a leg; a stroke LaMa drew is thinner)


def solid_left(raw1, clean, read, it, cr, shp, k):
    """A sound's letters drawn solid (textmask.solid_letters, from the raw's pieces `read`) still dark on the `clean` (the item's crop `cr` of the
    views, `shp`, k view px a raw px), what's left solid of them only. -> bool, the crop's view px."""
    own = textmask.item_mask(read[0], it, read[2], 0, raw1)
    if own is None:
        return np.zeros(shp[:2], bool)
    g1 = cv2.cvtColor(raw1, cv2.COLOR_BGR2GRAY) if raw1.ndim == 3 else raw1
    ink = (own & (g1 < textmask.SOLID_INK))[cr[1]:cr[3], cr[0]:cr[2]].astype(np.uint8)
    ink = cv2.resize(ink, (shp[1], shp[0]), interpolation=cv2.INTER_NEAREST) > 0
    gc = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY) if clean.ndim == 3 else clean
    still = (ink & (gc < textmask.SOLID_INK)).astype(np.uint8)
    ko = max(3, int(round(SOLID_LEFT * textmask.letter_height(it) * k))) | 1
    # (a letter's foot cut by the page's edge is as thick as it is past it: THOK's legs left as blobs along the page's foot, half a
    # bar high, were opened away)
    still = cv2.copyMakeBorder(still, ko, ko, ko, ko, cv2.BORDER_REPLICATE)
    return cv2.morphologyEx(still, cv2.MORPH_OPEN, np.ones((ko, ko), np.uint8))[ko:-ko, ko:-ko] > 0


def duplicates(layers, lang, n):
    """Two visible text layers of one item with the same words: one of them is left over (a text lettered again over
    itself, a copy; Fire Punch c1 needed a person to find them). -> [problem] for each extra one."""
    seen, out = {}, []

    def apart(a, b):
        # (side by side, not one over the other: a sound lettered letter by letter, R R R R, Fire Punch c005 p133)
        p, q = a.get('bounds'), b.get('bounds')
        if not p or not q or len(p) != 4 or len(q) != 4:
            return False
        o = max(0, min(p[2], q[2]) - max(p[0], q[0])) * max(0, min(p[3], q[3]) - max(p[1], q[1]))
        return o < 0.3 * max(1, min((p[2] - p[0]) * (p[3] - p[1]), (q[2] - q[0]) * (q[3] - q[1])))
    for x in layers:
        w = ' '.join(str(x.get('text') or '').upper().split())
        if not w:
            continue
        twin = next((y for y in seen.get(w, []) if not apart(x, y)), None)
        if twin is not None:
            out.append(dict(problem('duplicate', f"{x.get('name')} has the same words as {twin.get('name')}", 'the text shows twice, one over the other',
                                    f'delete_text {{"lang":"{lang}","name":"{x.get("name")}"}}'), severity='blocker', items=[n]))
        else:
            seen.setdefault(w, []).append(x)
    return out


def review_item(ctx, it):
    """One item reviewed (see the module). -> {n, kind, problems, measures, crop (raw px)}."""
    lang, k = ctx['lang'], ctx['k']
    raw1 = ctx['raw1']  # (the raw file, raw px: detect's, the balloon's and the panel's measures)
    H1, W1 = raw1.shape[:2]
    n = int(it['n'])
    tb = [float(v) for v in it['text_box']]
    sfx = bool(it.get('sfx')) or it['kind'] != 'balloon'
    out = {'n': n, 'kind': 'sfx' if it.get('sfx') else it['kind'], 'problems': [], 'measures': {}, 'box': [int(round(v)) for v in tb],
           **({'column': True} if flow.side_column(it, '') else {})}
    pr, me = out['problems'], out['measures']
    names = list((it.get('texts') or {}).get(lang) or [])
    layers = [x for x in text_layers(ctx['groups'], lang, names) if x.get('visible', True)]
    out['words'] = ' '.join(' '.join(str(x.get('text') or '') for x in layers).upper().split())
    pr.extend(english_problems(ctx, it, out['words']))
    pr.extend(duplicates(layers, lang, n))
    if layers and (layers[0].get('style') or {}).get('size'):
        out['size'] = float(layers[0]['style']['size'])  # (unlike_fonts: the same words alike set at one size)
    cleans = list(it.get('cleaned') or [])
    waits = [w['name'] for w in ctx['waiting'] if P.fragment_n(w.get('name') or '') == n or w.get('n') == n or overlap(w.get('box'), tb, ctx['k']) >= 0.3]
    pending = n in ctx.get('pending', ())  # (its clean belongs to later: the type alone is judged, on the ground with its letters out)
    tbox = None  # the texts' bounds, raw px
    for x in layers:
        b = x.get('bounds') or []
        if len(b) == 4 and b[2] > 0 and b[3] > 0:
            bb = [b[0] / k, b[1] / k, (b[0] + b[2]) / k, (b[1] + b[3]) / k]
            tbox = bb if tbox is None else [min(tbox[0], bb[0]), min(tbox[1], bb[1]), max(tbox[2], bb[2]), max(tbox[3], bb[3])]
    un = unstacked(it, layers)
    if un:
        pr.append(problem('stack', un, "the raw's letters stand one under the other, a letter a line", f'letter_items {{"items":[{{"n":{n},"text":"…"}}]}} '
                          '(its words with no breaks of yours: stacked like the raw, each letter and each ¡ ¿ ! ? … a line, at the raw\'s letter size)'))
    off = off_page(tbox, W1, H1)
    if off:
        # (letters past the page's edge are cut on the page: H2-3's stacked "Menu.1●FIN" ran off its bottom)
        pr.append(problem('off_page', f"the text runs {off['by']} raw px past the page's {off['side']} edge, bounds {[round(v) for v in tbox]}",
                          'its letters are cut where the page ends',
                          f'edit_text {{"n":{n},"dx":{off["dx"]},"dy":{off["dy"]}}}' if off['fits'] else
                          f'edit_text {{"n":{n},"size":…}} smaller (it is bigger than the page), then dx/dy onto it'))
    # the item's crop of the views (their px: k per raw px), every mask in it
    span = tb if tbox is None else [min(tb[0], tbox[0]), min(tb[1], tbox[1]), max(tb[2], tbox[2]), max(tb[3], tbox[3])]
    cr = flow.pad(span, 0.4, 12, W1, H1)
    out['crop'] = [int(v) for v in flow.pad(span, 0.25, 12, W1, H1)]
    X0, Y0 = int(cr[0] * k), int(cr[1] * k)
    sl = (slice(Y0, int(cr[3] * k)), slice(X0, int(cr[2] * k)))
    rawv, clean, final = ctx['rawv'][sl], ctx['clean'][sl], ctx['final'][sl]
    shp = rawv.shape

    def local(box, g=0.0, least=0):
        x0, y0, x1, y1 = flow.pad(box, g, least, W1, H1) if g or least else box
        return box_mask(shp, [x0 * k - X0, y0 * k - Y0, x1 * k - X0, y1 * k - Y0])

    def to_raw(b):
        return None if b is None else [round((b[0] + X0) / k), round((b[1] + Y0) / k), round((b[2] + X0) / k), round((b[3] + Y0) / k)]
    kk = k * k
    near_tb = local(tb, 0.25, 4)
    zone = local(tb, 0.35, 6)
    lm = (P.lettering_mask(rawv, zone.astype(np.uint8), max(1, int(round(k)))) > 0) & near_tb
    gone = changed(rawv, clean, zone)
    near_gone = cv2.dilate(gone.astype(np.uint8), np.ones((int(4 * k) | 1,) * 2, np.uint8)) > 0
    # the raw's letters the clean left as they were, both seen a little blurred: screentone redrawn by Manga LaMa has
    # other dots but the same grey, a letter left keeps its colour off the ground
    g0, spread0 = flow.item_ground(raw1, it)
    kb = int(2 * k) | 1
    br, bc = [cv2.GaussianBlur(x, (kb, kb), 0).astype(np.int16) for x in (rawv, clean)]
    left = lm & (np.abs(bc - br).max(2) <= 25) & (np.abs(br - np.asarray(g0, np.int16)).max(2) > max(50, spread0 + 15))
    left &= np.abs(clean.astype(np.int16) - rawv.astype(np.int16)).max(2) <= DIFF
    plain = flow.plain_ground(raw1, tb) or (it['kind'] == 'balloon' and flow.balloon_plain(raw1, tb))
    if plain:
        # (on a plain ground the clean is the ground: a letter the clean only faded, grey where the raw's was black, is
        # left too; CMP3-sonnet's "ails»" under its new «Prevails», a remnant review passed)
        left |= lm & (np.abs(bc - br).max(2) > 25) & (np.abs(bc - np.asarray(g0, np.int16)).max(2) > max(FADED, spread0 + 20))
    else:
        # (on screentone a redrawn dot matches the raw's outline here and there: a letter left is solid)
        ko = max(3, int(round(0.06 * float((it.get('hint') or {}).get('letter_height') or (tb[3] - tb[1])) * k))) | 1
        left = cv2.morphologyEx(left.astype(np.uint8), cv2.MORPH_OPEN, np.ones((ko, ko), np.uint8)) > 0
    ins = None
    if it['kind'] == 'balloon':
        ins1 = flow.balloon_inside(raw1, it)
        if ins1 is not None:
            ins = cv2.resize(ins1[cr[1]:cr[3], cr[0]:cr[2]].astype(np.uint8), (shp[1], shp[0]), interpolation=cv2.INTER_NEAREST) > 0
    if ins is not None:
        # (in a balloon: every letter of the raw inside it, around the raw's letters: its outline is none)
        left &= ins & local(tb, 0.08, 3)
    elif cleans:
        # (on the art: the raw's letters inside the item's letters' box, or those the clean took a part of: it
        # stopped short there; the drawing beside them is none)
        n_, lab, st, _ = cv2.connectedComponentsWithStats(lm.astype(np.uint8), connectivity=8)
        if n_ > 1:
            part = np.bincount(lab[gone & lm], minlength=n_) / np.maximum(1, np.bincount(lab.ravel(), minlength=n_))
            bx0, by0, bx1, by1 = tb[0] * k - X0, tb[1] * k - Y0, tb[2] * k - X0, tb[3] * k - Y0
            within = (st[:, 0] >= bx0 - 2) & (st[:, 1] >= by0 - 2) & (st[:, 0] + st[:, 2] <= bx1 + 2) & (st[:, 1] + st[:, 3] <= by1 + 2)
            ok_ = (part >= 0.3) | within
            ok_[0] = False
            left &= ok_[lab]
        # (and only within the letters' box: a drawn white splash the clean took a corner of is the art, CMP2's SPLASH
        # over the hair, 2038 px "left" and a mask over the drawing proposed every pass)
        left &= local(tb, 0.08, 3)
    if not plain and ins is None:
        # (light letters in a dark outline over the drawing: only their shape, the drawing's own white and strokes
        # through the box are none; CMP4's SPLASH counted the hair and the splash under it as raw letters)
        of = flow.outlined_fill_ink(raw1, it)
        if of is not None:
            left &= cv2.resize(of[cr[1]:cr[3], cr[0]:cr[2]].astype(np.uint8), (shp[1], shp[0]), interpolation=cv2.INTER_NEAREST) > 0
    # (a solid dark block next to the letters, the wall a sound effect runs behind, is no letter: what survives an
    # opening wider than a letter's stroke goes; nor a piece much taller than a letter, a balloon's outline)
    lh0 = float((it.get('hint') or {}).get('letter_height') or (tb[3] - tb[1]))
    n_, lab, st, _ = cv2.connectedComponentsWithStats(left.astype(np.uint8), connectivity=8)
    if n_ > 1:
        tall = st[:, cv2.CC_STAT_HEIGHT] > 1.8 * lh0 * k
        tall[0] = False
        left &= ~tall[lab]
    kw = int(max(5, 0.4 * lh0 * k)) | 1
    blocks = cv2.morphologyEx(left.astype(np.uint8), cv2.MORPH_OPEN, np.ones((kw, kw), np.uint8))
    left &= ~(cv2.dilate(blocks, np.ones((5, 5), np.uint8)) > 0)
    left = rules_out(left, br, lh0 * k)
    left = specks_out(left, int(8 * kk))
    total = int(lm.sum())
    # (the model read the clean: its letters there are what's left, the code's guess is for a server without it: 80 false alarms on 38 approved pages)
    read = ctx.get('on_clean')
    # (only for an item the model has letters of on the raw: one it read none of, p012's lone "I…", it can't say gone; the code's measure says it)
    read = read if read is not None and int(n) in set(read[2].values()) else None
    if ctx.get('read_later'):
        # (read when nothing waits: the clean changes with each landing, and a page still waiting is no verdict)
        left = np.zeros(left.shape, bool)
    elif read is not None:
        m_ = textmask.left_on_clean(read[0], read[1], it, read[2])
        left = np.zeros(left.shape, bool)
        if m_ is not None:
            sub = m_[cr[1]:cr[3], cr[0]:cr[2]].astype(np.uint8)
            left = cv2.resize(sub, (shp[1], shp[0]), interpolation=cv2.INTER_NEAREST) > 0
        if it.get('sfx') and cleans:
            # (a sound's solid letters still dark where the raw had them: the model reads no letter in a T's bar or an
            # H's legs left alone, Fire Punch p001's THOK beside its new ¡TOC!)
            left |= solid_left(raw1, clean, read, it, cr, shp, k)
    k_left = int(left.sum())
    me['left'] = round(k_left / max(1, total), 3)
    if it.get('sign'):
        me['sign'] = True
    if waits:
        out['_waits'] = waits
        held = [w for w in waits if w.endswith(' (held)')]
        pr.append(problem('waiting', f"{', '.join(waits)} waiting for Manga LaMa", 'the raw shows there until a GPU worker runs it',
                          LAMA_WAIT) if not held else
                  problem('waiting', f"{', '.join(waits)} held for your look before Manga LaMa", 'the raw shows there until the mask is decided', HELD_WAIT))
    elif not cleans and not names and it.get('in_art'):
        me['in_art'] = it['in_art']  # (lettering drawn in the art: it stays, as the raw has it)
        return out
    elif not cleans and not names and it.get('sign'):
        pr.append(problem('untouched', 'no clean, no text', "a drawn sign's word: the raw's letters are still on the page",
                          f'clean_items {{"items":[{n}]}} and letter_items {{"items":[{{"n":{n},"text":"…"}}]}}'))
    elif not cleans and not names:
        # (the clean has no text at all: a text that reads the same in the language is cleaned and lettered again)
        if it.get('translate'):
            pr.append(problem('untouched', 'no clean, no text', f"{it['translate']}: the raw's letters are still on the page",
                              f'page_auto with its text, or clean_items {{"items":[{n}]}} and letter_items {{"items":[{{"n":{n},"text":"…"}}]}}'))
        elif it.get('sure') is False:
            out['proposal'] = True
            pr.append(problem('untouched', 'no clean, no text', 'detect proposed it (sure: false): the raw\'s letters are still on the clean, or it is not lettering',
                              f'not lettering: measure detect {{"reject":[{n}]}}; lettering: clean_items {{"items":[{n}]}} and letter_items '
                              '(the same text when it reads the same in the language)'))
        else:
            pr.append(problem('untouched', 'no clean, no text', 'the raw\'s letters are still on the clean',
                              f'its text: letter_items {{"items":[{{"n":{n},"text":"…"}}]}}' if pending else f'clean_items {{"items":[{n}]}}, then letter_items {{"items":[{{"n":{n},"text":"…"}}]}}: a text that reads the '
                              'same in the language (a name, a "Nyan~") is lettered again with the same text, like the raw'))
        return out
    elif not pending and (k_left >= textmask.LEFT_AREA * kk if read is not None else total >= 40 * kk and k_left > max(LEFT_PX * kk, LEFT_LETTER * (lh0 * k) ** 2) and int(n) not in (ctx.get('land_masks') or ())):
        # (a see-through item's clean keeps the raw's drawing between its letters: see_through_problems reads what's left of them)
        at = to_raw(bbox(left))
        # (its fix's shape within the letters' box too: never a mask over the drawing around them)
        tb_p = flow.pad(tb, 0.1, 3, W1, H1)
        pad_at = [max(a_, b_) for a_, b_ in zip(flow.pad(at, 0.3, 3, W1, H1)[:2], tb_p[:2])] + \
                 [min(a_, b_) for a_, b_ in zip(flow.pad(at, 0.3, 3, W1, H1)[2:], tb_p[2:])]
        # (and off a panel border beside them: a mask over it is one more call to take it out)
        pad_at = flow.off_rules(raw1, pad_at, at)
        # (on a see-through ground a fill leaves patches and ghosts: Manga LaMa there too)
        draft = (ctx.get('draft_masks') or {}).get(int(n))
        # (a big sound drawn solid: cleaned in pieces it comes back as blobs and broken letters, Fire Punch p001's THOK; the whole
        # word again, outline and halo, from the raw)
        whole = it.get('sfx') and textmask.solid_word(raw1, it) is not None
        fix = (f'ai_remove {{"mask":"{draft}"}} (its mask was proposed and never queued: that is why these letters are still there)' if draft and not whole else
               f'remove_clean of every clean of item {n} (the raw back there), then ai_mask {{"n":{n},"from":"letters"}} (the whole word, every '
               'letter with its outline and halo), check it, then ai_remove {"mask":"<id>"}; never a piece at a time' if whole else
               f'clean_zone {{"n":{n},"shapes":[{pad_at}],"method":"fill"}}' if plain and flow.see_through(raw1, it) is None else
               f'ai_mask {{"n":{n},"shapes":[{pad_at}],"from":"letters"}}, check it, then ai_remove {{"mask":"<id>"}}')
        pr.append(problem('leftover', f'{round(k_left / kk)} px of the raw\'s letters still on the clean, raw px {at}',
                          'original text visible (painted magenta on review\'s picture)', fix))
        out['_left'] = [(X0, Y0, left, 1.0)]

    # (a ghost on a white ground: the letters' shape left a hair off white, 240 to 253, where a fill only faded them;
    # the eye sees it on a screen, the measures above call it ground. Fire Punch's agents built their own check for it)
    if plain and min(g0) >= 245 and not ctx.get('read_later') and not on_tone(raw1, tb):
        cv = clean.astype(np.int16)
        lo = cv.min(2)
        ghost = cv2.dilate(lm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        # (darker than the ground itself by a little, a JPEG raw's white is rarely 255; and than what lies right around
        # it, so a fill's smooth shading is no ghost: only what has the letters' strokes)
        kb_ = max(9, int(1.2 * float((it.get('hint') or {}).get('letter_height') or 20) * k)) | 1
        around = cv2.medianBlur(np.clip(lo, 0, 255).astype(np.uint8), min(kb_, 99)).astype(np.int16)
        ghost &= (lo >= 200) & (lo <= min(min(g0), 254) - 3) & (around - lo >= 4) & local(tb, 0.08, 3)
        if ins is not None:
            ghost &= ins
        ghost = specks_out(ghost, int(6 * kk))
        g_px = int(ghost.sum())
        if g_px > 80 * kk and not out.get("_left"):
            ys, xs = np.nonzero(ghost)
            gb = to_raw([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            pr.append(problem('leftover', f'{round(g_px / kk)} px of a grey ghost of the raw\'s letters (a hair off white) on the clean, raw px {gb}',
                              'the letters\' shape shows faint grey on the white ground',
                              f'clean_zone {{"n":{n},"shapes":[{gb}],"method":"flat"}} (the whole zone the plain white around it)'))
            out['_left'] = [(X0, Y0, ghost, 1.0)]

    # our text over the raw's letters as they were: the page reads two texts at once, whatever else the measures say
    # (p2's Haiku: item 12's clean taken back, a mask never queued, and review said only `colour`)
    me['under'] = flow.lines_untouched(rawv, clean, tb, it.get('lines'), X0, Y0, k)
    if names and not waits and not pending and me['under'] >= UNDER_SHARE:
        draft = (ctx.get('draft_masks') or {}).get(int(n))
        pr[:] = [p for p in pr if p['kind'] != 'leftover']
        pr.append(dict(problem('leftover', f"our text lies over the raw's letters: {round(100 * me['under'])}% of their lines have no clean at all, raw px {[int(v) for v in tb]}",
                               'two texts read at once: its clean is missing',
                               f'ai_remove {{"mask":"{draft}"}} (its mask was made and never queued)' if draft else
                               f'clean_items {{"items":[{n}],"redo":true}}'), must=True))
        out['_left'] = [(X0, Y0, lm & local(tb, 0.08, 3), 1.0)]

    # a stain on a plain ground where the letters were
    if plain and cleans and not waits and int(n) not in (ctx.get('land_masks') or ()):
        off = (np.abs(clean.astype(np.int16) - np.asarray(g0, np.int16)).max(2) > max(45, spread0 + 25)) & gone & ~lm
        off &= ~(cv2.dilate(left.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        # (a border or a straight line of the raw the clean continued through the letters' gap is the drawing, no stain)
        off &= ~line_kept(ctx['rawv'], ctx['clean'], g0, max(45, spread0 + 25), (X0, Y0), shp[:2], k)
        off = specks_out(off, int(STAIN_PX * kk))
        if off.sum() >= STAIN_PX * kk:
            at = to_raw(bbox(off))
            pr.append(problem('stain', f'{round(off.sum() / kk)} px off the ground\'s colour where the letters were, raw px {at}',
                              'a patch the clean left (a bump, a smudge)', f'clean_zone {{"n":{n},"shapes":[{flow.pad(at, 0.3, 3, W1, H1)}],"method":"fill"}}'))

    # a fill past the balloon's inside: its outline and the drawing beyond painted over (L3-2's "YOU'RE PERCEPTIVE…",
    # white rectangles over the green coat past it)
    # (not Manga LaMa's result on a see-through mask: only its letters and their rim landed, a letter across the frame redrawn there; p2: 133 and 157 px, dismissed or obeyed into a page with no clean)
    if cleans and not waits and int(n) not in (ctx.get('land_masks') or ()):
        room1 = flow.room_inside(raw1, it)
        if room1 is not None:
            insv = cv2.resize(room1[cr[1]:cr[3], cr[0]:cr[2]].astype(np.uint8), (shp[1], shp[0]), interpolation=cv2.INTER_NEAREST)
            insv = cv2.dilate(insv, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(6 * k) | 1,) * 2)) > 0
            # (the outline itself, dark, where the letters touch it is no drawing past it: Death Note's judged page)
            past = gone & ~insv & (cv2.cvtColor(rawv, cv2.COLOR_BGR2GRAY) > 90) & \
                (np.abs(rawv.astype(np.int16) - np.asarray(g0, np.int16)).max(2) > 45)
            # (only what runs on from its inside: a neighbour balloon's clean in the zone is that one's)
            n_, lab_ = cv2.connectedComponents(past.astype(np.uint8), connectivity=8)
            if n_ > 1:
                near_in = cv2.dilate(insv.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                on = np.unique(lab_[past & near_in])
                past = np.isin(lab_, on[on > 0])
            # (a patch, not a sliver along the outline: f3's 31 px strip of the edge's antialiasing; L3-2's coat 66)
            past = specks_out(past, int(STAIN_PX * kk))
            if past.sum() >= OUTSIDE_PX * kk:
                at = to_raw(bbox(past))
                pr.append(problem('outside', f'{round(past.sum() / kk)} px painted past the balloon\'s inside, raw px {at}',
                                  'the clean took its outline or the drawing beyond it',
                                  f'clean_items {{"items":[{n}],"redo":true}}'))

    if cleans and not waits and not any(p['kind'] == 'leftover' for p in pr):
        st = flow.see_through(raw1, it)
        if st is not None:
            pr.extend(see_through_problems(raw1, clean if k == 1 else cv2.resize(clean, (cr[2] - cr[0], cr[3] - cr[1]), interpolation=cv2.INTER_AREA),
                                           it, st, cr, me, int(n) in (ctx.get('land_masks') or ()), (ctx.get('veils') or {}).get(int(n)), landed_mask(ctx, n, cr), read is not None or bool(ctx.get('read_later'))))

    if cleans and not waits and not plain:
        # a fill that came out a blur where the ground has detail (Your Eyes Only's see-through balloons, 81 of the 101 found on
        # 304 pages: Manga LaMa's; DN p002's skyscraper band)
        kr = max(1.0, W1 * k / 1500)
        # (what the clean touched, a faint redraw too: Manga LaMa on a soft ground changes it by less than DIFF)
        bl = blur_measure(rawv, clean, fill_region(cv2.morphologyEx(((np.abs(rawv.astype(np.int16) - clean.astype(np.int16)).max(2) > 6) & (zone > 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), k), kr)
        sm, per = smear(rawv, clean, gone, k) if ins is None and it['kind'] != 'balloon' else (None, None)
        if bl:
            me['blur'] = bl['ratio']
        if sm is not None or blurred(bl):
            over = sm if sm is not None else box_mask(gone.shape, bl['box'])
            at = to_raw(bbox(over))
            said = (f"detail {bl['ratio']} of the ground's (under {BLUR_CUT} is a blur), a smooth zone of {bl['blob_px']} px, raw px {at}" if bl and blurred(bl) else
                    f'{round(sm.sum() / kk)} px of the fill far less detailed than the drawing around it, raw px {at}')
            st_ = flow.see_through(raw1, it)
            how = None if st_ is not None or sm is None else smear_fix(rawv, gone, sm, k)
            landed = st_ is not None and ctx.get('land_masks') and int(n) in ctx['land_masks']
            deep = ran_deep(ctx, it) if st_ is None and how is None and not (bl and bl['computed']) else None
            # (a big mask Manga LaMa ran once, before its passes 2 and 3 were: queued again it runs them all)
            once = ran_once(ctx, it) if st_ is None and not deep and not (bl and bl['computed']) else None
            if once:
                how = 'again'
            if deep:
                # (the mask that ran, not the ground: its holes far deeper than the letters' strokes)
                said += f"; its mask {deep[0]} ran {deep[1]:.0f} px deep where the letters' strokes are {deep[2]:.0f}: Manga LaMa fills a hole that deep flat"
                how = 'deep'
            p_ = problem('blur', said, 'the clean left a smooth zone where the raw has a drawing or a tone',
                         'nothing better to do by tool: Manga LaMa drew all it could of what a see-through balloon hides, on a mask made for it; '
                         'keep it, and say so in your note (or redraw it by hand in the editor)' if landed else
                         f'clean_items {{"items":[{n}],"redo":true}} (a see-through ground: a new AI mask, queued at once, only the letters and '
                         'their rim take Manga LaMa\'s pixels, the drawing between them stays the raw\'s)' if st_ is not None else
                         f'ai_remove {{"mask":"{once}"}}: the same mask queued again, its result replaces this clean; a mask this big Manga LaMa redraws in three passes '
                         '(the mask; again where it came out smooth, the first fill round it; then the rest, round the second\'s), the drawing goes on through it '
                         '(never a smaller mask or one per letter: they come out white or with black blots)' if how == 'again' else
                         f'remove_clean of that clean, then clean_zone {{"n":{n},"shapes":[{flow.pad(at, 0.1, 3, W1, H1)}],"method":"pattern"}} '
                         f'(the ground repeats{f" every {round(per / k)} raw px" if per else ""}: its own copies fill it)' if how == 'pattern' else
                         f'remove_clean of that clean, then a smaller mask: ai_mask {{"n":{n},"shapes":[{flow.pad(at, 0.1, 3, W1, H1)}],"from":"letters","grow":2}} '
                         '(the letters alone, little of the drawing around), check it, then ai_remove {"mask":"<id>"}' if how == 'mask' else
                         f'remove_clean of that clean, then the letters\' mask: ai_mask {{"n":{n},"from":"letters","grow":2}} (its strokes alone, Manga LaMa '
                         'redraws the ground between them from what it sees beside), check it, then ai_remove {"mask":"<id>"}' if how == 'deep' else
                         f'clean_items {{"items":[{n}],"redo":true}} (a computed fill on a ground with detail: Manga LaMa on an AI mask instead, queued at once)' if bl and bl['computed'] else
                         'no tool does better here: the mask was already the letters and the ground repeats too little to copy; say it in your note, '
                         'or in the editor clone the drawing from beside it over the zone, or redraw it')
            if landed:
                p_['at_most'] = True
            elif bl and bl['computed'] and not bl['from_ring'] and st_ is None and how is None:
                p_['redo'] = True
            pr.append(p_)

    if not names:
        pr.append(problem('no_text', f'no text in {lang}', 'cleaned but not lettered: the reader loses it',
                          f'letter_items {{"lang":"{lang}","items":[{{"n":{n},"text":"…"}}]}} (the same text, lettered like the raw, when it reads the same)'))
        return out
    if not layers or tbox is None:
        pr.append(problem('hidden', f"{', '.join(names)} hidden", 'its text is not shown',
                          f'a visible op on lang_{lang}/{names[0]}, or delete_text {{"n":{n}}}'))
        return out

    # the text, as what the view changed over the clean; the raw's letters, as what the clean took (on a plain
    # ground: exactly its letters) or the lettering found there
    zone_t = local(tbox, 0.15, 8)
    for x in ctx.get('others', lambda _: [])(names):
        # (another item's text beside it: its letters are not this text's)
        zone_t &= ~local(x, 0.0, 2)
    tm = specks_out(changed(final, clean, zone_t), int(6 * kk))
    if it.get('sfx'):
        # (a sound effect's angle and brush on its layer against the raw's letters: measured while Manga LaMa waits too)
        pr.extend(sfx_layer(raw1, it, layers[0], lang, me))
        pr.extend(whole_where_hidden(raw1, it, layers, lang))
    if (it.get('sfx') or n in ctx.get('sounds', ())) and cleans and not waits:
        # (a sound on the final page: off the drawing the raw's didn't cover, and read on the clean)
        rs = (max(1, round(shp[1] / k)), max(1, round(shp[0] / k)))
        pr.extend(sound_place(raw1, cv2.resize(clean, rs, interpolation=cv2.INTER_AREA) if k != 1 else clean,
                              (cv2.resize(tm.astype(np.uint8), rs, interpolation=cv2.INTER_NEAREST) > 0) if k != 1 else tm, it, layers[0],
                              (round(X0 / k), round(Y0 / k)), tbox, ctx.get('all_items') or ()))
    # (a font with no glyph for a letter of its text: Kaguya's «RELACION» in Komika Title - Axis, which has no Ó)
    for ly in layers[:1]:
        f_ = (ly.get('style') or {}).get('font') or ''
        miss = P.font_lacks_for(f_, ly.get('text') or '')
        if miss:
            pr.append(dict(problem('font', f"{f_} has no glyph for {' '.join(miss)}, which this text has", 'the letter shows wrong or in another font',
                                   f'edit_text {{"n":{n},"font":"…"}} with a font that has them (find_fonts: not one in `lacks`)'), severity='blocker'))
    # (Spanish opening marks in a language that has none: Fire Punch c002 PT kept the base's «¡CHO» and «P!»)
    if lang not in ('es', 'ca', 'gl', 'ast'):
        for ly in layers[:1]:
            marks = sorted({ch for ch in (ly.get('text') or '') if ch in '¡¿'})
            if marks:
                pr.append(problem('marks', f"{' '.join(marks)} in its {lang} text «{(ly.get('text') or '')[:40]}»", f"{lang} has no opening {' or '.join(marks)}: copied from the Spanish",
                                  f'edit_text {{"n":{n},"lang":"{lang}","text":"…"}} without them'))

    if it.get('hand'):
        # (handwriting: a hand-lettered font, and a line for each of the raw's: measured while Manga LaMa waits too)
        pr.extend(hand_problems(it, layers[0], lang))
    if cleans and not waits:
        rm = specks_out((gone & near_tb) if plain else (lm & near_gone), int(6 * kk))
    else:
        # (no clean to tell them by: the letters as found)
        rm = lm
    if waits and not pending:
        # (the raw still shows under the text: nothing of it to compare yet, but where the text sits needs no clean:
        # L4-5's "COMO PENSÉ, NO SIRVE." in one line across its see-through balloon and the sign, "bueno")
        p_ = outside_room(raw1, it, cr, shp, k, tm, n)
        if p_:
            pr.append(p_)
        return out
    # (a silence of dots: their size and lines aren't letters', SBR's "......" read "invisible", Death Note's 2.8 times the raw's)
    # (nor letters stacked one under the other: the raw's column read as one letter sent "H / A / A" to 42 px)
    dots = flow.dots_only(' '.join(x.get('text') or '' for x in layers)) or flow.stacked(layers[0].get('text') or '')
    if tm.sum() < 30 * kk:
        if not dots:
            pr.append(problem('invisible', 'the text shows almost nothing on the view', 'hidden by a fade or off the page',
                              f'edit_text {{"n":{n},…}} or fade again; look at view {lang}'))
        return out
    tb_t, tb_r = bbox(tm), bbox(rm) if rm.sum() >= 30 * kk else None
    size0 = float((layers[0].get('style') or {}).get('size') or 0) / k
    font = (layers[0].get('style') or {}).get('font') or ''
    if not sfx and not it.get('hand'):
        out['font'] = font  # (page_problems: the font its alike items have)
    st_t = st_r = None
    if sfx:
        # (lettering on the art: fontpick's measures, its capitals' height and its lean on the letters' fill)
        st_t, st_r = block_style(final, tm, max(1, int(round(k)))), block_style(rawv, rm, max(1, int(round(k)))) if tb_r else None
    # (letters drawn as a ring, ours and the raw's: their heights and weights on the ring's holes, the letters; on the
    # rings q15's "DEATH NOTE…" read one block of six lines, "letters 33 vs 93" and "bold 8.91x")
    tm_l, rm_l = tm, rm
    if tb_r and ringed_view(final, tm, (layers[0].get('style') or {}).get('color')):
        ft, fr = ring_fill(tm), ring_fill(rm)
        if ft is not None and fr is not None and letter_height(ft) and letter_height(fr):
            tm_l, rm_l = ft, fr
    # (letters too small for a piece of 12 px have no height: a text of dots alone, «............», failed the review)
    h_t, h_r = letter_height(tm_l), (letter_height(rm_l) if tb_r else None)
    lh_t, lh_r = (h_t / k if h_t else None), (h_r / k if h_r else None)
    # (on the art, fontpick's capitals too, and the one closer to the raw's kept: a tail below the line misleads the
    # pieces' height, a text really smaller is smaller in both)
    pairs = [(lh_t, lh_r)]
    if (st_t or {}).get('cap') and (st_r or {}).get('cap'):
        pairs.append((st_t['cap'], st_r['cap']))
    pairs = [(a_, b_) for a_, b_ in pairs if a_ and b_]
    ocr_h = sorted(b[3] - b[1] for b in it.get('lines') or [])
    if ocr_h and len(ocr_h) >= 2:
        # (letters taller than the OCR's line: lines of outlined letters run together on the raw, no height to compare)
        pairs = [(a_, b_) for a_, b_ in pairs if b_ <= 1.4 * ocr_h[len(ocr_h) // 2]]
    if (it.get('sfx') or int(n) in (ctx.get('sounds') or ())) and pairs:
        # (a sound's letters read under 0.3 of their box are a part of them: the letters' mask here took hatching beside Fire Punch p018's
        # big "R", 31 px read on 370, a size note and a hand-made round each time; none that holds: as lettering measures them. Not over a
        # reading that holds: BOMP's touching letters measure 117 px there on 68, its slanted word's box 156)
        holds = [(a_, b_) for a_, b_ in pairs if b_ >= SOUND_SHORT * (tb[3] - tb[1])]
        sh = flow.sound_height(raw1, it)
        if sh and sh >= LETTER_BOX * (tb[3] - tb[1]):
            # (one letter that fills its box, a letter of a word drawn letter by letter: its height is the box's, as lettering takes
            # it; Fire Punch p017's "A", 344 px, read 208 on the clean's change, and its letter at 288 called bigger than the raw's)
            holds = [(a_, b_) for a_, b_ in holds if b_ >= LETTER_PART * sh]
        pairs = holds or ([(a_, sh) for a_, _ in pairs] if sh else pairs)
    cap_t = font_capitals(font, size0)
    if cap_t:
        # (ours against its font's capitals at its size: a joined accent, joined lines or the whole block)
        pairs = text_heights(pairs, cap_t, float(((layers[0].get('style') or {}).get('stroke') or {}).get('size') or 2 * k) / k)
    lh_t, lh_r = min(pairs, key=lambda p: abs(np.log(p[0] / p[1]))) if pairs else (None, None)
    # (words lettered in a balloon or on a ground: letter_items' own measure and limit, its ladder's plans as the fixes)
    # (a sound by the guion's tag too, whatever detect read it as: Fire Punch p010's "BOP", white letters outlined on the hair, judged
    # as dialogue read 16 px of its 50 and its ¡POM! was called 1.88 times the raw's, a blocker every agent shrank it for)
    fo = None if it.get('sfx') or int(n) in (ctx.get('sounds') or ()) else fit_of(ctx, it, layers[0], size0)
    now = {'text': layers[0].get('text') or '', 'size': size0, 'hscale': (fo or {}).get('hscale')}
    if fo and fo['sure']:
        me.update(of_raw=round(fo['of'], 2), letter_height=round(fo['lh'], 1), raw_letter_height=round(fo['raw_lh'], 1))
        if dots:
            pass
        elif letterfit.too_small(size0, fo['aim'], fo['sure']) and letterfit.block_share(tbox, it)[0] < SIZE_FULL:
            p = fo['plan']()
            fix = letterfit.plan_call(n, p, now) if p and not p['low'] and p['size'] > size0 + 0.05 else letterfit.shorter_said(n, size0, fo['aim'], p, fo.get('room', lambda: None)())
            pr.append(problem('size', f"size {size0:g}, letters {fo['lh']:.0f} raw px tall against the raw's {fo['raw_lh']:.0f} (of_raw {fo['of']:.2f}, "
                              f"under {letterfit.SIZE_ALARM})", 'smaller than the raw\'s letters', fix))
            # (ONE target where the raw's size can't fit the words: the largest that fits, and once there a note, not
            # "size = the raw's" against "nothing touches the outline": QP3's sbr p002 "HAA" breaths 3 rounds)
            words = [w for w in flow.drawn(now['text']).split() if w.strip()]
            if (p and not p['low'] and p['size'] <= size0 + 0.05) or (len(words) == 1 and len(words[0]) <= 4):
                pr[-1].update(at_most=True, measure=pr[-1]['measure'] + '; the largest size its balloon fits these words',
                              fix=f'none: at the largest size its balloon fits; a shorter translation only if one says the same: {fix}')
        elif fo['of'] > letterfit.SIZE_OVER:
            pr.append(problem('size', f"size {size0:g}, letters {fo['lh']:.0f} raw px tall against the raw's {fo['raw_lh']:.0f} (of_raw {fo['of']:.2f})",
                              'bigger than the raw\'s letters', f'edit_text {{"n":{n},"size":{fo["aim"]}}}, then center_in_balloon {{"n":{n}}}'))
    elif fo:
        # (its letters not read surely on the raw: what it stands at is said, and no size called on it)
        me.update(of_raw=round(fo['of'], 2), letter_height=round(fo['lh'], 1), raw_letter_height=round(fo['raw_lh'], 1), raw_height_unsure=True)
    elif lh_t and lh_r:
        of = lh_t / lh_r
        me.update(of_raw=round(of, 2), letter_height=round(lh_t, 1), raw_letter_height=round(lh_r, 1))
        if (of < SIZE_LOW or of > SIZE_HIGH) and not dots:
            want = round(size0 / of, 1) if size0 else '…'
            pr.append(problem('size', f'letters {lh_t:.0f} raw px tall against the raw\'s {lh_r:.0f} (of_raw {of:.2f})',
                              'smaller than the raw\'s letters' if of < 1 else 'bigger than the raw\'s letters',
                              f'edit_text {{"n":{n},"size":{want}}}' + (' (a shorter translation if it does not fit)' if of < 1 else '')))
            if it.get('sfx') and flow.SOUND_LEAST - 0.05 <= of < 1 and tb_r and tb_t[2] - tb_t[0] > tb_r[2] - tb_r[0]:
                # (a longer word than the raw's shrunk to stay where its letters were, off the drawing: letter_items' sound_fit)
                pr[-1].update(at_most=True, measure=pr[-1]['measure'] + "; a longer word than the raw's, shrunk to stay where its letters were",
                              fix=f'none: a shorter word only if one says the same: letter_items {{"items":[{{"n":{n},"text":"…"}}]}}')
            elif (it.get('sfx') or int(n) in (ctx.get('sounds') or ())) and of < 1:
                # (a sound smaller than the raw's is letter_items' room for it, never a bigger size on top: Fire Punch p017's big "A" set at
                # size 588 by that fix ran off its panel over the deer)
                pr[-1].update(at_most=True, measure=pr[-1]['measure'] + '; lettered to stay where the raw\'s letters were',
                              fix=f'none: letter_items {{"items":[{{"n":{n},"text":"…"}}]}} sizes a sound within its room; a shorter word only if one says the same')
    if fo and fo.get('lead') and len(it.get('lines') or []) >= 2 and not it.get('hand'):
        # its lines' pitch against the raw's (in its capitals' heights: q11's lines stood 1.5-1.8 capitals apart on the
        # raw's 1.3), past what its accents need over the letters above them; not handwriting's, set across its tilt
        # (flow.hand_pitch: q13's diary read 88 px apart, straight down, where the raw's stand as far)
        want = max(flow.raw_leading(it, fo['aim'], fo['capr']),
                   letterfit.lines_leading(layers[0].get('text'), fo['ff'], size0, fo['hscale'],
                                           float(((it.get('hint') or {}).get('stroke') or {}).get('width') or 0)) or 0)
        me.update(leading=round(fo['lead'], 2), raw_leading=round(want, 2))
        if fo['lead'] > LEAD_LOOSE * want and (fo['lead'] - want) * size0 > 2:
            pr.append(problem('leading', f"its lines {fo['lead'] * size0:.0f} raw px apart ({fo['lead'] / fo['capr']:.2f} capitals) where the raw's "
                              f"and its accents take {want * size0:.0f} ({want / fo['capr']:.2f})", 'its lines far apart, looser than the raw\'s',
                              f'edit_text {{"n":{n},"leading":{round(want, 2)}}} (kept centred where it is)'))
    if tb_r and not it.get('sfx'):
        # the strokes' weight against the letters' height, the text's over the raw's (faux bold where the raw is not)
        # (the raw's near its OCR lines: q15's "IT…" in a letters' box reaching the balloon's outline and its
        # screentone weighed half, and Latin Anime Ice as heavy read 2.3 times)
        rm_w = rm_l
        if it.get('lines'):
            lz = np.zeros(rm.shape, bool)
            for b in it['lines']:
                lz |= local(b, 0.15, 4)
            rm_w = rm_l & lz if (rm_l & lz).sum() >= 30 * kk else rm_l
        sw_t, sw_r = stroke(tm_l), stroke(rm_w)
        faux = bool((layers[0].get('style') or {}).get('fauxBold'))
        out['faux_bold'] = faux
        out['hscale'] = int(round(float((layers[0].get('style') or {}).get('hscale') or 100)))
        if sw_t and sw_r and lh_t and lh_r:
            wt, wr = sw_t / k / lh_t, sw_r / k / lh_r
            me.update(weight=round(wt, 3), raw_weight=round(wr, 3))
            out['heavy'] = wt / wr
            if wt / wr > (HEAVY_FAUX if faux else HEAVY) and ctx.get('bold_rule') is not True and not two_tone(rawv, rm):
                pr.append(problem('bold', f'strokes {wt / wr:.2f} times as heavy as the raw\'s for their size' + (' (faux bold)' if faux else ' (its font)'),
                                  'bold where the raw\'s letters are not', f'edit_text {{"n":{n},"bold":false}}' if faux else
                                  f'letter_items {{"lang":"{lang}","items":[{{"n":{n},"text":"…","role":"dialogue"}}]}} (the role\'s font), or match_font {{"n":{n}}}'))
            elif LIGHT_NONSENSE <= wt / wr < LIGHT and not halo_on_art(it):
                # (soft letters where the raw's are heavy: SBR's red on yellow in a dark edge at 0.68-0.71 of the raw's
                # weight, "fonts soft, yellow ground needs aggressive heavy"; the person passed 0.77 and over, two-tone
                # or not. The fix names the face that is as heavy AND fits at its size: QP4 sbr p002's heavier face
                # failed size, a lighter one weight, each round moved the problem)
                pr.append(problem('weight', f'strokes {wt / wr:.2f} of the raw\'s weight for their size ({font})', 'lighter than the raw\'s letters',
                                  heavier_fix(n, fo, now, wt / wr, layers[0], faux)))
        # the block's shape against the raw's: its width and its lines (the raw's lines as the OCR read them, or as
        # many as its letters' box holds)
        if lh_t and lh_r:
            w_r = max((b[2] - b[0] for b in it.get('lines') or []), default=tb_r[2] / k - tb_r[0] / k) or 1
            # (the OCR may miss a line of dots: the letters' box holds it)
            h_r = max((max(b[3] for b in it['lines']) - min(b[1] for b in it['lines'])) if it.get('lines') else 0, tb[3] - tb[1])
            n_r = max(len(it.get('lines') or []), int(round((tb[3] - tb[1]) / (1.5 * lh_r))))
            n_t = (layers[0].get('text') or '').count('\n') + 1
            wid, hei = letterfit.block_share(tbox, it) if fo else ((tb_t[2] - tb_t[0]) / k / w_r, (tb_t[3] - tb_t[1]) / k / max(1, h_r))
            me.update(width=round(wid, 2), height=round(hei, 2), lines=n_t, raw_lines=n_r)
            # (no more lines than the words take without a short word alone, where the work's rules avoid one: its rules over the raw's count)
            un = unlike_lines((layers[0].get('text') or '').split('\n'), flow.raw_lines(it), ctx.get('lone_rule'))
            if un and not dots:
                pr.append(problem('lines', un, 'its lines are not broken like the raw\'s', lines_fix(n, fo, now)))
            p = fo['plan']() if fo and letterfit.thin(wid, hei, n_t) and wid < THIN_WIDTH else None
            if letterfit.wider(p, it, now, fo['ff'] if fo else '', wid):
                # (only when letter_items' ladder plans a wider block at no smaller size: else no wider one fits the
                # room, and a size or a shorter translation is what is left)
                pr.append(problem('block', f'its block {round(wid * w_r)} px wide in {n_t} lines, the raw\'s {round(w_r)} px in {n_r} '
                                  f'(width {wid:.2f}, height {hei:.2f} of the raw\'s)', 'a thin column where the raw fills the balloon wider',
                                  letterfit.plan_call(n, p, now)))
            elif not dots and small_block(me.get('of_raw'), wid, hei) and not any(p_['kind'] in ('size', 'block') for p_ in pr):
                # (letters under the raw's height in a block much smaller than the raw's: L3-2's texts "muy chiquitos
                # o sin llenar el globo"; the size goes up to the raw's block, never past the raw's letters)
                up = round(size0 * min(1 / max(0.3, me.get('of_raw') or 1), 1 / max(0.3, wid, hei)), 1)
                pr.append(problem('block', f'its block {wid:.2f} as wide and {hei:.2f} as tall as the raw\'s, letters {me.get("of_raw")} of its height',
                                  'much smaller than the raw\'s block: it does not fill its balloon like the raw',
                                  f'edit_text {{"n":{n},"size":{up}}}, then center_in_balloon {{"n":{n}}}'))
            elif not fo and letterfit.thin(wid, hei, n_t) and wid < THIN_WIDTH:
                pr.append(problem('block', f'its block {round((tb_t[2] - tb_t[0]) / k)} px wide in {n_t} lines, the raw\'s {round(w_r)} px in {n_r} '
                                  f'(width {wid:.2f}, height {hei:.2f} of the raw\'s)', 'a thin column where the raw fills the balloon wider',
                                  f'edit_text {{"n":{n},"text":"…\\n…","point":true}} with about {n_r} lines as wide as the raw\'s, or letter_items again'))
    if it.get('sfx') and tb_r:
        ext = min((tb_t[2] - tb_t[0]) / max(1, tb_r[2] - tb_r[0]), (tb_t[3] - tb_t[1]) / max(1, tb_r[3] - tb_r[1]))
        me['extent'] = round(ext, 2)
        # (only a text something hides, a fade's mask or a panel's clip: a whole one smaller than the raw's is its size's, said there; Fire Punch's
        # big letters had both notes, 6 hand-made rounds of "cut" on whole R's and BLAM's)
        if ext < EXTENT_LOW and any(x.get('mask') or x.get('vector_mask') for x in layers):
            wt, ht, wr, hr = [round(v / k) for v in (tb_t[2] - tb_t[0], tb_t[3] - tb_t[1], tb_r[2] - tb_r[0], tb_r[3] - tb_r[1])]
            pr.append(problem('cut', f'the text shows {wt}x{ht} px where the raw\'s letters show {wr}x{hr} (extent {ext:.2f})',
                              'cut or hidden much more than the raw\'s letters (a fade over too much)',
                              f'the whole word with edit_text {{"n":{n},"text":"…"}}, then fade {{"n":{n},"shapes":[…],"density":100}} only where the raw\'s drawing covers its letters'))
    if it.get('sfx') and tb_r and not any(p_['kind'] == 'cut' for p_ in pr):
        # (a sound effect the drawing cuts: the raw's letters that show, counted on their light fill, against the
        # text's: "Ta" behind a wall set as a lone "T")
        import hints
        bx = [int(v) for v in tb_r]
        ol = hints.outlined_letters(rawv, bx, max(1, int(round(k))))
        shown = len(re.sub(r'[^\w]', '', ' '.join(x.get('text') or '' for x in layers)))
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in (e_['box'] for e_ in (ol[0].get('each') or []))] if ol else []
        nr = sum(1 for a_ in areas if a_ >= 0.15 * max(areas)) if areas else 0
        if shown and nr > shown:
            pr.append(problem('cut', f'the raw shows {nr} letters here, the text {shown}', 'the raw\'s word shows more of itself (cut by the drawing, not hidden)',
                              f'the whole word with edit_text {{"n":{n},"text":"…"}} where the raw\'s letters are, then fade {{"n":{n},"shapes":[…],"density":100}} '
                              'only over what the raw\'s drawing covers'))
    a_r, a_t = (mask_tilt(rm), mask_tilt(tm)) if tb_r else (None, None)
    if pending and tb[3] - tb[1] > 2.2 * lh0:
        # (a block's letters as found, what shows through them too: no slope to trust; letter_items turned it by the raw's own lines)
        a_r = None
    if a_r is not None and not sfx:
        a_r = steady_angle(ctx, it, a_r)
    if tb_r:
        # (a balloon's text level as its raw, or turned as much where the raw clearly is)
        if a_r is not None and a_t is not None and not any(p_['kind'] == 'angle' for p_ in pr):
            me.update(angle=a_t, raw_angle=a_r)
            if abs(a_t - a_r) > ANGLE_OFF and max(abs(a_r), abs(a_t)) >= (5 if sfx else 8):
                pr.append(problem('angle', f'tilted {a_t:+.0f}° against the raw\'s {a_r:+.0f}°', 'not turned like the raw' if abs(a_r) > abs(a_t) else 'turned where the raw is level',
                                  f'edit_text {{"n":{n},"angle":{a_r}}}'))
        elif a_r is None and not sfx and len(it.get('quads') or []) <= 1 and not any(p_['kind'] == 'angle' for p_ in pr):
            # (one line of small letters too short for the profile, H2-2's breath balloons' "HAH": the raw's by
            # sfxfit.line_angle against the text's rotation, as letter turns it; a note)
            m = sfxfit.line_angle(raw1, it['text_box'])
            rot = float((layers[0].get('style') or {}).get('rotation') or 0)
            if m and m['sure'] and abs(m['angle']) >= flow.LINE_TILT and abs(rot - m['angle']) > ANGLE_OFF:
                me.update(angle=rot, raw_angle=m['angle'], line_angle=True)
                pr.append(problem('angle', f"level where the raw's letters are at {m['angle']:+.0f}° (their estimates {', '.join(str(v) for v in m['estimates'])})"
                                  if not rot else f"turned {rot:+.0f}° where the raw's letters are at {m['angle']:+.0f}°", 'not turned like the raw',
                                  f'edit_text {{"n":{n},"angle":{m["angle"]}}}'))
    if tb_r:
        # (a sound effect's brush by fontpick's slant; lettering of words, on a balloon or open on the page, by its letters' lean)
        # (each in its own frame, its tilt taken out: fontpick's lean levels each line already)
        l_r = (st_r or {}).get('slant') if it.get('sfx') else own_lean(rm, a_r or 0)
        l_t = (st_t or {}).get('slant') if it.get('sfx') else own_lean(fill_part(final, tm, layers[0].get('style') or {}), a_t or 0)
        if not it.get('sfx') and l_r and not l_t and ringed_view(final, tm, (layers[0].get('style') or {}).get('color')):
            # (dark letters in a light ring: their lean on their fill)
            fl = fill_lean(tm, a_t or 0)
            l_t = fl if fl is not None else l_t
        # (words in balloons and captions: the lean they are set with, their face drawing the raw's own words and its
        # skew, against the raw's on those words; the letters' shapes bias both alike: q3d p012's upright "YO…" read
        # +26° by its Y against the raw's "I…" at 0°, sent to -20° and drawn over itself)
        sl = set_lean(layers[0], raw_words(it) or LEAN_WORD, it.get('font_hint')) if not it.get('sfx') and not ringed_view(final, tm, (layers[0].get('style') or {}).get('color')) else None
        if sl is not None:
            l_t = sl
        # (letters one under the other: a column of a few letters has no lean this measure reads, "¡YA VOY!" stacked upright
        # like the raw's "COMING!" read +24° by its Y, V and marks, a font fix every round that changed nothing)
        if any(flow.stacked(x.get('text')) for x in layers) or flow.tall_column(it):
            l_t = None
        if l_r is not None and l_t is not None and not any(p_['kind'] in ('font', 'angle') for p_ in pr):
            me.update(lean=l_t, raw_lean=l_r)
            if abs(l_t - l_r) > LEAN_OFF and max(abs(l_r), abs(l_t)) >= 6 and not halo_on_art(it):
                said = 'upright where the raw\'s letters lean' if abs(l_t) < abs(l_r) else 'leaning where the raw\'s stand'
                hint = (it.get('font_hint') or {}).get('family')
                faux = bool((layers[0].get('style') or {}).get('fauxItalic'))
                # (a face that leans already leans short by a skew, never "its own italic" again: QP1's sbr p002 item 11
                # in CCDashDecent Bold Italic was sent to CCDashDecent)
                own = re.search(r'italic|oblique', str((layers[0].get('style') or {}).get('fontStyle') or ''), re.I)
                sib = italic_sibling(font) if not it.get('sfx') and l_r > 0 and abs(l_t) < abs(l_r) and not faux and not own else None
                leaned = lean_fix(n, lang, font, (layers[0].get('style') or {}).get('fontStyle'), raw_words(it) or LEAN_WORD, l_r, l_t, bool(own)) \
                    if not it.get('sfx') and not faux else None
                if sib:
                    # (words leaning right where the font stands: its family's italic face in the library; SBR's "TE VOY A
                    # SEGUIR" 22° where New Wild Words stands: Wild Words Italic)
                    fix = f'letter_items {{"lang":"{lang}","items":[{{"n":{n},"text":"…","font":"{sib}"}}]}} (its own italic)'
                elif leaned:
                    fix = leaned
                elif faux and abs(l_t) > abs(l_r):
                    # (Capishot's faux italic off where the raw stands, the font kept)
                    fix = f'edit_text {{"n":{n},"italic":false}}'
                elif it.get('sfx'):
                    # (a sound effect off by its lean alone: its face kept, leaned like the raw's (its weight is the
                    # face's own check); LQ5's facil p001 "Clac" leaning +12° against -2° was sent to another font, a
                    # hollow one, worse; never a dialogue font: QP4's was sent to New Wild Words)
                    sk = round(float(np.clip(l_r - l_t, -LEAN_MOST, LEAN_MOST)), 1)
                    fix = f'letter_items {{"lang":"{lang}","items":[{{"n":{n},"text":"…","skew":{sk}}}]}} (its sfx face kept, leaning {l_r:+.0f}° like the raw\'s)'
                else:
                    # (its face, not the family alone: "CCVictorySpeech" is any of its four files, its Bold Italic set for upright words)
                    hint = hint_face(it.get('font_hint')) if hint else hint
                    try:
                        hint = None if hint and hint == os.path.basename(layer_font_file(layers[0].get('style') or {}, it.get('font_hint'))) else hint
                    except (ValueError, SystemExit):
                        pass
                    fix = (f'letter_items {{"lang":"{lang}","items":[{{"n":{n},"text":"…","font":"{hint}"}}]}} (its font_hint)' if hint and hint.lower() != font.lower()
                           else f'match_font {{"n":{n}}}, then edit_text {{"n":{n},"font":"<the closest>"}}')
                pr.append(problem('font', f'{font}: {said} (lean {l_t:+.0f}° against {l_r:+.0f}°)', 'its letters\' form is unlike the raw\'s stroke', fix))
    # colours
    c_r, c_t = (colours(rawv, rm), colours(final, tm)) if tb_r else (None, None)
    if pending and c_r and c_t and np.ptp(c_r[0]) < 30 and 40 < luma(c_r[0]) < 215:
        # (no clean to tell the letters from what shows through them, a mid grey read for them: the ink farthest from the ground, the letters' own)
        px_ = rawv[rm].astype(float)
        lum_ = px_ @ np.array([0.114, 0.587, 0.299])
        far_ = lum_ <= np.percentile(lum_, 15) if np.median(lum_) <= luma(g0) else lum_ >= np.percentile(lum_, 85)
        c_r = (np.median(px_[far_], 0), *c_r[1:])
    if c_r and c_t:
        me.update(fill=hexc(c_t[0]), raw_fill=hexc(c_r[0]))
        # (letters in an outline letter_items would set: their fill as it measures it; the mask's core of small letters
        # in a thick outline is the outline's, panel 2's yellow "YOU'RE PERCEPTIVE" read #080500 and was set black)
        s_r = flow.raw_style(ctx['rawv'], [v * k for v in tb], g0)
        # (a "fill" the colour of its ground is the ground seen in thin letters: SBR's brown letters on white read #e7e4df, and were set so, unreadable)
        if s_r and flow.item_style(s_r, np.asarray(g0)[::-1]).keys() >= {'color', 'stroke'} and \
                float(np.abs(np.array(flow._rgb(s_r['color'])[::-1], float) - np.asarray(g0, float)).max()) > FILL_GROUND:
            c_r = (np.array(flow._rgb(s_r['color'])[::-1], float), *c_r[1:])
            me['raw_fill'] = hexc(c_r[0])
        # (dark letters in a light ring on the art: the mask's core read the ring's as the fill on one view or the other; the same two colours are the same letters)
        same_two = c_r[2] and c_t[2] and float(np.abs(c_t[0] - c_r[1]).max()) <= 90 and float(np.abs(c_t[1] - c_r[0]).max()) <= 90
        # (letters don't have their ground's colour: what was read is the ground)
        on_ground = float(np.abs(np.asarray(c_r[0], float) - np.asarray(g0, float)).max()) <= FILL_GROUND
        if (abs(luma(c_t[0]) - luma(c_r[0])) > 110 or float(np.abs(c_t[0] - c_r[0]).max()) > 160) and not own_fill_like(layers[0], c_r[0]) and not same_two and not on_ground:
            pr.append(problem('colour', f'fill {hexc(c_t[0])} against the raw\'s {hexc(c_r[0])}', 'another colour than the raw\'s letters',
                              f'edit_text {{"n":{n},"color":"{hexc(c_r[0])}"}}'))
        elif sfx and (st_r or {}).get('stroke') and st_t and not st_t.get('stroke') and c_r[2] and not c_t[2]:
            pr.append(problem('outline', f'no outline; the raw\'s letters have one ({hexc(c_r[1])})', 'on the art, the raw\'s letters are outlined',
                              f'edit_text {{"n":{n},"stroke":{{"size":{max(2, round(0.08 * (lh_r or 20)))},"color":"{hexc(c_r[1])}"}}}}'))
    hs_ = (it.get('hint') or {}).get('stroke') or {}
    if not sfx and it.get('kind') == 'on_art' and hs_.get('color') and float(hs_.get('width') or 0) >= 3 \
            and not float(((layers[0].get('style') or {}).get('stroke') or {}).get('size') or 0) and not any(p_['kind'] == 'outline' for p_ in pr):
        # (letters on the art in a thick outline set with none: Death Note p010's narration over a white building,
        # its black letters in white measured on the building's window grid, came out faint and unreadable)
        pr.append(problem('outline', f"no outline; the raw's letters have one ({hs_['color']}, {float(hs_['width']):.0f} px)", 'on the art, unreadable without the raw\'s outline',
                          f'edit_text {{"n":{n},"stroke":{{"size":{flow.outline_size(float(hs_["width"]))},"color":"{hs_["color"]}"}}}}'))
    if it.get('sfx') and tb_r and not any(p_['kind'] == 'font' for p_ in pr):
        # (a sound effect's brush as heavy as the raw's: its stroke's weight for its height, sfxfit's measure on both)
        wt_ = sfx_weight(raw1, it, tm, layers[0], lh_r if lh_r and lh_r >= SOUND_SHORT * (tb[3] - tb[1]) else None)
        if wt_ is not None:
            me['weight_of_raw'] = round(wt_, 2)
            if wt_ < sfxfit.LIGHT or wt_ > sfxfit.HEAVY:
                hint = (it.get('font_hint') or {}).get('family')
                pr.append(problem('weight', f'{font}: its stroke {wt_:.2f} of the raw\'s weight for its height', f'a brush {sfxfit.weight_said(wt_)}',
                                  word_fix(n, lang) if me.get('apart') else
                                  f'letter_items {{"lang":"{lang}","items":[{{"n":{n},"text":"…","font":"{hint}"}}]}} (its font_hint, the pick for the raw\'s stroke)'
                                  if hint and hint.lower() != font.lower() else f'match_font {{"n":{n},"new_text":"…"}}: its pick, or one as heavy as the raw\'s'))
    if tb_r and not any(p_['kind'] in ('outline', 'colour') for p_ in pr):
        # (on the art, or in a balloon: SBR's yellow laugh set with no outline in its white balloon)
        # (handwriting on paper has no outline: Death Note's diary read as white letters outlined in black, one more false fix)
        # (in a closed balloon, measured on the raw's own letters: an item whose text box is its balloon's took the
        # balloon's outline round its white for «light letters in a dark outline», Fire Punch c007 p167's «I DO!»,
        # black on white, three agents out of their rounds on it)
        tb_o = tb
        in_o = flow.balloon_inside(raw1, it) if it['kind'] == 'balloon' else None
        if in_o is not None:
            rb_o = flow.raw_letters_box(raw1, it, in_o)
            if rb_o:
                tb_o = [rb_o[0] - 3, rb_o[1] - 3, rb_o[2] + 3, rb_o[3] + 3]
        thin_ = None if it.get('hand') else thin_outline(ctx, tb_o, tbox, g0)
        if thin_:
            me.update(outline=thin_['ours'], raw_outline=thin_['raw'])
            if thin_['said']:
                fill_ = f'"color":"{thin_["fill"]}",' if thin_.get('fill') else ''
                pr.append(problem('outline', thin_['said'], 'the raw\'s letters are outlined thicker or darker' if thin_['ours'] else 'the raw\'s letters are light in a dark outline',
                                  f'edit_text {{"n":{n},{fill_}"stroke":{{"size":{thin_["size"]},"color":"{thin_["color"]}"}}}}'))
    if tb_r and not it.get('sfx') and not any(p_['kind'] in ('outline', 'colour') for p_ in pr):
        # (coloured letters whose outline the raw casts down and right, a 3D look: SBR's yellow balloons)
        sh_ = missing_shadow(ctx, tb, tbox, g0)
        if sh_:
            me.update(shadow=sh_['ours'], raw_shadow=sh_['raw'])
            st_ = {'size': (thin_ or {}).get('size') or 2, 'color': (thin_ or {}).get('color') or '#000000', 'shadow': sh_['shadow']}
            pr.append(problem('shadow', sh_['said'], 'the raw\'s letters are outlined with a shadow to one side',
                              f'edit_text {{"n":{n},"stroke":{json.dumps(st_)}}}'))
    cut_w =[l_.split()[-1] for x in layers for l_ in (x.get('text') or '').split('\n') if l_.strip().endswith('-') and len(l_.strip()) > 2]
    # (Spanish: a long word broken between its syllables, "AGRADECI- / MIENTO", is a letterer's: letter_items breaks
    # one so before it sets the text smaller than the raw's)
    said_t = ' '.join(str((ctx.get('texts') or {}).get(n) or '\n'.join(x.get('text') or '' for x in layers).replace('-\n', '')).split())
    # (any of its syllables on an approved page, "DECI-", "ARTEFAC-": review's word is on a cut no syllable has, "MALD-")
    cut_w = [w_ for w_ in cut_w if not (lang == 'es' and not it.get('sfx') and said_t and letterfit.own_hyphen(w_, said_t, True, keep=2))]
    if cut_w and not any(l_.strip().endswith('-') for l_ in str(it.get('text') or '').split('\n')):
        # (unless the raw breaks a word with a hyphen too: "FARIS-CHAN", "NYA-HAHA")
        pr.append(problem('hyphen', f'a word cut with a hyphen ({cut_w[0]})', 'a letterer breaks lines between words',
                          hyphen_fix(n, fo, now, ctx['texts'].get(n))))
    pair = unpaired(said_t) if lang == 'es' else None
    if pair:
        pr.append(problem('punctuation', f'«{pair[0]}» opens what «{pair[1]}» closes', 'Spanish closes a question or an exclamation '
                          'with the mirror of the marks that open it (¡¿…?!, ¿¡…!?)', f'edit_text {{"n":{n},"text":"…"}} with «{pair[2]}»'))
    cut_ = cut_breath(it.get('text'), said_t) if not it.get('sfx') else None
    if cut_:
        pr.append(problem('breath', f'«{cut_[0]}» where the raw has «{cut_[1]}»', 'a breath rule (HAH -> HAA) is for whole breaths: a word '
                          'the raw cuts at its start keeps its letters', f'edit_text {{"n":{n},"text":"{cut_[1].replace("...", "…")}"}}'))
    tr, rr = to_raw(tb_t), to_raw(tb_r)
    # in its balloon: the middle against the raw's, the outline crossed (lettering detect put on the art, in a light
    # region the drawing closes, a balloon the page cuts, keeps inside its outline too: flow.room_inside)
    inside = flow.balloon_inside(raw1, it) if it['kind'] == 'balloon' else None
    room = inside if inside is not None else flow.room_inside(raw1, it)
    if room is not None:
        bb = bbox(room)
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        ins = cv2.resize(room[cr[1]:cr[3], cr[0]:cr[2]].astype(np.uint8), (shp[1], shp[0]), interpolation=cv2.INTER_NEAREST)
        filled = cv2.dilate(ins, np.ones((int(6 * k) | 1,) * 2, np.uint8)) > 0
        out_t, out_r = int((tm & ~filled).sum()), int((rm & ~filled).sum())
        me.update(out_px=round(out_t / kk), raw_out_px=round(out_r / kk))
        # (from the outline's inner edge, raw px: the room is 2 px in from it; the crop's edges are none)
        dt = (cv2.distanceTransform(np.pad(ins, 1, constant_values=1), cv2.DIST_L2, 3)[1:-1, 1:-1] + 2 * k) / k
        r_in = rm & (ins > 0)
        clear_r = float(np.percentile(dt[r_in], 3)) if r_in.sum() >= 20 * kk else None
        near_t = int((tm & (dt < letterfit.CLEAR_NEAR)).sum())
        me.update(near_px=round(near_t / kk), **({'raw_clear': round(clear_r, 1)} if clear_r is not None else {}))
        ringed_ = bool(float(((layers[0].get('style') or {}).get('stroke') or {}).get('size') or 0))
        if out_t > max(8 * kk, (OUT_SHARE_RING if ringed_ else OUT_SHARE) * tm.sum()) and out_t > 2 * out_r + 8 * kk:
            pr.append(problem('outline_cross', f'{round(out_t / kk)} px of its letters outside the balloon', 'it crosses the balloon\'s outline',
                              refit(n, fo, now, f'edit_text {{"n":{n},"size":{round(size0 * 0.92, 1) if size0 else "…"}}} or center_in_balloon {{"n":{n},"balloon_middle":true}}')))
        elif clear_r is not None and clear_r >= letterfit.CLEAR_RAW and near_t > max(NEAR_PX * kk, NEAR_SHARE * tm.sum()):
            # (where the raw's letters keep well clear of the outline, a text on it reads as crossing onto the art:
            # f4's "¿VA TODO BIEN?" in a balloon the page cuts, against the hair)
            ys_, xs_ = np.nonzero(tm & (dt < letterfit.CLEAR_NEAR))
            at = to_raw([xs_.min(), ys_.min(), xs_.max(), ys_.max()])
            pr.append(problem('outline_cross', f'{round(near_t / kk)} px of its letters on the balloon\'s outline or within {letterfit.CLEAR_NEAR} px of it, '
                              f'raw px {at}, where the raw\'s letters keep {round(clear_r)} px', 'it runs onto the balloon\'s outline, over the art beyond it',
                              refit(n, fo, now, f'center_in_balloon {{"n":{n}}}, then letter_items again for this item (its lines broken to the balloon\'s shape) '
                                    f'or edit_text {{"n":{n},"size":{round(size0 * 0.92, 1) if size0 else "…"}}}')))
    # the middle, on the reference letter_items, its CHECK and center_in_balloon use (flow.centre_ref): a closed
    # balloon's middle (as much space to its outline above as below, left as right), else the raw's letters'
    ref = None if it.get('sfx') else flow.centre_ref(raw1, it, inside)
    cx_t, cy_t = (tr[0] + tr[2]) / 2, (tr[1] + tr[3]) / 2
    if inside is not None and ref is None:
        import agent
        # (on the whole balloon, raw px: the crop may cut it)
        ink = cv2.resize(tm.astype(np.uint8), (cr[2] - cr[0], cr[3] - cr[1]), interpolation=cv2.INTER_NEAREST) > 0
        dx, dy, cv_, rv_ = agent._Page.off_centre(inside.astype(np.uint8), ink, (cr[0], cr[1]))
        dx, dy = (float(dx) if rv_ else 0.0), (float(dy) if cv_ else 0.0)
        span_x, span_y = ((rv_[1] - rv_[0]) if rv_ else bw), ((cv_[1] - cv_[0]) if cv_ else bh)
        said = "the balloon's middle"
    elif ref is not None and not it.get('sfx'):
        dx, dy = ref[0] - cx_t, ref[1] - cy_t
        span_x, span_y = (bw, bh) if inside is not None else (max(tb[2] - tb[0], tr[2] - tr[0]), max(tb[3] - tb[1], tr[3] - tr[1]))
        said = "the raw's letters' middle (where the raw's letterer put them)"
        if flow.left_aligned(it):
            # (lines set left like the raw's, after a caption's icon: their left edge on the raw's, as center_in_balloon)
            dx = flow.ink_left(raw1, it['text_box']) - tr[0]
            said = "the raw's letters' left edge and middle height (where the raw's letterer put them)"
    else:
        dx = dy = None
    if dx is not None:
        # (dx, dy: the move that centres it)
        me.update(off_x=round(-dx / max(1, span_x), 3), off_y=round(-dy / max(1, span_y), 3))
        far_x = abs(dx) > max(10, OFF_BALLOON * span_x)
        far_y = abs(dy) > max(10, OFF_BALLOON * span_y)
        rb = flow.raw_letters_box(raw1, it, inside) if ref is not None and inside is not None else None
        if rb:
            # (in its balloon, where the raw's letters are: a few px off a small block shows against the raw)
            me.update(off_px=[round(-dx), round(-dy)])
            far_x = abs(dx) > max(OFF_PX, min(OFF_BALLOON * span_x, OFF_BLOCK * (rb[2] - rb[0])))
            far_y = abs(dy) > max(OFF_PX, min(OFF_BALLOON * span_y, OFF_BLOCK * (rb[3] - rb[1])))
        if far_x and it['kind'] != 'balloon':
            # (on the art, a text wider than the raw's letters goes no nearer their middle than its panel lets it:
            # q15's "CUADERNO" at the raw's size, against the panel's border)
            import agent
            pn = agent.find_panel(raw1, cx_t, cy_t)
            lo, hi = (pn['box'][0] + flow.PANEL_CLEAR - tr[0], pn['box'][2] - flow.PANEL_CLEAR - tr[2]) if pn else (0, -1)
            if lo <= hi:
                dx = float(np.clip(dx, lo, hi))
                far_x = abs(dx) > max(10, OFF_BALLOON * span_x)
        if (far_x or far_y) and it['kind'] == 'balloon' and inside is None and ref is not None:
            # (lettering on the open page kept off the drawing as far as the raw's letters (letterfit.art_crowds):
            # no nearer their middle where that brings it nearer the drawing; q15's "NO… NO PUEDE SER…", wider than
            # "NO WAY…", centred back against the face)
            ak = letterfit.art_keep(raw1, it)
            if ak is not None:
                ys_, xs_ = np.nonzero(cv2.resize(tm.astype(np.uint8), (cr[2] - cr[0], cr[3] - cr[1]), interpolation=cv2.INTER_NEAREST))
                if len(xs_) >= 20 and letterfit.art_dist(ak, xs_ + cr[0], ys_ + cr[1], dx, dy) < letterfit.ART_KEEP * ak[2] <= letterfit.art_dist(ak, xs_ + cr[0], ys_ + cr[1]) + 1:
                    far_x = far_y = False
        if far_x or far_y:
            mx, my = (round(dx) if far_x else 0), (round(dy) if far_y else 0)
            why = (('too low' if dy < 0 else 'too high') if far_y else ('too far right' if dx < 0 else 'too far left')) + f' against {said}'
            pr.append(problem('off_centre', f'its middle {round(-dx):+d}, {round(-dy):+d} raw px from {said}', why,
                              f'center_in_balloon {{"n":{n}}} (or edit_text {{"n":{n},"dx":{mx},"dy":{my}}})'))
    # (in a closed balloon, against the raw's own letters too: the owner marks a text off the place the raw's letters
    # took, though centred in its balloon; the Fire Punch letterer's check of raw-minus-clean ink caught all of p098's)
    if inside is not None and not it.get('sfx') and not any(p['kind'] == 'off_centre' for p in pr):
        rb2 = flow.raw_letters_box(raw1, it, inside)
        if rb2 and rb2[2] - rb2[0] > 4 and rb2[3] - rb2[1] > 4:
            ddx, ddy = (rb2[0] + rb2[2]) / 2 - cx_t, (rb2[1] + rb2[3]) / 2 - cy_t
            # (clearly off only: a few px either way is the letterer's eye, and a false alarm here holds `done` back)
            fx_ = abs(ddx) > max(2 * OFF_PX, 0.3 * (rb2[2] - rb2[0]))
            fy_ = abs(ddy) > max(2 * OFF_PX, 0.3 * (rb2[3] - rb2[1]))
            if fx_ or fy_:
                mx, my = (round(ddx) if fx_ else 0), (round(ddy) if fy_ else 0)
                pr.append(problem('off_centre', f"its middle {round(-ddx):+d}, {round(-ddy):+d} raw px from the raw's letters' middle {[round(v) for v in rb2]}",
                                  ('too low' if ddy < 0 else 'too high') if fy_ else ('too far right' if ddx < 0 else 'too far left') + " against the raw's letters",
                                  f'edit_text {{"n":{n},"dx":{mx},"dy":{my}}} (where the raw\'s letterer put them)'))
    m_ = max(6.0, 0.25 * (lh_r or lh_t or 20))
    # (a balloon may cross into the next panel as drawn: its outline is what its text keeps inside)
    pb = None if it['kind'] == 'balloon' else flow.panel_cross(raw1, [tr[0] + m_, tr[1] + m_, tr[2] - m_, tr[3] - m_], rr or [int(v) for v in tb]) if tr[2] - tr[0] > 2 * m_ and tr[3] - tr[1] > 2 * m_ else None
    if pb and ctx['lang'] != flow.base_lang(ctx['page'][0]):
        # (another language's copy of a base text that crosses the panel as well: as approved, the raw's crossing the
        # base followed; fix_all shrank the Fire Punch c005 p136 PT «ZÁS» 130 to 88 for it)
        bn = set((it.get('texts') or {}).get(flow.base_lang(ctx['page'][0])) or [])
        bb = [x.get('bounds') for x in ((ctx['groups'].get(f"lang_{flow.base_lang(ctx['page'][0])}") or {}).get('children') or [])
              if x.get('name') in bn and x.get('bounds') and len(x['bounds']) == 4]
        if bb:
            b_ = [min(v[0] for v in bb) / k, min(v[1] for v in bb) / k, max(v[0] + v[2] for v in bb) / k, max(v[1] + v[3] for v in bb) / k]
            if b_[2] - b_[0] > 2 * m_ and b_[3] - b_[1] > 2 * m_ and flow.panel_cross(raw1, [b_[0] + m_, b_[1] + m_, b_[2] - m_, b_[3] - m_], rr or [int(v) for v in tb]):
                pb = None
    if pb:
        pr.append(problem('panel_cross', f'its letters {tr} reach out of the panel {pb}', 'it crosses the panel border where the raw\'s letters do not',
                          f'edit_text {{"n":{n},"dx":…,"dy":…}} inside the panel, or clip_to_panel {{"n":{n}}} when the raw is cut by it too'))
    # (another language's text smaller than its base text: the person sees it at once, review said nothing; Fire Punch
    # c007 p167's PT 23 against ES 27, 20.8 against 22.7)
    base_ = flow.base_lang(ctx['page'][0]) if ctx.get('page') else lang
    if lang != base_ and layers and ctx.get('groups') and not any(p_['kind'] == 'size' for p_ in pr):
        bn_ = set((it.get('texts') or {}).get(base_) or [])
        bs_ = [float((x.get('style') or {}).get('size') or 0) for x in ((ctx['groups'].get(f'lang_{base_}') or {}).get('children') or []) if x.get('name') in bn_]
        os_ = float((layers[0].get('style') or {}).get('size') or 0)
        if bs_ and max(bs_) > 0 and 0 < os_ < BASE_SMALLER * max(bs_):
            pr.append(problem('size', f'size {os_:.1f} against its {base_} text\'s {max(bs_):.1f} ({os_ / max(bs_):.2f})',
                              f'smaller than the {base_} text it translates',
                              f'edit_text {{"lang":"{lang}","name":"{layers[0].get("name")}","size":{max(bs_):.1f}}}, lines broken again to fit the balloon (narrower letters first: "hscale":90)'))
    # (lines set left where the item's tag centres them, any language: Fire Punch c007 p166 and p170's balloons, and c002's
    # EN/PT copies; a tag set left, a monologue's, keeps them)
    al_ = (layers[0].get('style') or {}).get('align') if layers else None
    tag_ = script.norm_tag(str((ctx.get('tags') or {}).get(n) or 'TEXTO'))
    tag_left = any(script.norm_tag(t.get('name') or '') == tag_ and t.get('align') in ('left', 'right') for t in ctx.get('tag_list') or [])
    tf_ = (layers[0].get('transform') or [1, 0, 0, 1]) if layers else [1, 0, 0, 1]
    # (a leaned or turned text is kept set left with indents, seen centred: no alignment to judge by its style)
    leaned_ = abs(float(tf_[1])) > 0.02 or abs(float(tf_[2])) > 0.02
    if al_ in ('left', 'right') and not leaned_ and '\n' in (layers[0].get('text') or '') and not tag_left and not any(p_['kind'] == 'align' for p_ in pr):
        pr.append(problem('align', f'its {lang} lines set {al_}', 'a balloon\'s lines are centred, as its tag says',
                          f'edit_text {{"lang":"{lang}","name":"{layers[0].get("name")}","align":"center"}}'))
    one_place(pr, n, tr, W1, H1)
    pr.extend(onto_problems(dict(ctx, size=(W1, H1)), it, names, tbox))
    if not it.get('sfx') and (it['kind'] != 'balloon' or inside is None) and tm is not None and tm.any():
        # (over a solid part of the drawing the raw's letters keep clear of, a face on a black panel too: q15's
        # "CUADERNO" across the panel ran over the boy's eye)
        solid = flow.art_solid(raw1, it, cr)
        if solid is not None:
            ink = cv2.resize(tm.astype(np.uint8), (cr[2] - cr[0], cr[3] - cr[1]), interpolation=cv2.INTER_NEAREST) > 0
            on = int(ink[solid].sum())
            if on >= max(ART_ON, ART_ON_SHARE * int(ink.sum())):
                ys_, xs_ = np.nonzero(ink & solid)
                pr.append(problem('on_art', f'{on} raw px of its letters over the drawing (raw px {[int(xs_.min() + cr[0]), int(ys_.min() + cr[1]), int(xs_.max() + cr[0]), int(ys_.max() + cr[1])]}) where the raw\'s letters keep clear of it',
                                  'it covers the drawing (a face) the raw leaves free',
                                  f'edit_text {{"n":{n},"size":…,"hscale":85}} smaller or narrower down to 85%, or "dx"/"dy" off it; a shorter translation when nothing fits'))
    return out


MIRROR = {'¿': '?', '¡': '!'}


def unpaired(text):
    """The first sentence of a Spanish text whose closing marks are not the mirror of its opening ones (QP1's
    "¿ME ESCUCHAS, MALDITO BASTARDO!?": ¿ opens what !? closes): (its opening, its closing, the pair to set: ¡¿ … ?!)
    or None. A sentence that only opens or only closes says nothing (a line cut between balloons). "¿¡…!?" pairs.
    QP3's sbr p001 "¿¡ME ESCUCHAS, MALDITO!?" is paired."""
    for m in re.finditer(r'([¡¿]+)[^¡¿!?]*?([!?]+)', text or ''):
        op, cl = m.group(1), m.group(2)
        if ''.join(MIRROR[c] for c in reversed(op)) == cl:
            continue
        both = set(op) | {'¿' if c == '?' else '¡' for c in cl}
        if len(both) == 1:
            # (one kind of mark, more or fewer of them on a side: as many opening as closing, QP3 facil p002's
            # "¡HAZLO!!")
            c = next(iter(both))
            k = max(len(op), len(cl))
            return op, cl, f"{c}…{MIRROR[c]}" + (f" or {c * k}…{MIRROR[c] * k}" if k > 1 else '')
        want = '¿¡' if op == '¿¡' else '¡¿'
        return op, cl, f"{want}…{''.join(MIRROR[c] for c in reversed(want))}"
    return None


CUT = re.compile(r'(?<![^\W\d_])([^\W\d_]{1,2})(\.{2,}|…)')


def cut_breath(raw_text, text):
    """A word the raw cuts at its start ("H…", "MM…": a breath begun) lettered as a whole word of those letters
    ("HAA…", two kinds of letters at most: a work's breath rule for full breaths, HAH -> HAA, QP1's sbr p002):
    (ours, the raw's) or None."""
    for m in CUT.finditer(raw_text or ''):
        cut = m.group(1).upper()
        for w in re.finditer(r'(?<![^\W\d_])([^\W\d_]+)(\.{2,}|…)', text or ''):
            # (a breath's letters, two kinds at most: "IBA…" for a stammered "I…" is a word)
            if len(w.group(1)) >= len(cut) + 2 and w.group(1).upper().startswith(cut) and len(set(w.group(1).upper())) <= 2:
                return w.group(0), m.group(0)
    return None


def halo_on_art(it):
    """Letters on the art in a halo: what they weigh and lean reads the halo and the tone around it, Death Note's "FLIP" 0.45 of its
    height against its twin's 0.07 at the same size: "lighter", "bold", and black blobs for it. page_auto's face stands; no measure moves it."""
    return it.get('kind') == 'on_art' and bool((it.get('hint') or {}).get('stroke'))


def landed_masks(masks, items):
    """The items whose see-through mask (`land`) or sign's mask (`covers`: what's lettered over a sign is in it) ran and whose clean from it is on the page. -> {n}."""
    on = {int(it['n']): set(it.get('cleaned') or ()) for it in items}
    out = {int(m['n']) for m in masks.values() if m.get('land') and m.get('n') is not None and m.get('state') == 'queued' and m.get('name') in on.get(int(m['n']), ())}
    for m in masks.values():
        if m.get('covers') and m.get('state') == 'queued' and m.get('name') in on.get(int(m['n']), ()):
            out |= {int(c) for c in m['covers']}
    return out


SEAM_SEEN = 1.6  # a mask's edge this many times as contrasted as the ground beside it: its seam shows


def seam_contrast(clean1, mask):
    """How much a line runs along the edge of a landed mask: the fine contrast on that edge over the ground's a little to each side, on plain ground (bench p2's cleans 1.5 to 1.95 read off their small JPEGs, a joined one 1 at most). `clean1`: BGR, `mask`: bool, one crop, raw px. -> ratio, 0.0 when there's too little plain edge."""
    m = mask.astype(np.uint8)
    g = cv2.cvtColor(clean1, cv2.COLOR_BGR2GRAY).astype(np.float32)
    edge = (cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0) & ~(cv2.erode(m, np.ones((3, 3), np.uint8)) > 0)
    side = (cv2.dilate(m, np.ones((13, 13), np.uint8)) > 0) & ~(cv2.erode(m, np.ones((13, 13), np.uint8)) > 0) & ~(cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    plain = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, np.ones((9, 9), np.uint8)) < 30
    if (edge & plain).sum() < 300 or (side & plain).sum() < 300:
        return 0.0
    hp = np.abs(g - cv2.GaussianBlur(g, (0, 0), 3.0))
    return round(float(hp[edge & plain].mean()) / max(0.5, float(hp[side & plain].mean())), 2)


def ran_deep(ctx, it):
    """The mask Manga LaMa ran for an item, when its holes ran far deeper than the letters' strokes (page.too_deep: Opus's p001, boxes painted over
    "THOK" left a white smear): -> (its id, its depth, the strokes', raw px) or None."""
    project, ch, pg = ctx['page']
    n, on = int(it['n']), set(it.get('cleaned') or ())
    raw1 = ctx['raw1']
    seen = set()
    # (the last one queued for each clean is the one that ran: Fire Punch p001's m1, taken off and run again as m8, was named)
    for mid, m in sorted(P.load_aimasks(project, ch, pg)['masks'].items(), key=lambda x: -float(x[1].get('at') or 0)):
        # (its clean is one of the item's: an agent's painted mask has no item of its own, Opus's m3 for "THOK")
        ran = ({m.get('name')} | set(m.get('passes') or ())) & on
        if m.get('state') != 'queued' or m.get('land') or not ran or ran <= seen:
            continue
        seen |= ran
        try:
            _, am = P.aimask_load(project, ch, pg, mid)
        except ValueError:
            continue
        H1, W1 = raw1.shape[:2]
        if am.shape != (H1, W1):
            am = cv2.resize(am, (W1, H1), interpolation=cv2.INTER_AREA)
        got = sfxfit.letters_mask(raw1, it['text_box'])
        if not got:
            return None
        lm, (ax, ay), _ = got
        ink = np.zeros((H1, W1), bool)
        ink[ay:ay + lm.shape[0], ax:ax + lm.shape[1]] = lm > 0
        x0, y0, x1, y1 = [int(v) for v in m['box']]
        deep, strokes = P.hole_depth(am[y0:y1, x0:x1] > 127), P.hole_depth(ink[y0:y1, x0:x1])
        return (mid, deep, strokes) if P.too_deep(deep, strokes) else None
    return None


def ran_once(ctx, it):
    """The AI mask Manga LaMa ran for an item's clean in one pass only, when it is big enough for three (page.AGAIN_PX,
    its passes 2 and 3 came later than it): its id, or None. Fire Punch p001's THOK, m11, run before them."""
    project, ch, pg = ctx['page']
    on = set(it.get('cleaned') or ())
    for mid, m in sorted(P.load_aimasks(project, ch, pg)['masks'].items(), key=lambda x: -float(x[1].get('at') or 0)):
        if m.get('state') != 'queued' or not ({m.get('name')} | set(m.get('passes') or ())) & on:
            continue
        if m.get('land') or m.get('again') or float(m.get('px') or 0) < P.AGAIN_PX:
            return None
        return mid
    return None


def landed_mask(ctx, n, cr):
    """Item n's see-through mask that ran, on the crop `cr` (raw px), or None."""
    if int(n) not in (ctx.get('land_masks') or ()):
        return None
    project, ch, pg = ctx['page']
    for mid, m in P.load_aimasks(project, ch, pg)['masks'].items():
        if m.get('land') and m.get('n') == int(n) and m.get('state') == 'queued':
            try:
                _, am = P.aimask_load(project, ch, pg, mid)
            except ValueError:
                return None
            H1, W1 = ctx['raw1'].shape[:2]
            if am.shape != (H1, W1):
                am = cv2.resize(am, (W1, H1), interpolation=cv2.INTER_AREA)
            return am[cr[1]:cr[3], cr[0]:cr[2]] > 0
    return None


def see_through_problems(raw1, clean1, it, st, cr, me, landed=False, veil=None, mask=None, has_reading=False):
    """A clean on a see-through balloon or box (flow.see_through) against the raw's look without letters: the drawing
    seen through its white where the letters were. A ghost: the clean still has edges along the raw letters' contours
    (grey outlines, the rims' white a fill left); a patch: the clean flat there (one white, a smooth gradient) while the
    raw's ground around the letters shows the drawing, or that ground around them repainted (a fill or bubble_clean
    over the whole balloon or box). `clean1` the clean's crop `cr` at raw px. `landed`: Manga LaMa's result on the mask made for
    it (flow.see_through_mask) is that clean: a patch has nothing better to send it to. `veil`: its white's place when known (raw px):
    the drawing past it is no letter of it. `mask`: its AI mask on that crop, raw px (seam_contrast). -> problems."""
    n = int(it['n'])
    x0, y0, x1, y1 = cr
    ink = flow.see_through_ink(raw1, it, st)[y0:y1, x0:x1]
    if ink.sum() < 40:
        return []
    lh = st['lh']
    out = []
    # (its letters still dark on the clean: the ones across a balloon's rim or past a box's edge a mask missed,
    # yeo's "ACQUAINTANCE" a row of letter bits, "APPRECIATION"'s A on the art; the outline's own line is kept)
    cg0 = cv2.cvtColor(clean1, cv2.COLOR_BGR2GRAY)
    still = ink & (cg0 < st['level'])
    # (with the raw's white rim beside them still white: the drawing redrawn past the rim is dark there too)
    rw = flow.see_through_rim(raw1[y0:y1, x0:x1], ink, st) & ~ink & (cg0 >= 230)
    n_, lab = cv2.connectedComponents(still.astype(np.uint8), connectivity=8)
    if n_ > 1:
        on = np.unique(lab[still & (cv2.dilate(rw.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)])
        still = np.isin(lab, on[on > 0])
    if st['ellipse']:
        still &= ~(flow.outline_band(cv2.cvtColor(raw1, cv2.COLOR_BGR2GRAY), st['ellipse'], st.get('th') or 0)[y0:y1, x0:x1] > 0)
    if veil:
        # (the box's frame and the dark art past it read as letters in its zone: a clean right to the frame said 274 px left on yeo p001)
        still &= P.veil_area(veil, *still.shape, x0, y0)
    still = specks_out(still, 6)
    me['see_left'] = int(still.sum())
    # (the model read the clean: review_item said what's left of its letters)
    if not has_reading and still.sum() > max(LEFT_PX, LEFT_LETTER * lh * lh):
        b = bbox(still)
        at = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
        out.append(problem('leftover', f"{int(still.sum())} px of the raw's letters still on the clean of its see-through ground, raw px {at}",
                           'original text visible (letters across its balloon\'s rim or past its box\'s edge; painted magenta on review\'s picture)',
                           f'ai_mask {{"n":{n},"shapes":[{flow.pad(at, 0.3, 3, raw1.shape[1], raw1.shape[0])}],"from":"letters"}}, check it, then '
                           'ai_remove {"mask":"<id>"}'))
        out[-1]['_left'] = (x0, y0, still)  # (raw px: review paints it)
    if mask is not None:
        me['seam'] = seam_contrast(clean1, mask)
        if me['seam'] >= SEAM_SEEN:
            # (no redo: the same mask draws the same seam, it changed nothing and cost a round on yeo p001: a note)
            out.append(dict(problem('ghost', f"a line along the edge of its AI mask {me['seam']}x the ground beside it", "the letters' shapes show as a pattern on the box",
                                    NEXT_RUNG['ghost']), stuck=True))
    r = max(3, int(0.2 * lh)) | 1
    place = cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))) > 0
    reg = st['zone'][y0:y1, x0:x1]
    cg = cv2.cvtColor(clean1, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rg = cv2.cvtColor(raw1[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    # (the raw's letters' contours, their core's and their rim's: a clean that still has edges along them shows the
    # letters, a ghost; the drawing seen through the white, redrawn, has its edges anywhere)
    def band(m):
        u = m.astype(np.uint8)
        return (cv2.dilate(u, np.ones((3, 3), np.uint8)) > 0) & ~(cv2.erode(u, np.ones((3, 3), np.uint8)) > 0)
    ring = (cv2.dilate(place.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3 * r, 3 * r))) > 0) & ~place & reg
    edges = (band(ink) | band(place)) & reg
    sm = cv2.GaussianBlur(cg, (0, 0), 1.0)
    gm = np.hypot(cv2.Sobel(sm, cv2.CV_32F, 1, 0), cv2.Sobel(sm, cv2.CV_32F, 0, 1))
    e_g = float(gm[ring].mean()) if ring.any() else 0.0
    e_c = float(gm[edges].mean()) if edges.any() else 0.0
    me['ghost'] = round(e_c / max(1.0, e_g), 2)
    # (the drawing seen through around the letters, past Manga LaMa's brush: a redraw leaves it as the raw has it, a
    # fill or bubble_clean over the whole balloon or box repaints it, blotches and all)
    far_ = (cv2.dilate(place.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * r + 1,) * 2)) > 0) & \
        ~(cv2.dilate(place.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0) & st['region'][y0:y1, x0:x1]
    moved = float((np.abs(cg - rg)[far_] > 6).mean()) if far_.sum() >= 50 else 0.0
    me['ground_moved'] = round(moved, 2)
    ghost = specks_out(edges & (gm > 2 * e_g + GHOST_D), 6)
    gh = int(ghost.sum())
    if e_c > GHOST_K * e_g + 3 and gh > max(LEFT_PX, LEFT_LETTER * lh * lh):
        b = bbox(ghost)
        at = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
        said = problem('ghost', f"ghosts of the raw's letters on its see-through ground (edges along them {me['ghost']}x the ground's), "
                       f"raw px {at}", 'the letters still read under the new text (a fill on the drawing seen through)',
                       'for the person: Manga LaMa already ran on the mask made for this ground and no tool does better; say it in your note' if landed else
                       f'clean_items {{"items":[{n}],"redo":true}} (takes back its clean; its letters as an AI mask: Manga '
                       'LaMa draws the see-through white over the drawing again)')
        out.append(dict(said, stuck=True) if landed else said)

    def spread(img):
        m_ = cv2.blur(img, (7, 7))
        return np.sqrt(np.maximum(0, cv2.blur(img * img, (7, 7)) - m_ * m_))
    flat = place & (spread(cg) < FLAT_STD)
    share = float(flat.sum()) / max(1, int(place.sum()))
    raw_flat = float((ring & (spread(rg) < FLAT_STD)).sum()) / max(1, int(ring.sum()))
    me['flat'] = round(share, 2)
    is_flat = share >= FLAT_SHARE and raw_flat < 0.5 * share and flat.sum() >= 0.5 * lh * lh
    if (is_flat or moved > MOVED) and not landed:
        b = bbox(flat if is_flat else far_ & (np.abs(cg - rg) > 6))
        at_ = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
        said = (f"{round(100 * share)}% of the letters' place flat on its see-through ground (the raw's around them {round(100 * raw_flat)}%)"
                if is_flat else f"the drawing seen through around the letters repainted ({round(100 * moved)}% of it changed)")
        out.append(problem('patch', f"{said}, raw px {at_}", 'a blotch of plain white where the drawing shows through',
                           f'clean_items {{"items":[{n}],"redo":true}} (takes back its clean; its letters as an AI mask: Manga '
                           'LaMa draws the see-through white over the drawing again)'))
    return out


def hand_problems(it, layer, lang):
    """A handwriting item's text against its raw (detect's `hand`): lettered in a comic font where the raw is
    written by hand (q13's diary in Latin Anime Ice, in capitals), and fewer lines than the raw's (a line of the diary
    dropped: "C-o Nakamura, D-rou"). -> problems."""
    n = int(it['n'])
    out = []
    font = (layer.get('style') or {}).get('font') or ''
    hint = it.get('font_hint') or {}
    if font and not letterfit.hand_font(font) and not (hint.get('hand') and str(hint.get('family') or '').lower() == font.lower()):
        pick = hint.get('family') if hint.get('hand') else None
        out.append(problem('font', f'{font}: a comic font where the raw is handwriting', 'the raw is written by hand (a note, a diary)',
                           f'letter_items {{"lang":"{lang}","items":[{{"n":{n},"text":"…","role":"note"' + (f',"font":"{pick}"' if pick else '') + '}]}} (a hand-lettered font)'))
    n_r = len(it.get('lines') or [])
    n_t = (layer.get('text') or '').count('\n') + 1
    if n_r >= 2 and n_t < n_r:
        out.append(problem('lines', f'{n_t} lines where the raw writes {n_r}', 'a line of the raw dropped or two run together: handwriting keeps the raw\'s lines',
                           f'letter_items {{"lang":"{lang}","items":[{{"n":{n},"text":"…"}}]}} with every line of the raw translated, one line each ("…\\n…")'))
    return out


def font_capitals(family, size):
    """The capitals' height a text's font draws at `size` (raw px), or None (its font unknown)."""
    import agent
    import fontpick
    try:
        return fontpick.cap_ratio(P.font_file(agent._font_file_of(family or ''))) * float(size) if family and size else None
    except Exception:  # noqa: BLE001
        return None


def small_block(of, wid, hei):
    """Whether a text's block (its width and height over the raw's, block_share) is much smaller than the raw's, its
    letters (`of`, of_raw) under the raw's height: review's "block" where the text does not fill its balloon."""
    if not of or of >= SMALL_OF:
        return False
    return max(wid, hei) < SMALL_BLOCK or (min(wid, hei) < SMALL_SIDE and max(wid, hei) < 0.9) or (wid * hei < SMALL_AREA and max(wid, hei) < SMALL_FULL)


def layer_font_file(st, hint=None):
    """A layer's font file (its style's family and face; the view may leave the face out: then its item's font
    hint's, of the same family): the face's own file when the library has it, else the family's first (SBR's
    "CC Wild Words Int" Bold Italic was planned in its Italic, its aim a size bigger)."""
    import agent
    fam, sty = st.get('font') or '', st.get('fontStyle') or ''
    if not sty and isinstance(hint, dict) and letterfit.family_key(hint.get('family') or '') == letterfit.family_key(fam):
        sty = hint.get('face') or ''
    try:
        # (the file served in that face, its regular one when none is said: "CCVictorySpeech" alone is its Bold Italic
        # by the family's first, and q3s p012's upright "SOMOS…" read leaning +26°)
        got = flow.text_font({'font': fam, 'fontStyle': sty})
        if got != fam:
            return got
    except Exception:  # noqa: BLE001
        pass
    if fam and sty and sty.lower() != 'regular':
        try:
            return agent._font_file_of(f'{fam} {sty}')
        except ValueError:
            pass
    return agent._font_file_of(fam)


def fit_of(ctx, it, layer, size0):
    """A text's size against the raw's letters by letter_items' own measure (letterfit.of_raw on flow.raw_height,
    the size it aims at) and its ladder's plan for the text (letterfit.best_plan, made when asked). -> {of, lh,
    raw_lh, sure, aim, ff, hscale, plan} or None (its font unknown, the raw's letters unmeasured)."""
    import agent
    import fontpick
    st = layer.get('style') or {}
    try:
        ff = layer_font_file(st, it.get('font_hint'))
        capr = fontpick.cap_ratio(P.font_file(ff))
    except Exception:  # noqa: BLE001
        return None
    if not size0 or not capr:
        return None
    g = ctx.setdefault('rawpage', letterfit.RawPage(ctx['raw1']))
    inside = flow.balloon_inside(g.raw, it)
    ground, spread = flow.item_ground(g.raw, it, inside)
    raw_lh, sure = flow.raw_height(g, it, 'dialogue', inside, ground, spread)
    if not raw_lh:
        return None
    aim = round(raw_lh / capr, 1)
    # (from the width letter_items starts at: its font_hint's, a font wider than the raw's letters narrowed)
    fh = it.get('font_hint') or {}
    h0 = int(fh.get('hscale') or 100) if letterfit.family_key(fh.get('family') or '') == letterfit.family_key(st.get('font') or '') else 100
    memo = {}

    # (its lines as far apart as the layer has them: unoverlap may have opened them for accents, past the raw's)
    b_ = layer.get('bounds') or []
    lead = letterfit.layer_leading(layer.get('text'), ff, size0, b_[3] / ctx['k']) if len(b_) == 4 and not layer.get('rotation') else None

    def plan():
        if 'p' not in memo:
            memo['p'] = letterfit.best_plan(g, it, layer.get('text') or '', ff, aim, sure, h0, lead)
        return memo['p']

    def like_plan():
        # (the ladder's first plan whose lines are like the raw's: review's "lines" fixed by a call)
        if 'l' not in memo:
            memo['l'] = letterfit.plan_ladder(g, it, letterfit.unbroken(layer.get('text') or ''), ff, aim, sure, h0, lead=lead, like_only=True)
        return memo['l']
    def words_plan(words):
        # (words as the agent gave them: a layout's cut word whole again)
        return letterfit.plan_ladder(g, it, ' '.join(str(words).split()), ff, aim, sure, h0, lead=lead, like_only=True)
    def room():
        # (how long a translation fits at the raw's size: a shorter one's length)
        if 'r' not in memo:
            memo['r'] = letterfit.room_letters(g, it, layer.get('text') or '', ff, aim, h0) if sure else None
        return memo['r']
    return {'of': letterfit.of_raw(size0, capr, raw_lh), 'lh': size0 * capr, 'raw_lh': raw_lh, 'sure': sure, 'aim': aim, 'ff': ff, 'capr': capr, 'lead': lead,
            'hscale': round(float(st.get('hscale') or 100)), 'plan': plan, 'like_plan': like_plan, 'words_plan': words_plan, 'room': room,
            'g': g, 'it': it}


HEAVIER_TRY = 6  # the library's faces closest in look to a text's tried for one as heavy as the raw's that fits


def heavier_faces(ff, ratio, text):
    """The library's faces heavier than `ff` by about 1 / `ratio` (the text's weight over the raw's), as heavy as the
    raw's within LIGHT..HEAVY, with every letter of `text`: its own family's first, then the closest in lean and
    width. -> [(family, font file as typeset takes it, path, weight over the raw's)]."""
    import fontpick
    index = fontpick.feature_index([(fam, p_, P.font_file(p_)) for fam, p_ in P.font_index()],
                                   os.path.join(P.ROOT, '.capikoma', 'font-features.json'), lambda *_: None)
    me = next((e[3] for e in index if os.path.realpath(e[2]) == os.path.realpath(P.font_file(ff))), None) or fontpick.font_features(P.font_file(ff))
    if not me or not me.get('sw'):
        return []
    fam0 = letterfit.family_key(next((e[0] for e in index if os.path.realpath(e[2]) == os.path.realpath(P.font_file(ff))), ''))
    out = []
    for fam, rel, fp, f in index:
        w = ratio * f['sw'] / me['sw']
        if not LIGHT <= w <= HEAVY or P.missing_glyphs(rel, text):
            continue
        d = (letterfit.family_key(fam) != fam0, abs(f['slant'] - me['slant']) / 8.0 + abs(np.log(f['adv'] / max(1e-3, me['adv']))) * 1.5 + abs(np.log(w)))
        out.append((d, fam, rel, fp, w))
    return [x[1:] for x in sorted(out, key=lambda x: x[0])]


def heavier_fix(n, fo, now, ratio, layer, faux):
    """A text lighter than the raw's: the face that passes weight AND fits the item's room at the raw's size
    (letter_items' ladder in it), named in its call; none: faux bold, or a note that none fits."""
    import fontpick
    if fo:
        for fam, rel, fp, w in heavier_faces(fo['ff'], ratio, layer.get('text') or '')[:HEAVIER_TRY]:
            try:
                capr = fontpick.cap_ratio(fp)
                p = letterfit.best_plan(fo['g'], fo['it'], layer.get('text') or '', rel, round(fo['raw_lh'] / capr, 1), fo['sure'], 100, None) if capr else None
            except Exception:  # noqa: BLE001
                p = None
            if p and not p['low']:
                name = str(rel).replace('\\', '/').split('/fuentes/', 1)[-1]
                call = letterfit.plan_call(n, p, now).replace(f'{{"n": {n},', f'{{"n": {n}, "font": {json.dumps(name, ensure_ascii=False)},', 1)
                return call + f' ({fam}: {w:.2f} of the raw\'s weight, fits at size {p["size"]})'
    if not faux:
        return f'edit_text {{"n":{n},"bold":true}} (no face of the library as heavy as the raw\'s fits its room at its size)'
    return 'none: no face of the library as heavy as the raw\'s fits its room at its size; a shorter translation in a heavier face, or leave it'


def refit(n, fo, now, otherwise):
    """The fix for a text over or on its balloon's outline: centred, then letter_items' ladder's plan (the biggest
    size that fits, its lines broken to the room) or a shorter translation; `otherwise` without a plan."""
    if not fo:
        return otherwise
    p = fo['plan']()
    if p and not p['low']:
        return f'center_in_balloon {{"n":{n}}}; if it still crosses: ' + letterfit.plan_call(n, p, now)
    return f'center_in_balloon {{"n":{n}}}; if it still crosses: ' + letterfit.shorter_said(n, now['size'], fo['aim'], p, fo.get('room', lambda: None)())


def lines_fix(n, fo, now):
    """The fix for lines unlike the raw's: letter_items' ladder's first plan with lines like the raw's, as calls
    (page_auto does them); a shorter translation when that plan is smaller than the raw's letters; else the sketch."""
    sketch = (f'edit_text {{"n":{n},"text":"…\\n…","point":true}} with the raw\'s breaks (after its commas and ellipses, its last short word alone), '
              'its own words broken again: never words added to fill lines, nor a short word alone where the work\'s rules avoid it')
    if not fo or not fo.get('like_plan'):
        return sketch
    p = fo['like_plan']()
    if p and not p['low']:
        return letterfit.plan_call(n, p, now)
    return (letterfit.shorter_said(n, now['size'], fo['aim'], p, fo.get('room', lambda: None)()) + ': at the raw\'s letters\' size no lines like the raw\'s fit this text '
            'here (its breaks after its commas and ellipses, its last short word alone)') if p else sketch


def hyphen_fix(n, fo, now, words=None):
    """The fix for a word the layout cut with a hyphen: the agent's `words` (page_auto's) planned by letter_items'
    ladder, lines like the raw's and no word cut, as calls; a shorter word when only a size smaller than the raw's
    letters holds them whole; else the sketch."""
    sketch = f'edit_text {{"n":{n},"text":"…","point":true}} with the breaks between words, or a size smaller, or a shorter word'
    if fo and not (words and fo.get('words_plan')):
        # (a shorter word as long as the room holds: L2-2's "¡DEMO-/NIOS!" in a "DAMN!" balloon of 5)
        room = fo.get('room', lambda: None)()
        return sketch + (f' (a shorter translation{letterfit.room_said(room)})' if room else '')
    if not fo or not words or not fo.get('words_plan'):
        return sketch
    p = fo['words_plan'](words)
    if p and not p['low']:
        return letterfit.plan_call(n, p, now)
    return 'a shorter word: ' + letterfit.shorter_said(n, now['size'], fo['aim'], p, fo.get('room', lambda: None)())


def ring_outline(ctx, tb, tbox, ground):
    """Coloured letters in a dark outline (flow.raw_style, as letter_items sets them) against the raw's: none on the
    text, or much thinner (RING_THIN, flow.ring_width on both views: the outline's mean width). None when the raw's
    letters have no outline it would set (black letters on a white balloon)."""
    k = ctx['k']
    up = lambda b: [v * k for v in b]
    s_r = flow.raw_style(ctx['rawv'], up(tb), ground)
    st = flow.item_style(s_r, np.asarray(ground)[::-1]).get('stroke') if s_r else None
    if not st or not tbox:
        return None
    wr = flow.ring_width(ctx['rawv'], up(tb), flow._rgb(s_r['color'])[::-1], flow._rgb(st['color'])[::-1], ground, int(round(flow.RING_REACH * k)))
    if not wr:
        return None
    wr /= k
    s_t = flow.raw_style(ctx['final'], up(tbox), ground)
    wt = None
    if s_t and s_t.get('stroke'):
        wt = flow.ring_width(ctx['final'], up(tbox), flow._rgb(s_t['color'])[::-1], flow._rgb(s_t['stroke']['color'])[::-1], ground,
                             int(round(flow.RING_REACH * k)))
    wt = (wt or 0.0) / k
    said = ''
    if wt < 0.5:
        said = f'no outline; the raw\'s letters have one {wr:.1f} px wide ({st["color"]})'
    elif wt < RING_THIN * wr:
        said = f'its outline {wt:.1f} px wide against the raw\'s {wr:.1f}'
    size = float(np.clip(round(wr * 2) / 2, 1, 6))
    return {'raw': [round(wr, 1), st['color']], 'ours': [round(wt, 1), (s_t.get('stroke') or {}).get('color') if s_t else None], 'said': said,
            'size': size, 'color': st['color']}


def word_fix(n, lang):
    """The fix of a face on one letter of a word drawn letter by letter: the whole word in one call, one face."""
    return (f'a letter of a word drawn letter by letter: one face for the whole word, never this letter alone. match_font {{"n":{n}}}, then '
            f'letter_items {{"lang":"{lang}","items":[{{"n":{n},"text":"…","font":"<its pick>"}}, … every other letter of the word with the same font]}}; '
            'or leave it: the word reads as one')


def sfx_layer(raw1, it, layer, lang, me):
    """A sound effect's text layer against the raw's letters (sfxfit's measures, as letter_items sets it): turned as
    the raw's where their angle is sure (q3-q8's "¡Clac!" level for a "Shut" tilted 16°), and in a brush where the
    raw's is one (sfxfit.plain_for: Gilles' Comic Font's even pen for it). -> [problem]."""
    n = int(it['n'])
    st = layer.get('style') or {}
    out = []
    try:
        m = sfxfit.measure(raw1, it)
    except Exception:  # noqa: BLE001
        m = None
    if not m:
        return out
    a = m['angle'] or {}
    rot = float(st.get('rotation') or 0)
    if a.get('sure'):
        me.update(angle=rot, raw_angle=a['angle'])
        if abs(rot - a['angle']) > ANGLE_OFF:
            out.append(problem('angle', f"turned {rot:+.0f}° where the raw's letters are at {a['angle']:+.0f}° (their estimates "
                                        f"{', '.join(str(v) for v in a['estimates'])})", 'not turned like the raw' if abs(a['angle']) > abs(rot) else 'turned unlike the raw',
                               f'edit_text {{"n":{n},"angle":{a["angle"]}}}'))
    text = ' '.join(str(layer.get('text') or '').split())
    import agent
    try:
        ff = agent._font_file_of(st['font']) if st.get('font') else None
    except ValueError:
        ff = None
    f = sfxfit.font_stroke(P.font_file(ff), text, m['stroke']['h']) if ff and text else None
    if flow.one_letter(text):
        me['apart'] = True
    if f:
        me.update(contrast=round(f['contrast'], 2), raw_contrast=round(m['stroke']['contrast'], 2))
        # (a face of the owner's sound palette is the pick type_auto made on purpose: never called an even pen against it,
        # Fire Punch c007 p187's AM in Wild Words Italic flagged every run, the agent sent it to Go Boom!)
        palette = {x.lower() for v in flow.SFX_PALETTE.values() for x in v}
        if str(st.get('font') or '').lower() not in palette and sfxfit.plain_for(f, m['stroke'], m['outlined']):
            out.append(problem('font', f"{st.get('font')}: an even pen's stroke (contrast {f['contrast']:.2f}) where the raw's is a brush's ({m['stroke']['contrast']:.2f})",
                               "its letters' form is unlike the raw's stroke",
                               word_fix(n, lang) if me.get('apart') else f'match_font {{"n":{n}}}, then letter_items {{"lang":"{lang}","items":[{{"n":{n},"text":"…","font":"<its pick>"}}]}}'))
    return out


COVER_PX = 150     # raw px of a sound's letters on the drawing past where the raw's letters were: it covers what the raw's didn't (a face, an eye, a hand)
COVER_SHARE = 0.03  # ... and this share of its letters
SOUND_LEAST_OFF = 0.08  # (a sound's letters this near flow.SOUND_LEAST of the raw's: at the least lettering sets it, a note)


def sound_place(raw1, clean1, tm1, it, layer, cr, tbox, others=()):
    """A sound's text on the final page (raw px: `clean1` the clean's crop `cr`, `tm1` the text's letters on it) against the raw's: on the drawing
    past where the raw's letters were and a margin of empty ground round them (flow.sound_core: Fire Punch p010's ¡MUAK! across the boy's eye), and
    read against the clean under its bounds `tbox` (flow.unread: Haiku's white ¡MUAC! on hair the clean made light), and never over another text's balloon
    or words (`others`: the page's items; FP p005's ¡POM! over "...BUENO."). `cr`: the crop's corner. -> [problem]."""
    n = int(it['n'])
    out = []
    on = tm1 & flow.others_room(others, it, cr, tm1.shape, 0) if others and tm1.any() else None
    if on is not None and on.sum() >= COVER_PX:
        ys, xs = np.nonzero(on)
        at = [int(xs.min() + cr[0]), int(ys.min() + cr[1]), int(xs.max() + 1 + cr[0]), int(ys.max() + 1 + cr[1])]
        out.append(problem('covers_art', f'{int(on.sum())} px of its letters over another text\'s balloon or words, raw px {at}',
                           'a sound never lies over a balloon or another text, whatever room it has',
                           f'letter_items {{"items":[{{"n":{n},"text":"…"}}]}} (lettered again it keeps off them), or a shorter word'))
        return out
    got = sfxfit.letters_mask(raw1, it['text_box'])
    st = layer.get('style') or {}
    g = cv2.cvtColor(clean1, cv2.COLOR_BGR2GRAY) if clean1.ndim == 3 else clean1
    lh = float(((sfxfit.measure(raw1, it) or {}).get('stroke') or {}).get('h') or (it['text_box'][3] - it['text_box'][1]))
    if got and tm1.any():
        m, (ax, ay), _ = got
        ink = np.zeros(tm1.shape, bool)
        x0, y0 = ax - cr[0], ay - cr[1]
        sub = m[max(0, -y0):, max(0, -x0):] > 0
        sub = sub[:max(0, ink.shape[0] - max(0, y0)), :max(0, ink.shape[1] - max(0, x0))]
        ink[max(0, y0):max(0, y0) + sub.shape[0], max(0, x0):max(0, x0) + sub.shape[1]] = sub
        r_ = raw1[cr[1]:cr[1] + g.shape[0], cr[0]:cr[0] + g.shape[1]]
        if r_.shape[:2] == g.shape:
            ink |= flow.took(cv2.cvtColor(r_, cv2.COLOR_BGR2GRAY), g, [v - o for v, o in zip(it['text_box'], (cr[0], cr[1], cr[0], cr[1]))])
        art = flow.drawing(g) & ~ink
        over = tm1 & art & ~flow.sound_core(ink, lh, art)
        px = int(over.sum())
        if px >= COVER_PX and px >= COVER_SHARE * tm1.sum():
            ys, xs = np.nonzero(over)
            at = [int(xs.min() + cr[0]), int(ys.min() + cr[1]), int(xs.max() + 1 + cr[0]), int(ys.max() + 1 + cr[1])]
            out.append(problem('covers_art', f'{px} px of its letters on the drawing past where the raw\'s were, raw px {at}',
                               "it covers what the raw's sound didn't (a face, an eye, a hand)",
                               f'letter_items {{"items":[{{"n":{n},"text":"…"}}]}} (lettered again it stays on the raw\'s letters, down to '
                               f'{round(flow.SOUND_LEAST * 100)}% of their height for a longer word), or a shorter word'))
            ours, theirs = letter_height(tm1), ((sfxfit.measure(raw1, it) or {}).get('letters_h'))
            if ours and theirs and ours <= (flow.SOUND_LEAST + SOUND_LEAST_OFF) * theirs:
                # (already as small as lettering sets a longer word: only a shorter one does better)
                out[-1].update(at_most=True, fix=f'a shorter word if one says the same: letter_items {{"items":[{{"n":{n},"text":"…"}}]}}; else leave it')
    x0, y0, x1, y1 = [int(round(v)) for v in (tbox[0] - cr[0], tbox[1] - cr[1], tbox[2] - cr[0], tbox[3] - cr[1])]
    under = cv2.blur(g, (5, 5))[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    sty = {'color': st.get('color'), 'stroke': st.get('stroke')}
    share = flow.unread(sty, under)
    if share > flow.SOUND_UNREAD:
        fill = flow.lum(st.get('color')) or 0
        ring = {'size': flow.outline_size(max(2.0, flow.SOUND_RING * lh)), 'color': '#000000' if fill >= 128 else '#ffffff'}
        out.append(problem('contrast', f"fill {st.get('color')}{', outline ' + str((st.get('stroke') or {}).get('color')) if (st.get('stroke') or {}).get('size') else ''}: "
                                       f"{round(share * 100)}% of the clean under it as light or dark as its letters", 'it does not read on the final page',
                           f'edit_text {{"n":{n},"stroke":{json.dumps(ring)}}}'))
    return out


def whole_where_hidden(raw1, it, layers, lang):
    """A sound effect detect found half hidden by the drawing (`partial`: q12's third "Tap", the raw shows "Ta" by a
    wall) lettered whole: none of its layers hidden by a fade (a layer mask) where the raw has an edge across its
    letters (sfxfit.occluder). Read on the layers: said while Manga LaMa waits too. -> [problem]."""
    if not it.get('partial') or any(x.get('mask') for x in layers):
        return []
    try:
        occ = sfxfit.occluder(raw1, it['text_box'], (it.get('hint') or {}).get('letter_height'))
    except Exception:  # noqa: BLE001
        occ = None
    if not occ:
        return []
    n = int(it['n'])
    return [problem('whole', f"lettered whole where the raw's drawing covers its letters on the {occ['side']} (detect's partial: the raw "
                    "shows the word cut by it)", 'the whole word shows over what stands in front of it in the raw',
                    f'letter_items {{"lang":"{lang}","items":[{{"n":{n},"text":"…","occlude":"like_raw"}}]}}')]


def sfx_weight(raw1, it, tm, layer=None, lh=None):
    """A sound effect's text's stroke weight over the raw's (sfxfit.weight_of: stroke_of its letters against
    sfxfit.measure's of the raw's): its `layer`'s font drawing its words, else (faux bold, a font not found) its
    letters on the view, `tm`, filled when outlined; or None when either has too few letters. `lh`: the raw's letters'
    height as review read it, the raw's stroke over it where the measure's letters ran together taller."""
    try:
        m = sfxfit.measure(raw1, it)
    except Exception:  # noqa: BLE001
        m = None
    if not m:
        return None
    if lh and lh < WEIGHT_JOINED * m['stroke']['h']:
        # (letters touching read as one, Fire Punch p005's slanted BOMP 149 px for 68 px letters: its stroke weighed on 149 read
        # Go Boom!'s "¡POM!" five times as heavy)
        m = dict(m, stroke=dict(m['stroke'], sw=m['stroke']['sw'] * m['stroke']['h'] / lh, h=lh))
    # (closed first: light letters on a screentone change the view only over its dark dots, q12's third "Tap" on a
    # light tone read 0.29 of the raw's weight in specks)
    k = max(3, int(round(0.06 * (np.ptp(np.nonzero(tm)[0]) + 1)))) | 1 if tm.any() else 3
    mm, outlined = sfxfit.outlined_fill(cv2.morphologyEx(tm.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))))
    st = (layer or {}).get('style') or {}
    f = None
    if layer is not None and not st.get('fauxBold') and st.get('font') and str(layer.get('text') or '').strip():
        # (its font drawing its words, as letter_items picks it: an outline and a halo on the view are no stroke of
        # its letters, q12's outlined "Tap" read 2.26 times the raw's with them)
        import agent
        try:
            f = sfxfit.font_stroke(P.font_file(agent._font_file_of(st['font'])), ' '.join(str(layer['text']).split()), m['stroke']['h'])
        except Exception:  # noqa: BLE001
            f = None
    f = f or sfxfit.stroke_of(mm)
    return sfxfit.weight_of(f, m['stroke'], m['outlined']) if f else None


def lit_style(img, box, ground):
    """Coloured letters in a dark outline on `img` (a view): {color, stroke: {color}} as hollow_style or raw_style
    reads them, or None."""
    st = flow.hollow_style(img, box, ground) or flow.raw_style(img, box, ground)
    return st if st and st.get('color') and (st.get('stroke') or {}).get('color') else None


def missing_shadow(ctx, tb, tbox, ground):
    """Coloured letters whose outline the raw casts to one side (flow.fill_shadow: SBR's yellow "YOU'D BE DEAD NOW!", a
    black shadow 2 px down and right of a 2 px outline) set without it, or cast under half as far. -> {raw: [distance,
    angle], ours: distance (raw px), said, shadow: the stroke's shadow that matches} or None."""
    k = ctx['k']
    up = lambda b: [v * k for v in b]
    s_r = lit_style(ctx['rawv'], up(tb), ground)
    sh_r = flow.fill_shadow(ctx['rawv'], up(tb), s_r['color'], s_r['stroke']['color']) if s_r else None
    if not sh_r or not tbox:
        return None
    s_t = lit_style(ctx['final'], up(tbox), ground)
    sh_t = flow.fill_shadow(ctx['final'], up(tbox), s_t['color'], s_t['stroke']['color']) if s_t else None
    dr, dt = sh_r['distance'] / k, (sh_t or {}).get('distance', 0.0) / k
    if dt >= SHADOW_SHORT * dr:
        return None
    said = (f'its outline cast {dt:.1f} px against the raw\'s {dr:.1f}' if dt else
            f'no shadow; the raw\'s outline is cast {dr:.1f} px down and right' if 0 < sh_r['angle'] < 180 else
            f'no shadow; the raw\'s outline is cast {dr:.1f} px to one side')
    return {'raw': [round(dr, 1), sh_r['angle']], 'ours': round(dt, 1), 'said': said,
            'shadow': {'distance': round(dr, 1), 'angle': sh_r['angle'], 'color': sh_r['color']}}


def thin_outline(ctx, tb, tbox, ground):
    """Light letters outlined in a dark ink (flow.hollow_style, as letter_items sets them) against the raw's: the
    outline's width and its darkest colour on both views (f8's "Nyan~": 2.5 px of #434343 grey where the raw's is
    black). Coloured letters in a dark outline (SBR's yellow laugh in black, in its balloon or on the art) by
    ring_outline. -> {raw, ours: [width raw px, colour], said: what is off or '', size, color: the stroke that
    matches} or None (not outlined letters)."""
    k = ctx['k']
    up = lambda b: [v * k for v in b]
    h_r = flow.hollow_style(ctx['rawv'], up(tb), ground)
    if not h_r:
        return ring_outline(ctx, tb, tbox, ground)
    h_t = flow.hollow_style(ctx['final'], up(tbox), ground)
    if not h_t:
        # (set as solid letters: H1-3's white "SPLASH" in a dark outline came out dark, review said nothing)
        wr = h_r['stroke']['width'] / k
        dark = filled_dark(ctx['final'], up(tbox), ground)
        if not dark:
            return None
        return {'raw': [round(wr, 1), h_r['stroke']['color']], 'ours': None, 'fill': h_r['color'], 'size': flow.outline_size(wr),
                'color': h_r['stroke']['color'], 'said': f"its letters solid {dark}; the raw's are {h_r['color']} outlined in {h_r['stroke']['color']}"}
    wr, wt = h_r['stroke']['width'] / k, h_t['stroke']['width'] / k
    cr, ct = h_r['stroke']['color'], h_t['stroke']['color']
    lr, lt = [luma(np.array([int(c[5:7], 16), int(c[3:5], 16), int(c[1:3], 16)])) for c in (cr, ct)]
    said = []
    if wt < OUTLINE_THIN * wr:
        said.append(f'its outline {wt:.1f} px wide against the raw\'s {wr:.1f}')
    if lt - lr > OUTLINE_LIGHT:
        said.append(f'its outline {ct} against the raw\'s {cr}')
    return {'raw': [round(wr, 1), cr], 'ours': [round(wt, 1), ct], 'said': '; '.join(said), 'size': flow.outline_size(wr), 'color': cr}


def filled_dark(img, box, ground):
    """The fill of solid letters on `img` in `box`, when it is a dark ink on a light ground (hex), else None."""
    st = flow.raw_style(img, box, ground)
    if not st or st.get('stroke') or luma(np.asarray(ground, float)) < 150:
        return None
    c = st['color']
    return c if luma(np.array([int(c[5:7], 16), int(c[3:5], 16), int(c[1:3], 16)])) < 110 else None


def unlike_lines(lines, like, lone=False):
    """flow.unlike_lines (letter_items' layout keeps clear of the same): what differs, or ''."""
    return '; '.join(x for x in flow.unlike_lines(lines, like, lone) if not count_only_near(x) and not long_last_word(x))


LINES_NEAR = 0.4  # lines more or fewer than the raw's, this share of the raw's: Spanish takes more or fewer, a person passes it


def count_only_near(said):
    """Whether flow.unlike_lines' "N lines where the raw has M" is a count a person passes."""
    m = re.match(r'(\d+) lines where the raw has (\d+)', said)
    return bool(m) and abs(int(m.group(1)) - int(m.group(2))) <= max(2, LINES_NEAR * int(m.group(2)))


def long_last_word(said):
    """flow.unlike_lines' raw's last word alone said of a last word no "NYA?": approved pages keep "DESEO." with its words."""
    m = re.match(r'"(.+)" not alone on the last line', said)
    return bool(m) and len(m.group(1).strip('¡!¿?.,…~-')) > 4


# ---------------------------------------------------------------- the page

def holds(it, items):
    """The number of another item whose letters lie inside this one's box, when this box is many times theirs (a
    false box of detect's around half a panel), or None."""
    x0, y0, x1, y1 = it['text_box']
    area = (x1 - x0) * (y1 - y0)
    for o in items:
        if o is it:
            continue
        a0, b0, a1, b1 = o['text_box']
        if a0 >= x0 - 2 and b0 >= y0 - 2 and a1 <= x1 + 2 and b1 <= y1 + 2 and area >= 4 * (a1 - a0) * (b1 - b0):
            return int(o['n'])
    return None


def page_problems(rows, ctx):
    """What is wrong with the page as a whole: faux bold on most of its texts, heavier than the raw's strokes, where
    the work's rules do not ask for it (bold by habit: each text a little heavy, the page "abuso de negrita")."""
    out = []
    texts = [r for r in rows if r.get('heavy') is not None]
    heavy = [r for r in texts if r.get('faux_bold') and r['heavy'] > BOLD_PAGE]
    if ctx.get('bold_rule') is not True and len(heavy) >= 3 and len(heavy) >= 0.5 * len(texts):
        ns = [r['n'] for r in heavy]
        out.append(dict(problem('bold', f"faux bold on {len(heavy)} of {len(texts)} texts ({', '.join(map(str, ns))}), their strokes "
                                f"{min(r['heavy'] for r in heavy):.2f}-{max(r['heavy'] for r in heavy):.2f} times the raw's for their size",
                                "bold where the raw's letters are not, and the work's rules ask for bold only over the drawing (negrita: "
                                f"{ctx.get('bold_rule')})", 'one POST tools: ' + ', '.join(f'edit_text {{"n":{x},"bold":false}}' for x in ns)),
                        severity='blocker', items=ns))
    alike_leans(rows)
    # (the words as they stand on the page, each item's first text)
    kids = ((ctx.get('groups') or {}).get(f"lang_{ctx.get('lang')}") or {}).get('children') or []
    twins_size(rows, {P.fragment_n(x.get('name') or ''): x.get('text') for x in reversed(kids) if x.get('kind') == 'Type' and P.fragment_n(x.get('name') or '') is not None})
    # (an item the agent set apart from its alike group, `alone: true`, is no member of it)
    out += unlike_fonts([r for r in rows if r.get('n') not in ctx.get('alone', ())], ctx.get('tags'))
    return out


LOST_INK = 0.5  # (a drawn mark lost: under this share of its raw ink still dark in the clean)
LOST_OWN = 0.5  # (and under this share of it on the item's own OCR lines)


def lost_art(items, ctx):
    """Drawing the raw has beside an item's letters that the clean lost: a mark far taller than its letters (an icon,
    a symbol: P.bubble_marks) in its box whose ink the clean no longer shows (yeo p002's horseshoe icons, erased by
    bubble_clean, and review said bueno). -> page problems, one per item: blockers."""
    out = []
    raw1, clean, k = ctx['raw1'], ctx['clean'], ctx['k']
    H, W = raw1.shape[:2]
    meant = ctx.get('meant')
    for it in items:
        # (a balloon's or a caption's: on the art the whole item is its letters, an outlined "Nyan~" no mark)
        if it['kind'] != 'balloon' or it.get('sfx'):
            continue
        # (in a sign's mask: what's gone beside its letters is the sign, out on purpose; the agent of yeo p001 dismissed it by hand)
        if int(it['n']) in (ctx.get('sign_items') or ()):
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in flow.pad(it['text_box'], 0.08, 8, W, H)]
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        g = cv2.cvtColor(raw1[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        m = P.bubble_marks(g, np.ones(g.shape, bool))
        if m is None:
            continue
        cl = cv2.cvtColor(cv2.resize(clean[int(y0 * k):int(y1 * k), int(x0 * k):int(x1 * k)], (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA),
                          cv2.COLOR_BGR2GRAY)
        ink = m & (g < 110)
        if ink.sum() < 30:
            continue
        # (its own lines: heavy italic letters joined into one tall mark are letters, Death Note's "NO... NO WAY..." read as a lost icon on
        # every page_auto and review, 9 rounds of 12 on the bench)
        if len(it.get('lines') or []) >= 2:
            hs_ = [b[3] - b[1] for b in it['lines']]
            own = np.zeros(g.shape, bool)
            pad_ = int(0.5 * float(np.median(hs_)))
            for b in it['lines']:
                own[max(0, b[1] - pad_ - y0):max(0, b[3] + pad_ - y0), max(0, b[0] - pad_ - x0):max(0, b[2] + pad_ - x0)] = True
            if (ink & own).sum() >= LOST_OWN * ink.sum():
                continue
        # (the agent took it on purpose: a shape of its own, a mask it queued; p2's Opus lost 2.5 minutes on a sign's letters it erased)
        if meant is not None and (ink & meant[y0:y1, x0:x1]).sum() >= LOST_OWN * ink.sum():
            continue
        kept = float((cl[ink] < 140).mean())
        if kept < LOST_INK:
            n = int(it['n'])
            ys, xs = np.nonzero(ink)
            at = [x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1]
            out.append(dict(problem('lost_art', f"a drawn mark at {at} raw px (beside item {n}'s letters, {int(ink.sum())} px of ink) is "
                                    f"{round(100 * (1 - kept))}% gone from the clean",
                                    'the clean erased drawing that is not a letter (an icon, a symbol)',
                                    f'clean_items {{"items":[{n}],"redo":true}} (its clean again, the mark kept), then review; you erased it on purpose: '
                                    f'review {{"dismiss":[{{"n":{n},"kind":"lost_art","why":"…"}}]}}'),
                            severity='blocker', items=[n]))
    return out


DAMAGE_DARK = 110  # (the raw's ink: art lines)
DAMAGE_LIGHT = 170  # (gone: paper on the clean)
DAMAGE_PAPER = 215  # (the raw's paper: ink put there was added)
DAMAGE_ADDED_PX = 400  # (a block of ink added: this many raw px, a stroke's edge moved is none)
DAMAGE_PX = 60  # (a piece of art lost: this many raw px of ink or more, a few px of noise are none)


def letter_zones(project, ch, pg, raw_path, shape, items):
    """Where a page's letters were, raw px of a page of `shape`: the mask model's letter pieces grown a few px, the
    dialogue's OCR lines (its text box when it has none) grown by 0.6 of their letter height, and round the letters
    inside the page's AI masks the ring Manga LaMa redraws. A sound's lines and an AI mask's whole shape are no zone when
    the letter pieces are there: Fire Punch c005's cleans ate a head and a face inside a «VRM»'s box and an AI mask drawn
    over the drawing, and nothing said so. -> bool mask."""
    H, W = shape
    zone = np.zeros(shape, np.uint8)
    letters = None
    try:
        import textmask
        got = textmask.load(P.proj_dir(project), ch, pg, raw_path)
        if got is not None and got.labels is not None and (got.labels > 0).any():
            lab = got.labels if got.labels.shape[:2] == shape else cv2.resize(got.labels, (W, H), interpolation=cv2.INTER_NEAREST)
            letters = (lab > 0).astype(np.uint8)
            # (the raw's ink pieces that are mostly letter are letter whole: the top of a «VRM»'s R over the panel's
            # edge, which the mask model left out, was called art lost, Fire Punch c005 p135)
            g = cv2.imread(raw_path, cv2.IMREAD_GRAYSCALE)
            if g is not None:
                g = g if g.shape[:2] == shape else cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
                n, ink, st, _ = cv2.connectedComponentsWithStats((g < DAMAGE_DARK).astype(np.uint8), connectivity=8)
                on = np.bincount(ink[cv2.dilate(letters, np.ones((3, 3), np.uint8)) > 0], minlength=n)
                mostly = np.flatnonzero((on >= ZONE_LETTER_SHARE * st[:, 4]) & (st[:, 4] - on <= ZONE_LETTER_REST))
                mostly = mostly[mostly > 0]
                if len(mostly):
                    letters = letters | np.isin(ink, mostly).astype(np.uint8)
                # (dots and marks beside the letters, the «...» the mask model leaves out: letters too, their clean
                # was called art lost, Fire Punch c007 p183 and the dots under «AH»)
                near_l = cv2.dilate(letters, np.ones((ZONE_DOTS_NEAR, ZONE_DOTS_NEAR), np.uint8)) > 0
                small = np.flatnonzero((st[:, 4] <= ZONE_DOT_PX) & (st[:, 2] <= ZONE_DOT_SIDE) & (st[:, 3] <= ZONE_DOT_SIDE))
                small = small[small > 0]
                if len(small):
                    sel = np.isin(ink, small) & near_l
                    keep = np.unique(ink[sel])
                    if len(keep):
                        letters = letters | np.isin(ink, keep[keep > 0]).astype(np.uint8)
            zone |= cv2.dilate(letters, np.ones((9, 9), np.uint8))
    except Exception:  # noqa: BLE001 (no letter pieces: the lines alone)
        pass
    for it in items:
        for b in it.get('lines') or [it.get('text_box') or it.get('box')]:
            if not b or len(b) != 4:
                continue
            x0, y0, x1, y1 = [float(v) for v in b]
            lh = min(x1 - x0, y1 - y0)
            if letters is not None and lh > ZONE_SOUND_LH * H:
                continue  # (a sound: its letter pieces are its zone, its box holds the drawing)
            p = max(6.0, 0.6 * lh)
            zone[max(0, int(y0 - p)):max(0, int(y1 + p)), max(0, int(x0 - p)):max(0, int(x1 + p))] = 1
    near = None if letters is None else cv2.dilate(letters, np.ones((ZONE_RING, ZONE_RING), np.uint8))
    for mid in P.load_aimasks(project, ch, pg)['masks']:
        try:
            _, am = P.aimask_load(project, ch, pg, mid)
        except ValueError:
            continue
        am = cv2.dilate((cv2.resize(am, (W, H), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8), np.ones((7, 7), np.uint8))
        zone |= am if near is None else (am & near)
    return zone.astype(bool)


ZONE_SOUND_LH = 0.03  # (a line this tall, of the page's height, or more: a sound's)
ZONE_DOT_PX, ZONE_DOT_SIDE, ZONE_DOTS_NEAR = 500, 30, 61  # an ink piece this small, this near a letter: a dot or mark of the text
ZONE_LETTER_SHARE = 0.75  # (an ink piece this much in the letter pieces, and no more than ZONE_LETTER_REST px
ZONE_LETTER_REST = 2500  # out of them, is a letter whole: a balloon's outline a sound's letters touch is not)
ZONE_RING = 9  # (round a letter inside an AI mask, px across: a balloon's outline it touches is no letter)


_RAW_TONE = {}  # tone_flattened: the raw's tone, the last raw seen
_ART_SEEN = {}  # review's art_damage of the last clean seen in this process


def on_tone(raw, box, share=0.15):
    """Whether a screentone or pattern lies round a box of the raw (raw px): a light tone passes for a plain white
    ground, and a fill there flattens it; Fire Punch c007 p175's «BAH» on tone was asked a flat white fill for a ghost
    that wasn't there."""
    H, W = raw.shape[:2]
    m = max(8, int(0.3 * max(box[2] - box[0], box[3] - box[1])))
    x0, y0, x1, y1 = max(0, int(box[0]) - m), max(0, int(box[1]) - m), min(W, int(box[2]) + m), min(H, int(box[3]) + m)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return False
    g = cv2.cvtColor(raw[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw[y0:y1, x0:x1]
    try:
        tone, _ = P.tone_of(g)
    except Exception:  # noqa: BLE001
        return False
    return bool(tone.any()) and float(tone.mean()) >= share


def art_damage(raw, clean, zone, items=(), enlarged=None):
    """Art a clean took away: the raw's dark lines that the clean (`clean`, any size) shows as paper, outside where
    letters were (`zone`, letter_zones), and a pattern it flattened (tone_flattened, kind tone). Pieces near one another
    are one place. `enlarged`: how many times the raw was enlarged with pixel blocks (page.raw_enlarged): the clean's
    base is then the small image scaled smooth (upscale with reduce=real), and the blocks' edges it softened are no art
    lost, so the raw is read as that small image scaled smooth too, and a line thinner than a block is none (una obra de prueba:
    1 to 2 px lines on a block's edge in 14 pages, back after every redo). -> [{box (raw px), px, near (the closest item's
    n), kind?}], the biggest first, at most 6."""
    H, W = raw.shape[:2]
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw
    cl = clean if clean.shape[:2] == (H, W) else cv2.resize(clean, (W, H), interpolation=cv2.INTER_AREA)
    cl = cv2.cvtColor(cl, cv2.COLOR_BGR2GRAY) if cl.ndim == 3 else cl
    if enlarged:
        small = cv2.resize(g, (max(1, round(W / enlarged)), max(1, round(H / enlarged))), interpolation=cv2.INTER_AREA)
        g_lines = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
    else:
        g_lines = g
    lost = ((g_lines < DAMAGE_DARK) & (cl > DAMAGE_LIGHT) & ~zone).astype(np.uint8)
    if enlarged:
        k = max(3, int(round(enlarged)))
        lost = cv2.morphologyEx(lost, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    # (ink the clean put where the raw is paper: a fill's black or grey block, Fire Punch c005 p135)
    added = ((g_lines > DAMAGE_PAPER) & (cl < DAMAGE_DARK)).astype(np.uint8)
    # (a light ring in a dark ground made the ground's dark: a letter's white outline or halo taken with it, no ink put
    # on paper; Fire Punch c007 p187's «AM», white-outlined black letters on a dark tone)
    if added.any():
        dark_round = cv2.blur((g_lines < DAMAGE_DARK).astype(np.float32), (31, 31))
        added &= (dark_round < 0.5).astype(np.uint8)
    added = cv2.morphologyEx(added, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    out = []
    for m, kind in ((lost, None), (added, 'added')):
        if int(m.sum()) < DAMAGE_PX:
            continue
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((15, 15), np.uint8)), connectivity=8)
        for i in range(1, n):
            x, y, w, h, _ = st[i]
            mine = m[y:y + h, x:x + w] & (lab[y:y + h, x:x + w] == i)
            px = int(mine.sum())
            if px < (DAMAGE_PX if kind is None else DAMAGE_ADDED_PX):
                continue
            ys, xs = np.nonzero(mine)
            box = [int(x + xs.min()), int(y + ys.min()), int(x + xs.max()) + 1, int(y + ys.max()) + 1]
            near = near_item(items, box)
            out.append({'box': box, 'px': px, **({'kind': kind} if kind else {}),
                        **({'near': int(near['n'])} if near is not None and near.get('n') is not None else {})})
    return sorted(out + tone_flattened(g, cl, items), key=lambda d: -d['px'])[:6]


def near_item(items, box):
    """The item closest to a box (raw px), or None."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2

    def far(it):
        b = it.get('box') or it.get('text_box')
        return max(b[0] - cx, 0, cx - b[2]) + max(b[1] - cy, 0, cy - b[3])
    return min((it for it in items if it.get('box') or it.get('text_box')), key=far, default=None)


def tone_flattened(g, cl, items=()):
    """A screentone or pattern (dots, stripes, hatching) the raw has (`g`, grey) that the clean (`cl`, grey, the raw's
    size) shows flat or blurred: under TONE_KEEP of its detail left. The letters' own pixels are out by themselves (no
    pattern there in the raw: ink and their halo); the lines' zones are not (Hiyoku p010's item 16, white-haloed letters
    on striped dots filled one grey, lay all inside them). Only where the pattern goes on, kept, round the place: dense
    small letters in a white balloon read as a pattern, and their ring is the balloon's white.
    -> [{kind: tone, box (raw px), px (the pattern's px flattened), near}]."""
    k_ = (g.shape, zlib.adler32(np.ascontiguousarray(g[::4, ::4]).tobytes()))
    if _RAW_TONE.get('k') != k_:
        _RAW_TONE.clear()
        _RAW_TONE.update(k=k_, v=P.tone_of(g))
    tone, e = _RAW_TONE['v']
    if not tone.any():
        return []
    ec = P.tone_detail(cl)[0]
    flat = tone & (ec < P.TONE_KEEP * e)
    if int(flat.sum()) < P.TONE_PX:
        return []
    kept = (tone & ~flat).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(flat.astype(np.uint8), np.ones((15, 15), np.uint8)), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        mine = flat[y:y + h, x:x + w] & (lab[y:y + h, x:x + w] == i)
        px = int(mine.sum())
        if px < P.TONE_PX:
            continue
        # (the pattern round it, kept on the clean: a ring 5 to 25 px out)
        X0, Y0, X1, Y1 = max(0, x - 30), max(0, y - 30), min(g.shape[1], x + w + 30), min(g.shape[0], y + h + 30)
        part = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
        part[y - Y0:y - Y0 + h, x - X0:x - X0 + w] = mine
        el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        ring = (cv2.dilate(part, el(25)) > 0) & (cv2.dilate(part, el(5)) == 0)
        if not ring.any() or kept[Y0:Y1, X0:X1][ring].mean() < P.TONE_RING:
            continue
        ys, xs = np.nonzero(mine)
        box = [int(x + xs.min()), int(y + ys.min()), int(x + xs.max()) + 1, int(y + ys.max()) + 1]
        near = near_item(items, box)
        out.append({'kind': 'tone', 'box': box, 'px': px, **({'near': int(near['n'])} if near is not None and near.get('n') is not None else {})})
    return out


def damage_kept(project, ch, pg, dmg):
    """art_damage's places less those dismissed by box (dismiss {kind: art_lost, box}): one mostly inside a dismissed
    box is gone. -> the rest."""
    boxes = [x['box'] for x in memo(project, ch, pg).get('dismissed_boxes') or [] if x.get('kind') == 'art_lost']

    def inside(b, o):
        w = max(0, min(b[2], o[2]) - max(b[0], o[0])) * max(0, min(b[3], o[3]) - max(b[1], o[1]))
        return w >= 0.5 * max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return [d for d in dmg or [] if not any(inside(d['box'], o) for o in boxes)]


def damage_said(dmg):
    """What art_damage found, for the agent: where, how much, and what to do."""
    lines, tones = [d for d in dmg if not d.get('kind')], [d for d in dmg if d.get('kind') == 'tone']
    added = [d for d in dmg if d.get('kind') == 'added']
    where = lambda d, what: f"{d['box']} raw px, {d['px']} px of {what}" + (f" (beside item {d['near']})" if 'near' in d else '')
    ns = sorted({d['near'] for d in dmg if 'near' in d})
    undo = ', '.join(f'undo {{"what":"clean","n":{n}}}' for n in ns) or 'undo {"what":"clean"}'
    said = []
    if lines:
        said.append(f"art lines the raw has are gone from the clean outside where letters were: {'; '.join(where(d, 'ink') for d in lines)}")
    if added:
        said.append(f"ink or grey the clean put where the raw is paper (a fill's block): {'; '.join(where(d, 'ink') for d in added)}")
    if tones:
        said.append(f"a screentone or pattern the raw has (dots, stripes, hatching) is flat or blurred on the clean: {'; '.join(where(d, 'pattern') for d in tones)}")
    how = ('again with an AI mask for Manga LaMa, never a fill (a fill paints a pattern one flat grey)' if tones else
           'again tighter (clean_items {"items":[n],"redo":true}, a smaller zone or an AI mask for Manga LaMa)')
    return f" DAMAGE: {'. And '.join(said)}. Take it back now yourself ({undo}, or remove_clean of that layer), then clean that piece {how}; never leave it."


LEFT_REJECTED = 0.5  # (a rejected item's raw letters still on the clean: this share of them or more)


def read_as_words(text):
    """The share of a text's letters in words: three letters or more, no letter three times in a row (the OCR's
    "EBBB" and "图" over a building's windows are none). 0 without letters."""
    letters = sum(1 for c in text if c.isalpha())
    words = [w for w in re.findall(r'[^\W\d_]{3,}', text) if not re.search(r'(.)\1\1', w) and not P.CJK.search(w)]
    return sum(len(w) for w in words) / letters if letters else 0.0


def rejected_left(rejected, ctx):
    """Raw letters still on the clean where an agent rejected detect's item (the clean has no text: f1's "Nyan~",
    a sound effect that reads the same, rejected and kept as drawn, and review said bueno): detect read letters there,
    sure, and the clean shows most of them as the raw has them. Not lettering drawn in the art (in_art: it stays as
    drawn) nor, on a raw lettered in a Latin alphabet, the drawing's Japanese (its rules keep it), nor a proposal
    (sure: false) the agent judged no lettering. -> page problems, blockers."""
    out = []
    raw1, clean, k = ctx['raw1'], ctx['clean'], ctx['k']
    H, W = raw1.shape[:2]
    rl = ctx.get('rules') or {}
    latin, terms = P.latin_raw(rl), P.art_terms(rl)
    for r in rejected or []:
        if r.get('n') is None or not r.get('text_box') or r.get('sure') is False:
            continue
        text = str(r.get('text') or '').replace(P.UNREAD, '')
        letters = [c for c in text if c.isalpha()]
        # (a word the mask model is sure of, unread: textmask.sure_letters' Fire Punch "THOK")
        if (len(letters) < 2 and P.UNREAD not in str(r.get('text') or '')) or P.in_art({**r, 'kind': r.get('kind') or 'on_art'}, rl, latin, terms):
            continue
        # (nothing read and nothing the mask model is sure of: what the agent rejected is its call, a balloon's edge, a
        # panel's line; review kept saying its «letters» were left, Fire Punch c007 p177's 6 and 7)
        if not letters and (not r.get('sure') or not str(r.get('text') or '').strip()):
            continue
        cjk = len(P.CJK.findall(text))
        if letters and 2 * cjk >= len(letters) and (latin or (r.get('sfx') and not flow.sfx_policy(rl)[0])):
            continue
        if letters and read_as_words(text) < 0.6 and P.window_grid(cv2.cvtColor(raw1, cv2.COLOR_BGR2GRAY), r['text_box']):
            continue  # (the drawing the agent rejected: a building's windows the OCR read as stray letters, QP2's dn p002 item 4)
        x0, y0, x1, y1 = [int(round(v)) for v in flow.pad(r['text_box'], 0.08, 3, W, H)]
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        rw = raw1[y0:y1, x0:x1]
        lm = P.lettering_mask(rw, np.ones(rw.shape[:2], np.uint8)) > 0
        if lm.sum() < 40:
            continue
        cl = cv2.resize(clean[int(y0 * k):int(y1 * k), int(x0 * k):int(x1 * k)], (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        same = np.abs(cl.astype(np.int16) - rw.astype(np.int16)).max(2) <= DIFF
        kept = float(same[lm].mean())
        if kept >= LEFT_REJECTED:
            n = int(r['n'])
            # (the box of the letters still there, a little round them: langs_sheet's row for it showed the neighbouring
            # texts and the agent dismissed Fire Punch c007 p177's «I» and «!» twice)
            ys_, xs_ = np.nonzero(lm & same)
            if len(xs_):
                m_ = 6
                bx = [max(0, x0 + int(xs_.min()) - m_), max(0, y0 + int(ys_.min()) - m_), min(W, x0 + int(xs_.max()) + 1 + m_), min(H, y0 + int(ys_.max()) + 1 + m_)]
            else:
                bx = [x0, y0, x1, y1]
            out.append(dict(problem('text_left', f"item {n}, rejected, \"{text.strip()[:40]}\": {round(100 * kept)}% of its raw letters still on the "
                                    f"clean, raw px {bx}",
                                    'the clean has no text: a word that reads the same (a "Nyan~", a sound effect) is cleaned and lettered '
                                    'again like the raw, never kept as drawn',
                                    f'detect {{"unreject":[{n}]}}, then clean_items {{"items":[{n}]}} and letter_items {{"items":[{{"n":{n},'
                                    f'"text":"…"}}]}} (the same text when it reads the same)'), severity='blocker', items=[n]))
    return out


def unheld_left(items, rejected, ctx):
    """Letters the model reads on the raw and on the clean that no item holds (textmask.left_unheld: review judged only what items hold, and the English of a balloon nobody saw stayed: banco c6 p019's "WITH THE"). -> page problems, blockers."""
    read = ctx.get('on_clean')
    if read is None or ctx.get('read_later'):
        return []
    boxes = textmask.left_unheld(read[0], read[1], [x for x in list(items) + list(rejected or []) if x.get('text_box')], read[2], textmask.page_letters(items), ctx['raw1'])
    return [dict(problem('text_left', f'letters no item holds still on the clean, raw px {b}', 'the clean has no text: nobody will clean or letter these',
                         f'clean_zone {{"shapes":[{b}],"method":"fill"}} and add_text with their translation, or look: a drawing the model took for letters stays'),
                 severity='blocker', items=[]) for b in boxes]


def waiting_apart(rows, waits):
    """The page's masks queued or running in Manga LaMa that no item's row says waiting (a mask over no item's box,
    fragment_10_1 for CMP3-sonnet's hair: "bueno" while it was still to land) -> the page's 'waiting' problem, if any."""
    said = {nm for r in rows for nm in r.get('_waits') or ()}
    apart = [w['name'] for w in waits or [] if w.get('name') and w['name'] not in said]
    if not apart:
        return []
    if all(a.endswith(' (held)') for a in apart):
        return [dict(problem(WAITING, f"{', '.join(apart)} held for your look before Manga LaMa", 'the raw shows there until the mask is decided',
                             HELD_WAIT), severity='blocker', items=[], masks=apart)]
    return [dict(problem(WAITING, f"{', '.join(apart)} waiting for Manga LaMa", 'the raw shows there until a GPU worker runs it',
                         LAMA_WAIT), severity='blocker', items=[], masks=apart)]


def twins_size(rows, words):
    """A size against the raw one of two texts with the same words at the same size has and the other hasn't: the raw's height was misread (DN p001's FLIP at -45°, its box's height for the letters', "of_raw 0.63" and a fix that made one FLIP twice the other's size, where the raw has them alike): a note."""
    by = {}
    for r in rows:
        w = ' '.join(str(words.get(int(r['n'])) or '').split()).lower()
        if w:
            by.setdefault(w, []).append(r)
    for same in by.values():
        ok = [r for r in same if not any(p['kind'] == 'size' for p in r['problems']) and (r.get('measures') or {}).get('letter_height')]
        for r in same:
            for p in r['problems']:
                lh = (r.get('measures') or {}).get('letter_height')
                if p['kind'] == 'size' and lh and any(abs(np.log(float(o['measures']['letter_height']) / float(lh))) < 0.1 for o in ok):
                    p.update(at_most=True, measure=p['measure'] + '; the same words beside it read the raw\'s size at this size', fix='none: lettered like its twin; leave it')


def alike_leans(rows):
    """Items lettered alike in the raw set alike (their font problems' fixes, in place): those upright where the raw
    leans, leaned the group's median lean (H2-2's breath balloons' "HAH" 22-26°, each leaned its own); those leaning
    where the raw stands, in the font their upright alike items have (H2-2's "HAH" 7 took a jagged marker from
    match_font where 2, 3 and 8 have New Era Casual)."""
    def font_p(r):
        return next((p for p in r.get('problems') or [] if p['kind'] == 'font' and 'lean' in str(p.get('measure'))), None)
    for r in rows:
        p, me = font_p(r), r.get('measures') or {}
        if not p or me.get('raw_lean') is None or r.get('kind') == 'sfx':
            # (a sound effect keeps its own sfx face's fix: QP4's facil p001 "Clac" got the dialogue's New Wild Words)
            continue
        like = [o for o in rows if o is not r and o.get('kind') != 'sfx' and alike_raw(r, o)]
        sk = re.search(r'"skew":\s*(-?[\d.]+)', str(p.get('fix')))
        if sk:
            got = [float((o.get('measures') or {})['raw_lean']) for o in like if (o.get('measures') or {}).get('raw_lean')]
            if got:
                med = float(np.median(got + [float(me['raw_lean'])]))
                for pat in (r'"skew":\s*(-?[\d.]+)', r'own face: skew (-?[\d.]+)'):
                    sk = re.search(pat, p['fix'])
                    if sk:
                        v = float(np.clip(float(sk.group(1)) + med - float(me['raw_lean']), -LEAN_MOST, LEAN_MOST))
                        p['fix'] = p['fix'][:sk.start(1)] + str(round(v, 1)) + p['fix'][sk.end(1):]
        elif 'where the raw\'s stand' in str(p.get('measure')) and 'like the raw' not in str(p.get('fix')):
            # (one lettering whatever its size: as heavy, leaning alike; H2-2's big "HAH" 6 and 7 among small ones)
            fonts = {}
            for o in [o for o in rows if o is not r and o.get('kind') != 'sfx' and alike_raw(r, o, size=False)]:
                if o.get('font') and o['font'] != r.get('font') and not font_p(o):
                    fonts[o['font']] = fonts.get(o['font'], 0) + 1
            if fonts:
                top = max(fonts, key=fonts.get)
                p['fix'] = f'letter_items {{"items":[{{"n":{r["n"]},"text":"…","font":"{top}"}}]}} (the font of the items lettered alike)'


ALIKE_WEIGHT = 0.15  # raw strokes' weights within this share of each other, with heights within auto.TWIN_HEIGHT: lettered alike
ALIKE_LEAN = 6.0     # and leans within this many degrees


def alike_raw(a, b, size=True):
    """Whether two rows' raw letters are lettered alike: as tall (`size`), as heavy and leaning alike (what was
    measured)."""
    import auto
    ma, mb = a.get('measures') or {}, b.get('measures') or {}
    ha, hb = ma.get('raw_letter_height'), mb.get('raw_letter_height')
    if not ha or not hb or (size and abs(ha - hb) > auto.TWIN_HEIGHT * max(ha, hb)):
        return False
    wa, wb = ma.get('raw_weight'), mb.get('raw_weight')
    if wa and wb and abs(wa - wb) > ALIKE_WEIGHT * max(wa, wb):
        return False
    la, lb = ma.get('raw_lean'), mb.get('raw_lean')
    return not (la is not None and lb is not None and abs(la - lb) > ALIKE_LEAN)


def alike_groups(rows):
    """The page's texts in groups of items lettered alike in the raw, each alike to every other of its group (by
    their raw letters' height, smallest first): one font per group, never asked both ways (QP1's sbr p002: item 3
    to New Wild Words and item 5 to New Era Casual in one round, all of them breaths alike)."""
    groups = []
    for r in sorted((r for r in rows if r.get('font')), key=lambda r: ((r.get('measures') or {}).get('raw_letter_height') or 0, r['n'])):
        g = next((g for g in groups if all(alike_raw(r, o) for o in g)), None)
        if g is None:
            groups.append([r])
        else:
            g.append(r)
    return groups


def group_font(g):
    """A group's one font: the one most of its items have, a tie to the one with fewer font problems, then the
    first item's."""
    fonts = {}
    for r in g:
        fonts.setdefault(r['font'], []).append(r)
    bad = lambda f: sum(1 for r in fonts[f] for p in r.get('problems') or [] if p['kind'] in ('font', 'weight'))
    return max(fonts, key=lambda f: (len(fonts[f]), -bad(f), -min(r['n'] for r in fonts[f])))


SAME_SIZE = 1.2  # unlike_fonts: the same words alike in the raw, one set this many times bigger than the other: two sizes


def raw_leans_its_way(r, top):
    """Whether a row's face leans where the group's (`top`) doesn't, or the other way, as its raw letters do: its own
    lean within half of LEAN_OFF of its raw's, its raw's lean ALIKE_LEAN from upright or more when its face leans."""
    it_ = lambda f: 'italic' in str(f or '').lower() or 'oblique' in str(f or '').lower()
    if it_(r.get('font')) == it_(top):
        return False
    m = r.get('measures') or {}
    rl, ln = m.get('raw_lean'), m.get('lean')
    if rl is None or ln is None:
        return False
    leans = abs(float(rl)) >= ALIKE_LEAN
    return leans == it_(r.get('font')) and abs(float(ln) - float(rl)) <= LEAN_OFF / 2


def unlike_fonts(rows, tags=None):
    """Balloons or captions lettered alike in the raw set in other faces, faux bold or widths (their alike_groups'
    font, the bold and width most of them have; L6-5's page: every caption one font and size but one, the person's
    "cambiar esta fuente para que sea consistente"; QP3 facil p002's two "Júbilo" in two faces). The fix sets the
    whole group in one call (letter_items keeps a group's look against one item's; `alone: true` sets one apart).
    -> page problems, one per text."""
    out = []
    for g in alike_groups(rows):
        words = {r.get('words') or '' for r in g}
        if len(g) == 2 and (len(words) != 1 or '' in words):
            # (two alike by their raw letters alone are no group: the same words twice are, QP3 facil p002's
            # "Júbilo" labels; a pair otherwise took QP1's sbr pages' leaning and upright fonts to one)
            continue
        if len(g) > 2:
            g = [r for r in g if r.get('kind') != 'sfx']
        if len(g) < 2:
            continue
        top = group_font(g)
        k = sum(1 for r in g if r['font'] == top)
        if len(g) >= 3 and k < 2:
            continue
        ours = [r for r in g if r['font'] == top]
        bolds = [bool(r.get('faux_bold')) for r in ours if r.get('faux_bold') is not None]
        bold = max(set(bolds), key=lambda v: (bolds.count(v), v)) if bolds else None
        widths = [r['hscale'] for r in ours if r.get('hscale')]
        hs = max(set(widths), key=lambda v: (widths.count(v), v)) if widths else None
        ns = [r['n'] for r in g]
        call = 'letter_items {"items":[' + ','.join(json.dumps({'n': x, 'font': top, **({'bold': bold} if bold is not None else {}), **({'hscale': hs} if hs else {})}, separators=(',', ':'))
                                                     for x in ns) + ']} (the guion\'s texts; one call for the whole group)'
        # (alike in the raw, tagged apart in the guion: the tags' fonts set them apart, QP4 yeo p001's captions
        # TEXTO and NARRACION; the fix is one tag, the one most of them have)
        tg = [(tags or {}).get(x) for x in ns]
        top_tag = max(set(t for t in tg if t), key=lambda t: (tg.count(t), t)) if any(tg) else None
        for r in g:
            off = [f"{r['font']} where {k} of the {len(g)} items lettered alike in the raw ({', '.join(map(str, ns))}) have {top}"] if r['font'] != top else []
            if off and raw_leans_its_way(r, top):
                # (its italic face is the raw's own lean, the group's upright one isn't: Fire Punch c007 p180's ¡UAAH! and
                # ¿¡EH!? called unlike their page for leaning as the raw does)
                off = []
            tag = (tags or {}).get(r['n'])
            if off and tag and top_tag and tag != top_tag:
                off.append(f"tagged {tag} in the guion where its alike items are {top_tag}")
                out.append(dict(problem('consistency', '; '.join(off), "the same kind of text lettered differently on the page: tagged apart in the guion",
                                        f"the guion: item {r['n']} tagged {top_tag}: like its alike items ({', '.join(map(str, ns))}) (vput guion.json "
                                        f"with `{r['n']}| {top_tag}: …`), then {call}"), severity='blocker', items=[r['n']]))
                continue
            if r['font'] == top and bold is not None and r.get('faux_bold') is not None and bool(r['faux_bold']) != bold:
                off.append(f"faux bold {str(bool(r['faux_bold'])).lower()} where its alike items' is {str(bold).lower()}")
            # (another width alone is a note: one set smaller at the group's width fits; a face or bold apart is not)
            narrow = r['font'] == top and hs and r.get('hscale') and abs(r['hscale'] - hs) >= 3
            if narrow:
                off.append(f"hscale {r['hscale']} where its alike items' is {hs}")
            # (the same words lettered alike in the raw, in one face, at one size: LQ6 facil p002's two "Bullicio"
            # labels, the lower set at 44 and grey, review said bueno; sizes of two faces don't compare)
            twin = [o['size'] for o in g if o is not r and o.get('words') == r.get('words') and o['font'] == r['font'] and o.get('size')]
            if twin and r.get('size') and abs(np.log(r['size'] / float(np.median(twin)))) > np.log(SAME_SIZE):
                off.append(f"size {round(r['size'], 1)} where its alike item{'s' * (len(twin) > 1)} with the same words "
                           f"{'have' if len(twin) > 1 else 'has'} {round(float(np.median(twin)), 1)}")
                narrow = False
            if off:
                out.append(dict(problem('consistency', '; '.join(off), "the same kind of text lettered differently on the page", call),
                                severity='minor' if narrow and len(off) == 1 else 'blocker', items=[r['n']]))
    return out


def graded(rows, page_pr):
    """Each problem's severity set, each row's `ok` (no blocker) -> the one verdict: "no" on a blocker, "pendiente"
    when every blocker is Manga LaMa still to land (WAITING), else "bueno"."""
    for r in rows:
        for p in r['problems']:
            p['severity'] = severity(p, r.get('measures') or {}, bool(r.get('proposal')))
            if p['severity'] == 'minor' and p.get('fix'):
                # (a note, no reason for a "no": its fix offered only as optional; a side column's none, its stack
                # is set like the raw's and CMP3-opus broke it each round fixing a size note)
                p['fix'] = ('none: a minor note on a side column stacked like the raw, leave it' if r.get('column') else
                            f"optional (minor: leave it unless you are sure): {p['fix']}")
        r['ok'] = not any(p['severity'] == 'blocker' for p in r['problems'])
    blockers = [p['kind'] for r in rows for p in r['problems'] if p['severity'] == 'blocker'] + \
        [p['kind'] for p in page_pr if p.get('severity', 'blocker') == 'blocker']
    return verdict_of(blockers)


WAITING = 'waiting'  # the problem kind of what waits for Manga LaMa (it lands by itself)
HELD_WAIT = ('look at it and decide it, ok, a change or no: `vchmasks` (a chapter: every page\'s held masks in one look, then `vchmasks decide.json`), '
             'or POST measure masks then the masks_decide tool (a page); nobody deciding, `done` queues it, or the server after '
             f'{maskcheck.HELD_WAIT} min')
# (its fix: wait, then look; QP4 yeo p001 stopped "pendiente" on the raw, LaMa landed minutes later)
LAMA_WAIT = ("in the language's view its text shows over the raw's letters in a dotted box marked «Esperando limpieza»: not a mistake, never redo the text for it; wait for it: `vlama rev` (`GET lama?…&wait=80`, then review; with `&review=1` a short wait and review's answer), again while `waiting` is not empty (a few minutes); "
             "the page is not finished until it lands, never call it done: then take your last look")


def verdict_of(kinds):
    """The one verdict from the kinds of what is still wrong: none "bueno", only Manga LaMa still to land
    "pendiente" (pendiente de Manga LaMa), else "no"."""
    return 'bueno' if not kinds else 'pendiente' if all(k == WAITING for k in kinds) else 'no'


def memo_path(project, ch, pg):
    """`.capikoma/review/<ch>/<pg>.json`: what review remembers of the page for every agent on it: `dismissed` (false
    alarms set aside: item, problem kind, why, by, at), `proposed` (each fix review gave, by "n:kind", with its
    round: a fix given again was tried and did not help), `accepted` (items review passed, with their lettering as it
    was then), `round` (the quality recipe's rounds of fixes since page_auto)."""
    return os.path.join(P.proj_dir(project), '.capikoma', 'review', ch, f'{pg}.json')


def memo(project, ch, pg):
    try:
        m = json.load(open(memo_path(project, ch, pg), encoding='utf-8'))
    except (OSError, ValueError):
        m = {}
    for k, v in (('dismissed', []), ('proposed', {}), ('accepted', {}), ('round', 0)):
        m.setdefault(k, v)
    return m


def meant_note(project, ch, pg, boxes=(), mask=None):
    """What an agent cleaned on purpose, kept in the memo: `boxes` (raw px, a shape of its erase or clean_zone), `mask` (an AI mask it queued)."""
    m = memo(project, ch, pg)
    got = m.setdefault('meant', {'boxes': [], 'masks': []})
    got['boxes'] += [[int(v) for v in b] for b in boxes]
    if mask:
        got['masks'].append(str(mask))
    memo_save(project, ch, pg, m)


def meant_zone(project, ch, pg, shape):
    """What an agent cleaned on purpose (meant_note), raw px of a page of `shape`: -> bool mask, or None."""
    got = memo(project, ch, pg).get('meant')
    if not got or not (got['boxes'] or got['masks']):
        return None
    out = np.zeros(shape, np.uint8)
    for x0, y0, x1, y1 in got['boxes']:
        out[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 1
    for mid in got['masks']:
        try:
            meta, am = P.aimask_load(project, ch, pg, mid)
        except ValueError:
            continue
        out |= (cv2.resize(am, (shape[1], shape[0]), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    return out > 0


def memo_save(project, ch, pg, m):
    p = memo_path(project, ch, pg)
    P.makedirs_for(p)
    # (what was set aside stays set aside: a job that read the memo before a dismiss and wrote it after took the dismiss away)
    have = {(int(d['n']), d['kind']) for d in m.get('dismissed') or []}
    m['dismissed'] = list(m.get('dismissed') or []) + [d for d in memo(project, ch, pg)['dismissed'] if (int(d['n']), d['kind']) not in have]
    tmp = p + '.tmp'
    json.dump(m, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False)
    os.replace(tmp, p)
    P.chown(p)


DISMISS_EXAMPLE = '{"name":"review","input":{"dismiss":[{"n":5,"kind":"leftover","why":"the hair\'s own white, not letters"}]}}'
# the alarms a measure can't settle (the agent's eye on the crop does): dismissed with a why; a measured style problem
# (font, size, tilt, outline, off_centre...) only with `anyway` after its numbers and crop (QP2's facil p001 dismissed
# a real +12° against -2° lean "a ojo", facil p002 a 1.30x size)
EYE_KINDS = ('leftover', 'lost_art', 'text_left', 'english')  # (english: a word kept on purpose, a name or a currency's code, is the agent's to say)
KIND_SAID = {'color': 'colour', 'centre': 'off_centre', 'off_center': 'off_centre'}  # a kind as an agent may spell it
# the musts no dismiss sets aside: our text over the raw's letters reads two texts at once, whatever the reason (a must that
# names a word, `english`, is set aside: a currency code, a name)
NEVER_DISMISSED = ('leftover',)


def seen_path(project, ch, pg):
    """`.capikoma/review/<ch>/<pg>.seen.jsonl`: the compare crops agents fetched (the server's agent API: by, box, at)."""
    return os.path.join(P.proj_dir(project), '.capikoma', 'review', ch, f'{pg}.seen.jsonl')


def crop_seen(project, ch, pg, m, n, by):
    """Whether `by` fetched a compare crop over most of item n's box since this round began (memo's `round_at`):
    its `anyway` is taken at once (QP4's facil p001 had looked at the crop, and the plain dismiss first cost a call)."""
    try:
        seen = [json.loads(x) for x in open(seen_path(project, ch, pg), encoding='utf-8') if x.strip()]
    except (OSError, ValueError):
        return False
    seen = [s for s in seen if s.get('by') == str(by) and int(s.get('at') or 0) >= int(m.get('round_at') or 0) and len(s.get('box') or []) == 4]
    if not seen:
        return False
    it = next((x for x in P.detect_page(project, ch, pg, log=lambda *a: None)['items'] if int(x['n']) == n), None)
    b = (it or {}).get('text_box') or (it or {}).get('box')
    if not b or len(b) != 4:
        return False
    b = [float(v) for v in b]
    area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    # (the crop holds most of the item's letters: a page-wide one does too, then seen at a size too small to judge)
    return any(max(0.0, min(b[2], s['box'][2]) - max(b[0], s['box'][0])) * max(0.0, min(b[3], s['box'][3]) - max(b[1], s['box'][1])) >= 0.6 * area
               and (s['box'][2] - s['box'][0]) * (s['box'][3] - s['box'][1]) <= 40 * area for s in seen)


def dismiss(project, ch, pg, marks, by='agent'):
    """False alarms set aside for good: `marks` [{n, kind, why}] (why required; a measured kind, not in EYE_KINDS,
    also `anyway`: true), kept in the page's review memory (memo) for everyone; review sets those problems apart
    (`dismissed`) and never asks for them again. A measured one takes `anyway` only after a plain dismiss of it held it
    back in the same round (memo's `shown`: its numbers and crop returned), or after its agent fetched its compare
    crop this round (crop_seen). -> (the marks kept now, the measured ones held
    back)."""
    m = memo(project, ch, pg)
    held = []
    for d in marks or []:
        if not isinstance(d, dict):
            raise ValueError(f'dismiss is a list of {{n, kind, why}}: {DISMISS_EXAMPLE}')
        if d.get('kind') == WAITING:
            raise ValueError('dismiss: Manga LaMa waiting is no alarm, it lands by itself')
        if d.get('kind') == 'art_lost' and d.get('n') is None:
            # (a page's art_lost, by its box: the Fire Punch letterer's «VRM» R over a panel's edge, a letter the
            # check took for art, held done and every clean after it)
            b = d.get('box')
            if not (isinstance(b, list) and len(b) == 4 and str(d.get('why') or '').strip()):
                raise ValueError('dismiss a page\'s art_lost by its box and why: {"kind":"art_lost","box":[x0,y0,x1,y1],"why":"…"}')
            m.setdefault('dismissed_boxes', []).append({'kind': 'art_lost', 'box': [int(v) for v in b], 'why': str(d['why'])[:300],
                                                        'by': str(by)[:60], 'at': int(time.time() * 1000)})
            continue
        if d.get('n') is None or not d.get('kind') or not str(d.get('why') or '').strip():
            raise ValueError(f'dismiss needs the item, the problem\'s kind and why: {DISMISS_EXAMPLE}')
        d = dict(d, kind=KIND_SAID.get(d['kind'], d['kind']))
        kinds = sorted({k.split(':', 1)[1].split('@')[0] for k in m.get('proposed') or {} if k.split(':', 1)[0] == str(int(d['n']))})
        if kinds and d['kind'] not in kinds:
            # (a kind the item never had is set aside for nothing and the problem comes back: the letterer's bug 19)
            raise ValueError(f"dismiss: item {int(d['n'])} has no {d['kind']} problem; its kinds: {', '.join(kinds)}")
        key = f"{int(d['n'])}:{d['kind']}"
        if d['kind'] not in EYE_KINDS and (d.get('anyway') is not True or ((m.get('shown') or {}).get(key) != m['round']
                                                                           and not crop_seen(project, ch, pg, m, int(d['n']), by))):
            # (anyway only after this round's plain dismiss of it returned its numbers and crop: QP3's facil p001 and
            # p002 went straight to anyway without looking)
            held.append({'n': int(d['n']), 'kind': str(d['kind']), **({'early': True} if d.get('anyway') is True else {})})
            m.setdefault('shown', {})[key] = m['round']
            continue
        m['dismissed'] = [x for x in m['dismissed'] if not (x['n'] == int(d['n']) and x['kind'] == d['kind'])]
        m['dismissed'].append({'n': int(d['n']), 'kind': str(d['kind']), 'why': str(d['why'])[:300], 'by': str(by)[:60], 'at': int(time.time() * 1000),
                               **({'measured': True} if d['kind'] not in EYE_KINDS else {})})
    memo_save(project, ch, pg, m)
    return m['dismissed'], held


def held_said(held, rows, lang):
    """The measured problems a dismiss held back, each with its numbers (raw against ours) and its raw | ours crop
    to look at, and the call that dismisses it anyway. -> [{n, kind, measure, look, anyway}]."""
    by_n = {int(r['n']): r for r in rows or []}
    out = []
    for h in held:
        r = by_n.get(h['n']) or {}
        p = next((p for p in r.get('problems') or [] if p['kind'] == h['kind']), None)
        box = r.get('crop')
        out.append({'n': h['n'], 'kind': h['kind'],
                    'not_dismissed': ('anyway refused: neither a plain dismiss of it nor its compare crop (GET compare on its box) showed it to you this round; '
                                      'here they are, look first' if h.get('early') else 'a measured problem: look at the numbers and the crop first'),
                    'measure': p['measure'] if p else 'review does not find it now',
                    **({'look': f"GET compare?view={lang}&box={','.join(str(int(v)) for v in box)}&w=900 (raw | yours)"} if box else {}),
                    'anyway': f'still a false alarm: the same dismiss with "anyway": true and a why that says what the crop shows; '
                              f'your verdict then lists it as «descartado por el agente: <why>»'})
    return out


def dismissed_said(dismissed):
    """The measured problems an agent dismissed anyway, for the verdict: «descartado por el agente: item 7 font: why»."""
    return [f"descartado por el agente: item {d['n']} {d['kind']}: {d['why']}" for d in dismissed or [] if d.get('measured')]


BASE_SMALLER = 0.92  # another language's text this share of its base text's size or less: smaller, said
TAG_LOOK_KINDS = ('font', 'sfx_font', 'weight', 'bold', 'colour', 'outline', 'shadow')  # what a tag's saved look decides
ROUNDS = 10  # the rounds of fixes after page_auto, each one call of fixes ending with review (3 until 2026-11-17: two
# agents ran out on pages with many sounds and went on with raw Capishot commands, which no review ends; 5 until
# 2026-11-30: Fire Punch c007 p177/p187 ended broken, style edits on their sounds burned them)


def rounds_over(project, ch, pg, by=''):
    """A tool that changes the page, asked after the last round (ROUNDS): refused, counted in the memo's `over`
    (review's verdict says the overrun), and the answer (CMP3-haiku and QP2's facil p001 went on to "ronda 4 de 3").
    Only for who ran page_auto (the rounds are theirs; page_auto again too): another agent or person on the page
    works as before. -> the refusal or None."""
    m = memo(project, ch, pg)
    if m['round'] < ROUNDS or str(by or '') != str(m.get('by') or ''):
        return None
    m['over'] = int(m.get('over') or 0) + 1
    memo_save(project, ch, pg, m)
    return (f"not done: the {ROUNDS} rounds of fixes after page_auto are over ({round_left(m['round'])}): "
            "nothing changed. Something still wrong a reader would see: review {\"reopen\":true} opens the rounds again, then fix it; "
            "else reply with what is left, from the last review's `left` (each item, its fix and why)")


def spend_round(project, ch, pg, by=''):
    """One call of fixes (tools or edit ops) that changed the page, by who ran page_auto: one round more (a call that
    failed or only looked is none: QP2's sbr p002 lost its rounds to failing calls, a review that broke counted).
    -> the round now, or None for another agent or person."""
    m = memo(project, ch, pg)
    if not m.get('by') or str(by or '') != str(m.get('by') or ''):
        return None
    m['round'] += 1
    m['round_at'] = int(time.time() * 1000)
    memo_save(project, ch, pg, m)
    return m['round']


def round_left(rnd):
    """A round in words, with how many are left: "ronda 2 de 3, quedan 1"."""
    return f"ronda {rnd} de {ROUNDS}, quedan {max(0, ROUNDS - rnd)}"


# the next rung of a problem whose fix was tried and left it as it was, by kind ({n}: the item): what to do by hand
NEXT_RUNG = {
    'untouched': 'its text: letter_items {{"items":[{{"n":{n},"text":"…"}}]}}, or, if it is no lettering, measure detect {{"reject":[{n}]}}',
    'leading': 'its words in fewer, longer lines (letter_items {{"items":[{{"n":{n},"text":"…"}}]}} with the breaks moved), or leave it: '
               'the lines stand as close as its accents and marks let them',
    'font': 'another face by eye from match_font {{"n":{n}}}\'s list (not the one tried), or leave it when the crop reads like the raw',
    'sfx_font': 'none: it is the sfx face closest to the raw\'s stroke; leave it when the crop reads like the raw',
    'weight': 'edit_text {{"n":{n},"bold":…}} by eye, or a face of match_font\'s list as heavy as the raw\'s',
    'size': 'no bigger size fits it: a shorter translation (letter_items {{"items":[{{"n":{n},"text":"…"}}]}}), or, when no shorter words say it, leave it: '
            'review {{"dismiss":[{{"n":{n},"kind":"size","why":"…","anyway":true}}]}}',
    'angle': 'edit_text {{"n":{n},"angle":…}} by eye on the compare crop, or leave it when it reads like the raw',
    # (the measure reads less than what's set, by the letters' edges: sbr p001's 2.5 read 1.5 against the raw's 2.4)
    'outline': 'edit_text {{"n":{n},"stroke":{{"size":…}}}} a pixel over the size you set, or leave it when the crop reads like the raw',
    'off_centre': 'edit_text {{"n":{n},"dx":…,"dy":…}} by eye on the compare crop',
    # (no tool does better once the mask made for it has run: for the person, not one more round; bench p1: `patch` came back 15 times of 30, `lost_art` 9 of 12)
    'patch': 'for the person: its clean is the best the tools give here; say it in your note',
    'ghost': 'for the person: its clean is the best the tools give here; say it in your note',
    'blur': 'for the person: its clean is the best the tools give here; say it in your note',
    'lost_art': 'undo {{"what":"clean","n":{n}}} takes its clean back when it did hurt the drawing; else set it aside with a why',
    'outside': 'undo {{"what":"clean","n":{n}}} takes its clean back when it did hurt the drawing; else set it aside with a why',
    'leftover': 'ai_mask {{"n":{n},"shapes":[…],"from":"letters"}} on what your eye sees left, then ai_remove; none left by eye: set it aside with a why',
}
# kinds of lettering style whose fix, tried and moving nothing, is a note: the measure no fix moves is not a "no"
# (QP4's facil p001 item 4 leading and item 7 "Clac" font blocked the verdict through every round)
STUCK_MINOR = ('leading', 'font', 'weight', 'angle', 'lines', 'block', 'off_centre', 'bold', 'shadow', 'outline', 'patch', 'ghost', 'blur', 'lost_art')
NUM = re.compile(r'-?\d+(?:\.\d+)?')


def fix_shape(fix):
    """A fix without its numbers: the same call with another value ("leading 1.01", then "1.0") is the same fix."""
    return NUM.sub('#', str(fix or ''))


def moved(was, now):
    """Whether a problem's measure moved since its fix was given: a number of it off by more than a twentieth."""
    a, b = NUM.findall(str(was or '')), NUM.findall(str(now or ''))
    if not a or len(a) != len(b):
        return True
    return any(abs(float(x) - float(y)) > 0.05 * max(abs(float(x)), abs(float(y)), 1.0) for x, y in zip(a, b))


LANG_TOOLS = ('edit_text', 'center_in_balloon', 'center_on_original', 'letter_items', 'delete_text', 'polish', 'match_font', 'fix_all')


def fixes_in_lang(rows, lang, base):
    """Each fix's call that takes a language and names none says this review's, when it is not the base's: an agent
    copying «edit_text {"n":6,"leading":1.24}» from pt's review set es's (Fire Punch c007 p172)."""
    if not lang or lang == base:
        return
    call = re.compile(r'\b(' + '|'.join(LANG_TOOLS) + r') \{')

    def put(fix):
        out, i = [], 0
        for m in call.finditer(fix):
            j, depth = m.end() - 1, 0
            for k in range(j, len(fix)):
                depth += {'{': 1, '}': -1}.get(fix[k], 0)
                if depth == 0:
                    break
            body = fix[j:k + 1]
            if '"lang"' in body:
                continue
            out.append(fix[i:j + 1] + f'"lang":"{lang}"' + (',' if body.strip() != '{}' else ''))
            i = j + 1
        return ''.join(out) + fix[i:]
    for r in rows:
        for p in r.get('problems') or []:
            if p.get('fix'):
                p['fix'] = put(str(p['fix']))


def tried_key(n, kind, lang=None, base=None):
    """A problem's key in the memo's `proposed`: item and kind, and the language when it is not the base's (a fix given
    in es is none tried in pt: Fire Punch c007 p172's pt item 6 leading said «a mano» by the es one, and fix_all left it)."""
    return f'{int(n)}:{kind}' + (f'@{lang}' if lang and base and lang != base else '')


def said_tried(rows, proposed, lang=None, base=None):
    """Each problem whose fix review (or page_auto) gave before for that item and kind, the same (but for its
    numbers): said `tried`, with its round, and never offered again as the fix (CMP2's agents made the same SPLASH
    mask and "……" size every round; QP3's yeo p002 "outside" and QP4's facil p001 "Clac" font given again): its next
    rung (NEXT_RUNG) by hand instead; a style problem whose measure the fix did not move is `stuck`, a note."""
    for r in rows:
        for p in r['problems']:
            was = proposed.get(tried_key(r['n'], p['kind'], lang, base))
            if not was or p['kind'] == WAITING or p.get('must') or fix_shape(was.get('fix')) != fix_shape(p.get('fix')):
                # (Manga LaMa lands by itself: waiting again is no fix tried)
                continue
            n = int(r['n'])
            who = 'page_auto tried this fix' if was.get('by') == 'page_auto' else 'review gave this fix in round %s' % was.get('round')
            stuck = p['kind'] in STUCK_MINOR and was.get('measure') is not None and not moved(was['measure'], p.get('measure'))
            p['tried'] = (f"{who} and the item still has it{' as it was (' + str(was['measure']) + ')' if stuck else ''}: "
                          f"not again; the next rung below, or set it aside with review {{\"dismiss\":[{{\"n\":{n},\"kind\":\"{p['kind']}\",\"why\":\"…\"}}]}} "
                          "when it is a false alarm")
            rung = NEXT_RUNG.get('sfx_font' if p['kind'] == 'font' and r.get('kind') == 'sfx' else p['kind'])
            # (how many letters fit, said with the fix tried, stays: "a shorter text" alone gave DN p001's agent nothing to count)
            room = re.search(r"; at the raw's size this room holds [^)]*", str(p.get('fix') or ''))
            p['fix'] = ('a mano: ' + rung.format(n=n) + (room.group(0) if room else '')) if rung else \
                f'a mano: look at its compare crop and set it by hand toward the raw (edit_text {{"n":{n},…}}), or leave it when it reads like the raw'
            if stuck:
                p['stuck'] = True


def fonts_off_tags(rows, work_dir):
    """A fix that names a font no tag of the work has says so, and how it becomes one: DN p001's agent took Blambot Pro from review not knowing whether it was the work's."""
    plain = lambda f: os.path.splitext(str(f or ''))[0].strip().lower()
    tagged = [plain(t.get('font')) for t in script.tags(work_dir) if t.get('font')]
    for r in rows:
        for p in r['problems']:
            got = re.search(r'"font":\s*"([^"]+)"', str(p.get('fix') or ''))
            # (a family, or a file of it: "CC Wild Words Int" is the tag's "CC Wild Words Int Italic.ttf")
            if got and not any(t.startswith(plain(got.group(1))) or plain(got.group(1)).startswith(t) for t in tagged):
                p['fix'] += f" ({got.group(1)} is in none of this work's tags: fine for this text; for every text of its kind, after it tag_from_text {{\"n\":{int(r['n'])},\"tag\":\"…\"}} makes it the tag's)"


def page_dismissed(page_pr, dismissed):
    """A page's problems (`lost_art`, `text_left`) without those set aside: all the items they name dismissed for that kind
    (p2's Opus: three dismisses of a lost_art with n said done, and it stayed, a "no" to the end). -> the rest."""
    off = {(int(d['n']), d['kind']) for d in dismissed or []}
    # (one that names no item, letters no item holds: dismissed as item 0, the only way to name it; Fire Punch c002 p070's
    # stayed in the verdict after its dismiss)
    return [p for p in page_pr if not ((p.get('items') and all((int(n), p['kind']) in off for n in p['items']))
                                       or (not p.get('items') and (0, p['kind']) in off))]


def set_dismissed(rows, dismissed):
    """Each row's problems a person or an agent dismissed (item + kind) set apart in its `dismissed`, out of the verdict."""
    off = {(int(d['n']), d['kind']): d for d in dismissed or []}
    for r in rows:
        keep, gone = [], []
        for p in r['problems']:
            # (a text over the raw's letters is no false alarm to set aside; an English word kept on purpose is, CAN the Canadian dollar's code: the letterer's bug 19)
            (gone if (int(r['n']), p['kind']) in off and (not p.get('must') or p['kind'] not in NEVER_DISMISSED) else keep).append(p)
        if gone:
            r['problems'] = keep
            r['dismissed'] = [{'kind': p['kind'], 'why': off[(int(r['n']), p['kind'])]['why']} for p in gone]


ROWS_KEPT = 120  # items' rows kept per page


def rows_path(project, ch, pg):
    return os.path.join(P.proj_dir(project), '.capikoma', 'review', ch, f'{pg}.rows.pkl')


def saved_rows(project, ch, pg):
    """The items' rows of the last review, each as review_item made it, before the memo's say: {row_key: pickled row}."""
    try:
        with open(rows_path(project, ch, pg), 'rb') as f:
            return pickle.load(f)
    except (OSError, ValueError, EOFError, pickle.UnpicklingError):
        return {}


def rows_save(project, ch, pg, rows):
    p = rows_path(project, ch, pg)
    P.makedirs_for(p)
    tmp = p + f'.{os.getpid()}.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(rows, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, p)
    P.chown(p)


def row_key(ctx, it):
    """All review_item reads of an item, hashed: its views' pixels around it, its detect entry, its layers, the other texts' place, what waits, its masks, the rules, this version of the pipeline."""
    n, k, lang = int(it['n']), ctx['k'], ctx['lang']
    H1, W1 = ctx['raw1'].shape[:2]
    names = list((it.get('texts') or {}).get(lang) or [])
    layers = text_layers(ctx['groups'], lang, names)
    span = [float(v) for v in it['text_box']]
    for x in layers:
        b = x.get('bounds') or []
        if len(b) == 4:
            span = [min(span[0], b[0] / k), min(span[1], b[1] / k), max(span[2], (b[0] + b[2]) / k), max(span[3], (b[1] + b[3]) / k)]
    x0, y0, x1, y1 = flow.pad(span, 0.6, 24, W1, H1)
    sl = (slice(int(y0 * k), int(y1 * k)), slice(int(x0 * k), int(x1 * k)))
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(ctx['clean'][sl]).data)
    h.update(np.ascontiguousarray(ctx['final'][sl]).data)
    # (a layer's id is its session's)
    layers = [{f: v for f, v in x.items() if f not in ('id', 'parent')} for x in layers]
    # (the other texts near it: one moved across the page changes nothing here)
    near_ = [b for b in ctx['others'](names) if b[0] < x1 and b[2] > x0 and b[1] < y1 and b[3] > y0]
    h.update(json.dumps([P.code_stamp(), lang, k, os.path.getmtime(P.raw_path(*ctx['page'])), it, layers, near_, [(w.get('name'), w.get('box')) for w in ctx['waiting']],
                         n in ctx['land_masks'], ctx['veils'].get(n), ctx['draft_masks'].get(n), ctx['tags'].get(n), ctx['texts'].get(n), n in ctx['alone'],
                         ctx['bold_rule'], ctx['lone_rule'], ctx['rules']], sort_keys=True, default=str).encode())
    return h.hexdigest()


# (what belongs to the clean, not to the type)
NOT_TYPE = ('leftover', 'stain', 'blur', 'outside', 'ghost', 'patch', 'seam', 'see_through', 'lost_art', 'text_left', 'waiting')


def clean_owed(project, ch, pg, items, ctx, rawv, clean, k):
    """The items whose clean is still to come: (those nobody asked it of, their letters whole on the clean with no clean
    layer of their own or a text typed before it was asked for and now waiting for Manga LaMa; those it was asked of and
    whose letters are all still there, the checks of a clean, a mask never queued or a clean taken back)."""
    asked = set(memo(project, ch, pg).get('clean_asked') or ()) | \
        {int(m['n']) for m in P.load_aimasks(project, ch, pg)['masks'].values() if m.get('n') is not None}
    waits = {}
    for w in ctx['waiting']:
        if P.fragment_n(w.get('name') or '') is not None:
            waits.setdefault(P.fragment_n(w['name']), []).append(bool(w.get('typed')))
    pending, left = set(), set()
    for it in items:
        n = int(it['n'])
        if n in waits:
            if all(waits[n]):
                pending.add(n)
            continue
        # (a proposal, a sign's piece or lettering drawn in the art with no text: nobody owes them a clean)
        if it.get('cleaned') or ((it.get('in_art') or it.get('sign') or it.get('sure') is False) and not any((it.get('texts') or {}).values())):
            continue
        if flow.letters_intact(rawv, clean, it, k):
            (left if n in asked else pending).add(n)
    return pending, left


def clean_state(pending, asked_left, waiting, items):
    """How the page's clean stands: hecha, pendiente (no item has one nor waits for one) or parcial."""
    if not pending and not asked_left and not waiting:
        return 'hecha'
    return 'pendiente' if pending and not asked_left and not waiting and not any(it.get('cleaned') for it in items) else 'parcial'


def clean_left(pending, asked_left, waiting, items):
    """What's left to clean whenever the clean isn't done, the items' numbers: no clean yet, one asked of and missing, one waiting for Manga LaMa, a sign's mask's whole. -> sorted [n]."""
    waits = {P.fragment_n(w.get('name') or '') if w.get('n') is None else int(w['n']) for w in waiting}
    have = {int(it['n']) for it in items}
    return sorted(({int(n) for n in pending} | {int(n) for n in asked_left} | (waits - {None})) & have)


def parts_said(type_v, clean_v, pending, waiting=()):
    """The line a review's summary ends with: the type's verdict and how the clean stands. `waiting`: of those `pending`, the items' clean on its way."""
    n = len(set(pending or ()) - set(waiting or ()))
    return f"type: {type_v}, clean: {clean_v}" + (f" ({n} item{'s' * (n > 1)} without a clean: the raw's letters stay under the text, no problem of the type)" if n else '')


def type_verdict(left):
    """The type's verdict from what a review leaves to fix (auto.left_of's rows)."""
    return 'no' if any(p['kind'] not in NOT_TYPE for e in left for p in e['problems']) else 'bueno'


def review(project, ch, pg, a=None):
    """The page reviewed (see the module): {verdict: bueno | no, type: bueno | no, clean: hecha | parcial | pendiente,
    items: [{n, ok, problems}], summary, image}."""
    a = a or {}
    lang = a.get('lang') or flow.base_lang(project)
    P.raw_memo_load(project, ch, pg)
    raw1 = cv2.imread(P.raw_path(project, ch, pg))
    # (`views`: the views as an edit's own session has them, before its save: page_auto's review; else the files)
    given = a.get('views') or {}
    rawv, clean, final = [given[v] if given.get(v) is not None else cv2.imread(P.render_path(project, v, ch, pg)) for v in ('raw', 'clean', lang)]
    if clean is None or final is None:
        raise ValueError(f'the page has no clean or {lang} view yet: clean and letter it first')
    # (the views at the PSD's size, k px per raw px; the raw view is its base, upscaled as the clean's)
    k = clean.shape[1] / raw1.shape[1]
    fit = lambda im: im if im.shape[:2] == clean.shape[:2] else cv2.resize(im, (clean.shape[1], clean.shape[0]), interpolation=cv2.INTER_CUBIC)
    # (a base that holds the cleaning (upscale_clean) has no letters left there: the raw put back where it went)
    if P.base_inside(P.raw_path(project, ch, pg))[1]:
        rawv = P.raw_look(project, ch, pg, raw1)
    rawv, final = fit(rawv if rawv is not None else raw1), fit(final)
    d = P.detect_page(project, ch, pg, log=lambda *x: None, groups=a.get('groups'))
    ctx = {'page': (project, ch, pg), 'raw1': raw1, 'rawv': rawv, 'clean': clean, 'final': final, 'lang': lang, 'k': k,
           # (its clean still on the page: a draft, or a mask whose clean was taken back, redrew nothing; p2's Haiku had item 12's text over the raw's letters and review, "landed", read nothing)
           'land_masks': landed_masks(P.load_aimasks(project, ch, pg)['masks'], d['items']), 'all_items': d['items'],
           'sign_items': {int(c) for m in P.load_aimasks(project, ch, pg)['masks'].values() if m.get('state') == 'queued' for c in m.get('covers') or ()},
           'veils': {int(m['n']): P.veil_scaled(m['veil'], raw1.shape[1] / m['size'][0]) for m in P.load_aimasks(project, ch, pg)['masks'].values() if m.get('veil') and m.get('n') is not None},
           'draft_masks': {int(m['n']): m['id'] for m in P.load_aimasks(project, ch, pg)['masks'].values() if m.get('state') == 'draft' and m.get('n') is not None},
           'meant': meant_zone(project, ch, pg, raw1.shape[:2]),
           'groups': a['groups'] if a.get('groups') is not None else P.cached_groups(project, ch, pg) or {},
           'waiting': (a['waiting'] if a.get('waiting') is not None else waiting(project, ch, pg)) + landed_late(project, ch, pg, given, a.get('since')) + maskcheck.waiting(project, ch, pg), 'bold_rule': (P.rules(project).get('obra') or {}).get('negrita'),
           'lone_rule': flow.avoids_lone_word(project), 'rules': P.rules(project), 'alone': set(memo(project, ch, pg).get('alone') or ()),
           'raw_angles': dict(memo(project, ch, pg).get('raw_angles') or {}),
           # (each item's tag, lettered or not: script.letter_items leaves out the entries already on the page, so a lettered page
           # had no tags here and its guion's sounds were judged as dialogue, bot11)
           'tags': script.item_tags(P.proj_dir(project), ch, pg, lang), 'tag_list': script.tags(P.proj_dir(project)),
           # (the agent's words per item, page_auto's: a word the layout cut planned again whole)
           'texts': {int(n): str(t) for n, t in (a.get('texts') or {}).items()}}
    ctx['clean_real'] = clean
    # (the items the guion tags as sounds, whatever detect read them as: Fire Punch p010's "SMEK" read as a balloon)
    roles = {script.norm_tag(t['name']): t.get('role') for t in script.tags(P.proj_dir(project))}
    ctx['sounds'] = {int(n) for n, t in ctx['tags'].items() if roles.get(script.norm_tag(t)) == 'sound'}
    # (the model on the clean: only a page that has one to judge, nothing of a page only typed; asked once while the clean is the same)
    on_clean = None
    ctx['read_later'] = bool(ctx['waiting'] and textmask.available())
    if not ctx['read_later'] and ((ctx['groups'].get('clean') or {}).get('children') or []):
        raw_got = P.page_pieces(project, ch, pg)
        clean_got = textmask.of_clean(P.proj_dir(project), ch, pg, clean, (raw1.shape[1], raw1.shape[0]), chown=P.chown) if raw_got is not None else None
        if clean_got is not None:
            on_clean = (raw_got, clean_got, textmask.owners(raw_got, [x for x in d['items'] if x.get('text_box')]))
    ctx['on_clean'] = on_clean
    pending, asked_left = clean_owed(project, ch, pg, d['items'], ctx, rawv, clean, k)
    if pending:
        # (what lettering is measured on: the raw's letters of the items whose clean nobody asked for taken out)
        ink = given.get('ink')
        ink = ink() if callable(ink) else ink if ink is not None else cv2.imread(P.render_path(project, P.ink_view(lang), ch, pg), cv2.IMREAD_UNCHANGED)
        # (once while the clean and the items waiting are as they were: each of page_auto's reviews asks)
        memo_g = given.get('ground') if given.get('ground') is not None else {}
        ground = memo_g.get(tuple(sorted(pending)))
        if ground is None:
            ground = memo_g[tuple(sorted(pending))] = flow.letters_out(clean, raw1, [it for it in d['items'] if int(it['n']) in pending], k)
        moved = np.abs(ground.astype(np.int16) - clean.astype(np.int16)).max(2) > 0
        over = flow.over_ground(ink, ground) if ink is not None and ink.ndim == 3 and ink.shape[2] == 4 else None
        if over is None:
            # (a page rendered before these views: a text's pixels where they differ from what is under them)
            over = np.where((np.abs(final.astype(np.int16) - clean.astype(np.int16)).max(2) > 6)[:, :, None], final, ground)
        final = final.copy()
        final[moved] = over[moved]
        ctx['clean'], ctx['final'] = ground, final
    ctx['pending'] = pending
    kids = [x for x in ((ctx['groups'].get(f'lang_{lang}') or {}).get('children') or []) if x.get('kind') == 'Type' and x.get('visible', True)]

    def others(names):
        """The raw-px bounds of the language's other texts."""
        out = []
        for x in kids:
            b = x.get('bounds') or []
            if x.get('name') not in names and len(b) == 4 and b[2] > 0 and b[3] > 0:
                out.append([b[0] / k, b[1] / k, (b[0] + b[2]) / k, (b[1] + b[3]) / k])
        return out
    ctx['others'] = others
    want = a.get('items')
    # (`rows`: an earlier review's rows of this session, kept for the items not in `items`: page_auto's last review
    # measures again only what it changed, and answers for the whole page)
    known = {int(r['n']): r for r in a.get('rows') or []}
    rows = []
    sel = None if want is None or (not want and not known) else {int(x) for x in want}
    saved = saved_rows(project, ch, pg)
    keep_saved = {}
    for it in d['items']:
        if sel is not None and int(it['n']) not in sel:
            if int(it['n']) in known:
                rows.append(known[int(it['n'])])
            continue
        inner = holds(it, d['items'])
        if inner is not None:
            # (a box of detect's around a whole balloon it found again: judged there)
            rows.append({'n': int(it['n']), 'problems': [], 'measures': {}, 'ok': True, 'note': f'holds item {inner}: judged there'})
            continue
        # (an item whose picture, layers and neighbours are as they were at the last review measures the same: 13 s to 2 s of a call that changed one item)
        key = row_key(ctx, it)
        if key in saved:
            keep_saved[key] = saved[key]
            rows.append(pickle.loads(saved[key]))
            continue
        try:
            r = review_item(ctx, it)
            keep_saved[key] = pickle.dumps(r, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:  # noqa: BLE001
            r = {'n': int(it['n']), 'problems': [problem('error', str(e)[:200], 'the review could not measure it', 'look at it yourself (compare)')], 'measures': {}}
        rows.append(r)
    # (the rest stay a while: a review of some items, a change taken back)
    rows_save(project, ch, pg, dict(list({**saved, **keep_saved}.items())[-ROWS_KEPT:]))
    P.raw_memo_save(project, ch, pg, cv2.cvtColor(raw1, cv2.COLOR_BGR2GRAY))
    stale = ''
    try:
        if given:
            raise OSError('the views given are as new as the page')
        if os.path.getmtime(P.render_path(project, lang, ch, pg)) + 1 < os.path.getmtime(P.psd_path(project, ch, pg)):
            stale = ' (the views are older than the PSD: a save still rendering; review again in a moment)'
    except OSError:
        pass
    for r in rows:
        # (a see-through check's leftover pixels, raw px, with the item's own, view px: review's picture paints them)
        for p in r['problems']:
            if '_left' in p:
                x, y, m = p.pop('_left')
                r.setdefault('_left', []).append((x * k, y * k, m, k))
    # (a tag someone saved a look in: that look stands over the raw's for its texts, measured against the raw it would be set back item by item)
    look_tags = {script.norm_tag(t['name']) for t in script.tags(P.proj_dir(project)) if t.get('look')}
    if look_tags:
        by_tag = script.item_tags(P.proj_dir(project), ch, pg, lang)
        for r in rows:
            if script.norm_tag(by_tag.get(int(r['n'])) or '') in look_tags:
                r['problems'] = [p for p in r['problems'] if p['kind'] not in TAG_LOOK_KINDS]
    # (what a clean left out or took too much of, on the clean as it is: an item rejected isn't "left" while the clean is still to come)
    page_pr = page_problems(rows, ctx) + waiting_apart(rows, ctx['waiting']) + lost_art(d['items'], dict(ctx, clean=clean))
    # (art the clean took away outside every letter: a balloon's outline, the drawing, a tone; Fire Punch c005's cleans
    # ate a head, a face and balloons' edges and nothing said so: a blocker, `done` holds the page for it)
    if not ctx.get('read_later') and ((ctx['groups'].get('clean') or {}).get('children') or []):
        try:
            zone_ = letter_zones(project, ch, pg, P.raw_path(project, ch, pg), raw1.shape[:2], d['items'])
            # (once per clean: a job's reviews after lettering see the same clean, and the whole page's tone was 20 s
            # of a page's 58, Fire Punch c007 p167)
            ck_ = (project, ch, pg, clean.shape, zlib.adler32(np.ascontiguousarray(clean[::4, ::4]).tobytes()), int(zone_.sum()))
            if ck_ not in _ART_SEEN:
                _ART_SEEN.clear()
                _ART_SEEN[ck_] = art_damage(raw1, clean, zone_, d['items'], P.raw_enlarged(project, ch, pg))
            for dm in damage_kept(project, ch, pg, _ART_SEEN[ck_]):
                what = {'tone': 'a screentone or pattern flattened', 'added': 'ink or grey put where the raw is paper'}.get(
                    dm.get('kind'), 'the raw\'s lines gone (a balloon\'s outline, the drawing)')
                n_ = dm.get('near')
                page_pr.append(dict(problem('art_lost', f"{what} at {dm['box']} raw px, {dm['px']} px, outside where letters were",
                                            'the clean took away art that is not a letter',
                                            (f'undo {{"what":"clean","n":{n_}}}, then clean that piece again tighter or with an AI mask' if n_ is not None
                                             else 'undo {"what":"clean"}, then clean that piece again tighter or with an AI mask')),
                                    severity='blocker', **({'items': [n_]} if n_ is not None else {})))
        except (Exception, SystemExit) as e:  # noqa: BLE001 (a check that fails is no verdict)
            print(f'art_lost check: {e}', file=sys.stderr)
    if not pending:
        page_pr += rejected_left(d.get('rejected'), ctx) + unheld_left(d['items'], d.get('rejected'), ctx)
    mem = memo(project, ch, pg)
    if ctx.get('raw_angles_new'):
        mem['raw_angles'] = ctx['raw_angles']
        memo_save(project, ch, pg, mem)
    fixes_in_lang(rows, lang, flow.base_lang(project))
    set_dismissed(rows, mem['dismissed'])
    page_pr = page_dismissed(page_pr, mem['dismissed'])
    said_tried(rows, mem['proposed'], lang, flow.base_lang(project))
    verdict = graded(rows, page_pr)
    landed = just_landed(rows, mem)
    if landed or mem.get('waiting'):
        memo_save(project, ch, pg, mem)
    bad = [r for r in rows if not r['ok']]
    said = lambda r, sev: f"{r['n']} {', '.join(p['kind'] for p in r['problems'] if p['severity'] == sev)}"
    if verdict != 'bueno':
        summary = (f"{verdict}: {len(bad)} of {len(rows)} items to fix: " + '; '.join(said(r, 'blocker') for r in bad)
                   + ''.join(f"; the page: {p['kind']}" for p in page_pr) + stale)
    else:
        summary = f"bueno: {len(rows)} items checked, none to fix" + stale
    if landed:
        summary += f"; Manga LaMa just landed on item{'s' if len(landed) > 1 else ''} {', '.join(str(n) for n in landed)}: measured on their new clean now"
    if dismissed_said(mem['dismissed']):
        summary += f" ({'; '.join(dismissed_said(mem['dismissed']))})"
    minors = [r for r in rows if any(p['severity'] == 'minor' for p in r['problems'])]
    if minors:
        summary += ' (minor: ' + '; '.join(said(r, 'minor') for r in minors) + ')'
    fonts_off_tags(rows, P.proj_dir(project))
    keep = ('under', 'of_raw', 'letter_height', 'raw_letter_height', 'weight', 'raw_weight', 'width', 'height', 'lines', 'raw_lines', 'extent', 'angle', 'raw_angle', 'line_angle',
            'raw_height_unsure', 'lean', 'raw_lean', 'off_x', 'off_y', 'out_px', 'near_px', 'raw_clear', 'left', 'outline', 'raw_outline', 'shadow', 'raw_shadow', 'weight_of_raw', 'ghost', 'ground_moved', 'flat', 'blur', 'seam')
    # (each item's text box, raw px: the app takes the canvas to it from a problem)
    items = [{'n': r['n'], 'ok': r['ok'], **({'box': r['box']} if r.get('box') else {}), **({'note': r['note']} if r.get('note') else {}), **({'proposal': True} if r.get('proposal') else {}),
              'problems': r['problems'], **({'dismissed': r['dismissed']} if r.get('dismissed') else {}),
              'measures': {x: r['measures'][x] for x in keep if r['measures'].get(x) is not None}} for r in rows]
    clean_v = clean_state(pending, asked_left, ctx['waiting'], d['items'])
    type_v = 'no' if [p for r in rows for p in r['problems'] if p['severity'] == 'blocker' and p['kind'] not in NOT_TYPE] + \
        [p for p in page_pr if p.get('severity', 'blocker') == 'blocker' and p['kind'] not in NOT_TYPE] else 'bueno'
    summary += f"; {parts_said(type_v, clean_v, sorted(pending))}"
    out = {'verdict': verdict, 'type': type_v, 'clean': clean_v, **({'clean_pending': clean_left(pending, asked_left, ctx['waiting'], d['items'])} if clean_v != 'hecha' else {}), 'items': items, **({'page': page_pr} if page_pr else {}), 'summary': summary,
           **({'round': round_left(mem['round'])} if mem.get('by') else {}),
           **({'descartado': dismissed_said(mem['dismissed'])} if dismissed_said(mem['dismissed']) else {}),
           **({'landed': landed} if landed else {})}
    if a.get('image', True):
        out['image'] = sheet(rawv, painted(ctx['final'], rows), rows, k, clean=clean, page=page_pr)
    if a.get('keep_rows'):
        out['rows'] = rows
    return out


LEFT_PAINT = (255, 0, 255)  # BGR: the raw's letters review counts as left on the clean, on its picture


def painted(final, rows):
    """The final view with every leftover review counts painted LEFT_PAINT, so the agent sees what it means (CMP2:
    a count and a box only, the agents hunted in the picture or took the drawing for it). Rows' `_left`: (x, y, mask,
    view px per mask px), view px. -> a copy, or `final` when nothing is left."""
    # (a leftover dismissed as a false alarm is not painted)
    marks = [m for r in rows if any(p['kind'] == 'leftover' for p in r['problems']) for m in r.get('_left') or []]
    if not marks:
        return final
    out = final.copy()
    H, W = out.shape[:2]
    for x, y, m, sc in marks:
        m = m.astype(np.uint8)
        if sc != 1.0:
            m = cv2.resize(m, (max(1, int(round(m.shape[1] * sc))), max(1, int(round(m.shape[0] * sc)))), interpolation=cv2.INTER_NEAREST)
        # (grown a little: a stroke a pixel wide is seen in a crop made small)
        m = cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0
        x, y = int(round(x)), int(round(y))
        x1, y1 = min(W, x + m.shape[1]), min(H, y + m.shape[0])
        if x1 > x and y1 > y:
            out[y:y1, x:x1][m[:y1 - y, :x1 - x]] = LEFT_PAINT
    return out


SHEET_SIDE = 1500  # px: the sheet's width and at most its height (a model's picture is scaled down past about this)
CLEAN_SHOWN = ('leftover', 'stain', 'outside', 'ghost', 'patch', 'blur', 'lost_art', 'text_left', 'seam')  # what's seen on the clean: its column too


def sheet_cell(views, label, notes, col, h, heavy=False):
    """One crop's columns side by side, `h` px tall at most, its label and notes above. -> BGR."""
    y_, x_ = views[0].shape[:2]
    s = min(2.0, h / max(1, y_))
    # (never wider than the sheet)
    s = min(s, (SHEET_SIDE - 24 - 6 * len(views)) / max(1, x_ * len(views)))
    w, hh = max(40, int(x_ * s)), max(20, int(y_ * s))
    inter = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
    top = 26 + 18 * len(notes)
    cw = max(len(views) * (w + 6) + 6, 10 * max(len(label), 1) + 16, 8 * max((len(x) for x in notes), default=0) + 16)
    cell = np.full((hh + top + 6, cw, 3), 255, np.uint8)
    for i, v in enumerate(views):
        cell[top:top + hh, 6 + i * (w + 6):6 + i * (w + 6) + w] = cv2.resize(v, (w, hh), interpolation=inter)
    cv2.rectangle(cell, (0, 0), (cell.shape[1] - 1, cell.shape[0] - 1), col, 4 if heavy else 2)
    cv2.putText(cell, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    for i, x in enumerate(notes):
        cv2.putText(cell, x, (8, 38 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
    return cell


def sheet_shelves(cells, side):
    """Cells in rows as wide as `side`. -> BGR, or None without cells."""
    if not cells:
        return None
    lines, cur, cw = [], [], 0
    for c in cells:
        if cur and cw + c.shape[1] > side:
            lines.append(cur); cur, cw = [], 0
        cur.append(c); cw += c.shape[1] + 6
    lines.append(cur)
    out = []
    for ln in lines:
        band = np.full((max(c.shape[0] for c in ln) + 6, side, 3), 235, np.uint8)
        x = 0
        for c in ln:
            c = c[:, :side - x]
            band[:c.shape[0], x:x + c.shape[1]] = c
            x += c.shape[1] + 6
        out.append(band)
    return np.vstack(out)


def sheet(raw, final, rows, k=1.0, side=SHEET_SIDE, clean=None, page=()):
    """One picture to read first: each problem's crop, numbered, raw | clean (when the problem is one of the clean) | yours, as large as
    they fit, with what review measured, blockers first (red, notes amber); what passed small below, while there's room. -> base64 JPEG."""
    import base64
    H, W = raw.shape[:2]

    def crops(box, cleaning):
        x0, y0, x1, y1 = [int(v * k) for v in box]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, max(x0 + 1, x1)), min(H, max(y0 + 1, y1))
        return [raw[y0:y1, x0:x1]] + ([clean[y0:y1, x0:x1]] if cleaning and clean is not None else []) + [final[y0:y1, x0:x1]]
    bad, good = [], []
    for r in rows:
        if not r.get('crop'):
            continue
        # (detect's proposal no one lettered, as the raw has it: grey, page_auto leaves it apart)
        grey = r.get('proposal') and all(p['kind'] == 'untouched' for p in r['problems'])
        (bad if r['problems'] and not grey else good).append((r, grey))
    bad.sort(key=lambda x: x[0].get('ok', not x[0]['problems']))

    def build(h):
        cells = []
        for r, _ in bad:
            blk = not r.get('ok', not r['problems'])
            col = (40, 40, 220) if blk else (30, 150, 220)
            notes = [f"{i + 1}. {p['kind']}: {str(p.get('measure') or '')[:58]}" for i, p in enumerate(r['problems'][:4])]
            cells.append(sheet_cell(crops(r['crop'], any(p['kind'] in CLEAN_SHOWN for p in r['problems'])), f"item {r['n']}", notes, col, h, blk))
        for p in page:
            at = re.search(r'\[(\d+), (\d+), (\d+), (\d+)\]', str(p.get('measure') or ''))
            if at and p.get('severity', 'blocker') == 'blocker':
                cells.append(sheet_cell(crops([int(v) for v in at.groups()], True), f"the page: {p['kind']}", [str(p.get('measure'))[:66]], (40, 40, 220), h, True))
        return sheet_shelves(cells, side)
    # (as large as they fit: an image past this much is only scaled down)
    img = None
    for h in (560, 460, 380, 300, 240, 180, 140):
        img = build(h)
        if img is None or img.shape[0] <= SHEET_SIDE:
            break
    low = sheet_shelves([sheet_cell(crops(r['crop'], False), f"{r['n']} {'proposal' if grey else 'ok'}", [], (150, 150, 150) if grey else (60, 160, 60), 110) for r, grey in good], side)
    if low is not None and (img is None or img.shape[0] + low.shape[0] <= SHEET_SIDE):
        img = low if img is None else np.vstack([img, low])
    if img is None:
        img = np.full((60, 300, 3), 255, np.uint8)
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode()
