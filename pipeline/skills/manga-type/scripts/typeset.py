"""Typeset a cleaned page: typeset.py <lang> <ch> <page>   (root = $MANGA_ROOT or D:/biblioteca/sbr2)
Reads  <root>/type_<lang>/<ch>/<page>.json  {"font": ttf, "size": max px, "items": [{"box": [x0,y0,x1,y1], "text": "...",
        "color": [r,g,b] (optional, default = original text colour sampled from the raw), "size": px (optional)}]}
  box = original text area (from boxes/<ch>/<page>.json); text area = bubble interior (flood fill) within the box grown
  gx/gy px (default 14/12, per item or global); lines fitted to its shape, centred on the box, largest size <= max that fits.
  optional per item: cx, cy (centre), margin, gx, gy, font (overrides the page font).  '\n' in text forces a break.
  font = a .ttf/.otf file (e.g. D:/biblioteca/fuentes/1. Diálogos Principales/NewWildWordsRoman.TTF); PIL measures with it,
  Capishot gets its family name.
Writes <root>/type_<lang>/<ch>/<page>.psd through Capishot (capishot-cli, Linux build run in WSL): the clean as background
+ one editable type layer per text (point text, centred, explicit line breaks), then .png rendered from that PSD by
Capishot's psd-compiler; _work/type_check.png (PIL preview with the text areas in green)."""
import sys, os, re, json, shlex, subprocess, types, cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import letters

CLI = os.environ.get('CAPISHOT_CLI', '/mnt/d/mangas/capishot/target-linux/capishot-cli')
# Fonts are written as D:/biblioteca/... (the Windows work machine); on another host MANGAS_DIR stands for D:/biblioteca.
MANGAS = os.environ.get('MANGAS_DIR')
local = lambda p: os.path.join(MANGAS, p.replace('\\', '/')[10:]) if MANGAS and p.replace('\\', '/').lower().startswith('d:/mangas/') else p
wsl = lambda p: '/mnt/' + p[0].lower() + p[2:].replace('\\', '/') if p[1] == ':' else p

ROOT = os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2')
lang, ch, pg = sys.argv[1:4]; PREVIEW = '--preview' in sys.argv  # PIL only, no capishot -> _work/prev_<pg>.png
# --layout: no drawing, no capishot, writes nothing: prints the laid-out lines of every item as one JSON line (raw px)
# for the live preview of an editor; --json <file> reads the typeset JSON from there (an unsaved draft)
LAYOUT = '--layout' in sys.argv
JSON_IN = sys.argv[sys.argv.index('--json') + 1] if '--json' in sys.argv else None
# --steps <out.json>: no capishot run; writes each item's Capishot commands ([[command, params], ...] per item, or its
# error) so the page PSD builder can create every text as its own layer (fragment_N_K in its lang_xx group).
# --page <img> / --raw <img>: the page to lay out on (final size) and the raw, instead of the project folders.
arg = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
STEPS, PAGE_IN, RAW_IN = arg('--steps'), arg('--page'), arg('--raw')
_MEMO = sys.modules.setdefault('_typeset_pictures', types.ModuleType('_typeset_pictures')).__dict__.setdefault('seen', {})


def rd(p):
    """A picture, read once while it's the same file: Capikoma runs this script once per text in one process (page.py typeset_here), and the raw and the ground were decoded for each. Only read here."""
    st = os.stat(p)
    key = (p, st.st_mtime_ns, st.st_size)
    if key not in _MEMO:
        if len(_MEMO) > 4:
            _MEMO.clear()
        _MEMO[key] = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    return _MEMO[key]
# page = the 4x upscale when there is one (final size), else the raw-size clean; JSON coords/sizes stay in raw px, x S
if PAGE_IN:
    SRC = None; clean = rd(PAGE_IN); raw = rd(RAW_IN or f'{ROOT}/raw/{ch}/{pg}.jpg')
else:
    SRC = next(d for d in ('cleans_upscaled', 'cleans') if os.path.exists(f'{ROOT}/{d}/{ch}/{pg}.webp'))
    clean = rd(f'{ROOT}/{SRC}/{ch}/{pg}.webp'); raw = rd(f'{ROOT}/raw/{ch}/{pg}.jpg')
H, W = clean.shape[:2]
# page px per raw px: a whole number on a whole page, else its fraction (a raw reduced to its real size and then 2x:
# 1804 / 2895 = 0.62); `px` for every place, margin and kernel in page px
S = W // raw.shape[1] if W % raw.shape[1] == 0 else W / raw.shape[1]
px = lambda v: int(round(v * S))
OUT = f'{ROOT}/type_{lang}/{ch}'
cfg = json.load(open(JSON_IN or f'{OUT}/{pg}.json', encoding='utf-8'))
ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


_clean_s = None


def bubble_area(box, margin, gx, gy, share=0.09):
    # text area: bubble interior (flood fill from the box centre on the clean page, gradient-tolerant)
    # limited to the original text box grown gx/gy px (keeps the text where the original lettering was)
    x0, y0, x1, y1 = box
    m = np.zeros((H + 2, W + 2), np.uint8)
    lim = np.ones((H, W), np.uint8); lim[max(0, y0 - gy):y1 + gy, max(0, x0 - gx):x1 + gx] = 0
    m[1:-1, 1:-1] = lim
    # (on a median-smoothed page: JPEG noise in a white balloon, 247..255 pixel to pixel, cut the flood into a strip)
    global _clean_s
    if _clean_s is None:
        _clean_s = cv2.medianBlur(clean, 5)
    cv2.floodFill(_clean_s, m, ((x0 + x1) // 2, (y0 + y1) // 2), 0, (6, 6, 6), (6, 6, 6),
                  cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE * 0 | (255 << 8) | 8)
    a = (m[1:-1, 1:-1] == 255).astype(np.uint8)
    a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, ell(max(1, px(4))))  # holes from JPEG noise
    # the margin a share of a small balloon (5 raw px each side ate a third of a tiny HAH balloon)
    bx_ = cv2.boundingRect(a)
    # (and at least a share of it all round: the owner's balloons keep about a tenth free inside the outline; 5 px let
    # the text touch it, «NO IMPORTA. NO VOY A HACERTE...» of p010 edge to edge)
    margin = int(max(min(margin, max(2, 0.06 * min(bx_[2], bx_[3]))), share * min(bx_[2], bx_[3])))
    e = cv2.erode(a, ell(margin)) > 0
    if e.any():
        return e
    if a.any():  # a balloon smaller than its margin (a tiny "HAH"): its interior as it is
        return a > 0
    # nothing filled (the box's centre off the balloon): the box itself
    e[max(0, y0):max(y1, y0 + 1), max(0, x0):max(x1, x0 + 1)] = True
    return e


ELLIPSE_IN = 0.86  # the share of a balloon's ellipse its text may fill (inside the outline, off the curve)


def ellipse_area(area, e, box, gx, gy):
    """A balloon's text area from its drawn ellipse [cx, cy, rx, ry, angle] (raw px) when the flood found much less
    of it: in a see-through balloon the flood stops at the drawing behind. Kept to the box grown gx/gy like the flood."""
    cx, cy, rx, ry, an = e
    em = np.zeros(area.shape, np.uint8)
    cv2.ellipse(em, (int(cx * S), int(cy * S)), (int(rx * ELLIPSE_IN * S), int(ry * ELLIPSE_IN * S)), float(an), 0, 360, 1, -1)
    lim = np.zeros(area.shape, bool); lim[max(0, box[1] - gy):box[3] + gy, max(0, box[0] - gx):box[2] + gx] = True
    em = (em > 0) & lim
    return em if area.sum() < 0.6 * em.sum() else area


def own_side(area, box, mates):
    """A text's part of a balloon it shares with others (`mates`: their boxes, page px): the side of each one's
    bisector its own box is on, a few px left between (Fire Punch p013's two texts of one double balloon ran into
    each other: «NECESITASSON FUERTES»)."""
    ys, xs = np.nonzero(area)
    if not len(xs):
        return area
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    ax, ay = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    yy, xx = np.mgrid[y0:y1, x0:x1]
    sub = area[y0:y1, x0:x1].copy()
    for b in mates:
        bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        d = (xx - (ax + bx) / 2) * (ax - bx) + (yy - (ay + by) / 2) * (ay - by)
        sub &= d > px(3) * max(1e-6, float(np.hypot(ax - bx, ay - by)))
    if not sub.any():
        return area
    keep = np.zeros_like(area); keep[y0:y1, x0:x1] = sub
    return keep


def original(box):
    # the original lettering of a block on the raw (letters.measure: a window around the box, marks whose middle is in it)
    return letters.measure(raw, box)


def run_mid(line, c):
    # middle of the run of True in the 1-D mask `line` that contains index c (None if c is outside)
    if not line[c]: return None
    l = c - (np.argmin(line[c::-1]) if not line[c::-1].all() else c)
    r = c + (np.argmin(line[c:]) if not line[c:].all() else len(line) - c)
    return (l + r) / 2


def lobe(area, cx, cy, r):
    # joined bubbles share one flood-filled area: an opening of radius r cuts them at the neck; keep the part holding
    # (or nearest to) the original text centre, grown back inside the area. Worked on the area's bbox, downscaled so
    # the kernel stays ~16 px (a full-page opening with a 400 px kernel takes minutes)
    ys, xs = np.nonzero(area)
    if not len(xs): return area
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    f = max(1, r // 16)
    a = area[y0:y1:f, x0:x1:f].astype(np.uint8); rr = max(1, r // f)
    o = cv2.morphologyEx(a, cv2.MORPH_OPEN, ell(rr))
    n, lab = cv2.connectedComponents(o)
    if n <= 2: return area
    py, px = min((cy - y0) // f, a.shape[0] - 1), min((cx - x0) // f, a.shape[1] - 1)
    k = lab[max(0, py), max(0, px)] if 0 <= py and 0 <= px else 0
    if not k:
        yy, xx = np.nonzero(o); k = lab[yy[np.argmin(np.hypot(yy - py, xx - px))], xx[np.argmin(np.hypot(yy - py, xx - px))]]
    m = cv2.dilate((lab == k).astype(np.uint8), ell(rr))
    m = cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST) if f > 1 else m[:y1 - y0, :x1 - x0]
    out = np.zeros_like(area); out[y0:y1, x0:x1] = m > 0
    return out & area


def centre_in(area, cx, cy, w, h):
    # the block's centre in its bubble: x = middle between the bubble's left/right edges along the block's rows,
    # y = middle between its top/bottom along the block's middle columns (medians: a tail or notch moves it little)
    for _ in range(3):
        mx = [run_mid(area[int(y)], cx) for y in np.linspace(cy - h / 2, cy + h / 2, 9) if 0 <= y < H]
        cx = int(np.median([m for m in mx if m is not None] or [cx]))
        my = [run_mid(area[:, int(x)], cy) for x in np.linspace(cx - w / 4, cx + w / 4, 5) if 0 <= x < W]
        cy = int(np.median([m for m in my if m is not None] or [cy]))
    return cx, cy


def run(area, y, cx):
    # (left, right) of the text area's run on row y that holds column cx, None if cx is outside it
    row = area[min(H - 1, max(0, int(y)))]
    if not row[cx]: return None
    return (cx - np.argmin(row[cx::-1]) if not row[cx::-1].all() else 0,
            cx + np.argmin(row[cx:]) if not row[cx:].all() else W)


def markup(text):
    # '*word*' = bold (as in the raw) -> plain text (single spaces) + per-char bold flags; '\n' = forced break
    text = '\n'.join(' '.join(l.split()) for l in text.split('\n'))
    plain, bold, on, esc = '', [], False, False  # '\*' = a literal asterisk (e.g. *YAWN* lettered in the raw)
    for ch_ in text:
        if ch_ == '\\' and not esc: esc = True; continue
        if ch_ == '*' and not esc: on = not on; continue
        if esc and ch_ != '*': plain += '\\'; bold.append(on)
        esc = False; plain += ch_; bold.append(on)
    return plain, bold


SHORT = {'A', 'Y', 'E', 'O', 'U', 'DE', 'EN', 'EL', 'LA', 'LO', 'LOS', 'LAS', 'UN', 'UNA', 'SU', 'SUS', 'MI', 'TU', 'SE',
         'QUE', 'CON', 'POR', 'DEL', 'AL', 'NI', 'TE', 'ME', 'LE', 'LES', 'NOS', 'THE', 'OF', 'TO', 'AN'}


def pen(ws):
    # typographic penalties: a short word alone on its line, a line ending on a short word (preposition, article...)
    w = ws[-1].strip('¿?¡!.,‘’*').upper()
    if len(ws) == 1 and w in SHORT: return 1.5  # article / preposition alone
    if len(ws) == 1 and len(w) <= 3: return .3  # other short word alone (MÁS..., YA)
    return .5 if w in SHORT and ws[-1][-1].isalpha() else 0


class Tracked:
    # font + capishot tracking (1/1000 em, parley letter spacing: added after every character) -> same widths as the PSD
    def __init__(self, f, tr): self.f, self.ls = f, tr / 1000 * f.size
    def getlength(self, t): return self.f.getlength(t) + self.ls * len(t)
    def __getattr__(self, k): return getattr(self.f, k)


def draw_line(d, p, line, font, **kw):
    if not getattr(font, 'ls', 0): return d.text(p, line, font=font, anchor='mm', **kw)
    x = p[0] - font.getlength(line) / 2
    for i, ch in enumerate(line):
        d.text((x + font.f.getlength(line[:i]) + i * font.ls, p[1]), ch, font=font.f, anchor='lm', **kw)


VOW = set('AEIOUÁÉÍÓÚÜaeiouáéíóúü')


def syllable_split(word, tail=3):
    """Where a Spanish/Portuguese word may be broken with a hyphen (between syllables: before a consonant that starts
    a syllable), never leaving fewer than 3 letters before it nor `tail` after (2 in a narrow balloon, the owner's
    VALIO-SO). -> [index]."""
    core = word.strip('¿?¡!.,‘’"“”*…')
    off = word.find(core)
    out = []
    for i in range(3, len(core) - tail + 1):
        a, b, c_ = core[i - 1], core[i], core[i + 1] if i + 1 < len(core) else ''
        # V|CV, or VC|CV where the pair is not an inseparable cluster (BR, PL, CH, LL, RR, QU...)
        if a.upper() in VOW and b.upper() not in VOW and c_.upper() in VOW:
            out.append(off + i)
        elif a.upper() not in VOW and b.upper() not in VOW and (a + b).upper() not in ('BR', 'BL', 'CR', 'CL', 'DR', 'FR', 'FL', 'GR', 'GL', 'PR', 'PL', 'TR', 'TL', 'CH', 'LL', 'RR', 'QU', 'NH', 'LH') \
                and core[i - 2].upper() in VOW and c_.upper() in VOW:
            out.append(off + i)
    return out


def unhyphen(lines, cuts):
    """hyphenate()'s breaks (`cuts`: the first halves it made, "ATRA-") as they ended up: a hyphen where a line ends
    on one, the word whole again where both halves landed on the same line (it left "ATRA- PASTE!" in SBR p071)."""
    if not lines or not cuts:
        return lines
    out = []
    for l in lines:
        ws = l.split(' ')
        cut = [w in cuts for w in ws]
        i = 0
        while i < len(ws) - 1:
            if cut[i]:
                # (a word cut twice: the joined halves still end on a cut)
                ws[i:i + 2] = [ws[i][:-1] + ws[i + 1]]; cut[i:i + 2] = [cut[i + 1]]
            else:
                i += 1
        out.append(' '.join(ws))
    return out


HYPHEN_MIN = 8  # letters a word needs to be broken with a hyphen


def hyphenate(text, font, room, least=HYPHEN_MIN, tail=3, fill=1.0):
    """Words wider than `room` (px) broken at a syllable with a hyphen, so a narrow caption keeps its size
    ("AGRADECI- / MIENTO", as a letterer does) instead of the whole text shrinking to fit one word."""
    words = text.split(' ')
    out = []
    for w in words:
        # (a word of 8 letters at least, cut once: "MUER-TE", "IMPO-SI-BLE" read badly; the text goes smaller instead)
        if font.getlength(w) > room * fill and len(re.sub(r'[^A-Za-zÀ-ÿ]', '', w)) >= least:
            # (two letters after the cut only in a long word: VALIO-SO, not MUER-TE)
            cuts = [i for i in syllable_split(w, tail if len(re.sub(r'[^A-Za-zÀ-ÿ]', '', w)) >= 7 else 3) if font.getlength(w[:i] + '-') <= room and font.getlength(w[i:]) <= room]
            if cuts:
                i = cuts[-1]
                out.append(w[:i] + '-'); w = w[i:]
        out.append(w)
    return ' '.join(out)


def layout(text, font, area, cx, cy, lh, wmax, shape='oval', keep=False, narrow=False, nocut=False):
    # the translation's own breaks (the AI's \n) when they fit as they are; else the words laid out afresh (keeping
    # them and splitting more broke a caption into a column of single words)
    r0 = run(area, cy, cx)
    cuts = set()
    # (a narrow balloon's words cut at the raw text's width too: p067's «¿MUE-RES?», whole it came out 24 px)
    room_ = None if r0 is None else min(r0[1] - r0[0], wmax / 0.95) if narrow else r0[1] - r0[0]
    # (there a word nearly as wide as the middle row doesn't fit the rows a line spans: p020's «VALIOSO!» left the
    # text at 18 px; cut from 85% of it)
    fill_ = 0.85 if narrow else 0.95
    if not nocut and r0 is not None and any(font.getlength(w) > room_ * fill_ for w in text.split()):
        # (and from 6 letters there, as the owner cuts «¿MUE-RES?», «QUIE-RES»)
        new = '\n'.join(hyphenate(p, font, room_ * 0.95, 6 if narrow else HYPHEN_MIN, 2 if narrow else 3, fill_ / 0.95) for p in text.split('\n'))
        cuts = set(new.split()) - set(text.split())
        cuts = {w for w in cuts if w.endswith('-')}
        text = new
    best = _layout(text, font, area, cx, cy, lh, wmax, shape)
    if keep:
        return best[:1] + (unhyphen(best[1], cuts),) + best[2:]  # a caption's lines (date, time, place): never run together, a smaller size instead
    n_given = len([p for p in text.split('\n') if p.split()])
    # (only when they don't fit at all at this size: a smaller size with them is tried next, which keeps a caption's
    # own line structure, the dates and times of SBR p121)
    if n_given > 1 and best[1] is None:
        alt = _layout(' '.join(text.split()), font, area, cx, cy, lh, wmax, shape)
        if alt[1] is not None and (best[1] is None or alt[0] < best[0] + 0.05):
            return alt[:1] + (unhyphen(alt[1], cuts),) + alt[2:]
    return best[:1] + (unhyphen(best[1], cuts),) + best[2:]


def _layout(text, font, area, cx, cy, lh, wmax, shape='oval'):
    # geometric text: lines follow the bubble. Line i gets the bubble's own room at its row (left..right edge, the part
    # all of the line's height fits in), is centred in it (a slanted bubble -> lines slide along its axis, as the
    # original lettering does) and aims at wmax x (room at its row / room at the centre row): round bubble -> oval
    # block, diamond -> diamond, box -> rectangle. For every line count n the DP picks the breaks closest to that
    # profile (+ typographic penalties); best mean cost wins. -> (cost, lines, top, line centres x)
    paras = [p.split() for p in text.split('\n')]
    words = [w for p in paras for w in p]; N = len(words)
    ends = np.cumsum([len(p) for p in paras])[:-1]  # forced break after these word counts
    wl = [font.getlength(w) for w in words]; sp = font.getlength(' ')
    r0 = run(area, cy, cx)
    if r0 is None: return (np.inf, None, None, None)
    mid = max(r0[1] - r0[0], 1)
    best = (np.inf, None, None, None)
    for n in range(len(paras), N + 1):
        if len(paras) > 1 and best[1] is not None: break  # hand-made breaks that fit are kept as they are
        top = cy - n * lh / 2
        rs = [[run(area, top + k * lh + d, cx) for d in (lh * .15, lh / 2, lh * .85)] for k in range(n)]
        if any(r is None for rr in rs for r in rr): continue
        lr = [(max(r[0] for r in rr), min(r[1] for r in rr)) for rr in rs]
        av = [r - l for l, r in lr]
        if min(av) <= 0: continue
        # geometric block: 'oval' = diamond/oval profile, short-long-short lines (outer lines ~55% of the widest, the
        # classic speech-bubble shape), 'box' = rectangle (narration boxes); never wider than the bubble's own taper
        u = [abs(k + .5 - n / 2) / (n / 2) for k in range(n)]
        prof = [1.0] * n if shape == 'box' else [1 - .6 * x ** 1.5 for x in u]
        # (never narrower than the longest word: a word can't be broken, and a target below it only shrank the text,
        # "ESO..." in a big balloon came out at half the size of the "IT..." it replaces)
        tg = [max(wmax * min(pf, a / mid), lh, min(max(wl), a)) for pf, a in zip(prof, av)]
        dp = np.full((n + 1, N + 1), np.inf); dp[0, 0] = 0; back = {}
        for k in range(1, n + 1):
            t = tg[k - 1]
            for j in range(1, N + 1):
                w = -sp
                for i in range(j - 1, -1, -1):
                    w += wl[i] + sp
                    if w > av[k - 1] or any(i < e < j for e in ends): break
                    c = dp[k - 1, i] + ((t - w) / t) ** 2 + pen(words[i:j])
                    if c < dp[k, j]: dp[k, j] = c; back[k, j] = i
        if dp[n, N] / n < best[0]:
            lines, j = [], N
            for k in range(n, 0, -1):
                i = back[k, j]; lines.insert(0, ' '.join(words[i:j])); j = i
            # line centres: middle of each row's room, fitted to a straight (maybe slanted) axis, kept inside the room
            m = np.array([(l + r) / 2 for l, r in lr])
            if n > 2: m = np.polyval(np.polyfit(np.arange(n), m, 1), np.arange(n))  # straight axis, no zigzag
            ww = [font.getlength(l) for l in lines]
            xc = [float(np.clip(m[k], lr[k][0] + ww[k] / 2, lr[k][1] - ww[k] / 2)) for k in range(n)]
            best = (dp[n, N] / n, lines, top, xc)
    return best


layers, cmds, chk, laid, per_item = [], [], cv2.cvtColor(clean, cv2.COLOR_BGR2RGB).copy(), [], []
PITCH_MIN, PITCH_MAX = 1.2, 2.2  # line pitch / letter height of a measured block, at least and at most (fontpick's)


def line_pitch(org, capr, default):
    """The line pitch (/ size) of the original lettering `org` (its cap height and pitch, raw px) in a font whose
    capitals are `capr` of its size; the pitch kept between PITCH_MIN and PITCH_MAX letter heights: an English scan's
    tight lines left the translation's accented capitals (Í, É, Ó) on the line above, and a pitch measured wrong
    (half of it in a narrow box) set the lines on top of each other."""
    if not org or not org.get('cap') or not org.get('pitch'):
        return default
    return min(PITCH_MAX, max(PITCH_MIN, org['pitch'] / org['cap'])) * capr


# every block measured first: balloon texts measured far smaller than the page's others take the usual size
_all = cfg['items'] + cfg.get('free_items', [])
_meas = [original([int(round(v)) for v in it['box']]) for it in _all]
letters.harmonize([m[1] for m in _meas], [not (it.get('area') == 'box' or it.get('free')) for it in _all])
for n_it, it in enumerate(cfg['items'] + cfg.get('free_items', [])):
    c0 = len(cmds)
    where = ('items', n_it) if n_it < len(cfg['items']) else ('free_items', n_it - len(cfg['items']))
    # JSONs antiguos pueden traer coordenadas float; numpy no acepta floats como índices.
    rbox = [int(round(v)) for v in it['box']]
    box = [int(v * S) for v in rbox]
    if it.get('area') == 'box' or it.get('free'):  # text outside a bubble (thoughts over art, titles): the box grown gx/gy
        gx, gy = px(it.get('gx', 8)), px(it.get('gy', 8))
        area = np.zeros((H, W), bool); area[max(0, box[1] - gy):box[3] + gy, max(0, box[0] - gx):box[2] + gx] = True
    else: area = bubble_area(box, px(it.get('margin', cfg.get('margin', 5))), px(it.get('gx', cfg.get('gx', 40))), px(it.get('gy', cfg.get('gy', 40))),
                             0.05 if it.get('tight') else 0.09)  # (tight: set again at the page's size, closer to the outline as the owner's)
    if it.get('ellipse') and not (it.get('area') == 'box' or it.get('free')):
        area = ellipse_area(area, it['ellipse'], box, px(it.get('gx', cfg.get('gx', 40))), px(it.get('gy', cfg.get('gy', 40))))
    if it.get('clip') and not (it.get('area') == 'box' or it.get('free')):
        # (kept to its own balloon's box, the one the final check measures: the flood ran into a joined balloon)
        cl_ = [int(v * S) for v in it['clip']]
        lim_ = np.zeros_like(area); lim_[max(0, cl_[1]):cl_[3], max(0, cl_[0]):cl_[2]] = True
        if (area & lim_).sum() >= 0.3 * area.sum():
            area = area & lim_
    if it.get('mates') and not (it.get('area') == 'box' or it.get('free')):
        area = own_side(area, box, [[int(v * S) for v in b] for b in it['mates']])
    col, org = _meas[n_it]
    ys, xs = np.nonzero(area)
    col = tuple(it.get('color') or col)
    font_f = it.get('font', cfg['font'])
    capr = (lambda b: (b[3] - b[1]) / 100)(ImageFont.truetype(local(font_f), 100).getbbox('H'))
    # size / leading / width = the original lettering's; centre = the bubble's middle around it (cap height -> pt of this font); JSON values override
    s0 = it.get('size') or (org and org['cap'] / capr) or cfg['size']
    ld = it.get('leading') or line_pitch(org, capr, cfg.get('leading', 1.3))  # line pitch / size
    # (a line of dots alone sits on its baseline, right over the next line's capitals at a tight pitch: p067's
    # «... / MUE-» read «MÜE-»)
    if any(re.fullmatch(r'[.…]+', w) for w in str(it.get('text') or '').split()) and ld < 1.05:
        ld = 1.05
    # (a narrow balloon's lines closer, as the owner sets p020's seven-line «¡NO PUEDO / ACEP- / TAR...»: the raw's
    # 1.23 pitch left no room for them and the text went down to 18 px)
    if it.get('narrow'):
        ld = min(ld, 1.1)
    ocx, ocy = (org['cx'], org['cy']) if org else (xs.mean() / S, ys.mean() / S)
    cx = int(ocx * S); cy = int(ocy * S)
    if org and not (it.get('area') == 'box' or it.get('free')):  # halfway to the bubble's middle, at most 1/6 of the original block (joined bubbles share one area)
        bw, bh = org['w'] * S, org['lines'] * org['pitch'] * S
        nx, ny = centre_in(lobe(area, cx, cy, int(min(bw, bh) * .45)), cx, cy, bw, bh)
        k = it.get('centre', cfg.get('centre', .5))  # 0 = original lettering's centre, 1 = bubble's middle
        cx, cy = int(cx + np.clip(k * (nx - cx), -bw / 6, bw / 6)), int(cy + np.clip(k * (ny - cy), -bh / 6, bh / 6))
    cx = int(it['cx'] * S) if 'cx' in it else cx; cy = int(it['cy'] * S) if 'cy' in it else cy
    cy += int(it.get('dy', 0) * S)  # eye nudge (raw px, - = up); dx moves the laid-out lines below
    wmax = it.get('width', org['w'] if org else (rbox[2] - rbox[0])) * S
    text, bold = markup(it['text'])
    # size and breaks chosen together: the original size, or smaller (to 75%) when that gives a much better block
    # (every 3% smaller costs .06 against the shape/typography cost of the layout)
    best = None
    n_given = len([p for p in text.split('\n') if p.split()])
    if it.get('no_outline') and not (it.get('area') == 'box' or it.get('free')):
        # no line drawn around it (a caption on a coloured ground): when the flooded area can't hold the text in about
        # its own lines (the gradient led the flood into the drawing, the area tapers), it is laid out as free text
        # where the original was
        s_ = max(1, round(s0 * S)); f_ = Tracked(ImageFont.truetype(local(font_f), s_), it.get('tracking', 0))
        _, pl, _, _ = layout(text, f_, area, cx, cy, round(s_ * ld), wmax, it.get('shape', cfg.get('shape', 'oval')))
        if pl is None or len(pl) > n_given + 1:
            gx_ = px(max(4, int(0.06 * (rbox[2] - rbox[0])))); gy_ = px(4)  # (its own box: not over the drawing)
            flood_ = area
            area = np.zeros((H, W), bool); area[max(0, box[1] - gy_):box[3] + gy_, max(0, box[0] - gx_):box[2] + gx_] = True
            # and within it, the ground the letters were on (a caption on a yellow sky beside a girl's hair: its wider
            # lines went over the hair; the raw's lines go round it): when that ground fills most of the box
            on_ = area & flood_
            if on_.sum() >= 0.6 * area.sum() and run(on_, (box[1] + box[3]) // 2, (box[0] + box[2]) // 2) is not None:
                area = on_
            wmax = max(wmax, (rbox[2] - rbox[0]) * 1.06 * S)
            r_ = run(area, cy, cx)
            if r_ is None:
                cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
            print(f'  {text[:20]!r}: no balloon line, laid out as free text', file=sys.stderr)
    # (a balloon with room: up to a third bigger than the raw's letters, as the owner's approved Fire Punch pages fill
    # their balloons; the cost below rewards the bigger size that still fits)
    grow_ = [] if it.get('lock') or it.get('free') or it.get('area') == 'box' else list(np.arange(1.8, 1.0, -.05))  # (to 1.8: the owner fills big balloons, p028's BEHEMDORG)
    for f in ([1] if it.get('lock') else grow_ + list(np.arange(1, .74, -.03))):  # lock: keep the given size
        s = max(1, round(s0 * f * S)); font = Tracked(ImageFont.truetype(local(font_f), s), it.get('tracking', 0)); lh = round(s * ld)
        cost, lines, top, xc = layout(text, font, area, cx, cy, lh, wmax, it.get('shape', cfg.get('shape', 'oval')), it.get('keep_breaks', False), it.get('narrow', False))
        # each line more than the original had (or the translation was written in) costs a little: a slightly smaller
        # size reads better than a column of single words
        if lines:
            # a long word broken ("AGRADECI-") costs a little in a caption's box (its width is fixed), more in a
            # balloon: the scans almost never break a word there, a smaller size reads better (the final review
            # flagged "ENTRE-/NANDO", "ENTRENA-/DOR"; YEO's "BUE-/NOS", "CONO-/CERLOS": dearer than any size down to 75%)
            # (a balloon the raw letters a few letters a line, WHAT / DOES / THAT / MEAN?: a cut word as the owner's
            # p032 «QUIE-RES» is cheap there)
            nc_ = sum(l.endswith('-') for l in lines)
            # (one cut there, not one a line: «SI / USTE- / DES DOS / SUCUM- / BEN» read badly, the owner's have one)
            cost += (0.12 * nc_ + (0.2 * max(0, nc_ - 1) if it.get('narrow') else 0)) if it.get('area') == 'box' or it.get('narrow') else 0.7 * nc_
            cost += 0.07 * max(0, len(lines) - max(org['lines'] if org else 1, n_given))
            # the translation's own breaks broken (a caption's "——25 de septiembre de 1890——" split in two): a
            # smaller size that keeps them reads like the original
            if n_given > 1:
                cost += 0.15 * max(0, len(lines) - n_given)
        if lines and (best is None or cost + 2 * (1 - f) < best[0]): best = (cost + 2 * (1 - f), s, font, lh, lines, top, xc)
    # a free text that fits nowhere around the middle measured on the raw (its letters on a screentone: the dots
    # moved it off its box): its box's middle, before any smaller size
    if best is None and (it.get('free') or it.get('area') == 'box') and not it.get('lock'):
        bcx, bcy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        if (bcx, bcy) != (cx, cy):
            cx, cy = bcx, bcy
            for f in np.arange(1, .74, -.03):
                s = max(1, round(s0 * f * S)); font = Tracked(ImageFont.truetype(local(font_f), s), it.get('tracking', 0)); lh = round(s * ld)
                cost, lines, top, xc = layout(text, font, area, cx, cy, lh, wmax, it.get('shape', cfg.get('shape', 'oval')), it.get('keep_breaks', False), it.get('narrow', False))
                if lines and (best is None or cost + 2 * (1 - f) < best[0]): best = (cost + 2 * (1 - f), s, font, lh, lines, top, xc)
    # a balloon's text that breaks a word at every size down to 75%: a little smaller still without the break, when
    # that costs less (a narrow balloon and a long word: YEO's "PEN-/SABA", "CONO-/CERLOS")
    # (not in a narrow balloon: the owner cuts VALIO-SO there and keeps the size)
    if best is not None and not it.get('lock') and it.get('area') != 'box' and not it.get('narrow') and any(l.endswith('-') for l in best[4]):
        for f in np.arange(.72, .61, -.03):
            s = max(1, round(s0 * f * S)); font = Tracked(ImageFont.truetype(local(font_f), s), it.get('tracking', 0)); lh = round(s * ld)
            cost, lines, top, xc = layout(text, font, area, cx, cy, lh, wmax, it.get('shape', cfg.get('shape', 'oval')), it.get('keep_breaks', False), it.get('narrow', False))
            if lines and not any(l.endswith('-') for l in lines):
                cost += 0.07 * max(0, len(lines) - max(org['lines'] if org else 1, n_given))
                if cost + 2 * (1 - f) < best[0]: best = (cost + 2 * (1 - f), s, font, lh, lines, top, xc)
                break
    # (the word whole when it fits nearly as big, as the owner's p056 «SOY UN / BENDECIDO.» at 28 where ours cut
    # «BENDE-CIDO» at 34; only a word that can't keep 72 % of the size is cut, VALIO-SO)
    # (not in a narrow balloon: the owner cuts TAM-BIÉN, HER-MANO, VALIO-SO there; whole, p013's «HERMANO!» fit this
    # layout's area but not the balloon itself, and the last check shrank it to 16 px)
    # (a size fixed from outside, the page's size: the word whole at that very size, if it fits; p061's «DISPARAS?»
    # was cut there and the page's size thrown out for it, left at 15)
    if best is not None and it.get('area') != 'box' and not it.get('narrow') and any(l.endswith('-') for l in best[4]):
        b_s = best[1]
        for f in (np.arange(1.0, .71, -.03) if not it.get('lock') else [1.0]):
            s = max(1, round(b_s * f)); font = Tracked(ImageFont.truetype(local(font_f), s), it.get('tracking', 0)); lh = round(s * ld)
            cost, lines, top, xc = layout(text, font, area, cx, cy, lh, wmax, it.get('shape', cfg.get('shape', 'oval')), it.get('keep_breaks', False), False, nocut=True)
            if lines and not any(l.endswith('-') for l in lines):
                best = (cost, s, font, lh, lines, top, xc)
                break
    # a free text (on the art: nothing holds it but the original's place) that had to shrink or break a word may
    # spread sideways a third more, as a letterer lets it ("NO... IMPOSIBLE..." in "NO... NO WAY..."'s narrow column
    # went down to three quarters): the cheapest of both
    if it.get('free') and not it.get('lock') and (best is None or best[1] < 0.85 * s0 * S or any(l.endswith('-') for l in best[4])):
        gx_ = max(1, int(0.35 * (box[2] - box[0]) / 2))
        area_ = cv2.dilate(area.astype(np.uint8), np.ones((1, 2 * gx_ + 1), np.uint8)) > 0
        for f in np.arange(1, .61, -.03):
            s = max(1, round(s0 * f * S)); font = Tracked(ImageFont.truetype(local(font_f), s), it.get('tracking', 0)); lh = round(s * ld)
            cost, lines, top, xc = layout(text, font, area_, cx, cy, lh, wmax * 1.35, it.get('shape', cfg.get('shape', 'oval')), it.get('keep_breaks', False), it.get('narrow', False))
            if lines:
                cost += 0.7 * sum(l.endswith('-') for l in lines) + 0.07 * max(0, len(lines) - max(org['lines'] if org else 1, n_given)) + 0.1
                if best is None or cost + 2 * (1 - f) < best[0]: best = (cost + 2 * (1 - f), s, font, lh, lines, top, xc)
    # nothing fits down to 75%: smaller still (to 35%), and at worst the text is set anyway, small and centred where
    # the original was, so it is there to be fixed by hand instead of missing
    if best is None and not it.get('lock'):
        for f in np.arange(.72, .34, -.04):
            s = max(1, round(s0 * f * S)); font = Tracked(ImageFont.truetype(local(font_f), s), it.get('tracking', 0)); lh = round(s * ld)
            cost, lines, top, xc = layout(text, font, area, cx, cy, lh, wmax, it.get('shape', cfg.get('shape', 'oval')), it.get('keep_breaks', False), it.get('narrow', False))
            if lines: best = (cost, s, font, lh, lines, top, xc); break
    if best is None and not it.get('lock'):
        lines = [l for l in text.split('\n') if l.strip()] or [text]
        s = max(1, round(s0 * .5 * S)); font = Tracked(ImageFont.truetype(local(font_f), s), it.get('tracking', 0))
        room = max(wmax, (rbox[2] - rbox[0]) * S)
        while s > 6 and max(font.getlength(l) for l in lines) > room:
            s = max(6, int(s * .9)); font = Tracked(ImageFont.truetype(local(font_f), s), it.get('tracking', 0))
        lh = round(s * ld)
        best = (0, s, font, lh, lines, int(cy - len(lines) * lh / 2), [cx] * len(lines))
        print(f'set small, it did not fit: {text!r}', file=sys.stderr)
    if best is None and LAYOUT:
        laid.append({'list': where[0], 'i': where[1], 'error': 'does not fit'}); continue
    if best is None and STEPS:
        per_item.append({'i': n_it, 'error': f'does not fit: {text!r}'}); continue
    if best is None:
        sys.exit(f'does not fit: {text!r} (box {rbox}) - widen gx/gy, set size, or shorten the text')
    _, s, font, lh, lines, top, xc = best
    al = it.get('align', cfg.get('align'))  # 'left' / 'right' = flush edge at the block's own edge (notes pages)
    if al not in ('left', 'right'):  # one straight centred axis: capishot compile moves a line by its full startIndent and ignores endIndent,
        cx = int(it['cx'] * S) if 'cx' in it else round(float(np.mean(xc)))  # so per-line offsets never match the preview -> no indents
        xc = [cx] * len(lines)
    else:
        ww = [font.getlength(l) for l in lines]
        e = max(x + w / 2 for x, w in zip(xc, ww)) if al == 'right' else min(x - w / 2 for x, w in zip(xc, ww))
        xc = [e - w / 2 if al == 'right' else e + w / 2 for w in ww]
    xc = [x + it.get('dx', 0) * S for x in xc]  # eye nudge (raw px, - = left)
    cx = xc[0] if al not in ('left', 'right') else cx
    DRAW = not LAYOUT and not STEPS  # the preview pictures; Capikoma (--steps) only takes the commands
    if DRAW: im = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    st = it.get('stroke')  # outline (layer style), size in raw px: {"size": 3, "color": "#ffffff"}
    sw, sc = (round(st.get('size', 3) * S), st.get('color', '#ffffff')) if st else (0, None)
    fb = it.get('bold', cfg.get('bold', False))  # whole text faux bold
    fbw = round(s * .018) if fb else 0  # capishot faux bold = glyph spread by 0.018 x size (text/src/render.rs)
    for k, line in enumerate(lines if DRAW else []):
        p = (xc[k], top + k * lh + lh / 2)
        if st: draw_line(d, p, line, font, fill=sc, stroke_width=sw + fbw, stroke_fill=sc)
        draw_line(d, p, line, font, fill=col + (255,), stroke_width=fbw, stroke_fill=col + (255,))
    # rotate (deg, + = clockwise) / skew (deg, + = top leans right) around the block's middle, like the raw's tilted lettering
    rot, skw = it.get('rotate', 0), it.get('skew', 0)
    if rot or skw:
        # (pivot_x, not px: `px` is the module's raw-to-page function, and a turned text left it a number for every text after it)
        pivot_x, pivot_y = cx, top + len(lines) * lh / 2; a = np.radians(rot)
        M = (np.array([[1, 0, pivot_x], [0, 1, pivot_y], [0, 0, 1]]) @ np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
             @ np.array([[1, -np.tan(np.radians(skw)), 0], [0, 1, 0], [0, 0, 1]]) @ np.array([[1, 0, -pivot_x], [0, 1, -pivot_y], [0, 0, 1]]))
        iv = np.linalg.inv(M)
        if DRAW: im = im.transform((W, H), Image.AFFINE, tuple(iv[:2].ravel()), resample=Image.BICUBIC)
    if DRAW: layers.append((text, np.array(im)))
    asc, dsc = font.getmetrics()  # PIL 'mm' anchor = baseline - (asc - dsc) / 2
    body = '\n'.join(lines)  # same chars as `text`, spaces turned into breaks -> `bold` indexes it
    ax = round(xc[0] + (font.getlength(lines[0]) / 2 if al == 'right' else -font.getlength(lines[0]) / 2), 1) if al in ('left', 'right') else cx
    cmds += ['--cmd', 'type.create', '--params', json.dumps({
        'x': ax, 'y': round(top + lh / 2 + (asc - dsc) / 2, 1), 'text': body, 'name': text.replace('\n', ' '),
        'font': font.getname()[0], 'fontStyle': font.getname()[1], 'size': s, 'leading': lh, 'align': al if al in ('left', 'right') else 'center', 'color': '#%02x%02x%02x' % col,
        'fauxBold': fb, **({'tracking': it['tracking']} if it.get('tracking') else {})}, ensure_ascii=False)]
    mc = it.get('markcolor')  # '*word*' runs also take this colour (raw's red/blue highlighted words), [r,g,b]
    runs = [{'start': m.start(), 'end': m.end(), 'fauxBold': True, **({'color': '#%02x%02x%02x' % tuple(mc)} if mc else {})}
            for m in re.finditer(r'1+', ''.join('1' if f else '0' for f in bold))]
    if LAYOUT:  # everything in raw px; y = each line's baseline, x = its centre
        laid.append({'list': where[0], 'i': where[1], 'lines': lines, 'font': font_f, 'size': s / S, 'tracking': it.get('tracking', 0),
                     'x': [x / S for x in xc], 'y': [(top + k * lh + lh / 2 + (asc - dsc) / 2) / S for k in range(len(lines))],
                     'color': '#%02x%02x%02x' % col, 'bold': fbw / S, 'stroke': {'size': sw / S, 'color': sc} if st else None,
                     'runs': [] if fb else [[r['start'], r['end']] for r in runs], 'markcolor': '#%02x%02x%02x' % tuple(mc) if mc else None,
                     'rotate': rot, 'skew': skw, 'pivot': [cx / S, (top + len(lines) * lh / 2) / S]})
        continue
    if runs and not fb:
        cmds += ['--cmd', 'type.edit', '--params', json.dumps({'runs': runs})]
    if st:
        cmds += ['--cmd', 'layer.layerStyle.stroke', '--params', json.dumps({'size': sw, 'position': 'outside', 'color': sc})]
    for k, fx in (('shadow', 'dropShadow'), ('bevel', 'bevelEmboss')):  # extra layer styles (titles): {"distance": 2, "size": 2, ...}, raw px
        if it.get(k):
            p = {q: (v * S if q in ('distance', 'size') else v) for q, v in it[k].items()}
            cmds += ['--cmd', f'layer.layerStyle.{fx}', '--params', json.dumps({'useGlobalLight': False, **p})]
    if rot or skw:  # the type layer keeps its text, the matrix goes into its transform ([a,b,c,d,e,f]: x' = ax + cy + e)
        cmds += ['--cmd', 'edit.transform', '--params', json.dumps({'matrix': [round(v, 6) for v in (M[0, 0], M[1, 0], M[0, 1], M[1, 1], M[0, 2], M[1, 2])]})]
    if STEPS:
        c = cmds[c0:]
        per_item.append({'i': n_it, 'lines': lines, 'size': s / S, 'steps': [[c[k + 1], json.loads(c[k + 3])] for k in range(0, len(c), 4)]})
    print(f'{s / S:4.1f}pt (orig {s0:4.1f}) {len(lines)} lines  ' + ' / '.join(lines))
    if not STEPS:
        cnt = cv2.findContours(area.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(chk, cnt, -1, (0, 200, 0), 1)
if LAYOUT:
    sys.exit(print(json.dumps({'items': laid}, ensure_ascii=False)))
if STEPS:
    json.dump({'scale': S, 'items': per_item}, open(STEPS, 'w', encoding='utf-8'), ensure_ascii=False)
    sys.exit(print('->', STEPS))
if PREVIEW:
    for _, l in layers:
        a = l[:, :, 3:4] / 255; chk = (l[:, :, :3] * a + chk * (1 - a)).astype(np.uint8)
    cv2.imencode('.png', chk[:, :, ::-1])[1].tofile(f'{ROOT}/_work/prev_{pg}.png')
    sys.exit(print('->', f'{ROOT}/_work/prev_{pg}.png'))
# Capishot finds fonts in $XDG_DATA_HOME/fonts (flat copy of the font file inside WSL)
psd, png = wsl(f'{OUT}/{pg}.psd'), wsl(f'{OUT}/{pg}.png')
ffs = {wsl(local(it.get('font', cfg['font']))) for it in cfg['items'] + cfg.get('free_items', [])}
sh = ' && '.join([
    'export XDG_DATA_HOME=$HOME/xdg', 'mkdir -p $XDG_DATA_HOME/fonts', *[f'cp -u {shlex.quote(ff)} $XDG_DATA_HOME/fonts/' for ff in sorted(ffs)],
    shlex.join([CLI, 'run', wsl(f'{ROOT}/{SRC}/{ch}/{pg}.webp'), *cmds, '--out', psd]) + f' >/tmp/capishot_run_{pg}.log',
    shlex.join([CLI, 'compile', psd, '--out', png]) + ' --fonts $XDG_DATA_HOME/fonts',
    shlex.join([CLI, 'info', psd, '--compact']) + " | grep -o '\"warnings\":\\[[^]]*\\]'"])
with open(f'{ROOT}/_work/capishot_{pg}.sh', 'w', encoding='utf-8', newline='\n') as f:
    f.write(sh + '\n')
# Windows runs the Linux build of Capishot through WSL; elsewhere it runs here.
run = ['bash', f'{ROOT}/_work/capishot_{pg}.sh'] if os.name != 'nt' else ['wsl.exe', '-d', 'Ubuntu', '--', 'bash', wsl(f'{ROOT}/_work/capishot_{pg}.sh')]
r = subprocess.run(run,
                   capture_output=True, text=True, encoding='utf-8')
print(r.stdout.strip(), r.stderr.strip())
if r.returncode: sys.exit(f'capishot failed ({r.returncode}), see _work/capishot_{pg}.sh')
for _, l in layers:
    a = l[:, :, 3:4] / 255; chk = (l[:, :, :3] * a + chk * (1 - a)).astype(np.uint8)
cv2.imencode('.png', chk[:, :, ::-1])[1].tofile(f'{ROOT}/_work/type_check_{pg}.png')
print('->', f'{OUT}/{pg}.psd', f'{OUT}/{pg}.png')
