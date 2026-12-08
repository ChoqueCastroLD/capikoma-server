"""Page cleaner, eye-picked shape masks.  <ch> = '<vol>/<chapter>' e.g. vol1/c001;  root = $MANGA_ROOT or D:/biblioteca/sbr2
  pg.py grid  <ch> <page> [x0 y0 x1 y1 zoom]  -> <root>/_work/grid.png  (coordinate grid, optional zoomed region)
  pg.py gridc <ch> <page> [...]               -> same, over the last clean result
  pg.py run   <ch> <page>                     -> <root>/cleans/<ch>/<page>.webp + _work/check.png (shape outlines) + _work/clean.png
Raw: <root>/raw/<ch>/<page>.jpg.  Shapes: <root>/boxes/<ch>/<page>.json  {"label": [shape, ...]}  page px, picked by eye.
  shape: [x0,y0,x1,y1] rect | [cx,cy,r] circle | [xa,ya,xb,yb,r] thick line
  label 'bubble ...': only glyph pixels inside the shapes change (diffusion fill from the bubble around them)
  label 'key X,Y[;X,Y]|auto|hN|white G ...': LaMa on the SFX colour sampled at X,Y inside the shapes, grown G px for the outline
  label 'bubbleo ...': same, for outlined text (both dark and bright strokes removed)
  label 'red ...': red letters (even glued to the outline): R - max(G,B) > 18 + antialias, outline never touched, bubble fill
  label 'flat ...': outlined text on a flat-colour bubble: pixels far from the dominant colour are text, same fill
  label 'paper ...': text on plain paper: glyphs + halo set to the paper colour, strokes crossing the shapes kept
  label 'rim ...': text with a white rim over art: rim + enclosed letters -> LaMa at 0.5x ('rimf': full res, 'rims': smooth fill, 'rimq': ~600 px high, big blocks on big pages)
  label 'thick ...': bold rimmed lettering over art: thick dark strokes + rim width -> LaMa
  label 'glyph ...': LaMa on glyph pixels (darker/brighter than surroundings) inside the shapes, +3 px
  other labels: LaMa on the whole shapes.  '_again': shapes inpainted a second time.  '_white': shapes set to paper white (last).  '_ink': shapes painted black (after _white).
Inpaint: LaMa manga ONNX, native 512 tiles, mask grown 3 px, feathered composite.
"""
import sys, os, json, time, warnings, cv2, numpy as np

ROOT = os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2')
RAW, CLEAN, BOXES = f'{ROOT}/raw', f'{ROOT}/cleans', f'{ROOT}/boxes'
WORK = f'{ROOT}/_work'; os.makedirs(WORK, exist_ok=True)
jp = lambda p: p if os.path.exists(p) else p[:-4] + '.png'  # raws may be .jpg (sbr2) or lossless .png
rd = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
cmd, ch, pg = sys.argv[1:4]
img = rd(jp(f'{RAW}/{ch}/{pg}.jpg')); H, W = img.shape[:2]
T = 512


def grid(im, x0=0, y0=0, z=1):
    g = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST) if z != 1 else im.copy()
    ov = g.copy()
    for v in range((x0 // 20 + 1) * 20, x0 + im.shape[1], 20):
        cv2.line(ov, ((v - x0) * z, 0), ((v - x0) * z, g.shape[0]), (0, 255, 255) if v % 100 == 0 else (255, 0, 255), 1)
    for v in range((y0 // 20 + 1) * 20, y0 + im.shape[0], 20):
        cv2.line(ov, (0, (v - y0) * z), (g.shape[1], (v - y0) * z), (0, 255, 255) if v % 100 == 0 else (255, 0, 255), 1)
    g = cv2.addWeighted(ov, 0.45, g, 0.55, 0)
    for x in range((x0 // 100 + (x0 % 100 > 0)) * 100, x0 + im.shape[1], 100):
        for y in range((y0 // 100 + (y0 % 100 > 0)) * 100, y0 + im.shape[0], 100):
            p = ((x - x0) * z + 2, (y - y0) * z + 11)
            cv2.putText(g, f'{x},{y}', p, cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 3)
            cv2.putText(g, f'{x},{y}', p, cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 255, 0), 1)
    return g


if cmd == 'gridc':  # grid over last clean result
    img = rd(os.path.join(WORK, 'clean.png')); cmd = 'grid'
if cmd == 'grid':
    if len(sys.argv) > 4:
        x0, y0, x1, y1, z = map(int, sys.argv[4:9])
        out = grid(img[y0:y1, x0:x1], x0, y0, z)
    else:
        out = grid(img)
    cv2.imencode('.png', out)[1].tofile(os.path.join(WORK, 'grid.png'))
    print('grid', W, 'x', H)
    sys.exit()

import onnxruntime as ort
so = ort.SessionOptions(); so.intra_op_num_threads = os.cpu_count()
_dev = os.environ.get('MANGA_DEVICE', 'cpu').lower()
_prov = (['CUDAExecutionProvider', 'CPUExecutionProvider']
         if _dev == 'gpu' else ['CPUExecutionProvider'])
try:
    lama = ort.InferenceSession('D:/biblioteca/_ai/lama/lama-manga.onnx', so, providers=_prov)
except Exception as _e:
    print(f'LaMa GPU no disponible ({_e}); usando CPU', flush=True)
    lama = ort.InferenceSession('D:/biblioteca/_ai/lama/lama-manga.onnx', so, providers=['CPUExecutionProvider'])
print('LaMa provider:', lama.get_providers()[0], flush=True)


def tile(src, m, x, y):
    c, cm = src[y:y + T, x:x + T], m[y:y + T, x:x + T]; ch_, cw = cm.shape
    ci = np.zeros((T, T, 3), np.uint8); ci[:ch_, :cw] = c
    mi = np.zeros((T, T), np.uint8); mi[:ch_, :cw] = cm
    o = lama.run(None, {'image': ci[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255,
                        'mask': (mi > 0).astype(np.float32)[None, None]})[0][0].transpose(1, 2, 0)
    return np.clip(o if o.max() > 2 else o * 255, 0, 255)[:, :, ::-1][:ch_, :cw]


def ramp(n, lo, hi, f=128):
    r = np.ones(n, np.float32); a = np.minimum(np.arange(n) + 1, f) / f
    if lo: r = np.minimum(r, a)
    if hi: r = np.minimum(r, a[::-1])
    return r


def starts(a, b, n):
    # tile origins covering [a,b) with context; one centred tile if it fits
    if b - a <= T - 128:
        return [max(0, min(n - T, (a + b) // 2 - T // 2))]
    s, e = max(0, a - 64), min(n, b + 64)
    out = list(range(s, max(s, e - T) + 1, T // 2))
    if out[-1] + T < e: out.append(e - T)
    return sorted({max(0, min(n - T, v)) for v in out})


def inpaint(im, m, box, alpha=None):
    # LaMa over mask m (tiles around box); composite with alpha (feathered edge) or hard on mask
    x0, y0, x1, y1 = box
    src = im.copy(); ih, iw = im.shape[:2]
    acc = np.zeros((ih, iw, 3), np.float32); ws = np.zeros((ih, iw), np.float32)
    for y in starts(y0, y1, ih):
        for x in starts(x0, x1, iw):
            if not m[y:y + T, x:x + T].any(): continue
            o = tile(src, m, x, y); th, tw = o.shape[:2]
            wt = np.outer(ramp(th, y > 0, y + th < ih), ramp(tw, x > 0, x + tw < iw))
            acc[y:y + th, x:x + tw] += o * wt[..., None]; ws[y:y + th, x:x + tw] += wt
    a = (m > 0).astype(np.float32) if alpha is None else alpha
    sel = (a > 0) & (ws > 0)
    res = acc[sel] / ws[sel][:, None]
    im[sel] = np.clip(a[sel][:, None] * res + (1 - a[sel][:, None]) * im[sel], 0, 255).astype(np.uint8)


def inpaint_prog(im, m, band=24):
    # progressive LaMa (deathnote p009 caption over monitors): big holes are filled ring by ring from the outside in;
    # each pass re-runs LaMa on what is still empty and keeps only the outer band, so structure (beams, frames) carries
    # inward instead of one grey smear. Tiles inside a pass also see the tiles filled before them.
    d = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 5)
    rem = (m > 0).astype(np.uint8); k = 1
    while rem.any():
        res = im.copy(); mm = rem.copy(); ys, xs = np.nonzero(mm)
        for y in starts(ys.min(), ys.max() + 1, im.shape[0]):
            for x in starts(xs.min(), xs.max() + 1, im.shape[1]):
                cm = mm[y:y + T, x:x + T]
                if not cm.any(): continue
                o = tile(res, mm, x, y); sel = cm > 0
                res[y:y + T, x:x + T][sel] = o[sel].astype(np.uint8); cm[sel] = 0
        ring = (rem > 0) & (d <= k * band); im[ring] = res[ring]; rem[ring] = 0; k += 1


def inpaint_half(im, m, s=.5):
    # LaMa at 0.5x (big holes over art: the hole is small for the model, so it continues lines/gradients instead of
    # inventing noise); upscaled result composited only on the mask, feathered
    sm = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ms = cv2.dilate((cv2.resize(m, (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8), ell(1))
    n, lab = cv2.connectedComponents(cv2.dilate(ms, np.ones((49, 49), np.uint8)))
    for i in range(1, n):
        cm = np.where(lab == i, ms, 0).astype(np.uint8); ys, xs = np.nonzero(cm)
        inpaint(sm, cm, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    up = cv2.resize(sm, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    a = np.maximum(cv2.GaussianBlur((m > 0).astype(np.float32), (0, 0), 1.2), (m > 0))[..., None]
    sel = cv2.dilate(m, ell(4)) > 0
    im[sel] = np.clip(a[sel] * up[sel] + (1 - a[sel]) * im[sel], 0, 255).astype(np.uint8)


def screen_fit(raw, m, fit=None):
    # the page's halftone around mask m: 1-2 frequencies (cycles/px) + phase + amplitude, fitted on the raw's mid-grey
    # pixels around the mask (or only inside the raw sample box 'fit')
    ys, xs = np.nonzero(m); pad = 80
    bx0, by0, bx1, by1 = max(0, xs.min() - pad), max(0, ys.min() - pad), min(W, xs.max() + pad + 1), min(H, ys.max() + pad + 1)
    if fit: bx0, by0, bx1, by1 = min(bx0, fit[0]), min(by0, fit[1]), max(bx1, fit[2]), max(by1, fit[3])
    P = cv2.cvtColor(raw[by0:by1, bx0:bx1], cv2.COLOR_BGR2GRAY).astype(np.float32); M = m[by0:by1, bx0:bx1] > 0
    loc = cv2.blur(P, (9, 9))
    ok = cv2.erode(((~cv2.dilate(M.astype(np.uint8), ell(3)).astype(bool)) & (loc > 40) & (loc < 215)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if fit:  # fit the screen on this clean sample of the raw only (the ring holds letters / other screens)
        ok = np.zeros_like(ok); ok[fit[1] - by0:fit[3] - by0, fit[0] - bx0:fit[2] - bx0] = True
    h, w = P.shape
    F = np.abs(np.fft.fft2(np.where(ok, P - loc, 0) * np.outer(np.hanning(h), np.hanning(w))))
    fy = np.fft.fftfreq(h)[:, None]; fx = np.fft.fftfreq(w)[None, :]; fr = np.hypot(fx, fy); ang = np.arctan2(fy, fx)
    F[(fr < 1 / 14) | (fr > 1 / 2.5) | np.broadcast_to(fy < 0, F.shape)] = 0
    pk = []
    for _ in range(2):
        i = np.unravel_index(F.argmax(), F.shape); pk.append((fx[0, i[1]], fy[i[0], 0], F[i]))
        F[np.broadcast_to(np.abs((ang - ang[i] + np.pi / 2) % np.pi - np.pi / 2) < np.radians(25), F.shape)] = 0
    Y, X = np.nonzero(ok); v = (P - loc)[ok]; fl = []
    for ax, ay, pw in pk:
        if pw < .35 * pk[0][2]: continue
        best = None
        for dx in np.linspace(-1.5 / w, 1.5 / w, 13):
            for dy in np.linspace(-1.5 / h, 1.5 / h, 13):
                ph = 2 * np.pi * ((ax + dx) * X + (ay + dy) * Y); a = (v * np.cos(ph)).mean() * 2; b = (v * np.sin(ph)).mean() * 2
                if best is None or a * a + b * b > best[0]: best = (a * a + b * b, ax + dx, ay + dy, np.arctan2(-b, a))
        fl.append((best[1], best[2], best[3], np.sqrt(best[0])))
    return fl, (bx0, by0, bx1, by1), M


def rescreen(im, raw, m, fit=None, nk=None):
    # re-apply the page's halftone over a smooth LaMa fill (deathnote p008: 0.5x LaMa continues girders/cloaks but
    # leaves flat grey where the raw has a 3 px screen); inside the mask the fill's grey level picks the threshold, solids stay
    fit, (bx0, by0, bx1, by1), M = screen_fit(raw, m, fit); h, w = M.shape
    if not fit or fit[0][3] < 15: return  # no screen around: leave the fill as is
    print(f'rescreen: period {1 / np.hypot(fit[0][0], fit[0][1]):.2f}px, {len(fit)} freq, amp {fit[0][3]:.0f}')
    S = 4; yy, xx = np.mgrid[0:h:1 / S, 0:w:1 / S].astype(np.float32)
    sc = -sum(am * np.cos(2 * np.pi * (ax * xx + ay * yy) + ph) for ax, ay, ph, am in fit)  # high = inked first
    q = np.quantile(sc, np.linspace(0, 1, 257))
    cb = cv2.cvtColor(im[by0:by1, bx0:bx1], cv2.COLOR_BGR2GRAY)
    g = cv2.resize(cv2.GaussianBlur(cv2.medianBlur(cb, 5).astype(np.float32), (0, 0), 1.0), (sc.shape[1], sc.shape[0]))
    ink = (sc >= np.interp(g / 255 * 256, np.arange(257), q)).astype(np.float32)
    scr = 255 * (1 - cv2.resize(ink, (w, h), interpolation=cv2.INTER_AREA))
    keep = cv2.morphologyEx(((cb < 35) | (cb > 225)).astype(np.uint8), cv2.MORPH_OPEN, ell(2)) > 0  # solids stay
    if nk is not None: keep &= ~nk[by0:by1, bx0:bx1] | (cb > 250)  # smoothhs fill: light greys are screen too
    res = np.where(keep, cb.astype(np.float32), scr)
    a = cv2.GaussianBlur(M.astype(np.float32), (0, 0), 1.5)[..., None]
    im[by0:by1, bx0:bx1] = np.clip(im[by0:by1, bx0:bx1] * (1 - a) + res[..., None] * a, 0, 255).astype(np.uint8)


# ---- shapes: [x0,y0,x1,y1] rect | [cx,cy,r] circle | [xa,ya,xb,yb,r] thick line (round caps) | [x,y,x,y,x,y,...] polygon (>= 6 values)
def shapes(items):
    m = np.zeros((H, W), np.uint8)
    for s in items:
        s = [int(v) for v in s]
        if len(s) == 4: cv2.rectangle(m, (s[0], s[1]), (s[2] - 1, s[3] - 1), 255, -1)
        elif len(s) == 3: cv2.circle(m, (s[0], s[1]), s[2], 255, -1)
        elif len(s) == 5:
            cv2.line(m, (s[0], s[1]), (s[2], s[3]), 255, 2 * s[4])
            cv2.circle(m, (s[0], s[1]), s[4], 255, -1); cv2.circle(m, (s[2], s[3]), s[4], 255, -1)
        elif len(s) >= 6: cv2.fillPoly(m, [np.array(s, np.int32).reshape(-1, 2)], 255)
    return m


def pushpull(c, known):
    # fill unknown pixels from known ones: mask-weighted pyramid down, then up filling holes; then light diffusion
    w = known.astype(np.float32); pyr = [(c * w[..., None], w)]
    while max(pyr[-1][1].shape) > 1:
        a, b = pyr[-1]; pyr.append((cv2.resize(a, (max(1, a.shape[1] // 2), max(1, a.shape[0] // 2)), interpolation=cv2.INTER_AREA),
                                     cv2.resize(b, (max(1, b.shape[1] // 2), max(1, b.shape[0] // 2)), interpolation=cv2.INTER_AREA)))
    a, b = pyr[-1]; f = np.where(b[..., None] > 0, a / np.maximum(b, 1e-6)[..., None], c[known].mean(0))
    for a, b in pyr[-2::-1]:
        up = cv2.resize(f, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_LINEAR)
        t = np.clip(b * 4, 0, 1)[..., None]
        f = t * a / np.maximum(b, 1e-6)[..., None] + (1 - t) * up
    out = np.where(known[..., None], c, f)
    for s in (12, 6, 3, 2, 1):  # harmonic-like relaxation: follows the surrounding gradient
        for _ in range(30):
            bl = cv2.GaussianBlur(out, (0, 0), s, borderType=cv2.BORDER_REPLICATE); out[~known] = bl[~known]
    return out


ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
# text pixels: darker than local background in any channel (per-channel closing removes thin strokes) -> glyph-shaped
HSV = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); GRAY = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
RG = round(8 * max(1, H / 1200))  # glyph-stroke radius: 8 px at SBR size (1200 high), scaled up for big pages (fumando 3072 -> 20)
OPEN = np.max([img[:, :, i].astype(np.int16) - cv2.morphologyEx(img[:, :, i], cv2.MORPH_OPEN, ell(RG)) for i in range(3)], 0)
CLOSE = np.max([cv2.morphologyEx(img[:, :, i], cv2.MORPH_CLOSE, ell(RG)).astype(np.int16) - img[:, :, i] for i in range(3)], 0)

DARK = (HSV[:, :, 2] < 110).astype(np.uint8)  # black outline / line art (coloured text is never this dark in V)


def outline(reg, r=6):
    # dark strokes near the shapes that also run outside them = bubble outline / art: never part of the text mask
    dk = DARK & (cv2.dilate(reg, ell(r)) > 0)
    nl, dl = cv2.connectedComponents(dk.astype(np.uint8), connectivity=8)
    cr = np.unique(dl[(dk > 0) & (reg == 0)]); cr = cr[cr > 0]
    return np.isin(dl, cr)


t0 = time.time()
B = json.load(open(f'{BOXES}/{ch}/{pg}.json', encoding='utf-8'))
SFIT = B.pop('_sfit', [None])[0]  # '_sfit': [[x0,y0,x1,y1]] clean raw screen sample for rescreen (when the ring holds hair/lines)
AGAIN = B.pop('_again', []); WHITE = B.pop('_white', []); INK = B.pop('_ink', []); BW = B.pop('_bw', [])
TONES = [(k.split()[1:], B.pop(k)) for k in list(B) if k.startswith('_tone')]  # '_tone G [sX0,Y0,X1,Y1] [tag]': flat grey G + the raw's screen
CLONES = [(k.split()[1:], B.pop(k)) for k in list(B) if k.startswith('_clone')]
SCLONES = [(k.split()[1:], B.pop(k)) for k in list(B) if k.startswith('_sclone')]  # '_sclone [yN] [tag]': screen-lattice copy
COPIES = [(k.split()[1:], B.pop(k)) for k in list(B) if k.startswith('_copy')]  # '_copy dx dy [tag]': shapes = clean pixels at (x+dx, y+dy)  # '_clone dx dy [tag]' | '_clone 0 P1@Y1 P2@Y2 [tag]'
out = img.copy()
lam = np.zeros((H, W), np.uint8); lamh = np.zeros((H, W), np.uint8); lamq = np.zeros((H, W), np.uint8); lamp = np.zeros((H, W), np.uint8); lams = np.zeros((H, W), np.uint8); lamsn = np.zeros((H, W), np.uint8)  # lamsn: rescreen light greys too
regions = np.zeros((H, W), np.uint8); bregs = np.zeros((H, W), np.uint8)  # bregs: bubble-type shapes (outline check)
for k, items in B.items():
    reg = shapes(items); regions |= reg
    if k.startswith(('bubble', 'flat', 'paper', 'red')) and not k.startswith('paperk'): bregs |= reg  # paperk = text over art
    if k.startswith('paperk'):
        # dark letters with a white rim over white + screentone (fumando p023 aside over tone swirls): only whole dark
        # components with a thick part become paper white, so tone dots stay; components crossing the shapes are kept
        r = next((int(t[1:]) for t in k.split()[1:] if t[:1] == 'r' and t[1:].isdigit()), max(2, RG // 4))  # 'paperk r3': core radius
        dk = ((GRAY < 110) & (cv2.dilate(reg, ell(2)) > 0)).astype(np.uint8)
        th = cv2.morphologyEx(dk, cv2.MORPH_OPEN, ell(r))  # thick cores (letters); tone dots vanish
        n, lb = cv2.connectedComponents(th, connectivity=8)
        cross = np.unique(lb[(th > 0) & (reg == 0)]); core = (th > 0) & ~np.isin(lb, cross[cross > 0])
        g = cv2.dilate(core.astype(np.uint8), ell(r + 1)) & dk  # back to the full stroke, not into the tone
        gw = next((int(t[1:]) for t in k.split()[1:] if t[:1] == 'g' and t[1:].isdigit()), 3)
        tm = cv2.dilate(g, ell(gw)) & reg
        out[tm > 0] = np.median(img[(reg > 0) & (GRAY > 200)], 0).astype(np.uint8)
    elif k.startswith('paper'):
        # text on flat paper (e.g. p056 author's note): glyph pixels + any non-paper halo inside the shapes become the paper
        # colour; strokes crossing the shape border (line art) are kept, as with 'bubble'
        g = ((CLOSE > 28) & (cv2.dilate(reg, ell(2)) > 0)).astype(np.uint8)
        ng, gl = cv2.connectedComponents(g, connectivity=8)
        cross = np.unique(gl[(g > 0) & (reg == 0)]); g[np.isin(gl, cross[cross > 0])] = 0
        keep = np.isin(gl, cross[cross > 0]) & (gl > 0)
        tm = cv2.dilate(g & (reg > 0), ell(3)) & (reg > 0) & ~cv2.dilate(keep.astype(np.uint8), ell(1)).astype(bool)
        if not tm.any(): continue
        col = np.median(img[(reg > 0) & (CLOSE < 6)], 0)
        tm = tm | ((reg > 0) & (np.abs(img.astype(np.int16) - col).max(2) > 3) & (cv2.dilate(tm.astype(np.uint8), ell(6)) > 0) & ~keep)
        out[tm > 0] = col.astype(np.uint8)
    elif k.startswith('bubble'):
        # bubble text: only glyph pixels (+3 px halo, clipped to the shapes) change; filled by diffusion from the untouched bubble pixels
        # polarity: text darker than the bubble -> closing residue, else opening
        # (text is the minority: dark text pulls the low tail further from the median than the high tail)
        gv = GRAY[reg > 0].astype(np.float32); p5, p50, p95 = np.percentile(gv, (5, 50, 95))
        POL = CLOSE if p50 - p5 >= p95 - p50 else OPEN
        if k.startswith('bubbleo'):  # outlined text (dark letters + white rim, or reverse) on a smooth background
            POL = np.maximum(CLOSE, OPEN)
        hi = np.percentile(POL[reg > 0], 99)  # thresholds relative to the text contrast (gradient bubbles have residue too)
        g = ((POL > max(28, .45 * hi)) & (cv2.dilate(reg, ell(2)) > 0)).astype(np.uint8)
        # strokes crossing the shape border are bubble outline / art, not text: keep them
        ng, gl = cv2.connectedComponents(g, connectivity=8)
        cross = np.unique(gl[(g > 0) & (reg == 0)]); g[np.isin(gl, cross[cross > 0])] = 0
        tm = cv2.dilate(g & (reg > 0), ell(3)) & (reg > 0)
        # weak halo (JPEG ringing / antialias) next to the glyphs is also replaced, so it does not tint the fill
        tm |= (cv2.dilate(tm, ell(4)) > 0) & (POL > max(10, .15 * hi)) & (reg > 0)
        # the halo/dilation must never reach the outline: drop its dark pixels plus a 2 px strip
        tm = (tm > 0) & ~(cv2.dilate(outline(reg).astype(np.uint8), ell(2)) > 0)
        if not tm.any(): continue
        IN = None
        if k.startswith('bubblex'):
            # text sticking out of the bubble onto the art: the bubble interior is the bubble-coloured area around the
            # shapes (closed over letter gaps, holes = letters fully inside filled); glyph pixels outside it go to LaMa,
            # so the art is redrawn there instead of being painted with the bubble colour
            ys, xs = np.nonzero(reg); bx0, by0 = max(0, xs.min() - 30), max(0, ys.min() - 30); bx1, by1 = min(W, xs.max() + 31), min(H, ys.max() + 31)
            sub = img[by0:by1, bx0:bx1].astype(np.int16); rg = reg[by0:by1, bx0:bx1] > 0
            col = np.median(sub[rg & (POL[by0:by1, bx0:bx1] <= max(12, .15 * hi))], 0)
            near = cv2.morphologyEx((np.abs(sub - col).max(2) < 40).astype(np.uint8), cv2.MORPH_CLOSE, ell(2))
            nl, lb = cv2.connectedComponents(near, connectivity=4)
            ids, cnt = np.unique(lb[rg & (near > 0)], return_counts=True)
            inter = (lb == ids[cnt.argmax()]).astype(np.uint8)
            ff = np.pad(inter, 1); cv2.floodFill(ff, None, (0, 0), 2); inter = (ff[1:-1, 1:-1] != 2).astype(np.uint8)
            IN = np.zeros((H, W), bool); IN[by0:by1, bx0:bx1] = cv2.erode(inter, ell(1)) > 0
            lam |= (cv2.dilate((tm & ~IN).astype(np.uint8), ell(2)) & reg) * 255
            tm &= IN
            if not tm.any(): continue
        ys, xs = np.nonzero(tm); x0, y0 = max(0, xs.min() - 14), max(0, ys.min() - 14); x1, y1 = min(W, xs.max() + 15), min(H, ys.max() + 15)
        c = out[y0:y1, x0:x1].astype(np.float32); mk = tm[y0:y1, x0:x1] > 0
        kn = ~mk & (cv2.dilate(reg, ell(8))[y0:y1, x0:x1] > 0) & (POL[y0:y1, x0:x1] <= max(12, .15 * hi))  # known = flat untouched pixels in/near the shapes
        # drop known pixels of the text's polarity (e.g. dark art intruding next to a bubble with dark text)
        cm_ = np.median(c[kn], 0); kn &= np.abs(c - cm_).max(2) < 90  # bubble-coloured only (gradients allowed)
        # keep only known pixels connected to the bubble interior (outline separates it from outside areas of similar colour)
        nl, kl = cv2.connectedComponents(kn.astype(np.uint8), connectivity=4)
        inside = np.unique(kl[kn & (reg[y0:y1, x0:x1] > 0)]); inside = inside[inside > 0]
        if len(inside): kn &= np.isin(kl, inside)
        if IN is not None: kn &= IN[y0:y1, x0:x1]
        if k.startswith('bubblep'):
            # smooth gradient bubble whose text halo is tinted (JPEG chroma bleed of coloured letters, p028 yellow):
            # fit a quadratic gradient to bubble pixels away from the text; fill the text and any pixel straying from
            # the fit (ghosts) inside the shapes, outline strip excluded; grain matched to the bubble's noise
            far = kn & ~(cv2.dilate(mk.astype(np.uint8), ell(4)) > 0)
            # model = per-row median (digital gradients are banded rows) + smoothed per-column offset
            far &= reg[y0:y1, x0:x1] > 0  # reference = bubble pixels inside the shapes only
            yi = np.arange(c.shape[0]); cnt = far.sum(1); ok_ = cnt >= 6
            med = np.array([np.median(c[y_][far[y_]], 0) if ok_[y_] else np.zeros(3) for y_ in yi], np.float32)
            rows = np.stack([np.polyval(np.polyfit(yi[ok_], med[ok_, ch_], 3, w=np.sqrt(cnt[ok_])), yi) for ch_ in range(3)], -1)
            res = np.where(far[..., None], c - rows[:, None], np.nan)
            with np.errstate(all='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore'); cols = np.nanmedian(res, 0)
            cols = np.nan_to_num(cols); cols = cv2.GaussianBlur(cols[None], (0, 0), 6)[0]
            fit = rows[:, None] + cols[None]
            sd = np.median(np.abs(c - fit)[far], 0) * 1.48; sd = np.where(sd < 2.5, 0, sd)  # robust: art/edge pixels inflate std
            ost = cv2.dilate(outline(reg).astype(np.uint8), ell(2))[y0:y1, x0:x1] > 0
            mk |= (reg[y0:y1, x0:x1] > 0) & ~ost & (np.abs(c - fit).max(2) > np.maximum(5, 3 * sd.max()))
            nz = cv2.GaussianBlur(np.random.default_rng(0).standard_normal(c.shape).astype(np.float32), (0, 0), .6)
            c = fit + nz / nz.std() * sd
        elif k.startswith('bubblec'):
            # background lit in vertical bands (colour changes along x only, p083 yellow-white-yellow behind YOU BASTARD):
            # model = per-column median of background pixels (barely smoothed, keeps a sharp band) + smoothed per-row offset
            far = kn & ~(cv2.dilate(mk.astype(np.uint8), ell(3)) > 0) & (reg[y0:y1, x0:x1] > 0)
            xi = np.arange(c.shape[1]); cnt = far.sum(0); ok_ = cnt >= 4
            med = np.array([np.median(c[:, x_][far[:, x_]], 0) if ok_[x_] else np.zeros(3) for x_ in xi], np.float32)
            cols = np.stack([np.interp(xi, xi[ok_], med[ok_, ch_]) for ch_ in range(3)], -1)
            cols = cv2.GaussianBlur(cols[None], (0, 0), 1.5)[0]
            res = np.where(far[..., None], c - cols[None], np.nan)
            with np.errstate(all='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore'); rows = np.nanmedian(res, 1)
            rows = cv2.GaussianBlur(np.nan_to_num(rows)[:, None], (0, 0), 6)[:, 0]
            fit = cols[None] + rows[:, None]
            sd = np.median(np.abs(c - fit)[far], 0) * 1.48; sd = np.where(sd < 2.5, 0, sd)  # robust: art/edge pixels inflate std
            ost = cv2.dilate(outline(reg).astype(np.uint8), ell(2))[y0:y1, x0:x1] > 0
            mk |= (reg[y0:y1, x0:x1] > 0) & ~ost & (np.abs(c - fit).max(2) > np.maximum(6, 3 * sd.max())) & (cv2.dilate(mk.astype(np.uint8), ell(5)) > 0)
            nz = cv2.GaussianBlur(np.random.default_rng(0).standard_normal(c.shape).astype(np.float32), (0, 0), .6)
            c = fit + nz / nz.std() * sd
        elif k.startswith('bubbleg'):
            # gradient bubble with dense text: filling straight from the noisy known pixels drags their JPEG noise
            # into streaks; fill from a denoised boundary (masked blur), then add grain matching the bubble's noise
            kf = kn.astype(np.float32); den = cv2.GaussianBlur(kf, (0, 0), 4)
            cs = cv2.GaussianBlur(c * kf[..., None], (0, 0), 4) / np.maximum(den, 1e-6)[..., None]
            kn2 = kn & (den > .3); f = pushpull(np.where(kn2[..., None], cs, c), kn2)
            sd = (c - cs)[kn2].std(0)
            nz = cv2.GaussianBlur(np.random.default_rng(0).standard_normal(c.shape).astype(np.float32), (0, 0), .6)
            c = f + nz / nz.std() * sd
        elif (c[kn].min(1) > 225).mean() > .97 and c[kn].std(0).max() < 6:
            c[:] = np.median(c[kn], 0)  # flat white bubble: plain white fill, nothing to regenerate
            # faint text ghosts (JPEG halo the glyph mask missed) inside the shapes go plain too; outline strip untouched
            ost = cv2.dilate(outline(reg).astype(np.uint8), ell(2))[y0:y1, x0:x1] > 0
            mk |= kn & (reg[y0:y1, x0:x1] > 0) & ~ost & (out[y0:y1, x0:x1].min(2) > 200)
        elif c[kn].std(0).max() < 6 and np.percentile(np.abs(c[kn] - np.median(c[kn], 0)).max(1), 95) < 14:
            # flat coloured bubble (peach, p040): median colour + grain like the bubble's; faint ghosts (pixels a bit
            # off the colour, letter halo) inside the shapes go too; outline strip untouched
            med = np.median(c[kn], 0); sd = c[kn].std(0)
            ost = cv2.dilate(outline(reg).astype(np.uint8), ell(2))[y0:y1, x0:x1] > 0
            dv = np.abs(c - med).max(2)
            mk |= (reg[y0:y1, x0:x1] > 0) & ~ost & (dv > 2.5 * sd.max()) & (dv < 60) & (cv2.dilate(mk.astype(np.uint8), ell(6)) > 0)
            nz = cv2.GaussianBlur(np.random.default_rng(0).standard_normal(c.shape).astype(np.float32), (0, 0), .6)
            c = med + nz / nz.std() * sd
        else:
            c = pushpull(c, kn)
        out[y0:y1, x0:x1][mk] = np.clip(c[mk], 0, 255).astype(np.uint8)
    elif k.startswith('red'):
        # red letters glued to a black outline (tiny 'HAA' bubbles, p018): picked by colour, not darkness, so the
        # outline (black / bluish black, R <= G,B) is never in the mask; antialias = non-white pixels next to the red
        i16 = img.astype(np.int16); rd_ = i16[:, :, 2] - np.maximum(i16[:, :, 0], i16[:, :, 1])
        # outline = dark non-reddish strokes that leave the shapes; dark pixels next to it stay too (keeps its width)
        dk = ((DARK > 0) & (rd_ <= 18) & (cv2.dilate(reg, ell(6)) > 0)).astype(np.uint8)
        nl, dl = cv2.connectedComponents(dk, connectivity=8)
        cr = np.unique(dl[(dk > 0) & (reg == 0)]); cr = cr[cr > 0]
        ol = np.isin(dl, cr); ol |= (cv2.dilate(ol.astype(np.uint8), ell(1)) > 0) & (DARK > 0)
        # bubble interior: the white area in the shapes, letter holes filled, bays (letters glued to the outline) closed;
        # the outline lies outside it even where the JPEG tints it red from a warm background
        wh = ((i16.min(2) > 200) & (cv2.dilate(reg, ell(6)) > 0)).astype(np.uint8)
        nl, wl = cv2.connectedComponents(wh, connectivity=4)
        # white pieces lying mostly inside the shapes (letters can split the interior; clouds outside are excluded)
        tot = np.bincount(wl.ravel(), minlength=nl); ins = np.bincount(wl[cv2.dilate(reg, ell(2)) > 0], minlength=nl)
        ids = np.nonzero((ins >= .8 * tot) & (ins >= 3))[0]; inter = np.isin(wl, ids[ids > 0]).astype(np.uint8)
        ff = np.pad(inter, 1); cv2.floodFill(ff, None, (0, 0), 2); inter = (ff[1:-1, 1:-1] != 2).astype(np.uint8)
        near = cv2.dilate(cv2.morphologyEx(inter, cv2.MORPH_CLOSE, ell(3)), ell(1)) > 0
        # red ink (strong red anywhere, weak red only inside: the tinted outline is +18..+23); inside the white interior
        # anything non-white (antialias specks, dark cores) is text too
        ol &= ~(rd_ > 24)  # strong red glued to the outline is still a letter
        core = (cv2.morphologyEx(inter, cv2.MORPH_CLOSE, ell(3)) > 0) & ~(cv2.dilate(ol.astype(np.uint8), ell(1)) > 0)
        near2 = cv2.dilate(cv2.morphologyEx(inter, cv2.MORPH_CLOSE, ell(3)), ell(2)) > 0  # warm art outside stays out
        tm = (((rd_ > 24) & near2) | (((rd_ > 18) | (dk > 0)) & near) | ((i16.min(2) < 235) & core)) & (reg > 0) & ~ol
        tm = tm.astype(np.uint8)
        tm = ((cv2.dilate(tm, ell(1)) > 0) & (reg > 0) & (i16.min(2) < 235) & ~ol & (near | ((rd_ > 24) & near2))).astype(np.uint8)
        if not tm.any(): continue
        ys, xs = np.nonzero(tm); x0, y0 = max(0, xs.min() - 14), max(0, ys.min() - 14); x1, y1 = min(W, xs.max() + 15), min(H, ys.max() + 15)
        c = out[y0:y1, x0:x1].astype(np.float32); mk = tm[y0:y1, x0:x1] > 0
        kn = ~(cv2.dilate(tm, ell(1))[y0:y1, x0:x1] > 0) & (cv2.dilate(reg, ell(4))[y0:y1, x0:x1] > 0) & (img[y0:y1, x0:x1].min(2) > 200)
        nl, kl = cv2.connectedComponents(kn.astype(np.uint8), connectivity=4)  # bubble interior only
        inside = np.unique(kl[kn & (reg[y0:y1, x0:x1] > 0)]); inside = inside[inside > 0]
        if len(inside): kn &= np.isin(kl, inside)
        if (c[kn].min(1) > 225).mean() > .97 and c[kn].std(0).max() < 6: c[:] = np.median(c[kn], 0)
        else: c = pushpull(c, kn)
        out[y0:y1, x0:x1][mk] = np.clip(c[mk], 0, 255).astype(np.uint8)
    elif k.startswith('fill'):
        # whole shape over a plain band (p089 chapter title on the black strip: outlined letters whose black insides
        # differ from the band): everything in the shape is replaced by a fill from the pixels just around it + grain
        ys, xs = np.nonzero(reg); x0, y0 = max(0, xs.min() - 14), max(0, ys.min() - 14); x1, y1 = min(W, xs.max() + 15), min(H, ys.max() + 15)
        c = out[y0:y1, x0:x1].astype(np.float32); mk = reg[y0:y1, x0:x1] > 0
        kn = (cv2.dilate(reg, ell(6))[y0:y1, x0:x1] > 0) & ~mk
        med = np.median(c[kn], 0); kn &= np.abs(c - med).max(2) < 30  # band-coloured only (no art next to it)
        sd = np.median(np.abs(c[kn] - np.median(c[kn], 0)), 0) * 1.48
        f = pushpull(c, kn); f = cv2.GaussianBlur(f, (0, 0), 3)
        nz = cv2.GaussianBlur(np.random.default_rng(0).standard_normal(c.shape).astype(np.float32), (0, 0), .6)
        c = f + nz / nz.std() * sd
        out[y0:y1, x0:x1][mk] = np.clip(c[mk], 0, 255).astype(np.uint8)
    elif k.startswith('flat'):
        # outlined text on a flat-colour bubble: every pixel far from the dominant colour in the shapes is text
        # (bubbleo fails there: the narrow gap between text and bubble outline reads as a bright stroke and links them)
        q = img[reg > 0] // 16; qi = (q[:, 0].astype(np.int32) << 8) | (q[:, 1].astype(np.int32) << 4) | q[:, 2]
        col = np.median(img[reg > 0][qi == np.bincount(qi).argmax()], 0)
        d = np.abs(img.astype(np.int16) - col).max(2)
        g = ((d > 40) & (cv2.dilate(reg, ell(2)) > 0)).astype(np.uint8)
        ng, gl = cv2.connectedComponents(g, connectivity=8)
        cross = np.unique(gl[(g > 0) & (reg == 0)]); g[np.isin(gl, cross[cross > 0])] = 0
        tm = cv2.dilate(g & (reg > 0), ell(2)) & (reg > 0)
        # weak halo (JPEG ringing of bright outlines on a dark band, p089 title) is text too, so it neither stays as a
        # ghost nor tints the fill
        tm |= (cv2.dilate(tm, ell(4)) > 0) & (d > 12) & (reg > 0) & ~(cv2.dilate(outline(reg).astype(np.uint8), ell(2)) > 0)
        if not tm.any(): continue
        ys, xs = np.nonzero(tm); x0, y0 = max(0, xs.min() - 14), max(0, ys.min() - 14); x1, y1 = min(W, xs.max() + 15), min(H, ys.max() + 15)
        c = out[y0:y1, x0:x1].astype(np.float32); mk = tm[y0:y1, x0:x1] > 0
        kn = ~mk & (cv2.dilate(reg, ell(8))[y0:y1, x0:x1] > 0) & (d[y0:y1, x0:x1] < 12)
        nl, kl = cv2.connectedComponents(kn.astype(np.uint8), connectivity=4)
        inside = np.unique(kl[kn & (reg[y0:y1, x0:x1] > 0)]); inside = inside[inside > 0]
        if len(inside): kn &= np.isin(kl, inside)
        c = pushpull(c, kn)
        out[y0:y1, x0:x1][mk] = np.clip(c[mk], 0, 255).astype(np.uint8)
    elif k.startswith('brights'):
        # 'brights T G': white letters over a halftone (deathnote p012 "NATIONAL POLICE AGENCY" sign over a dot gradient):
        # letters = pixels whose whole 3x3 neighbourhood is brighter than T (the screen always puts a dot in reach, even
        # hairlines/serifs pass), components > 25 px, grown G px; 0.5x LaMa continues the gradient, then the raw's dot
        # screen is re-applied (as rimohs). Keep straight art lines (panel dividers) out of the shapes.
        _, t_, g_ = k.split()[:3]
        bm = ((cv2.erode(GRAY, np.ones((3, 3), np.uint8)) > int(t_)) & (reg > 0)).astype(np.uint8)
        n_, lb_, st_, _ = cv2.connectedComponentsWithStats(bm)
        bm = cv2.dilate(np.isin(lb_, np.nonzero(st_[:, 4] > 25 * (H / 2475) ** 2)[0][1:]).astype(np.uint8), np.ones((3, 3), np.uint8))
        bm = cv2.dilate(bm, ell(int(g_))) & reg
        if k.startswith('brightsr'):  # 'brightsr': tone ramp along y only (sign gradient): each row of each shape takes
            # the mean of the dot-averaged raw around the letters in that row (LaMa drifts lighter on dark screens)
            bl = cv2.blur(GRAY.astype(np.float32), (7, 7))
            for s_ in items:
                x0_, y0_, x1_, y1_ = [int(v) for v in s_[:4]]; sm = bm[y0_:y1_, x0_:x1_] > 0
                kn = ~(cv2.dilate(sm.astype(np.uint8), ell(4)) > 0); b_ = bl[y0_:y1_, x0_:x1_]
                rv = np.array([b_[i][kn[i]].mean() if kn[i].sum() > 3 else np.nan for i in range(len(b_))])
                ok_ = ~np.isnan(rv); rv = np.interp(np.arange(len(rv)), np.nonzero(ok_)[0], rv[ok_])
                rv = cv2.GaussianBlur(rv.reshape(-1, 1).astype(np.float32), (1, 0), 6).ravel()
                o_ = out[y0_:y1_, x0_:x1_]; o_[sm] = np.repeat(rv[:, None], x1_ - x0_, 1)[sm][:, None].astype(np.uint8)
        else: lamh |= bm * 255
        lams |= cv2.dilate(bm, ell(2)) * 255
    elif k.startswith('key'):
        # 'key X,Y[;X,Y] G name': SFX fill colour(s) sampled at points; mask = that colour inside shapes, grown G px (outline)
        _, pts, g = k.split()[:3]
        km = np.zeros((H, W), bool)
        hk = pts == 'auto' or pts[0] == 'h' or pts == 'white'
        if pts == 'white':  # white letter fill (outline covered by the grow)
            km = (HSV[:, :, 1] < 45) & (HSV[:, :, 2] > 205)
        elif hk:  # hue key: 'auto' = dominant saturated hue inside the shapes (+-12), 'hN' = OpenCV hue N (+-8)
            if pts == 'auto':
                hs = HSV[reg > 0]; sat = (hs[:, 1] > 110) & (hs[:, 2] > 110)
                hue, tol = np.bincount(hs[sat, 0] // 6, minlength=30).argmax() * 6 + 3, 12
            else:
                hue, tol = int(pts[1:]), 8
            d = np.abs(HSV[:, :, 0].astype(np.int16) - hue); d = np.minimum(d, 180 - d)
            km = (d < tol) & (HSV[:, :, 1] > 110) & (HSV[:, :, 2] > 90)
        for p in ([] if hk else pts.split(';')):
            px, py = map(int, p.split(','))
            col = np.median(img[py - 2:py + 3, px - 2:px + 3].reshape(-1, 3), 0)
            km |= np.abs(img.astype(np.int16) - col).max(2) < 60
        km = cv2.morphologyEx((km & (reg > 0)).astype(np.uint8), cv2.MORPH_OPEN, ell(1))
        lam |= (cv2.dilate(km, ell(int(g))) & reg) * 255
    elif k.startswith('rim'):
        # text with a white rim over art (p016 narration): white rim pixels, closed so the dark letter cores they enclose
        # are included, +2 px -> LaMa; line art outside the rim stays (plain 'lama' boxes redraw the whole rect)
        wt = ((img.min(2) > 232) & (cv2.dilate(reg, ell(2)) > 0)).astype(np.uint8)
        if k.startswith('rimo'):
            # 'rimo': rim over halftone (deathnote p007): the white gaps between screen dots pass the white test, so open
            # them away first; then a wider close + bigger hole fill so the thick letter strokes inside the rim are taken
            wt = cv2.morphologyEx(wt, cv2.MORPH_OPEN, ell(3))
            wt = cv2.morphologyEx(wt, cv2.MORPH_CLOSE, ell(max(4, RG * 3 // 4)))
            hl = cv2.connectedComponentsWithStats(1 - wt, connectivity=4)
            wt[np.isin(hl[1], np.nonzero(hl[2][:, 4] < 3000 * (H / 2475) ** 2)[0])] = 1
        else:
            wt = cv2.morphologyEx(wt, cv2.MORPH_CLOSE, ell(4))
            hl = cv2.connectedComponentsWithStats(1 - wt, connectivity=4)  # small holes (letter counters, dots) belong to the text
            wt[np.isin(hl[1], np.nonzero(hl[2][:, 4] < 150)[0])] = 1
        tm = cv2.dilate(wt, ell(2)) & reg
        if not k.startswith('rims'):
            if k.startswith('rimoh'):  # 'rimoh': same mask, 0.5x LaMa; 'rimohs': + the raw's halftone re-applied
                lamh |= cv2.dilate(tm, ell(2)) * 255
                if k.startswith('rimohs'): lams |= cv2.dilate(tm, ell(2)) * 255
            elif k.startswith('rimop'): lamp |= cv2.dilate(tm, ell(3)) * 255  # 'rimop': same mask, progressive LaMa
            elif k.startswith(('rimf', 'rimo')): lam |= tm * 255  # full-res LaMa: small text over fine texture (half res blurs it)
            elif k.startswith('rimq'): lamq |= cv2.dilate(tm, ell(2)) * 255  # big blocks on big pages: LaMa at SBR scale
            else: lamh |= cv2.dilate(tm, ell(2)) * 255
            continue
        # 'rims': smooth fill from the surroundings instead (big blocks over soft background, where LaMa invents noise)
        if not tm.any(): continue
        ys, xs = np.nonzero(tm); x0, y0 = max(0, xs.min() - 14), max(0, ys.min() - 14); x1, y1 = min(W, xs.max() + 15), min(H, ys.max() + 15)
        c = out[y0:y1, x0:x1].astype(np.float32); mk = tm[y0:y1, x0:x1] > 0
        kn = ~(cv2.dilate(tm, ell(2))[y0:y1, x0:x1] > 0) & (CLOSE[y0:y1, x0:x1] < 20) & (OPEN[y0:y1, x0:x1] < 20)
        c = pushpull(c, kn)
        out[y0:y1, x0:x1][mk] = np.clip(c[mk], 0, 255).astype(np.uint8)
    elif k.startswith('thick'):
        # bold rimmed lettering over art with white areas (fumando p016, where 'rim' also grabs the white background):
        # dark strokes thicker than the line art (survive an opening) grown by the rim width -> LaMa at full res
        r = next((int(t[1:]) for t in k.split()[1:] if t[:1] == 'r' and t[1:].isdigit()), max(2, RG // 4))  # 'thick r3': core radius
        dk = ((GRAY < 110) & (cv2.dilate(reg, ell(2)) > 0)).astype(np.uint8)
        th = cv2.morphologyEx(dk, cv2.MORPH_OPEN, ell(r)) & reg
        gw = next((int(t[1:]) for t in k.split()[1:] if t[:1] == 'g' and t[1:].isdigit()), RG // 2 + 4)  # 'thick g10': rim width
        tm = cv2.dilate(th, ell(gw)) & reg
        if k.startswith('thickh'): lamh |= tm * 255  # 0.5x LaMa: continues long strands (hair) better
        else: lam |= tm * 255
    elif k.startswith('glyph'):
        # text over textured art: glyph pixels (darker or brighter than surroundings) +3 px -> LaMa
        gm = (cv2.dilate(((np.maximum(CLOSE, OPEN) > 28) & (reg > 0)).astype(np.uint8), ell(3)) & reg) * 255
        if k.startswith('glyphb'):
            # 'glyphb': only big dark components (rimmed letters over a window grid / city: deathnote p010, where the
            # contrast test takes every window too). The rim keeps letters apart from the art, so area alone separates.
            dk_ = ((GRAY < 120) & (cv2.dilate(reg, ell(2)) > 0)).astype(np.uint8)
            n_, lb_, st_, _ = cv2.connectedComponentsWithStats(dk_)
            sc_ = H / 2475  # letters: area > aN (400), box < 90 px (long hatching bars / frames are not letters)
            ar_ = next((int(t[1:]) for t in k.split()[1:] if t[:1] == 'a' and t[1:].isdigit()), 400)
            ok_ = (st_[:, 4] > ar_ * sc_ ** 2) & (st_[:, 2] < 90 * sc_) & (st_[:, 3] < 90 * sc_)
            rr_ = next((int(t[1:]) for t in k.split()[1:] if t[:1] == 'r' and t[1:].isdigit()), 0)
            if rr_:  # 'rN': the component must hold a stroke core of radius N (bold letters vs thin kana/kanji, p011)
                ok_ &= np.bincount(lb_[cv2.morphologyEx(dk_, cv2.MORPH_OPEN, ell(rr_)) > 0], minlength=n_) > 0
            big = np.isin(lb_, np.nonzero(ok_)[0][1:])
            gw = next((int(t[1:]) for t in k.split()[1:] if t[:1] == 'g' and t[1:].isdigit()), 3)  # 'glyphb g9': + rim width
            gm = (cv2.dilate(big.astype(np.uint8), ell(gw)) & cv2.dilate(reg, ell(gw))) * 255
        if k.startswith(('glyphp', 'glyphbp')): lamp |= gm  # 'glyphp': progressive LaMa (big letters over detailed city/buildings)
        else: lam |= gm
    elif k.startswith('smoothhs'):  # 'smoothhs': whole shape -> smooth tone from the dot-averaged surroundings (normalized
        # gaussian, sigma 12/30/80 px), then the raw's screen re-applied: rimmed text over a plain radial/linear gradient
        # (deathnote p024 "AND HE WATCHED US..." over the dark vignette), where LaMa leaves white rim ghosts
        wh = cv2.morphologyEx((GRAY > 235).astype(np.uint8), cv2.MORPH_OPEN, ell(2))  # solid white = the letters' rim
        n_, lb_ = cv2.connectedComponents(wh); tch = np.unique(lb_[(cv2.dilate(reg, ell(3)) > 0) & (wh > 0)])
        if 'n' not in k.split()[1:]:  # 'smoothhs n': no rim growth (light screen with white areas: p031 HEH!)
            reg = reg | (cv2.dilate(np.isin(lb_, tch[tch > 0]).astype(np.uint8), ell(2)) * 255)  # + rim sticking out of the boxes
        kn = (cv2.dilate(reg, ell(4)) == 0).astype(np.float32); f_ = out.astype(np.float32); acc = None
        for sg in (80, 30, 12):  # coarse -> fine; a finer estimate wins where it has enough known pixels nearby
            den = cv2.GaussianBlur(kn, (0, 0), sg)[..., None]; est = cv2.GaussianBlur(f_ * kn[..., None], (0, 0), sg) / np.maximum(den, 1e-6)
            w_ = np.clip(den * 4, 0, 1); acc = est if acc is None else w_ * est + (1 - w_) * acc
        m_ = reg > 0; out[m_] = np.clip(acc[m_], 0, 255).astype(np.uint8); lams |= reg; lamsn |= reg
    elif k.startswith('lamhs'):  # 'lamhs': whole shape -> 0.5x LaMa + the raw's screen re-applied (big rimmed text block
        # filling a toned wall, deathnote p023, where rim/glyphb masks miss letters)
        lamh |= reg; lams |= reg
    else:
        lam |= reg
# LaMa on the mask grown 3 px; feathered composite so edges blend
grow = cv2.dilate(lam, ell(3))
alpha = np.maximum(cv2.GaussianBlur((grow > 0).astype(np.float32), (0, 0), 1.5), (lam > 0).astype(np.float32)) * (grow > 0)
n, lab = (1, None) if not lam.any() else cv2.connectedComponents(cv2.dilate(grow, np.ones((97, 97), np.uint8)))
for i in range(1, n):
    cm = np.where(lab == i, grow, 0).astype(np.uint8)
    ys, xs = np.nonzero(cm)
    inpaint(out, cm, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), np.where(lab == i, alpha, 0))
if lamh.any(): inpaint_half(out, lamh)
if lamq.any(): inpaint_half(out, lamq, float(os.environ.get('RIMQ', 600 / H)))
if lamp.any(): inpaint_prog(out, lamp)
if lams.any(): rescreen(out, img, cv2.dilate(lams, ell(2)), SFIT, nk=cv2.dilate(lamsn, ell(2)) > 0)
if CLONES or os.environ.get('CLONEDBG'):
    # '_clone dx dy': repeating structure under the letters (deathnote p010 window grid): every inpainted pixel inside
    # the shapes takes the first pixel at (x + k*dx, y + k*dy), k = 1..8, that is not itself still a hole. dx/dy = the
    # pattern period. Masked-only, so any period error draws the letter silhouette: measure the period on the raw.
    # '_clone 0 P1@Y1 P2@Y2': vertical period changing linearly with y (perspective: window rows 43 px apart at the top
    # of a building, 33 px at the bottom); rows are filled one by one from the source side, so fills chain.
    hole = cv2.dilate(lam | lamh | lamq | lamp, ell(2)) > 0
    if os.environ.get('CLONEDBG'): cv2.imwrite(os.path.join(WORK, 'hole.png'), hole.astype(np.uint8) * 255)
    for tk, items in CLONES:
        todo = (shapes(items) > 0) & hole
        if '@' in tk[1]:
            (pa, ya), (pb, yb) = [tuple(map(float, t.split('@'))) for t in tk[1:3]]
            yr = np.nonzero(todo.any(1))[0]
            for y in (yr[::-1] if pa > 0 else yr):
                sy = int(round(y + pa + (pb - pa) * (y - ya) / (yb - ya)))
                if not 0 <= sy < H: continue
                xs = np.nonzero(todo[y] & ~hole[sy])[0]
                out[y, xs] = out[sy, xs]; hole[y, xs] = False
            continue
        dx, dy = int(tk[0]), int(tk[1])
        gw = next((int(t[1:]) for t in tk[2:] if t[:1] == 'g' and t[1:].isdigit()), 0)
        if gw:
            # '_clone dx dy gN': patch copy for non-periodic texture (city skyline): hole grown N px inside the shapes,
            # copied in one piece from (dx, dy) and feathered, so the seam runs through texture, not along the letters
            sm = shapes(items) > 0; pm = cv2.dilate(todo.astype(np.uint8), ell(gw)) & sm
            a = cv2.GaussianBlur(pm.astype(np.float32), (0, 0), gw / 3)
            a = np.maximum(a, todo)[..., None]; ys, xs = np.nonzero(a[..., 0] > 0)
            sy, sx = np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)
            out[ys, xs] = (a[ys, xs] * out[sy, sx] + (1 - a[ys, xs]) * out[ys, xs]).astype(np.uint8); hole[ys, xs] = False
            continue
        ys, xs = np.nonzero(todo)
        for kk in range(1, max(9, 320 // max(1, abs(dx) + abs(dy)))):  # short periods chain further
            if not len(ys): break
            sy, sx = ys + kk * dy, xs + kk * dx
            ok = (sy >= 0) & (sy < H) & (sx >= 0) & (sx < W)
            ok[ok] = ~hole[sy[ok], sx[ok]]
            out[ys[ok], xs[ok]] = out[sy[ok], sx[ok]]; hole[ys[ok], xs[ok]] = False
            ys, xs = ys[~ok], xs[~ok]
for tk, items in TONES:  # '_tone G': shapes filled with grey G (0-255), then the raw's halftone screen fitted around them
    # (hidden magazine cover under the letters, deathnote p011); 'sX0,Y0,X1,Y1' = fit the screen on that raw sample instead
    fb = next((tuple(map(int, t[1:].split(','))) for t in tk[1:] if t[:1] == 's' and t.count(',') == 3), None)
    cm = shapes(items); out[cm > 0] = int(tk[0]); rescreen(out, img, cm, fb)
for tk, items in SCLONES:
    # '_sclone [yN]': every filled pixel inside the shapes copies the nearest raw pixel that is one exact halftone-lattice
    # step away (steps t with f.t integer for both fitted screen frequencies, |ty| <= N, default 4, so a vertical tone
    # ramp keeps its level). Crisp dots in phase with the raw where rescreen's dots come out soft (dark screens, p012 sign)
    sm = shapes(items) > 0; todo = sm & (cv2.dilate(cv2.dilate(lam | lamh | lamq | lamp, ell(2)) | lams, ell(4)) > 0)  # + rescreen's blend ring
    fl, _, _ = screen_fit(img, todo.astype(np.uint8))
    if len(fl) < 2: print('sclone: no 2-frequency screen found'); continue
    ny = next((int(t[1:]) for t in tk if t[:1] == 'y' and t[1:].isdigit()), 4)
    nx = next((int(t[1:]) for t in tk if t[:1] == 'x' and t[1:].isdigit()), 240)  # 'xN': |tx| <= N (vertical streaks: copy along them)
    cand = []
    for ty in range(-ny, ny + 1):
        for tx in range(-nx, nx + 1):
            e = [abs(fx_ * tx + fy_ * ty - round(fx_ * tx + fy_ * ty)) for fx_, fy_, _, _ in fl[:2]]
            if (tx or ty) and max(e) < 0.07: cand.append((3 * abs(tx) + abs(ty) if 'v' in tk else np.hypot(tx, ty) if 'e' in tk else abs(tx) + 3 * abs(ty), tx, ty))  # 'v': prefer vertical steps, 'e': nearest
    ys, xs = np.nonzero(todo); src = img.copy()  # raw pixels only, away from the rescreen/LaMa blend ring
    bad = cv2.dilate(todo.astype(np.uint8), ell(5)) > 0
    for _, tx, ty in sorted(cand):
        if not len(ys): break
        sy, sx = ys + ty, xs + tx; ok = (sy >= 0) & (sy < H) & (sx >= 0) & (sx < W)
        ok[ok] = sm[sy[ok], sx[ok]] & ~bad[sy[ok], sx[ok]]
        out[ys[ok], xs[ok]] = src[sy[ok], sx[ok]]; ys, xs = ys[~ok], xs[~ok]
    print(f'sclone: period {1 / np.hypot(fl[0][0], fl[0][1]):.2f}px, {len(cand)} lattice steps, {len(ys)} px left')
    if os.environ.get('CLONEDBG'): print('sclone dbg', sorted(cand)[:8], fl, out[todo].mean(), img[todo].mean())
if AGAIN:
    cm = shapes(AGAIN); ys, xs = np.nonzero(cm)
    inpaint(out, cm, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
if WHITE:  # '_white': shapes set to the surrounding paper white, last (letters glued to an outline on white paper)
    cm = shapes(WHITE) > 0; ring = (cv2.dilate(cm.astype(np.uint8), ell(8)) > 0) & ~cm & (GRAY > 200)
    out[cm] = np.median(img[ring], 0).astype(np.uint8) if ring.any() else 255
for tk, items in COPIES:  # '_copy dx dy': shapes overwritten with the clean at (x+dx, y+dy), after _white (redraw a hidden
    # repeated element from an identical visible one: forum post header under the narration, deathnote p011)
    ys, xs = np.nonzero(shapes(items)); dx, dy = int(tk[0]), int(tk[1])
    ok = (ys + dy >= 0) & (ys + dy < H) & (xs + dx >= 0) & (xs + dx < W); src = out.copy()
    out[ys[ok], xs[ok]] = src[ys[ok] + dy, xs[ok] + dx]
if BW:  # '_bw': shapes posterized to black/white at 80 (LaMa's grey fuzz at the end of a solid bar, deathnote p011)
    cm = shapes(BW) > 0; out[cm] = np.where(cv2.GaussianBlur(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), (0, 0), 1.0)[cm] < 80, 0, 255)[:, None]
if INK:  # '_ink': thick lines/shapes painted black, very last (redraw an outline the letters hid)
    out[shapes(INK) > 0] = 0
# check: dark outline pixels of the raw (crossing the shapes) that came out light in the clean -> flag the page
OL = outline(bregs, 3)
i16_ = img.astype(np.int16); OL &= i16_[:, :, 2] - np.maximum(i16_[:, :, 0], i16_[:, :, 1]) <= 24  # strong red = ink
bad = OL & (cv2.cvtColor(out, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.int16) - HSV[:, :, 2] > 60)
if bad.sum() > 3:
    nb, bl, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(bad.astype(np.uint8), ell(3)))
    print('WARNING outline eaten at', '; '.join(f'{x},{y},{x + w},{y + h}' for x, y, w, h, a in st[1:]))
os.makedirs(f'{CLEAN}/{ch}', exist_ok=True)
cv2.imencode('.webp', out, [cv2.IMWRITE_WEBP_QUALITY, 90])[1].tofile(f'{CLEAN}/{ch}/{pg}.webp')
chk = out.copy()
cv2.drawContours(chk, cv2.findContours(regions, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 255, 0), 1)
cv2.imencode('.png', chk)[1].tofile(os.path.join(WORK, 'check.png'))
cv2.imencode('.png', out)[1].tofile(os.path.join(WORK, 'clean.png'))
print(f'{ch}/{pg}: {sum(map(len, B.values()))} shapes, {n - 1} clusters, {W}x{H}, {time.time() - t0:.0f}s')
