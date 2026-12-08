"""Optimizar: a page made as small as it can be without visible loss, the one code Exportar and the upload to Capibara
share (the server runs it; nothing here touches the page's own PNG or PSD).

Per page and format it tries what that format offers and keeps the smallest file that stays above the bar measured
against the picture it was given (PSNR >= 45 dB, as validate.py checks, and SSIM >= 0.99 on the luma), at the same size:
- webp: lossy at the lowest quality that passes, lossless, and near-lossless (the lowest bit of each channel dropped,
  then lossless: never more than 1 off; Pillow has no near_lossless of its own);
- png: the same pixels recompressed (zlib 9, gray as gray, a palette when the page has 256 colours or fewer), checked
  pixel for pixel;
- jpg: progressive, the lowest quality that passes (colour at full resolution).
A gray page (R = G = B everywhere) is saved as gray: the same pixels, a third of the data.

  optimize.py file <src> <dst> [webp|png|jpg] [--force]   one picture; prints its record (JSON), kept beside it as
                                                          <dst>.json. Made again only when the src changed (its size
                                                          and mtime in the record) or with --force.
  optimize.py chapter <plan.json>   {"format", "jobs", "pages": [{"page", "src", "dst"}]}: the pages in parallel, one
                                    JSON line per page done; what is still the src's is not made again.
"""
import concurrent.futures, io, json, math, os, sys, tempfile

import numpy as np
from PIL import Image

PSNR_MIN = 45.0
SSIM_MIN = 0.99
FORMATS = ('webp', 'png', 'jpg')


# ---- the bar

def psnr(a, b):
    """PSNR in dB over every channel; 99 when equal."""
    d = a.astype(np.float32) - b.astype(np.float32)
    mse = float(np.mean(d * d))
    return 99.0 if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def _luma(a):
    a = a.astype(np.float32)
    if a.ndim == 2:
        return a
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def _box(x, r):
    """The mean over a (2r+1)-square window, valid part only (by an integral image)."""
    s = np.pad(x, ((1, 0), (1, 0))).cumsum(0, dtype=np.float64).cumsum(1)
    k = 2 * r + 1
    return (s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]) / (k * k)


try:
    import cv2 as _cv
except ImportError:  # (numpy alone: the same numbers, 20 times slower)
    _cv = None


def _box_cv(x, r):
    """_box by OpenCV's box filter: the same valid part (a 68 MP page's SSIM: 38 s by integral images, about 2 here)."""
    k = 2 * r + 1
    return _cv.boxFilter(x, _cv.CV_64F, (k, k), normalize=True, borderType=_cv.BORDER_REFLECT)[r:-r, r:-r]


def _ssim_cv(ya, yb, r, c1, c2):
    """The mean SSIM map by OpenCV in float32 (multithreaded; within 1e-5 of the float64 one)."""
    k = (2 * r + 1, 2 * r + 1)
    x, y = ya.astype(np.float32), yb.astype(np.float32)
    f = lambda z: _cv.boxFilter(z, -1, k, normalize=True, borderType=_cv.BORDER_REFLECT)[r:-r, r:-r]  # noqa: E731
    mx, my = f(x), f(y)
    mxx, myy, mxy = _cv.multiply(mx, mx), _cv.multiply(my, my), _cv.multiply(mx, my)
    vx = _cv.subtract(f(_cv.multiply(x, x)), mxx)
    vy = _cv.subtract(f(_cv.multiply(y, y)), myy)
    cxy = _cv.subtract(f(_cv.multiply(x, y)), mxy)
    num = _cv.multiply(_cv.add(2 * mxy, c1), _cv.add(2 * cxy, c2))
    den = _cv.multiply(_cv.add(_cv.add(mxx, myy), c1), _cv.add(_cv.add(vx, vy), c2))
    s = _cv.divide(num, den)
    return float(_cv.sumElems(s)[0]), s.size


def ssim(a, b, r=3, strip=1024):
    """Mean SSIM of the luma, 7x7 uniform windows; a tall page goes in strips (a 6080 px double stays in memory)."""
    ya, yb = _luma(a), _luma(b)
    h = ya.shape[0]
    k = 2 * r + 1
    if h < k or ya.shape[1] < k:
        return 1.0 if np.array_equal(ya, yb) else 0.0
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    if _cv is not None:
        t_, n_ = _ssim_cv(ya, yb, r, c1, c2)
        return t_ / n_
    total, n = 0.0, 0
    for y0 in range(0, h - k + 1, strip):
        y1 = min(h, y0 + strip + k - 1)
        x, y = ya[y0:y1].astype(np.float64), yb[y0:y1].astype(np.float64)
        box = _box_cv if _cv is not None else _box
        mx, my = box(x, r), box(y, r)
        vx = box(x * x, r) - mx * mx
        vy = box(y * y, r) - my * my
        cxy = box(x * y, r) - mx * my
        s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
        total += float(s.sum())
        n += s.size
    return total / n


def passes(ref, got):
    """(ok, psnr, ssim) of `got` against `ref`, same shape."""
    if ref.shape != got.shape:
        return False, 0.0, 0.0
    p = psnr(ref, got)
    if p < PSNR_MIN:
        return False, p, 0.0
    s = 1.0 if p >= 99 else ssim(ref, got)
    return s >= SSIM_MIN, p, s


# ---- the picture and its candidates

def prepare(im, fmt):
    """The picture as it will be measured and saved: opaque alpha dropped, a gray page as gray, JPG with no alpha (on
    white). Never resized."""
    im.load()
    if im.mode == 'P':
        im = im.convert('RGBA' if 'transparency' in im.info else 'RGB')
    elif im.mode not in ('RGB', 'RGBA', 'L', 'LA'):
        im = im.convert('RGBA' if 'A' in im.getbands() else 'RGB')
    if im.mode in ('RGBA', 'LA') and im.getchannel('A').getextrema() == (255, 255):
        im = im.convert(im.mode[:-1])
    if fmt == 'jpg' and im.mode in ('RGBA', 'LA'):
        bg = Image.new('RGB', im.size, 'white')
        bg.paste(im.convert('RGBA'), mask=im.getchannel('A'))
        im = bg
    if im.mode in ('RGB', 'RGBA'):
        a = np.asarray(im)
        if np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2]):
            im = im.convert('L' if im.mode == 'RGB' else 'LA')
    return im


def _save(im, fmt, **kw):
    buf = io.BytesIO()
    im.save(buf, {'webp': 'WEBP', 'png': 'PNG', 'jpg': 'JPEG'}[fmt], **kw)
    return buf.getvalue()


def _decoded(data, mode):
    d = Image.open(io.BytesIO(data))
    d.load()
    if d.mode != mode:
        d = d.convert(mode)
    return np.asarray(d)


def _lowest_quality(im, ref, fmt, kw, lo=60, hi=100):
    """The smallest file at the lowest quality in [lo, hi] that passes (the bar rises with the quality): (data, q, psnr,
    ssim) or None."""
    best = None
    data = _save(im, fmt, quality=hi, **kw)
    ok, p, s = passes(ref, _decoded(data, im.mode))
    if not ok:
        return None
    best = (data, hi, p, s)
    while hi - lo > 1:
        q = (lo + hi) // 2
        data = _save(im, fmt, quality=q, **kw)
        ok, p, s = passes(ref, _decoded(data, im.mode))
        if ok:
            hi, best = q, (data, q, p, s) if len(data) <= len(best[0]) else best
        else:
            lo = q
    return best


BIG = 16_000_000  # pixels: past this the search runs on a sample of the page (a 4x page is 68 MP: 3 min a page)


def sample(im, tile=768, n=3):
    """n x n tiles from across the picture, side by side: what the quality search measures on a big page."""
    W, H = im.size
    t = min(tile, W // n, H // n)
    out = Image.new(im.mode, (t * n, t * n))
    for j in range(n):
        for i in range(n):
            x = int((W - t) * (i + 0.5) / n) if n > 1 else 0
            y = int((H - t) * (j + 0.5) / n) if n > 1 else 0
            out.paste(im.crop((x, y, x + t, y + t)), (i * t, j * t))
    return out


def candidates_big(im, fmt):
    """A big page (more than BIG pixels): the quality found on a sample, the page made once at it and measured whole,
    a few steps up if it falls short; lossless only when the sample says it is the smaller. The same bar as
    candidates, about a tenth of the time."""
    ref = np.asarray(im)
    sm = sample(im)
    sref = np.asarray(sm)
    exact = im.mode in ('RGBA', 'LA')
    kw = {'method': 4, 'exact': exact} if fmt == 'webp' else ({'progressive': True, 'optimize': True, **({'subsampling': 0} if im.mode != 'L' else {})})
    low = _lowest_quality(sm, sref, fmt, kw)
    out = []
    q = low[1] if low else 100
    # (measured whole by PSNR, and by SSIM on 16 tiles of 1024 px across it: the whole page's SSIM alone took 30 s)
    while True:
        data = _save(im, fmt, quality=q, **kw)
        got = _decoded(data, im.mode)
        p = psnr(ref, got)
        s_ = ssim(np.asarray(sample(im, 1024, 4)), np.asarray(sample(Image.fromarray(got, im.mode), 1024, 4))) if p >= PSNR_MIN else 0.0
        ok = p >= PSNR_MIN and s_ >= SSIM_MIN
        if ok or q >= 100:
            if ok or fmt == 'jpg':
                out.append((f'calidad {q}', data, p, s_))
            break
        q = min(100, q + 4)
    if fmt == 'webp':
        sl = _save(sm, 'webp', lossless=True, quality=50, method=4, exact=exact)
        if not out or (low and len(sl) < len(low[0])):
            out.append(('sin pérdida', _save(im, 'webp', lossless=True, quality=50, method=4, exact=exact), 99.0, 1.0))
    return out


def candidates(im, fmt):
    """Every way tried: [(how, data, psnr, ssim)], each already measured and above the bar."""
    if fmt in ('webp', 'jpg') and im.size[0] * im.size[1] > BIG:
        return candidates_big(im, fmt)
    ref = np.asarray(im)
    out = []
    if fmt == 'webp':
        # (lossy first: the quality searched at method 4, the one found made again at method 6 when that passes too;
        # lossless at effort 50: method 6 at 100 took 8 times as long for 0.3 % less)
        exact = im.mode in ('RGBA', 'LA')
        low = _lowest_quality(im, ref, 'webp', {'method': 4, 'exact': exact})
        if low:
            data = _save(im, 'webp', quality=low[1], method=6, exact=exact)
            ok, p, s = passes(ref, _decoded(data, im.mode))
            out.append((f'calidad {low[1]}', *((data, p, s) if ok and len(data) < len(low[0]) else low[0:1] + low[2:])))
        lossless = _save(im, 'webp', lossless=True, quality=50, method=4, exact=exact)
        out.append(('sin pérdida', lossless, 99.0, 1.0))
        # (near-lossless only where lossless is in reach of lossy: on a page with screentone it never is)
        if not low or len(lossless) < 2 * len(out[0][1]):
            data = _save(Image.fromarray(ref & 0xFE, im.mode), 'webp', lossless=True, quality=50, method=4, exact=exact)
            ok, p, s = passes(ref, _decoded(data, im.mode))
            if ok:
                out.append(('casi sin pérdida', data, p, s))
    elif fmt == 'png':
        out.append(('sin pérdida', _save(im, 'png', optimize=True), 99.0, 1.0))
        if im.mode in ('RGB', 'L') and im.getcolors(256) is not None:
            pal = im.convert('P', palette=Image.Palette.ADAPTIVE, colors=256) if im.mode == 'RGB' else None
            if pal is not None and np.array_equal(np.asarray(pal.convert('RGB')), ref):
                out.append(('sin pérdida, paleta', _save(pal, 'png', optimize=True), 99.0, 1.0))
    else:
        kw = {'progressive': True, 'optimize': True}
        if im.mode != 'L':
            kw['subsampling'] = 0
        low = _lowest_quality(im, ref, 'jpg', kw)
        if low is None:
            data = _save(im, 'jpg', quality=100, **kw)
            p = psnr(ref, _decoded(data, im.mode))
            low = (data, 100, p, ssim(ref, _decoded(data, im.mode)))
        out.append((f'calidad {low[1]}', low[0], low[2], low[3]))
    return out


def optimize(im, fmt):
    """The smallest of what passes: {data, how, psnr, ssim, size}. The size is the picture's own."""
    if fmt not in FORMATS:
        raise ValueError(f'format {fmt!r}: one of {FORMATS}')
    im = prepare(im, fmt)
    how, data, p, s = min(candidates(im, fmt), key=lambda c: len(c[1]))
    return {'data': data, 'how': how, 'psnr': round(p, 2), 'ssim': round(s, 5), 'size': list(im.size)}


def record_of(dst):
    """Where `dst`'s record lives: beside it (one file per page: two jobs of one chapter never write the same)."""
    return dst + '.json'


def _write(path, data):
    """`path` written whole or not at all."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix='.part')
    with os.fdopen(fd, 'wb') as f:
        f.write(data)
    os.replace(tmp, path)


def read_record(dst):
    try:
        with open(record_of(dst), encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def fresh(rec, src, dst, fmt):
    """The record still says what `dst` is: made from this very `src` (size and mtime), in this format."""
    if not rec or not os.path.exists(dst) or rec.get('format') != fmt:
        return False
    st = os.stat(src)
    return rec.get('src_mtime_ns') == st.st_mtime_ns and rec.get('before') == st.st_size and rec.get('after') == os.path.getsize(dst)


def optimize_file(src, dst, fmt, force=False):
    """`src` optimized into `dst` and its record beside it: before, after (bytes), how, psnr, ssim, size, format and the
    src's mtime_ns that made it. Nothing is made when the record says `dst` is already this `src`'s (`kept`)."""
    rec = read_record(dst)
    if not force and fresh(rec, src, dst, fmt):
        return dict(rec, kept=True)
    st = os.stat(src)
    with Image.open(src) as im:
        r = optimize(im, fmt)
    data = r.pop('data')
    _write(dst, data)
    rec = dict(r, before=st.st_size, after=len(data), src_mtime_ns=st.st_mtime_ns, format=fmt)
    _write(record_of(dst), json.dumps(rec, ensure_ascii=False).encode())
    return rec


def _one(args):
    page, src, dst, fmt = args
    try:
        return page, optimize_file(src, dst, fmt)
    except Exception as e:  # (one bad page says so; the others go on)
        return page, {'error': f'{type(e).__name__}: {e}'}


def optimize_chapter(plan, say=print):
    """The plan's pages (`format`, `jobs`, `pages`: [{page, src, dst}]), in parallel, one line said per page; a cut
    run keeps what it made (each page's record is written as it ends). Returns {format, pages: {page: record}, before,
    after}."""
    fmt = plan.get('format', 'webp')
    want = plan['pages']
    pages = {p['page']: dict(read_record(p['dst']), kept=True) for p in want if fresh(read_record(p['dst']), p['src'], p['dst'], fmt)}
    todo = [(p['page'], p['src'], p['dst'], fmt) for p in want if p['page'] not in pages]
    done = len(pages)
    say(json.dumps({'done': done, 'total': len(want)}))
    if todo:
        with concurrent.futures.ProcessPoolExecutor(max(1, min(int(plan.get('jobs') or 4), len(todo)))) as ex:
            for page, rec in ex.map(_one, todo):
                pages[page] = rec
                done += 1
                say(json.dumps(dict({'done': done, 'total': len(want), 'page': page}, **{k: rec[k] for k in ('before', 'after', 'how', 'error') if k in rec}), ensure_ascii=False))
    ok = [r for r in pages.values() if 'error' not in r]
    return {'format': fmt, 'pages': {p['page']: pages[p['page']] for p in want}, 'before': sum(r['before'] for r in ok), 'after': sum(r['after'] for r in ok)}


def main(argv):
    if len(argv) >= 3 and argv[0] == 'file':
        fmt = argv[3] if len(argv) > 3 else 'webp'
        print(json.dumps(optimize_file(argv[1], argv[2], fmt, force='--force' in argv), ensure_ascii=False))
    elif len(argv) == 2 and argv[0] == 'chapter':
        with open(argv[1], encoding='utf-8') as f:
            plan = json.load(f)
        r = optimize_chapter(plan, say=lambda s: print(s, flush=True))
        bad = [k for k, v in r['pages'].items() if 'error' in v]
        if bad:
            sys.exit(f'no se pudo optimizar: {", ".join(bad)}')
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main(sys.argv[1:])
