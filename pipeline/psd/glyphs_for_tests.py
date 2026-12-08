"""Text drawn the same under any OpenCV, for the tests whose numbers depend on the letters' shapes: cv2.putText's glyphs
changed between 4.10 (production's image) and 5.0 (this machine's). They come from glyphs_for_tests.npz, as OpenCV 5
drew them; `GLYPHS_RECORD=1 python3 -m unittest test_x` on OpenCV 5 adds a new text there. Not for production code."""
import atexit, os
import cv2, numpy as np

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'glyphs_for_tests.npz')
_saved = dict(np.load(PATH)) if os.path.exists(PATH) else {}
RECORD = bool(os.environ.get('GLYPHS_RECORD'))


def _save():
    np.savez_compressed(PATH, **_saved)


if RECORD:
    if not cv2.__version__.startswith('5.'):
        raise SystemExit('glyphs_for_tests: record on OpenCV 5, or every test\'s numbers move')
    atexit.register(_save)


def _key(text, scale, thick):
    return f'{text}|{float(scale):g}|{int(thick)}'


def put_text(img, text, org, scale, color, thick):
    """cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick), drawn from the saved glyphs."""
    k = _key(text, scale, thick)
    if k not in _saved:
        if not RECORD:
            raise KeyError(f'{k} is not in glyphs_for_tests.npz: GLYPHS_RECORD=1 on OpenCV 5')
        side = int(40 * scale * (len(text) + 2)) + 2 * int(thick) + 40
        m = np.zeros((side, side), np.uint8)
        cv2.putText(m, text, (side // 4, side // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thick)
        ys, xs = np.nonzero(m)
        _saved[k] = np.array([ys.min() - side // 2, xs.min() - side // 4], np.int32)
        _saved[k + '#'] = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    dy, dx = (int(v) for v in _saved[k])
    g = _saved[k + '#'].astype(np.float32) / 255
    y, x = org[1] + dy, org[0] + dx
    y0, x0, y1, x1 = max(0, y), max(0, x), min(img.shape[0], y + g.shape[0]), min(img.shape[1], x + g.shape[1])
    if y1 > y0 and x1 > x0:
        cov = g[y0 - y:y1 - y, x0 - x:x1 - x]
        part = img[y0:y1, x0:x1]
        col = np.array(color if isinstance(color, (tuple, list)) else (color,) * (part.ndim == 3 and part.shape[2] or 1), np.float32)
        if part.ndim == 2:
            part[:] = (part * (1 - cov) + col[0] * cov + 0.5).astype(part.dtype)
        else:
            part[:] = (part * (1 - cov[..., None]) + col * cov[..., None] + 0.5).astype(part.dtype)
    return img
