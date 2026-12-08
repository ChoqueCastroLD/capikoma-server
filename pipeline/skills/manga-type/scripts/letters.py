"""The original lettering of a block, measured on the raw: what typeset.py sizes a translation from."""
import cv2
import numpy as np


def measure_box(raw, box):
    """The lettering inside `box` (raw px) alone: ink = pixels far from the box's colour, minus marks touching the box's
    edge (balloon outline, art). -> (stroke colour, None or dict cx, cy, w, cap, pitch, lines)."""
    x0, y0, x1, y1 = box
    c = raw[y0:y1, x0:x1].astype(np.float32)
    if c.size == 0:
        return (0, 0, 0), None
    dist = np.linalg.norm(c - np.median(c.reshape(-1, 3), 0), axis=2); core = np.percentile(dist, 97)
    col = tuple(int(v) for v in np.median(c[dist >= core], 0)[::-1])
    m = (dist >= core / 2).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = [i for i in range(1, n) if st[i, 4] >= 3 and st[i, 0] > 0 and st[i, 1] > 0
            and st[i, 0] + st[i, 2] < m.shape[1] and st[i, 1] + st[i, 3] < m.shape[0]]
    return _block(c, lab, keep, col, x0, y0, 0, m.shape[0])


def measure_window(raw, box):
    """The same with the marks the box cuts: ink looked for in a window around the box, a mark counting when its
    middle is inside the box; marks reaching the window's edge or enclosing the whole box (a frame, an outline) are
    left out. Line heights on the box's own rows."""
    H, W = raw.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return (0, 0, 0), None
    pad = int(min(60, max(4, 0.35 * min(x1 - x0, y1 - y0))))
    wx0, wy0, wx1, wy1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    c = raw[wy0:wy1, wx0:wx1].astype(np.float32)
    inb = np.zeros(c.shape[:2], bool)
    inb[y0 - wy0:y1 - wy0, x0 - wx0:x1 - wx0] = True
    dist = np.linalg.norm(c - np.median(c[inb], 0), axis=2)
    core = np.percentile(dist[inb], 97)
    col = tuple(int(v) for v in np.median(c[inb & (dist >= core)], 0)[::-1])
    m = (dist >= core / 2).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    hh, ww = m.shape
    keep = []
    for i in range(1, n):
        bx, by, bw, bh, area = st[i]
        if area < 3:
            continue
        if (bx == 0 and wx0 > 0) or (by == 0 and wy0 > 0) or (bx + bw == ww and wx1 < W) or (by + bh == hh and wy1 < H):
            continue
        if bw >= 0.8 * (x1 - x0) and bh >= 0.8 * (y1 - y0):
            continue
        cx, cy = cen[i]
        if inb[min(hh - 1, int(cy)), min(ww - 1, int(cx))]:
            keep.append(i)
    return _block(c, lab, keep, col, wx0, wy0, y0 - wy0, y1 - wy0)


def _block(c, lab, keep, col, ox, oy, r0, r1):
    if not keep:
        return col, None
    ink = np.isin(lab, keep)
    ys, xs = np.nonzero(ink)
    # colour = inside of the strokes (eroded ink): the farthest-from-bubble pixels alone read too dark (navy -> black)
    inner = cv2.erode(ink.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    if inner.sum() >= 20:
        col = tuple(int(v) for v in np.median(c[inner], 0)[::-1])
    rows = np.flatnonzero(np.diff(np.r_[0, ink[r0:r1].any(1).astype(np.int8), 0]))
    runs = [(a, b) for a, b in zip(rows[::2], rows[1::2]) if b - a >= 4]
    if not runs:
        return col, None
    cap = float(np.median([b - a for a, b in runs]))
    pitch = float(np.median(np.diff([a for a, _ in runs]))) if len(runs) > 1 else cap * 1.45
    return col, dict(cx=ox + (xs.min() + xs.max() + 1) / 2, cy=oy + (ys.min() + ys.max() + 1) / 2,
                     w=xs.max() - xs.min() + 1, cap=cap, pitch=pitch, lines=len(runs))


def measure(raw, box):
    """The original lettering of a block -> (colour, None or dict cx, cy, w, cap, pitch, lines), raw px.

    Measured on the box alone, marks touching its edge are dropped as outline or art; but the AI's box is often tight
    and cuts the letters themselves, and a tight "I..." is then sized from its dots. When the box alone finds nothing
    or far less than the window around it, the window's measure is used."""
    col, org = measure_box(raw, [int(v) for v in box])
    wcol, w = measure_window(raw, box)
    # (not when the window merges the box's lines into fewer: a tall piece of the drawing took their rows)
    if w is not None and (org is None or (org['cap'] < 0.6 * w['cap'] and w['lines'] >= org['lines'])):
        return wcol, w
    return col, org


def harmonize(orgs, in_balloon, low=0.7, high=1.6):
    """One page's balloon texts share a letter size: a block measured far smaller than the page's usual balloon
    lettering (a short "I...", a stray mark) or far bigger (a see-through balloon over a sign: the sign's big letters
    measured instead of its own) takes the usual size. Free texts (titles, notes, signs) keep theirs.
    `orgs` = measure()'s dicts (or None), changed in place; at least three measured balloon blocks are needed."""
    caps = sorted(o['cap'] for o, b in zip(orgs, in_balloon) if o and b)
    if len(caps) < 3:
        return orgs
    usual = caps[len(caps) // 2]
    for o, b in zip(orgs, in_balloon):
        if o and b and not (low * usual <= o['cap'] <= high * usual):
            k = usual / o['cap']
            o['cap'] = usual
            o['pitch'] = o['pitch'] * k if o['lines'] > 1 else usual * 1.45
    return orgs
