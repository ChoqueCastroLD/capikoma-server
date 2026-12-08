"""Minimal layered PSD writer (8-bit RGB, raw channels): background + RGBA raster layers, unicode layer names."""
import struct, numpy as np


def _pascal(name):
    b = name.encode('latin-1', 'replace')[:255]
    s = bytes([len(b)]) + b
    return s + b'\0' * (-len(s) % 4)


def _luni(name):
    d = struct.pack('>I', len(name)) + name.encode('utf-16-be')
    d += b'\0' * (-len(d) % 4)
    return b'8BIMluni' + struct.pack('>I', len(d)) + d


def write_psd(path, background, layers):
    """background: HxWx3 uint8 RGB.  layers: list of (name, rgba HxWx4 uint8 full-size), bottom to top."""
    H, W = background.shape[:2]
    recs, chans = b'', b''
    items = [('Fondo', np.dstack([background, np.full((H, W), 255, np.uint8)]), (0, 0, H, W))]
    for name, rgba in layers:
        ys, xs = np.nonzero(rgba[:, :, 3])
        t, l, b, r = (ys.min(), xs.min(), ys.max() + 1, xs.max() + 1) if len(ys) else (0, 0, 1, 1)
        items.append((name, rgba, (t, l, b, r)))
    for name, rgba, (t, l, b, r) in items:
        crop = rgba[t:b, l:r]
        data = [(-1, crop[:, :, 3]), (0, crop[:, :, 0]), (1, crop[:, :, 1]), (2, crop[:, :, 2])]
        recs += struct.pack('>4iH', t, l, b, r, len(data))
        for cid, plane in data:
            recs += struct.pack('>hI', cid, plane.size + 2)
            chans += struct.pack('>H', 0) + np.ascontiguousarray(plane).tobytes()
        extra = struct.pack('>I', 0) + struct.pack('>I', 0) + _pascal(name) + _luni(name)
        recs += b'8BIMnorm' + struct.pack('>BBBB', 255, 0, 0, 0) + struct.pack('>I', len(extra)) + extra
    info = struct.pack('>h', len(items)) + recs + chans
    info += b'\0' * (len(info) % 2)
    lmi = struct.pack('>I', len(info)) + info + struct.pack('>I', 0)
    comp = background.copy()
    for _, rgba, _ in items[1:]:
        a = rgba[:, :, 3:4].astype(np.float32) / 255
        comp = (rgba[:, :, :3] * a + comp * (1 - a)).round().astype(np.uint8)
    with open(path, 'wb') as f:
        f.write(b'8BPS' + struct.pack('>H6xHIIHH', 1, 3, H, W, 8, 3))
        f.write(struct.pack('>I', 0) + struct.pack('>I', 0))
        f.write(struct.pack('>I', len(lmi)) + lmi)
        f.write(struct.pack('>H', 0) + b''.join(np.ascontiguousarray(comp[:, :, i]).tobytes() for i in range(3)))
    return comp
