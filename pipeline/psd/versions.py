"""A page's versions as differences: the newest kept whole, each older one as what changed against the next newer one.

A PSD saved again keeps most of its bytes (the layers nobody touched come out the same), only somewhere else in the
file. Both files are cut where their content says (a rolling hash of the last 32 bytes: the same bytes cut the same
way wherever they sit), and the older one is written as the pieces of the newer one it shares plus the bytes it
doesn't: `<version>.psd.delta`. Read back, it's the same file to the byte (its SHA-256 is checked), or an error.

Format: `CKD1\\n`, a JSON line {"base": <ms of the newer version>, "size", "sha256"}, then records: `C` offset (u64)
length (u32), a piece of the base; `I` length (u32) and the bytes, zlib-compressed.
"""
import hashlib, json, struct, zlib
import numpy as np

MAGIC = b'CKD1\n'
SUFFIX = '.delta'
# (an 8 KB piece on average, 2 to 64 KB)
MASK, MIN, MAX = (1 << 13) - 1, 2048, 65536
CHUNK = 1 << 22  # bytes hashed at a time
_G = np.random.default_rng(20261113).integers(0, 2 ** 32, 256, dtype=np.uint64).astype(np.uint32)


def cuts(b):
    """Where `b` is cut into pieces: the end of each."""
    n = len(b)
    if n == 0:
        return []
    # (in blocks of CHUNK with the 31 bytes before each: the same cuts; whole, a 100 MB PSD took two arrays of 4 bytes a
    # byte, and shrinking the history's backlog took 5.5 GB and got a page's job killed for memory)
    parts = []
    for s0 in range(0, n, CHUNK):
        lo = max(0, s0 - 31)
        g = _G[np.frombuffer(b, dtype=np.uint8, count=min(n, s0 + CHUNK) - lo, offset=lo)]
        m = len(g)
        h = np.zeros(m, dtype=np.uint32)
        for j in range(min(32, m)):
            h[j:] += g[:m - j] << np.uint32(j)
        pos = np.flatnonzero((h & MASK) == 0) + lo
        parts.append(pos[pos >= s0] + 1)
    cand = np.concatenate(parts)
    out, s = [], 0
    for c in cand.tolist():
        while c - s > MAX:
            s += MAX; out.append(s)
        if c - s >= MIN:
            out.append(c); s = c
    while n - s > MAX:
        s += MAX; out.append(s)
    if s < n:
        out.append(n)
    return out


def encode(target, base, base_ms):
    """`target` as what changed against `base` (the newer version, by its ms)."""
    index, s = {}, 0
    for e in cuts(base):
        index.setdefault(hashlib.sha256(base[s:e]).digest(), (s, e - s)); s = e
    ops, s = [], 0  # [('C', off, len) | ('I', start, end)]
    for e in cuts(target):
        hit = index.get(hashlib.sha256(target[s:e]).digest())
        if hit and ops and ops[-1][0] == 'C' and ops[-1][1] + ops[-1][2] == hit[0]:
            ops[-1] = ('C', ops[-1][1], ops[-1][2] + hit[1])
        elif hit:
            ops.append(('C', hit[0], hit[1]))
        elif ops and ops[-1][0] == 'I':
            ops[-1] = ('I', ops[-1][1], e)
        else:
            ops.append(('I', s, e))
        s = e
    head = {'base': base_ms, 'size': len(target), 'sha256': hashlib.sha256(target).hexdigest()}
    out = [MAGIC, json.dumps(head).encode() + b'\n']
    for op in ops:
        if op[0] == 'C':
            out.append(b'C' + struct.pack('<QI', op[1], op[2]))
        else:
            z = zlib.compress(target[op[1]:op[2]], 1)
            out.append(b'I' + struct.pack('<I', len(z)) + z)
    return b''.join(out)


def head(delta):
    if not delta.startswith(MAGIC):
        raise ValueError('not a version delta')
    end = delta.index(b'\n', len(MAGIC))
    return json.loads(delta[len(MAGIC):end]), end + 1


def decode(delta, base):
    """The version back, to the byte, from its delta and its base (the newer version, whole)."""
    h, i = head(delta)
    out = []
    while i < len(delta):
        kind = delta[i:i + 1]
        if kind == b'C':
            off, n = struct.unpack_from('<QI', delta, i + 1); i += 13
            if off + n > len(base):
                raise ValueError('a piece past the end of its base')
            out.append(base[off:off + n])
        elif kind == b'I':
            (n,) = struct.unpack_from('<I', delta, i + 1); i += 5
            out.append(zlib.decompress(delta[i:i + n])); i += n
        else:
            raise ValueError('a broken version delta')
    b = b''.join(out)
    if len(b) != h['size'] or hashlib.sha256(b).hexdigest() != h['sha256']:
        raise ValueError('a version delta that does not give its version back')
    return b
