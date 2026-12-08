"""The page's layout for `measure detect`: a small learned detector of balloons and lettering as a second opinion next
to the code's balloons and the OCR, the panels, and the reading order through them.

The model is ogkalu's comic text and bubble detector (RT-DETR-v2, `detector-v4-s_int8.onnx`, 11 MB, Apache-2.0,
trained on manga, webtoon, manhua and western pages): boxes of balloons, of the text inside balloons and of free
text, with a score. It runs on the server's CPU with onnxruntime (already there for the OCR) in about 0.15-0.3 s a
page, and only for detect (its results are kept per raw). The weights are downloaded once, at the first detect,
into the library's models folder (`$CAPIKOMA_ROOT/ai-models`, next to Capishot's), from a pinned revision and
checked by SHA-256; a server without internet gets the file put there by hand. Without the model, detect works
with the code alone, as before.

Everything here but `detections` (and the download) is pure (numpy/cv2) and unit-tested."""
import fcntl
import hashlib
import os
import time
import urllib.request

import cv2
import numpy as np

ROOT = os.environ.get('CAPIKOMA_ROOT', '/data')
REPO = 'ogkalu/comic-text-and-bubble-detector'
REVISION = '16e8a622f91fabc6b5b65c96d32d1183f8843546'  # (the one Koharu pins)
FILE = 'detector-v4-s_int8.onnx'
SHA256 = '5fe9e4f576e49d4e7e8b0e029d6d3cdc252abd4694113e1cae120e62c931ea79'
URL = f'https://huggingface.co/{REPO}/resolve/{REVISION}/{FILE}'
NAME = 'comic-text-bubble-detector-v4-s-int8.onnx'  # (its name in ai-models: "detector" alone says nothing there)
LABELS = {0: 'bubble', 1: 'text_bubble', 2: 'text_free'}
MIN_SCORE = 0.3   # what the model gives below this is noise
NEW_SCORE = 0.4   # an item only the model saw: from this score (none of its false positives was above it)
RETRY_S = 600     # a failed download is tried again after this long (each detect is its own process)


def model_path():
    return os.environ.get('CAPIKOMA_LAYOUT_MODEL') or os.path.join(ROOT, 'ai-models', NAME)


def enabled():
    return os.environ.get('CAPIKOMA_LAYOUT', '1') != '0'


def runtime():
    try:
        import onnxruntime  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def ensure_model(log=print):
    """The model's file, downloaded at the first use (pinned revision, SHA-256 checked, one process at a time).
    -> its path, or None with why in `log` (no internet: detect goes on with the code alone)."""
    p = model_path()
    if os.path.exists(p):
        return p
    failed = p + '.failed'
    try:
        if time.time() - os.path.getmtime(failed) < RETRY_S:
            return None
    except OSError:
        pass
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if os.path.exists(p):
            return p  # (another detect downloaded it meanwhile)
        tmp = p + '.part'
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(URL, timeout=20) as r, open(tmp, 'wb') as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    h.update(b); f.write(b)
            if h.hexdigest() != SHA256:
                raise ValueError(f'{FILE}: SHA-256 {h.hexdigest()} is not the pinned one')
            os.replace(tmp, p)
            log(f'layout model downloaded to {p}')
            return p
        except Exception as e:  # noqa: BLE001
            log(f'layout model: {e} (detect goes on with the code alone)')
            for x in (tmp,):
                try:
                    os.remove(x)
                except OSError:
                    pass
            open(failed, 'w').close()
            return None


_session = None


def session(path):
    global _session
    if _session is None:
        import onnxruntime as ort
        so = ort.SessionOptions()
        # (2 threads: several agents measure at once on a shared CPU; 4 gained little)
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        _session = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
    return _session


def detections(img, log=print):
    """The model on a raw (BGR): [{'label': bubble | text_bubble | text_free, 'box': [x0, y0, x1, y1] raw px, 'score'}],
    a tall page (a webtoon strip) in overlapping slices. None when the model can't run here."""
    if not enabled() or not runtime():
        return None
    p = ensure_model(log)
    if not p:
        return None
    s = session(p)
    H, W = img.shape[:2]
    out = []
    for y0, y1 in slices(H, W):
        part = cv2.cvtColor(img[y0:y1], cv2.COLOR_BGR2RGB) if img.ndim == 3 else cv2.cvtColor(img[y0:y1], cv2.COLOR_GRAY2RGB)
        x = cv2.resize(part, (640, 640), interpolation=cv2.INTER_AREA).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        labels, boxes, scores = s.run(None, {'images': x, 'orig_target_sizes': np.array([[W, y1 - y0]], np.int64)})
        for l, b, sc in zip(labels[0], boxes[0], scores[0]):
            if sc < MIN_SCORE or int(l) not in LABELS:
                continue
            bx = [int(round(float(np.clip(b[0], 0, W)))), int(round(float(np.clip(b[1], 0, y1 - y0)))) + y0,
                  int(round(float(np.clip(b[2], 0, W)))), int(round(float(np.clip(b[3], 0, y1 - y0)))) + y0]
            if bx[2] - bx[0] >= 4 and bx[3] - bx[1] >= 4:
                out.append({'label': LABELS[int(l)], 'box': bx, 'score': round(float(sc), 3)})
    return dedupe(out)


# ---- pure parts

def slices(H, W, ratio=3.5, target=3.0, overlap=0.2):
    """The rows [(y0, y1)] the model looks at: the whole page, or for a page taller than `ratio` times its width
    (a webtoon strip), slices `target` widths tall that overlap by `overlap` (comic-translate's, as Koharu)."""
    if H <= ratio * W:
        return [(0, H)]
    sh = int(W * target)
    step = max(1, int(sh * (1 - overlap)))
    out = []
    y = 0
    while True:
        if y + sh >= H or H - (y + step) < 0.3 * sh:
            out.append((y, H))
            break
        out.append((y, y + sh))
        y += step
    return out


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b):
    i = inter(a, b)
    return i / max(1, area(a) + area(b) - i)


def part_in(a, b):
    """The share of box a inside box b."""
    return inter(a, b) / max(1, area(a))


def centre_in(a, b):
    cx, cy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def dedupe(dets, thr=0.5, contained=0.85):
    """Per label, one box for boxes that overlap (IoU over `thr`: the best score) or that one holds (a box cut by a
    slice's edge and the whole one from the next slice: the bigger box, with the better score)."""
    out = []
    for d in sorted(dets, key=lambda d: (-d['score'], -area(d['box']))):
        o = next((o for o in out if o['label'] == d['label'] and (iou(o['box'], d['box']) > thr or
                  inter(o['box'], d['box']) >= contained * min(area(o['box']), area(d['box'])))), None)
        if o is None:
            out.append(dict(d))
        elif area(d['box']) > area(o['box']) and inter(o['box'], d['box']) >= contained * area(o['box']):
            o['box'] = d['box']
    return out


def merge(items, dets):
    """The code's items (detect_shapes: balloons by brightness, OCR lines over the art) and the model's boxes as
    one list. Each item gets `seen_by` (code | model | both) and `score` (the model's, 0 when it saw nothing there;
    None when it did not run): a code balloon the model saw as a balloon (or whose letters it saw) is `both`, with
    the model's balloon box as `balloon_box` and its text box widening `text_box` when the code's marks stopped
    short; a model balloon (with its text) or free text no code item holds is a new item of its own (`model`):
    tinted, see-through and open balloons, Japanese raws, captions over the art."""
    if dets is None:
        return [dict(it, seen_by='code', score=None) for it in items]
    bubbles = [d for d in dets if d['label'] == 'bubble']
    texts = [d for d in dets if d['label'] != 'bubble']
    items = join_in_texts(items, texts)
    items = split_by_bubbles(items, bubbles)
    used = set()
    out = []
    for it in items:
        it = dict(it)
        b = None
        if it['kind'] == 'balloon':
            # (the code's box is the balloon's light inside, the model's has its outline too)
            cand = [d for d in bubbles if iou(it['box'], d['box']) >= 0.5 or (part_in(it['box'], d['box']) >= 0.9 and iou(it['box'], d['box']) >= 0.3)]
            b = max(cand, key=lambda d: (iou(it['box'], d['box']), d['score'])) if cand else None
        inside = it['box'] if it['kind'] == 'balloon' else it['text_box']
        ts = [d for d in texts if centre_in(d['box'], inside) and (it['kind'] == 'balloon' or iou(d['box'], it['text_box']) >= 0.2)]
        if b is not None:
            used.add(id(b))
            it['balloon_box'] = b['box']
        for d in ts:
            used.add(id(d))
        got = ([b] if b else []) + ts
        it['seen_by'] = 'both' if got else 'code'
        it['score'] = round(max(d['score'] for d in got), 3) if got else 0.0
        if ts and it['kind'] == 'balloon':
            grow = union([d['box'] for d in ts if part_in(d['box'], it.get('balloon_box') or it['box']) >= 0.8] or [it['text_box']])
            it['text_box'] = [int(v) for v in union([it['text_box'], grow])]
        out.append(it)
    held = [it['box'] for it in out]
    for b in bubbles:
        if id(b) in used or b['score'] < NEW_SCORE or any(part_in(b['box'], h) >= 0.5 for h in held):
            continue
        ts = [d for d in texts if id(d) not in used and centre_in(d['box'], b['box'])]
        if not ts:
            continue  # (an empty balloon: nothing to clean)
        for d in ts:
            used.add(id(d))
        out.append({'kind': 'balloon', 'box': b['box'], 'text_box': [int(v) for v in union([d['box'] for d in ts])], 'lines': [], 'text': '',
                    'balloon_box': b['box'], 'seen_by': 'model', 'score': round(min(b['score'], max(d['score'] for d in ts)), 3)})
        held.append(b['box'])
    for d in texts:
        if id(d) in used:
            continue
        # (one model box around several of the code's items, two OCR blocks of one sign: those were seen by both)
        under = [it for it in out if part_in(it['text_box'], d['box']) >= 0.5]
        if under:
            for it in under:
                if it['seen_by'] == 'code':
                    it['seen_by'], it['score'] = 'both', d['score']
            continue
        if d['score'] < NEW_SCORE or any(centre_in(d['box'], h) for h in held):
            continue
        out.append({'kind': 'on_art', 'box': d['box'], 'text_box': d['box'], 'lines': [], 'text': '', 'seen_by': 'model', 'score': d['score']})
        held.append(d['box'])
    return out


def split_by_bubbles(items, bubbles, min_score=0.5):
    """A code balloon whose OCR lines lie in different balloons of the model's (two balloons that touch, read as one
    light region: H1-1's MESS AWAY!! and ...SEEING AS YOU ARE ALL LAB MEMS, one item, the small balloon cleaned and
    left empty) as one item per balloon, each with its lines and their text, its box the model's balloon."""
    bs = [d for d in bubbles if d['score'] >= min_score]
    out = []
    for it in items:
        said = it['text'].split('\n') if it.get('text') else []
        if it['kind'] != 'balloon' or len(it.get('lines') or []) < 2 or len(said) != len(it['lines']):
            out.append(it); continue
        # each line in the smallest balloon holding its middle
        home = []
        for l in it['lines']:
            got = [d for d in bs if centre_in(l, d['box']) and part_in(l, d['box']) >= 0.8]
            home.append(min(got, key=lambda d: area(d['box'])) if got else None)
        own = list({id(d): d for d in home if d is not None}.values())
        # (every line housed, the balloons side by side: one inside the other is a balloon and its lobe or tail)
        if len(own) < 2 or None in home or any(inter(a['box'], b['box']) >= 0.3 * min(area(a['box']), area(b['box']))
                                               for i, a in enumerate(own) for b in own[i + 1:]):
            out.append(it); continue
        quads = it.get('quads') if len(it.get('quads') or []) == len(it['lines']) else None
        for d in own:
            ix = [i for i, h in enumerate(home) if h is d]
            ls = [it['lines'][i] for i in ix]
            new = {**it, 'box': [int(v) for v in d['box']], 'text_box': [int(v) for v in union(ls)], 'lines': ls,
                   'text': '\n'.join(said[i] for i in ix)}
            if quads:
                new['quads'] = [quads[i] for i in ix]
            out.append(new)
    return out


def join_in_texts(items, texts, min_score=0.5):
    """The code's items over the art (OCR blocks) that one model text box holds as one item, its box grown to the
    model's: the OCR split an open balloon where it missed a line (p012's THAT'S RIGHT!! ... in two at MOMENTS), and
    read one HA!! of a stacked FU-WA-HA. Their lines and texts kept in order."""
    out = list(items)
    for d in sorted(texts, key=lambda d: -d['score']):
        if d['score'] < min_score:
            continue
        ix = [i for i, it in enumerate(out) if it['kind'] == 'on_art' and part_in(it['text_box'], d['box']) >= 0.8]
        if not ix:
            continue
        grp = [out[i] for i in ix]
        pairs = sorted(((l, t) for it in grp for l, t in zip(it['lines'], it['text'].split('\n') if it.get('text') else [''] * len(it['lines']))),
                       key=lambda p: (p[0][1], p[0][0]))
        # (the model's box only around one block that fills little of it, one line of a column: else it holds the
        # outline or the art around the letters, and the hints measured in it go wrong)
        tb = union([it['text_box'] for it in grp])
        if len(grp) == 1 and ((tb[3] - tb[1]) < 0.6 * (d['box'][3] - d['box'][1]) or (tb[2] - tb[0]) < 0.6 * (d['box'][2] - d['box'][0])):
            ls = grp[0]['lines']
            if len(ls) >= 3:
                # (a block the OCR read whole, line by line: the model's box past it is the art around it, Death
                # Note p010's narration over a building's window grid down to the panel's foot; only its outline)
                m = 0.5 * float(np.median([l[3] - l[1] for l in ls]))
                tb = [max(d['box'][0], tb[0] - m), max(d['box'][1], tb[1] - m), min(d['box'][2], tb[2] + m), min(d['box'][3], tb[3] + m)]
            else:
                tb = union([tb, d['box']])
        tb = [int(v) for v in tb]
        new = {**grp[0], 'box': tb, 'text_box': tb, 'lines': [p[0] for p in pairs], 'text': '\n'.join(p[1] for p in pairs)}
        if any(it.get('big') for it in grp):
            new['big'] = True
        out = [it for i, it in enumerate(out) if i not in ix] + [new]
    return out


def balloon_at(dets, x, y, text_box=None, min_score=0.5):
    """The model's balloon box (raw px) around a point (or holding most of a text's box): the smallest one; None."""
    got = [d for d in dets or () if d['label'] == 'bubble' and d['score'] >= min_score and d['box'][0] <= x <= d['box'][2] and d['box'][1] <= y <= d['box'][3]
           and (text_box is None or part_in(text_box, d['box']) >= 0.8)]
    return min(got, key=lambda d: area(d['box']))['box'] if got else None


def panel_labels(g):
    """The page's panels as labels (find_panel's way): the page's light gutter is what joins the page's edge
    through light pixels (the border lines, thickened a little, close it); each panel is a part of the rest.
    -> (label map, {label: box}) with only the labels that are panels (not the whole page, not specks)."""
    H, W = g.shape
    dark = cv2.dilate((g < 110).astype(np.uint8), np.ones((5, 5), np.uint8))
    light = ((g > 200) & (dark == 0)).astype(np.uint8)
    n, lab = cv2.connectedComponents(light, connectivity=4)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    gutter = np.isin(lab, list(edge)).astype(np.uint8)
    n2, lab2, st, _ = cv2.connectedComponentsWithStats((gutter == 0).astype(np.uint8), connectivity=4)
    boxes = {k: [int(st[k, 0]), int(st[k, 1]), int(st[k, 0] + st[k, 2]), int(st[k, 1] + st[k, 3])]
             for k in range(1, n2) if 0.01 * H * W <= st[k, 4] <= 0.9 * H * W}
    return lab2, boxes


def page_panels(g):
    """panel_labels, and on a page with black gutters (a flashback) the same with dark for light."""
    lab, boxes = panel_labels(g)
    H, W = g.shape
    m_ = max(2, int(0.02 * min(H, W)))
    rim = np.concatenate([g[:m_].ravel(), g[-m_:].ravel(), g[:, :m_].ravel(), g[:, -m_:].ravel()])
    if not boxes and np.median(rim) < 60:
        lab, boxes = panel_labels(255 - g)
    return lab, boxes


def panel_of(lab, boxes, box):
    """The panel holding a box: the label most of its pixels fall in (at least half); else the smallest panel whose
    frame holds its middle (a balloon breaking out of its panel is white joined to the gutter); else None (the
    gutter)."""
    x0, y0, x1, y1 = [int(v) for v in box]
    H, W = lab.shape
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    ls, ns = np.unique(lab[y0:y1, x0:x1], return_counts=True)
    best = max(((int(l), int(n)) for l, n in zip(ls, ns) if int(l) in boxes), key=lambda t: t[1], default=None)
    if best and best[1] >= 0.5 * (x1 - x0) * (y1 - y0):
        return best[0]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    held = [k for k, b in boxes.items() if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]]
    return min(held, key=lambda k: area(boxes[k])) if held else None


def rows_order(boxes, rtl=True):
    """Indices of boxes [x0,y0,x1,y1] read in rows from the top (a box joins a row when its vertical middle falls
    inside the row), each row right to left (`rtl`, manga) or left to right."""
    idx = sorted(range(len(boxes)), key=lambda i: boxes[i][1])
    rows = []
    for i in idx:
        x0, y0, x1, y1 = boxes[i]; cy = (y0 + y1) / 2
        for r in rows:
            if r['top'] <= cy <= r['bottom']:
                r['items'].append(i); r['bottom'] = max(r['bottom'], y1); break
        else:
            rows.append({'top': y0, 'bottom': y1, 'items': [i]})
    key = (lambda i: -boxes[i][2]) if rtl else (lambda i: boxes[i][0])
    return [i for r in rows for i in sorted(r['items'], key=key)]


def tree_order(items, panels, rtl=True):
    """Reading order as a tree (Koharu's): the panels in rows, then inside each its balloons and lettering in rows,
    each row right to left (`rtl`) or left to right; an item in no panel (the gutter, over two panels) is a panel
    of its own. `items` have `panel` (a key of `panels`, or None) and `text_box`. -> indices of items."""
    groups = {}
    for i, it in enumerate(items):
        k = it.get('panel')
        groups.setdefault(('p', k) if k is not None else ('i', i), []).append(i)
    keys = list(groups)
    gboxes = [panels[k[1]] if k[0] == 'p' else items[k[1]]['text_box'] for k in keys]
    out = []
    for gi in rows_order(gboxes, rtl):
        ix = groups[keys[gi]]
        out += [ix[j] for j in rows_order([items[i]['text_box'] for i in ix], rtl)]
    return out


def direction(rules):
    """'rtl' or 'ltr' from the work's rules: `obra.sentido` when set (rtl | ltr, or in words), else from the
    original's language: right to left for Japanese (and any manga scanlated into English, which keeps the
    Japanese panel order), left to right for Korean and Chinese (webtoons, manhua)."""
    o = (rules or {}).get('obra') or {}
    s = str(o.get('sentido') or '').strip().lower()
    if s in ('ltr', 'izquierda a derecha', 'left to right', 'occidental', 'webtoon'):
        return 'ltr'
    if s in ('rtl', 'derecha a izquierda', 'right to left', 'manga'):
        return 'rtl'
    src = str(o.get('idioma_original') or o.get('idioma_origen') or '').strip().lower()
    return 'ltr' if src in ('ko', 'kr', 'zh', 'cn', 'zh-cn', 'zh-tw') else 'rtl'


def apply_rejects(items, rejects, thr=0.6):
    """The items without those an agent marked as no lettering (`rejects`: [{box, ...}], kept by box since the
    items change when detect runs again): an item goes when its box or text_box overlaps a rejected box by IoU `thr`.
    -> (kept, the rejects that matched an item now)."""
    m = match_rejects(items, rejects, thr)
    return [it for i, it in enumerate(items) if i not in m], [rejects[j] for j in sorted(set(m.values()))]


def match_rejects(items, rejects, thr=0.6):
    """{index of an item: index of the reject that takes it out} (apply_rejects' match)."""
    # (each reject takes the one item its letters' box is, by that box when it has one: a «...» and the words of its
    # balloon share the balloon's box, and rejecting the dots took the words out too, Fire Punch c007 p172's 11 and 9)
    out = {}
    for j, r in enumerate(rejects):
        def score(it):
            if r.get('text_box') and it.get('text_box'):
                return iou(r['text_box'], it['text_box'])
            return max(iou(r['box'], it['box']), iou(r['box'], it['text_box']))
        best = max(((score(it), i) for i, it in enumerate(items) if i not in out), default=(0.0, None))
        if best[1] is not None and best[0] >= thr:
            out[best[1]] = j
    return out
