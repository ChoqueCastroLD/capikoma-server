"""Máxima calidad: a Manga LaMa mask is looked at before it is used.

page_auto with `hold` (the chapter's and a page's `modo=calidad`) leaves each AI mask it made a draft marked `held`
(flow.queue_masks); nothing runs until an agent decides it (`decide`, the masks_decide tool), `done` queues what nobody
decided, or the server does after HELD_WAIT. `sheet` is what the agent looks at: per held mask the raw with the mask in
red, the raw without it, and the mask model's pieces numbered (green in the mask, orange left out), with a text saying
what's in, what was left out and any measured doubt, and what a rule that needs no eyes would answer."""
import json

import cv2
import numpy as np

import page as P
import textmask

HELD_WAIT = 15  # minutes: a mask nobody decided is queued for Manga LaMa after this (the server's, `vchdone` sooner)
VIEW = 600      # px of a view's long side: a letter's outline and halo readable
SIDE = 2000     # a mask's three views side by side at most this wide, else one under the other
LEFT_MIN = 150  # px of letters' ink outside the mask (opened: no hatching, no thin line): a doubt
BEYOND = 0.15   # the mask past its item's letters (padded half a letter): a doubt past this share of it
HALO = 1.0      # a halo wider than this many of its letters' strokes takes the ground round them: a doubt
HALO_MIN = 6    # ... and at least these px (a halo of a few px is the outline's own)
INK = 110       # grey under this is ink: a letter's or its outline's, or the drawing's
BAND = 0.12     # a cut's part left out lies within this share of the letters' height from the mask's edge
CUT_HELD = 0.3  # a stroke the mask cuts is a letter's when this share of it is in the mask (hatching brushing its halo: less)
OPEN = 0.08     # ink opened by this share of the letters' height: their strokes stay, a balloon's line and hatching go
RED, GREEN, ORANGE = (0, 0, 255), (60, 170, 0), (0, 140, 255)


def held(project, ch, pg):
    """The page's held masks, in order: drafts page_auto marked `held`. -> [record]."""
    d = P.load_aimasks(project, ch, pg)['masks']
    return [m for _, m in sorted(d.items(), key=lambda kv: int(kv[0][1:]) if kv[0][1:].isdigit() else 0) if m.get('state') == 'draft' and m.get('held')]


def waiting(project, ch, pg):
    """The held masks as review's waiting entries (PSD px boxes, as pending's): the raw shows there until they are decided."""
    return [{'name': f"{m['id']} (held)", 'held': m['id'], 'n': m.get('n'), 'box': [m['x'], m['y'], m['w'], m['h']]} for m in held(project, ch, pg)]


def _items(project, ch, pg):
    return {int(it['n']): it for it in P.detect_page(project, ch, pg, log=lambda *a: None).get('items') or [] if it.get('text_box')}


def _box(b, pad, W, H):
    return [max(0, int(b[0] - pad)), max(0, int(b[1] - pad)), min(W, int(b[2] + pad)), min(H, int(b[3] + pad))]


def measure(m, it, got, raw, owned, letters=None, covers=()):
    """What a mask (bool, raw px) holds against its item `it` (or None) and the model's pieces `got` (or None) -> dict:
    `in` / `out` piece ids near it (out: those of its item or suggested), `doubted_in` (doubted pieces it takes), `item_out` (its item's pieces left out),
    `beyond` (share of it past its item's letters), `letters_out` (px of the code's letters in the item's zone outside it)."""
    H, W = m.shape
    px = int(m.sum())
    out = {'px': px, 'in': [], 'out': [], 'doubted_in': [], 'item_out': [], 'beyond': 0.0, 'letters_out': 0, 'halo': 0.0, 'stroke': 0.0}
    lh = textmask.letter_height(it) if it else 20.0
    if got is not None:
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        b = _box([x0, y0, x1, y1], 1.5 * lh, W, H)
        if it:
            b = [min(b[0], int(it['text_box'][0])), min(b[1], int(it['text_box'][1])), max(b[2], int(it['text_box'][2])), max(b[3], int(it['text_box'][3]))]
        lab = got.labels[b[1]:b[3], b[0]:b[2]]
        mm = m[b[1]:b[3], b[0]:b[2]]
        ids, total = np.unique(lab[lab > 0], return_counts=True)
        inside = dict(zip(*np.unique(lab[(lab > 0) & mm], return_counts=True)))
        for i, c in zip(ids.tolist(), total.tolist()):
            p = got.by_id.get(i)
            if not p:
                continue
            share = inside.get(i, 0) / max(1, c)
            mine = it is not None and owned.get(i) == int(it['n'])
            if owned.get(i) in {int(c['n']) for c in covers}:
                # (a balloon lettered over a sign: its letters go in the sign's one mask)
                if share >= 0.5:
                    out['in'].append(i)
                continue
            if share >= 0.5:
                out['in'].append(i)
                if not p['suggested'] and not mine:
                    out['doubted_in'].append(i)
            elif mine or (p['suggested'] and i not in owned and it is not None and _inside(p['box'], it['text_box'])):
                # (another item's pieces are that item's business: only its own, or text no item holds, in its box)
                out['out'].append(i)
                if mine:
                    out['item_out'].append(i)
        # (its halo: how far it reaches past the letters it holds, against their strokes' width; FP p010's SMEK, strokes of 10 px in a 14 px halo
        # of hair and tone)
        pc = np.isin(lab, out['in']) & mm
        if pc.sum() >= 40:
            edge = mm & ~(cv2.erode(mm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
            gap = cv2.distanceTransform((~pc).astype(np.uint8), cv2.DIST_L2, 3)
            out['halo'] = round(float(np.median(gap[edge])), 1) if edge.any() else 0.0
            out['stroke'] = round(2 * float(np.percentile(cv2.distanceTransform(pc.astype(np.uint8), cv2.DIST_L2, 3)[pc], 90)), 1)
    if it:
        own = textmask.zone_of(m.shape, it)
        z = own
        for c in covers:
            z = z | textmask.zone_of(m.shape, c)
        k = max(3, int(lh)) | 1
        near = cv2.dilate(z.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
        out['beyond'] = round(float((m & ~near).sum()) / max(1, px), 3)
        if letters is not None and it.get('kind') != 'balloon':
            # (its own lines: the letters over a sign are a balloon's size; a balloon's line confounds what's left in one, review reads those)
            out['letters_out'] = letters_left(m, letters, it, own)
    return out


def _inside(b, tb, pad=0.1):
    """Whether box `b` lies mostly in `tb` (raw px boxes), `tb` padded a little."""
    p = pad * max(tb[2] - tb[0], tb[3] - tb[1])
    ix = max(0, min(b[2], tb[2] + p) - max(b[0], tb[0] - p)) * max(0, min(b[3], tb[3] + p) - max(b[1], tb[1] - p))
    return ix >= 0.6 * max(1, (b[2] - b[0]) * (b[3] - b[1]))


def letters_left(m, ink, it, zone=None):
    """letters_out's px (see letters_left_mask)."""
    return int(letters_left_mask(m, ink, it, zone).sum())


def letters_left_mask(m, ink, it, zone=None):
    """The ink (bool, the page's) of an item's letters a mask leaves out, in its lines (`zone`, else its own): a stroke the mask cuts and holds
    most of (an outline, a serif), or a whole stroke of a letter's height that lies in its lines (a letter it lost). Hatching, tone and a
    balloon's thin line are neither: the ink is opened by a share of the letters' height first (FP p018's R: 24 k px of grain; YEO p005's H
    touching a see-through balloon's line); a dark ground the lines cut is no whole stroke (FP p010's hair round SMEK)."""
    zone = textmask.zone_of(m.shape, it) if zone is None else zone
    out = np.zeros(m.shape, bool)
    ys, xs = np.nonzero(zone | m)
    if not len(ys):
        return out
    pad = int(0.5 * max(ys.max() - ys.min(), xs.max() - xs.min())) + 8
    y0, y1, x0, x1 = max(0, ys.min() - pad), min(m.shape[0], ys.max() + pad), max(0, xs.min() - pad), min(m.shape[1], xs.max() + pad)
    mm, inkc, zc = m[y0:y1, x0:x1], ink[y0:y1, x0:x1], zone[y0:y1, x0:x1]
    grown = cv2.dilate(mm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats((inkc & zc).astype(np.uint8), connectivity=8)
    held = np.bincount(lab[grown & (lab > 0)], minlength=n)
    # (a letter's height: the stroke it holds most of; hatching under its halo is held too, and a median of those set the bar at a hatch's)
    big = [i for i in range(1, n) if held[i] >= 0.5 * st[i, cv2.CC_STAT_AREA] and st[i, cv2.CC_STAT_AREA] >= 40]
    if big:
        h0 = float(st[max(big, key=lambda i: held[i]), cv2.CC_STAT_HEIGHT])
    else:
        # (none of the ink in it: the mask's own biggest stroke)
        k, _, sm, _ = cv2.connectedComponentsWithStats(mm.astype(np.uint8), connectivity=8)
        if k <= 1:
            return out
        h0 = float(sm[1 + int(np.argmax(sm[1:, cv2.CC_STAT_AREA])), cv2.CC_STAT_HEIGHT])
    k = max(3, int(OPEN * h0)) | 1
    opened = cv2.morphologyEx(inkc.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(opened.astype(np.uint8), connectivity=8)
    held = np.bincount(lab[grown & (lab > 0)], minlength=n)
    inz = np.bincount(lab[zc & (lab > 0)], minlength=n)
    # (what a cut leaves out lies by the mask's edge, an outline or a serif; a dark ground under it goes on: FP p010's hair round SMEK)
    r = max(3, int(BAND * h0)) | 1
    band = cv2.dilate(mm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    near = np.bincount(lab[band & ~grown & (lab > 0)], minlength=n)
    past = np.bincount(lab[~grown & (lab > 0)], minlength=n)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        area, w, h = st[i, cv2.CC_STAT_AREA], st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        if inz[i] <= held[i]:
            continue
        if held[i] >= CUT_HELD * area and h <= 1.8 * h0 and w <= 3 * h0 and near[i] >= 0.9 * past[i]:
            keep[i] = True  # (cut by the mask: a letter it holds most of, not hatching that brushes its halo, nor a panel's border)
        elif held[i] == 0 and inz[i] >= 0.9 * area and 0.25 * h0 <= h <= 1.6 * h0 and area >= 0.3 * w * h:
            keep[i] = True  # (a whole stroke of a letter's size in its lines)
    out[y0:y1, x0:x1] = keep[lab] & ~grown & zc
    return out


def wide_halo(me):
    """Whether a mask's halo is wider than the strokes of the letters it holds (and HALO_MIN px)."""
    return me['stroke'] > 0 and me['halo'] >= HALO_MIN and me['halo'] > HALO * me['stroke']


def advice(me, it):
    """A rule that needs no eyes, from the measures alone: 'ok', 'no', or a change. -> (decision, why)."""
    if it is None and not me['in']:
        return 'no', 'on no item and on no piece the model reads as text'
    ch = {}
    why = []
    if me['item_out']:
        ch['add'] = list(me['item_out'])
        why.append(f"its item's letters {me['item_out']} are left out")
    if me['letters_out'] >= LEFT_MIN and not me['item_out']:
        ch['from'] = 'letters'
        why.append(f"{me['letters_out']} px of letters in its item's lines are outside it")
    if me['doubted_in'] and me['beyond'] >= BEYOND:
        ch['out'] = list(me['doubted_in'])
        why.append(f"doubted pieces {me['doubted_in']} reach past its letters (the drawing?)")
    if wide_halo(me) and not (it or {}).get('sign') and not ch:
        ch['grow'] = max(3, int(round(0.5 * me['stroke'])))
        why.append(f"its halo of {me['halo']:g} px is wider than its letters' strokes ({me['stroke']:g} px): the drawing round them goes too")
    return (ch, '; '.join(why)) if ch else ('ok', 'its letters are in and nothing past them was measured')


def said(meta, it, me, adv, guion=''):
    """A held mask's text: its item, the raw's words and the guion's, px, what's in and left out, its doubts in plain words, the rule's answer."""
    kind = 'sign' if (it or {}).get('sign') else 'sound' if (it or {}).get('sfx') else (it or {}).get('kind') or 'item'
    words = ' '.join(str((it or {}).get('text') or '').split())[:60]
    yours = ' '.join(str(guion or '').split())[:40]
    head = (f"{meta['id']} · item {meta.get('n')} ({kind}) «{words}»" + (f" → «{yours}»" if yours else '')) if it else f"{meta['id']} · no item"
    covers = [c for c in meta.get('covers') or () if c != meta.get('n')]
    doubts = []
    if me['item_out']:
        doubts.append(f"letters of the item outside the mask: pieces {me['item_out']}")
    if me['letters_out'] >= LEFT_MIN:
        doubts.append(f"about {me['letters_out']} px of letter strokes in the item's lines are outside the mask")
    if me['doubted_in']:
        doubts.append(f"doubted pieces in it {me['doubted_in']} (the model reads them as drawing: a face, a hand, a line?)")
    if wide_halo(me):
        doubts.append(f"its halo reaches {me['halo']:g} px past the letters, wider than their strokes ({me['stroke']:g} px): the ground round them is redrawn too")
    if me['beyond'] >= BEYOND:
        doubts.append(f"{round(100 * me['beyond'])}% of it lies past the item's letters (half a letter around them)")
    dec = adv[0] if isinstance(adv[0], str) else json.dumps(adv[0])
    return (f"{head}: {me['px']} px, box {meta['box']}" + (f", with items {covers} lettered over it" if covers else '')
            + f"; in: pieces {me['in'] or 'none'}; left out: {me['out'] or 'none'}"
            + f"; doubts: {'; '.join(doubts) if doubts else 'none measured'}"
            + f". Without looking: {dec} ({adv[1]})")


def _label(img, text):
    bar = np.full((26, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text[:max(8, img.shape[1] // 9)], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def views(raw, m, got, me, b, f):
    """A mask's three views of the raw in box `b`, at `f`: red over it, without it, the pieces numbered (green in it, orange left out)."""
    crop = raw[b[1]:b[3], b[0]:b[2]]
    mm = m[b[1]:b[3], b[0]:b[2]]
    a = crop.copy()
    a[mm] = (a[mm] * 0.45 + np.array(RED) * 0.55).astype(np.uint8)
    c = crop.copy()
    shown = []
    if got is not None:
        lab = got.labels[b[1]:b[3], b[0]:b[2]]
        for ids, col in ((me['in'], GREEN), (me['out'], ORANGE)):
            for i in ids:
                pm = lab == i
                c[pm] = (c[pm] * 0.35 + np.array(col) * 0.65).astype(np.uint8)
                shown.append((i, col))

    def big(x):
        return cv2.resize(x, (max(1, int(x.shape[1] * f)), max(1, int(x.shape[0] * f))), interpolation=cv2.INTER_NEAREST if f > 1 else cv2.INTER_AREA)
    a, crop2, c = big(a), big(crop), big(c)
    edge = np.zeros(a.shape[:2], np.uint8)
    mb = big(mm.astype(np.uint8))
    cv2.drawContours(edge, cv2.findContours(mb, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0], -1, 1, 2)
    a[edge > 0] = RED
    for i, col in shown:
        p = got.by_id[i]
        at = (max(0, int((p['box'][0] - b[0]) * f)), max(12, int((p['box'][1] - b[1]) * f) - 3))
        for cl, th in (((255, 255, 255), 4), (col, 2)):
            cv2.putText(c, str(i), at, cv2.FONT_HERSHEY_SIMPLEX, 0.6, cl, th, cv2.LINE_AA)
    return [_label(a, 'mask in red'), _label(crop2, 'raw'), _label(c, 'pieces: green in, orange out')]


def sheet(project, ch, pg, ids=None):
    """The page's held masks (or those `ids`) as an agent decides them -> {image (JPEG base64, or none), text, masks: [{mask, n, px, box, in, out,
    doubts..., without_looking}]}."""
    import base64
    ms = held(project, ch, pg) if ids is None else [m for m in (P.load_aimasks(project, ch, pg)['masks'].get(i) for i in ids) if m]
    if not ms:
        return {'text': 'no mask held on this page', 'masks': []}
    raw = P.raw_image(P.raw_path(project, ch, pg))
    if raw.ndim == 2:
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    H, W = raw.shape[:2]
    got = P.page_pieces(project, ch, pg)
    its = _items(project, ch, pg)
    owned = textmask.owners(got, list(its.values())) if got is not None else {}
    try:
        import flow
        import script
        guion = {int(e['n']): e['text'] for e in script.letter_items(P.proj_dir(project), ch, pg, flow.base_lang(project))}
    except Exception:  # noqa: BLE001 (no guion yet: the raw's words alone)
        guion = {}
    blocks, rows, lines = [], [], []
    # (the page's ink: letters_left keeps of it what has a letter's size; the code's letters with their white rim took the white ground)
    ink = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) < INK
    for meta in ms:
        _, mp = P.aimask_load(project, ch, pg, meta['id'])
        m = (cv2.resize(mp, (W, H), interpolation=cv2.INTER_AREA) if mp.shape[:2] != (H, W) else mp) > 0
        if not m.any():
            continue
        it = its.get(int(meta['n'])) if meta.get('n') is not None else None
        me = measure(m, it, got, raw, owned, ink, [its[int(c)] for c in meta.get('covers') or () if int(c) in its and int(c) != meta.get('n')])
        adv = advice(me, it)
        text = said(meta, it, me, adv, guion.get(int(meta['n'])) if meta.get('n') is not None else '')
        # (the mask and some room: the drawing it touches is what's judged; at VIEW px on its long side, a letter's outline readable)
        ys, xs = np.nonzero(m)
        bw, bh = xs.max() + 1 - xs.min(), ys.max() + 1 - ys.min()
        b = _box([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], max(16, 0.3 * max(bw, bh)), W, H)
        f = float(np.clip(VIEW / max(b[2] - b[0], b[3] - b[1]), 0.5, 4.0))
        vs = views(raw, m, got, me, b, f)
        side = sum(v.shape[1] for v in vs) + 16 <= SIDE
        if side:
            gap = np.full((vs[0].shape[0], 8, 3), 255, np.uint8)
            body = np.hstack([vs[0], gap, vs[1], gap, vs[2]])
        else:
            gap = np.full((8, vs[0].shape[1], 3), 255, np.uint8)
            body = np.vstack([vs[0], gap, vs[1], gap, vs[2]])
        g = ' '.join(str(guion.get(int(meta['n'])) or '').split()) if meta.get('n') is not None else ''
        blocks.append(_label(body, f"{meta['id']} item {meta.get('n')}  {' '.join(str((it or {}).get('text') or '').split())[:40]}" + (f"  -> {g[:30]}" if g else '')))
        lines.append(text)
        rows.append({'mask': meta['id'], 'n': meta.get('n'), 'px': me['px'], 'box': meta['box'], 'in': me['in'], 'out': me['out'],
                     **({'item_out': me['item_out']} if me['item_out'] else {}), **({'doubted_in': me['doubted_in']} if me['doubted_in'] else {}),
                     **({'letters_out': me['letters_out']} if me['letters_out'] else {}), 'beyond': me['beyond'], 'halo': me['halo'], 'stroke': me['stroke'], 'without_looking': adv[0]})
    if not blocks:
        return {'text': 'no mask held on this page', 'masks': []}
    width = max(x.shape[1] for x in blocks)
    pic = np.vstack([np.pad(x, ((0, 14), (0, width - x.shape[1]), (0, 0)), constant_values=200) for x in blocks])
    if pic.shape[0] > 9000:
        k = 9000 / pic.shape[0]
        pic = cv2.resize(pic, (int(pic.shape[1] * k), 9000), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', pic, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return {'image': base64.b64encode(buf.tobytes()).decode(), 'text': '\n'.join(lines), 'masks': rows}


# ---------------------------------------------------------------- deciding

KEEP = ('held', 'covers', 'room', 'veil', 'source')


def change(pg_, mid, d, by):
    """A held mask changed as `d` says (raw px): `grow` (made again from its item's pieces with that contour), `from` "letters" (the code's letters
    of its item added), `add` / `out` (piece ids), `strokes` added, `erase` strokes taken out. It stays held. -> words."""
    import flow
    meta = P.load_aimasks(pg_.project, pg_.ch, pg_.pg)['masks'][mid]
    n = meta.get('n')
    calls = []
    if d.get('grow') is not None:
        if n is None:
            raise ValueError(f'{mid}: grow takes the item\'s pieces again, and this mask has no item: add or erase strokes')
        calls.append({'mask': mid, 'n': int(n), 'grow': float(d['grow']), 'mode': 'new'})
    added = None
    if d.get('from') == 'letters':
        if n is None:
            raise ValueError(f'{mid}: from "letters" reads its item\'s letters, and this mask has no item: add strokes')
        added = add_letters(pg_.project, pg_.ch, pg_.pg, mid, by)
        if not added:
            # (none of its letters' ink left out: what Capikoma's code reads as its letters)
            calls.append({'mask': mid, 'n': int(n), 'from': 'letters', 'mode': 'add'})
    elif d.get('from') is not None:
        raise ValueError('from is "letters" (what Capikoma\'s code finds in its item\'s lines, added)')
    if d.get('add'):
        calls.append({'mask': mid, 'pieces': [int(i) for i in d['add']], 'mode': 'add'})
    if d.get('out'):
        calls.append({'mask': mid, 'pieces': [int(i) for i in d['out']], 'mode': 'subtract'})
    if d.get('strokes'):
        calls.append({'mask': mid, 'strokes': d['strokes'], 'mode': 'add'})
    if d.get('erase'):
        calls.append({'mask': mid, 'strokes': d['erase'], 'mode': 'subtract'})
    bad = set(d) - {'grow', 'from', 'add', 'out', 'strokes', 'erase'}
    if bad or not (calls or added):
        raise ValueError(f'{mid}: a change is {{"add":[ids],"out":[ids],"strokes":[{{"points":[[x,y],…],"size":12}}],"erase":[…],"grow":4,"from":"letters"}}'
                         + (f'; not {sorted(bad)}' if bad else ''))
    for c in calls:
        flow.call(pg_, 'ai_mask', c, by)
    P.aimask_mark(pg_.project, pg_.ch, pg_.pg, mid, **{k: meta[k] for k in KEEP if k in meta and k not in ('source', 'held')}, held=True)
    return f'{mid} changed'


def add_letters(project, ch, pg, mid, by=''):
    """A held mask with the ink of its item's letters it leaves out added (letters_left_mask, the doubt's own px), with its item's contour. -> px added (raw)."""
    meta, mp = P.aimask_load(project, ch, pg, mid)
    raw = P.raw_image(P.raw_path(project, ch, pg))
    raw = raw if raw.ndim == 3 else cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    H, W = raw.shape[:2]
    it = _items(project, ch, pg).get(int(meta['n']))
    if it is None:
        return 0
    m = (cv2.resize(mp, (W, H), interpolation=cv2.INTER_AREA) if mp.shape[:2] != (H, W) else mp) > 0
    ink = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) < INK
    left = letters_left_mask(m, ink, it)
    if left.sum() < LEFT_MIN:
        return 0
    add = textmask.grow_mask(left, textmask.item_grow(m.shape, it)).astype(np.uint8) * 255
    if add.shape[:2] != mp.shape[:2]:
        add = cv2.resize(add, (mp.shape[1], mp.shape[0]), interpolation=cv2.INTER_NEAREST)
    new = ((mp > 0) | (add > 0)).astype(np.uint8) * 255
    s = mp.shape[1] / W
    rec = P.aimask_record(new, s, mid, by, f"{meta.get('source') or 'pieces'}+letters", meta.get('n'))
    for k in ('at0', 'by0') + tuple(k_ for k_ in KEEP if k_ != 'source'):
        if k in meta:
            rec[k] = meta[k]
    rec.setdefault('at0', meta.get('at'))
    p = P.aimask_png(project, ch, pg, mid)
    cv2.imwrite(p, new[rec['y']:rec['y'] + rec['h'], rec['x']:rec['x'] + rec['w']]); P.chown(p)
    d = P.load_aimasks(project, ch, pg); d['masks'][mid] = rec; P.save_aimasks(project, ch, pg, d)
    return int(left.sum())


def decide(pg_, a, by=''):
    """masks_decide: each held mask `ok` (queued for Manga LaMa), a change (see `change`; answered with its new picture) or `no` (not text: thrown
    away, its item rejected so the art stays). `rest` "ok": every held one nobody named, queued. -> JSON text."""
    import flow
    want = a.get('masks') or {}
    if not isinstance(want, dict):
        raise ValueError('masks is {"m3":"ok","m4":"no","m5":{"out":[7]}}')
    now = {m['id']: m for m in held(pg_.project, pg_.ch, pg_.pg)}
    rest = [mid for mid in now if mid not in set(map(str, want))] if a.get('rest') == 'ok' else []
    if rest:
        want = {**{mid: 'ok' for mid in rest}, **want}
    queued, changed, no, said = [], [], [], []
    for mid, d in want.items():
        mid = str(mid)
        if mid not in now:
            known = P.load_aimasks(pg_.project, pg_.ch, pg_.pg)['masks'].get(mid)
            said.append(f"{mid}: {'queued already' if known and known.get('state') == 'queued' else 'not held on this page'} (held: {', '.join(now) or 'none'})")
            continue
        try:
            if d in ('ok', True):
                try:
                    flow.call(pg_, 'ai_remove', {'mask': mid}, by)
                except ValueError:
                    if mid in rest:
                        # (nobody's decision and the queue refuses it: a draft as before, review says it with its fix; held, a page would wait forever)
                        P.aimask_mark(pg_.project, pg_.ch, pg_.pg, mid, held=False)
                    raise
                queued.append({'n': now[mid].get('n'), 'mask': mid})
            elif d in ('no', False):
                P.aimask_delete(pg_.project, pg_.ch, pg_.pg, mid)
                n = now[mid].get('n')
                if n is not None and not any(m.get('n') == n and m['id'] != mid for m in P.load_aimasks(pg_.project, pg_.ch, pg_.pg)['masks'].values()):
                    P.detect_reject(pg_.project, pg_.ch, pg_.pg, reject=[int(n)], by=by or 'agent', log=lambda *x: None)
                no.append({'n': n, 'mask': mid})
            elif isinstance(d, dict):
                change(pg_, mid, d, by)
                changed.append(mid)
            else:
                said.append(f'{mid}: "ok", "no" or a change {{"add":[…],"out":[…],"strokes":[…],"erase":[…],"grow":4,"from":"letters"}}')
        except Exception as ex:  # noqa: BLE001
            said.append(f'{mid}: {ex}'[:400])
    # (a mask queued here is marked so when the job saves: not held any more)
    gone = {q['mask'] for q in queued} | {x['mask'] for x in no}
    left = [m['id'] for m in held(pg_.project, pg_.ch, pg_.pg) if m['id'] not in gone]
    out = {'summary': f"{len(queued)} queued for Manga LaMa, {len(changed)} changed (look again: ok, or change once more), {len(no)} not text (the art stays)"
                      + (f"; still held: {', '.join(left)}" if left else '') + (f"; {'; '.join(said)}" if said else ''),
           'queued': queued, 'changed': changed, 'no': no, 'held': left, **({'said': said} if said else {})}
    if changed:
        s = sheet(pg_.project, pg_.ch, pg_.pg, changed)
        out['text'] = s['text']
        out['masks'] = s['masks']
        if s.get('image'):
            out['image'] = s['image']
    return json.dumps(out, ensure_ascii=False)
