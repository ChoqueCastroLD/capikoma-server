"""find_text and clean_selection: the page's text found by Shin3 (Capishot's «Buscar texto con IA» model, here as the
mask model's pieces, textmask.py) as blocks, each with the way to clean it, shown on the page for an agent to look at
and set right; then every block it keeps cleaned in one call. The owner's ask: a page's clean in one pass, as a person
does it in Limpieza, instead of balloon by balloon (Fire Punch c007 p168: 8 balloons in 95 s).

Methods, as Limpieza's bar names them: `globo` (Capishot's Bubble Text Remover, a closed plain balloon), `relleno` (the
plain colour around, no AI), `color` (one flat colour, the block's ground's, over the pieces), `ia` (an AI mask of its
pieces for Manga LaMa on a GPU worker)."""
import json
import os

import cv2
import numpy as np

import flow
import page as P

METHODS = ('globo', 'relleno', 'color', 'ia')
COLOURS = {'globo': (60, 170, 60), 'relleno': (200, 120, 30), 'color': (170, 60, 170), 'ia': (40, 40, 220)}  # BGR
IA_GROW = 4  # an ia block's mask: its pieces this many raw px wider (their antialias and halo), no more
LINE_LONG = 7  # a block of one or two pieces this many times longer than thick: a line of the drawing
PLAIN = 18  # a ground this even (its ring's spread, 0 to 255) is plain: no drawing, no tone under the letters
LIGHT = 200  # a plain ground this light is paper: `relleno`; darker, a colour: `color`


def path_of(pg_):
    return os.path.join(P.proj_dir(pg_.project), '.capikoma', 'selection', pg_.ch, f'{pg_.pg}.json')


def blocks_of(pg_):
    """The page's blocks from the mask model's pieces, one per group, each with its item and its suggested method.
    -> [{id, box, px, pieces, n?, method, why}] in reading order (top to bottom)."""
    import textmask
    got = P.page_pieces(pg_.project, pg_.ch, pg_.pg)
    if got is None:
        raise ValueError('the mask model is not on this server: clean_items instead')
    items = list(flow.items_of(pg_).values())
    own = textmask.owners(got, items) if items else {}
    by_n = {int(it['n']): it for it in items}
    groups = {}
    for p in got.pieces:
        groups.setdefault(int(p.get('group') or p['id']), []).append(p)
    out = []
    for g, ps in groups.items():
        box = [min(p['box'][0] for p in ps), min(p['box'][1] for p in ps), max(p['box'][2] for p in ps), max(p['box'][3] for p in ps)]
        w_, h_ = box[2] - box[0], box[3] - box[1]
        if len(ps) <= 2 and max(w_, h_) >= LINE_LONG * max(1, min(w_, h_)):
            continue  # (a balloon's edge or a panel's line, one long thin piece: no text, Fire Punch c007 p177's 6 and 7)
        ns = [own.get(int(p['id'])) for p in ps if own.get(int(p['id'])) is not None]
        n = max(set(ns), key=ns.count) if ns else None
        it = by_n.get(n) if n is not None else None
        method, why = suggest(pg_, box, it)
        out.append({'id': f'b{g}', 'box': [int(v) for v in box], 'px': int(sum(p.get('area') or 0 for p in ps)),
                    'pieces': [int(p['id']) for p in ps], **({'n': int(n)} if n is not None else {}), 'method': method, 'why': why})
    out.sort(key=lambda b: (b['box'][1], -b['box'][0]))
    return out


def suggest(pg_, box, it):
    """The way to clean a block: a closed balloon's plain inside `globo`; a plain ground `relleno` (paper) or `color`;
    else `ia`. -> (method, why)."""
    import review
    # (a sound effect on the art, or anything on a tone: Manga LaMa; Fire Punch c007 p175's «BAH» went through fills
    # twice and an AI mask by hand after)
    if review.on_tone(pg_.raw, box):
        return 'ia', 'on a tone or the drawing'
    ground, spread = flow.ground_of(pg_.raw, box)
    plain = spread <= PLAIN
    # (a sound in a closed plain balloon, a laugh's «HA HA» in its white: the balloon's, not Manga LaMa's, Fire Punch c007 p182)
    if it is not None and it.get('sfx') and not (it.get('kind') == 'balloon' and plain):
        return 'ia', 'a sound on the art'
    light = float(np.dot(np.asarray(ground, float), [0.114, 0.587, 0.299])) >= LIGHT
    if it is not None and it.get('kind') == 'balloon' and plain:
        try:
            inside = flow.balloon_inside(pg_.raw, it)
        except Exception:  # noqa: BLE001 (no balloon read: a plain ground still)
            inside = None
        if inside is not None:
            return 'globo', 'in a closed balloon, plain inside'
    if plain:
        return ('relleno', 'on plain paper') if light else ('color', 'on one flat colour')
    return 'ia', 'on the drawing or a tone'


def find_text(pg_, a):
    """The blocks, kept for clean_selection, and a picture of the page with each one boxed in its method's colour.
    -> {said, blocks, counts, image}."""
    blocks = blocks_of(pg_)
    p = path_of(pg_)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump({'raw_mtime': os.path.getmtime(P.raw_path(pg_.project, pg_.ch, pg_.pg)), 'blocks': blocks}, open(p, 'w', encoding='utf-8'))
    counts = {m: sum(1 for b in blocks if b['method'] == m) for m in METHODS}
    return {'said': (f"{len(blocks)} blocks found: " + ', '.join(f'{m} {c}' for m, c in counts.items() if c)
                     + '. Look at the picture: drop what is not text, change a block\'s method, add what was missed, then clean_selection '
                       '{"keep":"all","drop":[ids],"methods":{"b3":"ia"},"add":[{"box":[x0,y0,x1,y1],"method":"relleno"}]} cleans them all in one call'),
            'blocks': [{k: b[k] for k in ('id', 'box', 'px', 'n', 'method', 'why') if k in b} for b in blocks], 'counts': counts,
            'image': picture(pg_, blocks)}


def picture(pg_, blocks):
    """The page with each block boxed in its method's colour and named, and the counts on a bar on top: base64 JPEG."""
    import base64
    img = pg_.raw.copy()
    H, W = img.shape[:2]
    t = max(2, round(W / 600))
    for b in blocks:
        x0, y0, x1, y1 = b['box']
        c = COLOURS[b['method']]
        for x in range(x0, x1, 12 * t):
            cv2.line(img, (x, y0), (min(x + 6 * t, x1), y0), c, t)
            cv2.line(img, (x, y1), (min(x + 6 * t, x1), y1), c, t)
        for y in range(y0, y1, 12 * t):
            cv2.line(img, (x0, y), (x0, min(y + 6 * t, y1)), c, t)
            cv2.line(img, (x1, y), (x1, min(y + 6 * t, y1)), c, t)
        label = f"{b['id']} {b['method']}"
        s = 0.45 * t
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, s, max(1, t // 2))
        cv2.rectangle(img, (x0, max(0, y0 - th - 6)), (x0 + tw + 6, y0), c, -1)
        cv2.putText(img, label, (x0 + 3, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, s, (255, 255, 255), max(1, t // 2), cv2.LINE_AA)
    bar = np.full((14 * t + 10, W, 3), 245, np.uint8)
    x = 8
    for m in METHODS:
        n = sum(1 for b in blocks if b['method'] == m)
        txt = f'{m} {n}'
        cv2.putText(bar, txt, (x, 10 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, COLOURS[m], max(1, t // 2), cv2.LINE_AA)
        x += cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, 1)[0][0] + 30 * t
    sheet = np.vstack([bar, img])
    if sheet.shape[1] > 1400:
        f = 1400 / sheet.shape[1]
        sheet = cv2.resize(sheet, (1400, max(1, int(sheet.shape[0] * f))), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode('.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(jpg.tobytes()).decode()


def kept(pg_):
    """The blocks find_text kept for this raw, or None."""
    try:
        d = json.load(open(path_of(pg_), encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return d['blocks'] if d.get('raw_mtime') == os.path.getmtime(P.raw_path(pg_.project, pg_.ch, pg_.pg)) else None


def clean_selection(pg_, a, by=''):
    """The blocks find_text found, as the agent set them, cleaned in one call: `keep` "all" or [ids], `drop` [ids],
    `methods` {id: method}, `add` [{box, method}] for what it missed. Globo, relleno and color at once on the server;
    the ia blocks' masks queued for Manga LaMa together. -> {said, done, failed, waiting}."""
    blocks = kept(pg_)
    if blocks is None:
        raise ValueError('find_text first: it finds the blocks this call cleans')
    by_id = {b['id']: b for b in blocks}
    keep = a.get('keep', 'all')
    ids = list(by_id) if keep == 'all' else [str(x) for x in keep or []]
    unknown = [i for i in ids + [str(x) for x in a.get('drop') or []] + list((a.get('methods') or {}).keys()) if i not in by_id]
    if unknown:
        raise ValueError(f"no block {', '.join(unknown)} (find_text's ids: {', '.join(by_id)})")
    drop = {str(x) for x in a.get('drop') or []}
    todo = []
    for i in ids:
        if i in drop:
            continue
        b = dict(by_id[i])
        m = (a.get('methods') or {}).get(i)
        if m is not None:
            if m not in METHODS:
                raise ValueError(f'{i}: method is one of {", ".join(METHODS)}')
            b['method'] = m
        todo.append(b)
    for k, x in enumerate(a.get('add') or []):
        if x.get('method') not in METHODS or not isinstance(x.get('box'), list) or len(x['box']) != 4:
            raise ValueError(f'add: [{{"box":[x0,y0,x1,y1],"method":"{"|".join(METHODS)}"}}]')
        todo.append({'id': f'add{k + 1}', 'box': [int(v) for v in x['box']], 'method': x['method'], 'pieces': [], **({'n': int(x['n'])} if x.get('n') is not None else {})})
    done, failed, skipped, masks = [], [], [], []
    ia = [b for b in todo if b['method'] == 'ia']
    for b in [b for b in todo if b['method'] != 'ia']:
        frag = {'fragment': b['n']} if b.get('n') is not None else {}
        try:
            if b['method'] == 'globo':
                got = str(pg_.run('bubble_clean', {'box': b['box'], **frag}))
                if got.startswith('not done') or 'letters are left' in got:
                    # (not a plain closed balloon after all, or letters left touching its outline: its plain colour around)
                    got = str(pg_.run('clean_zone', {'shapes': [grown(b['box'])], 'method': 'fill', **frag}))
            else:
                got = str(pg_.run('clean_zone', {'shapes': [grown(b['box'])], 'method': 'fill' if b['method'] == 'relleno' else 'flat', **frag}))
            (skipped if got.startswith('nothing changed') else failed if got.startswith('not done') or 'refused' in got.lower() else done).append(f"{b['id']} {b['method']}: {got[:160]}")
        except (Exception, SystemExit) as e:  # noqa: BLE001 (one block that fails leaves the others)
            failed.append(f"{b['id']} {b['method']}: {e}")
    for b in ia:
        try:
            # (tight round the letters, a few px of halo: the box's or the item's wider reach had Manga LaMa draw a
            # second head where ZT was, Fire Punch c007 p177)
            spec = {'pieces': b['pieces'], 'grow': IA_GROW} if b['pieces'] else {'shapes': [grown(b['box'])]}
            if b.get('n') is not None:
                spec['n'] = b['n']
            meta, _, _ = P.aimask_make(pg_.project, pg_.ch, pg_.pg, pg_.raw, pg_.full_clean(), dict(spec, mode='new'), by)
            pg_.run('ai_remove', {'mask': meta['id']})
            masks.append(meta['id'])
            done.append(f"{b['id']} ia: mask {meta['id']} queued for Manga LaMa")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            failed.append(f"{b['id']} ia: {e}")
    said = f"{len(done)} of {len(todo)} blocks cleaned" + (f", {len(masks)} waiting for Manga LaMa" if masks else '') \
        + (f", {len(skipped)} with nothing to clean (clean already)" if skipped else '') \
        + (f"; failed: {'; '.join(failed)}" if failed else '') + '. Then review (art_lost, leftovers) and look at raw | clean.'
    return {'said': said, 'done': done, 'failed': failed, 'waiting': masks, **({'skipped': skipped} if skipped else {})}


def grown(box, k=4):
    """A block's box a few px wider: its letters' antialiasing in."""
    return [box[0] - k, box[1] - k, box[2] + k, box[3] + k]
