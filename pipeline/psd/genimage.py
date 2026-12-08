"""A whole page cleaned (or redrawn) by an image model through OpenRouter: Nano Banana Flash, Nano Banana Pro, GPT Image.

The model returns about a megapixel; the page is bigger. merge_changes keeps the page's own pixels everywhere the model
changed nothing, and takes the model's (enlarged) only where it removed or redrew something, so the page keeps its
resolution. The cost comes from OpenRouter's usage (`usage.cost`, US$), charged to the wallet at the house margin.

Pure parts (merge_changes, MODELS) are unit-tested; edit() calls the network."""
import base64, json, os, urllib.request

import unpaid

import cv2
import numpy as np

# what the person picks, its OpenRouter id and what one call (a zone, or a whole page) costs us in US$, measured
# 2026-10-28 (the price shown in Capikoma is this times the margin). Nano Banana Pro costs the same with low reasoning
# and 1K output asked for: OpenRouter bills it about US$1.63 a call.
MODELS = {
    'nano-banana': {'id': 'google/gemini-3.1-flash-image', 'label': 'Nano Banana Flash', 'usd': 0.07},
    'nano-banana-pro': {'id': 'google/gemini-3-pro-image', 'label': 'Nano Banana Pro', 'usd': 1.63, 'reasoning': 'low', 'image_config': {'image_size': '1K'}},
    'gpt-image': {'id': 'openai/gpt-5.4-image-2', 'label': 'GPT Image', 'usd': 0.23},
}

CLEAN_PROMPT = """This is part of a comic page. Remove the lettering and the printed graphic marks that sit on top of the \
artwork: words in any language, title lettering, logo badges, rating badges and their decorative squares or boxes. \
Repaint the artwork behind them so it continues naturally. Keep everything else exactly as it is: same drawing, \
colours, lines, framing and size. Return only the edited image."""


class Refused(RuntimeError):
    """The model gave no image (its content filter, most often); `usd` is what the attempt still cost."""
    def __init__(self, msg, usd=0.0):
        super().__init__(msg)
        self.usd = usd


def key(root):
    unpaid.check()
    k = os.environ.get('OPENROUTER_API_KEY')
    if k:
        return k.strip()
    return open(os.path.join(root, '.openrouter_key'), encoding='utf-8').read().strip()


def edit(img_bgr, model, root, prompt=None, timeout=300):
    """The page edited by the model -> (image BGR at the model's size, usd it cost us, model id)."""
    m = MODELS[model]
    ok, png = cv2.imencode('.png', img_bgr)
    if not ok:
        raise RuntimeError('could not encode the page')
    body = {
        'model': m['id'],
        'modalities': ['image', 'text'],
        'usage': {'include': True},
        # an image edit needs no long thinking: Nano Banana Pro spent US$1.6 on one crop thinking at the default
        **({'reasoning': {'effort': m['reasoning']}} if m.get('reasoning') else {}),
        **({'image_config': m['image_config']} if m.get('image_config') else {}),
        'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': prompt or CLEAN_PROMPT},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(png.tobytes()).decode()}},
        ]}],
    }
    req = urllib.request.Request((os.environ.get('CAPIKOMA_OPENROUTER_BASE') or 'https://openrouter.ai/api') + '/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Authorization': 'Bearer ' + key(root), 'Content-Type': 'application/json',
                                          'HTTP-Referer': 'https://capichan.com/capikoma', 'X-Title': 'Capikoma'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.load(r)
    if res.get('error'):
        raise RuntimeError(f"OpenRouter: {res['error'].get('message', res['error'])}")
    ch = (res.get('choices') or [{}])[0]
    msg = ch.get('message') or {}
    imgs = msg.get('images') or []
    usd = float((res.get('usage') or {}).get('cost') or 0)
    if not imgs:
        why = ch.get('native_finish_reason') or ch.get('finish_reason') or ''
        refused = 'content' in str(ch.get('finish_reason')) or 'PROHIBITED' in why or 'SAFETY' in why or not msg.get('content')
        raise Refused(f"{m['label']} no devolvió imagen" + (' (filtro de contenido del modelo: prueba por zonas o con otro modelo)' if refused else f": {(msg.get('content') or '')[:200]}"), usd)
    url = imgs[0]['image_url']['url']
    data = base64.b64decode(url.split(',', 1)[1])
    out = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return out, usd or m['usd'], m['id']


def merge_changes(page, edited, thr=28, grow=0.004):
    """The model's picture brought back to the page: enlarged to the page's size, then only where it differs from the
    page (what it removed or redrew, grown a little and feathered) is taken; elsewhere the page's own pixels stay.
    -> (merged BGR, change mask 0..255)."""
    H, W = page.shape[:2]
    big = cv2.resize(edited, (W, H), interpolation=cv2.INTER_CUBIC)
    # compared at the model's own scale (its small shifts and resampling are not changes)
    small = cv2.resize(page, (edited.shape[1], edited.shape[0]), interpolation=cv2.INTER_AREA)
    d = cv2.absdiff(cv2.GaussianBlur(small, (5, 5), 0), cv2.GaussianBlur(edited, (5, 5), 0)).max(axis=2)
    m = (d > thr).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    r = max(2, int(max(H, W) * grow))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    a = cv2.GaussianBlur(m, (0, 0), r / 2).astype(np.float32)[..., None] / 255
    out = (big.astype(np.float32) * a + page.astype(np.float32) * (1 - a)).astype(np.uint8)
    return out, (a[..., 0] * 255).astype(np.uint8)
