"""One vision call with structured output to the model a step is set to: Claude (Anthropic SDK, fast mode and the
prompt cache when asked), DeepSeek (`deepseek-…`, its own Anthropic-compatible Messages API by plain HTTP) or any
OpenRouter model, written `or:<provider>/<model>` (Gemini, Kimi...). -> (parsed JSON, usage for ai-spend.jsonl: tokens,
and `usd` + `model` when the provider reports its own cost or Capikoma's prices don't have it)."""
import base64, json, os, re, time, urllib.error, urllib.request

import unpaid

ROOT = os.environ.get('CAPIKOMA_ROOT', '/data')


def _b64(p):
    return base64.standard_b64encode(open(p, 'rb').read()).decode()


def _mime(p):
    return 'image/jpeg' if p.lower().endswith(('.jpg', '.jpeg')) else 'image/png'


def is_openrouter(model):
    return str(model).startswith('or:')


def normalized_boxes(model):
    """Gemini answers boxes on a 0-1000 grid whatever the prompt asks."""
    return is_openrouter(model) and 'gemini' in model


def is_deepseek(model):
    return str(model).startswith('deepseek-')


# DeepSeek V4.1 Flash (`deepseek-flash`), USD per million tokens: input, output, input read from its context cache
DS_PRICE = (0.30, 1.20, 0.03)
# (the model APIs' base: another server's, Capikoma's own for its app on a PC: aiproxy.rs)
DS_BASE = os.environ.get('CAPIKOMA_DEEPSEEK_BASE') or 'https://api.deepseek.com/anthropic'
OR_BASE = os.environ.get('CAPIKOMA_OPENROUTER_BASE') or 'https://openrouter.ai/api'
DS_URL = DS_BASE + '/v1/messages'
# answers worth a short wait and another try (rate limit, overloaded, the provider's own failure)
RETRY_HTTP = (429, 500, 502, 503, 504, 529)


class Answered(RuntimeError):
    """A call that came back, and cost, with an answer that can't be used (no JSON, a refusal): its usage goes with it,
    so what it cost is still charged."""

    def __init__(self, message, usage):
        super().__init__(message)
        self.usage = usage


def call(model, images, prompt, schema, effort='low', fast=False, cached_prefix=None, max_tokens=16000, timeout=600):
    """`cached_prefix`: text the same for many calls (the work's rules), sent first and marked for the cache.
    `effort` `off`: no thinking (DeepSeek, Claude Haiku and Sonnet; Opus takes low at least)."""
    if is_openrouter(model):
        return _openrouter(model[3:], images, prompt, schema, effort, cached_prefix, max_tokens, timeout)
    if is_deepseek(model):
        return _deepseek(model, images, prompt, schema, effort, cached_prefix, max_tokens, timeout)
    import page
    content = []
    if cached_prefix:
        content.append({'type': 'text', 'text': cached_prefix, 'cache_control': {'type': 'ephemeral'}})
    content += [{'type': 'image', 'source': {'type': 'base64', 'media_type': _mime(p), 'data': _b64(p)}} for p in images]
    content.append({'type': 'text', 'text': prompt})
    effort, thinking = claude_effort(model, effort)
    kw = dict(model=model, max_tokens=max_tokens, messages=[{'role': 'user', 'content': content}],
              output_config={'effort': effort, 'format': {'type': 'json_schema', 'schema': schema}}, **thinking)
    if not model.startswith('claude-haiku'):
        kw.update(betas=['server-side-fallback-2026-07-01'], fallbacks='default')
        resp = page.ai_client().beta.messages.create(fast=fast, **kw)
    else:
        resp = page.ai_client().messages.create(**kw)
    usage = dict(page.usage_of(resp), model=model)
    if resp.stop_reason == 'refusal':
        raise Answered(f'{model} declined', usage)
    try:
        return json.loads(next(b.text for b in resp.content if b.type == 'text')), usage
    except (StopIteration, ValueError):
        raise Answered(f'{model}: no JSON in its answer ({resp.stop_reason})', usage) from None


def claude_effort(model, effort):
    """`off` on Claude: no thinking where the model allows it (Haiku 5.5 `disabled`, Sonnet 5.5 `between_tools`, at low
    effort), else its least, low. -> (effort, the request's `thinking` if any, as keywords)."""
    if effort != 'off':
        return effort, {}
    if model.startswith('claude-haiku-5'):
        return 'low', {'thinking': {'type': 'disabled'}}
    if model.startswith('claude-sonnet-5-5'):
        return 'low', {'thinking': {'type': 'between_tools'}}
    return 'low', {}


def warm(model, cached_prefix, schema, effort='low'):
    """The cached prefix written once before many calls start side by side (calls that start together all miss the
    cache): the same prefix and output format, one token out. -> usage."""
    if is_deepseek(model):
        return _deepseek(model, [], 'Answer {}.', schema, effort, cached_prefix, 1, 60, parse=False)[1]
    import page
    content = [{'type': 'text', 'text': cached_prefix, 'cache_control': {'type': 'ephemeral'}}, {'type': 'text', 'text': 'Answer {}.'}]
    # (the same effort and thinking as the calls that read it: they are part of what is cached)
    effort, thinking = claude_effort(model, effort)
    resp = page.ai_client().messages.create(model=model, max_tokens=1, messages=[{'role': 'user', 'content': content}],
                                            output_config={'effort': effort, 'format': {'type': 'json_schema', 'schema': schema}}, **thinking)
    return dict(page.usage_of(resp), model=model)


def json_in(text):
    """The JSON object or list in a model's text: fenced, or after a few words."""
    m = re.search(r'```(?:json)?\s*(.*?)```', text, re.S)
    text = m.group(1) if m else text
    i = min([k for k in (text.find('{'), text.find('[')) if k >= 0] or [0])
    return json.JSONDecoder().raw_decode(text[i:])[0]


def _deepseek(model, images, prompt, schema, effort, cached_prefix, max_tokens, timeout, parse=True):
    """DeepSeek's Messages API takes Claude's request but not its output format: the schema goes in the words and the
    JSON is read from the text. A rate limit or an overloaded answer: a short wait and another try, twice."""
    content = []
    if cached_prefix:
        content.append({'type': 'text', 'text': cached_prefix, 'cache_control': {'type': 'ephemeral'}})
    content += [{'type': 'image', 'source': {'type': 'base64', 'media_type': _mime(p), 'data': _b64(p)}} for p in images]
    content.append({'type': 'text', 'text': prompt + '\n\nAnswer with only one JSON object that follows this JSON Schema, nothing before or after it:\n'
                    + json.dumps(schema, ensure_ascii=False)})
    body = {'model': model, 'max_tokens': max_tokens, 'messages': [{'role': 'user', 'content': content}]}
    body.update({'thinking': {'type': 'disabled'}} if effort == 'off' else {'output_config': {'effort': effort}})
    unpaid.check()
    key = os.environ.get('DEEPSEEK_API_KEY') or open(os.path.join(ROOT, '.deepseek_key'), encoding='utf-8').read().strip()
    req = urllib.request.Request(DS_URL, data=json.dumps(body).encode(), headers={
        'x-api-key': key, 'anthropic-version': '2023-06-01', 'Content-Type': 'application/json', 'User-Agent': 'Capikoma'})
    retries = 0
    while True:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                res = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_HTTP or retries >= 2:
                raise RuntimeError(f'DeepSeek {model}: HTTP {e.code} {e.read().decode(errors="replace")[:300]}') from None
            wait = e.headers.get('retry-after')
            time.sleep(min(float(wait), 20) if wait and wait.replace('.', '', 1).isdigit() else 2 + 3 * retries)
            retries += 1
    u = res.get('usage') or {}
    cr = u.get('cache_read_input_tokens') or 0
    usage = {'input': u.get('input_tokens', 0), 'output': u.get('output_tokens', 0), 'model': model,
             'usd': (u.get('input_tokens', 0) * DS_PRICE[0] + u.get('output_tokens', 0) * DS_PRICE[1] + cr * DS_PRICE[2]) / 1e6}
    if cr:
        usage['cache_read'] = cr
    if retries:
        usage['retries'] = retries
    if not parse:
        return None, usage
    text = ''.join(b.get('text') or '' for b in res.get('content') or [] if b.get('type') == 'text')
    try:
        return json_in(text), usage
    except ValueError:
        raise Answered(f'DeepSeek {model}: no JSON in its answer ({res.get("stop_reason")}): {text[:200]!r}', usage) from None


def _openrouter(model, images, prompt, schema, effort, cached_prefix, max_tokens, timeout):
    content = []
    if cached_prefix:
        content.append({'type': 'text', 'text': cached_prefix, 'cache_control': {'type': 'ephemeral'}})
    content += [{'type': 'image_url', 'image_url': {'url': f'data:{_mime(p)};base64,{_b64(p)}'}} for p in images]
    content.append({'type': 'text', 'text': prompt})
    body = {'model': model, 'messages': [{'role': 'user', 'content': content}], 'max_tokens': max_tokens,
            'usage': {'include': True}, 'reasoning': {'effort': effort},
            'response_format': {'type': 'json_schema', 'json_schema': {'name': 'out', 'strict': True, 'schema': schema}}}
    unpaid.check()
    key = os.environ.get('OPENROUTER_API_KEY') or open(os.path.join(ROOT, '.openrouter_key'), encoding='utf-8').read().strip()
    req = urllib.request.Request(OR_BASE + '/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json',
                                          'HTTP-Referer': 'https://capichan.com/capikoma', 'X-Title': 'Capikoma', 'User-Agent': 'curl/8'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.load(r)
    if res.get('error'):
        raise RuntimeError(f"OpenRouter {model}: {res['error'].get('message', res['error'])}")
    u = res.get('usage') or {}
    usage = {'input': u.get('prompt_tokens', 0), 'output': u.get('completion_tokens', 0), 'usd': float(u.get('cost') or 0), 'model': 'or:' + model}
    text = ((res.get('choices') or [{}])[0].get('message') or {}).get('content') or ''
    try:
        return json_in(text), usage
    except ValueError:
        raise Answered(f'OpenRouter {model}: no JSON in its answer: {text[:200]!r}', usage) from None
