"""Capibot's harness (src/capibot.rs starts it, one per run): one DeepSeek V4.1 Flash loop whose only tools are the agent
API's operations, each one HTTP call (or a few, as the outside agents' v.sh helpers make them) to this same server with
the run's token, plus `buscar`, a short web search for the translation (titles and excerpts only, `SEARCH_MAX` a run).
Nothing else: no shell, no files, no code, no downloads, no other agents; the only addresses it fetches are this
server's agent API and the pictures it answers.

stdin: the run's order (capibot.rs `order`: base, token, p, ch, pages, parte, modo, run, title, by, cap, instructions), one
line; then a line for each message a person writes in the run's conversation (`{"say": {who, text, at, charged, cap}}`),
read between turns and put in the conversation as that person's words.
stdout: a line for each thing it says in the conversation (`{"say": text, "page"}`: decir, and its last reply), the page
it's on when it changes (`{"at": page}`), the mode a person changed it to (`{"modo"}`), and one `{"end": {...}}` line at
the end (`stopped`: a person asked it to stop in the conversation). Every model call and search is charged as it returns: its spend line in
the work's ai-spend.jsonl (`what: capibot`, the scan's wallet and Capibot's payer from the environment), which the server
reads against the run's cap and the scan's balance."""
import base64, json, os, queue, re, sys, threading, time, urllib.error, urllib.parse, urllib.request

ROOT = os.environ.get('CAPIKOMA_ROOT', '/data')
MODEL = 'deepseek-flash'
DS_URL = (os.environ.get('CAPIKOMA_DEEPSEEK_BASE') or 'https://api.deepseek.com/anthropic') + '/v1/messages'
# DeepSeek V4.1 Flash, USD per million tokens: input, output, input read from its cache (llmcall.DS_PRICE)
DS_PRICE = (0.30, 1.20, 0.03)
SEARCH_URL = (os.environ.get('CAPIKOMA_OPENROUTER_BASE') or 'https://openrouter.ai/api') + '/v1/chat/completions'
SEARCH_MODEL = 'google/gemini-2.5-flash-lite'
SEARCH_MAX = 5
TURNS_MAX = 70
AGENT = 'Capibot (DeepSeek V4.1 Flash)'
# what a tool answers in words, at most (a chapter's guide is the one long answer: it's whole)
TEXT_MAX = 14000
GUIDE_MAX = 120000
# pictures kept in the conversation: older ones go (their words stay); the raws of the pages apart, a chapter's worth
IMAGES_KEPT = 10
RAWS_KEPT = 24
# what one answer may be (a page's guion in one call can be long)
MAX_TOKENS = 16000
RETRY_HTTP = (429, 500, 502, 503, 504, 529)
# what review says that a run never ends with while it can fix it: a text over another (onto, with its move) and English
# left in a Spanish page (english); Hiyoku p010's items 15 and 16, p012's FU WA HA HA HA HA!! (bot6's run)
MUST_FIX = ('onto', 'english')
# the times the end is held for them, at most (a fix that doesn't take is said in the reply, not looped)
FIX_HOLDS = 2
# a text set by hand (edit_text's size, place, face or turn) this many times in a run at most: page_auto set it by the
# raw's measures, and each try is one of the page's 5 rounds (bot11's runs: ¡TOC! at 357, 260, then 190; ¡SNIF! at 160,
# 120, 110 and moved 70 px, both left worse than page_auto had them, their pages out of rounds)
HAND_EDITS = 2
HAND_KEYS = ('size', 'dx', 'dy', 'font', 'angle', 'rotate', 'hscale')


def _s(desc, props, req=()):
    return {'type': 'object', 'properties': props, 'required': list(req)}


PG = {'type': 'string', 'description': 'la página, como la nombra la guía (p001)'}
BOX = {'type': 'array', 'items': {'type': 'number'}, 'description': '[x0, y0, x1, y1] en px de la raw'}
PAGES = {'type': 'string', 'description': '"all", "p003,p007" o "p003..p007"'}

# The tools: the agent API's operations, named as the outside agents' helpers (v.sh) where the guide names them.
# name -> (description, schema)
TOOLS = {
    'guia': ('La guía de UNA página (GET /?pg=…): la receta, las reglas, las etiquetas y sus ítems. Llámala al empezar cada página: '
             'trabajas una página a la vez, nunca el capítulo entero.', _s('', {'pg': PG}, ['pg'])),
    'raw': ('La raw de una página (GET view?view=raw).', _s('', {'pg': PG, 'w': {'type': 'integer'}}, ['pg'])),
    'vzoom': ('Una caja de una página de cerca (GET view): la raw o una vista (clean, es).',
              _s('', {'pg': PG, 'box': BOX, 'view': {'type': 'string', 'enum': ['raw', 'clean', 'es', 'en', 'pt']}, 'w': {'type': 'integer'}}, ['pg', 'box'])),
    'guion': ('El guion de una página: text (cada entrada «ETIQUETA: palabras», separadas por una línea vacía) y pins (el ítem de cada entrada) con PUT script; '
              'o, si ya tiene guion, ops por entradas sin reescribirla: [{"op":"set","entry":3,"text":"…"},{"op":"add","item":16,"text":"…"},{"op":"remove","entry":5}] '
              '(en una op, text lleva solo las palabras; la etiqueta va en tag).',
              _s('', {'pg': PG, 'text': {'type': 'string'}, 'pins': {'type': 'array'}, 'ops': {'type': 'array', 'items': {'type': 'object'}}, 'dry': {'type': 'boolean'}}, ['pg'])),
    'lama': ('Espera hasta 85 s a que llegue Manga LaMa a la página (GET lama), y dice qué espera todavía.', _s('', {'pg': PG}, ['pg'])),
    'mirar': ('La página al lado de su raw (GET compare): cómo quedó. Mírala así antes de terminarla.', _s('', {'pg': PG, 'box': BOX}, ['pg'])),
    'terminar': ('Terminaste UNA página (POST done con su pg): lo que hiciste y lo que queda, en una frase. Recién después pasas a la siguiente.',
                 _s('', {'pg': PG, 'said': {'type': 'string'}}, ['pg', 'said'])),
    'pagina': ('Una página: sus capas y textos (GET page) o dónde está (GET status, n opcional para unos ítems).',
               _s('', {'pg': PG, 'what': {'type': 'string', 'enum': ['page', 'status']}, 'n': {'type': 'string'}}, ['pg'])),
    'medir': ('Una medida, sin cambiar nada (POST measure): detect, review, match_font, ai_mask, text_pieces, masks…', _s('', {'pg': PG, 'name': {'type': 'string'}, 'args': {'type': 'object'}}, ['pg', 'name'])),
    'herramientas': ('Herramientas de Capikoma en una página, en orden, en un trabajo (POST tools): [{"name":"edit_text","input":{…}}].',
                     _s('', {'pg': PG, 'calls': {'type': 'array', 'items': {'type': 'object'}}}, ['pg', 'calls'])),
    'comentar': ('Un comentario en la página (POST notes), rect opcional en px de la raw.', _s('', {'pg': PG, 'text': {'type': 'string'}, 'rect': BOX}, ['pg', 'text'])),
    'preguntar': ('Una pregunta a la persona con 2 a 4 opciones (POST preguntar); cautious: la opción que no gasta ni pisa nada. '
                  'review: la corrida de revisión del glosario de Traducir con IA de la que trata. Sin pg: sobre la obra (las Reglas). '
                  'squares: los cuadrados de Relleno generativo de esa página, todos en una pregunta ([[x0,y0,x1,y1], …] en px de la raw, '
                  'cada uno nombrado en la pregunta por su número): el servidor pone las opciones (todos, cada uno, ninguno).',
                  _s('', {'pg': PG, 'question': {'type': 'string'}, 'options': {'type': 'array', 'items': {'type': 'string'}}, 'cautious': {'type': 'integer'},
                          'review': {'type': 'integer'}, 'obra': {'type': 'boolean'}, 'squares': {'type': 'array', 'items': BOX}}, ['question'])),
    'respuesta': ('La respuesta a tu pregunta (GET preguntar), esperando hasta 85 s.', _s('', {'id': {'type': 'integer'}}, ['id'])),
    'relleno_generativo': ('Relleno generativo (POST genfill; pago, el último recurso): el cuadrado alrededor de box repintado. Solo con ask, el id de tu pregunta '
                           'con squares sobre esta página, y solo los cuadrados que su respuesta permite (allowed), cada uno una vez, con su box.',
                           _s('', {'pg': PG, 'box': BOX, 'prompt': {'type': 'string'}, 'ask': {'type': 'integer'}}, ['pg', 'box', 'ask'])),
    'aprobar': ('Aprobar un paso de la página (POST approve): step el idioma base si no se dice, o clean. Solo con ask, tu pregunta sobre esta página respondida que sí.',
                _s('', {'pg': PG, 'step': {'type': 'string'}, 'ask': {'type': 'integer'}}, ['pg', 'ask'])),
    'reglas': ('Cambiar las Reglas de la obra (PUT rules, el formulario de Reglas): changes [{"path","value"}]. Solo con ask, tu pregunta sobre la obra respondida que sí.',
               _s('', {'changes': {'type': 'array', 'items': {'type': 'object'}}, 'ask': {'type': 'integer'}}, ['changes', 'ask'])),
    'replicar': ('Replicar tipeo de la página entera a otro idioma (POST replicate): cada entrada del guion de ese idioma, como el texto del idioma base de su ítem.',
                 _s('', {'pg': PG, 'to': {'type': 'string'}}, ['pg', 'to'])),
    'decir': ('Un mensaje corto en el chat de la persona, en español llano: lo que empiezas o terminas en una página, una respuesta a lo que te escribió. '
              'Es lo único que la persona lee mientras trabajas (lo demás que escribes no lo ve).',
              _s('', {'texto': {'type': 'string'}, 'pg': PG}, ['texto'])),
    'saltar': ('Deja fuera de este trabajo una o más páginas que la persona te pidió saltar: ninguna herramienta vuelve a ellas.',
               _s('', {'pages': PAGES}, ['pages'])),
    'modo': ('Cambia el modo del trabajo cuando la persona lo pide en el chat: rapido o calidad. El tope de gasto no cambia.',
             _s('', {'modo': {'type': 'string', 'enum': ['rapido', 'calidad']}}, ['modo'])),
    'recordar': ('Guarda en tu memoria de este scan algo general que su gente te enseñó y vale para otras corridas: una preferencia, una corrección, '
                 'una convención de la obra («usamos ¡JA! en vez de ¡JAJA!», «el SFX siempre en negro grueso»). Corto, en sus palabras. obra: solo de esta obra. '
                 'Nunca algo de una sola vez, ni claves, contraseñas, correos o datos de alguien. El servidor le dice a la persona que lo recordarás.',
                 _s('', {'texto': {'type': 'string'}, 'obra': {'type': 'boolean'}}, ['texto'])),
    'olvidar': ('Borra de tu memoria de este scan lo que la persona te pide olvidar (con sus palabras: «lo de ¡JA!»).',
                _s('', {'texto': {'type': 'string'}}, ['texto'])),
    'parar': ('Te detienes ya porque la persona te lo pidió en el chat: lo hecho queda hecho. Con lo que hiciste y lo que faltó, en una frase.',
              _s('', {'said': {'type': 'string'}}, ['said'])),
    'buscar': (f'Búsqueda web corta, solo para traducir (un nombre, un término, una referencia): títulos y fragmentos. Como mucho {SEARCH_MAX} en todo el trabajo.',
               _s('', {'query': {'type': 'string'}}, ['query'])),
}


# the conversation's own tools: words to the person and the run's course (no call to the API)
CHAT_TOOLS = {'decir', 'saltar', 'modo', 'parar', 'recordar', 'olvidar'}

# what the chat shows while a tool runs, by tool (`{"busy"}`: the line under its last message, never a silent wait)
BUSY = {'guia': 'Leyendo la guía de {pg}', 'raw': 'Mirando la raw de {pg}', 'vzoom': 'Mirando {pg} de cerca', 'guion': 'Escribiendo el guion de {pg}',
        'lama': 'Esperando a Manga LaMa en {pg}', 'mirar': 'Mirando cómo quedó {pg}', 'terminar': 'Terminando {pg}', 'pagina': 'Leyendo {pg}',
        'medir': 'Midiendo {pg}', 'herramientas': 'Trabajando en {pg}', 'comentar': 'Comentando {pg}', 'preguntar': 'Preguntándote',
        'respuesta': 'Esperando tu respuesta', 'relleno_generativo': 'Relleno generativo en {pg}', 'aprobar': 'Aprobando {pg}', 'reglas': 'Cambiando las Reglas',
        'replicar': 'Replicando {pg}', 'buscar': 'Buscando en la web'}
THINKING = 'Capibot está pensando'

# a person asking where it goes («anda a la página 2», «ve a la 5», «pasa a p007») and what it spent («¿cuánto llevas?»)
GO_TO = re.compile(r'\b(?:anda|and[áa]|ve|vete|ir|vamos|pasa|p[áa]sate|vuelve|volv[ée]|empieza|empez[áa]|sigue|segu[íi]|haz|hac[ée]|cambia)\b'
                   r'[^0-9]{0,30}?(?:\bp[áa]g(?:ina|\.)?\s*|\bp(?=\d)|\bla\s+)0*(\d{1,4})\b', re.I)
SPENT = re.compile(r'cu[áa]nto\s+(?:llevas|lleva|vas|va|has\s+gastado|gastaste|gast[óo]|cuesta|cost[óo]|llevamos)|\bgasto\b|\bgastado\b', re.I)


# a sentence about what it spent: a sum in dollars, or «llevo / gasté» with a cap or a cost
SPENT_SAID = re.compile(r'US\$\s*\d|\d\s*(?:d[óo]lares|usd)\b|\b(?:llevo|gast[ée]|gastado|tope)\b', re.I)
# the tools that only look: no start on a page
LOOKS = {'guia', 'raw', 'mirar', 'vzoom', 'buscar', 'reglas', 'respuesta', 'preguntar'}


def money(v):
    return f'US${max(float(v or 0), 0.0):.2f}'


def pages_es(said):
    """A run's pages in words, as the chat says them: «todo el capítulo», «p003», «p001 a p004», «p001, p003»."""
    said = (said or 'all').strip()
    if said == 'all':
        return 'todo el capítulo'
    return ', '.join(' a '.join(x.strip() for x in part.split('..')) for part in said.split(','))


# the tools that change pages (the guide read before them is older than the pages)
WRITES = {'guion', 'herramientas', 'relleno_generativo', 'aprobar', 'reglas', 'replicar'}


def tool_list():
    return [{'name': n, 'description': d, 'input_schema': s} for n, (d, s) in TOOLS.items()]


class Api:
    """The agent API of this server, with the run's token: the one place this harness reaches."""

    def __init__(self, base, token, p, ch):
        self.base, self.token, self.p, self.ch = base.rstrip('/'), token, p, ch
        u = urllib.parse.urlsplit(self.base)
        self.origin = f'{u.scheme}://{u.netloc}'

    def q(self, **kw):
        d = {'p': self.p, 'ch': self.ch}
        d.update({k: v for k, v in kw.items() if v not in (None, '')})
        return urllib.parse.urlencode(d)

    def call(self, method, path, query='', body=None, timeout=300):
        """-> (status, parsed JSON or bytes)."""
        url = f'{self.base}{path}' + (f'?{query}' if query else '')
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
        h = {'Authorization': f'Bearer {self.token}', 'X-Capikoma-Agent': AGENT, 'User-Agent': AGENT}
        if data is not None:
            h['Content-Type'] = 'application/json; charset=utf-8'
        req = urllib.request.Request(url, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                st, raw, ct = r.status, r.read(), r.headers.get('content-type', '')
        except urllib.error.HTTPError as e:
            st, raw, ct = e.code, e.read(), e.headers.get('content-type', '')
        if 'json' in ct:
            try:
                return st, json.loads(raw)
            except ValueError:
                pass
        return st, raw

    def picture(self, url):
        """A picture the API answered (a signed address of this server's): its JPEG bytes, or None. Nothing else is fetched."""
        if not isinstance(url, str) or not url.startswith(self.origin + '/') or '/agent/v1/' not in url:
            return None
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': AGENT}), timeout=90) as r:
                return r.read()
        except Exception:  # noqa: BLE001
            return None


def text_block(v, most=TEXT_MAX):
    t = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, separators=(',', ':'))
    if len(t) > most:
        t = t[:most] + f'\n… (cortado: {len(t)} letras)'
    return {'type': 'text', 'text': t}


def image_block(b, label=''):
    out = []
    if label:
        out.append({'type': 'text', 'text': label})
    out.append({'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg', 'data': base64.standard_b64encode(b).decode()}})
    return out


def raw_block(b, pg):
    """A page's raw: its picture marked as a raw, so it stays in the conversation longer than a zoom (prune_images)."""
    out = image_block(b, f'{pg}:')
    out[-1]['_raw'] = pg
    return out


def urls_in(v, key='image_url'):
    """Every `image_url` in an answer, with the page it's about when it says one."""
    out = []

    def walk(x, pg=None):
        if isinstance(x, dict):
            pg = x.get('page') if isinstance(x.get('page'), str) else pg
            for k, y in x.items():
                if k == key and isinstance(y, str):
                    out.append((pg, y))
                else:
                    walk(y, k if re.fullmatch(r'p\d+.*', str(k)) else pg)
        elif isinstance(x, list):
            for y in x:
                walk(y, pg)
    walk(v)
    return out


def emit(v):
    """A line to the server (capibot.rs `heard`)."""
    print(json.dumps(v, ensure_ascii=False), flush=True)


class Run:
    def __init__(self, order, api=None, search=None, spend=None, inbox=None, out=None):
        self.o = order
        self.api = api or Api(order['base'], order['token'], order['p'], order['ch'])
        self.searches = 0
        self.last_run = None
        self.translate_run = None
        self.done = False
        self.search_fn = search or openrouter_search
        # what the run already has: each raw's picture (sent once, again only from here), the guide's pages and whether
        # anything changed since it was read
        self.raws = {}
        self.raws_shown = set()
        self.guide_pages = None
        self.changed = False
        self.spend = spend or (lambda usage, what: log_spend(order, usage, what))
        # its questions: id -> the question (what's still open at the end is said)
        self.asked = {}
        # whether the end was held once for the items it left with no text
        self.checked_end = False
        self.fix_holds = 0
        # (page, item) -> the times its text was set by hand
        self.hand = {}
        # the conversation: the people's messages as they come (the server's lines), what goes out, the pages a person
        # asked it to skip, the page it's on, and its words when a person asked it to stop
        self.inbox = inbox if inbox is not None else queue.Queue()
        self.out = out or emit
        self.skipped = set()
        # the pages it ended (terminar): one at a time, the next only after
        self.finished = set()
        self.page = None
        self.stopped = None
        # who wrote last in the conversation (what it learns from them is theirs)
        self.last_who = None
        # what the chat says it's doing now (`busy`), and the page a person sent it to: the next chapter tool goes there
        self.busy = None
        self.focus = None
        # the page its greeting said it starts on, until a tool works on it; the model turn the harness said what it spent at
        self.first = None
        self.turn = 0
        self.spent_at = None

    @staticmethod
    def pick(names, said):
        """The chapter's pages a list names: «all», or pages and ranges «a..b» by commas."""
        said = (said or 'all').strip()
        if said == 'all':
            return list(names)
        keep = []
        for part in said.split(','):
            a, _, b = part.strip().partition('..')
            if b and a in names and b in names:
                i, j = sorted((names.index(a), names.index(b)))
                keep += names[i:j + 1]
            elif a in names:
                keep.append(a)
        return [n for n in names if n in keep]

    def pages_of(self, said):
        """The pages `said` names, never outside the run's own (what the person asked for) nor among the skipped ones:
        the model asking for «all» or another page gets the run's."""
        st, d = self.api.call('GET', '/pages', self.api.q())
        names = [x['page'] for x in (d.get('pages') or [])] if isinstance(d, dict) else []
        run = self.pick(names, self.o.get('pages'))
        got = self.pick(names, said) if said else run
        return [n for n in got if n in run and n not in self.skipped]

    def scoped(self):
        """The run is on some pages of the chapter, not all of it."""
        return (self.o.get('pages') or 'all').strip() != 'all'

    def pages_said(self, given, keep_focus=False):
        """The pages a chapter tool works on: those given, else the run's, always within the run's and less the ones a
        person asked it to skip. `keep_focus`: a read (the guide) of all of them, the page it was sent to still next."""
        if self.focus and not keep_focus and (not given or given == 'all'):
            # (a person sent it to a page: the next chapter tool is there alone)
            pg, self.focus = self.focus, None
            return pg
        if self.scoped() or self.skipped:
            return ','.join(self.pages_of(given))
        return given or 'all'

    def at(self, a):
        """The page a call is about, told when it changes (its face moves there on the screens)."""
        pg = a.get('pg') if isinstance(a.get('pg'), str) else None
        if not pg and isinstance(a.get('pages'), str) and a['pages'] not in ('', 'all'):
            got = self.pages_of(a['pages'])
            pg = got[0] if got else None
        if pg and pg != self.page:
            self.page = pg
            self.out({'at': pg})

    def heard(self, msgs):
        """The people's messages that came since the last turn, in the conversation as their words (on the last user
        message: the turn's tool results). -> how many."""
        got = []
        while True:
            try:
                got.append(self.inbox.get_nowait())
            except queue.Empty:
                break
        if not got:
            return 0
        lines = []
        for m in got:
            lines += self.answered_now(m)
            spent = ''
            if m.get('cap'):
                spent = f' (llevas US${float(m.get("charged") or 0):.2f} de un tope de US${float(m["cap"]):.2f})'
            lines.append(f'{m.get("who") or "La persona"} te escribe en el chat{spent}: «{str(m.get("text") or "")[:1000]}»')
        said = ('\n'.join(lines) + '\n\nRespóndele ahora con decir, corto y en español, y haz lo que pide si está dentro de tus herramientas y '
                'de este trabajo (detenerte: parar; saltar páginas: saltar; otro modo: modo; otra página: ve a ella). Tu tope de gasto y '
                'la obra no cambian: si pide algo que no puedes, dile por qué. Después sigue con lo que queda.')
        trace(self.o, {'heard': [m.get('text') for m in got]})
        self.last_who = got[-1].get('who') or self.last_who
        last = msgs[-1] if msgs and msgs[-1].get('role') == 'user' else None
        if last is None:
            msgs.append({'role': 'user', 'content': said})
        elif isinstance(last['content'], str):
            last['content'] = last['content'] + '\n\n' + said
        else:
            last['content'] = list(last['content']) + [{'type': 'text', 'text': said}]
        return len(got)

    def answered_now(self, m):
        """What a message asks that the harness answers itself, at once and exactly: what it spent (the chat's header's
        number), and a page to go to (within its pages it goes, outside them it says so). -> lines for the model."""
        text = str(m.get('text') or '')
        out = []
        if SPENT.search(text) and m.get('cap'):
            self.say(f'Llevo {money(m.get("charged"))} de un tope de {money(m["cap"])}.')
            self.spent_at = self.turn
            out.append('(Ya le dijiste cuánto llevas, con el número de su pantalla: no lo repitas ni lo calcules.)')
        go = GO_TO.search(text)
        if go:
            n = int(go.group(1))
            st, d = self.api.call('GET', '/pages', self.api.q())
            names = [x['page'] for x in (d.get('pages') or [])] if isinstance(d, dict) else []
            pg = next((x for x in names if re.search(r'(\d+)(?!.*\d)', x) and int(re.search(r'(\d+)(?!.*\d)', x).group(1)) == n), None)
            mine = self.pages_of(None)
            if pg and pg in mine:
                self.focus = pg
                self.at({'pg': pg})
                out.append(f'(La persona te manda a {pg}: ve ya. Deja lo que hacías, tu próxima herramienta es sobre {pg} y le dices con decir que vas. '
                           'Cuando {pg} esté, sigue con las demás.)'.replace('{pg}', pg))
            else:
                if not pg:
                    self.say(f'{self.o["ch"]} no tiene página {n}: va de {names[0]} a {names[-1]}.' if names else f'{self.o["ch"]} no tiene página {n}.')
                else:
                    self.say(f'{pg} no es parte de este trabajo: trabajo solo en {pages_es(self.o.get("pages"))}. '
                             'Para esa página, empieza otro Capibot desde ella cuando termine.')
                out.append(f'(Pidió la página {n}, fuera de tus páginas: ya le dijiste que no es parte de este trabajo. Sigue con lo tuyo.)')
        return out

    def first_held(self, name, a):
        """Words for a tool on another page before the one its greeting said it starts on (DeepSeek greeted «Empiezo por p001»
        and went to p002 first), else None. A look (raws, a zoom, the guide) is no start; a tool on that page, or on no page
        (the chapter tool goes there alone, pages_said), is."""
        if not self.first or name in LOOKS:
            return None
        pg = a.get('pg') if isinstance(a.get('pg'), str) and a['pg'] else None
        pages = [pg] if pg else self.pages_of(a['pages']) if isinstance(a.get('pages'), str) and a['pages'] not in ('', 'all') else None
        if pages is not None and pages and self.first not in pages:
            return (f'Le dijiste a la persona que empiezas por {self.first}, la que está mirando: haz {self.first} primero '
                    f'(esta herramienta con pg {self.first}, o sin páginas) y después las demás.')
        self.first = None
        return None

    def unspent(self, t):
        """A message less the sentences that say again what it spent, in the two turns after the harness said it with the
        header's number (DeepSeek said it a second time in its own words)."""
        if self.spent_at is None or self.turn - self.spent_at > 2:
            return t
        keep = [x for x in re.split(r'(?<=[.!?])\s+', t) if x.strip() and not SPENT_SAID.search(x)]
        return ' '.join(keep)

    def say(self, t, page=''):
        self.out({'say': t, 'page': page or self.page or ''})

    def set_busy(self, words):
        """What the chat shows it's doing (None: nothing, it's talking or done), told when it changes."""
        if words != self.busy:
            self.busy = words
            self.out({'busy': words or ''})

    def busy_for(self, name, a):
        w = BUSY.get(name)
        if not w:
            return None
        pg = a.get('pg') if isinstance(a.get('pg'), str) else None
        if '{pg}' in w:
            w = w.replace('{pg}', pg or 'la página')
        return w

    def hello(self):
        """Its first words, before anything slow: who it greets, what it will do and where it starts."""
        o = self.o
        what = {'tipeo': 'el tipeo de', 'limpieza': 'la limpieza de', 'revision': 'la revisión de'}.get(o.get('parte'), 'la limpieza y el tipeo de')
        modo = 'Máxima calidad' if o.get('modo') == 'calidad' else 'Rápido'
        by = str(o.get('by') or '').strip()
        where = o['ch'] if (o.get('pages') or 'all').strip() == 'all' else f'{pages_es(o.get("pages"))} de {o["ch"]}'
        t = f'Hola{", " + by if by else ""}. Hago {what} {where}, en modo {modo}.'
        at = str(o.get('at') or '')
        if at and at in self.pages_of(None):
            t += f' Empiezo por {at}, la que estás mirando.'
            # (and it does: the next chapter tool is on it alone, a tool on another page waits for it)
            self.first = self.focus = at
        self.say(t, at)

    def with_pictures(self, v, limit=6):
        blocks = [text_block(v)]
        for pg, u in urls_in(v)[:limit]:
            b = self.api.picture(u)
            if b:
                blocks += image_block(b, f'Imagen de {pg}:' if pg else '')
        return blocks

    def tool(self, name, a):
        """One tool, called. -> content blocks for its tool_result."""
        api, o = self.api, self.o
        if name not in TOOLS:
            return [text_block(f'no tool «{name}»: only {", ".join(TOOLS)}')]
        if name in WRITES:
            self.changed = True
        if name == 'decir':
            given = plain(str(a.get('texto') or ''))[:600]
            t = self.unspent(given)
            if t:
                self.out({'say': t, 'page': a.get('pg') or self.page or ''})
            return [text_block('dicho' + (' (sin lo que llevas: ya se lo dijiste)' if t != given else '') if t
                               else 'no dicho: ya le dijiste cuánto llevas, no lo repitas' if given else 'texto: lo que le dices, corto')]
        if name == 'saltar':
            out = self.pages_of(a.get('pages'))
            self.skipped |= set(out)
            trace(self.o, {'said': 'skipped', 'pages': out})
            left = self.pages_of(None)
            return [text_block(f'fuera de este trabajo: {", ".join(out) or "ninguna (no existen)"}. Quedan: {", ".join(left) or "ninguna"}.')]
        if name == 'modo':
            m = 'calidad' if a.get('modo') == 'calidad' else 'rapido'
            self.o['modo'] = m
            self.out({'modo': m})
            return [text_block(f'modo {"Máxima calidad" if m == "calidad" else "Rápido"} desde ahora; el tope de gasto sigue igual')]
        if name == 'recordar':
            t = plain(str(a.get('texto') or ''))[:300]
            if t:
                self.out({'remember': {'text': t, 'work': bool(a.get('obra')), 'who': self.last_who or ''}})
            return [text_block('guardado en la memoria del scan (la persona ya lo ve dicho)' if t else 'texto: lo que recuerdas, corto')]
        if name == 'olvidar':
            t = plain(str(a.get('texto') or ''))[:300]
            if t:
                self.out({'forget': t})
            return [text_block('pedido: el servidor le dice a la persona qué olvidaste')]
        if name == 'parar':
            self.stopped = plain(str(a.get('said') or '')) or 'Me detuve como me pediste.'
            return [text_block('detenido')]
        held = self.first_held(name, a)
        if held:
            return [text_block(held)]
        self.at(a)
        if name == 'buscar':
            return [text_block(self.buscar(str(a.get('query') or '')))]
        pg = a.get('pg')
        # (only the pages the person asked for: another page is refused, said with the ones it may use)
        if isinstance(pg, str) and pg and (self.scoped() or self.skipped) and pg not in self.pages_of(None):
            return [text_block(f'«{pg}» no es parte de este pedido: trabaja solo en {", ".join(self.pages_of(None)) or "ninguna"} '
                               '(no la mires ni la toques). Si la persona quiere otra página, que te lo pida.')]
        if name == 'vzoom':
            box = ','.join(str(round(float(x))) for x in a.get('box') or [])
            st, d = api.call('GET', '/view', api.q(pg=pg, view=a.get('view') or 'raw', box=box, w=int(a.get('w') or 900)))
            return image_block(d) if isinstance(d, bytes) and st < 400 else [text_block(d)]
        if name == 'guia':
            parte = 'todo' if o.get('parte') == 'revision' else o.get('parte')
            st, d = api.call('GET', '/', api.q(pg=pg, parte=parte, modo=o.get('modo')))
            return [text_block(d.decode('utf-8', 'replace') if isinstance(d, bytes) else d, GUIDE_MAX)]
        if name == 'raw':
            if pg in self.raws_shown:
                return [text_block(f'Ya tienes arriba la raw de {pg}: no la pido otra vez.')]
            if pg not in self.raws:
                st, d = api.call('GET', '/view', api.q(pg=pg, view='raw', w=int(a.get('w') or 1000)))
                if not (isinstance(d, bytes) and st < 400):
                    return [text_block({pg: d})]
                self.raws[pg] = d
            self.raws_shown.add(pg)
            return raw_block(self.raws[pg], pg)
        if name == 'guion':
            if a.get('ops'):
                st, d = api.call('POST', '/script/entries', api.q(pg=pg), {'ops': a['ops'], 'dry': bool(a.get('dry'))})
            else:
                body = {'text': str(a.get('text') or ''), 'dry': bool(a.get('dry'))}
                if a.get('pins'):
                    body['pins'] = a['pins']
                st, d = api.call('PUT', '/script', api.q(pg=pg), body)
            return [text_block(d)]
        if name == 'lama':
            st, d = api.call('GET', '/lama', api.q(pg=pg, wait=85), timeout=120)
            return [text_block(d)]
        if name == 'mirar':
            box = ','.join(str(round(float(x))) for x in a.get('box') or [])
            st, d = api.call('GET', '/compare', api.q(pg=pg, view='es', box=box or None, w=1500))
            return image_block(d, f'{pg}, la raw a la izquierda:') if isinstance(d, bytes) and st < 400 else [text_block(d)]
        if name == 'terminar':
            # (never ended with texts over each other or English left: review says them, a fix takes them)
            held = self.hold_for_fixes(pg)
            if held:
                return [text_block(held)]
            st, d = api.call('POST', '/done', api.q(pg=pg), {'said': str(a.get('said') or '')[:400]})
            if st < 400:
                self.finished.add(pg)
                left = [x for x in self.pages_of(None) if x not in self.finished]
                self.done = not left
                nxt = f' Sigue con {left[0]}: guia de {left[0]} primero.' if left else ' Era la última: responde con el resumen.'
                return [text_block(d), text_block(f'{pg} terminada.{nxt}')]
            return [text_block(d)]
        if name == 'pagina':
            path = '/status' if a.get('what') == 'status' else '/page'
            st, d = api.call('GET', path, api.q(pg=pg, n=a.get('n')))
            return [text_block(d)]
        if name == 'medir':
            st, d = api.call('POST', '/measure', api.q(pg=pg), {'name': a.get('name'), 'args': a.get('args') or {}})
            return self.with_pictures(d, 2)
        if name == 'herramientas':
            keep, held = self.by_hand(pg, a.get('calls') or [])
            if held and not keep:
                return [text_block(self.held_said(held))]
            st, d = api.call('POST', '/tools', api.q(pg=pg), {'calls': keep}, timeout=660)
            return self.with_pictures(d, 2) + ([text_block(self.held_said(held))] if held else [])
        if name == 'comentar':
            body = {'text': a.get('text') or ''}
            if a.get('rect'):
                body['rect'] = a['rect']
            st, d = api.call('POST', '/notes', api.q(pg=pg), body)
            return [text_block(d)]
        if name == 'preguntar':
            body = {'question': a.get('question'), 'options': a.get('options'), 'cautious': a.get('cautious')}
            if a.get('review'):
                body['review'] = a['review']
            # (about the work, the Reglas: no chapter, no page)
            q = urllib.parse.urlencode({'p': self.o['p']}) if a.get('obra') else api.q(pg=pg or first(self.pages_of(None)))
            if a.get('squares'):
                body['squares'] = a['squares']
            st, d = api.call('POST', '/preguntar', q, body)
            if isinstance(d, dict) and d.get('id'):
                self.asked[d['id']] = str(a.get('question') or '')
                if self.rapido():
                    d = dict(d, said='preguntado. En Rápido no esperas la respuesta: sigue ya con todo lo demás y termina; si al final sigue sin '
                             'respuesta, lo dices en tu respuesta final (la pregunta queda abierta)')
            return [text_block(d)]
        if name == 'respuesta':
            # (Rápido never stands waiting for a person: the answer as it is now; Máxima calidad waits for it)
            st, d = api.call('GET', '/preguntar', api.q(id=a.get('id'), wait=0 if self.rapido() else 85), timeout=120)
            if self.rapido() and isinstance(d, dict) and d.get('state') == 'waiting':
                d = dict(d, said='todavía sin respuesta. En Rápido no esperas: sigue con lo demás y termina con la pregunta abierta, dicho en tu respuesta final')
            return [text_block(d)]
        if name == 'relleno_generativo':
            st, d = api.call('POST', '/genfill', api.q(pg=pg), {'box': a.get('box'), 'prompt': a.get('prompt') or '', 'ask': a.get('ask')}, timeout=300)
            return [text_block(d)]
        if name == 'aprobar':
            body = {'ask': a.get('ask')}
            if a.get('step'):
                body['step'] = a['step']
            st, d = api.call('POST', '/approve', api.q(pg=pg), body)
            return [text_block(d)]
        if name == 'reglas':
            st, d = api.call('PUT', '/rules', urllib.parse.urlencode({'p': self.o['p']}), {'changes': a.get('changes') or [], 'ask': a.get('ask')})
            return [text_block(d)]
        if name == 'replicar':
            st, d = api.call('POST', '/replicate', api.q(pg=pg), {'to': a.get('to')}, timeout=660)
            return self.with_pictures(d, 2)
        return [text_block(f'no tool «{name}»')]

    def by_hand(self, pg, calls):
        """A page's calls less the edit_text that would set by hand a text already set by hand HAND_EDITS times in this
        run (and the centring that follows it). -> (the calls that go, ['p010 ítem 7'] held)."""
        keep, held, skip = [], [], set()
        for c in calls:
            inp = c.get('input') if isinstance(c, dict) and isinstance(c.get('input'), dict) else {}
            n = inp.get('n')
            if isinstance(c, dict) and c.get('name') == 'edit_text' and n is not None and any(inp.get(k) is not None for k in HAND_KEYS):
                k = (pg, str(n))
                if self.hand.get(k, 0) >= HAND_EDITS:
                    held.append(f'{pg} ítem {n}')
                    skip.add(str(n))
                    continue
                self.hand[k] = self.hand.get(k, 0) + 1
            elif isinstance(c, dict) and c.get('name') in ('center_on_original', 'center_in_balloon') and str(n) in skip:
                continue
            keep.append(c)
        if held:
            trace(self.o, {'said': 'held: a text set by hand again', 'left': held})
        return keep, held

    @staticmethod
    def held_said(held):
        return ('No hecho: ya pusiste a mano ' + ', '.join(dict.fromkeys(held)) + f' {HAND_EDITS} veces en este trabajo (tamaño, lugar, fuente o giro). No lo pruebes otra vez: '
                'cada intento gasta una de las 5 rondas de la página y page_auto ya lo puso con las medidas de la raw. Déjalo como está, o si quedó peor, '
                'letter_items de ese ítem con su texto (vuelve a como lo pone page_auto), y dilo en tu respuesta final. Sigue con lo demás.')

    def unlettered(self):
        """The items of the run's pages with no text of the base language on them (a sound the agent didn't letter: Hiyoku
        p012's WOOOSH, p021's JOLT), in words: ['p012 ítem 1 «WOOOSH» (sonido)']."""
        if self.o.get('parte') == 'limpieza':
            return []
        out = []
        for pg in self.pages_of(None)[:24]:
            st, d = self.api.call('POST', '/measure', self.api.q(pg=pg), {'name': 'detect', 'args': {}})
            items = ((d.get('result') or {}).get('items') or []) if isinstance(d, dict) and st < 400 else []
            st2, s2 = self.api.call('GET', '/status', self.api.q(pg=pg))
            have = {t.get('n') for t in (s2.get('texts') or [])} if isinstance(s2, dict) else set()
            # (a page with no text read at all is one still being made, or one this run didn't letter: never a list of all)
            if not items or not s2.get('has_psd') or not have:
                continue
            for it in items:
                if it.get('n') in have:
                    continue
                what = (it.get('text') or '').replace('\n', ' ').strip()
                what = f'«{what[:40]}»' if what and what != '[?]' else '(sin leer: míralo en la raw)'
                out.append(f"{pg} ítem {it.get('n')} {what}" + (' (sonido)' if it.get('sfx') else '') + (' sobre el dibujo' if it.get('kind') == 'on_art' else ''))
        return out[:30]

    def must_fix(self, only=None):
        """What review still says on the run's pages that a run never ends with (MUST_FIX), each with its fix, on pages
        with rounds left: ['p010 ítem 15, onto: its text … runs onto item 16's text …; fix: edit_text {…}']."""
        if self.o.get('parte') == 'limpieza':
            return []
        out = []
        pages = [only] if only else self.pages_of(None)[:24]

        def reviewed(pg):
            # (review alone only reads: the server's one page at a time lets it through on any page)
            st, d = self.api.call('POST', '/tools', self.api.q(pg=pg), {'calls': [{'name': 'review', 'input': {}}]}, timeout=660)
            return ((d.get('results') or [{}])[0].get('result') or {}) if isinstance(d, dict) and st < 400 else {}
        # (the pages side by side: six pages one after the other held the end 30 s)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=6) as ex:
            got = list(ex.map(reviewed, pages))
        for pg, res in zip(pages, got):
            if not res or res.get('rounds_left') == 0:
                continue
            for row in res.get('left') or []:
                for p in row.get('problems') or []:
                    if p.get('kind') in MUST_FIX and p.get('severity', 'blocker') == 'blocker':
                        out.append(f"{pg} ítem {row.get('n')}, {p['kind']}: {str(p.get('measure') or '')[:200]}; fix: {str(p.get('fix') or '')[:300]}")
        return out[:30]

    def hold_for_fixes(self, only=None):
        """The end held while review says texts over each other or English left that a fix can take (FIX_HOLDS times at
        most): what to fix, in words, or None to end."""
        if self.fix_holds >= FIX_HOLDS:
            return None
        left = self.must_fix(only)
        if not left:
            return None
        self.fix_holds += 1
        trace(self.o, {'said': 'held: review still says onto or english', 'left': left})
        return ('Todavía no terminas: la revisión dice textos encima de otros o inglés que quedó en la página, y eso nunca se deja. '
                + '; '.join(left) + '. Arréglalos ahora, página por página (herramientas con cada fix: un onto se mueve con su dx/dy exacto o se achica; un texto en inglés, '
                'una risa también, va en español: HA HA es ¡JA, JA!), mira el resultado y después terminar esa página.')

    def rapido(self):
        return self.o.get('modo') != 'calidad'

    def open_asks(self):
        """Its questions nobody answered yet, in words for its end: [question]."""
        out = []
        for i, q in self.asked.items():
            st, d = self.api.call('GET', '/preguntar', self.api.q(id=i, wait=0), timeout=30)
            if isinstance(d, dict) and d.get('state') == 'waiting':
                out.append(q)
        return out

    def buscar(self, query):
        query = query.strip()[:200]
        if not query:
            return 'query: lo que buscas, en pocas palabras'
        if self.searches >= SEARCH_MAX:
            return f'ya hiciste {SEARCH_MAX} búsquedas en este trabajo: no hay más. Sigue con lo que sabes.'
        self.searches += 1
        try:
            hits, usage = self.search_fn(query)
        except Exception as e:  # noqa: BLE001
            return f'la búsqueda falló: {str(e)[:200]}'
        self.spend(usage, 'capibot')
        lines = [f'- {h["title"][:120]} ({h["site"]}): {h["excerpt"][:300]}' for h in hits[:5]]
        return '\n'.join(lines) or 'sin resultados'

    def first_message(self):
        o = self.o
        modo = 'Máxima calidad' if o.get('modo') == 'calidad' else 'Rápido'
        if o.get('parte') == 'revision':
            return (f'El pedido de {o.get("by")}: obra «{o.get("title")}» (p={o["p"]}), capítulo {o["ch"]}, páginas {o.get("pages") or "all"}: '
                    f'Revisar el capítulo. Tope de gasto: US${o.get("cap")} del saldo de Capikoma del scan. Sus páginas ya están hechas: solo las '
                    'revisas una a una (herramientas con review, página por página) y le cuentas con decir, en pocas líneas, qué está bien y qué tiene problemas en cada página. '
                    'No cambias nada salvo que la persona te lo pida en el chat. Nada de leer raws ni páginas una por una si la revisión ya lo dice.'
                    + self.where())
        parte = {'tipeo': 'solo tipeo', 'limpieza': 'solo limpieza'}.get(o.get('parte'), 'todo (limpiar y letrear)')
        return (f'El pedido de {o.get("by")}: obra «{o.get("title")}» (p={o["p"]}), capítulo {o["ch"]}, páginas {o.get("pages") or "all"}, '
                f'{parte}, modo {modo}, al idioma base de la obra. Tope de gasto: US${o.get("cap")} del saldo de Capikoma del scan. '
                'No preguntes nada de esto: ya lo eligió. Una página a la vez, en orden: guia de la página, raw, guion, herramientas con page_auto, lama si algo espera, '
                'mirar, los arreglos, mirar otra vez y terminar; recién ahí la siguiente. '
                'Las páginas ya terminadas (review bueno) no se tocan. Con decir le cuentas a la persona, corto, cuándo empiezas y terminas cada página.'
                + self.where())

    def where(self):
        """Where the person is as it starts: the page they look at and its step, in its first message."""
        o = self.o
        at, step = str(o.get('at') or ''), str(o.get('step') or '')
        t = ' Ya saludaste a la persona y le dijiste qué harás: no lo repitas.'
        if at:
            t += f' La persona está mirando {at}' + (f', en el paso {step}' if step else '') + ': empieza por esa página si es de este trabajo.'
        return t

    def loop(self, model_call=None):
        model_call = model_call or deepseek
        # (what the scan taught it in other runs: after the rules, which it never changes)
        system = self.o['instructions'] + ('\n\n' + self.o['memory'] if self.o.get('memory') else '')
        msgs = [{'role': 'user', 'content': self.first_message()}]
        tools = tool_list()
        said = ''
        self.hello()
        for _ in range(TURNS_MAX):
            for pg in prune_images(msgs):
                self.raws_shown.discard(pg)
            self.heard(msgs)
            self.turn += 1
            self.set_busy(THINKING)
            # (thinking every turn: with it off on routine turns, 2026-11-18, it put texts in the wrong balloons and twice
            # the same one; what it saved, about a quarter of a page's cost, isn't worth that)
            res, usage = model_call(system, sendable(msgs), tools)
            self.spend(usage, 'capibot')
            content = res.get('content') or []
            msgs.append({'role': 'assistant', 'content': content})
            uses = [c for c in content if c.get('type') == 'tool_use']
            now = plain(''.join(c.get('text') or '' for c in content if c.get('type') == 'text'))
            said = now or said
            if res.get('stop_reason') == 'max_tokens':
                # (an answer cut by its length is no end: it goes on, in shorter steps)
                trace(self.o, {'turn': usage, 'said': 'cut by max_tokens'})
                msgs[-1]['content'] = [c for c in content if c.get('type') != 'tool_use'] or [{'type': 'text', 'text': '(cortado)'}]
                msgs.append({'role': 'user', 'content': 'Tu respuesta se cortó por larga y no se hizo nada de ella. Sigue en pasos más cortos: '
                             'el guion de la página en varias llamadas de guion con ops, y piensa menos antes de cada llamada.'})
                continue
            if not uses:
                trace(self.o, {'turn': usage, 'said': said[:1500]})
                # (a message that came while it was answering: read before it ends, it may change what's left)
                if not self.inbox.empty():
                    continue
                # (no letter of the raw is skipped: the items the pages have with no text on them, told once before it ends)
                self.set_busy('Revisando las páginas antes de terminar')
                left = [] if self.checked_end else self.unlettered()
                self.checked_end = True
                if left:
                    trace(self.o, {'said': 'held: items with no text', 'left': left})
                    msgs.append({'role': 'user', 'content': 'Antes de terminar: estos ítems de la raw no tienen texto en la página: ' + '; '.join(left)
                                 + '. Ninguno se salta: cada uno va al guion y se letrea en español (un sonido sobre el dibujo con add_text, role sound, '
                                 'o letter_items), y se limpia (una máscara para Manga LaMa si está sobre el dibujo, y lo dices). Si uno no tiene letras, '
                                 'recházalo con measure detect reject y su porqué.'})
                    continue
                held = None if self.done else self.hold_for_fixes()
                if held:
                    msgs.append({'role': 'user', 'content': held})
                    continue
                break
            trace(self.o, {'turn': usage, 'said': now[:500], 'calls': [{'name': u['name'], 'input': json.dumps(u.get('input'), ensure_ascii=False)[:600]} for u in uses]})
            results = []
            for u in uses:
                self.set_busy(self.busy_for(u['name'], u.get('input') or {}) or self.busy)
                try:
                    blocks = self.tool(u['name'], u.get('input') or {})
                except Exception as e:  # noqa: BLE001
                    blocks = [text_block(f'la herramienta falló: {str(e)[:300]}')]
                results.append({'type': 'tool_result', 'tool_use_id': u['id'], 'content': blocks})
            msgs.append({'role': 'user', 'content': results})
            if self.stopped:
                trace(self.o, {'said': 'stopped from the conversation'})
                break
        else:
            said = said or 'Llegó al máximo de pasos.'
        self.set_busy(None)
        if self.stopped:
            # (its words close the conversation in the server's last note, with what it spent)
            self.api.call('POST', '/done', self.api.q(), {'said': self.stopped[:600]})
            return self.stopped
        if said:
            self.out({'say': said})
        # (a question still open at the end: said in its card, never waited out in Rápido)
        left = self.open_asks() if self.asked else []
        if left:
            said = (said or 'Terminó.').rstrip() + ' Quedó sin respuesta: ' + '; '.join(f'«{q[:160]}»' for q in left) + '.'
        if not self.done or left:
            self.api.call('POST', '/done', self.api.q(), {'said': (said or 'Terminó.')[:600]})
        return said


def trace(order, v):
    """What the run did, a line a turn, for whoever looks into a run later (`.capikoma/capibot/<run>.jsonl`): never the token."""
    try:
        d = os.path.join(ROOT, '.capikoma', 'capibot')
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{order.get('run')}.jsonl"), 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(dict(v, at=int(time.time() * 1000)), ensure_ascii=False) + '\n')
    except OSError:
        pass


def plain(t):
    """What the model says, as the app shows it: no markdown marks, no dashes as punctuation."""
    t = re.sub(r'\*\*|__|`', '', t or '')
    t = re.sub(r'\s+[—–]\s+', ': ', t)
    return re.sub(r'[—–]', ', ', t).strip()


def first(l):
    return l[0] if l else None


def prune_images(msgs, kept=IMAGES_KEPT, raws=RAWS_KEPT):
    """The oldest pictures out of the conversation (their words stay): what costs, and what the model no longer needs.
    The pages' raws (`_raw`: the page) count apart, a chapter's worth kept: sent once, they're what it translates from.
    -> the pages whose raw went (sent again if asked)."""
    seen = {False: 0, True: 0}
    gone = []
    for m in reversed(msgs):
        if not isinstance(m.get('content'), list):
            continue
        for c in m['content']:
            inner = c.get('content') if c.get('type') == 'tool_result' else None
            for lst in ([inner] if isinstance(inner, list) else []):
                for i in reversed(range(len(lst))):
                    b = lst[i]
                    if b.get('type') == 'image':
                        raw = bool(b.get('_raw'))
                        seen[raw] += 1
                        if seen[raw] > (raws if raw else kept):
                            if raw:
                                gone.append(b['_raw'])
                            lst[i] = {'type': 'text', 'text': '(imagen anterior quitada)'}
    return gone


def sendable(msgs):
    """The conversation as the model's API takes it: the harness's own marks off its pictures."""
    out = []
    for m in msgs:
        if isinstance(m.get('content'), list):
            m = dict(m, content=[dict(c, content=[{k: v for k, v in b.items() if k != '_raw'} for b in c['content']]) if c.get('type') == 'tool_result' and isinstance(c.get('content'), list) else c
                                 for c in m['content']])
        out.append(m)
    return out


def key_of(name, env):
    return os.environ.get(env) or open(os.path.join(ROOT, name), encoding='utf-8').read().strip()


WRONG = re.compile(r'"ok"\s*:\s*false|NOT TAKEN|NOT MOVED|"verdict"\s*:\s*"no"|error|refused|falló|rechaz', re.I)


def went_wrong(msgs):
    """Whether the last tool results said a step went wrong (refused, failed, review's no): the next turn thinks."""
    last = msgs[-1] if msgs else {}
    if last.get('role') != 'user' or not isinstance(last.get('content'), list):
        return True  # (a person's message: it thinks)
    text = ' '.join(str(c.get('content')) for c in last['content'] if isinstance(c, dict) and c.get('type') == 'tool_result')
    return bool(WRONG.search(text))


def deepseek(system, msgs, tools, think=True):
    """One turn of DeepSeek V4.1 Flash through its Anthropic-compatible Messages API, low effort, or no thinking at
    all (`think` false: a routine step). -> (answer, usage)."""
    body = {'model': MODEL, 'max_tokens': MAX_TOKENS, 'system': system, 'messages': msgs, 'tools': tools,
            **({'output_config': {'effort': 'low'}} if think else {'thinking': {'type': 'disabled'}})}
    req = urllib.request.Request(DS_URL, data=json.dumps(body).encode(), headers={
        'x-api-key': key_of('.deepseek_key', 'DEEPSEEK_API_KEY'), 'anthropic-version': '2023-06-01', 'Content-Type': 'application/json', 'User-Agent': 'Capikoma'})
    for tries in range(3):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                res = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_HTTP or tries == 2:
                raise RuntimeError(f'DeepSeek: HTTP {e.code} {e.read().decode(errors="replace")[:300]}') from None
            time.sleep(3 + 5 * tries)
    u = res.get('usage') or {}
    cr = u.get('cache_read_input_tokens') or 0
    usage = {'input': u.get('input_tokens', 0), 'output': u.get('output_tokens', 0), 'cache_read': cr, 'model': MODEL,
             'usd': (u.get('input_tokens', 0) * DS_PRICE[0] + u.get('output_tokens', 0) * DS_PRICE[1] + cr * DS_PRICE[2]) / 1e6}
    return res, usage


def openrouter_search(query):
    """A web search through OpenRouter: the cited results' titles, sites and short excerpts. -> (hits, usage)."""
    body = {'model': SEARCH_MODEL, 'messages': [{'role': 'user', 'content': f'Search the web for: {query}. Answer in one line.'}],
            'plugins': [{'id': 'web', 'max_results': 3}], 'max_tokens': 150, 'usage': {'include': True}}
    req = urllib.request.Request(SEARCH_URL, data=json.dumps(body).encode(), headers={
        'Authorization': 'Bearer ' + key_of('.openrouter_fill_key', 'CAPIKOMA_OPENROUTER_FILL_KEY'), 'Content-Type': 'application/json', 'User-Agent': 'curl/8'})
    with urllib.request.urlopen(req, timeout=90) as r:
        res = json.load(r)
    m = ((res.get('choices') or [{}])[0].get('message') or {})
    hits = []
    for a in m.get('annotations') or []:
        c = a.get('url_citation') or {}
        hits.append({'title': c.get('title') or '', 'site': urllib.parse.urlsplit(c.get('url') or '').netloc, 'excerpt': re.sub(r'\s+', ' ', c.get('content') or '')})
    u = res.get('usage') or {}
    return hits, {'input': u.get('prompt_tokens', 0), 'output': u.get('completion_tokens', 0), 'usd': float(u.get('cost') or 0), 'model': 'or:' + SEARCH_MODEL, 'search': 1}


def log_spend(order, usage, what):
    """The call's spend line in the work's ai-spend.jsonl: charged to the scan's wallet as Capibot's (page.log_spend's form)."""
    sf = os.path.join(ROOT, order['p'], '.capikoma', 'ai-spend.jsonl')
    os.makedirs(os.path.dirname(sf), exist_ok=True)
    line = {'at': int(time.time() * 1000), 'day': time.strftime('%Y-%m-%d'), 'page': f"{order['ch']}/{order.get('pages') or 'all'}", 'what': what,
            'wallet': os.environ.get('CAPIKOMA_WALLET', ''), 'by': os.environ.get('CAPIKOMA_PAYER', ''), 'run': str(order.get('run') or ''), **usage}
    with open(sf, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(line) + '\n')


def listen(stream, inbox):
    """The people's messages, a line each after the order, into the run's inbox as they come."""
    for line in stream:
        try:
            v = json.loads(line)
        except ValueError:
            continue
        if isinstance(v, dict) and isinstance(v.get('say'), dict):
            inbox.put(v['say'])


def main():
    order = json.loads(sys.stdin.readline())
    inbox = queue.Queue()
    threading.Thread(target=listen, args=(sys.stdin, inbox), daemon=True).start()
    t0 = time.time()
    try:
        run = Run(order, inbox=inbox)
        said = run.loop()
        print(json.dumps({'end': {'said': said[:400], 'secs': round(time.time() - t0), 'stopped': bool(run.stopped)}}), flush=True)
    except Exception as e:  # noqa: BLE001
        print(json.dumps({'end': {'error': str(e)[:300], 'secs': round(time.time() - t0)}}), flush=True)


if __name__ == '__main__':
    main()
