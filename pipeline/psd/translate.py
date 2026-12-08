"""The chapter translator: a chapter's guion read off its raws and translated, a page written as soon as its call ends.
No tools and no files for the model: what it reads, the server gathers (agentapi/translate.rs).

1. The brief: one short call over the chapter's OCR text (and, asked, its pages downscaled: what the OCR missed): who
   is who, who speaks to whom and how (tú or usted per pair), names and recurring terms, sentences that cross pages;
   and the terms it finds, structured, for the glossary's review. `only_brief`: the run ends there (the person reviews
   the glossary); `given_brief`: a brief already made, the run starts at the pages and never asks it again.
2. The shared prefix, the same bytes for every call of the run (the prompt cache): the studio's rules of translating
   (the guide's `## Translating`, translating.md), the work's Reglas, its tags (name and role), the person's
   corrections of earlier runs, the brief, the whole chapter's OCR text page by page, the pages before the start
   (what is lettered on them where it exists, the guion where not).
3. One call per page, all side by side: the prefix, the page's raw, its items (detect's numbers in reading order).
   It answers the raw's language and, per item, its tag, who speaks to whom, its words and their translations. What
   code sees wrong (doubts(): English left, a sound in English, a line cut short, a ? made up or lost, a name to keep
   changed, a word drawn a letter per item backwards) and items left out are asked once more, the better answer taken.
4. The coherence pass: one text-only call over the whole translated chapter (names, register, terms, sentences
   across pages) that answers only the entries to change; each page it changes is delivered again.

stdin JSON: {project, ch, pages: [to translate], all: [the chapter's pages], items: {page: [detect's items]}, tags:
[{name, role}], langs, before: [{page, lang, text, from}], corrections: [{source, was, now, lang, who?}], model,
effort, at_once, coherence (default true), warm (default true), bill (default true), images (the brief reads the pages
too), only_brief, given_brief: {text, keep}, halt (a file: once there, no new call starts)}.
stdout, a JSON line each: `{"spent": spend line}` right after each call that answered (what it cost is charged then),
`{"brief": shown, "text": …, "keep": [names], "terms": [{original, translation: {lang}, context}]}`, `{"started": page}`
as a page's call starts, then a page as its call ends ({page, langs: {lang: {text, entries}},
source_lang, secs, usage, usd, missing?, empty?, asked_again?, doubts?} or {page, error}), then `{"coherence": {secs, usd, changed}}` and a
page line with `"pass": "coherence"` per page it changed, then {"end": {...}}.
`python3 translate.py in.json` the same, for the bench.
"""
import concurrent.futures, json, os, re, sys, tempfile, threading, time

import llmcall
import page as P

MODELS = {'haiku': 'claude-haiku-5-5', 'sonnet': 'claude-sonnet-5-5', 'opus': 'claude-opus-5-5', 'deepseek': 'deepseek-flash', 'gemini': 'or:google/gemini-4-argon'}
DEFAULT_MODEL = 'deepseek-flash'
# the long side of the raw sent: enough for small balloon letters; DeepSeek shrinks to its own grid anyway
IMAGE_SIDE = 1600
# the brief's pictures, when asked: the whole chapter in one call, enough for drawn sounds, titles and signs
BRIEF_SIDE = 1024
BRIEF_QUALITY = 70
AT_ONCE = 20
BEFORE_MAX = 24000
CHAPTER_MAX = 40000
CORRECTIONS_MAX = 30


def model_id(name):
    return MODELS.get(name, name or DEFAULT_MODEL)


def effort_of(model, effort, page=False):
    """`off` (no thinking): DeepSeek, Claude Haiku and Sonnet; Opus's least is low. When not said: Sonnet thinks at
    medium on a page's translation (blind judging on Hiyoku against the studio's Spanish: 10.9 at low, 12.9 at medium,
    out of 15) and low on the brief and the coherence pass, where the time goes."""
    effort = effort or ('medium' if page and model.startswith('claude-sonnet') else 'low')
    return 'low' if effort == 'off' and model.startswith('claude-opus') else effort


def tag_names(tags):
    """The tags an entry may take: the work's, and TEXTO (an entry with no tag is TEXTO)."""
    names = [t['name'] for t in tags if t.get('name')]
    return names if 'TEXTO' in names else names + ['TEXTO']


def role_tags(tags):
    """Each role's own tag: TEXTO for dialogue, else the first of the work's tags that has it (a work collects tags named
    after a font, with no use said, a dialogue's among them: the last one won and dialogue came out in Fjalla One).
    -> {role: name}."""
    out = {}
    for t in tags:
        if t.get('role') and t.get('name'):
            out.setdefault(t['role'], t['name'])
    if any(t.get('name') == 'TEXTO' for t in tags):
        out['dialogue'] = 'TEXTO'
    return out


def main_tag(tag, tags):
    """A tag the model chose: a tag of the work with no use said (one named after a font) is its role's own tag; one
    with a use is kept as chosen."""
    t = next((t for t in tags if t.get('name') == tag), None)
    if t is None or t.get('usage') or not t.get('role'):
        return tag
    return role_tags(tags).get(t['role'], tag)


def item_tag(it, tags):
    """An item's tag before the model says another, as the guide's item lines give it: its reading's role, a sound the
    work's sound tag, else TEXTO."""
    by_role = role_tags(tags)
    role = 'system' if it.get('system') and 'system' in by_role else (it.get('font_hint') or {}).get('role')
    if role:
        return by_role.get(role, role if role in tag_names(tags) else 'TEXTO')
    if it.get('sfx') and 'sound' in by_role:
        return by_role['sound']
    return 'TEXTO'


def one_line(text):
    return re.sub(r'\s+', ' ', text or '').strip()


def item_line(it, tags, k):
    """An item as the model reads it: number, tag, what else it is, its box in the picture's pixels, its room, the OCR's words."""
    bits = [str(it['n']), item_tag(it, tags), it.get('kind') or '']
    bits += [w for w in ('sfx', 'sign', 'lettering', 'partial', 'system') if it.get(w)]
    if it.get('sure') is False and not it.get('sign'):
        bits.append('unsure')
    for w in ('in_art', 'translate'):
        if it.get(w):
            bits.append(f'{w}:{it[w]}')
    b = it.get('box') or it.get('text_box')
    if b:
        bits.append('box ' + ','.join(str(round(x * k)) for x in b))
    r = it.get('room') or {}
    if r.get('lines') and r.get('chars'):
        bits.append(f"room {r['lines']}x{r['chars']}")
    said = one_line(it.get('text'))
    return ' '.join(x for x in bits if x) + ' | ' + (json.dumps(said, ensure_ascii=False) if said else UNREAD)


# (an item the OCR read nothing in: a small balloon, marks alone, a sound or a sign as often as a false find)
UNREAD = '(the OCR read nothing: read it on the picture at its box; letters or marks there take an entry)'


def chapter_text(order, items):
    """The whole chapter's OCR words, page by page, an item a line: what a page's call reads around its own (who
    speaks, a sentence that runs on), the same for every call. Cut at CHAPTER_MAX from the end."""
    out, size = [], 0
    for pg in order:
        its = items.get(pg) or []
        rows = [f"{it['n']}{' sfx' if it.get('sfx') else ''}: {one_line(it.get('text')) or '(no reading)'}" for it in its]
        part = f"### {pg}\n" + ('\n'.join(rows) if rows else '(no items)') + '\n'
        if size + len(part) > CHAPTER_MAX:
            out.append('(the rest of the chapter left out: too long)\n')
            break
        out.append(part); size += len(part)
    return '\n'.join(out)


def before_text(before, langs):
    """The pages before the start, the latest ones when they're long: what is lettered on them (the person's edits)
    or their guion; their names, register and tags carry on."""
    rows = [b for b in before if b.get('lang') in langs and (b.get('text') or '').strip()]
    out, size = [], 0
    for b in reversed(rows):
        said = ', lettered' if b.get('from') == 'lettered' else ''
        part = f"### {b['page']} ({b['lang']}{said})\n{b['text'].strip()}\n"
        if size + len(part) > BEFORE_MAX:
            break
        out.append(part); size += len(part)
    return '\n'.join(reversed(out))


def corrections_text(corrections):
    """The person's changes to what this translator wrote before, as examples: the raw, the translator's, theirs."""
    rows = []
    for c in corrections[:CORRECTIONS_MAX]:
        who = f" ({c['who']})" if c.get('who') else ''
        rows.append(f"- {json.dumps(one_line(c.get('source')), ensure_ascii=False)}{who}: {json.dumps(c.get('was') or '', ensure_ascii=False)} → "
                    f"{json.dumps(c.get('now') or '', ensure_ascii=False)}" + (f" [{c['lang']}]" if c.get('lang') and c['lang'] != 'es' else ''))
    return '\n'.join(rows)


def glossary_terms(rl):
    """The glossary's (original, Spanish) pairs, for the checks."""
    out = []
    for g in (rl or {}).get('glosario') or []:
        tr = g.get('traduccion') if isinstance(g, dict) else None
        tr = tr.get('es') if isinstance(tr, dict) else tr
        if g.get('original') and isinstance(tr, str):
            out.append((g['original'], tr))
    return out


# (letters an OCR takes for one another, and a word it read upside down: HOUOUIN read NInoNOH)
OCR_ALIKE = str.maketrans({'0': 'O', 'Q': 'O', 'D': 'O', 'L': 'I', '1': 'I', 'J': 'I', 'U': 'N', 'V': 'N', '5': 'S', '8': 'B', '2': 'Z', '6': 'G'})


def name_words(keep=(), terms=()):
    """The words of the names a work knows (the brief's `keep`, the glossary's originals), 5 letters or more, capitals."""
    out = set()
    for k in list(keep) + [t for t, _ in terms]:
        out |= {plain(w) for w in re.split(r'[\s/]+', k or '') if len(plain(w)) >= 5}
    return sorted(out)


def near_name(word, names):
    """The known name an OCR misread `word` stands for: close to it letter by letter (or read backwards), taking the
    letters an OCR confuses as one, but not it. -> the name, or None."""
    import difflib
    w = plain(word)
    if len(w) < 5 or w in names:
        return None
    best, score = None, 0.0
    for n in names:
        if abs(len(n) - len(w)) > 2:
            continue
        a = w.translate(OCR_ALIKE)
        for b in (n, n[::-1]):
            r = difflib.SequenceMatcher(None, a, b.translate(OCR_ALIKE)).ratio()
            r = max(r, difflib.SequenceMatcher(None, w, b).ratio())
            if r > score:
                best, score = n, r
    return best if score >= (0.9 if len(w) <= 5 else 0.8) else None


def fix_names(text, names):
    """A text with each word an OCR misread from a known name written as the name (KYOLMA is KYOUMA when the brief keeps
    HOUOUIN KYOUMA). -> (text, [(was, now)])."""
    if not names or not text:
        return text, []
    fixed = []

    def one(m):
        n = near_name(m.group(0), names)
        if not n:
            return m.group(0)
        fixed.append((m.group(0), n))
        return n
    return re.sub(r'[^\W_]+', one, text), fixed


def marks_only(text):
    """Whether a text is marks alone: dots, ? and ! with no letter (a «...?» balloon)."""
    t = (text or '').replace('…', '...').strip()
    return bool(t) and not re.search(r'[^\W\d_]', t) and bool(re.fullmatch(r'[\s.?!¿¡]+', t))


def marks_es(text):
    """A marks-only text the Spanish way: its dots as they are, ? and ! opened (...? is ¿...?, !? is ¡¿?!)."""
    t = re.sub(r'\s+', '', (text or '').replace('…', '...')).replace('¿', '').replace('¡', '')
    m = re.fullmatch(r'(\.*)([?!]*)', t)
    if not m or not m.group(2):
        return t
    dots, ends = m.groups()
    if '?' in ends and '!' in ends:
        return f'¡¿{dots}?!'
    return ('¿' if '?' in ends else '¡') + dots + ends


def names_in_items(items, names, log=lambda *a: None):
    """The pages' items (`{page: [item]}`) with the OCR's misreadings of known `names` mended in their text, each said."""
    if not names:
        return items
    out = {}
    for pg, its in items.items():
        # (a page nobody read yet has no items: a chapter's run with only some of its pages chosen)
        out[pg] = []
        for it in its or []:
            t, fixed = fix_names(it.get('text') or '', names)
            if fixed:
                log(f"{pg} item {it.get('n')}: the OCR's {', '.join(f'{a} > {b}' for a, b in fixed)}")
            out[pg].append(dict(it, text=t) if fixed else it)
    return out


def kept_names(said, rl):
    """The brief's names to keep as written, without what the glossary translates (LAB MEM → MIEMBRO DEL LAB) nor a name
    made of common English words (FUTURE GADGET LAB is translated): those a model would keep in English."""
    terms = {plain(t) for t, _ in glossary_terms(rl)}
    out = []
    for k in said or []:
        k = one_line(k) if isinstance(k, str) else ''
        words = {plain(w).lower() for w in k.split()}
        if len(plain(k)) >= 2 and not any(t in plain(k) for t in terms) and not words & (ENGLISH | SMALL_EN - {'mr', 'mrs', 'ms'}) and k not in out:
            out.append(k)
    return out[:40]


def work_rules(rl):
    import yaml
    return yaml.safe_dump({k: rl[k] for k in ('obra', 'traduccion', 'estilo', 'glosario', 'voces') if k in rl}, allow_unicode=True, sort_keys=False)[:20000]


JOB = """You write a manga chapter's guion for a scanlation studio, a page per call: read the page (the picture), say the
language of its letters, write each item's words as the raw says them, and translate them into {names}. The studio's
rules, the work's rules, its tags, the person's corrections, the chapter's brief, the whole chapter's OCR words and the
pages before are below; each call's page, its picture and its items come after them.

How to answer, per item of the page's list (detect's numbers, already in reading order; keep them):
- `source`: the item's words as the raw says them, read on the picture (the OCR's words are a guess: fix them), one line,
  no line breaks; empty only when the item has neither letters nor marks (an empty balloon, a tail, a drawing).
- Marks alone are text: a balloon with only `...`, `. . .`, `!`, `?`, `!?`, `♪` or a dash takes its entry like any
  other, in the Spanish way: `. . .` as the raw spaces it or `...`, `!` → `¡!`, `?` → `¿?`, `!?` → `¡¿?!`, `♪` as is.
  The OCR often reads nothing there (`""`): look at the picture. `¡` and `¿` are Spanish only: Portuguese and English
  never take them.
- one field per language: its translation, by the rules below; a language that is the raw's own takes the source.
- `tag`: one of the work's tags, by what the text is (the default after the item's number; what the pages before used
  for that kind of text wins). Never another name.
- `who`: who speaks to whom (`Agni > Luna`), the names as the brief says them; empty for narration, a sound, a sign.
- Every item with letters or marks takes its words: a sound, a sign, a shout on the art, an unsure item. Letters on
  the picture with no item (detect missed them): an `extra` with the item it comes after (0: before the first).
- `note`: who speaks to whom on this page, in a few Spanish words (`Agni a Luna, burlón`); empty if nobody speaks.

What blind judges caught in earlier runs (each is wrong):
- A name, a brand, a product, a place or a gadget of the series translated as a word (DK PEPPER is no «PIMIENTA»):
  names stay as the glossary or the raw writes them, and so do the brief's `Kept as written`.
- A word left in English (GADGETS → ARTEFACTOS; WOW → ¡GUAU!) or a sound left in English or made up (CRUNCH, SWISH, SNAP,
  WHOOSH). A sound is a Spanish one of its length and feel (CRUNCH → ¡CRONCH!, SWISH → ¡FIUU!, SNAP → ¡CRAC!, THUD → ¡PUM!);
  an English verb as a sound is a Spanish noise (GASP → ¡AH!, SIGH → ¡UF!, GULP → ¡GLUP!, SHAKE → ¡TRRR!), never an order.
  A laugh is Spanish: HAHA → JAJA, HEHE → JEJE, FUHAHAHA → ¡FUAJAJAJA!, KUKUKU → JUJUJU.
- A word drawn a letter (or a piece) per item: each item takes the letters drawn at its own box, read on the picture,
  as each entry is lettered at its item's place. The numbers may run against the word (a sound drawn left to right,
  numbered right to left: BLAM is 3 M, 4 A, 5 L, 6 B), so the page still reads ¡BLAM!.
- Each item's words are its own: never the next balloon's words under this item's number.
- A line made shorter than the raw: MMPH?! is ¡¿MMPH?! (or ¡¿MMM?!), never «M»; I... is YO..., never «...». Every
  word and every mark of the raw has its Spanish (WHAT?! → ¡¿QUÉ?!; FATHER?! → ¡¿PADRE?!).
- A statement turned into a question or a question into a statement: ? only where the raw asks.
- The wrong gender: the brief says who is a man and who a woman; a group of women is ELLAS, TODAS; a girl speaking of
  herself agrees (ESTOY CANSADA).
- Words glued (ALGOASÍ, MAYURICHAN: ALGO ASÍ, MAYURI-CHAN) or a word cut with a hyphen (AGRADE-CEMOS): one line,
  whole words; the letterer breaks the lines.
- A calque: WE DRAINED IT → LO VACIAMOS (never LO DRENAMOS); YOU NEED TO PUT SOME MEAT ON YOU → TIENES QUE ENGORDAR UN
  POCO; WILL YOU MAKE A BABY WITH ME? → ¿TENDRÍAS UN BEBÉ CONMIGO?. Say what a Spanish speaker says in that scene.
- A hard technical or made-up line (a gadget's name, «NAME SUBJECT TO CHANGE»): its meaning piece by piece
  (PHONE MICROWAVE (NAME SUBJECT TO CHANGE) → MICROONDAS TELEFÓNICO (NOMBRE PROVISIONAL)), never words that mean nothing."""

# (a model's own habits, seen in the judged runs: a short block in its prefix)
MODEL_NOTES = {
    'deepseek': "## Your own habits to avoid (this model)\n- You gave items the next balloon's words (numbers off by one), cut MMPH?! to «M», "
                "left CRUNCH and WOW in English, wrote DK PEPPER as «PIMIENTA», glued ALGO ASÍ and cut AGRADECEMOS with a hyphen, "
                "and dropped ¿ or ! the raw had. Read each item whole and keep its marks.",
    'claude-sonnet': "## Your own habits to avoid (this model)\n- You left GADGETS in English, wrote a group of girls as TODOS ELLOS, "
                     "nested marks badly (¡TODO UN LUJO, ¿EH?! is ¡QUÉ LUJO!, ¿EH?), and spelled a word drawn a letter per item in "
                     "the items' order, not the letter at each box. Translate every English word, check "
                     "each person's gender in the brief, and keep accents on capitals (DÉMOSLES).",
}


def model_notes(model):
    return next((v for k, v in MODEL_NOTES.items() if (model or '').startswith(k)), '')


def prefix(rl, tags, before, langs, corrections=(), brief='', chapter='', model='', keep=()):
    """What every call of the run shares, first and byte for byte the same, for the prompt cache: the job, the model's
    habits, the studio's rules, the work's, its tags, the corrections, the brief and what it keeps as written, the
    chapter's words, the pages before."""
    names = ', '.join(P.LANG_NAMES.get(l, l) for l in langs)
    by_role = '\n'.join(f"- {t['name']}" + (f" ({t['role']})" if t.get('role') else '') for t in tags) or '- TEXTO'
    sound = next((t['name'] for t in tags if t.get('role') == 'sound'), None)
    parts = [JOB.format(names=names)] + ([model_notes(model)] if model_notes(model) else []) + [
             P.translating_rules(), "## The work's rules (they win)\n" + (work_rules(rl) or '(none)'),
             "## The work's tags (an entry with no fitting tag is TEXTO)\n" + by_role + (f"\nA sound item takes {sound}." if sound else '')]
    fixed = corrections_text(list(corrections))
    if fixed:
        parts.append("## How the person corrected this translator before (the raw, what it wrote, what they made of it): do as they did\n" + fixed)
    if brief.strip():
        parts.append("## The chapter's brief\n" + brief.strip())
    if keep:
        parts.append("## Kept as written (names, brands, gadgets of the series: never translated as words)\n" + ', '.join(keep))
    if chapter.strip():
        parts.append("## The whole chapter's words (OCR, a guess; item number: words)\n" + chapter.strip())
    prev = before_text(before, langs)
    if prev:
        parts.append("## The pages before (the person's own: keep its names, its register for each pair of characters, "
                     "its terms and the tag it gave each kind of text)\n" + prev)
    return '\n\n'.join(parts)


def schema(langs):
    entry = {lang: {'type': 'string'} for lang in langs}
    item = {'type': 'object', 'additionalProperties': False, 'required': ['n', 'tag', 'who', 'source', *langs],
            'properties': {'n': {'type': 'integer'}, 'tag': {'type': 'string'}, 'who': {'type': 'string'}, 'source': {'type': 'string'}, **entry}}
    extra = {'type': 'object', 'additionalProperties': False, 'required': ['after', 'tag', 'who', 'source', *langs],
             'properties': {'after': {'type': 'integer'}, 'tag': {'type': 'string'}, 'who': {'type': 'string'}, 'source': {'type': 'string'}, **entry}}
    return {'type': 'object', 'additionalProperties': False, 'required': ['source_lang', 'note', 'items', 'extra'],
            'properties': {'source_lang': {'type': 'string'}, 'note': {'type': 'string'},
                           'items': {'type': 'array', 'items': item}, 'extra': {'type': 'array', 'items': extra}}}


def brief_schema(langs):
    term = {'type': 'object', 'additionalProperties': False, 'required': ['original', 'translation', 'context'],
            'properties': {'original': {'type': 'string'}, 'context': {'type': 'string'},
                           'translation': {'type': 'object', 'additionalProperties': False, 'required': list(langs),
                                           'properties': {l: {'type': 'string'} for l in langs}}}}
    return {'type': 'object', 'additionalProperties': False, 'required': ['brief', 'keep', 'terms'],
            'properties': {'brief': {'type': 'string'}, 'keep': {'type': 'array', 'items': {'type': 'string'}},
                           'terms': {'type': 'array', 'items': term}}}


BRIEF_PROMPT = """You prepare a manga chapter's translation into {names} for a scanlation studio. Below: the work's rules, the
chapter's words as the OCR read them page by page{before}. Write the chapter's brief, at most 250 words, in Spanish,
plain lines: the characters (each name as the work spells it, who they are, hombre or mujer: Spanish agrees with it);
who speaks to whom and how, one line per pair (`Agni → Luna: tú, burlón`; usted only where the scene is formal); the
names and recurring terms and how to translate them, in Spanish words (the glossary wins; no English left in a
translation: FUTURE GADGET LAB → LABORATORIO DE ARTEFACTOS DEL FUTURO); the sentences that run across pages and how
they cut. Only what the words show: nothing made up. And `keep`: the names, nicknames, attack names, brands, products,
places and gadgets of the series on these pages that stay as written (DK PEPPER, MAYURI-CHAN, SHINING FINGER, OKARIN),
as the raw spells them; a nickname or an attack's name stays even when made of English words; no common word, nothing
the glossary translates, no name of a group or place made of words a reader must understand (FUTURE GADGET LAB is
translated). And `terms`: the names and recurring terms on these pages, in the order they first appear, each with its
translation into each language ({names}) and, in `context`, a few Spanish words of who or what it is; a name kept as
written takes the original as its translation, never a translation of its words (SHINING FINGER, not DEDO BRILLANTE). The glossary wins: a term already in it keeps the glossary's translation, unless these
pages show a reason to change it, said in `context`.{pictures}

## The work's rules
{rules}

## The chapter's words
{chapter}
{prev}"""


BRIEF_PICTURES = """
The chapter's pages come as pictures too, in order: use them for what the OCR missed or misread (sounds drawn in the
art, drawn or stylised words and titles, names on signs), in the brief and in `terms`."""


def brief_prompt(rl, langs, chapter, before, pictures=False):
    names = ', '.join(P.LANG_NAMES.get(l, l) for l in langs)
    prev = before_text(before, langs)
    return BRIEF_PROMPT.format(names=names, rules=work_rules(rl) or '(none)', chapter=chapter or '(none)',
                               before=', and the pages before as they were translated' if prev else '',
                               prev=f"\n## The pages before\n{prev}" if prev else '', pictures=BRIEF_PICTURES if pictures else '')


# The brief prompt's own examples: a model sometimes hands them back as if the chapter had them (DK PEPPER kept on a
# Fire Punch chapter). They stay only when the chapter's words have them.
PROMPT_EXAMPLES = ('DK PEPPER', 'MAYURI-CHAN', 'MAYURI', 'FUTURE GADGET LAB', 'LAB MEM')


def not_examples(names, chapter, key=lambda n: n):
    """`names` without the prompt's examples the chapter's words don't have."""
    words = plain(chapter or '')
    ex = {plain(e) for e in PROMPT_EXAMPLES}
    return [n for n in names if not (plain(key(n)) in ex and plain(key(n)) not in words)]


def brief_terms(said, langs, keep=(), rl=None):
    """The brief's terms as the review reads them: each with an original and a translation per language asked (a
    language it left out takes the original: a name kept), the first of two with the same original, at most 80. A
    name kept as written (the brief's `keep`, a glossary row that reads the same translated) is proposed as itself:
    the review never offers to translate what the rules keep (SHINING FINGER proposed as DEDO BRILLANTE)."""
    kept = {plain(k) for k in keep or ()} | {plain(t) for t, tr in glossary_terms(rl or {}) if plain(t) == plain(tr)}
    out, seen = [], set()
    for t in said or []:
        if not isinstance(t, dict):
            continue
        original = one_line(t.get('original'))
        if not original or plain(original) in seen:
            continue
        tr = t.get('translation') if isinstance(t.get('translation'), dict) else {}
        if plain(original) in kept:
            tr = {}
        out.append({'original': original, 'translation': {l: one_line(tr.get(l)) or original for l in langs},
                    'context': one_line(t.get('context'))})
        seen.add(plain(original))
    return out[:80]


def brief_pictures(project, ch, pages, folder):
    """The chapter's raws for the brief, each at most BRIEF_SIDE on its long side (never enlarged), as small JPEGs in
    `folder`, only for the call: nothing is written back."""
    from PIL import Image
    out = []
    for pg in pages:
        try:
            with Image.open(P.raw_path(project, ch, pg)) as im:
                im = im.convert('RGB')
        except Exception:  # noqa: BLE001 (a raw that doesn't open: the brief reads its words only)
            continue
        k = min(1.0, BRIEF_SIDE / max(im.size))
        if k < 1:
            im = im.resize((round(im.width * k), round(im.height * k)))
        path = os.path.join(folder, f'brief-{len(out):03d}.jpg')
        im.save(path, 'JPEG', quality=BRIEF_QUALITY)
        out.append(path)
    return out


def drawn_runs(items):
    """Runs of 3 or more items in a row the OCR read at most 2 letters in, outside balloons: a word drawn a letter or a
    piece per item (B / L / A / M). -> [(numbers, where the first is)] when they line up one way on the picture."""
    out, run = [], []
    for it in items + [None]:
        b = it and (it.get('box') or it.get('text_box'))
        if it and b and it.get('kind') != 'balloon' and letters(one_line(it.get('text'))) <= 2:
            run.append((it['n'], (b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
            continue
        if len(run) >= 3:
            xs, ys = [r[1] for r in run], [r[2] for r in run]
            steps = lambda v: [b - a for a, b in zip(v, v[1:])]
            for v, less, more in ((xs, 'right to left: {} at the right', 'left to right: {} at the left'), (ys, 'bottom to top', 'top to bottom: {} at the top')):
                if all(d < 0 for d in steps(v)) or all(d > 0 for d in steps(v)):
                    out.append(([r[0] for r in run], (less if steps(v)[0] < 0 else more).format(run[0][0])))
                    break
        run = []
    return out


def page_prompt(pg, items, tags, k, size):
    lines = '\n'.join(item_line(it, tags, k) for it in items) or '(none: say the page has no letters, or give its letters as extras)'
    runs = ''.join(f"\nItems {', '.join(map(str, ns))} run {where} on the picture: if they are one word drawn a letter or a piece per item, "
                   f"each item takes the letters drawn at its own box, whatever way the word reads." for ns, where in drawn_runs(items))
    return (f"## Page {pg} (the picture, {size[0]} x {size[1]} px)\n"
            f"Items: number, default tag, kind and flags, box in the picture's pixels, room (lines x letters at the raw's size) | the OCR's words\n{lines}{runs}\n\n"
            "Answer the JSON for this page.")


HONORIFICS = ('CHAN', 'SAN', 'KUN', 'SAMA', 'SENPAI', 'SENSEI', 'TAN', 'CHI', 'DONO', 'NEE', 'NII')


def clean(text):
    """One line, `...` for `…`, and a word the raw broke over two lines whole again (CHRIS- TINA: the OCR's line break the
    model copied; a stutter, Y-YO, has no space). An honorific keeps its hyphen (MAYURI- CHAN → MAYURI-CHAN)."""
    text = re.sub(r'\s+', ' ', (text or '').replace('…', '...')).strip()
    honor = '|'.join(HONORIFICS)
    text = re.sub(rf'(?<=[^\W\d_])- (?=(?:{honor})\b)', '-', text, flags=re.I)
    return re.sub(r'(?<=[^\W\d_])- (?=[^\W\d_])', '', text)


def plain(text):
    """Letters only, capitals, no accents: what two spellings of one word share."""
    import unicodedata
    t = unicodedata.normalize('NFD', (text or '').upper())
    return ''.join(c for c in t if c.isalpha() and not unicodedata.combining(c))


def stutter(a, b):
    """Y-YO, Q-QUÉ, NO-NO, JA-JA: the piece before the hyphen repeats the word's start."""
    a, b = plain(a), plain(b)
    return len(a) <= 2 or b.startswith(a) or a == b


def mend(words, source, ocr=''):
    """The words the model glued or cut: a word cut with a hyphen whole again (AGRADE-CEMOS, SUP-PONE), unless it is a
    stutter, an honorific, or written so on the raw (`source`) and not where the raw's line breaks (`ocr`: KURI-\\nSU);
    a name with an honorific the raw writes with its hyphen gets it back (MAYURICHAN → MAYURI-CHAN)."""
    for p in (m.group(0).split('-') for m in re.finditer(r'[^\W\d_]+(?:-[^\W\d_]+)+', source or '')):
        if len(p) == 2 and plain(p[1]) in HONORIFICS:
            words = re.sub(rf'\b{re.escape(p[0])}{re.escape(p[1])}\b', f'{p[0]}-{p[1]}', words, flags=re.I)
    on_raw = {plain(m.group(0)) for m in re.finditer(r'[^\W\d_]+(?:-[^\W\d_]+)+', source or '')}
    broken = {plain(m.group(1)) for m in re.finditer(r'([^\W\d_]+)-[ \t]*\n', ocr or '')}

    def whole(m):
        p = m.group(0).split('-')
        if plain(m.group(0)) in on_raw and not any(plain(a) in broken for a in p[:-1]):
            return m.group(0)
        out = p[0]
        for a, b in zip(p, p[1:]):
            out += ('-' if stutter(a, b) or plain(b) in HONORIFICS or len(plain(b)) <= 1 else '') + b
        return out
    return re.sub(r'[^\W\d_]+(?:-[^\W\d_]+)+', whole, words)


def entries_of(got, items, tags, langs):
    """The model's answer pinned to the page's items, in their order: each language's entries [{n, tag, text, who,
    source}] (n None: an extra, after the item it named). Tags the work doesn't have go back to the item's own. ->
    ({lang: entries}, source language, items with letters it gave nothing, items it left empty)."""
    names = tag_names(tags)
    by_n = {}
    for e in got.get('items') or []:
        if isinstance(e, dict) and isinstance(e.get('n'), int):
            by_n.setdefault(e['n'], e)
    extras = {}
    for e in got.get('extra') or []:
        if isinstance(e, dict) and any(clean(e.get(l)) for l in langs):
            extras.setdefault(int(e.get('after') or 0), []).append(e)
    src = (got.get('source_lang') or '').strip().lower()[:5]
    out = {l: [] for l in langs}
    missing, empty = [], []

    ocr = {it['n']: it.get('text') or '' for it in items}

    def put(n, tag, e):
        tag = tag if tag in names else None
        source = clean(e.get('source'))
        for l in langs:
            words = clean(e.get('source') if l == src and source else e.get(l))
            words = like_raw(mend(words, source, ocr.get(n, '')) if l != src else words, source)
            if words:
                row = {'n': n, 'tag': tag, 'text': words, 'source': clean(e.get('source'))}
                if clean(e.get('who')):
                    row['who'] = clean(e.get('who'))
                out[l].append(row)

    for x in extras.get(0, []):
        put(None, x.get('tag') or 'TEXTO', x)
    for it in items:
        e = by_n.get(it['n'])
        if e is None:
            (missing if clean(it.get('text')) else empty).append(it['n'])
        elif not any(clean(e.get(l)) for l in langs):
            empty.append(it['n'])
        else:
            put(it['n'], main_tag(e.get('tag'), tags) if e.get('tag') in names else item_tag(it, tags), e)
        for x in extras.get(it['n'], []):
            put(None, x.get('tag') or 'TEXTO', x)
    known = {it['n'] for it in items}
    for after, xs in extras.items():
        if after and after not in known:
            for x in xs:
                put(None, x.get('tag') or 'TEXTO', x)
    for l in langs:
        for e in out[l]:
            e['tag'] = e['tag'] or 'TEXTO'
    return out, src, missing, empty


def like_raw(words, source):
    """A raw in capitals is translated in capitals (the rules say so; a model sometimes writes sentence case). The OCR's
    stray lower case letter (HERe?) doesn't make a raw lower case."""
    letters = [c for c in source if c.isalpha()]
    return words.upper() if len(letters) >= 3 and sum(c.isupper() for c in letters) >= 0.9 * len(letters) else words


# Common English words no Spanish or Portuguese text uses (the server's script::ENGLISH, with what the judges caught)
ENGLISH = set("""the you your yours and with what why who how when where this that these those there here they them their his her hers she
him have had was were been are its not but for from about into over under again then than too very just only also even still now out off
down all any some much many more most other another because before after while until which would could should will shall can get got gets
going gonna wanna want know think see look looks say said tell told came take took make made give gave find found need feel felt let like
good bad man men woman women people thing things time day night way world life hand eyes head right left back first last never always
maybe yes yeah wait stop please thank thanks sorry damn hell shit fuck run ran race horse rider enter gun bastard faster catch caught dead
kill easy whole through thief shut morning evening nice meet nobody anyone someone everyone something nothing everything sound waves cause
gadget gadgets wow oops ouch yay hey okay""".split())
# (a name made of these is words a reader must understand: STATUE OF LIBERTY is translated)
SMALL_EN = set("of to in on at an is be my me we us our it by or as no so up mr mrs ms".split())
# English sounds and verbs drawn as sounds: never a Spanish one
SOUNDS_EN = set("""crunch munch chomp chew swish swoosh whoosh woosh swip swipe swing splash crash snap thud thump slam smash bang boom
gasp sigh gulp sniff shake shiver tremble rumble stare glare slide grab squeeze knock creak click clap slap smack drip drop
pound punch kick slash stab rip tear grind growl roar wow fwip shff whump""".split())
# (a raw with no ? that still asks: a question word, a tag at the end, a line cut off)
ASKS = re.compile(r"\b(WHY|WHAT|WHO|WHOM|WHOSE|HOW|WHERE|WHEN|WHICH)\b|\b(YOU KNOW|RIGHT|OKAY|OK|HUH|EH|YEAH)\W*$|(\.\.\.|-)\W*$", re.I)
LAUGH_EN = re.compile(r'(HA|HE|HI|HO)\1')
# Words of Spain, and English a Spanish text keeps by habit, that the studio's Latin Spanish never uses (the guide's
# register rule; the judges caught NEVERA, BOCADILLOS, INFODUMP): -> the word to use, said when the item is asked again
PENINSULAR = {'vale': 'bueno, está bien', 'tío': 'amigo, viejo', 'tía': 'amiga', 'coger': 'tomar, agarrar', 'cogí': 'tomé',
              'coge': 'toma', 'nevera': 'refri', 'bocadillo': 'sándwich', 'bocadillos': 'sándwiches', 'vosotros': 'ustedes',
              'vosotras': 'ustedes', 'os': 'les', 'vuestro': 'su', 'vuestra': 'su', 'mola': 'está genial', 'guay': 'genial',
              'móvil': 'celular', 'ordenador': 'computadora', 'coche': 'auto', 'zumo': 'jugo', 'gafas': 'lentes',
              'chaval': 'chico', 'chavales': 'chicos', 'flipar': 'alucinar', 'pillar': 'agarrar', 'currar': 'trabajar',
              'gilipollas': 'idiota', 'hostia': 'diablos', 'joder': 'maldición'}
# (the present perfect: HE/HAS/HA/HEMOS/HAN + a participle; the guide's rule "the past is simple")
PERFECT = re.compile(r"\b(HE|HAS|HA|HEMOS|HAN)\s+(\w+(ADO|IDO|ADA|IDA|ADOS|IDOS|ADAS|IDAS)|HECHO|DICHO|VISTO|PUESTO|VUELTO|ESCRITO|ROTO|ABIERTO|MUERTO)\b", re.I)
ANGLICISMS = {'infodump': 'resumen', 'okay': 'bueno', 'ok': 'bueno', 'cool': 'genial', 'sorry': 'perdón', 'please': 'por favor'}


def letters(text):
    return sum(c.isalpha() for c in text or '')


def doubts(entries, items, lang, keep=(), terms=(), sound_tags=()):
    """What code sees wrong in one language's entries of a page, by item number: the raw's English left, a sound in
    English or a laugh with H, a line much shorter than the raw or with none of its letters, a ? or ! of the raw lost
    or a question made up, a name to keep (the brief's, the glossary's) changed, a word drawn a letter per item
    written backwards. -> {n: [why, ...]} (said to the model when it is asked again)."""
    out = {}
    say = lambda n, why: out.setdefault(n, []).append(why)
    sfx = {it['n'] for it in items if it.get('sfx')}
    by_n = {it['n']: (it.get('text') or '').replace('…', '...') for it in items}
    names = {plain(w).lower() for k in keep for w in k.split()} | {plain(w).lower() for t, _ in terms for w in t.split()}
    prev = []  # (the entries before, three back: a sentence, or a word drawn a letter per item, opens there)
    for e in entries:
        n, text, src = e.get('n'), e.get('text') or '', e.get('source') or ''
        if n is None or not src:
            prev = (prev + [text])[-3:]
            continue
        sound = n in sfx or e.get('tag') in sound_tags
        words = {w.lower() for w in re.findall(r'[^\W\d_]+', text.replace('-', ''))}
        on_raw = plain(src).lower()
        if lang != 'en':
            left = sorted(w for w in words if w in ENGLISH and w in on_raw and w not in names)
            if left:
                say(n, f"the raw's English left: {', '.join(left)}")
            loud = sorted(w for w in words if w in SOUNDS_EN)
            if loud:
                say(n, f"a sound in English: {', '.join(loud)}; write a Spanish one")
        if lang == 'es':
            # (a word the work keeps on purpose isn't one: a name, a glossary term)
            bad = sorted(w for w in words if (w in PENINSULAR or w in ANGLICISMS) and w not in names)
            if bad:
                say(n, 'not the studio\'s Latin Spanish: ' + ', '.join(f"{w} (say {PENINSULAR.get(w) or ANGLICISMS[w]})" for w in bad))
        if lang == 'es' and PERFECT.search(text):
            say(n, f"the past is simple in the studio's Spanish: {PERFECT.search(text).group(0)} (TUVE, SE LE FUE, never HE TENIDO, SE LE HA IDO)")
        if lang == 'es' and LAUGH_EN.search(plain(text)):
            say(n, 'a laugh with H: Spanish laughs with J (JAJA, JEJE, FUAJAJA)')
        if letters(src) >= 1 and not letters(text):
            say(n, "the raw's words are gone: translate them")
        elif letters(src) >= 4 and letters(text) < 0.4 * letters(src) and not sound:
            say(n, 'much shorter than the raw: every word of it has its Spanish')
        elif sound and letters(src) >= 4 and letters(text) <= 1:
            say(n, 'a sound cut to one letter: keep its length')
        if ('...' in src.replace('…', '...') or '...' in (by_n.get(n) or '')) and '...' not in text.replace('…', '...') and not sound:
            say(n, "the raw's ... is gone: keep its dots as the raw has them")
        if '?' in text and '?' not in src and not ASKS.search(src):
            say(n, 'a question the raw does not ask')
        if '?' in src and '?' not in text:
            say(n, "the raw's question is gone")
        for k in keep:
            # (its long words: MR BRAUN is SR. BRAUN in Spanish, a number may be read another way)
            long = [plain(w) for w in k.split() if len(plain(w)) >= 4]
            if long and plain(k) in plain(src) and not all(w in plain(text) for w in long):
                say(n, f'{k} is a name: keep it as written')
        for t, tr in terms:
            # (its gender and number may change: BENDECIDO is BENDECIDA said of Luna)
            stems = [plain(w)[:-1] if len(plain(w)) > 4 else plain(w) for w in tr.split()]
            if tr and len(plain(t)) >= 3 and plain(t) in plain(src) and not re.search('[A-Z]?'.join(map(re.escape, stems)), plain(text)):
                say(n, f'the glossary: {t} → {tr}')
        lacks = marks_hint(text, ' '.join(prev))
        if lang == 'es' and not sound and lacks:
            say(n, f"{' and '.join(lacks)} missing where the sentence opens")
        prev = (prev + [text])[-3:]
    # (numbers off: an item's words, as the model read them, are another item's as the OCR read them)
    import difflib
    ocr = {it['n']: plain(it.get('text')) for it in items if letters(it.get('text')) >= 6}
    like = lambda a, b: difflib.SequenceMatcher(None, a, b).ratio()
    for e in entries:
        n, mine = e.get('n'), plain(e.get('source'))
        if n is None or len(mine) < 6 or (n in ocr and like(mine, ocr[n]) >= 0.5):
            continue
        other = max((m for m in ocr if m != n and abs(m - n) <= 3), key=lambda m: like(mine, ocr[m]), default=None)
        if other is not None and like(mine, ocr[other]) >= 0.75:
            say(n, f"these are item {other}'s words ({one_line(items[[it['n'] for it in items].index(other)].get('text'))}): give each item its own")
    # (a word drawn a letter per item, read backwards from the model's own reading)
    run = []
    for e in entries + [{}]:
        if e.get('n') is not None and len(plain(e.get('source'))) == 1:
            run.append(e)
            continue
        if len(run) >= 3:
            a, b = ''.join(plain(x['source']) for x in run), ''.join(plain(x['text']) for x in run)
            if b == a[::-1] and a != b:
                for x in run:
                    say(x['n'], f'a word drawn a letter per item ({a}): its letters in the items\' order, never backwards')
        run = []
    return out


def marks_hint(text, before=''):
    """A Spanish entry's ¡ or ¿ that look missing, for the coherence pass to judge: a closer with no opener in it nor
    one left open in the entry before (a sentence may run over two balloons)."""
    out = []
    for o, c in (('¡', '!'), ('¿', '?')):
        if text.count(c) > text.count(o) and before.count(o) <= before.count(c):
            out.append(o)
    return out


def open_marks(text, before=''):
    """A Spanish entry that ends in ! or ? with its opener missing (marks_hint): the opener put where that sentence starts,
    in the closers' mirrored order (QUÉ?! is ¡¿QUÉ?!). Only that obvious case; any other doubt stays for the checks."""
    lacks = marks_hint(text, before)
    m = re.search(r'([!?]+)\s*$', text)
    if not lacks or not m:
        return text
    want = ''.join({'!': '¡', '?': '¿'}[c] for c in reversed(m.group(1)) if {'!': '¡', '?': '¿'}[c] in lacks)
    want = ''.join(dict.fromkeys(want))
    body = text[:m.start()]
    # (the sentence starts after the last end of another inside the entry: `. ` `! ` `? ` `… `, or at the entry's start)
    cut = max((x.end() for x in re.finditer(r'(?:[.!?…]+)\s+', body)), default=0)
    while cut < len(body) and body[cut] in ' \n"«—-':
        cut += 1
    if body[cut:cut + 1] in ('¡', '¿'):
        return text
    return text[:cut] + want + text[cut:]


def guion_text(entries, note=''):
    """Entries in the guion's own format: `TAG: text`, a blank line between them, the page's note first as a `#` line.
    Their items go apart (`guion_pins`): the text never says them."""
    rows = [f"# {clean(note)}"] if clean(note) else []
    rows += [f"{e['tag']}: {e['text']}" for e in entries]
    return '\n\n'.join(rows)


def guion_pins(entries):
    """Each entry's pin, in `guion_text`'s order (src/script.rs `pins`): its item, None for an extra."""
    return [e.get('n') for e in entries]


def small_raw(project, ch, pg, folder):
    """The raw at IMAGE_SIDE as a JPEG in `folder`. -> (path, scale from the raw's pixels, size)."""
    from PIL import Image
    with Image.open(P.raw_path(project, ch, pg)) as im:
        im = im.convert('RGB')
    k = min(1.0, IMAGE_SIDE / max(im.size))
    if k < 1:
        im = im.resize((round(im.width * k), round(im.height * k)))
    path = os.path.join(folder, f'{pg}.jpg')
    im.save(path, 'JPEG', quality=85)
    return path, k, im.size


def asked(call, tries=2, log=print, what='', pay=lambda u: None):
    """A model's call, once more after a broken answer or a dropped connection. Each call that answered is paid
    (`pay`, its usage) as soon as it returns, a broken answer too: it cost. -> (answer, usages, tries)."""
    usage, n = [], 0
    while True:
        try:
            got, u = call()
            usage.append(u)
            pay(u)
            return got, usage, n + 1
        except Exception as e:  # noqa: BLE001 (one more try: a broken JSON, a dropped connection, the SDK's retries spent)
            if getattr(e, 'usage', None):
                usage.append(e.usage)
                pay(e.usage)
            n += 1
            log(f'{what}: {type(e).__name__}: {str(e)[:200]}')
            if n >= tries:
                raise
            time.sleep(2)


def call_key(what):
    """A call's part of its charge's key: letters, digits and `._-` only, short (the whole key is at most 100)."""
    return re.sub(r'[^A-Za-z0-9._-]', '_', what)[:48]


def halted(req):
    """The server said no new call starts (the scan can't go on): its file is there."""
    return bool(req.get('halt')) and os.path.exists(req['halt'])


HALTED = 'out of balance: no new call started'


def one_page(req, pg, pre, folder, log, emit=lambda s: None, pay=lambda pg, key: (lambda u: None)):
    if halted(req):
        return {'page': pg, 'error': HALTED, 'secs': 0}
    emit(json.dumps({'started': pg}))
    langs, tags = req['langs'], req.get('tags') or []
    items = req['items'].get(pg) or []
    t0 = time.time()
    try:
        img, k, size = small_raw(req['project'], req['ch'], pg, folder)
    except Exception as e:  # noqa: BLE001 (a raw that doesn't open fails its page, not the run)
        return {'page': pg, 'error': f'the raw does not open: {type(e).__name__}: {str(e)[:200]}', 'secs': round(time.time() - t0, 1)}
    model = model_id(req.get('model'))
    effort = effort_of(model, req.get('effort'), page=True)
    sc = schema(langs)
    try:
        got, usage, tries = asked(lambda: llmcall.call(model, [img], page_prompt(pg, items, tags, k, size), sc, effort=effort, cached_prefix=pre,
                                                       max_tokens=req.get('max_tokens') or 16000, timeout=300), log=log, what=pg, pay=pay(pg, f'p.{pg}'))
    except Exception as e:  # noqa: BLE001
        return {'page': pg, 'error': f'{type(e).__name__}: {str(e)[:300]}', 'secs': round(time.time() - t0, 1)}
    ents, src, missing, empty = entries_of(got, items, tags, langs)
    seen = page_doubts(ents, items, langs, src, req, tags)
    asked_again = {}
    if (missing or seen) and not halted(req):
        # (an answer that left items with words out, or that the checks doubt: those asked once more; an item's new
        # answer taken where it has fewer doubts, a missing one always)
        why = [f"items {', '.join(map(str, missing))} left out: they have letters"] if missing else []
        why += [f"item {n}: {'; '.join(w)}" for n, w in sorted(seen.items())]
        ask = page_prompt(pg, items, tags, k, size) + "\n\nYour first answer has these problems:\n- " + '\n- '.join(why) + \
            "\nAnswer every item of the list again, those fixed (one you are sure of may stay as it was)."
        try:
            more, u2, t2 = asked(lambda: llmcall.call(model, [img], ask, sc, effort=effort, cached_prefix=pre, max_tokens=req.get('max_tokens') or 16000, timeout=300),
                                 tries=1, log=log, what=f'{pg} again', pay=pay(pg, f'p.{pg}.again'))
            usage += u2; tries += t2
            new = {e['n']: e for e in more.get('items') or [] if isinstance(e, dict) and isinstance(e.get('n'), int)}
            trial = dict(got, items=[new.get(e.get('n'), e) if isinstance(e, dict) and e.get('n') in seen else e for e in got.get('items') or []]
                         + [new[n] for n in missing if n in new])
            ents2, _, _, _ = entries_of(trial, items, tags, langs)
            seen2 = page_doubts(ents2, items, langs, src, req, tags)
            take = {n for n in seen if len(seen2.get(n, [])) < len(seen[n])} | set(missing)
            got = dict(got, items=[new[e['n']] if isinstance(e, dict) and e.get('n') in take and e['n'] in new else e for e in got.get('items') or []]
                       + [new[n] for n in missing if n in new])
            ents, src, missing, empty = entries_of(got, items, tags, langs)
            asked_again = {n: w for n, w in seen.items()}
            seen = page_doubts(ents, items, langs, src, req, tags)
        except Exception as e:  # noqa: BLE001 (the first answer stands, its missing items said)
            log(f'{pg} again: {e}')
    if 'es' in langs and src != 'es':
        sounds = {t['name'] for t in tags if t.get('role') == 'sound'}
        prev = []
        for e in ents['es']:
            if e.get('tag') not in sounds and e.get('tag') != 'SFX':
                e['text'] = open_marks(e['text'], ' '.join(prev))
            prev = (prev + [e['text']])[-3:]
        seen = page_doubts(ents, items, langs, src, req, tags)
    mend_entries(ents, items, langs, src, req)
    note = got.get('note') or ''
    out = {'page': pg, 'source_lang': src, 'secs': round(time.time() - t0, 1), 'tries': tries, 'usage': usage, 'note': clean(note),
           'langs': {l: {'text': guion_text(ents[l], note), 'pins': guion_pins(ents[l]), 'entries': ents[l]} for l in langs}}
    if missing:
        out['missing'] = missing
    if empty:
        out['empty'] = empty
    if asked_again:
        out['asked_again'] = {str(n): w for n, w in asked_again.items()}
    if seen:
        out['doubts'] = {str(n): w for n, w in seen.items()}
    return out


def mend_entries(ents, items, langs, src, req):
    """What code knows better than the model, set in a page's entries: a name the work keeps as written (the brief's
    keep, a glossary term the same in Spanish) spelled as it is, where the OCR's misreading reached the source or the
    translation; a marks-only item (a «...?» balloon) its marks, the Spanish way, when the model gave anything else."""
    terms = req.get('terms') or ()
    kept = name_words(req.get('keep') or (), [(t, tr) for t, tr in terms if plain(t) == plain(tr)])
    every = name_words(req.get('keep') or (), terms)
    ocr = {it['n']: it.get('text') or '' for it in items}
    for l in langs:
        for e in ents[l]:
            e['source'] = fix_names(e.get('source') or '', every)[0]
            e['text'] = fix_names(e['text'], kept)[0]
            raw = ocr.get(e.get('n'), '')
            if marks_only(raw) and not letters(e['text']):
                want = marks_es(raw) if l == 'es' and l != src else re.sub(r'\s+', '', raw.replace('…', '...'))
                if re.sub(r'\s+', '', e['text']) != re.sub(r'\s+', '', want):
                    e['text'] = want


def page_doubts(ents, items, langs, src, req, tags):
    """doubts() over every language translated (not the raw's own), by item."""
    out = {}
    sounds = {t['name'] for t in tags if t.get('role') == 'sound'}
    for l in langs:
        if l == src:
            continue
        for n, w in doubts(ents[l], items, l, req.get('keep') or (), req.get('terms') or () if l == 'es' else (), sounds).items():
            out.setdefault(n, []).extend(x for x in w if x not in out.get(n, []))
    return out


COHERENCE_SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['changes'], 'properties': {'changes': {'type': 'array', 'items': {
    'type': 'object', 'additionalProperties': False, 'required': ['page', 'lang', 'k', 'was', 'text', 'why'],
    'properties': {'page': {'type': 'string'}, 'lang': {'type': 'string'}, 'k': {'type': 'integer'}, 'was': {'type': 'string'}, 'text': {'type': 'string'},
                   'why': {'type': 'string'}}}}}}


def coherence_prompt(done, langs, req=None):
    """The chapter as translated, an entry a line with its key (page, lang, k), for the coherence pass; what the checks
    still doubt after an entry (`req`: its items, keep and terms)."""
    rows, req = [], req or {}
    for r in sorted(done, key=lambda r: r['page']):
        for l in langs:
            prev = ''
            es = r['langs'][l]['entries']
            seen = doubts(es, (req.get('items') or {}).get(r['page']) or [], l, req.get('keep') or (), req.get('terms') or () if l == 'es' else ()) \
                if l != r.get('source_lang') else {}
            for k, e in enumerate(es):
                who = f" ({e['who']})" if e.get('who') else ''
                lacks = marks_hint(e['text'], prev) if l == 'es' and e['tag'] != 'SFX' else []
                said = [w for w in seen.get(e.get('n'), []) if 'missing where' not in w]
                rows.append(f"{r['page']} {l} {k} [{e['tag']}]{who} {json.dumps(e.get('source') or '', ensure_ascii=False)} → {json.dumps(e['text'], ensure_ascii=False)}"
                            + (f"  (no {' '.join(lacks)}?)" if lacks else '') + (f"  ({'; '.join(said)}?)" if said else ''))
                prev = e['text']
    return ("## The chapter as translated, page by page (page lang k [tag] (who) raw → translation)\n" + '\n'.join(rows) + "\n\n"
            "Read the whole chapter's translation once, as its reader will: the same name spelled one way, each pair's tú or usted "
            "kept from page to page (as the brief and the pages before say), each recurring term translated one way (the glossary "
            "wins), a sentence that runs across balloons or pages one sentence whose ¿ ¡ open and close where it starts and ends, "
            "marks the Spanish way (`(no ¡?)` after an entry: an opener looks missing; a sound keeps its own), no English left "
            "(`(the raw's English left: …?)` after an entry: what code doubts, yours to judge), gender and number "
            "agreeing with who is spoken of (a glossary word too: BENDECIDO said of a girl is BENDECIDA). Answer only the entries to change, by their key (page, lang, k), `was` its translation as it is now, word for word, with the whole new text and why in "
            "a few Spanish words. Nothing else: a line that is right stays; no style rewrites, nothing «more natural», "
            "every word of the raw kept. Nothing to change: an empty list.")


def apply_changes(done, changes, langs, req=None):
    """The coherence pass's changes on the pages' entries, none that the checks doubt for what the line it replaces had not
    (`req`: its items, keep and terms). -> {page: [(lang, k, was, now, why)]} of what changed."""
    by_page = {r['page']: r for r in done}
    req = req or {}

    def worse(pg, lang, es, k, now):
        its = (req.get('items') or {}).get(pg) or []
        terms = req.get('terms') or () if lang == 'es' else ()
        said = lambda ents: set(doubts(ents, its, lang, req.get('keep') or (), terms).get(es[k].get('n'), []))
        return bool(said(es[:k] + [dict(es[k], text=now)] + es[k + 1:]) - said(es))
    out = {}
    for c in changes:
        r = by_page.get(c.get('page'))
        lang, k, now, was = c.get('lang'), c.get('k'), clean(c.get('text')), clean(c.get('was')).upper()
        if not r or lang not in langs or not now:
            continue
        es = r['langs'][lang]['entries']
        # (only where the text it quotes is: a key that points at another entry would rewrite a line it never read)
        if not (isinstance(k, int) and 0 <= k < len(es) and es[k]['text'].upper() == was):
            k = next((j for j, e in enumerate(es) if e['text'].upper() == was), None)
        if k is None or es[k]['text'] == now or worse(r['page'], lang, es, k, now):
            continue
        out.setdefault(r['page'], []).append((lang, k, es[k]['text'], now, clean(c.get('why'))))
        es[k]['text'] = now
    for pg in out:
        r = by_page[pg]
        for l in langs:
            r['langs'][l]['text'] = guion_text(r['langs'][l]['entries'], r.get('note') or '')
            r['langs'][l]['pins'] = guion_pins(r['langs'][l]['entries'])
    return out


def usd_of(u):
    """A call's cost at the server's prices (DeepSeek's call says its own)."""
    if 'usd' in u:
        return float(u['usd'])
    p = PRICES.get(u.get('model'), PRICES['claude-sonnet-5-5'])
    return (u.get('input', 0) * p[0] + u.get('output', 0) * p[1] + u.get('cache_read', 0) * p[2] + u.get('cache_write', 0) * p[3]) / 1e6


# USD per million tokens: input, output, cache read, cache write (the server's [ai.prices])
PRICES = {'claude-opus-5-5': (4.0, 20.0, 0.20, 5.0), 'claude-sonnet-5-5': (2.0, 10.0, 0.20, 2.5), 'claude-haiku-5-5': (0.10, 0.50, 0.01, 0.125)}


def cache_said(spend):
    """Of the input tokens of the calls that share the prefix, the share read from the cache."""
    read = sum(u.get('cache_read', 0) for u in spend)
    total = sum(u.get('input', 0) + u.get('cache_read', 0) + u.get('cache_write', 0) for u in spend)
    return {'read': read, 'input': total, 'hit': round(read / total, 3) if total else 0}


def run(req, emit=print, log=lambda *a: print(*a, file=sys.stderr, flush=True)):
    """The brief (or the one given), then every page of `req` side by side (`at_once`), each answered with `emit` as its
    call ends, then the coherence pass; `only_brief`: the brief alone. Each call that answered is said (`spent`) and
    logged as soon as it returns, by its own key: the server charges it then. -> the end's summary."""
    t0 = time.time()
    one, said = threading.Lock(), emit

    def emit(line):
        with one:  # (the pages' threads: a line at a time)
            said(line)

    rl = P.rules(req['project'])
    # (the work's scan's own translating prompt, when it has one; a prompt's test gives its text in `prompts`)
    import prompts
    if req.get('prompts') is not None:
        prompts.use(req['prompts'])
    else:
        prompts.use_work(P.proj_dir(req['project']))
    langs = req['langs']
    tags = req.get('tags') or []
    model = model_id(req.get('model'))
    effort = effort_of(model, req.get('effort'))
    bill = req.get('bill', True)
    spend, shared = [], []

    def pay(pg, key):
        """What a call of `key` cost, said and logged the moment it returns: the first `key`, a second `key.2`..."""
        n = [0]

        def paid(u):
            n[0] += 1
            line = dict(u, call=call_key(key if n[0] == 1 else f'{key}.{n[0]}'))
            with one:
                spend.append(u)
            if req.get('run'):
                line['run'] = req['run']
            if bill:
                # (tagged with its run and its call: what the run charged is read back from these lines)
                P.log_spend(req['project'], req['ch'], pg, line, 'chapter_translate')
            emit(json.dumps({'spent': line}, ensure_ascii=False))
        return paid

    order = req.get('all') or req['pages']
    # (a name the work knows, misread by the OCR, is the name before any model reads it: the glossary's from the start)
    req = dict(req, items=names_in_items(req.get('items') or {}, name_words((), glossary_terms(rl)), log))
    chapter = chapter_text(order, req['items'])
    before = req.get('before') or []
    brief, brief_secs, keep, terms = '', 0.0, [], []
    failed = ''
    given = req.get('given_brief')
    if given:
        brief, keep = (given.get('text') or '').strip(), list(given.get('keep') or [])
    elif req.get('brief', True):
        try:
            with tempfile.TemporaryDirectory(prefix='capikoma-brief-') as folder:
                pics = brief_pictures(req['project'], req['ch'], order, folder) if req.get('images') else []
                got, usage, _ = asked(lambda: llmcall.call(model, pics, brief_prompt(rl, langs, chapter, before, bool(pics)), brief_schema(langs), effort=effort,
                                                           max_tokens=6000, timeout=180), log=log, what='brief', pay=pay(req['pages'][0], 'brief'))
            brief = (got.get('brief') or '').strip()
            keep = not_examples(kept_names(got.get('keep'), rl), chapter)
            terms = not_examples(brief_terms(got.get('terms'), langs, keep, rl), chapter, key=lambda t: t['original'])
        except Exception as e:  # noqa: BLE001 (only context: the pages go on without it)
            log(f'brief: {e}')
            failed = f'{type(e).__name__}: {str(e)[:200]}'
        brief_secs = round(time.time() - t0, 1)
        shown = brief + (f"\n\nSe quedan como están: {', '.join(keep)}." if keep else '')
        told = {'brief': shown, 'text': brief, 'keep': keep, 'terms': terms, 'secs': brief_secs, 'images': bool(req.get('images'))}
        emit(json.dumps(told | ({'error': failed} if failed else {}), ensure_ascii=False))
    if req.get('only_brief'):
        end = {'secs': round(time.time() - t0, 1), 'brief_secs': brief_secs, 'model': model, 'effort': effort, 'usd': round(sum(usd_of(u) for u in spend), 5),
               'pages': 0, 'only_brief': True}
        emit(json.dumps({'end': end}, ensure_ascii=False))
        return end
    req = dict(req, keep=keep, terms=glossary_terms(rl))
    # (and the brief's names too, now)
    req['items'] = names_in_items(req.get('items') or {}, name_words(keep, req['terms']), log)
    chapter = chapter_text(order, req['items'])
    pre = prefix(rl, tags, before, langs, req.get('corrections') or [], brief, chapter, model, keep)
    if len(req['pages']) > 1 and req.get('warm', True) and not halted(req):
        try:
            paid = pay(req['pages'][0], 'warm')
            u = llmcall.warm(model, pre, schema(langs), effort_of(model, req.get('effort'), page=True))  # (the pages' effort: another misses the cache)
            paid(u)
            shared.append(u)
        except Exception as e:  # noqa: BLE001 (only the cache: the pages go on)
            log(f'warm: {e}')
    warm_secs = round(time.time() - t0, 1)
    results, first = [], None
    with tempfile.TemporaryDirectory(prefix='capikoma-tr-') as folder, \
            concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(req.get('at_once') or AT_ONCE))) as pool:
        ends = [pool.submit(one_page, req, pg, pre, folder, log, emit, pay) for pg in req['pages']]
        for f in concurrent.futures.as_completed(ends):
            r = f.result()
            shared.extend(r.get('usage') or [])
            r['usd'] = round(sum(usd_of(u) for u in r.get('usage') or []), 5)
            first = first or round(time.time() - t0, 1)
            results.append(r)
            emit(json.dumps(r, ensure_ascii=False))
    pages_secs = round(time.time() - t0, 1)
    done = [r for r in results if not r.get('error')]
    co = {}
    if req.get('coherence', True) and len(done) > 1 and not halted(req):
        c0 = time.time()
        try:
            got, usage, _ = asked(lambda: llmcall.call(model, [], coherence_prompt(done, langs, req), COHERENCE_SCHEMA, effort=effort, cached_prefix=pre,
                                                       max_tokens=16000, timeout=300), log=log, what='coherence', pay=pay(req['pages'][0], 'coherence'))
            shared.extend(usage)
            changed = apply_changes(done, got.get('changes') or [], langs, req)
            co = {'secs': round(time.time() - c0, 1), 'usd': round(sum(usd_of(u) for u in usage), 5),
                  'changed': {pg: [{'lang': l, 'k': k, 'was': a, 'now': b, 'why': w} for l, k, a, b, w in ch] for pg, ch in changed.items()}}
            emit(json.dumps({'coherence': co}, ensure_ascii=False))
            for r in done:
                if r['page'] in changed:
                    emit(json.dumps({'page': r['page'], 'pass': 'coherence', 'langs': r['langs'], 'source_lang': r.get('source_lang'),
                                     'changed': co['changed'][r['page']]}, ensure_ascii=False))
        except Exception as e:  # noqa: BLE001 (the pages are written: only the second look is lost)
            co = {'error': f'{type(e).__name__}: {str(e)[:300]}', 'secs': round(time.time() - c0, 1)}
            emit(json.dumps({'coherence': co}, ensure_ascii=False))
    slow = max(results, key=lambda r: r.get('secs') or 0, default=None)
    end = {'secs': round(time.time() - t0, 1), 'brief_secs': brief_secs, 'warm_secs': warm_secs, 'first_secs': first, 'pages_secs': pages_secs,
           'model': model, 'effort': effort, 'usd': round(sum(usd_of(u) for u in spend), 4), 'pages': len(results),
           'failed': [r['page'] for r in results if r.get('error')], 'slowest': slow and {'page': slow['page'], 'secs': slow.get('secs')},
           'tries': sum(r.get('tries', 1) - 1 for r in results), 'prefix_chars': len(pre), 'cache': cache_said(shared),
           'coherence': {k: v for k, v in co.items() if k != 'changed'} | ({'pages': len(co['changed'])} if co.get('changed') is not None else {})}
    if halted(req):
        end['halted'] = True
    emit(json.dumps({'end': end}, ensure_ascii=False))
    return end


if __name__ == '__main__':
    src = sys.argv[1] if len(sys.argv) > 1 else '-'
    req = json.load(sys.stdin if src == '-' else open(src, encoding='utf-8'))
    run(req, emit=lambda s: print(s, flush=True))
