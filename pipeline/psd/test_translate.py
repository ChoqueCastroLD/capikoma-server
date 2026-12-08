import io
import json
import os
import re
import unittest
from unittest import mock

import llmcall
import page as P
import translate as T

TAGS = [{'name': 'TEXTO', 'role': 'dialogue'}, {'name': 'SFX', 'role': 'sound'}, {'name': 'GRITO', 'role': 'shout'}, {'name': 'NARRACION', 'role': 'narration'}]
ITEMS = [{'n': 1, 'kind': 'balloon', 'text': 'LUNA!', 'box': [600, 100, 720, 360], 'room': {'lines': 6, 'chars': 5}},
         {'n': 2, 'kind': 'balloon', 'text': 'GET\nIT IN', 'font_hint': {'role': 'shout'}},
         {'n': 3, 'kind': 'free', 'text': 'THOK', 'sfx': True, 'sure': False},
         {'n': 4, 'kind': 'free', 'text': ''}]


class OneSourceOfRules(unittest.TestCase):
    def test_the_guides_section_without_the_agents_tools(self):
        r = P.translating_rules()
        self.assertTrue(r.startswith("## Translating (the work's rules win)"))
        for word in ('vzoom', 'vpost', 'page_auto', 'letter_items', '<!--', 'too_long', 'In solo type'):
            self.assertNotIn(word, r)
        self.assertIn("the next page if a line hangs", r)
        self.assertIn("\n- Who speaks, when the next page needs it", r)
        for rule in ('Latin neutral Spanish', 'The past is simple', 'B-BUT → P-PERO', 'Gender and number', '¡¿QUÉ?!', 'Letters are never rejected'):
            self.assertIn(rule, r)

    def test_the_server_includes_the_same_file(self):
        with open(os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'agentapi.rs'), encoding='utf-8') as f:
            rs = f.read()
        self.assertIn('include_str!("../pipeline/psd/translating.md")', rs)
        self.assertNotIn("## Translating (the work's rules win)", rs)


class Prompt(unittest.TestCase):
    RL = {'glosario': [{'original': 'BLESSED', 'traduccion': 'BENDECIDO'}], 'voces': [{'personaje': 'Agni', 'trato': 'tú'}], 'zzfuera': 1}
    BEFORE = [{'page': 'p009', 'lang': 'es', 'text': '1| TEXTO: ¡LUNA!', 'from': 'lettered'}, {'page': 'p010', 'lang': 'es', 'text': '# Agni a Luna\n2| GRITO: ¡OYE!'},
              {'page': 'p010', 'lang': 'pt', 'text': '1| TEXTO: OI'}]

    def test_prefix_is_the_same_for_every_page_and_in_the_agreed_order(self):
        fixed = [{'source': 'BROTHER', 'was': 'HERMANO', 'now': 'HERMANITO', 'lang': 'es', 'who': 'Luna > Agni'}]
        chapter = T.chapter_text(['p011', 'p012'], {'p011': ITEMS, 'p012': []})
        a = T.prefix(self.RL, TAGS, self.BEFORE, ['es'], fixed, 'Agni → Luna: tú', chapter)
        self.assertEqual(a.encode(), T.prefix(self.RL, TAGS, self.BEFORE, ['es'], fixed, 'Agni → Luna: tú', chapter).encode())
        heads = ["## Translating", "## The work's rules", "## The work's tags", "## How the person corrected", "## The chapter's brief",
                 "## The whole chapter's words", "## The pages before"]
        at = [a.index(h) for h in heads]
        self.assertEqual(at, sorted(at), 'rules, Reglas, tags, corrections, brief, the chapter, the pages before')
        self.assertIn('BENDECIDO', a)
        self.assertNotIn('zzfuera', a)
        self.assertIn('- SFX (sound)', a)
        self.assertIn('A sound item takes SFX.', a)
        self.assertIn('"BROTHER" (Luna > Agni): "HERMANO" → "HERMANITO"', a)
        self.assertIn('### p011\n1: LUNA!\n2: GET IT IN\n3 sfx: THOK\n4: (no reading)', a)
        self.assertIn('### p012\n(no items)', a)
        self.assertLess(a.index('### p009 (es, lettered)'), a.index('### p010 (es)'))
        self.assertNotIn('(pt)', a, 'only the languages asked')
        self.assertIn('neutral Latin American Spanish', a)
        self.assertIn('`!` → `¡!`', a, 'marks alone are text')
        self.assertNotIn('## Page', a, "no page's own words in the shared part")

    def test_parts_left_out_when_empty(self):
        a = T.prefix({}, TAGS, [], ['es'])
        for h in ('## How the person corrected', "## The chapter's brief", "## The whole chapter's words", '## The pages before'):
            self.assertNotIn(h, a)

    def test_pages_before_keep_the_latest_when_long(self):
        before = [{'page': f'p{i:03}', 'lang': 'es', 'text': 'x' * 5000} for i in range(1, 11)]
        t = T.before_text(before, ['es'])
        self.assertIn('### p010', t)
        self.assertNotIn('### p001', t)
        self.assertLessEqual(len(t), T.BEFORE_MAX)

    def test_page_prompt_lists_items_scaled(self):
        p = T.page_prompt('p002', ITEMS, TAGS, 0.5, (800, 1200))
        self.assertIn('1 TEXTO balloon box 300,50,360,180 room 6x5 | "LUNA!"', p)
        self.assertIn('2 GRITO balloon', p)
        self.assertIn('3 SFX free sfx unsure', p)
        self.assertIn('4 TEXTO free | (the OCR read nothing: read it on the picture', p)

    def test_the_prompts_own_examples_stay_only_when_the_chapter_has_them(self):
        self.assertEqual(T.not_examples(['DK PEPPER', 'AGNI', 'MAYURI-CHAN'], 'p001 [1] AGNI! LUNA...'), ['AGNI'])
        self.assertEqual(T.not_examples(['DK PEPPER'], 'p003 [7] NOTHING BUT DK PEPPER...'), ['DK PEPPER'])
        terms = [{'original': 'MAYURI-CHAN'}, {'original': 'SAN'}]
        self.assertEqual(T.not_examples(terms, 'p001 [1] SAN', key=lambda t: t['original']), [{'original': 'SAN'}])

    def test_brief_prompt_has_the_chapter_and_the_pages_before(self):
        b = T.brief_prompt(self.RL, ['es'], '### p001\n1: HI', self.BEFORE)
        self.assertIn('### p001\n1: HI', b)
        self.assertIn('## The pages before', b)
        self.assertIn('BENDECIDO', b)


class Tags(unittest.TestCase):
    def test_role_then_sound_then_texto(self):
        self.assertEqual(T.item_tag(ITEMS[1], TAGS), 'GRITO')
        self.assertEqual(T.item_tag(ITEMS[2], TAGS), 'SFX')
        self.assertEqual(T.item_tag(ITEMS[0], TAGS), 'TEXTO')
        self.assertEqual(T.item_tag({'n': 1, 'font_hint': {'role': 'thought'}}, TAGS), 'TEXTO', 'a role the work has no tag for')
        self.assertEqual(T.item_tag({'n': 1, 'sfx': True}, []), 'TEXTO')
        self.assertEqual(T.tag_names([]), ['TEXTO'])


class Pinning(unittest.TestCase):
    def test_entries_follow_the_items_order_tags_checked_extras_placed(self):
        got = {'source_lang': 'EN', 'note': 'Agni a Luna',
               'items': [{'n': 3, 'tag': 'SFX', 'source': 'THOK', 'es': '¡TOC!'},
                         {'n': 1, 'tag': 'INVENTADO', 'source': 'LUNA!', 'es': '¡LUNA!\n'},
                         {'n': 9, 'tag': 'TEXTO', 'source': 'X', 'es': 'NO ESTÁ'},
                         {'n': 4, 'tag': 'TEXTO', 'source': '', 'es': ''}],
               'extra': [{'after': 1, 'tag': 'GRITO', 'source': 'HEY', 'es': '¡OYE!'}, {'after': 0, 'tag': 'NARRACION', 'source': 'ONE DAY', 'es': 'UN DÍA…'}]}
        out, src, missing, empty = T.entries_of(got, ITEMS, TAGS, ['es', 'en'])
        self.assertEqual(src, 'en')
        self.assertEqual([{k: e[k] for k in ('n', 'tag', 'text')} for e in out['es']],
                         [{'n': None, 'tag': 'NARRACION', 'text': 'UN DÍA...'}, {'n': 1, 'tag': 'TEXTO', 'text': '¡LUNA!'},
                          {'n': None, 'tag': 'GRITO', 'text': '¡OYE!'}, {'n': 3, 'tag': 'SFX', 'text': '¡TOC!'}])
        self.assertEqual(out['es'][3]['source'], 'THOK')
        self.assertEqual([e['text'] for e in out['en']], ['ONE DAY', 'LUNA!', 'HEY', 'THOK'], "the raw's own language is its words")
        self.assertEqual(missing, [2], 'letters the model gave nothing are said')
        self.assertEqual(empty, [4])

    def test_marks_alone_are_an_entry(self):
        items = [{'n': 1, 'kind': 'balloon', 'text': ''}, {'n': 2, 'kind': 'balloon', 'text': '...'}, {'n': 3, 'kind': 'balloon', 'text': '!?'}]
        got = {'source_lang': 'en', 'note': '', 'extra': [],
               'items': [{'n': 1, 'tag': 'TEXTO', 'who': '', 'source': '. . .', 'es': '. . .'},
                         {'n': 2, 'tag': 'TEXTO', 'who': 'Agni > Luna', 'source': '...', 'es': '…'},
                         {'n': 3, 'tag': 'TEXTO', 'who': '', 'source': '!?', 'es': '¡¿?!'}]}
        out, _, missing, empty = T.entries_of(got, items, TAGS, ['es'])
        self.assertEqual([e['text'] for e in out['es']], ['. . .', '...', '¡¿?!'])
        self.assertEqual(out['es'][1]['who'], 'Agni > Luna')
        self.assertEqual((missing, empty), ([], []))
        self.assertEqual(T.guion_text(out['es']), 'TEXTO: . . .\n\nTEXTO: ...\n\nTEXTO: ¡¿?!')
        self.assertEqual(T.guion_pins(out['es']), [1, 2, 3])
        _, _, missing, _ = T.entries_of({'items': [], 'extra': []}, items, TAGS, ['es'])
        self.assertEqual(missing, [2, 3], 'marks the OCR read and the model left out are missing')

    def test_a_change_lands_only_where_its_text_is(self):
        done = [{'page': 'p001', 'note': '', 'langs': {'es': {'text': '', 'entries': [{'n': 1, 'tag': 'TEXTO', 'text': 'HOLA'}, {'n': 2, 'tag': 'SFX', 'text': '¡SHHH!'}]}}}]
        got = T.apply_changes(done, [{'page': 'p001', 'lang': 'es', 'k': 0, 'was': '¡shhh!', 'text': '¡SHH!', 'why': 'its key off by one'}], ['es'])
        self.assertEqual(got, {'p001': [('es', 1, '¡SHHH!', '¡SHH!', 'its key off by one')]})
        self.assertEqual([e['text'] for e in done[0]['langs']['es']['entries']], ['HOLA', '¡SHH!'])

    def test_a_word_the_raw_broke_is_whole(self):
        self.assertEqual(T.clean('¡¡YA TE DIJE QUE NO SOY CHRIS- TINA!!'), '¡¡YA TE DIJE QUE NO SOY CHRISTINA!!')
        self.assertEqual(T.clean('Y-YO... PERO- 3 - 4'), 'Y-YO... PERO- 3 - 4', 'a stutter, a cut and numbers stay')
        self.assertEqual(T.clean('…ESPERA\nUN POCO'), '...ESPERA UN POCO')

    def test_capitals_like_the_raw_and_marks_hints(self):
        got = {'source_lang': 'en', 'items': [{'n': 1, 'tag': 'TEXTO', 'who': '', 'source': "I'M BLESSED!", 'es': '¡Soy bendecida!'},
                                              {'n': 2, 'tag': 'TEXTO', 'who': '', 'source': '¡fiesta hoy!', 'es': '¡fiesta hoy!'}], 'extra': []}
        out, *_ = T.entries_of(got, [{'n': 1}, {'n': 2}], TAGS, ['es'])
        self.assertEqual([e['text'] for e in out['es']], ['¡SOY BENDECIDA!', '¡fiesta hoy!'])
        self.assertEqual(T.like_raw('¿Por qué están aquí?', 'WHY ARE THEY HERe? BECAUSE THEY ARE LAB MEMS'), '¿POR QUÉ ESTÁN AQUÍ?')
        self.assertEqual(T.marks_hint('YA ESTÁ!'), ['¡'])
        self.assertEqual(T.marks_hint('Y TÚ?!'), ['¡', '¿'])
        self.assertEqual(T.marks_hint('LO QUE VINE A BUSCAR!', '¡ESTO ES'), [], 'a sentence over two balloons')
        self.assertEqual(T.marks_hint('¡¿QUÉ?!'), [])

    def test_guion_text_is_the_scripts_format(self):
        t = T.guion_text([{'n': None, 'tag': 'NARRACION', 'text': 'UN DÍA'}, {'n': 1, 'tag': 'TEXTO', 'text': '¡LUNA!'}], 'Agni a Luna')
        self.assertEqual(t, '# Agni a Luna\n\nNARRACION: UN DÍA\n\nTEXTO: ¡LUNA!')
        self.assertEqual(T.guion_pins([{'n': None, 'tag': 'NARRACION', 'text': 'UN DÍA'}, {'n': 1, 'tag': 'TEXTO', 'text': '¡LUNA!'}]), [None, 1], 'the items apart, in order')
        self.assertEqual(T.guion_text([]), '')


class Parsing(unittest.TestCase):
    def test_json_in_a_models_words(self):
        self.assertEqual(llmcall.json_in('Here:\n```json\n{"a": [1]}\n```'), {'a': [1]})
        self.assertEqual(llmcall.json_in('so {"a": 1} and more {"b": 2}'), {'a': 1})
        with self.assertRaises(ValueError):
            llmcall.json_in('no json')

    def test_deepseek_request_schema_in_words_effort_off_and_a_retry(self):
        import urllib.error
        sent = []

        class Answer(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        body = {'content': [{'type': 'thinking', 'thinking': '...'}, {'type': 'text', 'text': '```json\n{"ok": true}\n```'}],
                'usage': {'input_tokens': 1000, 'output_tokens': 100, 'cache_read_input_tokens': 2000}}

        def urlopen(req, timeout=0):
            sent.append(json.loads(req.data))
            if len(sent) == 1:
                raise urllib.error.HTTPError(req.full_url, 429, 'slow down', {'retry-after': '0'}, None)
            return Answer(json.dumps(body).encode())
        with mock.patch.dict(os.environ, {'DEEPSEEK_API_KEY': 'k'}), mock.patch('urllib.request.urlopen', urlopen), mock.patch('time.sleep'):
            got, u = llmcall.call('deepseek-flash', [], 'Translate.', {'type': 'object'}, effort='off', cached_prefix='RULES')
        self.assertEqual(got, {'ok': True})
        self.assertEqual(len(sent), 2)
        self.assertEqual(sent[1]['thinking'], {'type': 'disabled'})
        self.assertNotIn('output_config', sent[1])
        self.assertEqual(sent[1]['messages'][0]['content'][0]['cache_control'], {'type': 'ephemeral'})
        self.assertIn('JSON Schema', sent[1]['messages'][0]['content'][-1]['text'])
        self.assertEqual(u['retries'], 1)
        self.assertAlmostEqual(u['usd'], (1000 * 0.30 + 100 * 1.20 + 2000 * 0.03) / 1e6)
        self.assertEqual(T.effort_of('claude-opus-5-5', 'off'), 'low')
        self.assertEqual(T.effort_of('claude-haiku-5-5', 'off'), 'off')
        self.assertEqual(llmcall.claude_effort('claude-haiku-5-5', 'off'), ('low', {'thinking': {'type': 'disabled'}}))
        self.assertEqual(llmcall.claude_effort('claude-sonnet-5-5', 'off'), ('low', {'thinking': {'type': 'between_tools'}}))
        self.assertEqual(llmcall.claude_effort('claude-opus-5-5', 'medium'), ('medium', {}))
        self.assertEqual(T.effort_of('deepseek-flash', 'off'), 'off')


class MarksAlone(unittest.TestCase):
    def test_the_ocr_keeps_a_line_of_marks_alone(self):
        import ocr
        quad = [[10, 10], [40, 10], [40, 20], [10, 20]]
        fake = lambda img, **kw: ([(quad, '...', 0.9), (quad, '!?', 0.8), (quad, ' ', 0.9), (quad, 'HEY', 0.3)], None)
        with mock.patch.object(ocr, '_engine', fake):
            got = [l['text'] for l in ocr.read_lines('x.png')]
        self.assertEqual(got, ['...', '!?'], 'marks are a reading like any other; only nothing or an unsure one go')

    def test_the_rules_say_marks_alone_are_text(self):
        r = P.translating_rules()
        self.assertIn('marks alone too', r)
        self.assertIn('neither letters nor marks', r)
        self.assertIn('(`...`, `¡!`, `¿?`)', r)
        self.assertIn('`!?` → `¡¿?!`', T.JOB)


class Run(unittest.TestCase):
    def run_with(self, call, pages=('p001', 'p002'), **more):
        from PIL import Image
        import tempfile
        lines = []
        rules = more.pop('rules', {})
        raw = os.path.join(tempfile.mkdtemp(), 'p.png')
        Image.new('RGB', (3200, 1600)).save(raw)
        req = {'project': 'w', 'ch': 'c', 'pages': list(pages), 'items': {p: ITEMS[:1] for p in pages}, 'tags': TAGS,
               'langs': ['es'], 'model': 'sonnet', 'effort': 'off', 'bill': False, **more}
        with mock.patch.object(llmcall, 'call', call), mock.patch.object(llmcall, 'warm', lambda *a: {'input': 1, 'output': 1, 'cache_write': 900, 'model': 'claude-sonnet-5-5'}), \
                mock.patch.object(P, 'rules', lambda p: rules), mock.patch.object(P, 'raw_path', lambda *a: raw), mock.patch('time.sleep'):
            end = T.run(req, emit=lines.append, log=lambda *a: None)
        return [json.loads(l) for l in lines], end

    def test_brief_then_pages_then_the_coherence_pass(self):
        calls = []

        def call(model, images, prompt, schema, effort='low', cached_prefix=None, **kw):
            calls.append((model, effort, cached_prefix, prompt[:40], len(images)))
            if 'terms' in schema['properties']:
                return {'brief': 'Agni → Luna: tú'}, {'input': 50, 'output': 20, 'model': model}
            if schema is T.COHERENCE_SCHEMA:
                return {'changes': [{'page': 'p001', 'lang': 'es', 'k': 0, 'was': '¡LUNA!', 'text': '¡LUNITA!', 'why': 'como en p002'},
                                    {'page': 'p009', 'lang': 'es', 'k': 0, 'was': '¡LUNA!', 'text': 'X', 'why': 'no such page'},
                                    {'page': 'p001', 'lang': 'es', 'k': 5, 'was': 'NADA', 'text': 'X', 'why': 'no such entry'},
                                    {'page': 'p002', 'lang': 'es', 'k': 0, 'was': '¡SHHH!', 'text': '¡OYE!', 'why': 'a key pointing at a line it never read'}]}, \
                    {'input': 10, 'cache_read': 900, 'output': 5, 'model': model}
            pg = re.search(r'## Page (p\d+)', prompt).group(1)
            if pg == 'p003':
                raise RuntimeError('broken')
            return {'source_lang': 'en', 'note': '', 'items': [{'n': 1, 'tag': 'TEXTO', 'who': 'Agni > Luna', 'source': 'LUNA!', 'es': '¡LUNA!'}], 'extra': []}, \
                {'input': 10, 'cache_read': 900, 'output': 5, 'model': model}
        rows, end = self.run_with(call, pages=('p001', 'p002', 'p003'))
        self.assertEqual(next(r for r in rows if 'brief' in r)['brief'], 'Agni → Luna: tú')
        pages = {r['page']: r for r in rows if 'page' in r and r.get('pass') != 'coherence'}
        self.assertEqual((pages['p001']['langs']['es']['text'], pages['p001']['langs']['es']['pins']), ('TEXTO: ¡LUNA!', [1]))
        self.assertIn('error', pages['p003'])
        self.assertEqual(end['failed'], ['p003'])
        prefixes = {c[2] for c in calls if c[2]}
        self.assertEqual(len(prefixes), 1, 'one cached prefix for every page and the coherence pass')
        self.assertIn('Agni → Luna: tú', prefixes.pop(), 'the brief is in it')
        self.assertEqual({c[1] for c in calls}, {'off'}, 'off reaches the call: llmcall maps it per model')
        co = [r for r in rows if 'coherence' in r][0]['coherence']
        self.assertEqual(co['changed'], {'p001': [{'lang': 'es', 'k': 0, 'was': '¡LUNA!', 'now': '¡LUNITA!', 'why': 'como en p002'}]})
        again = [r for r in rows if r.get('pass') == 'coherence']
        self.assertEqual([r['page'] for r in again], ['p001'], 'only the pages it changed are delivered again')
        self.assertEqual((again[0]['langs']['es']['text'], again[0]['langs']['es']['pins']), ('TEXTO: ¡LUNITA!', [1]))
        self.assertIn('end', rows[-1])
        self.assertEqual(end['cache']['read'], 3 * 900)
        self.assertGreater(end['cache']['hit'], 0.5)
        self.assertEqual(end['coherence']['pages'], 1)
        self.assertLess(rows.index(next(r for r in rows if 'brief' in r)), rows.index(pages['p001']))

    def test_items_left_out_are_asked_once_more(self):
        asks = []

        def call(model, images, prompt, schema, **kw):
            if schema is not T.schema(['es']) and 'items' not in schema['properties']:
                return {'brief': '', 'changes': []}, {'input': 1, 'output': 1, 'model': model}
            asks.append(prompt)
            got = [{'n': 2, 'tag': 'GRITO', 'who': '', 'source': 'GET IT IN', 'es': '¡DALE!'}] if 'items 2 left out' in prompt else \
                [{'n': 1, 'tag': 'TEXTO', 'who': '', 'source': 'LUNA!', 'es': '¡LUNA!'}]
            return {'source_lang': 'en', 'note': '', 'items': got, 'extra': []}, {'input': 1, 'output': 1, 'model': model}
        from PIL import Image
        import tempfile
        raw = os.path.join(tempfile.mkdtemp(), 'p.png')
        Image.new('RGB', (800, 1200)).save(raw)
        req = {'project': 'w', 'ch': 'c', 'pages': ['p001'], 'items': {'p001': ITEMS[:2]}, 'tags': TAGS, 'langs': ['es'], 'model': 'opus', 'bill': False}
        with mock.patch.object(llmcall, 'call', call), mock.patch.object(P, 'raw_path', lambda *a: raw):
            r = T.one_page(req, 'p001', 'PREFIX', tempfile.mkdtemp(), lambda *a: None)
        self.assertEqual(len(asks), 2)
        self.assertEqual([e['text'] for e in r['langs']['es']['entries']], ['¡LUNA!', '¡DALE!'])
        self.assertNotIn('missing', r)
        self.assertEqual(r['tries'], 2)

    def test_a_failed_brief_or_coherence_never_stops_the_pages(self):
        def call(model, images, prompt, schema, **kw):
            if schema is not T.schema(['es']) and 'items' not in schema['properties']:
                raise RuntimeError('down')
            return {'source_lang': 'en', 'note': '', 'items': [], 'extra': []}, {'input': 1, 'output': 1, 'model': model}
        rows, end = self.run_with(call)
        self.assertEqual(rows[0]['brief'], '')
        self.assertEqual(end['failed'], [])
        self.assertIn('error', [r for r in rows if 'coherence' in r][0]['coherence'])


    def test_each_call_is_said_and_logged_as_it_returns_by_its_own_key(self):
        logged = []

        def call(model, images, prompt, schema, **kw):
            if 'terms' in schema['properties']:
                return {'brief': 'B', 'keep': [], 'terms': []}, {'input': 5, 'output': 1, 'usd': 0.001, 'model': model}
            if schema is T.COHERENCE_SCHEMA:
                raise llmcall.Answered('no JSON', {'input': 3, 'output': 1, 'usd': 0.0005, 'model': model})
            pg = re.search(r'## Page (p\d+)', prompt).group(1)
            if pg == 'p002':
                raise RuntimeError('cut before any answer')
            return {'source_lang': 'en', 'note': '', 'items': [{'n': 1, 'tag': 'TEXTO', 'who': '', 'source': 'LUNA!', 'es': '¡LUNA!'}], 'extra': []}, \
                {'input': 1, 'output': 1, 'usd': 0.002, 'model': model}
        with mock.patch.object(P, 'log_spend', lambda project, ch, pg, u, what: logged.append(u)):
            rows, end = self.run_with(call, pages=('p001', 'p002', 'p003'), bill=True, run='77')
        spent = [r['spent'] for r in rows if 'spent' in r]
        keys = sorted(s['call'] for s in spent)
        # (the coherence pass's broken answer cost: charged, both tries; a call cut before any answer: nothing)
        self.assertEqual(keys, ['brief', 'coherence', 'coherence.2', 'p.p001', 'p.p003', 'warm'])
        self.assertEqual(sorted(u['call'] for u in logged), keys, 'the same lines in the work\'s spend log')
        self.assertTrue(all(s['run'] == '77' for s in spent))
        first_page = next(i for i, r in enumerate(rows) if r.get('page') == 'p001' and 'langs' in r)
        said = next(i for i, r in enumerate(rows) if r.get('spent', {}).get('call') == 'p.p001')
        self.assertLess(said, first_page, 'said before its page is delivered')

    def test_only_the_brief_then_a_run_that_reuses_it(self):
        asked = []

        def call(model, images, prompt, schema, **kw):
            asked.append(('brief' if 'terms' in schema['properties'] else 'page', len(images)))
            if 'terms' in schema['properties']:
                self.assertIn('Mr. Simpson', prompt)
                return {'brief': 'Homero habla con el Sr. Burns', 'keep': ['SPRINGFIELD'],
                        'terms': [{'original': 'MR. BURNS', 'translation': {'es': 'SR. BURNS'}, 'context': 'el jefe'},
                                  {'original': 'mr. burns', 'translation': {'es': 'otro'}, 'context': ''},
                                  {'original': 'SPRINGFIELD', 'translation': {}, 'context': 'la ciudad'}, 'junk']}, \
                    {'input': 5, 'output': 1, 'usd': 0.001, 'model': model}
            return {'source_lang': 'en', 'note': '', 'items': [], 'extra': []}, {'input': 1, 'output': 1, 'model': model}
        rules = {'glosario': [{'original': 'Mr. Simpson', 'traduccion': 'Señor Simpson'}]}
        rows, end = self.run_with(call, pages=('p001', 'p002'), only_brief=True, images=True, rules=rules)
        self.assertEqual([a[0] for a in asked], ['brief'])
        self.assertEqual(asked[0][1], 2, 'a picture per page of the chapter')
        b = next(r for r in rows if 'brief' in r)
        self.assertEqual(b['text'], 'Homero habla con el Sr. Burns')
        self.assertEqual(b['terms'], [{'original': 'MR. BURNS', 'translation': {'es': 'SR. BURNS'}, 'context': 'el jefe'},
                                      {'original': 'SPRINGFIELD', 'translation': {'es': 'SPRINGFIELD'}, 'context': 'la ciudad'}])
        self.assertTrue(end['only_brief'])
        self.assertFalse(any('page' in r for r in rows))
        asked.clear()
        rows, end = self.run_with(call, pages=('p001', 'p002'), given_brief={'text': 'Homero habla con el Sr. Burns', 'keep': ['SPRINGFIELD']})
        self.assertNotIn('brief', [a[0] for a in asked], 'the brief given is never asked again')
        self.assertFalse(any('brief' in r for r in rows))
        self.assertFalse(any(r.get('spent', {}).get('call') == 'brief' for r in rows))

    def test_the_brief_reads_words_only_unless_asked(self):
        seen = []

        def call(model, images, prompt, schema, **kw):
            if 'terms' in schema['properties']:
                seen.append((len(images), 'come as pictures too' in prompt))
                return {'brief': '', 'keep': [], 'terms': []}, {'input': 1, 'output': 1, 'model': model}
            return {'source_lang': 'en', 'note': '', 'items': [], 'extra': []}, {'input': 1, 'output': 1, 'model': model}
        self.run_with(call, pages=('p001',), only_brief=True)
        self.assertEqual(seen, [(0, False)])

    def test_brief_pictures_are_small_and_never_enlarged(self):
        from PIL import Image
        import tempfile
        d = tempfile.mkdtemp()
        big, small = os.path.join(d, 'big.png'), os.path.join(d, 'small.png')
        Image.new('RGB', (1600, 2400)).save(big)
        Image.new('RGB', (500, 700)).save(small)
        with mock.patch.object(P, 'raw_path', lambda project, ch, pg: big if pg == 'p001' else small):
            out = T.brief_pictures('w', 'c', ['p001', 'p002'], tempfile.mkdtemp())
        sizes = []
        for p in out:
            with Image.open(p) as im:
                sizes.append(im.size)
        self.assertEqual(sizes, [(683, 1024), (500, 700)])
        self.assertTrue(all(p.endswith('.jpg') for p in out))
        self.assertEqual(os.path.getsize(big) > 0, True, 'the raw untouched')

    def test_a_halt_stops_new_calls(self):
        import tempfile
        halt = os.path.join(tempfile.mkdtemp(), 'halt')
        open(halt, 'w').close()
        asked = []

        def call(model, images, prompt, schema, **kw):
            asked.append(schema)
            return {'brief': '', 'keep': [], 'terms': []}, {'input': 1, 'output': 1, 'model': model}
        rows, end = self.run_with(call, pages=('p001', 'p002'), halt=halt)
        self.assertEqual(len(asked), 1, 'the brief was on its way; no page starts after the halt')
        self.assertTrue(end['halted'])
        self.assertEqual(sorted(end['failed']), ['p001', 'p002'])


class Checks(unittest.TestCase):
    def e(self, n, source, text, tag='TEXTO'):
        return {'n': n, 'source': source, 'text': text, 'tag': tag}

    def test_glued_and_cut_words_mended(self):
        self.assertEqual(T.mend('SE LO AGRADE-CEMOS', 'WE TRULY APPRECIATE IT.'), 'SE LO AGRADECEMOS')
        self.assertEqual(T.mend('MAYURICHAN, LIMPIA', 'MAYURI-CHAN, CLEAN'), 'MAYURI-CHAN, LIMPIA')
        self.assertEqual(T.clean('MAYURI- CHAN, CHRIS- TINA'), 'MAYURI-CHAN, CHRISTINA')
        self.assertEqual(T.mend('¡HER-MANO!', 'BROTH-ER!'), '¡HERMANO!')
        self.assertEqual(T.mend('SE LO AGRADE-CEMOS', 'APPRE-CIATE'), 'SE LO AGRADECEMOS')
        self.assertEqual(T.mend('MAKISE KURI-SU', 'MAKISE KURI-SU', 'MAKISE KURI-\nSU?'), 'MAKISE KURISU')
        for kept, raw in (('JEAN-LUC', 'JEAN-LUC'), ('Q-QUÉ', 'W-WHAT'), ('¡NO-NO-NO!', 'NO'), ('UN POCO MÁS-', 'A BIT MORE-'),
                          ('TAZUNA-SAN', 'TAZUNA-SAN'), ('JA-JA-JA', 'HA-HA')):
            self.assertEqual(T.mend(kept, raw), kept)

    def test_what_the_judges_caught_is_doubted(self):
        items = [{'n': i} for i in range(1, 20)] + [{'n': 20, 'sfx': True}]
        ents = [self.e(1, 'THERE\'S NOTHING BUT DK PEPPER...', 'NO HAY NADA MEJOR QUE LA PIMIENTA...'),
                self.e(2, 'THE NEW GADGETS', 'LOS GADGETS NUEVOS'),
                self.e(3, 'MMPH?!', 'M'),
                self.e(4, 'I...', '...'),
                self.e(5, 'WE TRULY APPRECIATE IT.', '¿SE LO AGRADECEMOS?'),
                self.e(6, 'FATHER?!', '¡PADRE!'),
                self.e(7, 'FU-WA-HA-HA', '¡FU-WA-HA-HA!'),
                self.e(8, 'B', '¡M!'), self.e(9, 'L', '¡A!'), self.e(10, 'A', '¡L!'), self.e(11, 'M', '¡B!'),
                self.e(12, 'OKARIN!', '¡OKABE!'),
                self.e(20, 'CRUNCH', '¡CRUNCH!', 'SFX'),
                self.e(13, 'WOW, HE GOT HIS MEMORY BACK!', '¡WOW, RECUPERÓ LA MEMORIA!')]
        d = T.doubts(ents, items, 'es', keep=['DK PEPPER'], terms=[('OKARIN', 'OKARIN')], sound_tags={'SFX'})
        self.assertIn('DK PEPPER is a name: keep it as written', d[1])
        self.assertIn("the raw's English left: gadgets", d[2])
        self.assertIn('much shorter than the raw', d[3][0])
        self.assertIn("the raw's words are gone", d[4][0])
        self.assertIn('a question the raw does not ask', d[5])
        self.assertIn("the raw's question is gone", d[6])
        self.assertIn('a laugh with H', d[7][0])
        for n in (8, 9, 10, 11):
            self.assertIn('never backwards', d[n][0])
        self.assertIn('the glossary: OKARIN → OKARIN', d[12])
        self.assertIn('a sound in English: crunch', d[20][0])
        self.assertTrue(any('wow' in w for w in d[13]))

    def test_good_lines_raise_nothing(self):
        items = [{'n': i} for i in range(1, 9)]
        ents = [self.e(1, 'THERE\'S NOTHING BUT DK PEPPER...', 'NO HAY NADA MÁS QUE DK PEPPER...'),
                self.e(2, 'MMPH?!', '¡¿MMPH?!'), self.e(3, 'I...', 'YO...'), self.e(4, 'WHAT?!', '¡¿QUÉ?!'),
                self.e(5, 'B', '¡B'), self.e(6, 'L', 'L'), self.e(7, 'A', 'A'), self.e(8, 'M', 'M!'),
                self.e(9, 'HAHAHA', '¡JAJAJA!'), self.e(10, 'THE STEEL BALL RUN', 'LA STEEL BALL RUN')]
        self.assertEqual(T.doubts(ents, items, 'es', keep=['DK PEPPER', 'STEEL BALL RUN']), {})
        self.assertEqual(T.doubts([self.e(1, 'HAHA', 'HAHA')], items, 'en'), {}, 'English is the target: nothing to doubt')

    def test_a_word_drawn_a_letter_per_item_gets_its_direction(self):
        its = [{'n': 1, 'kind': 'balloon', 'text': 'OH', 'box': [1300, 300, 1440, 500]},
               {'n': 3, 'kind': 'on_art', 'box': [1302, 1168, 1454, 1349]}, {'n': 4, 'kind': 'on_art', 'box': [1156, 924, 1331, 1268]},
               {'n': 5, 'kind': 'on_art', 'box': [278, 1184, 329, 1345]}, {'n': 6, 'kind': 'on_art', 'box': [37, 901, 207, 1440]},
               {'n': 7, 'kind': 'on_art', 'text': 'GRUNGH', 'box': [833, 2249, 1070, 2411]}]
        self.assertEqual(T.drawn_runs(its), [([3, 4, 5, 6], 'right to left: 3 at the right')])
        self.assertIn("Items 3, 4, 5, 6 run right to left: 3 at the right on the picture", T.page_prompt('p017', its, TAGS, 1, (1500, 2500)))
        self.assertIn('BLAM is 3 M, 4 A, 5 L, 6 B', T.JOB, 'a letter per item: the letter at its box, the numbers may run against the word')
        self.assertEqual(T.drawn_runs(its[:3] + its[5:]), [], 'two are no run')

    def test_spain_and_english_habits_are_doubted(self):
        items = [{'n': 1}, {'n': 2}, {'n': 3}]
        ents = [self.e(1, 'THERE\'S NO ROOM IN THE FRIDGE, NYA.', 'NO HAY ESPACIO EN LA NEVERA, NYA.'),
                self.e(2, 'NICE INFODUMP, THANKS.', 'BUEN INFODUMP, GRACIAS.'),
                self.e(3, 'ARE YOU GUYS COMING?', '¿USTEDES VIENEN?')]
        d = T.doubts(ents, items, 'es')
        self.assertIn('nevera (say refri)', d[1][0])
        self.assertIn('infodump (say resumen)', d[2][0])
        self.assertNotIn(3, d, 'Latin Spanish passes')
        d = T.doubts([self.e(1, 'I HAD A REVELATION!', '¡HE TENIDO UNA REVELACIÓN!'), self.e(2, 'IT LEFT HIM.', 'SE LE FUE.'),
                      self.e(3, 'HE WENT CRAZY', 'HA DICHO QUE NO')], [{'n': 1}, {'n': 2}, {'n': 3}], 'es')
        self.assertIn('the past is simple', d[1][0])
        self.assertNotIn(2, d)
        self.assertIn('HA DICHO', d[3][0])

    def test_glossary_and_marks_doubts(self):
        e = lambda n, s, t: {'n': n, 'source': s, 'text': t, 'tag': 'TEXTO'}
        terms = [('BLESSED', 'BENDECIDO'), ('ICE WITCH', 'BRUJA DEL HIELO')]
        ok = [e(1, "I'M BLESSED TOO!", '¡YO TAMBIÉN ESTOY BENDECIDA!'), e(2, 'THE ICE WITCH', 'LA BRUJA DEL HIELO'),
              e(3, 'WHAT A TREAT,', '¡QUÉ LUJO,'), e(4, 'HEY?!', '¿EH?!')]
        self.assertEqual(T.doubts(ok, [], 'es', terms=terms), {})
        d = T.doubts([e(1, "I'M BLESSED!", '¡TENGO SU PODER!'), e(2, 'WHAT A TREAT, HEY?!', '¡QUÉ MANJAR, EH?!')], [], 'es', terms=terms)
        self.assertEqual(d[1], ['the glossary: BLESSED → BENDECIDO'])
        self.assertEqual(d[2], ['¿ missing where the sentence opens'])

    def test_an_item_given_another_items_words(self):
        its = [{'n': 1, 'text': 'WHAT?'}, {'n': 2, 'text': ''}, {'n': 4, 'text': "WE'RE\nSIBLINGS!"}, {'n': 5, 'text': 'WHY WOULD\nYOU EVEN'},
               {'n': 6, 'text': "BUT WE'RE THE ONLY YOUNG PEOPLE"}]
        e = lambda n, s, t: {'n': n, 'source': s, 'text': t, 'tag': 'TEXTO'}
        d = T.doubts([e(4, 'I...', 'YO...'), e(5, "WE'RE SIBLINGS!", '¡SOMOS HERMANOS!'), e(6, 'WHY WOULD YOU EVEN...', '¿POR QUÉ...?')], its, 'es')
        self.assertIn("these are item 4's words (WE'RE SIBLINGS!): give each item its own", d[5])
        self.assertTrue(any("these are item 5's words" in w for w in d[6]))
        self.assertNotIn(4, d)
        self.assertEqual(T.doubts([e(4, "WE'RE SIBLINGS!", '¡SOMOS HERMANOS!')], its, 'es'), {})

    def test_a_coherence_change_the_checks_doubt_more_is_dropped(self):
        done = [{'page': 'p004', 'note': '', 'langs': {'es': {'text': '', 'entries': [
            {'n': 6, 'tag': 'TEXTO', 'text': '¡YO TAMBIÉN ESTOY BENDECIDA!', 'source': "I'M BLESSED TOO!"},
            {'n': 7, 'tag': 'TEXTO', 'text': 'ESTA VEZ LO DRENAMOS.', 'source': 'WE DRAINED IT THIS TIME.'}]}}}]
        changes = [{'page': 'p004', 'lang': 'es', 'k': 0, 'was': '¡YO TAMBIÉN ESTOY BENDECIDA!', 'text': '¡TENGO TU PODER!', 'why': 'más natural'},
                   {'page': 'p004', 'lang': 'es', 'k': 1, 'was': 'ESTA VEZ LO DRENAMOS.', 'text': 'ESTA VEZ LO VACIAMOS.', 'why': 'calco'},
                   {'page': 'p004', 'lang': 'es', 'k': 1, 'was': 'ESTA VEZ LO VACIAMOS.', 'text': 'THIS TIME LO VACIAMOS.', 'why': 'English brought in'}]
        out = T.apply_changes(done, changes, ['es'], {'items': {'p004': []}, 'terms': [('BLESSED', 'BENDECIDO')]})
        self.assertEqual(out, {'p004': [('es', 1, 'ESTA VEZ LO DRENAMOS.', 'ESTA VEZ LO VACIAMOS.', 'calco')]})
        self.assertIn('BENDECIDA', T.coherence_prompt(done, ['es']))

    def test_a_raw_that_asks_with_no_question_mark(self):
        e = lambda s, t: [{'n': 1, 'source': s, 'text': t, 'tag': 'TEXTO'}]
        for s, t in (('WHY WOULD YOU EVEN...', '¿POR QUÉ SIQUIERA...?'), ("I'M 15 NOW, YOU KNOW!", '¡YA TENGO 15, ¿SABES?!')):
            self.assertEqual(T.doubts(e(s, t), [], 'es'), {}, s)
        self.assertEqual(T.doubts(e('WE TRULY APPRECIATE IT.', '¿LO AGRADECEMOS?'), [], 'es'), {1: ['a question the raw does not ask']})

    def test_names_kept_leave_out_the_glossarys_and_common_words(self):
        rl = {'glosario': [{'original': 'LAB MEM', 'traduccion': 'MIEMBRO DEL LAB'}]}
        self.assertEqual(T.kept_names(['DK PEPPER', 'LAB MEM', 'LAB MEM O02', 'FUTURE GADGET LAB', 'STATUE OF LIBERTY', 'MAYURI-CHAN', 'MR BRAUN', 'DK PEPPER', '', 7], rl),
                         ['DK PEPPER', 'MAYURI-CHAN', 'MR BRAUN'])
        self.assertEqual(T.doubts([{'n': 1, 'source': 'MR BRAUN WILL...', 'text': 'EL SR. BRAUN...', 'tag': 'TEXTO'}], [], 'es', keep=['MR BRAUN']), {})

    def test_the_coherence_pass_reads_what_the_checks_doubt(self):
        done = [{'page': 'p022', 'source_lang': 'en', 'note': '', 'langs': {'es': {'text': '', 'entries': [
            {'n': 1, 'tag': 'TEXTO', 'text': 'LOS GADGETS NUEVOS', 'source': 'THE NEW GADGETS'}]}}}]
        self.assertIn('"LOS GADGETS NUEVOS"  (the raw\'s English left: gadgets?)', T.coherence_prompt(done, ['es'], {'items': {'p022': []}}))
        self.assertIn('FUTURE GADGET LAB → LABORATORIO DE ARTEFACTOS DEL FUTURO', T.brief_prompt({}, ['es'], '', []))

    def test_prefix_has_the_models_habits_and_what_stays(self):
        a = T.prefix({}, TAGS, [], ['es'], model='deepseek-flash', keep=['DK PEPPER'])
        self.assertIn('## Your own habits to avoid (this model)', a)
        self.assertIn('PIMIENTA', a)
        self.assertIn('## Kept as written (names, brands, gadgets of the series: never translated as words)\nDK PEPPER', a)
        self.assertLess(a.index('## Your own habits'), a.index('## Translating'))
        self.assertNotIn('GADGETS in English', a)
        self.assertIn('GADGETS in English', T.prefix({}, TAGS, [], ['es'], model='claude-sonnet-5-5'))
        self.assertNotIn('## Your own habits', T.prefix({}, TAGS, [], ['es'], model='claude-opus-5-5'))
        self.assertIn('hombre or mujer', T.brief_prompt({}, ['es'], '', []))
        self.assertIn('keep', T.brief_schema(['es'])['required'])
        self.assertIn('terms', T.brief_schema(['es'])['required'])

    def test_doubted_items_asked_again_and_the_better_answer_taken(self):
        asks = []

        def call(model, images, prompt, schema, **kw):
            asks.append(prompt)
            again = 'has these problems' in prompt
            got = [{'n': 1, 'tag': 'TEXTO', 'who': '', 'source': 'THE GADGETS!', 'es': '¡LOS ARTEFACTOS!' if again else '¡LOS GADGETS!'},
                   {'n': 2, 'tag': 'TEXTO', 'who': '', 'source': 'GET IT IN', 'es': 'OTRA COSA' if again else '¡DALE!'}]
            return {'source_lang': 'en', 'note': '', 'items': got, 'extra': []}, {'input': 1, 'output': 1, 'model': model}
        from PIL import Image
        import tempfile
        raw = os.path.join(tempfile.mkdtemp(), 'p.png')
        Image.new('RGB', (800, 1200)).save(raw)
        req = {'project': 'w', 'ch': 'c', 'pages': ['p001'], 'items': {'p001': ITEMS[:2]}, 'tags': TAGS, 'langs': ['es'], 'model': 'deepseek', 'bill': False}
        with mock.patch.object(llmcall, 'call', call), mock.patch.object(P, 'raw_path', lambda *a: raw):
            r = T.one_page(req, 'p001', 'PREFIX', tempfile.mkdtemp(), lambda *a: None)
        self.assertEqual(len(asks), 2)
        self.assertIn("item 1: the raw's English left: gadgets", asks[1])
        self.assertEqual([e['text'] for e in r['langs']['es']['entries']], ['¡LOS ARTEFACTOS!', '¡DALE!'], 'an item nobody doubted keeps its first answer')
        self.assertEqual(r['asked_again'], {'1': ["the raw's English left: gadgets"]})
        self.assertNotIn('doubts', r)


    def test_an_opener_put_where_the_sentence_starts(self):
        self.assertEqual(T.open_marks('YA ESTÁ!'), '¡YA ESTÁ!')
        self.assertEqual(T.open_marks('Y TÚ?!'), '¡¿Y TÚ?!')
        self.assertEqual(T.open_marks('BIEN. QUÉ HACES?'), 'BIEN. ¿QUÉ HACES?')
        self.assertEqual(T.open_marks('«VAMOS!'), '«¡VAMOS!')
        self.assertEqual(T.open_marks('¿QUÉ?'), '¿QUÉ?', 'it has its opener')
        self.assertEqual(T.open_marks('AQUÍ!', '¡VEN'), 'AQUÍ!', 'a sentence opened in the entry before')
        self.assertEqual(T.open_marks('NO LO SÉ...'), 'NO LO SÉ...', 'no closer')


class NamesAndMarks(unittest.TestCase):
    """Hiyoku p021: HOUOUIN read NInoNOH by the OCR (a word read upside down), a «...?» balloon given a comma."""
    def test_a_known_name_misread_is_the_name(self):
        names = T.name_words(['HOUOUIN KYOUMA'], [('READING STEINER', 'READING STEINER'), ('LAB MEM', 'LAB MEM')])
        self.assertEqual(T.fix_names('I AM NInoNOH KYOUMA!!', names), ('I AM HOUOUIN KYOUMA!!', [('NInoNOH', 'HOUOUIN')]))
        self.assertEqual(T.fix_names('R-RIGHT, KYOLMA-SAN...', names)[0], 'R-RIGHT, KYOUMA-SAN...')
        for w in ('HOUSE', 'NOTHING', 'STEINER', 'CHICO', 'READY'):
            self.assertIsNone(T.near_name(w, names), w)
        self.assertEqual(T.fix_names('HOLA', []), ('HOLA', []))

    def test_a_page_nobody_read_yet_has_no_names_to_mend(self):
        # (bot11: a glossary review of six pages of twenty, the other pages' items null: «'NoneType' object is not iterable»)
        names = T.name_words((), [('ICE WITCH', 'BRUJA DEL HIELO')])
        got = T.names_in_items({'p001': [{'n': 1, 'text': 'THE ICE WITGH!'}], 'p003': None}, names)
        self.assertEqual(got['p003'], [])
        self.assertEqual(len(got['p001']), 1)

    def test_marks_only_balloons_keep_their_marks(self):
        self.assertEqual([T.marks_es(m) for m in ('...?', '...', '!?', '?', '!')], ['¿...?', '...', '¡¿?!', '¿?', '¡!'])
        self.assertTrue(T.marks_only('. . .') and not T.marks_only('HAAH...') and not T.marks_only(''))
        ents = {'es': [{'n': 11, 'tag': 'TEXTO', 'text': ',', 'source': ','}, {'n': 1, 'tag': 'TEXTO', 'text': '¡SOY NINONOH KYOUMA!', 'source': 'I AM NINONOH KYOUMA!!'}]}
        items = [{'n': 11, 'text': '...?'}, {'n': 1, 'text': 'I AM NInoNOH KYOUMA!!'}]
        T.mend_entries(ents, items, ['es'], 'en', {'keep': ['HOUOUIN KYOUMA'], 'terms': []})
        self.assertEqual([e['text'] for e in ents['es']], ['¿...?', '¡SOY HOUOUIN KYOUMA!'])
        self.assertEqual(ents['es'][1]['source'], 'I AM HOUOUIN KYOUMA!!')

    def test_a_lost_ellipsis_is_doubted(self):
        got = T.doubts([{'n': 2, 'text': 'HAAH', 'source': 'HAAH...'}], [{'n': 2, 'text': 'HAAH...'}], 'es')
        self.assertIn("the raw's ... is gone", ' '.join(got.get(2, [])))


if __name__ == '__main__':
    unittest.main()


class BriefKeeps(unittest.TestCase):
    """The glossary review never proposes translating a name the rules keep as written (bot3: SHINING FINGER became DEDO BRILLANTE)."""

    def test_a_kept_name_is_proposed_as_itself(self):
        said = [{'original': 'SHINING FINGER', 'translation': {'es': 'DEDO BRILLANTE'}, 'context': 'apodo de Luka'},
                {'original': 'FUTURE GADGET LAB', 'translation': {'es': 'LABORATORIO DE ARTEFACTOS DEL FUTURO'}}]
        got = T.brief_terms(said, ['es'], ['SHINING FINGER'], {})
        self.assertEqual([t['translation']['es'] for t in got], ['SHINING FINGER', 'LABORATORIO DE ARTEFACTOS DEL FUTURO'])
        rl = {'glosario': [{'original': 'OKARIN', 'traduccion': 'OKARIN'}]}
        self.assertEqual(T.brief_terms([{'original': 'Okarin', 'translation': {'es': 'OKARINA'}}], ['es'], [], rl)[0]['translation']['es'], 'Okarin', 'the glossary keeps it')
        self.assertIn('SHINING FINGER, not DEDO BRILLANTE', T.BRIEF_PROMPT)


class RoleTags(unittest.TestCase):
    def test_dialogue_goes_to_texto_never_to_a_tag_named_after_a_font(self):
        # (SBR c5: dialogue in «FJALLAONE REGULAR», the last of the work's dialogue tags, each balloon in its own font)
        import translate
        tags = [{'name': 'TEXTO', 'role': 'dialogue', 'usage': 'Diálogo normal'}, {'name': 'GRITO', 'role': 'shout', 'usage': 'Gritos'},
                {'name': 'FJALLAONE REGULAR', 'role': 'dialogue'}, {'name': 'SUSURRO', 'role': 'dialogue', 'usage': 'Susurros'}]
        self.assertEqual(translate.role_tags(tags)['dialogue'], 'TEXTO')
        self.assertEqual(translate.item_tag({'font_hint': {'role': 'dialogue'}}, tags), 'TEXTO')
        self.assertEqual(translate.main_tag('FJALLAONE REGULAR', tags), 'TEXTO')
        self.assertEqual(translate.main_tag('SUSURRO', tags), 'SUSURRO', 'a tag with a use said stays')
        self.assertEqual(translate.main_tag('GRITO', tags), 'GRITO')
