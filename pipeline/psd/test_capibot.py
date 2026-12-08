"""Capibot's harness: its tools are the agent API's operations and `buscar` only, `buscar` stops at 5, nothing is fetched
outside this server's agent API, and every model call and search is charged as Capibot's."""
import json, os, tempfile, unittest
from unittest import mock

import capibot


class FakeApi(capibot.Api):
    def __init__(self):
        super().__init__('http://127.0.0.1:7878/capikoma/agent/v1', 'va_x', 'w', 'c1')
        self.calls = []

    def call(self, method, path, query='', body=None, timeout=300):
        self.calls.append((method, path, query, body))
        if path == '/pages':
            return 200, {'pages': [{'page': 'p001'}, {'page': 'p002'}, {'page': 'p003'}]}
        if path in ('/view', '/compare', '/chapter/sheet'):
            return 200, b'\xff\xd8jpeg'
        if path == '/chapter/tools':
            return 200, {'run': 9, 'pages': ['p001']}
        return 200, {'ok': True, 'image_url': 'http://127.0.0.1:7878/capikoma/agent/v1/picture?id=1&sig=x', 'outside': 'https://evil.example/x.jpg'}


ORDER = {'base': 'http://127.0.0.1:7878/capikoma/agent/v1', 'token': 'va_x', 'p': 'w', 'ch': 'c1', 'pages': 'all', 'parte': 'todo', 'modo': 'rapido',
         'run': 5, 'title': 'Obra', 'by': 'ana', 'cap': 0.5, 'instructions': 'x'}


class Tools(unittest.TestCase):
    def test_the_tools_are_the_agent_apis_and_buscar_only(self):
        names = set(capibot.TOOLS)
        self.assertIn('buscar', names)
        for bad in ('bash', 'shell', 'python', 'exec', 'fetch', 'download', 'write_file', 'read_file', 'agent', 'task'):
            self.assertFalse(any(bad in n for n in names), bad)
        # every other tool lands on an /agent/v1 path of this server, nowhere else
        spent = []
        r = capibot.Run(dict(ORDER), api=FakeApi(), search=lambda q: ([], {'usd': 0.01}), spend=lambda u, w: spent.append((u, w)))
        args = {'pg': 'p001', 'box': [0, 0, 10, 10], 'pages': {}, 'tool': 'review', 'action': 'start', 'said': 'x', 'name': 'review', 'calls': [],
                'text': 'x', 'question': '¿?', 'options': ['a', 'b'], 'cautious': 1, 'id': 1, 'decide': {}, 'ask': 3, 'to': 'en', 'changes': []}
        # (the conversation's own: words to the person and the run's course, no call anywhere)
        for n in names - {'buscar'} - capibot.CHAT_TOOLS:
            before = len(r.api.calls)
            r.tool(n, dict(args))
            self.assertGreater(len(r.api.calls), before, n)
        paths = {c[1] for c in r.api.calls}
        self.assertTrue(all(p.startswith('/') and '://' not in p for p in paths), paths)
        self.assertEqual(r.tool('rm', {})[0]['text'][:10], 'no tool «r')
        self.assertEqual(spent, [], 'the API tools cost nothing here')

    def test_buscar_stops_at_five_and_each_search_is_charged(self):
        spent, asked = [], []

        def search(q):
            asked.append(q)
            return [{'title': 'Gregorio Zeppeli', 'site': 'jojowiki.com', 'excerpt': 'father of Gyro'}], {'usd': 0.007, 'model': 'or:x'}
        r = capibot.Run(dict(ORDER), api=FakeApi(), search=search, spend=lambda u, w: spent.append((u, w)))
        outs = [r.tool('buscar', {'query': f'q{i}'})[0]['text'] for i in range(7)]
        out = outs[-1]
        self.assertIn('Gregorio Zeppeli (jojowiki.com): father of Gyro', outs[0], 'titles and excerpts only')
        self.assertEqual(len(asked), capibot.SEARCH_MAX)
        self.assertIn('no hay más', out)
        self.assertEqual(len(spent), 5)
        self.assertTrue(all(w == 'capibot' for _, w in spent))

    def test_only_this_servers_pictures_are_fetched(self):
        api = FakeApi()
        with mock.patch('urllib.request.urlopen') as op:
            self.assertIsNone(api.picture('https://evil.example/x.jpg'))
            self.assertIsNone(api.picture('http://127.0.0.1:7878/other/x.jpg'))
            self.assertIsNone(api.picture('file:///etc/passwd'))
            op.assert_not_called()
        # (the answer's picture is the server's own: only that one is attached)
        r = capibot.Run(dict(ORDER), api=api)
        with mock.patch.object(FakeApi, 'picture', side_effect=lambda u: b'jpg' if u.startswith(api.origin) else None) as pic:
            blocks = r.tool('medir', {'pg': 'p001', 'name': 'review'})
        self.assertEqual([c.args[0] for c in pic.call_args_list], ['http://127.0.0.1:7878/capikoma/agent/v1/picture?id=1&sig=x'])
        self.assertEqual(sum(b['type'] == 'image' for b in blocks), 1)

    def test_every_model_call_is_charged_as_capibots(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(capibot, 'ROOT', d), \
                mock.patch.dict(os.environ, {'CAPIKOMA_WALLET': 'scan:12', 'CAPIKOMA_PAYER': 'Capibot (ana)'}):
            turns = iter([
                ({'content': [{'type': 'tool_use', 'id': 't1', 'name': 'herramientas', 'input': {'pg': 'p001', 'calls': [{'name': 'page_auto', 'input': {}}]}}]}, {'usd': 0.003, 'input': 10}),
                ({'content': [{'type': 'text', 'text': 'Listo: 3 páginas.'}]}, {'usd': 0.001, 'input': 5}),
            ])
            r = capibot.Run(dict(ORDER), api=FakeApi())
            said = r.loop(model_call=lambda s, m, t: next(turns))
            self.assertEqual(said, 'Listo: 3 páginas.')
            lines = [json.loads(l) for l in open(os.path.join(d, 'w', '.capikoma', 'ai-spend.jsonl'))]
        self.assertEqual(len(lines), 2)
        for l in lines:
            self.assertEqual((l['what'], l['wallet'], l['by'], l['page'], l['run']), ('capibot', 'scan:12', 'Capibot (ana)', 'c1/all', '5'))
        self.assertEqual(round(sum(l['usd'] for l in lines), 4), 0.004)
        # (it told the app it ended, as an outside agent does, when the model didn't)
        self.assertIn(('POST', '/done'), [(c[0], c[1]) for c in r.api.calls])

    def test_a_run_fetches_each_raw_once_and_works_one_page_at_a_time(self):
        r = capibot.Run(dict(ORDER), api=FakeApi())
        views = lambda: sum(1 for c in r.api.calls if c[1] == '/view')
        first = r.tool('raw', {'pg': 'p001'})
        self.assertEqual((views(), sum(b['type'] == 'image' for b in first)), (1, 1))
        again = r.tool('raw', {'pg': 'p001'})
        self.assertEqual(views(), 1, 'no raw asked twice')
        self.assertIn('Ya tienes arriba la raw de p001', again[0]['text'])
        # (a raw that left the conversation comes back from what the run kept, no call)
        msgs = [{'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': '1', 'content': first}]}]
        gone = capibot.prune_images(msgs, raws=0)
        for pg in gone:
            r.raws_shown.discard(pg)
        back = r.tool('raw', {'pg': 'p001'})
        self.assertEqual((views(), sum(b['type'] == 'image' for b in back)), (1, 1))
        self.assertNotIn('_raw', json.dumps(capibot.sendable(msgs)))
        # (the guide of one page, never the chapter's; terminar ends that page and names the next)
        r.tool('guia', {'pg': 'p001'})
        self.assertTrue(any(c[1] == '/' and 'pg=p001' in str(c) and 'chapter' not in str(c) for c in r.api.calls), r.api.calls)
        out = r.tool('terminar', {'pg': 'p001', 'said': 'lista'})
        self.assertIn('Sigue con p002', out[-1]['text'])
        self.assertFalse(r.done)
        r.tool('terminar', {'pg': 'p002', 'said': 'lista'}); r.tool('terminar', {'pg': 'p003', 'said': 'lista'})
        self.assertTrue(r.done, 'every page of the run ended')
        self.assertFalse(any('/chapter/' in c[1] for c in r.api.calls), 'no chapter call at all')

    def test_an_answer_cut_by_its_length_goes_on(self):
        turns = iter([
            ({'content': [{'type': 'text', 'text': 'El guion'}, {'type': 'tool_use', 'id': 't0', 'name': 'guion', 'input': {'pg': 'p001'}}], 'stop_reason': 'max_tokens'}, {'usd': 0.001}),
            ({'content': [{'type': 'tool_use', 'id': 't1', 'name': 'terminar', 'input': {'pg': 'p001', 'said': 'Listo'}}]}, {'usd': 0.001}),
            ({'content': [{'type': 'text', 'text': 'Listo.'}]}, {'usd': 0.001}),
        ])
        with tempfile.TemporaryDirectory() as d, mock.patch.object(capibot, 'ROOT', d):
            r = capibot.Run(dict(ORDER), api=FakeApi(), spend=lambda u, w: None)
            self.assertEqual(r.loop(model_call=lambda s, m, t: next(turns)), 'Listo.')
        self.assertNotIn(('PUT', '/chapter/script'), [(c[0], c[1]) for c in r.api.calls], 'the cut call is never made')

    def test_relleno_generativo_carries_the_persons_yes(self):
        self.assertIn('ask', capibot.TOOLS['relleno_generativo'][1]['required'])
        r = capibot.Run(dict(ORDER), api=FakeApi())
        r.tool('relleno_generativo', {'pg': 'p001', 'box': [0, 0, 9, 9], 'ask': 7})
        self.assertEqual(r.api.calls[-1][3]['ask'], 7)

    def test_rapido_never_waits_for_an_answer_and_ends_saying_what_is_open(self):
        # (FP p001-p002 in Rápido: 7 of 7.5 minutes waiting on a question nobody answered)
        class Asking(FakeApi):
            def call(self, method, path, query='', body=None, timeout=300):
                if path == '/preguntar':
                    self.calls.append((method, path, query, body))
                    return 200, ({'id': 41, 'state': 'waiting'} if method == 'POST' else {'id': 41, 'state': 'waiting', 'said': 'nobody answered yet'})
                return super().call(method, path, query, body, timeout)
        turns = iter([
            ({'content': [{'type': 'tool_use', 'id': 't0', 'name': 'preguntar', 'input': {'pg': 'p001', 'question': '¿Espero a una PC?', 'options': ['Esperar', 'Seguir'], 'cautious': 0}}]}, {'usd': 0.001}),
            ({'content': [{'type': 'tool_use', 'id': 't1', 'name': 'respuesta', 'input': {'id': 41}}]}, {'usd': 0.001}),
            ({'content': [{'type': 'text', 'text': 'Listo.'}]}, {'usd': 0.001}),
        ])
        with tempfile.TemporaryDirectory() as d, mock.patch.object(capibot, 'ROOT', d):
            r = capibot.Run(dict(ORDER), api=Asking(), spend=lambda u, w: None)
            said = r.loop(model_call=lambda s, m, t: next(turns))
        waits = [c[2] for c in r.api.calls if c[0] == 'GET' and c[1] == '/preguntar']
        self.assertTrue(waits and all('wait=0' in q for q in waits), waits)
        self.assertIn('Quedó sin respuesta: «¿Espero a una PC?»', said)
        done = [c[3] for c in r.api.calls if c[1] == '/done']
        self.assertIn('Quedó sin respuesta', done[-1]['said'], 'its card says it')
        # (Máxima calidad waits for it)
        turns = iter([({'content': [{'type': 'tool_use', 'id': 't1', 'name': 'respuesta', 'input': {'id': 41}}]}, {'usd': 0.001}), ({'content': [{'type': 'text', 'text': 'Listo.'}]}, {'usd': 0.001})])
        with tempfile.TemporaryDirectory() as d, mock.patch.object(capibot, 'ROOT', d):
            r = capibot.Run(dict(ORDER, modo='calidad'), api=Asking(), spend=lambda u, w: None)
            r.loop(model_call=lambda s, m, t: next(turns))
        self.assertIn('wait=85', [c[2] for c in r.api.calls if c[1] == '/preguntar'][0])

    def test_one_question_carries_every_square(self):
        r = capibot.Run(dict(ORDER), api=FakeApi())
        r.tool('preguntar', {'pg': 'p001', 'question': '¿Relleno en 1 y 2?', 'squares': [[0, 0, 9, 9], [20, 20, 40, 40]]})
        self.assertEqual(r.api.calls[-1][3]['squares'], [[0, 0, 9, 9], [20, 20, 40, 40]])

    def test_it_stays_on_the_pages_the_person_asked_for(self):
        # (the owner's run on one page of una obra de prueba: the model said «las 39 páginas» and looked at p023)
        r = capibot.Run(dict(ORDER, pages='p002'), api=FakeApi())
        self.assertEqual(r.pages_of('all'), ['p002'], "«all» from the model is the run's pages")
        self.assertEqual(r.pages_said('all'), 'p002')
        self.assertEqual(r.pages_said(None), 'p002')
        self.assertEqual(r.pages_of('p001..p003'), ['p002'])
        n = len(r.api.calls)
        out = r.tool('pagina', {'pg': 'p003'})
        self.assertIn('no es parte de este pedido', out[0]['text'])
        self.assertFalse([c for c in r.api.calls[n:] if c[1] == '/page'], 'another page is never asked')
        r.tool('pagina', {'pg': 'p002'})
        self.assertEqual(r.api.calls[-1][1], '/page')
        # (a run of the whole chapter: everything, as always)
        whole = capibot.Run(dict(ORDER), api=FakeApi())
        self.assertEqual(whole.pages_of('all'), ['p001', 'p002', 'p003'])
        self.assertEqual(whole.pages_said('p001'), 'p001')

    def test_it_does_not_end_with_an_item_of_the_raw_left_without_text(self):
        # (Hiyoku p012's WOOOSH and p021's JOLT: found by detect, never lettered)
        class Pages(FakeApi):
            def call(self, method, path, query='', body=None, timeout=300):
                if path == '/measure':
                    return 200, {'result': {'items': [{'n': 1, 'text': 'WOOOSH', 'sfx': True, 'kind': 'on_art'}, {'n': 2, 'text': 'HI'}]}}
                if path == '/status':
                    return 200, {'has_psd': True, 'texts': [{'n': 2}]}
                return super().call(method, path, query, body, timeout)
        seen = []
        turns = iter([({'content': [{'type': 'text', 'text': 'Listo.'}]}, {'usd': 0.001}), ({'content': [{'type': 'text', 'text': 'Ahora sí.'}]}, {'usd': 0.001})])

        def model(s, m, t):
            seen.append(m[-1]['content'])
            return next(turns)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(capibot, 'ROOT', d):
            r = capibot.Run(dict(ORDER, pages='p001'), api=Pages(), spend=lambda u, w: None)
            self.assertEqual(r.loop(model_call=model), 'Ahora sí.')
        self.assertIn('p001 ítem 1 «WOOOSH» (sonido) sobre el dibujo', seen[-1])
        self.assertNotIn('ítem 2', seen[-1])

    def test_it_does_not_end_while_review_says_texts_over_each_other_or_english(self):
        # (bot6's run: Hiyoku p010's items 15 and 16 left over each other, p012's FU WA HA HA HA HA!! left in English)
        class Reviewed(FakeApi):
            fixed = False

            def call(self, method, path, query='', body=None, timeout=300):
                if path == '/tools' and body['calls'][0]['name'] == 'review':
                    self.calls.append((method, path, query, body))
                    left = [] if self.fixed else [
                        {'n': 15, 'problems': [{'kind': 'onto', 'severity': 'blocker', 'measure': "runs onto item 16's text", 'fix': 'edit_text {"n":15,"dx":0,"dy":-36}'},
                                               {'kind': 'stain', 'severity': 'blocker', 'measure': 'x', 'fix': 'y'}]},
                        {'n': 1, 'problems': [{'kind': 'english', 'severity': 'blocker', 'measure': 'a laugh the English way (ha ha)', 'fix': 'letter_items …'}]}]
                    return 200, {'results': [{'name': 'review', 'result': {'left': left, 'rounds_left': 2}}]}
                if path == '/tools' and body['calls'][0]['name'] != 'review':
                    self.fixed = True
                return super().call(method, path, query, body, timeout)
        seen = []
        turns = iter([
            ({'content': [{'type': 'tool_use', 'id': 't0', 'name': 'terminar', 'input': {'pg': 'p001', 'said': 'listo'}}]}, {'usd': 0.001}),
            ({'content': [{'type': 'tool_use', 'id': 't1', 'name': 'herramientas', 'input': {'pg': 'p001', 'calls': [{'name': 'edit_text', 'input': {'n': 15, 'dy': -36}}]}}]}, {'usd': 0.001}),
            ({'content': [{'type': 'tool_use', 'id': 't2', 'name': 'terminar', 'input': {'pg': 'p001', 'said': 'listo'}}]}, {'usd': 0.001}),
            ({'content': [{'type': 'text', 'text': 'Ahora sí.'}]}, {'usd': 0.001})])

        def model(s, m, t):
            seen.append(m[-1]['content'])
            return next(turns)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(capibot, 'ROOT', d):
            r = capibot.Run(dict(ORDER, pages='p001'), api=Reviewed(), spend=lambda u, w: None)
            self.assertEqual(r.loop(model_call=model), 'Ahora sí.')
        held = seen[1][0]['content'][0]['text']
        self.assertIn('p001 ítem 15, onto', held)
        self.assertIn('"dy":-36', held)
        self.assertIn('p001 ítem 1, english', held)
        self.assertNotIn('stain', held, 'only what a run never ends with')
        self.assertEqual(len([c for c in r.api.calls if c[1] == '/done']), 1, 'done once, after the fix')

    def test_the_end_is_held_twice_at_most(self):
        class Stuck(FakeApi):
            def call(self, method, path, query='', body=None, timeout=300):
                if path == '/tools':
                    return 200, {'results': [{'result': {'left': [{'n': 3, 'problems': [{'kind': 'onto', 'measure': 'm', 'fix': 'f'}]}], 'rounds_left': 1}}]}
                return super().call(method, path, query, body, timeout)
        r = capibot.Run(dict(ORDER, pages='p001'), api=Stuck())
        with tempfile.TemporaryDirectory() as d, mock.patch.object(capibot, 'ROOT', d):
            self.assertTrue(r.hold_for_fixes() and r.hold_for_fixes())
            self.assertIsNone(r.hold_for_fixes())
        # (no rounds left: nothing it can still fix)
        class Spent(FakeApi):
            def call(self, method, path, query='', body=None, timeout=300):
                if path == '/tools':
                    return 200, {'results': [{'result': {'left': [{'n': 3, 'problems': [{'kind': 'onto', 'measure': 'm', 'fix': 'f'}]}], 'rounds_left': 0}}]}
                return super().call(method, path, query, body, timeout)
        self.assertEqual(capibot.Run(dict(ORDER, pages='p001'), api=Spent()).must_fix(), [])

    def test_a_text_is_set_by_hand_twice_at_most(self):
        # (bot11: ¡SNIF! set at 160, 120 and 110 and moved 70 px, its page out of rounds and the word past its panel)
        api = FakeApi()
        r = capibot.Run(dict(ORDER), api=api, spend=lambda u, w: None)
        size = lambda v: {'name': 'edit_text', 'input': {'n': 7, 'size': v}}
        centre = {'name': 'center_on_original', 'input': {'n': 7}}
        for v in (160, 120):
            r.tool('herramientas', {'pg': 'p010', 'calls': [size(v), centre]})
        sent = [c for c in api.calls if c[1] == '/tools']
        self.assertEqual(len(sent), 2)
        # (the third: not sent, said why; another item's edit and a fix that sets nothing by hand still go)
        out = r.tool('herramientas', {'pg': 'p010', 'calls': [size(110), centre]})
        self.assertEqual(len([c for c in api.calls if c[1] == '/tools']), 2)
        self.assertIn('No hecho', out[0]['text'])
        self.assertIn('p010 ítem 7', out[0]['text'])
        out = r.tool('herramientas', {'pg': 'p010', 'calls': [size(100), {'name': 'edit_text', 'input': {'n': 10, 'dx': 4}}, {'name': 'edit_text', 'input': {'n': 7, 'text': '¡SNIF!'}}]})
        last = [c for c in api.calls if c[1] == '/tools'][-1][3]['calls']
        self.assertEqual([c['input'] for c in last], [{'n': 10, 'dx': 4}, {'n': 7, 'text': '¡SNIF!'}])
        self.assertIn('No hecho', out[-1]['text'])
        # (the same count whatever page call it comes in)
        out = r.tool('herramientas', {'pg': 'p010', 'calls': [size(90)]})
        self.assertIn('No hecho', out[0]['text'])

    def test_what_it_says_is_plain(self):
        self.assertEqual(capibot.plain('- **p001**: no — limpia'), '- p001: no: limpia')

    def test_old_pictures_leave_the_conversation(self):
        img = {'type': 'image', 'source': {}}
        msgs = [{'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': str(i), 'content': [img.copy(), img.copy()]}]} for i in range(8)]
        capibot.prune_images(msgs, kept=4, raws=0)
        kinds = [b['type'] for m in msgs for c in m['content'] for b in c['content']]
        self.assertEqual(kinds.count('image'), 4)
        self.assertEqual(kinds[-4:], ['image'] * 4, 'the newest stay')


if __name__ == '__main__':
    unittest.main()


class Conversation(unittest.TestCase):
    """The people's messages reach the run between turns as their words, and change what it does."""

    def run_with(self, script, messages, order=None):
        """A run whose model is `script` (turn -> (text, [(tool, input)])) and whose inbox gets `messages` {turn: [msg]}
        before that turn. -> (run, what it sent out, the conversations each turn saw)."""
        out, seen, inbox = [], [], capibot.queue.Queue()
        r = capibot.Run(dict(order or ORDER), api=FakeApi(), spend=lambda u, w: None, inbox=inbox, out=out.append)
        r.unlettered = lambda: []
        r.hold_for_fixes = lambda: None
        n = {'turn': 0}

        def model(system, msgs, tools):
            seen.append(json.dumps(msgs, ensure_ascii=False))
            t = n['turn']
            n['turn'] += 1
            for m in messages.get(t + 1, []):
                inbox.put(m)
            text, calls = script(t, msgs)
            content = [{'type': 'text', 'text': text}] + [{'type': 'tool_use', 'id': f't{t}-{i}', 'name': c, 'input': a} for i, (c, a) in enumerate(calls)]
            return {'content': content, 'stop_reason': 'tool_use' if calls else 'end_turn'}, {'usd': 0.001}
        said = r.loop(model)
        return r, out, seen, said

    def test_a_message_is_read_before_the_next_turn_as_the_persons_words_with_the_spending(self):
        def script(t, msgs):
            return ('', [('vzoom', {'pg': 'p001', 'box': [0, 0, 9, 9]})]) if t < 2 else ('Listo.', [])
        r, out, seen, said = self.run_with(script, {1: [{'who': 'Ana', 'text': '¿cuánto llevas?', 'charged': 0.08, 'cap': 0.3}]})
        self.assertNotIn('cuánto llevas', seen[0])
        self.assertIn('Ana te escribe en el chat (llevas US$0.08 de un tope de US$0.30): «¿cuánto llevas?»', seen[1])
        self.assertIn({'at': 'p001'}, out, 'its page told once')
        self.assertEqual(out.count({'at': 'p001'}), 1)
        self.assertEqual(out[-1], {'say': 'Listo.'}, 'its last reply goes to the conversation')

    def test_decir_goes_out_and_saltar_keeps_a_page_out_of_every_tool(self):
        def script(t, msgs):
            if t == 0:
                return '', [('decir', {'texto': 'Empiezo por p001 — 3 globos', 'pg': 'p001'})]
            if t == 1:
                return '', [('saltar', {'pages': 'p002'}), ('decir', {'texto': 'Salto p002.'})]
            if t == 2:
                return '', [('herramientas', {'pg': 'p002', 'calls': [{'name': 'page_auto', 'input': {}}]})]
            return 'Hecho.', []
        r, out, seen, said = self.run_with(script, {})
        self.assertEqual([x for x in out if 'say' in x][1], {'say': 'Empiezo por p001: 3 globos', 'page': 'p001'}, 'plain words, no dashes')
        self.assertEqual(r.pages_of(None), ['p001', 'p003'])
        self.assertFalse([c for c in r.api.calls if c[1] == '/tools'], 'the skipped page is never worked on')

    def test_parar_ends_at_once_says_so_and_skips_the_end_checks(self):
        held = []

        def script(t, msgs):
            if t == 0:
                return '', [('vzoom', {'pg': 'p001', 'box': [0, 0, 9, 9]})]
            if 'Detente' in msgs[-1]['content'][-1].get('text', ''):
                return '', [('decir', {'texto': 'Me detengo.'}), ('parar', {'said': 'Me detuve en p001 como pediste.'})]
            return '', [('vzoom', {'pg': 'p002', 'box': [0, 0, 9, 9]})]
        r0 = None
        r, out, seen, said = self.run_with(script, {1: [{'who': 'Ana', 'text': 'Detente'}]})
        r0 = r
        self.assertEqual(said, 'Me detuve en p001 como pediste.')
        self.assertEqual(len(seen), 2, 'no turn after parar')
        self.assertTrue(r0.stopped)
        self.assertIn({'say': 'Me detengo.', 'page': 'p001'}, out)
        self.assertTrue(any(c[1] == '/done' for c in r.api.calls))
        self.assertFalse(held)

    def test_modo_changes_the_runs_mode_and_says_it(self):
        def script(t, msgs):
            return ('', [('modo', {'modo': 'calidad'})]) if t == 0 else ('ok', [])
        r, out, seen, said = self.run_with(script, {})
        self.assertEqual(r.o['modo'], 'calidad')
        self.assertIn({'modo': 'calidad'}, out)

    def test_the_server_lines_reach_the_inbox(self):
        import io
        q = capibot.queue.Queue()
        capibot.listen(io.StringIO('{"say": {"who": "Ana", "text": "hola"}}\nnot json\n{"other": 1}\n'), q)
        self.assertEqual(q.get_nowait(), {'who': 'Ana', 'text': 'hola'})
        self.assertTrue(q.empty())


    def test_it_writes_first_says_what_it_does_and_never_waits_in_silence(self):
        out, calls = [], []
        order = dict(ORDER, pages='p002..p003', at='p003', step='Textos', by='Ana')
        r = capibot.Run(order, api=FakeApi(), spend=lambda u, w: None, out=out.append)
        r.unlettered = lambda: []
        r.hold_for_fixes = lambda: None

        def model(system, msgs, tools):
            calls.append(list(out))
            first = len(calls) == 1
            content = [{'type': 'tool_use', 'id': 'a', 'name': 'pagina', 'input': {'pg': 'p003'}}] if first else [{'type': 'text', 'text': 'Listo.'}]
            return {'content': content, 'stop_reason': 'tool_use' if first else 'end_turn'}, {'usd': 0.001}
        r.loop(model)
        before = calls[0]
        self.assertEqual(before[0], {'say': 'Hola, Ana. Hago la limpieza y el tipeo de p002 a p003 de c1, en modo Rápido. Empiezo por p003, la que estás mirando.', 'page': 'p003'},
                         'its first words go out before the first model call')
        self.assertEqual(before[-1], {'busy': 'Capibot está pensando'}, 'the chat shows it thinks while the model answers')
        self.assertIn({'busy': 'Leyendo p003'}, out, 'and what it reads while a tool runs')
        self.assertEqual(out[-2:], [{'busy': ''}, {'say': 'Listo.'}], 'nothing shown as running once it ends')
        first = r.first_message()
        self.assertIn('La persona está mirando p003, en el paso Textos', first)
        self.assertIn('no lo repitas', first)

    def test_a_page_redirect_within_its_pages_is_obeyed_and_outside_them_said_plainly(self):
        out = []
        inbox = capibot.queue.Queue()
        r = capibot.Run(dict(ORDER, pages='p001..p003'), api=FakeApi(), spend=lambda u, w: None, inbox=inbox, out=out.append)
        inbox.put({'who': 'Ana', 'text': 'anda a la página 2'})
        msgs = [{'role': 'user', 'content': 'x'}]
        r.heard(msgs)
        self.assertIn('te manda a p002: ve ya', msgs[-1]['content'])
        self.assertIn({'at': 'p002'}, out, 'its face moves there at once')
        self.assertEqual(r.focus, 'p002', 'that page is next')
        inbox.put({'who': 'Ana', 'text': 've a la p9'})
        r.heard(msgs)
        self.assertIn({'say': 'c1 no tiene página 9: va de p001 a p003.', 'page': 'p002'}, out)
        r2 = capibot.Run(dict(ORDER, pages='p001..p002'), api=FakeApi(), spend=lambda u, w: None, inbox=inbox, out=out.append)
        inbox.put({'who': 'Ana', 'text': 'anda a la página 3'})
        r2.heard(msgs)
        self.assertIn({'say': 'p003 no es parte de este trabajo: trabajo solo en p001 a p002. Para esa página, empieza otro Capibot desde ella cuando termine.', 'page': ''}, out)
        self.assertIn('fuera de tus páginas', msgs[-1]['content'])
        # (words that only have a number in them are no redirect, nor a skip)
        inbox.put({'who': 'Ana', 'text': 'haz 3 globos más grandes'})
        inbox.put({'who': 'Ana', 'text': 'salta p003'})
        n = len(out)
        r.heard(msgs)
        self.assertEqual(len(out), n)

    def test_cuanto_llevas_is_the_headers_number(self):
        out = []
        inbox = capibot.queue.Queue()
        r = capibot.Run(dict(ORDER), api=FakeApi(), spend=lambda u, w: None, inbox=inbox, out=out.append)
        inbox.put({'who': 'Ana', 'text': '¿Cuánto llevas?', 'charged': 0.084, 'cap': 0.3})
        msgs = [{'role': 'user', 'content': 'x'}]
        r.heard(msgs)
        self.assertEqual(out, [{'say': 'Llevo US$0.08 de un tope de US$0.30.', 'page': ''}], 'as the header rounds it')
        self.assertIn('no lo repitas', msgs[-1]['content'])


    def test_it_starts_on_the_page_it_said(self):
        out = []
        r = capibot.Run(dict(ORDER, pages='p001..p003', at='p003'), api=FakeApi(), spend=lambda u, w: None, out=out.append)
        r.hello()
        self.assertIn('Empiezo por p003', out[0]['say'])
        # (a look elsewhere is no start; the guide is of all its pages)
        self.assertNotIn('primero', str(r.tool('vzoom', {'pg': 'p001', 'box': [0, 0, 9, 9]})))
        r.tool('guia', {'pg': 'p003'})
        self.assertIn('pg=p003', [c for c in r.api.calls if c[1] == '/'][-1][2])
        # (a tool on another page waits: its face stays, nothing is sent)
        n, k = len(r.api.calls), len(out)
        got = str(r.tool('medir', {'pg': 'p002', 'name': 'detect'}))
        self.assertIn('empiezas por p003', got)
        self.assertEqual((len(r.api.calls), len(out)), (n, k))
        self.assertIn('empiezas por p003', str(r.tool('herramientas', {'pg': 'p001', 'calls': [{'name': 'page_auto', 'input': {}}]})))
        # (a tool on p003 starts it; then the others go)
        r.tool('herramientas', {'pg': 'p003', 'calls': [{'name': 'page_auto', 'input': {}}]})
        self.assertTrue([c for c in r.api.calls if c[1] == '/tools'])
        self.assertNotIn('primero', str(r.tool('medir', {'pg': 'p001', 'name': 'detect'})))
        # (a tool on its page starts it the same)
        r2 = capibot.Run(dict(ORDER, pages='p001..p003', at='p002'), api=FakeApi(), spend=lambda u, w: None, out=out.append)
        r2.hello()
        self.assertNotIn('primero', str(r2.tool('medir', {'pg': 'p002', 'name': 'detect'})))
        self.assertNotIn('primero', str(r2.tool('medir', {'pg': 'p001', 'name': 'detect'})))

    def test_the_spend_is_said_once(self):
        def script(t, msgs):
            if t == 0:
                return '', [('vzoom', {'pg': 'p001', 'box': [0, 0, 9, 9]})]
            if t == 1:
                return '', [('decir', {'texto': 'Llevo unos US$0.09 de los US$0.30.'}), ('decir', {'texto': 'Voy por p001. Gasté US$0.09 hasta ahora.'})]
            return 'Listo.', []
        r, out, seen, said = self.run_with(script, {1: [{'who': 'Ana', 'text': '¿cuánto llevas?', 'charged': 0.084, 'cap': 0.3}]})
        says = [x['say'] for x in out if 'say' in x]
        self.assertEqual(says, ['Hola, ana. Hago la limpieza y el tipeo de c1, en modo Rápido.', 'Llevo US$0.08 de un tope de US$0.30.', 'Voy por p001.', 'Listo.'])
        self.assertIn('no dicho: ya le dijiste cuánto llevas', seen[2])
        # (later on, its own words about the spend go out as said)
        r.turn += 3
        self.assertEqual(r.unspent('Terminé: gasté US$0.20.'), 'Terminé: gasté US$0.20.')


class Memory(unittest.TestCase):
    def test_recordar_and_olvidar_go_to_the_server_and_the_memory_is_in_the_instructions(self):
        out, seen = [], []
        inbox = capibot.queue.Queue()
        inbox.put({'who': 'Ana', 'text': 'usamos ¡JA! en vez de ¡JAJA!'})
        order = dict(ORDER, memory='# Lo que Scan Luna te enseñó\n- El SFX siempre en negro grueso\n')
        r = capibot.Run(order, api=FakeApi(), spend=lambda u, w: None, inbox=inbox, out=out.append)
        r.unlettered = lambda: []
        r.hold_for_fixes = lambda: None
        n = {'t': 0}

        def model(system, msgs, tools):
            seen.append(system)
            n['t'] += 1
            calls = [('recordar', {'texto': 'Usamos ¡JA! en vez de ¡JAJA!'}), ('olvidar', {'texto': 'lo del SFX'})] if n['t'] == 1 else []
            content = [{'type': 'tool_use', 'id': f'x{i}', 'name': c, 'input': a} for i, (c, a) in enumerate(calls)] or [{'type': 'text', 'text': 'ok'}]
            return {'content': content, 'stop_reason': 'tool_use' if calls else 'end_turn'}, {'usd': 0.001}
        r.loop(model)
        self.assertTrue(seen[0].startswith('x') and 'El SFX siempre en negro grueso' in seen[0], 'the rules first, the memory after')
        self.assertIn({'remember': {'text': 'Usamos ¡JA! en vez de ¡JAJA!', 'work': False, 'who': 'Ana'}}, out)
        self.assertIn({'forget': 'lo del SFX'}, out)


class Thinking(unittest.TestCase):
    def test_it_thinks_after_a_step_that_went_wrong_and_not_after_routine_ones(self):
        ok = [{'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'a', 'content': '{"ok": true, "verdict": "bueno"}'}]}]
        bad = [{'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'a', 'content': '{"ok": false, "result": "NOT TAKEN for item 3"}'}]}]
        self.assertFalse(capibot.went_wrong(ok))
        self.assertTrue(capibot.went_wrong(bad))
        self.assertTrue(capibot.went_wrong([{'role': 'user', 'content': 'hola'}]), "a person's message")

