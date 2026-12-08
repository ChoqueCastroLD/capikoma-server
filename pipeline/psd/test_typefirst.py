"""Typing first: a page typed with no clean, and its clean after. The pure parts, and the order on a real Capishot (skipped
without CAPISHOT_CLI): type_auto, clean_items, the page's ES texts the same to the pixel in place."""
import json, os, shutil, tempfile, unittest
from unittest import mock

import cv2
import numpy as np

import auto
import flow
import page
import review

CLI = os.environ.get('CAPISHOT_CLI')


def balloon_page(w=500, h=420):
    """A white balloon on a grey page, its outline black, with two lines of black letters. -> (the page, the item)."""
    im = np.full((h, w, 3), 150, np.uint8)
    cv2.ellipse(im, (250, 200), (190, 150), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(im, (250, 200), (190, 150), 0, 0, 360, (0, 0, 0), 3)
    cv2.putText(im, 'HELLO THERE', (140, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    cv2.putText(im, 'MY FRIEND', (155, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    it = {'n': 1, 'kind': 'balloon', 'text': 'HELLO THERE\nMY FRIEND', 'text_box': [135, 150, 370, 240], 'box': [60, 50, 440, 350],
          'lines': [[135, 150, 370, 188], [150, 202, 350, 240]], 'hint': {'letter_height': 30, 'color': '#000000'}, 'sure': True}
    return im, it


class Pure(unittest.TestCase):
    def test_the_letters_out_are_the_balloons_white_and_its_outline_stays(self):
        raw, it = balloon_page()
        out = flow.letters_out(raw, raw, [it])
        self.assertLess(int((out[150:240, 135:370] < 200).sum()), 20, 'no letter left')
        self.assertEqual(out[200, 60].tolist(), raw[200, 60].tolist(), 'the outline')
        self.assertEqual(out[10, 10].tolist(), raw[10, 10].tolist())
        self.assertEqual(int((raw[150:240, 135:370] < 200).sum() > 100), 1, 'the view it was given stays')

    def test_a_clean_of_its_own_says_its_letters_are_gone(self):
        raw, it = balloon_page()
        self.assertTrue(flow.letters_intact(raw, raw, it))
        clean = flow.letters_out(raw, raw, [it])
        self.assertFalse(flow.letters_intact(raw, clean, it))

    def test_a_text_alone_composes_on_the_ground_at_any_size(self):
        ground = np.full((10, 10, 3), 200, np.uint8)
        ink = np.zeros((20, 20, 4), np.uint8)
        ink[:, :10] = (0, 0, 0, 255)
        out = flow.over_ground(ink, ground)
        self.assertEqual(out[5, 2].tolist(), [0, 0, 0])
        self.assertEqual(out[5, 8].tolist(), [200, 200, 200])

    def test_a_clean_nobody_asked_for_is_owed_one_asked_for_is_a_check(self):
        raw, it = balloon_page()
        ctx = {'waiting': []}
        with mock.patch.object(review, 'memo', return_value={}), mock.patch.object(review.P, 'load_aimasks', return_value={'masks': {}}):
            self.assertEqual(review.clean_owed('w', 'c', 'p', [it], ctx, raw, raw, 1.0), ({1}, set()))
        with mock.patch.object(review, 'memo', return_value={'clean_asked': [1]}), mock.patch.object(review.P, 'load_aimasks', return_value={'masks': {}}):
            self.assertEqual(review.clean_owed('w', 'c', 'p', [it], ctx, raw, raw, 1.0), (set(), {1}))
        with mock.patch.object(review, 'memo', return_value={}), mock.patch.object(review.P, 'load_aimasks', return_value={'masks': {'m1': {'n': 1}}}):
            self.assertEqual(review.clean_owed('w', 'c', 'p', [it], ctx, raw, raw, 1.0), (set(), {1}), 'a mask made and never queued')
        # (typed before its clean, waiting for Manga LaMa: the type is judged, the clean is on its way)
        with mock.patch.object(review, 'memo', return_value={'clean_asked': [1]}), mock.patch.object(review.P, 'load_aimasks', return_value={'masks': {'m1': {'n': 1}}}):
            self.assertEqual(review.clean_owed('w', 'c', 'p', [dict(it, cleaned=['fragment_1_1'])], {'waiting': [{'name': 'fragment_1_1', 'typed': True}]}, raw, raw, 1.0), ({1}, set()))
            self.assertEqual(review.clean_owed('w', 'c', 'p', [dict(it, cleaned=['fragment_1_1'])], {'waiting': [{'name': 'fragment_1_1'}]}, raw, raw, 1.0), (set(), set()))

    def test_a_row_of_letters_says_its_angle_by_its_feet(self):
        import sfxfit
        im = np.full((200, 400, 3), 255, np.uint8)
        for i in range(7):
            x, y = 30 + i * 48, 60 + i * 12  # (feet on a line of about 14 degrees)
            cv2.rectangle(im, (x, y), (x + 26, y + 40), (0, 0, 0), -1)
        f = sfxfit.baseline_angle(im, [0, 0, 400, 200])
        self.assertAlmostEqual(f['angle'], 14.0, delta=1.0)
        self.assertEqual(f['letters'], 7)
        # (three rows of letters, each level: no one line through them)
        im = np.full((200, 400, 3), 255, np.uint8)
        for row in range(3):
            for i in range(5):
                cv2.rectangle(im, (30 + i * 50 + row * 10, 20 + row * 60), (56 + i * 50 + row * 10, 60 + row * 60), (0, 0, 0), -1)
        f = sfxfit.baseline_angle(im, [0, 0, 400, 200])
        self.assertIsNone(f, 'a block')

    def test_how_the_clean_stands(self):
        items = [{'n': 1}, {'n': 2, 'cleaned': ['fragment_2_1']}]
        self.assertEqual(review.clean_state(set(), set(), [], items), 'hecha')
        self.assertEqual(review.clean_state({1}, set(), [], items), 'parcial')
        self.assertEqual(review.clean_state({1}, set(), [], [{'n': 1}]), 'pendiente')
        self.assertEqual(review.clean_state(set(), set(), [{'name': 'fragment_1_1'}], items), 'parcial')
        self.assertEqual(review.clean_state(set(), {1}, [], [{'n': 1}]), 'parcial')

    def test_the_types_verdict_leaves_the_cleans_out(self):
        self.assertEqual(review.type_verdict([{'n': 1, 'problems': [{'kind': 'stain'}, {'kind': 'leftover'}]}]), 'bueno')
        self.assertEqual(review.type_verdict([{'n': 1, 'problems': [{'kind': 'stain'}, {'kind': 'size'}]}]), 'no')
        self.assertIn('clean: pendiente (2 items', review.parts_said('bueno', 'pendiente', [1, 2]))

    def test_a_text_typed_before_its_clean_is_marked_typed(self):
        t = {'lang_es': {'children': [{'name': 'fragment_1_1', 'kind': 'Type'}]}, 'clean': {'children': []}}
        es = page.typed_entries(t, [{'name': 'fragment_1_1', 'n': 1}, {'name': 'fragment_2_1', 'n': 2}])
        self.assertTrue(es[0]['typed'])
        self.assertNotIn('typed', es[1])

    def test_a_text_with_no_clean_of_its_item_keeps_its_ink_view(self):
        self.assertTrue(page.raw_under_text({'lang_es': {'children': [{'name': 'fragment_1_1', 'kind': 'Type'}]}, 'clean': {'children': []}}, 'es'))
        self.assertFalse(page.raw_under_text({'lang_es': {'children': [{'name': 'fragment_1_1', 'kind': 'Type'}]}, 'clean': {'children': [{'name': 'fragment_1_1'}]}}, 'es'))


@unittest.skipUnless(CLI, 'needs CAPISHOT_CLI')
class OnCapishot(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix='typefirst-', dir=os.environ.get('CAPIKOMA_TEST_DIR') or None)
        # (a test before this one may have loaded page.py again under another name: agent's and flow's own too)
        import agent
        for m in {id(x): x for x in (page, agent.P, flow.P)}.values():
            p = mock.patch.object(m, 'ROOT', self.root)
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(shutil.rmtree, self.root, True)
        os.makedirs(os.path.join(self.root, 'w', 'raw', 'c1'))
        with open(os.path.join(self.root, 'w', 'rules.yaml'), 'w', encoding='utf-8') as f:
            f.write('obra:\n  titulo: "T"\n  idioma_base: es\n')
        self.raw, self.it = balloon_page()
        cv2.imwrite(os.path.join(self.root, 'w', 'raw', 'c1', 'p1.png'), self.raw)
        page.cmd_init('w', 'c1', 'p1', log=lambda *a: None)

    def detected(self, found):
        """detect_page answering `found` in every copy of page.py loaded (agent's and flow's too: in the whole suite
        another test loads it again under another name, and the copy flow calls kept reading the page)."""
        import agent
        from contextlib import ExitStack
        st = ExitStack()
        for m in {id(x): x for x in (page, agent.P, flow.P)}.values():
            st.enter_context(mock.patch.object(m, 'detect_page', return_value=found))
        return st

    def edit(self, *ops):
        page.cmd_edit('w', 'c1', 'p1', list(ops), by='agente:t', log=lambda *a: None)

    def call(self, *calls):
        out = page.proj_dir('w') + '/.capikoma/work/res.json'
        self.edit({'op': 'ai_tools', 'calls': [{'name': n, 'input': a} for n, a in calls], 'out': out, 'gpu_workers': 1})
        return json.load(open(out))

    def ink(self):
        with page.Capi(page.proj_dir('w')) as c:
            c.call('doc.open', path=page.psd_path('w', 'c1', 'p1'))
            p = page.proj_dir('w') + '/ink-now.png'
            page.render_view(c, {'lang_es'}, p)
            t = page.tree(c)
            t = dict(t, lang_es=page.layer_tree(c)['lang_es'])
        return cv2.imread(p, cv2.IMREAD_UNCHANGED), t

    def result(self, r):
        self.assertTrue(r['ok'], r)
        return r['result'] if isinstance(r['result'], dict) else json.loads(r['result'])

    def test_an_outline_is_a_change_and_new_lines_stay_centred(self):
        items = [{'n': 1, 'text': 'HOLA AMIGO MIO'}]
        with self.detected({'items': [dict(self.it, cleaned=[], texts={})], 'rejected': []}):
            self.result(self.call(('type_auto', {'items': items}))[0])
            r = self.call(('edit_text', {'n': 1, 'stroke': {'size': 3.5, 'color': '#120c00'}}))[0]
            self.assertTrue(r['ok'], r)
            self.assertNotIn('took', r, 'the outline changed')
            r = self.call(('edit_text', {'n': 1, 'text': 'HOLA\nAMIGO\nMIO'}))[0]
            self.assertTrue(r['ok'], r)
            self.assertNotIn('puts it there', str(r['result']), 'centred, not told to centre')

    def test_typed_then_cleaned(self):
        items = [{'n': 1, 'text': 'HOLA AMIGO MIO'}]
        with self.detected({'items': [dict(self.it, cleaned=[], texts={})], 'rejected': []}):
            a = self.result(self.call(('type_auto', {'items': items}))[0])
            self.assertEqual(a['clean'], 'pendiente', a['summary'])
            self.assertIn('clean: pendiente', a['summary'])
            self.assertEqual(a['queued'], [])
            ink0, t0 = self.ink()
            self.assertEqual(t0['clean'].get('children') or [], [], 'no clean layer')
            self.assertFalse(os.path.exists(page.pending_path('w', 'c1', 'p1')), 'nothing for Manga LaMa')
            self.assertGreater(int((ink0[..., 3] > 128).sum()), 200, 'the text')
            es = cv2.imread(page.render_path('w', 'es', 'c1', 'p1'))
            self.assertGreater(int((np.abs(es.astype(int) - self.raw.astype(int)).max(2) > 45).sum()), 100, 'the text on the page, over the base')
            self.assertEqual(os.path.getsize(page.render_path('w', page.ink_view('es'), 'c1', 'p1')) > 0, True)

            # the clean after: the text stays, to the pixel
            r = self.call(('clean_items', {'items': [1]}))
            self.assertTrue(r[0]['ok'], r)
            ink1, t1 = self.ink()
            self.assertTrue(t1['clean'].get('children'), 'cleaned')
            self.assertEqual(int(np.abs(ink0.astype(int) - ink1.astype(int)).max()), 0, 'the same to the pixel')
            self.assertEqual([x['text'] for x in t0['lang_es']['children']], [x['text'] for x in t1['lang_es']['children']], 'its words')

            # page_auto on a page typed: the clean's part done, the text as it was, and said
            b = self.result(self.call(('page_auto', {}))[0])
            self.assertEqual(b['kept_typed'], [1], b['summary'])
            ink2, _ = self.ink()
            self.assertEqual(int(np.abs(ink0.astype(int) - ink2.astype(int)).max()), 0, 'page_auto re-lettered nothing')

    def test_retype_is_asked_by_name(self):
        with self.detected({'items': [dict(self.it, cleaned=[], texts={})], 'rejected': []}):
            self.result(self.call(('type_auto', {'items': [{'n': 1, 'text': 'HOLA AMIGO MIO'}]}))[0])
            _, t0 = self.ink()
            self.result(self.call(('type_auto', {'items': [{'n': 1, 'text': 'OTRAS PALABRAS AQUI'}]}))[0])
            _, t1 = self.ink()
            self.assertNotEqual(t0['lang_es']['children'][0]['text'], t1['lang_es']['children'][0]['text'])


if __name__ == '__main__':
    unittest.main()


@unittest.skipUnless(CLI, 'needs CAPISHOT_CLI')
class FitInBalloon(unittest.TestCase):
    def test_a_long_line_in_a_tall_balloon_goes_into_more_lines_before_it_shrinks(self):
        # (SBR p121: "LA SALIDA, AL MENOS." in one line was shrunk to 65% in a small round balloon and still overflowed)
        root = tempfile.mkdtemp(prefix='fit-'); self.addCleanup(shutil.rmtree, root, True)
        im = np.full((400, 400, 3), 120, np.uint8)
        cv2.ellipse(im, (200, 200), (70, 110), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(im, (200, 200), (70, 110), 0, 0, 360, (0, 0, 0), 3)
        png = os.path.join(root, 'p.png'); cv2.imwrite(png, im)
        font = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
        with page.Capi(root) as c:
            c.call('doc.open', path=png)
            lid = c.run('type.create', text='LA SALIDA, AL MENOS.', x=200, y=200, size=24, font=font, align='center')['layer']
            k = page.fit_in_balloon(c, lid, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), log=lambda *a: None, name='t', raw_box=[150, 150, 250, 250])
            text = c.run('type.info', layer=lid).get('text') or ''
        self.assertIsInstance(k, float)
        self.assertGreaterEqual(k, page.REBREAK_BELOW)
        self.assertGreaterEqual(text.count('\n'), 1)


class Rebreaks(unittest.TestCase):
    def test_more_lines_balanced_and_a_hyphenated_word_joined(self):
        self.assertEqual(page.rebreaks('LA SALIDA, AL MENOS.')[0], ['LA SALIDA,', 'AL MENOS.'])
        self.assertEqual(page.rebreaks('EL NÚMERO DE PARTI-\nCIPANTES.')[0], ['EL', 'NÚMERO DE', 'PARTICIPANTES.'])
        self.assertEqual(page.rebreaks('HOLA'), [])


@unittest.skipUnless(CLI, 'needs CAPISHOT_CLI')
class ResizeBigText(unittest.TestCase):
    def test_a_huge_text_follows_a_x4_page_past_the_type_size_limit(self):
        # (Fire Punch p006: a big sound at x4 asked for more than 1296 pt and the whole upscale's rebase failed)
        root = tempfile.mkdtemp(prefix='rs-'); self.addCleanup(shutil.rmtree, root, True)
        png = os.path.join(root, 'p.png'); cv2.imwrite(png, np.full((600, 400, 3), 255, np.uint8))
        with page.Capi(root) as c:
            c.call('doc.open', path=png)
            lid = c.run('type.create', text='BOM', x=200, y=300, size=400, font='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')['layer']
            b0 = c.run('type.info', layer=lid)['bounds']
            self.assertEqual(page.page_resize(c, 1600, 2400, log=lambda *a: None), 4.0)
            info = c.run('type.info', layer=lid)
        b1 = info['bounds']
        self.assertAlmostEqual((b1[2] - b1[0]) / (b0[2] - b0[0]), 4.0, delta=0.15)
        self.assertLessEqual(info['runs'][0]['style']['size_pt'], 1296)
