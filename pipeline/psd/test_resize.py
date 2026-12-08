"""A page's size, both ways, on a real Capishot (skipped without CAPISHOT_CLI): a page arrives at the raw's size and pixels;
Usar la raw tal cual, an upscale, Revertir and Versiones with texts, cleaning, masks and everything kept beside the PSD."""
import json, os, shutil, tempfile, unittest
from unittest import mock

import cv2
import numpy as np

import page

CLI = os.environ.get('CAPISHOT_CLI')


class PureSizes(unittest.TestCase):
    def test_the_page_takes_a_whole_number_of_times_the_raw(self):
        raw = (2475, 1725, 3)
        self.assertEqual(page.page_size_for(raw, (4950, 3450, 3)), (3450, 4950))
        self.assertEqual(page.page_size_for(raw, (9900, 6900, 3)), (6900, 9900))
        self.assertEqual(page.page_size_for(raw, (4953, 3448, 3)), (3450, 4950), 'a tool that rounds a few px')
        self.assertEqual(page.page_size_for(raw, (2475, 1725, 3)), (1725, 2475), 'the raw\'s size')
        self.assertIsNone(page.page_size_for(raw, (3712, 2587, 3)), '1.5x: fitted')
        self.assertIsNone(page.page_size_for(raw, (4000, 3450, 3)), 'another shape: fitted')

    def test_an_op_lands_where_its_author_meant(self):
        op = {'layer': 'lang_es/a', 'kind': 'props', 'size': [200, 300], 'data': {'dx': 10, 'box': [10, 20, 30, 40], 'transform': [1, 0, 0, 1, 50, 60], 'name': 'x'}}
        self.assertIs(page.live_op_at_size(op, 200, 300), op, 'the same size: as it is')
        out = page.live_op_at_size(op, 400, 600)
        self.assertEqual(out['data']['dx'], 20)
        self.assertEqual(out['data']['box'], [20, 40, 60, 80])
        self.assertEqual(out['data']['transform'], [1, 0, 0, 1, 100, 120], 'its turn stays, its place moves')
        self.assertNotIn('size', out)
        st = page.live_op_at_size({'kind': 'style', 'size': [400, 600], 'data': {'size': 40, 'stroke': {'width': 6, 'color': '#fff'}}}, 200, 300)
        self.assertEqual(st['data'], {'size': 20, 'stroke': {'width': 3, 'color': '#fff'}})
        plain = {'kind': 'text', 'data': {'text': 'HOLA'}}
        self.assertIs(page.live_op_at_size(plain, 400, 600), plain, 'says no size')


@unittest.skipUnless(CLI, 'needs CAPISHOT_CLI')
class OnCapishot(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix='resize-', dir=os.environ.get('CAPIKOMA_TEST_DIR') or None)
        self.p = mock.patch.object(page, 'ROOT', self.root)
        self.p.start()
        self.addCleanup(self.p.stop)
        self.addCleanup(shutil.rmtree, self.root, True)
        self.work = 'w'
        os.makedirs(os.path.join(self.root, 'w', 'raw', 'c1'))
        with open(os.path.join(self.root, 'w', 'rules.yaml'), 'w', encoding='utf-8') as f:
            f.write('obra:\n  titulo: "T"\n  idioma_base: es\n')
        rng = np.random.default_rng(1)
        self.raw = cv2.GaussianBlur(rng.integers(0, 255, (300, 200, 3), dtype=np.uint8), (5, 5), 0)
        cv2.imwrite(os.path.join(self.root, 'w', 'raw', 'c1', 'p1.png'), self.raw)
        page.cmd_init('w', 'c1', 'p1', log=lambda *a: None)

    def session(self):
        c = page.Capi(page.proj_dir('w'))
        return c

    def view(self):
        """The ES view as a job leaves it."""
        return cv2.imread(page.render_path('w', 'es', 'c1', 'p1'))

    def edit(self, *ops):
        page.cmd_edit('w', 'c1', 'p1', list(ops), log=lambda *a: None)

    def work_on_it(self):
        """A cleaning, a retouch's layer, a text with its outline in a box, one in points, and a mask waiting."""
        with self.session() as c:
            c.call('doc.open', path=page.psd_path('w', 'c1', 'p1'))
            t = page.tree(c)
            d = os.path.join(page.proj_dir('w'), '.capikoma', 'work'); os.makedirs(d, exist_ok=True)
            patch = np.zeros((40, 60, 4), np.uint8); patch[..., :3] = 255; patch[..., 3] = 255
            cv2.imwrite(os.path.join(d, 'patch.png'), patch)
            page.add_raster(c, t['clean']['id'], os.path.join(d, 'patch.png'), 20, 30, 'fragment_1_1')
            c.run('layer.select', layer=t['lang_es']['id'])
            lid = c.run('type.create', text='HOLA\nMUNDO', x=100, y=150, size=20, leading=24, align='center')['layer']
            c.run('layer.setProps', layer=lid, name='fragment_1_1')
            c.run('layer.moveTo', layer=lid, target=t['lang_es']['id'], position='into')
            c.run('layer.layerStyle.stroke', layer=lid, size=2, color='#ffffff', position='outside', add=True)
            bx = c.run('type.create', text='una caja con varias palabras', box=[20, 200, 120, 60], size=14)['layer']
            c.run('layer.setProps', layer=bx, name='fragment_2_1')
            c.run('layer.moveTo', layer=bx, target=page.tree(c)['lang_es']['id'], position='into')
            c.call('doc.save', path=page.psd_path('w', 'c1', 'p1'))
            page.write_cache(c, 'w', 'c1', 'p1')
        page.cmd_render('w', 'c1', 'p1', log=lambda *a: None)
        pend = page.pending_path('w', 'c1', 'p1'); page.makedirs_for(pend)
        json.dump([{'name': 'fragment_3_1', 'n': 3, 'k': 1, 'box': [10, 20, 30, 40], 'outline': [[[1.5, 2.5]]], 'polys': [[[10, 20], [40, 20], [40, 60]]], 'holes': [], 'then': [{'polys': [[[12, 22], [14, 22], [14, 24]]], 'holes': []}]}], open(pend, 'w'))
        m = np.zeros((300, 200), np.uint8); m[100:120, 50:90] = 255
        page.aimask_save('w', 'c1', 'p1', m, 1, 'test', 'test')
        page.lama_logged('w', 'c1', 'p1', 'fragment_1_1', [20, 30, 60, 40])

    def facts(self):
        with self.session() as c:
            c.call('doc.open', path=page.psd_path('w', 'c1', 'p1'))
            d = c.inspect(); t = page.tree(c)
            out = {'size': (d['width'], d['height']), 'clean': {x['name']: x['bounds'] for x in t['clean']['children']}, 'texts': {}}
            for x in t['lang_es']['children']:
                i, f = c.run('type.info', layer=x['id']), c.run('type.frame', layer=x['id'])
                out['texts'][x['name']] = {'size': i['runs'][0]['style']['size_pt'], 'leading': i['runs'][0]['style'].get('leading_pt'), 'bounds': i['bounds'], 'transform': f['transform'],
                                           'lines': [(l['start'], l['end']) for l in i['lines']], 'box': f['shape'].get('box')}
            return out

    def test_a_page_arrives_as_the_raw(self):
        self.assertEqual(page.psd_size_of(page.psd_path('w', 'c1', 'p1')), (200, 300))
        self.assertTrue((cv2.imread(page.render_path('w', 'raw', 'c1', 'p1')) == self.raw).all(), 'the raw\'s exact pixels')
        self.assertEqual(json.load(open(page.base_log_path(os.path.join(self.root, 'w', 'raw', 'c1', 'p1.png'))))[-1]['source'], 'raw')

    def test_a_page_goes_by_its_files_name(self):
        for name in ('1', 'Scan 02 (final)', 'página ñandú', "a#b&c+d%e'f", 'cap.1.2', 'cap-01', 'x' * 120):
            cv2.imwrite(os.path.join(self.root, 'w', 'raw', 'c1', 'tmp.png'), self.raw)
            os.replace(os.path.join(self.root, 'w', 'raw', 'c1', 'tmp.png'), os.path.join(self.root, 'w', 'raw', 'c1', f'{name}.png'))
            page.cmd_init('w', 'c1', name, log=lambda *a: None)
            self.assertEqual(page.psd_size_of(page.psd_path('w', 'c1', name)), (200, 300), name)
            self.assertTrue((cv2.imread(page.render_path('w', 'raw', 'c1', name)) == self.raw).all(), name)
            raw = page.raw_path('w', 'c1', name)
            self.assertTrue(page.base_cache(raw).endswith(f'{name}.png'), 'only the extension goes: ' + page.base_cache(raw))
            self.assertTrue(page.base_log_path(raw).endswith(f'{name}.json'))
            page.cmd_edit('w', 'c1', name, [{'op': 'add_text', 'lang': 'es', 'text': 'HOLA', 'box': [10, 10, 150, 80], 'free': True}], log=lambda *a: None)
            with self.session() as c:
                c.call('doc.open', path=page.psd_path('w', 'c1', name))
                self.assertEqual(len(page.tree(c)['lang_es']['children']), 1, name)

    def test_an_upscale_takes_its_size_and_everything_follows_and_back(self):
        self.work_on_it()
        was, view0 = self.facts(), self.view()
        # (the upscale, as a PC's worker leaves it: 2x)
        big = cv2.resize(self.raw, (400, 600), interpolation=cv2.INTER_CUBIC)
        cache = page.base_cache(os.path.join(self.root, 'w', 'raw', 'c1', 'p1.png')); page.makedirs_for(cache); cv2.imwrite(cache, big)
        self.edit({'op': 'rebase', 'source': 'cache'})
        now = self.facts()
        self.assertEqual(now['size'], (400, 600))
        self.assertEqual(now['clean']['fragment_1_1'], [40, 60, 120, 80])
        for n, a in was['texts'].items():
            b = now['texts'][n]
            self.assertAlmostEqual(b['size'], a['size'] * 2, places=3)
            self.assertEqual(b['lines'], a['lines'], f'{n}: the same line breaks')
            self.assertAlmostEqual(np.hypot(*b['transform'][:2]), 1.0, places=3, msg='its size is its own, not its frame\'s')
            for p, q in zip(a['bounds'], b['bounds']):
                self.assertLessEqual(abs(p * 2 - q), 6, f'{n}: {a["bounds"]} {b["bounds"]}')
        self.assertEqual(now['texts']['fragment_1_1']['leading'], 48)
        self.assertEqual(now['texts']['fragment_2_1']['box'][2:], [240, 120])
        pend = json.load(open(page.pending_path('w', 'c1', 'p1')))[0]
        self.assertEqual(pend['box'], [20, 40, 60, 80])
        self.assertEqual(pend['polys'][0][1], [80, 40])
        self.assertEqual(pend['then'][0]['polys'][0][0], [24, 44])
        self.assertEqual(pend['outline'], [[[1.5, 2.5]]], 'in raw px: stays')
        meta, mk = page.aimask_load('w', 'c1', 'p1', 'm1')
        self.assertEqual(meta['size'], [400, 600])
        self.assertTrue(mk[210, 110] and not mk[190, 110])
        self.assertEqual(meta['box'], [50, 100, 90, 120], 'in raw px: stays')
        self.assertEqual(json.load(open(page.lama_log_path('w', 'c1', 'p1')))[0]['box'], [40, 60, 120, 80])
        # (the view, scaled back, is the old one but for sharpness)
        view1 = self.view()
        self.assertEqual(view1.shape[:2], (600, 400))
        df = np.abs(cv2.resize(view1, (200, 300), interpolation=cv2.INTER_AREA).astype(int) - view0.astype(int)).max(2)
        self.assertLess((df > 90).mean(), 0.01, f'mean {df.mean()}')
        # ---- Revertir: the old size, the base's exact pixels, the clean exactly as it was
        self.edit({'op': 'revert', 'group': 'base'})
        back = self.facts()
        self.assertEqual(back['size'], (200, 300))
        self.assertEqual(back['clean'], was['clean'])
        self.assertTrue((cv2.imread(page.render_path('w', 'raw', 'c1', 'p1')) == self.raw).all())
        for n, a in was['texts'].items():
            self.assertAlmostEqual(back['texts'][n]['size'], a['size'], places=3)
            self.assertEqual(back['texts'][n]['bounds'], a['bounds'])
        self.assertEqual(json.load(open(page.pending_path('w', 'c1', 'p1')))[0]['box'], [10, 20, 30, 40])
        df = np.abs(self.view().astype(int) - view0.astype(int)).max(2)
        self.assertLess((df > 12).mean(), 0.002, f'mean {df.mean()}')

    def test_usar_la_raw_from_an_enlarged_page_and_versiones(self):
        self.work_on_it()
        big = cv2.resize(self.raw, (400, 600), interpolation=cv2.INTER_LANCZOS4)
        cache = page.base_cache(os.path.join(self.root, 'w', 'raw', 'c1', 'p1.png')); page.makedirs_for(cache); cv2.imwrite(cache, big)
        self.edit({'op': 'rebase', 'source': 'cache'})
        doubled = self.facts()
        self.edit({'op': 'rebase', 'source': 'raw'})
        small = self.facts()
        self.assertEqual(small['size'], (200, 300))
        self.assertTrue((cv2.imread(page.render_path('w', 'raw', 'c1', 'p1')) == self.raw).all(), 'the raw\'s exact pixels, compared by pixels')
        self.assertEqual(json.load(open(page.base_log_path(os.path.join(self.root, 'w', 'raw', 'c1', 'p1.png'))))[-1]['source'], 'raw')
        # ---- a text edited at the small size, an op said in the old size lands right too
        with self.session() as c:
            c.call('doc.open', path=page.psd_path('w', 'c1', 'p1'))
            before = c.run('type.info', layer=page.find(page.tree(c), 'lang_es', 'fragment_1_1')['id'])['bounds']
            page.apply_live(c, {'layer': 'lang_es/fragment_1_1', 'kind': 'props', 'size': [400, 600], 'data': {'dx': 20, 'dy': 0}})
            after = c.run('type.info', layer=page.find(page.tree(c), 'lang_es', 'fragment_1_1')['id'])['bounds']
            self.assertEqual(after[0] - before[0], 10, 'a move of 20 at 2x is 10 here')
            c.call('doc.save', path=page.psd_path('w', 'c1', 'p1'))
            page.write_cache(c, 'w', 'c1', 'p1')
        # ---- Versiones: the 2x version whole, with what is beside the PSD
        e = next(x for x in page.history_entries('w', 'c1', 'p1') if page.psd_size_of(os.path.join(page.history_dir('w', 'c1', 'p1'), x['file'])) == (400, 600))
        page.cmd_restore('w', 'c1', 'p1', e['file'])
        self.assertEqual(self.facts()['size'], doubled['size'])
        self.assertTrue(os.path.exists(page.aimask_path('w', 'c1', 'p1')))
        self.assertEqual(page.aimask_load('w', 'c1', 'p1', 'm1')[0]['size'], [400, 600])

    def clean_upscale(self, flatten):
        """What gpu_upscale leaves: the clean view x2 as the base's cache, and the edit."""
        view = cv2.imread(page.render_path('w', 'clean', 'c1', 'p1'))
        big = cv2.resize(view, (view.shape[1] * 2, view.shape[0] * 2), interpolation=cv2.INTER_LANCZOS4)
        cache = page.base_cache(os.path.join(self.root, 'w', 'raw', 'c1', 'p1.png')); page.makedirs_for(cache); cv2.imwrite(cache, big)
        self.edit({'op': 'rebase', 'source': 'cache', 'flatten': flatten})
        return view, big

    def test_the_clean_upscaled_is_the_base_and_revertir_brings_it_all_back(self):
        self.work_on_it()
        rawp = os.path.join(self.root, 'w', 'raw', 'c1', 'p1.png')
        was, view0, clean0 = self.facts(), self.view(), cv2.imread(page.render_path('w', 'clean', 'c1', 'p1'))
        psd0 = open(page.psd_path('w', 'c1', 'p1'), 'rb').read()
        view, big = self.clean_upscale(['fragment_1_1'])
        now = self.facts()
        self.assertEqual(now['size'], (400, 600))
        self.assertEqual(now['clean'], {}, 'flattened out')
        self.assertEqual(page.base_log(rawp)[-1]['source'], 'upscale_clean')
        self.assertEqual(page.base_inside(rawp)[1], ['fragment_1_1'])
        self.assertEqual(page.items_in_base(rawp), {1})
        self.assertTrue((cv2.imread(page.render_path('w', 'raw', 'c1', 'p1')) == big).all(), 'the base is the upscale, exactly')
        self.assertTrue((cv2.imread(page.render_path('w', 'clean', 'c1', 'p1')) == big).all(), 'and the clean view too: nothing over it')
        for n, a in was['texts'].items():
            self.assertAlmostEqual(now['texts'][n]['size'], a['size'] * 2, places=3)
            self.assertEqual(now['texts'][n]['lines'], a['lines'])
        df = np.abs(cv2.resize(self.view(), (200, 300), interpolation=cv2.INTER_AREA).astype(int) - view0.astype(int)).max(2)
        self.assertLess((df > 90).mean(), 0.01, f'mean {df.mean()}')
        # ---- what compares the raw's letters with the clean has the raw, not the cleaned base
        look = page.raw_look('w', 'c1', 'p1')
        self.assertEqual(look.shape[:2], (600, 400))
        self.assertLess(np.abs(cv2.resize(look, (200, 300), interpolation=cv2.INTER_AREA).astype(int) - self.raw.astype(int)).mean(), 6)
        self.assertGreater(np.abs(look[70:110, 50:150].astype(int) - big[70:110, 50:150].astype(int)).mean(), 20, 'the white patch isn\'t in it')
        self.assertTrue((look[300:] == big[300:]).all(), 'outside the cleaning, the base itself: an AI\'s upscale differs on every edge')
        # ---- the mask: that text is done, and it isn't asked for again
        self.assertEqual(page.mask_pending({'fragments': [{'n': 1, 'shapes': [1]}, {'n': 2, 'shapes': [1]}], 'cleaned': {'1': [1]}}, page.base_inside(rawp)[1]), [{'n': 2, 'shapes': [1]}])
        # ---- the old clean can't come back over it on its own
        h = page.history_dir('w', 'c1', 'p1'); first = page.history_entries('w', 'c1', 'p1')[-1]
        shutil.copy2(os.path.join(h, first['file']), os.path.join(h, f"psd@{first['ms'] - 5}@human@clean.psd"))
        with self.assertRaises(SystemExit) as e:
            self.edit({'op': 'revert', 'group': 'clean'})
        self.assertIn('Revertir en Base', str(e.exception))
        # ---- Revertir: the old base, the cleaning's layers and the old size, exactly
        self.edit({'op': 'revert', 'group': 'base'})
        back = self.facts()
        self.assertEqual(back['size'], (200, 300))
        self.assertEqual(back['clean'], was['clean'])
        self.assertEqual(page.base_inside(rawp)[1], [])
        self.assertEqual(page.base_log(rawp)[-1]['source'], 'raw')
        self.assertTrue((cv2.imread(page.render_path('w', 'raw', 'c1', 'p1')) == self.raw).all())
        self.assertTrue((cv2.imread(page.render_path('w', 'clean', 'c1', 'p1')) == clean0).all(), 'the clean view, pixel for pixel')

    def test_new_cleaning_after_it_goes_on_top_and_stays_through_revertir(self):
        self.work_on_it()
        rawp = os.path.join(self.root, 'w', 'raw', 'c1', 'p1.png')
        clean0 = cv2.imread(page.render_path('w', 'clean', 'c1', 'p1'))
        self.clean_upscale(['fragment_1_1'])
        # (a retouch after it, over the same spot: 2x px)
        with self.session() as c:
            c.call('doc.open', path=page.psd_path('w', 'c1', 'p1'))
            d = os.path.join(page.proj_dir('w'), '.capikoma', 'work')
            patch = np.zeros((40, 40, 4), np.uint8); patch[..., 1] = 255; patch[..., 3] = 255
            cv2.imwrite(os.path.join(d, 'green.png'), patch)
            page.add_raster(c, page.tree(c)['clean']['id'], os.path.join(d, 'green.png'), 60, 80, 'retoque_1')
            c.call('doc.save', path=page.psd_path('w', 'c1', 'p1'))
            page.write_cache(c, 'w', 'c1', 'p1')
        self.edit({'op': 'text', 'group': 'lang_es', 'name': 'fragment_2_1', 'text': 'otras palabras'})
        page.cmd_render('w', 'c1', 'p1', log=lambda *a: None)
        self.assertEqual(list(self.facts()['clean']), ['retoque_1'])
        # (a clean change in its history, as the app's retouch leaves one)
        h = page.history_dir('w', 'c1', 'p1')
        newest = page.history_entries('w', 'c1', 'p1')[0]
        shutil.copy2(os.path.join(h, newest['file']), os.path.join(h, f"psd@{newest['ms'] + 5}@human@clean.psd"))
        self.edit({'op': 'revert', 'group': 'base'})
        back = self.facts()
        self.assertEqual(back['size'], (200, 300))
        self.assertEqual(set(back['clean']), {'fragment_1_1', 'retoque_1'})
        self.assertEqual(back['clean']['fragment_1_1'], [20, 30, 60, 40], 'out of the base, as it was')
        v = cv2.imread(page.render_path('w', 'clean', 'c1', 'p1'))
        self.assertGreater(int(v[45, 35][1]), 200, 'the newer one on top')
        self.assertTrue((v[35, 22] == clean0[35, 22]).all(), 'the old cleaning back beside it')
        self.assertEqual(page.base_inside(rawp)[1], [])

    def test_usar_la_raw_after_it_and_versiones(self):
        self.work_on_it()
        rawp = os.path.join(self.root, 'w', 'raw', 'c1', 'p1.png')
        self.clean_upscale(['fragment_1_1'])
        self.edit({'op': 'rebase', 'source': 'raw'})
        f = self.facts()
        self.assertEqual((f['size'], f['clean']), ((200, 300), {}), 'the raw again, the cleaning gone with the base it was in')
        self.assertEqual(page.base_inside(rawp)[1], [])
        self.assertTrue((cv2.imread(page.render_path('w', 'clean', 'c1', 'p1')) == self.raw).all())
        # ---- Revertir: back to the upscale with its cleaning inside
        self.edit({'op': 'revert', 'group': 'base'})
        f = self.facts()
        self.assertEqual(f['size'], (400, 600))
        self.assertEqual(page.base_log(rawp)[-1]['source'], 'upscale_clean')
        self.assertEqual(page.base_inside(rawp)[1], ['fragment_1_1'])
        # ---- Versiones: the one saved before the flatten has its layers and says so
        e = next(x for x in reversed(page.history_entries('w', 'c1', 'p1')) if 'base' in x['tags'])
        page.cmd_restore('w', 'c1', 'p1', e['file'])
        f = self.facts()
        self.assertEqual((f['size'], list(f['clean'])), ((200, 300), ['fragment_1_1']))
        self.assertEqual(page.base_log(rawp)[-1]['source'], 'raw')
        self.assertEqual(page.base_inside(rawp)[1], [])

    def test_a_version_of_another_size_comes_back_scaled(self):
        self.work_on_it()
        big = cv2.resize(self.raw, (400, 600), interpolation=cv2.INTER_LANCZOS4)
        cache = page.base_cache(os.path.join(self.root, 'w', 'raw', 'c1', 'p1.png')); page.makedirs_for(cache); cv2.imwrite(cache, big)
        self.edit({'op': 'text', 'group': 'lang_es', 'name': 'fragment_2_1', 'text': 'otras palabras en la caja'})
        self.edit({'op': 'rebase', 'source': 'cache'})
        self.edit({'op': 'revert', 'group': 'lang_es'})
        now = self.facts()
        self.assertEqual(now['size'], (400, 600))
        self.assertAlmostEqual(now['texts']['fragment_1_1']['size'], 40, places=3, msg='the version\'s text at the page\'s size')


if __name__ == '__main__':
    unittest.main()


@unittest.skipUnless(CLI, 'needs CAPISHOT_CLI')
class TakenOff(OnCapishot):
    """The page's menu: Quitar la limpieza and Quitar el texto take a step's layers off, and Versiones brings them back."""

    def test_the_clean_and_the_texts_go_and_come_back(self):
        self.work_on_it()
        self.edit({'op': 'clear', 'group': 'clean'})
        f = self.facts()
        self.assertEqual(f['clean'], {}, 'no clean left')
        self.assertEqual(set(f['texts']), {'fragment_1_1', 'fragment_2_1'}, 'the texts stay')
        pend = page.pending_path('w', 'c1', 'p1')
        self.assertEqual(json.load(open(pend)) if os.path.exists(pend) else [], [], 'nothing waits for Manga LaMa')
        self.edit({'op': 'clear', 'group': 'lang_es'})
        self.assertEqual(self.facts()['texts'], {})
        with self.assertRaises(SystemExit):
            self.edit({'op': 'clear', 'group': 'base'})
        # ---- Versiones: the version before Quitar la limpieza has both
        es = page.history_entries('w', 'c1', 'p1')
        first = min((x for x in es if 'clean' in x['tags']), key=lambda x: x['ms'])
        page.cmd_restore('w', 'c1', 'p1', first['file'])
        back = self.facts()
        self.assertEqual(set(back['clean']), {'fragment_1_1'})
        self.assertEqual(set(back['texts']), {'fragment_1_1', 'fragment_2_1'})
