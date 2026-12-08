#!/usr/bin/env python3
"""AI masks (page.py aimask_*): what Manga LaMa removes, made and approved by the agent. No Capishot:
python3 -m unittest pipeline/psd/test_aimask.py"""
import importlib.util, json, os, shutil, sys, tempfile, unittest

TMP = tempfile.mkdtemp(prefix='capikoma-test-aimask-')
os.environ['CAPIKOMA_ROOT'] = TMP
_spec = importlib.util.spec_from_file_location('page', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'page.py'))
page = importlib.util.module_from_spec(_spec)
sys.argv = ['page.py']
_spec.loader.exec_module(page)
import cv2, numpy as np


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def box(shape, x0, y0, x1, y1):
    m = np.zeros(shape, np.uint8); m[y0:y1, x0:x1] = 255
    return m


class Edits(unittest.TestCase):
    def test_new_add_subtract(self):
        a, b = box((50, 50), 0, 0, 20, 20), box((50, 50), 10, 10, 30, 30)
        self.assertEqual(int((page.aimask_combine(None, b, 'new') > 0).sum()), 400)
        self.assertEqual(int((page.aimask_combine(a, b, 'new') > 0).sum()), 400)  # (new: the drawing alone)
        self.assertEqual(int((page.aimask_combine(a, b, 'add') > 0).sum()), 400 + 400 - 100)
        sub = page.aimask_combine(a, b, 'subtract') > 0
        self.assertEqual(int(sub.sum()), 300)
        self.assertFalse(sub[15, 15])
        self.assertEqual(page.aimask_combine(a, b).dtype, np.uint8)

    def test_subtract_needs_a_mask_and_modes_are_checked(self):
        with self.assertRaises(ValueError):
            page.aimask_combine(None, box((9, 9), 0, 0, 3, 3), 'subtract')
        with self.assertRaises(ValueError):
            page.aimask_combine(None, box((9, 9), 0, 0, 3, 3), 'xor')

    def test_shapes_and_strokes_are_painted_at_the_psd_scale(self):
        m = page.aimask_paint((200, 200), 2, shapes=[[10, 10, 20, 30]]) > 0
        self.assertTrue(m[20:60, 20:40].all())
        self.assertFalse(m[70, 30])
        # (a polygon as points, and a stroke 10 raw px wide: 20 PSD px)
        m = page.aimask_paint((200, 200), 2, shapes=[[[50, 50], [60, 50], [60, 60]]], strokes=[{'points': [[10, 80], [80, 80]], 'size': 10}]) > 0
        self.assertTrue(m[105, 115])
        self.assertTrue(m[160, 20] and m[160, 160] and m[151, 80] and m[169, 80])
        self.assertFalse(m[140, 80] or m[180, 80])
        # (a single point: a dot of that size)
        m = page.aimask_paint((100, 100), 1, strokes=[{'points': [[50, 50]], 'size': 8}]) > 0
        self.assertTrue(m[50, 54] and not m[50, 58])


class Store(unittest.TestCase):
    P, CH, PG = 'obra', 'c1', 'p001'

    def setUp(self):
        shutil.rmtree(os.path.join(TMP, self.P), ignore_errors=True)
        os.makedirs(os.path.join(TMP, self.P))

    def test_a_mask_is_kept_small_with_its_maker_and_comes_back_whole(self):
        m = box((400, 600), 100, 50, 160, 90)
        meta = page.aimask_save(self.P, self.CH, self.PG, m, 2, 'agente:Claude', 'letters', n=3)
        self.assertEqual((meta['id'], meta['by'], meta['source'], meta['n'], meta['state']), ('m1', 'agente:Claude', 'letters', 3, 'draft'))
        self.assertEqual((meta['x'], meta['y'], meta['w'], meta['h'], meta['size']), (100, 50, 60, 40, [600, 400]))
        self.assertEqual((meta['px'], meta['box']), (600, [50, 25, 80, 45]))  # (raw px: the PSD is x2)
        crop = cv2.imread(page.aimask_png(self.P, self.CH, self.PG, 'm1'), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(crop.shape, (40, 60))
        meta2, back = page.aimask_load(self.P, self.CH, self.PG, 'm1')
        self.assertEqual(meta2, meta)
        self.assertTrue(np.array_equal(back > 0, m > 0))
        self.assertEqual(page.aimask_save(self.P, self.CH, self.PG, m, 2, 'x', 'paint')['id'], 'm2')

    def test_an_empty_mask_or_an_unknown_id_is_refused(self):
        with self.assertRaises(ValueError):
            page.aimask_save(self.P, self.CH, self.PG, np.zeros((10, 10), np.uint8), 1, 'x', 'paint')
        with self.assertRaises(ValueError):
            page.aimask_load(self.P, self.CH, self.PG, 'm7')
        with self.assertRaises(ValueError):
            page.aimask_png(self.P, self.CH, self.PG, '../../etc/passwd')

    def test_the_oldest_drafts_go_past_the_limit_queued_ones_stay(self):
        keep = page.AIMASK_KEEP
        page.AIMASK_KEEP = 3
        try:
            m = box((20, 20), 2, 2, 5, 5)
            page.aimask_save(self.P, self.CH, self.PG, m, 1, 'x', 'paint')
            page.aimask_mark(self.P, self.CH, self.PG, 'm1', state='queued', name='fragment_1_1')
            for _ in range(4):
                page.aimask_save(self.P, self.CH, self.PG, m, 1, 'x', 'paint')
            got = page.load_aimasks(self.P, self.CH, self.PG)['masks']
            self.assertEqual(sorted(got), ['m1', 'm4', 'm5'])
            self.assertFalse(os.path.exists(page.aimask_png(self.P, self.CH, self.PG, 'm2')))
        finally:
            page.AIMASK_KEEP = keep


class Outlines(unittest.TestCase):
    def test_a_ring_is_its_outline_and_its_hole(self):
        m = box((100, 100), 10, 10, 60, 60); m[25:45, 25:45] = 0
        outer, holes = page.aimask_outlines(m)
        self.assertEqual((len(outer), len(holes)), (1, 1))
        # drawn back (outlines in, holes out) it is the mask again, to its edge pixels
        back = np.zeros_like(m)
        cv2.fillPoly(back, [np.array(p, np.int32) for p in outer], 255)
        cv2.fillPoly(back, [np.array(p, np.int32) for p in holes], 0)
        self.assertLessEqual(int(((back > 0) ^ (m > 0)).sum()), 4 * 20 + 4)

    def test_a_mask_down_to_the_page_edge_goes_past_it(self):
        # (Fire Punch p001: THOK's letters down to the page's foot; the outline on the last row left that row of the
        # raw unselected, and Manga LaMa grew its black back as blobs)
        m = box((100, 80), 10, 60, 40, 100)
        outer, _ = page.aimask_outlines(m)
        ys = [y for p in outer for _, y in p]
        self.assertEqual(max(ys), 99 + page.EDGE_PAST)
        self.assertEqual(min(ys), 60)
        sel = np.zeros((100, 80), np.uint8)
        cv2.fillPoly(sel, [np.array(p, np.int32) for p in outer], 255)
        self.assertTrue((sel[99, 12:38] > 0).all(), 'the last row is in the selection')
        e = page.aimask_entry(m, 'm1', 5, 1)
        self.assertEqual(max(y for p in e['polys'] for _, y in p), 99 + page.EDGE_PAST)

    def test_the_pending_entry_names_the_tool_and_the_mask(self):
        m = box((100, 100), 10, 20, 40, 50)
        e = page.aimask_entry(m, 'm3', 4, 2)
        self.assertEqual((e['name'], e['n'], e['k'], e['tool'], e['mask']), ('fragment_4_2', 4, 2, 'paint.remove', 'm3'))
        self.assertEqual(e['box'], [10, 20, 30, 30])
        self.assertEqual(e['holes'], [])
        self.assertEqual(len(e['polys']), 1)
        self.assertEqual(e['then'], [])
        json.dumps(e)  # (it goes to the pending file as it is)

    def test_a_tall_mask_over_a_window_grid_gets_a_second_pass_there_only(self):
        # (Death Note p002's narration, 1000 px tall: over the sky's screentone the first pass is kept, over the
        # building's windows a second one at full resolution, band by band, redraws them sharp)
        rng = np.random.default_rng(5)
        img = np.where(rng.random((1200, 600)) < 0.6, 90, 200).astype(np.uint8)    # dotted sky
        for y in range(700, 1200, 20):
            for x in range(0, 600, 16):
                img[y:y + 8, x:x + 8], img[y + 8:y + 20, x:x + 16] = 0, 255        # windows on a white wall
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        m = box((1200, 600), 200, 100, 400, 1100)
        bands = page.aimask_bands(m)
        self.assertGreater(len(bands), 2)
        self.assertTrue(all(np.ptp(np.nonzero(b)[0]) < page.AIMASK_BAND for b in bands))
        self.assertTrue((np.logical_or.reduce(bands) == (m > 0)).all())         # the whole mask, no overlap
        self.assertEqual(sum(b.sum() for b in bands), (m > 0).sum())
        then = page.aimask_followups(m, bands, img)
        self.assertTrue(then)
        tops = [min(p[1] for p in t['polys'][0]) for t in then]
        self.assertGreaterEqual(min(tops), 600)                                 # the windows' bands, not the sky's
        e = page.aimask_entry(m, 'm1', 3, 1, 1, then)
        self.assertEqual(e['then'], then)
        json.dumps(e)
        # (a wide one is cut across its width; one Manga LaMa takes whole has none)
        self.assertGreater(len(page.aimask_bands(box((600, 1200), 100, 200, 1100, 400))), 2)
        self.assertEqual(page.aimask_bands(box((600, 600), 100, 100, 500, 500)), [])


class Again(unittest.TestCase):
    """A big mask over drawing: Manga LaMa's pass 2 where pass 1 came out smooth, pass 3 on the rest (page.lama_again;
    bench in production on Fire Punch's THOK, BLAM and R: .bench/bot9)."""

    @staticmethod
    def hatched(shape=(400, 400), step=7):
        img = np.full(shape, 255, np.uint8)
        for x in range(-shape[0], shape[1], step):
            cv2.line(img, (x, 0), (x + shape[0], shape[0]), 0, 1)       # hatching all over, like THOK's grass
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    def test_a_big_mask_is_queued_as_pass_1_a_small_or_see_through_one_not(self):
        big = box((400, 400), 100, 100, 300, 300)
        self.assertEqual(page.aimask_entry(big, 'm1', 5, 1)['again'], 1)
        self.assertNotIn('again', page.aimask_entry(box((400, 400), 100, 100, 150, 150), 'm2', 5, 1))
        self.assertNotIn('again', page.aimask_entry(big, 'm3', 5, 1, again=0))
        # (at twice the raw's size, twice as many pixels make it big)
        self.assertNotIn('again', page.aimask_entry(box((800, 800), 200, 200, 300, 300), 'm4', 5, 1, s=2))

    def test_a_smooth_fill_over_hatching_is_redrawn_where_smooth_a_detailed_one_and_a_plain_ground_not(self):
        raw = self.hatched()
        m = box((400, 400), 100, 100, 300, 300)
        smear = raw.copy(); smear[100:300, 100:300] = 225                   # pass 1: a grey smear
        z = page.again_zone(raw, smear, m)
        self.assertIsNotNone(z)
        self.assertGreater(z.sum(), 0.8 * (m > 0).sum())
        self.assertFalse((z & ~(m > 0)).any())                               # inside the mask only
        self.assertIsNone(page.again_zone(raw, raw, m))                     # the hatching went on through it
        white = np.full_like(raw, 255); flat = white.copy(); flat[100:300, 100:300] = 250
        self.assertIsNone(page.again_zone(white, flat, m))                  # nothing to draw on a plain ground
        half = raw.copy(); half[100:300, 100:120] = 225                      # (a tenth of it smooth: kept)
        self.assertIsNone(page.again_zone(raw, half, m))

    def test_a_fill_on_a_black_and_white_page_lands_grey(self):
        im = np.zeros((4, 4, 4), np.uint8); im[..., 1] = 90; im[..., 0] = 70; im[..., 3] = 200
        g = page.grey_fill(im)
        self.assertTrue((g[..., 0] == g[..., 1]).all() and (g[..., 1] == g[..., 2]).all())
        self.assertTrue((g[..., 3] == 200).all())
        self.assertFalse(page.is_color(cv2.cvtColor(self.hatched(), cv2.COLOR_BGR2BGRA)[..., :3]))

    def test_the_passes_follow_one_another_and_end_at_3(self):
        raw = self.hatched()
        m = box((400, 400), 100, 100, 300, 300)
        smear = raw.copy(); smear[100:300, 100:300] = 225
        e1 = page.aimask_entry(m, 'm7', 5, 1)
        e2 = page.lama_again(e1, m, raw, smear, 5, 2)
        self.assertEqual((e2['name'], e2['again'], e2['first'], e2['mask'], e2['then']), ('fragment_5_2', 2, 'fragment_5_1', 'm7', []))
        # pass 1 taken away, pass 2 drew all but a corner (the raw's letters show there): pass 3 is that corner, grown a little
        p2 = raw.copy(); p2[100:300, 100:300] = 255                          # (its white is the raw's paper: no matter)
        drawn = m > 0; drawn[100:140, 100:140] = False
        e3 = page.lama_again(e2, m, raw, p2, 5, 3, drawn=drawn)
        self.assertEqual((e3['name'], e3['again'], e3['mask']), ('fragment_5_3', 3, 'm7'))
        x, y, w, h = e3['box']
        self.assertTrue(98 <= x <= 100 and 98 <= y <= 100 and 40 <= w <= 44 and 40 <= h <= 44, e3['box'])
        self.assertIsNone(page.lama_again(e3, m, raw, p2, 5, 4, drawn=drawn))
        # (pass 2 drew it all: nothing left for a third)
        self.assertIsNone(page.lama_again(e2, m, raw, p2, 5, 3, drawn=m > 0))
        # (pass 1 came out with detail: no pass 2)
        self.assertIsNone(page.lama_again(e1, m, raw, raw, 5, 2))
        json.dumps([e1, e2, e3])


    def test_a_fill_takes_the_grounds_grey_levels_the_letters_shape_goes(self):
        raw = self.hatched()
        m = box((400, 400), 100, 100, 300, 300)
        # Manga LaMa's fill: the hatching soft and grey, its paper greyer in a letter's shape than round it (pass 2
        # against pass 3: THOK's T)
        fill = raw.astype(np.float32) * 0.5 + 120
        fill[140:260, 170:230] = np.where(fill[140:260, 170:230] > 200, 226, fill[140:260, 170:230])
        piece = np.dstack([np.clip(fill, 0, 255).astype(np.uint8)[100:300, 100:300], np.full((200, 200), 255, np.uint8)])
        out = page.lama_ink(raw, m, raw, piece, 100, 100)
        g0, g1 = (cv2.cvtColor(np.ascontiguousarray(p[..., :3]), cv2.COLOR_BGR2GRAY).astype(np.float32) for p in (piece, out))
        step = lambda g: abs(float(np.median(g[50:150, 80:120])) - float(np.median(g[50:150, 10:50])))
        self.assertLess(step(g1), step(g0) / 2)                              # the letter's shape fades
        self.assertGreater(np.percentile(g1, 90), 245)                     # its paper is the ground's white
        self.assertGreater(g1.std(), g0.std())                              # its lines stand out
        # (a plain ground is lama_tidy's: as it came)
        white = np.full_like(raw, 255)
        self.assertIs(page.lama_ink(white, m, white, piece, 100, 100), piece)

    def test_a_lone_dark_speck_in_a_fill_goes_a_stroke_stays(self):
        raw = self.hatched(step=16)
        m = box((400, 400), 100, 100, 300, 300)
        fill = raw[100:300, 100:300].copy()
        fill[50:52, 58:60] = 0                                               # a speck between two hatching lines
        piece = np.dstack([fill, np.full((200, 200), 255, np.uint8)])
        under = raw.copy(); under[100:300, 100:300] = 40                    # (the raw's letter: all of it changed)
        out = page.lama_ink(raw, m, under, piece, 100, 100)
        self.assertGreater(int(out[50, 58, 0]), 200)
        line = raw[100:300, 100:300, 0] < 100
        self.assertLess(float(out[..., 0][line].mean()), 60)               # the hatching is still drawn

    def test_a_later_pass_lands_whole_in_its_zone(self):
        e = page.aimask_entry(box((400, 400), 100, 100, 200, 200), 'm1', 5, 2, again=2)
        under = np.full((400, 400, 3), 200, np.uint8)
        im = np.zeros((100, 100, 4), np.uint8); im[..., :3] = 90; im[..., 3] = 255; im[10:20, 10:20, 3] = 0
        out, drawn = page.again_whole(im, e, under, 100, 100)
        self.assertTrue((out[..., 3] == 255).all())
        self.assertTrue((out[10:20, 10:20, :3] == 200).all())                # as it went in: pass 1's
        self.assertFalse(drawn[110:120, 110:120].any())                     # pass 3 redraws it
        self.assertTrue(drawn[150, 150])

class Pieces(unittest.TestCase):
    def test_a_mask_of_two_rectangles_far_apart_has_no_empty_band(self):
        # (una obra de prueba p011: ai_mask shapes [[..], [..]] then ai_remove: "cannot unpack non-iterable NoneType object")
        m = np.zeros((3000, 1000), np.uint8); m[100:300, 100:600] = 255; m[2000:2200, 100:600] = 255
        bands = page.aimask_bands(m)
        self.assertTrue(bands and all(b.any() for b in bands))
        self.assertEqual(sum(int(b.sum()) for b in bands), int((m > 0).sum()))
        page.aimask_followups(m, bands, np.full((3000, 1000, 3), 200, np.uint8))


@unittest.skipUnless(os.environ.get('CAPISHOT_CLI'), 'needs CAPISHOT_CLI')
class AgainOnCapishot(unittest.TestCase):
    """The three passes as a PC worker lands them: pass 1 smooth, pass 2 queued on it; pass 2 takes pass 1's layer
    away and queues pass 3 on what it left; pass 3 ends it."""

    def setUp(self):
        from unittest import mock
        self.root = tempfile.mkdtemp(prefix='again-', dir=TMP)
        p = mock.patch.object(page, 'ROOT', self.root); p.start(); self.addCleanup(p.stop)
        os.makedirs(os.path.join(self.root, 'w', 'raw', 'c1'))
        with open(os.path.join(self.root, 'w', 'rules.yaml'), 'w', encoding='utf-8') as f:
            f.write('obra:\n  titulo: "T"\n  idioma_base: es\n')
        self.raw = Again.hatched()
        self.raw[120:280, 150:250] = 0                                         # a big black letter
        cv2.imwrite(os.path.join(self.root, 'w', 'raw', 'c1', 'p1.png'), self.raw)
        page.cmd_init('w', 'c1', 'p1', log=lambda *a: None)

    def land(self, name, fill, at=(0, 0)):
        d = page.redraw_dir('w', 'c1', 'p1'); os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f'{name}.png'), fill)
        page.cmd_edit('w', 'c1', 'p1', [{'op': 'raster', 'group': 'clean', 'name': name, 'path': os.path.join(d, f'{name}.png'), 'x': at[0], 'y': at[1]}], log=lambda *a: None)

    def waiting(self):
        p = page.pending_path('w', 'c1', 'p1')
        return {e['name']: e for e in json.load(open(p))} if os.path.exists(p) else {}

    def cleans(self):
        with page.Capi(page.proj_dir('w')) as c:
            c.call('doc.open', path=page.psd_path('w', 'c1', 'p1'))
            return [x['name'] for x in page.tree(c)['clean']['children']]

    def page_now(self):
        with page.Capi(page.proj_dir('w')) as c:
            c.call('doc.open', path=page.psd_path('w', 'c1', 'p1'))
            work = os.path.join(page.proj_dir('w'), 'now'); os.makedirs(work, exist_ok=True)
            return page.composite(c, work)

    def test_three_passes(self):
        m = box((400, 400), 140, 110, 260, 290)
        meta = page.aimask_save('w', 'c1', 'p1', m, 1, 'test', 'test', 4)
        page.cmd_edit('w', 'c1', 'p1', [{'op': 'ai_remove', 'mask': meta['id']}], log=lambda *a: None)
        w = self.waiting()
        self.assertEqual(w['fragment_4_1']['again'], 1)
        # pass 1: a grey smear over the hatching
        fill = np.zeros((180, 120, 4), np.uint8); fill[..., :3] = 225; fill[..., 1] = 240; fill[..., 3] = 255   # (tinted green)
        self.land('fragment_4_1', fill, (140, 110))
        w = self.waiting()
        self.assertEqual((w['fragment_4_2']['again'], w['fragment_4_2']['first']), (2, 'fragment_4_1'))
        self.assertEqual(self.cleans(), ['fragment_4_1'])
        # pass 2: drawn but for its top left corner (as the first had it)
        f2 = np.zeros((180, 120, 4), np.uint8); f2[..., :3] = 128; f2[..., 3] = 255; f2[:30, :30, 3] = 0
        self.land('fragment_4_2', f2, (140, 110))
        w = self.waiting()
        self.assertEqual(self.cleans(), ['fragment_4_2'])                      # pass 1 is gone
        self.assertEqual(w['fragment_4_3']['again'], 3)
        x, y, bw, bh = w['fragment_4_3']['box']
        self.assertTrue(x <= 140 and y <= 110 and bw <= 36 and bh <= 36, w['fragment_4_3']['box'])
        # (what pass 2 left as pass 1 had it lands as pass 1 had it: the raw's black letter never shows through)
        self.assertGreater(int(self.page_now()[115, 145].min()), 100)
        self.land('fragment_4_3', np.full((32, 32, 4), 255, np.uint8), (138, 108))
        self.assertEqual(self.waiting(), {})
        self.assertEqual(self.cleans(), ['fragment_4_3', 'fragment_4_2'])        # pass 3 over pass 2: its rim joins it
        self.assertEqual(page.load_aimasks('w', 'c1', 'p1')['masks'][meta['id']].get('again'), 'done')


    def test_a_new_clean_of_an_item_goes_over_its_older_one(self):
        # (una obra de prueba: each ai_remove of a text that had a clean landed under it, the old bad clean still showed)
        self.land('fragment_4_1', np.full((40, 40, 4), 255, np.uint8), (150, 130))
        self.land('fragment_9_1', np.full((20, 20, 4), 255, np.uint8), (20, 20))
        meta = page.aimask_save('w', 'c1', 'p1', box((400, 400), 155, 135, 185, 165), 1, 'test', 'test', 4)
        page.cmd_edit('w', 'c1', 'p1', [{'op': 'ai_remove', 'mask': meta['id']}], log=lambda *a: None)
        name = next(iter(self.waiting()))
        self.assertEqual(name, 'fragment_4_2')
        grey = np.zeros((30, 30, 4), np.uint8); grey[..., :3] = 90; grey[..., 3] = 255
        self.land(name, grey, (155, 135))
        cl = self.cleans()
        self.assertLess(cl.index('fragment_4_2'), cl.index('fragment_4_1'), cl)          # over the older one
        self.assertLess(abs(int(self.page_now()[150, 170].mean()) - 90), 30)               # and it shows


class Make(unittest.TestCase):
    """ai_mask's work on a page: white letters outlined in black on a black panel (the case that came back as a white
    box), the raw 300 x 200 and the PSD x2."""
    P, CH, PG = 'obra', 'c1', 'p009'

    def setUp(self):
        shutil.rmtree(os.path.join(TMP, self.P), ignore_errors=True)
        os.makedirs(os.path.join(TMP, self.P))
        raw = np.full((200, 300, 3), 255, np.uint8)
        raw[40:160, 40:260] = 0
        cv2.putText(raw, 'BAM', (70, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 5)
        self.raw = raw
        self.clean = cv2.resize(raw, (600, 400), interpolation=cv2.INTER_NEAREST)

    def test_from_letters_takes_the_white_letters_not_the_black_panel(self):
        meta, pic, text = page.aimask_make(self.P, self.CH, self.PG, self.raw, self.clean, {'shapes': [[50, 60, 250, 140]], 'from': 'letters', 'n': 5}, 'agente:A')
        _, m = page.aimask_load(self.P, self.CH, self.PG, meta['id'])
        letters = cv2.resize(((self.raw[..., 0] > 127) & (np.arange(200)[:, None] > 40) & (np.arange(200)[:, None] < 160)).astype(np.uint8), (600, 400), interpolation=cv2.INTER_NEAREST) > 0
        letters[:, :80] = False; letters[:, 520:] = False  # (the page's white outside the panel)
        mk = m > 0
        self.assertGreater((mk & letters).sum() / letters.sum(), 0.97)
        # the black panel around the word stays: one solid brush over the letters and their gaps, not a box
        panel = ~letters & (cv2.resize((self.raw[..., 0] < 128).astype(np.uint8), (600, 400), interpolation=cv2.INTER_NEAREST) > 0)
        self.assertLess((mk & panel).sum(), 0.35 * panel.sum())
        ys, xs = np.nonzero(letters)
        word = np.zeros_like(mk); word[ys.min() - 24:ys.max() + 25, xs.min() - 24:xs.max() + 25] = True  # (12 raw px around the word)
        self.assertLess((mk & ~word).sum(), 0.03 * mk.sum())
        self.assertEqual((meta['n'], meta['by'], meta['state']), (5, 'agente:A', 'draft'))
        self.assertIn(meta['id'], text)
        self.assertIn('ai_remove', text)
        self.assertEqual(pic.ndim, 3)
        self.assertGreaterEqual(max(pic.shape[:2]), 1000)  # (small: enlarged)

    def enlarged(self, factor):
        d = os.path.join(page.proj_dir(self.P), '.capikoma', 'realsize', self.CH); os.makedirs(d, exist_ok=True)
        json.dump({'len': 1, 'modified': 1, 'found': {'factor': factor, 'size': [100, 66], 'period': [factor, factor], 'confidence': 0.9}},
                  open(os.path.join(d, f'{self.PG}.json'), 'w'))

    def test_on_an_enlarged_raw_the_letters_take_their_halo(self):
        # (una obra de prueba, a raw enlarged 3.3x with blocks: from letters left the letters' halo, Manga LaMa drew letters again)
        raw = np.full((200, 300, 3), 255, np.uint8)
        cv2.putText(raw, 'BAM', (70, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 3)
        clean = cv2.resize(raw, (600, 400), interpolation=cv2.INTER_NEAREST)
        a = {'shapes': [[50, 60, 250, 140]], 'from': 'letters'}
        plain = page.aimask_make(self.P, self.CH, self.PG, raw, clean, a, 'a')[0]['px']
        self.enlarged(3.0)
        meta, _, text = page.aimask_make(self.P, self.CH, self.PG, raw, clean, a, 'a')
        self.assertGreater(meta['px'], plain * 1.2)
        self.assertIn('enlarged x3.00', text)
        self.assertIn('grown 9 raw px', text)
        _, _, text = page.aimask_make(self.P, self.CH, self.PG, raw, clean, dict(a, grow=2), 'a')
        self.assertIn('grow 2 as asked', text)

    def test_ai_remove_takes_the_letters_mask_it_proposes(self):
        # (una obra de prueba p003: ai_mask from letters, then ai_remove: "makes holes 52 px deep where its letters' strokes are 5")
        raw = np.full((200, 300, 3), 255, np.uint8)
        cv2.putText(raw, 'BAM', (70, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 3)
        block = page.aimask_save(self.P, self.CH, self.PG, cv2.resize(box((200, 300), 60, 60, 250, 140), (600, 400)), 2, 'a', 'paint')
        self.assertIn('not queued', page.aimask_too_deep(self.P, self.CH, self.PG, block['id'], raw) or '')
        same = page.aimask_save(self.P, self.CH, self.PG, cv2.resize(box((200, 300), 60, 60, 250, 140), (600, 400)), 2, 'a', 'letters')
        self.assertIsNone(page.aimask_too_deep(self.P, self.CH, self.PG, same['id'], raw))
        self.enlarged(3.28)                                                     # (a rectangle per paragraph is what cleans there)
        self.assertIsNone(page.aimask_too_deep(self.P, self.CH, self.PG, block['id'], raw))
        self.enlarged(1.2)
        self.assertIsNotNone(page.aimask_too_deep(self.P, self.CH, self.PG, block['id'], raw))

    def test_a_draft_changes_in_place_a_queued_one_into_a_copy(self):
        meta, _, _ = page.aimask_make(self.P, self.CH, self.PG, self.raw, self.clean, {'shapes': [[60, 60, 100, 100]]}, 'a')
        mid = meta['id']
        meta2, _, text = page.aimask_make(self.P, self.CH, self.PG, self.raw, self.clean, {'mask': mid, 'strokes': [{'points': [[60, 130], [200, 130]], 'size': 6}]}, 'b')
        self.assertEqual(meta2['id'], mid)
        self.assertTrue(text.startswith('changed'))
        self.assertAlmostEqual(meta2['px'], meta['px'] + (page.aimask_paint((400, 600), 2, strokes=[{'points': [[60, 130], [200, 130]], 'size': 6}]) > 0).sum() / 4, delta=1)
        meta3, _, _ = page.aimask_make(self.P, self.CH, self.PG, self.raw, self.clean, {'mask': mid, 'shapes': [[60, 60, 100, 100]], 'mode': 'subtract'}, 'b')
        self.assertEqual(meta3['id'], mid)
        self.assertLess(meta3['px'], meta2['px'])
        page.aimask_mark(self.P, self.CH, self.PG, mid, state='queued', name='fragment_2_1')
        meta4, _, text = page.aimask_make(self.P, self.CH, self.PG, self.raw, self.clean, {'mask': mid, 'shapes': [[200, 60, 220, 80]]}, 'c')
        self.assertNotEqual(meta4['id'], mid)
        self.assertIn('copy', text)
        self.assertEqual(page.load_aimasks(self.P, self.CH, self.PG)['masks'][mid]['state'], 'queued')

    def test_looking_at_a_mask_changes_nothing_and_an_empty_edit_is_refused(self):
        meta, _, _ = page.aimask_make(self.P, self.CH, self.PG, self.raw, self.clean, {'shapes': [[60, 60, 100, 100]]}, 'a')
        before = json.load(open(page.aimask_path(self.P, self.CH, self.PG)))
        _, _, text = page.aimask_make(self.P, self.CH, self.PG, self.raw, self.clean, {'mask': meta['id']}, 'a')
        self.assertTrue(text.startswith('shown'))
        self.assertEqual(json.load(open(page.aimask_path(self.P, self.CH, self.PG))), before)
        with self.assertRaises(ValueError):
            page.aimask_make(self.P, self.CH, self.PG, self.raw, self.clean, {'mask': meta['id'], 'shapes': [[0, 0, 300, 200]], 'mode': 'subtract'}, 'a')
        with self.assertRaises(ValueError):
            page.aimask_make(self.P, self.CH, self.PG, self.raw, self.clean, {}, 'a')


class Brush(unittest.TestCase):
    """Manga LaMa's mask from letters is painted as a letterer does: one solid stroke, the border a letter runs along
    included where the letter is (the SBR "Shut": its S's top lay on the panel border, the mask stopped at the line
    and the tip stayed, a bump)."""

    def test_a_letter_along_a_border_is_taken_whole_and_the_rest_of_the_border_stays(self):
        img = np.full((200, 400, 3), 255, np.uint8)
        img[60:64] = 0  # the panel border, 4 px, across the page
        cv2.putText(img, 'Shu', (90, 130), cv2.FONT_HERSHEY_SIMPLEX, 2.6, (0, 0, 0), 9)
        cv2.line(img, (105, 85), (125, 61), (0, 0, 0), 9)  # the S's top stroke going up to the border
        cv2.line(img, (125, 61), (175, 60), (0, 0, 0), 9)  # and along it, thicker than the border
        zone = page.zone_mask([[80, 56, 300, 160]], 1, img.shape[:2])
        m = page.aimask_letters(img, zone, 1) > 0
        self.assertGreater(m[56:67, 128:172].mean(), 0.95)  # the stroke on the border, and the border under it
        self.assertFalse(m[60:64, 330:].any())  # the border away from the letters stays
        self.assertFalse(m[60:64, :40].any())
        # solid: the gaps between the letters are in it
        letters = (img[..., 0] < 128) & (zone > 0)
        ys, xs = np.nonzero(letters[80:]); ys += 80
        self.assertGreater(m[ys.min():ys.max(), xs.min() + 5:xs.max() - 5].mean(), 0.8)


if __name__ == '__main__':
    unittest.main()


class ItemLettersOnly(unittest.TestCase):
    """ai_mask from letters on an item: its letters alone, not the drawing joined to them or beside them (CMP2's SPLASH)."""

    def test_the_hair_and_a_far_piece_stay_out(self):
        img = np.full((200, 300, 3), 255, np.uint8)
        ink = np.zeros((200, 300), np.uint8)
        cv2.putText(img, 'AB', (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 6)
        ink[img[..., 0] < 128] = 1
        img[100:190, 150:260] = 0          # the hair: solid black, joined to the B
        ink[100:190, 150:260] = 1
        ink[20:30, 270:290] = 1            # a piece far past the letters' box
        got = page.item_letters_only(ink, [30, 60, 160, 120], 50, img=img)
        self.assertGreater(int(got[60:115, 40:140].sum()), 300)
        self.assertEqual(int(got[130:190, 170:260].sum()), 0)
        self.assertEqual(int(got[20:30, 270:290].sum()), 0)
