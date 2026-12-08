#!/usr/bin/env python3
"""Unit tests of page.py's pure parts (no Capishot): python3 -m unittest pipeline/psd/test_page.py"""
import importlib.util, json, os, shutil, sys, tempfile, unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix='capikoma-test-')
os.environ['CAPIKOMA_ROOT'] = TMP
_spec = importlib.util.spec_from_file_location('page', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'page.py'))
page = importlib.util.module_from_spec(_spec)
sys.argv = ['page.py']
_spec.loader.exec_module(page)
import cv2, numpy as np
from glyphs_for_tests import put_text


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


class TagFollow(unittest.TestCase):
    """A tag's change on one text (the app's textstyle.rs follow_text, the same cases)."""

    def test_only_what_still_says_the_tag_follows(self):
        ch = {'color': '#ff0000', 'from': {'color': '#112233'}}
        n = 9
        paras = [(0, 9, {'align': 'center'})]
        # (the tag's colour, an agent's near colour: they follow; its own stays; one word its own, the rest around it)
        self.assertEqual(page.follow_parts(n, [(0, 9, {'color': '#112233'})], paras, ch), [(None, {'color': '#ff0000'})])
        self.assertEqual(len(page.follow_parts(n, [(0, 9, {'color': '#14242f'})], paras, ch)), 1)
        self.assertEqual(page.follow_parts(n, [(0, 9, {'color': '#00ff00'})], paras, ch), [])
        self.assertEqual(page.follow_parts(n, [(0, 5, {'color': '#112233'}), (5, 9, {'color': '#00ff00'})], paras, ch), [([0, 5], {'color': '#ff0000'})])

    def test_a_font_takes_its_face_only_where_it_followed(self):
        ch = {'font': 'Wild Words', 'fontStyle': 'Regular', 'from': {'font': 'Komika'}}
        self.assertEqual(page.follow_parts(4, [(0, 4, {'font': 'KOMIKA'})], [], ch), [(None, {'font': 'Wild Words', 'fontStyle': 'Regular'})])
        self.assertEqual(page.follow_parts(4, [(0, 4, {'font': 'Agente', 'fontStyle': 'Bold'})], [], ch), [])

    def test_a_size_and_an_alignment(self):
        ch = {'size': 40, 'from': {'size': 31}}
        self.assertEqual(page.follow_parts(4, [(0, 4, {'size': 31.0})], [], ch), [(None, {'size': 40})])
        self.assertEqual(page.follow_parts(4, [(0, 4, {'size': 77.0})], [], ch), [])
        ch = {'align': 'left', 'from': {'align': 'center'}}
        self.assertEqual(page.follow_parts(9, [], [(0, 3, {'align': 'center'}), (3, 9, {'align': 'right'})], ch), [([0, 3], {'align': 'left'})])

    def test_an_outline_follows_when_it_was_the_tags(self):
        self.assertTrue(page.stroke_follows(None, {'width': 0, 'color': '#ffffff'}))
        self.assertTrue(page.stroke_follows({'width': 2.0, 'color': '#000000'}, {'width': 2, 'color': '#050505'}))
        self.assertFalse(page.stroke_follows({'width': 5.0, 'color': '#000000'}, {'width': 0, 'color': '#ffffff'}))
        self.assertFalse(page.stroke_follows(None, {'width': 2, 'color': '#000000'}))


class InkInZone(unittest.TestCase):
    def setUp(self):
        self.img = np.full((600, 800, 3), 255, np.uint8)
        put_text(self.img, 'HELLO', (320, 310), 2, (0, 0, 0), 6)
        cv2.line(self.img, (0, 324), (799, 324), (0, 0, 0), 3)          # a panel border crossing the zone
        put_text(self.img, 'T', (250, 310), 2.6, (0, 0, 0), 8)  # a letter outside
        self.zone = np.zeros((600, 800), np.uint8); self.zone[255:332, 290:560] = 255
        self.ink = self.img[..., 0] < 128

    def kept(self, out, ys, xs):
        return int((out[ys, xs] & self.ink[ys, xs]).sum()), int(self.ink[ys, xs].sum())

    def test_letters_inside_are_taken_whole(self):
        out = page.ink_in_zone(self.img, self.zone) > 0
        k, n = self.kept(out, slice(255, 315), slice(315, 560))
        self.assertEqual(k, n)

    def test_a_line_running_past_the_zone_is_left(self):
        out = page.ink_in_zone(self.img, self.zone) > 0
        k, n = self.kept(out, slice(320, 329), slice(0, 800))
        self.assertGreater(n, 1000)
        self.assertEqual(k, 0)

    def test_a_mark_mostly_outside_is_left(self):
        out = page.ink_in_zone(self.img, self.zone) > 0
        k, n = self.kept(out, slice(230, 315), slice(240, 300))
        self.assertGreater(n, 500)
        self.assertEqual(k, 0)

    def test_letters_overhanging_a_tight_box_are_taken_whole(self):
        # the AI's box is tight: the letters (rows 266..310) go past the zone and its analysis window
        zone = np.zeros((600, 800), np.uint8); zone[285:312, 315:560] = 255
        out = page.ink_in_zone(self.img, zone) > 0
        k, n = self.kept(out, slice(255, 315), slice(315, 560))
        self.assertEqual(k, n)
        k, n = self.kept(out, slice(320, 329), slice(0, 800))
        self.assertEqual(k, 0, 'the border crossing the window is still left')

    def test_a_long_mark_coming_in_from_outside_is_left(self):
        img = np.full((600, 800, 3), 255, np.uint8)
        put_text(img, 'HELLO', (320, 310), 2, (0, 0, 0), 6)
        cv2.line(img, (0, 290), (300, 295), (0, 0, 0), 3)  # a speed line ending inside the zone, mostly inside it
        zone = np.zeros((600, 800), np.uint8); zone[255:332, 100:560] = 255
        out = page.ink_in_zone(img, zone) > 0
        ink = img[..., 0] < 128
        self.assertEqual(int((out[280:305, 0:318] & ink[280:305, 0:318]).sum()), 0)
        k, n = self.kept(out, slice(255, 315), slice(315, 560))
        self.assertEqual(k, n, 'the letters next to it are still taken')

    def test_a_letter_the_zone_cuts_is_taken_whole(self):
        # the zone ends inside the last O (ink columns 467..501): the whole letter goes, also past the edge
        zone = np.zeros((600, 800), np.uint8); zone[255:315, 290:490] = 255
        out = page.ink_in_zone(self.img, zone) > 0
        k, n = self.kept(out, slice(255, 315), slice(465, 520))
        self.assertGreater(int(self.ink[255:315, 490:520].sum()), 50, 'part of the O lies past the zone')
        self.assertEqual(k, n)


class PlainGroundFill(unittest.TestCase):
    """Coloured letters with an outline on a plain ground (SBR p071: yellow outlined in black in a white open balloon,
    red on flat yellow): the fill takes every mark off the ground and paints it the ground's colour."""

    def outlined(self, ground, fill, outline=None):
        img = np.full((400, 600, 3), ground, np.uint8)
        for txt, y in (('YOU\'D', 150), ('BE DEAD', 220)):
            if outline is not None:
                cv2.putText(img, txt, (150, y), cv2.FONT_HERSHEY_SIMPLEX, 2, outline, 14, cv2.LINE_AA)
            cv2.putText(img, txt, (150, y), cv2.FONT_HERSHEY_SIMPLEX, 2, fill, 6, cv2.LINE_AA)
        cv2.line(img, (0, 330), (599, 330), (0, 0, 0), 3)  # a panel border along the zone, left as it is
        img = cv2.GaussianBlur(img, (3, 3), 0)  # (a scan's soft edge)
        zone = np.zeros((400, 600), np.uint8); zone[95:240, 140:470] = 255
        return img, zone

    def fill(self, img, zone):
        old = page.add_raster, page.trace
        page.add_raster, page.trace = (lambda *a, **k: 'L'), (lambda **k: None)
        try:
            return page.clean_zone(None, {'clean': {'id': 'g', 'children': []}}, img, zone, 1, 1, TMP, 'fill', log=lambda *a: None)[1]
        finally:
            page.add_raster, page.trace = old

    def test_yellow_letters_outlined_in_black_on_white_leave_no_stain(self):
        img, zone = self.outlined((255, 255, 255), (30, 200, 240), (0, 0, 0))
        g = page.plain_ground(img, zone)
        self.assertTrue(g and g['flat'])
        self.assertLess(np.abs(g['color'] - 255).max(), 4)
        out = self.fill(img, zone)
        off = np.abs(out.astype(np.int16) - 255).max(2)[zone > 0]
        self.assertEqual(int((off > 8).sum()), 0)  # (the olive stains were the yellow and black blended)
        self.assertTrue((out[300:] == img[300:]).all())  # (the border outside the zone untouched)

    def test_red_letters_on_flat_yellow(self):
        img, zone = self.outlined((0, 240, 254), (20, 20, 170))
        out = self.fill(img, zone)
        off = np.abs(out.astype(np.int16) - np.array([0, 240, 254])).max(2)[zone > 0]
        self.assertEqual(int((off > 8).sum()), 0)

    def test_a_tight_zone_cutting_the_outlines_still_finds_the_ground(self):
        img, zone = self.outlined((255, 255, 255), (30, 200, 240), (0, 0, 0))
        tight = np.zeros_like(zone); tight[110:225, 152:420] = 255
        g = page.plain_ground(img, tight)
        self.assertIsNotNone(g)
        self.assertLess(np.abs(g['color'] - 255).max(), 4)

    def test_letters_on_the_drawing_have_no_plain_ground(self):
        rng = np.random.default_rng(1)
        img = rng.integers(0, 255, (400, 600, 3)).astype(np.uint8)
        zone = np.zeros((400, 600), np.uint8); zone[95:240, 140:470] = 255
        self.assertIsNone(page.plain_ground(img, zone))

    def shut(self):
        """SBR p026's "Shut": a brush letter touching a panel border from below, its white rim cutting the line."""
        img = np.full((400, 600, 3), 255, np.uint8)
        cv2.line(img, (0, 120), (599, 120), (30, 30, 30), 6)
        cv2.ellipse(img, (250, 150), (60, 34), 0, 0, 360, (255, 255, 255), 22)  # (the rim)
        cv2.ellipse(img, (250, 150), (60, 34), 0, 0, 360, (30, 30, 30), 10)
        cv2.putText(img, 'hut', (320, 200), cv2.FONT_HERSHEY_SIMPLEX, 2, (30, 30, 30), 8)
        zone = np.zeros((400, 600), np.uint8); zone[106:215, 170:470] = 255
        return img, zone

    def test_a_border_the_letters_touch_stays_whole(self):
        img, zone = self.shut()
        out = self.fill(img, zone)
        line = out[117:124, 0:600].astype(np.int16).max(2)
        self.assertLess(int(line.max()), 90, 'the border runs on unbroken where the letter was')
        below = np.abs(out[130:215, 170:470].astype(np.int16) - 255).max(2)
        self.assertEqual(int((below > 40).sum()), 0, 'the letters are gone')
        self.assertTrue((out[:100] == img[:100]).all() and (out[230:] == img[230:]).all())

    def test_a_border_broken_by_the_page_is_not_drawn_on(self):
        # (a gap with no letter in it: a balloon over the border)
        img = np.full((300, 600, 3), 255, np.uint8)
        cv2.line(img, (0, 100), (250, 100), (30, 30, 30), 5); cv2.line(img, (350, 100), (599, 100), (30, 30, 30), 5)
        ink = np.zeros((300, 600), np.uint8); cv2.putText(ink, 'AB', (240, 170), cv2.FONT_HERSHEY_SIMPLEX, 2, 255, 8)
        m, _ = page.rule_bridges(img, ink, [240, 120, 360, 175])
        self.assertFalse(m.any())
        # the same gap with the letters in it is bridged, the line's own grey and thickness
        ink2 = np.zeros((300, 600), np.uint8); cv2.putText(ink2, 'AB', (240, 118), cv2.FONT_HERSHEY_SIMPLEX, 2, 255, 8)
        m, out = page.rule_bridges(img, ink2, [240, 70, 360, 120])
        self.assertTrue(m[96:105, 260:340].all(axis=0).any() and m[:, 260:340].any(0).all())
        self.assertLess(int(out[100, 300].max()), 60)
        self.assertFalse(m[:90].any() or m[110:].any())

    def test_the_ai_mask_takes_the_stretch_of_border_the_letters_cut(self):
        img, zone = self.shut()
        m = page.aimask_letters(img, (zone > 0).astype(np.uint8), 1, None, 3)
        self.assertTrue(m[118:123, 200:300].any(0).mean() > 0.9, 'Manga LaMa redraws the line where the letter broke it')
        self.assertFalse(m[118:123, 20:150].any(), 'the rest of the border is never in it')

    def test_ground_ink_with_a_seed_takes_only_the_marks_it_touches(self):
        img, zone = self.outlined((255, 255, 255), (30, 200, 240), (0, 0, 0))
        cv2.circle(img, (440, 200), 12, (0, 0, 255), -1)  # a red dot of the drawing in the zone, no letter
        g = page.plain_ground(img, zone)
        seed = np.zeros_like(zone); seed[120:150, 160:200] = 1
        m = page.ground_ink(img, zone, g, seed=seed) > 0
        self.assertTrue(m[100:160, 150:300].any())
        self.assertFalse(m[190:210, 430:450].any())

    def test_a_fill_keeps_to_the_balloons_inside(self):
        # (L3-2's "YOU'RE PERCEPTIVE…": letters touching the outline took it and the coat past it into the fill)
        inside = [[100, 100, 300, 100, 300, 200, 100, 200]]
        m = page.fill_within({'inside': inside}, 1, (400, 500))
        self.assertTrue(m[150, 200] and m[150, 299])
        self.assertFalse(m[150, 303] or m[150, 97] or m[203, 200])
        self.assertIsNone(page.fill_within({}, 1, (400, 500)))


class ToneFill(unittest.TestCase):
    """Hiyoku p010's item 16: white-haloed letters on striped dots, filled, came out one flat grey patch over the
    pattern. A fill over a screentone that goes on round it is refused (method fill) or goes to Manga LaMa (auto)."""

    def tone(self):
        yy, xx = np.mgrid[:300, :300]
        img = np.where((((xx + yy) % 6) < 3) & (((xx - yy) % 6) < 3), 50, 230).astype(np.uint8)  # (dots at 45°)
        for x in range(-300, 300, 37):
            cv2.line(img, (x, 0), (x + 100, 300), 30, 2)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        for y in range(110, 210, 30):
            cv2.putText(img, 'NO MEMORY', (92, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 8)
            cv2.putText(img, 'NO MEMORY', (92, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        return img

    def test_what_a_fill_would_flatten(self):
        img = self.tone()
        box = np.zeros((300, 300), np.uint8); box[70:230, 70:230] = 255
        self.assertGreater(page.tone_painted(img, box), page.TONE_PX)
        # (the same letters in a white balloon: nothing of a pattern goes flat)
        white = np.full((300, 300, 3), 255, np.uint8)
        for y in range(110, 210, 30):
            cv2.putText(white, 'NO MEMORY', (92, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        self.assertEqual(page.tone_painted(white, box), 0)

    def test_letters_on_a_tone_go_to_manga_lama_with_their_halo_alone(self):
        img = self.tone()
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        letters = np.zeros((300, 300), np.uint8)
        for y in range(110, 210, 30):
            cv2.putText(letters, 'NO MEMORY', (92, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1, 2)
        got = page.tone_halo(img, letters)
        halo = np.zeros((300, 300), np.uint8)
        for y in range(110, 210, 30):
            cv2.putText(halo, 'NO MEMORY', (92, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1, 8)
        self.assertGreater(float(got[halo > 0].mean()), 0.95, 'the letters and their white halo')
        far = cv2.dilate(halo, np.ones((15, 15), np.uint8)) == 0
        self.assertLess(float(got[far].mean()), 0.01, 'the tone round them stays')
        self.assertGreater(float((g[far] < 128).mean()), 0.2)

    def test_a_fill_over_a_screentone_is_refused(self):
        img = self.tone()
        zone = np.zeros((300, 300), np.uint8); zone[70:230, 70:230] = 255
        old = page.add_raster, page.trace
        page.add_raster, page.trace = (lambda *a, **k: 'L'), (lambda **k: None)
        try:
            with self.assertRaises(SystemExit) as e:
                page.clean_zone(None, {'clean': {'id': 'g', 'children': []}}, img, zone, 16, 1, TMP, 'fill', log=lambda *a: None,
                                ink=zone.copy(), ground={'color': np.array([255., 255., 255.]), 'flat': True, 'checked': True})
        finally:
            page.add_raster, page.trace = old
        self.assertIn('screentone', str(e.exception))
        self.assertIn('erase', str(e.exception))


class Pending(unittest.TestCase):
    P, CH, PG = 'obra', 'c1', 'p001'

    def setUp(self):
        shutil.rmtree(os.path.join(TMP, self.P), ignore_errors=True)
        os.makedirs(os.path.join(TMP, self.P))

    def redraw(self, name):
        d = page.redraw_dir(self.P, self.CH, self.PG); os.makedirs(d, exist_ok=True)
        open(os.path.join(d, name + '.png'), 'wb').write(b'x')

    def test_add_drop_and_the_uploads_of_dropped_names(self):
        a = {'name': 'fragment_1_1', 'n': 1, 'k': 1, 'polys': [[[0, 0], [1, 0], [1, 1]]]}
        b = {'name': 'fragment_2_1', 'n': 2, 'k': 1, 'polys': []}
        self.assertEqual(page.pending_update(self.P, self.CH, self.PG, add=[a, b]), [a, b])
        self.redraw('fragment_1_1'); self.redraw('fragment_2_1')
        cur = page.pending_update(self.P, self.CH, self.PG, drop=['fragment_1_1'])
        self.assertEqual([x['name'] for x in cur], ['fragment_2_1'])
        self.assertEqual(sorted(os.listdir(page.redraw_dir(self.P, self.CH, self.PG))), ['fragment_2_1.png'])
        # an entry added again replaces the old one of its name
        b2 = dict(b, polys=[[[5, 5], [6, 5], [6, 6]]])
        cur = page.pending_update(self.P, self.CH, self.PG, add=[b2])
        self.assertEqual(cur, [b2])
        self.assertEqual(os.listdir(page.redraw_dir(self.P, self.CH, self.PG)), [])

    def test_clear_removes_the_file_and_every_upload(self):
        page.pending_update(self.P, self.CH, self.PG, add=[{'name': 'fragment_3_1', 'n': 3, 'k': 1, 'polys': []}])
        self.redraw('fragment_3_1'); self.redraw('fragment_9_1')
        self.assertEqual(page.pending_update(self.P, self.CH, self.PG, clear=True), [])
        self.assertFalse(os.path.exists(page.pending_path(self.P, self.CH, self.PG)))
        self.assertEqual(os.listdir(page.redraw_dir(self.P, self.CH, self.PG)), [])

    def test_a_clear_with_new_entries_keeps_only_those(self):
        page.pending_update(self.P, self.CH, self.PG, add=[{'name': 'fragment_1_1', 'n': 1, 'k': 1, 'polys': []}])
        new = {'name': 'fragment_4_1', 'n': 4, 'k': 1, 'polys': []}
        self.assertEqual(page.pending_update(self.P, self.CH, self.PG, add=[new], clear=True), [new])
        self.assertEqual(json.load(open(page.pending_path(self.P, self.CH, self.PG))), [new])

    def test_nothing_changed_leaves_the_list_as_it_was(self):
        # (its time says which redraws are still to do: any edit on the page calls this)
        page.pending_update(self.P, self.CH, self.PG, add=[{'name': 'fragment_1_1', 'n': 1, 'k': 1, 'polys': []}])
        p = page.pending_path(self.P, self.CH, self.PG)
        os.utime(p, (1000, 1000))
        page.pending_update(self.P, self.CH, self.PG, add=[], drop=set())
        self.assertEqual(os.path.getmtime(p), 1000)
        page.pending_update(self.P, self.CH, self.PG, add=[{'name': 'fragment_2_1', 'n': 2, 'k': 1, 'polys': []}])
        self.assertNotEqual(os.path.getmtime(p), 1000)

    def test_the_redraw_folder_is_per_page(self):
        self.assertNotEqual(page.redraw_dir(self.P, 'c1', 'p003'), page.redraw_dir(self.P, 'c2', 'p003'))
        self.assertTrue(page.redraw_dir(self.P, 'c1', 'p003').startswith(os.path.join(TMP, self.P, '.capikoma', 'work', 'redraw')))


class LamaLog(unittest.TestCase):
    def test_results_in_the_psd_are_noted_newest_last_once_each(self):
        page.lama_logged('lamaw', 'c1', 'p1', 'fragment_3_1', [10, 20, 30, 40])
        page.lama_logged('lamaw', 'c1', 'p1', 'fragment_5_2', [1, 2, 3, 4])
        page.lama_logged('lamaw', 'c1', 'p1', 'fragment_3_1', [11, 21, 31, 41], 'cpu')  # (redrawn again: the newer)
        got = json.load(open(page.lama_log_path('lamaw', 'c1', 'p1'), encoding='utf-8'))
        self.assertEqual([(x['name'], x['fragment'], x['box'], x['done'], x.get('device')) for x in got],
                         [('fragment_5_2', 5, [1, 2, 3, 4], True, None), ('fragment_3_1', 3, [11, 21, 31, 41], True, 'cpu')])
        for k in range(page.LAMA_LOG + 5):
            page.lama_logged('lamaw', 'c1', 'p1', f'fragment_{k + 10}_1', [0, 0, 1, 1])
        self.assertEqual(len(json.load(open(page.lama_log_path('lamaw', 'c1', 'p1'), encoding='utf-8'))), page.LAMA_LOG)


class History(unittest.TestCase):
    P, CH, PG = 'obra', 'c1', 'p002'

    def setUp(self):
        d = page.history_dir(self.P, self.CH, self.PG)
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        for f in ['psd@100@ai@base+clean+lang_es+lang_en+lang_pt.psd', 'psd@200@human@lang_en.psd', 'psd@300@human@clean~undo100.psd',
                  'psd@400@human@none.psd', 'psd@50@human.psd', 'other.txt']:
            open(os.path.join(d, f), 'wb').write(b'8BPS')

    def test_entries_newest_first_with_their_tags(self):
        e = page.history_entries(self.P, self.CH, self.PG)
        self.assertEqual([x['ms'] for x in e], [400, 300, 200, 100, 50])
        self.assertEqual(e[0]['tags'], ['none'])
        self.assertEqual(e[1]['tags'], ['clean~undo100'])
        self.assertEqual(e[4]['tags'], list(page.GROUPS), 'an old untagged version may have touched anything')

    def test_revert_goes_to_the_version_before_the_last_change_of_the_group(self):
        self.assertEqual(page.revert_source(self.P, self.CH, self.PG, 'lang_en')['ms'], 200)
        self.assertEqual(page.revert_source(self.P, self.CH, self.PG, 'base')['ms'], 100)

    def test_a_revert_already_done_keeps_going_back(self):
        # clean was reverted to the version of 100 (the tag names it): the next revert goes to the one before it
        self.assertEqual(page.revert_source(self.P, self.CH, self.PG, 'clean')['ms'], 50)

    def test_a_save_that_changed_no_layers_is_no_revert_target(self):
        d = page.history_dir(self.P, self.CH, self.PG)
        for f in os.listdir(d):
            if f.startswith('psd@') and f not in ('psd@400@human@none.psd',):
                os.unlink(os.path.join(d, f))
        self.assertIsNone(page.revert_source(self.P, self.CH, self.PG, 'clean'))


class Bursts(unittest.TestCase):
    """The editor's saves in a row (autosave) are one history step: the version before the first of them."""
    P, CH, PG = 'obra', 'c1', 'p009'

    def setUp(self):
        d = page.history_dir(self.P, self.CH, self.PG)
        shutil.rmtree(d, ignore_errors=True)
        psd = page.psd_path(self.P, self.CH, self.PG)
        os.makedirs(os.path.dirname(psd), exist_ok=True)
        open(psd, 'wb').write(b'8BPS')

    def snap(self, by, at, burst=True):
        from unittest import mock
        with mock.patch('time.time', return_value=at):
            return page.snapshot(self.P, self.CH, self.PG, by, burst)

    def files(self):
        return sorted(f for f in os.listdir(page.history_dir(self.P, self.CH, self.PG)) if f.startswith('psd@'))

    def test_saves_in_a_row_join_the_version_before_them(self):
        first = self.snap('ana', 1000)
        self.assertEqual(self.snap('ana', 1060), first)
        self.assertEqual(self.snap('ana', 1060 + page.BURST_GAP - 1), first)
        self.assertEqual(len(self.files()), 1)

    def test_a_pause_another_person_or_another_kind_of_change_makes_a_new_step(self):
        a = self.snap('ana', 1000)
        b = self.snap('ana', 1000 + page.BURST_GAP + 1)
        self.assertNotEqual(a, b)
        c = self.snap('bea', 1000 + page.BURST_GAP + 2)
        self.assertNotEqual(b, c)
        d = self.snap('bea', 1000 + page.BURST_GAP + 3, burst=False)
        self.assertNotEqual(c, d)
        # (after a change of another kind, the next save starts a step of its own)
        self.assertNotEqual(self.snap('bea', 1000 + page.BURST_GAP + 4), d)
        self.assertEqual(len(self.files()), 5)

    def test_a_version_keeps_its_authors_name_whole(self):
        a = self.snap('agente:Claude', 1000, burst=False)
        b = self.snap('Ana_99', 2000, burst=False)
        self.assertEqual(a[:-4].split('@')[2], 'agente%3AClaude')
        self.assertEqual(b[:-4].split('@')[2], 'Ana_99')
        self.assertEqual(self.snap('', 3000, burst=False)[:-4].split('@')[2], 'human')
        # (a name with @, / or + never splits the file's parts)
        self.assertEqual(len(self.snap('a@b/c+d', 4000, burst=False)[:-4].split('@')), 3)

    def test_a_long_session_still_leaves_steps(self):
        first, t = self.snap('ana', 1000), 1000
        while t <= 1000 + page.BURST_MAX:
            t += 60
            last = self.snap('ana', t)
        self.assertNotEqual(last, first)


class CompactFragments(unittest.TestCase):
    def test_numbers_close_up_in_order(self):
        self.assertEqual(page.compact_map([2, 3]), {2: 1, 3: 2})
        self.assertEqual(page.compact_map([1, 2, 3]), {})
        self.assertEqual(page.compact_map([1, 4, 4, 9]), {4: 2, 9: 3})
        self.assertEqual(page.compact_map([]), {})

    def test_layers_of_every_group_move_together_and_pending_follows(self):
        class Capi:
            """Capishot as compact_fragments uses it: a layer tree, and renames."""
            def __init__(self):
                self.layers = [{'id': 10, 'name': 'clean', 'kind': 'Group', 'children': [{'id': 1, 'name': 'fragment_2_1'}, {'id': 2, 'name': 'fragment_3_2'}, {'id': 3, 'name': 'retoque'}]},
                               {'id': 11, 'name': 'lang_es', 'kind': 'Group', 'children': [{'id': 4, 'name': 'fragment_3_1'}, {'id': 5, 'name': 'fragment_2_1'}]}]
                self.renamed = []
            def inspect(self):
                return {'layers': self.layers}
            def run(self, cmd, **kw):
                self.renamed.append((kw['layer'], kw['name']))
        c = Capi()
        r = page.compact_fragments(c, log=lambda *a: None)
        self.assertEqual(r, {'fragment_2_1': 'fragment_1_1', 'fragment_3_2': 'fragment_2_2', 'fragment_3_1': 'fragment_2_1'})
        # the smaller number moves first, so a new name is always free when given
        self.assertEqual([n for _, n in c.renamed], ['fragment_1_1', 'fragment_1_1', 'fragment_2_2', 'fragment_2_1'])
        P, CH, PG = 'obra', 'c1', 'p009'
        shutil.rmtree(os.path.join(TMP, P), ignore_errors=True)
        page.pending_update(P, CH, PG, add=[{'name': 'fragment_3_2', 'n': 3, 'k': 2, 'polys': []}])
        d = page.redraw_dir(P, CH, PG); os.makedirs(d); open(os.path.join(d, 'fragment_3_2.png'), 'wb').write(b'x')
        page.pending_rename(P, CH, PG, r)
        self.assertEqual(json.load(open(page.pending_path(P, CH, PG))), [{'name': 'fragment_2_2', 'n': 2, 'k': 2, 'polys': []}])
        self.assertEqual(os.listdir(d), ['fragment_2_2.png'])

    def test_nothing_moves_when_the_numbers_are_contiguous(self):
        class Capi:
            def inspect(self):
                return {'layers': [{'id': 10, 'name': 'clean', 'kind': 'Group', 'children': [{'id': 1, 'name': 'fragment_1_1'}]},
                                   {'id': 11, 'name': 'lang_es', 'kind': 'Group', 'children': [{'id': 4, 'name': 'fragment_2_1'}]}]}
            def run(self, cmd, **kw):
                raise AssertionError('no rename expected')
        self.assertEqual(page.compact_fragments(Capi(), log=lambda *a: None), {})


class ViewsTouched(unittest.TestCase):
    def test_only_the_views_an_edit_changes(self):
        L = ['es', 'en', 'pt']
        tools = lambda *calls: [{'op': 'ai_tools', 'calls': [{'name': n, 'input': a} for n, a in calls]}]
        self.assertEqual(page.views_touched(tools(('edit_text', {'lang': 'en'})), L), ['en'])
        self.assertEqual(page.views_touched(tools(('bubble_clean', {})), L), ['clean', 'es', 'en', 'pt'])
        self.assertEqual(page.views_touched(tools(('compare', {'view': 'es'})), L), [])
        self.assertIsNone(page.views_touched([{'op': 'capishot', 'commands': []}], L))
        self.assertEqual(page.views_touched([{'op': 'delete', 'group': 'lang_pt', 'name': 'fragment_1_1'}], L), ['pt'])

    def test_an_editor_save_renders_the_groups_it_brought(self):
        L = ['es', 'en']
        kit = lambda *groups: {'op': 'merge_kit', 'path': 'k.psd', 'groups': list(groups)}
        self.assertEqual(page.views_touched([kit('lang_es')], L), ['es'])
        # a retouch drawn in the clean group: the clean view and every language over it
        self.assertEqual(page.views_touched([kit('clean', 'lang_en')], L), ['clean', 'es', 'en'])
        # a group of a language the work doesn't have: no view of it to make
        self.assertEqual(page.views_touched([kit('lang_pt')], L), [])
        self.assertEqual(page.views_touched([kit('lang_en'), {'op': 'clean_image', 'path': 'x.png'}], L), ['clean', 'es', 'en'])
        # not merged yet (the groups are known once it ran): every view
        self.assertIsNone(page.views_touched([{'op': 'merge_kit', 'path': 'k.psd'}], L))


class MatchFragments(unittest.TestCase):
    def test_only_cleans_whose_number_no_text_has_are_renamed(self):
        class Capi:
            """Capishot as match_fragments uses it: a tree with bounds [x, y, w, h], and renames."""
            def __init__(self):
                self.renamed = []
            def inspect(self):
                return {'layers': [
                    {'id': 10, 'name': 'clean', 'kind': 'Group', 'children': [
                        {'id': 1, 'name': 'fragment_1_1', 'bounds': [0, 0, 50, 50]},      # its text 1 is elsewhere: stays
                        {'id': 2, 'name': 'fragment_9_1', 'bounds': [200, 200, 40, 40]},  # no text 9, on text 2: renamed
                        {'id': 3, 'name': 'fragment_8_1', 'bounds': [200, 200, 40, 40]},  # waiting for Manga LaMa: stays
                        {'id': 4, 'name': 'retoque_1', 'bounds': [200, 200, 40, 40]}]},   # a retouch: stays
                    {'id': 11, 'name': 'lang_es', 'kind': 'Group', 'children': [
                        {'id': 5, 'name': 'fragment_1_1', 'bounds': [500, 500, 50, 50]},
                        {'id': 6, 'name': 'fragment_2_1', 'bounds': [190, 190, 60, 60]}]}]}
            def run(self, cmd, **kw):
                self.renamed.append((kw['layer'], kw['name']))
        c = Capi()
        page.match_fragments(c, log=lambda *a: None, waiting=['fragment_8_1', 'fragment_2_1'])
        # K after every name of number 2 in use, the waiting ones too
        self.assertEqual(c.renamed, [(2, 'fragment_2_2')])


class MaskFile(unittest.TestCase):
    P, CH, PG = 'obra', 'c1', 'p020'

    def setUp(self):
        shutil.rmtree(os.path.join(TMP, self.P), ignore_errors=True)

    def test_shapes_round_trip_through_the_outline(self):
        msk = np.zeros((400, 600), np.uint8)
        cv2.putText(msk, 'HOLA', (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 2, 255, 6)
        shapes = page.mask_shapes(msk, 2)
        self.assertTrue(shapes and all(len(sh) >= 6 and len(sh) % 2 == 0 for sh in shapes), 'flat polygons')
        back = page.zone_mask(shapes, 2, msk.shape) > 0
        self.assertEqual(int((back & (msk > 0)).sum()), int((msk > 0).sum()), 'every lettering pixel is inside the shapes')
        self.assertLess(int(back.sum()), int((msk > 0).sum()) * 12, 'and not much more')

    def test_update_pending_and_drop(self):
        self.assertIsNone(page.load_mask(self.P, self.CH, self.PG))
        page.mask_update(self.P, self.CH, self.PG, 2, shapes=[[1, 1, 9, 9]], method='auto')
        page.mask_update(self.P, self.CH, self.PG, 1, shapes=[[0, 0, 5, 5]], method='ai')
        d = page.load_mask(self.P, self.CH, self.PG)
        self.assertEqual([f['n'] for f in d['fragments']], [1, 2], 'kept in order')
        self.assertEqual(d['source'], 'hand')
        self.assertEqual([f['n'] for f in page.mask_pending(d, [])], [1, 2])
        self.assertEqual([f['n'] for f in page.mask_pending(d, ['fragment_1_1'])], [1, 2], 'a layer made from other shapes still counts')
        page.mask_update(self.P, self.CH, self.PG, 1, cleaned=[[0, 0, 5, 5]])
        d = page.load_mask(self.P, self.CH, self.PG)
        self.assertEqual([f['n'] for f in page.mask_pending(d, ['fragment_1_1'])], [2])
        page.mask_update(self.P, self.CH, self.PG, 1, shapes=[[0, 0, 5, 5], [20, 20, 30, 30]])
        self.assertEqual([f['n'] for f in page.mask_pending(page.load_mask(self.P, self.CH, self.PG), ['fragment_1_1'])], [1, 2], 'changed shapes: to clean again')
        page.mask_update(self.P, self.CH, self.PG, 2, drop=True)
        d = page.load_mask(self.P, self.CH, self.PG)
        self.assertEqual([f['n'] for f in d['fragments']], [1])
        self.assertNotIn('2', d['cleaned'])

    def test_rename_follows_the_layers(self):
        page.mask_update(self.P, self.CH, self.PG, 2, shapes=[[1, 1, 9, 9]], cleaned=[[1, 1, 9, 9]])
        page.mask_update(self.P, self.CH, self.PG, 3, shapes=[[1, 1, 9, 9]])
        page.mask_rename(self.P, self.CH, self.PG, {'fragment_2_1': 'fragment_1_1', 'fragment_3_1': 'fragment_2_1'})
        d = page.load_mask(self.P, self.CH, self.PG)
        self.assertEqual([f['n'] for f in d['fragments']], [1, 2])
        self.assertEqual(list(d['cleaned']), ['1'])

    def test_a_balloon_text_is_never_emptied_by_the_review(self):
        a = np.zeros((50, 50), np.uint8); a[10:20, 10:40] = 1   # balloon text, one doubtful piece
        b = np.zeros((50, 50), np.uint8); b[30:34, 10:20] = 1; b[30:34, 30:40] = 1  # text on the art, two pieces
        masks = [a, b]
        pieces = [('1a', 1, a > 0, True), ('2a', 2, (b > 0) & (np.arange(50)[None, :] < 25), True), ('2b', 2, (b > 0) & (np.arange(50)[None, :] >= 25), True)]
        kept, ignored = page.apply_review(masks, pieces, ['1a', '2a'], [True, False], [True, False])
        self.assertEqual(ignored, [1], 'the balloon verdict is ignored')
        self.assertTrue(masks[0].any(), 'the balloon text is still erased')
        self.assertFalse(masks[1].any(), 'a text on the art half kept is kept whole')
        self.assertEqual(kept, 1)


class Highlights(unittest.TestCase):
    def info(self, text, runs):
        base = {'color': {'c': [0.64, 0.08, 0.22, 0]}, 'faux_bold': False, 'italic': False, 'font_family': 'New Wild Words', 'font_style': '', 'size_pt': 112.0}
        hl = dict(base, color={'c': [0.88, 0.12, 0.14, 0]}, faux_bold=True)
        return {'text': text, 'runs': [{'start': a, 'end': b, 'style': hl if h else base} for a, b, h in runs]}

    def test_marks_and_keys(self):
        info = self.info('LA ‘STEEL BALL RUN’,\nHA COMENZADO!', [(0, 4, 0), (4, 18, 1), (18, 34, 0)])
        marked, keys = page.highlights(info)
        self.assertEqual(marked, 'LA ‘⟦1|STEEL BALL RUN⟧’,\nHA COMENZADO!')
        self.assertEqual(keys, [{'color': '#e01f24', 'fauxBold': True, 'italic': False}])
        self.assertEqual(page.highlights(self.info('PLAIN', [(0, 5, 0)])), ('PLAIN', []))

    def test_adjacent_runs_of_one_style_merge(self):
        info = self.info('XY AB CD', [(0, 3, 0), (3, 5, 1), (5, 6, 0), (6, 8, 1)])
        marked, keys = page.highlights(info)
        self.assertEqual(marked, 'XY ⟦1|AB⟧ ⟦1|CD⟧')
        # a highlight that covers more than the rest is still the highlight when the rest is the longest single style
        info = self.info('AB CD', [(0, 2, 1), (2, 3, 0), (3, 5, 1)])
        self.assertEqual(page.highlights(info)[0], 'AB⟦1| ⟧CD', 'the style covering most characters is the base')
        self.assertEqual(len(keys), 1)

    def test_unmark_gives_plain_text_and_offsets(self):
        plain, spans = page.unmark('THE ‘⟦1|STEEL BALL RUN⟧’,\nHAS ⟦2|BEGUN⟧!')
        self.assertEqual(plain, 'THE ‘STEEL BALL RUN’,\nHAS BEGUN!')
        self.assertEqual(spans, [(5, 19, 1), (26, 31, 2)])
        self.assertEqual(plain[5:19], 'STEEL BALL RUN')
        self.assertEqual(page.unmark('no marks'), ('no marks', []))


class BalloonFit(unittest.TestCase):
    def page(self):
        g = np.full((600, 800), 235, np.uint8)
        cv2.ellipse(g, (400, 300), (160, 110), 0, 0, 360, 20, 6, cv2.LINE_AA)   # a balloon outline, anti-aliased
        g = cv2.GaussianBlur(g, (0, 0), 1.2)                         # soft edges, as a scan has
        cv2.rectangle(g, (0, 0), (799, 599), 0, 3)                  # the panel border
        return g

    def test_balloon_region_is_the_flood_fills_reach_from_any_seed(self):
        # (the page's light parts found once: each seed's region is the 4-connected fill a flood fill would make)
        g = self.page()
        put_text(g, 'HI', (360, 320), 2.0, 10, 8)
        a, b = page.balloon_region(g, 400, 250), page.balloon_region(g, 330, 300)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(a[300, 380], 'the letters are no part of it')
        a[300, 400] = 0
        self.assertTrue(page.balloon_region(g, 400, 250)[300, 400], 'a fresh mask each time')

    def test_balloon_region_is_the_light_inside_of_the_outline(self):
        reg = page.balloon_region(self.page(), 400, 300)
        self.assertIsNotNone(reg)
        self.assertTrue(reg[300, 400] and reg[300, 540] and not reg[300, 580])
        self.assertIsNone(page.balloon_region(self.page(), 60, 60), 'the page background is not a balloon')
        # a light patch of the art with no ink around it is not a balloon
        art = np.full((600, 800, 3), 120, np.uint8); cv2.ellipse(art, (400, 300), (160, 110), 0, 0, 360, (200, 200, 200), -1)
        self.assertIsNone(page.balloon_region(art, 400, 300))
        # a tinted balloon (pink) with an ink outline is
        pink = np.full((600, 800, 3), 235, np.uint8); cv2.ellipse(pink, (400, 300), (160, 110), 0, 0, 360, (200, 60, 230), -1); cv2.ellipse(pink, (400, 300), (160, 110), 0, 0, 360, (15, 15, 15), 6, cv2.LINE_AA)
        self.assertIsNotNone(page.balloon_region(pink, 400, 300))
        cut = self.page(); cv2.ellipse(cut, (0, 300), (120, 90), 0, 0, 360, 20, 6, cv2.LINE_AA)  # a balloon the page edge cuts
        cut = cv2.GaussianBlur(cut, (0, 0), 1.2)
        self.assertIsNotNone(page.balloon_region(cut, 40, 300), 'a small balloon at the page edge still counts')
        dark = np.full((100, 100), 30, np.uint8)
        self.assertIsNone(page.balloon_region(dark, 50, 50), 'no light region on art')

    def test_line_rects_follow_the_transform(self):
        info = {'transform': [1, 0, 0, 1, 100, 200], 'lines': [{'x0': 10, 'x1': 90, 'baseline': 40, 'ascent': 30, 'descent': 8}]}
        r = page.line_rects(info)[0]
        self.assertEqual([round(v, 1) for v in r], [110, 217.8, 190, 244])

    def test_fits_region_needs_every_line_inside(self):
        reg = page.balloon_region(self.page(), 400, 300)
        inner = cv2.erode(reg, np.ones((13, 13), np.uint8)) > 0
        ok = {'transform': [1, 0, 0, 1, 0, 0], 'lines': [{'x0': 330, 'x1': 470, 'baseline': 300, 'ascent': 20, 'descent': 5}]}
        wide = {'transform': [1, 0, 0, 1, 0, 0], 'lines': [{'x0': 250, 'x1': 560, 'baseline': 300, 'ascent': 20, 'descent': 5}]}
        self.assertTrue(page.fits_region(ok, inner))
        self.assertFalse(page.fits_region(wide, inner))


class SameSpot(unittest.TestCase):
    def test_a_new_text_takes_the_number_of_the_same_spot_in_another_language(self):
        t = {'lang_es': {'children': [{'name': 'fragment_12_1', 'bounds': [1500, 3100, 500, 160]}]}, 'lang_en': {'children': []}, 'lang_pt': {'children': []}}
        self.assertEqual(page.same_spot_n(t, 'en', [1540, 3120, 2000, 3240]), 12)
        self.assertIsNone(page.same_spot_n(t, 'en', [100, 100, 300, 200]))
        self.assertIsNone(page.same_spot_n(t, 'es', [1540, 3120, 2000, 3240]), 'its own language does not count')


class ChangedGroups(unittest.TestCase):
    def test_visibility_text_and_place_count_as_changes(self):
        old = {'clean': {'children': [{'name': 'a', 'kind': 'Pixel', 'bounds': [0, 0, 1, 1], 'visible': True}]},
               'lang_es': {'children': [{'name': 't', 'kind': 'Type', 'bounds': [0, 0, 1, 1], 'text': 'HOLA', 'style': {'font': 'X'}}]}}
        same = json.loads(json.dumps(old))
        self.assertEqual(page.changed_groups(old, same), [])
        hidden = json.loads(json.dumps(old)); hidden['clean']['children'][0]['visible'] = False
        self.assertEqual(page.changed_groups(old, hidden), ['clean'])
        moved = json.loads(json.dumps(old)); moved['lang_es']['children'][0]['bounds'] = [5, 0, 1, 1]
        self.assertEqual(page.changed_groups(old, moved), ['lang_es'])
        both = json.loads(json.dumps(hidden)); both['lang_es']['children'][0]['text'] = 'ADIÓS'
        self.assertEqual(page.changed_groups(old, both), ['clean', 'lang_es'])


class WorkLangs(unittest.TestCase):
    def test_only_the_works_languages_base_first(self):
        self.assertEqual(page.work_langs({'obra': {'idiomas': ['es']}}, 'es'), ['es'])
        self.assertEqual(page.work_langs({'obra': {'idiomas': ['pt', 'es']}}, 'es'), ['es', 'pt'])

    def test_no_list_means_all(self):
        self.assertEqual(page.work_langs({}, 'en'), ['en', 'es', 'pt'])

    def test_the_base_is_always_there(self):
        self.assertEqual(page.work_langs({'obra': {'idiomas': ['pt']}}, 'es'), ['es', 'pt'])


class ReadWindows(unittest.TestCase):
    def test_a_page_is_read_whole(self):
        self.assertEqual(page.read_windows(1445, 2048), [(0, 1445)])

    def test_a_spread_by_halves_that_overlap(self):
        (a0, a1), (b0, b1) = page.read_windows(2890, 2048)
        self.assertEqual((a0, b1), (0, 2890))
        self.assertLess(b0, 1445); self.assertGreater(a1, 1445)

    def test_a_block_read_twice_is_kept_once_from_the_half_where_it_is_whole(self):
        left = (0, 1560, [{'box': [100, 100, 300, 200], 'es': 'A'}, {'box': [1400, 300, 1555, 400], 'es': 'cut'}])
        right = (1330, 2890, [{'box': [1400, 300, 1600, 400], 'es': 'whole'}, {'box': [2500, 100, 2700, 200], 'es': 'B'}])
        got = page.merge_window_blocks([left, right])
        self.assertEqual(sorted(b['es'] for b in got), ['A', 'B', 'whole'])


class LetteringMasks(unittest.TestCase):
    def test_letters_in_a_balloon_over_light_screentone_are_taken(self):
        s = 2
        img = np.full((2000, 2000, 3), 90, np.uint8)  # a grey page: the balloon is the white region drawn on it
        cv2.rectangle(img, (100, 100), (900, 900), (255, 255, 255), -1)
        cv2.rectangle(img, (100, 100), (900, 900), (0, 0, 0), 4)
        # a light screentone inside the balloon's region: hundreds of dot holes, smaller than letters
        for y in range(520, 880, 12):
            for x in range(120, 880, 12):
                cv2.circle(img, (x, y), 3, (120, 120, 120), -1)
        for k, word in enumerate(['FOUND', 'A BUYER', 'FOR YOU']):
            cv2.putText(img, word, (300, 240 + 70 * k), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 5)
        box = [290, 180, 660, 400]
        masks = page.lettering_masks(img, [box], s)
        self.assertIsNotNone(masks[0])
        letters = (img[180:400, 290:660, 0] < 60).sum()
        self.assertGreater(masks[0][180:400, 290:660].sum(), 0.8 * letters)


class HiyokuFixes(unittest.TestCase):
    """What Hiyoku Renri c001 left for the person (the user's review before publishing)."""

    def test_a_short_line_the_ocr_missed_between_two_is_erased(self):
        # THESIS, one word of a nine-line balloon, under the 12% asked of a missing start or end
        mine = [[13, 759, 169, 791], [12, 787, 168, 819], [26, 818, 154, 847], [8, 871, 170, 905], [6, 902, 173, 931],
                [6, 931, 174, 960], [30, 957, 152, 989], [31, 987, 144, 1016]]
        src = 'IN ORDER\nTO VERIFY\nA HYPO-\nTHESIS,\nONE MUST\nCARRY OUT\nNUMEROUS\nEXPERI-\nMENTS!'
        read = 'IN ORDERTO VERIFYA HYPO-ONE MUSTCARRY OUTNLMEROLSEXPERI-MENTS!'
        self.assertEqual(page.unread_bands([6, 759, 174, 1016], mine, src, read), [[6, 847, 174, 871]])
        # all read (a misread letter or two): nothing added
        self.assertEqual(page.unread_bands([6, 759, 174, 1016], mine[:3], 'IN ORDER\nTO VERIFY\nA HYPO-', 'IN ORDERTO VERIFYA HYP0-'), [])

    def test_a_line_of_punctuation_alone_is_erased_too(self):
        # "WHA / ...!": the OCR read WHA only; the dots line below it is the text's too
        bands = page.unread_bands([10, 100, 120, 170], [[10, 100, 120, 130]], 'WHA\n...!', 'WHA')
        self.assertEqual(len(bands), 1)
        self.assertGreaterEqual(bands[0][1], 130)
        # every line read: nothing added
        self.assertEqual(page.unread_bands([10, 100, 120, 130], [[10, 100, 120, 130]], 'WHA...!', 'WHA'), [])

    def test_sound_effects_of_a_latin_raw_are_read_to_translate(self):
        en = {'obra': {'idioma_original': 'en'}}
        self.assertIn('SHOUT', page.sfx_rule(en))
        self.assertEqual(page.sfx_rule({'obra': {'idioma_original': 'ja'}}), page.SFX_KEEP)
        self.assertEqual(page.sfx_rule({}), page.SFX_KEEP)
        p = page.VISION_PROMPT.format(sfx=page.sfx_rule(en), roles='', hint='')
        self.assertNotIn('The only lettering left alone is sound effects drawn as part of the art', p)

    def test_remove_ai_is_given_closed_loops_and_its_changes_kept_per_fragment(self):
        m = np.zeros((100, 200), np.uint8); cv2.rectangle(m, (20, 20), (60, 50), 255, -1); cv2.circle(m, (150, 50), 10, 255, -1)
        st = page.remove_outlines([m])
        self.assertEqual(len(st), 2)
        self.assertTrue(all(len(s_) >= 3 for s_ in st))
        before = np.full((100, 200, 3), 255, np.uint8); after = before.copy()
        after[25:45, 25:55] = 250; after[45:55, 140:160] = 240
        piece, x0, y0 = page.removed_piece(before, after, (m * (np.arange(200)[None, :] < 100)).astype(np.uint8))
        self.assertEqual((x0, y0), (25, 25))
        self.assertEqual(piece.shape[:2], (20, 30))
        self.assertTrue((piece[..., 3] == 255).all())
        self.assertIsNone(page.removed_piece(before, before, m))

    def test_remove_ai_leaves_no_ghost_of_the_letters_on_a_flat_ground(self):
        # (p121 of the bench: the soft edge of each letter stayed grey in the white balloons)
        before = np.full((120, 300, 3), 255, np.uint8)
        ink = np.zeros((120, 300), np.uint8); cv2.putText(ink, 'HOLA', (30, 80), cv2.FONT_HERSHEY_DUPLEX, 2, 255, 6)
        soft = cv2.GaussianBlur(ink, (7, 7), 0)
        before[soft > 0] = (255 - soft[soft > 0, None]).astype(np.uint8)
        after = before.copy(); after[ink > 0] = 255  # the AI took the letters, their soft rim stayed
        cv2.rectangle(before, (240, 0), (299, 119), 0, 3); cv2.rectangle(after, (240, 0), (299, 119), 0, 3)
        ink2 = np.zeros_like(ink); ink2[50:70, 236:246] = 255  # (a letter against an outline: not flat)
        before[ink2 > 0] = 0; after2 = after.copy(); after2[50:70, 236:246] = 200
        got = page.flat_tidy(before, after2, (ink | ink2) > 0)
        self.assertLess(int(255 - got[:, :230].min()), 3)
        self.assertTrue((got[50:70, 236:246] == 200).all())

    def test_letters_on_a_flat_ground_are_filled_at_once_and_on_art_are_not(self):
        # (auto: white balloons filled without Remove with AI, 25-35 s of the server's CPU a page)
        img = np.full((120, 300, 3), 250, np.uint8)
        ink = np.zeros((120, 300), np.uint8); cv2.putText(ink, 'HOLA', (30, 80), cv2.FONT_HERSHEY_DUPLEX, 2, 255, 6)
        img[ink > 0] = 0
        piece, x0, y0 = page.flat_piece(img, ink)
        out = img.copy(); a = piece[..., 3:4] / 255.0
        out[y0:y0 + piece.shape[0], x0:x0 + piece.shape[1]] = (piece[..., :3] * a + out[y0:y0 + piece.shape[0], x0:x0 + piece.shape[1]] * (1 - a)).astype(np.uint8)
        self.assertGreater(int(out.min()), 240)
        art = img.copy(); art[::3, :] = 40  # (lines across: the drawing)
        art[ink > 0] = 0
        self.assertIsNone(page.flat_piece(art, ink))

    def test_a_loose_zone_is_narrowed_to_its_lettering(self):
        img = np.full((200, 300, 3), 150, np.uint8)
        cv2.rectangle(img, (0, 150), (300, 200), (20, 20, 20), -1)  # the drawing running out of the zone
        cv2.putText(img, 'SWISH', (60, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 12)
        cv2.putText(img, 'SWISH', (60, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        zone = np.zeros((200, 300), np.uint8); zone[40:180, 30:270] = 255
        z = page.lettering_zone(img, zone) > 0
        self.assertTrue(z[85, 80])                 # the letters and their rim
        self.assertFalse(z[60:180, 30:270][z[60:180, 30:270]].size > 0.5 * (140 * 240))
        self.assertFalse(z[165, 150])              # not the drawing
        self.assertFalse(z[45, 260])               # not the ground far from the letters

    def test_remove_ai_falls_back_on_an_older_capishot(self):
        class Old:
            def run(self, cmd, **kw):
                if cmd == 'edit.removeAi':
                    raise page.CapiError('edit.removeAi: unknown command `edit.removeAi`')
            run_long = run
        m = np.zeros((50, 50), np.uint8); m[10:20, 10:20] = 255
        self.assertFalse(page.remove_ai_run(Old(), [m]))

        class Broken:
            def run(self, cmd, **kw):
                if cmd == 'edit.removeAi':
                    raise page.CapiError('edit.removeAi: Manga LaMa failed')
            run_long = run
        with self.assertRaises(page.CapiError):
            page.remove_ai_run(Broken(), [m])


class NewDocumentGroups(unittest.TestCase):
    def test_groups_are_made_at_the_top_level_in_stack_order(self):
        # Capishot 0.13 puts a new group into the selected group: a fake that does so
        class Doc:
            def __init__(self):
                self.layers = [{'id': 1, 'name': 'Layer 1', 'kind': 'Pixel'}]; self.sel = 1; self.n = 1

            def find(self, lid, ls=None):
                for l in (self.layers if ls is None else ls):
                    if l['id'] == lid:
                        return l, (self.layers if ls is None else ls)
                    got = self.find(lid, l.get('children') or [])
                    if got:
                        return got
                return None

            def inspect(self):
                return {'layers': self.layers, 'mode': 'RGB', 'depth': 8}

            def run(self, cmd, **kw):
                if cmd == 'layer.select':
                    self.sel = kw['layer']
                elif cmd == 'layer.setProps':
                    self.find(kw['layer'])[0].update(name=kw['name'])
                elif cmd == 'layer.new.group':
                    self.n += 1; g = {'id': self.n, 'name': kw['name'], 'kind': 'Group', 'children': []}
                    cur, where = self.find(self.sel)
                    (cur['children'] if cur['kind'] == 'Group' else where).insert(0 if cur['kind'] == 'Group' else where.index(cur), g)
                    self.sel = self.n
                    return {'layer': self.n}
                elif cmd == 'layer.moveTo':
                    l, where = self.find(kw['layer']); where.remove(l); self.find(kw['target'])[0]['children'].append(l)
                elif cmd == 'layer.new.layerFromBackground':
                    raise page.CapiError('not a background')
                return {}

            def call(self, *a, **k):
                return {}
        d = Doc()
        orig = page.ensure_rgb
        page.ensure_rgb = lambda c, log=print: None
        try:
            src = os.path.join(tempfile.mkdtemp(), 'p.png'); cv2.imwrite(src, np.full((20, 20, 3), 255, np.uint8))
            page.new_document(d, src, lambda *a: None)
        finally:
            page.ensure_rgb = orig
        self.assertEqual([l['name'] for l in d.layers], list(reversed(page.GROUPS)))
        self.assertEqual([l['name'] for l in d.layers[-1]['children']], ['raw'])


class SizeClusters(unittest.TestCase):
    def test_whispers_and_big_balloons_are_evened_apart(self):
        caps = [30, 16, 35, 13, 12, 15, 13]
        groups = [sorted(caps[i] for i in g) for g in page.size_clusters(caps)]
        self.assertEqual(groups, [[12, 13, 13, 15, 16], [30, 35]])
        self.assertEqual(page.size_clusters([]), [])


class Screentone(unittest.TestCase):
    """Lettering erased from a printed tone comes back as that tone, not a smooth grey patch (Hiyoku Renri: Swish)."""

    def tone(self, h=200, w=300, period=5.3, angle=30, grey=None):
        """A printed AM screentone: dots on a grid `period` px at `angle` deg, each as big as the grey (a gradient)."""
        ss = 4
        yy, xx = (np.mgrid[0:h * ss, 0:w * ss] + 0.5) / ss - 0.5
        t = np.radians(angle)
        u, v = (xx * np.cos(t) + yy * np.sin(t)) / period, (-xx * np.sin(t) + yy * np.cos(t)) / period
        s = np.cos(2 * np.pi * u) + np.cos(2 * np.pi * v)
        share = np.clip(0.2 + 0.5 * xx / (w * ss) if grey is None else grey, 0, 1)
        ink = s > np.interp(1 - share, np.linspace(0, 1, len(page._SCREEN)), page._SCREEN)
        g = 255 - 255 * cv2.resize(ink.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    def grid(self, img, m):
        k1, k2 = page.tone_grid(255 - cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), m.astype(np.float32))
        return sorted((1 / np.hypot(*k), np.degrees(np.arctan2(k[0], k[1])) % 90) for k in (k1, k2))

    def lama(self, under, y0, y1, x0, x1):
        """What Manga LaMa gives on a tone: its smooth grey (the tone blurred), a smudge over it."""
        piece = cv2.GaussianBlur(under, (0, 0), 4)[y0:y1, x0:x1]
        return np.dstack([piece, np.full(piece.shape[:2], 255, np.uint8)])

    def land(self, page_, piece, x0, y0):
        out = page_.copy(); out[y0:y0 + piece.shape[0], x0:x0 + piece.shape[1]] = piece[..., :3]
        return out

    def test_the_grid_is_read_on_the_ring(self):
        for period, angle in ((5.3, 30), (4.0, 45), (7.5, 12)):
            img = self.tone(period=period, angle=angle)
            ring = np.ones(img.shape[:2], bool); ring[60:140, 90:210] = False
            (p1, a1), (p2, a2) = self.grid(img, ring)
            self.assertAlmostEqual(p1, period, delta=0.05); self.assertAlmostEqual(p2, period, delta=0.05)
            self.assertAlmostEqual(min(a1, a2), angle % 90, delta=0.6)
        self.assertIsNone(page.tone_grid(np.zeros((200, 300), np.float32) + 100, np.ones((200, 300), np.float32)))

    def test_lamas_grey_on_a_tone_is_screened_again_seamlessly(self):
        under = self.tone()
        page_ = under.copy()
        cv2.putText(page_, 'SWISH', (90, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 12)
        cv2.putText(page_, 'SWISH', (90, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        grey = self.lama(under, 72, 136, 78, 238)
        piece, x0, y0 = page.tone_rescreen(page_, grey, 78, 72)
        self.assertEqual((x0, y0, piece.shape), (78, 72, grey.shape))
        out = self.land(page_, piece, x0, y0)
        hole = np.zeros(out.shape[:2], bool); hole[72:136, 78:238] = True
        # the same grid inside as around it
        for (p, a), (pr, ar) in zip(self.grid(out, hole), self.grid(page_, ~hole)):
            self.assertAlmostEqual(p, pr, delta=0.05); self.assertAlmostEqual(a, ar, delta=0.6)
        # and its dots where the tone's would be (the right phase, the right size): close to the tone under the letters
        o, u = out.astype(np.float32)[..., 0], under.astype(np.float32)[..., 0]
        self.assertGreater(np.corrcoef(o[hole], u[hole])[0, 1], 0.85)
        self.assertLess(abs(o[hole].mean() - u[hole].mean()), 6)
        flat = self.land(page_, grey, 78, 72).astype(np.float32)[..., 0]
        self.assertLess(np.corrcoef(flat[hole], u[hole])[0, 1], 0.5)  # (LaMa's grey alone: no dots)

    def test_a_line_lama_drew_stays(self):
        under = self.tone()
        grey = self.lama(under, 60, 140, 90, 210)
        grey[38:42, 10:110, :3] = 0  # a line it drew across
        piece, _, _ = page.tone_rescreen(under, grey, 90, 60)
        self.assertTrue((piece[38:42, 20:100] == grey[38:42, 20:100]).all())
        self.assertFalse((piece[5:25, 20:100] == grey[5:25, 20:100]).all())

    def test_outlined_white_letters_on_tone_are_found_whole(self):
        # (Hiyoku p027 "Tap": white letters outlined in black over a dark tone; the mask took the tone and the
        # outlines, 3956 px of tone and almost none of the letters)
        img = np.full((200, 300, 3), 110, np.uint8)
        for y in range(1, 200, 4):
            for x in range(1 + (y // 4 % 2) * 2, 300, 4):
                cv2.circle(img, (x, y), 1, (40, 40, 40), -1)
        letters = np.zeros((200, 300), np.uint8)
        cv2.putText(letters, 'Tap', (70, 130), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 1, 8)
        outline = cv2.dilate(letters, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        img[outline > 0] = 0
        img[letters > 0] = 255
        zone = np.zeros((200, 300), np.uint8); zone[60:150, 50:260] = 1
        m = page.lettering_mask(img, zone, 1)
        self.assertGreater(m[letters > 0].mean(), 0.97)  # the fill
        self.assertGreater(m[(outline > 0) & (letters == 0)].mean(), 0.95)  # the outline with it
        far = cv2.dilate(outline, np.ones((15, 15), np.uint8)) == 0
        self.assertLess(m[far & (zone > 0)].mean(), 0.02)  # not the tone around
        # dark letters in a white balloon keep their usual mask (their round counters are no outlined letters)
        bal = np.full((200, 300, 3), 255, np.uint8)
        cv2.putText(bal, 'OBOD', (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 9)
        self.assertIsNone(page.hints.outlined_light(cv2.cvtColor(bal, cv2.COLOR_BGR2GRAY), zone > 0))

    def test_paper_flat_grey_and_lines_are_left_to_the_inpainter(self):
        hatch = np.full((200, 300, 3), 255, np.uint8); hatch[:, ::6] = 0  # (lines in one direction: no dots)
        noise = np.random.default_rng(1).integers(0, 255, (200, 300, 3)).astype(np.uint8)
        for page_ in (np.full((200, 300, 3), 255, np.uint8), np.full((200, 300, 3), 150, np.uint8), hatch, noise):
            piece = np.full((40, 100, 4), 200, np.uint8)
            got = page.tone_rescreen(page_, piece, 100, 80)
            self.assertIs(got[0], piece)


class ServedStyle(unittest.TestCase):
    def setUp(self):
        self._old = page._SERVED
        page._SERVED = [('CC Wild Words Int', 'Bold Italic', 'fonts/a.ttf'), ('CC Wild Words Int', 'Italic', 'fonts/b.ttf'), ('Roboto', 'Bold', 'fonts/c.ttf'), ('Roboto', 'Regular', 'fonts/d.ttf')]

    def tearDown(self):
        page._SERVED = self._old

    def test_a_family_without_regular_gets_a_face_it_has(self):
        self.assertEqual(page.served_style('CC Wild Words Int'), 'Italic')
        self.assertEqual(page.served_style('CC Wild Words Int', 'italic'), 'Italic')

    def test_regular_first_and_unknown_families(self):
        self.assertEqual(page.served_style('Roboto'), 'Regular')
        self.assertEqual(page.served_style('Roboto', 'Bold'), 'Bold')
        self.assertIsNone(page.served_style('Not Served'))

    def test_the_face_nearest_regular(self):
        page._SERVED = [('Mega', 'Bold Italic', 'fonts/a.ttf'), ('Mega', 'Heavy', 'fonts/b.ttf'), ('Mega', 'Bold', 'fonts/c.ttf')]
        self.assertEqual(page.served_style('Mega'), 'Bold')

    def test_families_read_first_leave_the_faces_whole(self):
        # (a tree read first filled the cache with a set of families: every font change after it failed)
        page._SERVED = None
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, 'fuentes'))
        open(os.path.join(d, 'fuentes', 'manifest.txt'), 'w', encoding='utf-8').write('Komika Hand|Bold Italic|fonts/KOMIKHBI.ttf\nOther||x/o.ttf\n')
        with mock.patch.dict(os.environ, {'MANGAS_DIR': d}):
            self.assertEqual(page.served_families(), {'Komika Hand'})
            self.assertEqual(page.served_style('Komika Hand'), 'Bold Italic')
            self.assertEqual(page.served_style('Other'), 'Regular')

    def test_a_family_and_face_with_a_files_extension_is_that_face(self):
        # (QP3's dn p001: detect's hint {"family": "SecretOrigins Condensed BB", "face": "Italic"} sent as one file name)
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, 'fuentes'))
        open(os.path.join(d, 'fuentes', 'manifest.txt'), 'w', encoding='utf-8').write('SecretOrigins Condensed BB|Italic|x/SecOrCondBB_Ital.ttf\n')
        with mock.patch.dict(os.environ, {'MANGAS_DIR': d}):
            for n in ('SecretOrigins Condensed BB Italic.ttf', 'SecretOrigins Condensed BB Italic', 'SecretOrigins-Condensed-BB-Italic.otf', 'SecOrCondBB_Ital.ttf'):
                self.assertEqual(page.library_face(n), ('SecretOrigins Condensed BB', 'Italic'), n)


class Recenter(unittest.TestCase):
    def test_the_original_middle_leaves_specks_out(self):
        letters = [100, 100, 200, 100, 200, 160, 100, 160]
        speck = [400, 400, 402, 400, 402, 402, 400, 402]
        self.assertEqual(page.original_centre([letters, speck]), (150.0, 130.0))
        self.assertIsNone(page.original_centre([]))

    def test_the_move_onto_the_original(self):
        self.assertEqual(page.centre_offset([60, 120, 160, 200], (150, 130)), (40.0, -30.0))
        self.assertIsNone(page.centre_offset([95, 95, 205, 165], (150, 130)))



class PartialSfx(unittest.TestCase):
    def test_a_half_hidden_word_beside_a_sound_effect_is_proposed(self):
        # (Hiyoku p027: "Tap Tap Ta", the third half behind a wall, read by nobody)
        img = np.full((400, 900, 3), 150, np.uint8)
        for y in range(1, 400, 4):
            for x in range(1 + (y // 4 % 2) * 2, 900, 4):
                cv2.circle(img, (x, y), 1, (60, 60, 60), -1)
        m = np.zeros((400, 900), np.uint8)
        cv2.putText(m, 'Tap', (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 3.0, 1, 10)
        cv2.putText(m, 'Ta', (480, 300), cv2.FONT_HERSHEY_SIMPLEX, 3.0, 1, 10)
        cv2.ellipse(m, (330, 300), (8, 40), 20, 0, 360, 1, -1)  # (an ear drawn alike: thin)
        for k, v in ((cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))), 0), (m, 255)):
            img[k > 0] = v
        img[:, 560:620] = 30  # (the wall over the a)
        tap = [50, 40, 260, 150]
        items = [{'kind': 'on_art', 'text_box': tap, 'sfx': True, 'hint': page.hints.typography(img, tap, False)}]
        self.assertEqual((items[0]['hint']['color'], items[0]['hint']['stroke']['color']), ('#ffffff', '#000000'))
        got = page.partial_sfx(img, items)
        self.assertEqual(len(got), 1)
        b = got[0]['text_box']
        self.assertTrue(b[0] <= 485 and b[2] >= 535 and b[1] <= 240 and b[3] >= 295, b)  # (its T at least)
        self.assertEqual((got[0]['text'], got[0]['sfx'], got[0]['partial']), (page.UNREAD, True, True))
        # (no sound effect of that style: nothing proposed)
        self.assertEqual(page.partial_sfx(img, [dict(items[0], sfx=False)]), [])


class Detect(unittest.TestCase):
    """detect_page with the layout model stubbed (the model never runs in tests): merged items, the reading order,
    hints, the reject list."""
    def setUp(self):
        self.p = 'detectwork'
        d = os.path.join(TMP, self.p, 'raw', 'c1'); os.makedirs(d, exist_ok=True)
        img = np.full((1000, 800, 3), 255, np.uint8)
        cv2.rectangle(img, (10, 10), (790, 990), (0, 0, 0), 4)
        img[14:987, 14:787] = (150, 150, 150)                                     # a grey panel
        cv2.ellipse(img, (600, 200), (150, 90), 0, 0, 360, (255, 255, 255), -1)   # a white balloon, right
        cv2.ellipse(img, (600, 200), (150, 90), 0, 0, 360, (0, 0, 0), 3)
        cv2.putText(img, 'HELLO', (500, 215), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 4)
        cv2.ellipse(img, (200, 500), (130, 80), 0, 0, 360, (140, 180, 220), -1)  # a tinted balloon, left, lower
        cv2.putText(img, 'HEY', (150, 515), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 4)
        cv2.imwrite(os.path.join(d, 'p1.png'), img)
        self.dets = [{'label': 'bubble', 'box': [447, 107, 753, 293], 'score': 0.95}, {'label': 'text_bubble', 'box': [495, 180, 640, 225], 'score': 0.9},
                     {'label': 'bubble', 'box': [68, 418, 332, 582], 'score': 0.9}, {'label': 'text_bubble', 'box': [145, 480, 250, 525], 'score': 0.88}]
        self.old = page.layout.detections
        page.layout.detections = lambda img, log=print: self.dets

    def tearDown(self):
        page.layout.detections = self.old
        shutil.rmtree(os.path.join(TMP, self.p), ignore_errors=True)

    def test_items_both_sources_saw_and_the_models_own_in_order(self):
        r = page.detect_page(self.p, 'c1', 'p1', log=lambda *a: None)
        self.assertEqual((r['model'], r['direction']), ('ok', 'rtl'))
        got = [(it['n'], it['kind'], it['seen_by'], it['sure']) for it in r['items']]
        # the white balloon both saw (top right, read first), the tinted one only the model saw
        self.assertEqual(got, [(1, 'balloon', 'both', True), (2, 'balloon', 'model', True)])
        self.assertEqual(r['items'][0]['balloon_box'], [447, 107, 753, 293])
        self.assertEqual(r['items'][0]['hint']['color'], '#000000')
        self.assertIsNone(r['items'][0]['panel'])  # (one panel as big as the page is no panel)
        # (the balloon box from the cache, for bubble_clean and find_balloon; the model is not run again)
        page.layout.detections = None
        self.assertEqual(page.detect_balloon_at(self.p, 'c1', 'p1', 600, 200), [447, 107, 753, 293])
        self.assertIsNone(page.detect_balloon_at(self.p, 'c1', 'p1', 600, 800))

    def test_reject_is_kept_for_everyone_and_taken_back(self):
        r = page.detect_reject(self.p, 'c1', 'p1', reject=[2], by='agente-1', log=lambda *a: None)
        self.assertEqual([it['seen_by'] for it in r['items']], ['both'])
        # (the item keeps its number: 2, not the 1 of its place in the list of marks)
        self.assertEqual([(x['n'], x['by'], x['box']) for x in r['rejected']], [(2, 'agente-1', [68, 418, 332, 582])])
        self.assertIn('unreject', r['note'])
        # another reader of the page, after the cache is made again
        os.remove(page.detect_path(self.p, 'c1', 'p1'))
        self.assertEqual(len(page.detect_page(self.p, 'c1', 'p1', log=lambda *a: None)['items']), 1)
        with self.assertRaises(ValueError):
            page.detect_reject(self.p, 'c1', 'p1', reject=[7], log=lambda *a: None)
        with self.assertRaises(ValueError):
            page.detect_reject(self.p, 'c1', 'p1', unreject=[1], log=lambda *a: None)  # (1 is not rejected)
        r = page.detect_reject(self.p, 'c1', 'p1', unreject=[2], log=lambda *a: None)
        self.assertEqual(([it['n'] for it in r['items']], r['rejected']), ([1, 2], []))
        self.assertNotIn('note', r)

    def test_the_numbers_stay_when_the_first_item_is_rejected(self):
        r = page.detect_reject(self.p, 'c1', 'p1', reject=[1], log=lambda *a: None)
        self.assertEqual(([it['n'] for it in r['items']], [x['n'] for x in r['rejected']]), ([2], [1]))
        r = page.detect_reject(self.p, 'c1', 'p1', reject=[2], log=lambda *a: None)
        self.assertEqual((r['items'], [x['n'] for x in r['rejected']]), ([], [1, 2]))

    def test_a_text_named_for_another_item_is_that_items(self):
        # (qual6: Fire Punch p010's balloon, its box the panel's, took the sound's text under it)
        g = {'lang_es': {'children': [{'name': 'fragment_2_1', 'kind': 'Type', 'bounds': [150, 480, 100, 40]}]}}
        one = page.detect_page(self.p, 'c1', 'p1', log=lambda *a: None, groups=g)['items'][0]
        # (its box over the other's, as detect gave p010's)
        wide = lambda its, p: ([dict(it, box=[40, 90, 760, 600]) if it['text_box'] == one['text_box'] else it for it in its], [])
        with mock.patch.object(page, 'drop_giants', wide):
            r = page.detect_page(self.p, 'c1', 'p1', log=lambda *a: None, groups=g)
        self.assertEqual([(it['n'], it['texts']) for it in r['items']], [(1, {}), (2, {'es': ['fragment_2_1']})])

    def test_without_the_model_the_code_alone(self):
        page.layout.detections = lambda img, log=print: None
        r = page.detect_page(self.p, 'c1', 'p1', log=lambda *a: None)
        self.assertEqual(r['model'], 'off')
        self.assertEqual([(it['seen_by'], it['score']) for it in r['items']], [('code', None)])


class BalloonBox(unittest.TestCase):
    """find_balloon inside the layout model's balloon box (P4: a white panel or a screen is not the balloon)."""
    def test_an_ellipse_fits_the_models_box_or_not(self):
        self.assertTrue(page.ellipse_fits_box([200, 200, 100, 60, 0], [95, 135, 305, 265]))
        self.assertFalse(page.ellipse_fits_box([200, 200, 300, 200, 0], [95, 135, 305, 265]))   # far beyond it
        self.assertFalse(page.ellipse_fits_box([200, 200, 20, 15, 0], [95, 135, 305, 265]))     # a letter's ring
        self.assertTrue(page.ellipse_fits_box([200, 200, 300, 200, 0], None))

    def test_the_balloon_not_the_ring_drawn_around_it(self):
        img = np.full((800, 800, 3), 255, np.uint8)
        cv2.ellipse(img, (400, 400), (330, 300), 0, 0, 360, (0, 0, 0), 6)   # a big ring of the drawing
        cv2.ellipse(img, (400, 400), (120, 70), 0, 0, 360, (0, 0, 0), 2, cv2.LINE_AA)  # the balloon, a thin line
        cv2.putText(img, 'HI', (370, 415), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        got = page.find_balloon(img, 400, 400, [275, 325, 525, 475])
        r = sorted(got['ellipse'][2:4])
        self.assertTrue(abs(r[0] - 70) <= 8 and abs(r[1] - 120) <= 8, got['ellipse'])
        self.assertNotIn('note', got)

    def test_no_outline_in_the_box_gives_the_boxs_ellipse(self):
        img = np.full((600, 600, 3), 255, np.uint8)   # a white panel, the text on it, no balloon line
        cv2.putText(img, 'HI', (270, 315), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        got = page.find_balloon(img, 300, 300, [200, 250, 400, 350])
        self.assertEqual(got['ellipse'], [300, 300, 100, 50, 0.0])
        self.assertIn('layout model', got['note'])

def window_wall(h=360, w=420, px=18, py=26):
    """A wall of windows: white, a dark window every px across and py down (some dotted)."""
    img = np.full((h, w, 3), 235, np.uint8)
    for y in range(8, h, py):
        for i, x in enumerate(range(5, w, px)):
            cv2.rectangle(img, (x, y), (x + px - 7, y + py - 12), (30, 30, 30), -1)
            if (i + y // py) % 3 == 0:
                img[y:y + py - 11:3, x:x + px - 6:3] = 235
    return img


class PatternFill(unittest.TestCase):
    def test_grid_filled_like_it_was(self):
        img = window_wall()
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.putText(mask, 'TEXT', (60, 220), cv2.FONT_HERSHEY_SIMPLEX, 3.2, 255, 26)
        hole = img.copy(); hole[mask > 0] = 255
        out, done = page.pattern_fill(hole, mask)
        # (a copy of the same windows a period over: what no copy passes for sure is Manga LaMa's)
        self.assertGreater(done.sum(), 0.5 * (mask > 0).sum())
        err = np.abs(out.astype(np.float32) - img)[done].mean()
        self.assertLess(err, 8, err)

    def two_buildings(self, left_dotted=False):
        """Two facades with the same windows, a drawn line between them; the right one has a black roof band."""
        img = window_wall(420, 480)
        if left_dotted:
            for y in range(8, 420, 26):
                for x in range(5, 240, 18):
                    img[y:y + 15, x:x + 11] = 235
                    img[y:y + 15:3, x:x + 11:3] = 30
        img[:, 238:242] = 20  # the building's side
        img[150:180, 242:] = 15  # the right one's roof band
        return img

    def test_roof_band_stays_on_its_building(self):
        img = self.two_buildings()
        mask = np.zeros(img.shape[:2], np.uint8); cv2.rectangle(mask, (120, 140), (360, 190), 255, -1)
        hole = img.copy(); hole[mask > 0] = 255
        out, done = page.pattern_fill(hole, mask)
        left = done.copy(); left[:, 236:] = False
        g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        # (no run of black band across the left facade: its rows stay windows on a light wall)
        if left.any():
            self.assertLess((g[left] < 60).mean(), 0.6)
            band_rows = [(g[y, 120:236][left[y, 120:236]] < 60).mean() for y in range(150, 180) if left[y, 120:236].sum() > 40]
            self.assertFalse(any(v > 0.9 for v in band_rows), band_rows)

    def test_dotted_windows_stay_dotted(self):
        img = self.two_buildings(left_dotted=True)
        mask = np.zeros(img.shape[:2], np.uint8); cv2.rectangle(mask, (90, 260), (380, 330), 255, -1)
        hole = img.copy(); hole[mask > 0] = 255
        out, done = page.pattern_fill(hole, mask)
        g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        left = done.copy(); left[:, 236:] = False
        if left.sum() > 200:
            dark = (g < 90) & left
            solid = cv2.erode(dark.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            self.assertLess(solid.sum(), 0.2 * max(1, dark.sum()))

    def test_ground_segments_carry_a_line_through_the_mask(self):
        img = np.full((300, 300), 235, np.uint8)
        img[:, 148:151] = 20
        m = np.zeros(img.shape, bool); m[100:200, 80:220] = True
        lab = page.ground_segments(img, m)
        self.assertNotEqual(lab[150, 120], lab[150, 180])  # (the line goes on behind the mask)
        self.assertEqual(lab[150, 120], lab[20, 20])

    def test_ground_segments_skip_a_screen_tone(self):
        img = np.full((300, 300), 235, np.uint8)
        img[::4, ::4] = 30; img[2::4, 2::4] = 30
        lab = page.ground_segments(img, np.zeros(img.shape, bool))
        self.assertLess((lab == 0).mean(), 0.01)

    def test_ground_period(self):
        g = cv2.cvtColor(window_wall(), cv2.COLOR_BGR2GRAY).astype(np.float32)
        k = np.ones(g.shape, bool)
        self.assertEqual(page.ground_period(g, k, 1, 10, 64)[0], 18)
        self.assertEqual(page.ground_period(g, k, 0, 10, 64)[0], 26)

    def test_nothing_on_a_ground_that_repeats_nothing(self):
        rng = np.random.default_rng(3)
        img = cv2.GaussianBlur(rng.integers(0, 255, (300, 300, 3)).astype(np.uint8), (0, 0), 2.5)
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
        mask = np.zeros(img.shape[:2], np.uint8); cv2.circle(mask, (150, 150), 50, 255, -1)
        _, done = page.pattern_fill(img, mask)
        self.assertLess(done.sum(), 0.1 * (mask > 0).sum())

    def test_flat_ground_repeats_nothing(self):
        img = np.full((200, 200, 3), 240, np.uint8)
        mask = np.zeros(img.shape[:2], np.uint8); cv2.rectangle(mask, (60, 60), (140, 140), 255, -1)
        _, done = page.pattern_fill(img, mask)
        self.assertFalse(done.any())


class RetouchJoins(unittest.TestCase):
    def test_a_sitting_is_one_layer_and_a_page_has_few(self):
        k = lambda *names: [{'name': n} for n in names]  # noqa: E731
        now = 10_000_000
        self.assertIsNone(page.retouch_joins([], now))
        self.assertIsNone(page.retouch_joins(k('fragment_1_1'), now), 'only onto a retouch')
        # recent: joins, and says how many saves it holds
        self.assertEqual(page.retouch_joins(k(f'retoque_{now - 1000}', 'fragment_1_1'), now)[1], 1)
        self.assertEqual(page.retouch_joins(k(f'retoque_{now - 1000}_4', 'fragment_1_1'), now)[1], 4)
        # an old one stands alone, until there are too many
        old = now - page.BURST_GAP * 1000 - 1
        self.assertIsNone(page.retouch_joins(k(f'retoque_{old}', 'retoque_5'), now))
        # a generated square (Relleno generativo) stays a layer of its own, whatever comes after it
        self.assertIsNone(page.retouch_joins(k(f'retoque_{now - 1000}_1_gen', 'retoque_5'), now))
        many = [f'retoque_{old - i}' for i in range(page.RETOQUES_MAX)]
        self.assertEqual(page.retouch_joins(k(*many), now)[1], 1)


class CleanUploadTest(unittest.TestCase):
    def test_each_retouch_its_own_files_only_from_the_pages_upload_folder(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(page, 'proj_dir', lambda p: d):
                up = os.path.join(d, '.capikoma', 'work', 'upload', 'c1')
                self.assertTrue(page.clean_upload_ok('w', 'c1', 'p001', os.path.join(up, 'p001-17-3-clean.png'), 'clean.png'))
                self.assertTrue(page.clean_upload_ok('w', 'c1', 'p001', os.path.join(up, 'p001-17-3-before.png'), 'before.png'))
                self.assertFalse(page.clean_upload_ok('w', 'c1', 'p001', os.path.join(up, 'p002-17-3-clean.png'), 'clean.png'))
                self.assertFalse(page.clean_upload_ok('w', 'c1', 'p001', os.path.join(d, 'p001-17-3-clean.png'), 'clean.png'))
                self.assertFalse(page.clean_upload_ok('w', 'c1', 'p001', os.path.join(up, 'p001-17-3-before.png'), 'clean.png'))


class FlatEnough(unittest.TestCase):
    def test_a_soft_tone_is_no_flat_ground(self):
        y, x = np.mgrid[:200, :200]
        soft = np.clip(200 + 10 * np.sign(np.sin(x / 2.0) * np.sin(y / 2.0)), 0, 255).astype(np.uint8)
        m = np.zeros((200, 200), np.uint8); m[70:130, 70:130] = 255
        flat = np.full((200, 200, 3), 240, np.uint8)
        self.assertTrue(page.flat_enough(flat, m))
        self.assertFalse(page.flat_enough(cv2.cvtColor(soft, cv2.COLOR_GRAY2BGR), m), 'its spread passes, its detail does not')


class SeeThroughLanding(unittest.TestCase):
    def test_only_the_letters_take_manga_lamas_pixels(self):
        import flow
        m = np.zeros((300, 300), np.uint8); m[100:112, 60:240] = 255; m[140:152, 60:240] = 255
        hole, land = flow.see_through_hole(m, None)
        self.assertEqual(hole[125, 150], 255, 'between its lines: in the hole')
        self.assertEqual(land[126, 150], 0, 'and not landed: the raw stays there')
        self.assertEqual(land[106, 150], 255)
        k = np.zeros((300, 300), np.uint8); k[:, 150] = 1
        hole, land = flow.see_through_hole(m, k)
        self.assertEqual(land[106, 150], 0, 'the outline stays the raw\'s')
        self.assertEqual(hole[106, 150], 255, 'in the hole all the same: cut there, the letters across it stay and Manga LaMa copies them')

class SeamMatched(unittest.TestCase):
    """A see-through result joined to the page: no line along its edge, no step, what lands alone moved."""

    def setUp(self):
        self.land = np.zeros((120, 160), bool)
        self.land[40:80, 40:120] = True
        self.under = np.full((120, 160, 3), 200, np.uint8)

    def test_a_dark_line_at_the_edge_and_a_step_go(self):
        im = np.full((120, 160, 3), 206, np.float32)
        edge = self.land & ~(cv2.erode(self.land.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        im[edge] = 170
        out = page.seam_matched(im, self.under, self.land)
        self.assertLess(np.abs(out[self.land] - 200).max(), 2.5)
        self.assertTrue((out[~self.land] == im[~self.land]).all())

    def test_a_line_of_the_drawing_is_no_step(self):
        # (a dark line crosses the edge: what it reads there doesn't darken the rest)
        self.under[:, 80:83] = 40
        im = np.full((120, 160, 3), 200, np.float32)
        im[:, 80:83] = 40
        out = page.seam_matched(im, self.under, self.land)
        self.assertLess(np.abs(out[60, 50] - 200).max(), 1.5)
        self.assertLess(out[60, 81].max(), 60)

    def test_nothing_to_land(self):
        im = np.full((120, 160, 3), 206, np.float32)
        self.assertIs(page.seam_matched(im, self.under, np.zeros((120, 160), bool)), im)


class TextFxTest(unittest.TestCase):
    """A text's gradient and shadow: what an op says, what Capishot gets, what's read back."""
    G = {'kind': 'radial', 'angle': 30, 'stops': [[1, '#0000ff'], [0, '#ff0000'], [0.5, '#ffff00']]}
    S = {'color': '#cc0000', 'opacity': 80, 'angle': 135, 'distance': 12, 'blur': 0, 'spread': 0}

    def test_effects_read_back_as_they_were_said(self):
        g = page.gradient_effect(self.G)
        body = g['fx']['GradientOverlay']['gradient']
        self.assertEqual([st[0] for st in body['stops']], [0, 0.5, 1], 'in order')
        self.assertEqual(body['style'], 'Radial')
        self.assertEqual(page.shadow_effect(self.S)['params']['source'], 'fill+stroke', 'cast by the letters and their outline')
        self.assertEqual(page.shadow_effect(self.S)['params']['size'], 0, 'blur 0 is a hard edge')
        said = page.fx_said([{'fx': g['fx']}, {'fx': {'DropShadow': {'common': {'opacity': 0.8}, 'color': {'c': [0.8, 0, 0, 0]}, 'angle': 135, 'distance': 12, 'size': 0, 'spread': 0}}}])
        self.assertEqual(said['gradient']['stops'], [[0, '#ff0000'], [0.5, '#ffff00'], [1, '#0000ff']])
        self.assertEqual(said['shadow'], {'color': '#cc0000', 'opacity': 80.0, 'angle': 135, 'distance': 12, 'blur': 0, 'spread': 0.0})

    def test_a_tag_says_what_a_text_still_follows(self):
        items = {'effects': {'items': [{'id': 'gradientOverlay', 'fx': page.gradient_effect(self.G)['fx']}]}}
        self.assertTrue(page.fx_follows(items, 'gradient', self.G))
        self.assertFalse(page.fx_follows(items, 'gradient', dict(self.G, angle=31)))
        self.assertFalse(page.fx_follows(items, 'gradient', None), 'the tag said none: this one is its own')
        self.assertTrue(page.fx_follows({}, 'gradient', None))
        self.assertFalse(page.fx_follows({}, 'shadow', self.S))

    def test_a_copy_at_another_size_takes_its_shadow_in_its_px(self):
        op = {'layer': 'lang_es/fragment_1_1', 'kind': 'style', 'size': [100, 100], 'data': {'shadow': self.S}}
        got = page.live_op_at_size(op, 200, 200)
        self.assertEqual((got['data']['shadow']['distance'], got['data']['shadow']['blur'], got['data']['shadow']['angle']), (24, 0, 135))


if __name__ == '__main__':
    unittest.main()


class OcrSnap(unittest.TestCase):
    def test_blocks_take_their_lines_and_missed_lines_become_blocks(self):
        L = lambda x0, y0, x1, y1, t='WORD': {'box': [x0, y0, x1, y1], 'text': t, 'conf': 0.99}
        blocks = [{'box': [90, 120, 220, 200], 'source': 'HELLO THERE'}, {'box': [500, 500, 600, 560], 'source': 'ART'}]
        lines = [L(100, 100, 200, 140, 'HELLO'), L(100, 145, 210, 185, 'THERE'), L(800, 100, 900, 140, 'MISSED'), L(800, 145, 900, 185, 'TOO')]
        page.snap_to_lines(blocks, lines, log=lambda *_: None)
        self.assertEqual(blocks[0]['box'], [100, 100, 210, 185], 'the box of its lines, not the loose AI box')
        self.assertEqual(len(blocks[0]['lines']), 2)
        self.assertNotIn('lines', blocks[1], 'a block with no lines keeps its box')
        self.assertEqual(blocks[2]['source'], 'MISSED TOO')
        self.assertTrue(blocks[2]['ocr_only'])
        self.assertEqual(len(blocks), 3)

    def test_a_line_the_ocr_could_not_read_is_taken_from_the_ai_box(self):
        L = lambda x0, y0, x1, y1, t: {'box': [x0, y0, x1, y1], 'text': t, 'conf': 0.99}
        blocks = [{'box': [300, 20, 420, 205], 'source': 'HYA\nHAHA\nHAHA\nHAA!'}, {'box': [0, 300, 100, 400], 'source': 'HI THERE'}]
        lines = [L(310, 24, 400, 64, 'HYA'), L(310, 62, 415, 101, 'HAHA'), L(312, 99, 416, 136, 'HAHA'),
                 L(5, 310, 95, 340, 'HI'), L(5, 345, 95, 380, 'THERE')]
        page.snap_to_lines(blocks, lines, log=lambda *_: None)
        self.assertEqual(len(blocks[0]['lines']), 4, 'the unread HAA! below')
        self.assertEqual(blocks[0]['box'][3], 136 + int(39 * 1.6), 'a line and a half below, inside the AI box')
        self.assertEqual(len(blocks[1]['lines']), 2, 'all of it read: nothing added')

    def test_an_unread_last_line_is_looked_for_below_even_with_a_tight_ai_box(self):
        L = lambda x0, y0, x1, y1, t: {'box': [x0, y0, x1, y1], 'text': t, 'conf': 0.99}
        blocks = [{'box': [32, 910, 123, 966], 'source': 'STOP IT! JUST SHUT UP, YOU THIEF!'}]
        lines = [L(32, 910, 123, 929, 'STOP IT!'), L(32, 929, 123, 948, 'JUSTSHUT'), L(43, 945, 110, 966, 'UP, YOU')]
        page.snap_to_lines(blocks, lines, log=lambda *_: None)
        self.assertEqual(len(blocks[0]['lines']), 4)
        self.assertGreater(blocks[0]['box'][3], 966, 'a line below the last one read')

    def test_unread_lines_between_two_read_ones_are_taken(self):
        L = lambda x0, y0, x1, y1, t: {'box': [x0, y0, x1, y1], 'text': t, 'conf': 0.99}
        blocks = [{'box': [305, 550, 364, 632], 'source': 'I CAN TELL BY THE TRACKS...'}]
        page.snap_to_lines(blocks, [L(312, 550, 358, 567, 'ICAN'), L(305, 600, 364, 617, 'TRACKS')], log=lambda *_: None)
        self.assertIn([305, 567, 364, 600], blocks[0]['lines'], 'the gap between the lines read')

    def test_balloons_a_sign_block_swallowed_come_out_as_their_own_blocks(self):
        L = lambda x0, y0, x1, y1, t, c=0.97: {'box': [x0, y0, x1, y1], 'text': t, 'conf': c}
        blocks = [{'box': [10, 220, 794, 527], 'source': 'ASTON MACHAN HERE'}]
        lines = [L(317, 220, 415, 264, 'AS I'), L(10, 258, 470, 391, 'ASTONTSO.', .85), L(265, 266, 461, 307, "'HONOHI", .59),
                 L(610, 263, 729, 305, '.YEAH.'), L(462, 312, 794, 432, 'ACHAN'), L(265, 353, 458, 390, 'No GooD.', .83), L(258, 400, 542, 527, 'HERE')]
        page.snap_to_lines(blocks, lines, log=lambda *_: None)
        self.assertEqual(len(blocks[0]['lines']), 3, 'ASTON, ACHAN, HERE stay with the sign')
        extra = sorted(b['source'] for b in blocks[1:])
        self.assertTrue(any('YEAH' in t for t in extra) and any('GooD' in t for t in extra), extra)
        self.assertTrue(all(b.get('ocr_only') for b in blocks[1:]))

    def test_a_garbled_line_of_the_block_itself_stays(self):
        L = lambda x0, y0, x1, y1, t: {'box': [x0, y0, x1, y1], 'text': t, 'conf': 0.9}
        blocks = [{'box': [22, 119, 126, 190], 'source': "YOU'D BE DEAD NOW!"}]
        page.snap_to_lines(blocks, [L(38, 119, 111, 146, "yOU'D"), L(22, 141, 126, 167, 'BE DEAD'), L(44, 164, 106, 190, 'IMON')], log=lambda *_: None)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(len(blocks[0]['lines']), 3)

    def test_a_misread_word_of_the_block_is_not_split_out(self):
        L = lambda x0, y0, x1, y1, t: {'box': [x0, y0, x1, y1], 'text': t, 'conf': 0.9}
        blocks = [{'box': [77, 82, 190, 194], 'source': "THIS GUY WAS ALONE, AND HE'S NOT AN 'ENEMY'."}]
        lines = [L(110, 82, 162, 107, 'SIHI'), L(85, 105, 180, 128, 'GUYWAS'), L(80, 128, 185, 150, 'ALONE, AND'),
                 L(85, 150, 180, 172, "HE'SNOT"), L(85, 172, 185, 194, "AN'ENEMY'.")]
        page.snap_to_lines(blocks, lines, log=lambda *_: None)
        self.assertEqual(len(blocks), 1)

    def test_unread_first_and_last_lines_are_both_taken(self):
        L = lambda x0, y0, x1, y1, t: {'box': [x0, y0, x1, y1], 'text': t, 'conf': 0.9}
        blocks = [{'box': [32, 910, 123, 966], 'source': 'STOP IT! JUST SHUT UP, YOU THIEF!'}]
        page.snap_to_lines(blocks, [L(32, 929, 123, 948, 'JUSTSHUT'), L(43, 945, 110, 966, 'UP,YOu')], log=lambda *_: None)
        self.assertLess(blocks[0]['box'][1], 929, 'a line above')
        self.assertGreater(blocks[0]['box'][3], 966, 'and one below')

    def test_a_region_smaller_than_the_text_is_not_its_balloon(self):
        self.assertTrue(page.region_holds(300, 400, 280, 380))
        self.assertTrue(page.region_holds(250, 400, 300, 380), 'a text overflowing its balloon a little')
        self.assertFalse(page.region_holds(80, 400, 300, 380), 'a light patch between the lines of a translucent box')


class PassingLines(unittest.TestCase):
    def test_a_panel_border_beside_a_text_is_kept_but_its_letters_are_not(self):
        g = np.full((400, 400), 250, np.uint8)
        g[:, 300:304] = 0                                  # the panel border, the page's height
        cv2.putText(g, 'GUN!', (180, 210), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 4)
        m = page.passing_lines(g, [175, 175, 298, 215], 1)
        self.assertTrue(m[150:250, 300:304].all(), 'the border beside the text is kept')
        self.assertEqual(int(m[180:212, 180:290].sum()), 0, 'the letters are not')


class HarmonicFill(unittest.TestCase):
    def test_a_gradient_goes_on_through_the_hole(self):
        ramp = np.tile(np.linspace(40, 220, 400).astype(np.uint8)[None, :, None], (300, 1, 3))
        mask = np.zeros((300, 400), np.uint8); mask[80:220, 120:300] = 255
        out = page.harmonic_fill(ramp, mask)
        self.assertLess(float(np.abs(out.astype(int) - ramp.astype(int))[mask > 0].max()), 4, 'the ramp, not a flat patch')
        self.assertTrue((out[mask == 0] == ramp[mask == 0]).all())


class QuickFill(unittest.TestCase):
    def test_a_gradient_stays_smooth_enough_to_flood_across(self):
        ramp = np.tile(np.linspace(150, 230, 400).astype(np.uint8)[:, None, None], (1, 300, 3))
        img = ramp.copy(); cv2.putText(img, 'NUNCA', (40, 220), cv2.FONT_HERSHEY_SIMPLEX, 2, (20, 20, 200), 8)
        zone = cv2.dilate((np.abs(img.astype(int) - ramp.astype(int)).max(2) > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        out = page.quick_fill(img, zone)
        m = np.zeros((402, 302), np.uint8)
        cv2.floodFill(out, m, (150, 50), 0, (6, 6, 6), (6, 6, 6), cv2.FLOODFILL_MASK_ONLY | (255 << 8) | 8)
        self.assertGreater((m[1:-1, 1:-1] > 0).mean(), 0.9, 'the flood crosses the filled letters')


class UnreadBalloons(unittest.TestCase):
    def test_a_balloon_with_a_word_no_block_covers_is_found(self):
        img = np.full((400, 400, 3), 40, np.uint8)
        cv2.ellipse(img, (100, 100), (40, 22), 0, 0, 360, (255, 255, 255), -1)
        cv2.putText(img, 'HAH', (78, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 160), 2)
        cv2.ellipse(img, (300, 300), (40, 22), 0, 0, 360, (255, 255, 255), -1)
        cv2.putText(img, 'HAH', (278, 308), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 160), 2)
        found = page.unread_balloons(img, [[275, 290, 330, 312]])
        self.assertEqual(len(found), 1)
        self.assertLess(abs((found[0][0] + found[0][2]) / 2 - 100), 15)


class TranslateBlocks(unittest.TestCase):
    def test_every_block_gets_its_translation_from_one_call(self):
        import llmcall
        seen = {}

        def fake(model, images, prompt, schema, **kw):
            if 'fixes' in schema['properties']:
                return {'fixes': [{'n': 2, 'lang': 'es', 'text': 'CHAU', 'why': 'x'}]}, {'input': 1, 'output': 1}
            seen['prompt'] = prompt; seen['model'] = model
            return {'items': [{'n': 1, 'es': 'HOLA'}, {'n': 2, 'es': 'ADIÓS'}]}, {'input': 1, 'output': 1}
        import prompts
        old = llmcall.call; llmcall.call = fake
        try:
            prompts.use({'mode': 'rapido'})
            blocks = [{'box': [0, 0, 10, 10], 'source': 'HI', 'kind': 'bubble', 'role': 'dialogue'},
                      {'box': [0, 50, 10, 60], 'source': 'BYE', 'kind': 'bubble', 'role': 'dialogue'}]
            page.translate_blocks(blocks, {'obra': {}}, ['es'], 'x.png', log=lambda *_: None)
            self.assertEqual([b['es'] for b in blocks], ['HOLA', 'CHAU'], "the review's fix applied")
            self.assertEqual(seen['model'], page.TRANSLATE_MODEL)
            # (Económico: DeepSeek translates, and the review runs only on what the program flags; nothing here)
            prompts.use({'mode': 'economico'})
            blocks = [{'box': [0, 0, 10, 10], 'source': 'HI', 'kind': 'bubble', 'role': 'dialogue'},
                      {'box': [0, 50, 10, 60], 'source': 'BYE', 'kind': 'bubble', 'role': 'dialogue'}]
            page.translate_blocks(blocks, {'obra': {}}, ['es'], 'x.png', log=lambda *_: None)
            self.assertEqual([b['es'] for b in blocks], ['HOLA', 'ADIÓS'], 'no review paid')
            self.assertEqual(seen['model'], page.ECON_TRANSLATE_MODEL)
        finally:
            llmcall.call = old
            prompts.use({})
        self.assertIn("'HI'", seen['prompt'])


class MatchCase(unittest.TestCase):
    def test_capitals_follow_the_original(self):
        self.assertEqual(page.match_case('IF I FELT LIKE IT', '¡SI SE ME\nANotajara!'), '¡SI SE ME\nANOTAJARA!')
        self.assertEqual(page.match_case('Early morning, 7:06 a.m.', 'Temprano, 7:06 a.m.'), 'Temprano, 7:06 a.m.')


class RedrawnPiece(unittest.TestCase):
    def test_a_redrawn_fragment_lands_as_manga_lama_drew_it_off_a_screentone(self):
        # (pruebas-dn t01 p002: a smooth LaMa sky over a screentone came back a patchwork of cloned tone blocks)
        im = np.zeros((60, 80, 4), np.uint8)
        im[10:40, 20:70, :3] = np.arange(50, dtype=np.uint8)[None, :, None] + 120  # LaMa's smooth gradient
        im[10:40, 20:70, 3] = 255
        for under in (None, np.full((900, 900, 3), 255, np.uint8)):
            piece, x, y = page.redrawn_piece(under, im, 300, 500)
            self.assertEqual((x, y, piece.shape), (320, 510, (30, 50, 4)))
            self.assertTrue((piece == im[10:40, 20:70]).all())

    def test_on_a_screentone_its_grey_is_screened_again(self):
        under = Screentone().tone(300, 400)
        im = np.zeros((300, 400, 4), np.uint8)
        im[100:180, 120:280] = Screentone().lama(under, 100, 180, 120, 280)
        piece, x, y = page.redrawn_piece(under, im)
        self.assertEqual((x, y), (120, 100))
        u = under[100:180, 120:280, 0].astype(np.float32)
        self.assertGreater(np.corrcoef(piece[..., 0].astype(np.float32).ravel(), u.ravel())[0, 1], 0.85)


class LamaTidy(unittest.TestCase):
    def test_faint_specks_on_a_white_balloon_go_but_a_redrawn_line_stays(self):
        before = np.full((100, 200, 3), 250, np.uint8)
        zone = np.zeros((100, 200), bool); zone[30:70, 40:160] = True
        piece = np.dstack([np.full((100, 200, 3), 250, np.uint8), zone.astype(np.uint8) * 255])
        piece[50, 50:150, :3] = 222          # a faint dotted streak
        piece[40:60, 100, :3] = 20           # a line LaMa redrew
        out = page.lama_tidy(before, piece, zone)
        self.assertGreater(int(out[50, 60, 0]), 245)
        self.assertLess(int(out[45, 100, 0]), 40)


class JoinSplit(unittest.TestCase):
    def test_two_blocks_of_one_balloon_become_one(self):
        g = np.full((400, 400), 120, np.uint8)
        cv2.ellipse(g, (200, 200), (90, 70), 0, 0, 360, 250, -1); cv2.ellipse(g, (200, 200), (90, 70), 0, 0, 360, 10, 4)
        a = {'box': [160, 160, 240, 195], 'source': "HE'S\nBEEN"}
        b = {'box': [155, 200, 245, 230], 'source': 'RUNNING.'}
        other = {'box': [20, 20, 60, 40], 'source': 'X'}
        out = page.join_split_balloons([a, b, other], g)
        self.assertEqual(len(out), 2)
        self.assertEqual([o for o in out if o is a][0]['source'], "HE'S\nBEEN\nRUNNING.")


class PlainFill(unittest.TestCase):
    def test_a_line_beside_the_letters_does_not_bleed_into_the_fill(self):
        img = np.full((200, 200, 3), 250, np.uint8)
        img[:, 150:154] = 0                      # a panel border
        mask = np.zeros((200, 200), np.uint8); mask[80:120, 100:150] = 255   # letters erased right up to it
        out = page.plain_fill(img, mask)
        self.assertGreater(int(out[80:120, 100:150].min()), 235, 'the fill stays the balloon white')
        self.assertTrue((out[:, 150:154] == 0).all(), 'the border itself is not touched')


class Leading(unittest.TestCase):
    def test_a_fixed_leading_follows_the_size(self):
        self.assertEqual(page.scaled_leading({'size_pt': 40, 'leading_pt': 50}, 30), 37.5)
        self.assertIsNone(page.scaled_leading({'size_pt': 40}, 30), 'auto leading follows by itself')


class CloseCheckNotes(unittest.TestCase):
    def test_only_the_reviews_of_redone_languages_close(self):
        d = os.path.join(TMP, 'w', '.capikoma'); os.makedirs(d, exist_ok=True)
        notes = [{'id': 'a', 'chapter': 'c1', 'page': 'p001', 'layer': 'es', 'author': 'check', 'status': 'open'},
                 {'id': 'b', 'chapter': 'c1', 'page': 'p001', 'layer': 'es', 'author': 'human', 'status': 'open'},
                 {'id': 'c', 'chapter': 'c1', 'page': 'p001', 'layer': 'en', 'author': 'check', 'status': 'open'},
                 {'id': 'd', 'chapter': 'c1', 'page': 'p002', 'layer': 'es', 'author': 'check', 'status': 'open'}]
        json.dump({'notes': notes}, open(os.path.join(d, 'notes.json'), 'w'))
        self.assertEqual(page.close_check_notes('w', 'c1', 'p001', ['es']), 1)
        st = {n['id']: n['status'] for n in json.load(open(os.path.join(d, 'notes.json')))['notes']}
        self.assertEqual(st, {'a': 'dismissed', 'b': 'open', 'c': 'open', 'd': 'open'})


class WorkTextStyle(unittest.TestCase):
    def test_bold_and_outline_come_from_the_work_rules(self):
        d = os.path.join(TMP, 'styled'); os.makedirs(d, exist_ok=True)
        open(os.path.join(d, 'rules.yaml'), 'w').write('obra:\n  negrita: true\n  contorno: 4\n')
        self.assertEqual(page.work_text_style('styled'), {'bold': True, 'stroke': {'size': 4.0, 'color': '#ffffff'}})
        d2 = os.path.join(TMP, 'plain'); os.makedirs(d2, exist_ok=True)
        open(os.path.join(d2, 'rules.yaml'), 'w').write('obra:\n  titulo: X\n')
        self.assertEqual(page.work_text_style('plain'), {}, 'a work without them keeps its lettering as it was')


class NotesUnderLock(unittest.TestCase):
    def test_two_writers_keep_each_others_notes(self):
        import threading
        d = os.path.join(TMP, 'busy', '.capikoma'); os.makedirs(d, exist_ok=True)
        def add(i):
            page.notes_update('busy', lambda data: data['notes'].append({'id': f'n{i}'}))
        ts = [threading.Thread(target=add, args=(i,)) for i in range(20)]
        [t.start() for t in ts]; [t.join() for t in ts]
        ids = {n['id'] for n in json.load(open(os.path.join(d, 'notes.json')))['notes']}
        self.assertEqual(len(ids), 20, 'no note lost when jobs write at once')


class FontCoverage(unittest.TestCase):
    def test_a_letter_mapped_to_an_empty_glyph_is_lacking(self):
        # (Fighting Wordz says it has Ó and draws nothing: «VOMITO» on Fire Punch p037, no warning)
        from fontTools.ttLib import TTFont
        from fontTools.ttLib.tables._g_l_y_f import Glyph
        f = TTFont('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
        f['glyf'][f.getBestCmap()[ord('Ó')]] = Glyph()
        d = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, d, True)
        out = os.path.join(d, 'blank-o.ttf'); f.save(out)
        self.assertEqual(page.font_lacks(out), 'Ó')

    def test_a_text_with_letters_its_font_lacks_takes_one_that_has_them(self):
        import tempfile as tf
        from fontTools.fontBuilder import FontBuilder
        root = tf.mkdtemp()
        # (undone after: every later test read its fonts from this folder and failed in a full run)
        patched = mock.patch.dict(os.environ, {'MANGAS_DIR': root})
        patched.start()
        self.addCleanup(patched.stop)
        def font(name, chars):
            fb = FontBuilder(1000, isTTF=True); glyphs = ['.notdef'] + [f'g{ord(c)}' for c in chars]
            fb.setupGlyphOrder(glyphs); fb.setupCharacterMap({ord(c): f'g{ord(c)}' for c in chars})
            from fontTools.pens.ttGlyphPen import TTGlyphPen
            def box():
                pen = TTGlyphPen(None); pen.moveTo((50, 0)); pen.lineTo((450, 0)); pen.lineTo((450, 700)); pen.lineTo((50, 700)); pen.closePath()
                return pen.glyph()
            fb.setupGlyf({g: box() for g in glyphs})
            fb.setupHorizontalMetrics({g: (500, 0) for g in glyphs}); fb.setupHorizontalHeader(); fb.setupNameTable({'familyName': name, 'styleName': 'Regular'})
            fb.setupOS2(); fb.setupPost(); path = os.path.join(root, 'fuentes', name + '.ttf'); os.makedirs(os.path.dirname(path), exist_ok=True); fb.save(path)
        font('Thin', 'ABCDEFGHIJKLMNOPQRSTUVWXYZ')
        font('Full', 'ABCDEFGHIJKLMNOPQRSTUVWXYZÕÇÃÊÔ')
        os.makedirs(os.path.join(TMP, 'pt'), exist_ok=True)
        open(os.path.join(TMP, 'pt', 'rules.yaml'), 'w').write('obra: {}\n')
        os.makedirs(os.path.join(TMP, 'pt', '.capikoma'), exist_ok=True)
        json.dump({'tags': [{'name': 'TEXTO', 'role': 'dialogue', 'font': 'Full.ttf'}]}, open(os.path.join(TMP, 'pt', '.capikoma', 'tags.json'), 'w'))
        self.assertEqual(page.missing_glyphs('D:/biblioteca/fuentes/Thin.ttf', 'PREOCUPAÇÕES'), 'ÇÕ')
        old = page.FALLBACK_FONT; page.FALLBACK_FONT = 'Missing.ttf'
        self.assertEqual(page.covered_font('pt', 'D:/biblioteca/fuentes/Thin.ttf', 'PREOCUPAÇÕES', log=lambda *_: None), 'D:/biblioteca/fuentes/Full.ttf')
        page.FALLBACK_FONT = old
        self.assertEqual(page.covered_font('pt', 'D:/biblioteca/fuentes/Thin.ttf', 'HOLA', log=lambda *_: None), 'D:/biblioteca/fuentes/Thin.ttf')
        # (a quote the font lacks: one it has in its place, the font kept; a letter it lacks stays for covered_font)
        font('Plain', 'ABCDEFGHIJKLMNOPQRSTUVWXYZ"-.')
        self.assertEqual(page.stand_in_marks('D:/biblioteca/fuentes/Plain.ttf', '«OLAS» — Ç…'), '"OLAS" - Ç...')
        self.assertEqual(page.stand_in_marks('D:/biblioteca/fuentes/Full.ttf', '«OLAS»'), '«OLAS»')


class BestLayout(unittest.TestCase):
    def test_a_long_text_in_a_narrow_box_takes_more_lines_not_tiny_letters(self):
        measure = lambda sz, line: sz * 0.6 * len(line)     # a monospace font: 0.6 em per character
        text = "I'M NOT GOING TO ENGAGE IN THIS CONVERSATION ANY LONGER"
        sz, lines = page.best_layout(text, None, 200, 400, 40, measure=measure)
        self.assertGreater(len(lines), 4, 'narrow box: many short lines')
        self.assertGreater(sz, 20, 'and letters that stay readable')
        self.assertTrue(all(measure(sz, l) <= 200 for l in lines) and len(lines) * sz * 1.15 <= 400)
        sz2, lines2 = page.best_layout(text, None, 900, 60, 40, measure=measure)
        self.assertLessEqual(len(lines2), 1, 'a wide box: one line')


class BaseSource(unittest.TestCase):
    """Where a page's base came from, kept beside the work, and what it was at a time (for a revert)."""

    def test_notes_and_a_time(self):
        import tempfile
        root = tempfile.mkdtemp()
        raw = os.path.join(root, 'obra', 'raw', 'vol1', 'c001', 'p003.jpg')
        os.makedirs(os.path.dirname(raw)); open(raw, 'wb').close()
        self.assertEqual(page.base_log_path(raw), os.path.join(root, 'obra', '.capikoma', 'base', 'vol1', 'c001', 'p003.json'))
        self.assertIsNone(page.base_source_at(raw, 10))
        page.base_note(raw, 'raw', at=100)
        page.base_note(raw, 'upscale', at=200)
        # (the version a change saves comes just after its note: it holds what was there before that note)
        self.assertEqual(page.base_source_at(raw, 250), 'raw')
        self.assertIsNone(page.base_source_at(raw, 150), 'its own note is the first: nothing noted before it')
        self.assertIsNone(page.base_source_at(raw, 50))


class MyCleanTest(unittest.TestCase):
    """A clean page the person uploads: only what differs from the page goes in, and the mask counts as cleaned."""

    def test_only_the_changes_go_in(self):
        import tempfile
        work = tempfile.mkdtemp()
        img = np.full((200, 300, 3), 255, np.uint8)
        cv2.putText(img, 'HOLA', (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 5)
        up = np.full((400, 600, 3), 255, np.uint8)  # the clean at twice the size: fitted to the page
        path = os.path.join(work, 'up.png'); cv2.imwrite(path, up)
        laid = []

        class C:
            def run(self, *a, **k): pass
            def call(self, cmd, **k):
                if cmd == 'doc.place':
                    laid.append(cv2.imread(k['path'], cv2.IMREAD_UNCHANGED))
                return {'layer': 1}
        tree, page.tree = page.tree, lambda c: {'clean': {'id': 9, 'children': []}}
        try:
            out = page.my_clean_layer(C(), {'clean': {'children': []}}, img, path, work, log=lambda *_: None)
        finally:
            page.tree = tree
        self.assertEqual(int((out < 128).sum()), 0)  # the letters are gone
        lay = laid[0]
        self.assertEqual(lay.shape[2], 4)
        self.assertLess(lay.shape[1], 300)  # a crop round the letters, not the page

    def test_retouch_against_before(self):
        # the editor's view is a compressed picture of the page: its noise stays out, a stroke of one pixel goes in
        import tempfile
        work = tempfile.mkdtemp()
        img = np.full((200, 300, 3), 200, np.uint8)
        rng = np.random.default_rng(1)
        before = np.clip(img.astype(int) + rng.integers(-20, 21, img.shape), 0, 255).astype(np.uint8)
        after = before.copy(); after[50, 40:120] = 0
        bp, path = os.path.join(work, 'b.png'), os.path.join(work, 'a.png')
        cv2.imwrite(bp, before); cv2.imwrite(path, after)
        laid = []

        class C:
            def run(self, *a, **k): pass
            def call(self, cmd, **k):
                if cmd == 'doc.place':
                    laid.append((k, cv2.imread(k['path'], cv2.IMREAD_UNCHANGED)))
                return {'layer': 1}
        tree, page.tree = page.tree, lambda c: {'clean': {'id': 9, 'children': []}}
        try:
            out = page.my_clean_layer(C(), {'clean': {'children': []}}, img, path, work, log=lambda *_: None, add=True, before=bp)
        finally:
            page.tree = tree
        self.assertTrue((out[50, 40:120] == 0).all())
        self.assertEqual(int((out != img).any(axis=2).sum()), 80)  # only the stroke
        self.assertEqual(laid[0][1].shape[:2], (1, 80))

    def test_pending_with_my_clean(self):
        data = {'fragments': [{'n': 1, 'shapes': [[0, 0, 5, 5]]}, {'n': 2, 'shapes': [[9, 9, 12, 12]]}], 'cleaned': {'1': [[0, 0, 5, 5]], '2': [[9, 9, 12, 12]]}}
        self.assertEqual(len(page.mask_pending(data, [])), 2)
        self.assertEqual(page.mask_pending(data, [page.MY_CLEAN]), [])


class SplitAcrossBalloons(unittest.TestCase):
    def test_two_balloons_one_block(self):
        g = np.full((400, 400), 120, np.uint8)
        cv2.ellipse(g, (200, 90), (90, 55), 0, 0, 360, 255, -1); cv2.ellipse(g, (200, 90), (90, 55), 0, 0, 360, 0, 3)
        cv2.ellipse(g, (200, 270), (110, 80), 0, 0, 360, 255, -1); cv2.ellipse(g, (200, 270), (110, 80), 0, 0, 360, 0, 3)
        rl = [[150, 70, 250, 88], [160, 92, 240, 110], [140, 240, 260, 258], [150, 262, 250, 280]]
        b = {'box': [140, 70, 260, 280], 'kind': 'bubble', 'source': 'THE START,\nAT LEAST.\nTHAT\'S WHY THEY\nPICKED THE BEACH', 'es': 'x',
             'read_lines': rl, 'read_texts': ['THE START,', 'AT LEAST.', "THAT'S WHY THEY", 'PICKED THE BEACH'], 'lines': rl}
        out = page.split_across_balloons([b], g, log=lambda *_: None)
        self.assertEqual([o['source'] for o in out], ['THE START,\nAT LEAST.', "THAT'S WHY THEY\nPICKED THE BEACH"])
        self.assertNotIn('es', out[0])
        self.assertEqual(out[1]['box'], [140, 240, 260, 280])

    def test_one_balloon_stays(self):
        g = np.full((400, 400), 120, np.uint8)
        cv2.ellipse(g, (200, 180), (150, 150), 0, 0, 360, 255, -1); cv2.ellipse(g, (200, 180), (150, 150), 0, 0, 360, 0, 3)
        rl = [[150, 70, 250, 88], [150, 200, 250, 218]]
        b = {'box': [150, 70, 250, 218], 'source': 'ONE\nTWO', 'read_lines': rl, 'read_texts': ['ONE', 'TWO'], 'lines': rl}
        self.assertEqual(len(page.split_across_balloons([b], g, log=lambda *_: None)), 1)

    def test_two_lobes_of_one_balloon(self):
        g = np.full((400, 400), 120, np.uint8)
        cv2.ellipse(g, (240, 90), (70, 55), 0, 0, 360, 255, -1); cv2.ellipse(g, (170, 260), (110, 90), 0, 0, 360, 255, -1)
        rl = [[210, 70, 270, 88], [205, 92, 275, 110], [120, 250, 220, 268], [125, 272, 215, 290]]
        b = {'box': [120, 70, 275, 290], 'source': 'THE START,\nAT LEAST.\nTHAT IS\nWHY', 'read_lines': rl, 'read_texts': ['THE START,', 'AT LEAST.', 'THAT IS', 'WHY'], 'lines': rl}
        self.assertEqual(len(page.split_across_balloons([b], g, log=lambda *_: None)), 2)


class DropEnvelopes(unittest.TestCase):
    def test_a_box_wrapping_another_items_lines_goes(self):
        ls = [[110, 352, 266, 380], [110, 390, 266, 420], [110, 430, 266, 464]]
        big = {'text_box': [0, 226, 974, 622], 'lines': ls, 'text': '[?]\nMOUTHS\nTO FEED?'}
        small = {'text_box': [110, 352, 266, 464], 'lines': ls, 'text': 'FEWER\nMOUTHS\nTO FEED?'}
        other = {'text_box': [600, 300, 700, 400], 'lines': [[600, 300, 700, 340]], 'text': 'X'}
        self.assertEqual(page.drop_envelopes([big, small, other]), [small, other])

    def test_a_balloon_with_its_own_lines_stays(self):
        a = {'text_box': [0, 0, 400, 400], 'lines': [[10, 10, 390, 40], [10, 300, 390, 340]]}
        b = {'text_box': [10, 10, 390, 40], 'lines': [[10, 10, 390, 40]]}
        self.assertEqual(len(page.drop_envelopes([a, b])), 2)


class SplitCloseBalloons(unittest.TestCase):
    def test_a_little_balloon_close_above_a_big_one(self):
        # (Fire Punch c003 p098: «WAH...» in a balloon of its own touching the big one's top, less than a line above
        # «THAT'S...»; the widest gap is inside the big one)
        g = np.full((400, 400), 120, np.uint8)
        cv2.ellipse(g, (200, 45), (45, 22), 0, 0, 360, 255, -1); cv2.ellipse(g, (200, 45), (45, 22), 0, 0, 360, 0, 3)
        cv2.ellipse(g, (200, 200), (130, 135), 0, 0, 360, 255, -1); cv2.ellipse(g, (200, 200), (130, 135), 0, 0, 360, 0, 3)
        rl = [[180, 37, 220, 53], [160, 78, 240, 94], [150, 96, 250, 112], [140, 150, 260, 166], [150, 168, 250, 184]]
        b = {'box': [140, 37, 260, 184], 'source': "WAH...\nTHAT'S...\nPRETTY\nMEAN, DON'TCHA\nTHINK?",
             'read_lines': rl, 'read_texts': ['WAH...', "THAT'S...", 'PRETTY', "MEAN, DON'TCHA", 'THINK?'], 'lines': rl}
        out = page.split_across_balloons([b], g, log=lambda *_: None)
        self.assertEqual(out[0]['source'], 'WAH...')
        self.assertEqual(len(out), 2)


class AgentPrune(unittest.TestCase):
    def test_old_pictures_go_in_a_batch(self):
        import agent
        msgs = [{'role': 'user', 'content': [{'type': 'tool_result', 'content': [{'type': 'image'}, {'type': 'text', 'text': 'x'}]}]} for _ in range(10)]
        self.assertEqual(agent.prune_images(msgs), 7)
        self.assertEqual(sum(1 for m in msgs for b in m['content'][0]['content'] if b['type'] == 'image'), 3)
        self.assertEqual(agent.prune_images(msgs), 0)

    def test_find_balloon_on_a_drawn_ellipse(self):
        import agent
        img = np.full((600, 500, 3), 200, np.uint8)
        cv2.putText(img, 'SIGN', (40, 330), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 9)
        cv2.ellipse(img, (250, 300), (90, 220), 0, 0, 360, (30, 30, 30), 3)
        got = agent.find_balloon(img, 250, 300)
        cx, cy, rx, ry, _ = got['ellipse']
        self.assertLess(abs(cx - 250) + abs(cy - 300), 6)
        self.assertLess(abs(rx - 90) + abs(ry - 220), 10)


class SignTools(unittest.TestCase):
    """The agent's tools for lettering on the art: a letter mask that sees grey letters through a balloon and keeps its
    outline, an outline's thickness, a line's tilt."""

    def sign(self):
        img = np.full((300, 600, 3), 245, np.uint8)
        cv2.putText(img, 'ASTON', (40, 180), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 12)
        grey = img.copy(); cv2.putText(grey, 'ASTON', (40, 180), cv2.FONT_HERSHEY_SIMPLEX, 3, (150, 150, 150), 12)
        cv2.ellipse(img, (330, 150), (70, 130), 0, 0, 360, (40, 40, 40), 4)
        inside = np.zeros(img.shape[:2], np.uint8); cv2.ellipse(inside, (330, 150), (66, 126), 0, 0, 360, 1, -1)
        img[inside > 0] = grey[inside > 0]  # the letters seen through the balloon are grey
        return img

    def test_mask_takes_grey_letters_and_keeps_the_outline(self):
        img = self.sign()
        zone = np.ones(img.shape[:2], np.uint8)
        keep = page.outline_keep([cv2.ellipse2Poly((330, 150), (70, 130), 0, 0, 360, 10).reshape(-1).tolist()], img.shape, 1, img)
        m = page.lettering_mask(img, zone, 1, keep)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.assertGreater(m[(g > 120) & (g < 180)].mean(), 0.6)  # the grey letters
        self.assertEqual(int((m & keep).sum()), 0)                 # never the outline

    def test_outline_thickness_and_tilt(self):
        import agent
        th, col = page.outline_style(self.sign(), [330, 150, 70, 130, 0])
        self.assertTrue(2 <= th <= 7, th)
        img = np.full((300, 800, 3), 245, np.uint8)
        M = cv2.getRotationMatrix2D((400, 150), -10, 1.0)  # clockwise on the page
        cv2.putText(img, 'HELLO THERE', (60, 180), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 0), 9)
        img = cv2.warpAffine(img, M, (800, 300), borderValue=(245, 245, 245))
        self.assertAlmostEqual(agent.line_tilt(img, [0, 0, 800, 300]), 10, delta=2.5)

    def test_line_room_bounds_a_block_read_as_one_line(self):
        # (QP2's dn p002 item 1: 12 lines measured as one read 967 px; a measure past a line's room is none)
        import agent
        img = np.full((700, 600, 3), 245, np.uint8)
        for i in range(8):
            cv2.putText(img, 'WORDS HERE', (40, 70 + 80 * i), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 5)
        box = [20, 10, 580, 690]
        room = agent.line_room(img, {'cap': 640.0, 'lines': 1}, None, box)
        self.assertLess(room, 120)
        lines = [[40, 25 + 80 * i, 500, 80 + 80 * i] for i in range(8)]
        self.assertLessEqual(agent.line_room(img, {'cap': 45.0, 'lines': 8, 'pitch': 80.0}, lines, box), 1.25 * 55)
        self.assertGreater(agent.line_room(img, {'cap': 45.0, 'lines': 8, 'pitch': 80.0}, lines, box), 45)


class EditLoop(unittest.TestCase):
    def test_do_never_shadows_cmd_edit_names(self):
        """cmd_edit's do(op) closes over project, ch, pg, ops, by, log, work, img: assigning one of them inside do()
        makes it local there, and every op that reads it fails (an erase's `by` coordinate broke the agent API)."""
        import ast
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'page.py'), encoding='utf-8').read()
        ce = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'cmd_edit')
        do = next(n for n in ast.walk(ce) if isinstance(n, ast.FunctionDef) and n.name == 'do')
        assigned = set()
        for n in ast.walk(do):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, (ast.AugAssign, ast.For, ast.AnnAssign)) else []
            for t in targets:
                assigned |= {x.id for x in ast.walk(t) if isinstance(x, ast.Name)}
        self.assertEqual(assigned & {'project', 'ch', 'pg', 'ops', 'by', 'log', 'work', 'P', 's', 'raw', 'raw_img'}, set())


class EraseZones(unittest.TestCase):
    """What an erase takes: the earlier cleans inside each of its shapes (never between two shapes), and never a panel
    border, even one along the page's edge."""

    def test_cleans_of_each_shape_only(self):
        zone = np.zeros((1000, 1000), np.uint8)
        zone[0:200, 0:200] = 1; zone[800:1000, 800:1000] = 1  # two zones far apart
        t = {'clean': {'children': [{'id': 1, 'name': 'fragment_1_1', 'bounds': [20, 20, 100, 100]},
                                    {'id': 2, 'name': 'fragment_2_1', 'bounds': [450, 450, 100, 100]},   # between them
                                    {'id': 3, 'name': 'fragment_3_1', 'bounds': [150, 100, 200, 50]}]}}  # a quarter in
        got = {x['name']: part for x, part in page.zone_cleans(t, zone)}
        self.assertEqual(got.get('fragment_1_1'), 1.0)
        self.assertNotIn('fragment_2_1', got)
        self.assertLess(got['fragment_3_1'], page.ZONE_CLEAN_IN)

    def test_borders_at_the_page_edge_stay(self):
        # two panels, their borders along the page's edges, a gutter between them; a sign's letters in each, two
        # zones in one erase (the case of a real page: the borders' soft edge went with the letters)
        img = np.full((1000, 1200, 3), 248, np.uint8)
        img[:, 1192:] = 0; img[:, :6] = 0; img[420:460, :] = 248
        img[415:420, :] = 0; img[460:465, :] = 0
        cv2.putText(img, 'ASTON MA', (30, 300), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 0), 14)
        cv2.putText(img, 'STON MACH', (560, 700), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 12)
        img = cv2.GaussianBlur(img, (7, 7), 0)  # (a scan: the borders' edges are soft)
        zone = np.zeros(img.shape[:2], np.uint8); zone[150:380, 8:800] = 1; zone[560:760, 540:1191] = 1
        m = page.lettering_mask(img, zone, 1)
        self.assertEqual(int(m[:, 1180:].sum()) + int(m[:, :14].sum()), 0)
        letters = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 100) & (zone > 0)
        letters[:, 1180:] = False; letters[:, :14] = False
        self.assertGreater(m[letters].mean(), 0.9)

    def test_letters_in_a_tight_zone_still_go(self):
        img = np.full((400, 700, 3), 245, np.uint8)
        cv2.putText(img, 'SOS', (100, 300), cv2.FONT_HERSHEY_SIMPLEX, 7, (0, 0, 0), 12)  # (no straight stroke: those count as lines)
        ys, xs = np.nonzero(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 100)
        zone = np.zeros(img.shape[:2], np.uint8); zone[ys.min():ys.max() + 1, xs.min() - 5:xs.max() + 6] = 1
        m = page.lettering_mask(img, zone, 1, mode='dark')
        self.assertGreater(m[ys, xs].mean(), 0.9)


class MarkBeside(unittest.TestCase):
    def test_a_drawn_mark_the_zone_only_grazes_stays_whole(self):
        # (H2-3's note: its line's margin took in the head of the hand-drawn arrow at its left)
        img = np.full((200, 500, 3), 250, np.uint8)
        cv2.putText(img, 'Cola from', (120, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        cv2.line(img, (98, 72), (98, 130), (0, 0, 0), 3); cv2.line(img, (90, 117), (98, 130), (0, 0, 0), 3); cv2.line(img, (107, 117), (98, 130), (0, 0, 0), 3)
        zone = np.zeros(img.shape[:2], np.uint8); zone[80:135, 104:330] = 1
        m = page.lettering_mask(img, zone, 1)
        self.assertEqual(int(m[:, :112].sum()), 0)
        ys, xs = np.nonzero(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[:, 118:] < 100)
        self.assertGreater(m[ys, xs + 118].mean(), 0.85)


class MissedReads(unittest.TestCase):
    """The reading's second look: a frame given back with another block's text is not erased."""

    def test_a_copied_text_is_dropped_a_short_repeat_stays(self):
        bal = {'box': [0, 0, 10, 10], 'source': 'DEATH:\nBEING DEAD...'}
        flip = {'box': [20, 0, 30, 10], 'source': 'FLIP'}
        dict_ = {'box': [40, 0, 90, 50], 'source': 'DEATH: BEING\nDEAD...'}   # the art, read as the balloon
        flip2 = {'box': [60, 60, 70, 70], 'source': 'FLIP'}
        own = {'box': [80, 80, 99, 99], 'source': 'I WAS BULLIED'}
        got = page.copied_reads([bal, flip, dict_, flip2, own], [dict_, flip2, own])
        self.assertEqual(got, [dict_])


class TiltedGaps(unittest.TestCase):
    """A line the OCR skipped between two tilted lines of handwriting is guessed in the gap."""

    def test_a_line_in_the_gap(self):
        q = [[0, 1901, 207, 1776, 238, 1833, 19, 1958], [94, 1936, 373, 1788, 399, 1837, 118, 1985], [159, 2067, 369, 1956, 393, 2002, 182, 2113]]
        got = page.tilted_gaps(q, 'XX Day-XXth\nI was bullied by\nC-o Nakamura, D-rou\nE-ji Ogawa', 'xX Day-XXthI was bullied byE-ji Oqawa')
        self.assertEqual(len(got), 1)
        cy = sum(got[0][1::2]) / 4
        self.assertTrue(1880 < cy < 2000, cy)   # between "I was bullied by" and "E-ji Ogawa"

    def test_level_lines_are_not_its_business_and_a_full_read_needs_nothing(self):
        lvl = [[0, 0, 100, 0, 100, 20, 0, 20], [0, 60, 100, 60, 100, 80, 0, 80]]
        self.assertIsNone(page.tilted_gaps(lvl, 'AB CD EF', 'AB'))
        q = [[0, 1901, 207, 1776, 238, 1833, 19, 1958], [159, 2067, 369, 1956, 393, 2002, 182, 2113]]
        self.assertEqual(page.tilted_gaps(q, 'XX Day E-ji', 'XXDayE-ji'), [])


class BalloonTools(unittest.TestCase):
    """A see-through balloon whose outline is merged with a panel border and big letters is found from any point;
    its outline traced as drawn; the check keeps what two looks agree on."""

    def page(self):
        img = np.full((600, 800, 3), 245, np.uint8)
        cv2.rectangle(img, (5, 5), (795, 595), (0, 0, 0), 4)                       # the panel border
        cv2.putText(img, 'ASTON', (80, 330), cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 0, 0), 22)   # a sign's letters
        cv2.ellipse(img, (400, 300), (110, 260), 0, 0, 360, (50, 50, 50), 5)       # the balloon, touching both
        return img

    def test_found_from_any_point(self):
        img = self.page()
        for x, y in ((400, 300), (400, 120), (400, 480), (360, 200)):
            got = page.find_balloon(img, x, y)
            self.assertIsNotNone(got)
            cx, cy, rx, ry, _ = got['ellipse']
            self.assertLess(abs(cx - 400) + abs(cy - 300), 12, (x, y, got['ellipse']))
            self.assertLess(abs(max(rx, ry) - 260) + abs(min(rx, ry) - 110), 16, (x, y, got['ellipse']))

    def test_outline_traced_where_it_is_drawn(self):
        img = np.full((600, 800, 3), 245, np.uint8)
        cv2.ellipse(img, (400, 300), (114, 260), 0, 0, 360, (50, 50, 50), 5)   # drawn a little off the ellipse given
        arcs = page.traced_outline(img, [400, 300, 110, 260, 0], [250, 0, 550, 600], 5)
        self.assertTrue(arcs)
        right = [p_ for a in arcs for p_ in a if abs(p_[1] - 300) < 5 and p_[0] > 400]
        self.assertTrue(right and abs(right[0][0] - 514) <= 2, right[:1])

    def test_check_keeps_what_both_looks_saw(self):
        a = [{'kind': 'other', 'box': [10, 10, 50, 50]}, {'kind': 'untranslated', 'box': [200, 200, 260, 240]}]
        b = [{'kind': 'touches_border', 'box': [15, 12, 55, 48]}]
        self.assertEqual(page.agreed_findings([a, b]), [a[0]])
        self.assertEqual(page.agreed_findings([a]), a)


class CapishotCalls(unittest.TestCase):
    """The agent API's Capishot commands: layers by "group/name" anywhere a layer goes, and the first failure stops
    the rest."""

    class C:
        def __init__(self): self.ran = []
        def inspect(self): return {'layers': [{'kind': 'Group', 'name': 'clean', 'id': 9, 'children': [{'id': 5, 'name': 'fragment_1_1', 'kind': 'Pixel'}]},
                                              {'kind': 'Group', 'name': 'lang_es', 'id': 8, 'children': [{'id': 7, 'name': 'fragment_1_1', 'kind': 'Type'}]}]}
        def run(self, cmd, **kw):
            if cmd == 'bad':
                raise RuntimeError('nope')
            self.ran.append((cmd, kw)); return {}

    def test_names_and_stop(self):
        import agent
        c = self.C()
        out = agent.run_capishot(c, [{'command': 'layer.select', 'params': {'name': 'clean/fragment_1_1'}},
                                     {'command': 'layer.setProps', 'params': {'layer': 'lang_es/fragment_1_1', 'opacity': 0.5}},
                                     {'command': 'bad'}, {'command': 'layer.delete'}], log=lambda *_: None)
        self.assertEqual(c.ran[0], ('layer.select', {'layer': 5}))
        self.assertEqual(c.ran[1][1]['layer'], 7)
        self.assertEqual([o['ok'] for o in out], [True, True, False, False])
        self.assertNotIn('layer.delete', [r[0] for r in c.ran])

    def test_center_and_a_size_that_keeps_its_lines_spaced(self):
        import agent

        class C:
            def __init__(self):
                self.ran = []
                self.size = 20.0

            def inspect(self):
                return {'layers': [{'kind': 'Group', 'name': 'lang_es', 'id': 1, 'children': [{'id': 7, 'name': 'fragment_1_1', 'kind': 'Type'}]}]}

            def run(self, cmd, **kw):
                self.ran.append((cmd, kw))
                if cmd == 'type.setStyle' and 'size' in kw:
                    self.size = kw['size']
                if cmd == 'type.info':
                    return {'text': 'ABC\nDEF', 'bounds': [100, 100, 200, 160], 'transform': [1, 0, -0.1, 1, 50, 60],
                            'runs': [{'style': {'size_pt': self.size, 'leading_pt': self.size * 1.2}}]}
                return {}
        c = C()
        out = agent.run_capishot(c, [{'command': 'type.edit', 'params': {'layer': 'lang_es/fragment_1_1', 'center': [300, 400]}},
                                     {'command': 'type.setStyle', 'params': {'layer': 'lang_es/fragment_1_1', 'size': 30}}], log=lambda *_: None)
        self.assertTrue(all(o['ok'] for o in out), out)
        edit = next(kw for cmd, kw in c.ran if cmd == 'type.edit' and 'transform' in kw)
        self.assertEqual(edit['transform'][4:], [50 + 300 - 150, 60 + 400 - 130])
        lead = [kw for cmd, kw in c.ran if cmd == 'type.setStyle' and 'leading' in kw]
        self.assertEqual(lead[0]['leading'], 36.0)

    def test_a_layer_by_an_old_number_is_refused(self):
        import agent
        c = self.C()
        out = agent.run_capishot(c, [{'command': 'type.edit', 'params': {'layer': 7, 'move': [5, 5]}}], log=lambda *_: None)
        self.assertFalse(out[0]['ok'])
        self.assertIn('group/name', out[0]['result'])
        self.assertEqual(c.ran, [])


class NothingChanged(unittest.TestCase):
    """A job of the agent's tools that only looked or was refused is not saved (no history step, no render)."""

    def test_looks_and_refusals_change_nothing(self):
        import agent
        r = lambda n, ok, t: {'name': n, 'ok': ok, 'result': t}  # noqa: E731
        self.assertTrue(agent.changed_nothing([r('look', True, 'es'), r('bubble_clean', True, 'not done, nothing changed: open balloon')]))
        self.assertTrue(agent.changed_nothing([r('clean_zone', True, 'nothing changed: the zone had nothing'), r('edit_text', False, 'no text x')]))
        self.assertFalse(agent.changed_nothing([r('bubble_clean', True, 'done, checked: the letters are gone')]))
        self.assertFalse(agent.changed_nothing([r('look', True, 'es'), r('edit_text', True, 'done: {}')]))

    def test_the_print_leaves_visibility_out(self):
        import agent
        c = CapishotCalls.C()
        a = agent.doc_print(c)
        c.inspect = lambda: {'layers': [{'kind': 'Group', 'name': 'clean', 'id': 9, 'visible': False, 'children': [{'id': 5, 'name': 'fragment_1_1', 'kind': 'Pixel', 'visible': False}]},
                                        {'kind': 'Group', 'name': 'lang_es', 'id': 8, 'children': [{'id': 7, 'name': 'fragment_1_1', 'kind': 'Type'}]}]}
        self.assertEqual(agent.doc_print(c), a)
        c.run = lambda cmd, **kw: {'text': 'HOLA'} if cmd == 'type.info' else {}
        self.assertNotEqual(agent.doc_print(c), a)
        # (an outline changed is a change: edit_text's stroke answered "nothing changed")
        b = agent.doc_print(c)
        was = c.inspect
        def outlined():
            tree = was()
            tree['layers'][1]['children'][0]['effects'] = {'items': [{'kind': 'stroke', 'size': 3.5}]}
            return tree
        c.inspect = outlined
        self.assertNotEqual(agent.doc_print(c), b)


class OffCentre(unittest.TestCase):
    """center_in_balloon and fit_note's CHECK measure a text's place in its balloon the same way: space to the
    outline above against below, left against right."""

    def test_the_move_that_centres_and_none_after_it(self):
        import agent
        filled = np.zeros((300, 400), np.uint8)
        cv2.ellipse(filled, (200, 150), (150, 100), 0, 0, 360, 1, -1)
        cv2.ellipse(filled, (330, 240), (60, 40), 0, 0, 360, 1, -1)   # a tail pulling an ellipse's middle down right
        ink = np.zeros((40, 80), bool); ink[5:35, 5:75] = True        # letters 70 x 30
        dx, dy, cv_, rv_ = agent._Page.off_centre(filled, ink, (60, 70))
        self.assertTrue(cv_ and rv_)
        dx2, dy2, _, _ = agent._Page.off_centre(filled, ink, (60 + dx, 70 + dy))
        self.assertLessEqual(max(abs(dx2), abs(dy2)), 6)

    def test_letters_outside_the_balloon_have_no_span(self):
        import agent
        filled = np.zeros((100, 100), np.uint8); filled[10:50, 10:50] = 1
        ink = np.ones((10, 10), bool)
        self.assertEqual(agent._Page.off_centre(filled, ink, (70, 70))[2:], (None, None))


class ChecksLikeTheRaw(unittest.TestCase):
    """edit_text's CHECKs are the raw's measure: a text as near the page's edge as the raw's letters, a panel found
    crossing itself, a SFX turned away from the raw's sure angle (f6: CHECKs it could not close by doing what the
    raw does)."""

    class Pg:
        W, H, raw = 1500, 2144, None

        def __init__(self, edge, raw_e):
            # (ours `edge` px from the right edge)
            self.b, self.raw_e = {'bounds': (1440, 1477, self.W - edge, 1550), 'edge': edge}, raw_e

        def balloon_ink(self, lang, name):
            return self.b

        def item(self):
            # (the raw's letters raw_e px from the right edge)
            return None if self.raw_e is None else {'text_box': [1400, 1490, self.W - self.raw_e, 1530]}

    def test_the_page_edge_against_the_raws_letters(self):
        import agent, letterfit, flow
        from unittest import mock
        def fit(pg):
            with mock.patch.object(letterfit, 'item_of', lambda pg_, name: pg_.item()), mock.patch.object(flow, 'centre_ref', lambda raw, it: None):
                return agent._Page.fit_note(pg, 'es', 'fragment_8_1')
        # (ours at 11 px, the raw's "RIGHT" at 2: as the raw; ours at 2 where the raw keeps 30 px: a CHECK)
        self.assertEqual(fit(self.Pg(11, 2)), '')
        self.assertIn("2 raw px from the page's edge", fit(self.Pg(2, 30)))
        self.assertIn('CHECK', fit(self.Pg(3, None)))

    def test_a_panel_that_crosses_itself_is_tested_on_its_hull(self):
        import agent
        box = [0, 0, 100, 0, 100, 100, 0, 100]
        self.assertEqual(len(agent.panel_outline(box)), 4)
        bow = [0, 0, 100, 100, 100, 0, 0, 100]   # (a bow tie: a point in the middle of its box reads outside it)
        hull = agent.panel_outline(bow)
        self.assertGreaterEqual(cv2.pointPolygonTest(hull, (50.0, 20.0), False), 0)

    def test_a_turned_lines_corners_and_angle(self):
        import math
        import agent
        r = math.radians(16)
        inf = {'transform': [math.cos(r), math.sin(r), -math.sin(r), math.cos(r), 0, 0],
               'lines': [{'x0': 0, 'x1': 100, 'baseline': 50, 'ascent': 40, 'descent': 10}]}
        self.assertAlmostEqual(agent.text_angle(inf), 16, 3)
        q = agent.line_corners(inf)[0]
        # (the corners turn with the text: the top right one lower than the top left by 100 sin 16)
        self.assertAlmostEqual(q[1][1] - q[0][1], 100 * math.sin(r), 3)
        box = page.line_rects(inf)[0]
        self.assertLess(max(x for x, _ in q) - min(x for x, _ in q), box[2] - box[0] + 1e-6)


class SetOutline(unittest.TestCase):
    """edit_text stroke: a text's outline replaced, with a halo as a second, wider stroke under it."""

    def session(self, effects):
        calls = []

        class C:
            def inspect(self):
                return {'layers': [{'id': 1, 'children': [{'id': 7, 'effects': {'items': effects}}]}]}

            def run(self, cmd, **kw):
                calls.append((cmd, kw))
        return C(), calls

    def test_the_strokes_go_and_the_outline_and_halo_come(self):
        c, calls = self.session([{'kind': 'DropShadow'}, {'kind': 'Stroke'}, {'kind': 'Stroke'}])
        page.set_outline(c, 7, {'size': 2, 'color': '#000000', 'halo': {'size': 3, 'color': '#ffffff'}}, 2)
        self.assertEqual([kw.get('effect') for cmd, kw in calls if cmd == 'layer.layerStyle.clear'], [2, 1])  # (the shadow stays)
        strokes = [kw for cmd, kw in calls if cmd == 'layer.layerStyle.stroke']
        self.assertEqual([(k['size'], k['color'], k['add']) for k in strokes], [(4.0, '#000000', True), (10.0, '#ffffff', True)])

    def test_a_shadow_replaces_the_shadows_and_is_the_outline_cast(self):
        # (SBR's yellow letters: a 2 px black outline cast 2.2 px down and right, solid: cast from the fill and its strokes)
        c, calls = self.session([{'kind': 'Drop Shadow'}, {'kind': 'Stroke'}])
        page.set_outline(c, 7, {'size': 2, 'color': '#000000', 'shadow': {'distance': 2.2, 'angle': 117, 'color': '#100800'}}, 2)
        self.assertEqual([kw.get('effect') for cmd, kw in calls if cmd == 'layer.layerStyle.clear'], [1, 0])
        sh = [kw for cmd, kw in calls if cmd == 'layer.layerStyle.dropShadow']
        self.assertEqual(len(sh), 1)
        self.assertEqual((sh[0]['distance'], sh[0]['size'], sh[0]['spread'], sh[0]['source'], sh[0]['angle'], sh[0]['opacity'], sh[0]['blend'], sh[0]['color']),
                         (4.4, 0, 0, 'fill+stroke', 117.0, 100, 'Normal', '#100800'))
        self.assertFalse(sh[0]['useGlobalLight'])

    def test_size_0_removes_it(self):
        c, calls = self.session([{'kind': 'Stroke'}])
        page.set_outline(c, 7, {'size': 0}, 2)
        self.assertEqual([cmd for cmd, _ in calls], ['layer.layerStyle.clear'])


class CleanSpotN(unittest.TestCase):
    def test_a_text_takes_the_number_of_the_clean_under_it(self):
        # (p027: clean/fragment_1_1 under the text that came as lang_es/fragment_3_1)
        t = {'clean': {'children': [{'name': 'fragment_1_1', 'bounds': [100, 100, 80, 60]},
                                    {'name': 'fragment_2_1', 'bounds': [600, 100, 80, 60]}]}}
        self.assertEqual(page.clean_spot_n(t, [90, 90, 200, 170]), 1)
        # one waiting for Manga LaMa counts too, and the one most inside wins
        wait = [{'name': 'fragment_4_1', 'box': [400, 300, 100, 100]}]
        self.assertEqual(page.clean_spot_n(t, [390, 290, 520, 420], wait), 4)
        # a clean only touched by the box (less than half of it inside) is another text's
        self.assertIsNone(page.clean_spot_n(t, [160, 150, 300, 300]))


class HeldByBalloon(unittest.TestCase):
    def test_only_a_closed_balloon_around_the_text_is_checked(self):
        # (p027: a free "Tap" over the raw's SFX letter, whose white is a small closed region: "100% of its letters
        # cross the balloon's outline")
        import agent
        ink = np.zeros((60, 120), bool); ink[10:50, 10:110] = True
        letter = np.zeros((300, 400), np.uint8); letter[100:150, 120:150] = 1  # (a SFX letter's white, smaller than the text)
        self.assertFalse(agent._Page.holds(letter, ink, (100, 90), (100, 90, 220, 150)))
        balloon = np.zeros((300, 400), np.uint8); cv2.ellipse(balloon, (160, 120), (110, 70), 0, 0, 360, 1, -1)
        self.assertTrue(agent._Page.holds(balloon, ink, (100, 90), (100, 90, 220, 150)))
        self.assertFalse(agent._Page.holds(balloon, ink, (270, 200), (270, 200, 390, 260)))  # (beside it, on the art)


class AimedSize(unittest.TestCase):
    """add_text without a size aims at the raw's letter height: detect's hint of the lettering under its box."""

    def test_a_letter_height_is_read_on_its_lines(self):
        # (yeo p015's see-through balloon: the gaps between letters read as letters, 8 px on 36 px capitals, its Spanish at size 10)
        img = np.full((120, 300, 3), 170, np.uint8)
        cv2.rectangle(img, (10, 10), (290, 70), (255, 255, 255), -1)
        for x in range(30, 260, 40):
            cv2.rectangle(img, (x, 22), (x + 24, 57), (0, 0, 0), -1)  # (36 rows)
        it = {'text_box': [20, 15, 280, 65], 'box': [20, 15, 280, 65], 'kind': 'balloon', 'lines': [[25, 18, 275, 62]], 'hint': {'letter_height': 8.0, 'color': '#000000'}}
        got = page.letters_read([dict(it)], img)[0]['hint']
        self.assertEqual((got['letter_height'], got['color']), (36.0, '#000000'))
        # (no line to read, a sound effect: as they were)
        self.assertEqual(page.letters_read([dict(it, lines=[])], img)[0]['hint']['letter_height'], 8.0)
        self.assertEqual(page.letters_read([dict(it, sfx=True)], img)[0]['hint']['letter_height'], 8.0)

    def two_ovals(self, outline=True):
        """Two columns of letters, a line of each level with one of the other, with or without an outline between them. -> (raw, item)."""
        img = np.full((300, 500, 3), 255, np.uint8)
        if outline:
            cv2.line(img, (250, 5), (248, 295), (0, 0, 0), 3)
        lines = []
        for i in range(4):
            y = 20 + 50 * i
            for x0 in (40, 300):
                for x in range(x0, x0 + 150, 30):
                    cv2.rectangle(img, (x, y), (x + 20, y + 30), (0, 0, 0), -1)
                lines.append([x0 - 3, y - 4, x0 + 143, y + 34])
        return img, {'kind': 'balloon', 'box': [5, 5, 495, 295], 'balloon_box': [5, 5, 245, 295], 'text_box': [37, 16, 443, 204], 'lines': lines, 'quads': [],
                     'text': '\n'.join(f'L{i} R{i}' for i in range(8)).replace(' ', '_'), 'hint': {'letter_height': 20.0}}

    def test_two_balloons_read_as_one_are_split_at_their_outline(self):
        img, it = self.two_ovals()
        a, b = page.two_balloons([it], img)
        self.assertLess(a['text_box'][2], 250)
        self.assertGreater(b['text_box'][0], 248)
        self.assertEqual((len(a['lines']), len(b['lines'])), (4, 4))
        self.assertEqual((a['box'][2], b['box'][0]), (b['box'][0], a['box'][2]))
        self.assertEqual(a['text'].split('\n')[0], 'L0_R0')
        self.assertEqual(b['text'].split('\n')[0], 'L1_R1')
        # (the outline detect drew stays with its side)
        self.assertEqual(a['balloon_box'], it['balloon_box'])
        self.assertNotIn('balloon_box', b)
        self.assertEqual(it['box'], [5, 5, 495, 295])

    def test_two_columns_with_no_outline_between_them_stay_one(self):
        img, it = self.two_ovals(outline=False)
        self.assertEqual(page.two_balloons([it], img), [it])

    def test_a_line_read_across_two_balloons_goes_to_both(self):
        # (c6 p018's "LATER, CONVERSATION")
        img, it = self.two_ovals()
        lines = it['lines'][:4] + it['lines'][6:]
        lines.append([37, 116, 443, 154])
        said = ['a', 'b', 'c', 'd', 'g', 'h', 'LEFT RIGHT']
        cv2.rectangle(img, (190, 118), (240, 120), (255, 255, 255), -1)
        a, b = page.two_balloons([dict(it, lines=lines, text='\n'.join(said))], img)
        self.assertIn('LEFT', a['text'].split('\n'))
        self.assertIn('RIGHT', b['text'].split('\n'))
        self.assertEqual(len(a['lines']) + len(b['lines']), 8)

    def test_the_hint_of_the_item_inside_the_box(self):
        import agent
        d = os.path.join(TMP, 'aimwork', 'raw', 'c1'); os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, 'p1.png'), np.full((100, 100, 3), 255, np.uint8))
        cp = page.detect_path('aimwork', 'c1', 'p1'); os.makedirs(os.path.dirname(cp), exist_ok=True)
        items = [{'text_box': [10, 10, 40, 40], 'hint': {'letter_height': 27.0, 'vertical': False}},
                 {'text_box': [60, 60, 90, 90], 'hint': {'letter_height': 12.0, 'vertical': False}}]
        json.dump({'v': page.DETECT_V, 'raw_mtime': os.path.getmtime(page.raw_path('aimwork', 'c1', 'p1')), 'items': items}, open(cp, 'w'))
        pg = agent._Page.__new__(agent._Page)
        pg.project, pg.ch, pg.pg = 'aimwork', 'c1', 'p1'
        # (agent's page is the one every module shares, its ROOT whatever the first to import it had: this test's here)
        with mock.patch.object(agent.P, 'ROOT', TMP):
            self.assertEqual(pg.detect_letter_height([0, 0, 50, 50]), 27.0)
            self.assertIsNone(pg.detect_letter_height([30, 30, 70, 70]))   # (no item mostly inside)
            json.dump({'v': page.DETECT_V, 'raw_mtime': 1, 'items': items}, open(cp, 'w'))
            self.assertIsNone(pg.detect_letter_height([0, 0, 50, 50]))     # (another raw's cache)


class UnreadLines(unittest.TestCase):
    """detect: lines of an item's letters the OCR missed, found by code, and big letters over the art as sound effects."""

    def page(self):
        g = np.full((400, 400), 255, np.uint8)
        for i, w in enumerate(['THAT IS', 'RIGHT', 'MOMENTS', 'AGO I']):
            cv2.putText(g, w, (60, 60 + i * 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 3)
        return g

    def test_a_line_between_read_lines_is_found(self):
        g = self.page()
        read = [[55, 30, 260, 64], [55, 75, 260, 109], [55, 165, 260, 199]]   # MOMENTS not read
        got = page.unread_lines(g, read, [55, 30, 260, 199])
        self.assertEqual(len(got), 1)
        self.assertTrue(124 <= got[0][1] <= 132 and 148 <= got[0][3] <= 156, got)  # (MOMENTS: rows 128-150)

    def test_screentone_between_lines_is_no_line(self):
        g = self.page()
        g[115:160, 40:300] = 255
        g[115:160:3, 40:300:3] = 0   # a screentone's dots where MOMENTS was
        self.assertEqual(page.unread_lines(g, [[55, 30, 260, 64], [55, 75, 260, 109], [55, 165, 260, 199]], [55, 30, 260, 199]), [])

    def test_a_balloons_outline_over_the_text_is_no_line(self):
        g = self.page()
        g[115:160, 40:300] = 255
        # (the balloon's top edge where MOMENTS was: a thin arc, a line high from end to end)
        cv2.ellipse(g, (160, 330), (140, 200), 0, 200, 340, 0, 4)
        self.assertEqual(page.unread_lines(g, [[55, 30, 260, 64], [55, 75, 260, 109], [55, 165, 260, 199]], [55, 30, 260, 199]), [])

    def test_big_letters_over_the_art_are_a_sound_effect(self):
        it = lambda lines, kind='on_art', **k: {'kind': kind, 'lines': lines, **k}  # noqa: E731
        self.assertTrue(page.big_letters(it([[0, 0, 300, 90]]), 36))           # BAM
        self.assertTrue(page.big_letters(it([[0, 0, 300, 30]], big=True), 36))  # read only smaller
        self.assertFalse(page.big_letters(it([[0, 0, 300, 70]] * 9), 36))     # a big caption of nine lines
        self.assertFalse(page.big_letters(it([[0, 0, 300, 90]], 'balloon'), 36))


class BehindDensity(unittest.TestCase):
    def test_grey_through_a_balloon_against_the_dark_outside(self):
        import agent
        img = SignTools().sign()  # black letters, grey (150) inside the balloon
        poly = cv2.ellipse2Poly((330, 150), (66, 126), 0, 0, 360, 10).reshape(-1).tolist()
        d = agent.behind_density(img, [0, 0, 600, 300], [poly])
        self.assertTrue(50 <= d <= 68, d)  # 1 - (255-150)/255 = 59 %


class CleanSaid(unittest.TestCase):
    """What a clean answers an agent: the layers made now, what waits for Manga LaMa, and, with no GPU worker of any
    kind connected, that nobody can redraw it now and what to tell the person."""

    def said(self, workers, waiting_after):
        import agent
        pg = agent._Page.__new__(agent._Page)
        do = lambda op: None  # noqa: E731
        do.waiting = lambda: waiting_after
        do.gpu_workers = workers
        pg.do, pg.c = do, None
        old = agent.P.tree
        agent.P.tree = lambda c: {'clean': {'children': []}}
        try:
            return pg.clean_said(set(), set(), 'erased')
        finally:
            agent.P.tree = old

    def test_no_worker_is_said_plainly(self):
        s = self.said(0, ['fragment_3_1'])
        self.assertIn('fragment_3_1 (waits for Manga LaMa', s)
        self.assertIn('NOBODY CAN REDRAW IT NOW', s)
        self.assertIn('open the Capikoma app on a PC with its GPU', s)

    def test_a_worker_connected_or_nothing_waiting_says_nothing_more(self):
        self.assertNotIn('NOBODY', self.said(2, ['fragment_3_1']))
        self.assertNotIn('NOBODY', self.said(None, ['fragment_3_1']))


class DropGiants(unittest.TestCase):
    """f1, SBR p026: a "balloon" over half a panel (its letter height 490 px) holding the real "SEE YOU LATER" one."""
    PANELS = {'2': [133, 1, 1498, 1252]}

    def items(self):
        return [
            {'kind': 'balloon', 'box': [143, 677, 868, 1243], 'text_box': [147, 722, 844, 1211], 'text': 'SEE\nYOU\nLATER\nKYOLMA!', 'panel': '2',
             'lines': [[306, 915, 393, 958], [306, 955, 393, 994], [280, 992, 408, 1032], [259, 1027, 438, 1070]], 'hint': {'letter_height': 490.0}},
            {'kind': 'balloon', 'box': [237, 829, 461, 1172], 'text_box': [253, 905, 442, 1078], 'text': '', 'lines': [], 'panel': '2', 'hint': {'letter_height': 31.0}},
            {'kind': 'balloon', 'box': [142, 220, 349, 629], 'text_box': [145, 287, 332, 614], 'text': 'WHA', 'panel': '2',
             'lines': [[177, 299, 274, 341], [175, 332, 303, 372]], 'hint': {'letter_height': 28.0}},
            {'kind': 'on_art', 'box': [436, 225, 607, 303], 'text_box': [436, 225, 607, 303], 'sfx': True, 'panel': '2', 'hint': {'letter_height': 82.0}},
        ]

    def test_the_giant_holding_another_item_goes_and_gives_it_its_text(self):
        given = self.items()
        got, dropped = page.drop_giants(given, self.PANELS)
        self.assertEqual([it['text_box'] for it in got], [[253, 905, 442, 1078], [145, 287, 332, 614], [436, 225, 607, 303]])
        self.assertEqual(got[0]['text'], 'SEE\nYOU\nLATER\nKYOLMA!')
        self.assertEqual(len(got[0]['lines']), 4)
        self.assertEqual(got[0]['hint']['letter_height'], 31.0)
        self.assertEqual(len(dropped), 1)
        self.assertIn('read twice', dropped[0]['why'])
        self.assertEqual(given[1]['text'], '', 'the items given are not changed (detect\'s cache)')

    def test_a_box_far_larger_than_its_lines_is_cut_to_them(self):
        it = {'kind': 'on_art', 'box': [100, 100, 900, 1100], 'text_box': [100, 100, 900, 1100], 'panel': '2',
              'lines': [[300, 400, 420, 440], [300, 440, 430, 480]], 'hint': {'letter_height': 900.0}}
        got, dropped = page.drop_giants([it], self.PANELS)
        self.assertEqual(dropped, [])
        self.assertEqual(got[0]['text_box'], [300, 400, 430, 480])
        self.assertEqual(got[0]['box'], [300, 400, 430, 480])
        self.assertLess(got[0]['hint']['letter_height'], 40)

    def test_right_items_and_sound_effects_stay_as_they_are(self):
        it = self.items()[2:]
        self.assertEqual(page.drop_giants(it, self.PANELS), (it, []))
        sfx = {'kind': 'on_art', 'box': [0, 0, 1000, 1000], 'text_box': [0, 0, 1000, 1000], 'sfx': True, 'hint': {'letter_height': 700}}
        self.assertEqual(page.drop_giants([sfx, it[0]], self.PANELS)[0][0], sfx)
        # a real balloon with a small proposal inside, or lines of its own elsewhere, stays
        big = {'kind': 'balloon', 'box': [0, 0, 600, 600], 'text_box': [0, 0, 600, 600], 'lines': [[0, 0, 600, 300], [0, 300, 600, 600]]}
        small = {'kind': 'on_art', 'box': [10, 10, 40, 40], 'text_box': [10, 10, 40, 40], 'sure': False}
        self.assertEqual(len(page.drop_giants([big, small])[0]), 2)
        self.assertEqual(len(page.drop_giants([big, dict(small, sure=True)])[0]), 2)


class OwnRegion(unittest.TestCase):
    def test_a_balloon_cut_in_two_by_its_line_of_letters_is_whole(self):
        g = np.full((300, 300), 255, np.uint8)
        cv2.ellipse(g, (150, 150), (60, 100), 0, 0, 360, 0, 3)
        g[120:150, 88:212] = 0  # (a line of letters from outline to outline: "RIGHT")
        r = page.own_region(g, [92, 120, 208, 175], [88, 48, 212, 252])
        y0, y1, x0, x1 = page.bbox_of(r)
        self.assertLess(y0, 70)
        self.assertGreater(y1, 230)

    def test_a_leak_through_the_tail_stays_out(self):
        g = np.zeros((900, 900), np.uint8)
        g[20:330, 20:330] = 255  # (a white panel on a dark page: the leak's)
        cv2.ellipse(g, (150, 150), (60, 80), 0, 0, 360, 0, 3)
        g[215:240, 175:200] = 255  # (the outline broken where its tail was)
        g[140:160, 120:180] = 0
        r = page.own_region(g, [120, 140, 180, 160], [90, 70, 210, 230])
        y0, y1, x0, x1 = page.bbox_of(r)
        self.assertLess(x1, 230)
        self.assertLess(y1, 250)


class HaloGround(unittest.TestCase):
    """halo_ground: black letters outlined thick in white on a black panel (q13) sit on black, not on their outline."""

    def letters(self, img, color, thick):
        m = np.zeros(img.shape[:2], np.uint8)
        cv2.putText(m, 'NOTE', (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 3, 255, thick)
        return m

    def test_the_outline_is_no_ground_and_black_all_round_is_filled(self):
        img = np.zeros((260, 520, 3), np.uint8)
        ink = self.letters(img, 0, 10)
        img[cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0] = 255  # (the white outline)
        img[ink > 0] = 0
        near = page.plain_ground(img, cv2.dilate(ink, np.ones((15, 15), np.uint8)) // 255, 1)
        self.assertEqual(near['color'].tolist(), [255, 255, 255])  # (what the fill took for the ground)
        got = page.halo_ground(img, ink, near)
        self.assertIsNotNone(got)
        self.assertEqual(got['color'].round().tolist(), [0, 0, 0])
        self.assertTrue(got['flat'])
        # (the whole outline in it: nothing white is left outside it)
        self.assertEqual(int(((img[..., 0] > 128) & (got['halo'] == 0)).sum()), 0)

    def test_a_face_beside_it_makes_it_unsure(self):
        img = np.zeros((260, 520, 3), np.uint8)
        img[:, 300:] = 255  # (a white face where the letters end)
        ink = self.letters(img, 0, 10)
        img[cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0] = 255
        img[ink > 0] = 0
        near = page.plain_ground(img, cv2.dilate(ink, np.ones((15, 15), np.uint8)) // 255, 1)
        got = page.halo_ground(img, ink, near)
        self.assertIsNotNone(got)
        self.assertFalse(got['flat'])

    def test_letters_in_a_white_balloon_keep_their_white(self):
        img = np.zeros((300, 600, 3), np.uint8)
        cv2.ellipse(img, (290, 130), (260, 120), 0, 0, 360, (255, 255, 255), -1)
        ink = self.letters(img, 0, 8)
        img[ink > 0] = 0
        near = page.plain_ground(img, cv2.dilate(ink, np.ones((15, 15), np.uint8)) // 255, 1)
        self.assertIsNone(page.halo_ground(img, ink, near))


class InArt(unittest.TestCase):
    """Lettering drawn in the art that stays (q13: the "DEATH NOTE" logo on the notebook, the dictionary page)."""
    RULES = {'obra': {'idioma_original': 'en'},
             'traduccion': ['PRO-KIRA y ANTI-KIRA no se traducen ni se limpian, en ningún idioma ni capítulo.'],
             'glosario': [{'original': 'Death Note', 'traduccion': 'Death Note', 'contexto': 'no se traduce'},
                          {'original': 'notebook', 'traduccion': 'libreta'},
                          {'original': 'PRO-KIRA / ANTI-KIRA', 'traduccion': 'PRO-KIRA / ANTI-KIRA', 'contexto': 'NO se traducen ni se limpian'}]}

    def test_the_rules_terms(self):
        keep, same = page.art_terms(self.RULES)
        self.assertEqual(keep, {'PROKIRA', 'ANTIKIRA'})
        self.assertEqual(same, {'DEATHNOTE'})

    def test_a_logo_a_printed_page_and_the_rules_signs_stay(self):
        it = lambda text, **kw: {'kind': 'on_art', 'text': text, 'text_box': [0, 0, 9, 9], **kw}
        self.assertIn('drawn object', page.in_art(it('DEATH NOTE', sure=False), self.RULES, True))
        self.assertIn('another script', page.in_art(it('death\n1死，死亡，死\n2.殺人，殺\nDEATH:', kind='balloon'), self.RULES, True))
        self.assertIn('rules', page.in_art(it('PRO-KIRA', sure=True), self.RULES, True))
        # (dialogue, a sound effect, a title lettered in its box, Japanese on a Japanese raw: lettering to replace)
        self.assertIsNone(page.in_art(it('DEATH NOTE... A NOTE-BOOK OF DEATH!'), self.RULES, True))
        self.assertIsNone(page.in_art(it('DEATH NOTE', sfx=True), self.RULES, True))
        self.assertIsNone(page.in_art(it('DEATH NOTE', sure=True, hint={'angle': 0}), self.RULES, True))
        self.assertIsNone(page.in_art(it('死亡，死\n殺人，殺'), {}, False))
        # (a name kept untranslated is lettered all the same: Hiyoku p021's "...OI, SHINING FINGER..." went unlettered)
        kept = {'glosario': [{'original': 'SHINING FINGER', 'traduccion': 'SHINING FINGER', 'contexto': 'apodo que Okabe da a Luka; se queda como está'}]}
        self.assertIsNone(page.in_art(it('...OI,\nSHINING\nFINGER...', kind='balloon', sure=True), kept, True))

    def test_by_its_look_with_no_rules(self):
        logo = {'kind': 'on_art', 'text': 'DEATH NOTE', 'sure': False, 'hint': {'angle': -15.5}}
        said = {'kind': 'on_art', 'text': 'DEATH\nNOTE...\nA\nNOTE-\nBOOK'}
        self.assertTrue(page.logo_look(logo, [logo, said]))
        self.assertFalse(page.logo_look(logo, [logo]))
        # (a sound effect said twice is no logo; nor a level line)
        twirl = {'kind': 'on_art', 'text': 'TWIRL', 'sure': False, 'hint': {'angle': -14}}
        self.assertFalse(page.logo_look(twirl, [twirl, {'kind': 'balloon', 'text': 'IT IS DONE...\nTWIRLTWIRL'}]))
        self.assertFalse(page.logo_look(dict(logo, hint={'angle': 0}), [logo, said]))

    def test_a_sign_read_in_pieces_is_known(self):
        # (yeo p001: "ASTON MACHAN HERE" on a board behind the balloons, read as big unsure sound effects)
        def it(text, lh, sure=True, sfx=None, angle=0.0):
            return {'kind': 'on_art', 'text': text, 'sure': sure, 'sfx': sfx, 'hint': {'letter_height': lh, 'angle': angle}}
        page_ = [it("IT'S\nASTON\nMACHAN", 31), it('GOOD\nMORNING', 29), it("AS I\n'HONOHI\nNo GooD.\nHERE", 35), it('LOOKS LIKE\nMA-CHAN', 42)]
        achan, on, here = it('ACHAN', 124, False, True), it('ON', 94, False, True), it('MA\nHERE', 99, False, True, 13.5)
        items = page_ + [achan, on, here]
        for x in (achan, on, here):
            self.assertIsNone(page.in_art(x, {}, True, None, items))
            self.assertTrue(page.drawn_sign(x, items))
        # (no anchor on the page: a big "ON" alone is a sound effect; a sound effect's own word, not said, neither)
        self.assertFalse(page.drawn_sign(on, page_ + [on]))
        self.assertFalse(page.drawn_sign(it('BOOOM', 120, False, True), items + [it('BOOOM', 120, False, True)]))
        # (dialogue-sized letters, or a sure item, are lettering to replace)
        self.assertFalse(page.drawn_sign(it('MACHAN', 40, False), items))
        self.assertFalse(page.drawn_sign(it('ACHAN', 124, True), items))


class DrawingProposals(unittest.TestCase):
    """What detect never proposes: the code's small light regions without an ellipsis' dots (DN p002's rooftops,
    a finger), a building's window grid (DN p002's tower, the OCR reading junk)."""
    def test_dots_are_kept_lines_are_not(self):
        g = np.full((30, 60), 255, np.uint8)
        for x in (10, 25, 40):
            cv2.circle(g, (x, 15), 3, 0, -1)
        self.assertTrue(page.dots_marks(g, [0, 0, 60, 30]))
        g = np.full((30, 60), 255, np.uint8)
        cv2.line(g, (0, 5), (59, 9), 0, 1); cv2.line(g, (5, 20), (40, 20), 0, 1); cv2.rectangle(g, (20, 10), (27, 16), 0, 1)
        self.assertFalse(page.dots_marks(g, [0, 0, 60, 30]))
        self.assertFalse(page.dots_marks(np.full((30, 60), 200, np.uint8), [0, 0, 60, 30]))

    def test_the_marks_the_ocr_lost_are_read_on_the_ink(self):
        # (FP p002: «HAAH...» down a column, read HAAH; a line «HER...» read HER.; Hiyoku p021: a «...?» balloon read nothing)
        g = np.full((300, 300), 255, np.uint8)
        for i in range(4):
            cv2.rectangle(g, (40, 20 + 40 * i), (66, 50 + 40 * i), 0, -1)
        for x in (41, 53, 65):
            cv2.circle(g, (x, 190), 3, 0, -1)
        it = {'kind': 'balloon', 'lines': [[38, 18, 68, 172]], 'text': 'HAAH', 'text_box': [30, 10, 80, 210]}
        self.assertEqual(page.read_marks(g, it, 30), 'HAAH...')
        g = np.full((100, 300), 255, np.uint8)
        for x in (20, 45, 70):
            cv2.rectangle(g, (x, 30), (x + 18, 60), 0, -1)
        for x in (98, 110, 122):
            cv2.circle(g, (x, 57), 3, 0, -1)
        it = {'kind': 'balloon', 'lines': [[18, 28, 100, 62]], 'text': 'HER.', 'text_box': [10, 20, 140, 70]}
        self.assertEqual(page.read_marks(g, it, 30), 'HER...')
        self.assertIsNone(page.read_marks(g, dict(it, text='HER...'), 30), 'what the OCR read stays')
        # (a hyphen or a comma after the letters is no ellipsis)
        g2 = np.full((100, 300), 255, np.uint8)
        for x in (20, 45, 70):
            cv2.rectangle(g2, (x, 30), (x + 18, 60), 0, -1)
        cv2.rectangle(g2, (96, 43), (110, 47), 0, -1)
        self.assertIsNone(page.read_marks(g2, dict(it, text='BROTH-'), 30))
        g = np.full((140, 100), 255, np.uint8)
        for y in (20, 32, 44):
            cv2.circle(g, (50, y), 3, 0, -1)
        cv2.ellipse(g, (50, 70), (6, 7), 0, 180, 360, 0, 2)
        cv2.line(g, (56, 70), (50, 80), 0, 2); cv2.line(g, (50, 80), (50, 88), 0, 2)
        cv2.circle(g, (50, 96), 2, 0, -1)
        it = {'kind': 'balloon', 'lines': [], 'text': '', 'text_box': [10, 5, 90, 120]}
        self.assertEqual(page.read_marks(g, it, 30), '...?')
        # (letters it can't read: nothing said)
        cv2.rectangle(g, (14, 100), (30, 115), 0, -1)
        self.assertIsNone(page.read_marks(g, it, 30))

    def test_a_row_of_dots_alone_over_or_under_the_words_is_a_line(self):
        # (FP p001: «...\nBROTH-\nER!» read BROTH- ER!, its dots left on the clean and out of the guion)
        g = np.full((200, 200), 255, np.uint8)
        for y in (80, 115):
            for x in (60, 85, 110):
                cv2.rectangle(g, (x, y), (x + 18, y + 28), 0, -1)
        for x in (80, 92, 104):
            cv2.circle(g, (x, 65), 3, 0, -1)
        it = {'kind': 'balloon', 'box': [20, 20, 180, 180], 'lines': [[58, 78, 130, 110], [58, 113, 130, 145]], 'text': 'BROTH-\nER!', 'text_box': [58, 78, 130, 145]}
        rows = page.dot_lines(g, it)
        self.assertEqual(len(rows), 1)
        self.assertLess(rows[0][3], 78)
        # (dots far from the words, the tone around: none)
        g2 = np.full((200, 200), 255, np.uint8)
        for y in (80, 115):
            for x in (60, 85, 110):
                cv2.rectangle(g2, (x, y), (x + 18, y + 28), 0, -1)
        for x in (150, 162, 174):
            cv2.circle(g2, (x, 165), 3, 0, -1)
        self.assertEqual(page.dot_lines(g2, it), [])

    def test_a_window_grid_and_not_strewn_marks(self):
        g = np.full((400, 200), 255, np.uint8)
        for r in range(20):
            for c in range(10):
                x, y = 10 + c * 18 + r, 10 + r * 19  # (sheared: a building in perspective)
                g[y:y + 8, x:x + 5] = 0
        self.assertTrue(page.window_grid(g, [0, 0, 200, 400]))
        # (marks of one size strewn about, a screentone's specks: no grid)
        t = np.full((400, 200), 255, np.uint8)
        for x, y in np.random.default_rng(3).integers(0, 190, (200, 2)) * [1, 2]:
            t[y:y + 8, x:x + 5] = 0
        self.assertFalse(page.window_grid(t, [0, 0, 200, 400]))


class Handwritten(unittest.TestCase):
    def test_small_letters_at_an_angle_are_handwriting(self):
        q = [0, 1901, 207, 1776, 239, 1834, 20, 1959]  # (q13's "XX Day-XXth", -31 degrees)
        it = {'kind': 'on_art', 'text': 'xX Day-XXth\nI was bullied by\n[?]\nE-ji Oqawa', 'quads': [q, q]}
        self.assertTrue(page.handwritten(it))
        self.assertFalse(page.handwritten(dict(it, quads=None)))  # (level: a printed line in small letters)
        self.assertFalse(page.handwritten(dict(it, text='I WAS BULLIED BY')))  # (capitals: lettering)
        self.assertFalse(page.handwritten(dict(it, kind='balloon')))

    def test_outlined_letters_at_an_angle_are_a_caption(self):
        # (H1-1's "Excitement" under a わい, tilted -11 degrees: light letters in a dark outline, display lettering)
        it = {'kind': 'on_art', 'text': 'Excitement', 'text_box': [264, 782, 428, 841], 'hint': {'angle': -11.0}}
        raw = np.full((900, 500, 3), 255, np.uint8)
        import sfxfit
        from unittest import mock
        with mock.patch.object(sfxfit, 'letters_mask', lambda raw, box: (None, (0, 0), True)):
            self.assertFalse(page.handwritten(it, raw))
        with mock.patch.object(sfxfit, 'letters_mask', lambda raw, box: (None, (0, 0), False)):
            self.assertTrue(page.handwritten(it, raw))
        self.assertTrue(page.handwritten(it))  # (no raw: by its look alone, as before)

    def test_a_ruled_page_is_no_outline(self):
        # (DN p001's diary: thin dark hand letters between ruled lines closed by the panel's border; what the ink
        # encloses is no letter's fill)
        raw = np.full((300, 600, 3), 255, np.uint8)
        cv2.rectangle(raw, (2, 2), (597, 297), (0, 0, 0), 3)
        for y in range(40, 300, 50):
            cv2.line(raw, (0, y + 60), (600, y - 60), (0, 0, 0), 2)
        cv2.putText(raw, 'I was bullied by', (60, 170), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.4, (0, 0, 0), 2)
        q = [40, 200, 440, 60, 460, 110, 60, 250]
        it = {'kind': 'on_art', 'text': 'xX Day-XXth\nI was bullied by', 'text_box': [20, 40, 580, 280], 'quads': [q, q]}
        self.assertTrue(page.handwritten(it, raw))


class TiltedUnread(unittest.TestCase):
    def test_the_line_the_ocr_skipped_between_tilted_lines(self):
        g = np.full((600, 700), 255, np.uint8)
        M = cv2.getRotationMatrix2D((350, 300), 25, 1.0)  # (rising to the right)
        lines = []
        for k, y in enumerate((150, 220, 290, 360)):
            t = np.full((600, 700), 255, np.uint8)
            cv2.putText(t, 'Nakamura Doru' if k == 2 else 'I was bullied', (150, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3)
            g = np.minimum(g, cv2.warpAffine(t, M, (700, 600), borderValue=255))
            pts = np.array([[150, y - 34], [440, y - 34], [440, y + 6], [150, y + 6]], np.float64)
            lines.append([int(v) for p in pts @ M[:, :2].T + M[:, 2] for v in p])
        # (the OCR read lines 1, 2 and 4: the third is found where it is)
        got = page.tilted_unread(g, [lines[0], lines[1], lines[3]])
        self.assertEqual(len(got), 1)
        q, b = got[0]
        cx, cy = page.ocr.quad_frame(q)[:2]
        mid = page.ocr.quad_frame(lines[2])
        self.assertLess(abs(cx - mid[0]) + abs(cy - mid[1]), 40)
        # (every line read: nothing more)
        self.assertEqual(page.tilted_unread(g, lines), [])
        # (an empty gap: no line)
        g2 = g.copy()
        q2 = np.array(lines[2], np.float64).reshape(-1, 2)
        cv2.fillPoly(g2, [np.int32(q2.mean(0) + 1.4 * (q2 - q2.mean(0)))], 255)
        self.assertEqual(page.tilted_unread(g2, [lines[0], lines[1], lines[3]]), [])


class TiltedZone(unittest.TestCase):
    def test_a_tilted_line_is_its_quad_grown_not_its_upright_box(self):
        q = [124, 2000, 610, 1748, 634, 1800, 148, 2052]  # (q13's "C-o Nakamura, D-rou", 27 degrees)
        it = {'lines': [[124, 1748, 634, 2052]] * 2, 'quads': [q, q]}
        self.assertTrue(page.tilted_zone(it))
        g = page.grown_quad(q)
        m = page.zone_mask([g], 1, (2400, 900)) > 0
        self.assertLess(m.sum(), 0.45 * 510 * 304)  # (the upright box: twice as much, the hand and pen in it)
        self.assertTrue(m[1900, 380] and not m[1780, 200])  # (the line's middle in, the corner over the art out)
        self.assertFalse(page.tilted_zone({'lines': [[0, 0, 9, 9]], 'quads': [[0, 0, 9, 0, 9, 9, 0, 9]]}))


class HideInShapes(unittest.TestCase):
    """q14: a text behind a wall hidden with a hard mask that cuts its outline too; a see-through balloon's stays soft."""

    class Rec:
        def __init__(self):
            self.calls = []

        def run(self, cmd, **kw):
            self.calls.append((cmd, kw))

    def test_a_hard_mask_has_no_feather_and_hides_the_outline(self):
        c = self.Rec()
        self.assertTrue(page.hide_in_shapes(c, 7, [[0, 0, 10, 0, 10, 10]], 2, 100, 0.0, hard=True))
        edit = next(kw for cmd, kw in c.calls if cmd == 'layer.layerMask.edit')
        self.assertEqual(edit['feather'], 0.0)
        self.assertIn(('layer.layerStyle.blendingOptions', {'layer': 7, 'layerMaskHidesEffects': True}), c.calls)
        self.assertEqual(c.calls[0][1]['points'], [[0, 0], [20, 0], [20, 20]])

    def test_a_soft_mask_keeps_its_feather_and_outline(self):
        c = self.Rec()
        page.hide_in_shapes(c, 7, [[0, 0, 10, 0, 10, 10]], 1, 65, 2.0)
        self.assertEqual(next(kw for cmd, kw in c.calls if cmd == 'layer.layerMask.edit')['feather'], 2.0)
        self.assertNotIn('layer.layerStyle.blendingOptions', [cmd for cmd, _ in c.calls])

    def test_no_shape_no_mask(self):
        c = self.Rec()
        self.assertFalse(page.hide_in_shapes(c, 7, [[0, 0]], 1, 65, 2.0))
        self.assertEqual(c.calls, [])


class LetteringBalloon(unittest.TestCase):
    """detect's proposals in a balloon (sure: false) that are lettering all the same (sbr2 p002's last "HAH")."""

    def page_(self, ground=(40, 50, 45), fill=(255, 255, 255), letters=True):
        img = np.full((600, 600, 3), ground, np.uint8)
        cv2.ellipse(img, (300, 300), (17, 21), 0, 0, 360, (0, 0, 0), -1)
        cv2.ellipse(img, (300, 300), (15, 19), 0, 0, 360, fill, -1)
        if letters:
            cv2.putText(img, 'HAH', (286, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (40, 30, 150), 1)
        it = {'n': 11, 'kind': 'balloon', 'sure': False, 'text_box': [285, 293, 315, 308], 'balloon_box': [283, 279, 318, 322]}
        return img, it

    def test_a_small_closed_light_balloon_with_ink_is_lettering(self):
        img, it = self.page_()
        self.assertTrue(page.lettering_balloon(img, it))

    def test_no_ink_no_balloon_box_or_dark_inside_is_not(self):
        img, it = self.page_(letters=False)
        self.assertFalse(page.lettering_balloon(img, it))
        img, it = self.page_()
        self.assertFalse(page.lettering_balloon(img, dict(it, balloon_box=None)))
        self.assertFalse(page.lettering_balloon(img, dict(it, kind='on_art')))
        img, it = self.page_(fill=(120, 120, 120))
        self.assertFalse(page.lettering_balloon(img, it))

    def test_a_light_patch_of_the_drawing_open_to_the_page_is_not(self):
        # (the light ground runs out of the balloon's box: no closed balloon, lines of the art on it)
        img, it = self.page_(ground=(255, 255, 255))
        cv2.line(img, (288, 300), (312, 300), (0, 0, 0), 2)
        self.assertFalse(page.lettering_balloon(img, dict(it, balloon_box=[290, 290, 310, 310])))


class UprightLines(unittest.TestCase):
    """H2c-4's narration: CC Wild Words leaned -10° (transform c = tan 10°), centred, 11 lines 92.5 pt apart."""
    W = [357.2, 238.6, 111.5, 313.2, 221.5, 167.2, 294.7, 510.7, 352.6, 157.7, 368.5]

    def info(self, t=(1.0, 0.0, 0.176327, 1.0, 1217.7, 382.0), align='Center', x0=None, shape='Point'):
        x0 = x0 or [-w / 2 for w in self.W]
        return {'shape': shape, 'pxPerPt': 1.0, 'transform': list(t),
                'paragraphs': [{'start': 0, 'end': 69, 'style': {'align': align}}],
                'lines': [{'baseline': 92.5 * i, 'x0': a, 'x1': a + w, 'start': 0, 'end': 1} for i, (a, w) in enumerate(zip(x0, self.W))]}

    def middles(self, inf, p):
        # each line's middle on the page (text units, the transform's x row on (x, baseline)), indents set, moved
        t = inf['transform']
        return [t[0] * (ind + w / 2) + t[2] * 92.5 * i + p['move'][0] for i, (ind, w) in enumerate(zip(p['indents'], self.W))]

    def test_a_leaned_centred_text_stands_its_lines_middles_on_one_axis(self):
        inf = self.info(); p = page.upright_plan(inf)
        m = self.middles(inf, p)
        self.assertLess(max(m) - min(m), 0.01)
        # (kept where the block was: the mean of its lines' middles before)
        self.assertAlmostEqual(m[0], float(np.mean([0.176327 * 92.5 * i for i in range(11)])), places=2)
        self.assertGreaterEqual(min(p['indents']), 0)

    def test_set_again_it_is_left_as_it_is(self):
        inf = self.info(); p = page.upright_plan(inf)
        inf2 = self.info(align='Left', x0=p['indents'])
        inf2['transform'][4] += p['move'][0]
        self.assertEqual(page.lines_align(inf2), 'center')
        p2 = page.upright_plan(inf2, 'center')
        self.assertEqual(p2['indents'], p['indents'])
        self.assertLess(abs(p2['move'][0]) + abs(p2['move'][1]), 0.01)

    def test_a_leaned_left_text_starts_its_lines_on_one_axis(self):
        inf = self.info(align='Left', x0=[0.0] * 11); p = page.upright_plan(inf, 'left')
        starts = [ind + 0.176327 * 92.5 * i for i, ind in enumerate(p['indents'])]
        self.assertLess(max(starts) - min(starts), 0.01)

    def test_upright_one_line_or_a_box_has_nothing_to_set(self):
        self.assertIsNone(page.upright_plan(self.info(t=(1, 0, 0, 1, 0, 0))))
        self.assertIsNone(page.upright_plan(self.info(shape='Box')))
        one = self.info(); one['lines'] = one['lines'][:1]
        self.assertIsNone(page.upright_plan(one))

    def test_a_turned_text_is_upright_in_its_own_frame(self):
        # (turned 20°, no lean: its lines already stand on its turned axis)
        a = np.radians(20)
        self.assertAlmostEqual(page.lines_lean(self.info(t=(np.cos(a), np.sin(a), -np.sin(a), np.cos(a), 0, 0))), 0.0, places=6)


class HealFaces(unittest.TestCase):
    def test_a_face_read_back_as_an_unknown_family_is_set_again(self):
        # (LQ5's sbr p002: CCDashDecent Bold Italic reopened as "CCDashDecent " with no style, drawn upright in a
        # fallback; sbr p001's CCGeekSpeak Bold with no style; their PostScript names still name the faces)
        runs = {7: {'font_family': 'Dash ', 'font_style': '', 'postscript_name': 'Dash-BoldItalic'},
                8: {'font_family': 'Dash', 'font_style': 'Light', 'postscript_name': 'Dash-Light'},
                9: {'font_family': 'Dash', 'font_style': '', 'postscript_name': 'Dash-BoldItalic'}}
        set_ = []

        class C:
            def inspect(self):
                return {'layers': [{'kind': 'Group', 'name': 'lang_es', 'id': 1, 'children': [
                    {'id': 7, 'name': 'fragment_1_1', 'kind': 'Type'}, {'id': 8, 'name': 'fragment_2_1', 'kind': 'Type'},
                    {'id': 9, 'name': 'fragment_3_1', 'kind': 'Type'}]}]}

            def run(self, command, **kw):
                if command == 'type.info':
                    return {'runs': [{'style': runs[kw['layer']]}]}
                set_.append((kw['layer'], kw.get('font'), kw.get('fontStyle')))
        idx = [('Dash', 'D:/biblioteca/fuentes/Dash-Light.ttf'), ('Dash', 'D:/biblioteca/fuentes/Dash-BoldItalic.ttf')]
        with mock.patch.object(page, 'font_index', return_value=idx), \
                mock.patch.object(page, '_ps_name', side_effect=lambda p: os.path.splitext(os.path.basename(p))[0]), \
                mock.patch.object(page, 'library_face', side_effect=lambda p: ('Dash', 'Bold Italic' if 'Bold' in p else 'Light')):
            self.assertEqual(page.heal_faces(C(), log=lambda *a: None), ['fragment_1_1', 'fragment_3_1'])
        self.assertEqual(set_, [(7, 'Dash', 'Bold Italic'), (9, 'Dash', 'Bold Italic')])


class HealFacesByRun(unittest.TestCase):
    def test_a_word_in_another_face_keeps_it(self):
        # (Fire Punch c007 p167: «DE VERDADE» in CC Wild Words Italic went back to New Wild Words on every reopening)
        runs = [{'start': 0, 'end': 69, 'style': {'font_family': 'New', 'font_style': '', 'postscript_name': 'New-Regular'}},
                {'start': 69, 'end': 79, 'style': {'font_family': 'CC', 'font_style': '', 'postscript_name': 'CC-Italic'}}]
        set_ = []

        class C:
            def inspect(self):
                return {'layers': [{'kind': 'Group', 'name': 'lang_pt', 'id': 1, 'children': [{'id': 7, 'name': 'fragment_5_1', 'kind': 'Type'}]}]}

            def run(self, command, **kw):
                if command == 'type.info':
                    return {'runs': runs}
                set_.append((kw.get('range'), kw.get('font'), kw.get('fontStyle')))
        idx = [('New', 'D:/biblioteca/fuentes/New-Regular.ttf'), ('CC', 'D:/biblioteca/fuentes/CC-Italic.ttf')]
        with mock.patch.object(page, 'font_index', return_value=idx), \
                mock.patch.object(page, '_ps_name', side_effect=lambda p: os.path.splitext(os.path.basename(p))[0]), \
                mock.patch.object(page, 'library_face', side_effect=lambda p: ('CC', 'Italic') if 'CC' in p else ('New', 'Regular')):
            page.heal_faces(C(), log=lambda *a: None)
        self.assertEqual(set_, [([0, 69], 'New', 'Regular'), ([69, 79], 'CC', 'Italic')])


class EmptyTwins(unittest.TestCase):
    """Fire Punch p010: one balloon listed twice, once with no words."""
    def test_an_empty_item_on_a_read_items_letters_goes(self):
        read = {'n': 6, 'text': "...LET'S\nTRAVEL", 'text_box': [303, 1186, 492, 1428]}
        empty = {'n': 5, 'text': '', 'text_box': [299, 1175, 500, 1439]}
        self.assertEqual(page.empty_twins([empty, read]), [0])

    def test_what_stands_alone_or_was_seen_stays(self):
        read = {'text': 'OKAY!', 'text_box': [686, 1983, 780, 2029]}
        alone = {'text': '', 'text_box': [100, 100, 200, 160]}
        unread = {'text': '[?]', 'text_box': [690, 1985, 778, 2027]}
        dots = {'text': '...', 'text_box': [690, 1985, 778, 2027]}
        self.assertEqual(page.empty_twins([read, alone, unread, dots]), [])


class Folio(unittest.TestCase):
    """Fire Punch p006's «10» and p010's «14»: the book's page number stays as printed."""
    def test_a_number_alone_outside_the_panels_is_the_pages(self):
        it = {'kind': 'on_art', 'text': '14', 'panel': None, 'text_box': [1563, 2310, 1609, 2351], 'hint': {'angle': 0.0}}
        self.assertTrue(page.folio(it))
        self.assertIn("page's number", page.in_art(it, {}, True, ((), ()), [it]))

    def test_a_number_in_a_panel_or_a_word_is_lettering(self):
        base = {'kind': 'on_art', 'text': '14', 'panel': None, 'hint': {'angle': 0.0}}
        for other in ({'panel': 3}, {'text': '14!'}, {'text': 'BOP'}, {'kind': 'balloon'}, {'sfx': True}, {'text': '1984'}, {'hint': {'angle': 20.0}}):
            self.assertFalse(page.folio(dict(base, **other)), other)


class ReadTranslates(unittest.TestCase):
    def test_a_block_changed_after_the_reading_loses_its_translation(self):
        # (the reading translates in the same call; a block the code split or joined is translated apart)
        bl = [{'source': 'HELLO', '_tr_src': 'HELLO', 'es': 'hola'}, {'source': 'THE START,', '_tr_src': 'THE START, AT LEAST.', 'es': 'LA SALIDA, AL MENOS.'},
              {'source': 'NEW', 'es': ''}]
        self.assertEqual(page.keep_read_translations(bl, ['es']), (1, 1))
        self.assertEqual(bl[0]['es'], 'HOLA')
        self.assertNotIn('es', bl[1])
        self.assertTrue(all('_tr_src' not in b for b in bl))


class HeightSplits(unittest.TestCase):
    def test_a_title_over_its_narration_is_two_items_a_balloon_stays_whole(self):
        # (SBR p121: "#4 SEPTEMBER 25, 1890 / - 3 HOURS TO START" over "Early Morning, …", one white box for both)
        title_and_text = {'n': 5, 'kind': 'on_art', 'lines': [[48, 39, 522, 75], [130, 95, 538, 134], [154, 140, 296, 170], [114, 171, 350, 196], [179, 197, 273, 224],
                                                               [147, 227, 306, 253], [156, 258, 296, 281], [142, 285, 312, 312]],
                          'text': '#4 SEPTEMBER 25, 1890\n- 3 HOURS TO START\nEarly Morning,\nSeptember 25, 1890\n7:06 A.M.\nThe Steel Ball Run Race\nstarts in three hours.\n"San Diego West Beach"'}
        balloon = dict(title_and_text, n=1, kind='balloon')
        even = {'n': 2, 'kind': 'on_art', 'lines': [[0, 0, 100, 20], [0, 25, 100, 44]], 'text': 'SOME WORDS HERE\nAND MORE WORDS'}
        sound = dict(title_and_text, n=3, text='[?]\nTGUSSMS2WEAVS')
        got = page.height_splits([title_and_text, balloon, even, sound])
        self.assertEqual(got, [(5, [[48, 39, 538, 134], [114, 140, 350, 312]])])


class DotsBalloonColumns(unittest.TestCase):
    """p042: «... / O / ...» balloons, a letter a line, and the end of a word cut over balloons."""

    def test_dot_lines_are_no_columns(self):
        b = {'box': [859, 1460, 911, 1563], 'kind': 'bubble', 'role': 'dialogue', 'source': '...\nO\n...'}
        self.assertIsNone(page.columns_of(b, '...\nNO\n...'))

    def test_a_short_word_between_dot_lines_is_a_column(self):
        b = {'box': [859, 1460, 911, 1563], 'kind': 'bubble', 'role': 'dialogue', 'source': '...\nO\n...'}
        self.assertEqual(page.column_text(b, '...\nNO\n...'), '...\nN\nO\n...')

    def test_twins_give_the_longer_text_to_the_roomier_balloon(self):
        small = {'box': [859, 1460, 911, 1563], 'kind': 'bubble', 'source': '...\nO\n...', 'es': '...\nNO\n...'}
        big = {'box': [700, 1400, 790, 1560], 'kind': 'bubble', 'source': '...\nO\n...', 'es': '...\nO\n...'}
        page.roomier_twins([small, big], ['es'], log=lambda *a: None)
        self.assertEqual((big['es'], small['es']), ('...\nNO\n...', '...\nO\n...'))


class OpeningMarks(unittest.TestCase):
    def test_a_question_gets_its_opening_mark_past_the_dots(self):
        bl = [{'es': '...\nMUERES?'}]
        page.opening_marks(bl, log=lambda *a: None)
        self.assertEqual(bl[0]['es'], '...\n¿MUERES?')

    def test_a_question_opened_in_another_balloon_is_left(self):
        bl = [{'es': '¿POR QUÉ NO'}, {'es': 'TE MUERES?'}]
        page.opening_marks(bl, log=lambda *a: None)
        self.assertEqual(bl[1]['es'], 'TE MUERES?')

    def test_only_the_last_sentence_is_asked(self):
        bl = [{'es': 'HOLA. VIENES?'}]
        page.opening_marks(bl, log=lambda *a: None)
        self.assertEqual(bl[0]['es'], 'HOLA. ¿VIENES?')


class SolidLetters(unittest.TestCase):
    def test_letters_apart_over_hatching_come_out_one_each(self):
        import numpy as np, cv2
        img = np.full((300, 700), 255, np.uint8)
        for k in range(1, 700, 6):  # hatching
            cv2.line(img, (k, 0), (k - 150, 300), 0, 1)
        for i in range(5):  # five solid letters, apart
            cv2.rectangle(img, (40 + i * 130, 90), (120 + i * 130, 200), 0, -1)
        got = page.solid_letters(img, [30, 80, 650, 210], 5)
        self.assertIsNotNone(got)
        self.assertEqual(len(got), 5)
        self.assertLess(got[0][0], got[1][0])


class StammerMark(unittest.TestCase):
    def test_a_stammered_one_word_question_gets_its_mark(self):
        bl = [{'es': '¿POR QUÉ... NO...'}, {'es': '...\nMUERES?'}, {'es': 'TE MUERES?'}]
        page.opening_marks(bl, log=lambda *a: None)
        self.assertEqual([b['es'] for b in bl[1:]], ['...\n¿MUERES?', 'TE MUERES?'])


class ShortShoutColumn(unittest.TestCase):
    def test_a_short_shout_of_two_words_stays_a_column(self):
        b = {'box': [1232, 2133, 1285, 2331], 'kind': 'bubble', 'role': 'shout', 'source': 'WHY?'}
        self.assertEqual(page.column_text(b, '¿POR QUÉ?'), '¿\nP\nO\nR\nQ\nU\nÉ\n?')

    def test_dialogue_words_stay_words(self):
        b = {'box': [1232, 2133, 1285, 2331], 'kind': 'bubble', 'role': 'dialogue', 'source': 'P\nL\nE\nA\nS\nE'}
        self.assertIsNone(page.column_text(b, 'POR FAVOR'))


class WordAndDots(unittest.TestCase):
    def test_a_short_word_with_its_dots_is_two_lines(self):
        self.assertEqual(page.word_and_dots('LU...'), ['LU', '...'])
        self.assertEqual(page.word_and_dots('LU\n...'), ['LU', '...'])
        self.assertEqual(page.word_and_dots('...O...'), ['...O...'])
        self.assertEqual(page.word_and_dots('HELLO...'), ['HELLO...'])


class SplitSoundMarks(unittest.TestCase):
    def test_the_second_half_of_a_sound_loses_its_opening_mark(self):
        bl = [{'role': 'sound', 'box': [237, 1468, 395, 1661], 'es': '¡PL'}, {'role': 'sound', 'box': [409, 2043, 920, 2473], 'es': '¡AF!'}]
        page.split_sound_marks(bl, log=lambda *a: None)
        self.assertEqual([b['es'] for b in bl], ['', '¡PLAF!'])  # (short: whole in the bigger, the owner's rule)

    def test_only_the_nearest_sound_is_its_end(self):
        bl = [{'role': 'sound', 'box': [0, 100, 200, 300], 'es': '¡BL'}, {'role': 'sound', 'box': [300, 100, 500, 300], 'es': 'AM!'},
              {'role': 'sound', 'box': [100, 900, 300, 1000], 'es': '¡CRUNCH!'}]
        page.split_sound_marks(bl, log=lambda *a: None)
        self.assertEqual(bl[2]['es'], '¡CRUNCH!')

    def test_a_sounds_inner_marks_go(self):
        bl = [{'role': 'sound', 'box': [0, 0, 10, 10], 'es': '¡TO¡C!'}]
        page.split_sound_marks(bl, log=lambda *a: None)
        self.assertEqual(bl[0]['es'], '¡TOC!')


class SideGroups(unittest.TestCase):
    def test_a_double_balloons_two_groups_split(self):
        b = {'kind': 'bubble', 'box': [1217, 2083, 1484, 2309], 'source': "I'M A\nBLESSED.\nI CAN\nMAKE\nIRON\nOUT OF\nNOTHING.",
             'read_lines': [[1380, 2083, 1462, 2114], [1350, 2116, 1484, 2146], [1241, 2145, 1329, 2176], [1243, 2179, 1326, 2210],
                            [1249, 2211, 1323, 2242], [1228, 2241, 1340, 2277], [1217, 2279, 1348, 2309]]}
        got = page.split_side_groups(b)
        self.assertEqual([g['source'] for g in got], ["I'M A\nBLESSED.", 'I CAN\nMAKE\nIRON\nOUT OF\nNOTHING.'])

    def test_a_centred_block_stays_one(self):
        b = {'kind': 'bubble', 'box': [0, 0, 200, 150], 'source': 'A\nBB\nCCC',
             'read_lines': [[80, 0, 120, 30], [70, 32, 130, 62], [60, 64, 140, 94]]}
        self.assertIsNone(page.split_side_groups(b))


class SplitSoundPartner(unittest.TestCase):
    def test_the_partner_is_the_nearest_that_closes(self):
        bl = [{'role': 'sound', 'box': [189, 1634, 287, 1738], 'es': '¡T'}, {'role': 'sound', 'box': [517, 1356, 693, 1480], 'es': '¡OC!'},
              {'role': 'sound', 'box': [178, 1906, 336, 1990], 'es': 'FSS'}]
        page.split_sound_marks(bl, log=lambda *a: None)
        self.assertEqual([b['es'] for b in bl], ['', '¡TOC!', 'FSS'])

    def test_a_sound_kept_as_the_raw_keeps_its_marks(self):
        bl = [{'role': 'sound', 'box': [0, 0, 10, 10], 'source': 'FSS', 'es': '¡FSS'}, {'role': 'sound', 'box': [50, 0, 60, 10], 'source': 'SSS', 'es': 'SSS!'}]
        page.split_sound_marks(bl, log=lambda *a: None)
        self.assertEqual([b['es'] for b in bl], ['FSS', 'SSS'])

    def test_a_chain_of_pieces_is_left_alone(self):
        bl = [{'role': 'sound', 'box': [609, 18, 907, 370], 'source': 'TH', 'es': '¡BA'}, {'role': 'sound', 'box': [608, 0, 1050, 821], 'source': 'A', 'es': '-'},
              {'role': 'sound', 'box': [341, 1121, 630, 1518], 'source': 'DU', 'es': 'DUM'}, {'role': 'sound', 'box': [865, 1411, 1059, 1679], 'source': 'MP', 'es': '!'}]
        page.split_sound_marks(bl, log=lambda *a: None)
        self.assertEqual([b['es'] for b in bl], ['¡BA', '-', 'DUM', '!'])

    def test_ends_of_a_chain_are_not_set_whole(self):
        bl = [{'role': 'sound', 'box': [609, 18, 907, 370], 'source': 'TH', 'es': '¡B'}, {'role': 'sound', 'box': [870, 600, 1000, 800], 'source': 'A', 'es': 'A'},
              {'role': 'sound', 'box': [341, 1121, 630, 1518], 'source': 'DU', 'es': 'DU'}, {'role': 'sound', 'box': [865, 1411, 1059, 1679], 'source': 'MP', 'es': '¡M!'}]
        page.split_sound_marks(bl, log=lambda *a: None)
        self.assertEqual([b['es'] for b in bl], ['¡B', 'A', 'DU', 'M!'])

    def test_a_piece_beside_the_path_is_between_too(self):
        bl = [{'role': 'sound', 'box': [609, 18, 907, 370], 'source': 'TH', 'es': '¡BA'}, {'role': 'sound', 'box': [343, 1122, 633, 1515], 'source': 'DU', 'es': 'DU'},
              {'role': 'sound', 'box': [865, 1410, 1058, 1679], 'source': 'MP', 'es': 'M!'}]
        page.split_sound_marks(bl, log=lambda *a: None)
        self.assertEqual([b['es'] for b in bl], ['¡BA', 'DU', 'M!'])


class CopiedPartOfItsBlock(unittest.TestCase):
    def test_a_line_read_again_inside_its_caption_is_a_copy(self):
        host = {'box': [122, 828, 459, 1000], 'role': 'narration', 'source': '...SHE WAS\nRETURNED\nTO ASH.'}
        ash = {'box': [331, 960, 409, 989], 'role': 'narration', 'source': 'ASH.'}
        other = {'box': [600, 100, 700, 200], 'role': 'dialogue', 'source': 'ASH.'}
        self.assertEqual(page.copied_reads([host, ash, other], [ash, other]), [ash])


class SplitReadChain(unittest.TestCase):
    def test_a_chain_read_whole_takes_its_pieces_found_apart(self):
        h = {'box': [609, 18, 907, 824], 'role': 'sound', 'kind': 'free', 'source': 'THA\nDU\nMP', 'es': '¡BA\nDUM!'}
        du = {'box': [341, 1122, 628, 1522], 'role': 'sound', 'source': 'THADUMP'}
        mp = {'box': [822, 1406, 1058, 1725], 'role': 'sound', 'source': 'THA DU MP'}
        left = page.split_read_chain([h, du, mp], [du, mp], log=lambda *a: None)
        self.assertEqual(left, [])
        self.assertEqual([h['source'], du['source'], mp['source']], ['THA', 'DU', 'MP'])
        self.assertNotIn('es', h)


class SplitWordQuestion(unittest.TestCase):
    def test_the_end_of_a_split_word_gets_no_opening_mark(self):
        bl = [{'es': '¿LU...'}, {'es': '...NA?'}]
        page.opening_marks(bl, log=lambda *a: None)
        self.assertEqual(bl[1]['es'], '...NA?')


class SoundPieceDash(unittest.TestCase):
    def test_a_dash_at_a_pieces_end_goes(self):
        bl = [{'role': 'sound', 'box': [609, 18, 907, 370], 'source': 'TH', 'es': '¡BA-'}, {'role': 'sound', 'box': [608, 400, 1050, 821], 'source': 'A', 'es': '-'}]
        page.split_sound_marks(bl, log=lambda *a: None)
        self.assertEqual(bl[0]['es'], '¡BA')
        self.assertEqual(bl[1]['es'], '-')


class EdgeRedrawn(unittest.TestCase):
    def test_dark_drawn_at_the_page_edge_in_the_mask_goes_light(self):
        H, W = 100, 100
        mask = np.zeros((H, W), np.uint8); mask[60:100, 40:60] = 1
        im = np.full((50, 100, 3), 250, np.uint8); im[40:50, 45:55] = 0  # crop at (0, 50): rows 50-99
        out = page.edge_redrawn(im, mask, 0, 50)
        self.assertGreater(int(out[45:50, 45:55].min()), 200)
        self.assertEqual(int(out[:, :40].min()), 250)

    def test_a_dark_ground_is_left(self):
        mask = np.zeros((100, 100), np.uint8); mask[60:100, 40:60] = 1
        im = np.full((50, 100, 3), 20, np.uint8)
        out = page.edge_redrawn(im, mask, 0, 50)
        self.assertEqual(int(out.max()), 20)


class EdgeRedrawnAlpha(unittest.TestCase):
    def test_an_answer_with_alpha_keeps_it(self):
        mask = np.zeros((100, 100), np.uint8); mask[60:100, 40:60] = 1
        im = np.full((50, 100, 4), 250, np.uint8); im[..., 3] = 255; im[40:50, 45:55, :3] = 0
        out = page.edge_redrawn(im, mask, 0, 50)
        self.assertGreater(int(out[45:50, 45:55, :3].min()), 200)
        self.assertEqual(int(out[..., 3].min()), 255)


class EdgeRedrawnShort(unittest.TestCase):
    def test_a_crop_a_pixel_short_of_the_edge_counts(self):
        mask = np.zeros((100, 100), np.uint8); mask[60:100, 40:60] = 1
        im = np.full((49, 100, 3), 250, np.uint8); im[39:49, 45:55] = 0  # rows 50-98, the page's last row 99
        out = page.edge_redrawn(im, mask, 0, 50)
        self.assertGreater(int(out[44:49, 45:55].min()), 200)


class EdgeRedrawnTransparent(unittest.TestCase):
    def test_transparent_black_is_not_ground(self):
        mask = np.zeros((100, 100), np.uint8); mask[60:100, 40:60] = 1
        im = np.zeros((50, 100, 4), np.uint8); im[:, 30:70, :3] = 250; im[:, 30:70, 3] = 255; im[40:50, 45:55, :3] = 0
        out = page.edge_redrawn(im, mask, 0, 50)
        self.assertGreater(int(out[45:50, 45:55, :3].min()), 200)
        self.assertEqual(int(out[:, :30, 3].max()), 0)


class EdgeRedrawnGround(unittest.TestCase):
    def test_the_ground_comes_from_the_page_under(self):
        mask = np.zeros((100, 100), np.uint8); mask[60:100, 40:60] = 1
        im = np.zeros((50, 100, 4), np.uint8); im[10:50, 40:60, 3] = 255; im[10:50, 40:60, :3] = 250; im[40:50, 45:55, :3] = 0
        under = np.full((100, 100, 3), 240, np.uint8)
        out = page.edge_redrawn(im, mask, 0, 50, ground=under)
        self.assertGreater(int(out[45:50, 45:55, :3].min()), 200)


class EdgeRedrawnBare(unittest.TestCase):
    def test_a_dark_corner_left_transparent_is_painted(self):
        mask = np.zeros((100, 100), np.uint8); mask[60:100, 40:60] = 1
        im = np.zeros((50, 100, 4), np.uint8)
        under = np.full((100, 100, 3), 240, np.uint8); under[95:100, 40:45] = 0
        out = page.edge_redrawn(im, mask, 0, 50, ground=under)
        self.assertEqual(int(out[45:50, 40:45, 3].min()), 255)
        self.assertGreater(int(out[45:50, 40:45, :3].min()), 200)


class MarklessPieces(unittest.TestCase):
    def test_two_short_pieces_with_no_marks_go_whole(self):
        bl = [{'role': 'sound', 'box': [517, 1356, 693, 1480], 'source': 'uMP', 'es': 'OC'}, {'role': 'sound', 'box': [189, 1634, 287, 1738], 'source': 'TH', 'es': 'T'},
              {'role': 'sound', 'box': [178, 1906, 336, 1990], 'source': 'FSS', 'es': 'FSS'}]
        page.split_sound_marks(bl, log=lambda *a: None)
        self.assertEqual([b['es'] for b in bl], ['¡TOC!', '', 'FSS'])


class ThickLetters(unittest.TestCase):
    """ai_mask from "thick": Fire Punch c005's «VRM» stuck to hair and balloons: only the thick letters and their halo."""
    def test_hair_and_outlines_left_out(self):
        raw = np.full((300, 300, 3), 250, np.uint8)
        cv2.rectangle(raw, (100, 100), (140, 200), (0, 0, 0), -1)
        for x in range(20, 90, 6):
            cv2.line(raw, (x, 20), (x + 40, 280), (0, 0, 0), 2)
        cv2.circle(raw, (200, 150), 60, (0, 0, 0), 3)
        m = page.thick_letters(raw, np.ones((300, 300), bool))
        self.assertTrue(m[150, 120] and m[150, 97])
        self.assertFalse(m[150, 60] or m[150, 262])
