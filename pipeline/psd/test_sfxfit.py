import os
import unittest

import cv2
from glyphs_for_tests import put_text
import numpy as np

import page
import sfxfit


def word(text='Shut', turn=0.0, size=(220, 520)):
    """A word in dark ink on a white page (BGR), turned `turn` degrees clockwise about its middle."""
    g = np.full(size, 255, np.uint8)
    cv2.putText(g, text, (60, 140), cv2.FONT_HERSHEY_SIMPLEX, 3.2, 20, 9, cv2.LINE_AA)
    if turn:
        h, w = size
        g = cv2.warpAffine(g, cv2.getRotationMatrix2D((w / 2, h / 2), -turn, 1.0), (w, h), borderValue=255)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


class RawAngle(unittest.TestCase):
    def test_a_tilted_word_takes_its_angle(self):
        got = sfxfit.raw_angle(word('Shut', 15), [20, 20, 500, 200])
        self.assertTrue(got['sure'])
        self.assertAlmostEqual(got['angle'], 15, delta=3)

    def test_turned_the_other_way(self):
        got = sfxfit.raw_angle(word('Shut', -12), [20, 20, 500, 200])
        self.assertTrue(got['sure'])
        self.assertAlmostEqual(got['angle'], -12, delta=3)

    def test_a_level_word_stays_level(self):
        for t in ('Shut', 'Tap', 'CLAC'):
            got = sfxfit.raw_angle(word(t), [20, 20, 500, 200])
            self.assertEqual(got['angle'], 0.0, t)

    def test_a_panel_border_through_the_box_is_left_out(self):
        im = word('Shut', 15)
        cv2.line(im, (0, 40), (519, 40), (20, 20, 20), 5)
        got = sfxfit.raw_angle(im, [20, 20, 500, 200])
        self.assertTrue(got['sure'])
        self.assertAlmostEqual(got['angle'], 15, delta=3)

    def test_a_descender_is_off_the_baseline(self):
        m = np.zeros((120, 300), np.uint8)
        m[30:90, 20:60] = 1    # T: a capital
        m[55:90, 90:130] = 1   # a
        m[55:115, 160:200] = 1  # p: its descender
        self.assertAlmostEqual(sfxfit.baseline(m), 0.0, delta=1)

    def test_nothing_to_measure(self):
        self.assertIsNone(sfxfit.raw_angle(np.full((100, 100, 3), 255, np.uint8), [10, 10, 90, 90]))


def breath(turn=0.0):
    """H2-2's breath balloon: a small white ellipse in its black outline on dark art, "HAH" in red letters 9 px tall
    run together, turned `turn` degrees clockwise; -> (BGR, the OCR's text box: the letters' and the outline's
    edge in its corners)."""
    im = np.full((60, 80, 3), 60, np.uint8)
    cv2.ellipse(im, (40, 30), (26, 20), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(im, (40, 30), (26, 20), 0, 0, 360, (0, 0, 0), 2)
    t = np.zeros((60, 80), np.uint8)
    cv2.putText(t, 'HAH', (24, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.38, 255, 1, cv2.LINE_AA)
    if turn:
        t = cv2.warpAffine(t, cv2.getRotationMatrix2D((40, 30), -turn, 1.0), (80, 60))
    a = t.astype(np.float64)[..., None] / 255
    im = (im * (1 - a) + np.array([30, 30, 150]) * a).astype(np.uint8)
    return im, [18, 18, 62, 42]


class LineAngle(unittest.TestCase):
    def test_a_tilted_breath_balloon_takes_its_angle(self):
        for turn in (-22, -10, 12):
            im, box = breath(turn)
            got = sfxfit.line_angle(im, box)
            self.assertTrue(got['sure'], (turn, got))
            self.assertAlmostEqual(got['angle'], turn, delta=4)

    def test_a_level_one_stays_level(self):
        im, box = breath()
        self.assertEqual(sfxfit.line_angle(im, box)['angle'], 0.0)

    def test_raw_angle_cannot_tell_it(self):
        # (why line_angle: the outline in the box's corners and too little ink for raw_angle)
        im, box = breath(-22)
        got = sfxfit.raw_angle(im, box)
        self.assertTrue(got is None or not got['sure'])

    def test_nothing_on_dark_art(self):
        self.assertIsNone(sfxfit.line_angle(np.full((60, 80, 3), 60, np.uint8), [18, 18, 62, 42]))


def outlined(text='Excitement', turn=0.0, size=(200, 640)):
    """H2-1's caption: a word in white letters in a thick black outline on a white page (BGR), turned `turn` degrees
    clockwise about its middle; -> (BGR, its tight box)."""
    fill = np.zeros(size, np.uint8)
    cv2.putText(fill, text, (40, 125), cv2.FONT_HERSHEY_SIMPLEX, 2.4, 255, 8)
    g = np.full(size, 255, np.uint8)
    g[cv2.dilate(fill, np.ones((13, 13), np.uint8)) > 0] = 0
    g[fill > 0] = 255
    h, w = size
    if turn:
        g = cv2.warpAffine(g, cv2.getRotationMatrix2D((w / 2, h / 2), -turn, 1.0), (w, h), borderValue=255)
    ys, xs = np.nonzero(g < 128)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), [int(xs.min()) + 2, int(ys.min()) + 2, int(xs.max()) - 2, int(ys.max()) - 2]


class FillAngle(unittest.TestCase):
    def test_an_outlined_word_takes_its_fills_angle(self):
        for turn in (-10, 6):
            im, box = outlined(turn=turn)
            got = sfxfit.fill_angle(im, box)
            self.assertTrue(got['sure'], (turn, got))
            self.assertAlmostEqual(got['angle'], turn, delta=3)

    def test_a_level_one_stays_level(self):
        im, box = outlined()
        got = sfxfit.fill_angle(im, box)
        self.assertTrue(got is None or got['angle'] == 0.0, got)

    def test_dark_letters_are_not_outlined(self):
        self.assertIsNone(sfxfit.fill_angle(word('Shut', 15), [20, 20, 500, 200]))


class Stroke(unittest.TestCase):
    def test_outlined_letters_on_white_are_their_fills(self):
        m = np.zeros((80, 200), np.uint8)
        for x in (10, 80, 150):
            cv2.rectangle(m, (x, 10), (x + 40, 70), 1, 5)
        fills, outlined = sfxfit.outlined_fill(m)
        self.assertTrue(outlined)
        self.assertTrue(fills[40, 30] and not fills[10, 10])
        solid, outlined = sfxfit.outlined_fill(cv2.rectangle(np.zeros((80, 80), np.uint8), (10, 10), (60, 70), 1, -1))
        self.assertFalse(outlined)

    def test_outlined_letters_over_the_drawing_are_their_fills_and_a_sfx(self):
        # (CMP4's "SPLASH": white letters in a black outline across the hair, a border above; their ink was the outline
        # and the hair, measured a thin brush, and a spiky serif was its font; detect never called it a SFX)
        raw = np.full((300, 600), 255, np.uint8)
        cv2.line(raw, (0, 92), (600, 92), 0, 5)
        cv2.ellipse(raw, (300, 250), (280, 80), 0, 0, 360, 30, -1)       # the hair under them
        t = np.zeros(raw.shape, np.uint8)
        put_text(t, 'SPLASH', (70, 190), 2.6, 255, 16)
        raw[(cv2.dilate(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0)] = 0
        raw[t > 0] = 255
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        m, (x, y), outlined = sfxfit.letters_mask(raw, [70, 110, 520, 195])
        self.assertTrue(outlined)
        self.assertGreater(m.sum(), 0.8 * (t > 0).sum())                  # the fills
        self.assertGreater(raw[y:y + m.shape[0], x:x + m.shape[1]][m > 0].mean(), 245)   # not the ink
        it = {'kind': 'on_art', 'text_box': [70, 110, 520, 195], 'lines': [[70, 110, 520, 195]]}
        self.assertTrue(page.drawn_sfx(raw, it))
        self.assertIsNone(sfxfit.occluder(raw, it['text_box'], 85))       # nothing covers them

    def test_a_brush_has_more_contrast_than_a_marker(self):
        marker = np.zeros((100, 100), np.uint8); cv2.line(marker, (20, 10), (20, 90), 1, 9); cv2.line(marker, (60, 10), (60, 90), 1, 9)
        brush = np.zeros((100, 100), np.uint8)
        cv2.fillPoly(brush, [np.array([[16, 10], [24, 10], [30, 50], [24, 90], [16, 90], [10, 50]])], 1)
        cv2.fillPoly(brush, [np.array([[58, 10], [62, 10], [72, 50], [62, 90], [58, 90], [48, 50]])], 1)
        self.assertGreater(sfxfit.stroke_of(brush)['contrast'], sfxfit.stroke_of(marker)['contrast'])

    def test_plausible_read(self):
        self.assertEqual(sfxfit.plausible_read('Tap'), 'Tap')
        self.assertEqual(sfxfit.plausible_read('[?]'), '')
        self.assertEqual(sfxfit.plausible_read('x'), '')


class ScriptFonts(unittest.TestCase):
    """A raw SFX in small letters ("Shut", a quick thin marker) is matched against the library's script, marker and
    brush fonts too, not only its SFX folders; a best that is far is said (f6: "Clac" in a grunge capitals font)."""

    RAW = {'sw': 0.087, 'slant': -4.0, 'contrast': 0.23, 'h': 90.0, 'specks': 0}
    INDEX = [('Grunge Caps', 'ONOMATOPEYAS/grunge.ttf', 'grunge', {}),
             ('Tidy Hand', 'Fuentes CON TILDE/TidyHand.ttf', 'tidy', {}),
             ('OpenSans', 'Fuentes CON TILDE/OpenSans.ttf', 'open', {}),
             ('American Typewriter', 'Fuentes CON TILDE/typewriter.ttf', 'type', {}),
             ('Caps Marker', 'Fuentes/CapsMarker.ttf', 'capsm', {})]

    def member(self, read='Shut'):
        return {'stroke': dict(self.RAW), 'outlined': False, 'mask': np.ones((90, 200), np.uint8), 'read': read}

    def run_(self, members, strokes, text='Clac'):
        from unittest import mock
        with mock.patch.object(sfxfit, 'capitals_only', lambda fp: fp == 'capsm'), \
                mock.patch.object(sfxfit, 'font_stroke', lambda fp, t, h: strokes.get(fp)), \
                mock.patch.object(sfxfit, 'word_shape', lambda m, fp, w: None), \
                mock.patch('fontpick.blank_glyphs', lambda fp, t: ''):
            return sfxfit.sfx_font(members, text, self.INDEX, top=4)

    def test_script_fonts_by_their_name_with_small_letters(self):
        from unittest import mock
        with mock.patch.object(sfxfit, 'capitals_only', lambda fp: fp == 'capsm'):
            self.assertEqual([e[0] for e in sfxfit.script_fonts(self.INDEX)], ['Tidy Hand'])
        self.assertTrue(sfxfit.raw_lower([self.member('tmys')]))
        self.assertFalse(sfxfit.raw_lower([self.member('BAM'), self.member('')]))

    def test_a_lowercase_raw_takes_a_close_script_font(self):
        near = dict(self.RAW, slant=-3.0, sw=0.075)
        got = self.run_([self.member()], {'grunge': dict(self.RAW, contrast=0.6), 'tidy': near})
        self.assertEqual(got['family'], 'Tidy Hand')
        self.assertTrue(got['close'])
        self.assertEqual([t[0] for t in got['top']], ['Tidy Hand', 'Grunge Caps'])
        # (each with its stroke's weight over the raw's: the agent sees a lighter brush for what it is)
        self.assertAlmostEqual(got['top'][0][3], sfxfit.weight_of(near, self.RAW), places=2)
        self.assertEqual(sfxfit.weight_said(0.5), "much lighter than the raw's")
        self.assertEqual(sfxfit.weight_said(1.1), "about the raw's weight")

    def test_a_capitals_raw_keeps_to_the_sfx_folders(self):
        got = self.run_([self.member('BAM')], {'grunge': dict(self.RAW, contrast=0.6), 'tidy': dict(self.RAW)}, text='PAM')
        self.assertEqual(got['family'], 'Grunge Caps')

    def test_small_capitals_are_left_out_for_a_raw_in_small_letters(self):
        # (q1: Humbucker Nasty's arrowed capitals, closest by stroke, set the brush "Shut" as "Clac")
        from unittest import mock
        strokes = {'grunge': dict(self.RAW), 'tidy': dict(self.RAW, slant=6.0)}
        with mock.patch.object(sfxfit, 'small_capitals', lambda fp: fp == 'grunge'):
            self.assertEqual(self.run_([self.member()], strokes)['family'], 'Tidy Hand')
            self.assertEqual(self.run_([self.member('BAM')], strokes, text='PAM')['family'], 'Grunge Caps')

    def test_a_brush_raw_is_never_set_in_an_even_pen(self):
        # (q7: "¡Clac!" in Gilles' Comic Font, 0.13, closest by lean and weight to the brush "Shut", 0.23)
        pen = dict(self.RAW, slant=-2.0, sw=0.079, contrast=0.13)
        brush_ = dict(self.RAW, slant=2.0, sw=0.074, contrast=0.29)
        self.assertTrue(sfxfit.brush(self.RAW) and sfxfit.plain_for(pen, self.RAW) and not sfxfit.plain_for(brush_, self.RAW))
        self.assertFalse(sfxfit.plain_for(pen, self.RAW, outlined=True))
        self.assertLess(sfxfit.stroke_distance(pen, self.RAW), sfxfit.stroke_distance(dict(pen, contrast=0.05), self.RAW))
        got = self.run_([self.member()], {'grunge': brush_, 'tidy': pen})
        self.assertEqual(got['family'], 'Grunge Caps')
        self.assertEqual([t[0] for t in got['top']], ['Grunge Caps'])
        self.assertIn('a brush, thick and thin', got['why'])
        # (pens only when nothing else draws the text)
        self.assertEqual(self.run_([self.member()], {'tidy': pen})['family'], 'Tidy Hand')

    def test_an_even_raw_takes_an_even_pen(self):
        even = dict(self.RAW, contrast=0.12)
        got = self.run_([dict(self.member(), stroke=even)], {'grunge': dict(even, contrast=0.3), 'tidy': dict(even, slant=-2.0)})
        self.assertEqual(got['family'], 'Tidy Hand')

    def test_outlined_letters_keep_their_pick_by_stroke(self):
        # ("Nyan~": an outlined letter's fill measured 0.2 and its round Dear Santa was left out)
        m = dict(self.member(), outlined=True)
        got = self.run_([m], {'grunge': dict(self.RAW, contrast=0.6), 'tidy': dict(self.RAW, contrast=0.13)})
        self.assertEqual(got['family'], 'Tidy Hand')

    @unittest.skipUnless(__import__('os').path.exists('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'), 'no DejaVu Sans')
    def test_a_font_with_small_letters_is_no_small_capitals(self):
        self.assertFalse(sfxfit.small_capitals('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
        self.assertFalse(sfxfit.small_capitals('/no/such/font.ttf'))

    def test_none_close_is_said(self):
        got = self.run_([self.member()], {'grunge': dict(self.RAW, contrast=0.6), 'tidy': dict(self.RAW, slant=12.0)})
        self.assertFalse(got['close'])
        self.assertGreater(got['score'], sfxfit.CLOSE)
        self.assertIn('none of the library is close', got['why'])


class Occluder(unittest.TestCase):
    def page_(self, wall=True):
        g = np.full((300, 500), 255, np.uint8)
        cv2.putText(g, 'TAP', (60, 180), cv2.FONT_HERSHEY_SIMPLEX, 3.0, 20, 10)
        if wall:
            g[:, 200:260] = 70  # a wall in front of the letters: they stop short at x 200
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    def test_letters_cut_by_a_wall_hide_past_its_edge(self):
        got = sfxfit.occluder(self.page_(), [55, 110, 200, 185], 70)
        self.assertEqual(got['side'], 'right')
        for (x, _) in got['edge']:
            self.assertAlmostEqual(x, 200, delta=4)
        xs = got['polygon'][0::2]
        self.assertGreaterEqual(min(xs), 195)

    def test_whole_letters_hide_nothing(self):
        self.assertIsNone(sfxfit.occluder(self.page_(False), [55, 110, 300, 185], 70))

    def test_clip_half(self):
        sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
        right = sfxfit.clip_half(sq, (5, 0), (5, 10), -1)
        self.assertEqual(sorted({round(x) for x, _ in right}), [5, 10])


class CutBalloon(unittest.TestCase):
    def page_(self):
        g = np.full((1000, 800), 130, np.uint8)
        # a balloon the page's right edge cuts, a thin outline, letters in it
        cv2.ellipse(g, (760, 300), (110, 90), 0, 0, 360, 255, -1)
        cv2.ellipse(g, (760, 300), (110, 90), 0, 0, 360, 30, 3, cv2.LINE_AA)
        cv2.putText(g, 'RIGHT', (680, 310), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 20, 2)
        return g

    def test_a_balloon_the_page_cuts_is_a_balloon(self):
        g = self.page_()
        self.assertIsNotNone(page.balloon_region(g, 700, 280))
        its = page.detect_shapes(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), [{'box': [680, 285, 780, 312], 'text': 'RIGHT'}])
        self.assertEqual([it['kind'] for it in its], ['balloon'])

    def test_one_with_no_line_read_is_the_art(self):
        g = self.page_()
        its = page.detect_shapes(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), [])
        self.assertEqual(its, [])


if __name__ == '__main__':
    unittest.main()


class LeanAdd(unittest.TestCase):
    """q12: a SFX leans like the raw's letters, by the difference to its font's own lean drawing the same words."""
    def run_(self, raw_slant, font_slant):
        from unittest import mock
        m = {'stroke': {'slant': raw_slant, 'h': 60.0}}
        with mock.patch.object(sfxfit, 'measure', return_value=m), mock.patch.object(sfxfit, 'font_stroke', return_value={'slant': font_slant}):
            return sfxfit.lean_add(None, {'text_box': [0, 0, 1, 1]}, 'f.ttf', 'Tap')

    def test_an_upright_font_leans_like_the_raw(self):
        self.assertEqual(self.run_(9.0, 0.0), 9.0)
        self.assertEqual(self.run_(-6.0, 0.0), -6.0)
        self.assertEqual(self.run_(40.0, 0.0), sfxfit.LEAN_MAX)

    def test_a_font_that_leans_as_the_raw_is_kept(self):
        self.assertEqual(self.run_(9.0, 8.0), 0.0)
        self.assertEqual(self.run_(9.0, 6.0), 0.0)


class HaloedWeight(unittest.TestCase):
    """dn p001's "FLIP": black letters in a white halo on screentone, weighed on their ink, not on the ring; how heavy
    a word looks is the share of its box in ink (battlebreath read as heavy as the raw by its strokes' width)."""

    def test_the_letters_inside_the_halo_are_measured(self):
        raw = np.full((200, 260, 3), 255, np.uint8)
        yy, xx = np.mgrid[0:200, 0:260]
        raw[((yy // 3 + xx // 3) % 2 == 0)] = 0
        cv2.ellipse(raw, (130, 100), (55, 32), 0, 0, 360, (255, 255, 255), -1)
        for x in (90, 115, 140, 160):
            cv2.rectangle(raw, (x, 80), (x + 12, 120), (0, 0, 0), -1)
        m, at, outlined = sfxfit.letters_mask(raw, [88, 78, 174, 122])
        self.assertFalse(outlined)
        self.assertEqual(m.shape[0], 41)  # (the letters' own height, never the ring's)

    def test_weight_is_the_ink_share_when_both_have_it(self):
        self.assertAlmostEqual(sfxfit.weight_of({'sw': 0.1, 'cover': 0.29}, {'sw': 0.1, 'cover': 0.38}), 0.29 / 0.38)
        self.assertAlmostEqual(sfxfit.weight_of({'sw': 0.1}, {'sw': 0.1}), 1 / sfxfit.SCAN_WEIGHT)


class HollowFace(unittest.TestCase):
    FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'

    @unittest.skipUnless(os.path.exists(FONT), 'no system font')
    def test_a_solid_face_is_not_hollow(self):
        # (only a face drawn as outlines encloses holes in "HIL": LQ5's facil p001 "Clac", a solid brush, was sent to
        # DJB Me and My Shadow's double outline)
        self.assertFalse(sfxfit.hollow_face(self.FONT))


class Qual2Sounds(unittest.TestCase):
    def test_the_sound_shelf_wins_when_it_draws_the_text(self):
        from unittest import mock
        raw = {'sw': 0.09, 'slant': 0.0, 'contrast': 0.3, 'h': 90.0, 'specks': 0}
        index = [('Poster', 'ONOMATOPEYAS/poster.ttf', 'poster', {}), ('Brushed', '5. Onomatopeyas/BRUSHED.TTF', 'brushed', {})]
        m = {'stroke': dict(raw), 'outlined': False, 'mask': np.ones((90, 200), np.uint8), 'read': ''}
        with mock.patch.object(sfxfit, 'font_stroke', lambda fp, t, h: dict(raw) if fp == 'poster' else dict(raw, slant=8.0)), \
                mock.patch.object(sfxfit, 'capitals_only', lambda fp: False), mock.patch.object(sfxfit, 'hollow_face', lambda fp: False), \
                mock.patch('fontpick.blank_glyphs', lambda fp, t: ''):
            self.assertEqual(sfxfit.sfx_font([m], 'PAF', index)['family'], 'Brushed')
            self.assertEqual(sfxfit.sfx_font([m], 'PAF', index[:1])['family'], 'Poster', 'none on the shelf: the other folder')
        self.assertTrue(sfxfit.on_shelf('D:/x/fuentes/5. Onomatopeyas/BRUSHED.TTF'))
        self.assertFalse(sfxfit.on_shelf('ONOMATOPEYAS/poster.ttf'))

    def test_the_shelf_at_another_weight_meets_the_other_folders_at_the_raws(self):
        # (qual6: Fire Punch p001's condensed "THOK", 0.48 of its box in ink, got Go Boom!'s round "¡TOC!" at half its ink, read hollow)
        from unittest import mock
        raw = {'sw': 0.08, 'slant': 0.0, 'contrast': 0.3, 'h': 300.0, 'specks': 0, 'cover': 0.48}
        index = [('Away', 'ONOMATOPEYAS/away.ttf', 'away', {}), ('Round', '5. Onomatopeyas/round.ttf', 'round', {})]
        m = {'stroke': dict(raw), 'outlined': False, 'mask': np.ones((300, 500), np.uint8), 'read': ''}
        fonts = {'away': dict(raw, slant=4.0, cover=0.42), 'round': dict(raw, cover=0.24)}
        with mock.patch.object(sfxfit, 'font_stroke', lambda fp, t, h: dict(fonts[fp])), \
                mock.patch.object(sfxfit, 'capitals_only', lambda fp: False), mock.patch.object(sfxfit, 'hollow_face', lambda fp: False), \
                mock.patch('fontpick.blank_glyphs', lambda fp, t: ''):
            self.assertEqual(sfxfit.sfx_font([m], 'TOC', index)['family'], 'Away')
            with mock.patch.object(sfxfit, 'capitals_only', lambda fp: fp == 'away'):
                self.assertEqual(sfxfit.sfx_font([m], 'TOC', index)['family'], 'Round', 'one case for both: its capitals read small')
            fonts['round']['cover'] = 0.4
            self.assertEqual(sfxfit.sfx_font([m], 'TOC', index)['family'], 'Round', 'the shelf at the raw\'s weight wins')

    def test_dense_letters_weigh_by_their_ink(self):
        raw = np.full((400, 600, 3), 255, np.uint8)
        for x in (100, 220, 340):  # condensed, solid: most of the box in ink
            cv2.rectangle(raw, (x, 100), (x + 90, 300), (0, 0, 0), -1)
        st = sfxfit.raw_stroke(raw, [90, 90, 450, 310])[0]
        self.assertGreaterEqual(st['cover'], sfxfit.DENSE)
        raw[:] = 255
        for x in (100, 220, 340):  # a plain stroke, its box mostly ground
            cv2.rectangle(raw, (x, 100), (x + 14, 300), (0, 0, 0), -1)
            cv2.rectangle(raw, (x, 100), (x + 70, 114), (0, 0, 0), -1)
        self.assertNotIn('cover', sfxfit.raw_stroke(raw, [90, 90, 450, 310])[0])
        raw[:] = 255
        for y in (40, 140, 240):  # a column: dense by its narrow box alone
            cv2.rectangle(raw, (100, y), (160, y + 80), (0, 0, 0), -1)
        self.assertNotIn('cover', sfxfit.raw_stroke(raw, [60, 10, 200, 360])[0])

    def test_dark_letters_in_a_white_halo_on_a_dark_ground(self):
        g = np.full((120, 200), 20, np.uint8)
        cv2.rectangle(g, (30, 20), (170, 100), 255, -1)
        for x in (50, 95, 135):
            cv2.rectangle(g, (x, 35), (x + 20, 85), 10, -1)
        m, outlined = sfxfit.light_letters(g)
        self.assertFalse(outlined)
        self.assertTrue(m[60, 105] and not m[25, 40], 'the ink, not the halo')
        g2 = np.full((120, 200), 20, np.uint8)
        cv2.rectangle(g2, (30, 20), (170, 100), 255, -1)
        self.assertTrue(sfxfit.light_letters(g2)[1], 'light letters: their fill')
