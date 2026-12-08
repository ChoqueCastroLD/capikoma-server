"""letterfit.py: the font closest to the raw per item and the ladder that clears a lettered item's CHECKs (synthetic
masks and fake font scores; no Capishot)."""
import os, sys, unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2, numpy as np
from glyphs_for_tests import put_text
import flow
import fontpick
import letterfit
import page

DEJAVU = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'


def ellipse(w=200, h=120, W=300, H=200):
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, (W // 2, H // 2), (w // 2, h // 2), 0, 0, 360, 1, -1)
    return m > 0


def balloon(ink_box, filled=None):
    """agent.balloon_ink's answer for letters filling `ink_box` in an ellipse balloon."""
    filled = ellipse() if filled is None else filled
    inside = cv2.erode(filled.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    x0, y0, x1, y1 = ink_box
    ink = np.zeros((y1 - y0, x1 - x0), bool)
    ink[2:-2, 2:-2] = True
    return {'filled': filled.astype(np.uint8), 'inside': inside, 'ink': ink, 'at': (x0, y0), 'bounds': ink_box, 'edge': 50}


class Crossing(unittest.TestCase):
    def test_letters_well_inside_do_not_cross(self):
        self.assertFalse(letterfit.crosses(balloon((110, 80, 190, 120))))

    def margin_ink(self, k):
        """Letters well inside an ellipse balloon plus `k` px of them in the outline's 4 px margin (not on it)."""
        b = balloon((110, 80, 190, 120))
        filled = b['filled']
        band = (filled > 0) & ~b['inside'] & (cv2.erode(filled, np.ones((3, 3), np.uint8)) > 0)
        ys, xs = np.nonzero(band)
        ink = np.zeros(filled.shape, bool)
        ink[82:118, 112:188] = True
        ink[ys[:k], xs[:k]] = True
        return dict(b, ink=ink, at=(0, 0))

    def test_an_antialias_touch_is_no_check(self):
        b = self.margin_ink(30)
        share, on = letterfit.outline_cross(b)
        self.assertEqual(on, 0)
        self.assertGreater(share, 0)
        self.assertFalse(letterfit.crosses(b))

    def test_letters_over_the_outline_cross(self):
        b = balloon((40, 70, 260, 130))  # (wider than the balloon)
        share, on = letterfit.outline_cross(b)
        self.assertGreater(on, 4)
        self.assertTrue(letterfit.crosses(b))

    def test_a_tiny_balloon_lettered_to_its_outline_by_the_raw_allows_as_much(self):
        b = self.margin_ink(400)
        share, on = letterfit.outline_cross(b)
        self.assertGreater(share, letterfit.SOFT_CROSS)
        self.assertTrue(letterfit.crosses(b))
        self.assertFalse(letterfit.crosses(b, {'clear': 2.5, 'share': share}))

    def test_letters_past_a_see_through_room_as_far_as_the_raws_cross_no_more(self):
        # (L6-5's "EN ESE MOMENTO…": the raw's lines run past the light its box leaves, the Spanish set at 73%)
        b = self.margin_ink(0)
        ys, xs = np.nonzero(b['filled'] == 0)
        ink = b['ink'].copy()
        out = (xs > 255) & (ys > 90) & (ys < 110)
        ink[ys[out], xs[out]] = True
        b = dict(b, ink=ink)
        share, on = letterfit.outline_cross(b)
        frac = on / int(ink.sum())
        rf = {'clear': 6.0, 'share': 0.0, 'out': 0.0}
        self.assertTrue(letterfit.crosses(b, rf))
        self.assertFalse(letterfit.crosses(b, dict(rf, out=frac)))
        self.assertTrue(letterfit.crosses(b, dict(rf, out=frac / 4)))


class RawOut(unittest.TestCase):
    def room(self):
        inside = np.zeros((200, 300), bool)
        inside[20:180, 100:200] = True
        return inside

    def test_lines_inside_their_room_are_none_past_it(self):
        self.assertEqual(letterfit.raw_out(self.room(), [[110, 40, 190, 60], [105, 70, 196, 90]]), 0.0)

    def test_lines_running_past_it_are_their_share_up_to_the_cap(self):
        got = letterfit.raw_out(self.room(), [[110, 40, 190, 60], [92, 70, 208, 90]])
        self.assertGreater(got, letterfit.RAW_OUT_MIN)
        self.assertLessEqual(got, letterfit.RAW_OUT_MAX)
        # (a sign behind a see-through balloon, far past it: the cap)
        self.assertEqual(letterfit.raw_out(self.room(), [[0, 40, 299, 60]]), letterfit.RAW_OUT_MAX)


class Rooms(unittest.TestCase):
    def test_rows_follow_the_ellipse(self):
        rooms = letterfit.balloon_rooms(ellipse(), 150, 100, 20)
        r3 = rooms(3)
        self.assertEqual(len(r3), 3)
        self.assertGreater(r3[1], r3[0])
        self.assertAlmostEqual(r3[0], r3[2], delta=4)
        self.assertLess(max(r3), 201)

    def test_too_many_lines_fall_out(self):
        rooms = letterfit.balloon_rooms(ellipse(), 150, 100, 20)
        self.assertIsNone(rooms(12))  # (240 px of lines in a 200 px page)
        self.assertEqual(min(rooms(7)), 0.0)  # (the top line is outside the 120 px tall balloon)

    def test_pick_lines_keeps_each_line_within_its_row(self):
        words = 'UNO DOS TRES CUATRO CINCO SEIS SIETE'.split()
        widths = [10.0 * len(w) for w in words]
        rooms = letterfit.balloon_rooms(ellipse(), 150, 100, 22)
        got = flow.pick_lines(words, widths, 5, 22, 200, 120, 3, 'box', rooms=rooms)
        self.assertTrue(got)
        rm = rooms(len(got))
        for line, r in zip(got, rm):
            self.assertLessEqual(sum(10.0 * len(w) for w in line.split()) + 5 * (len(line.split()) - 1), r)

    def test_the_middle_of_a_balloon(self):
        cx, cy = letterfit.balloon_middle(ellipse())
        self.assertAlmostEqual(cx, 150, delta=1)
        self.assertAlmostEqual(cy, 100, delta=1)


@unittest.skipUnless(os.path.exists(DEJAVU), 'no DejaVu font')
class RowRuns(unittest.TestCase):
    def test_each_rows_room_around_a_column(self):
        # (row_runs: all rows at once, as the row-by-row walk measured them)
        m = np.zeros((9, 12), bool)
        m[2, 3:10] = True   # xi 5: 2 to the left, 4 to the right: 4
        m[3, :] = True      # the whole row: 5 left, 6 right: 10
        m[4, 6:] = True     # xi outside: 0
        got = letterfit.row_runs(m, 5)
        self.assertEqual([got[2], got[3], got[4], got[0]], [4.0, 10.0, 0.0, 0.0])
        rooms = letterfit.balloon_rooms(m, 5, 2.5, 1.0, ink_h=1.0)  # (rows 2 and 3)
        self.assertEqual(rooms(1), [4.0])

    def test_whole_runs_through_the_column(self):
        # (a line off the middle of its row: the whole run, both sides, SBR's balloon cut by the panel)
        m = np.zeros((9, 12), bool)
        m[2, 3:10] = True
        m[3, :] = True
        got = letterfit.row_runs(m, 5, whole=True)
        self.assertEqual([got[2], got[3], got[0]], [7.0, 12.0, 0.0])
        self.assertEqual(letterfit.row_runs(m, 5)[2], 4.0)   # (the centred measure kept apart)


class Plan(unittest.TestCase):
    def setUp(self):
        self.rooms_of = lambda pitch, size: letterfit.balloon_rooms(ellipse(), 150, 100, pitch, 0.95 * size)

    def test_a_text_broken_to_fit(self):
        got = letterfit.plan('ME QUITÓ LA PISTOLA', False, DEJAVU, 18, 100, self.rooms_of, [50, 40, 250, 160], 2)
        self.assertIn('\n', got)

    def test_too_big_does_not_fit(self):
        self.assertIsNone(letterfit.plan('¡MALDICIÓN!', False, DEJAVU, 60, 100, self.rooms_of, [50, 40, 250, 160], 1))

    def test_narrowing_makes_room(self):
        sz = 10
        while letterfit.plan('¡MALDICIÓN!', True, DEJAVU, sz, 100, self.rooms_of, [50, 40, 250, 160], 1):
            sz += 1
        self.assertIsNotNone(letterfit.plan('¡MALDICIÓN!', True, DEJAVU, sz, 85, self.rooms_of, [50, 40, 250, 160], 1))

    def test_tight_fits_a_long_word_the_margins_kept_out(self):
        # (SBR's "CARRERA!" at hscale 85: a size where the measure with its margins finds no room, as drawn on the
        # rows' whole runs it fits)
        inside = ellipse()
        rooms_of = lambda pitch, size, tight=False: letterfit.balloon_rooms(inside if tight else cv2.erode(inside.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0,
                                                                             150, 100, pitch, 0.95 * size, whole=tight)
        sz = 10
        while letterfit.plan('CARRERA!', False, DEJAVU, sz, 85, rooms_of, [50, 40, 250, 160], 1):
            sz += 1
        self.assertIsNotNone(letterfit.plan('CARRERA!', False, DEJAVU, sz, 85, rooms_of, [50, 40, 250, 160], 1, tight=True))

    def test_forced_lines_are_kept(self):
        self.assertEqual(letterfit.plan('¡ME QUITÓ\nEL ARMA!', True, DEJAVU, 16, 100, self.rooms_of, [50, 40, 250, 160], 2), '¡ME QUITÓ\nEL ARMA!')


class Ladder(unittest.TestCase):
    def test_tries_go_from_the_raw_size_down_and_narrow_before_going_under_the_floor(self):
        tries = letterfit.sizes_to_try(14, 20, True, False, 100)
        self.assertEqual(tries[0], (20, 100, False))
        sizes = [s for s, _, low in tries if not low]
        self.assertEqual(sizes, sorted(sizes, reverse=True))
        self.assertGreaterEqual(min(sizes), 16 - 1e-6)
        first_low = next(i for i, t in enumerate(tries) if t[2])
        self.assertTrue(any(h < 100 for _, h, _ in tries[:first_low]))
        self.assertTrue(all(s >= 14 - 1e-6 and h == letterfit.MIN_HSCALE for s, h, low in tries if low))

    def test_the_smallest_size_like_the_raws_is_tried_before_any_under_it(self):
        # (q8's item 4: 8 lines like the raw's 9 fit at 27.8, 85% of 32.6 narrowed to 85; the steps went 27.9, 26.5)
        tries = letterfit.sizes_to_try(32.6, 32.6, True, False, 100)
        sizes = [s for s, _, _ in tries]
        self.assertIn((27.8, letterfit.MIN_HSCALE, True), tries)
        self.assertEqual(sizes.index(27.8), sizes.index(27.9) + 1)
        self.assertFalse(letterfit.small(27.8, 32.6))
        self.assertTrue(all(letterfit.small(s, 32.6) for s in sizes[sizes.index(27.8) + 1:]))
        self.assertEqual(sizes, sorted(sizes, reverse=True))

    def test_a_wide_font_narrows_at_each_size(self):
        tries = letterfit.sizes_to_try(14, 20, True, True, 92)
        self.assertEqual(tries[:2], [(20, 92, False), (20, 85, False)])

    def test_a_width_asked_is_never_narrowed(self):
        # (an alike group's width: its members fit by size at it)
        self.assertEqual({hs for _, hs, _ in letterfit.sizes_to_try(14, 20, True, True, 92, fixed=True)}, {92})

    def test_unsure_heights_start_from_the_size_it_has(self):
        self.assertEqual(letterfit.sizes_to_try(14, 30, False, False, 100)[0], (14, 100, False))

    def test_as_near_the_pages_edge_as_the_raws_letters(self):
        pg_ = mock.Mock(W=1498, H=2144)
        self.assertEqual(letterfit.edge_room(pg_, {'text_box': [1390, 1477, 1492, 1550]}), (14, 14, 4, 14))  # ("RIGHT…" 6 px from it)
        self.assertEqual(letterfit.edge_room(pg_, {'text_box': [600, 400, 800, 500]}), (14,) * 4)

    def test_near_one_edge_the_others_keep_their_room(self):
        # (q10's "THAT REMINDS ME" 8 px from the right edge, 31 from the top: 10 lines 6 px from the top are too near)
        pg_ = mock.Mock(W=1498, H=2144)
        lim = letterfit.edge_room(pg_, {'text_box': [1282, 31, 1490, 344]})
        self.assertEqual(lim, (14, 14, 6, 14))
        self.assertEqual(letterfit.edge_short((1292, 6, 1480, 391), 1498, 2144, lim), (6, 14, (0, 8)))
        self.assertIsNone(letterfit.edge_short((1292, 20, 1492, 391), 1498, 2144, lim))
        self.assertEqual(letterfit.edge_short((1292, 20, 1495, 391), 1498, 2144, lim), (3, 6, (-3, 0)))

    def test_worse_issues_weigh_more(self):
        self.assertGreater(letterfit.badness([('outline', '', None)]), letterfit.badness([('small', '', None), ('off', '', None)]))


def entry(fam, path, sw=0.15, slant=0.0, adv=0.8):
    return (fam, path, page.font_file(path), {'sw': sw, 'slant': slant, 'adv': adv, 'capr': 0.8})


class FontChoice(unittest.TestCase):
    ROLES = {'dialogue': 'D:/biblioteca/fuentes/d/Dialogue.ttf', 'shout': 'D:/biblioteca/fuentes/d/Shout Bold Italic.ttf'}

    def choose(self, scores, role='shout', sw=0.2, caption=False):
        """group_font with fake measures: `scores` {family: (score, hscale, width ratio, form)}."""
        index = [entry('Dialogue', self.ROLES['dialogue']), entry('Shout', self.ROLES['shout'], slant=24),
                 entry('Lib Condensed', 'D:/biblioteca/fuentes/l/Cond.ttf', adv=0.5), entry('Lib Bold', 'D:/biblioteca/fuentes/l/Bold.ttf', sw=0.2)]
        fam_of = {e[2]: e[0] for e in index}
        st = {'glyph': np.ones((20, 80), np.uint8), 'sw': sw, 'slant': 0.0, 'cap': 20}
        with mock.patch.object(letterfit, 'best_width', lambda m, fp, feat: scores[fam_of[fp]]), \
                mock.patch.object(letterfit, 'plausible', lambda m, fp, capr: m), \
                mock.patch.object(page, 'missing_glyphs', lambda p, t: ''):
            return letterfit.group_font([(st, 'DAMN!')], role, self.ROLES, index, caption=caption)

    def test_the_role_font_stays_when_its_form_is_the_raws(self):
        h = self.choose({'Dialogue': (0.0, 100, 1.0, 0.1), 'Shout': (0.1, 100, 1.0, 0.1), 'Lib Condensed': (0.9, 100, 1.0, 0.0), 'Lib Bold': (0.8, 100, 1.0, 0.0)})
        self.assertTrue(h['role_font'])
        self.assertEqual(h['family'], 'Shout')

    def test_a_condensed_raw_takes_a_clearly_closer_library_font(self):
        h = self.choose({'Dialogue': (-0.5, 85, 0.75, 0.5), 'Shout': (-1.4, 85, 0.63, 0.9), 'Lib Condensed': (0.4, 100, 1.0, 0.0), 'Lib Bold': (-0.6, 85, 0.7, 0.6)})
        self.assertFalse(h['role_font'])
        self.assertEqual(h['family'], 'Lib Condensed')
        self.assertIn('wider', h['why'])

    def test_a_lines_lean_is_reviews_measure_on_its_letters(self):
        # (H1-1's upright balloons read 16-20 degrees by fontpick's slant: Wild Words Italic picked, then review called
        # it leaning where the raw's stand)
        g = np.zeros((40, 200), np.uint8)
        for x in range(10, 190, 30):
            g[5:35, x:x + 8] = 1
        self.assertEqual(letterfit.member_lean({'glyph': g, 'slant': 18.0}), 0.0)
        sheared = np.zeros_like(g)
        for y in range(40):
            sheared[y] = np.roll(g[y], int(round((20 - y) * 0.36)))  # (about 20 degrees, leaning right)
        self.assertGreater(letterfit.member_lean({'glyph': sheared, 'slant': 0.0}), 10)
        self.assertEqual(letterfit.member_lean({'glyph': np.zeros((4, 4), np.uint8), 'slant': 7.0}), 7.0)  # (too few letters)

    def test_the_works_dialogue_font_comes_before_the_library_when_it_fits(self):
        h = self.choose({'Dialogue': (0.0, 92, 0.94, 0.2), 'Shout': (-1.8, 85, 0.82, 2.0), 'Lib Condensed': (0.25, 100, 1.0, 0.0), 'Lib Bold': (0.2, 100, 1.0, 0.0)})
        self.assertEqual(h['family'], 'Dialogue')
        self.assertEqual(h['hscale'], 92)
        self.assertIn("work's dialogue font", h['why'])

    def test_a_lighter_font_taken_for_a_heavier_raw_is_bold(self):
        h = self.choose({'Dialogue': (0.0, 100, 0.94, 0.2), 'Shout': (-1.8, 85, 0.82, 2.0), 'Lib Condensed': (-1, 100, 1.0, 1), 'Lib Bold': (-1, 100, 1.0, 1)}, sw=0.3)
        self.assertEqual(h['family'], 'Dialogue')
        self.assertTrue(h.get('bold'))

    def test_a_caption_on_the_art_keeps_the_rules_font_of_another_form(self):
        # (Death Note p002's outlined narrations lean 14 degrees, Wild Words Int Bold Italic 24: CCPulpFiction Italic,
        # lighter than the raw, was taken from the library; the work's rules name Wild Words for its captions)
        scores = {'Dialogue': (-0.5, 100, 1.0, 0.5), 'Shout': (-0.36, 100, 1.0, 0.4), 'Lib Condensed': (0.2, 100, 1.0, 0.0), 'Lib Bold': (0.2, 100, 1.0, 0.0)}
        self.assertFalse(self.choose(scores)['role_font'])
        h = self.choose(scores, caption=True)
        self.assertEqual(h['family'], 'Shout')
        self.assertTrue(h['role_font'])

    def test_a_heavier_caption_takes_its_role_fonts_bold_face(self):
        # (the rules' narration font Italic, the raw's fill as heavy as its Bold Italic: that face, not the library's)
        index = [entry('Dialogue', self.ROLES['dialogue']), entry('WW Int', 'D:/biblioteca/fuentes/d/WW Int Italic.ttf', sw=0.14, slant=24),
                 entry('WW Int', 'D:/biblioteca/fuentes/d/WW Int Bold Italic.ttf', sw=0.19, slant=24),
                 entry('Lib Bold', 'D:/biblioteca/fuentes/Fuentes Para Manga & Comic/Bold.ttf', sw=0.19, slant=16)]
        scores = {'D:/biblioteca/fuentes/d/Dialogue.ttf': (-0.5, 100, 1.0, 0.5), 'D:/biblioteca/fuentes/d/WW Int Italic.ttf': (-0.3, 100, 1.0, 0.4),
                  'D:/biblioteca/fuentes/d/WW Int Bold Italic.ttf': (-0.35, 100, 1.0, 0.4), 'D:/biblioteca/fuentes/Fuentes Para Manga & Comic/Bold.ttf': (0.3, 100, 1.0, 0.0)}
        by_fp = {e[2]: e[1] for e in index}
        st = {'glyph': np.ones((60, 300), np.uint8), 'sw': 0.15, 'slant': 14.0, 'cap': 60, 'fill_sw': 0.2}
        with mock.patch.object(letterfit, 'best_width', lambda m, fp, feat: scores[by_fp[fp]]), \
                mock.patch.object(letterfit, 'plausible', lambda m, fp, capr: m), mock.patch.object(page, 'missing_glyphs', lambda p, t: ''):
            h = letterfit.group_font([(st, 'COUNTRY')], 'narration', {'dialogue': self.ROLES['dialogue'], 'narration': 'D:/biblioteca/fuentes/d/WW Int Italic.ttf'},
                                     index, caption=True)
        self.assertEqual(h['font_file'], 'd/WW Int Bold Italic.ttf')
        self.assertIn('as heavy', h['why'])

    def test_letters_on_their_own_ground_take_their_familys_lighter_face(self):
        # (Death Note p001's caption, black in a white outline on a black panel: its letters 0.14 of their height
        # measured as a font's, the shout font Wild Words Int Bold Italic 0.183, its Italic 0.144, the rules' narration)
        index = [entry('Dialogue', self.ROLES['dialogue']), entry('WW Int', 'D:/biblioteca/fuentes/d/WW Int Bold Italic.ttf', sw=0.183, slant=24),
                 entry('WW Int', 'D:/biblioteca/fuentes/d/WW Int Italic.ttf', sw=0.144, slant=24),
                 entry('WW', 'D:/biblioteca/fuentes/l/WW Italic_0.ttf', sw=0.143, slant=24)]
        roles = {'dialogue': self.ROLES['dialogue'], 'shout': 'D:/biblioteca/fuentes/d/WW Int Bold Italic.ttf',
                 'narration': 'D:/biblioteca/fuentes/d/WW Int Italic.ttf'}
        by_fp = {e[2]: e[1] for e in index}
        scores = {'D:/biblioteca/fuentes/d/Dialogue.ttf': (-0.5, 100, 1.0, 0.5), 'D:/biblioteca/fuentes/d/WW Int Bold Italic.ttf': (0.1, 100, 1.0, 0.1),
                  'D:/biblioteca/fuentes/d/WW Int Italic.ttf': (0.05, 100, 1.0, 0.1), 'D:/biblioteca/fuentes/l/WW Italic_0.ttf': (0.08, 100, 1.0, 0.1)}

        def choose(st):
            with mock.patch.object(letterfit, 'best_width', lambda m, fp, feat: scores[by_fp[fp]]), \
                    mock.patch.object(letterfit, 'plausible', lambda m, fp, capr: m), mock.patch.object(page, 'missing_glyphs', lambda p, t: ''):
                return letterfit.group_font([(st, 'DEATH')], 'shout', roles, index)
        st = {'glyph': np.ones((54, 240), np.uint8), 'sw': 0.142, 'slant': 14.0, 'cap': 54, 'fill_sw': 0.136, 'own_ground': True}
        h = choose(st)
        self.assertEqual(h['font_file'], 'd/WW Int Italic.ttf', '(the work\'s own face before the library\'s copy)')
        self.assertIn('lighter face', h['why'])
        # (other letters: their fill measured on the scan, the role's font kept)
        self.assertEqual(choose(dict(st, own_ground=False))['font_file'], 'd/WW Int Bold Italic.ttf')

    def test_the_weight_aimed_at(self):
        st = {'sw': 0.142, 'fill_sw': 0.136}
        self.assertAlmostEqual(letterfit.aim_weight([(st, 'A')]), letterfit.SCAN_WEIGHT * 0.142)
        self.assertEqual(letterfit.aim_weight([(dict(st, own_ground=True), 'A')]), 0.136)
        self.assertIsNone(letterfit.aim_weight([({}, 'A')]))

    def test_a_ringed_letterings_lean_is_no_other_form(self):
        # (the typesetter leans letters ringed on the art like the raw's: Wild Words Italic's 24 degrees for 14)
        g = np.zeros((40, 200), np.uint8)
        for x in range(10, 190, 30):
            g[5:35, x:x + 8] = 1
        st = {'glyph': g, 'sw': 0.14, 'slant': 0.0, 'cap': 30}
        feat = {'sw': 0.14, 'slant': 24.0, 'capr': 0.8}
        with mock.patch.object(letterfit, 'drawn', lambda fp, t, h, capr: g), mock.patch.object(letterfit, 'overlap', lambda a, b: 1.0):
            plain = letterfit.font_score([(st, 'IIIIII')], 'f.ttf', feat)
            ringed = letterfit.font_score([(dict(st, own_ground=True, fill_sw=0.14), 'IIIIII')], 'f.ttf', feat)
        self.assertGreater(plain[2], letterfit.FORM_OFF)
        self.assertAlmostEqual(ringed[2], 0.0)

    def test_small_letters_never_change_the_font(self):
        st = {'glyph': np.ones((6, 30), np.uint8), 'sw': 0.2, 'slant': 0.0, 'cap': 6}
        index = [entry('Dialogue', self.ROLES['dialogue']), entry('Lib Condensed', 'D:/biblioteca/fuentes/l/Cond.ttf')]
        fam_of = {e[2]: e[0] for e in index}
        scores = {'Dialogue': (-1.0, 85, 0.6, 1.0), 'Lib Condensed': (0.5, 100, 1.0, 0.0)}
        with mock.patch.object(letterfit, 'best_width', lambda m, fp, feat: scores[fam_of[fp]]), \
                mock.patch.object(letterfit, 'plausible', lambda m, fp, capr: m), mock.patch.object(page, 'missing_glyphs', lambda p, t: ''):
            h = letterfit.group_font([(st, 'UH')], 'dialogue', {'dialogue': self.ROLES['dialogue']}, index)
        self.assertTrue(h['role_font'])


class ColumnLetters(unittest.TestCase):
    def test_a_stack_is_laid_in_one_line_of_the_letters_read(self):
        # (H2-3's "Menu.1●END" down the margin, read "Menu`iOEND": "Menu" and "END" laid side by side)
        im = np.full((420, 60, 3), 255, np.uint8)
        for i, ch in enumerate('MenuXOEND'):
            put_text(im, ch, (12, 36 + 44 * i), 1.0, (0, 0, 0), 2)
        img, box, text = letterfit.column_letters(im, {'text_box': [0, 0, 60, 420], 'text': 'Menu`XOEND'})
        self.assertEqual(text, 'MenuXOEND')
        self.assertGreater(box[2] - box[0], 4 * (box[3] - box[1]))
        img, box, text = letterfit.column_letters(im, {'text_box': [0, 0, 60, 420], 'text': 'Menu.1●END'})
        self.assertEqual(text, 'MenuEND')
        self.assertGreater(box[2] - box[0], 3 * (box[3] - box[1]))

    def test_too_few_letters_are_no_line(self):
        im = np.full((100, 60, 3), 255, np.uint8)
        cv2.putText(im, 'A', (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        self.assertIsNone(letterfit.column_letters(im, {'text_box': [0, 0, 60, 100], 'text': 'A'}))


class HeavierFont(unittest.TestCase):
    ROLES = {'dialogue': 'D:/biblioteca/fuentes/d/Dialogue.ttf', 'shout': 'D:/biblioteca/fuentes/d/Shout Bold Italic.ttf',
             'narration': 'D:/biblioteca/fuentes/d/Narration Heavy.ttf'}

    def choose(self, fill_sw, color=(0, 0, 0)):
        """SBR's yellow laugh: the dialogue font's form is the raw's, its fill `fill_sw` heavy. Comic Heavy has
        rounded corners, Comic Sharp sharp ones."""
        index = [entry('Dialogue', self.ROLES['dialogue'], sw=0.126), entry('Shout', self.ROLES['shout'], sw=0.18, slant=24),
                 entry('Narration Heavy', self.ROLES['narration'], sw=0.2),
                 entry('Comic Heavy', 'D:/biblioteca/fuentes/Fuentes Para Manga & Comic/Heavy.ttf', sw=0.2),
                 entry('Comic Sharp', 'D:/biblioteca/fuentes/Fuentes Para Manga & Comic/Sharp.ttf', sw=0.2),
                 entry('Display Heavy', 'D:/biblioteca/fuentes/Otras/Display.ttf', sw=0.19)]
        scores = {'Dialogue': (0.1, 100, 1.0, 0.1), 'Shout': (-1.8, 85, 0.82, 2.0), 'Narration Heavy': (0.5, 100, 1.0, 0.0),
                  'Comic Heavy': (0.3, 100, 1.0, 0.05), 'Comic Sharp': (0.25, 100, 1.0, 0.05), 'Display Heavy': (0.6, 100, 1.0, 0.0)}
        fam_of = {e[2]: e[0] for e in index}
        st = {'glyph': np.ones((30, 120), np.uint8), 'sw': 0.2, 'slant': 0.0, 'cap': 30, 'fill_sw': fill_sw, 'color': list(color)}
        with mock.patch.object(letterfit, 'best_width', lambda m, fp, feat: scores[fam_of[fp]]), \
                mock.patch.object(letterfit, 'plausible', lambda m, fp, capr: m), mock.patch.object(page, 'missing_glyphs', lambda p, t: ''), \
                mock.patch.object(letterfit, 'corner_sharpness', lambda fp: 0.03 if 'Sharp' in fp else 0.004):
            return letterfit.group_font([(st, 'HAHA')], 'dialogue', self.ROLES, index)

    def test_heavy_coloured_lettering_takes_a_sharp_font_over_a_rounded_one(self):
        # (SBR's red shouts on yellow: Common Comic Bold read soft; the plain black ones keep the closest)
        self.assertEqual(self.choose(0.19, color=(141, 30, 0))['family'], 'Comic Sharp')
        self.assertEqual(self.choose(0.19)['family'], 'Comic Heavy')

    def test_a_clearly_heavier_raw_takes_a_lettering_font_as_heavy(self):
        # (not the narration font of the work, nor a general display face: one of the library's lettering fonts)
        h = self.choose(0.19)
        self.assertEqual(h['family'], 'Comic Heavy')
        self.assertFalse(h['role_font'])
        self.assertNotIn('bold', h)
        self.assertIn('heavier than Dialogue', h['why'])
        self.assertEqual(h['raw']['fill_weight'], 0.19)

    def test_a_worn_face_is_not_taken_for_clean_letters(self):
        # (CCElephantmenAged, its holes read as light as Death Note p001's clean caption: SanDiego 2005 BB Italic)
        self.assertEqual(self.choose(0.19)['family'], 'Comic Heavy')
        with mock.patch.object(fontpick, 'worn', lambda fp: 'Heavy.ttf' in fp):
            self.assertEqual(self.choose(0.19)['family'], 'Comic Sharp')

    def test_a_raw_a_little_heavier_keeps_the_role_font(self):
        h = self.choose(0.15)
        self.assertTrue(h['role_font'])
        self.assertEqual(h['family'], 'Dialogue')


class DisplayGroups(unittest.TestCase):
    def groups(self, styles, roles):
        items = [{'n': i + 1} for i in range(len(styles))]
        with mock.patch.object(letterfit, 'measure_item', lambda raw, it: (styles[it['n'] - 1], 'YOU')), \
                mock.patch('fontpick.same_style', lambda a, b: True):
            return [(r, [it['n'] for it, _, _ in g]) for r, g in letterfit.font_groups(None, items, lambda it: roles[it['n'] - 1])]

    def test_coloured_lettering_alike_is_one_group_across_roles(self):
        # (SBR's red "YOU DIDN'T CATCH ME!" a shout, its red "YOU LISTENING TO ME" dialogue: one font in the raw)
        red = {'color': [141, 30, 0]}
        self.assertEqual(self.groups([red, red, red], ['shout', 'dialogue', 'shout']), [('shout', [1, 2, 3])])
        yellow = {'color': [252, 253, 247], 'stroke': {'size': 3}}
        self.assertEqual(self.groups([yellow, yellow], ['dialogue', 'shout']), [('shout', [1, 2])])

    def test_plain_black_lettering_keeps_its_role_groups(self):
        black = {'color': [0, 0, 0]}
        self.assertEqual(self.groups([black, black], ['shout', 'dialogue']), [('shout', [1]), ('dialogue', [2])])


class CornerSharpness(unittest.TestCase):
    def test_square_corners_are_sharper_than_round_ones(self):
        fp = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
        if not os.path.exists(fp):
            self.skipTest('no DejaVu')
        self.assertGreater(letterfit.corner_sharpness(fp, 'EHLT'), letterfit.corner_sharpness(fp, 'OCSG'))
        self.assertEqual(letterfit.corner_sharpness('/nonexistent.ttf'), 0.0)


def letters_img(thick, outline=0, blur=3):
    """Capitals drawn `thick` px heavy (yellow in a black outline `outline` px wide, else black) on white, soft edges."""
    img = np.full((140, 420, 3), 255, np.uint8)
    m = np.zeros((140, 420), np.uint8)
    cv2.putText(m, 'HAHA HAH', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 1, 2)
    m = cv2.dilate(m, np.ones((thick, thick), np.uint8))  # (host cv2 draws one weight whatever the thickness)
    if outline:
        img[cv2.dilate(m, np.ones((2 * outline + 1, 2 * outline + 1), np.uint8)) > 0] = 0
        img[m > 0] = (9, 245, 253)
    else:
        img[m > 0] = 0
    return cv2.GaussianBlur(img, (blur, blur), 0)


class FillWeight(unittest.TestCase):
    IT = {'n': 1, 'kind': 'on_art', 'text_box': [4, 30, 410, 110], 'box': [4, 30, 410, 110], 'lines': [[4, 30, 410, 110]]}

    def test_heavier_strokes_weigh_more_and_blur_does_not(self):
        light, heavy = letterfit.fill_weight(letters_img(1), self.IT), letterfit.fill_weight(letters_img(5), self.IT)
        self.assertGreater(heavy, 1.5 * light)
        self.assertAlmostEqual(letterfit.fill_weight(letters_img(1, blur=5), self.IT), light, delta=0.1 * light)

    def test_outlined_letters_weigh_their_fill(self):
        # (an outline is set apart, as letter_items sets it: the fill is the font's own stroke)
        self.assertAlmostEqual(letterfit.fill_weight(letters_img(5, outline=3), self.IT), letterfit.fill_weight(letters_img(5), self.IT), delta=0.03)

    def test_outlined_letters_on_a_dotted_sky_weigh_their_letters(self):
        # (Death Note p002's heavy comic italic in a thick white outline over the sky's screentone: on the box's
        # colours the dots were letter pieces, its weight read 0.106 and Raleway Italic was taken for it)
        rng = np.random.default_rng(3)
        raw = np.where(rng.random((200, 520)) < 0.5, 40, 200).astype(np.uint8)
        t = np.zeros((200, 520), np.uint8)
        put_text(t, 'COUNTRY', (30, 130), 2.4, 255, 12)
        raw[cv2.dilate(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0], raw[t > 0] = 255, 0
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        ys, xs = np.nonzero(t)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        it = {'n': 1, 'kind': 'on_art', 'text': 'COUNTRY', 'text_box': box, 'box': box, 'lines': [box],
              'hint': {'color': '#000000', 'letter_height': box[3] - box[1], 'stroke': {'color': '#ffffff', 'width': 12.0}}}
        st, _ = letterfit.measure_item(raw, it)
        import fontpick
        clean = fontpick._ink_stats((t[box[1]:box[3], box[0]:box[2]] > 0).astype(np.uint8))['sw'] / st['cap']
        self.assertTrue(st.get('outlined_art'))
        self.assertAlmostEqual(st['sw'], clean, delta=0.1 * clean)

    def test_black_letters_white_outlined_on_a_black_ground_weigh_their_letters(self):
        # (Death Note p001's caption: raw_style read the white outline as the letters, their weight 0.308 for a
        # medium face (its letters 0.14), and a heavy condensed one was set for it; fontpick's measure of the line
        # reads them black in a white outline)
        t = np.zeros((240, 560), np.uint8)  # (letters apart, as the raw's: no pocket of the ground between their outlines)
        for k, ch in enumerate('DEATH'):
            cv2.putText(t, ch, (40 + 95 * k, 150), cv2.FONT_HERSHEY_SIMPLEX, 2.6, 255, 7)
        raw = np.zeros((240, 560), np.uint8)
        raw[cv2.dilate(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))) > 0], raw[t > 0] = 255, 0
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        ys, xs = np.nonzero(raw[..., 0])
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]  # (the outline's, as detect boxes it)
        it = {'n': 1, 'kind': 'on_art', 'text': 'DEATH', 'text_box': box, 'box': box, 'lines': [box]}
        cap = int(np.ptp(np.nonzero(t)[0])) + 1
        true = fontpick._ink_stats((t > 0).astype(np.uint8))['sw'] / cap
        style = {'color': [0, 0, 0], 'stroke': {'size': 30.0, 'color': '#ffffff'}, 'sw': true, 'cap': cap}
        self.assertAlmostEqual(letterfit.fill_weight(raw, it, style), true, delta=0.05 * true)
        self.assertGreater(letterfit.fill_weight(raw, it), 1.2 * true, '(without the style: the outline read)')

    def test_slivers_of_the_ground_by_the_letters_are_no_letters(self):
        # (the black between the white hair strands beside Death Note p001's caption, taller than its letters, read
        # their weight 0.106, 0.14 the letters)
        t = np.zeros((240, 640), np.uint8)
        for k, ch in enumerate('DEATH'):
            cv2.putText(t, ch, (40 + 95 * k, 150), cv2.FONT_HERSHEY_SIMPLEX, 2.6, 255, 7)
        raw = np.zeros((240, 640), np.uint8)
        raw[cv2.dilate(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))) > 0], raw[t > 0] = 255, 0
        ys, xs = np.nonzero(raw)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        for x in range(box[2] + 2, box[2] + 26, 6):  # (hair beside it: white strands 3 px apart, the black between closed)
            raw[40:200, x:x + 3] = 255
        raw[36:40, box[2] + 2:box[2] + 23], raw[200:204, box[2] + 2:box[2] + 23] = 255, 255
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        it = {'n': 1, 'kind': 'on_art', 'text': 'DEATH', 'text_box': box, 'box': box, 'lines': [box]}
        cap = int(np.ptp(np.nonzero(t)[0])) + 1
        true = fontpick._ink_stats((t > 0).astype(np.uint8))['sw'] / cap
        style = {'color': [0, 0, 0], 'stroke': {'size': 30.0, 'color': '#ffffff'}, 'sw': true, 'cap': cap}
        self.assertAlmostEqual(letterfit.fill_weight(raw, it, style), true, delta=0.05 * true)
        self.assertTrue(style.get('own_ground'))

    def test_hollow_letters_keep_their_contour_as_letters(self):
        # (its thin FLIPs: a black contour round white letters on the white ground, the contour the letters)
        rs = {'color': '#010101', 'stroke': None}
        hollow = {'color': [255, 255, 255], 'stroke': {'size': 4.0, 'color': '#000000'}, 'sw': 0.078, 'cap': 66}
        self.assertIsNone(letterfit.on_own_ground(rs, hollow, [255, 255, 255]))
        ring = dict(hollow, stroke={'size': 18.0, 'color': '#000000'})
        self.assertEqual(letterfit.on_own_ground(rs, ring, [255, 255, 255])['color'], '#ffffff')
        self.assertIsNone(letterfit.on_own_ground(rs, ring, [0, 0, 0]), '(its fill not the ground\'s)')


class Words(unittest.TestCase):
    def test_form_said(self):
        self.assertIn('wider', letterfit.form_said(0.63, 24, 10))
        self.assertIn('upright', letterfit.form_said(1.0, 0, 20))
        self.assertIn('slanted where they stand', letterfit.form_said(1.0, 24, 0))
        self.assertIn('more slanted', letterfit.form_said(1.0, 24, 10))

    def test_family_key_drops_face_words(self):
        self.assertEqual(letterfit.family_key('CC Wild Words Int Bold Italic'), letterfit.family_key('CC Wild Words'))

    def test_item_key_changes_with_the_box(self):
        a = {'n': 3, 'text_box': [1, 2, 30, 40]}
        self.assertNotEqual(letterfit.item_key(a), letterfit.item_key(dict(a, text_box=[1, 2, 31, 40])))

    def test_ocr_lines_for_shapes(self):
        self.assertEqual(letterfit.clean_ocr('[?] you'), 'YOU')
        self.assertEqual(letterfit.clean_ocr('!'), '')
        it = {'text': 'HE GOT\nMY GUN!', 'lines': [[0, 0, 50, 10], [0, 12, 70, 22]]}
        self.assertEqual(letterfit.item_line(it), ('MY GUN!', [0, 12, 70, 22]))

    def test_brief_hint(self):
        h = {'family': 'X', 'face': 'Bold', 'hscale': 92, 'role_font': False, 'why': 'w', 'score': 1, 'top': []}
        self.assertEqual(letterfit.brief_hint(h), {'family': 'X', 'face': 'Bold', 'hscale': 92, 'role_font': False, 'why': 'w'})


if __name__ == '__main__':
    unittest.main()


def cut_page():
    """A page (1200 x 1500) whose right edge cuts a balloon at its top, the balloon's left outline slanting in towards
    the bottom (the art beyond it grey, with dark strands), and its letters, read as lettering on the art: -> (raw BGR,
    detect's item)."""
    W, H = 1200, 1500
    im = np.full((H, W), 110, np.uint8)
    for y in range(0, H, 9):
        cv2.line(im, (0, y), (W, y + 30), 40, 2)
    poly = np.array([[950, 0], [W - 1, 0], [W - 1, 359], [1070, 359], [1000, 250]], np.int32)
    cv2.fillPoly(im, [poly], 255)
    cv2.polylines(im, [poly[[4, 0]], poly[[3, 4]]], False, 0, 3)
    cv2.line(im, (1070, 359), (W - 1, 359), 0, 3)
    for y in range(40, 300, 32):
        w = 120 if y < 220 else 60
        cv2.rectangle(im, (1100 - w // 2, y), (1100 + w // 2, y + 18), 0, 2)
    it = {'n': 1, 'kind': 'on_art', 'box': [1040, 40, 1160, 300], 'text_box': [1040, 40, 1160, 300], 'text': 'X', 'lines': []}
    return cv2.cvtColor(im, cv2.COLOR_GRAY2BGR), it


class Pg:
    def __init__(self, raw):
        self.raw = raw


class CutBalloon(unittest.TestCase):
    def test_lettering_on_the_art_inside_a_cut_balloon_has_its_room(self):
        raw, it = cut_page()
        room = flow.room_inside(raw, it)
        self.assertIsNotNone(room)
        self.assertTrue(room[100, 1100] and room[300, 1100])
        self.assertFalse(room[300, 1000])  # (the art beyond the outline)
        self.assertIsNone(flow.room_inside(raw, dict(it, n=2, sfx=True)))
        # (letters running out of the light region: lettering on the art, no room)
        self.assertIsNone(flow.room_inside(raw, dict(it, n=3, text_box=[900, 40, 1160, 300])))

    def test_its_rooms_narrow_where_the_balloon_does(self):
        raw, it = cut_page()
        pg_ = Pg(raw)
        rooms_of = letterfit.rooms_on(pg_, it, flow.room_inside(raw, it))
        r = rooms_of(30, 26)(9)
        self.assertEqual(len(r), 9)
        self.assertGreater(r[0], r[-1] + 40)  # (the left outline comes in towards the bottom)

    @unittest.skipUnless(os.path.exists(DEJAVU), 'no DejaVu font')
    def test_lines_broken_to_the_drawn_shape_stay_inside_it(self):
        from PIL import ImageFont
        raw, it = cut_page()
        pg_ = Pg(raw)
        rooms_of = letterfit.rooms_on(pg_, it, flow.room_inside(raw, it))
        text = 'AHORA QUE LO PIENSO, ANTES DIJISTE ALGO DE UN PROBLEMA. ¿VA TODO BIEN?'
        body, smaller = flow.broken_text(text, DEJAVU, 18, [1030, 30, 1170, 310], 9, 'box', rooms_of=rooms_of)
        self.assertIsNone(smaller)
        lines = body.split('\n')
        f = ImageFont.truetype(DEJAVU, 18)
        room = rooms_of(18 * 1.15, 18)(len(lines))
        for line, rm in zip(lines, room):
            self.assertLessEqual(f.getlength(line), rm)
        self.assertLess(f.getlength(lines[-1]), f.getlength(max(lines[:3], key=f.getlength)))

    @unittest.skipUnless(os.path.exists(DEJAVU), 'no DejaVu font')
    def test_no_room_at_the_size_falls_back_to_the_box(self):
        never = lambda pitch, size: (lambda n: [1.0] * n)
        body, _ = flow.broken_text('UNO DOS TRES CUATRO', DEJAVU, 16, [0, 0, 200, 200], 2, 'box', rooms_of=never)
        self.assertIn('\n', body)

    def test_the_margin_follows_the_raws_up_to_a_quarter_of_the_size(self):
        self.assertEqual(letterfit.keep_clear(None, 30), 4.0)
        self.assertEqual(letterfit.keep_clear({'clear': 2.5}, 30), 2.5)
        self.assertEqual(letterfit.keep_clear({'clear': 28}, 30), 7.5)
        self.assertEqual(letterfit.keep_clear({'clear': 10}, 30), 5.0)
        self.assertEqual(letterfit.keep_clear({'clear': 28}, 0), 4.0)


class OnTheOutline(unittest.TestCase):
    def touching(self, k):
        """Letters well inside an ellipse balloon and `k` px of them on its outline."""
        b = balloon((110, 80, 190, 120))
        filled = b['filled']
        edge = (filled > 0) & ~(cv2.erode(filled, np.ones((3, 3), np.uint8)) > 0)
        ys, xs = np.nonzero(edge)
        ink = np.zeros(filled.shape, bool)
        ink[82:118, 112:188] = True
        ink[ys[:k], xs[:k]] = True
        return dict(b, ink=ink, at=(0, 0))

    def test_letters_on_the_outline_where_the_raws_keep_clear(self):
        b = self.touching(20)
        got = letterfit.crowds(b, {'clear': 28.0, 'share': 0.0})
        self.assertEqual(got[0], 20)
        self.assertLess(got[1], 1)
        self.assertGreaterEqual(got[3], letterfit.CLEAR_NEAR - 1)  # (back in to CLEAR_NEAR from where the nearest is)
        self.assertTrue(letterfit.crowded(got, int(b['ink'].sum())))

    def test_none_where_the_raws_come_as_close(self):
        self.assertIsNone(letterfit.crowds(self.touching(20), {'clear': 6.0, 'share': 0.05}))
        self.assertIsNone(letterfit.crowds(self.touching(20), None))

    def test_none_well_inside_and_a_speck_is_no_check(self):
        self.assertIsNone(letterfit.crowds(balloon((110, 80, 190, 120)), {'clear': 28.0, 'share': 0.0}))
        b = self.touching(3)
        self.assertFalse(letterfit.crowded(letterfit.crowds(b, {'clear': 28.0, 'share': 0.0}), int(b['ink'].sum())))


class Moves(unittest.TestCase):
    def setUp(self):
        self.pg = mock.Mock(s=1.0)
        self.moves = []
        self.pg.c.run.side_effect = lambda op, layer=None, move=None: self.moves.append(tuple(move))

    def test_outline_moves_go_on_from_where_the_last_left_it(self):
        seq = [[('outline', 'on it', (0, 4))], []]
        with mock.patch.object(letterfit, 'item_issues', side_effect=lambda *a: seq.pop(0)):
            said = []
            got = letterfit.try_move(self.pg, 'es', 'f', 1, {}, 20, True, 'X', [('outline', 'crosses', (-1, 3))], said)
        self.assertEqual(got, [])
        self.assertEqual(self.moves, [(-1, 3), (0, 4)])
        self.assertEqual(said, ['moved -1, +7 px (outline)'])

    def test_moves_that_fix_nothing_are_undone_together(self):
        with mock.patch.object(letterfit, 'item_issues', return_value=[('outline', 'on it', (2, 0))]):
            said = []
            letterfit.try_move(self.pg, 'es', 'f', 1, {}, 20, True, 'X', [('outline', 'crosses', (2, 0))], said)
        self.assertEqual(self.moves, [(2, 0), (2, 0), (2, 0), (-6, 0)])
        self.assertEqual(said, [])

    def test_a_panel_move_in_fractions_of_a_pixel_is_said(self):
        # (the panel check counts the text's outline, a float: q15's "DEATH NOTE…" failed on the format)
        with mock.patch.object(letterfit, 'item_issues', return_value=[]):
            said = []
            letterfit.try_move(self.pg, 'es', 'f', 1, {}, 20, True, 'X', [('panel', 'crosses', (-3.5, 0.0))], said)
        self.assertEqual(said, ['moved -4, +0 px (panel)'])


class SharedMeasure(unittest.TestCase):
    """letter_items and review judge a text by one measure and limit, and review's fixes are the ladder's plans (f8:
    hscale 85 then "thin column"; a review fix of size 34.2 that took the text out of its balloon)."""
    it = {'text_box': [100, 100, 300, 300], 'lines': [[110, 100, 290, 130], [120, 140, 280, 170], [100, 180, 300, 210]]}

    def test_the_block_against_the_raws(self):
        wid, hei = letterfit.block_share([150, 100, 270, 300], self.it)
        self.assertAlmostEqual(wid, 0.6)
        self.assertAlmostEqual(hei, 1.0)
        self.assertTrue(letterfit.thin(wid, hei, 5))
        self.assertFalse(letterfit.thin(wid, hei, 2))  # (two lines are no column)
        self.assertFalse(letterfit.thin(0.95, 1.4, 5))
        self.assertTrue(letterfit.thin(0.85, 1.4, 5))

    def test_lines_joined_again_as_written(self):
        self.assertEqual(letterfit.unbroken('¡NYA-\nJA JA,\nES\nBROMA,\nNYA!'), '¡NYA-JA JA, ES BROMA, NYA!')
        self.assertEqual(letterfit.unbroken('ESO…\n- NO'), 'ESO… - NO')

    @unittest.skipUnless(os.path.exists(DEJAVU), 'no DejaVu font')
    def test_a_layers_leading_from_its_bounds(self):
        from PIL import ImageFont
        f = ImageFont.truetype(DEJAVU, 30)
        h = 39 - f.getbbox('HOLA', anchor='ls')[1] + f.getbbox('MUNDO', anchor='ls')[3]
        self.assertAlmostEqual(letterfit.layer_leading('HOLA\nMUNDO', DEJAVU, 30, h), 1.3, places=2)
        self.assertIsNone(letterfit.layer_leading('HOLA', DEJAVU, 30, 40))

    def test_of_raw_is_the_fonts_capitals_over_the_raws(self):
        self.assertAlmostEqual(letterfit.of_raw(32.6, 0.86, 28.0), 1.0, places=2)

    def test_a_plan_as_its_calls(self):
        p = {'size': 29.3, 'hscale': 92, 'text': '¿QUÉ…?\nESO ES…', 'width': 0.85, 'low': False}
        said = letterfit.plan_call(4, p, {'text': '¿QUÉ…? ESO\nES…', 'size': 27.9, 'hscale': 85})
        self.assertIn('"point": true', said)
        self.assertIn('"size": 29.3', said)
        self.assertIn('"hscale": 92', said)
        self.assertIn('center_in_balloon {"n":4}', said)
        same = letterfit.plan_call(4, p, {'text': p['text'], 'size': 27.9, 'hscale': 92})
        self.assertNotIn('text', same.split('then')[0].replace('edit_text', ''))

    def test_a_shorter_translation_says_what_fits(self):
        said = letterfit.shorter_said(4, 27.9, 32.6, {'size': 28.5})
        self.assertIn('shorter translation', said)
        self.assertIn('86%', said)
        self.assertIn('at most size 28.5', said)
        # (how long a translation fits: L2-2's "DAMN!" balloon held 5 letters where "¡DEMONIOS!" was cut)
        said = letterfit.shorter_said(1, 33.9, 37.7, None, {'each': [5]})
        self.assertIn('1 line of 5 letters', said)
        self.assertIn('2 lines of 6, 7 letters, about 13 in all', letterfit.shorter_said(4, 23.3, 30.2, None, {'each': [6, 7]}))

    @unittest.skipUnless(os.path.exists(DEJAVU), 'no DejaVu font')
    def test_the_rooms_letters_at_the_raws_size(self):
        raw, it = cut_page()
        pg_ = letterfit.RawPage(raw)
        got = letterfit.room_letters(pg_, it, 'DIJISTE ALGO', DEJAVU, 18)
        self.assertTrue(got and all(e > 0 for e in got['each']), got)
        big = letterfit.room_letters(pg_, it, 'DIJISTE ALGO', DEJAVU, 36)
        self.assertLess(sum(big['each']), sum(got['each']))

    @unittest.skipUnless(os.path.exists(DEJAVU), 'no DejaVu font')
    def test_the_ladder_planned_without_a_render(self):
        raw, it = cut_page()
        pg_ = letterfit.RawPage(raw)
        text = 'AHORA QUE LO PIENSO, ANTES DIJISTE ALGO DE UN PROBLEMA. ¿VA TODO BIEN?'
        p = letterfit.plan_ladder(pg_, it, text, DEJAVU, 18)
        self.assertEqual(p['size'], 18)
        self.assertFalse(p['low'])
        self.assertEqual(p['width'], letterfit.planned_width(it, p['text'], DEJAVU, 18))
        # (lines forced wider than the room at the top: smaller, under the floor; broken again it fits at the size)
        forced = 'AHORA QUE LO PIENSO, ANTES\nDIJISTE ALGO\nDE UN PROBLEMA.\n¿VA TODO BIEN?'
        pf = letterfit.plan_ladder(pg_, it, forced, DEJAVU, 18, forced=True)
        self.assertTrue(pf is None or pf['size'] < 18)
        best = letterfit.best_plan(pg_, it, forced, DEJAVU, 18)
        self.assertEqual(best['size'], 18)
        narrow = {'text': 'AHORA\nQUE\nLO', 'size': 18, 'hscale': 100}
        seen = letterfit.planned_width(it, narrow['text'], DEJAVU, 18)
        self.assertTrue(letterfit.wider(best, it, narrow, DEJAVU, seen))
        self.assertFalse(letterfit.wider(best, it, {'text': best['text'], 'size': 18, 'hscale': 100}, DEJAVU, best['width']))
        self.assertFalse(letterfit.wider(best, it, dict(narrow, size=20), DEJAVU, seen))  # (smaller)
        # (the view's bounds narrower than the font's advances: the plan taken to the view's measure is thin still)
        self.assertFalse(letterfit.wider(best, it, narrow, DEJAVU, seen * letterfit.NARROW / best['width'] * 0.9))


class HandFont(unittest.TestCase):
    def test_the_librarys_hand_fonts(self):
        for f in ('Fuentes CON TILDE/January Handwriting - TTF.ttf', '4. Notas, letreros & Otros/Arnold.TTF', 'KGPrimaryPenmanship2.ttf', 'Written in the Stars'):
            self.assertTrue(letterfit.hand_font(f), f)
        for f in ('Fuentes CON TILDE/KGRedHandsOutline.ttf', '1. Diálogos Principales/Latin Anime Ice.ttf', '5. Onomatopeyas/SeanHand.ttf', 'Open Sans'):
            self.assertFalse(letterfit.hand_font(f), f)

    @unittest.skipUnless(os.path.exists(DEJAVU), 'no DejaVu font')
    def test_accents_read_at_the_lettering_size(self):
        e = ('DejaVu', DEJAVU, DEJAVU, {'capr': 0.73})
        ink, length = fontpick.accent_marks(DEJAVU, 40, 0.73)
        self.assertGreater(ink, 0.01)
        self.assertGreater(length, 0.2)
        self.assertTrue(letterfit.accents_read(e, 40))
        with mock.patch.object(fontpick, 'accent_marks', return_value=(0.012, 0.24)):  # WrittenInTheStars' tick
            self.assertFalse(letterfit.accents_read(e, 40))

    def test_among_fonts_whose_accents_read_the_closest_weight_picks(self):
        # (dn p001's diary, a thin pen 0.113: WrittenInTheStars nearest by weight and shape, its accents a tick)
        def e(name, sw):
            return (name, f'4. Notas/{name}.ttf', f'/f/{name}.ttf', {'sw': sw, 'capr': 0.7})
        idx = [e('Stars Hand', 0.088), e('Heavy Hand', 0.124), e('Futura Hand', 0.084), e('Dad Hand', 0.110)]
        st = {'sw': 0.113, 'cap': 40.0, 'glyph': np.ones((40, 200), np.uint8)}
        reads = lambda fp, lh, capr, lower=True: (0.009, 0.24) if 'Stars' in fp else (0.017, 0.35)
        with mock.patch.object(letterfit, 'hand_measure', return_value=(st, 'I was bullied by')), \
                mock.patch.object(fontpick, 'accent_marks', side_effect=reads), \
                mock.patch.object(letterfit.P, 'missing_glyphs', return_value=''), \
                mock.patch.object(fontpick, 'caps_only', return_value=False), \
                mock.patch.object(letterfit, 'best_width', side_effect=lambda m, fp, f: (0.1 if 'Heavy' in fp else 0.0, 100)), \
                mock.patch('PIL.ImageFont.truetype', side_effect=OSError):
            h = letterfit.hand_hint(None, {'text': 'I was bullied by'}, {}, idx, 'ÁÉÍÓÚÑ¡¿')
        self.assertEqual(h['family'], 'Futura Hand')


class HeavySplit(unittest.TestCase):
    """q11: SBR's bold balloons and its plain ones, one lettering to the blur's weight, get a font each."""

    def m(self, n, fw):
        return ({'n': n}, {'fill_sw': fw}, 'X')

    def test_clearly_heavier_members_are_their_own_group(self):
        g = [self.m(3, 0.148), self.m(11, 0.154), self.m(14, 0.190), self.m(15, 0.197)]
        got = letterfit.heavy_split(g, {'sw': 0.126})
        self.assertEqual([[x[0]['n'] for x in p] for p in got], [[14, 15], [3, 11]])

    def test_one_lettering_stays_one_group(self):
        # (pruebas-facil's dialogue: every member under the bar; members about the bar are one lettering)
        g = [self.m(1, 0.146), self.m(4, 0.143), self.m(12, 0.155)]
        self.assertEqual(letterfit.heavy_split(g, {'sw': 0.126}), [g])
        g = [self.m(1, 0.165), self.m(2, 0.170)]
        self.assertEqual(letterfit.heavy_split(g, {'sw': 0.126}), [g])
        self.assertEqual(letterfit.heavy_split(g, None), [g])

    def test_an_italic_member_is_its_own_group(self):
        m = lambda n, sl: ({'n': n}, {'fill_sw': 0.19, 'slant': sl}, 'X')
        got = letterfit.heavy_split([m(14, 22.0), m(15, -4.0)], {'sw': 0.126})
        self.assertEqual([[x[0]['n'] for x in p] for p in got], [[14], [15]])
        # (pruebas-facil's dialogue: leans from -2 to 14 degrees, no gap of LEAN_SPLIT)
        g = [m(i, sl) for i, sl in enumerate((2.0, -2.0, 14.0, 0.0, -2.0, 4.0))]
        self.assertEqual(letterfit.heavy_split(g, {'sw': 0.126}), [g])


class LinesLeading(unittest.TestCase):
    """review's bar for a text's line pitch: what its accents take over the letters above them, lines centred."""
    FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'

    def setUp(self):
        if not os.path.exists(self.FONT):
            self.skipTest('no DejaVu Sans Bold')

    def test_an_accent_under_a_letter_takes_more_than_plain_capitals(self):
        with mock.patch.object(page, 'font_file', lambda f: f):
            plain = letterfit.lines_leading('HOLA\nMUNDO', self.FONT, 40)
            accent = letterfit.lines_leading('HOLA\nMÁS', self.FONT, 40)
            self.assertIsNone(letterfit.lines_leading('HOLA', self.FONT, 40))
        self.assertLess(plain, 1.0)
        self.assertGreater(accent, plain + 0.15)


class ArtClear(unittest.TestCase):
    """An open text keeps the raw's letters' distance from the drawing (q15's "NO… NO PUEDE SER…" left of a face)."""

    def test_the_drawing_beside_and_a_screentone_count_the_letters_do_not(self):
        raw = np.full((300, 400, 3), 255, np.uint8)
        raw[:, 300:] = 0                                  # the face
        raw[200:300:4, 200:300:4] = 0                     # a screentone under it
        raw[100:130, 100:200] = 0                         # the raw's letters
        it = {'text_box': [90, 90, 210, 140], 'lines': [[100, 100, 200, 130]]}
        with mock.patch('flow.item_ground', return_value=((255, 255, 255), 0.0)):
            dt, (X0, Y0) = letterfit.art_clear(raw, it, 150)
        self.assertAlmostEqual(dt[115 - Y0, 199 - X0], 85, delta=5)   # (to the screentone, closed into its patch)
        self.assertAlmostEqual(dt[115 - Y0, 260 - X0], 40, delta=3)   # (to the face; the letters no drawing)
        self.assertLess(dt[190 - Y0, 250 - X0], 15)


class SettleLikeRaw(unittest.TestCase):
    def test_a_fit_unlike_the_raws_lines_waits_for_one_like_them(self):
        # (yeo p001's 11-line caption: at the raw's size it fits only in 14 lines; at 92% in 12, as review calls like)
        plans = {42.7: '\n'.join(['X'] * 14), 41.0: '\n'.join(['X'] * 14), 39.3: '\n'.join(['X'] * 12)}
        state = {'text': 'X', 'size': 38.4}
        pg_ = mock.Mock(s=1.0); pg_.texts.side_effect = lambda lang: [dict(state, name='f')]

        def apply(pg_, lang, name, lid, it, body, size, hs, area, ol=0.0):
            state.update(text=body, size=size)
        ctx = {'text': 'X', 'forced': False, 'font_file': 'x.ttf', 'aim': 42.7, 'sure': True, 'hscale': 92, 'n_raw': 11,
               'area': [0, 0, 300, 900], 'like': {'n': 11, 'pause': False, 'tag': False}}
        issues = lambda *a: [] if state['size'] != 38.4 else [('outline', 'on it', (0, 1))]
        with mock.patch.object(letterfit.P, 'find', return_value={'id': 1}), mock.patch.object(letterfit.P, 'tree'), \
                mock.patch('letterfit.item_issues', side_effect=issues), mock.patch('letterfit.try_move', side_effect=lambda *a: a[8]), \
                mock.patch('letterfit.balloon_inside_page', return_value=None), mock.patch('letterfit.apply', side_effect=apply), \
                mock.patch('letterfit.plan', side_effect=lambda text, forced, ff, size, *a, **k: plans.get(size)):
            fit = letterfit.settle(pg_, 'es', 'f', {'kind': 'caption'}, ctx)
        self.assertEqual(fit['checks'], [])
        self.assertEqual((state['size'], state['text'].count('\n') + 1), (39.3, 12))
        # (no size near the raw's has lines like its own: the biggest that fits, as before)
        plans[39.3] = plans[42.7]; state.update(text='X', size=38.4)
        with mock.patch.object(letterfit.P, 'find', return_value={'id': 1}), mock.patch.object(letterfit.P, 'tree'), \
                mock.patch('letterfit.item_issues', side_effect=issues), mock.patch('letterfit.try_move', side_effect=lambda *a: a[8]), \
                mock.patch('letterfit.balloon_inside_page', return_value=None), mock.patch('letterfit.apply', side_effect=apply), \
                mock.patch('letterfit.plan', side_effect=lambda text, forced, ff, size, *a, **k: plans.get(size)):
            fit = letterfit.settle(pg_, 'es', 'f', {'kind': 'caption'}, ctx)
        self.assertEqual((fit['checks'], state['size']), ([], 42.7))


class OntoOther(unittest.TestCase):
    """Hiyoku p010: «SO IN SHORT…» in Spanish, taller than the raw's, ran onto «YET I HAVE NO MEMORY…»'s lines."""

    def test_onto_another_items_lines_unless_the_raws_meet_there(self):
        its = {15: {'n': 15, 'text_box': [262, 1259, 651, 1773], 'lines': [[280, 1301, 594, 1340], [300, 1627, 560, 1664]]},
               16: {'n': 16, 'text_box': [70, 1693, 369, 1985], 'lines': [[112, 1693, 330, 1730], [108, 1942, 329, 1985]]}}
        with mock.patch('flow.items_of', return_value=its):
            self.assertEqual(letterfit.onto_other(None, its[15], [270, 1225, 604, 1740]), (16, [108, 1693, 330, 1985]))
            self.assertIsNone(letterfit.onto_other(None, its[15], [270, 1290, 604, 1680]), 'clear of it')
            near = dict(its[15], lines=its[15]['lines'] + [[200, 1700, 300, 1720]])
            self.assertIsNone(letterfit.onto_other(None, near, [270, 1225, 604, 1740]), "the raw's own lines meet there")
