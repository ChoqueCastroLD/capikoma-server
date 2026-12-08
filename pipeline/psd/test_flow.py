#!/usr/bin/env python3
"""Unit tests of the outside agent's item flow (flow.py, page.item_numbers): no Capishot."""
import importlib.util, json, os, shutil, sys, tempfile, types, unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix='capikoma-test-flow-')
os.environ['CAPIKOMA_ROOT'] = TMP
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = ['page.py']
import cv2, numpy as np
from glyphs_for_tests import put_text
import page
import flow
import textmask


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)
    # (page.py reads its root at import: the other test files load their own, with theirs)
    for m in ('page', 'agent', 'flow'):
        sys.modules.pop(m, None)


def it(box, text_box=None):
    return {'box': box, 'text_box': text_box or [box[0] + 10, box[1] + 10, box[2] - 10, box[3] - 10]}


A, B, C = it([0, 0, 100, 100]), it([200, 0, 300, 100]), it([400, 0, 500, 100])


class WordsKept(unittest.TestCase):
    """edit_text's new words keep all the rest (t3-s-sbr-p001: "¡MALDITO!" lost the bold letter_items had just given it)."""

    def test_what_a_text_has_goes_with_its_new_words(self):
        t = {'font': 'CCMegaCity', 'fontStyle': 'Bold', 'bold': True, 'hscale': 85, 'size': 37.0, 'text': '¡MALDICIÓN!'}
        e = flow.words_kept({'n': 1, 'text': '¡MALDITO!'}, t)
        self.assertTrue(e['bold'])
        self.assertEqual((e['was_hscale'], e['was_size'], e['was_words']), (85, 37.0, '¡MALDICIÓN!'))
        self.assertTrue(e['font'].startswith('CCMegaCity'))

    def test_what_is_asked_wins(self):
        t = {'font': 'A', 'bold': True, 'hscale': 85, 'size': 37.0, 'text': 'x'}
        e = flow.words_kept({'n': 1, 'text': 'y', 'font': 'B', 'bold': False, 'hscale': 90, 'size': 20}, t)
        self.assertEqual((e['font'], e['bold'], e['hscale'], e['size']), ('B', False, 90, 20))
        self.assertNotIn('was_hscale', e)
        self.assertNotIn('was_size', e)

    def test_a_size_given_keeps_its_font_too(self):
        # (t3c's edit_text {"n":7,"text":"ASTON","size":105} went back to the role's font)
        self.assertTrue(flow.words_kept({'n': 7, 'text': 'ASTON', 'size': 105}, {'font': 'CC Wild', 'size': 90})['font'].startswith('CC Wild'))

    def test_a_percentage_width_reads_as_one(self):
        self.assertEqual(flow.words_kept({'n': 1, 'text': 'y'}, {'hscale': 8500})['was_hscale'], 85)

    def test_the_size_stays_unless_shorter_words_can_grow(self):
        k = flow.kept_size
        self.assertTrue(k(120, 90, 'x', 'much longer words'))           # (over the raw's: asked for)
        self.assertTrue(k(40, 50, 'same size words', 'same size wordz'))
        self.assertFalse(k(40, 50, '¡MALDITO!', '¡MALDICIÓN!'))          # (only as small as its old words needed)
        self.assertTrue(k(40, None, 'a', 'bbb'))

    def test_the_edit_goes_through_letter_item_with_them_and_back_in_its_place(self):
        calls = {}
        pg = types.SimpleNamespace(project='w', ch='c', pg='p', texts=lambda lang: [{'name': 'fragment_1_1', 'font': 'A', 'bold': True, 'hscale': 85, 'size': 37.0, 'text': 'OLD WORDS'}])
        with mock.patch.multiple(flow, base_lang=lambda p: 'es', text_names=lambda g, l, n: ['fragment_1_1'], column_of=lambda g, a: False, bound_to_place=lambda g, a: False, crossing=lambda *a: {'doc': None},
                                 item=lambda g, n: {'n': n}, items_of=lambda g: {}, page_letter_height=lambda v: 30,
                                 place_back=lambda *a: calls.setdefault('placed', a[2]),
                                 letter_item=lambda g, lang, it, e, lh: calls.update(e=e) or {'name': 'lang_es/fragment_1_1', 'state': 'ok'}):
            import textform
            with mock.patch.multiple(textform, look_now=lambda *a: {'color': '#ff0000'}, look_back=lambda g, l, n, was: calls.update(back=was)):
                got = flow.call_one(pg, 'edit_text', {'n': 1, 'text': '¡NEW!'})
        self.assertTrue(got.startswith('done: '))
        self.assertTrue(calls['e']['bold'])
        self.assertEqual(calls['back'], {'color': '#ff0000'})
        self.assertEqual(calls['placed'], 'fragment_1_1')

    def test_guion_words_of_an_item_with_one_text(self):
        pg = types.SimpleNamespace(project='w')
        with mock.patch.multiple(flow, base_lang=lambda p: 'es', text_names=lambda g, l, n: ['fragment_3_1'] if n == 3 else ['fragment_4_1', 'fragment_4_2']):
            self.assertEqual(flow.guion_words(pg, 'edit_text', {'n': 3, 'text': 'A\nB'}), {'n': 3, 'text': 'A\nB', 'lang': 'es'})
            self.assertEqual(flow.guion_words(pg, 'edit_text', {'name': 'fragment_3_1', 'text': 'A'})['n'], 3)
            self.assertIsNone(flow.guion_words(pg, 'edit_text', {'n': 4, 'text': 'A'}))
            self.assertIsNone(flow.guion_words(pg, 'edit_text', {'n': 3, 'size': 20}))
            self.assertIsNone(flow.guion_words(pg, 'text_style', {'n': 3, 'text': 'A'}))


class OneWordOnThePlace(unittest.TestCase):
    def test_the_two_checks_are_said_as_one(self):
        pg = types.SimpleNamespace(project='w')
        got = "done. CHECK fragment_2_1: crosses the panel's border (left) by 191 raw px. CHECK fragment_2_1: off the raw's letters' middle by dx 0, dy -34"
        with mock.patch.multiple(flow, call_one=lambda *a: got, base_lang=lambda p: 'es', skew_on_lean=lambda *a: ''):
            said = flow.call(pg, 'center_in_balloon', {'n': 2})
        self.assertIn("the raw's wins", said)
        self.assertIn('center_in_balloon {"n":2} first', said)


class ItemNumbers(unittest.TestCase):
    def test_a_fresh_page_numbers_in_reading_order(self):
        self.assertEqual(page.item_numbers([A, B, C]), [1, 2, 3])

    def test_the_layers_of_an_item_give_its_number(self):
        # (the automatic flow cleaned B as text 7, and lettered it)
        got = page.item_numbers([A, B, C], layers=[(7, [215, 15, 285, 85]), (7, [210, 20, 290, 80])])
        self.assertEqual(got[1], 7)
        self.assertEqual(len(set(got)), 3)

    def test_no_item_takes_a_number_used_elsewhere(self):
        # (text 2 sits outside every item: an item can't be 2, its layers would be in two places)
        got = page.item_numbers([A, B, C], layers=[(2, [600, 600, 700, 700])])
        self.assertNotIn(2, got)
        self.assertEqual(got[0], 1)

    def test_one_number_in_two_balloons_goes_to_one(self):
        # (fragment_8_1 "IF I FELT" and fragment_8_2 "CATCH ME": two balloons, one number by call order)
        got = page.item_numbers([A, B, C], layers=[(8, [10, 10, 90, 90]), (8, [220, 30, 280, 60])])
        self.assertEqual(got[0], 8)
        self.assertNotEqual(got[1], 8)
        self.assertEqual(len(set(got)), 3)

    def test_numbers_given_before_stay(self):
        saved = [{'n': 5, 'text_box': A['text_box']}, {'n': 1, 'text_box': B['text_box']}]
        self.assertEqual(page.item_numbers([A, B, C], saved=saved)[:2], [5, 1])

    def test_a_number_given_before_stays_when_its_text_lies_over_another_item(self):
        # (yeo p001: "ASTON" lettered wider than its sign, most of it over the next item's box; 8 became 17, edit_text n:8 failed)
        sign, next_sign = it([1740, 666, 1928, 766]), it([1768, 682, 2148, 975])
        saved = [{'n': 8, 'text_box': sign['text_box']}, {'n': 9, 'text_box': next_sign['text_box']}]
        layers = [(8, [1675, 698, 1994, 782]), (9, [1775, 759, 2141, 899])]
        self.assertEqual(page.item_numbers([sign, next_sign], layers=layers, saved=saved), [8, 9])

    def test_a_number_gone_from_detect_is_no_one_elses_and_comes_back(self):
        saved = [{'n': 1, 'text_box': A['text_box']}, {'n': 2, 'text_box': B['text_box'], 'gone': True}, {'n': 3, 'text_box': C['text_box']}]
        self.assertEqual(page.item_numbers([A, C], saved=saved), [1, 3])
        new = it([700, 0, 800, 100])
        self.assertEqual(page.item_numbers([A, new, C], saved=saved), [1, 4, 3])
        self.assertEqual(page.item_numbers([A, B, C], saved=saved), [1, 2, 3])

    def test_the_closest_row_given_before_wins(self):
        a, b = it([0, 0, 100, 100]), it([0, 0, 110, 100])
        saved = [{'n': 7, 'text_box': b['text_box']}, {'n': 4, 'text_box': a['text_box']}]
        self.assertEqual(page.item_numbers([a, b], saved=saved), [4, 7])

    def test_a_lama_piece_bigger_than_its_balloon_keeps_the_number(self):
        small = it([600, 480, 640, 520])
        saved = [{'n': 6, 'text_box': small['text_box']}]
        got = page.item_numbers([A, small], layers=[(6, [570, 450, 680, 560])], saved=saved)
        self.assertEqual(got[1], 6)
        # (and without a number given before, the piece's number is the item's)
        self.assertEqual(page.item_numbers([A, small], layers=[(6, [570, 450, 680, 560])])[1], 6)

    def test_the_mask_text_there_gives_its_number(self):
        got = page.item_numbers([A, B], mask=[(4, [215, 15, 285, 85]), (1, [900, 900, 950, 950])])
        self.assertEqual(got[1], 4)
        self.assertNotEqual(got[0], 1)  # (the mask's text 1 is elsewhere)

    def test_stable_when_numbered_again(self):
        layers = [(3, [10, 10, 90, 90])]
        first = page.item_numbers([A, B, C], layers=layers)
        saved = [{'n': n, 'text_box': x['text_box']} for n, x in zip(first, [A, B, C])]
        self.assertEqual(page.item_numbers([A, B, C], layers=layers, saved=saved), first)

    def test_box_n_and_free_n_keep_off_items(self):
        p = page.detect_nums_path('w', 'c1', 'p1')
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump({'items': [{'n': 1, 'text_box': [10, 10, 90, 90], 'box': [0, 0, 100, 100]}, {'n': 9, 'text_box': [210, 10, 290, 90], 'box': [200, 0, 300, 100]}]},
                  open(p, 'w'))
        self.assertEqual(page.box_n('w', 'c1', 'p1', [205, 5, 295, 95]), 9)
        self.assertIsNone(page.box_n('w', 'c1', 'p1', [600, 600, 700, 700]))
        self.assertEqual(page.free_n('w', 'c1', 'p1', {}), 10)
        self.assertEqual(page.tool_n('w', 'c1', 'p1', {}, [600, 600, 700, 700]), 10)
        rows = json.loads(open(p).read())['items'] + [{'n': 12, 'text_box': [600, 600, 700, 700], 'box': [600, 600, 700, 700], 'gone': True}]
        json.dump({'items': rows}, open(p, 'w'))
        self.assertIsNone(page.box_n('w', 'c1', 'p1', [600, 600, 700, 700]))
        self.assertEqual(page.free_n('w', 'c1', 'p1', {}), 13)


class Ladder(unittest.TestCase):
    def test_orders(self):
        self.assertEqual(flow.ladder_order('balloon', True), ['bubble_clean', 'fill', 'erase'])
        self.assertEqual(flow.ladder_order('balloon', False), ['bubble_clean', 'mask', 'erase'])
        self.assertEqual(flow.ladder_order('on_art', True), ['bubble_clean', 'fill', 'erase'])
        # (on the drawing: the mask model's pieces; erase only where it has none)
        self.assertEqual(flow.ladder_order('on_art', False), ['mask', 'erase'])
        self.assertEqual(flow.ladder_order('on_art', False, sfx=True), ['mask', 'erase'])
        # (letters on a see-through ground: their own AI mask, no fill before it)
        self.assertEqual(flow.ladder_order('balloon', True, see=True), ['mask'])

    def test_outlined_letters_on_clouds_are_their_shape_not_a_block(self):
        # (Death Note p010's "...DOWN TO SIXTH PLACE.": black letters in a thick white outline on a dark dotted sky;
        # erase's mask took the sky's dots and its brush made one block of the box, a smear after Manga LaMa)
        rng = np.random.default_rng(1)
        raw = np.where(rng.random((300, 500)) < 0.7, 40, 230).astype(np.uint8)
        t = np.zeros((300, 500), np.uint8)
        put_text(t, 'DOWN', (60, 190), 3.0, 255, 14)
        ring = cv2.dilate(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0
        raw[ring], raw[t > 0] = 255, 0
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        item = {'n': 5, 'kind': 'on_art', 'text_box': [60, 110, 400, 200], 'lines': [[60, 110, 400, 200]],
                'hint': {'color': '#000000', 'letter_height': 80, 'stroke': {'color': '#ffffff', 'width': 10.0}}}
        m = flow.outlined_ink(raw, item)
        self.assertTrue(m[t > 0].all())                               # every letter
        self.assertGreater(m[ring].mean(), 0.97)                       # and its outline
        self.assertLess(m.sum(), 1.3 * ring.sum())                     # not the sky round them
        self.assertIsNone(flow.outlined_ink(raw, {**item, 'hint': {'color': '#000000', 'letter_height': 80}}))
        self.assertIsNone(flow.outlined_ink(raw, {**item, 'kind': 'balloon'}))

    def test_light_letters_outlined_over_the_drawing_are_their_shape_alone(self):
        # (CMP4's SFX "SPLASH": white letters in a black outline across a drawn splash and hair, a panel border above;
        # the brush of their ink took the border and the hair, and Manga LaMa redrew the wing)
        raw = np.full((300, 600), 255, np.uint8)
        cv2.line(raw, (0, 92), (600, 92), 0, 5)                          # the panel border
        hair = np.zeros(raw.shape, np.uint8)
        cv2.ellipse(hair, (480, 230), (110, 60), 0, 0, 360, 1, -1)
        raw[hair > 0] = 30
        cv2.circle(raw, (500, 230), 6, 255, -1)                          # a glint in the hair
        t = np.zeros(raw.shape, np.uint8)
        cv2.putText(t, 'SPLASH', (70, 190), cv2.FONT_HERSHEY_SIMPLEX, 2.6, 255, 16)
        el = lambda d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
        ring = (cv2.dilate(t, el(9)) > 0) & ~(t > 0)                     # a 4 px outline
        raw[ring], raw[t > 0] = 0, 255
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        item = {'n': 5, 'kind': 'on_art', 'text_box': [70, 110, 520, 195], 'lines': [[70, 110, 520, 195]], 'hint': {'color': '#000000', 'letter_height': 85}}
        m = flow.outlined_fill_ink(raw, item)
        self.assertTrue(m[t > 0].all() and m[ring].all())               # every letter and its outline
        far = cv2.dilate(t, el(31)) == 0
        self.assertLess(m[far & (hair > 0)].mean(), 0.02)                # not the hair away from them
        self.assertFalse(m[85:100, :40].any())                           # nor the border away from them
        self.assertFalse(m[224:237, 494:507].any())                      # nor the glint
        # (dark letters on the art are no such lettering; a balloon is not looked at)
        dark = np.full((300, 600, 3), 255, np.uint8)
        cv2.putText(dark, 'SPLASH', (70, 190), cv2.FONT_HERSHEY_SIMPLEX, 2.6, (0, 0, 0), 16)
        self.assertIsNone(flow.outlined_fill_ink(dark, item))
        self.assertIsNone(flow.outlined_fill_ink(raw, {**item, 'kind': 'balloon'}))

    def test_a_fix_box_stays_off_a_panel_border(self):
        # (CMP4-sonnet: review's mask box over SPLASH ran up over the border above it, a call lost making it again)
        raw = np.full((300, 600, 3), 255, np.uint8)
        cv2.line(raw, (0, 92), (600, 92), (0, 0, 0), 5)
        cv2.line(raw, (300, 100), (300, 160), (0, 0, 0), 6)               # a letter's stem: no rule
        self.assertIn(flow.off_rules(raw, [60, 70, 500, 200], [80, 110, 480, 190])[1], range(96, 100))   # just past the border
        self.assertEqual(flow.off_rules(raw, [60, 70, 500, 200], [80, 110, 480, 190])[::2], [60, 500])
        self.assertEqual(flow.off_rules(raw, [60, 100, 500, 200], [80, 110, 480, 190]), [60, 100, 500, 200])

    def test_outlined_letters_take_their_outline_fringe_and_halo(self):
        # (Death Note p002: the mask stopped at the outline's edge; its antialiased fringe and the light halo past it
        # stayed, and Manga LaMa drew white strokes from them over the sky. Brushed as a hand does: all of it, one shape)
        rng = np.random.default_rng(4)
        raw = np.where(rng.random((300, 500)) < 0.7, 40, 230).astype(np.uint8)
        t = np.zeros((300, 500), np.uint8)
        put_text(t, 'DOWN', (60, 190), 3.0, 255, 14)
        el = lambda d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
        ring = cv2.dilate(t, el(21)) > 0
        fringe = (cv2.dilate(t, el(29)) > 0) & ~ring                    # 4 px of grey round the outline
        raw[fringe], raw[ring], raw[t > 0] = 190, 255, 0
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        item = {'n': 5, 'kind': 'on_art', 'text_box': [60, 110, 400, 200], 'lines': [[60, 110, 400, 200]],
                'hint': {'color': '#000000', 'letter_height': 80, 'stroke': {'color': '#ffffff', 'width': 10.0}}}
        m = flow.outlined_ink(raw, item)
        self.assertTrue(m[fringe].all())                                # the fringe
        past = (cv2.dilate(t, el(29 + 2 * flow.HALO_MARGIN)) > 0) & ~(cv2.dilate(t, el(29)) > 0)
        self.assertGreater(m[past].mean(), 0.9)                         # and a margin round it
        cnts, hier = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        self.assertEqual(len(cnts), 1)                                  # one shape, no hole
        far = cv2.dilate(t, el(2 * 40 + 1)) == 0
        self.assertFalse(m[far].any())                                  # the sky past it stays

    def test_outlined_letters_over_a_white_wall_keep_its_windows(self):
        # (Death Note p002's narration over a building: the letters and their white outline go, the window grid
        # round them stays for Manga LaMa; never the see-through path, whose mask took the windows too)
        rng = np.random.default_rng(2)
        raw = np.full((400, 500), 255, np.uint8)
        raw[:200] = np.where(rng.random((200, 500)) < 0.7, 40, 230)
        for y in range(215, 400, 16):
            for x in range(5, 500, 15):
                raw[y:y + 10, x:x + 10] = 0
        t = np.zeros((400, 500), np.uint8)
        put_text(t, 'DOWN', (60, 140), 3.0, 255, 14)
        put_text(t, 'TOWN', (60, 330), 3.0, 255, 14)
        ring = cv2.dilate(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0
        raw[ring], raw[t > 0] = 255, 0
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        item = {'n': 1, 'kind': 'on_art', 'text_box': [60, 60, 400, 340], 'lines': [[60, 60, 400, 150], [60, 250, 400, 340]],
                'hint': {'color': '#000000', 'letter_height': 80, 'stroke': {'color': '#ffffff', 'width': 10.0}}}
        m = flow.outlined_ink(raw, item)
        self.assertTrue(m[t > 0].all())
        top, wall = np.zeros_like(m), np.zeros_like(m)
        top[:200], wall[220:] = True, True
        self.assertGreater(m[ring & top].mean(), 0.97)                  # the outline on the sky
        # (the halo's reach round the outline is brushed, the white wall between windows too and the windows it
        # closes in; past it the grid stays)
        r = flow.HALO_MAX + flow.HALO_MARGIN + int(0.12 * 80) + 4
        reach = cv2.dilate(ring.astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8)) > 0
        win = (cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) == 0) & wall & ~reach
        self.assertLess(m[win].mean(), 0.02)                            # not the windows round them

    def test_outlined_lines_fused_take_the_islands_between_them(self):
        # (Death Note p002's right narration: the outlines of its lines fuse and close off bits of the dotted sky
        # between them; kept, Manga LaMa filled round them and they stayed as specks in the fill, the person's
        # "rayones". An island a letter or more across is the drawing: it stays)
        rng = np.random.default_rng(3)
        raw = np.where(rng.random((400, 600), ) < 0.7, 40, 230).astype(np.uint8)
        t = np.zeros((400, 600), np.uint8)
        cv2.putText(t, 'WITH', (60, 140), cv2.FONT_HERSHEY_SIMPLEX, 3.0, 255, 14)
        cv2.putText(t, 'WITH', (60, 212), cv2.FONT_HERSHEY_SIMPLEX, 3.0, 255, 14)
        ring = cv2.dilate(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0
        raw[ring], raw[t > 0] = 255, 0
        raw[146:154, 90:100] = 40                                       # sky closed off between the lines
        big = np.zeros(raw.shape, bool)
        big[250:390, 380:590] = True                                    # and a wide piece of the drawing
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        item = {'n': 1, 'kind': 'on_art', 'text_box': [60, 75, 270, 215], 'lines': [[60, 75, 270, 143], [60, 147, 270, 215]],
                'hint': {'color': '#000000', 'letter_height': 80, 'stroke': {'color': '#ffffff', 'width': 10.0}}}
        m = flow.outlined_ink(raw, item)
        cnts, hier = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = [c for c, h in zip(cnts, hier[0]) if h[3] >= 0 and cv2.contourArea(c) < 80 ** 2]
        self.assertEqual(holes, [])                                     # no island smaller than a letter left
        self.assertTrue(m[146:154, 90:100].all())
        self.assertFalse(m[big].any())
        self.assertIsNone(flow.see_through(raw, item))

    def test_next(self):
        o = ['bubble_clean', 'fill', 'erase']
        self.assertIsNone(flow.ladder_next(o, 'bubble_clean', 'ok'))
        self.assertEqual(flow.ladder_next(o, 'bubble_clean', 'refused'), 'fill')
        self.assertEqual(flow.ladder_next(o, 'bubble_clean', 'left'), 'fill')
        self.assertEqual(flow.ladder_next(o, 'fill', 'left'), 'erase')
        self.assertIsNone(flow.ladder_next(o, 'erase', 'left'))
        self.assertIsNone(flow.ladder_next(o, 'erase', 'waiting'))
        self.assertIsNone(flow.ladder_next(['bubble_clean', 'erase'], 'bubble_clean', 'waiting'))


class LettersLeft(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((200, 300, 3), 255, np.uint8)
        cv2.putText(self.raw, 'HEY', (90, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 4)
        self.box = [85, 75, 200, 120]

    def test_all_gone(self):
        share, k, at = flow.letters_left(self.raw, np.full_like(self.raw, 255), self.box)
        self.assertEqual(k, 0)
        self.assertIsNone(at)

    def test_some_left(self):
        clean = np.full_like(self.raw, 255)
        clean[:, 150:] = self.raw[:, 150:]
        share, k, at = flow.letters_left(self.raw, clean, self.box)
        self.assertGreater(share, 0.1)
        self.assertGreaterEqual(at[0], 140)

    def test_a_stain_counts(self):
        # (yellow letters outlined in black, filled with an olive stain instead of the white)
        raw = np.full((200, 300, 3), 255, np.uint8)
        cv2.putText(raw, 'GUN', (90, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 220, 255), 6)
        clean = np.full_like(raw, 255)
        clean[raw[..., 0] < 200] = (60, 120, 120)
        self.assertGreater(flow.letters_left(raw, clean, self.box)[0], 0.5)

    def test_an_outline_through_the_box_is_no_letter(self):
        raw = self.raw.copy()
        cv2.line(raw, (60, 118), (230, 118), (0, 0, 0), 3)  # (the balloon's outline under the letters)
        clean = np.full_like(raw, 255)
        cv2.line(clean, (60, 118), (230, 118), (0, 0, 0), 3)
        self.assertEqual(flow.letters_left(raw, clean, self.box)[1], 0)

    def test_a_border_running_to_the_page_edge_is_no_letter(self):
        # (SBR "Shut": the border the letters cut, its piece on to the page's right edge, was "left" and the ladder
        # went on to erase the drawing)
        raw = np.full((200, 300, 3), 255, np.uint8)
        cv2.putText(raw, 'Shut', (120, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 4)
        cv2.line(raw, (215, 80), (299, 80), (0, 0, 0), 4)
        clean = np.full_like(raw, 255)
        cv2.line(clean, (215, 80), (299, 80), (0, 0, 0), 4)
        self.assertEqual(flow.letters_left(raw, clean, [115, 72, 300, 120])[1], 0)
        self.assertGreater(flow.letters_left(raw, raw, [115, 72, 300, 120])[0], 0.9)


class SfxPolicy(unittest.TestCase):
    EN = {'obra': {'idioma_original': 'en', 'idioma_base': 'es'}}

    def test_a_latin_raws_sfx_are_translated_by_default(self):
        self.assertTrue(flow.sfx_policy(self.EN)[0])
        self.assertFalse(flow.sfx_policy({'obra': {'idioma_original': 'ja'}})[0])

    def test_a_rule_about_the_drawings_japanese_sfx_says_nothing_of_the_raws_own(self):
        rl = {**self.EN, 'traduccion': ['No se traducen ni se limpian las onomatopeyas dibujadas en el arte (japonesas).'],
              'estilo': {'es': ['sfx: no se traducen ni se limpian (onomatopeyas japonesas del dibujo)']}}
        self.assertTrue(flow.sfx_policy(rl)[0])

    def test_the_rules_say_it(self):
        self.assertFalse(flow.sfx_policy({**self.EN, 'traduccion': ['Las onomatopeyas se dejan como están.']})[0])
        self.assertTrue(flow.sfx_policy({'obra': {'idioma_original': 'ja'}, 'notas': 'SFX: se traducen todos'})[0])
        self.assertFalse(flow.sfx_policy({'obra': {**self.EN['obra'], 'sfx': 'dejar'}})[0])
        self.assertTrue(flow.sfx_policy({'obra': {'idioma_original': 'ja'}, 'sfx': True})[0])


class CleanAll(unittest.TestCase):
    """clean_items "all": which items it takes (the ladder itself needs Capishot)."""

    def run_all(self, rl, a, more=None):
        items = {**(more or {}), 1: {'n': 1, 'kind': 'balloon', 'text_box': [0, 0, 9, 9]}, 2: {'n': 2, 'kind': 'on_art', 'text_box': [0, 0, 9, 9], 'sfx': True},
                 3: {'n': 3, 'kind': 'on_art', 'text_box': [0, 0, 9, 9], 'sfx': True, 'sure': False}, 4: {'n': 4, 'kind': 'on_art', 'text_box': [0, 0, 9, 9], 'sfx': True},
                 5: {'n': 5, 'kind': 'balloon', 'text_box': [0, 0, 9, 9], 'sure': False}}
        pg_ = type('Pg', (), {'project': 'x', '_items': items, '_rejected': set()})()
        old = flow.clean_item, flow.propose_unsure, page.rules
        flow.clean_item = lambda pg_, it, redo=False, by='': {'n': it['n'], 'state': 'mask_proposed', 'masks': [f"m{it['n']}"]} if it.get('sfx') else {'n': it['n'], 'state': 'ok'}
        flow.propose_unsure = lambda pg_, it, by='': {'n': it['n'], 'state': 'mask_proposed', 'sure': False, 'masks': [f"m{it['n']}"]}
        page.rules = lambda p: rl
        try:
            with mock.patch.object(flow, 'note_clean_asked'):
                return json.loads(flow.clean_items(pg_, a))
        finally:
            flow.clean_item, flow.propose_unsure, page.rules = old

    def test_sfx_are_cleaned_when_the_rules_translate_them_and_every_mask_is_listed(self):
        got = self.run_all(SfxPolicy.EN, {'items': 'all', 'except': [4]})
        st = {r['n']: r['state'] for r in got['items']}
        # (the proposal on the art comes with its mask ready; the one in a balloon is left to look at)
        self.assertEqual(st, {1: 'ok', 2: 'mask_proposed', 3: 'mask_proposed', 5: 'skipped'})
        self.assertEqual(got['masks'], ['m2', 'm3'])
        self.assertIs(next(r for r in got['items'] if r['n'] == 3)['sure'], False)
        self.assertIn('ai_remove', got['next'])
        self.assertTrue(got['sfx']['cleaned'])

    def test_an_unsure_balloon_with_letters_is_cleaned(self):
        # (sbr2 p002's last "HAH": detect's `lettering`, cleaned by "all" like a sure one; the other proposal still skipped)
        got = self.run_all(SfxPolicy.EN, {'items': 'all'}, more={6: {'n': 6, 'kind': 'balloon', 'text_box': [0, 0, 9, 9], 'sure': False, 'lettering': True}})
        rows = {r['n']: r for r in got['items']}
        self.assertEqual((rows[6]['state'], rows[6].get('lettering'), rows[5]['state']), ('ok', True, 'skipped'))

    def test_sfx_kept_as_drawn_are_skipped_saying_why(self):
        got = self.run_all({'obra': {'idioma_original': 'ja'}}, {'items': 'all'})
        rows = {r['n']: r for r in got['items']}
        self.assertEqual(rows[2]['state'], 'skipped')
        self.assertIn('keeps as drawn', rows[2]['note'])
        self.assertEqual(rows[3]['state'], 'skipped')
        self.assertNotIn('masks', got)


class InArtKept(unittest.TestCase):
    """Lettering drawn in the art (detect's in_art) stays unless the agent asks for it (q13's logo, dictionary page)."""

    def pg(self):
        items = {4: {'n': 4, 'kind': 'balloon', 'text_box': [0, 0, 9, 9], 'in_art': 'printed in the drawing in another script'},
                 5: {'n': 5, 'kind': 'balloon', 'text_box': [0, 0, 9, 9]},
                 7: {'n': 7, 'kind': 'on_art', 'text_box': [0, 0, 9, 9], 'in_art': 'a name printed on a drawn object'}}
        return type('Pg', (), {'project': 'x', '_items': items, '_rejected': set()})()

    def run_clean(self, a):
        pg_ = self.pg()
        with mock.patch.object(flow, 'note_clean_asked'), mock.patch.object(flow, 'clean_item', lambda pg_, it, redo=False, by='': {'n': it['n'], 'state': 'ok'}), \
                mock.patch.object(page, 'rules', lambda p: SfxPolicy.EN):
            return {r['n']: r for r in json.loads(flow.clean_items(pg_, a))['items']}

    def test_all_and_by_number_leave_it_saying_how_to_ask(self):
        for a in ({'items': 'all'}, {'items': [4, 5, 7]}):
            rows = self.run_clean(a)
            self.assertEqual({n: r['state'] for n, r in rows.items()}, {4: 'skipped', 5: 'ok', 7: 'skipped'})
            self.assertIn('"in_art":true', rows[7]['note'])

    def test_asked_it_is_cleaned(self):
        self.assertEqual(self.run_clean({'items': [7], 'in_art': True})[7]['state'], 'ok')
        rows = self.run_clean({'items': 'all', 'in_art': [7]})
        self.assertEqual((rows[4]['state'], rows[7]['state']), ('skipped', 'ok'))

    def test_page_auto_items(self):
        do, kept = flow.art_kept(self.pg(), [{'n': 5, 'text': 'MUERTE'}, {'n': 7, 'text': 'DEATH NOTE'}, {'n': 4, 'text': 'x', 'in_art': True}])
        self.assertEqual([e['n'] for e in do], [5, 4])
        self.assertEqual([k['n'] for k in kept], [7])


class HandLines(unittest.TestCase):
    QUADS = [[0, 1901, 207, 1776, 239, 1834, 20, 1959], [94, 1936, 374, 1789, 399, 1838, 119, 1986],
             [124, 2000, 610, 1748, 634, 1800, 148, 2052], [159, 2067, 370, 1956, 393, 2002, 183, 2113]]

    def test_broken_as_the_raw_lines_run(self):
        it = {'quads': self.QUADS}
        got = flow.hand_lines('XX, día XX Me acosaron C-o Nakamura, D-rou E-ji Oqawa', it).split('\n')
        self.assertEqual(got, ['XX, día XX', 'Me acosaron', 'C-o Nakamura, D-rou', 'E-ji Oqawa'])
        # (the agent's own breaks, or no tilted lines: as given)
        self.assertEqual(flow.hand_lines('A\nB C', it), 'A\nB C')
        self.assertEqual(flow.hand_lines('A B C', {}), 'A B C')

    def test_its_pitch_across_the_tilt(self):
        p = flow.hand_pitch({'quads': self.QUADS})
        self.assertTrue(55 <= p <= 85, p)


class Unsure(unittest.TestCase):
    """propose_unsure: a proposal on the art gets its AI mask from its letters, nothing else changes."""

    def pg(self):
        items = {7: {'n': 7, 'kind': 'on_art', 'sfx': True, 'sure': False, 'text_box': [100, 100, 200, 150], 'box': [100, 100, 200, 150]},
                 9: {'n': 9, 'kind': 'balloon', 'text_box': [160, 160, 220, 260], 'box': [150, 140, 240, 280], 'balloon_box': [150, 140, 240, 280]},
                 2: {'n': 2, 'kind': 'balloon', 'text_box': [500, 500, 560, 560], 'box': [490, 490, 570, 570]}}
        pg_ = mock.Mock(project='x', ch='t01', pg='p001', raw=np.zeros((600, 600, 3), np.uint8), _items=items, _rejected=set(), by='agente:t')
        pg_.cleans.return_value, pg_.waiting.return_value = [], []
        return pg_

    def test_its_mask_is_made_from_its_pieces(self):
        pg_ = self.pg()
        pg_.H, pg_.W, pg_.s = 600, 600, 1
        labels = np.zeros((600, 600), np.uint16)
        labels[110:140, 110:190] = 1
        ps = [{'id': 1, 'group': 1, 'box': [110, 110, 190, 140], 'area': 2400, 'score': 0.9, 'suggested': False}]
        pg_._pieces = (textmask.Pieces(ps, labels), {1: 7})
        with mock.patch.object(flow.P, 'aimask_save', return_value={'id': 'm4'}) as sv:
            got = flow.propose_unsure(pg_, pg_._items[7])
        self.assertEqual((got['state'], got['sure'], got['masks']), ('mask_proposed', False, ['m4']))
        self.assertIn('ai_remove {"mask":"m4"}', got['next'])
        self.assertIn('"reject":[7]', got['next'])
        self.assertTrue(sv.call_args[0][3][120, 150])
        pg_.run.assert_not_called()

    def test_no_piece_leaves_it_to_look_at(self):
        pg_ = self.pg()
        pg_._pieces = (None, {})
        got = flow.propose_unsure(pg_, pg_._items[7])
        self.assertEqual(got['state'], 'skipped')
        self.assertIn('no piece', got['note'])

    def test_cleaned_already_is_skipped(self):
        pg_ = self.pg()
        pg_.cleans.return_value = [{'name': 'fragment_7_1'}]
        with mock.patch.object(flow.P, 'aimask_make') as mk:
            self.assertEqual(flow.propose_unsure(pg_, pg_._items[7])['state'], 'skipped')
        mk.assert_not_called()


def see_page(ground='drawing', white=0.7, wide=False, ink=0):
    """A see-through balloon (Your Eyes Only's): a drawing (diagonal strokes, a grey sign letter) under a translucent
    white inside an ellipse with a dark outline, and black letters with a white rim on it; or a plain white balloon,
    or a flat yellow one. `ink`: the letters' grey (SBR's pale greyish-pink ones 170). `wide`: a last line wider than the balloon, its letters across the outline and on the
    drawing past it (yeo's "ACQUAINTANCE"). -> (raw BGR, its item, the raw without the letters, the letters' mask)."""
    H, W = 520, 520
    base = np.full((H, W, 3), 150, np.uint8)
    rng = np.random.default_rng(3)
    for k in range(40):
        x = int(rng.integers(-200, W))
        cv2.line(base, (x, 0), (x + 260, H), int(rng.integers(20, 120)), int(rng.integers(2, 7)))
    put_text(base, 'H', (300, 420), 4, (40, 40, 40), 18)  # (the sign behind)
    inside = np.zeros((H, W), np.uint8)
    cv2.ellipse(inside, (260, 260), (170, 230), 0, 0, 360, 1, -1)
    raw = base.copy()
    if ground == 'drawing':
        raw[inside > 0] = (white * 255 + (1 - white) * base[inside > 0]).astype(np.uint8)
    else:
        raw[inside > 0] = (255, 255, 255) if ground == 'white' else (0, 230, 255)
    clean = raw.copy()
    letters = np.zeros((H, W), np.uint8)
    for i, word in enumerate(('LOOKS', 'LIKE', 'NO ONE')):
        put_text(letters, word, (140, 190 + 60 * i), 1.6, 1, 6)
    rim = cv2.dilate(letters, np.ones((7, 7), np.uint8)) > 0
    raw[rim] = 255
    raw[letters > 0] = ink
    cv2.ellipse(raw, (260, 260), (170, 230), 0, 0, 360, (30, 30, 30), 4)
    cv2.ellipse(clean, (260, 260), (170, 230), 0, 0, 360, (30, 30, 30), 4)
    lines = [[140, 160 + 60 * i, 140 + 60 * len(w), 195 + 60 * i] for i, w in enumerate(('LOOKS', 'LIKE', 'NO ONE'))]
    it_ = {'n': 10, 'kind': 'balloon', 'text_box': [135, 155, 420, 320], 'balloon_box': [88, 28, 432, 492], 'lines': lines}
    if wide:
        # (over the outline, as a letterer draws it)
        w_ = np.zeros((H, W), np.uint8)
        cv2.putText(w_, 'ACQUAINTANCES', (70, 400), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 1, 6)
        raw[cv2.dilate(w_, np.ones((7, 7), np.uint8)) > 0] = 255
        raw[w_ > 0] = 0
        letters |= w_
        ys, xs = np.nonzero(w_)
        it_['lines'] = lines + [[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]]
        it_['text_box'] = [int(xs.min()), 155, int(xs.max()) + 1, int(ys.max()) + 1]
    return raw, it_, clean, letters > 0


class SeeThrough(unittest.TestCase):
    """A see-through balloon's letters go to an AI mask of their own, the drawing and a sign seen through it stay."""

    def test_found_on_the_drawing_seen_through_not_on_a_plain_or_coloured_balloon(self):
        raw, it_, _, _ = see_page()
        st = flow.see_through_of(raw, it_)
        self.assertIsNotNone(st)
        self.assertIsNotNone(st['ellipse'])
        for g in ('white', 'yellow'):
            raw, it_, _, _ = see_page(g)
            self.assertIsNone(flow.see_through_of(raw, it_), g)

    def test_pale_letters_on_a_plain_white_balloon_are_no_see_through(self):
        # (SBR's greyish-pink "HEY…": over the dark cut, its letters were all the ground's texture, its clean an AI
        # mask of nothing and the letters left)
        raw, it_, _, _ = see_page('white', ink=170)
        self.assertIsNone(flow.see_through_of(raw, it_))
        raw, it_, _, _ = see_page(ink=170)
        self.assertIsNotNone(flow.see_through_of(raw, it_))

    def test_its_letters_and_rim_without_the_sign_or_the_outline(self):
        raw, it_, _, letters = see_page()
        st = flow.see_through_of(raw, it_)
        ink = flow.see_through_ink(raw, it_, st)
        self.assertGreater((ink & letters).sum(), 0.9 * letters.sum())
        # (the grey sign letter seen through, the balloon's outline and the drawing stay out)
        sign = np.zeros(letters.shape, np.uint8)
        cv2.putText(sign, 'H', (300, 420), cv2.FONT_HERSHEY_SIMPLEX, 4, 1, 18)
        self.assertEqual(int((ink & (sign > 0)).sum()), 0)
        ring = np.zeros(letters.shape, np.uint8)
        cv2.ellipse(ring, (260, 260), (170, 230), 0, 0, 360, 1, 4)
        self.assertEqual(int((ink & (ring > 0)).sum()), 0)
        self.assertLess((ink & ~letters).sum(), 0.1 * letters.sum())
        both = flow.see_through_rim(raw, ink, st)
        rim = (cv2.dilate(letters.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~letters
        self.assertGreater((both & rim).sum(), 0.9 * rim.sum())

    def test_its_mask_is_proposed_and_nothing_changed(self):
        raw, it_, _, letters = see_page()
        pg_ = mock.Mock(project='x', ch='t01', pg='p001', raw=raw, H=raw.shape[0], W=raw.shape[1], s=1, by='agente:t', _pieces=(None, {}))
        with mock.patch.object(flow.P, 'aimask_save', return_value={'id': 'm3'}) as sv, mock.patch.object(flow.P, 'aimask_mark') as mk, mock.patch.object(flow.P, 'aimask_land_save') as ld:
            said, refused = flow.run_rung(pg_, 'mask', it_)
        self.assertEqual(mk.call_args[1]['room']['ellipse'][:2], [260.0, 260.0])  # (its balloon, for lettering's room)
        self.assertTrue(refused)
        self.assertIn('AI mask m3', said)
        self.assertEqual(pg_.proposed, ['m3'])
        m = sv.call_args[0][3] > 0
        self.assertEqual(sv.call_args[0][6], flow.P.SEE_THROUGH_SOURCE)  # (lettering finds the balloon's room past its letters)
        self.assertGreater((m & letters).sum(), 0.95 * letters.sum())
        ring = np.zeros(letters.shape, np.uint8)
        cv2.ellipse(ring, (260, 260), (170, 230), 0, 0, 360, 1, 2)
        land = ld.call_args[0][4] > 0
        self.assertGreater((land & letters).sum(), 0.95 * letters.sum())  # (the letters take Manga LaMa's pixels ...)
        self.assertLess((land & (ring > 0)).sum(), 0.05 * ring.sum())  # (... the outline stays the raw's)
        self.assertLessEqual(land.sum(), m.sum())  # (... and the drawing between them too)
        pg_.run.assert_not_called()

    def test_a_mask_step_that_finds_nothing_goes_on_to_the_code_letters(self):
        # (una obra de prueba p006: grey narration on a sky, "no letters found on its see-through ground", left uncleaned and
        # lettered over; ai_mask from letters found them)
        H, W = 300, 400
        raw = np.repeat(np.linspace(120, 230, H, dtype=np.uint8)[:, None], W, 1)[..., None].repeat(3, 2).copy()
        letters = np.zeros((H, W), np.uint8)
        put_text(letters, 'LOOKS', (60, 150), 1.6, 1, 6)
        raw[letters > 0] = 60
        it_ = {'n': 4, 'kind': 'narration', 'text_box': [55, 110, 340, 160], 'lines': [[55, 110, 340, 160]], 'hint': {'letter_height': 40}}
        pg_ = mock.Mock(project='x', ch='t01', pg='p006', raw=raw, H=H, W=W, s=1, by='agente:t', _pieces=(None, {}))
        with mock.patch.object(flow, 'see_through', return_value={'res': 1}), mock.patch.object(flow, 'see_through_mask', return_value=flow.NO_SEE_THROUGH), \
                mock.patch.object(flow.P, 'aimask_save', return_value={'id': 'm7'}) as sv:
            said, refused = flow.run_rung(pg_, 'mask', it_)
        self.assertIn('AI mask m7', said)
        self.assertEqual(pg_.proposed, ['m7'])
        self.assertEqual(sv.call_args[0][6], 'letters')
        m = sv.call_args[0][3] > 0
        self.assertGreater((m & (letters > 0)).sum(), 0.95 * (letters > 0).sum())
        self.assertLess(m.sum(), 0.5 * (285 * 50))                               # (the letters, not the box)

    def test_on_an_enlarged_raw_the_model_pieces_take_their_halo(self):
        # (una obra de prueba, a raw enlarged 3.3x with blocks: a mask of the letters alone left their halo of blocks and Manga
        # LaMa drew letters again from it; page_auto's mask from the model's pieces is grown like ai_mask's from letters)
        raw = np.full((300, 400, 3), 255, np.uint8)
        it_ = {'n': 2, 'kind': 'narration', 'text_box': [55, 110, 340, 160], 'lines': [[55, 110, 340, 160]], 'hint': {'letter_height': 12}}
        pg_ = mock.Mock(project='x', ch='t01', pg='p003', raw=raw, H=300, W=400, s=1, by='agente:t')
        pg_.__dict__['_item_pieces'] = {}
        letters = np.zeros((300, 400), bool); letters[130:140, 100:300] = True
        seen = []
        with mock.patch.object(flow, 'pieces_of', return_value=(object(), {})), mock.patch.object(flow.P, 'aimask_save', return_value={'id': 'm4'}), \
                mock.patch.object(flow.textmask, 'item_mask', side_effect=lambda got, it, owned, grow, raw: seen.append(grow) or letters):
            with mock.patch.object(flow.P, 'raw_enlarged', return_value=None):
                flow.pieces_proposed(pg_, it_)
            with mock.patch.object(flow.P, 'raw_enlarged', return_value=3.28):
                said = flow.pieces_proposed(pg_, it_)
        self.assertEqual(seen, [None, 10])                                       # (the default, then 3 px x 3.28)
        self.assertIn('AI mask m4', said)

    def test_a_line_wider_than_the_balloon_goes_whole(self):
        # (yeo's "ACQUAINTANCE": its letters at and past the rim, a row of letter bits once Manga LaMa ran)
        raw, it_, _, letters = see_page(wide=True)
        st = flow.see_through_of(raw, it_)
        self.assertIsNotNone(st)
        ink = flow.see_through_ink(raw, it_, st)
        # (the outline's own line stays: the letters' bits on it are the line)
        line = flow.outline_band(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), st['ellipse'], st['th'])
        past = letters & ~st['zone'] & (line == 0)
        self.assertGreater(int(past.sum()), 500)
        self.assertGreater((ink & past).sum(), 0.9 * past.sum())
        self.assertLess((ink & ~letters & (line == 0)).sum(), 0.1 * letters.sum())
        pg_ = mock.Mock(project='x', ch='t01', pg='p001', raw=raw, H=raw.shape[0], W=raw.shape[1], s=1, by='agente:t', _pieces=(None, {}))
        with mock.patch.object(flow.P, 'aimask_save', return_value={'id': 'm3'}) as sv, mock.patch.object(flow.P, 'aimask_mark'):
            flow.run_rung(pg_, 'mask', it_)
        m = sv.call_args[0][3] > 0
        self.assertGreater((m & letters & (line == 0)).sum(), 0.97 * (letters & (line == 0)).sum())

    def test_a_sign_letter_on_its_line_past_the_balloon_stays(self):
        # (detect put a sign's letters on a balloon's line: past the balloon, apart from its letters, none of it)
        raw, it_, _, _ = see_page()
        cv2.putText(raw, 'E', (460, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 6)
        it_ = dict(it_, lines=it_['lines'][:2] + [[140, 260, 505, 305]])
        st = flow.see_through_of(raw, it_)
        ink = flow.see_through_ink(raw, it_, st)
        self.assertEqual(int(ink[:, 440:].sum()), 0)


class WaitingLettersWhite(unittest.TestCase):
    def test_a_see_through_masks_letters_and_balloon_are_white_for_the_room(self):
        g = np.full((100, 100), 216, np.uint8)
        g[40:50, 30:70] = 0  # (the raw's letters, still there)
        am = np.zeros((100, 100), np.uint8); am[38:52, 28:72] = 255
        masks = {'masks': {'m1': {'state': 'draft', 'source': page.SEE_THROUGH_SOURCE, 'room': {'s': 1, 'box': [20, 20, 80, 80]}},
                           'm2': {'state': 'queued', 'source': 'letters'}}}
        with mock.patch.object(page, 'load_aimasks', return_value=masks), mock.patch.object(page, 'aimask_load', return_value=({}, am)):
            out = page.waiting_letters_white('x', 't01', 'p001', g)
        self.assertTrue((out[20:80, 20:80] == 255).all())
        self.assertEqual(int(out[10, 10]), 216)
        self.assertEqual(int(g[45, 50]), 0)  # (a copy: the page itself is as it was)
        # (another AI mask, an SFX's on the art, is no balloon's room)
        masks['masks']['m1']['source'] = 'letters'
        with mock.patch.object(page, 'load_aimasks', return_value=masks), mock.patch.object(page, 'aimask_load', return_value=({}, am)):
            self.assertIs(page.waiting_letters_white('x', 't01', 'p001', g), g)


class Syllables(unittest.TestCase):
    """q12: the raw's "EVERY- / ONE…" may be followed, a word broken between its syllables; q15: never 3 letters or
    fewer alone on a line ("CUA- / DERNO", "MUER- / TE!"), and only when no layout fits the words whole."""
    def test_spanish_syllables(self):
        split = lambda w: '-'.join(w[a:b] for a, b in zip([0] + flow.syllable_cuts(w), flow.syllable_cuts(w) + [len(w)]))
        self.assertEqual(split('instrumento'), 'instru-mento')
        self.assertEqual(split('¡INSTRUMENTO…!'), '¡INSTRU-MENTO…!')
        self.assertEqual(split('muchachos'), 'mucha-chos')
        self.assertEqual(split('pantalones'), 'panta-lones')
        # (4 letters on each side at least: no "CUA-", no "-TE!")
        self.assertEqual(split('CUADERNO'), 'CUADERNO')
        self.assertEqual(split('MUERTE!'), 'MUERTE!')
        self.assertEqual(split('TODOS…'), 'TODOS…')
        self.assertEqual(flow.syllable_cuts('esa'), [])
        # (a shout's last syllable 3 letters with its marks: H2-1's "¡TRASTEA!!" in two lines like the raw's)
        self.assertEqual(split('¡TRASTEA!!'), '¡TRAS-TEA!!')
        self.assertEqual(split('TRASTEA'), 'TRASTEA')
        self.assertEqual(split('¡CUADERNO!'), '¡CUADERNO!')

    def test_the_raws_hyphen_lets_a_word_break_and_shows_only_at_a_lines_end(self):
        self.assertTrue(flow.raw_lines({'text': 'EVERY-\nONe...', 'lines': [[0, 0, 1, 1]] * 2})['hyphen'])
        self.assertNotIn('hyphen', flow.raw_lines({'text': 'I SAID\n-NO!', 'lines': [[0, 0, 1, 1]] * 2}))
        w, g = flow.tokens('¡PANTALONES…!', syllables=True)
        self.assertEqual(w, ['¡PANTA\u00ad', 'LONES…!'])
        self.assertEqual(flow.join_line(w, g, 0, 1), '¡PANTA-')
        self.assertEqual(flow.join_line(w, g, 0, 2), '¡PANTALONES…!')
        self.assertEqual(flow.tokens('¡PANTALONES…!')[0], ['¡PANTALONES…!'])
        # (a compound of the text's own: the raw's hyphen is its)
        self.assertEqual(flow.tokens('¿Se fue Faris-chan?', syllables=True)[0], ['¿Se', 'fue', 'Faris-', 'chan?'])
        # (a part broken off is no short word alone)
        self.assertFalse(flow.lone_word(['¡TO-', 'DOS…!']))
        self.assertTrue(flow.lone_word(['¡NO', 'PUEDO MÁS!']))

    def test_a_leading_ellipsis_goes_on_its_own_line_like_the_raws(self):
        # (Fire Punch p001: «...» / «BROTH-» / «ER!»: «...» / «¡HER-» / «MANO!», never «...¡HERMANO!» on one line)
        like = flow.raw_lines({'text': '...\nBROTH-\nER!', 'lines': [[0, 0, 1, 1]] * 3})
        self.assertTrue(like['lead_dots'] and like['hyphen'])
        w, g = flow.tokens('...¡HERMANO!', syllables='raw')
        self.assertEqual(w, ['...', '¡HER\u00ad', 'MANO!'])
        self.assertEqual(flow.join_line(w, g, 0, 3), '...¡HERMANO!')
        # (a raw that breaks a word itself lets 3 letters go before the hyphen; ours keep 4)
        self.assertEqual(flow.tokens('¡HERMANO!', syllables=True)[0], ['¡HERMANO!'])
        wid = {'...': 15.0, '¡HER\u00ad': 45.0, 'MANO!': 50.0}
        got = flow.pick_lines(w, [wid[x] for x in w], 8, 20, 60, 70, 3, 'box', glue=g, like=like)
        self.assertEqual(got, ['...', '¡HER-', 'MANO!'])

    def test_a_balloon_crossed_by_a_line_keeps_the_lines_room(self):
        # (a line of letters from the outline across: a bay, not a hole; its room was nothing)
        reg = np.zeros((200, 200), bool)
        reg[42:158, 42:158] = True
        reg[95:110, 42:120] = False  # (the letters, from the left outline)
        it = {'lines': [[42, 95, 120, 110], [300, 300, 320, 320]]}
        got = flow.lines_in(reg, it)
        self.assertTrue(got[102, 42:158].all(), 'the line is inside its balloon')
        self.assertEqual(int(got.sum()), 116 * 116, 'and nothing else')

    def test_a_narrow_room_breaks_the_word_like_the_raw(self):
        # (each token as wide as its letters: the room fits "PANTA-" but not "PANTALONES…")
        w, g = flow.tokens('PANTALONES…', syllables=True)
        wid = {'PANTA\u00ad': 30.0, 'LONES…': 40.0}
        got = flow.pick_lines(w, [wid[x] for x in w], 8, 20, 50, 60, 2, 'box', glue=g, like={'n': 2, 'pause': False, 'tag': False, 'hyphen': True})
        self.assertEqual(got, ['PANTA-', 'LONES…'])
        # (room for it whole: one line, no break)
        self.assertEqual(flow.pick_lines(w, [wid[x] for x in w], 8, 20, 200, 20, 1, 'box', glue=g), ['PANTALONES…'])

    def test_a_sound_effects_word_has_room_for_the_raws_size(self):
        # (QP2's dn p001 "FLAP" over the raw's "FLIP": fitted into the raw's 86 px, set at 70% of its letters)
        dv = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
        got = flow.sfx_room({}, [1096, 159, 1182, 233], 'FLAP', dv, 70)
        self.assertGreater(got[2] - got[0], 150)
        self.assertAlmostEqual((got[0] + got[2]) / 2, 1139, delta=1)
        self.assertEqual(got[1::2], [159, 233])
        # (a word that fits keeps the raw's room; narrowed, it takes as much less)
        self.assertEqual(flow.sfx_room({}, [0, 0, 400, 80], 'FLAP', dv, 70), [0, 0, 400, 80])
        self.assertLess(flow.sfx_room({}, [1096, 159, 1182, 233], 'FLAP', dv, 70, 60)[2], got[2])

    def test_words_whole_when_a_layout_fits_them_though_the_raw_hyphenates(self):
        # (q15: "UN CUA- / DERNO" for the raw's "NOTE- / BOOK": the words fit whole, so whole)
        import letterfit
        like = {'n': 7, 'pause': False, 'tag': False, 'hyphen': True}
        got = letterfit.plan('UN CUADERNO DE LA MUERTE', False, '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 40, 100, None, [0, 0, 400, 600], 7, like=like)
        self.assertNotIn('-', got)

    def test_spanish_breaks_a_long_word_the_raw_does_not(self):
        # (L6-5: "AGRADECIMIENTO" fit no line of its caption at the raw's size, and the whole text went to 72%)
        import letterfit
        DEJAVU = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
        text = 'EL FESTIVAL DE AGRADECIMIENTO'
        self.assertIsNone(letterfit.plan(text, False, DEJAVU, 30, 100, None, [0, 0, 250, 600], 4))
        got = letterfit.plan(text, False, DEJAVU, 30, 100, None, [0, 0, 250, 600], 4, syllables=True)
        self.assertIn('-\n', got)
        self.assertIn('AGRADECIMIENTO', got.replace('-\n', ''))
        # (words whole when they fit)
        self.assertNotIn('-', letterfit.plan(text, False, DEJAVU, 30, 100, None, [0, 0, 600, 600], 2, syllables=True))

    def test_a_word_is_broken_once_at_most(self):
        w, g = flow.tokens('AGRADECIMIENTO', syllables=True)
        self.assertEqual(w, ['AGRA­', 'DE­', 'CI­', 'MIENTO'])
        wid = {'AGRA­': 40.0, 'DE­': 20.0, 'CI­': 20.0, 'MIENTO': 60.0}
        # (room for "AGRA-" / "DECI-" / "MIENTO" alone: no layout, never a word in three)
        self.assertIsNone(flow.pick_lines(w, [wid[x] for x in w], 8, 20, 70, 100, 3, 'box', glue=g))
        self.assertEqual(flow.pick_lines(w, [wid[x] for x in w], 8, 20, 90, 100, 2, 'box', glue=g), ['AGRADECI-', 'MIENTO'])

    def test_vowels_side_by_side_stay_together(self):
        self.assertNotIn(4, flow.syllable_cuts('TENÍAMOS', 2))
        self.assertIn(2, flow.syllable_cuts('TENÍAMOS', 2))

    def test_a_short_stack_is_no_short_word(self):
        self.assertTrue(flow.short_word('HAA'))
        self.assertFalse(flow.short_word('H\nA\nA'))

    def test_one_word_whole_a_little_smaller_before_a_hyphen(self):
        # (the layout that keeps it on its line counts: "PATÉTICO." was compared with itself, and cut)
        got, size = flow.broken_text('PATÉTICO.', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 20.0, [0, 0, 118, 40], 1, 'oval', syllables=True)
        self.assertEqual(got, 'PATÉTICO.')
        self.assertLess(size, 20.0)

    def test_a_laugh_stacked_like_the_raws(self):
        it_ = {'lines': [[0, 0, 1, 1]] * 6, 'text_box': [0, 0, 100, 600]}
        self.assertEqual(flow.laugh_stack(it_, '¡¡FUAJAJAJAJA!!'), '¡¡FUA-\nJA-\nJA-\nJA-\nJA!!')
        self.assertIsNone(flow.laugh_stack(dict(it_, text_box=[0, 0, 600, 100]), '¡¡FUAJAJAJAJA!!'))
        self.assertIsNone(flow.laugh_stack(it_, 'DOS PALABRAS'))

    def test_a_hint_to_another_font_takes_a_reason(self):
        role = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
        other = {'font_file': '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf'}
        it_ = {'n': 3, 'hint': {'color': '#000000'}}
        # (black letters, "heavier" by their ring)
        self.assertIsNone(flow.hint_kept(dict(other, heavy=['x']), it_, 'HOLA', role, {}))
        # (SBR's yellow shouts are)
        self.assertTrue(flow.hint_kept(dict(other, heavy=['x']), {'n': 3, 'hint': {'color': '#ffd000'}}, 'HOLA', role, {}))
        # (the role's font has these words' letters)
        self.assertIsNone(flow.hint_kept(dict(other, why="the role's font lacks letters here"), it_, 'HOLA', role, {}))
        # (one balloon of six)
        self.assertIsNone(flow.hint_kept(other, it_, 'HOLA', role, {'no_hint': {3}}))
        self.assertTrue(flow.hint_kept(other, it_, 'HOLA', role, {}))

    def test_a_block_on_the_art_is_capped_about_its_middle(self):
        ops, moves = [], []
        bounds = [[100, 100, 500, 200], [175, 118, 425, 182]]

        class C:
            def run(self, cmd, **kw):
                if cmd == 'type.edit':
                    moves.append(kw['move'])
                return {'bounds': bounds[0 if not ops else 1]}
        # (a sound's text then where the raw's starts, centre_item)
        pg_ = mock.Mock(c=C(), s=1, raw=np.full((400, 600, 3), 255, np.uint8))
        pg_.texts.return_value = [{'name': 'f', 'size': 40.0, 'text': 'Zas'}]
        pg_.do.side_effect = ops.append
        with mock.patch.object(flow, 'centre_item') as centred:
            flow.block_cap(pg_, 'es', 'f', 1, {'text_box': [200, 120, 300, 180]}, 40.0, sfx=True)
        # (a sound's one word: its height alone, 100 tall for 1.2 of the raw's 60 (its width is sound_fit's, on the raw's letters))
        self.assertEqual(ops[0]['size'], 28.8)
        self.assertEqual(moves, [[0.0, 0.0]])
        centred.assert_called_once()

    def test_a_block_of_lines_or_one_as_small_is_left(self):
        pg_ = mock.Mock(s=1)
        pg_.c.run.return_value = {'bounds': [100, 100, 500, 200]}
        pg_.texts.return_value = [{'name': 'f', 'size': 40.0, 'text': 'SAN\nDIEGO'}]
        flow.block_cap(pg_, 'es', 'f', 1, {'text_box': [200, 120, 300, 180]}, 40.0)
        pg_.do.assert_not_called()

    def test_letters_one_under_the_other(self):
        self.assertTrue(flow.stacked('H\nA\nA'))
        self.assertFalse(flow.stacked('HAA'))
        self.assertFalse(flow.stacked('¿QUÉ\nPASA?'))

    def test_hyphen_only_after_shrinking_a_little(self):
        import letterfit
        letterfit_hyphen_first = letterfit.hyphen_first
        tries = [(40.0, 100, False), (34.0, 100, False), (30.0, 100, False)]
        self.assertEqual(letterfit_hyphen_first(tries, 40.0, True),
                         [(40.0, 100, False, False), (34.0, 100, False, False), (40.0, 100, False, True), (34.0, 100, False, True), (30.0, 100, False, True)])
        self.assertEqual(letterfit_hyphen_first(tries, 40.0, False), [t + (False,) for t in tries])

    def test_never_more_lines_asked_than_words(self):
        # (q12: 6 words were asked the raw's 8 lines; 5 of them is like the raw's, 3 is not)
        like = {'n': 8, 'pause': True, 'tag': True}
        self.assertEqual(flow.unlike_lines(['¡No', 'puedo', 'arrastrarlos', 'a esto,', 'nya!'], like), [])
        self.assertEqual(flow.unlike_lines(['¡No puedo arrastrarlos', 'a esto,', 'nya!'], like), ['3 lines where the raw has 8 (its 6 words take 6 at most)'])
        # (fewer words than the raw's lines: about a word a line; q8's 3 words in 2 lines for the raw's 4)
        four = {'n': 4, 'pause': False, 'tag': False}
        self.assertEqual(flow.unlike_lines(['¡HASTA LUEGO,', 'KYOUMA!'], four), ['2 lines where the raw has 4 (its 3 words take 3 at most)'])
        self.assertEqual(flow.unlike_lines(['¡HASTA', 'LUEGO,', 'KYOUMA!'], four), [])

    def test_letterfit_takes_a_syllable_break_as_the_raws(self):
        import letterfit
        self.assertTrue(letterfit.own_hyphen('PANTA-', 'PANTALONES…', True))
        self.assertFalse(letterfit.own_hyphen('PANTA-', 'PANTALONES…'))
        self.assertFalse(letterfit.own_hyphen('PAN-', 'PANTALONES…', True))
        # (3 letters alone is no break of the raw's: "CUA-" of "CUADERNO" is a word cut)
        self.assertFalse(letterfit.own_hyphen('CUA-', 'CUADERNO', True))
        self.assertTrue(letterfit.own_hyphen('FARIS-', 'FARIS-CHAN'))


class Lines(unittest.TestCase):
    def words(self, text, k=10):
        ws = text.split()
        return ws, [k * len(w) for w in ws], k

    def test_an_oval_balloon_is_short_long_short(self):
        ws, wl, sp = self.words('ME QUITÓ EL ARMA ESE MALDITO VAQUERO DE NUEVO')
        got = flow.pick_lines(ws, wl, sp, 20, 220, 100, n_raw=3)
        self.assertEqual(len(got), 3)
        lens = [sum(10 * len(w) for w in l.split()) + 10 * (len(l.split()) - 1) for l in got]
        self.assertGreaterEqual(lens[1], max(lens[0], lens[2]))
        self.assertEqual(' '.join(got).split(), ws)

    def test_a_one_line_raw_stays_one_line_a_little_smaller(self):
        from PIL import ImageFont
        dv, text = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 'QUIZÁ ALGUIEN SE DÉ CUENTA......'
        w40 = ImageFont.truetype(dv, 40).getlength(text) * 1.06 / flow.BOX_ROOM
        # (H2b-5's caption: one line at 90 % of the raw's size where the words do not fit at it)
        body, size = flow.broken_text(text, dv, 40, [0, 0, int(w40 * 0.92), 120], 1, 'box')
        self.assertEqual(body, text)
        self.assertAlmostEqual(size, 36, delta=0.6)
        # (under ONE_LINE_LEAST of it: broken, as before; and a raw of two lines is broken as the layout picks)
        self.assertIn('\n', flow.broken_text(text, dv, 40, [0, 0, int(w40 * 0.7), 160], 1, 'box')[0])
        self.assertIn('\n', flow.broken_text(text, dv, 40, [0, 0, int(w40 * 1.2), 160], 2, 'box')[0])

    def test_a_short_word_alone_everywhere_takes_the_raw_line_count(self):
        dv = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
        # (yeo p001's caption: at the raw's size 14 lines, a size down 14, at 90% 12 (the raw's 11), each with a short
        # word alone: the 12 at 90%, not the first)
        n_at = {40: 14, 38: 14, 36: 12}

        def fake(words, ws, space, pitch, *a, **k):
            n = n_at[round(pitch / 1.2)]
            return ['POR'] + [f'L{x}' for x in range(n - 1)]
        with mock.patch('flow.pick_lines', side_effect=fake):
            body, size = flow.broken_text('UNA DOS TRES', dv, 40, [0, 0, 300, 900], 11, 'box', leading=1.2)
        self.assertEqual(body.count('\n') + 1, 12)
        self.assertEqual(size, 36)
        # (the same count near the raw's at two sizes: the bigger)
        n_at.update({38: 12})
        with mock.patch('flow.pick_lines', side_effect=fake):
            self.assertEqual(flow.broken_text('UNA DOS TRES', dv, 40, [0, 0, 300, 900], 11, 'box', leading=1.2)[1], 38)

    def test_rebroken_plans_lines_like_the_raws_first(self):
        import letterfit
        t = {'name': 'f', 'text': 'A\nB', 'size': 39.3, 'bounds': [0, 0, 100, 500]}
        pg_ = mock.Mock(); pg_.texts.return_value = [t]
        ctx = {'aim': 42.7, 'sure': True, 'text': 'A B', 'font_file': 'x.ttf', 'hscale': 85, 'block': (355, 576), 'forced': False}
        like = {'size': 39.3, 'hscale': 85, 'text': '...', 'width': 0.7, 'low': False}
        with mock.patch('letterfit.plan_ladder', return_value=like) as pl, mock.patch('letterfit.thin', return_value=True), \
                mock.patch('letterfit.block_share', return_value=(0.7, 1.0)), mock.patch('flow.hscale_of', return_value=85), \
                mock.patch('letterfit.wider', return_value=False), mock.patch('letterfit.apply') as ap:
            self.assertEqual(flow.rebroken(pg_, 'es', 'f', 1, {'text_box': [0, 0, 1, 1]}, ctx, {'checks': []}), {'checks': []})
        # (its 12 lines like the raw's 11 at 92%, no bigger plan at the raw's size in 14 lines)
        self.assertTrue(pl.call_args.kwargs['like_only'])
        ap.assert_not_called()

    def test_the_raw_line_count_when_it_fits(self):
        ws, wl, sp = self.words('SOY MÁS RÁPIDO QUE TÚ AHORA')
        self.assertEqual(len(flow.pick_lines(ws, wl, sp, 20, 400, 120, n_raw=2)), 2)

    def test_more_lines_when_the_raw_count_does_not_fit(self):
        ws, wl, sp = self.words('SOY MÁS RÁPIDO QUE TÚ AHORA MISMO')
        got = flow.pick_lines(ws, wl, sp, 20, 130, 200, n_raw=2)
        self.assertGreater(len(got), 2)

    def test_none_when_nothing_fits(self):
        ws, wl, sp = self.words('INCOMPRENSIBLEMENTE')
        self.assertIsNone(flow.pick_lines(ws, wl, sp, 20, 80, 40, n_raw=1))

    def test_no_short_word_alone(self):
        ws, wl, sp = self.words('¡ME QUITÓ EL ARMA!')
        got = flow.pick_lines(ws, wl, sp, 20, 160, 120, n_raw=2)
        self.assertFalse(any(len(l) <= 3 for l in got))

    def test_a_box_fills_its_lines(self):
        ws, wl, sp = self.words('MIENTRAS TANTO EN EL DESIERTO DE ARIZONA')
        got = flow.pick_lines(ws, wl, sp, 20, 230, 80, n_raw=2, shape='box')
        self.assertEqual(len(got), 2)

    def test_a_compound_breaks_at_its_own_hyphen(self):
        ws, glue = flow.tokens('¿SE FUE FARIS-CHAN? ¿Q-QUÉ?')
        self.assertEqual(ws, ['¿SE', 'FUE', 'FARIS-', 'CHAN?', '¿Q-QUÉ?'])  # (a stutter stays whole)
        self.assertEqual(glue, [False, False, False, True, False])
        ws, glue = flow.tokens('¡FARIS-CHAN LO TIENE DIFÍCIL!')
        got = flow.pick_lines(ws, [10 * len(w) for w in ws], 10, 20, 90, 200, n_raw=4, shape='box', glue=glue)
        self.assertIn('¡FARIS-', got)
        self.assertEqual(''.join(got).replace(' ', ''), '¡FARIS-CHANLOTIENEDIFÍCIL!')

    def test_the_block_as_wide_as_the_raws(self):
        # (a balloon with room for a column or a wide block: the raw's wide block is followed)
        ws, wl, sp = self.words('AHORA QUE LO PIENSO ANTES DIJISTE ALGO DE UN PROBLEMA')
        wide = flow.pick_lines(ws, wl, sp, 20, 300, 400, n_raw=4, shape='box', block=(200, 80))
        thin = flow.pick_lines(ws, wl, sp, 20, 300, 400, n_raw=4, shape='box', block=(90, 220))
        self.assertLess(len(wide), len(thin))
        self.assertGreater(max(len(l) for l in wide), max(len(l) for l in thin))

    def test_the_raws_line_structure(self):
        raw = {'text': 'IS KYOUMA\nREALLY THAT\nINTERESTED\nIN FARIS,\nNYA?', 'lines': [[0, 0, 1, 1]] * 5}
        self.assertEqual(flow.raw_lines(raw), {'n': 5, 'pause': True, 'tag': True})
        self.assertEqual(flow.raw_lines({'text': 'EH?\nDID\nFARIS-\nCHAN\nLEAVE?', 'lines': [[0, 0, 1, 1]] * 5}), {'n': 5, 'pause': False, 'tag': False, 'hyphen': True})
        self.assertEqual(flow.raw_lines({'text': 'RIGHT', 'lines': [[0, 0, 1, 1]]}), None)
        # (one line read over a letters' box reaching well below it: its dots the OCR left unread, "RIGHT / …")
        self.assertTrue(flow.raw_lines({'text': 'RIGHT', 'lines': [[0, 0, 100, 37]], 'text_box': [0, 0, 100, 73]})['dots'])
        self.assertIsNone(flow.raw_lines({'text': 'RIGHT', 'lines': [[0, 0, 100, 37]], 'text_box': [0, 0, 100, 40]}))
        self.assertTrue(flow.raw_lines({'text': 'RIGHT\n...', 'lines': [[0, 0, 1, 1], [0, 2, 1, 3]]})['dots'])

    def test_a_trailing_ellipsis_goes_alone_like_the_raws_dots(self):
        self.assertEqual(flow.tokens('CIERTO…', dots=True), (['CIERTO', '…'], [False, True]))
        self.assertEqual(flow.tokens('CIERTO…'), (['CIERTO…'], [False]))
        self.assertEqual(flow.tokens('ESO… ES', dots=True)[0], ['ESO…', 'ES'])
        like = {'n': 2, 'pause': False, 'tag': False, 'dots': True}
        words, glue = flow.tokens('CIERTO…', dots=True)
        got = flow.pick_lines(words, [80.0, 20.0], 6, 30, 90, 200, 2, 'box', glue=glue, like=like)
        self.assertEqual(got, ['CIERTO', '…'])
        # (lines read but not their text: only their number)
        self.assertEqual(flow.raw_lines({'text': 'A B', 'lines': [[0, 0, 1, 1]] * 3}), {'n': 3, 'pause': False, 'tag': False})

    def test_lines_broken_like_the_raws(self):
        # ("IN FARIS, / NYA?": its last short word alone, the break after the comma; f6's "KYOUMA, NYA?" was not)
        ws, glue = flow.tokens('¿TANTO LE INTERESA FARIS A KYOUMA, NYA?')
        wl = [10 * len(w) for w in ws]
        like = {'n': 5, 'pause': True, 'tag': True}
        free = flow.pick_lines(ws, wl, 10, 20, 140, 200, n_raw=5, shape='box', glue=glue, block=(120, 100))
        got = flow.pick_lines(ws, wl, 10, 20, 140, 200, n_raw=5, shape='box', glue=glue, block=(120, 100), like=like)
        self.assertEqual(free[-1], 'KYOUMA, NYA?')
        self.assertEqual(got[-2:], ['KYOUMA,', 'NYA?'])
        self.assertEqual(' '.join(got).split(), ws)

    def test_lines_as_many_as_the_raws_where_they_fit(self):
        # (q1's item 1: the raw's 10 lines, the shorter Spanish set in 8 by the block's shape, review's "lines")
        ws, glue = flow.tokens('POR CIERTO, ANTES DIJISTE ALGO SOBRE PROBLEMAS, ¿VA TODO BIEN?')
        wl = [11 * len(w) for w in ws]
        like = {'n': 10, 'pause': True, 'tag': False}
        got = flow.pick_lines(ws, wl, 10, 22, 160, 260, n_raw=10, shape='box', glue=glue, block=(130, 215), like=like)
        self.assertEqual(flow.unlike_lines(got, like), [])
        self.assertGreaterEqual(len(got), 9)
        self.assertEqual(' '.join(got).split(), ws)

    def test_lone_word(self):
        self.assertTrue(flow.lone_word(['¡ME QUITÓ', 'EL', 'ARMA!']))
        self.assertFalse(flow.lone_word(['¡ME QUITÓ', 'EL ARMA!']))
        self.assertFalse(flow.lone_word(['¡NO!']))

    def test_lines_touching(self):
        self.assertEqual(flow.lines_overlap([[0, 0, 10, 20], [0, 18, 10, 38], [0, 40, 10, 60]]), [(0, 1)])
        self.assertEqual(flow.lines_overlap([[0, 0, 10, 20], [0, 21, 10, 40]]), [])


class Style(unittest.TestCase):
    WHITE = [255, 255, 255]

    def test_black_keeps_the_work_style(self):
        self.assertEqual(flow.item_style({'color': '#101010', 'stroke': None}, self.WHITE), {})

    def test_red_on_yellow(self):
        self.assertEqual(flow.item_style({'color': '#d8231e', 'stroke': None}, [250, 230, 60]), {'color': '#d8231e'})

    def test_white_outline_on_white_is_none(self):
        self.assertNotIn('stroke', flow.item_style({'color': '#000000', 'stroke': {'color': '#ffffff', 'width': 5}}, self.WHITE))

    def test_white_letters_on_white_are_a_misread(self):
        self.assertEqual(flow.item_style({'color': '#ffffff', 'stroke': None}, self.WHITE), {})

    def test_yellow_outlined_in_black(self):
        got = flow.item_style({'color': '#ffd800', 'stroke': {'color': '#000000', 'width': 2}}, self.WHITE)
        self.assertEqual(got, {'stroke': {'size': 2.0, 'color': '#000000'}, 'color': '#ffd800'})


class RawStyle(unittest.TestCase):
    def letters(self, ground, fill, outline=None):
        img = np.full((120, 300, 3), ground, np.uint8)
        m = np.zeros((120, 300), np.uint8)
        cv2.putText(m, 'GUN!', (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.6, 1, 7)
        if outline is not None:
            img[cv2.dilate(m, np.ones((7, 7), np.uint8)) > 0] = outline
        img[m > 0] = fill
        img = cv2.GaussianBlur(img, (3, 3), 0)  # (a scan's soft edges)
        return img, np.array(ground, np.float32)

    def test_yellow_outlined_in_black(self):
        img, g = self.letters((255, 255, 255), (30, 240, 250), (0, 0, 0))
        got = flow.raw_style(img, [10, 20, 290, 110], g)
        self.assertEqual(got['stroke']['color'][:3], '#00')
        self.assertGreater(int(got['color'][1:3], 16), 200)  # (its red channel: yellow)
        self.assertLess(int(got['color'][5:7], 16), 90)

    def test_outline_width_is_the_ring_s(self):
        # (a 3 px outline, its edges soft: the outline's core alone read SBR's 2.5 px laugh outline as 1 px)
        img, g = self.letters((255, 255, 255), (30, 240, 250), (0, 0, 0))
        self.assertTrue(2.5 <= flow.raw_style(img, [10, 20, 290, 110], g)['stroke']['width'] <= 3.5)
        thin = np.full((120, 300, 3), 255, np.uint8)
        m = np.zeros((120, 300), np.uint8)
        cv2.putText(m, 'GUN!', (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.6, 1, 7)
        thin[cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0] = 0
        thin[m > 0] = (30, 240, 250)
        self.assertLessEqual(flow.raw_style(cv2.GaussianBlur(thin, (3, 3), 0), [10, 20, 290, 110], g)['stroke']['width'], 1.5)

    def test_red_on_yellow_has_no_outline(self):
        img, g = self.letters((0, 240, 255), (0, 30, 140))
        got = flow.raw_style(img, [10, 20, 290, 110], g)
        self.assertIsNone(got['stroke'])
        self.assertEqual(flow.item_style(got, g[::-1])['color'][:3], '#8c')

    def test_black_on_white(self):
        img, g = self.letters((255, 255, 255), (0, 0, 0))
        self.assertEqual(flow.item_style(flow.raw_style(img, [10, 20, 290, 110], g), g[::-1]), {})

    def test_blend(self):
        self.assertTrue(flow.blend_of([128, 128, 128], [0, 0, 0], [255, 255, 255]))
        self.assertFalse(flow.blend_of([0, 0, 255], [0, 0, 0], [255, 255, 255]))


class Measures(unittest.TestCase):
    def test_ink_height(self):
        img = np.full((120, 300, 3), 255, np.uint8)
        cv2.putText(img, 'HAH', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 150), 2)   # (capitals ~22 px)
        cv2.putText(img, 'HEY', (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 150), 2)
        h = flow.ink_height(img, [10, 10, 200, 115], [255, 255, 255])
        self.assertTrue(18 <= h <= 26, h)
        self.assertIsNone(flow.ink_height(img, [250, 10, 300, 115], [255, 255, 255]))

    def test_a_balloon_ground_is_its_inside(self):
        img = np.full((200, 200, 3), (60, 20, 40), np.uint8)       # (dark art)
        cv2.ellipse(img, (100, 100), (40, 30), 0, 0, 360, (0, 0, 0), 3)
        cv2.ellipse(img, (100, 100), (38, 28), 0, 0, 360, (250, 252, 251), -1)
        cv2.putText(img, 'HAH', (68, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 150), 2)
        g, _ = flow.item_ground(img, {'kind': 'balloon', 'text_box': [64, 86, 136, 114], 'box': [60, 70, 140, 130]})
        self.assertGreater(float(g.min()), 230)


class HandRole(unittest.TestCase):
    def test_handwriting_is_a_note(self):
        self.assertEqual(flow.item_role({'kind': 'on_art', 'hand': True, 'text': 'I was'}), 'note')


class Role(unittest.TestCase):
    def test_roles(self):
        self.assertEqual(flow.item_role({'sfx': True}), 'sound')
        self.assertEqual(flow.item_role({'text': 'X'}, 20, boxed=True), 'narration')
        self.assertEqual(flow.item_role({'text': 'HE GOT MY GUN!', 'hint': {'letter_height': 24}}, 20), 'shout')
        self.assertEqual(flow.item_role({'text': 'WAIT', 'hint': {'letter_height': 30}}, 20), 'shout')
        self.assertEqual(flow.item_role({'text': 'WAIT', 'hint': {'letter_height': 21}}, 20), 'dialogue')

    def test_lettered_again_keeps_its_role(self):
        # (QP2's dn p002 item 1: a shout lettered again with a letter_height alone came back a narration)
        roles = {'dialogue': 'D:/biblioteca/fuentes/a.ttf', 'shout': 'D:/biblioteca/fuentes/b.ttf', 'narration': 'D:/biblioteca/fuentes/a.ttf'}
        with mock.patch.object(page, 'library_face', side_effect=lambda p: ({'a.ttf': 'A', 'b.ttf': 'B'}[p], 'Regular')):
            self.assertEqual(flow.kept_role({'font': 'B', 'fontStyle': 'Regular'}, roles, 'narration'), 'shout')
            self.assertEqual(flow.kept_role({'font': 'A', 'fontStyle': 'Regular'}, roles, 'narration'), 'narration', 'its guess when it shares the font')
            self.assertEqual(flow.kept_role({'font': 'B', 'fontStyle': 'Italic'}, roles, 'dialogue'), 'dialogue', 'another face')
            self.assertEqual(flow.kept_role({'font': 'Z'}, roles, 'dialogue'), 'dialogue', 'a font of no role')
            self.assertEqual(flow.kept_role({}, roles, 'dialogue'), 'dialogue', 'lettered the first time')

    def test_a_caption_on_the_art_is_a_narration(self):
        # (Death Note p002's "DOWN TO SIXTH PLACE.": black in a white outline over the sky; FLAP, one word, is not)
        hint = {'color': '#000000', 'stroke': {'color': '#ffffff', 'width': 10.0}, 'letter_height': 21}
        cap = {'kind': 'on_art', 'text': 'DOWN\nTO SIXTH\nPLACE.', 'hint': hint}
        self.assertTrue(flow.art_caption(cap))
        self.assertEqual(flow.item_role(cap, 20), 'narration')
        self.assertEqual(flow.item_role(dict(cap, hint=dict(hint, letter_height=58)), 20), 'shout')
        self.assertFalse(flow.art_caption(dict(cap, text='FLAP')))
        self.assertFalse(flow.art_caption(dict(cap, kind='balloon')))
        self.assertFalse(flow.art_caption(dict(cap, hint={'color': '#000000', 'letter_height': 21})))


class Tools(unittest.TestCase):
    def test_outside_tools_take_n(self):
        import agent
        by = {t['name']: t for t in agent.OUTSIDE_TOOLS}
        for name in ('bubble_clean', 'clean_zone', 'erase', 'add_text', 'edit_text', 'center_in_balloon', 'remove_clean'):
            self.assertIn('n', by[name]['input_schema']['properties'], name)
        self.assertEqual(by['add_text']['input_schema']['required'], ['text'])
        self.assertEqual([t['name'] for t in agent.OUTSIDE_TOOLS[:4]], ['page_auto', 'type_auto', 'review', 'clean_items'])
        # (Capikoma's own agent keeps its list as it was)
        self.assertNotIn('n', next(t for t in agent.TOOLS if t['name'] == 'add_text')['input_schema']['properties'])

    def test_a_missing_lang_is_the_works_base(self):
        # (H1-1: add_text without lang failed with a bare 'lang')
        pg_ = type('Pg', (), {'project': 'w'})()
        with mock.patch.object(flow, 'base_lang', lambda p: 'es'):
            self.assertEqual(flow.filled_input(pg_, 'add_text', {'box': [1, 2, 3, 4], 'text': 'Hola'})['lang'], 'es')
            self.assertEqual(flow.filled_input(pg_, 'add_text', {'lang': 'en', 'text': 'Hi'})['lang'], 'en')
            # (translate_text's lang is the one it translates to: never guessed; a tool without lang gets none)
            self.assertNotIn('lang', flow.filled_input(pg_, 'translate_text', {'name': 'x', 'text': 'y'}))
            self.assertNotIn('lang', flow.filled_input(pg_, 'clean_zone', {'shapes': []}))

    def test_measure_args_without_n_are_kept(self):
        self.assertEqual(flow.measure_args('w', 'c', 'p', 'find_balloon', {'x': 1, 'y': 2}), {'x': 1, 'y': 2})

    def test_ai_mask_keeps_its_n(self):
        # (it made a box of it and lost n: ai_mask {"n": 7} failed "give what to mask" on any item)
        self.assertEqual(flow.measure_args('w', 'c', 'p', 'ai_mask', {'n': 7}), {'n': 7})




class Veil(unittest.TestCase):
    """A white veil over a drawing: read across a box's frame or a balloon's outline, taken off and put back."""

    def picture(self, a=190.0, b=0.25):
        rng = np.random.default_rng(3)
        d = np.full((900, 700), 230, np.uint8)
        for y in range(0, 900, 60):
            d[y:y + 30] = 40 + (y // 60) * 12
        d = np.clip(d.astype(np.int16) + rng.integers(-1, 2, d.shape), 0, 255).astype(np.uint8)
        g = d.astype(np.float32).copy()
        g[200:700, 150:550] = a + b * d[200:700, 150:550]
        g = g.astype(np.uint8)
        # (its frame)
        cv2.rectangle(g, (146, 196), (553, 703), 20, 7)
        ink = np.zeros(g.shape, bool)
        ink[400:450, 250:450] = True
        g[ink] = 0
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), ink

    def st(self):
        reg = np.zeros((900, 700), bool)
        reg[190:710, 140:560] = True
        return {'region': reg, 'zone': reg, 'ellipse': None, 'th': 0, 'level': 110, 'res': 9.0, 'lh': 30.0}

    def test_read_across_its_frame(self):
        raw, ink = self.picture()
        v = flow.veil_of(raw, self.st(), ink)
        self.assertIsNotNone(v)
        self.assertAlmostEqual(v['b'], 0.25, delta=0.03)
        self.assertAlmostEqual(v['a'], 190, delta=8)
        self.assertEqual(v['box'], [151, 201, 548, 698])

    def test_no_frame_no_veil(self):
        raw = np.full((900, 700, 3), 230, np.uint8)
        self.assertIsNone(flow.veil_of(raw, self.st(), np.zeros((900, 700), bool)))

    def test_off_and_on_come_back(self):
        raw, ink = self.picture()
        v = flow.veil_of(raw, self.st(), ink)
        off = raw.astype(np.float32).copy()
        at = page.veil_area(v, 900, 700)
        off[at] = np.clip((off[at] - v['a']) / v['b'], 0, 255)
        back = page.veil_on(off.astype(np.uint8), v, 0, 0)
        keep = at & ~ink
        self.assertLessEqual(int(np.abs(back[keep].astype(int) - raw[keep].astype(int)).max()), 3)
        self.assertTrue((back[~at] == off.astype(np.uint8)[~at]).all(), 'past its place nothing moves')

    def test_scaled_with_the_page(self):
        self.assertEqual(page.veil_scaled({'a': 1, 'b': 0.2, 'box': [10, 20, 30, 40]}, 2)['box'], [20, 40, 60, 80])
        e = page.veil_scaled({'a': 1, 'b': 0.2, 'ellipse': [10.0, 20.0, 5.0, 6.0, 3.0], 'in': 4.0}, 2)
        self.assertEqual((e['ellipse'], e['in']), ([20.0, 40.0, 10.0, 12.0, 3.0], 8.0))


class TallColumn(unittest.TestCase):
    def test_letters_one_under_the_other_have_no_lean_to_match(self):
        self.assertTrue(flow.tall_column({'text_box': [100, 100, 130, 300]}))
        self.assertFalse(flow.tall_column({'text_box': [100, 100, 200, 300]}))
        self.assertFalse(flow.lean_free(None, {'n': 1, 'kind': 'balloon', 'text_box': [100, 100, 130, 300]}, {}, 'dialogue', 'HOLA'))


if __name__ == '__main__':
    unittest.main()


class BalloonAngle(unittest.TestCase):
    @staticmethod
    def quads(deg, n=3):
        t = np.radians(deg); c, s_ = np.cos(t), np.sin(t)
        out = []
        for k in range(n):
            x0, y0, w, h = 100, 100 + 40 * k, 150, 30
            pts = [(x0, y0), (x0 + w * c, y0 + w * s_), (x0 + w * c - h * s_, y0 + w * s_ + h * c), (x0 - h * s_, y0 + h * c)]
            out.append([int(round(v)) for p in pts for v in p])
        return out

    def test_a_balloon_keeps_its_raws_clear_tilt_and_stays_level_else(self):
        pg_ = type('Pg', (), {'raw': None, 'log': print})()
        it = {'kind': 'balloon', 'quads': self.quads(-25)}
        a, why = flow.item_angle(pg_, it, {}, 'dialogue')
        self.assertAlmostEqual(a, -25, delta=1.5)
        self.assertTrue(why)
        # (a few degrees of the OCR's quads on level lettering: level)
        self.assertEqual(flow.item_angle(pg_, {'kind': 'balloon', 'quads': self.quads(5)}, {}, 'dialogue'), (0.0, None))
        self.assertEqual(flow.item_angle(pg_, {'kind': 'balloon'}, {}, 'dialogue'), (0.0, None))
        self.assertEqual(flow.item_angle(pg_, it, {'rotate': 3}, 'dialogue'), (3.0, 'yours'))

    def test_a_breath_balloons_one_line_follows_its_raws_letters(self):
        # (H2-2: "HAH" in small breath balloons, each at its own angle, came out level as "HAA"; the OCR's one quad
        # level or a few degrees off)
        from test_sfxfit import breath
        for turn in (-22, 12):
            im, box = breath(turn)
            pg_ = type('Pg', (), {'raw': im, 'log': print})()
            for kind in ('balloon', 'on_art'):
                a, why = flow.item_angle(pg_, {'kind': kind, 'text_box': box, 'quads': self.quads(0, 1)}, {}, 'dialogue')
                self.assertAlmostEqual(a, turn, delta=4)
                self.assertIn('letters', why)
        im, box = breath()
        pg_ = type('Pg', (), {'raw': im, 'log': print})()
        self.assertEqual(flow.item_angle(pg_, {'kind': 'balloon', 'text_box': box, 'quads': self.quads(0, 1)}, {}, 'dialogue'), (0.0, None))
        # (lines of a balloon: the OCR's quads say, not one line's letters)
        im, box = breath(-22)
        pg_ = type('Pg', (), {'raw': im, 'log': print})()
        self.assertEqual(flow.item_angle(pg_, {'kind': 'balloon', 'text_box': box, 'quads': self.quads(0, 2)}, {}, 'dialogue'), (0.0, None))

    def test_an_outlined_caption_follows_its_fills_tilt(self):
        # (H2-1's white "Excitement" in a thick black outline, tilted: raw_angle read the outline's ink, unsure, and it
        # came out level)
        from test_sfxfit import outlined
        for turn in (-10, 6):
            im, box = outlined(turn=turn)
            pg_ = type('Pg', (), {'raw': im, 'log': print})()
            a, why = flow.item_angle(pg_, {'kind': 'on_art', 'text_box': box, 'quads': self.quads(0, 1)}, {}, 'shout')
            self.assertAlmostEqual(a, turn, delta=3)
            self.assertIn('outlined', why)


class PageWidth(unittest.TestCase):
    """L6-5: the page's captions in one font, narrowed to 92 by their hints, and "ESTE FENÓMENO…" (no hint) at 100
    read bolder: one width for the page's lettering in a font."""
    def test_the_width_most_of_the_pages_lettering_takes(self):
        import letterfit
        items = {n: {'n': n, 'text_box': [0, n, 10, n + 5]} for n in range(1, 7)}
        items[6]['sfx'] = True
        h = lambda f, hs=None, **k: dict(font_file=f, hscale=hs, **k)
        hints = {1: h('a.ttf', 92), 2: h('a.ttf', 92), 3: h('a.ttf', 85), 4: None, 5: h('b.ttf', 85), 6: h('a.ttf', 70, sfx=True)}
        pg_ = mock.Mock(project='p', ch='t01', pg='p001', raw=None, _rejected=set())
        with mock.patch.object(flow, 'items_of', lambda pg_: items), \
                mock.patch.object(letterfit, 'font_hints', lambda *a, **k: {letterfit.item_key(items[n]): v for n, v in hints.items()}), \
                mock.patch.object(page, 'font_file', lambda f: f):
            self.assertEqual(flow.page_hscale(pg_, 'a.ttf'), 92)
            self.assertEqual(flow.page_hscale(pg_, 'b.ttf'), 85)
            self.assertIsNone(flow.page_hscale(pg_, 'c.ttf'))


class Balloons(unittest.TestCase):
    def raw(self):
        im = np.full((400, 600, 3), 255, np.uint8)
        cv2.rectangle(im, (10, 10), (590, 390), (0, 0, 0), 3)  # (the panel)
        cv2.ellipse(im, (200, 200), (90, 70), 0, 0, 360, (0, 0, 0), 3)  # (a closed balloon)
        cv2.ellipse(im, (500, 200), (120, 70), 0, 0, 360, (0, 0, 0), 3)  # (one the panel's border cuts at x 590)
        im[180:220, 380:390] = 255  # (and its letters' room)
        return im

    def test_a_closed_balloon_centres_on_its_middle_a_cut_one_on_the_raws_letters(self):
        raw = self.raw()
        closed = {'n': 1, 'kind': 'balloon', 'text_box': [160, 185, 240, 215], 'balloon_box': [108, 128, 292, 272], 'box': [108, 128, 292, 272]}
        cut = {'n': 2, 'kind': 'balloon', 'text_box': [450, 185, 520, 215], 'balloon_box': [378, 128, 590, 272], 'box': [378, 128, 590, 272]}
        self.assertFalse(flow.balloon_cut(raw, closed))
        self.assertIsNone(flow.centre_ref(raw, closed))
        self.assertTrue(flow.balloon_cut(raw, cut))
        self.assertEqual(flow.centre_ref(raw, cut), (485.0, 200.0))
        self.assertTrue(flow.balloon_cut(raw, {'n': 3, 'kind': 'on_art', 'text_box': [20, 20, 60, 40]}))

    def test_on_the_raws_letters_where_they_are_in_the_balloon(self):
        # ("RIGHT…" high and right in its balloon: the text goes where the raw's letters are, not the middle)
        raw = self.raw()
        cv2.putText(raw, 'AB', (200, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        it_ = {'n': 1, 'kind': 'balloon', 'text_box': [150, 150, 250, 230], 'balloon_box': [108, 128, 292, 272], 'box': [108, 128, 292, 272]}
        box = flow.raw_letters_box(raw, it_, flow.balloon_inside(raw, it_))
        self.assertTrue(198 <= box[0] <= 202 and 160 <= box[1] <= 166 and box[2] <= 240 and 178 <= box[3] <= 184, box)
        # (a closed balloon is centred by its room since Fire Punch c010, the raw's letters only measured)
        self.assertIsNone(flow.centre_ref(raw, it_))

    def caption(self, x0):
        # (a caption box on a grey page, its letters from x0: H2b-5's after the icon the clean took)
        im = np.full((800, 1200, 3), 150, np.uint8)
        cv2.rectangle(im, (20, 50), (680, 130), (255, 255, 255), -1)
        cv2.rectangle(im, (20, 50), (680, 130), (0, 0, 0), 3)
        cv2.putText(im, 'WHAT IF I PUT ON A MASCOT SUIT', (x0, 102), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        it_ = {'n': 1, 'kind': 'balloon', 'text_box': [x0, 75, x0 + 475, 108], 'box': [20, 50, 680, 130], 'balloon_box': [20, 50, 680, 130]}
        return im, it_, [23, 53, 678, 128]

    def test_a_caption_keeps_the_raws_margin_after_its_icon(self):
        raw, it_, area = self.caption(150)
        self.assertTrue(flow.boxed(raw, it_))
        got = flow.raw_letters_box(raw, it_, flow.balloon_inside(raw, it_))
        room = flow.caption_area(raw, it_, area, 30)
        # (centred on the raw's letters, as far from the box's sides as they keep on their nearer side)
        self.assertAlmostEqual((room[0] + room[2]) / 2, (got[0] + got[2]) / 2, delta=1)
        self.assertGreater(room[0], area[0] + 30)
        self.assertLess(room[2], area[2] - 30)
        self.assertEqual(room[1::2], area[1::2])
        # (a line as wide as the raw's fits pick_lines' room in it, one much wider does not: two lines)
        self.assertGreaterEqual(flow.BOX_ROOM * (room[2] - room[0]), got[2] - got[0] - 1)
        self.assertLess(flow.BOX_ROOM * (room[2] - room[0]), 1.15 * (got[2] - got[0]))
        w = got[2] - got[0]
        self.assertEqual(len(flow.pick_lines(['A', 'B'], [0.6 * w, 0.6 * w], 10, 36, room[2] - room[0], room[3] - room[1], 1, 'box')), 2)
        self.assertEqual(len(flow.pick_lines(['A', 'B'], [0.6 * w, 0.6 * w], 10, 36, area[2] - area[0], area[3] - area[1], 1, 'box')), 1)

    def test_a_caption_the_raw_fills_keeps_its_box(self):
        # (letters a box's padding from its sides, yeo p001's narration: its room as before)
        raw, it_, area = self.caption(40)
        self.assertEqual(flow.caption_area(raw, it_, area, 30), area)
        # (no letters measured in its box: a new text, the box as it is)
        self.assertEqual(flow.caption_area(raw, dict(it_, text_box=[600, 60, 640, 70]), area, 30), area)

    def test_a_see_through_balloons_drawing_is_no_letter(self):
        # (L6-5: the art's strokes through a see-through balloon took the raw's letters' middle 53 px under theirs)
        raw = self.raw()
        cv2.putText(raw, 'AB', (180, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.line(raw, (160, 200), (240, 255), (60, 60, 60), 2)  # (a stroke of the drawing under them)
        it_ = {'n': 1, 'kind': 'balloon', 'text_box': [150, 150, 250, 260], 'balloon_box': [108, 128, 292, 272], 'box': [108, 128, 292, 272],
               'lines': [[180, 162, 220, 182]]}
        box = flow.raw_letters_box(raw, it_, flow.balloon_inside(raw, it_))
        self.assertLess(box[3], 200, box)
        # (no OCR lines: every letter-like stroke in its box, as before)
        self.assertGreater(flow.raw_letters_box(raw, dict(it_, lines=[]), flow.balloon_inside(raw, it_))[3], 240)

    def test_letters_run_into_the_outline_are_found_by_their_lines(self):
        # (H2-1's "MESS / AWAY!!": its "!!" touch the outline, the letters' hole is the outside and was not filled,
        # and the text was centred on the dots of "!!" alone, low and over the outline)
        raw = self.raw()
        raw[172:217, 165:292] = 0  # (its letters, one block of ink that runs into the outline)
        raw[180:185, 170:230] = 255
        raw[205:210, 170:280] = 255
        raw[219:227, 268:276] = 0  # (a dot of "!!" clear of them)
        it_ = {'n': 1, 'kind': 'balloon', 'text_box': [140, 145, 290, 250], 'balloon_box': [108, 128, 292, 272], 'box': [108, 128, 292, 272],
               'lines': [[165, 172, 235, 192], [165, 197, 285, 217]]}
        b = flow.raw_letters_box(raw, it_, flow.balloon_inside(raw, it_))
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        self.assertLess(abs(cx - 225), 8, cx)
        self.assertLess(abs(cy - 195), 8, cy)

    def test_light_letters_outlined_on_their_own_ground(self):
        im = np.full((120, 300, 3), 255, np.uint8)
        t = np.zeros((120, 300), np.uint8)
        cv2.putText(t, 'NYAN', (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.4, 255, 9)
        ring = (cv2.dilate(t, np.ones((7, 7), np.uint8)) > 0) & ~(t > 0)
        im[ring] = (20, 20, 20)
        got = flow.hollow_style(im, [10, 20, 290, 110], (255, 255, 255))
        self.assertEqual(got['color'], '#ffffff')
        self.assertEqual(got['stroke']['color'], '#141414')
        solid = np.full((120, 300, 3), 255, np.uint8)
        solid[t > 0] = 0
        self.assertIsNone(flow.hollow_style(solid, [10, 20, 290, 110], (255, 255, 255)))

    def test_outlined_letters_crossed_by_the_panels_border(self):
        # (H1-3's white "SPLASH" in a dark outline, the panel's border through its tops: its fill 0.8 of the ink, set
        # as dark letters when hollow_style asked 0.8)
        im = np.full((120, 300, 3), 255, np.uint8)
        t = np.zeros((120, 300), np.uint8)
        cv2.putText(t, 'SPLASH', (12, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.9, 255, 8)
        ring = (cv2.dilate(t, np.ones((7, 7), np.uint8)) > 0) & ~(t > 0)
        im[ring] = (30, 30, 30)
        im[38:46] = (30, 30, 30)
        got = flow.hollow_style(im, [5, 30, 295, 110], (255, 255, 255))
        self.assertEqual(got['color'], '#ffffff')
        self.assertLess(int(got['stroke']['color'][1:3], 16), 60)
        solid = np.full((120, 300, 3), 255, np.uint8)
        solid[t > 0] = 0
        solid[38:46] = 0
        self.assertIsNone(flow.hollow_style(solid, [5, 30, 295, 110], (255, 255, 255)))

    def test_thin_letters_with_big_counters_are_no_hollow_letters(self):
        # (Death Note's pen letters: their counters as much as their ink, most of them with none)
        im = np.full((120, 400, 3), 255, np.uint8)
        cv2.putText(im, 'ILTOHFE', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (0, 0, 0), 2)
        self.assertIsNone(flow.hollow_style(im, [5, 5, 395, 115], (255, 255, 255)))

    def test_a_fill_off_the_ground_is_no_hollow_letter(self):
        # (a ring round black letters on a tone: the fill between isn't the ground's)
        im = np.full((120, 300, 3), 120, np.uint8)
        t = np.zeros((120, 300), np.uint8)
        cv2.putText(t, 'OO', (12, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 255, 6)
        im[t > 0] = 0
        im[cv2.erode(cv2.dilate(t, np.ones((35, 35), np.uint8)), np.ones((3, 3), np.uint8)) > 0] = np.where(t[..., None] > 0, 0, 255)[cv2.erode(cv2.dilate(t, np.ones((35, 35), np.uint8)), np.ones((3, 3), np.uint8)) > 0]
        self.assertIsNone(flow.hollow_style(im, [5, 5, 295, 115], (120, 120, 120)))

    def test_outlined_letters_with_the_drawing_through_their_box(self):
        # (H2-1's white "Excitement"s in a thick black outline, hair and lines through their box: the fill 0.47 of the
        # ink, set as black letters in a light outline when hollow_style asked 0.5)
        im = np.full((120, 300, 3), 255, np.uint8)
        t = np.zeros((120, 300), np.uint8)
        cv2.putText(t, 'Excite', (12, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.9, 255, 8)
        ring = (cv2.dilate(t, np.ones((11, 11), np.uint8)) > 0) & ~(t > 0)
        im[ring] = (35, 35, 35)
        solid = np.full((120, 300, 3), 255, np.uint8)
        solid[t > 0] = 0
        for x in (200, 230, 250, 270):
            cv2.line(im, (x, 10), (x + 40, 115), (35, 35, 35), 6)
            cv2.line(solid, (x, 10), (x + 40, 115), (0, 0, 0), 6)
        got = flow.hollow_style(im, [5, 5, 295, 115], (255, 255, 255))
        self.assertEqual(got['color'], '#ffffff')
        self.assertLess(int(got['stroke']['color'][1:3], 16), 60)
        self.assertIsNone(flow.hollow_style(solid, [5, 5, 295, 115], (255, 255, 255)))

    def test_solid_short_words_with_counters_are_not_hollow(self):
        # (Fire Punch c007 p173's «OH.» and p167's «I DO!»: black letters on white, the O's and D's counters read as fills)
        for word in ('OH.', 'I DO!'):
            im = np.full((120, 300, 3), 255, np.uint8)
            cv2.putText(im, word, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (0, 0, 0), 9)
            self.assertIsNone(flow.hollow_style(im, [5, 5, 295, 115], (255, 255, 255)), word)

    def test_an_outline_takes_its_darkest_not_its_antialias(self):
        # (f8's "Nyan~": a black outline with a scan's grey rims was set in #434343)
        im = np.full((120, 300, 3), 255, np.uint8)
        t = np.zeros((120, 300), np.uint8)
        cv2.putText(t, 'NYAN', (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.4, 255, 9)
        ring = (cv2.dilate(t, np.ones((7, 7), np.uint8)) > 0) & ~(t > 0)
        rim = (cv2.dilate(ring.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~ring & ~(t > 0)
        im[ring] = (25, 25, 25)
        im[rim] = (150, 150, 150)
        im[(cv2.dilate(rim.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~rim & ~ring & (t > 0)] = (110, 110, 110)
        got = flow.hollow_style(im, [10, 20, 290, 110], (255, 255, 255))
        self.assertLess(int(got['stroke']['color'][1:3], 16), 40)
        self.assertEqual(flow.outline_size(2.5), 3.0)

    def test_dark_letters_in_a_light_ring_on_a_dark_ground(self):
        # (q15's "DEATH NOTE…": black letters in a thick white outline on a black panel were set white with none)
        t = np.zeros((140, 320), np.uint8)
        cv2.putText(t, 'NOTE', (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 2.6, 255, 14)
        ring = (cv2.dilate(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0) & ~(t > 0)
        im = np.zeros((140, 320, 3), np.uint8)
        im[ring] = (255, 255, 255)
        got = flow.ringed_style(im, [15, 30, 300, 115])
        self.assertEqual(got['color'], '#000000')
        self.assertEqual(got['stroke']['color'], '#ffffff')
        self.assertTrue(4 <= got['stroke']['width'] <= 8, got)
        # (white letters on black, their counters dark: no ring; black letters on a white balloon: none either)
        white = np.zeros((140, 320, 3), np.uint8)
        white[t > 0] = 255
        self.assertIsNone(flow.ringed_style(white, [15, 30, 300, 115]))
        self.assertIsNone(flow.ringed_style(255 - white, [15, 30, 300, 115]))

    def test_dark_letters_in_a_light_ring_half_on_a_white_wall(self):
        # (Death Note p002's right narration: its lower lines over a white building, whose white the ring runs into:
        # ringed_style saw no ring and it was set with no outline, beside the left one's)
        rng = np.random.default_rng(4)
        raw = np.full((400, 500), 255, np.uint8)
        raw[:200] = np.where(rng.random((200, 500)) < 0.7, 40, 230)
        t = np.zeros((400, 500), np.uint8)
        put_text(t, 'DOWN', (60, 140), 3.0, 255, 14)
        put_text(t, 'TOWN', (60, 330), 3.0, 255, 14)
        ring = cv2.dilate(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0
        raw[ring], raw[t > 0] = 255, 0
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        item = {'n': 1, 'kind': 'on_art', 'text_box': [60, 60, 400, 340], 'lines': [[60, 60, 400, 150], [60, 250, 400, 340]],
                'hint': {'color': '#000000', 'letter_height': 80, 'stroke': {'color': '#ffffff', 'width': 10.0}}}
        self.assertIsNone(flow.ringed_style(raw, item['text_box']))
        got = flow.outlined_style(raw, item)
        self.assertEqual((got['color'], got['stroke']), ('#000000', {'color': '#ffffff', 'width': 10.0}))
        self.assertIn('lean', got)
        self.assertIsNone(flow.outlined_style(raw, {**item, 'hint': {'color': '#000000', 'letter_height': 80}}))


class Sizes(unittest.TestCase):
    def test_a_size_asked_for_every_item_or_per_role(self):
        self.assertEqual(flow.asked(29, 'dialogue'), 29.0)
        self.assertEqual(flow.asked({'dialogue': 29}, 'dialogue'), 29.0)
        self.assertIsNone(flow.asked({'dialogue': 29}, 'shout'))
        self.assertIsNone(flow.asked(None, 'dialogue'))
        self.assertIsNone(flow.asked('x', 'dialogue'))

    def test_the_raws_block(self):
        self.assertEqual(flow.raw_block({'lines': [[0, 0, 100, 30], [10, 35, 80, 65]], 'text_box': [0, 0, 1, 1]}), (100, 65))
        self.assertEqual(flow.raw_block({'text_box': [5, 5, 45, 25]}), (40, 20))


class TurnedCorners(unittest.TestCase):
    """A turned text's own box from its level bounds (q7's "¡Clac!" at 16°: its bounds' corners crossed the panel
    border where its letters did not)."""

    def test_a_turned_box_comes_back_from_its_bounds(self):
        w, h, a = 200.0, 60.0, 16.0
        t = np.radians(a)
        W, H = w * np.cos(t) + h * np.sin(t), w * np.sin(t) + h * np.cos(t)
        cs = flow.turned_corners([100, 100, 100 + W, 100 + H], a)
        d = lambda p, q: float(np.hypot(p[0] - q[0], p[1] - q[1]))
        self.assertAlmostEqual(d(cs[0], cs[1]), w, places=3)
        self.assertAlmostEqual(d(cs[0], cs[2]), h, places=3)
        for x, y in cs:
            self.assertTrue(100 - 1e-6 <= x <= 100 + W + 1e-6 and 100 - 1e-6 <= y <= 100 + H + 1e-6)
        # (the top-left corner of its bounds is no corner of its box)
        self.assertGreater(min(d(c, (100, 100)) for c in cs), 10)

    def test_a_level_text_keeps_its_bounds(self):
        self.assertEqual(flow.turned_corners([0, 0, 10, 20], 0), [(0, 0), (10, 0), (0, 20), (10, 20)])
        self.assertEqual(len(flow.turned_corners([0, 0, 10, 10], 45)), 4)



class SfxOutline(unittest.TestCase):
    """q12: white "Tap"s in a thin dark outline and a white halo on a dark screentone, set white with none."""
    def page_(self):
        # (white letters in a black outline and a white halo over a screentone, as test_hints' Hiyoku "Tap")
        img = np.full((300, 600, 3), 150, np.uint8)
        for y in range(1, 300, 4):
            for x in range(1 + (y // 4 % 2) * 2, 600, 4):
                cv2.circle(img, (x, y), 1, (60, 60, 60), -1)
        m = np.zeros((300, 600), np.uint8)
        put_text(m, 'Tap', (150, 200), 3.5, 1, 11)
        img[cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0] = 255
        img[cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0] = 0
        img[m > 0] = 255
        return img

    def test_its_outline_and_halo_like_the_raws(self):
        got = flow.sfx_outline(self.page_(), {'text_box': [140, 90, 420, 240]})
        self.assertIsNotNone(got)
        self.assertGreaterEqual(int(got['color'][1:3], 16), 200)
        self.assertLessEqual(int(got['stroke']['color'][1:3], 16), 90)
        self.assertGreaterEqual(got['stroke']['size'], 1.5)
        self.assertIn('halo', got['stroke'])

    def test_dark_letters_take_none(self):
        g = np.full((200, 400), 230, np.uint8)
        cv2.putText(g, 'TAP', (40, 140), cv2.FONT_HERSHEY_SIMPLEX, 3.0, 20, 10)
        self.assertIsNone(flow.sfx_outline(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), {'text_box': [30, 50, 330, 160]}))


class RawPitch(unittest.TestCase):
    """q11: lines set at the raw's pitch, its bounds in its capitals' heights; the raw's letters read as tall as they are."""

    def test_the_raw_pitch_is_kept_in_the_fonts_terms(self):
        it = {'lines': [[0, 0, 50, 20], [0, 22, 50, 42], [0, 44, 50, 64]]}
        # (Comix Loud's capitals stand 1.56 of its size: the raw's 22 px pitch on a 10.9 size is its own, not 1.4)
        self.assertAlmostEqual(flow.raw_leading(it, 10.9, 1.56), 22 / 10.9, places=3)
        # (a pitch under a capital and a little is a measure gone wrong: kept at PITCH_CAPS[0] capitals)
        self.assertAlmostEqual(flow.raw_leading(it, 30, 0.8), flow.PITCH_CAPS[0] * 0.8, places=3)
        self.assertEqual(flow.raw_leading({'lines': [[0, 0, 5, 5]]}, 20, 0.8), 1.15)

    def test_a_hint_short_of_the_raws_rows_is_taken_up_to_them(self):
        img = np.full((60, 200, 3), 255, np.uint8)
        cv2.rectangle(img, (20, 20), (180, 32), (0, 0, 0), -1)  # (13 rows of letters)
        it = {'hint': {'letter_height': 11.0}, 'text_box': [10, 10, 190, 50], 'kind': 'balloon'}
        inside = np.ones((60, 200), bool)
        pg = type('Pg', (), {'raw': img})()
        lh, sure = flow.raw_height(pg, it, 'dialogue', inside, [255, 255, 255], 0.0)
        self.assertTrue(sure)
        self.assertAlmostEqual(lh, round(11.0 * flow.INK_OVER_HINT, 1))  # (13 rows less a rim, at most a few % over)
        it['hint']['letter_height'] = 12.5
        self.assertEqual(flow.raw_height(pg, it, 'dialogue', inside, [255, 255, 255], 0.0)[0], 12.5)

    def test_a_hint_far_short_of_heavy_letters_takes_their_rows(self):
        # (facil p002's "I DON'T MIND.": the hint 30 px on 41-42 px marker capitals, set small and light)
        img = np.full((100, 300, 3), 255, np.uint8)
        cv2.rectangle(img, (20, 30), (280, 71), (0, 0, 0), -1)  # (42 rows of letters)
        it = {'hint': {'letter_height': 30.0}, 'text_box': [10, 10, 290, 90], 'kind': 'balloon'}
        pg = type('Pg', (), {'raw': img})()
        lh, sure = flow.raw_height(pg, it, 'dialogue', np.ones((100, 300), bool), [255, 255, 255], 0.0)
        self.assertTrue(sure)
        self.assertAlmostEqual(lh, 41.0)

    def test_lines_a_row_apart_are_measured_one_by_one(self):
        # (L2-2's outlined laugh: five lines of 35 px a row apart read as one block of 178 px)
        img = np.full((220, 120, 3), 255, np.uint8)
        for i in range(5):
            cv2.rectangle(img, (10, 10 + 36 * i), (110, 10 + 36 * i + 34), (0, 0, 0), -1)  # (35 rows, then 1 empty)
        lines = [[10, 4 + 36 * i, 110, 50 + 36 * i] for i in range(5)]
        it = {'hint': {'letter_height': 28.0}, 'text_box': [5, 5, 115, 200], 'kind': 'balloon', 'lines': lines}
        pg = type('Pg', (), {'raw': img})()
        lh, sure = flow.raw_height(pg, it, 'dialogue', np.ones((220, 120), bool), [255, 255, 255], 0.0)
        self.assertTrue(sure)
        self.assertAlmostEqual(lh, 35.0)  # (their own rows, not the 178 px block)

    def test_an_outline_cast_down_and_right_is_a_shadow(self):
        # (SBR's yellow letters: 2 px of black round the fill, 2 more below and right; an even outline is none)
        def letters(dx, dy):
            img = np.full((80, 200, 3), 255, np.uint8)
            for i in range(4):
                x, y = 20 + 44 * i, 20
                cv2.rectangle(img, (x - 2, y - 2), (x + 26 + 2 + dx, y + 30 + 2 + dy), (0, 0, 0), -1)
                cv2.rectangle(img, (x - 2 + dx, y - 2 + dy), (x + 26 + 2 + dx, y + 30 + 2 + dy), (0, 0, 0), -1)
                cv2.rectangle(img, (x, y), (x + 26, y + 30), (41, 187, 235), -1)  # (#ebbb29, BGR)
            return img
        sh = flow.fill_shadow(letters(2, 2), [5, 5, 195, 75], '#ebbb29', '#000000')
        self.assertEqual((sh['outline'], sh['distance'], sh['angle'], sh['color']), (2.0, 2.8, 135, '#000000'))
        self.assertEqual(flow.fill_shadow(letters(0, 3), [5, 5, 195, 75], '#ebbb29', '#000000')['angle'], 90)
        self.assertIsNone(flow.fill_shadow(letters(0, 0), [5, 5, 195, 75], '#ebbb29', '#000000'))
        # (black or white letters are not measured: their fill is the outline's or the ground's)
        self.assertIsNone(flow.fill_shadow(letters(2, 2), [5, 5, 195, 75], '#ffffff', '#000000'))

    def test_outlined_coloured_letters_on_the_art_are_measured_by_their_fill(self):
        # (SBR's yellow "YOU'D BE DEAD NOW!" outlined black in a white balloon, read as on-art: its hint 17, fill 17 rows)
        img = np.full((90, 160, 3), 255, np.uint8)
        for i in range(3):
            cv2.rectangle(img, (18, 8 + 24 * i), (142, 8 + 24 * i + 20), (0, 0, 0), -1)
            cv2.rectangle(img, (20, 10 + 24 * i), (140, 10 + 24 * i + 16), (41, 187, 235), -1)  # (#ebbb29, BGR)
        hint = {'letter_height': 17.0, 'color': '#ebbb29', 'stroke': {'color': '#000000', 'width': 2.0}}
        it = {'hint': hint, 'text_box': [10, 4, 150, 86], 'kind': 'on_art'}
        pg = type('Pg', (), {'raw': img})()
        self.assertEqual(flow.fill_height(img, it['text_box'], hint), 17.0)
        self.assertEqual(flow.raw_height(pg, it, 'dialogue', None, [255, 255, 255], 0.0), (17.0, True))
        # (black letters, or a hint far off the fill: not sure, as before)
        self.assertIsNone(flow.fill_height(img, it['text_box'], dict(hint, color='#000000')))
        it['hint'] = dict(hint, letter_height=30.0)
        self.assertEqual(flow.raw_height(pg, it, 'dialogue', None, [255, 255, 255], 0.0), (30.0, False))

    def test_an_outlined_caption_on_the_art_is_measured_by_its_fills_turned_level(self):
        # (H1-1's "Excitement": the hint read the whole outlined word, 54 px, on 25 px letters tilted -11 degrees)
        import sfxfit
        it = {'kind': 'on_art', 'text': 'Excitement', 'text_box': [264, 782, 428, 841], 'lines': [[264, 782, 428, 841]],
              'hint': {'letter_height': 54.0, 'angle': -11.0}}
        pg = type('Pg', (), {'raw': np.full((900, 500, 3), 255, np.uint8)})()
        seen = []

        def stroke(raw, box, angle=0.0):
            seen.append(angle)
            return {'h': 24.7}, True, None
        with mock.patch.object(sfxfit, 'raw_stroke', stroke):
            self.assertEqual(flow.raw_height(pg, it, 'shout', None, [255, 255, 255], 0.0), (24.7, True))
        self.assertEqual(seen, [-11.0])
        # (dark letters, not outlined: the hint as before)
        with mock.patch.object(sfxfit, 'raw_stroke', lambda raw, box, angle=0.0: ({'h': 24.7}, False, None)):
            self.assertIsNone(flow.outlined_height(pg.raw, it))



class OnPage(unittest.TestCase):
    def test_a_centring_move_stops_at_the_page_edge(self):
        self.assertEqual(flow.on_page(-30, [10, 20, 60, 400], 1000, 1), -18)
        self.assertEqual(flow.on_page(-30, [10, 1, 60, 400], 1000, 1), 0.0)  # (past already: no further)
        self.assertEqual(flow.on_page(30, [900, 0, 990, 10], 1000, 0), 8)
        self.assertEqual(flow.on_page(5, [10, 20, 60, 400], 1000, 1), 5)


class MoveGuard(unittest.TestCase):
    """A move that puts a text across its panel's border or its balloon's outline further than before is not taken,
    said with the measure (LQ6: sbr p001's item 13 30 px across its narrow balloon, dn p001's item 5 dx -129 across
    the panel border); center_in_balloon with no closed room moves nothing."""
    def cr(self, outline=0, panel=0):
        return {'outline': outline, 'panel': panel, 'pb': [0, 0, 500, 900] if panel else None, 'doc': [10, 10, 60, 60]}

    def test_worse_is_said_with_its_measure(self):
        self.assertIn('130 px across the panel', flow.worse_crossing(self.cr(), self.cr(panel=130)))
        self.assertIn('84 px of its letters', flow.worse_crossing(self.cr(outline=10), self.cr(outline=84)))
        self.assertEqual(flow.worse_crossing(self.cr(outline=80), self.cr(outline=40)), '')  # (out of it: taken)
        self.assertEqual(flow.worse_crossing(self.cr(), self.cr(outline=5)), '')  # (an antialias touch)

    def pg(self):
        pg_ = mock.Mock(project='p', raw=np.zeros((100, 100, 3), np.uint8), s=1)
        pg_.c.run.return_value = {'bounds': [10, 10, 60, 60]}
        return pg_

    def test_center_with_no_room_moves_nothing(self):
        it = {'n': 5, 'kind': 'on_art', 'text_box': [10, 10, 60, 60]}
        with mock.patch.object(flow, 'item', return_value=it), mock.patch.object(flow, 'base_lang', return_value='es'), \
                mock.patch.object(flow, 'item_input', return_value={'lang': 'es', 'name': 'fragment_5_1'}), \
                mock.patch.object(flow, 'room_inside', return_value=None), mock.patch.object(flow, 'centre_item') as ci:
            got = flow.call_one(self.pg(), 'center_in_balloon', {'n': 5}, 'bench')
        self.assertTrue(got.startswith('NOT MOVED'))
        ci.assert_not_called()

    def test_center_that_crosses_the_outline_is_put_back(self):
        it = {'n': 13, 'kind': 'balloon', 'text_box': [10, 10, 60, 60]}
        with mock.patch.object(flow, 'item', return_value=it), mock.patch.object(flow, 'base_lang', return_value='es'), \
                mock.patch.object(flow, 'item_input', return_value={'lang': 'es', 'name': 'fragment_13_1'}), \
                mock.patch.object(flow, 'room_inside', return_value=np.ones((100, 100), bool)), \
                mock.patch.object(flow, 'centre_ref', return_value=(40, 40)), mock.patch.object(flow.P, 'find', return_value={'id': 7}), \
                mock.patch.object(flow.P, 'tree', return_value={}), mock.patch.object(flow, 'centre_item', return_value=(30, 0)), \
                mock.patch.object(flow, 'crossing', side_effect=[self.cr(outline=10), self.cr(outline=82)]), \
                mock.patch.object(flow, 'put_back') as pb:
            got = flow.call_one(self.pg(), 'center_in_balloon', {'n': 13}, 'bench')
        self.assertTrue(got.startswith('NOT TAKEN'), got)
        self.assertIn('82 px', got)
        pb.assert_called_once()


class PanelRoom(unittest.TestCase):
    """Display letters in a ring on a dark panel get the panel's width, clear of its border (q15's "CUADERNO" at
    80% of the raw's size in a block a little bigger than "A NOTE-BOOK")."""
    it = {'n': 6, 'kind': 'on_art', 'text_box': [822, 819, 1087, 1369]}

    def panel(self, face=False):
        raw = np.zeros((1700, 1700, 3), np.uint8)
        raw[819:1369, 822:1087] = 255  # (the raw's letters' white ring)
        raw[860:1300, 850:1060] = 0
        if face:
            raw[900:1600, 1120:1500] = 255  # (the boy's face, drawn light)
            for x in range(1092, 1118, 6):
                raw[800:1300, x:x + 2] = 255  # (wisps of hair: no face)
        return raw

    def test_the_panel_less_its_border_and_outline(self):
        with mock.patch('agent.find_panel', return_value={'box': [800, 778, 1578, 1670]}):
            got = flow.panel_room(self.panel(), self.it, [740, 736, 1170, 1452], 11.0)
        self.assertEqual(got, [817, 795, 1561, 1452])

    def test_short_of_a_face_the_raw_keeps_clear_of(self):
        with mock.patch('agent.find_panel', return_value={'box': [800, 778, 1578, 1670]}):
            got = flow.panel_room(self.panel(face=True), self.it, [740, 736, 1170, 1452], 11.0)
        self.assertEqual(got, [817, 795, 1103, 1452])

    def test_no_panel_keeps_the_area(self):
        with mock.patch('agent.find_panel', return_value=None):
            self.assertEqual(flow.panel_room(None, self.it, [740, 736, 1170, 1452], 11.0), [740, 736, 1170, 1452])


class FrameKeep(unittest.TestCase):
    """H2c-4: DN p002's narration on the art, its panel [204, 204, 1580, 2272], the raw's letters to 1537."""
    PN = {'box': [204, 204, 1580, 2272]}
    OWN = [1126, 314, 1537, 1309]

    def test_nearer_the_frame_than_the_raw_is_moved_off_it(self):
        with mock.patch('agent.find_panel', return_value=self.PN):
            got = flow.frame_keep(None, [1081, 305, 1572, 1320], self.OWN, 75)
        self.assertEqual(got, (8, 43, (-35, 0)))

    def test_as_far_as_the_raw_is_left(self):
        with mock.patch('agent.find_panel', return_value=self.PN):
            self.assertIsNone(flow.frame_keep(None, [1040, 305, 1536, 1320], self.OWN, 75))

    def test_a_raw_far_from_the_frame_asks_no_more_than_a_letter(self):
        # (the raw's letters 300 px off the border: 40 px letters keep 40)
        with mock.patch('agent.find_panel', return_value=self.PN):
            got = flow.frame_keep(None, [900, 305, 1560, 1320], [900, 314, 1280, 1309], 40)
        self.assertEqual(got, (20, 40, (-20, 0)))

    def test_a_raw_on_the_frame_is_followed_to_panel_clear(self):
        with mock.patch('agent.find_panel', return_value=self.PN):
            self.assertIsNone(flow.frame_keep(None, [1100, 305, 1574, 1320], [1126, 314, 1578, 1309], 75))

    def test_no_panel_nothing(self):
        with mock.patch('agent.find_panel', return_value=None):
            self.assertIsNone(flow.frame_keep(None, [1081, 305, 1572, 1320], self.OWN, 75))


class Reletters(unittest.TestCase):
    def test_a_new_text_alone_is_lettered_again(self):
        # (L4-5: edit_text {"n":6,"text":"COMO PENSÉ, NO SIRVE."} on letter_items' point text kept one line, across
        # the panel)
        self.assertTrue(flow.reletters({'n': 6, 'text': 'COMO PENSÉ, NO SIRVE.'}))
        self.assertTrue(flow.reletters({'n': 6, 'text': 'COMO PENSÉ', 'size': 30, 'lang': 'es'}))

    def test_its_own_lines_a_name_or_other_fields_are_an_edit(self):
        for a in ({'n': 6, 'text': 'COMO\nPENSÉ'}, {'n': 6, 'text': 'X', 'point': True}, {'name': 'fragment_6_1', 'text': 'X'},
                  {'n': 6, 'text': 'X', 'dx': 4}, {'n': 6, 'size': 30}, {'n': 6, 'text': ' '}):
            self.assertFalse(flow.reletters(a), a)


class SideColumn(unittest.TestCase):
    # H2-3: "Menu.1●END" stacked down the page's left margin, its block 39 x 337 raw px
    COL = {'kind': 'on_art', 'text_box': [71, 1778, 110, 2115], 'quads': [[71, 1778, 111, 1778, 111, 2115, 71, 2115]], 'text': 'Menu`iOEND'}

    def test_a_tall_block_of_stacked_letters_is_a_column(self):
        self.assertTrue(flow.side_column(self.COL, 'Menu.1●FIN'))

    def test_a_balloon_lines_or_a_wide_block_are_not(self):
        self.assertFalse(flow.side_column(dict(self.COL, kind='balloon'), 'Menu.1●FIN'))
        self.assertFalse(flow.side_column(dict(self.COL, quads=[[0] * 8, [0] * 8]), 'Menu.1●FIN'))
        self.assertFalse(flow.side_column(dict(self.COL, text_box=[71, 1778, 400, 2115]), 'Menu.1●FIN'))
        # (a tall narrow block of a few big letters is no column of these: its pitch far over its width)
        self.assertFalse(flow.side_column(dict(self.COL, text='AB'), 'AB'))

    def test_a_column_is_page_furniture_not_a_sound(self):
        # (detect took it for a SFX: set in the SFX marker its "1" read "l")
        self.assertEqual(flow.item_role(dict(self.COL, sfx=True)), 'note')

    def test_its_letters_stack_a_stop_beside_the_letter_before(self):
        self.assertEqual(flow.column_lines('Menu.1●FIN'), ['M', 'e', 'n', 'u.', '1', '●', 'F', 'I', 'N'])
        self.assertEqual(flow.column_lines('Menú 1 ● FIN'), ['M', 'e', 'n', 'ú', '1', '●', 'F', 'I', 'N'])


class RawColumns(unittest.TestCase):
    """Letters one under the other on the raw, a letter a line (Fire Punch): lettered so, never one small line across."""
    # (p012's "WHAT?" down a thin balloon, its one line 38 x 157 raw px; p002's "AAAAAH!" and "OWWWWW!" side by side on the art)
    WHAT = {'kind': 'balloon', 'text': 'WHAT?', 'text_box': [1545, 233, 1604, 412], 'box': [1514, 212, 1625, 441], 'lines': [[1554, 247, 1592, 404]],
            'quads': [[1554, 247, 1592, 247, 1592, 404, 1554, 404]], 'hint': {'angle': 0.0, 'vertical': False, 'letter_height': 23.5}}
    AAH = {'kind': 'on_art', 'text': 'AAAAAH!\nOWwwW!', 'text_box': [747, 72, 974, 1079], 'box': [674, 0, 998, 1142], 'lines': [[871, 99, 948, 749], [768, 605, 849, 1050]],
           'hint': {'angle': 45.0, 'letter_height': 36.0}}

    def test_a_thin_balloons_line_of_letters_one_under_the_other(self):
        self.assertEqual(flow.raw_columns(self.WHAT), [[1554.0, 247.0, 1592.0, 404.0]])
        self.assertEqual(len(flow.raw_columns(self.AAH)), 2)
        self.assertEqual(flow.raw_columns(SideColumn.COL), [[71.0, 1778.0, 110.0, 2115.0]], "a side column's block")
        hello = {'kind': 'balloon', 'text': '1000773', 'text_box': [1302, 1088, 1359, 1287], 'box': [1265, 1063, 1382, 1319], 'lines': [[1317, 1096, 1345, 1282]],
                 'quads': [[1317, 1097, 1345, 1097, 1345, 1282, 1317, 1282]], 'hint': {'angle': -45.0, 'vertical': False, 'letter_height': 14.0}}
        self.assertEqual(flow.raw_columns(hello), [[1317.0, 1096.0, 1345.0, 1282.0]], 'p003\'s "HELLOOO!" read as digits')

    def test_a_columns_dots_past_its_read_line_are_in_it(self):
        # (Fire Punch p002's "HAAH...": the OCR's line on "HAAH", the dots read in the ink below it: 7 glyphs, a column still)
        haah = {'kind': 'balloon', 'text': 'HAAH...', 'text_box': [1579, 1794, 1652, 2042], 'box': [1543, 1756, 1676, 2084], 'lines': [[1591, 1815, 1641, 1988]],
                'quads': [[1591, 1816, 1638, 1815, 1642, 1987, 1595, 1988]], 'hint': {'angle': -45.0, 'vertical': False, 'letter_height': 35.5}}
        self.assertEqual(flow.raw_columns(haah), [[1591, 1794.0, 1641, 2042.0]])
        self.assertIsNone(flow.raw_columns(dict(haah, text='HAAH.....!!')), 'no dots at its end: its line alone, too close')

    def test_lines_across_another_script_or_a_line_on_its_side_are_not(self):
        self.assertIsNone(flow.raw_columns(dict(self.WHAT, lines=[[1500, 247, 1650, 280]])))
        self.assertIsNone(flow.raw_columns(dict(self.WHAT, text='WHAT?\nNO', lines=[[1554, 247, 1592, 404], [1554, 410, 1600, 440]])))
        self.assertIsNone(flow.raw_columns(dict(self.WHAT, text='なに')))
        self.assertIsNone(flow.raw_columns(dict(self.WHAT, text='[?]')))
        self.assertIsNone(flow.raw_columns(dict(self.WHAT, hint={'angle': 90.0})))
        self.assertIsNone(flow.raw_columns(dict(self.WHAT, text='WH')), 'two big letters: their pitch far over the width')

    def test_the_guions_own_breaks_win_unless_stacked(self):
        self.assertTrue(flow.stacked_like_raw(self.WHAT, '¿QUÉ?', {}))
        self.assertTrue(flow.stacked_like_raw(self.WHAT, '¿\nQ\nU\nÉ\n?', {}))
        self.assertIsNone(flow.stacked_like_raw(self.WHAT, '¿QUÉ\nES?', {}))
        self.assertIsNone(flow.stacked_like_raw(self.WHAT, '¿QUÉ?', {'box': [0, 0, 9, 9]}))
        self.assertTrue(flow.stacked_like_raw(self.AAH, '¡AAAAAH!\n¡AYYYY!', {}), 'a line per column')

    def test_marks_and_an_ellipsis_take_a_line_each(self):
        self.assertEqual(flow.column_lines('¡BASTA!'), ['¡', 'B', 'A', 'S', 'T', 'A', '!'])
        self.assertEqual(flow.column_lines('HAAH...'), ['H', 'A', 'A', 'H', '…'])

    def test_a_column_is_cleaned_by_its_letters_width(self):
        self.assertEqual(flow.line_pad([871, 99, 948, 749], 0.15), [859, 87, 960, 761])
        self.assertEqual(flow.line_pad([100, 100, 400, 140], 0.15), flow.pad([100, 100, 400, 140], 0.15, 3), 'a line across: as before')

    def test_a_text_for_each_column(self):
        self.assertEqual(flow.column_parts('¡AAAAAH! ¡AYYYY!', 2), ['¡AAAAAH!', '¡AYYYY!'])
        self.assertEqual(flow.column_parts('¡AAAAAH!\n¡AYYYY!', 2), ['¡AAAAAH!', '¡AYYYY!'])
        self.assertEqual(flow.column_parts('UNO DOS TRES', 2), ['UNO DOS', 'TRES'])
        self.assertEqual(flow.column_parts('¿\nQ\nU\nÉ\n?', 1), ['¿QUÉ?'])

    def test_each_letter_at_the_raws_pitch_within_its_balloon(self):
        col = self.WHAT['lines'][0]
        self.assertAlmostEqual(flow.column_span(self.WHAT, col, '¿QUÉ?', 'WHAT?', 2475), 157)
        self.assertAlmostEqual(flow.column_span(self.WHAT, col, '¿QUÉ…?', 'WHAT?', 2475), 157 * 6 / 5)
        self.assertAlmostEqual(flow.column_span(self.WHAT, col, '¡BASTA!', 'WHAT?', 2475), 0.94 * 229, msg="7 letters at the raw's pitch overrun the balloon")
        self.assertAlmostEqual(flow.column_span(self.AAH, self.AAH['lines'][0], '¡AAAAAH!', 'AAAAAH!', 2475), 650 * 8 / 7, msg='on the art: the page its room')


class ColumnMark(unittest.TestCase):
    """A side column's mark its font lacks ("●"): drawn in a font that has it, as big as the raw's, not a small "•"."""

    def test_the_raws_round_mark_is_measured(self):
        raw = np.full((400, 60, 3), 255, np.uint8)
        for k in range(5):
            cv2.putText(raw, 'E', (12, 40 + 60 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3)
        cv2.circle(raw, (28, 340), 17, (0, 0, 0), -1)
        raw = cv2.GaussianBlur(raw, (3, 3), 0)
        self.assertAlmostEqual(flow.raw_dot(raw, [5, 5, 55, 395]), 35, delta=2)
        self.assertIsNone(flow.raw_dot(raw[:300], [5, 5, 55, 295]))

    def test_it_is_a_run_in_a_font_that_has_it(self):
        pg_ = mock.Mock(project='x', s=2, W=1000, H=3000, raw=np.full((3000, 1000, 3), 255, np.uint8))
        cv2.circle(pg_.raw, (90, 1980), 17, (0, 0, 0), -1)
        pg_.raw = cv2.GaussianBlur(pg_.raw, (3, 3), 0)  # (a scan: its edges soft)
        pg_.point_text.return_value = ('L1', 'fragment_9_1')
        calls = []
        pg_.c.run.side_effect = lambda cmd, **a: calls.append((cmd, a)) or ({'runs': [{'style': {'size_pt': 84.8}}], 'bounds': [142, 3556, 220, 4230], 'pxPerPt': 1.0} if cmd == 'type.info' else {})
        it = {'n': 9, 'text_box': [71, 1778, 110, 2115]}
        with mock.patch.object(flow.P, 'missing_glyphs', side_effect=lambda f, t: [c for c in t if c == '●'] if f == 'plain.ttf' else []), \
                mock.patch.object(flow.P, 'covered_font', return_value='dots.ttf'), mock.patch.object(flow.P, 'font_file', side_effect=lambda f: f), \
                mock.patch('agent.served_font', return_value=('Dots', 'Regular')), mock.patch.object(flow, 'outline_box', return_value=((20, 24, 66, 70), 84)), \
                mock.patch('PIL.ImageFont.truetype') as tt, mock.patch('fontpick.cap_ratio', return_value=0.7):
            tt.return_value.getbbox.return_value = (0, 0, 60, 70)
            flow.column_item(pg_, 'es', it, 'Menu.1●FIN', 'plain.ttf', {})
        self.assertIn('●', pg_.point_text.call_args[0][1])
        runs = next(a['runs'] for c, a in calls if c == 'type.edit' and 'runs' in a)
        self.assertEqual(len(runs), 1)
        r = runs[0]
        self.assertEqual((r['end'] - r['start'], r['font'], r['fontStyle']), (1, 'Dots', 'Regular'))
        size = pg_.point_text.call_args[0][3]
        # (its ink 46 % of the size: as tall as the raw's 35 px dot)
        self.assertAlmostEqual(r['size'] / 84.8 * size * 0.46, 35, delta=3)


class MixedCase(unittest.TestCase):
    # H2-3's translator's note after its arrow, "Cola from / "One Scout Prevails"", as the OCR read it
    NOTE = {'kind': 'on_art', 'text': 'Colarom\n"OreScoutPrevails”', 'lines': [[632, 1033, 719, 1052], [626, 1045, 801, 1068]],
            'quads': [[633, 1034, 720, 1034, 720, 1052, 633, 1052], [626, 1046, 802, 1047, 802, 1068, 626, 1067]]}

    def test_small_letters_are_a_note_in_a_font_that_has_them(self):
        self.assertTrue(flow.mixed_case(self.NOTE))
        self.assertEqual(flow.item_role(self.NOTE, 12), 'note')

    def test_capitals_a_stray_small_letter_a_sound_or_tilted_lines_are_not(self):
        self.assertFalse(flow.mixed_case(dict(self.NOTE, text='COLA FROM\n"ONE SCOUT PREVAILS"')))
        self.assertFalse(flow.mixed_case(dict(self.NOTE, text='lT WAS ONE SCOUT')))
        self.assertFalse(flow.mixed_case(dict(self.NOTE, sfx=True)))
        # (Death Note p001's diary lines, tilted on the art: handwriting, detect's)
        self.assertFalse(flow.mixed_case(dict(self.NOTE, quads=[[0, 100, 200, 10, 210, 40, 10, 130]])))
        self.assertEqual(flow.item_role(dict(self.NOTE, text='COLA FROM'), 12), 'dialogue')

    def test_a_quoted_title_the_raw_keeps_whole_is_never_broken(self):
        like = flow.raw_lines(self.NOTE)
        self.assertTrue(like['quoted'])
        # (a raw line breaking inside its quotes, or none: no such rule)
        self.assertNotIn('quoted', flow.raw_lines(dict(self.NOTE, text='Cola from "One\nScout Prevails"')))
        self.assertNotIn('quoted', flow.raw_lines(dict(self.NOTE, text='Cola from\nOne Scout')))
        words, glue = flow.tokens('Cola de "One Scout Prevails"')
        got = flow.pick_lines(words, [len(w) * 8.0 for w in words], 8.0, 20, 180, 50, 2, 'box', glue=glue, like=like)
        self.assertEqual(got, ['Cola de', '"One Scout Prevails"'])
        self.assertIn('quoted title', ' '.join(flow.unlike_lines(['Cola de "One', 'Scout Prevails"'], like)))
        self.assertEqual(flow.unlike_lines(got, like), [])
        # (too long for a line whole: broken all the same)
        self.assertIsNotNone(flow.pick_lines(words, [len(w) * 8.0 for w in words], 8.0, 20, 120, 100, 2, 'box', glue=glue, like=like))

    def test_set_left_on_the_letters_ink_not_the_arrow(self):
        raw = np.full((120, 300, 3), 250, np.uint8)
        cv2.line(raw, (16, 20), (16, 90), (0, 0, 0), 3)  # (the arrow, the box's edge across it)
        cv2.putText(raw, 'Cola', (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        raw = cv2.GaussianBlur(raw, (3, 3), 0)
        ys, xs = np.nonzero(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)[:, 30:] < 120)
        self.assertAlmostEqual(flow.ink_left(raw, [16, 30, 200, 90]), 30 + xs.min(), delta=2)
        self.assertEqual(flow.ink_left(raw, [200, 30, 290, 90]), 200.0)

    def test_a_tilted_outlined_caption_in_small_letters_is_a_note(self):
        # (H2-1's white "Excitement" in a thick black outline, tilted -10 degrees: in the shout font's italic capitals
        # where the raw's are a rounded upright face with small letters, the work's note font)
        it = {'kind': 'on_art', 'text': 'Excitement', 'text_box': [264, 782, 428, 841], 'lines': [[264, 782, 428, 841]],
              'quads': [[265, 807, 424, 783, 429, 817, 270, 842]], 'hint': {'letter_height': 54.0}}
        raw = np.full((900, 500, 3), 255, np.uint8)
        self.assertFalse(flow.mixed_case(it))
        with mock.patch.object(flow, 'outlined_height', lambda raw, it: 24.7):
            self.assertTrue(flow.mixed_case(it, raw))
            self.assertEqual(flow.item_role(it, 33, raw=raw), 'note')
            # (in capitals, a sound's or handwriting: not)
            self.assertEqual(flow.item_role(dict(it, text='EXCITEMENT'), 33, raw=raw), 'shout')
            self.assertFalse(flow.mixed_case(dict(it, sfx=True), raw))
            self.assertFalse(flow.outlined_caption(raw, dict(it, hand=True)))
        with mock.patch.object(flow, 'outlined_height', lambda raw, it: None):
            self.assertFalse(flow.mixed_case(dict(it, text_box=[264, 782, 428, 842]), raw))

    def test_lines_from_one_left_edge_are_left_aligned(self):
        self.assertTrue(flow.left_aligned(self.NOTE))
        # (centred lines of unlike widths, lines as wide, one line: not)
        self.assertFalse(flow.left_aligned(dict(self.NOTE, lines=[[670, 1033, 757, 1052], [626, 1045, 801, 1068]])))
        self.assertFalse(flow.left_aligned(dict(self.NOTE, lines=[[626, 1033, 798, 1052], [626, 1045, 801, 1068]])))
        self.assertFalse(flow.left_aligned(dict(self.NOTE, lines=[[626, 1045, 801, 1068]])))


class GroundOfStrip(unittest.TestCase):
    def test_a_box_tight_in_a_white_strip_between_borders_is_on_white(self):
        # (H2-3's translator note: a white strip 34 px tall between 7 px panel borders, its box reaching a border)
        im = np.full((120, 300, 3), 140, np.uint8)
        im[24:31] = 40; im[31:66] = 255; im[66:73] = 40
        cv2.putText(im, 'Cola from', (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1)
        g, _ = flow.ground_of(im, [30, 33, 230, 68])
        self.assertGreater(float(g.min()), 200)

    def test_light_letters_on_a_dark_ground_keep_it(self):
        im = np.full((120, 300, 3), 30, np.uint8)
        cv2.putText(im, 'NOTE', (60, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        g, _ = flow.ground_of(im, [55, 35, 175, 80])
        self.assertLess(float(g.max()), 60)


class ShortFit(unittest.TestCase):
    def test_a_short_word_shrinks_to_its_tilted_balloon(self):
        import flow as F
        ins = np.zeros((200, 200), np.uint8)
        cv2.ellipse(ins, (100, 100), (40, 22), -21, 0, 360, 1, -1)
        ins = ins > 0
        # (turned with the balloon: it holds more of it than level)
        self.assertEqual(F.short_fit(ins, 100, 100, 60, 20, -21), 1.0)
        self.assertLess(F.short_fit(ins, 100, 100, 90, 30, -21), 1.0)
        self.assertLess(F.short_fit(ins, 100, 100, 90, 30, 21), F.short_fit(ins, 100, 100, 90, 30, -21))
        self.assertGreaterEqual(F.short_fit(ins, 100, 100, 900, 300, 0), F.SHORT_LEAST - 0.04)


class MeasureWrong(unittest.TestCase):
    def test_group_keeps_its_font(self):
        fh = {'raw': {'letter_height': 29.0}, 'group': [1, 2, 3, 4]}
        it = {'hint': {'letter_height': 18.5}}
        # (yeo p002: captions 3 and 4 off by detect's smaller read, 1 and 2 near: the group's font stays)
        self.assertFalse(flow.measure_wrong(fh, it, [(27, 32), (27, 25.5), (29, 18.5), (37, 22)]))
        # (most of the group off: a measure gone wrong for it all)
        self.assertTrue(flow.measure_wrong(fh, it, [(16, 32), (27, 25.5), (29, 18.5)]))
        # (alone, or with no group: as its own measure says)
        self.assertTrue(flow.measure_wrong(fh, it, [(29, 18.5)]))
        self.assertTrue(flow.measure_wrong(fh, it, []))
        # (its own measure near detect's: never dropped by its group)
        self.assertFalse(flow.measure_wrong({'raw': {'letter_height': 20}}, it, [(16, 32), (29, 18.5)]))
        self.assertFalse(flow.measure_wrong({'raw': {}}, it, [(16, 32)]))


class RemoveClean(unittest.TestCase):
    """remove_clean {n}: the item's clean layers off, its masks queued for Manga LaMa kept (CMP's Haiku lost m3)."""

    def test_a_queued_wait_stays(self):
        pg_ = mock.Mock(project='x', ch='t01', pg='p001')
        pg_.cleans.return_value = [{'name': 'fragment_4_2'}, {'name': 'fragment_1_1'}]
        pg_.waiting.return_value = ['fragment_4_3']
        got = flow.call(pg_, 'remove_clean', {'n': 4})
        pg_.run.assert_called_once_with('remove_clean', {'name': 'fragment_4_2'})
        self.assertIn('kept waiting for Manga LaMa: fragment_4_3', got)

    def test_only_a_wait_changes_nothing(self):
        pg_ = mock.Mock(project='x', ch='t01', pg='p001')
        pg_.cleans.return_value, pg_.waiting.return_value = [], ['fragment_4_3']
        got = flow.call(pg_, 'remove_clean', {'n': 4})
        pg_.run.assert_not_called()
        self.assertTrue(got.startswith('nothing changed') and 'fragment_4_3' in got, got)


class Occlude(unittest.TestCase):
    """occlude answers in words (the API's `said` is its summary): what it hid, or why nothing."""

    def pg(self):
        pg_ = mock.Mock(project='x', ch='t01', pg='p001', raw=np.zeros((50, 50, 3), np.uint8))
        pg_._items = {5: {'n': 5, 'kind': 'on_art', 'text_box': [1, 1, 40, 20], 'texts': {'es': ['fragment_5_1']}}}
        return pg_

    def test_nothing_covers_it(self):
        pg_ = self.pg()
        with mock.patch.object(flow, 'text_names', return_value=['fragment_5_1']), mock.patch.object(flow.P, 'find', return_value={'id': 3}), \
                mock.patch.object(flow.P, 'tree', return_value={}), mock.patch('sfxfit.occluder', return_value=None), \
                mock.patch.object(flow, 'item', return_value=pg_._items[5]):
            got = json.loads(flow.occlude(pg_, {'n': 5, 'lang': 'es'}))
        self.assertTrue(got['summary'].startswith('nothing changed: nothing in the raw covers'), got)

    def test_hidden_says_where(self):
        pg_ = self.pg()
        hid = {'side': 'right', 'edge': [[1, 1], [1, 9]], 'hidden': 'faded', 'look': 'compare bx=0,0,9,9 (view es): …'}
        with mock.patch.object(flow, 'text_names', return_value=['fragment_5_1']), mock.patch.object(flow.P, 'find', return_value={'id': 3}), \
                mock.patch.object(flow.P, 'tree', return_value={}), mock.patch('sfxfit.occluder', return_value={}), \
                mock.patch.object(flow, 'occlude_text', return_value=hid), mock.patch.object(flow, 'item', return_value=pg_._items[5]):
            got = json.loads(flow.occlude(pg_, {'n': 5, 'lang': 'es'}))
        self.assertIn('hid lang_es/fragment_5_1', got['summary'])
        self.assertIn('on its right', got['summary'])


class SoundRejected(unittest.TestCase):
    def test_rejecting_or_excepting_a_sound_effect_warns(self):
        # (CMP3-haiku rejected SPLASH to keep it as drawn: the clean has no text)
        items = [{'n': 5, 'kind': 'on_art', 'text': 'SPLASH', 'sure': False}, {'n': 3, 'kind': 'balloon', 'text': ''},
                 {'n': 7, 'kind': 'on_art', 'text': '|'}, {'n': 2, 'kind': 'on_art', 'text': 'BAM', 'in_art': 'a sign'}]
        F = flow
        got = F.translatable_warning(items, [5])
        self.assertIn('item 5 is a sound effect («SPLASH»)', got)
        self.assertIn('unreject', got)
        self.assertIsNone(F.translatable_warning(items, [3, 7, 2]))
        # (Fire Punch p002's "AAAAAH! OWWWWW!": sure by the mask model's letters, rejected)
        self.assertIn('item 8 is lettering detect is sure of', F.translatable_warning(items + [{'n': 8, 'kind': 'on_art', 'text': '[?]', 'sure': True}], [8]))
        self.assertIn('page_auto again', F.translatable_warning(items, [5], 'page_auto again without it in `except`'))


class MarkedCaption(unittest.TestCase):
    def test_one_line_after_icon_is_left(self):
        import flow
        self.assertTrue(flow.left_aligned({'lines': [[140, 40, 721, 79]], 'mark': [20, 20, 100, 100]}))
        self.assertFalse(flow.left_aligned({'lines': [[140, 40, 721, 79]]}))


class AloneFromItsGroup(unittest.TestCase):
    """One member of an alike group given another font: said plainly up front, or set apart with `alone: true` (QP4 sbr
    p001's item 1 lost a round to "set like items 4")."""

    def setUp(self):
        self.memo = {}
        self.pg = mock.Mock(project='o', ch='t01', pg='p001', _one_item=False)
        self.pg.texts.return_value = [{'name': 'fragment_1_1', 'text': 'A', 'font': 'Mega', 'hscale': 85},
                                      {'name': 'fragment_4_1', 'text': 'B', 'font': 'Mega', 'hscale': 85}]
        import review
        self.patches = [mock.patch.object(review, 'memo', lambda *a: dict(self.memo)),
                        mock.patch.object(review, 'memo_save', lambda *a: self.memo.update(a[3])),
                        mock.patch.object(flow, 'alike_groups', lambda pg_: {1: [1, 4], 4: [1, 4]}),
                        mock.patch.object(flow, 'text_names', lambda pg_, lang, n: [f'fragment_{n}_1']),
                        mock.patch.object(flow, 'text_font', lambda t: t['font']),
                        mock.patch.object(flow.P, 'font_file', lambda f: f),
                        mock.patch('agent._font_file_of', lambda f: f),
                        mock.patch.object(flow, 'letter_item', mock.Mock(return_value={'n': 1, 'state': 'ok', 'lines': 1}))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_one_member_refused_plainly_with_both_ways(self):
        rows = [{'n': 1, 'state': 'ok'}]
        flow.alike_after(self.pg, 'es', rows, {1: {'n': 1, 'font': 'Mega-Bold'}})
        said = rows[0]['refused']
        self.assertTrue(said.startswith('NOT TAKEN for item 1 (font Mega-Bold)'))
        self.assertIn('{"n":1,"font":…},{"n":4,"font":…}', said)
        self.assertIn('"alone": true on item 1', said)

    def test_set_again_in_the_groups_face_keeps_its_lean_and_says_why(self):
        # (m9c: sbr p002 item 9 asked another face and skew 26, set in its group's face at 0° and no NOT TAKEN read)
        self.pg.texts.return_value = [{'name': 'fragment_1_1', 'text': 'A', 'font': 'Dash', 'hscale': 85},
                                      {'name': 'fragment_4_1', 'text': 'B', 'font': 'Mega', 'hscale': 85},
                                      {'name': 'fragment_5_1', 'text': 'C', 'font': 'Mega', 'hscale': 85}]
        rows = [{'n': 1, 'state': 'ok'}]
        with mock.patch.object(flow, 'alike_groups', lambda pg_: {n: [1, 4, 5] for n in (1, 4, 5)}), \
                mock.patch.object(flow, 'layer_tilt', return_value=(0.0, 26.0)), mock.patch.object(flow, 'item', lambda pg_, n: {'n': n}), \
                mock.patch.object(flow, 'items_of', lambda pg_: {}), mock.patch.object(flow, 'page_letter_height', lambda v: None):
            flow.alike_after(self.pg, 'es', rows, {1: {'n': 1, 'font': 'Dash', 'skew': 26}})
        e = flow.letter_item.call_args[0][3]
        self.assertEqual((e['font'], e['skew']), ('Mega', 26))
        self.assertTrue(rows[0]['refused'].startswith('NOT TAKEN for item 1'))

    def test_edit_text_refused_before_anything_is_done(self):
        # (LQ6 dn p001: a FLAP's font applied, then set back by its group, came out half again as big)
        with mock.patch.object(flow, 'base_lang', return_value='es'), mock.patch.object(flow, 'call_one') as one:
            got = flow.call(self.pg, 'edit_text', {'n': 1, 'font': 'Secret'})
            self.assertTrue(got.startswith('NOT TAKEN for item 1 (font Secret)'), got)
            self.assertIn('stays like it (Mega', got)
            one.assert_not_called()
            self.assertEqual(flow.alike_refusal(self.pg, {'n': 1, 'font': 'Mega'}), '')

    def test_the_font_of_the_items_own_tag_is_taken(self):
        # (Fire Punch: a new MONOLOGO tag, its font refused on the page it was made for, "lettered alike" with dialogue)
        with mock.patch('script.item_tags', return_value={1: 'MONOLOGO'}), \
                mock.patch.object(flow, 'tag_font', lambda pg_, tag: 'Secret' if tag == 'MONOLOGO' else None):
            self.assertEqual(flow.alike_refusal(self.pg, {'n': 1, 'font': 'Secret'}), '')
            self.assertTrue(flow.alike_refusal(self.pg, {'n': 1, 'font': 'Other'}).startswith('NOT TAKEN'))

    def test_alone_takes_it_and_is_remembered(self):
        rows = [{'n': 1, 'state': 'ok'}]
        flow.alike_after(self.pg, 'es', rows, {1: {'n': 1, 'font': 'Mega-Bold', 'alone': True}})
        self.assertNotIn('refused', rows[0])
        self.assertEqual(self.memo['alone'], [1])
        flow.letter_item.assert_not_called()
        # (a later call on the group leaves it apart; alone: false puts it back)
        self.assertEqual(flow.set_alone(self.pg, {}), {1})
        self.assertEqual(flow.set_alone(self.pg, {1: {'alone': False}}), set())


class HaloedInk(unittest.TestCase):
    """Dark letters in a white halo over screentone (QP4 dn p001's "FLIP"): the ring, filled, is the mask; the tone's
    dots around it none of it."""

    def test_the_ring_and_the_letters_inside_it(self):
        raw = np.full((200, 260, 3), 255, np.uint8)
        yy, xx = np.mgrid[0:200, 0:260]
        raw[((yy // 3 + xx // 3) % 2 == 0)] = 0  # (the tone: a checker of 3 px dots)
        cv2.ellipse(raw, (130, 100), (55, 32), 0, 0, 360, (255, 255, 255), -1)  # (the halo)
        for x in (90, 115, 140, 160):
            cv2.rectangle(raw, (x, 80), (x + 12, 120), (0, 0, 0), -1)  # (the letters)
        got = flow.haloed_ink(raw, {'text_box': [88, 78, 174, 122]})
        self.assertIsNotNone(got)
        self.assertTrue(got[100, 130] and got[100, 95] and got[72, 130])
        self.assertFalse(got[20, 20] or got[180, 240] or got[100, 20])

    def test_no_ring_on_plain_tone(self):
        raw = np.full((200, 260, 3), 255, np.uint8)
        yy, xx = np.mgrid[0:200, 0:260]
        raw[((yy // 3 + xx // 3) % 2 == 0)] = 0
        self.assertIsNone(flow.haloed_ink(raw, {'text_box': [88, 78, 174, 122]}))


class SignWhole(unittest.TestCase):
    """A sign's words and what is lettered over them go in one mask; a sign across the page has its own."""

    def page(self):
        labels = np.zeros((800, 800), np.uint16)
        rects = {1: (50, 100, 150, 200), 2: (160, 100, 260, 200), 3: (170, 120, 200, 140), 4: (600, 600, 700, 700)}
        ps = []
        for i, b in rects.items():
            labels[b[1]:b[3], b[0]:b[2]] = i
            ps.append({'id': i, 'group': i, 'box': list(b), 'area': (b[2] - b[0]) * (b[3] - b[1]), 'score': 0.95, 'suggested': True})
        its = {1: {'n': 1, 'kind': 'on_art', 'sign': True, 'text_box': [50, 100, 150, 200], 'hint': {'letter_height': 100}},
               2: {'n': 2, 'kind': 'on_art', 'sign': True, 'text_box': [160, 100, 260, 200], 'hint': {'letter_height': 100}},
               3: {'n': 3, 'kind': 'balloon', 'text_box': [165, 115, 205, 145], 'hint': {'letter_height': 20}},
               4: {'n': 4, 'kind': 'on_art', 'sign': True, 'text_box': [600, 600, 700, 700], 'hint': {'letter_height': 100}}}
        got = textmask.Pieces(ps, labels)
        pg_ = mock.Mock(project='x', ch='t01', pg='p001', raw=np.full((800, 800, 3), 255, np.uint8), H=800, W=800, s=1, by='a', _items=its, _rejected=set(), _sign_mask=None)
        pg_._pieces = (got, textmask.owners(got, list(its.values())))
        pg_.cleans.return_value, pg_.waiting.return_value = [], []
        return pg_, its

    def test_one_mask_with_the_balloon_over_it(self):
        pg_, its = self.page()
        with mock.patch.object(flow.P, 'aimask_save', side_effect=[{'id': 'm1'}, {'id': 'm2'}]) as sv:
            first = flow.sign_cleaned(pg_, its[1])
            second = flow.sign_cleaned(pg_, its[2])
            other = flow.sign_cleaned(pg_, its[4])
        m = sv.call_args_list[0][0][3]
        self.assertEqual(first['masks'], ['m1'])
        self.assertEqual(second['in_mask'], 'm1')
        self.assertEqual(pg_._sign_mask[3], 'm1')
        self.assertTrue(m[150, 100] and m[150, 200] and m[130, 185])
        self.assertFalse(m[650, 650])
        self.assertEqual(other['masks'], ['m2'])


class SignLook(unittest.TestCase):
    def test_lines_that_end_at_one_right_edge(self):
        # (yeo p001's "MA" over "HERE", turned 13.5 degrees)
        self.assertTrue(flow.right_aligned({'lines': [[1943, 682, 2148, 835], [1768, 787, 2130, 975]]}, 13.5))
        self.assertFalse(flow.right_aligned({'lines': [[100, 0, 300, 40], [80, 50, 320, 90]]}, 0))
        self.assertFalse(flow.right_aligned({'lines': [[100, 0, 300, 40]]}, 0))

    def test_a_solid_ink_has_one_tone_inside(self):
        raw = np.full((60, 60, 3), 255, np.uint8)
        raw[10:50, 10:50] = 0
        ink = np.zeros((60, 60), bool)
        ink[10:50, 10:50] = True
        self.assertTrue(flow.solid_ink(raw, ink))
        raw[20:40, 20:40] = 255
        self.assertFalse(flow.solid_ink(raw, ink))


class SignRedo(unittest.TestCase):
    """A redo of what a sign's mask holds: the whole sign or nothing, never a mask left a draft."""

    def page(self, same):
        pg = types.SimpleNamespace(project='w', ch='c', pg='p', run=mock.Mock(), _sign_mask=None)
        self.calls = []
        self.its = {4: {'n': 4, 'sign': True}, 5: {'n': 5}, 7: {'n': 7}}
        shared = {'id': 'm1', 'n': 4, 'name': 'fragment_4_1', 'covers': [4, 5, 7], 'state': 'queued'}
        pat = [mock.patch.object(flow, 'items_of', return_value=self.its), mock.patch.object(flow, 'sign_cleaned', return_value={'n': 4, 'state': 'mask_proposed', 'masks': ['m9']}),
               mock.patch.object(flow.P, 'aimask_same', return_value=same), mock.patch.object(flow.P, 'aimask_delete'),
               mock.patch.object(flow, 'clean_names', side_effect=lambda g, n: (['fragment_4_1'], []) if n == 4 else ([], [])),
               mock.patch.object(flow, 'call', side_effect=lambda g, name, a, by='': self.calls.append((name, a)))]
        for x in pat:
            x.start()
            self.addCleanup(x.stop)
        return pg, shared

    def test_the_same_mask_again_touches_nothing(self):
        pg, shared = self.page(True)
        r = flow.sign_again(pg, self.its[7], shared)
        self.assertEqual(r['state'], 'unchanged')
        self.assertEqual(self.calls, [])
        pg.run.assert_not_called()
        flow.P.aimask_delete.assert_called_once_with('w', 'c', 'p', 'm9')
        # (the others the sign's mask holds, in the same call: the same word, no second try)
        self.assertEqual(flow.sign_again(pg, self.its[5], shared)['state'], 'unchanged')
        flow.P.aimask_delete.assert_called_once()

    def test_a_new_mask_is_queued_and_the_old_clean_goes(self):
        pg, shared = self.page(False)
        r = flow.sign_again(pg, self.its[7], shared)
        self.assertEqual((r['state'], r['n'], r['masks']), ('waiting_lama', 7, ['m9']))
        self.assertEqual(self.calls, [('ai_remove', {'mask': 'm9'})])
        pg.run.assert_called_once_with('remove_clean', {'name': 'fragment_4_1'})


class Qual2Sounds(unittest.TestCase):
    def test_a_sound_by_the_guion_or_by_detect(self):
        import flow
        self.assertTrue(flow.sounding({'kind': 'balloon'}, 'sound'))
        self.assertTrue(flow.sounding({'kind': 'on_art', 'sign': True}, 'sound'))
        self.assertTrue(flow.sounding({'kind': 'on_art', 'sfx': True}, 'shout'))
        self.assertFalse(flow.sounding({'kind': 'on_art', 'sfx': True, 'sign': True}, 'shout'))

    def test_a_sound_never_without_contrast(self):
        import flow
        from unittest import mock
        with mock.patch('sfxfit.measure', lambda raw, it: None):
            st = flow.sound_contrast(None, {}, {'color': '#fdfdfd'}, (200, 200, 200), 50)
            self.assertEqual(st['stroke']['color'], '#000000')
            st = flow.sound_contrast(None, {}, {'color': '#000000'}, (20, 20, 20), 50)
            self.assertEqual(st['stroke']['color'], '#ffffff')
            self.assertNotIn('stroke', flow.sound_contrast(None, {}, {'color': '#000000'}, (240, 240, 240), 50))
        with mock.patch('sfxfit.measure', lambda raw, it: {'outlined': False}):
            self.assertEqual(flow.sound_contrast(None, {}, {'color': '#ffffff'}, (20, 20, 20), 50)['color'], '#000000', "the raw's ink letters stay dark")


class Blob(unittest.TestCase):
    """Letters an agent's colours would set as one blob are refused (hy3's black square over Hiyoku p021's «tap»)."""

    def test_an_outline_of_the_letters_tone_or_too_thick(self):
        self.assertIn('one blob', flow.blob_refusal('edit_text', {'n': 10, 'color': '#000000', 'stroke': {'size': 6, 'color': '#202020'}}))
        self.assertIn('swallows', flow.blob_refusal('letter_items', {'items': [{'n': 10, 'text': 'TAC', 'size': 40, 'color': '#ffffff', 'stroke': {'size': 12, 'color': '#000000'}}]}))
        self.assertIsNone(flow.blob_refusal('edit_text', {'n': 10, 'text': 'TAC TAC', 'size': 44, 'color': '#ffffff', 'stroke': {'size': 2, 'color': '#000000'}}))
        self.assertIsNone(flow.blob_refusal('edit_text', {'n': 10, 'color': '#000000'}))
        self.assertIsNone(flow.blob_refusal('clean_items', {'items': [10]}))


class LettersHalo(unittest.TestCase):
    """Hiyoku p010's «YET I HAVE NO MEMORY…»: black letters in a white outline on the stripes, read as a balloon, its
    room the outline's ragged light; a balloon's inside, with margin and white, is a balloon."""

    def page(self, balloon):
        g = np.full((400, 500), 170, np.uint8)
        g[:, ::4] = 60  # (the stripes on a tone)
        if balloon:
            cv2.ellipse(g, (250, 200), (200, 150), 0, 0, 360, 255, -1)
            cv2.ellipse(g, (250, 200), (200, 150), 0, 0, 360, 0, 3)
        ink = np.zeros_like(g)
        for y in (150, 190, 230, 270):
            cv2.putText(ink, 'WORDS ON', (150, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 3)
        g[cv2.dilate(ink, np.ones((11, 11), np.uint8)) > 0] = 255  # (the white outline)
        g[ink > 0] = 0
        it = {'n': 1, 'kind': 'balloon', 'text_box': [148, 126, 316, 276], 'lines': [[148, 126 + 40 * k, 316, 152 + 40 * k] for k in range(4)],
              'hint': {'letter_height': 24}}
        reg = (g >= 200).astype(np.uint8)
        n, lab = cv2.connectedComponents(reg)
        inner = lab[126:276, 148:316]
        reg = lab == np.bincount(inner[inner > 0]).argmax()  # (the light about the letters, as own_region keeps it)
        return g, reg, it

    def test_the_letters_outline_is_no_balloon(self):
        g, reg, it = self.page(False)
        self.assertTrue(flow.letters_halo(g, reg, it))

    def test_a_balloon_is_one(self):
        g, reg, it = self.page(True)
        self.assertFalse(flow.letters_halo(g, reg, it))


class OutlineBetween(unittest.TestCase):
    """The outline lines keep off each other: no more than the raw's own lines leave (Hiyoku p010, 36 px apart for 30 px letters)."""

    def test_close_raw_lines_merge_their_outlines(self):
        it = {'lines': [[0, 36 * k, 100, 36 * k + 30] for k in range(8)]}
        self.assertAlmostEqual(flow.outline_between(it, 7.5, 30, 37), 36 - 30 - 3.7, places=3)

    def test_lines_apart_keep_the_whole_outline(self):
        it = {'lines': [[0, 50 * k, 100, 50 * k + 30] for k in range(4)]}
        self.assertEqual(flow.outline_between(it, 7.5, 30, 37), 7.5)
        self.assertEqual(flow.outline_between({'lines': [[0, 0, 10, 10]]}, 7.5, 30, 37), 7.5)


class DisplayRing(unittest.TestCase):
    """A ring's display words go across their panel; a block of words in white outlines stays where the raw's lines are."""

    def test_a_title_is_display_a_block_of_words_is_not(self):
        ring = {'color': '#000000', 'stroke': {'color': '#ffffff', 'width': 7.0}}
        self.assertTrue(flow.display_ring({'text': 'A NOTE-\nBOOK OF\nDEATH!'}, ring))
        so = 'SO IN SHORT\nIHAD ORDERED\nTHEMTOCREATE\nNEW GADGETS\nAND NOW THAT\nTHEYARE COM-\nPLETE WE ARE\nPREPARINGA\nCELEBRATION\nIS THAt It?'
        self.assertFalse(flow.display_ring({'text': so}, ring))
        self.assertFalse(flow.display_ring({'text': 'INFINITE.'}, None))


class UntagWords(unittest.TestCase):
    """A known tag at the start of an agent's words comes off (bot7: «TEXTO: ¡TE LO DIJE!» lettered on Hiyoku p010)."""

    def test_a_tag_is_never_words(self):
        class PG:
            project = 'x'
        with mock.patch.object(flow.P, 'work_tags', lambda p: [{'name': 'TEXTO'}, {'name': 'GRITO'}]):
            a = {'n': 3, 'text': 'TEXTO: ¡TE LO DIJE!'}
            flow.untag_words(PG, 'edit_text', a)
            self.assertEqual(a['text'], '¡TE LO DIJE!')
            b = {'items': [{'n': 1, 'text': 'grito:  TEXTO: ¡YA!'}, {'n': 2, 'text': 'A LAS 12: VAMOS'}, {'n': 3, 'text': 'NOTA: algo'}]}
            flow.untag_words(PG, 'letter_items', b)
            self.assertEqual([r['text'] for r in b['items']], ['¡YA!', 'A LAS 12: VAMOS', 'NOTA: algo'])


class ScatteredWord(unittest.TestCase):
    """Fire Punch p017's BLAM, a letter an item across a panel: one word, one face, each letter in its raw letter's place."""
    def test_letters_near_each_other_are_one_word(self):
        boxes = {3: [1302, 1168, 1454, 1349], 4: [1156, 924, 1331, 1268], 5: [278, 1184, 329, 1345], 6: [37, 901, 207, 1440]}
        self.assertEqual(flow.scattered_words(boxes), [[3, 4, 5, 6]])
        # (a lone letter, and two far apart on the page, are no word)
        self.assertEqual(flow.scattered_words({1: [0, 0, 40, 50]}), [])
        self.assertEqual(flow.scattered_words({1: [0, 0, 40, 50], 2: [1500, 2300, 1540, 2350]}), [])

    def test_one_letter_is_a_letter_with_its_marks(self):
        self.assertTrue(flow.one_letter('B') and flow.one_letter('¡M!') and flow.one_letter('R...'))
        self.assertFalse(flow.one_letter('¡TOC!') or flow.one_letter('...') or flow.one_letter(''))

    def test_a_letter_fills_its_raw_letters_box(self):
        # (as tall as the raw's; a wide one narrowed first, to SCATTER_NARROW at most, then smaller)
        k, hs = flow.scatter_fit(100, 100, 100, 200)
        self.assertEqual(hs, flow.SCATTER_NARROW)
        self.assertLessEqual(100 * k * hs / 100, flow.SCATTER_WIDE * 100 + 1)
        self.assertGreater(100 * k, 0.9 * 200)
        k, hs = flow.scatter_fit(100, 200, 100, 200)
        self.assertEqual((round(k, 2), hs), (flow.SCATTER_FILL, 100))
        k, hs = flow.scatter_fit(400, 100, 100, 200)
        self.assertEqual(hs, flow.SCATTER_NARROW)
        self.assertLessEqual(400 * k * hs / 100, flow.SCATTER_WIDE * 100 + 1)

    def test_the_face_shaped_like_the_raws_letters(self):
        shapes = {'wide.ttf': 0.9, 'narrow.ttf': 0.35}
        real = flow.glyph_shape
        flow.glyph_shape = lambda f, ch: shapes.get(f)
        try:
            self.assertEqual(flow.scattered_face(['wide.ttf', 'narrow.ttf', 'gone.ttf'], [('B', 0.32), ('L', 0.31)]), 'narrow.ttf')
            self.assertIsNone(flow.scattered_face(['gone.ttf'], [('B', 0.32)]))
        finally:
            flow.glyph_shape = real


class FixAll(unittest.TestCase):
    """review's own fixes applied in one call: a place or a size by itself, a clean left to the agent."""

    def test_applies_place_fixes_and_leaves_the_rest(self):
        import auto
        calls, rounds = [], []
        left = [{'n': 3, 'problems': [{'kind': 'off_centre', 'fix': 'edit_text {"n":3,"dx":4,"dy":-2} (where the raw\'s letterer put them)'}]},
                {'n': 5, 'problems': [{'kind': 'leftover', 'fix': 'clean_zone {"n":5,"box":[1,2,3,4],"method":"fill"}'}]}]

        def review_tool(pg_, a, by=''):
            rounds.append(1)
            return json.dumps({'summary': 'x', 'left': left if len(rounds) == 1 else left[1:]})
        old_r, old_c = auto.review_tool, flow.call
        auto.review_tool = review_tool
        real_call = flow.call
        flow.call = lambda pg_, name, a, by='': calls.append((name, a)) or 'ok' if name != 'fix_all' else real_call(pg_, name, a, by)
        try:
            pg_ = type('P', (), {'project': 'w'})()
            orig_base = flow.base_lang
            flow.base_lang = lambda p: 'es'
            out = json.loads(flow.fix_all(pg_, {'lang': 'es'}))
        finally:
            auto.review_tool, flow.call, flow.base_lang = old_r, old_c, orig_base
        self.assertEqual(calls, [('edit_text', {'n': 3, 'dx': 4, 'dy': -2, 'lang': 'es'})])
        self.assertTrue(any('clean_zone' in x for x in out['for_you']))


class LozengeTest(unittest.TestCase):
    def test_a_tall_oval_gets_short_long_short_lines_not_a_block(self):
        # (Fire Punch c010 p026: a tall oval whose rows are all as wide set «TOGATA, / ¿POR QUÉ / ESTÁS / DESNUDA?»,
        # four lines about as wide, which read as set left)
        import flow
        words = 'TOGATA, ¿POR QUÉ ESTÁS DESNUDA?'.split()
        widths = [len(x) * 10.0 for x in words]
        got = flow.pick_lines(words, widths, 6.0, 30, 160, 400, 4, 'oval', rooms=lambda n: [150.0] * n)
        lens = [sum(len(w) * 10 for w in l.split()) for l in got]
        self.assertGreater(max(lens[1:-1] or lens), lens[0], got)
