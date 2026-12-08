"""The mask model's pieces: what's pure in textmask.py, on hand-made labels."""
import os
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

import textmask as TM


def page(rects, size=(400, 600), scores=None):
    """Pieces at those boxes [x0, y0, x1, y1]; each solid."""
    labels = np.zeros((size[1], size[0]), np.uint16)
    ps = []
    for i, b in enumerate(rects, 1):
        labels[b[1]:b[3], b[0]:b[2]] = i
        ps.append({'id': i, 'group': i, 'box': list(b), 'area': (b[2] - b[0]) * (b[3] - b[1]), 'score': (scores or {}).get(i, 0.95), 'suggested': True})
    return TM.Pieces(ps, labels)


class Labels(unittest.TestCase):
    def test_a_piece_is_told_by_its_box(self):
        got = page([(10, 10, 30, 30), (50, 10, 80, 40)])
        back = TM.labels_of((got.labels > 0).astype(np.uint8), got.pieces)
        self.assertEqual(int(back[20, 20]), 1)
        self.assertEqual(int(back[20, 60]), 2)
        self.assertEqual(int(back[100, 100]), 0)

    def test_within_reaches_as_far_as_dilate(self):
        m = np.zeros((500, 500), bool)
        m[240:260, 100:300] = True
        m[50, 400] = True
        for k in (TM.DISC_BIG, 27, 61, 131, 201):
            want = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
            # (the disc's rim only: at most 2 px off on an edge)
            rim = cv2.dilate(want.astype(np.uint8), np.ones((5, 5), np.uint8)) > cv2.erode(want.astype(np.uint8), np.ones((5, 5), np.uint8))
            self.assertFalse(((TM.within(m, k) ^ want) & ~rim).any(), k)
        self.assertFalse(TM.within(np.zeros((50, 50), bool), 61).any())

    def test_the_grown_mask_fills_what_it_closes(self):
        m = np.zeros((100, 100), bool)
        m[40:60, 40:60] = True
        m[48:52, 48:52] = False
        g = TM.grow_mask(m, 3)
        self.assertTrue(g[50, 50])
        self.assertTrue(g[38, 50])
        self.assertFalse(g[30, 50])


class Items(unittest.TestCase):
    def test_a_piece_goes_to_the_item_whose_letters_are_its_height(self):
        got = page([(90, 150, 200, 350), (100, 100, 120, 130)])
        balloon = {'n': 1, 'text_box': [95, 95, 130, 135], 'hint': {'letter_height': 30}}
        sign = {'n': 2, 'text_box': [80, 80, 210, 360], 'hint': {'letter_height': 200}}
        self.assertEqual(TM.owners(got, [sign, balloon]), {1: 2, 2: 1})

    def test_the_item_takes_its_own_and_cuts_what_runs_on(self):
        got = page([(100, 100, 140, 130), (100, 130, 140, 500)])
        it = {'n': 1, 'text_box': [95, 95, 145, 135], 'hint': {'letter_height': 30}}
        m = TM.item_mask(got, it, grow=0)
        self.assertTrue(m[110, 110])
        self.assertFalse(m[400, 110], 'art joined to the letters stays')

    def test_a_captions_icon_is_no_letter(self):
        got = page([(100, 100, 140, 130), (60, 100, 90, 130)])
        it = {'n': 1, 'text_box': [55, 95, 145, 135], 'mark': [60, 100, 90, 130], 'hint': {'letter_height': 30}}
        self.assertEqual(list(TM.meets(got, it)), [1])

    def test_a_line_the_ocr_missed_in_a_balloons_box(self):
        got = page([(100, 200, 140, 230), (100, 100, 140, 130)])
        it = {'n': 1, 'kind': 'balloon', 'text_box': [80, 80, 200, 300], 'lines': [[95, 195, 145, 235]], 'hint': {'letter_height': 30}}
        owned = TM.owners(got, [it])
        self.assertEqual(owned, {1: 1, 2: 1})
        self.assertTrue(TM.item_mask(got, it, owned, 0)[110, 110])

    def test_no_piece_no_mask(self):
        self.assertIsNone(TM.item_mask(page([(10, 10, 20, 20)]), {'n': 1, 'text_box': [300, 300, 350, 350]}))


class SolidSounds(unittest.TestCase):
    def thok(self):
        """A solid T on white: its stem (rows 100-300) held by the model's piece, its top bar (rows 60-100) missed; a long black edge beside it."""
        raw = np.full((600, 400, 3), 255, np.uint8)
        raw[60:100, 60:200] = 0
        raw[100:300, 110:150] = 0
        raw[0:600, 380:400] = 0
        return raw, page([(110, 120, 150, 300)])

    def test_a_sounds_solid_letter_is_taken_whole(self):
        raw, got = self.thok()
        it = {'n': 1, 'sfx': True, 'text_box': [105, 115, 155, 305], 'hint': {'letter_height': 190}}
        m = TM.item_mask(got, it, grow=0, raw=raw)
        self.assertTrue(m[80, 70], "the T's top bar, past the model's piece")
        self.assertFalse(m[300, 390], 'the drawing beside it')
        self.assertFalse(TM.item_mask(got, dict(it, sfx=False), grow=0, raw=raw)[80, 70], 'a dialogue line keeps its pieces')

    def test_a_mark_the_pieces_barely_touch_is_none(self):
        raw, got = self.thok()
        raw[290:600, 140:300] = 0
        it = {'n': 1, 'sfx': True, 'text_box': [105, 115, 155, 305], 'hint': {'letter_height': 190}}
        self.assertFalse(TM.solid_letters(raw, got.mask([1]), it)[500, 250], 'art the letter touches: the pieces hold little of it')


class SolidWord(unittest.TestCase):
    def word(self):
        """Three tall black letters in a white halo over hatching (Fire Punch p001's THOK); detect's box on the last only."""
        raw = np.full((500, 700, 3), 255, np.uint8)
        for x in range(0, 700, 7):
            cv2.line(raw, (x, 0), (x + 40, 500), (0, 0, 0), 1)
        for x0, y0 in ((100, 80), (200, 120), (300, 160)):
            cv2.rectangle(raw, (x0 - 8, y0 - 8), (x0 + 60 + 8, y0 + 260 + 8), (255, 255, 255), -1)
            cv2.rectangle(raw, (x0, y0), (x0 + 60, y0 + 260), (0, 0, 0), -1)
        cv2.rectangle(raw, (120, 150), (140, 250), (255, 255, 255), -1)  # (a counter)
        cv2.rectangle(raw, (640, 0), (660, 500), (0, 0, 0), -1)  # (a thick stroke of the drawing, in hatching)
        return raw, {'n': 5, 'sfx': True, 'text_box': [300, 160, 360, 420], 'hint': {'letter_height': 260}}

    def test_a_big_solid_sound_is_masked_whole_with_its_halo(self):
        raw, it = self.word()
        m = TM.solid_word(raw, it)
        self.assertIsNotNone(m)
        for x, y in ((130, 100), (230, 300), (330, 400)):
            self.assertTrue(m[y, x], f'every letter, ({x}, {y})')
        self.assertTrue(m[75, 130] and m[345, 130], 'its halo')
        self.assertFalse(m[200, 130], 'never its counter')
        self.assertFalse(m[250, 650], 'never the drawing beside it')
        self.assertFalse(m[450, 30], 'nor the hatching')

    def test_thin_lettering_is_for_the_other_paths(self):
        raw = np.full((300, 300, 3), 255, np.uint8)
        for a, b in (((30, 110), (110, 110)), ((70, 110), (70, 200)), ((130, 200), (165, 110)), ((165, 110), (200, 200)), ((220, 110), (220, 200))):
            cv2.line(raw, a, b, (0, 0, 0), 4)
        self.assertIsNone(TM.solid_word(raw, {'n': 1, 'sfx': True, 'text_box': [20, 100, 280, 210], 'hint': {'letter_height': 90}}))


class Signs(unittest.TestCase):
    def test_a_tall_line_read_into_a_balloon_is_a_signs_word(self):
        it = {'n': 1, 'kind': 'balloon', 'sure': True, 'text_box': [0, 0, 100, 200], 'box': [0, 0, 100, 200], 'text': 'AS I\nNO GOOD\nHERE',
              'lines': [[10, 10, 60, 40], [10, 50, 90, 80], [0, 90, 100, 200]], 'quads': [[], [], []]}
        word = {'n': 2, 'kind': 'on_art', 'sure': False, 'text': 'ACHAN', 'text_box': [110, 90, 300, 190], 'box': [110, 90, 300, 190], 'lines': [[110, 90, 300, 190]], 'hint': {'letter_height': 100}}
        self.assertEqual(len(TM.split_big_lines([it])), 1, 'no big word beside it: a printed headword')
        got = [x for x in TM.split_big_lines([it, word]) if x is not word]
        self.assertEqual(len(got), 2)
        self.assertEqual(got[0]['text'], 'AS I\nNO GOOD')
        self.assertEqual(got[0]['text_box'], [10, 10, 90, 80])
        self.assertTrue(got[1]['sign'])
        self.assertEqual(got[1]['text'], 'HERE')
        self.assertEqual(got[1]['text_box'], [0.0, 90.0, 100.0, 200.0])

    def test_a_printed_pages_headword_on_the_art_stays_in_its_item(self):
        it = {'n': 1, 'kind': 'on_art', 'text_box': [0, 0, 100, 200], 'box': [0, 0, 100, 200], 'text': 'x\ny\nDEATH',
              'lines': [[10, 10, 60, 40], [10, 50, 90, 80], [0, 90, 100, 200]], 'quads': [[], [], []]}
        self.assertEqual(TM.split_big_lines([it]), [it])

    def test_a_big_word_counts_only_beside_a_big_word_found(self):
        got = page([(260, 300, 340, 400), (10, 10, 40, 30)])
        small = {'n': 1, 'sure': True, 'kind': 'balloon', 'text_box': [5, 5, 45, 35], 'lines': [[5, 5, 45, 35]], 'hint': {'letter_height': 30}, 'box': [5, 5, 45, 35]}
        self.assertEqual(TM.big_words(got, [small]), [], 'alone: a drawn effect, the gun beside it')
        word = {'n': 2, 'sure': False, 'sfx': True, 'kind': 'on_art', 'text': 'HERE', 'text_box': [100, 300, 195, 400], 'lines': [[100, 300, 195, 400]], 'hint': {'letter_height': 100}, 'box': [100, 300, 195, 400]}
        self.assertEqual(TM.big_words(got, [small, word]), [[260, 300, 340, 400]])

    def balloon(self, x, y):
        return {'kind': 'balloon', 'sure': True, 'text_box': [x, y, x + 40, y + 20], 'box': [x - 10, y - 10, x + 50, y + 30], 'lines': [[x, y, x + 40, y + 20]], 'text': 'HI',
                'hint': {'letter_height': 20}, 'balloon_box': [x - 10, y - 10, x + 50, y + 30]}

    def test_a_part_read_of_a_word_the_model_is_sure_of_is_the_word(self):
        # (Fire Punch p001: "THOK" huge on the art, read as an unsure "K"; the model's group holds "THO" and "K", sure)
        got = page([(100, 300, 200, 420), (210, 300, 300, 420), (10, 10, 50, 30)], scores={1: 0.91, 2: 0.89})
        got.pieces[1]['group'] = 1
        k = {'kind': 'on_art', 'sure': False, 'sfx': True, 'text': 'K', 'text_box': [240, 320, 290, 410], 'box': [240, 320, 290, 410], 'lines': [[240, 320, 290, 410]],
             'quads': [[240, 320, 290, 320, 290, 410, 240, 410]], 'hint': {'angle': 45.0, 'letter_height': 90, 'color': '#000000'}}
        out = TM.sure_letters([self.balloon(10, 10), k], got)
        self.assertIs(out[0]['sure'], True)
        w = out[1]
        self.assertIs(w['sure'], True)
        self.assertTrue(w['sfx'])
        self.assertEqual(w['text'], '[?]', 'a part read: the word unread')
        self.assertEqual(w['text_box'], [100.0, 300.0, 300.0, 420.0])
        self.assertEqual(w['read_box'], [240.0, 320.0, 290.0, 410.0], 'its number kept by the reading')
        self.assertNotIn('angle', w['hint'])

    def test_a_word_read_whole_never_grows_into_the_drawing(self):
        # (Hiyoku p012: WOOOSH read whole, the model's one piece also over the big drawn ズワ beside it: grown to both, it went as drawing)
        from unittest import mock
        got = page([(60, 200, 320, 420), (10, 10, 50, 30)], scores={1: 0.89})
        w = {'kind': 'on_art', 'sure': False, 'sfx': True, 'text': 'WOOOSH', 'text_box': [200, 300, 300, 340], 'box': [200, 300, 300, 340], 'lines': [[200, 300, 300, 340]],
             'quads': [[200, 300, 300, 300, 300, 340, 200, 340]], 'hint': {'letter_height': 40}}
        gray = np.full((500, 400), 255, np.uint8)
        with mock.patch.object(TM, 'drawn', return_value=True):
            out = TM.sure_letters([self.balloon(10, 10), dict(w)], got, None, gray)
            kept = TM.letters_only(out, got, gray)
        self.assertEqual((out[1]['text'], out[1]['text_box'], out[1]['sure']), ('WOOOSH', [200, 300, 300, 340], True), 'its reading and its box')
        self.assertEqual(len(kept), 2, 'and it stays an item')
        with mock.patch.object(TM, 'drawn', return_value=False):
            self.assertEqual(TM.sure_letters([self.balloon(10, 10), dict(w)], got, None, gray)[1]['text'], '[?]', 'letters around it: the word grows as before')

    def test_two_parts_read_of_one_word_are_one_item(self):
        # (qual6: Fire Punch p019's VROOOM read twice, both grown to the word: lettered twice)
        got = page([(100, 300, 200, 420), (210, 300, 300, 420), (10, 10, 50, 30)], scores={1: 0.91, 2: 0.89})
        got.pieces[1]['group'] = 1
        part = lambda x0, x1, t: {'kind': 'on_art', 'sure': False, 'sfx': True, 'text': t, 'text_box': [x0, 320, x1, 410], 'box': [x0, 320, x1, 410],
                                  'lines': [[x0, 320, x1, 410]], 'quads': [[x0, 320, x1, 320, x1, 410, x0, 410]], 'hint': {'letter_height': 90}}
        out = TM.sure_letters([self.balloon(10, 10), part(105, 295, 'VRO'), part(240, 290, 'K')], got)
        self.assertEqual([x['text_box'] for x in out[1:]], [[100.0, 300.0, 300.0, 420.0]])

    def test_a_doubtful_balloon_in_the_panels_white_is_on_the_art(self):
        # (p002's "AAAAAH! OWWWWW!": a column of letters, the layout model's balloon the panel's white, no balloon of its own)
        got = page([(300, 100 + 50 * i, 340, 140 + 50 * i) for i in range(6)] + [(10, 10, 50, 30)])
        it = {'kind': 'balloon', 'sure': False, 'text': 'AAAAAH!', 'text_box': [300, 100, 340, 390], 'box': [250, 0, 400, 590], 'lines': [[300, 100, 340, 390]],
              'hint': {'letter_height': 18}, 'panel': '1'}
        out = TM.sure_letters([self.balloon(10, 10), dict(it)], got, {'1': [0, 0, 400, 600]})
        self.assertIs(out[1]['sure'], True)
        self.assertEqual(out[1]['kind'], 'on_art')
        self.assertEqual(out[1]['box'], [300.0, 100.0, 340.0, 390.0], "its letters' box, not the panel's white")
        self.assertEqual(out[1]['ladder'], ['erase'], "no balloon's fill: the panel's white held the face beside it")
        self.assertEqual(out[1]['text'], 'AAAAAH!', 'read whole: its reading kept')
        self.assertTrue(out[1]['sfx'], "the model's letters twice the page's: a sound")
        inside = TM.sure_letters([self.balloon(10, 10), dict(it, balloon_box=[260, 50, 380, 450])], got, {'1': [0, 0, 400, 600]})
        self.assertEqual(inside[1]['kind'], 'balloon', 'a balloon of its own stays one')

    def test_a_doubtful_item_the_model_doubts_stays_a_proposal(self):
        got = page([(100, 300, 200, 420), (10, 10, 50, 30)], scores={1: 0.7})
        it = {'kind': 'on_art', 'sure': False, 'text': 'EBBB', 'text_box': [100, 300, 200, 420], 'box': [100, 300, 200, 420], 'lines': [[100, 300, 200, 420]]}
        self.assertIs(TM.sure_letters([self.balloon(10, 10), it], got)[1], it)
        self.assertIs(TM.sure_letters([self.balloon(10, 10), it], page([(10, 10, 50, 30)]))[1], it, 'no piece there')
        self.assertIs(TM.sure_letters([it], None)[0], it, 'no model')

    def test_ink_the_model_missed_beside_the_word(self):
        raw = np.full((300, 600), 255, np.uint8)
        m = np.zeros(raw.shape, bool)
        m[100:150, 200:250] = True
        raw[100:150, 200:250] = 0
        raw[100:150, 140:180] = 0  # (a letter it missed)
        raw[260:270, 10:590] = 0   # (a long line)
        raw[200:240, 500:540] = 0  # (a mark far off)
        got = TM.ink_near(raw, m, 50)
        self.assertTrue(got[120, 150])
        self.assertFalse(got[265, 300])
        self.assertFalse(got[220, 520])


class TheClean(unittest.TestCase):
    def test_letters_left_are_those_on_the_items_own_pieces(self):
        rawg = page([(100, 100, 140, 130), (300, 300, 340, 330)])
        owned = {1: 1, 2: 2}
        on_clean = page([(100, 100, 120, 130), (10, 500, 60, 560)])
        it = {'n': 1, 'text_box': [95, 95, 145, 135]}
        m = TM.left_on_clean(rawg, on_clean, it, owned)
        self.assertTrue(m[110, 110])
        self.assertFalse(m[510, 20], 'art the model marks anywhere is none of its letters')
        self.assertIsNone(TM.left_on_clean(rawg, on_clean, {'n': 2, 'text_box': [295, 295, 345, 335]}, owned))

    def test_an_item_with_most_of_its_letters_there_isnt_left(self):
        rawg = page([(100, 100, 140, 130)])
        self.assertIsNone(TM.left_on_clean(rawg, page([(100, 100, 140, 130)]), {'n': 1, 'text_box': [95, 95, 145, 135]}, {1: 1}))


class Kept(unittest.TestCase):
    def test_kept_by_the_raws_mtime(self):
        with tempfile.TemporaryDirectory() as d:
            raw = os.path.join(d, 'p.png')
            cv2.imwrite(raw, np.zeros((600, 400, 3), np.uint8))
            got = page([(10, 10, 30, 30)])
            TM.save(d, 'c1', 'p1', raw, got)
            back = TM.load(d, 'c1', 'p1', raw)
            self.assertEqual(back.pieces, got.pieces)
            self.assertTrue((back.labels == got.labels).all())
            os.utime(raw, (1, 1))
            self.assertIsNone(TM.load(d, 'c1', 'p1', raw))

    def test_no_model_no_run(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(TM, 'available', return_value=False):
            raw = os.path.join(d, 'p.png')
            cv2.imwrite(raw, np.zeros((60, 40, 3), np.uint8))
            self.assertIsNone(TM.of_page(d, 'c1', 'p1', raw))


class LeftUnheld(unittest.TestCase):
    """Letters no item holds, still on the clean."""

    def pieces(self, boxes, score=0.9):
        labels = np.zeros((300, 600), np.uint16)
        ps = []
        for i, b in enumerate(boxes, 1):
            labels[b[1]:b[3], b[0]:b[2]] = i
            ps.append({'id': i, 'group': 1, 'box': b, 'area': (b[2] - b[0]) * (b[3] - b[1]), 'score': score, 'suggested': True})
        return TM.Pieces(ps, labels)

    def page(self, boxes):
        """The raw, marks in black on white, each of `boxes`."""
        img = np.full((300, 600, 3), 255, np.uint8)
        for b in boxes:
            cv2.rectangle(img, (b[0], b[1]), (b[2] - 1, b[3] - 1), (0, 0, 0), -1)
        return img

    def row(self, y=50, h=30, n=7):
        return [[20 + 30 * i, y, 42 + 30 * i, y + h] for i in range(n)]

    WORD = [[16, 46, 226, 84]]  # (the model's piece: the whole word, as on c6 p019's "WITH THE")

    def test_a_row_of_letters_nobody_holds(self):
        got = TM.left_unheld(self.pieces(self.WORD), self.pieces(self.WORD), [], {}, 30, self.page(self.row()))
        self.assertEqual(got, [[20, 50, 222, 80]])

    def test_held_by_an_item_rejected_or_taken_out(self):
        raw, img = self.pieces(self.WORD), self.page(self.row())
        self.assertEqual(TM.left_unheld(raw, self.pieces(self.WORD), [], {1: 1}, 30, img), [])
        self.assertEqual(TM.left_unheld(raw, self.pieces(self.WORD), [{'text_box': [10, 40, 240, 90]}], {}, 30, img), [])
        self.assertEqual(TM.left_unheld(raw, self.pieces([]), [], {}, 30, img), [])

    def test_marks_of_all_heights_are_the_drawing(self):
        # (hair's lights: c6 p010, yeo p020)
        hair = [[20, 50, 40, 80], [50, 40, 70, 90], [80, 60, 100, 75], [110, 45, 130, 95]]
        word = [[16, 36, 134, 100]]
        self.assertEqual(TM.left_unheld(self.pieces(word), self.pieces(word), [], {}, 45, self.page(hair)), [])

    def test_two_marks_or_doubted_ones_are_none(self):
        self.assertEqual(TM.left_unheld(self.pieces(self.WORD), self.pieces(self.WORD), [], {}, 30, self.page(self.row(n=2))), [])
        self.assertEqual(TM.left_unheld(self.pieces(self.WORD), self.pieces(self.WORD, 0.7), [], {}, 30, self.page(self.row())), [])


class LeftStoppedShort(unittest.TestCase):
    def pieces(self, boxes):
        labels = np.zeros((100, 300), np.uint16)
        ps = []
        for i, b in enumerate(boxes, 1):
            labels[b[1]:b[3], b[0]:b[2]] = i
            ps.append({'id': i, 'group': 1, 'box': b, 'area': (b[2] - b[0]) * (b[3] - b[1]), 'score': 0.9, 'suggested': True})
        return TM.Pieces(ps, labels)

    def test_most_there_and_one_piece_gone(self):
        # (c6 p018's "......EH?": its dots taken, its word left)
        word, dots = [50, 10, 150, 60], [10, 40, 40, 60]
        it = {'n': 1, 'text_box': [5, 5, 160, 65], 'lines': [[5, 5, 160, 65]]}
        raw = self.pieces([word, dots])
        got = TM.left_on_clean(raw, self.pieces([word]), it, {1: 1, 2: 1})
        self.assertIsNotNone(got)
        self.assertTrue(got[20, 60])

    def test_most_there_and_none_gone_is_no_clean_at_all(self):
        word, dots = [50, 10, 150, 60], [10, 40, 40, 60]
        it = {'n': 1, 'text_box': [5, 5, 160, 65], 'lines': [[5, 5, 160, 65]]}
        self.assertIsNone(TM.left_on_clean(self.pieces([word, dots]), self.pieces([word, dots]), it, {1: 1, 2: 1}))


if __name__ == '__main__':
    unittest.main()
