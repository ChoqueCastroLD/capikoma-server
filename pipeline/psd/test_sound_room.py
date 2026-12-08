"""A sound kept where the raw's letters were, its height, its letters apart, its contrast on the clean, and a mask Manga LaMa fills flat (qual4)."""
import unittest
from unittest import mock

import cv2
import numpy as np

import flow
import page
import review
import sfxfit
import textmask


def eye(g, x, y, r=30):
    """A drawn eye: rings of line art."""
    cv2.circle(g, (x, y), r, 0, 3)
    cv2.circle(g, (x, y), r // 3, 0, -1)
    cv2.line(g, (x - 2 * r, y - r), (x + 2 * r, y - r), 0, 3)


class Drawing(unittest.TestCase):
    def test_line_art_is_drawing_a_flat_or_screened_ground_is_not(self):
        g = np.full((300, 600), 230, np.uint8)
        g[:, 300:] = 0  # (a black mass of hair)
        g[::4, 150:300] = 170  # (a screentone's rows)
        eye(g, 80, 150)
        d = flow.drawing(g)
        self.assertTrue(d[150, 80 - 30 - 1:80 - 30 + 2].any(), 'the eye')
        self.assertFalse(d[50:100, 160:290].any(), 'the screentone')
        self.assertFalse(d[50:250, 320:590].any(), 'the hair')

    def test_the_room_is_the_letters_and_a_margin_of_empty_ground(self):
        ink = np.zeros((300, 600), bool)
        for x in (100, 200, 300):
            ink[100:200, x:x + 60] = True
        art = np.zeros_like(ink)
        art[:, 420:] = True  # (a face to the right)
        core = flow.sound_core(ink, 100, art)
        self.assertTrue(core[150, 170], 'between the letters')
        self.assertTrue(core[150, 380], 'a margin past them')
        self.assertFalse(core[150, 430], 'never the face')
        self.assertFalse(core[150, 40], 'not far from them')

    def test_what_the_clean_took(self):
        raw = np.full((100, 200), 128, np.uint8)
        clean = raw.copy()
        raw[40:60, 50:150] = 255  # (white letters the measure of fills misses)
        got = flow.took(raw, clean, [40, 30, 160, 70])
        self.assertTrue(got[50, 100])
        self.assertFalse(flow.took(raw, clean, [0, 0, 40, 30]).any())


class Height(unittest.TestCase):
    def test_a_words_letters_median_not_its_big_first(self):
        # (Fire Punch p010's "SWF": an S of 115 over a W of 104 and an F of 87; a dot no letter)
        m = np.zeros((200, 400), np.uint8)
        m[10:125, 10:80] = 1
        m[20:124, 100:170] = 1
        m[37:124, 190:250] = 1
        m[110:124, 270:284] = 1
        self.assertEqual(sfxfit.letters_height(m), 104)


class Contrast(unittest.TestCase):
    def test_unread_where_the_ground_is_as_light_as_the_letters(self):
        light = np.full((10, 10), 235.0)
        self.assertEqual(flow.unread({'color': '#ffffff'}, light), 1.0)
        self.assertEqual(flow.unread({'color': '#ffffff', 'stroke': {'size': 3, 'color': '#000000'}}, light), 0.0)
        self.assertEqual(flow.unread({'color': '#000000'}, light), 0.0)
        half = np.concatenate([np.full(50, 10.0), np.full(50, 240.0)])
        self.assertEqual(flow.unread({'color': '#000000'}, half), 0.5)

    def test_judged_on_the_clean_too(self):
        # (Haiku's white ¡MUAC!: dark hair on the raw, the clean made it light)
        with mock.patch('sfxfit.measure', lambda raw, it: {'outlined': True}):
            st = flow.sound_contrast(None, {}, {'color': '#ffffff', 'stroke': {'size': 3, 'color': '#ffffff'}}, (20, 20, 20), 50, np.full((20, 20), 230))
            self.assertEqual(st['stroke']['color'], '#000000')
            st = flow.sound_contrast(None, {}, {'color': '#ffffff', 'stroke': {'size': 3, 'color': '#ffffff'}}, (20, 20, 20), 50, np.full((20, 20), 20))
            self.assertEqual(st['stroke']['color'], '#ffffff', 'reads on the dark clean')
            st = flow.sound_contrast(None, {}, {'color': '#000000'}, (240, 240, 240), 50, np.full((20, 20), 5))
            self.assertEqual(st['stroke']['color'], '#ffffff', 'black letters on hair the clean left black')


def pieces(boxes, shape=(2500, 1800)):
    labels = np.zeros(shape, np.uint16)
    out = []
    for i, (b, score) in enumerate(boxes, 1):
        labels[b[1]:b[3], b[0]:b[2]] = i
        out.append({'id': i, 'group': i, 'box': list(b), 'area': (b[2] - b[0]) * (b[3] - b[1]), 'score': score, 'suggested': True})
    return textmask.Pieces(out, labels)


class MissedSounds(unittest.TestCase):
    def setUp(self):
        line = lambda y: {'kind': 'balloon', 'sure': True, 'text_box': [100, y, 300, y + 30], 'lines': [[100, y, 300, y + 30]], 'text': 'HI'}
        self.items = [line(100), line(200), {'kind': 'on_art', 'sure': True, 'sfx': True, 'text_box': [700, 900, 1000, 1450],
                                             'lines': [[700, 900, 1000, 1450]], 'text': 'R\nR', 'hint': {'letter_height': 250}}]

    def test_a_big_letter_no_item_holds_is_a_sound(self):
        # (Fire Punch p018: two big "R" of the growl never read)
        got = pieces([((1292, 1385, 1565, 1757), 0.95), ((387, 1880, 769, 2411), 0.95), ((710, 920, 860, 1140), 0.96)])
        out = textmask.missed_sounds(self.items, got)
        new = out[len(self.items):]
        self.assertEqual(sorted(it['text_box'][0] for it in new), [387, 1292])
        self.assertTrue(all(it['sfx'] and it['sure'] and it['text'] == textmask.UNREAD for it in new))

    def test_a_letter_in_two_pieces_is_one(self):
        # (p017's "M" of "BLAM", its two strokes 29 px apart; its "A" 57 px away stays its own)
        got = pieces([((1302, 1229, 1371, 1349), 0.95), ((1400, 1168, 1454, 1326), 0.95), ((1156, 924, 1245, 1268), 0.95)])
        new = textmask.missed_sounds(self.items, got)[len(self.items):]
        self.assertEqual(sorted(it['text_box'] for it in new), [[1156.0, 924.0, 1245.0, 1268.0], [1302.0, 1168.0, 1454.0, 1349.0]])

    def test_none_without_a_big_sound_on_the_page(self):
        got = pieces([((1292, 1385, 1565, 1757), 0.95)])
        self.assertEqual(len(textmask.missed_sounds(self.items[:2], got)), 2)
        self.assertEqual(len(textmask.missed_sounds(self.items, pieces([((1292, 1385, 1565, 1757), 0.5)]))), 3, 'not sure of it')


class Climbs(unittest.TestCase):
    def test_a_word_up_a_slope_not_a_big_letter_in_parts(self):
        # (qual6: p019's VROOOM, 55 px letters up a 305 px box, was set at the box's 222)
        m = np.zeros((320, 240), np.uint8)
        for i in range(6):
            cv2.rectangle(m, (10 + 36 * i, 260 - 48 * i), (40 + 36 * i, 310 - 48 * i), 1, -1)
        self.assertTrue(flow.climbs(m, 50))
        r = np.zeros((380, 280), np.uint8)
        cv2.rectangle(r, (20, 20), (120, 360), 1, -1)  # a big R read as its stem, its bowl and its leg
        cv2.rectangle(r, (130, 20), (260, 150), 1, -1)
        cv2.rectangle(r, (150, 200), (260, 360), 1, -1)
        for x in range(0, 280, 12):  # hatching beside it
            cv2.line(r, (x, 0), (x + 4, 100), 1, 1)
        self.assertFalse(flow.climbs(r, 140))


class ArtNoLetter(unittest.TestCase):
    """A big piece the model is sure of is no letter by that alone (qual6: p018's hair, a white "V" between black strands, lettered as a "B")."""
    def setUp(self):
        g = np.full((600, 800), 255, np.uint8)
        g[100:220, 100:160] = 0  # a black letter
        for x in range(150, 400, 12):  # hatching it touches
            cv2.line(g, (x, 230), (x + 40, 330), 0, 2)
        g[100:400, 400:700] = 0  # hair, a white gap down into it from the white above
        cv2.fillPoly(g, [np.array([[480, 100], [620, 100], [550, 260]])], 255)
        self.g = g
        labels = np.zeros(g.shape, np.uint16)
        labels[100:220, 100:160] = 1
        labels[95:265, 470:630] = 2
        self.got = textmask.Pieces([{'id': 1, 'group': 1, 'box': [100, 100, 160, 220], 'area': 7200, 'score': 0.95, 'suggested': True},
                                    {'id': 2, 'group': 2, 'box': [470, 95, 630, 265], 'area': 27200, 'score': 0.9, 'suggested': True}], labels)

    def test_a_solid_letter_is_one_the_drawings_white_is_not(self):
        self.assertFalse(textmask.drawn(self.got, self.got.by_id[1], self.g), 'black, on white, hatching touching it')
        self.assertTrue(textmask.drawn(self.got, self.got.by_id[2], self.g), 'its white goes on into the page\'s')

    def test_an_item_of_such_pieces_alone_is_dropped(self):
        line = {'kind': 'balloon', 'sure': True, 'text_box': [100, 500, 200, 520], 'lines': [[100, 500 + 25 * i, 200, 520 + 25 * i] for i in range(4)], 'text': 'HI'}
        letter = textmask.sign_item({}, [100, 100, 160, 220], [], '')
        hair = textmask.sign_item({}, [470, 95, 630, 265], [], '')
        read = textmask.sign_item({}, [470, 95, 630, 265], [], 'V')
        self.assertEqual(textmask.letters_only([line, letter, hair, read], self.got, self.g), [line, letter, read])


class Scattered(unittest.TestCase):
    def page_with(self, boxes):
        got = pieces([(b, 0.95) for b in boxes])
        pg_ = mock.Mock()
        pg_._pieces = (got, {i: 7 for i in got.by_id})
        return pg_

    def test_two_letters_apart_one_text_each(self):
        # (p018's item 7: an "R" in one panel, the next across and down in the other)
        pg_ = self.page_with([(698, 926, 861, 1146), (821, 1159, 1033, 1443)])
        got = flow.scattered(pg_, {'n': 7, 'text_box': [682, 905, 1065, 1453]}, 'R R')
        self.assertEqual([w for _, w in got], ['R', 'R'])
        self.assertEqual(got[1][0]['text_box'], [821.0, 1159.0, 1033.0, 1443.0])
        self.assertEqual([w for _, w in flow.scattered(pg_, {'n': 7, 'text_box': [682, 905, 1065, 1453]}, 'R')], ['R', 'R'], 'one short word for each')
        self.assertIsNone(flow.scattered(pg_, {'n': 7, 'text_box': [682, 905, 1065, 1453]}, 'GRR'), 'a word for two places')

    def test_a_word_or_a_column_is_one_text(self):
        row = self.page_with([(100, 100, 160, 200), (180, 105, 240, 205), (260, 110, 320, 210)])
        self.assertIsNone(flow.scattered(row, {'n': 7, 'text_box': [100, 100, 320, 210]}, 'A B C'))
        col = self.page_with([(100, 100, 160, 200), (105, 220, 165, 320)])
        self.assertIsNone(flow.scattered(col, {'n': 7, 'text_box': [100, 100, 165, 320]}, 'H A'))


class FlatPatch(unittest.TestCase):
    def test_a_box_painted_over_letters_runs_far_deeper_than_their_strokes(self):
        # (Opus's p001: boxes over "THOK", 113 px deep where its strokes are 30)
        letters = np.zeros((400, 500), bool)
        for x in (50, 200, 350):
            letters[50:350, x:x + 60] = True
        painted = np.zeros_like(letters)
        painted[30:370, 30:430] = True
        self.assertAlmostEqual(page.hole_depth(letters), 30, delta=2)
        self.assertTrue(page.too_deep(page.hole_depth(painted), page.hole_depth(letters)))
        grown = cv2.dilate(letters.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        self.assertFalse(page.too_deep(page.hole_depth(grown), page.hole_depth(letters)), 'the letters a little grown')


class RanOnce(unittest.TestCase):
    """review's blur on a big mask Manga LaMa ran in one pass: its fix queues that mask again (page.lama_again's three passes)."""

    def ran(self, masks, cleaned):
        with mock.patch.object(page, 'load_aimasks', lambda *a: {'masks': masks}):
            return review.ran_once({'page': ('w', 'c', 'p')}, {'n': 5, 'cleaned': cleaned})

    def test_the_last_mask_run_once_is_named_a_small_one_or_one_run_in_passes_not(self):
        thok = {'state': 'queued', 'name': 'fragment_5_1', 'px': 110000, 'at': 3}
        old = {'state': 'queued', 'name': 'fragment_5_2', 'px': 30000, 'at': 1}
        self.assertEqual(self.ran({'m11': thok, 'm9': old}, ['fragment_5_1']), 'm11')
        self.assertIsNone(self.ran({'m11': dict(thok, px=3000)}, ['fragment_5_1']), 'small: one pass is enough')
        self.assertIsNone(self.ran({'m11': dict(thok, again='done')}, ['fragment_5_1']))
        self.assertIsNone(self.ran({'m11': dict(thok, land=True)}, ['fragment_5_1']), 'a see-through ground\'s')
        # (its passes made fragment_5_2 and 5_3 and took 5_1 away: an older mask once named 5_2 is not the one that ran)
        done = dict(thok, again='done', passes=['fragment_5_1', 'fragment_5_2', 'fragment_5_3'])
        self.assertIsNone(self.ran({'m11': done, 'm9': old}, ['fragment_5_2', 'fragment_5_3']))
        self.assertIsNone(self.ran({'m11': thok}, ['fragment_4_1']), 'none of the item\'s')


class ReviewSoundPlace(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((400, 800, 3), 200, np.uint8)
        for x in (100, 170, 240):
            cv2.rectangle(self.raw, (x, 100), (x + 55, 180), (10, 10, 10), -1)  # (the raw's word, three letters)
        g = np.full((400, 800), 200, np.uint8)
        eye(g, 500, 140)
        self.clean = cv2.merge([g] * 3)
        self.it = {'n': 5, 'kind': 'on_art', 'sfx': True, 'text_box': [100, 100, 300, 180]}

    def place(self, x0, x1, style, others=()):
        tm = np.zeros((400, 800), bool)
        tm[100:180, x0:x1] = True
        with mock.patch('sfxfit.measure', lambda raw, it: {'stroke': {'h': 80}, 'letters_h': 80}), \
                mock.patch('sfxfit.letters_mask', lambda raw, box: ((cv2.cvtColor(raw[100:180, 100:300], cv2.COLOR_BGR2GRAY) < 100).astype(np.uint8), (100, 100), False)):
            return review.sound_place(self.raw, self.clean, tm, self.it, {'style': style}, (0, 0), [x0, 100, x1, 180], others)

    def test_over_the_next_balloon_covers_art_whatever_room_it_has(self):
        # (FP p005's ¡POM! over the "...BUENO." balloon beside it, a white the clean left empty)
        balloon = {'n': 6, 'kind': 'balloon', 'text_box': [330, 110, 400, 170], 'balloon_box': [310, 90, 420, 190]}
        got = self.place(100, 360, {'color': '#000000'}, [self.it, balloon])
        self.assertEqual([p['kind'] for p in got], ['covers_art'])
        self.assertIn("another text's balloon", got[0]['measure'])
        self.assertEqual(self.place(100, 300, {'color': '#000000'}, [self.it, balloon]), [], 'on its own letters: nothing')

    def test_on_the_raws_letters_nothing(self):
        self.assertEqual(self.place(100, 300, {'color': '#000000'}), [])

    def test_across_the_eye_covers_art(self):
        got = self.place(100, 600, {'color': '#000000'})
        self.assertEqual([p['kind'] for p in got], ['covers_art'])

    def test_white_on_the_light_clean_has_no_contrast(self):
        got = self.place(100, 300, {'color': '#f0f0f0'})
        self.assertEqual([p['kind'] for p in got], ['contrast'])
        self.assertIn('#000000', got[0]['fix'])


if __name__ == '__main__':
    unittest.main()
