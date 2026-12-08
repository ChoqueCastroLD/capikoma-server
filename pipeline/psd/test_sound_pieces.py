"""A sound drawn in pieces across the art, a column shout, a title's colon (Fire Punch c001, the owner's approved pages)."""
import unittest

import cv2
import numpy as np

import page as P


class SplitSound(unittest.TestCase):
    BLAM = [[0, 903, 207, 1446], [272, 1177, 405, 1411], [1096, 900, 1387, 1357], [1299, 1038, 1468, 1354]]

    def test_one_letter_a_piece(self):
        got = P.split_sound('BLAM', '¡PLAM!', self.BLAM)
        self.assertEqual([t for _, t in got], ['¡P', 'L', 'AM!'], 'A and M overlap: one piece')

    def test_fewer_letters_leave_the_smallest_empty(self):
        got = P.split_sound('THADUMP', '¡PUM!', [[671, 86, 907, 370], [936, 646, 1056, 821], [338, 1119, 633, 1518], [863, 1411, 1059, 1686]])
        self.assertEqual([t for _, t in got], ['¡P', 'U', 'M!'])
        self.assertNotIn([936, 646, 1056, 821], [b for b, _ in got], "the A's small piece left empty")

    def test_a_short_word_for_two_pieces_goes_whole_on_the_bigger(self):
        """p056: THUMP's TH / UMP as ¡TOC!, the owner's on the UMP alone; cut in two it read «TO / TOC»."""
        got = P.split_sound('THUMP', '¡TOC!', [[100, 100, 150, 150, 2], [300, 90, 400, 160, 3]])
        self.assertEqual(got, [([300, 90, 400, 160], '¡TOC!')])

    def test_read_down_when_spread_down(self):
        got = P.split_sound('THADUMP', '¡BA-DUM!', [[338, 1119, 633, 1518], [671, 86, 907, 370], [863, 1411, 1059, 1686], [936, 646, 1056, 821]])
        self.assertEqual([t for _, t in got], ['¡B', 'A', 'DU', 'M!'])

    def test_letters_close_together_are_one_word(self):
        self.assertIsNone(P.split_sound('SNAP', '¡CRAC!', [[0, 0, 40, 60], [44, 0, 84, 60], [88, 0, 128, 60]]))


class JoinPieces(unittest.TestCase):
    def test_short_sounds_near_each_other_join(self):
        bs = [{'role': 'sound', 'kind': 'free', 'box': [671, 86, 907, 370], 'source': 'TH', 'lines': [[1, 2, 3, 4]]},
              {'role': 'sound', 'kind': 'free', 'box': [936, 646, 1056, 821], 'source': 'A'},
              {'role': 'narration', 'kind': 'narration', 'box': [122, 828, 459, 1000], 'source': 'SHE'},
              {'role': 'sound', 'kind': 'free', 'box': [338, 1119, 633, 1518], 'source': 'DU'}]
        got = P.join_sound_pieces(bs)
        self.assertEqual([b['source'] for b in got], ['THADU', 'SHE'])
        bs[0]['es'], bs[1]['es'], bs[3]['es'] = '¡BA', '-', 'DUM!'
        P.refresh_joined(got)
        self.assertEqual(got[0]['es'], '¡BA-DUM!', 'the pieces translated after the join')

    def test_a_sound_read_again_beside_itself_goes(self):
        bs = [{'role': 'sound', 'kind': 'free', 'box': [833, 2249, 1070, 2411], 'source': 'CRUNCH', 'lines': [[1, 2, 3, 4]]},
              {'role': 'sound', 'kind': 'sound_in_bubble', 'box': [709, 2083, 821, 2265], 'source': 'CRUNCH'},
              {'role': 'sound', 'kind': 'free', 'box': [230, 863, 399, 1095], 'source': 'CRUNCH'}]
        self.assertEqual(len(P.join_sound_pieces(bs)), 2, 'the far one is another sound')


class Strokes(unittest.TestCase):
    def test_thick_letters_not_the_drawing(self):
        ink = np.zeros((400, 800), np.uint8)
        cv2.rectangle(ink, (20, 20), (90, 380), 1, -1)    # a thick letter
        cv2.rectangle(ink, (600, 20), (670, 380), 1, -1)  # another
        cv2.line(ink, (150, 50), (500, 350), 1, 3)        # the drawing's line
        m, pcs = P.sound_strokes(ink)
        self.assertEqual(len(pcs), 2)
        self.assertEqual(int(m[200, 325]), 0, 'the thin line stays')

    def test_thin_letters_are_left_alone(self):
        ink = np.zeros((200, 200), np.uint8)
        cv2.line(ink, (10, 10), (190, 190), 1, 2)
        self.assertEqual(P.sound_strokes(ink), (None, None))


class Column(unittest.TestCase):
    def test_a_column_stays_a_column(self):
        self.assertEqual(P.column_text({'box': [1563, 202, 1611, 385], 'source': 'AAH!', 'role': 'shout'}, '¡AAH!'), '¡\nA\nA\nH\n!')

    def test_columns_side_by_side(self):
        b = {'box': [1133, 318, 1288, 585], 'source': 'GUUH!\nOOOH!', 'role': 'dialogue',
             'read_lines': [[1243, 318, 1288, 531], [1133, 384, 1179, 585]]}
        self.assertEqual(P.columns_of(b, '¡GUUH!\n¡OOOH!'), [([1243, 318, 1288, 531], '¡GUUH!'), ([1133, 384, 1179, 585], '¡OOOH!')])

    def test_a_narrow_balloon_of_lines_is_no_column(self):
        b = {'box': [1282, 300, 1368, 402], 'source': 'YOU\nEAT,\nLUNA.', 'role': 'dialogue',
             'read_lines': [[1296, 300, 1358, 333], [1294, 333, 1358, 369], [1282, 364, 1368, 402]]}
        self.assertIsNone(P.columns_of(b, 'COME\nTÚ,\nLUNA.'))

    def test_a_balloon_is_no_column(self):
        self.assertIsNone(P.column_text({'box': [0, 0, 200, 120], 'source': 'AAH!'}, '¡AAH!'))


class Lobes(unittest.TestCase):
    def test_two_balloons_joined_by_a_neck(self):
        # (two white balloons on a grey screentone, their outlines open where a neck joins them)
        g = np.full((1600, 1400), 150, np.uint8)  # (a page: a balloon is a small part of it)
        for cx in (180, 520):
            cv2.ellipse(g, (cx, 200), (150, 120), 0, 0, 360, 0, 4)
        for cx in (180, 520):
            cv2.ellipse(g, (cx, 200), (146, 116), 0, 0, 360, 255, -1)
        cv2.rectangle(g, (300, 186), (400, 214), 255, -1)
        cv2.line(g, (322, 184), (378, 184), 0, 4); cv2.line(g, (322, 216), (378, 216), 0, 4)
        for x0, y0 in ((140, 170), (480, 180)):  # (their letters)
            for k in range(4):
                cv2.rectangle(g, (x0 + 20 * k, y0), (x0 + 20 * k + 12, y0 + 30), 0, -1)
        keys = P.balloon_lobes(g, [[140, 170, 220, 200], [480, 180, 560, 210]])
        self.assertIsNotNone(keys)
        self.assertNotEqual(keys[0], keys[1])


class StackedLines(unittest.TestCase):
    RAW = '/ruta/local'

    @unittest.skipUnless(__import__('os').path.exists(RAW), 'needs the bench page')
    def test_a_caption_read_line_by_line_is_one_text(self):
        g = cv2.cvtColor(cv2.imread(self.RAW), cv2.COLOR_BGR2GRAY)
        bs = [{'role': 'dialogue', 'kind': 'bubble', 'box': b, 'source': t, 'lines': [b], 'read_lines': [b]} for b, t in
              (([122, 828, 459, 893], '...SHE WAS'), ([124, 888, 458, 941], 'RETURNED'), ([169, 945, 417, 1000], 'TO ASH.'))]
        got = P.join_stacked_lines(bs, g)
        self.assertEqual([b['source'] for b in got], ['...SHE WAS\nRETURNED\nTO ASH.'])
        bs[0]['es'], bs[1]['es'], bs[2]['es'] = '...ELLA', 'VOLVIÓ', 'A SER CENIZA.'
        P.refresh_joined(got)
        self.assertEqual(got[0]['es'], '...ELLA\nVOLVIÓ\nA SER CENIZA.')

    def test_two_balloons_stay_two(self):
        g = np.full((1600, 1400), 150, np.uint8)
        for cy in (300, 420):
            cv2.ellipse(g, (600, cy), (120, 50), 0, 0, 360, 0, 4)
            cv2.ellipse(g, (600, cy), (116, 46), 0, 0, 360, 255, -1)
        bs = [{'role': 'dialogue', 'kind': 'bubble', 'box': [540, 285, 660, 315], 'source': 'YOU EAT', 'lines': [[540, 285, 660, 315]]},
              {'role': 'dialogue', 'kind': 'bubble', 'box': [540, 405, 660, 435], 'source': 'MEH', 'lines': [[540, 405, 660, 435]]}]
        self.assertEqual(len(P.join_stacked_lines(bs, g)), 2)



class LettersRun(unittest.TestCase):
    def test_a_run_of_leaning_letters_going_down_right_reads_along_the_run(self):
        """p062's FLOP: each letter leans like /, the word runs down to the right; the line through the letters."""
        img = np.full((600, 600, 3), 255, np.uint8)
        for k in range(4):
            x, y = 80 + 110 * k, 80 + 110 * k
            pts = np.array([[x + 30, y], [x + 70, y], [x + 40, y + 90], [x, y + 90]], np.int32)
            cv2.fillPoly(img, [pts], (0, 0, 0))
        for x in range(0, 600, 9):  # (the drawing's thin lines)
            cv2.line(img, (x, 0), (x, 599), (0, 0, 0), 1)
        a = P.letters_run(img, [0, 0, 600, 600])
        self.assertIsNotNone(a)
        self.assertGreater(a, 35)
        self.assertLess(a, 55)

    def test_one_letter_has_no_run(self):
        img = np.full((300, 300, 3), 255, np.uint8)
        cv2.rectangle(img, (100, 60), (160, 220), (0, 0, 0), -1)
        self.assertIsNone(P.letters_run(img, [0, 0, 300, 300]))


class WidePieceLetter(unittest.TestCase):
    def test_a_letter_chained_to_the_drawing_is_kept_from_the_wide_piece(self):
        """p022 from the PSD: the A joined to the deer's back made one wide piece, dropped whole; its letter stays."""
        H, W = 500, 1400
        img = np.full((H, W), 255, np.uint8)
        for x in (60, 300, 1250):  # (three letters)
            cv2.rectangle(img, (x, 100), (x + 90, 400), 0, -1)
        cv2.rectangle(img, (1000, 100), (1090, 400), 0, -1)  # the A
        for y in range(300, 420, 4):  # the drawing's dense hatching chained to it, 600 px wide
            cv2.line(img, (420, y), (990, y), 0, 2)
        cv2.rectangle(img, (420, 330), (1000, 345), 0, -1)
        ink = (img < 128).astype(np.uint8)
        _, pcs = P.sound_strokes(ink, 1, img)
        xs = [(p[0] + p[2]) / 2 for p in pcs]
        self.assertTrue(any(980 <= x <= 1110 for x in xs), pcs)
        self.assertFalse(any(p[2] - p[0] > 300 for p in pcs), pcs)


class CoveringSound(unittest.TestCase):
    def test_a_box_over_sounds_read_on_their_own_is_dropped(self):
        """p058: «MHH H» over three HA read too; the HAs and the AH stay."""
        bs = [{'box': [819, 1197, 1272, 1402], 'kind': 'free', 'role': 'sound', 'source': 'HA'},
              {'box': [382, 1218, 480, 1344], 'kind': 'free', 'role': 'sound', 'source': 'HA'},
              {'box': [843, 1231, 1001, 1395], 'kind': 'free', 'role': 'sound', 'source': 'HA'},
              {'box': [80, 1202, 389, 1454], 'kind': 'free', 'role': 'sound', 'source': 'AH'},
              {'box': [1130, 1256, 1272, 1402], 'kind': 'free', 'role': 'sound', 'source': 'HA!'},
              {'box': [1277, 1407, 1479, 1639], 'kind': 'bubble', 'role': 'shout', 'source': 'PISS!'}]
        got = P.drop_covering_sounds(bs, log=lambda *_: None)
        self.assertEqual(len(got), 5)
        self.assertNotIn([819, 1197, 1272, 1402], [b['box'] for b in got])

    def test_a_sound_over_one_piece_stays(self):
        bs = [{'box': [0, 0, 400, 200], 'kind': 'free', 'role': 'sound', 'source': 'BLAM'},
              {'box': [10, 10, 100, 190], 'kind': 'free', 'role': 'sound', 'source': 'B'}]
        self.assertEqual(len(P.drop_covering_sounds(bs, log=lambda *_: None)), 2)


class WordsAsPieces(unittest.TestCase):
    def test_a_laugh_read_as_one_line_takes_its_words_apart_as_the_raw_draws_them(self):
        """p058's HA HA HA! over the panel, one OCR line: three pieces where the HAs are."""
        img = np.full((300, 900, 3), 255, np.uint8)
        for x in (60, 360, 660):
            for dx in (0, 90):  # (two letters a word, thick strokes)
                cv2.rectangle(img, (x + dx, 80), (x + dx + 60, 220), (0, 0, 0), -1)
        bs = [{'box': [40, 60, 860, 240], 'kind': 'free', 'role': 'shout', 'source': 'HA HA HA!', 'lines': [[40, 60, 860, 240]]}]
        b = P.words_as_pieces(bs, img)[0]
        self.assertEqual(b.get('piece_texts'), ['HA', 'HA', 'HA!'])
        self.assertEqual(b['role'], 'sound')
        self.assertEqual([round((p[0] + p[2]) / 2 / 100) for p in b['pieces']], [1, 4, 7])

    def test_one_word_drawn_close_stays_one(self):
        img = np.full((300, 900, 3), 255, np.uint8)
        for x in (60, 160, 260):
            cv2.rectangle(img, (x, 80), (x + 60, 220), (0, 0, 0), -1)
        bs = [{'box': [40, 60, 400, 240], 'kind': 'free', 'role': 'sound', 'source': 'BAM BAM'}]
        self.assertIsNone(P.words_as_pieces(bs, img)[0].get('pieces'))

if __name__ == '__main__':
    unittest.main()
