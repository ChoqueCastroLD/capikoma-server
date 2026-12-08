"""hints.py: typography hints of lettering on synthetic pages (angle, direction, colour, outline, letter size)."""
import os, sys, unittest
import cv2, numpy as np
from glyphs_for_tests import put_text
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hints  # noqa: E402


def word(text, ground, fill, stroke=None, width=0, size=(300, 900), scale=5, thick=18, at=(80, 220)):
    img = np.full(size + (3,), ground, np.uint8)
    m = np.zeros(size, np.uint8)
    put_text(m, text, at, scale, 1, thick)
    if width:
        img[cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))) > 0] = stroke
    img[m > 0] = fill
    return cv2.GaussianBlur(img, (3, 3), 0)


class Paint(unittest.TestCase):
    def test_black_letters_have_no_outline(self):
        h = hints.typography(word('BOOM', (255, 255, 255), (0, 0, 0)), [40, 40, 860, 280])
        self.assertEqual((h['color'], h.get('stroke')), ('#000000', None))
        self.assertNotIn('stroke', h)  # (left out, not null: no outline found)

    def test_white_letters_outlined_in_black(self):
        h = hints.typography(word('BOOM', (120, 120, 120), (255, 255, 255), (0, 0, 0), 4), [40, 40, 860, 280])
        self.assertEqual((h['color'], h['stroke']['color']), ('#ffffff', '#000000'))
        self.assertAlmostEqual(h['stroke']['width'], 4, delta=1)

    def test_black_letters_outlined_in_white_on_dark_art(self):
        h = hints.typography(word('BOOM', (40, 40, 40), (0, 0, 0), (255, 255, 255), 6), [40, 40, 860, 280])
        self.assertEqual((h['color'], h['stroke']['color']), ('#000000', '#ffffff'))
        self.assertAlmostEqual(h['stroke']['width'], 6, delta=1)

    def test_white_letters_outlined_in_black_over_screentone(self):
        # (Hiyoku p027 "Tap": read as black letters outlined in white 9 px, at -45 degrees, 12.5 px tall; match_font
        # gave a grey outline of 58 px turned 22 degrees)
        img = np.full((300, 600, 3), 150, np.uint8)
        for y in range(1, 300, 4):
            for x in range(1 + (y // 4 % 2) * 2, 600, 4):
                cv2.circle(img, (x, y), 1, (60, 60, 60), -1)
        m = np.zeros((300, 600), np.uint8)
        cv2.putText(m, 'Tap', (150, 200), cv2.FONT_HERSHEY_SIMPLEX, 3.5, 1, 11)
        img[cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0] = 0
        img[m > 0] = 255
        ys, _ = np.nonzero(m[:, 150:230])  # (the T)
        h = hints.typography(img, [140, 90, 420, 240], vertical_ok=False)
        self.assertEqual((h['color'], h['stroke']['color'], h['angle']), ('#ffffff', '#000000', 0.0))
        self.assertAlmostEqual(h['stroke']['width'], 3, delta=1)
        self.assertAlmostEqual(h['letter_height'], np.ptp(ys) + 1, delta=4)
        import fontpick
        st = fontpick.measure_block(img, None, [140, 90, 420, 240], 1)
        self.assertEqual((st['color'], st['rotate']), ([255, 255, 255], 0.0))
        self.assertLess(st['stroke']['size'], 5)
        self.assertAlmostEqual(st['cap'], np.ptp(ys) + 1, delta=4)
        self.assertLess(abs(st['slant']), 8)

    def test_a_coloured_fill_keeps_its_colour(self):
        # (BGR red letters, white outline, on a blue-grey ground)
        h = hints.typography(word('BOOM', (200, 150, 90), (30, 30, 200), (255, 255, 255), 5), [40, 40, 860, 280])
        self.assertEqual((h['color'], h['stroke']['color']), ('#c81e1e', '#ffffff'))

    def test_yellow_letters_outlined_in_black_on_white_read_yellow(self):
        # (SBR p071 "YOU'D BE DEAD NOW!": the hint said #ffffff, a light colour snapped to white)
        h = hints.typography(word('BOOM', (255, 255, 255), (30, 230, 245), (0, 0, 0), 4), [40, 40, 860, 280])
        self.assertEqual((h['color'], h['stroke']['color']), ('#f5e61e', '#000000'))

    def test_red_letters_on_flat_yellow_have_no_outline(self):
        # (SBR p071 "I'M FASTER THAN YOU!": black letters outlined in white 5 px at -16 degrees; the JPEG's chroma
        # halo around the red letters, a lighter yellow, read as their fill and the red as its outline)
        img = word('FASTER', (0, 242, 254), (20, 38, 140), size=(300, 900), scale=4, thick=14)
        img = cv2.imdecode(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1], cv2.IMREAD_COLOR)
        h = hints.typography(img, [40, 40, 860, 280], vertical_ok=False)
        self.assertNotIn('stroke', h)
        self.assertEqual(h['angle'], 0.0)
        r, g, b = (int(h['color'][i:i + 2], 16) for i in (1, 3, 5))
        self.assertTrue(r > 110 and g < 70 and b < 50, h['color'])  # (red, not black)


    def test_white_letters_on_black_in_a_soft_raw_read_white(self):
        # (the letterer's bug 10: una obra de prueba's raw enlarged 3.3x, soft: its white captions on black read #727272, the
        # cluster's median of rims mixed with the ground; their core, or grey on black, is the letterer's white)
        soft = np.zeros((200, 700, 3), np.uint8)
        for x in range(40, 660, 24):
            cv2.line(soft, (x, 40), (x + 8, 160), (255, 255, 255), 3)
        self.assertEqual(hints.typography(cv2.GaussianBlur(soft, (0, 0), 3), [20, 20, 680, 180])['color'], '#ffffff')
        rims = np.zeros((200, 700, 3), np.uint8)
        for x in range(40, 660, 20):
            rims[40:160, x - 7:x + 7] = 114
            rims[40:50, x - 1:x + 1] = 250
        self.assertEqual(hints.typography(rims, [20, 20, 680, 180])['color'], '#ffffff')

    def test_the_cores_colour_on_a_soft_coloured_letter(self):
        img = cv2.GaussianBlur(word('BOOM', (255, 255, 255), (30, 30, 200)), (11, 11), 0)
        self.assertEqual(hints.typography(img, [40, 40, 860, 280])['color'], '#c81e1e')


class Shape(unittest.TestCase):
    def test_angle_of_a_tilted_line_and_its_letters_height(self):
        for rot, want in ((0, 0.0), (8, -8.0), (-12, 12.0)):
            img = word('HELLO WORLD', (255, 255, 255), (0, 0, 0), size=(500, 800), scale=2.2, thick=7, at=(120, 260))
            img = cv2.warpAffine(img, cv2.getRotationMatrix2D((400, 250), rot, 1.0), (800, 500), borderValue=(255, 255, 255))
            h = hints.typography(img, [60, 100, 740, 400])
            self.assertAlmostEqual(h['angle'], want, delta=1.0)
            self.assertFalse(h['vertical'])
            self.assertAlmostEqual(h['letter_height'], 44, delta=6)

    def test_a_small_tilt_is_level(self):
        img = word('HELLO WORLD', (255, 255, 255), (0, 0, 0), size=(500, 800), scale=2.2, thick=7, at=(120, 260))
        img = cv2.warpAffine(img, cv2.getRotationMatrix2D((400, 250), 2, 1.0), (800, 500), borderValue=(255, 255, 255))
        self.assertEqual(hints.typography(img, [60, 100, 740, 400])['angle'], 0.0)

    def test_centred_lines_of_different_widths_are_level(self):
        # (SBR p071 "YOU DIDN'T CATCH ME!...": -45 degrees on a straight block of centred lines)
        img = np.full((600, 500, 3), 255, np.uint8)
        for i, t in enumerate(['YOU', "DIDN'T", 'CATCH ME!', 'RIGHT', 'WHEN I', 'TOOK THE']):
            (tw, _), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 4)
            cv2.putText(img, t, (250 - tw // 2, 80 + 80 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 4)
        self.assertEqual(hints.typography(img, [40, 30, 460, 520], vertical_ok=False)['angle'], 0.0)

    def test_columns_are_vertical_unless_the_raw_is_latin(self):
        img = np.full((600, 500, 3), 255, np.uint8)
        for c, w in enumerate(['WORDS', 'ABOVE', 'HEREX']):
            for r, ch in enumerate(w):
                cv2.putText(img, ch, (330 - c * 110, 90 + r * 95), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (0, 0, 0), 6)
        self.assertTrue(hints.typography(img, [100, 20, 420, 580])['vertical'])
        self.assertFalse(hints.typography(img, [100, 20, 420, 580], vertical_ok=False)['vertical'])

    def test_a_narrow_block_of_lines_is_horizontal(self):
        img = np.full((500, 400, 3), 255, np.uint8)
        for i, w in enumerate(['LIKE I', 'SAID,', 'WHAT', 'THE HELL', 'ARE YOU']):
            cv2.putText(img, w, (60 + (8 - len(w)) * 12, 80 + i * 70), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 4)
        self.assertFalse(hints.typography(img, [40, 30, 360, 380])['vertical'])

    def test_a_short_line_under_a_wide_one_keeps_its_height(self):
        # (p012's "HMPH, AREN'T YOU PERCEP-TIVE": the quarter of the wide lines' peak cut "YOU" into strokes, 12 px for 28)
        img = np.full((420, 420, 3), 255, np.uint8)
        for i, w in enumerate(['HMPH,', 'PERCEP-', 'YOU', 'PERCEP-', 'TIVE,']):
            put_text(img, w, (210 - len(w) * 17, 70 + i * 60), 1.4, (0, 0, 0), 4)
        img[100:102, 40:380] = 0  # (a wide line's peak: a bar)
        h = hints.typography(img, [30, 30, 390, 330])
        self.assertAlmostEqual(h['letter_height'], 28, delta=3)

    def test_an_empty_box_has_no_hint(self):
        self.assertIsNone(hints.typography(np.full((200, 200, 3), 255, np.uint8), [20, 20, 180, 180]))


def line_of(img, x, y, h, n=6, w=20, ink=(0, 0, 0)):
    """`n` letters `h` px tall from (x, y), as rectangles. -> the OCR's box of them."""
    for i in range(n):
        cv2.rectangle(img, (x + i * (w + 8), y), (x + i * (w + 8) + w, y + h - 1), ink, -1)
    return [x - 3, y - 5, x + n * (w + 8), y + h + 5]


class LineCapitals(unittest.TestCase):
    def test_each_line_reads_its_own_letters(self):
        img = np.full((200, 300, 3), 255, np.uint8)
        # (lines set tight: the next line's tops in this one's box are no letters of it)
        ls = [line_of(img, 20, 10 + 34 * i, 30) for i in range(4)]
        self.assertEqual(hints.line_capitals(img, {'lines': ls}), (30.0, True))

    def test_a_comma_or_a_dot_is_no_letter(self):
        img = np.full((80, 300, 3), 255, np.uint8)
        b = line_of(img, 20, 20, 30, n=5)
        cv2.rectangle(img, (170, 45), (176, 58), (0, 0, 0), -1)
        cv2.rectangle(img, (185, 44), (190, 49), (0, 0, 0), -1)
        self.assertEqual(hints.line_capitals(img, {'lines': [[b[0], b[1], 200, b[3]]]}), (30.0, True))

    def test_black_letters_in_a_white_halo_on_a_grey_ground(self):
        # (yeo p030's KIDDING: off the rim only the halo stands, one block as tall as the line)
        img = np.full((90, 300, 3), 110, np.uint8)
        cv2.rectangle(img, (10, 15), (280, 72), (255, 255, 255), -1)
        b = line_of(img, 20, 28, 30)
        self.assertEqual(hints.line_capitals(img, {'lines': [[5, 13, 290, 76]]})[0], 30.0)
        self.assertEqual(hints.line_capitals(img, {'lines': [b]})[0], 30.0)

    def test_light_letters_on_black(self):
        img = np.zeros((80, 300, 3), np.uint8)
        b = line_of(img, 20, 20, 30, ink=(255, 255, 255))
        self.assertEqual(hints.line_capitals(img, {'lines': [b]}), (30.0, True))

    def test_a_tilted_line_is_read_level(self):
        img = np.full((300, 300, 3), 255, np.uint8)
        b = line_of(img, 60, 130, 30)
        m = cv2.getRotationMatrix2D((150, 150), 20, 1)
        tilted = cv2.warpAffine(img, m, (300, 300), borderValue=(255, 255, 255))
        q = cv2.transform(np.array([[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]], np.float32), m)[0]
        xs, ys = q[:, 0], q[:, 1]
        got = hints.line_capitals(tilted, {'lines': [[xs.min(), ys.min(), xs.max(), ys.max()]], 'quads': [[float(v) for v in q.ravel()]]})
        self.assertAlmostEqual(got[0], 30, delta=2)

    def test_lines_of_two_sizes_arent_sure(self):
        img = np.full((200, 300, 3), 255, np.uint8)
        ls = [line_of(img, 20, 10, 20), line_of(img, 20, 50, 20), line_of(img, 20, 90, 40), line_of(img, 20, 145, 40)]
        self.assertFalse(hints.line_capitals(img, {'lines': ls})[1])

    def test_nothing_to_read(self):
        img = np.full((100, 300, 3), 255, np.uint8)
        self.assertIsNone(hints.line_capitals(img, {'lines': []}))
        self.assertIsNone(hints.line_capitals(img, {'lines': [[10, 10, 200, 60]]}))
        b = line_of(img, 20, 20, 30)
        self.assertIsNone(hints.line_capitals(img, {'lines': [b], 'hint': {'vertical': True}}))
        # (a ground's dots, far under the line's height)
        dots = np.full((100, 300, 3), 255, np.uint8)
        dots[::6, ::6] = 0
        self.assertIsNone(hints.line_capitals(dots, {'lines': [[10, 10, 200, 60]]}))


if __name__ == '__main__':
    unittest.main()
