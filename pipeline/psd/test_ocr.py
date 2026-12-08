"""ocr.py's pure parts: grouping, assignment, the letter mask (synthetic pages; the OCR engine itself is not run)."""
import os, sys, unittest
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ocr  # noqa: E402


def L(x0, y0, x1, y1, text='WORD', conf=0.99):
    return {'box': [x0, y0, x1, y1], 'text': text, 'conf': conf}


class Grouping(unittest.TestCase):
    def test_stacked_lines_join_and_neighbours_do_not(self):
        lines = [L(100, 100, 200, 140), L(95, 145, 210, 185), L(110, 190, 190, 230),  # one balloon
                 L(400, 100, 500, 140),                                              # the next balloon
                 L(100, 600, 200, 640)]                                              # far below
        g = sorted(ocr.group_lines(lines), key=lambda b: (b['box'][1], b['box'][0]))
        self.assertEqual([len(b['lines']) for b in g], [3, 1, 1])
        self.assertEqual(g[0]['box'], [95, 100, 210, 230])

    def test_a_title_line_does_not_join_small_text(self):
        g = ocr.group_lines([L(100, 100, 600, 260), L(150, 270, 250, 300)])
        self.assertEqual(len(g), 2)


class BigLines(unittest.TestCase):
    def test_only_new_big_words_of_the_smaller_read(self):
        full = [L(100, 100, 200, 136), L(100, 140, 200, 176), L(300, 100, 400, 136)]
        half = [L(1020, 632, 1330, 808, 'WOOOSH', 0.72),   # a sound effect the full size missed
                L(98, 98, 202, 138, 'WORD', 0.95),         # a line read already
                L(564, 740, 630, 784, '...', 0.63),        # no letter
                L(1420, 698, 1446, 728, 'O', 0.9),         # one character
                L(600, 600, 700, 630, 'SMALL', 0.9),       # new but small: a misread
                L(900, 900, 1100, 1000, 'BOOM', 0.55)]     # unsure
        got = ocr.big_lines(half, full)
        self.assertEqual([(g['text'], g['big']) for g in got], [('WOOOSH', True)])


class Assign(unittest.TestCase):
    def test_lines_go_to_the_box_that_holds_them_even_when_it_is_loose(self):
        boxes = [[100, 110, 200, 220], [400, 100, 500, 200]]
        lines = [L(95, 100, 205, 140), L(100, 190, 200, 230), L(410, 120, 490, 160), L(800, 800, 900, 840)]
        self.assertEqual(ocr.assign(lines, boxes), [0, 0, 1, -1])


class LetterMask(unittest.TestCase):
    def page(self, ground=200):
        img = np.full((400, 600), ground, np.uint8)
        cv2.putText(img, 'HELLO', (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 20, 4)
        return img

    def test_letters_on_a_grey_ground_are_taken(self):
        img = self.page(170)  # a translucent box: no white region
        m = ocr.letter_mask(img, [[95, 160, 260, 210]])
        letters = img < 100
        self.assertGreater((m[letters] > 0).mean(), 0.95)
        self.assertEqual(m[:100].sum(), 0, 'nothing far from the line')

    def test_a_blurry_letter_takes_its_halo_but_not_the_gradient(self):
        # a translucent box: a soft vertical gradient, blurry letters (an upscaled low-res scan)
        img = np.tile(np.linspace(150, 200, 400).astype(np.uint8)[:, None], (1, 600))
        letters = np.zeros_like(img)
        cv2.putText(letters, 'HELLO', (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 255, 4)
        soft = cv2.GaussianBlur(letters, (0, 0), 3)
        img = (img.astype(int) - soft.astype(int) * 0.6).clip(0, 255).astype(np.uint8)
        m = ocr.letter_mask(img, [[95, 160, 260, 210]])
        halo = (soft > 25) & (letters == 0)
        self.assertGreater((m[halo] > 0).mean(), 0.97, 'the halo goes with its letters')
        self.assertEqual(m[260:].sum(), 0, 'the gradient below stays')

    def test_an_outlined_letter_takes_its_fill(self):
        # SBR's shouts: a light (yellow) fill inside a dark outline, on a white balloon
        img = np.full((400, 600), 250, np.uint8)
        cv2.putText(img, 'HOW', (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 20, 14)
        cv2.putText(img, 'HOW', (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 215, 6)
        fill = img == 215
        m = ocr.letter_mask(img, [[95, 140, 300, 215]])
        self.assertGreater((m[fill] > 0).mean(), 0.97, 'the fill goes with its outline')
        self.assertEqual(m[300:].sum(), 0)

    def test_a_shaded_corner_beside_the_letters_stays(self):
        img = np.full((400, 600), 235, np.uint8)
        cv2.putText(img, 'SURE', (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 20, 4)
        tri = np.array([[268, 150], [330, 150], [330, 230]], np.int32)  # a grey triangle right after the E
        cv2.fillPoly(img, [tri], 150)
        inside = np.zeros_like(img); cv2.fillPoly(inside, [tri], 1)
        inside = cv2.erode(inside, np.ones((5, 5), np.uint8))
        m = ocr.letter_mask(img, [[95, 160, 255, 210]])
        self.assertLess((m[inside > 0] > 0).mean(), 0.05, 'the corner is drawing, not halo')

    def test_a_balloon_outline_crossing_the_line_is_left(self):
        img = self.page()
        cv2.line(img, (90, 0), (90, 399), 0, 3)    # crosses the whole crop
        cv2.line(img, (60, 185), (300, 185), 0, 2)  # a long rule through the letters' row, past the crop
        m = ocr.letter_mask(img, [[95, 160, 260, 210]])
        self.assertEqual(m[:, 88:92][300:].sum(), 0, 'the outline is not taken below the line')
        self.assertEqual(m[185, 300:].sum(), 0)

    def test_loose_takes_big_letters_but_not_panel_borders(self):
        img = np.full((400, 900), 230, np.uint8)
        cv2.putText(img, 'BIG', (50, 300), cv2.FONT_HERSHEY_SIMPLEX, 6, 0, 25)
        letters = img < 50
        cv2.line(img, (0, 120), (899, 120), 0, 4)   # a panel border through the box
        m = ocr.letter_mask(img, [[0, 100, 600, 340]], loose=True)
        self.assertGreater((m[letters & (np.arange(400)[:, None] > 130)] > 0).mean(), 0.9)
        self.assertEqual(m[120, 600:].sum(), 0)
        self.assertLess((m[118:123, :600] > 0).mean(), 0.5, 'the border mostly stays')



class LettersOnBlack(unittest.TestCase):
    def test_white_outlined_letters_on_a_black_panel_beside_light_hair(self):
        import cv2, numpy as np
        inner = np.zeros((200, 500), np.uint8)
        cv2.putText(inner, 'DEATH!', (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (255,), 6)
        outer = cv2.dilate(inner, np.ones((13, 13), np.uint8))
        g = np.zeros((200, 500), np.uint8)
        g[:, 300:] = 230                 # the light hair right beside the caption
        for x in range(300, 500, 9):
            g[:, x:x + 2] = 40           # its strands
        g[outer > 0] = 255               # white outline
        g[inner > 0] = 0                 # black letters
        m = ocr.letter_mask(g, [[15, 60, 290, 135]])
        ys, xs = np.nonzero(outer[60:135, 15:285] > 0)
        self.assertGreater((m[60:135, 15:285][ys, xs] > 0).mean(), 0.9)   # the letters go (the line was left whole)
        self.assertEqual(int((m[:, 320:] > 0).sum()), 0)                  # the hair stays

def tilted_note(angle=-28, text='I was bullied', rules=True):
    """A handwritten line at an angle on ruled paper, as a page: (gray, its quad, the letters' mask)."""
    W_, H_ = 700, 500
    letters = np.zeros((H_, W_), np.uint8)
    cv2.putText(letters, text, (150, 270), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255,), 3)
    M = cv2.getRotationMatrix2D((350, 250), -angle, 1.0)
    letters = cv2.warpAffine(letters, M, (W_, H_), flags=cv2.INTER_NEAREST)
    g = np.full((H_, W_), 245, np.uint8)
    if rules:
        ruled = np.zeros((H_, W_), np.uint8)
        for y in range(-400, 900, 48):
            cv2.line(ruled, (-400, y), (1100, y), (255,), 2)
        ruled = cv2.warpAffine(ruled, M, (W_, H_), flags=cv2.INTER_NEAREST)
        g[ruled > 0] = 60
    g[letters > 0] = 0
    ys, xs = np.nonzero(letters)
    # the line's quad: the letters' extent along the tilt, a little grown
    a = np.radians(angle); d = np.array([np.cos(a), np.sin(a)]); n = np.array([-np.sin(a), np.cos(a)])
    P = np.stack([xs, ys], 1).astype(float)
    u, v = P @ d, P @ n
    u0, u1, v0, v1 = u.min() - 4, u.max() + 4, v.min() - 6, v.max() + 6
    pts = [d * u0 + n * v0, d * u1 + n * v0, d * u1 + n * v1, d * u0 + n * v1]
    return g, [int(round(c)) for p_ in pts for c in p_], letters


class TiltedLines(unittest.TestCase):
    def test_a_tilted_line_takes_its_letters_not_the_ruled_lines(self):
        g, q, letters = tilted_note()
        xs, ys = q[0::2], q[1::2]
        m = ocr.letter_mask(g, [[min(xs), min(ys), max(xs), max(ys)]], quads=[q])
        self.assertGreater((m[letters > 0] > 0).mean(), 0.9)
        rules = (g == 60)
        # (the upright box of the line held long pieces of the ruled lines, and they went too)
        self.assertLess((m[rules] > 0).mean(), 0.08)

    def test_a_guessed_line_stretches_to_its_ink_and_stops_at_a_border(self):
        g, q, letters = tilted_note(rules=False)
        g[:, 600:606] = 0   # a panel border across the line's way
        cx, cy, L, h, ang = ocr.quad_frame(q)
        a = np.radians(ang); d = np.array([np.cos(a), np.sin(a)]); n = np.array([-np.sin(a), np.cos(a)])
        c = np.array([cx, cy]) - d * L / 4  # a guess: the line's first half only
        pts = [c - d * L / 4 - n * h / 2, c + d * L / 4 - n * h / 2, c + d * L / 4 + n * h / 2, c - d * L / 4 + n * h / 2]
        e = ocr.extend_quad(g, [int(round(v)) for p_ in pts for v in p_])
        ex = ocr.quad_frame(e)
        self.assertGreater(ex[2], 0.9 * L)     # its whole length
        self.assertLess(max(e[0::2]), 606)      # not past the border


class EdgesAndBoxes(unittest.TestCase):
    def test_a_letter_cut_by_the_page_edge_is_still_a_letter(self):
        g = np.full((200, 400), 245, np.uint8)
        cv2.putText(g, 'XX DAY', (-12, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0,), 6)   # its first X cut by the page
        m = ocr.letter_mask(g, [[0, 70, 300, 130]])
        ys, xs = np.nonzero(g[:, :25] < 100)
        self.assertGreater((m[:, :25][ys, xs] > 0).mean(), 0.9)

    def test_a_grey_box_on_a_black_panel_is_the_letters_ground(self):
        g = np.zeros((200, 400), np.uint8)
        g[:, 100:300] = 197                       # a grey caption box across a black panel
        outer = np.zeros_like(g); cv2.putText(outer, 'THE CAUSE', (106, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255,), 2)
        outer = cv2.dilate(outer, np.ones((5, 5), np.uint8))
        g[outer > 0] = 255; cv2.putText(g, 'THE CAUSE', (106, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0,), 2)
        m = ocr.letter_mask(g, [[100, 92, 300, 128]])
        grey = (g == 197)
        grey[:, :100] = False; grey[:, 300:] = False
        self.assertLess((m[grey] > 0).mean(), 0.35)   # the grey ground stays (it was all taken as light letters)



if __name__ == '__main__':
    unittest.main()
