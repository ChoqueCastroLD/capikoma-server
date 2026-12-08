"""The Bubble Text Remover at the raw's size on a page at x2 (waiting on Capishot #25): raw_psd, bubble_tile's fill and
outline, land_bubble's layer, bubble_remove's dispatch."""
import base64, tempfile, unittest

import cv2
import numpy as np

import page as P
from test_views import FakeCapi, FakeDoc


def balloon_x1(letters=True):
    """A white balloon at x1 (80x80, a 2 px black outline of radius 30 round (40, 40)) on grey, a word in it, and what
    the remover fills there (its layer: the word grown 2 px, solid white, one letter touching the outline)."""
    img = np.full((80, 80, 3), 160, np.uint8)
    cv2.circle(img, (40, 40), 30, (255, 255, 255), -1)
    cv2.circle(img, (40, 40), 30, (0, 0, 0), 2)
    word = np.zeros((80, 80), np.uint8)
    if letters:
        word[36:44, 24:56] = 1  # the word
        word[38:42, 11:24] = 1  # a letter run up to the outline (its inner edge is at x 11)
    img[word > 0] = 0
    filled = cv2.dilate(word, np.ones((5, 5), np.uint8)) > 0
    tile = np.zeros((80, 80, 4), np.uint8)
    tile[filled] = (255, 255, 255, 255)
    return img, word > 0, tile


def at_x2(img, pad):
    """The page at x2 (the upscale of the raw) round the tile, `pad` px at x1 of white beyond it on each side."""
    big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(big, pad * 2, pad * 2, pad * 2, pad * 2, cv2.BORDER_CONSTANT, value=(160, 160, 160))


class RawPsd(unittest.TestCase):
    def test_both_ways(self):
        self.assertEqual(P.raw_psd(12.5, 2), 25.0)
        self.assertEqual(P.raw_psd([10, 20, 30, 41], 2), [20.0, 40.0, 60.0, 82.0])
        self.assertEqual(P.raw_psd(P.raw_psd([3, 7], 4), 4, back=True), [3.0, 7.0])


class Tile(unittest.TestCase):
    def setUp(self):
        self.img, self.word, self.tile = balloon_x1()
        self.page = at_x2(self.img, P.BUBBLE_PAD)
        self.out = P.bubble_tile(self.tile, 2, self.page)
        q = P.BUBBLE_PAD * 2
        self.a = self.out[q:q + 160, q:q + 160, 3]
        self.rgb = self.out[q:q + 160, q:q + 160, :3]

    def test_every_letter_covered_with_the_balloons_white(self):
        w2 = cv2.resize(self.word.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST) > 0
        w2[:, :30] = False  # (the letter that runs into the outline: its end there, 8 px at x2, is taken for the outline)
        self.assertTrue((self.a[w2] == 255).all(), "the word is all painted")
        self.assertTrue((self.rgb[self.a > 0] == 255).all(), 'with the white of the balloon at x2')

    def test_the_outline_is_not_painted(self):
        ring = np.zeros((160, 160), np.uint8)
        cv2.circle(ring, (80, 80), 60, 1, 4)
        self.assertEqual(int(self.a[ring > 0].max()), 0, 'no outline pixel painted')

    def test_a_smooth_edge(self):
        self.assertTrue(((self.a > 0) & (self.a < 255)).any(), 'the region scaled up with a soft edge')

    def test_the_fill_is_the_x2_balloons_own(self):
        page = self.page.copy()
        page[(page == 255).all(2)] = (250, 251, 252)
        out = P.bubble_tile(self.tile, 2, page)
        self.assertEqual(out[..., :3][out[..., 3] > 0][0].tolist(), [250, 251, 252])

    def test_a_gradient_keeps_its_colours(self):
        tile = self.tile.copy()
        tile[..., 0] = np.where(tile[..., 3] > 0, np.arange(80, dtype=np.uint8)[None, :] + 100, 0)
        out = P.bubble_tile(tile, 2, self.page, 'gradient')
        q = P.BUBBLE_PAD * 2
        row = out[q + 80, q:q + 160]
        self.assertLess(int(row[60, 0]), int(row[100, 0]), 'the colours of the remover, scaled')


class FakeLayers(FakeDoc):
    def __init__(self, img):
        super().__init__(img)
        self.put = None

    def __call__(self, method, **p):
        if method == 'engine.execute' and p['command'] == 'layer.new.layer':
            self.calls.append('layer.new.layer')
            self.layers[[g['name'] for g in self.layers].index('clean')]['children'].append({'id': 99, 'name': p['params']['name'], 'kind': 'Pixel'})
            return {'layer': 99}
        if method == 'engine.execute' and p['command'] == 'layer.putPixels':
            self.calls.append('layer.putPixels')
            self.put = p['params']
            return {}
        return super().__call__(method, **p)


class Land(unittest.TestCase):
    def test_lands_in_the_clean_at_x2(self):
        img, word, tile = balloon_x1()
        page = cv2.copyMakeBorder(cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), 40, 40, 60, 60, cv2.BORDER_CONSTANT, value=(160, 160, 160))
        c = FakeCapi(page)
        c.doc = FakeLayers(page)
        n = P.land_bubble(c, 2, 'fragment_3_1', tile[10:70, 5:75], (30 + 5, 20 + 10), tempfile.mkdtemp())
        put = c.doc.put
        got = cv2.imdecode(np.frombuffer(base64.b64decode(put['png']), np.uint8), cv2.IMREAD_UNCHANGED)
        self.assertEqual(n, int((got[..., 3] > 0).sum()))
        # the word at x1 (24..56, 36..44) is at x2 (60 + 48.., 40 + 72..) on the page
        x, y = 60 + 2 * 40 - put['x'], 40 + 2 * 40 - put['y']
        self.assertEqual(int(got[y, x, 3]), 255, 'the word\'s middle painted where it is at x2')
        self.assertEqual([x['name'] for x in P.tree(c)['clean']['children']], ['fragment_3_1'])


class Dispatch(unittest.TestCase):
    def test_x2_with_a_work_folder_runs_at_the_raws_size(self):
        seen = []
        old = P.bubble_remove_raw
        P.bubble_remove_raw = lambda c, s, n, work, **kw: seen.append((s, n, work, kw['box'])) or ({'name': 'fragment_1_1'}, None)
        try:
            r, why = P.bubble_remove(None, {}, 2, 1, box=[1, 2, 3, 4], work='/w')
        finally:
            P.bubble_remove_raw = old
        self.assertEqual(r, {'name': 'fragment_1_1'})
        self.assertEqual(seen, [(2, 1, '/w', [1, 2, 3, 4])])


if __name__ == '__main__':
    unittest.main()


class BubbleMarks(unittest.TestCase):
    """A drawn mark in a balloon (yeo p002's horseshoe icon) stays: the remover's fill leaves it, review sees it lost."""

    def caption(self):
        g = np.full((90, 400), 255, np.uint8)
        cv2.ellipse(g, (40, 45), (25, 32), 0, 180, 360, 0, 6)  # the icon: an arch taller than the letters
        cv2.line(g, (15, 45), (15, 78), 0, 6); cv2.line(g, (65, 45), (65, 78), 0, 6)
        for i in range(10):
            cv2.putText(g, 'AB', (90 + 30 * i, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
            cv2.putText(g, 'CD', (90 + 30 * i, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
        return g

    def test_the_icon_is_a_mark_the_letters_are_not(self):
        g = self.caption()
        m = P.bubble_marks(g, np.ones(g.shape, bool))
        self.assertIsNotNone(m)
        self.assertTrue(m[45:78, 10:70].any(), 'the icon is kept')
        self.assertFalse(m[:, 90:].any(), 'every letter goes')

    def test_outlined_letters_are_no_mark(self):
        # (light letters in a dark outline: the outlines touch, a block of them one piece with a light fill per letter;
        # specks around it)
        g = np.full((200, 260), 255, np.uint8)
        for r in range(3):
            for k in range(6):
                cv2.circle(g, (30 + 34 * k, 40 + 40 * r), 20, 0, -1)
                cv2.ellipse(g, (30 + 34 * k, 40 + 40 * r), (9, 13), 0, 0, 360, 230, -1)
        for x in range(5, 250, 40):
            g[190:194, x:x + 3] = 0
        self.assertIsNone(P.bubble_marks(g, np.ones(g.shape, bool)))

    def test_a_question_mark_under_dots_is_no_mark(self):
        # (Hiyoku p021's "...?": three dots and a "?", the "?" far taller than the dots; it was kept as a mark, half of it on the clean)
        g = np.full((120, 80), 255, np.uint8)
        for y in (12, 27, 42):
            cv2.circle(g, (40, y), 4, 0, -1)
        cv2.putText(g, '?', (28, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3)
        self.assertIsNone(P.bubble_marks(g, np.ones(g.shape, bool)))

    def test_a_laugh_of_syllables_with_dashes_is_no_mark(self):
        # (Hiyoku p012's «FU-WA-HA-HA-HA-HA!!» down the art: a solid hyphen after each syllable and the bangs' dots,
        # shorter than the letters, set their height, and FU and the HAs were kept as marks on the clean)
        g = np.full((560, 220), 255, np.uint8)
        for r, syl in enumerate(['FU', 'WA', 'HA', 'HA', 'HA', 'HA']):
            y = 80 + 85 * r
            cv2.putText(g, syl, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 2.4, 0, 9)
            if r < 5:
                g[y - 34:y - 18, 150:182] = 0
        for x in (150, 175):
            g[505:540, x:x + 10] = 0
            g[545:557, x:x + 12] = 0
        for y in range(10, 550, 30):
            g[y:y + 6, 205:208] = 0  # (specks of the screentone the fill reached)
        self.assertIsNone(P.bubble_marks(g, np.ones(g.shape, bool)))

    def test_letters_alone_have_no_mark(self):
        g = self.caption()
        g[:, :80] = 255
        self.assertIsNone(P.bubble_marks(g, np.ones(g.shape, bool)))


class CaptionMark(unittest.TestCase):
    """yeo p002: a horseshoe icon before a caption's letters is the item's mark, its text box starting at the letters."""

    def caption(self, icon=True):
        g = np.full((120, 900), 255, np.uint8)
        if icon:
            cv2.ellipse(g, (60, 60), (32, 38), 0, 180, 360, 0, 8)  # (an arch 2x a line's height)
            cv2.line(g, (28, 60), (28, 95), 0, 8); cv2.line(g, (92, 60), (92, 95), 0, 8)
        for k in range(10):
            cv2.rectangle(g, (140 + 60 * k, 40), (180 + 60 * k, 78), 0, -1)  # (letters, 38 px tall)
        it = {'kind': 'balloon', 'text_box': [20, 20, 760, 100], 'lines': [[140, 40, 721, 79]]}
        return g, it

    def test_icon(self):
        g, it = self.caption()
        mark, x0 = P.caption_mark(g, it)
        self.assertLessEqual(mark[0], 25)
        self.assertLess(mark[2], 100)
        self.assertTrue(mark[2] < x0 < 140)

    def test_letters_alone(self):
        g, it = self.caption(icon=False)
        self.assertIsNone(P.caption_mark(g, it))

    def test_off_marks(self):
        z = np.full((100, 100), 255, np.uint8)
        P.off_marks(z, [[10, 10, 20, 20]], 2)
        self.assertEqual(z[30, 30], 0)
        self.assertEqual(z[50, 50], 255)
