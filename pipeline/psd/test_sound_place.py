import unittest

import cv2
import numpy as np

import flow
import hints


def block_letters(size=(400, 700), x0=80, y0=80, h=240, light_halo=False, ground=255):
    """Three solid dark block letters (an O with its hole among them) on a light ground, or ringed in a white halo on a dark one."""
    g = np.full(size, ground, np.uint8)
    boxes = [(x0, y0, x0 + 120, y0 + h), (x0 + 160, y0, x0 + 300, y0 + h), (x0 + 340, y0, x0 + 460, y0 + h)]
    if light_halo:
        for a, b, c, d in boxes:
            cv2.rectangle(g, (a - 14, b - 14), (c + 14, d + 14), 255, -1)
    for a, b, c, d in boxes:
        cv2.rectangle(g, (a, b), (c, d), 10, -1)
    a, b, c, d = boxes[1]
    cv2.rectangle(g, (a + 45, b + 40), (c - 45, d - 40), 255 if not light_halo else 255, -1)  # the O's hole
    return g, boxes


class DarkLettersAreNotOutlined(unittest.TestCase):
    def test_a_solid_letters_counter_is_no_fill(self):
        # (Fire Punch p001's "THOK": its O's hole read as the letters, 166 px of letters 360 tall)
        g, boxes = block_letters()
        a, b, c, d = boxes[1]
        fill = np.zeros(g.shape, np.uint8)
        fill[b + 40:d - 40, a + 45:c - 45] = 1
        self.assertTrue(hints.dark_letters(g, {'fill': fill, 'width': 1.0}))

    def test_dark_letters_in_a_white_halo(self):
        # (p010's black "SMEK" ringed in white on the hair: the halo is no letters' fill)
        g, boxes = block_letters(ground=30, light_halo=True)
        fill = ((g > 200)).astype(np.uint8)
        fill[[0, -1], :] = 0
        fill[:, [0, -1]] = 0
        self.assertTrue(hints.dark_letters(g, {'fill': fill, 'width': 2.0}))

    def test_light_letters_in_a_thin_outline_are_outlined(self):
        g = np.full((300, 600), 128, np.uint8)
        fill = np.zeros(g.shape, np.uint8)
        for x in (80, 260, 440):
            cv2.rectangle(g, (x - 3, 77), (x + 83, 223), 0, -1)
            cv2.rectangle(g, (x, 80), (x + 80, 220), 255, -1)
            fill[80:221, x:x + 81] = 1
        self.assertFalse(hints.dark_letters(g, {'fill': fill, 'width': 3.0}))


def tilted_word(turn=-8.0):
    """A long dark word turned `turn` degrees (- rises to the right) on white, its box."""
    g = np.full((500, 900), 255, np.uint8)
    for k in range(5):
        cv2.rectangle(g, (150 + 110 * k, 200), (230 + 110 * k, 300), 15, -1)
    g = cv2.warpAffine(g, cv2.getRotationMatrix2D((450, 250), -turn, 1.0), (900, 500), borderValue=255)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), [130, 120, 760, 380]


class SoundStart(unittest.TestCase):
    def test_a_word_starts_at_its_left_end_along_its_turn(self):
        raw, box = tilted_word(-8.0)
        start, u, length, ink = flow.word_axis(raw, box)
        self.assertAlmostEqual(np.degrees(np.arctan2(u[1], u[0])), -8.0, delta=1.5)
        self.assertLess(abs(start[0] - ink[0]), 12)
        self.assertGreater(length, 500)

    def test_a_turned_lines_length_from_its_bounds(self):
        a = np.radians(10)
        w, h = 400, 80
        W, H = w * np.cos(a) + h * np.sin(a), w * np.sin(a) + h * np.cos(a)
        self.assertAlmostEqual(flow.turned_length([0, 0, W, H], (np.cos(a), np.sin(a))), w, delta=1)
        self.assertIsNone(flow.turned_length([0, 0, W, H], (np.cos(np.radians(44)), np.sin(np.radians(44)))))

    def test_a_move_kept_inside(self):
        self.assertEqual(flow.inside_by(-50, 100, 300, 80, 500), -20)
        self.assertEqual(flow.inside_by(10, 100, 300, 80, 500), 10)
        self.assertEqual(flow.inside_by(0, 0, 600, 80, 500), 290 - 300)

    def test_a_longer_word_runs_from_the_raws_start(self):
        # (¡FRUF! for "SWF": its room from where SWF starts, not about SWF's middle and past the panel's left edge)
        raw, box = tilted_word(0.0)
        it = {'text_box': box}
        area = flow.sfx_room(it, list(box), '¡FRUFFFFFFF!', cv2.__file__ and '/nonexistent.ttf', 120)
        self.assertEqual(area, list(box))  # (no font: as it was)
        import glob
        fonts = glob.glob('/usr/share/fonts/**/*.ttf', recursive=True)
        if not fonts:
            self.skipTest('no font on this machine')
        got = flow.sfx_room(it, list(box), '¡FRUFFFFFFF!', fonts[0], 120, raw=raw)
        start = flow.word_axis(raw, box)[0]
        self.assertGreater(got[2] - got[0], box[2] - box[0])
        self.assertAlmostEqual(got[0], start[0], delta=2)


if __name__ == '__main__':
    unittest.main()


class LettersRow(unittest.TestCase):
    def test_a_word_stepping_down_has_its_tops_slope(self):
        # (Fire Punch p001's THOK: four tall upright letters, each lower than the one before, their feet off the page)
        import flow
        m = np.zeros((500, 600), np.uint8)
        for k, x in enumerate((40, 170, 300, 430)):
            m[20 + 60 * k:500, x:x + 90] = 1
        a = flow.letters_row(m)
        self.assertAlmostEqual(a, np.degrees(np.arctan(60 / 130)), delta=1.0)
        self.assertIsNone(flow.letters_row(m[:, :250]), 'two letters are no row')
