import os, sys, unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import letters


def page_with(text_at, size=1.6, thick=3):
    img = np.full((400, 400, 3), 255, np.uint8)
    for text, (x, y) in text_at:
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), thick)
    return img


class Measure(unittest.TestCase):
    def test_a_tight_box_keeps_the_letters_it_cuts(self):
        img = page_with([('I...', (150, 200))])
        ys, xs = np.nonzero(img[:, :, 0] < 128)
        # the box hugs the ink: every letter touches its edge
        _, org = letters.measure(img, [xs.min() + 2, ys.min() + 2, xs.max() - 2, ys.max() - 2])
        self.assertIsNotNone(org)
        self.assertGreater(org['cap'], 0.8 * (ys.max() - ys.min()))

    def test_an_outline_around_the_box_is_not_lettering(self):
        img = page_with([('AB', (160, 210))])
        cv2.ellipse(img, (190, 195), (90, 60), 0, 0, 360, (0, 0, 0), 3)
        _, org = letters.measure(img, [150, 170, 240, 220])
        self.assertLess(org['w'], 100)

    def test_no_ink(self):
        img = np.full((100, 100, 3), 255, np.uint8)
        self.assertIsNone(letters.measure(img, [10, 10, 60, 60])[1])


class Harmonize(unittest.TestCase):
    def org(self, cap, lines=1):
        return {'cap': cap, 'pitch': cap * 1.4, 'lines': lines, 'cx': 0, 'cy': 0, 'w': 10}

    def test_a_tiny_balloon_text_takes_the_usual_size(self):
        orgs = [self.org(30), self.org(32), self.org(31), self.org(6)]
        letters.harmonize(orgs, [True] * 4)
        self.assertEqual(orgs[3]['cap'], 31)

    def test_a_balloon_measured_on_the_sign_behind_takes_the_usual_size(self):
        orgs = [self.org(30), self.org(32), self.org(31), self.org(90, lines=3)]
        letters.harmonize(orgs, [True] * 4)
        self.assertEqual(orgs[3]['cap'], 32)  # (the middle of the four)
        self.assertAlmostEqual(orgs[3]['pitch'], 32 * 1.4)

    def test_free_texts_keep_their_size(self):
        orgs = [self.org(30), self.org(32), self.org(31), self.org(6)]
        letters.harmonize(orgs, [True, True, True, False])
        self.assertEqual(orgs[3]['cap'], 6)

    def test_too_few_blocks_change_nothing(self):
        orgs = [self.org(30), self.org(6)]
        letters.harmonize(orgs, [True, True])
        self.assertEqual(orgs[1]['cap'], 6)


if __name__ == '__main__':
    unittest.main()
