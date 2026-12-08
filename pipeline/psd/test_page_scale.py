"""A page that isn't a whole number of times its raw: what its scale gives the tools."""
import unittest

import numpy as np

import page


class PageScale(unittest.TestCase):
    def test_a_whole_page_is_as_it_always_was(self):
        for w, r, s in ((1000, 1000, 1), (2000, 1000, 2), (4000, 1000, 4)):
            got = page.page_scale(w, r)
            self.assertIs(type(got), int)
            self.assertEqual(got, s)

    def test_whole_numbers_stay_whole(self):
        s = page.page_scale(1120, 918)
        self.assertAlmostEqual(float(s), 1.22004, places=4)
        for v in (15 * s, s * 15, 2 * s + 1, 15 * s | 1, s + 3, 3 + s, 9 - s, s - 1):
            self.assertIs(type(v), int)
        self.assertEqual(int(100 * s), 122)
        self.assertEqual(1 * page.page_scale(300, 1000), 1, "a kernel is never 0")
        self.assertEqual(0 * s, 0)
        self.assertIsInstance(1.5 * s, float)
        self.assertAlmostEqual(1.5 * s, 1.83006, places=4)
        self.assertAlmostEqual(366 / s, 300.0, places=1)

    def test_the_tools_with_it(self):
        s = page.page_scale(1120, 918)
        shape = (1532, 1120)
        zone = page.zone_mask([[100, 200, 300, 400]], s, shape)
        ys, xs = np.nonzero(zone)
        self.assertEqual((int(xs.min()), int(ys.min())), (122, 244))
        self.assertLessEqual(abs(int(xs.max()) - 366), 1)
        self.assertTrue(page.off_marks(zone, [[150, 250, 160, 260]], s)[int(255 * 1.22), int(155 * 1.22)] == 0)

    def test_the_size_a_new_base_gives(self):
        # (a person's image: whole times the raw or fitted; a worker's result carries take_size in the op, read at rebase)
        self.assertEqual(page.page_size_for((4046, 2957), (8092, 5914)), (5914, 8092))
        self.assertIsNone(page.page_size_for((4046, 2957), (4936, 3608)))


if __name__ == '__main__':
    unittest.main()
