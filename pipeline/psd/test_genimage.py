"""genimage.py's pure parts: the model list and bringing a model's small picture back to the page's size."""
import os, sys, unittest
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import genimage  # noqa: E402


class Merge(unittest.TestCase):
    def test_only_what_the_model_changed_comes_back_and_the_rest_keeps_its_detail(self):
        rng = np.random.default_rng(1)
        page = rng.integers(60, 200, (900, 600, 3), dtype=np.uint8)   # a detailed page (noise the model would blur)
        cv2.putText(page, 'TITLE', (80, 450), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 12)
        letters = page.max(axis=2) == 0
        # the model: a third of the size, the title painted over with flat grey, everything else just resampled
        small = cv2.resize(page, (200, 300), interpolation=cv2.INTER_AREA)
        cv2.rectangle(small, (20, 115), (185, 160), (128, 128, 128), -1)
        merged, mask = genimage.merge_changes(page, small)
        self.assertEqual(merged.shape, page.shape)
        far = (slice(700, 900), slice(0, 600))
        self.assertTrue(np.array_equal(merged[far], page[far]), 'untouched areas keep the page pixels exactly')
        self.assertGreater(mask[letters].mean(), 200, 'the letters are taken from the model')
        self.assertLess(abs(float(merged[letters].mean()) - 128), 25, 'and they come back painted over')

    def test_the_three_models_and_their_costs(self):
        self.assertEqual(set(genimage.MODELS), {'nano-banana', 'nano-banana-pro', 'gpt-image'})
        for m in genimage.MODELS.values():
            self.assertTrue(m['id'] and m['label'] and m['usd'] > 0)


if __name__ == '__main__':
    unittest.main()
