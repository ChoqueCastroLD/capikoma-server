import json, os, tempfile, unittest

import numpy as np
from PIL import Image

import optimize as o


def page(w=300, h=420, color=True, seed=1):
    """A page-like picture: white, black lines, a gray tone, noise in one panel (a scan's)."""
    rng = np.random.default_rng(seed)
    a = np.full((h, w, 3), 255, np.uint8)
    a[40:44, :] = 0
    a[:, 150:153] = 0
    a[60:200, 10:140] = 180
    a[220:400, 160:290] = rng.integers(60, 200, (180, 130, 1), dtype=np.uint8)
    if color:
        a[250:300, 20:120] = (200, 30, 40)
    return Image.fromarray(a)


class Optimize(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.dir)

    def src(self, im, name='p001.png'):
        p = os.path.join(self.dir, name)
        im.save(p)
        return p

    def test_each_format_keeps_the_size_and_the_bar(self):
        im = page()
        for fmt in o.FORMATS:
            r = o.optimize(im, fmt)
            back = Image.open(__import__('io').BytesIO(r['data']))
            self.assertEqual(back.size, im.size, fmt)
            ok, p, s = o.passes(np.asarray(im), np.asarray(back.convert('RGB')))
            self.assertTrue(ok, (fmt, p, s, r['how']))

    def test_png_is_the_same_pixels(self):
        im = page()
        r = o.optimize(im, 'png')
        self.assertTrue(r['how'].startswith('sin pérdida'))
        back = Image.open(__import__('io').BytesIO(r['data'])).convert('RGB')
        self.assertTrue(np.array_equal(np.asarray(back), np.asarray(im)))

    def test_a_gray_page_goes_as_gray(self):
        im = page(color=False)
        r = o.optimize(im, 'png')
        self.assertEqual(Image.open(__import__('io').BytesIO(r['data'])).mode in ('L', 'P'), True)
        self.assertTrue(np.array_equal(np.asarray(Image.open(__import__('io').BytesIO(r['data'])).convert('RGB')), np.asarray(im)))

    def test_jpg_is_progressive(self):
        r = o.optimize(page(), 'jpg')
        self.assertTrue(Image.open(__import__('io').BytesIO(r['data'])).info.get('progressive'))

    def test_a_loss_below_the_bar_fails(self):
        a = np.asarray(page())
        b = a.copy()
        b[::2] = b[::2] // 2
        self.assertFalse(o.passes(a, b)[0])
        self.assertTrue(o.passes(a, a)[0])
        self.assertEqual(o.passes(a, a[:-1])[0], False)

    def test_ssim_in_strips_is_ssim_whole(self):
        a = np.asarray(page())
        b = np.clip(a.astype(int) + np.random.default_rng(2).integers(-6, 7, a.shape), 0, 255).astype(np.uint8)
        self.assertAlmostEqual(o.ssim(a, b, strip=64), o.ssim(a, b, strip=4096), places=6)

    def test_the_file_is_written_beside_and_the_source_untouched(self):
        src = self.src(page())
        before = open(src, 'rb').read()
        dst = os.path.join(self.dir, 'out', 'p001.webp')
        r = o.optimize_file(src, dst, 'webp')
        self.assertEqual(open(src, 'rb').read(), before)
        self.assertEqual(r['after'], os.path.getsize(dst))
        self.assertEqual(r['before'], len(before))
        self.assertEqual(Image.open(dst).size, (300, 420))
        self.assertEqual([f for f in os.listdir(os.path.dirname(dst)) if f.endswith('.part')], [])
        self.assertEqual(o.read_record(dst)['after'], r['after'])
        self.assertTrue(o.optimize_file(src, dst, 'webp').get('kept'))
        self.assertFalse(o.optimize_file(src, dst, 'webp', force=True).get('kept'))
        self.assertFalse(o.optimize_file(src, os.path.join(self.dir, 'out', 'p001.png'), 'png').get('kept'))

    def test_a_chapter_makes_again_only_what_changed(self):
        srcs = [self.src(page(seed=i), f'p00{i}.png') for i in (1, 2)]
        plan = {'format': 'webp', 'jobs': 2,
                'pages': [{'page': f'p00{i}', 'src': s, 'dst': os.path.join(self.dir, 'pub', f'p00{i}.webp')} for i, s in zip((1, 2), srcs)]}
        said = []
        r = o.optimize_chapter(plan, said.append)
        self.assertEqual(sorted(r['pages']), ['p001', 'p002'])
        self.assertEqual(r['before'], sum(os.path.getsize(s) for s in srcs))
        self.assertEqual(r['after'], sum(v['after'] for v in r['pages'].values()))
        self.assertEqual(json.loads(said[-1])['done'], 2)
        # the same: nothing made; p002's render changed: only it
        said.clear()
        o.optimize_chapter(plan, said.append)
        self.assertEqual([json.loads(s).get('page') for s in said], [None])
        page(seed=9).save(srcs[1])
        os.utime(srcs[1], ns=(1, 1))
        said.clear()
        o.optimize_chapter(plan, said.append)
        self.assertEqual([json.loads(s).get('page') for s in said], [None, 'p002'])

    def test_a_cut_run_keeps_what_it_made(self):
        srcs = [self.src(page(seed=i), f'p00{i}.png') for i in (1, 2)]
        plan = {'format': 'webp', 'jobs': 1,
                'pages': [{'page': f'p00{i}', 'src': s, 'dst': os.path.join(self.dir, 'pub', f'p00{i}.webp')} for i, s in zip((1, 2), srcs)]}
        o.optimize_chapter(dict(plan, pages=plan['pages'][:1]), lambda s: None)
        said = []
        o.optimize_chapter(plan, said.append)
        self.assertEqual([json.loads(s).get('page') for s in said], [None, 'p002'])
        self.assertEqual(json.loads(said[0])['done'], 1)


if __name__ == '__main__':
    unittest.main()
