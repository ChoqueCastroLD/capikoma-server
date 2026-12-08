"""typeset.py on a page that isn't a whole number of times its raw (a raw reduced to its real size and upscaled 2x:
0.62; or 1.5x): the text is laid out in page px and its size comes back in raw px, like on a whole page."""
import json, os, shutil, subprocess, sys, tempfile, unittest
from unittest import mock

import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
TYPESET = os.path.join(HERE, '..', 'skills', 'manga-type', 'scripts', 'typeset.py')
DEJAVU = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'


def raw_page(letters=True, W=600, H=400):
    """A white page with an ellipse balloon and two lines of black letters in it (the clean: without them)."""
    im = Image.new('RGB', (W, H), 'white'); d = ImageDraw.Draw(im)
    d.ellipse((150, 100, 450, 300), outline='black', width=4)
    f = ImageFont.truetype(DEJAVU, 26)
    if letters:
        d.text((300, 185), 'HELLO THERE', font=f, fill='black', anchor='mm')
        d.text((300, 218), 'MY FRIEND', font=f, fill='black', anchor='mm')
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


@unittest.skipUnless(os.path.exists(DEJAVU), 'no DejaVu here')
class Scale(unittest.TestCase):
    def steps(self, k):
        d = tempfile.mkdtemp(prefix='tscale-'); self.addCleanup(shutil.rmtree, d)
        raw = raw_page(); rp, pp, jp, out = (os.path.join(d, n) for n in ('raw.png', 'page.png', 'in.json', 'out.json'))
        cv2.imwrite(rp, raw)
        cv2.imwrite(pp, cv2.resize(raw_page(False), (round(raw.shape[1] * k), round(raw.shape[0] * k)), interpolation=cv2.INTER_CUBIC))
        json.dump({'font': DEJAVU, 'size': 30, 'items': [{'box': [190, 165, 410, 235], 'text': 'HOLA AHÍ, MI AMIGO'}]}, open(jp, 'w', encoding='utf-8'))
        r = subprocess.run([sys.executable, TYPESET, 'es', 't01', 'p001', '--steps', out, '--page', pp, '--raw', rp, '--json', jp],
                           capture_output=True, text=True, cwd=d, env=dict(os.environ, MANGA_ROOT=d))
        self.assertEqual(r.returncode, 0, r.stderr[-600:])
        with open(out, encoding='utf-8') as f:
            return json.load(f)

    def test_a_page_narrower_than_its_raw(self):
        d = self.steps(0.62)
        it = d['items'][0]
        self.assertNotIn('error', it)
        self.assertAlmostEqual(d['scale'], 372 / 600, places=3)
        create = dict(it['steps'])['type.create']
        self.assertLess(abs(create['x'] - 300 * d['scale']), 12)  # the balloon's middle, in page px
        base = self.steps(1)['items'][0]['size']
        self.assertLess(abs(it["size"] - base) / base, 0.05)  # the same size in raw px

    def test_one_and_a_half(self):
        d = self.steps(1.5)
        it = d['items'][0]
        self.assertNotIn('error', it)
        self.assertEqual(d['scale'], 1.5)
        self.assertLess(abs(dict(it['steps'])['type.create']['x'] - 450), 12)  # was laid out at 1x: on the raw's place
        base = self.steps(1)['items'][0]['size']
        self.assertLess(abs(it["size"] - base) / base, 0.05)

    def test_whole_pages_stay_whole(self):
        self.assertIsInstance(self.steps(2)['scale'], int)

    def test_a_turned_text_leaves_the_next_ones_alone(self):
        # (banco-calidad p100: a text with `rotate` left `px` a number, and the next text failed «'int' object is not callable»)
        d = tempfile.mkdtemp(prefix='tturn-'); self.addCleanup(shutil.rmtree, d)
        raw = raw_page(); rp, pp, jp, out = (os.path.join(d, n) for n in ('raw.png', 'page.png', 'in.json', 'out.json'))
        cv2.imwrite(rp, raw); cv2.imwrite(pp, raw_page(False))
        items = [{'box': [190, 165, 410, 200], 'text': 'HOLA', 'rotate': 8}, {'box': [190, 205, 410, 235], 'text': 'AMIGO'}]
        json.dump({'font': DEJAVU, 'size': 30, 'items': items}, open(jp, 'w', encoding='utf-8'))
        r = subprocess.run([sys.executable, TYPESET, 'es', 't01', 'p001', '--steps', out, '--page', pp, '--raw', rp, '--json', jp],
                           capture_output=True, text=True, cwd=d, env=dict(os.environ, MANGA_ROOT=d))
        self.assertEqual(r.returncode, 0, r.stderr[-600:])
        with open(out, encoding='utf-8') as f:
            got = json.load(f)['items']
        self.assertEqual([('error' in it) for it in got], [False, False], got)


class Failed(unittest.TestCase):
    def test_the_error_says_where_and_the_scale(self):
        sys.path.insert(0, HERE)
        import page
        d = tempfile.mkdtemp(prefix='tfail-'); self.addCleanup(shutil.rmtree, d); os.makedirs(os.path.join(d, 'manga-type'))
        ts = os.path.join(d, 'manga-type', 'typeset.py')
        open(ts, 'w').write('S = 0\nx = 1\nprint(x / S)\n')
        rp, pp = os.path.join(d, 'raw.png'), os.path.join(d, 'page.png')
        cv2.imwrite(rp, np.zeros((10, 2895, 3), np.uint8)); cv2.imwrite(pp, np.zeros((6, 1804, 3), np.uint8))
        with mock.patch.object(page, 'TYPESET', ts), mock.patch.object(page, 'proj_dir', lambda p: d):
            with self.assertRaises(SystemExit) as e:
                page.typeset_here('w', 't01', 'p001', 'es', os.path.join(d, 'in.json'), pp, rp)
        said = str(e.exception.code)
        self.assertIn('ZeroDivisionError: division by zero at typeset.py:3 `print(x / S)`', said)
        self.assertIn('1804 px wide over a raw of 2895 (x0.62)', said)
        self.assertIn('Hint:', said)

    def test_a_tools_error_says_where(self):
        sys.path.insert(0, HERE)
        import agent
        try:
            s = 0
            print(1 / s)
        except ZeroDivisionError as e:
            said = agent.where_of(e)
        self.assertIn('ZeroDivisionError at test_typeset_scale.py:', said)
        self.assertIn('`print(1 / s)`', said)

    def test_a_page_at_062_of_its_raw_has_a_scale(self):
        sys.path.insert(0, HERE)
        import page
        s = page.page_scale(1804, 2895)
        self.assertAlmostEqual(float(s), 0.623, places=3)
        self.assertEqual(4 * s, 2)  # (a kernel stays whole)


if __name__ == '__main__':
    unittest.main()
