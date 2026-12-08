"""System windows (a manhwa's «Quest Info» box): page.system_windows reads one item per section, flow letters each in its part
of the window with the work's SISTEMA tag. A synthetic window drawn with PIL (frame, title, a divider, three bullet lines, a note),
read by the code (detect_found, the OCR's lines given as the drawing put them)."""
import os, sys, types, unittest
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flow  # noqa: E402
import page  # noqa: E402
import script  # noqa: E402
import translate  # noqa: E402

FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


def drawn(window=True, art=False, divider=True, note=True):
    """A page with a framed window (or the same lines on the page), -> (BGR image, the OCR's lines as drawn)."""
    im = Image.new('RGB', (800, 1100), (235, 235, 235))
    d = ImageDraw.Draw(im)
    if window:
        d.rectangle([100, 200, 700, 760], fill=(255, 255, 255), outline=(20, 40, 90), width=6)
    if art:
        rng = np.random.default_rng(3)
        for _ in range(120):
            x, y = rng.integers(110, 690), rng.integers(500, 750)
            d.line([x, y, x + rng.integers(-60, 60), y + rng.integers(-40, 40)], fill=(40, 40, 40), width=2)
    f, fb = ImageFont.truetype(FONT, 34), ImageFont.truetype(FONT, 30)
    lines = []

    def put(x, y, s, font):
        d.text((x, y), s, fill=(10, 10, 10), font=font)
        lines.append({'box': list(d.textbbox((x, y), s, font=font)), 'text': s})
    put(300, 240, 'QUEST INFO', f)
    if divider:
        d.line([130, 310, 670, 310], fill=(20, 40, 90), width=3)
    put(140, 360, '- DEFEAT 10 GOBLINS', fb)
    put(140, 410, '- FIND THE LOST SWORD', fb)
    put(140, 460, '- RETURN TO THE VILLAGE', fb)
    if note:
        put(140, 620, 'TIME LIMIT: 3 DAYS', fb)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR), lines


def read(img, lines):
    items, _ = page.detect_found(img, [dict(x) for x in lines], None, True)
    return page.system_windows(items, img)


class Reading(unittest.TestCase):
    def test_a_window_is_one_item_per_section(self):
        img, lines = drawn()
        got = read(img, lines)
        self.assertEqual([it['text'] for it in got], ['QUEST INFO', '- DEFEAT 10 GOBLINS\n- FIND THE LOST SWORD\n- RETURN TO THE VILLAGE', 'TIME LIMIT: 3 DAYS'])
        self.assertTrue(all(it['system'] and it['kind'] == 'on_art' for it in got))
        # (each section's part of the window: inside the frame, one under the other, its letters inside it, the raw's margin kept)
        for a, b in zip(got, got[1:]):
            self.assertLessEqual(a['box'][3], b['box'][1] + 1)
        for it in got:
            bx, tb = it['box'], it['text_box']
            self.assertTrue(100 < bx[0] <= tb[0] and tb[2] <= bx[2] < 700 and bx[1] <= tb[1] and tb[3] <= bx[3], it)
            self.assertEqual(it['window'], got[0]['window'])
        # (the divider under the title is where the title's part ends)
        self.assertAlmostEqual(got[0]['box'][3], 310, delta=4)

    def test_one_block_of_the_layout_model_is_cut_the_same(self):
        img, lines = drawn()
        bs = [x['box'] for x in lines]
        block = {'kind': 'balloon', 'box': [106, 206, 694, 754], 'balloon_box': [106, 206, 694, 754], 'text_box': page.ocr.union(bs),
                 'lines': bs, 'text': '\n'.join(x['text'] for x in lines), 'quads': []}
        got = page.system_windows([block], img)
        self.assertEqual(len(got), 3)
        self.assertTrue(all('balloon_box' not in it for it in got))

    def test_not_a_window(self):
        # (the same lines with no frame, a frame over a drawing, a framed caption of two paragraphs and no divider)
        for kw in ({'window': False}, {'art': True}, {'divider': False, 'note': False}):
            img, lines = drawn(**kw)
            items, _ = page.detect_found(img, [dict(x) for x in lines], None, True)
            self.assertEqual(page.system_windows(items, img), items, kw)


class Lettering(unittest.TestCase):
    def test_the_sistema_tag_and_role(self):
        names = [t['name'] for t in script.tags('/nonexistent')]
        self.assertIn('SISTEMA', names)
        self.assertEqual(script.role_fonts('/nonexistent')['system'], 'Fuentes CON TILDE/Roboto-Medium.ttf')
        img, lines = drawn()
        sec = read(img, lines)
        self.assertEqual({flow.item_role(it) for it in sec}, {'system'})
        tags = script.tags('/nonexistent')
        self.assertEqual({translate.item_tag(it, tags) for it in sec}, {'SISTEMA'})
        self.assertIn(' system ', translate.item_line(dict(sec[0], n=1), tags, 1.0))

    def test_saved_tags_get_sistema(self):
        import json, tempfile
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, '.capikoma'))
            json.dump({'tags': [{'name': 'TEXTO', 'role': 'dialogue', 'font': 'a.ttf'}, {'name': 'SISTEMA', 'role': 'note', 'font': 'b.ttf'}]},
                      open(script.tags_path(d), 'w'))
            got = script.tags(d)
            self.assertEqual([(t['name'], t['role']) for t in got], [('TEXTO', 'dialogue'), ('SISTEMA', 'note'), ('SISTEMA 2', 'system')])

    def test_each_section_is_typed_in_its_part(self):
        img, lines = drawn()
        sec = read(img, lines)
        pg_ = types.SimpleNamespace(raw=img, W=img.shape[1], H=img.shape[0])
        # (the title centred, the list and the note from the raw's left edge)
        self.assertEqual([flow.left_aligned(it) for it in sec], [False, True, True])
        spanish = ['INFORMACIÓN DE LA MISIÓN', '- DERROTA A 10 GOBLINS\n- ENCUENTRA LA ESPADA PERDIDA\n- REGRESA A LA ALDEA', 'TIEMPO LÍMITE: 3 DÍAS']
        for it, es in zip(sec, spanish):
            area = flow.text_area(pg_, it)
            self.assertEqual(area, it['box'])
            got = page.best_layout(es.replace('\n', ' '), FONT, area[2] - area[0], area[3] - area[1], 60)
            self.assertIsNotNone(got, es)
            # (fitted near the raw's size: the window's part has room for it, no other section's)
            raw_h = it['lines'][0][3] - it['lines'][0][1]
            self.assertGreaterEqual(got[0] * 0.72, 0.8 * raw_h, (es, got))


if __name__ == '__main__':
    unittest.main()
