"""fontpick.py's measuring and grouping on synthetic lettering (no fonts library, no AI)."""
import os, sys, unittest
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fontpick  # noqa: E402


def page(fill, outline=None, ground=(250, 250, 250)):
    img = np.full((300, 700, 3), ground, np.uint8)
    letters = np.zeros((300, 700), np.uint8)
    for k, word in enumerate(('HOW NOW', 'DEAD')):
        cv2.putText(letters, word, (60, 120 + k * 90), cv2.FONT_HERSHEY_DUPLEX, 2.6, 255, 9)
    if outline:
        img[cv2.dilate(letters, np.ones((9, 9), np.uint8)) > 0] = outline   # a 4 px dark ring
    img[letters > 0] = fill
    return img


LINES = [[50, 50, 520, 140], [50, 140, 380, 230]]  # raw px = page px here (s = 1)


class Measure(unittest.TestCase):
    def test_a_yellow_letter_with_a_dark_outline_is_outlined_and_yellow(self):
        st = fontpick.measure_block(page((40, 230, 240), (20, 20, 20)), LINES, [50, 50, 520, 230], 1)
        self.assertIsNotNone(st.get('stroke'), 'outlined')
        r, g, b = st['color']
        self.assertTrue(r > 200 and g > 200 and b < 90, f'yellow, not the outline: {st["color"]}')
        self.assertGreater(st['stroke']['size'], 2)
        self.assertLess(int(st['stroke']['color'][1:3], 16), 80, 'a dark outline')

    def test_plain_black_letters_are_not_outlined(self):
        st = fontpick.measure_block(page((10, 10, 10)), LINES, [50, 50, 520, 230], 1)
        self.assertIsNone(st.get('stroke'), 'the anti-aliased rim is not an outline')
        self.assertLess(max(st['color']), 60)
        self.assertEqual(st['lines'], 2)
        self.assertGreater(st['pitch'], st['cap'], 'line pitch above the letter height')


class Grouping(unittest.TestCase):
    def test_outlined_shouts_of_two_colours_share_a_font_but_not_with_plain_text(self):
        a = {'stroke': {'size': 2}, 'color': [245, 240, 50], 'cap': 17, 'sw': 0.22}
        b = {'stroke': {'size': 2}, 'color': [243, 188, 34], 'cap': 26, 'sw': 0.23}
        c = {'color': [0, 0, 0], 'cap': 17, 'sw': 0.22}
        self.assertEqual(fontpick.group_styles([a, b, c]), [[0, 1], [2]])


class BlankGlyphs(unittest.TestCase):
    def test_a_real_font_draws_its_letters(self):
        f = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
        self.assertEqual(fontpick.blank_glyphs(f, 'ÁÉÍ ÑO'), '')


class Harmonize(unittest.TestCase):
    def test_a_member_measured_far_smaller_takes_the_groups_style(self):
        st = [{'cap': 11, 'color': [100, 20, 20], 'pitch': 14}, {'cap': 10, 'color': [90, 20, 20], 'pitch': 13},
              {'cap': 4, 'color': [5, 5, 5], 'pitch': 6}, {'cap': 12, 'color': [95, 25, 20], 'pitch': 15}]
        fontpick.harmonize_group(st, [0, 1, 2, 3])
        self.assertEqual(st[2]['cap'], 11)
        self.assertEqual(st[2]['color'], [100, 20, 20])


class ItemStyle(unittest.TestCase):
    def test_the_raws_pitch_over_letter_height_is_kept_whatever_the_fonts_units(self):
        f = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
        it = fontpick.item_style({'font': f, 'text': 'HOLA', 'style': {'cap': 10, 'pitch': 18, 'lines': 3}}, f)
        self.assertAlmostEqual(it['leading'] * it['size'] / 10, 1.8, places=2)

    def test_a_pitch_measured_wrong_is_kept_readable(self):
        # a pitch measured at half the line (lines set on top of each other): at least PITCH_MIN letter heights; the
        # raw's own pitch (1.3) is kept as it is
        f = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
        it = fontpick.item_style({'font': f, 'text': 'AQUÍ ESTÁ', 'style': {'cap': 10, 'pitch': 6, 'lines': 3}}, f)
        self.assertAlmostEqual(it['leading'] * it['size'] / 10, fontpick.PITCH_MIN, places=2)
        it = fontpick.item_style({'font': f, 'text': 'AQUÍ ESTÁ', 'style': {'cap': 10, 'pitch': 13, 'lines': 3}}, f)
        self.assertAlmostEqual(it['leading'] * it['size'] / 10, 1.3, places=2)


class Memory(unittest.TestCase):
    def test_a_style_seen_before_takes_the_same_font(self):
        import tempfile
        p = os.path.join(tempfile.mkdtemp(), 'work.json')
        yellow = {'stroke': {'size': 2}, 'color': [245, 240, 50], 'cap': 17, 'sw': 0.22, 'slant': 0}
        red = {'color': [84, 26, 24], 'cap': 7, 'sw': 0.22, 'slant': 0}
        fontpick.save_memory(p, [(yellow, 'X.ttf', 'shout'), (red, 'S.ttf', 'sound')])
        mem = fontpick.load_memory(p)
        self.assertEqual(fontpick.remembered(mem, dict(yellow, cap=19, color=[240, 236, 60]), 'shout'), 'X.ttf')
        self.assertIsNone(fontpick.remembered(mem, dict(yellow), 'dialogue'), 'another role')
        self.assertIsNone(fontpick.remembered(mem, {'color': [5, 5, 5], 'cap': 8, 'sw': 0.22, 'slant': 0}, 'sound'), 'black is not the dark red')


class Tilt(unittest.TestCase):
    def test_a_tilted_word_reads_its_angle_and_a_level_one_none(self):
        g = np.zeros((200, 400), np.uint8)
        cv2.putText(g, 'HAHAH', (40, 130), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 255, 8)
        self.assertLess(abs(fontpick.line_angle(g > 0)), 1, 'level')
        M = cv2.getRotationMatrix2D((200, 100), 15, 1.0)  # counter-clockwise on screen
        t = cv2.warpAffine(g, M, (400, 200)) > 0
        ys, xs = np.nonzero(t); t = t[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        self.assertAlmostEqual(fontpick.line_angle(t), -15, delta=3)

    def test_lean_classes(self):
        self.assertEqual(fontpick.lean_class([{'slant': 22}, {'slant': -20}, {'slant': 24}]), 'italic')
        self.assertEqual(fontpick.lean_class([{'slant': 0}, {'slant': 2}]), 'upright')


class LineText(unittest.TestCase):
    def test_the_ocr_line_takes_the_source_words_with_their_spaces(self):
        self.assertEqual(fontpick.line_text('IFIFELT', 'IF I FELT LIKE IT, HYAHAH!'), 'IF I FELT')
        self.assertEqual(fontpick.line_text('yOU\'RE', "YOU'RE PERCEPTIVE... BUT"), "YOU'RE")


class Weight(unittest.TestCase):
    """The raw's stroke weight against the font's (Hiyoku Renri: shouts in fonts half again as heavy as the raw,
    faux bold on small dialogue)."""

    def test_raw_weight_skips_outlined_and_wild_measures(self):
        st = [{'sw': 0.15}, {'sw': 0.16}, {'sw': 0.02}, {'sw': 0.15, 'stroke': {'size': 3}}, None]
        self.assertAlmostEqual(fontpick.raw_weight(st), 0.155)
        self.assertIsNone(fontpick.raw_weight([{'sw': 0.5, 'stroke': {'size': 2}}]))

    def test_bold_only_for_clearly_heavier_raw_and_big_letters(self):
        f = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'  # (a regular weight: twice it is still a sane raw)
        fsw = fontpick.font_weight(f)
        self.assertTrue(fsw and fsw > 0)
        heavy = {'sw': fsw / 0.5}   # the raw twice the font's weight
        same = {'sw': fsw / 0.8}    # what matched fonts measure (the scan's blur)
        self.assertTrue(fontpick.bold_by_weight(f, heavy, 30))
        self.assertFalse(fontpick.bold_by_weight(f, same, 30))
        self.assertFalse(fontpick.bold_by_weight(f, heavy, 14))  # small letters: never
        self.assertFalse(fontpick.bold_by_weight(f, dict(heavy, stroke={'size': 3}), 30))
        self.assertFalse(fontpick.bold_by_weight(f, None, 30))


if __name__ == '__main__':
    unittest.main()


class CapRatio(unittest.TestCase):
    """q11: a font's capitals by their median height, not its H alone (New Wild Words' H stands over its letters)."""

    def test_the_median_capital(self):
        from PIL import ImageFont
        path = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
        if not os.path.exists(path):
            self.skipTest('no DejaVu Sans Bold')
        f = ImageFont.truetype(path, 100)
        hs = sorted(f.getbbox(c)[3] - f.getbbox(c)[1] for c in fontpick.CAPS)
        self.assertAlmostEqual(fontpick.cap_ratio(path), float(np.median(hs)) / 100)
        self.assertEqual(fontpick.cap_ratio('/nonexistent.ttf'), 0.7)


class Worn(unittest.TestCase):
    def test_a_worn_line_has_specks_a_clean_one_none(self):
        m = np.zeros((60, 300), np.uint8)
        cv2.putText(m, 'DEATH', (5, 52), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 1, 9)
        g = m[np.ix_(np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0])]
        self.assertLess(fontpick.specks(g, 5), fontpick.WORN)
        rng = np.random.default_rng(1)
        aged = g.copy()
        for y, x in zip(rng.integers(0, g.shape[0], 400), rng.integers(0, g.shape[1], 400)):
            if g[y, x]:
                aged[y, x] = 0   # (a pinhole in a stroke)
        self.assertGreater(fontpick.specks(aged, 5), fontpick.WORN)

    def test_a_font_it_cannot_read_is_not_worn(self):
        self.assertFalse(fontpick.worn('/nonexistent.ttf'))


from unittest import mock  # noqa: E402
FP = fontpick


class AsciiGuillemets(unittest.TestCase):
    def test_a_guillemet_drawn_as_its_less_than_pair_is_missing(self):
        # (KGRedHands: «» as tall and wide as its "<<", CMP3-sonnet's note read <<One Scout Prevails>>)
        chev = np.zeros((53, 86), np.uint8); chev[10:40, 5:80] = 1
        with mock.patch.object(FP, 'render', lambda f, t, stroke=0: chev), mock.patch.object(FP.ImageFont, 'truetype', lambda *a: None):
            FP._ASCII.clear()
            self.assertEqual(FP.ascii_guillemets('x.ttf', 'Cola de «A»'), '«»')
        # (a real one: smaller than the pair)
        small = np.zeros((40, 45), np.uint8); small[5:35, 5:40] = 1
        with mock.patch.object(FP, 'render', lambda f, t, stroke=0: small if len(t) == 1 else chev), mock.patch.object(FP.ImageFont, 'truetype', lambda *a: None):
            FP._ASCII.clear()
            self.assertEqual(FP.ascii_guillemets('y.ttf', '«A»'), '')
        FP._ASCII.clear()


class SerifOrSans(unittest.TestCase):
    """The letterer's bug 8 (una obra de prueba): match_font tells serif from sans before weight."""
    SERIF, SANS = '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'

    def letters(self, path, text='THE MAN OF STEEL', h=48):
        from PIL import Image, ImageDraw, ImageFont
        f = ImageFont.truetype(path, h)
        im = Image.new('L', (40 + int(f.getlength(text)), 2 * h), 0)
        ImageDraw.Draw(im).text((20, h // 3), text, font=f, fill=255)
        return np.asarray(im) > 127

    @unittest.skipUnless(os.path.exists(SERIF), 'DejaVu fonts')
    def test_a_book_serif_and_a_sans(self):
        self.assertEqual(fontpick.font_serif(self.SERIF), 'serif')
        self.assertEqual(fontpick.font_serif(self.SANS), 'sans')
        # (on words, T's bar and E's arms no foot)
        self.assertEqual(fontpick.serif_class(fontpick.serif_share(self.letters(self.SERIF))), 'serif')
        self.assertEqual(fontpick.serif_class(fontpick.serif_share(self.letters(self.SANS))), 'sans')
        self.assertIsNone(fontpick.serif_share(np.zeros((40, 40), bool)))

    @unittest.skipUnless(os.path.exists(SERIF), 'DejaVu fonts')
    def test_match_fonts_options_of_the_raws_form_first(self):
        import agent
        raw = np.repeat((~self.letters(self.SERIF))[..., None].astype(np.uint8) * 255, 3, 2)
        opts = [{'family': 'Impact', 'file': self.SANS}, {'family': 'Unknown', 'file': None}, {'family': 'DejaVu Serif', 'file': self.SERIF}]
        with mock.patch.object(agent.P, 'lettering_mask', lambda img, zone, s: (img[..., 0] < 128).astype(np.uint8) * zone):
            got, form = agent.by_form(raw, [0, 0, raw.shape[1], raw.shape[0]], opts)
        self.assertEqual(form, 'serif')
        self.assertEqual([o['family'] for o in got], ['DejaVu Serif', 'Unknown', 'Impact'])


class Decorative(unittest.TestCase):
    """Faces drawn for decoration (outlined, letters cut out of banners) never reach the automatic picks: p026's red
    texts came out as unreadable banner blocks."""
    def letters(self, draw):
        g = np.zeros((100, 260), np.uint8)
        for i in range(4):
            draw(g, 10 + i * 62)
        return g

    def test_solid_letters_are_lettering(self):
        g = self.letters(lambda g, x: cv2.rectangle(g, (x + 18, 5), (x + 32, 95), 1, -1))
        self.assertFalse(fontpick.decorative(g))

    def test_outlined_letters_are_decorative(self):
        g = self.letters(lambda g, x: cv2.rectangle(g, (x + 10, 5), (x + 40, 95), 1, 2))
        self.assertTrue(fontpick.decorative(g))

    def test_letters_cut_out_of_banners_are_decorative(self):
        def banner(g, x):
            cv2.rectangle(g, (x, 0), (x + 50, 99), 1, -1)
            cv2.rectangle(g, (x + 20, 15), (x + 30, 85), 0, -1)
            cv2.rectangle(g, (x + 10, 15), (x + 40, 22), 0, -1)
        self.assertTrue(fontpick.decorative(self.letters(banner)))

    def test_the_flag_goes_into_the_features_cache_as_json(self):
        import json
        f = fontpick.font_features('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
        self.assertIs(f['deco'], False)
        json.dumps(f)

    def test_the_picks_leave_decorative_faces_out(self):
        g = self.letters(lambda g, x: cv2.rectangle(g, (x + 18, 5), (x + 32, 95), 1, -1))
        feat = {'sw': 0.14, 'slant': 0.0, 'adv': 0.6, 'capr': 0.7}
        font = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
        index = [('Zdeco', 'deco.ttf', font, dict(feat, deco=True)), ('Plain', 'plain.ttf', font, feat)]
        st = {'glyph': g, 'sw': 0.14, 'slant': 0.0}
        self.assertEqual([c[1] for c in fontpick.candidates(st, 'HOLA', index, '')], ['Plain'])


class TouchingOutlines(unittest.TestCase):
    def test_yellow_letters_whose_outlines_touch_keep_their_fill_and_a_thin_outline(self):
        # (SBR p071, testdata/outlined_yellow.png: read as white letters in a 19 px brown outline, typed as brown pills)
        img = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'testdata', 'outlined_yellow.png'))
        lines = [[32, 18, 108, 46], [17, 41, 123, 68], [37, 62, 104, 93]]
        st = fontpick.measure_block(img, lines, [17, 18, 123, 93], 1)
        r, g, b = st['color']
        self.assertGreater(r, 200); self.assertGreater(g, 150); self.assertLess(b, 100)
        self.assertLess(st['stroke']['size'], 5)
