"""review.py on synthetic pages: a balloon lettered well passes; letters left, a text too low, too small, crossing
the outline, set upright where the raw leans, a missing text, a sound effect cut, each say so with a fix."""
import json
import os
import tempfile
import types
import unittest
from unittest import mock

import cv2
import numpy as np

import flow
import review as R

W, H = 900, 700
BALLOON = ((210, 160), (120, 90))  # centre, axes


def page(text=None, at=(150, 165), scale=1.0, thick=2, italic=False, base=None):
    """A white panel with a balloon; `text` in black inside at `at` (its baseline's left)."""
    im = np.full((H, W, 3), 255, np.uint8) if base is None else base.copy()
    if base is None:
        cv2.rectangle(im, (6, 6), (W - 7, H - 7), (0, 0, 0), 3)
        cv2.ellipse(im, BALLOON[0], BALLOON[1], 0, 0, 360, (0, 0, 0), 3)
    if text:
        t = np.zeros((H, W), np.uint8)
        cv2.putText(t, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thick, cv2.LINE_AA)
        if italic:
            # (leaning right 17 degrees about its baseline, as an italic brush)
            t = cv2.warpAffine(t, np.float32([[1, -0.3, 0.3 * at[1]], [0, 1, 0]]), (W, H))
        im[t > 127] = 0
    return im


def heavier(m, px=2):
    """A mask's letters `px` heavier on every side (faux bold)."""
    return cv2.dilate(m.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)) > 0


def item(n=1, box=(145, 135, 280, 175), **kw):
    it = {'n': n, 'kind': 'balloon', 'box': [90, 70, 330, 250], 'balloon_box': [90, 70, 330, 250], 'text_box': list(box),
          'text': 'HELLO', 'lines': [list(box)], 'sure': True, 'cleaned': [f'fragment_{n}_1'], 'texts': {'es': [f'fragment_{n}_1']},
          'hint': {'letter_height': 25}}
    it.update(kw)
    return it


def run(raw, clean, final, it, layer_box=None, text='HOLA', size=25, bold=False, others=(), layer=None, **more):
    """review_item on the views (raw px = view px), the text's layer as the page's layer list gives it; `others`:
    the boxes of the page's other texts."""
    tm = R.changed(final, clean, np.ones(final.shape[:2], bool))
    bb = layer_box or R.bbox(tm) or [0, 0, 1, 1]
    groups = {'lang_es': {'children': [{'name': f"fragment_{it['n']}_1", 'kind': 'Type', 'visible': True, 'text': text,
                                        'bounds': [bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1]], 'style': {'font': 'Test', 'size': size, 'fauxBold': bold}, **(layer or {})}]}}
    ctx = {'raw1': raw, 'rawv': raw, 'clean': clean, 'final': final, 'lang': 'es', 'k': 1.0, 'groups': groups, 'waiting': [],
           'others': lambda names: list(others), **more}
    return R.review_item(ctx, it)


def kinds(r):
    return sorted(p['kind'] for p in r['problems'])


class Measures(unittest.TestCase):
    def test_lean_tells_italic_from_upright(self):
        up = R.changed(page('HELLO WORLD', thick=3), page(), np.ones((H, W), bool))
        it = R.changed(page('HELLO WORLD', thick=3, italic=True), page(), np.ones((H, W), bool))
        self.assertEqual(R.lean(up), 0.0)
        self.assertGreaterEqual(R.lean(it), 8)

    def test_lean_in_the_texts_own_frame(self):
        # (dn p001's diary turned -26° with the page: upright letters turned read as leaning -26° on the page; in
        # their own frame they stand, and italic ones lean as much as level)
        t = np.zeros((H, W), np.uint8)
        for i, w in enumerate(('HELLO WORLD', 'MY DIARY', 'HELLO AGAIN')):
            cv2.putText(t, w, (200, 250 + 60 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 255, 3, cv2.LINE_AA)
        it = cv2.warpAffine(t, np.float32([[1, -0.3, 0.3 * 310], [0, 1, 0]]), (W, H))
        for m0, own in ((t, 0.0), (it, 16.0)):
            m = cv2.warpAffine(m0, cv2.getRotationMatrix2D((450, 310), 22, 1.0), (W, H)) > 127
            self.assertAlmostEqual(R.mask_tilt(m), -22, delta=2)
            self.assertGreaterEqual(abs(R.lean(m) - own), 10)
            self.assertLessEqual(abs(R.own_lean(m) - own), 4)

    def test_a_ringed_texts_lean_on_its_fill(self):
        # (q15's "DEATH NOTE…": black italic letters in a wide white ring, the rings run together: the ring alone
        # reads upright, its holes lean)
        it = R.changed(page('HELLO WORLD', thick=4, italic=True), page(), np.ones((H, W), bool))
        ring = cv2.dilate(it.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
        ring &= ~it
        self.assertGreaterEqual(R.fill_lean(ring), 8)
        view = np.where(ring[..., None], 255, 0).astype(np.uint8).repeat(3, 2)
        self.assertTrue(R.ringed_view(view, ring, '#010101'))
        self.assertFalse(R.ringed_view(view, ring, '#ffffff'))
        # (letters with no ring: their counters are too few to be the letters)
        self.assertIsNone(R.fill_lean(cv2.dilate(it.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))

    def test_an_outlined_texts_lean_on_its_fill_colour(self):
        # (QP2's dn p002 item 1: black italic letters in a white outline on a light tone read upright, the outline
        # joining each line into one piece; on the fill's colour they lean)
        t = np.zeros((H, W), np.uint8)
        for i in range(3):
            cv2.putText(t, 'HELLO WORLD', (100, 200 + 90 * i), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 255, 6, cv2.LINE_AA)
        t = cv2.warpAffine(t, np.float32([[1, -0.3, 75], [0, 1, 0]]), (W, H)) > 127
        ring = cv2.dilate(t.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
        ground = np.full((H, W, 3), 200, np.uint8)
        ground[::4, ::4] = 60
        final = ground.copy()
        final[ring] = 255
        final[t] = 0
        tm = R.changed(final, ground, np.ones((H, W), bool))
        style = {'color': '#000000', 'stroke': {'size': 8, 'color': '#ffffff'}}
        self.assertLess(R.lean(tm) or 0, 8)
        self.assertGreaterEqual(R.lean(R.fill_part(final, tm, style)), 12)
        # (no outline, or one in the fill's colour: the mask as it is)
        self.assertIs(R.fill_part(final, tm, {'color': '#000000'}), tm)
        self.assertIs(R.fill_part(final, tm, {'color': '#000000', 'stroke': {'size': 8, 'color': '#101010'}}), tm)

    def test_a_face_that_leans_short_takes_the_gap_as_skew(self):
        # (QP2's dn p002 item 1 already in CC Wild Words Int Bold Italic: the gap measured, no other face's guess)
        fix = R.lean_fix(1, 'es', 'CC Wild Words Int', 'Bold Italic', 'HOLA', 14.0, 2.0, own=True)
        self.assertIn('"skew": 12.0', fix)
        self.assertNotIn('"font"', fix)

    def test_a_ringed_blocks_letters_are_its_holes(self):
        # (q15's caption, six lines whose rings run into one block: on the rings "letters 33 vs 93" and "bold 8.91x";
        # on its holes each letter's own height and strokes)
        t = np.zeros((300, 260), np.uint8)
        for i, w in enumerate(('DEATH', 'NOTE', 'BOOK')):
            cv2.putText(t, w, (20, 70 + 90 * i), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 1, 6)
        ring = (cv2.dilate(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) > 0) & (t == 0)
        cap = R.letter_height(t > 0)
        self.assertGreater(R.letter_height(ring), 1.8 * cap, '(the rings: lines run together)')
        holes = R.ring_fill(ring)
        self.assertAlmostEqual(R.letter_height(holes), cap, delta=0.1 * cap)
        self.assertAlmostEqual(R.stroke(holes), R.stroke(t > 0), delta=0.15 * R.stroke(t > 0))

    def test_letter_height_of_capitals_and_tight_lines(self):
        a = page('HELLO', scale=1.0, thick=2, at=(150, 150))
        a = page('WORLD', scale=1.0, thick=2, at=(150, 176), base=a)
        m = R.changed(a, page(), np.ones((H, W), bool))
        self.assertTrue(18 <= R.letter_height(m) <= 26)

    def test_text_heights_against_its_capitals(self):
        # (a fair read kept; an accent joined through the outline read as the font's capitals; half as tall dropped)
        self.assertEqual(R.text_heights([(40, 44)], 42, 2), [(40, 44)])
        self.assertEqual(R.text_heights([(60, 44)], 42, 2), [(42, 44)])
        self.assertEqual(R.text_heights([(19, 93)], 42, 2), [])
        # (q15's ringed narration, its six upright lines run together: no letter to judge the size or weight on)
        self.assertEqual(R.text_heights([(385, 93)], 42.35, 2), [])

    def test_tilt_of_a_turned_line(self):
        im = np.zeros((200, 400), np.uint8)
        cv2.putText(im, 'SHUT SHUT', (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 255, 5)
        rot = cv2.warpAffine(im, cv2.getRotationMatrix2D((200, 100), -12, 1.0), (400, 200)) > 127
        self.assertEqual(R.mask_tilt(im > 127), 0.0)
        self.assertAlmostEqual(abs(R.mask_tilt(rot)), 12, delta=3)

    def test_lines_against_the_raws(self):
        like = {'n': 5, 'pause': True, 'tag': True}
        # (f6's "KYOUMA, NYA?" where the raw sets "NYA?" alone)
        self.assertIn('"NYA?" not alone', R.unlike_lines(['¿TANTO LE', 'INTERESA', 'FARIS A', 'KYOUMA, NYA?'], like))
        self.assertEqual(R.unlike_lines(['¿TANTO LE', 'INTERESA', 'FARIS A', 'KYOUMA,', 'NYA?'], like), '')
        # (one comma inside a line may be what the words allow: "JAJA, ES"; two are not like the raw)
        self.assertEqual(R.unlike_lines(['¡NYA-', 'JAJA, ES', 'BROMA,', 'NYA!'], like), '')
        self.assertIn('inside lines', R.unlike_lines(['¡NYA-JAJA, ES', 'BROMA, MUY', 'NYA!'], like))
        self.assertIn('2 lines where the raw has 5', R.unlike_lines(['¿TANTO LE INTERESA FARIS A KYOUMA,', 'NYA?'], like))
        self.assertEqual(R.unlike_lines(['A B'], None), '')

    def test_the_works_rules_over_the_raws_line_count(self):
        # (SBR's item 8: 9 raw lines; "¡NO ME ATRAPASTE! ¡JUSTO CUANDO TE QUITÉ EL DINERO!" takes 6 with no short word
        # alone, and the rules avoid one: review asked for 9, and the agent set "¡NO / ME" and "TE", "EL" alone)
        like = {'n': 9, 'pause': False, 'tag': False}
        five = ['¡NO ME ATRAPASTE!', '¡JUSTO', 'CUANDO TE', 'QUITÉ EL', 'DINERO!']
        self.assertIn('5 lines where the raw has 9', R.unlike_lines(five, like))
        self.assertEqual(R.unlike_lines(five, like, lone=True), '')
        self.assertIn('its words take 6', R.unlike_lines(['¡NO ME ATRAPASTE! ¡JUSTO', 'CUANDO TE QUITÉ EL DINERO!'], like, lone=True))
        # (two short words together are a line: "ME HUMILLASTE… / VOY A / ACECHARTE / HASTA / ATRAPARTE…", not 3 wide lines)
        self.assertIn('its words take 5', R.unlike_lines(['ME HUMILLASTE…', 'VOY A ACECHARTE', 'HASTA ATRAPARTE…'], {'n': 6, 'pause': False, 'tag': False}, lone=True))
        # (more lines than the raw's: the same as ever)
        self.assertIn('9 lines where the raw has 5', R.unlike_lines(['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I'], {'n': 5, 'pause': False, 'tag': False}, lone=True))

    def test_rules_that_avoid_a_short_word_alone(self):
        import flow
        with mock.patch.object(flow.P, 'rules', lambda p: {'typeo': ['Bloque con forma de globo. Evitar una palabra corta sola en una línea.']}):
            self.assertTrue(flow.avoids_lone_word('x'))
        with mock.patch.object(flow.P, 'rules', lambda p: {'typeo': ['Todo en mayúsculas.']}):
            self.assertFalse(flow.avoids_lone_word('x'))
        with mock.patch.object(flow.P, 'rules', lambda p: {}):
            self.assertFalse(flow.avoids_lone_word('x'))

    def test_stroke_width_of_thin_and_bold_letters(self):
        thin = R.changed(page('HELLO WORLD'), page(), np.ones((H, W), bool))
        self.assertGreater(R.stroke(heavier(thin)), 1.6 * R.stroke(thin))


class Items(unittest.TestCase):
    raw = page('HELLO')
    clean = page()

    def test_a_good_balloon_passes(self):
        r = run(self.raw, self.clean, page('HOLA', at=(160, 165)), item())
        self.assertEqual(r['problems'], [], r)
        self.assertAlmostEqual(r['measures']['of_raw'], 1.0, delta=0.15)

    def test_letters_left_on_the_clean(self):
        half = self.clean.copy()
        half[135:178, 140:200] = self.raw[135:178, 140:200]  # the clean stopped short: "HE" still there
        r = run(self.raw, half, page('HOLA', at=(160, 165), base=half), item())
        self.assertIn('leftover', kinds(r))
        p = next(p for p in r['problems'] if p['kind'] == 'leftover')
        self.assertIn('clean_zone', p['fix'])
        # (and the pixels it counts painted on its picture, where the "HE" is left)
        fin = page('HOLA', at=(160, 165), base=half)
        got = R.painted(fin, [r])
        hit = np.all(got == R.LEFT_PAINT, axis=2)
        ys, xs = np.nonzero(hit)
        self.assertGreater(len(xs), 30)
        self.assertTrue(130 <= xs.min() and xs.max() <= 205 and 130 <= ys.min() and ys.max() <= 182, (xs.min(), xs.max(), ys.min(), ys.max()))
        self.assertFalse(np.all(fin == R.LEFT_PAINT, axis=2).any())
        # (dismissed: not painted)
        self.assertIs(R.painted(fin, [dict(r, problems=[])]), fin)

    def test_letters_the_model_never_read_are_measured_by_the_code(self):
        # (qual6: Fire Punch p012's lone "I…", no piece of the mask model's on the raw nor on the clean: its reading said nothing left)
        half = self.clean.copy()
        half[135:178, 140:200] = self.raw[135:178, 140:200]
        fin = page('HOLA', at=(160, 165), base=half)
        self.assertIn('leftover', kinds(run(self.raw, half, fin, item(), on_clean=('raw', 'clean', {}))))
        with mock.patch.object(R.textmask, 'left_on_clean', lambda *a: None):
            self.assertNotIn('leftover', kinds(run(self.raw, half, fin, item(), on_clean=('raw', 'clean', {7: item()['n']}))), 'read by the model: its word')

    def test_a_whole_sound_smaller_than_the_raws_is_not_cut(self):
        # (qual6: Fire Punch's whole R's and BLAM's set smaller had "cut" beside "size", a hand-made round each; cut is what a fade or a clip hides)
        raw = page('BOOM', at=(120, 190), scale=2.4, thick=8)
        clean = page()
        fin = page('BOOM', at=(150, 175), scale=1.0, thick=4)
        it = item(kind='on_art', sfx=True, text_box=[115, 135, 300, 195], lines=[[115, 135, 300, 195]], hint={'letter_height': 55})
        with mock.patch.object(R.flow, 'sound_height', lambda raw, it, log=None: 55.0):
            self.assertNotIn('cut', kinds(run(raw, clean, fin, it, text='BOOM')))
            self.assertIn('cut', kinds(run(raw, clean, fin, it, text='BOOM', layer={'mask': True})))

    def test_a_sounds_weight_on_its_letters_height_not_its_joined_word(self):
        # (qual6: p005's slanted BOMP, its touching letters measured as one 149 px piece over 68 px letters: Go Boom!'s ¡POM! read 5x as heavy)
        tm = np.zeros((120, 300), bool)
        for x in (20, 90, 160, 230):
            tm[20:88, x:x + 12] = True
        meas = {'stroke': {'sw': 0.05, 'h': 150.0, 'slant': 0.0, 'contrast': 0.3, 'specks': 0}, 'outlined': False}
        with mock.patch.object(R.sfxfit, 'measure', lambda raw, it: meas):
            joined, own = R.sfx_weight(None, {}, tm), R.sfx_weight(None, {}, tm, None, 68.0)
        self.assertAlmostEqual(own, joined * 68.0 / 150.0, places=3)
        with mock.patch.object(R.sfxfit, 'measure', lambda raw, it: meas):
            self.assertAlmostEqual(R.sfx_weight(None, {}, tm, None, 140.0), joined, places=3, msg='about the measure\'s: as it was')

    def test_letters_faded_grey_are_left_too(self):
        # (CMP3-sonnet's "ails»" beside its new lettering: the clean took the letters' black, a grey ghost stayed)
        faded = self.clean.copy()
        part = self.raw[135:178, 140:200]
        faded[135:178, 140:200] = np.where(part < 128, 140, part)
        r = run(self.raw, faded, page('HOLA', at=(160, 165), base=faded), item())
        self.assertIn('leftover', kinds(r))
        # (one cleaned to the ground: none)
        self.assertNotIn('leftover', kinds(run(self.raw, self.clean, page('HOLA', at=(160, 165)), item())))

    def test_a_stain_the_clean_left(self):
        st = self.clean.copy()
        cv2.circle(st, (200, 155), 7, (150, 150, 150), -1)  # a grey bump where the letters were
        r = run(self.raw, st, page('HOLA', at=(160, 165), base=st), item())
        self.assertIn('stain', kinds(r))
        self.assertIn('"method":"fill"', next(p for p in r['problems'] if p['kind'] == 'stain')['fix'])

    def test_a_line_of_the_raw_the_clean_continues_is_no_stain(self):
        # (a straight border the raw's letters cut, drawn on through their gap by the clean: f4's panel border by "Shut")
        def ruled(im, gap=None):
            im = im.copy()
            cv2.line(im, (95, 128), (325, 128), (0, 0, 0), 4)
            if gap:
                im[122:135, gap[0]:gap[1]] = 255
            return im
        raw, clean = ruled(page('HELLO'), (140, 290)), ruled(self.clean)
        r = run(raw, clean, ruled(page('HOLA', at=(160, 165))), item())
        self.assertNotIn('stain', kinds(r))
        st = clean.copy()
        cv2.circle(st, (200, 155), 7, (150, 150, 150), -1)  # (a bump beside it is one all the same)
        r = run(raw, st, ruled(page('HOLA', at=(160, 165), base=st)), item())
        self.assertIn('stain', kinds(r))

    def test_too_low_in_its_balloon(self):
        r = run(self.raw, self.clean, page('HOLA', at=(160, 215)), item())
        self.assertIn('off_centre', kinds(r))
        p = next(p for p in r['problems'] if p['kind'] == 'off_centre')
        self.assertIn('too low', p['why'])
        self.assertIn('"dy":-', p['fix'])

    def test_too_small(self):
        r = run(self.raw, self.clean, page('HOLA', at=(185, 162), scale=0.5, thick=1), item(), size=12)
        self.assertIn('size', kinds(r))
        self.assertIn('edit_text {"n":1,"size":', next(p for p in r['problems'] if p['kind'] == 'size')['fix'])

    def test_crossing_the_outline(self):
        r = run(self.raw, self.clean, page('HOLA AMIGOS DE TODOS', at=(70, 165), scale=1.0), item())
        self.assertIn('outline_cross', kinds(r))

    def test_lettering_on_the_art_in_a_balloon_keeps_inside_its_outline(self):
        # (detect read a balloon the page cuts as lettering on the art: its outline is checked all the same)
        art = item(kind='on_art', balloon_box=None)
        r = run(self.raw, self.clean, page('HOLA AMIGOS DE TODOS', at=(70, 165), scale=1.0), art)
        self.assertIn('outline_cross', kinds(r))
        r = run(self.raw, self.clean, page('HOLA', at=(160, 165)), art)
        self.assertNotIn('outline_cross', kinds(r))

    def test_letters_on_the_outline_where_the_raws_keep_clear(self):
        final = page('HOLA', at=(160, 165))
        # (a stroke along the balloon's left outline, 1-2 px in from it: f4's "¿VA" on a cut balloon's outline)
        ins = np.zeros((H, W), np.uint8)
        cv2.ellipse(ins, BALLOON[0], (BALLOON[1][0] - 2, BALLOON[1][1] - 2), 0, 0, 360, 1, -1)
        dt = cv2.distanceTransform(ins, cv2.DIST_L2, 3)
        band = (dt > 0) & (dt < 2.5)
        band[:140] = False; band[185:] = False; band[:, 150:] = False
        final[band] = 0
        r = run(self.raw, self.clean, final, item())
        self.assertIn('outline_cross', kinds(r))
        p = next(p for p in r['problems'] if p['kind'] == 'outline_cross')
        self.assertIn('where the raw\'s letters keep', p['measure'])
        self.assertGreater(r['measures']['near_px'], 6)

    def test_upright_where_the_raw_leans(self):
        raw = page('HELLO WORLD', at=(110, 165), thick=3, italic=True)
        r = run(raw, self.clean, page('HOLA MUNDO', at=(120, 165), thick=3), item(box=(105, 140, 315, 172), lines=[[105, 140, 315, 172]]))
        self.assertIn('font', kinds(r))
        # (words leaning right: the font it has leaned as much as the raw's, a call page_auto does)
        p = next(x for x in r['problems'] if x['kind'] == 'font')
        lr = float(p['measure'].split('against')[-1].split('°')[0])
        if lr > 0:
            self.assertIn(f'"skew": {min(lr, 30.0)}', p['fix'])
            self.assertTrue(p['fix'].startswith('letter_items'))

    def test_a_stacked_text_has_no_lean_to_judge(self):
        # (the same views, the text one letter a line: no font problem by its lean)
        raw = page('HELLO WORLD', at=(110, 165), thick=3, italic=True)
        r = run(raw, self.clean, page('HOLA MUNDO', at=(120, 165), thick=3), item(box=(105, 140, 315, 172), lines=[[105, 140, 315, 172]]), text='H\nO\nL\nA')
        self.assertNotIn('font', kinds(r))

    def test_turned_where_the_raw_is_level(self):
        f = page('HOLA AMIGO', at=(140, 165), thick=3)
        t = R.changed(f, self.clean, np.ones((H, W), bool)).astype(np.uint8)
        t = cv2.warpAffine(t, cv2.getRotationMatrix2D((210, 158), -12, 1.0), (W, H)) > 0
        f = self.clean.copy()
        f[t] = 0
        raw = page('HELLO WORLD', at=(130, 165), thick=3)
        r = run(raw, self.clean, f, item(box=(125, 140, 300, 172), lines=[[125, 140, 300, 172]]))
        self.assertIn('angle', kinds(r))
        self.assertIn('"angle":0', next(p for p in r['problems'] if p['kind'] == 'angle')['fix'])

    def test_an_open_balloon_too_low(self):
        # (detect saw no balloon: lettering on the art, judged against where the raw's letters were)
        raw = page('RIGHT', at=(600, 400), base=np.full((H, W, 3), 255, np.uint8))
        clean = np.full((H, W, 3), 255, np.uint8)
        it = item(box=(595, 375, 700, 405), lines=[[595, 375, 700, 405]], kind='on_art')
        r = run(raw, clean, page('BIEN', at=(605, 400), base=clean), it)
        self.assertNotIn('off_centre', kinds(r))
        r = run(raw, clean, page('BIEN', at=(605, 425), base=clean), it)
        self.assertIn('off_centre', kinds(r))
        self.assertIn('too low', next(p for p in r['problems'] if p['kind'] == 'off_centre')['why'])

    def test_cleaned_but_no_text(self):
        # (a text that reads the same is lettered again: no note excuses it)
        r = run(self.raw, self.clean, self.clean, item(texts={}))
        self.assertEqual(kinds(r), ['no_text'])
        self.assertIn('letter_items', r['problems'][0]['fix'])

    def test_the_raws_letters_left_untouched(self):
        r = run(self.raw, self.raw, self.raw, item(cleaned=[], texts={}))
        self.assertEqual(kinds(r), ['untouched'])
        self.assertIn('clean_items', r['problems'][0]['fix'])

    def test_a_little_smaller_than_the_raw_is_no_size_problem(self):
        # (0.8 of the raw's letters: what approved pages have, 0.9 their median; its block short of the raw's says so)
        raw = page('HELLO', at=(150, 170), scale=1.25, thick=3)
        r = run(raw, self.clean, page('HOLA', at=(165, 168), scale=1.0, thick=2), item(box=(145, 135, 300, 178), lines=[[145, 135, 300, 178]]))
        self.assertNotIn('size', kinds(r))
        self.assertLess(r['measures']['of_raw'], 0.87)

    def test_much_smaller_than_the_raw(self):
        raw = page('HELLO', at=(150, 170), scale=1.6, thick=3)
        r = run(raw, self.clean, page('HOLA', at=(165, 168), scale=1.0, thick=2), item(box=(145, 125, 310, 178), lines=[[145, 125, 310, 178]]))
        self.assertIn('size', kinds(r))
        self.assertLess(r['measures']['of_raw'], 0.76)

    def test_bold_where_the_raw_is_not(self):
        f = self.clean.copy()
        f[heavier(R.changed(page('HOLA', at=(160, 165)), self.clean, np.ones((H, W), bool)))] = 0
        r = run(self.raw, self.clean, f, item(), bold=True)
        self.assertIn('bold', kinds(r))
        self.assertIn('"bold":false', next(p for p in r['problems'] if p['kind'] == 'bold')['fix'])

    def test_a_thin_column_where_the_raw_is_wide(self):
        raw = page('HELLO MY', at=(120, 150), thick=2)
        raw = page('GOOD FRIEND', at=(120, 178), base=raw, thick=2)
        f = self.clean.copy()
        for k_, w in enumerate(('HOLA', 'MI', 'BUEN', 'AMIGO')):
            f = page(w, at=(180, 120 + 26 * k_), base=f, thick=2)
        it = item(box=(115, 128, 325, 185), lines=[[115, 128, 325, 155], [115, 158, 325, 185]])
        r = run(raw, self.clean, f, it, text='HOLA\nMI\nBUEN\nAMIGO')
        self.assertIn('block', kinds(r))

    def test_another_items_text_beside_it_is_not_its_own(self):
        f = page('HOLA', at=(160, 165))
        f = page('XX', at=(90, 120), base=f)  # (another item's letters inside this one's padded box)
        r = run(self.raw, self.clean, f, item(), layer_box=[157, 145, 255, 168], others=[[85, 95, 130, 125]])
        self.assertNotIn('off_centre', kinds(r))

    def test_untouched_proposal(self):
        r = run(self.raw, self.raw, self.raw, item(cleaned=[], texts={}, sure=False))
        self.assertEqual(kinds(r), ['untouched'])
        self.assertIn('reject', r['problems'][0]['fix'])


class AlikeFonts(unittest.TestCase):
    """A text in another font than its page's items lettered alike in the raw (L6-5's captions)."""

    def row(self, n, font, lh=34.0, weight=0.15, lean=0.0):
        return {'n': n, 'font': font, 'problems': [], 'measures': {'raw_letter_height': lh, 'raw_weight': weight, 'raw_lean': lean}}

    def test_the_odd_one_out_among_alike_items(self):
        rows = [self.row(11, 'Ice'), self.row(12, 'Ace', lh=33.0), self.row(13, 'Ice', lh=35.0), self.row(14, 'Ice')]
        got = R.unlike_fonts(rows)
        self.assertEqual([p['items'] for p in got], [[12]])
        self.assertEqual(got[0]['kind'], 'consistency')
        self.assertIn('"font":"Ice"', got[0]['fix'])

    def test_unlike_raw_letters_may_take_another_font(self):
        # (a shout twice as tall, a heavier one, a leaning one: lettered otherwise in the raw too)
        rows = [self.row(1, 'Ice'), self.row(2, 'Ice'), self.row(3, 'Shout', lh=60.0), self.row(4, 'Heavy', weight=0.25),
                self.row(5, 'Italic', lean=-12.0)]
        self.assertEqual(R.unlike_fonts(rows), [])

    def test_one_font_per_group_never_both_ways(self):
        # (QP1's sbr p002 breaths: each item's neighbours held another majority, 3 sent to one font and 5 to the other)
        rows = [self.row(3, 'Era', lh=10.0), self.row(4, 'Wild', lh=10.5), self.row(5, 'Wild', lh=10.8), self.row(6, 'Era', lh=11.0),
                self.row(7, 'Era', lh=11.2)]
        got = R.unlike_fonts(rows)
        self.assertEqual(sorted(p['items'][0] for p in got), [4, 5])
        self.assertTrue(all('"font":"Era"' in p['fix'] for p in got))

    def test_two_alike_items_in_two_faces(self):
        # (QP3 facil p002's two "Júbilo": one flagged, the fix sets both in one call)
        self.assertEqual(R.unlike_fonts([self.row(1, 'Ice'), self.row(2, 'Ace')]), [])
        got = R.unlike_fonts([dict(self.row(1, 'Ice'), words='JÚBILO'), dict(self.row(2, 'Ace'), words='JÚBILO')])
        self.assertEqual([p['items'] for p in got], [[2]])
        self.assertIn('{"n":1,"font":"Ice"}', got[0]['fix'])
        self.assertIn('{"n":2,"font":"Ice"}', got[0]['fix'])

    def test_the_same_words_at_two_sizes(self):
        # (LQ6 facil p002's two "Bullicio" labels, one face, the lower at 44 against 30: review said bueno)
        got = R.unlike_fonts([dict(self.row(4, 'Santa'), words='BULLICIO', size=30.0), dict(self.row(5, 'Santa'), words='BULLICIO', size=44.0)])
        self.assertEqual(sorted(p['items'][0] for p in got), [4, 5])
        self.assertIn('size 44.0 where its alike item with the same words has 30.0', got[1]['measure'])
        self.assertEqual(got[1]['severity'], 'blocker')
        self.assertEqual(R.unlike_fonts([dict(self.row(4, 'Santa'), words='BULLICIO', size=30.0), dict(self.row(5, 'Santa'), words='BULLICIO', size=33.0)]), [])

    def test_alike_items_tagged_apart_take_one_tag(self):
        # (QP4 yeo p001: captions lettered alike in the raw, TEXTO and NARRACION in the guion, two faces)
        rows = [self.row(11, 'Ice'), self.row(12, 'Ace', lh=33.0), self.row(13, 'Ice', lh=35.0), self.row(14, 'Ice')]
        got = R.unlike_fonts(rows, {11: 'TEXTO', 12: 'NARRACION', 13: 'TEXTO', 14: 'TEXTO'})
        self.assertEqual([p['items'] for p in got], [[12]])
        self.assertIn('tagged NARRACION in the guion where its alike items are TEXTO', got[0]['measure'])
        self.assertTrue(got[0]['fix'].startswith('the guion: item 12 tagged TEXTO'))

    def test_bold_and_width_alike(self):
        # (yeo p001's "EN ESE MOMENTO…" the only caption without bold, one narrowed to 85 among 92s)
        rows = [dict(self.row(n, 'Ace'), faux_bold=n != 12, hscale=85 if n == 13 else 92) for n in (10, 11, 12, 13)]
        got = R.unlike_fonts(rows)
        self.assertEqual(sorted(p['items'][0] for p in got), [12, 13])
        self.assertIn('faux bold false', next(p for p in got if p['items'] == [12])['measure'])
        self.assertIn('hscale 85 where', next(p for p in got if p['items'] == [13])['measure'])
        self.assertIn('"bold":true,"hscale":92', got[0]['fix'])


class Shared(unittest.TestCase):
    """Words in a balloon judged by letter_items' own measure, the fixes its ladder's plans (fit_of stubbed: no font
    files here)."""
    raw = page('HELLO')
    clean = page()

    def fo(self, of=1.0, aim=25.0, plan=None, sure=True):
        return {'of': of, 'lh': 20 * of, 'raw_lh': 20.0, 'sure': sure, 'aim': aim, 'ff': 'x.ttf', 'hscale': 100, 'plan': lambda: plan}

    def run_fo(self, fo, final=None, **kw):
        from unittest import mock
        with mock.patch.object(R, 'fit_of', return_value=fo):
            return run(self.raw, self.clean, final if final is not None else page('HOLA', at=(160, 165)), item(), **kw)

    def test_small_with_a_plan_that_fits_bigger(self):
        p = {'size': 24.0, 'hscale': 100, 'text': 'HOLA', 'width': 0.9, 'low': False}
        r = self.run_fo(self.fo(of=0.72, plan=p), size=18)
        fix = next(x for x in r['problems'] if x['kind'] == 'size')['fix']
        self.assertIn('"size": 24.0', fix)
        self.assertIn('center_in_balloon', fix)
        self.assertEqual(r['measures']['of_raw'], 0.72)

    def test_small_where_nothing_bigger_fits_asks_a_shorter_translation(self):
        r = self.run_fo(self.fo(of=0.72, plan={'size': 18.0, 'hscale': 85, 'text': 'HOLA', 'width': 0.7, 'low': True}), size=18)
        self.assertIn('shorter translation', next(x for x in r['problems'] if x['kind'] == 'size')['fix'])

    def test_within_the_limit_or_unsure_is_no_size_problem(self):
        self.assertNotIn('size', kinds(self.run_fo(self.fo(), size=25)))
        self.assertNotIn('size', kinds(self.run_fo(self.fo(), size=21.5)))  # (0.86 of the aim: f3's judged good)

    def test_a_thin_column_no_wider_plan_fits_is_no_problem(self):
        raw = page('HELLO MY', at=(120, 150), thick=2)
        raw = page('GOOD FRIEND', at=(120, 178), base=raw, thick=2)
        f = self.clean.copy()
        for k_, w in enumerate(('HOLA', 'MI', 'BUEN', 'AMIGO')):
            f = page(w, at=(180, 120 + 26 * k_), base=f, thick=2)
        it = item(box=(115, 128, 325, 185), lines=[[115, 128, 325, 155], [115, 158, 325, 185]])
        from unittest import mock
        same = {'size': 25.0, 'hscale': 100, 'text': 'HOLA\nMI\nBUEN\nAMIGO', 'width': 0.5, 'low': False}
        with mock.patch.object(R, 'fit_of', return_value=self.fo(plan=same)), mock.patch('letterfit.planned_width', return_value=0.5):
            r = run(raw, self.clean, f, it, text='HOLA\nMI\nBUEN\nAMIGO')
        self.assertNotIn('block', kinds(r))
        wide = dict(same, text='HOLA MI\nBUEN AMIGO', width=1.0)
        with mock.patch.object(R, 'fit_of', return_value=self.fo(plan=wide)), mock.patch('letterfit.planned_width', return_value=0.5):
            r = run(raw, self.clean, f, it, text='HOLA\nMI\nBUEN\nAMIGO')
        self.assertIn('HOLA MI', next(x for x in r['problems'] if x['kind'] == 'block')['fix'])


class Fixes(unittest.TestCase):
    """review's fixes page_auto can do itself: lines like the raw's and a word the layout cut, planned by
    letter_items' ladder, or a shorter translation; a fill measured off in a thick outline."""
    now = {'text': 'A B\nC', 'size': 25.0, 'hscale': 100}

    def fo(self, plan):
        return {'aim': 30.0, 'like_plan': lambda: plan, 'words_plan': lambda w: plan}

    def test_lines_like_the_raws_as_a_call(self):
        p = {'size': 27.0, 'hscale': 100, 'text': 'A\nB\nC', 'width': 0.9, 'low': False}
        fix = R.lines_fix(4, self.fo(p), self.now)
        self.assertIn('"text": "A\\nB\\nC"', fix)
        self.assertIn('"size": 27.0', fix)
        self.assertIn('shorter translation', R.lines_fix(4, self.fo(dict(p, low=True)), self.now))
        self.assertIn('"…\\n…"', R.lines_fix(4, self.fo(None), self.now))
        self.assertIn('"…\\n…"', R.lines_fix(4, None, self.now))

    def test_a_cut_word_whole_or_a_shorter_word(self):
        p = {'size': 26.0, 'hscale': 100, 'text': '¡MALDICIÓN!', 'width': 0.9, 'low': False}
        self.assertIn('"text": "¡MALDICIÓN!"', R.hyphen_fix(1, self.fo(p), self.now, '¡MALDICIÓN!'))
        self.assertIn('a shorter word', R.hyphen_fix(1, self.fo(dict(p, low=True)), self.now, '¡MALDICIÓN!'))
        # (the agent's words unknown: review called by the agent)
        self.assertIn('a size smaller, or a shorter word', R.hyphen_fix(1, self.fo(p), self.now, None))
        # (and how long a word the room holds, when measured: L2-2's "¡DEMO-/NIOS!" where 5 letters fit)
        fix = R.hyphen_fix(1, dict(self.fo(p), room=lambda: {'each': [5]}), self.now, None)
        self.assertIn('a shorter translation', fix)
        self.assertIn('1 line of 5 letters', fix)

    def test_the_italic_of_a_font_that_stands(self):
        from unittest import mock
        lib = [('New Wild Words', 'a.ttf'), ('Wild Words Italic', 'b.ttf'), ('Wild Words Bold Italic', 'c.ttf'), ('Anime Ace', 'd.ttf')]
        with mock.patch.object(R.P, 'font_index', return_value=lib), \
                mock.patch.object(R.P, 'font_leans_family', side_effect=lambda f: 'Italic' in f):
            self.assertEqual(R.italic_sibling('New Wild Words'), 'Wild Words Italic')
            self.assertIsNone(R.italic_sibling('Anime Ace'))
            self.assertIsNone(R.italic_sibling('Wild Words Italic'))

    def test_the_face_that_leans_like_the_raw(self):
        # (a family's face leaning like the raw's letters, the rest by a skew; one that leans alike, none; a family
        # with no such face, its font hint's at the same weight: Fire Punch q3d's shouts) (fonts the production image has)
        dv = '/usr/share/fonts/truetype/dejavu/'
        lib = [('DejaVu Sans Mono', dv + 'DejaVuSansMono-Bold.ttf'), ('DejaVu Sans Mono', dv + 'DejaVuSansMono-BoldOblique.ttf'),
               ('DejaVu Sans', dv + 'DejaVuSans-Bold.ttf')]
        by_name = lambda name: next(p for f, p in lib if os.path.basename(p) == name or f == name)
        with mock.patch.object(R.P, 'font_index', return_value=lib), mock.patch.object(R.P, 'font_file', side_effect=lambda f: f), \
                mock.patch.object(R, 'agent_font', side_effect=by_name):
            face, sk = R.face_like_raw(dv + 'DejaVuSansMono-Bold.ttf', 'HOLA MUNDO', 26.0)
            self.assertEqual(face, 'DejaVuSansMono-BoldOblique.ttf')
            self.assertEqual(sk, flow.lean_over(26.0, dv + 'DejaVuSansMono-BoldOblique.ttf', 'HOLA MUNDO', 40))
            self.assertIsNone(R.face_like_raw(dv + 'DejaVuSansMono-Bold.ttf', 'HOLA MUNDO', 4.0))
            self.assertIsNone(R.face_like_raw(dv + 'DejaVuSansMono-Bold.ttf', 'HOLA MUNDO', None))
            # (left-leaning letters: no face leans left)
            self.assertIsNone(R.face_like_raw(dv + 'DejaVuSansMono-Bold.ttf', 'HOLA MUNDO', -26.0))
            # (its own leaning face leaning short: the same face, the rest by a skew)
            self.assertEqual(R.face_like_raw(dv + 'DejaVuSansMono-BoldOblique.ttf', 'HOLA MUNDO', 30.0),
                             ('DejaVuSansMono-BoldOblique.ttf', flow.lean_over(30.0, dv + 'DejaVuSansMono-BoldOblique.ttf', 'HOLA MUNDO', 40)))
            # (a family with no face that leans: none, unless its hint's family has one)
            self.assertIsNone(R.face_like_raw(dv + 'DejaVuSans-Bold.ttf', 'HOLA MUNDO', 26.0))
            self.assertEqual(R.face_like_raw(dv + 'DejaVuSans-Bold.ttf', 'HOLA MUNDO', 26.0, 'DejaVu Sans Mono')[0], 'DejaVuSansMono-BoldOblique.ttf')

    def test_the_lean_a_text_is_set_with(self):
        # (its face drawing the raw's words, its skew and faux italic; an unknown font or no words: none)
        dv = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf'
        k = float(np.tan(np.radians(10)))
        with mock.patch.object(R, 'layer_font_file', return_value=dv), mock.patch.object(R.P, 'font_file', side_effect=lambda f: f):
            own = flow.font_lean(dv, 'HOLA AMIGO', 40)
            self.assertEqual(R.set_lean({'style': {'font': 'X'}}, 'hola amigo'), own)
            self.assertAlmostEqual(R.set_lean({'style': {'font': 'X'}, 'transform': [1, 0, -k, 1, 0, 0]}, 'HOLA AMIGO'), own + 10, delta=0.2)
            self.assertAlmostEqual(R.set_lean({'style': {'font': 'X', 'fauxItalic': True}}, 'HOLA AMIGO'), own + R.FAUX_ITALIC)
            self.assertIsNone(R.set_lean({'style': {'font': 'X', 'font_known': False}}, 'HOLA AMIGO'))
            self.assertIsNone(R.set_lean({'style': {'font': 'X'}}, ''))
        self.assertEqual(R.raw_words({'text': '[?]'}), '')
        self.assertEqual(R.raw_words({'text': 'WE\'RE [?]\nSIBLINGS!'}), "WE'RE SIBLINGS!")

    def test_the_raws_lean_before_lettering(self):
        # (letters drawn leaning 20°, read on the raw alone near their box)
        from PIL import Image, ImageDraw, ImageFont
        im = Image.new('L', (700, 200), 255)
        ImageDraw.Draw(im).text((60, 60), 'HELLO THERE', fill=0, font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 50))
        a = np.asarray(im)
        k = np.tan(np.radians(20))
        sheared = cv2.warpAffine(a, np.float32([[1, -k, 100 * k], [0, 1, 0]]), (700, 200), borderValue=255)
        ys, xs = np.nonzero(sheared < 128)
        it = {'n': 1, 'text_box': [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]}
        self.assertGreaterEqual(R.raw_lean(cv2.cvtColor(sheared, cv2.COLOR_GRAY2BGR), it), 16)
        ys, xs = np.nonzero(a < 128)
        it = {'n': 1, 'text_box': [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]}
        self.assertEqual(R.raw_lean(cv2.cvtColor(a, cv2.COLOR_GRAY2BGR), it), 0.0)

    def test_two_tone_letters(self):
        m = np.zeros((40, 40), bool); m[5:35, 5:35] = True
        im = np.full((40, 40, 3), 255, np.uint8)
        im[5:35, 5:35] = (0, 0, 0)
        self.assertFalse(R.two_tone(im, m))
        im[12:28, 12:28] = (0x17, 0xd5, 0xda)
        self.assertTrue(R.two_tone(im, m))

    def test_own_fill_like_the_raws(self):
        yellow = np.array([0x17, 0xd5, 0xda], float)
        self.assertTrue(R.own_fill_like({'style': {'color': '#dad517'}}, yellow))
        self.assertFalse(R.own_fill_like({'style': {'color': '#000000'}}, yellow))
        self.assertFalse(R.own_fill_like({'style': {}}, yellow))


def outlined(word, at, ring, colour):
    """White letters outlined `ring` px in `colour` on a white page (a "Nyan~")."""
    im = np.full((H, W, 3), 255, np.uint8)
    t = np.zeros((H, W), np.uint8)
    cv2.putText(t, word, at, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 255, 9)
    edge = (cv2.dilate(t, np.ones((2 * ring + 1, 2 * ring + 1), np.uint8)) > 0) & ~(t > 0)
    im[edge] = colour
    return im


class Outline(unittest.TestCase):
    def test_an_outline_thinner_and_lighter_than_the_raws(self):
        # (f8's "Nyan~": 2.5 px of #434343 where the raw's outline is black and thicker)
        raw = outlined('NYAN', (300, 400), 3, (20, 20, 20))
        clean = np.full((H, W, 3), 255, np.uint8)
        it = {'n': 3, 'kind': 'on_art', 'sfx': True, 'box': [290, 330, 560, 420], 'text_box': [290, 330, 560, 420], 'text': 'Nyan~',
              'lines': [[290, 330, 560, 420]], 'sure': True, 'cleaned': ['fragment_3_1'], 'texts': {'es': ['fragment_3_1']}}
        r = run(raw, clean, outlined('NYAN', (300, 400), 1, (110, 110, 110)), it, size=60)
        p = next(x for x in r['problems'] if x['kind'] == 'outline')
        self.assertIn('"stroke"', p['fix'])
        self.assertIn('#14', p['fix'])
        self.assertGreater(r['measures']['raw_outline'][0], r['measures']['outline'][0])
        r = run(raw, clean, raw, it, size=60)
        self.assertNotIn('outline', kinds(r))

    def test_solid_dark_letters_where_the_raws_are_white_in_an_outline(self):
        # (H1-3's "SPLASH": white in a dark outline on the raw, set as solid dark letters, and review said nothing)
        raw = outlined('NYAN', (300, 400), 3, (20, 20, 20))
        clean = np.full((H, W, 3), 255, np.uint8)
        t = np.zeros((H, W), np.uint8)
        cv2.putText(t, 'NYAN', (300, 400), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 255, 9)
        solid = clean.copy()
        solid[cv2.dilate(t, np.ones((7, 7), np.uint8)) > 0] = (40, 40, 40)
        it = {'n': 3, 'kind': 'on_art', 'sfx': True, 'box': [290, 330, 560, 420], 'text_box': [290, 330, 560, 420], 'text': 'Nyan~',
              'lines': [[290, 330, 560, 420]], 'sure': True, 'cleaned': ['fragment_3_1'], 'texts': {'es': ['fragment_3_1']}}
        r = run(raw, clean, solid, it, size=60)
        p = next(x for x in r['problems'] if x['kind'] in ('outline', 'colour'))
        self.assertIn('#ffffff', p['fix'])

    def yellow(self, ring, scale=1.5, thick=6):
        """SBR's laugh: yellow letters in a black outline `ring` px wide (none: 0) in the white balloon, soft edges."""
        im = page()
        t = np.zeros((H, W), np.uint8)
        cv2.putText(t, 'HAHA', (150, 175), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thick)
        if ring:
            im[cv2.dilate(t, np.ones((2 * ring + 1, 2 * ring + 1), np.uint8)) > 0] = (0, 0, 0)
        im[t > 0] = (9, 245, 253)
        return cv2.GaussianBlur(im, (3, 3), 0)

    def test_a_balloon_s_coloured_letters_with_no_outline_or_a_thin_one(self):
        # (SBR's "HYA HAHA" in its balloon: set yellow with no outline, and review passed it)
        raw, clean = self.yellow(3), cv2.GaussianBlur(page(), (3, 3), 0)
        it = item(2, box=(140, 135, 290, 185), text='HAHA')
        r = run(raw, clean, self.yellow(0), it, text='JAJA', size=40)
        p = next(x for x in r['problems'] if x['kind'] == 'outline')
        self.assertIn('no outline', p['measure'])
        self.assertIn('"stroke":{"size":3.0,"color":"#000000"}', p['fix'].replace(' ', ''))
        p = next(x for x in run(raw, clean, self.yellow(1), it, text='JAJA', size=40)['problems'] if x['kind'] == 'outline')
        self.assertIn('px wide against', p['measure'])
        self.assertNotIn('outline', kinds(run(raw, clean, self.yellow(3), it, text='JAJA', size=40)))

    def test_outlined_letters_fill_is_letter_items_measure(self):
        # (panel 2's small "YOU'RE PERCEPTIVE" in a thick outline: the mask's core read the outline's #080500 and
        # page_auto set it black; the fill as letter_items measures and sets it)
        import flow
        raw, clean = self.yellow(3), cv2.GaussianBlur(page(), (3, 3), 0)
        it = item(7, box=(140, 135, 290, 185), text='HAHA')
        orig = R.colours
        # (the raw's mask's core read as the outline's, as on the real page)
        R.colours = lambda img, m: (np.array([0, 5, 8.0]), np.array([0, 5, 8.0]), False) if img is raw or img.base is raw else orig(img, m)
        try:
            r = run(raw, clean, raw.copy(), it, text='JAJA', size=40)
        finally:
            R.colours = orig
        self.assertNotIn('colour', kinds(r))
        g = flow.item_ground(raw, it)[0]
        self.assertEqual(r['measures']['raw_fill'], flow.raw_style(raw, it['text_box'], g)['color'])

    def test_narration_on_the_art_set_without_the_raws_thick_outline(self):
        # (Death Note p010: black letters in a thick white outline over a building, set faint with none)
        def lettered(word, ring):
            im = np.full((H, W, 3), 130, np.uint8)
            t = np.zeros((H, W), np.uint8)
            cv2.putText(t, word, (300, 400), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 255, 9)
            if ring:
                im[cv2.dilate(t, np.ones((2 * ring + 1, 2 * ring + 1), np.uint8)) > 0] = 255
            im[t > 0] = 0
            return im
        raw, clean = lettered('JAPAN', 12), np.full((H, W, 3), 130, np.uint8)
        it = {'n': 1, 'kind': 'on_art', 'box': [290, 330, 560, 420], 'text_box': [290, 330, 560, 420], 'text': 'JAPAN', 'lines': [[290, 330, 560, 420]],
              'sure': True, 'cleaned': ['fragment_1_1'], 'texts': {'es': ['fragment_1_1']}, 'hint': {'letter_height': 50, 'stroke': {'color': '#ffffff', 'width': 12.0}}}
        p = next(x for x in run(raw, clean, lettered('JAPON', 0), it, size=60)['problems'] if x['kind'] == 'outline')
        self.assertIn('no outline', p['measure'])
        self.assertIn('"color":"#ffffff"', p['fix'].replace(' ', ''))

    def test_black_dialogue_in_a_white_balloon_has_no_outline_to_ask(self):
        raw = page('HELLO', at=(150, 170))
        r = run(raw, page(), page('HOLA', at=(160, 170)), item(1, box=(145, 140, 270, 175)))
        self.assertNotIn('outline', kinds(r))


DEJAVU = '/usr/share/fonts/truetype/dejavu/DejaVuSans-%s.ttf'


class Shadow(unittest.TestCase):
    """missing_shadow: SBR's yellow letters, their black outline cast down and right in the raw, set with the outline alone."""

    @staticmethod
    def letters(dx, dy):
        img = np.full((80, 200, 3), 255, np.uint8)
        for i in range(4):
            x, y = 20 + 44 * i, 20
            cv2.rectangle(img, (x - 2, y - 2), (x + 26 + 2 + dx, y + 30 + 2 + dy), (0, 0, 0), -1)
            cv2.rectangle(img, (x, y), (x + 26, y + 30), (41, 187, 235), -1)  # (#ebbb29, BGR)
        return img

    def test_the_outline_alone_wants_the_raws_shadow(self):
        box, white = [5, 5, 195, 75], [255, 255, 255]
        got = R.missing_shadow({'k': 1.0, 'rawv': self.letters(2, 2), 'final': self.letters(0, 0)}, box, box, white)
        self.assertEqual(got['said'], "no shadow; the raw's outline is cast 2.8 px down and right")
        self.assertEqual(got['shadow'], {'distance': 2.8, 'angle': 135, 'color': '#000000'})
        # (cast like the raw's, or the raw's even all round: nothing to say)
        self.assertIsNone(R.missing_shadow({'k': 1.0, 'rawv': self.letters(2, 2), 'final': self.letters(2, 2)}, box, box, white))
        self.assertIsNone(R.missing_shadow({'k': 1.0, 'rawv': self.letters(0, 0), 'final': self.letters(0, 0)}, box, box, white))


class SfxWeight(unittest.TestCase):
    def sfx(self, face):
        from PIL import Image, ImageDraw, ImageFont
        im = Image.new('RGB', (W, H), (255, 255, 255))
        ImageDraw.Draw(im).text((300, 330), 'Shut', font=ImageFont.truetype(DEJAVU % 'Bold', 90), fill=(30, 30, 30))
        im = np.array(im)
        # (production's image has no DejaVu ExtraLight: the same letters, thinned)
        return im if face == 'Bold' else cv2.dilate(im, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))

    def test_a_brush_much_lighter_than_the_raws(self):
        # (a thin font for a heavy brush SFX: f8's "Clac" in the agent's font over the tool's pick)
        raw, clean = self.sfx('Bold'), np.full((H, W, 3), 255, np.uint8)
        it = {'n': 7, 'kind': 'on_art', 'sfx': True, 'box': [290, 330, 560, 440], 'text_box': [290, 330, 560, 440], 'text': 'Shut',
              'lines': [[290, 330, 560, 440]], 'sure': True, 'cleaned': ['fragment_7_1'], 'texts': {'es': ['fragment_7_1']},
              'font_hint': {'family': 'Humbucker Nasty'}}
        r = run(raw, clean, self.sfx('ExtraLight'), it, size=90)
        p = next(x for x in r['problems'] if x['kind'] == 'weight')
        self.assertIn('lighter', p['why'])
        self.assertIn('Humbucker Nasty', p['fix'])
        self.assertLess(r['measures']['weight_of_raw'], 0.7)
        self.assertNotIn('weight', kinds(run(raw, clean, self.sfx('Bold'), it, size=90)))


class Page(unittest.TestCase):
    def test_bold_on_most_texts_is_the_pages_problem(self):
        rows = [{'n': n, 'faux_bold': True, 'heavy': 1.35} for n in (1, 2, 3)] + [{'n': 4, 'faux_bold': False, 'heavy': 1.0}]
        got = R.page_problems(rows, {'bold_rule': 'auto'})
        self.assertEqual([p['kind'] for p in got], ['bold'])
        self.assertIn('edit_text {"n":1,"bold":false}', got[0]['fix'])
        self.assertEqual(R.page_problems(rows, {'bold_rule': True}), [])
        self.assertEqual(R.page_problems(rows[:2] + rows[3:], {'bold_rule': 'auto'}), [])

    @staticmethod
    def breath(n, font, lean, raw_lean, fix):
        me = {'raw_letter_height': 10.0, 'raw_weight': 0.18, 'raw_lean': raw_lean, 'lean': lean}
        said = 'upright where the raw\'s letters lean' if abs(lean) < abs(raw_lean) else 'leaning where the raw\'s stand'
        pr = [{'kind': 'font', 'measure': f'{font}: {said} (lean {lean:+.0f}° against {raw_lean:+.0f}°)', 'fix': fix}] if fix else []
        return {'n': n, 'font': font, 'measures': me, 'problems': pr}

    def test_alike_items_lean_alike(self):
        # (H2-2's breath balloons: "HAH" leaning 26, 22 and 22 in the raw, one lean for the three)
        rows = [self.breath(9, 'New Era Casual', 0, 26, 'letter_items {"lang":"es","items":[{"n":9,"text":"…","skew": 26.0}]}'),
                self.breath(10, 'CCDashDecent', 0, 22, 'letter_items {"lang":"es","items":[{"n":10,"text":"…","font": "CCDashDecent-BoldItalic.ttf", "skew": 10.0}]}'),
                self.breath(11, 'SequentialistBB', 0, 22, 'letter_items {"lang":"es","items":[{"n":11,"text":"…","skew": 22.0}]}')]
        R.alike_leans(rows)
        self.assertIn('"skew": 22.0}', rows[0]['problems'][0]['fix'])
        self.assertIn('"skew": 10.0}', rows[1]['problems'][0]['fix'])
        self.assertIn('"skew": 22.0}', rows[2]['problems'][0]['fix'])

    def test_leaning_where_the_raw_stands_takes_its_alike_items_font(self):
        # (H2-2's "HAH" 7 in an italic shout font: New Era Casual like 2 and 3, not match_font's jagged marker)
        rows = [self.breath(7, 'CC Wild Words Int', 20, 0, 'match_font {"n":7}, then edit_text {"n":7,"font":"<the closest>"}'),
                self.breath(2, 'New Era Casual', 0, 0, None), self.breath(3, 'New Era Casual', 0, 0, None)]
        R.alike_leans(rows)
        self.assertTrue(rows[0]['problems'][0]['fix'].startswith('letter_items {"items":[{"n":7,"text":"…","font":"New Era Casual"}]}'))
        # (bigger, as heavy: the same lettering; its font_hint gives way too)
        rows[1]['measures']['raw_letter_height'] = rows[2]['measures']['raw_letter_height'] = 30.0
        rows[0]['problems'][0]['fix'] = 'letter_items {"lang":"es","items":[{"n":7,"text":"…","font":"DJB Meet Me at My Locker"}]} (its font_hint)'
        R.alike_leans(rows)
        self.assertIn('"font":"New Era Casual"', rows[0]['problems'][0]['fix'])
        # (none alike: as review said)
        rows[1]['measures']['raw_weight'] = rows[2]['measures']['raw_weight'] = 0.3
        rows[0]['problems'][0]['fix'] = 'match_font {"n":7}'
        R.alike_leans(rows)
        self.assertEqual(rows[0]['problems'][0]['fix'], 'match_font {"n":7}')

    def test_a_sound_effect_never_takes_the_dialogues_font(self):
        # (QP4's facil p001 "Clac" leaning +12° where the raw stands: its fix stays its own, not New Wild Words)
        own = 'letter_items {"lang":"es","items":[{"n":7,"text":"…","skew":-14.0}]} (its sfx face kept, leaning -2° like the raw\'s)'
        rows = [dict(self.breath(7, 'brush-tipTexe TRIAL', 12, -2, own), kind='sfx'),
                self.breath(2, 'New Wild Words', 0, 0, None), self.breath(3, 'New Wild Words', 0, 0, None)]
        del rows[0]['font']
        R.alike_leans(rows)
        self.assertEqual(rows[0]['problems'][0]['fix'], own)


class Punctuation(unittest.TestCase):
    def test_marks_that_close_what_others_open(self):
        self.assertEqual(R.unpaired('¿ME ESCUCHAS, MALDITO BASTARDO!?'), ('¿', '!?', '¡¿…?!'))
        self.assertEqual(R.unpaired('¡HOLA?')[2], '¡¿…?!')
        # (as many opening as closing: QP3 facil p002's "¡HAZLO!!")
        self.assertEqual(R.unpaired('¡HAZLO!!'), ('¡', '!!', '¡…! or ¡¡…!!'))
        self.assertIsNotNone(R.unpaired('¡¡NO!!!'))
        for ok in ('¡¿QUÉ?!', '¿¡Q-QUÉ…!? ¡ES SOLO!', '¡¡NO!!', '¿EH? ¿SE FUE?', 'HOLA!?', '…Y ESO?', '¿¡ME ESCUCHAS, MALDITO!?'):
            self.assertIsNone(R.unpaired(ok), ok)


class CutBreath(unittest.TestCase):
    """A breath rule (HAH -> HAA) is for whole breaths: QP1's sbr p002 "H…" lettered "HAA…" is a minor note."""
    def test_a_cut_breath_lettered_whole(self):
        self.assertEqual(R.cut_breath('H...', 'HAA…'), ('HAA…', 'H...'))
        self.assertEqual(R.cut_breath('MM…', 'MMMM...'), ('MMMM...', 'MM…'))
        self.assertEqual(R.severity(R.problem('breath', '', '', ''), {}), 'minor')
        # (the raw's letters kept, a whole breath, a stammer translated by a word, a word after the cut)
        for raw, ours in (('H...', 'H…'), ('HAH', 'HAA'), ('I...', 'IBA…'), ('OH...', 'OH... NO'), ('UH..', 'EH..')):
            self.assertIsNone(R.cut_breath(raw, ours), (raw, ours))


class Smear(unittest.TestCase):
    def wall(self):
        """A wall of windows, 18 px across and 26 down, the clean's region in the middle."""
        img = np.full((400, 400, 3), 235, np.uint8)
        for y in range(6, 400, 26):
            for x in range(4, 400, 18):
                cv2.rectangle(img, (x, y), (x + 11, y + 14), (30, 30, 30), -1)
        reg = np.zeros(img.shape[:2], bool); reg[120:280, 100:300] = True
        return img, reg

    def test_a_blurred_band_is_a_smear(self):
        raw, reg = self.wall()
        clean = raw.copy()
        clean[reg] = cv2.GaussianBlur(raw, (0, 0), 9)[reg]
        gone = R.changed(raw, clean, np.ones(reg.shape, np.uint8))
        m, per = R.smear(raw, clean, gone)
        self.assertIsNotNone(m)
        self.assertGreater((m & reg).sum(), 0.3 * reg.sum())
        self.assertIn(per, (18, 26))  # (the ground repeats: a pattern fill's)

    def test_unchanged_wall_inside_the_fill_is_still_the_fill(self):
        # (Manga LaMa leaves white wall as it was between its blur: the region is the whole fill)
        raw, reg = self.wall()
        clean = raw.copy()
        b = cv2.GaussianBlur(raw, (0, 0), 9)
        part = reg.copy(); part[:, 190:210] = False
        clean[part] = b[part]
        m, _ = R.smear(raw, clean, R.changed(raw, clean, np.ones(reg.shape, np.uint8)))
        self.assertIsNotNone(m)

    def test_a_good_fill_is_none(self):
        raw, reg = self.wall()
        clean = raw.copy()
        clean[reg] = np.roll(raw, 26, 0)[reg]  # (the wall again, a period down)
        clean[150:160, 150:250] = 230  # (and a little changed so the clean is there)
        m, _ = R.smear(raw, clean, R.changed(raw, clean, np.ones(reg.shape, np.uint8)))
        self.assertIsNone(m)

    def test_flat_ground_is_none(self):
        raw = np.full((300, 300, 3), 240, np.uint8)
        cv2.putText(raw, 'TEXT', (60, 160), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 8)
        clean = np.full_like(raw, 240)
        m, _ = R.smear(raw, clean, R.changed(raw, clean, np.ones(raw.shape[:2], np.uint8)))
        self.assertIsNone(m)

    def test_drawn_on_one_side_only_is_none(self):
        # (a white panel the text was on, a coat's hatching beside it: SBR p001's "YOU'RE PERCEPTIVE")
        raw = np.full((300, 400, 3), 250, np.uint8)
        for x in range(300, 400, 4):
            cv2.line(raw, (x, 0), (x - 60, 300), (40, 60, 40), 1)
        cv2.putText(raw, 'TEXT', (40, 160), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (0, 0, 0), 10)
        clean = raw.copy(); clean[100:190, 30:290] = 250
        m, _ = R.smear(raw, clean, R.changed(raw, clean, np.ones(raw.shape[:2], np.uint8)))
        self.assertIsNone(m)


    def test_a_band_of_blur_inside_a_large_fill_is_a_smear(self):
        # (DN p002 item 1: the windows' rows blurred inside a fill whose tone keeps most of the city's fine energy)
        raw, _ = self.wall()
        reg = np.zeros(raw.shape[:2], bool); reg[60:340, 60:340] = True
        clean = raw.copy()
        clean[reg] = np.roll(raw, 26, 0)[reg]
        band = reg.copy(); band[:180] = False; band[240:] = False
        clean[band] = cv2.GaussianBlur(raw, (0, 0), 3)[band]
        clean[100:110, 100:300] = 230
        m, _ = R.smear(raw, clean, R.changed(raw, clean, np.ones(reg.shape, np.uint8)))
        self.assertIsNotNone(m)
        self.assertGreater((m & band).sum(), 0.5 * band.sum())
        self.assertLess((m & reg & ~band).sum(), 0.2 * (reg & ~band).sum())

    def test_a_tone_redrawn_softer_is_none(self):
        # (dn p001's FLIP: Manga LaMa's tone a little softer than the raw's dots is tone_rescreen's, no smear)
        raw = np.full((300, 300, 3), 240, np.uint8)
        for y in range(0, 300, 6):
            for x in range(0, 300, 6):
                cv2.circle(raw, (x + 3 * ((y // 6) % 2), y), 2, (20, 20, 20), -1)
        reg = np.zeros(raw.shape[:2], bool); reg[100:200, 80:220] = True
        clean = raw.copy(); clean[reg] = cv2.GaussianBlur(raw, (0, 0), 1.0)[reg]
        m, _ = R.smear(raw, clean, R.changed(raw, clean, np.ones(reg.shape, np.uint8)))
        self.assertIsNone(m)


class SmearFix(unittest.TestCase):
    """The fix a smear offers is one that can be done: a pattern fill when its dry run takes the letters, a smaller
    mask when the clean took far more than them, else by hand."""
    def letters(self, img):
        cv2.putText(img, 'TEXT', (110, 215), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 16)
        cv2.putText(img, 'TEXT', (110, 215), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 6)
        return img

    def test_a_wall_of_windows_is_a_pattern(self):
        raw = np.full((400, 460, 3), 235, np.uint8)
        for y in range(6, 400, 26):
            for x in range(4, 460, 18):
                cv2.rectangle(raw, (x, y), (x + 11, y + 14), (30, 30, 30), -1)
        raw = self.letters(raw)
        sm = np.zeros(raw.shape[:2], bool); sm[150:235, 100:360] = True
        self.assertEqual(R.smear_fix(raw, sm, sm), 'pattern')

    def test_a_ground_that_repeats_nothing(self):
        rng = np.random.default_rng(3)
        raw = np.full((400, 460, 3), 235, np.uint8)
        for _ in range(120):
            x, y = (int(v) for v in rng.integers(0, 460, 2))
            cv2.line(raw, (x, y), (x + int(rng.integers(-60, 60)), y + int(rng.integers(-60, 60))), (30, 30, 30), 2)
        raw = self.letters(raw)
        sm = np.zeros(raw.shape[:2], bool); sm[150:235, 100:360] = True
        big = np.zeros(raw.shape[:2], bool); big[120:270, 60:420] = True
        self.assertEqual(R.smear_fix(raw, big, sm), 'mask')  # (the clean took far more than the letters)
        ink = cv2.dilate(((cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) > 245) & sm).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        self.assertIsNone(R.smear_fix(raw, ink, sm))  # (its mask was the letters already)


class Unstacked(unittest.TestCase):
    """Fire Punch p012's "WHAT?" a letter a line down a thin balloon, lettered "¿QUÉ?" on one line: review says so."""
    WHAT = {'kind': 'balloon', 'text': 'WHAT?', 'text_box': [1545, 233, 1604, 412], 'box': [1514, 212, 1625, 441], 'lines': [[1554, 247, 1592, 404]],
            'hint': {'angle': 0.0, 'letter_height': 23.5}}

    def test_one_line_across_where_the_raw_stacks(self):
        self.assertIn('1 line across ("¿QUÉ?")', R.unstacked(self.WHAT, [{'text': '¿QUÉ?'}]))
        self.assertIsNotNone(R.unstacked(self.WHAT, [{'text': '¿QU\nÉ?'}]))

    def test_stacked_like_the_raw_or_no_stack_on_the_raw(self):
        self.assertIsNone(R.unstacked(self.WHAT, [{'text': '¿\nQ\nU\nÉ\n?'}]))
        self.assertIsNone(R.unstacked(self.WHAT, [{'text': 'H\nA\nA\nH\n…'}]))
        self.assertIsNone(R.unstacked(self.WHAT, []), 'nothing lettered: untouched says so')
        self.assertIsNone(R.unstacked(dict(self.WHAT, lines=[[1500, 247, 1650, 280]]), [{'text': '¿QUÉ?'}]))


class LeftOnTheClean(unittest.TestCase):
    """The clean has no text: raw letters of a rejected item still on it are the page's blocker (f1's "Nyan~")."""
    RULES = {'obra': {'idioma_original': 'en'}}

    def ctx(self, raw, clean):
        return {'raw1': raw, 'clean': clean, 'k': 1.0, 'rules': self.RULES}

    def rej(self, **kw):
        return {'n': 3, 'kind': 'on_art', 'box': [140, 130, 290, 180], 'text_box': [145, 135, 280, 175], 'text': 'Nyan~', 'sure': True, **kw}

    def test_a_rejected_items_letters_left(self):
        raw = page('NYAN')
        got = R.rejected_left([self.rej()], self.ctx(raw, raw))
        self.assertEqual([p['kind'] for p in got], ['text_left'])
        self.assertEqual(got[0]['severity'], 'blocker')
        self.assertIn('detect {"unreject":[3]}', got[0]['fix'])

    def test_cleaned_or_not_lettering_says_nothing(self):
        raw, clean = page('NYAN'), page()
        self.assertEqual(R.rejected_left([self.rej()], self.ctx(raw, clean)), [])
        # (a proposal the agent judged no lettering, nothing read there, the drawing's kana on a Latin raw)
        for r in (self.rej(sure=False), self.rej(text=''), self.rej(text='おー')):
            self.assertEqual(R.rejected_left([r], self.ctx(raw, raw)), [])

    def test_a_rejected_word_the_model_is_sure_of_unread(self):
        # (Fire Punch p001's "THOK": sure by the mask model's letters, its text unread, rejected and left)
        raw = page('THOK')
        got = R.rejected_left([self.rej(text='[?]', sfx=True)], self.ctx(raw, raw))
        self.assertEqual([p['severity'] for p in got], ['blocker'])
        self.assertEqual(R.rejected_left([self.rej(text='[?]', sure=False)], self.ctx(raw, raw)), [], 'a proposal the model doubts too')

    def test_a_rejected_window_grid_is_the_drawing(self):
        # (QP2's dn p002 item 4: the tower's windows, read "E 图 EBBB BE目B", rejected by the agent: no text_left)
        raw = page()
        for r in range(8):
            for c in range(12):
                x, y = 150 + c * 11, 137 + r * 5
                raw[y:y + 3, x:x + 4] = 0
        win = self.rej(text='E\n图\nEBBB\nBE目B\nI E\n6 』\nE BEI\n■B')
        self.assertEqual(R.rejected_left([win], self.ctx(raw, raw)), [])
        self.assertLess(R.read_as_words(win['text']), 0.6)
        self.assertEqual(R.read_as_words('Nyan~'), 1.0)

    def test_lost_art_is_a_balloons(self):
        # (on the art the whole item is its letters: an outlined "Nyan~" cleaned is no lost mark)
        raw = page()
        cv2.rectangle(raw, (150, 120), (175, 200), (0, 0, 0), -1)
        cv2.putText(raw, 'HI', (190, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        clean = page()
        it = item(box=(145, 135, 280, 175))
        ctx = {'raw1': raw, 'clean': clean, 'k': 1.0}
        self.assertEqual([p['kind'] for p in R.lost_art([it], ctx)], ['lost_art'])
        self.assertEqual(R.lost_art([dict(it, kind='on_art', sfx=True)], ctx), [])


class SolidLeft(unittest.TestCase):
    def test_a_sounds_bar_left_black_on_the_clean(self):
        # (Fire Punch p001's THOK: the T's top bar and the H's legs left black, the model on the clean reading no letter there)
        import textmask
        raw = np.full((400, 300, 3), 255, np.uint8)
        raw[60:100, 60:200] = 0
        raw[100:300, 110:150] = 0
        labels = np.zeros((400, 300), np.uint16)
        labels[120:300, 110:150] = 1
        got = textmask.Pieces([{'id': 1, 'group': 1, 'box': [110, 120, 150, 300], 'area': 7200, 'score': 0.9, 'suggested': True}], labels)
        it = {'n': 1, 'sfx': True, 'text_box': [105, 115, 155, 305], 'hint': {'letter_height': 190}}
        clean = np.full_like(raw, 255)
        cr = [0, 0, 300, 400]
        self.assertFalse(R.solid_left(raw, clean, (got, None, {1: 1}), it, cr, clean.shape, 1.0).any(), 'all gone')
        clean[60:100, 60:200] = 0
        clean[200:202, 110:150] = 30
        left = R.solid_left(raw, clean, (got, None, {1: 1}), it, cr, clean.shape, 1.0)
        self.assertTrue(left[80, 100], 'the bar')
        self.assertFalse(left[201, 120], 'a thin stroke the clean drew across')

    def test_a_sounds_foot_left_on_the_page_edge(self):
        # (THOK's legs run off the page's foot: Manga LaMa left their last rows as black blobs, half a bar high)
        import textmask
        raw = np.full((400, 300, 3), 255, np.uint8)
        raw[200:400, 110:150] = 0
        labels = np.zeros((400, 300), np.uint16)
        labels[220:400, 110:150] = 1
        got = textmask.Pieces([{'id': 1, 'group': 1, 'box': [110, 220, 150, 400], 'area': 7200, 'score': 0.9, 'suggested': True}], labels)
        it = {'n': 1, 'sfx': True, 'text_box': [105, 215, 155, 400], 'hint': {'letter_height': 190}}
        clean = np.full_like(raw, 255)
        clean[393:400, 112:148] = 0
        left = R.solid_left(raw, clean, (got, None, {1: 1}), it, [0, 0, 300, 400], clean.shape, 1.0)
        self.assertTrue(left[397, 130], 'the blob on the edge')


class Sheet(unittest.TestCase):
    def test_one_picture_with_every_item(self):
        rows = [{'n': 1, 'crop': [90, 70, 330, 250], 'problems': []},
                {'n': 2, 'crop': [10, 10, 100, 80], 'problems': [{'kind': 'size'}]}]
        import base64
        b = base64.b64decode(R.sheet(page('HELLO'), page('HOLA'), rows))
        im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(im)
        self.assertGreater(im.shape[1], 300)

    def test_a_proposal_left_as_the_raw_is_grey_not_red(self):
        # (q12's 6 and 7: not in page_auto's left, framed red as "untouched" in its picture)
        import base64
        unt = [{'kind': 'untouched'}]
        for prop, red in ((True, False), (False, True)):
            rows = [{'n': 6, 'crop': [10, 10, 100, 80], 'problems': unt, 'proposal': prop}]
            im = cv2.imdecode(np.frombuffer(base64.b64decode(R.sheet(page('A'), page('A'), rows)), np.uint8), cv2.IMREAD_COLOR)
            px = im[im.shape[0] // 2, 1].astype(int)
            self.assertEqual(px[2] > px[0] + 60, red)


class Severity(unittest.TestCase):
    def sev(self, kind, measure='', **me):
        return R.severity({'kind': kind, 'measure': measure}, me)

    def test_a_little_small_is_minor_much_smaller_a_blocker(self):
        self.assertEqual(self.sev('size', of_raw=0.84, width=0.85), 'minor')
        self.assertEqual(self.sev('size', of_raw=0.73, width=0.9), 'blocker')
        # (f3's 0.78 in a block 0.58 as wide as the raw's: small and not filling its balloon)
        self.assertEqual(self.sev('size', of_raw=0.78, width=0.58), 'blocker')
        self.assertEqual(self.sev('size', of_raw=1.3), 'blocker')
        self.assertEqual(self.sev('size'), 'blocker')

    def test_a_smaller_block_with_letters_as_tall_is_minor(self):
        self.assertEqual(self.sev('block', of_raw=0.94, width=0.52), 'minor')
        self.assertEqual(self.sev('block', of_raw=0.7, width=0.7), 'blocker')

    def test_a_line_count_is_minor_a_break_unlike_the_raws_a_blocker(self):
        self.assertEqual(self.sev('lines', '6 lines where the raw has 9 (its 8 words take 8 at most)'), 'minor')
        self.assertEqual(self.sev('lines', '"NYA?" not alone on the last line as the raw\'s last word'), 'blocker')
        self.assertEqual(self.sev('lines', '"NYA?" not alone on the last line as the raw\'s last word; 3 lines where the raw has 5'), 'blocker')

    def test_a_hyphen_and_a_proposal_left_are_minor(self):
        self.assertEqual(self.sev('hyphen'), 'minor')
        self.assertEqual(R.severity({'kind': 'untouched'}, {}, proposal=True), 'minor')
        # (H2-2: one short line level where the raw's small letters tilt, by sfxfit.line_angle: a note)
        self.assertEqual(self.sev('angle', line_angle=True), 'minor')
        self.assertEqual(self.sev('angle'), 'blocker')
        self.assertEqual(R.severity({'kind': 'untouched'}, {}), 'blocker')
        for k in ('leftover', 'stain', 'outside', 'shadow', 'leading', 'bold', 'weight', 'off_centre', 'outline_cross', 'waiting'):
            self.assertEqual(self.sev(k, of_raw=1.0), 'blocker', k)

    def test_the_verdict_is_no_on_a_blocker_only(self):
        rows = [{'n': 1, 'problems': [{'kind': 'size', 'measure': ''}], 'measures': {'of_raw': 0.85, 'width': 0.9}},
                {'n': 2, 'problems': [], 'measures': {}}]
        self.assertEqual(R.graded(rows, []), 'bueno')
        self.assertEqual(rows[0]['problems'][0]['severity'], 'minor')
        self.assertTrue(rows[0]['ok'])
        rows[1]['problems'] = [{'kind': 'leftover', 'measure': ''}]
        self.assertEqual(R.graded(rows, []), 'no')
        self.assertFalse(rows[1]['ok'])
        self.assertEqual(R.graded(rows[:1], [{'kind': 'bold', 'severity': 'blocker'}]), 'no')


class Approved(unittest.TestCase):
    """What approved pages letter otherwise than the raw and a person passes (scripts/typing-bench.py, 38 pages)."""

    def test_the_end_of_the_tilt_search_is_no_angle(self):
        # (lines steeper than it searches: it would end at its limit, and level text read "against the raw's -25°")
        m = np.zeros((400, 400), np.uint8)
        for y in range(-300, 400, 40):
            cv2.line(m, (0, y), (400, y + 340), 1, 5)
        self.assertIsNone(R.mask_tilt(m > 0))
        m = np.zeros((400, 400), np.uint8)
        for y in range(30, 400, 40):
            cv2.line(m, (0, y), (400, y), 1, 5)
        self.assertEqual(R.mask_tilt(m > 0), 0.0)

    def test_a_line_count_near_the_raws_is_passed(self):
        self.assertTrue(R.count_only_near('13 lines where the raw has 11'))
        self.assertFalse(R.count_only_near('2 lines where the raw has 5'))
        self.assertFalse(R.count_only_near('1 lines where the raw has 8'))

    def test_a_last_word_no_nya(self):
        self.assertTrue(R.long_last_word('"DESEO." not alone on the last line as the raw\'s last word'))
        self.assertFalse(R.long_last_word('"NYA?" not alone on the last line as the raw\'s last word'))

    def test_a_cut_at_a_syllable_is_no_hyphen_problem(self):
        self.assertTrue(R.letterfit.own_hyphen('ARTEFAC-', 'ARTEFACTOS DE', True, keep=2))
        self.assertFalse(R.letterfit.own_hyphen('MALD-', 'MALDICIÓN', True, keep=2))


class FillOfItsGround(unittest.TestCase):
    def test_thin_dark_letters_are_not_called_light(self):
        raw, clean = page('HELLO', thick=1), page()
        with mock.patch.object(R.flow, 'raw_style', return_value={'color': '#e7e4df', 'stroke': {'color': '#483c34', 'width': 1.0}}):
            r = run(raw, clean, page('HELLO', thick=1), item())
        self.assertNotIn('colour', kinds(r))


class FillIsGround(unittest.TestCase):
    def test_letters_read_as_their_grounds_colour_are_not_a_colour_problem(self):
        raw, clean = page('HELLO', thick=1), page()
        white = np.array([250.0, 250.0, 250.0])
        with mock.patch.object(R, 'colours', side_effect=[(white, np.array([60.0, 60.0, 60.0]), True), (np.array([50.0, 50.0, 50.0]), np.array([50.0, 50.0, 50.0]), False)]):
            r = run(raw, clean, page('HELLO', thick=1), item())
        self.assertNotIn('colour', kinds(r))


class LightNonsense(unittest.TestCase):
    def test_a_weight_far_past_any_letters_is_no_measure(self):
        raw, clean = page('HELLO', thick=6), page()
        # (the text's stroke, then the raw's: a fifth of it)
        with mock.patch.object(R, 'stroke', side_effect=[1.0, 5.0]):
            self.assertNotIn('weight', kinds(run(raw, clean, page('HELLO', thick=1), item())))


class Light(unittest.TestCase):
    def test_soft_letters_where_the_raws_are_heavy(self):
        # (SBR's red on yellow at 0.68-0.71 of the raw's weight: "fonts soft"; the fix a sketch page_auto leaves to the agent)
        raw, clean = page('HELLO', thick=6), page()
        # (the text's stroke, then the raw's: half of it, whichever OpenCV draws the glyphs)
        with mock.patch.object(R, 'stroke', side_effect=[1.0, 2.0]):
            r = run(raw, clean, page('HELLO', thick=1), item())
        p = next(p for p in r['problems'] if p['kind'] == 'weight')
        self.assertIn('lighter', p['why'])
        # (never "font: …" without a name: no face of the library known here, its faux bold)
        self.assertNotIn('"font":"…"', p['fix'])
        self.assertIn('"bold":true', p['fix'])
        self.assertLess(r['measures']['weight'] / r['measures']['raw_weight'], R.LIGHT)
        self.assertNotIn('weight', kinds(run(raw, clean, page('HELLO', thick=6), item())))

    def test_the_fix_names_a_face_as_heavy_that_fits(self):
        # (QP4 sbr p002: a heavier face failed size, a lighter one weight; the fix is the first that passes both)
        fo = {'ff': 'Ace.ttf', 'g': None, 'it': {}, 'raw_lh': 20.0, 'sure': True}
        faces = [('Heavy Wide', 'fonts/HeavyWide.ttf', '/f/HeavyWide.ttf', 1.0), ('Ace Bold', 'fonts/AceBold.ttf', '/f/AceBold.ttf', 0.95)]
        plans = {'fonts/HeavyWide.ttf': {'low': True, 'size': 14}, 'fonts/AceBold.ttf': {'low': False, 'size': 22, 'text': 'NO ME IMPORTA.', 'hscale': 100}}
        with mock.patch.object(R, 'heavier_faces', lambda *a: faces), mock.patch('fontpick.cap_ratio', lambda fp: 0.7), \
                mock.patch.object(R.letterfit, 'best_plan', lambda g, it, t, ff, *a: plans[ff]):
            fix = R.heavier_fix(5, fo, {'text': 'NO ME IMPORTA.', 'size': 21, 'hscale': 100}, 0.6, {'text': 'NO ME IMPORTA.'}, False)
        self.assertIn('"font": "fonts/AceBold.ttf"', fix)
        self.assertIn('"size": 22', fix)
        self.assertIn('Ace Bold: 0.95', fix)


class Gold(unittest.TestCase):
    """The person's verdicts (testdata/review_gold.json: pages rebuilt as they judged them, review's measures on
    each item): PERFECT pages "bueno", marked items a blocker, unmarked ones none, as many as when it was made."""
    gold = __import__('json').load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'testdata', 'review_gold.json'), encoding='utf-8'))

    def graded(self, pg):
        rows = [{'n': e['n'], 'problems': [{'kind': p[0], 'measure': p[1] if len(p) > 1 else ''} for p in e['problems']],
                 'measures': e['measures'], 'proposal': e.get('proposal')} for e in pg['items']]
        page_pr = [{'kind': p[0], 'severity': 'blocker'} for p in pg.get('page') or []]
        return R.graded(rows, page_pr), {r['n']: r['ok'] for r in rows}

    def test_the_verdicts_are_the_persons(self):
        for name, pg in self.gold['pages'].items():
            self.assertEqual(self.graded(pg)[0], pg['person'], name)

    def test_items_agree_with_the_marks(self):
        agree = judged = 0
        for pg in self.gold['pages'].values():
            ok = self.graded(pg)[1]
            for e in pg['items']:
                if e.get('person'):
                    judged += 1
                    agree += ok[e['n']] == (e['person'] == 'good')
        # (when made: 2 left, SBR's shadow on "¡SI QUISIERA" the person passed, and f3's 1, marked for the page's
        # bold, with only a minor block of its own)
        self.assertGreaterEqual(agree, judged - 2)



class SfxLayer(unittest.TestCase):
    """A sound effect's layer against the raw's letters, while Manga LaMa waits too (q3-q8: "¡Clac!" level, in
    Gilles' Comic Font's even pen, for the brush "Shut" turned 16°)."""

    RAW = {'angle': {'angle': 16.0, 'sure': True, 'estimates': [18.0, 16.0, 12.8]}, 'stroke': {'sw': 0.087, 'slant': -4.0, 'contrast': 0.23, 'h': 90.0},
           'outlined': False}

    def check(self, style, stroke, raw=None):
        it = item(7, kind='on_art', sfx=True)
        layer = {'name': 'fragment_7_1', 'text': '¡Clac!', 'style': style}
        me = {}
        with mock.patch.object(R.sfxfit, 'measure', lambda raw1, it_: raw or self.RAW), \
                mock.patch.object(R.sfxfit, 'font_stroke', lambda fp, t, h: stroke), \
                mock.patch('agent._font_file_of', lambda name: 'x.ttf'):
            return R.sfx_layer(None, it, layer, 'es', me), me

    def test_level_in_a_pen_where_the_raw_is_a_turned_brush(self):
        pr, me = self.check({'font': "Gilles' Comic Font"}, dict(self.RAW['stroke'], contrast=0.13))
        self.assertEqual([p['kind'] for p in pr], ['angle', 'font'])
        self.assertIn('"angle":16.0', pr[0]['fix'])
        self.assertTrue(pr[1]['fix'].startswith('match_font {"n":7}'))
        self.assertEqual((me['angle'], me['raw_angle']), (0.0, 16.0))

    def test_turned_like_the_raw_in_a_brush(self):
        pr, _ = self.check({'font': 'Hipster Script', 'rotation': 15.0}, dict(self.RAW['stroke'], contrast=0.29))
        self.assertEqual(pr, [])

    def test_an_unsure_angle_or_outlined_letters_say_nothing(self):
        raw = dict(self.RAW, angle={'angle': 0.0, 'sure': False, 'estimates': [3.0, 12.0]}, outlined=True)
        pr, _ = self.check({'font': 'Dear Santa'}, dict(self.RAW['stroke'], contrast=0.1), raw)
        self.assertEqual(pr, [])


class WholeWhereHidden(unittest.TestCase):
    """q12: the third "Tap", half behind a wall (detect's partial), lettered whole over the wall."""
    def page_(self):
        g = np.full((300, 500), 255, np.uint8)
        cv2.putText(g, 'TAP', (60, 180), cv2.FONT_HERSHEY_SIMPLEX, 3.0, 20, 10)
        g[:, 200:260] = 70
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    def test_a_partial_item_lettered_whole_is_said_with_its_fix(self):
        it = {'n': 4, 'sfx': True, 'partial': True, 'text_box': [55, 110, 200, 185], 'hint': {'letter_height': 70}}
        got = R.whole_where_hidden(self.page_(), it, [{'name': 'fragment_4_1'}], 'es')
        self.assertEqual([p['kind'] for p in got], ['whole'])
        self.assertIn('"occlude":"like_raw"', got[0]['fix'])
        import auto
        self.assertEqual(auto.plan_fix(4, got, {'n': 4, 'text': 'Tap'})[0], {'n': 4, 'text': 'Tap', 'occlude': 'like_raw'})

    def test_hidden_or_not_partial_is_nothing(self):
        it = {'n': 4, 'sfx': True, 'partial': True, 'text_box': [55, 110, 200, 185], 'hint': {'letter_height': 70}}
        self.assertEqual(R.whole_where_hidden(self.page_(), it, [{'name': 'fragment_4_1', 'mask': True}], 'es'), [])
        self.assertEqual(R.whole_where_hidden(self.page_(), dict(it, partial=None), [{'name': 'fragment_4_1'}], 'es'), [])


class Handwriting(unittest.TestCase):
    """A handwriting raw (detect's hand) lettered in a comic font, or with a line of it dropped (q13's diary)."""
    IT = {'n': 11, 'hand': True, 'lines': [[0, 0, 9, 9]] * 4, 'font_hint': {'family': 'Written in the Stars', 'hand': True}}

    def test_a_comic_font_and_a_line_dropped(self):
        got = R.hand_problems(self.IT, {'style': {'font': 'Latin Anime Ice'}, 'text': 'XX, día XX\nMe acosaron\nE-ji Oqawa'}, 'es')
        self.assertEqual([p['kind'] for p in got], ['font', 'lines'])
        self.assertIn('"font":"Written in the Stars"', got[0]['fix'])
        self.assertIn('3 lines where the raw writes 4', got[1]['measure'])

    def test_a_hand_font_line_by_line_passes(self):
        lay = {'style': {'font': 'Written in the Stars'}, 'text': 'XX, día XX\nMe acosaron\nC-o Nakamura, D-rou\nE-ji Oqawa'}
        self.assertEqual(R.hand_problems(self.IT, lay, 'es'), [])
        self.assertEqual(R.hand_problems(dict(self.IT, font_hint={}), dict(lay, style={'font': 'KG Primary Penmanship'}), 'es'), [])


class SeeThroughClean(unittest.TestCase):
    """A clean on a see-through balloon: the drawing seen through where the letters were, no patch, no ghost."""

    def probs(self, clean, wide=False):
        import flow
        import test_flow
        raw, it_, _, _ = test_flow.see_page(wide=wide)
        st = flow.see_through_of(raw, it_)
        cr = flow.pad(it_['text_box'], 0.4, 12, raw.shape[1], raw.shape[0])
        me = {}
        return [p['kind'] for p in R.see_through_problems(raw, clean[cr[1]:cr[3], cr[0]:cr[2]], it_, st, cr, me)], me

    def test_the_drawing_redrawn_is_right(self):
        import test_flow
        _, _, clean, _ = test_flow.see_page()
        self.assertEqual(self.probs(clean)[0], [])

    def test_a_fill_over_the_balloon_is_a_patch(self):
        import test_flow
        _, _, clean, _ = test_flow.see_page()
        fill = clean.copy()
        cv2.rectangle(fill, (125, 140), (430, 335), (235, 235, 235), -1)
        self.assertIn('patch', self.probs(fill)[0])

    def test_letters_left_past_the_rim_are_a_leftover(self):
        # (yeo's "ACQUAINTANCE" across its balloon's rim, a caption's A past its box: the mask missed them)
        import test_flow
        raw, _, clean, letters = test_flow.see_page(wide=True)
        self.assertNotIn('leftover', self.probs(clean, True)[0])
        left = clean.copy()
        out = np.zeros(letters.shape, bool)
        out[:, 430:] = True
        # (as the raw has them there: black on their white rim)
        left[(cv2.dilate(letters.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & out] = 255
        left[letters & out] = 0
        got, me = self.probs(left, True)
        self.assertIn('leftover', got)
        self.assertGreater(me['see_left'], 100)

    def test_grey_outlines_of_the_letters_are_ghosts(self):
        import test_flow
        raw, _, clean, letters = test_flow.see_page()
        ghost = clean.copy()
        edge = (cv2.dilate(letters.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~(cv2.erode(letters.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        ghost[edge] = (120, 120, 120)
        self.assertIn('ghost', self.probs(ghost)[0])


class SmallBlockTest(unittest.TestCase):
    def test_a_block_that_does_not_fill_its_balloon(self):
        # (L3-2's 13, 0.88 by 0.48. Its laugh, 0.9 of the raw's letters in 0.80 by 0.94, went with what approved pages do: 58 notes on 38 pages)
        self.assertFalse(R.small_block(0.9, 0.8, 0.94))
        self.assertTrue(R.small_block(0.65, 0.88, 0.48))
        self.assertTrue(R.small_block(0.9, 0.7, 0.7))

    def test_letters_like_the_raws_or_a_block_as_big(self):
        # (its letters at the raw's height; 14's block 1.12 by 0.89; Death Note's "ESO...", twice as wide and half as
        # tall, and its 5 and 10, as wide as the raw's; no letters measured)
        self.assertFalse(R.small_block(1.02, 0.87, 0.65))
        self.assertFalse(R.small_block(0.91, 1.12, 0.89))
        self.assertFalse(R.small_block(0.9, 2.0, 0.5))
        self.assertFalse(R.small_block(0.93, 0.99, 0.69))
        self.assertFalse(R.small_block(0.9, 0.98, 0.75))
        self.assertFalse(R.small_block(None, 0.5, 0.5))


class WhileWaiting(unittest.TestCase):
    """L4-5's 6: a see-through balloon over a sign, Manga LaMa waiting, its text set in one line across the panel
    (edit_text on letter_items' point text): review said "bueno"."""
    def setUp(self):
        self.it = {'n': 6, 'kind': 'balloon', 'balloon_box': [243, 30, 484, 614], 'text_box': [258, 177, 542, 527],
                   'lines': [[317, 220, 415, 264], [265, 266, 461, 307], [265, 353, 458, 390], [258, 400, 542, 527]]}
        # (its light as balloon_inside found it: a band in pieces along the outline, the sign's letters cutting it)
        self.band = np.zeros((H, W), bool)
        self.band[200:300, 235:250] = self.band[200:300, 478:492] = True

    def check(self, box):
        tm = np.zeros((H, W), bool)
        x0, y0, x1, y1 = box
        tm[y0:y1, x0:x1] = True
        with mock.patch.object(R.flow, 'balloon_inside', return_value=self.band):
            return R.outside_room(np.zeros((H, W, 3), np.uint8), self.it, [0, 0, W, H], (H, W), 1.0, tm, 6)

    def test_a_block_outside_its_balloon_is_said(self):
        p = self.check((42, 220, 685, 270))
        self.assertEqual(p['kind'], 'outline_cross')
        self.assertIn('"text":"…"', p['fix'])

    def test_a_block_inside_like_the_raws_is_not(self):
        self.assertIsNone(self.check((273, 222, 454, 404)))

    def test_nor_where_the_raws_lines_leave_the_balloon_too(self):
        self.it['lines'] = [[42, 220, 685, 270]]
        self.assertIsNone(self.check((42, 220, 685, 270)))


class LayerFont(unittest.TestCase):
    def test_the_face_of_the_layer_or_its_hint(self):
        # (SBR's "CC Wild Words Int" Bold Italic: the view gave no face, the family's first was its Italic)
        got = []
        files = {'CC Wild Words Int': 'CC Wild Words Int Italic.ttf', 'CC Wild Words Int Bold Italic': 'CC Wild Words Int Bold Italic.ttf'}

        def file_of(name):
            got.append(name)
            if name not in files:
                raise ValueError(name)
            return files[name]
        hint = {'family': 'CC Wild Words Int', 'face': 'Bold Italic'}
        # (a library that serves no file by its face, only agent's names: the real one, when a module before this one left
        # the root on it, answered with its own folder)
        with mock.patch('agent._font_file_of', side_effect=file_of), mock.patch.object(R.flow, 'text_font', side_effect=lambda st: st['font']):
            self.assertEqual(R.layer_font_file({'font': 'CC Wild Words Int', 'fontStyle': ''}, hint), 'CC Wild Words Int Bold Italic.ttf')
            self.assertEqual(R.layer_font_file({'font': 'CC Wild Words Int', 'fontStyle': 'Bold Italic'}), 'CC Wild Words Int Bold Italic.ttf')
            self.assertEqual(R.layer_font_file({'font': 'CC Wild Words Int', 'fontStyle': ''}), 'CC Wild Words Int Italic.ttf')
            # (another family's hint says nothing of this one's face; a face the library lacks: the family's)
            self.assertEqual(R.layer_font_file({'font': 'CC Wild Words Int'}, {'family': 'Anime Ace', 'face': 'Bold'}), 'CC Wild Words Int Italic.ttf')
            self.assertEqual(R.layer_font_file({'font': 'CC Wild Words Int', 'fontStyle': 'Bold'}), 'CC Wild Words Int Italic.ttf')


class OffPage(unittest.TestCase):
    def test_a_text_past_the_page_says_the_move_back(self):
        # (H2-3's stacked "Menu.1●FIN" ran 143 px past the bottom of its 2141 px page)
        got = R.off_page([82, 1950, 109, 2284], 1497, 2141)
        self.assertEqual((got['side'], got['by'], got['dx'], got['dy'], got['fits']), ('bottom', 143, 0, -145, True))
        self.assertEqual(R.severity(R.problem('off_page', '', '', ''), {}), 'blocker')

    def test_inside_or_a_hair_past_is_none(self):
        self.assertIsNone(R.off_page([10, 10, 100, 2140], 1497, 2141))
        self.assertIsNone(R.off_page([-1, 10, 100, 2142], 1497, 2141))
        self.assertIsNone(R.off_page(None, 1497, 2141))

    def test_bigger_than_the_page_asks_a_smaller_size(self):
        self.assertFalse(R.off_page([10, -50, 100, 2200], 1497, 2141)['fits'])


class WaitingApart(unittest.TestCase):
    def test_a_mask_no_item_says_waiting_makes_the_page_pendiente(self):
        # (CMP3-sonnet: fragment_10_1 over the hair, no item's box: "bueno" while it was queued in Manga LaMa)
        rows = [{'n': 5, 'problems': [], '_waits': ['fragment_5_1']}, {'n': 1, 'problems': []}]
        got = R.waiting_apart(rows, [{'name': 'fragment_5_1'}, {'name': 'fragment_10_1'}])
        self.assertEqual([(p['kind'], p['masks']) for p in got], [(R.WAITING, ['fragment_10_1'])])
        self.assertEqual(R.verdict_of([p['kind'] for p in got]), 'pendiente')
        self.assertEqual(R.waiting_apart(rows, [{'name': 'fragment_5_1'}]), [])
        self.assertEqual(R.waiting_apart(rows, []), [])


class Dismiss(unittest.TestCase):
    def test_an_eye_alarm_is_kept_a_measured_one_needs_anyway(self):
        # (QP2's facil p001 dismissed a real +12° against -2° lean "a ojo", facil p002 a 1.30x size)
        m = {'dismissed': [], 'proposed': {}, 'accepted': {}, 'round': 0}
        with mock.patch.object(R, 'memo', lambda *a: m), mock.patch.object(R, 'memo_save', lambda *a: None):
            kept, held = R.dismiss('p', 't01', 'p002', [{'n': 4, 'kind': 'text_left', 'why': 'windows'},
                                                       {'n': 7, 'kind': 'font', 'why': 'looks the same'}], 'agente:a')
            self.assertEqual([(d['n'], d['kind']) for d in kept], [(4, 'text_left')])
            self.assertEqual(held, [{'n': 7, 'kind': 'font'}])
            rows = [{'n': 7, 'crop': [10, 20, 110, 90], 'problems': [{'kind': 'font', 'measure': 'lean +12° against -2°'}]}]
            said = R.held_said(held, rows, 'es')[0]
            self.assertEqual(said['measure'], 'lean +12° against -2°')
            self.assertIn('box=10,20,110,90', said['look'])
            self.assertIn('"anyway": true', said['anyway'])
            kept, held = R.dismiss('p', 't01', 'p002', [{'n': 7, 'kind': 'font', 'why': 'the crop: same brush', 'anyway': True}], 'agente:a')
            self.assertEqual(held, [])
            self.assertEqual(R.dismissed_said(kept), ['descartado por el agente: item 7 font: the crop: same brush'])
            # (anyway first, never shown this round: held back with its numbers; the round after, again)
            kept, held = R.dismiss('p', 't01', 'p002', [{'n': 5, 'kind': 'outline', 'why': 'fine', 'anyway': True}], 'agente:a')
            self.assertEqual(held, [{'n': 5, 'kind': 'outline', 'early': True}])
            self.assertIn('anyway refused', R.held_said(held, rows, 'es')[0]['not_dismissed'])
            m['round'] = 1
            kept, held = R.dismiss('p', 't01', 'p002', [{'n': 5, 'kind': 'outline', 'why': 'fine', 'anyway': True}], 'agente:a')
            self.assertEqual(len(held), 1)
            kept, held = R.dismiss('p', 't01', 'p002', [{'n': 5, 'kind': 'outline', 'why': 'the crop: thin as the raw', 'anyway': True}], 'agente:a')
            self.assertEqual(held, [])
            with self.assertRaises(ValueError) as e:
                R.dismiss('p', 't01', 'p002', [{'n': 7}], 'agente:a')
            self.assertIn('{"name":"review","input":{"dismiss":[', str(e.exception))

    def test_anyway_after_its_agent_fetched_the_items_crop_this_round(self):
        # (QP4's facil p001: the agent had looked at item 7's compare crop, the plain dismiss first cost a call)
        m = {'dismissed': [], 'proposed': {}, 'accepted': {}, 'round': 1, 'round_at': 1000}
        d = tempfile.mkdtemp()
        seen = os.path.join(d, 'seen.jsonl')
        items = {'items': [{'n': 7, 'box': [100, 100, 200, 160]}]}
        with mock.patch.object(R, 'memo', lambda *a: m), mock.patch.object(R, 'memo_save', lambda *a: None), \
                mock.patch.object(R, 'seen_path', lambda *a: seen), mock.patch.object(R.P, 'detect_page', lambda *a, **k: items):
            mark = [{'n': 7, 'kind': 'font', 'why': 'the crop: the same brush', 'anyway': True}]
            for line, kept_ in (({'by': 'agente:b', 'box': [90, 90, 210, 170], 'at': 2000}, False),   # another agent's look
                                ({'by': 'agente:a', 'box': [90, 90, 210, 170], 'at': 500}, False),    # a round before
                                ({'by': 'agente:a', 'box': [0, 0, 3000, 4000], 'at': 2000}, False),   # the whole page
                                ({'by': 'agente:a', 'box': [90, 90, 210, 170], 'at': 2000}, True)):
                with open(seen, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(line) + '\n')
                m.pop('shown', None)
                kept, held = R.dismiss('p', 't01', 'p002', mark, 'agente:a')
                self.assertEqual(held == [], kept_, line)


class Tried(unittest.TestCase):
    def test_a_fix_tried_is_not_offered_again(self):
        # (QP4's facil p001 item 4: "leading 1.01" given in round 1, "1.0" in round 2, the lines as far apart)
        lead = 'its lines 42 raw px apart (1.50 capitals) where the raw\'s and its accents take 35 (1.26)'
        rows = [{'n': 4, 'problems': [{'kind': 'leading', 'measure': 'its lines 42 raw px apart (1.49 capitals) where the raw\'s and its accents take 35 (1.25)',
                                       'fix': 'edit_text {"n":4,"leading":1.0} (kept centred where it is)'}]},
                {'n': 7, 'kind': 'sfx', 'problems': [{'kind': 'font', 'measure': 'brush: leaning (lean +12° against -2°)', 'fix': 'letter_items {"items":[{"n":7,"skew":-14.0}]}'}]},
                {'n': 9, 'problems': [{'kind': 'leading', 'measure': 'its lines 30 raw px apart (1.30 capitals) where the raw\'s take 25 (1.1)', 'fix': 'edit_text {"n":9,"leading":1.1}'}]}]
        proposed = {'4:leading': {'fix': 'edit_text {"n":4,"leading":1.01} (kept centred where it is)', 'measure': lead, 'round': 0, 'by': 'page_auto'},
                    '7:font': {'fix': 'letter_items {"items":[{"n":7,"skew":-14.0}]}', 'measure': 'brush: leaning (lean +12° against -2°)', 'round': 1},
                    '9:leading': {'fix': 'edit_text {"n":9,"leading":1.1}', 'measure': 'its lines 40 raw px apart (1.70 capitals) where the raw\'s take 25 (1.1)', 'round': 1}}
        R.said_tried(rows, proposed)
        p4, p7, p9 = rows[0]['problems'][0], rows[1]['problems'][0], rows[2]['problems'][0]
        self.assertTrue(p4['fix'].startswith('a mano: its words in fewer'))
        self.assertIn('page_auto tried this fix', p4['tried'])
        self.assertEqual(R.severity(p4, {}), 'minor')
        self.assertTrue(p7['fix'].startswith('a mano: none: it is the sfx face'))
        self.assertEqual(R.severity(p7, {}), 'minor')
        # (moved by its fix but not enough: the next rung, still a blocker)
        self.assertTrue(p9['fix'].startswith('a mano:'))
        self.assertEqual(R.severity(p9, {}), 'blocker')
        # (Manga LaMa still waiting: as it was)
        w = [{'n': 5, 'problems': [{'kind': 'waiting', 'measure': 'waiting', 'fix': 'wait for it'}]}]
        R.said_tried(w, {'5:waiting': {'fix': 'wait for it', 'measure': 'waiting'}})
        self.assertEqual(w[0]['problems'][0], {'kind': 'waiting', 'measure': 'waiting', 'fix': 'wait for it'})
        # (another fix than the one tried: offered)
        rows[2]['problems'][0].update(fix='letter_items {"items":[{"n":9,"text":"…"}]}')
        rows[2]['problems'][0].pop('tried')
        R.said_tried(rows[2:], proposed)
        self.assertNotIn('tried', rows[2]['problems'][0])

    def test_at_the_largest_size_that_fits_is_a_note(self):
        # (QP3's sbr p002 "HAA" at 0.72 of the raw in its tiny balloon, the most it fits)
        self.assertEqual(R.severity({'kind': 'size', 'at_most': True}, {'of_raw': 0.72}), 'minor')
        self.assertEqual(R.severity({'kind': 'size'}, {'of_raw': 0.72}), 'blocker')


class RoundsOver(unittest.TestCase):
    def test_past_the_last_round_its_agent_is_refused_and_counted(self):
        # (CMP3-haiku: "ronda 4 de 3", the cap only advised)
        m = {'dismissed': [], 'proposed': {}, 'accepted': {}, 'round': 2, 'by': 'agente:h'}
        with mock.patch.object(R, 'memo', lambda *a: m), mock.patch.object(R, 'memo_save', lambda *a: None):
            self.assertIsNone(R.rounds_over('p', 't01', 'p002', 'agente:h'))
            m['round'] = 10
            self.assertTrue(R.rounds_over('p', 't01', 'p002', 'agente:h').startswith('not done: the 10 rounds'))
            self.assertEqual(m['over'], 1)
            # (another agent or person on the page: as before)
            self.assertIsNone(R.rounds_over('p', 't01', 'p002', 'agente:otro'))
        import auto
        self.assertIn('the last', auto.round_said(10))
        self.assertIn('1 call of fixes after it refused', auto.round_said(11, 1))
        self.assertTrue(auto.round_said(9).startswith('ronda 9 de 10, quedan 1 (a call of fixes'))
        self.assertIn('a review or a dismiss is no round', auto.round_said(0))

    def test_a_round_is_a_call_that_changed_the_page_never_a_review(self):
        # (CMP4-sonnet's look was «ronda 2»; QP2: a review that broke counted, failed edit_text calls ate the rounds,
        # a revert after ronda 3 made «ronda 4 de 3»)
        import agent
        m = {'dismissed': [], 'proposed': {}, 'accepted': {}, 'round': 0, 'by': 'agente:a'}
        calls = []

        def call(pg_, name, a, by=''):
            calls.append(name)
            if name == 'fail':
                raise ValueError('broken')
            return 'nothing changed: no letters' if name == 'noop' else 'done'
        with mock.patch.object(R, 'memo', lambda *a: m), mock.patch.object(R, 'memo_save', lambda *a: None), \
                mock.patch.object(agent, '_Page', mock.Mock()), mock.patch.object(agent.P, 'rules', lambda p: {}), \
                mock.patch.object(agent.P, 'work_langs', lambda r, b: ['es']), mock.patch.object(agent.P, 'trace', lambda **k: None), \
                mock.patch.object(agent.flow, 'call', call):
            run = lambda names: agent.run_calls(None, None, 'p', 't01', 'p002', 'w', [{'name': n} for n in names], log=lambda *a: None, by='agente:a')
            run(['review'])
            run(['fail', 'noop', 'review'])
            self.assertEqual(m['round'], 0)                     # a look, a failed call, one that changed nothing: no round
            got = run(['edit_text', 'edit_text', 'review'])
            self.assertEqual(m['round'], 1)                     # one call of fixes: one round, its tools all run
            self.assertIn('ronda 1 de 10, quedan 9', got[0]['result'])
            for _ in range(R.ROUNDS - 1):
                run(['edit_text'])
            self.assertEqual(m['round'], R.ROUNDS)
            got = run(['edit_text', 'review'])
            self.assertTrue(got[0]['result'].startswith(f'not done: the {R.ROUNDS} rounds') and m['round'] == R.ROUNDS)
            self.assertEqual(R.spend_round('p', 't01', 'p002', 'agente:otro'), None)

    def test_each_change_is_told_to_the_tabs_as_it_ends(self):
        # (Fire Punch c008 p188: a 68 s list of find_text, clean_selection, type_auto showed nothing to the owner
        # following the agent until it all ended)
        import agent
        told = []
        do = types.SimpleNamespace(tell=lambda: told.append(len(seen)))
        seen = []
        def call(pg_, name, a, by=''):
            seen.append(name)
            return 'done'
        with mock.patch.object(agent, '_Page', mock.Mock()), mock.patch.object(agent.P, 'rules', lambda p: {}), \
                mock.patch.object(agent.P, 'work_langs', lambda r, b: ['es']), mock.patch.object(agent.P, 'trace', lambda **k: None), \
                mock.patch.object(R, 'rounds_over', lambda *a: None), mock.patch.object(R, 'spend_round', lambda *a: None), \
                mock.patch.object(agent.flow, 'call', call):
            agent.run_calls(None, do, 'p', 't01', 'p002', 'w', [{'name': n} for n in ['find_text', 'clean_selection', 'type_auto', 'edit_text']], log=lambda *a: None)
        # a look tells nothing; the last call's part goes with the job's end
        self.assertEqual(told, [2, 3])

    def test_a_shape_error_answers_with_a_call_that_works(self):
        import agent
        def call(pg_, name, a, by=''):
            return a['items'][0]
        with mock.patch.object(agent, '_Page', mock.Mock()), mock.patch.object(agent.P, 'rules', lambda p: {}), \
                mock.patch.object(agent.P, 'work_langs', lambda r, b: ['es']), mock.patch.object(agent.P, 'trace', lambda **k: None), \
                mock.patch.object(R, 'rounds_over', lambda *a: None), mock.patch.object(agent.flow, 'call', call):
            got = agent.run_calls(None, None, 'p', 't01', 'p002', 'w', [{'name': 'review'}], log=lambda *a: None)
        self.assertFalse(got[0]['ok'])
        self.assertIn('a call that works: {"name":"review"}', got[0]['result'])
        # (a font as an object, or its face beside it: the name the tools take)
        self.assertEqual(agent.font_named({'font': {'family': 'Komika Hand', 'face': 'Bold Italic'}})['font'], 'Komika Hand Bold Italic')
        self.assertEqual(agent.font_named({'font': 'New Era Casual', 'face': 'Bold'}), {'font': 'New Era Casual Bold'})
        self.assertEqual(agent.font_named({'items': [{'n': 1, 'font': {'family': 'X'}}]})['items'][0]['font'], 'X')


class LamaLanding(unittest.TestCase):
    """QP3's yeo p001: a review while Manga LaMa results came said "no" with leftovers and stains of a clean
    that did not have them yet."""

    def test_a_result_landed_after_the_clean_view_is_still_waiting(self):
        import json, tempfile
        with tempfile.TemporaryDirectory() as d:
            clean, log = os.path.join(d, 'clean.png'), os.path.join(d, 'lama.json')
            open(clean, 'w').close()
            made = os.path.getmtime(clean) * 1000
            json.dump([{'name': 'fragment_10_1', 'at': made - 60000, 'box': [0, 0, 5, 5]},
                       {'name': 'fragment_12_1', 'at': made + 2 * R.LAND_LAG, 'box': [9, 9, 5, 5]}], open(log, 'w'))
            with mock.patch.object(R.P, 'render_path', return_value=clean), mock.patch.object(R.P, 'lama_log_path', return_value=log):
                self.assertEqual([x['name'] for x in R.landed_late('p', 't01', 'p001', None)], ['fragment_12_1'])
                # (an edit's own views: its session's, opened at `since`)
                self.assertEqual(R.landed_late('p', 't01', 'p001', {'clean': 1}), [])
                got = R.landed_late('p', 't01', 'p001', {'clean': 1}, since=made - 120000)
                self.assertEqual([x['name'] for x in got], ['fragment_10_1', 'fragment_12_1'])

    def test_the_first_review_after_says_which_landed(self):
        mem = {}
        self.assertEqual(R.just_landed([{'n': 10, '_waits': ['fragment_10_1']}, {'n': 12, '_waits': ['m7']}, {'n': 3}], mem), [])
        self.assertEqual(mem['waiting'], [10, 12])
        self.assertEqual(R.just_landed([{'n': 10}, {'n': 12, '_waits': ['m7']}], mem), [10])
        self.assertEqual(R.just_landed([{'n': 10}, {'n': 12}], mem), [12])
        self.assertEqual(R.just_landed([{'n': 10}, {'n': 12}], mem), [])

    def test_a_waiting_item_reads_pendiente(self):
        self.assertEqual(R.verdict_of([R.WAITING, R.WAITING]), 'pendiente')

class Blur(unittest.TestCase):
    """The number: a clean's detail against the ground it stands on."""

    def tone(self, n=400, amp=40):
        y, x = np.mgrid[:n, :n]
        g = 180 + amp * np.sign(np.sin(x / 2.0) * np.sin(y / 2.0))
        return cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    def lettered(self, base, tone=0):
        raw = base.copy()
        for k in range(4):
            cv2.putText(raw, 'LETTERS', (70, 120 + 60 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (tone, tone, tone), 5, cv2.LINE_AA)
        return raw

    def region(self):
        m = np.zeros((400, 400), np.uint8); m[80:320, 60:340] = 1
        return m

    def test_a_smooth_zone_on_a_tone_is_a_blur(self):
        base = self.tone()
        clean = base.copy(); clean[80:320, 60:340] = 180
        b = R.blur_measure(self.lettered(base), clean, self.region())
        self.assertLess(b['ratio'], R.BLUR_CUT)
        self.assertTrue(R.blurred(b), b)
        self.assertTrue(b['computed'], 'one colour: not Manga LaMa')

    def test_the_tone_going_on_is_no_blur(self):
        base = self.tone()
        b = R.blur_measure(self.lettered(base), base, self.region())
        self.assertGreater(b['ratio'], 0.8)
        self.assertFalse(R.blurred(b), b)

    def test_a_soft_low_contrast_tone_counts_too(self):
        base = self.tone(amp=8)
        clean = base.copy(); clean[80:320, 60:340] = (176 + np.mgrid[:240, :280][0][..., None] // 30).astype(np.uint8)  # (a membrane: a slow ramp)
        self.assertTrue(R.blurred(R.blur_measure(self.lettered(base), clean, self.region())))

    def test_a_flat_balloon_beside_art_doesnt_count(self):
        base = self.tone()
        base[70:330, 50:350] = 255  # (white inside, a drawing outside)
        clean = base.copy()
        b = R.blur_measure(self.lettered(base), clean, self.region())
        self.assertFalse(R.blurred(b), b)
        self.assertFalse(b['from_ring'], 'its ground is what the raw has between its letters')

    def test_gaps_tight_between_letters_are_no_ground(self):
        # (a white balloon full of letters: what's between them reads their edges; the ring says it's plain)
        raw = np.full((400, 400, 3), 255, np.uint8)
        for k in range(8):
            cv2.putText(raw, 'WWWWWWW', (65, 110 + 30 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (120, 120, 120), 6, cv2.LINE_AA)
        clean = np.full((400, 400, 3), 255, np.uint8)
        b = R.blur_measure(raw, clean, self.region())
        self.assertFalse(R.blurred(b), b)

    def test_a_small_zone_doesnt_show(self):
        base = self.tone()
        clean = base.copy(); clean[100:115, 100:115] = 180
        m = np.zeros((400, 400), np.uint8); m[100:115, 100:115] = 1
        self.assertFalse(R.blurred(R.blur_measure(base, clean, m)))

    def test_at_a_big_page_a_fine_grain_is_no_detail(self):
        # (a 3000 px page, its fill with a pixel's noise: a smooth zone at a reader's scale all the same)
        rng = np.random.default_rng(1)
        base = cv2.resize(self.tone(), (1200, 1200), interpolation=cv2.INTER_NEAREST)
        clean = base.copy(); clean[240:960, 180:1020] = 180 + rng.integers(-3, 4, (720, 840, 1)).astype(np.uint8)
        m = np.zeros((1200, 1200), np.uint8); m[240:960, 180:1020] = 1
        self.assertTrue(R.blurred(R.blur_measure(base, clean, m, 2.0)))




class AlarmsBench(unittest.TestCase):
    """What the bench's agents chased round after round."""

    def test_a_halo_on_the_art_is_no_measure_of_weight(self):
        self.assertTrue(R.halo_on_art({'kind': 'on_art', 'hint': {'stroke': {'color': '#000000', 'width': 4}}}))
        self.assertFalse(R.halo_on_art({'kind': 'balloon', 'hint': {'stroke': {'color': '#ffffff', 'width': 3}}}))
        self.assertFalse(R.halo_on_art({'kind': 'on_art', 'hint': {}}))

    def test_a_clean_kind_tried_is_for_the_person(self):
        rows = [{'n': 3, 'problems': [{'kind': 'patch', 'fix': 'clean_items {"items":[3],"redo":true}', 'measure': '70% flat'}]}]
        R.said_tried(rows, {'3:patch': {'fix': 'clean_items {"items":[3],"redo":true}', 'round': 1, 'measure': '70% flat'}})
        p = rows[0]['problems'][0]
        self.assertTrue(p['stuck'])
        self.assertTrue(p['fix'].startswith('a mano: for the person'), p['fix'])

    def test_its_own_letters_joined_are_no_lost_mark(self):
        g = np.full((300, 300, 3), 255, np.uint8)
        g[60:240, 100:140] = 0
        clean = np.full((300, 300, 3), 255, np.uint8)
        it = {'kind': 'balloon', 'n': 7, 'text_box': [60, 40, 240, 260], 'lines': [[90, 50, 150, 150], [90, 150, 150, 250]]}
        ctx = {'raw1': g, 'clean': clean, 'k': 1}
        with mock.patch.object(R.P, 'bubble_marks', lambda g_, m_: g_ < 110):
            self.assertEqual(R.lost_art([it], ctx), [])
            it2 = {**it, 'lines': [[200, 50, 230, 80], [200, 90, 230, 120]]}
            self.assertEqual(len(R.lost_art([it2], ctx)), 1, 'a mark away from its lines is the drawing')

class Bfix2(unittest.TestCase):
    """p2's bench: a text over the raw's letters always blocks; a page's problem can be set aside, and what an agent erased on purpose is no lost art."""

    def test_lines_with_no_clean_are_seen(self):
        raw = page('AT THAT TIME', at=(150, 165), scale=0.5)
        clean = raw.copy()
        lines = [[145, 150, 280, 170]]
        self.assertEqual(flow.lines_untouched(raw, clean, [145, 150, 280, 170], lines, 0, 0, 1.0), 1.0)
        clean[150:170, 145:280] = 255
        self.assertEqual(flow.lines_untouched(raw, clean, [145, 150, 280, 170], lines, 0, 0, 1.0), 0.0)
        # (one of two lines still there: half of them)
        raw2 = page('AT THAT', at=(150, 165), scale=0.5)
        cv2.putText(raw2, 'TIME', (150, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        clean2 = raw2.copy()
        clean2[150:170, 145:280] = 255
        self.assertEqual(flow.lines_untouched(raw2, clean2, [145, 150, 280, 205], [[145, 150, 280, 170], [145, 185, 280, 205]], 0, 0, 1.0), 0.5)

    def test_flat_lines_dont_count(self):
        # (a line's box on a flat ground has no letters to leave)
        raw = np.full((100, 100, 3), 240, np.uint8)
        self.assertEqual(flow.lines_untouched(raw, raw.copy(), [10, 10, 90, 90], None, 0, 0, 1.0), 0.0)

    def test_must_blocks_on_a_sign_and_stays_when_tried_or_dismissed(self):
        p = {'kind': 'leftover', 'measure': 'm', 'fix': 'clean_items', 'must': True}
        self.assertEqual(R.severity(p, {'sign': True}), 'blocker')
        rows = [{'n': 12, 'problems': [dict(p)], 'measures': {}}]
        R.said_tried(rows, {'12:leftover': {'fix': 'clean_items', 'round': 1, 'measure': 'm'}})
        self.assertEqual(rows[0]['problems'][0]['fix'], 'clean_items')
        self.assertNotIn('tried', rows[0]['problems'][0])
        R.set_dismissed(rows, [{'n': 12, 'kind': 'leftover', 'why': 'x'}])
        self.assertEqual(len(rows[0]['problems']), 1)

    def test_landed_masks_need_their_clean_on_the_page(self):
        masks = {'m8': {'n': 12, 'land': True, 'state': 'queued', 'name': 'fragment_12_1'}, 'm14': {'n': 13, 'land': True, 'state': 'draft'}}
        self.assertEqual(R.landed_masks(masks, [{'n': 12, 'cleaned': ['fragment_12_1']}, {'n': 13, 'cleaned': []}]), {12})
        self.assertEqual(R.landed_masks(masks, [{'n': 12, 'cleaned': []}, {'n': 13, 'cleaned': []}]), set())

    def test_a_pages_problem_can_be_set_aside(self):
        pr = [{'kind': 'lost_art', 'items': [23]}, {'kind': 'text_left', 'items': [4]}, {'kind': 'consistency', 'items': [6, 13]}]
        off = [{'n': 23, 'kind': 'lost_art'}, {'n': 6, 'kind': 'consistency'}]
        self.assertEqual([p['kind'] for p in R.page_dismissed(pr, off)], ['text_left', 'consistency'])
        # (one that names no item is dismissed as item 0)
        loose = [{'kind': 'text_left', 'items': []}, {'kind': 'lost_art'}]
        self.assertEqual([p['kind'] for p in R.page_dismissed(loose, [{'n': 0, 'kind': 'text_left'}])], ['lost_art'])
        self.assertEqual(len(R.page_dismissed(loose, [{'n': 3, 'kind': 'text_left'}])), 2)

    def test_what_was_erased_on_purpose_is_no_lost_art(self):
        raw = np.full((H, W, 3), 255, np.uint8)
        cv2.ellipse(raw, BALLOON[0], BALLOON[1], 0, 0, 360, (0, 0, 0), 3)
        cv2.rectangle(raw, (150, 130), (190, 215), (0, 0, 0), -1)
        cv2.putText(raw, 'NO', (200, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        clean = raw.copy()
        clean[125:220, 145:195] = 255
        it = item(1, (145, 125, 240, 220))
        ctx = {'raw1': raw, 'clean': clean, 'k': 1.0}
        self.assertEqual([p['kind'] for p in R.lost_art([it], ctx)], ['lost_art'])
        meant = np.zeros((H, W), bool)
        meant[120:225, 140:200] = True
        self.assertEqual(R.lost_art([it], dict(ctx, meant=meant)), [])


class SheetProblems(unittest.TestCase):
    def picture(self, rows, **kw):
        import base64
        return cv2.imdecode(np.frombuffer(base64.b64decode(R.sheet(page('HELLO'), page('HOLA'), rows, **kw)), np.uint8), cv2.IMREAD_COLOR)

    def test_a_problem_is_larger_than_what_passed_and_shows_the_clean(self):
        p = [{'kind': 'leftover', 'measure': '5 px', 'severity': 'blocker'}]
        one = self.picture([{'n': 1, 'ok': False, 'crop': [90, 70, 330, 250], 'problems': p}], clean=page())
        ok = self.picture([{'n': 1, 'ok': True, 'crop': [90, 70, 330, 250], 'problems': []}], clean=page())
        self.assertGreater(one.shape[0], 2 * ok.shape[0])
        # (three columns for a problem of the clean, two for one of the lettering)
        style = self.picture([{'n': 1, 'ok': False, 'crop': [90, 70, 330, 250], 'problems': [{'kind': 'size', 'measure': 'x'}]}], clean=page())
        used = lambda im: int((np.abs(im.astype(int)[:, :, 1] - 235) > 12).any(0).sum())
        self.assertGreater(used(one), used(style))

    def test_many_problems_stay_within_a_page_a_model_reads(self):
        p = [{'kind': 'size', 'measure': 'big'}]
        rows = [{'n': i, 'ok': False, 'crop': [90, 70, 330, 250], 'problems': p} for i in range(1, 17)]
        self.assertLessEqual(self.picture(rows).shape[0], R.SHEET_SIDE)

    def test_a_pages_problem_has_its_crop(self):
        im = self.picture([], page=[{'kind': 'lost_art', 'measure': 'a drawn mark at [90, 70, 330, 250] raw px', 'severity': 'blocker'}], clean=page())
        self.assertGreater(im.shape[0], 200)


class SeamContrast(unittest.TestCase):
    def test_a_line_along_the_mask_and_none(self):
        g = np.full((200, 300, 3), 240, np.uint8)
        noise = np.random.default_rng(0).normal(0, 1.5, g.shape[:2])
        g = np.clip(g + noise[..., None], 0, 255).astype(np.uint8)
        m = np.zeros((200, 300), bool)
        m[50:150, 60:240] = True
        self.assertLess(R.seam_contrast(g, m), R.SEAM_SEEN)
        lined = g.copy()
        cv2.rectangle(lined, (60, 50), (239, 149), (215, 215, 215), 1)
        self.assertGreater(R.seam_contrast(lined, m), R.SEAM_SEEN)

    def test_too_little_plain_edge_says_nothing(self):
        self.assertEqual(R.seam_contrast(np.full((40, 40, 3), 240, np.uint8), np.zeros((40, 40), bool)), 0.0)



class BlockStyle(unittest.TestCase):
    def test_a_line_taller_than_lettering_is_no_measure(self):
        import numpy as np
        img = np.full((1600, 800, 3), 255, np.uint8)
        m = np.zeros((1600, 800), np.uint8)
        m[100:1500, 100:600] = 1
        self.assertIsNone(R.block_style(img, m, 2))

class OnePlace(unittest.TestCase):
    def rows(self, dx=240, dy=213):
        return [{'kind': 'off_page', 'measure': 'the text runs 473 raw px', 'fix': 'edit_text {"n":12,"dx":-475,"dy":0}'},
                {'kind': 'off_centre', 'measure': 'its middle', 'fix': f'center_in_balloon {{"n":12}} (or edit_text {{"n":12,"dx":{dx},"dy":{dy}}})'}]

    def test_the_raw_s_place_clearing_it_is_the_one_said(self):
        pr = self.rows(dx=-500, dy=0)
        R.one_place(pr, 12, [1140, 2009, 2623, 2051], 2150, 3035)
        self.assertEqual([p['kind'] for p in pr], ['off_centre'])
        self.assertIn('off_page', pr[0]['measure'])

    def test_still_out_at_the_raw_s_place_the_size_goes_first(self):
        pr = self.rows(dx=-100, dy=0)
        R.one_place(pr, 12, [1140, 2009, 2623, 2051], 2150, 3035)
        self.assertEqual([p['kind'] for p in pr], ['off_page'])
        self.assertIn('smaller', pr[0]['fix'])
        self.assertIn('center_in_balloon', pr[0]['fix'])

    def test_a_panel_too(self):
        pr = [{'kind': 'off_centre', 'measure': 'm', 'fix': 'center_in_balloon {"n":2} (or edit_text {"n":2,"dx":-30,"dy":0})'},
              {'kind': 'panel_cross', 'measure': 'its letters [100, 0, 200, 50] reach out of the panel [0, 0, 180, 100]', 'fix': 'x'}]
        R.one_place(pr, 2, [100, 0, 200, 50], 1000, 1000)
        self.assertEqual([p['kind'] for p in pr], ['off_centre'])

    def test_alone_nothing_changes(self):
        pr = self.rows()[1:]
        R.one_place(pr, 12, [0, 0, 10, 10], 100, 100)
        self.assertEqual(len(pr), 1)
        self.assertNotIn('also', pr[0]['measure'])


class SizeWayOut(unittest.TestCase):
    def test_no_bigger_size_says_so_with_the_way_out_and_the_letters(self):
        import letterfit
        said = letterfit.shorter_said(1, 49, 66, None, {'each': [5, 5]})
        self.assertIn('no bigger size fits', said)
        self.assertIn('"kind":"size"', said)
        self.assertIn('10 in all', said)

    def test_the_rung_after_it_keeps_how_many_letters(self):
        rows = [{'n': 1, 'problems': [{'kind': 'size', 'measure': 'letters 49 raw px', 'fix': 'a shorter translation (size 49 is 74%; at the raw\'s size this room holds 2 lines of 5, 5 letters, about 10 in all, no word longer than 5); no'}]}]
        R.said_tried(rows, {'1:size': {'fix': rows[0]['problems'][0]['fix'], 'round': 1, 'measure': 'letters 49 raw px'}})
        fix = rows[0]['problems'][0]['fix']
        self.assertIn('no bigger size fits', fix)
        self.assertIn('dismiss', fix)
        self.assertIn('about 10 in all', fix)


class CleanRounds(unittest.TestCase):
    """What a page's clean rounds say: no redo that can't change a thing, one list of what's left."""

    def test_a_font_no_tag_has_is_said_with_how_to_make_it_one(self):
        rows = [{'n': 7, 'problems': [{'kind': 'font', 'fix': 'letter_items {"items":[{"n":7,"text":"…","font":"Blambot Pro"}]} (the font of the items lettered alike)'}]},
                {'n': 8, 'problems': [{'kind': 'font', 'fix': 'edit_text {"n":8,"font":"CC Wild Words Int"}'}]}]
        tags = [{'name': 'TEXTO', 'font': 'Latin Anime Ice.ttf'}, {'name': 'GRITO', 'font': 'CC Wild Words Int Bold Italic.ttf'}]
        with mock.patch.object(R.script, 'tags', return_value=tags):
            R.fonts_off_tags(rows, '/x')
        self.assertIn("Blambot Pro is in none of this work's tags", rows[0]['problems'][0]['fix'])
        self.assertIn('tag_from_text {"n":7', rows[0]['problems'][0]['fix'])
        self.assertNotIn('none of', rows[1]['problems'][0]['fix'])

    def test_twins_at_one_size_keep_it_when_one_misreads_the_raw(self):
        size = lambda: {'kind': 'size', 'measure': "letters 41 raw px tall against the raw's 66 (of_raw 0.63)", 'fix': 'edit_text {"n":1,"size":107.3}'}
        rows = [{'n': 1, 'problems': [size()], 'measures': {'letter_height': 41.0}}, {'n': 2, 'problems': [], 'measures': {'letter_height': 42.0}},
                {'n': 3, 'problems': [size()], 'measures': {'letter_height': 41.0}}, {'n': 4, 'problems': [], 'measures': {'letter_height': 70.0}}]
        R.twins_size(rows, {1: 'FLIP', 2: 'FLIP', 3: 'CLAC', 4: 'CLAC'})
        self.assertTrue(rows[0]['problems'][0]['at_most'])
        self.assertNotIn('107.3', rows[0]['problems'][0]['fix'])
        # (far from its twin's size: the fix stands)
        self.assertNotIn('at_most', rows[2]['problems'][0])

    def test_what_is_left_to_clean_is_one_list_of_items(self):
        items = [{'n': n} for n in (1, 2, 3, 4)]
        self.assertEqual(R.clean_left({1}, {2}, [{'name': 'fragment_3_1'}, {'name': 'fragment_9_1'}, {'name': 'other'}], items), [1, 2, 3])

    def test_a_sign_mask_counts_as_landed_for_all_it_holds(self):
        masks = {'m1': {'n': 4, 'state': 'queued', 'name': 'fragment_4_1', 'covers': [4, 5, 7]}, 'm2': {'n': 9, 'state': 'queued', 'name': 'fragment_9_1', 'covers': [9, 10]}}
        items = [{'n': 4, 'cleaned': ['fragment_4_1']}, {'n': 5}, {'n': 9}]
        self.assertEqual(R.landed_masks(masks, items), {4, 5, 7})


class UnheldLeft(unittest.TestCase):
    """Letters no item holds, a page's blocker: only with the model's reading of a clean to judge."""

    def test_said_as_a_blocker(self):
        import textmask
        img = np.full((100, 300, 3), 255, np.uint8)
        with mock.patch.object(textmask, 'left_unheld', lambda *a: [[1, 2, 3, 4]]):
            got = R.unheld_left([{'text_box': [0, 0, 5, 5], 'lines': [[0, 0, 5, 5]]}], [], {'on_clean': ('raw', 'clean', {}), 'raw1': img})
        self.assertEqual([(p['kind'], p['severity']) for p in got], [('text_left', 'blocker')])
        self.assertIn('[1, 2, 3, 4]', got[0]['measure'])

    def test_silent_with_nothing_to_judge(self):
        self.assertEqual(R.unheld_left([], [], {'on_clean': None}), [])
        self.assertEqual(R.unheld_left([], [], {'on_clean': ('r', 'c', {}), 'read_later': True}), [])


class ArtDamage(unittest.TestCase):
    """Hiyoku p021: the clean of a spiky balloon took part of Okabe's hair, outside its letters, and nobody undid it."""
    def test_art_gone_outside_the_letters_is_damage(self):
        raw = np.full((300, 300, 3), 250, np.uint8)
        cv2.putText(raw, 'SO THEN', (60, 160), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 3)
        for x in range(40, 120, 6):
            cv2.line(raw, (x, 20), (x + 30, 90), (0, 0, 0), 2)
        items = [{'n': 6, 'kind': 'balloon', 'box': [20, 10, 280, 200], 'lines': [[60, 135, 190, 165]], 'text_box': [60, 135, 190, 165]}]
        zone = np.zeros((300, 300), bool)
        zone[117:183, 42:208] = True
        letters_gone = raw.copy()
        letters_gone[130:170, 55:200] = 250
        self.assertEqual(R.art_damage(raw, letters_gone, zone, items), [], 'the letters are no damage')
        hair_gone = letters_gone.copy()
        hair_gone[15:95, 35:155] = 250
        got = R.art_damage(raw, hair_gone, zone, items)
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]['near'], 6)
        self.assertGreater(got[0]['px'], 300)
        b = got[0]['box']
        self.assertTrue(b[0] >= 35 and b[1] >= 15 and b[2] <= 155 and b[3] <= 95, b)
        said = R.damage_said(got)
        self.assertIn('DAMAGE', said)
        self.assertIn('undo {"what":"clean","n":6}', said)
        # (a clean at another size: brought to the raw's)
        self.assertEqual(len(R.art_damage(raw, cv2.resize(hair_gone, (600, 600)), zone, items)), 1)

    def test_a_page_art_lost_dismissed_by_its_box(self):
        """Fire Punch c005 p135: a «VRM»'s R over the panel's edge, taken for art, dismissed by its box."""
        memo = {'dismissed_boxes': [{'kind': 'art_lost', 'box': [1430, 135, 1490, 220], 'why': 'the R of VRM'}]}
        old = R.memo
        R.memo = lambda *a: memo
        try:
            got = R.damage_kept('p', 'c', 'g', [{'box': [1437, 141, 1481, 217], 'px': 1274}, {'box': [854, 776, 933, 865], 'px': 842}])
        finally:
            R.memo = old
        self.assertEqual([d['px'] for d in got], [842])

    def test_ink_put_on_the_paper_is_damage(self):
        """Fire Punch c005 p135: a fill left black blocks where the raw is paper, inside a sound's box."""
        raw = np.full((300, 300, 3), 250, np.uint8)
        zone = np.zeros((300, 300), bool)
        zone[100:200, 100:200] = True
        clean = raw.copy()
        clean[120:160, 130:150] = 20
        got = R.art_damage(raw, clean, zone, [{'n': 3, 'box': [100, 100, 200, 200]}])
        self.assertEqual([(d.get('kind'), d['near']) for d in got], [('added', 3)])
        clean[120:160, 130:150] = 250
        clean[120:122, 130:150] = 20  # (a stroke's edge: none)
        self.assertEqual(R.art_damage(raw, clean, zone, []), [])

    def test_an_enlarged_raws_block_edges_are_no_damage(self):
        # (una obra de prueba: a raw enlarged 3.28x with blocks, its page upscaled from the real size: the blocks' edges the
        # upscale softened read as 1 to 2 px of art lost in 14 pages, back after every redo)
        rng = np.random.default_rng(1)
        small = np.full((120, 120, 3), 235, np.uint8)
        for _ in range(25):
            x, y = rng.integers(0, 120, 2)
            cv2.circle(small, (int(x), int(y)), int(rng.integers(3, 12)), (int(rng.integers(20, 110)),) * 3, -1)
        raw = cv2.resize(small, (394, 394), interpolation=cv2.INTER_NEAREST)
        clean = cv2.resize(small, (788, 788), interpolation=cv2.INTER_CUBIC)
        zone = np.zeros((394, 394), bool)
        self.assertTrue(R.art_damage(raw, clean, zone, []), 'read as the blocks they are, their edges are lost')
        self.assertEqual(R.art_damage(raw, clean, zone, [], 3.28), [])
        gone = clean.copy(); gone[200:400, 200:400] = 235                      # (real art taken away still is)
        self.assertTrue(R.art_damage(raw, gone, zone, [], 3.28))


def dot_tone(h, w, period=4, stripes=0):
    """A screentone: dark dots every `period` px on white, and dark diagonal stripes every `stripes` px."""
    img = np.full((h, w), 235, np.uint8)
    img[::period, ::period] = 40
    img[period // 2::period, period // 2::period] = 40
    img = cv2.dilate(255 - img, np.ones((2, 2), np.uint8))
    img = 255 - img
    if stripes:
        for x in range(-h, w, stripes):
            cv2.line(img, (x, 0), (x + h // 3, h), 30, 2)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def bench(name):
    return cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'testdata', name))


class ToneFlattened(unittest.TestCase):
    """Hiyoku p010: item 16's place, white-haloed letters on striped dots, came out of a fill one flat grey patch, and
    the damage check, which measures lost lines, didn't see it."""
    items = [{'n': 16, 'kind': 'balloon', 'text_box': [90, 90, 210, 210], 'lines': [[90, 90, 210, 210]]}]

    def raw_halo(self):
        raw = dot_tone(300, 300, 4, 37)
        for y in range(110, 210, 30):
            cv2.putText(raw, 'NO MEMORY', (92, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 8)
            cv2.putText(raw, 'NO MEMORY', (92, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        return raw

    def test_a_pattern_painted_flat_or_blurred_is_damage(self):
        raw = self.raw_halo()
        flat = raw.copy()
        flat[70:230, 70:230] = 140
        got = R.art_damage(raw, flat, np.zeros((300, 300), bool), self.items)
        self.assertEqual([d.get('kind') for d in got], ['tone'])
        self.assertEqual(got[0]['near'], 16)
        self.assertGreater(got[0]['px'], 1500)
        b = got[0]['box']
        self.assertTrue(60 <= b[0] <= 100 and 60 <= b[1] <= 100 and 200 <= b[2] <= 240, b)
        said = R.damage_said(got)
        self.assertIn('screentone', said)
        self.assertIn('never a fill', said)
        blur = raw.copy()
        blur[70:230, 70:230] = cv2.GaussianBlur(dot_tone(300, 300, 4, 37), (0, 0), 3)[70:230, 70:230]
        self.assertEqual([d.get('kind') for d in R.art_damage(raw, blur, np.zeros((300, 300), bool), self.items)], ['tone'])

    def test_the_pattern_drawn_back_is_none(self):
        raw = self.raw_halo()
        self.assertEqual(R.tone_flattened(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), cv2.cvtColor(dot_tone(300, 300, 4, 37), cv2.COLOR_BGR2GRAY), self.items), [])

    def test_letters_on_a_plain_ground_are_no_pattern(self):
        # (dense small letters in a white balloon read as a pattern: the balloon's white round them is none; a grey box's
        # letters the same)
        for ground in (255, 150):
            raw = np.full((300, 300, 3), ground, np.uint8)
            for y in range(60, 260, 14):
                cv2.putText(raw, 'SURPRISINGLY DIRTY', (30, y), cv2.FONT_HERSHEY_PLAIN, 0.9, (0, 0, 0), 1)
            clean = np.full((300, 300, 3), ground, np.uint8)
            self.assertEqual(R.tone_flattened(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)), [], ground)

    def test_on_the_bench_page(self):
        raw, fill, person = bench('hy-p010-tone-raw.jpg'), bench('hy-p010-tone-fill.jpg'), bench('hy-p010-tone-person.jpg')
        if raw is None or fill is None or person is None:
            # (bot6's crops never reached git: .gitignore's *.jpg kept them out, and its worktree is gone)
            self.skipTest('the bench crops hy-p010-tone-*.jpg are not in testdata')
        zone = np.zeros(raw.shape[:2], bool)
        got = R.art_damage(raw, fill, zone, [{'n': 16, 'text_box': [69, 70, 373, 364]}])
        self.assertEqual([d.get('kind') for d in got], ['tone'])
        self.assertGreater(got[0]['px'], 5000)
        self.assertEqual(got[0]['near'], 16)
        # (the person's clean: the dots and stripes drawn on where the letters were)
        self.assertEqual(R.tone_flattened(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), cv2.cvtColor(person, cv2.COLOR_BGR2GRAY)), [])


class Onto(unittest.TestCase):
    """Hiyoku p010: Capibot's «SO IN SHORT…» ended on «YET I HAVE…» (letter_items' CHECK onto, left by settle) and review
    said nothing; the agent left it in a comment. Review says one text over another."""
    items = [{'n': 15, 'kind': 'balloon', 'text_box': [269, 1257, 664, 1700], 'lines': [[269, 1257, 664, 1300], [300, 1650, 640, 1700]]},
             {'n': 16, 'kind': 'balloon', 'text_box': [69, 1720, 373, 1984], 'lines': [[100, 1720, 340, 1760], [69, 1940, 373, 1984]]}]

    def ctx(self, b15, b16):
        kids = [{'name': 'fragment_15_1', 'kind': 'Type', 'bounds': b15}, {'name': 'fragment_16_1', 'kind': 'Type', 'bounds': b16}]
        return {'k': 1.0, 'lang': 'es', 'all_items': self.items, 'groups': {'lang_es': {'children': kids}}}

    def test_a_text_on_another_items_letters(self):
        ctx = self.ctx([260, 1250, 400, 500], [60, 1730, 320, 260])
        got = R.onto_problems(ctx, self.items[0], ['fragment_15_1'], [260, 1250, 660, 1750])
        self.assertEqual([p['kind'] for p in got], ['onto'])
        self.assertIn("item 16's letters", got[0]['measure'])
        self.assertIn('"n":15', got[0]['fix'])

    def test_a_text_on_another_text(self):
        ctx = self.ctx([270, 1260, 390, 450], [60, 1700, 320, 260])
        got = R.onto_problems(ctx, self.items[0], ['fragment_15_1'], [270, 1260, 660, 1710])
        self.assertEqual([p['kind'] for p in got], ['onto'])
        self.assertIn("item 16's text", got[0]['measure'])

    def test_clear_of_each_other_says_nothing(self):
        ctx = self.ctx([270, 1260, 390, 420], [60, 1730, 320, 250])
        self.assertEqual(R.onto_problems(ctx, self.items[0], ['fragment_15_1'], [270, 1260, 660, 1680]), [])

    def test_its_fix_is_the_shortest_move_clear(self):
        ctx = dict(self.ctx([260, 1250, 400, 500], [60, 1730, 320, 260]), size=(1500, 2200))
        got = R.onto_problems(ctx, self.items[0], ['fragment_15_1'], [260, 1250, 660, 1750])
        self.assertIn('"dx":0,"dy":-36', got[0]['fix'])
        # (no way clear inside the page and within the text's own side: smaller, not a move)
        self.assertIsNone(R.clear_move([0, 0, 100, 100], [0, 0, 100, 100], 100, 100))
        self.assertIn('"size":…', R.onto_fix(15, [0, 0, 100, 100], [0, 0, 100, 100], 100, 100))


class English(unittest.TestCase):
    """Hiyoku p012: Capibot lettered the laugh «FU WA HA HA HA HA!!» as the raw has it, with edit_text; the guion's check
    skips sounds and review said nothing. Review says English left in a Spanish page, a laugh in any item."""
    rules = {'glosario': [{'original': 'OKARIN', 'traduccion': 'OKARIN'}, {'original': 'LAB MEM', 'traduccion': 'MIEMBRO DEL LAB'}]}

    def kinds(self, words, raw, sfx=False, lang='es'):
        got = R.english_problems({'lang': lang, 'rules': self.rules}, {'n': 1, 'text': raw, 'sfx': sfx}, words)
        self.assertTrue(all(p['must'] for p in got))
        return [p['measure'] for p in got]

    def test_a_laugh_the_english_way_in_a_sound(self):
        said = self.kinds('¡FU WA HA HA HA HA!!', 'FU WA HA HA HA HA!!', sfx=True)
        self.assertEqual(len(said), 1)
        self.assertIn('ha ha ha ha', said[0])
        self.assertTrue(self.kinds('MWAHAHAHA', 'MWAHAHAHA'))

    def test_spanish_laughs_and_words_say_nothing(self):
        for w in ('¡FU WA JA JA JA JA!!', '¡MUAJAJA!', 'JEJE...', '¡HA LLEGADO EL DÍA!', '¿HE DICHO ESO? HE...'):
            self.assertEqual(self.kinds(w, 'FU WA HA HA'), [], w)

    def test_the_raws_english_words_left(self):
        self.assertEqual(len(self.kinds('¡YOU! ¿QUÉ HACES?', 'YOU! WHAT ARE YOU DOING?')), 1)
        # (a word the raw doesn't have, a kept name, a sound's words, another language: none)
        self.assertEqual(self.kinds('THE END', 'SOME WORDS'), [])
        self.assertEqual(self.kinds('¡OKARIN!', 'OKARIN!'), [])
        self.assertEqual(self.kinds('RUN', 'RUN', sfx=True), [])
        self.assertEqual(self.kinds('HA HA', 'HA HA', lang='en'), [])


if __name__ == '__main__':
    unittest.main()


class LetterersBugs(unittest.TestCase):
    """The letterer's bugs 11 and 19 (una obra de prueba): the raw's tilt doesn't move between reviews; a dismiss stays."""

    def test_the_raws_tilt_is_the_first_reviews(self):
        ctx, it = {}, {'n': 1, 'text_box': [10, 20, 300, 80]}
        self.assertEqual(R.steady_angle(ctx, it, 12.0), 12.0)
        self.assertTrue(ctx['raw_angles_new'])
        # (the next review reads the same raw at 0°, the text now at +12°: no measure, no "turned where the raw is level")
        self.assertIsNone(R.steady_angle(dict(ctx, raw_angles_new=False), it, 0.0))
        self.assertEqual(R.steady_angle(ctx, it, 10.0), 10.0, 'within ANGLE_OFF: the same tilt')
        self.assertEqual(R.steady_angle(ctx, dict(it, text_box=[12, 20, 300, 80]), 0.0), 0.0, 'another box: a measure of its own')

    def test_a_dismiss_survives_the_next_review_and_a_stale_write(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(R.P, 'proj_dir', lambda p: d), mock.patch.object(R.P, 'chown', lambda p: None):
            m = R.memo('w', 'c1', 'p030')
            m['proposed'] = {'4:colour': {'round': 1}, '4:size': {'round': 1}, '9:english': {'round': 1}}
            R.memo_save('w', 'c1', 'p030', m)
            stale = R.memo('w', 'c1', 'p030')
            R.dismiss('w', 'c1', 'p030', [{'n': 9, 'kind': 'english', 'why': 'CAN, the Canadian dollar'}])
            with self.assertRaisesRegex(ValueError, 'item 4 has no bold problem; its kinds: colour, size'):
                R.dismiss('w', 'c1', 'p030', [{'n': 4, 'kind': 'bold', 'why': 'x'}])
            # (a job that read the memo before the dismiss writes it after: the dismiss stays)
            stale['round'] = 2
            R.memo_save('w', 'c1', 'p030', stale)
            kept = R.memo('w', 'c1', 'p030')['dismissed']
            self.assertEqual([(x['n'], x['kind']) for x in kept], [(9, 'english')])
            # (`color` is review's `colour`; a measured kind waits for the crop, then anyway)
            _, held = R.dismiss('w', 'c1', 'p030', [{'n': 4, 'kind': 'color', 'why': 'white on black, by eye'}])
            self.assertEqual(held, [{'n': 4, 'kind': 'colour'}])
            R.dismiss('w', 'c1', 'p030', [{'n': 4, 'kind': 'color', 'why': 'white on black, by eye', 'anyway': True}])
            rows = [{'n': 4, 'problems': [{'kind': 'colour'}]}, {'n': 9, 'problems': [{'kind': 'english', 'must': True}]}]
            R.set_dismissed(rows, R.memo('w', 'c1', 'p030')['dismissed'])
            self.assertEqual([r['problems'] for r in rows], [[], []], 'the English word kept on purpose is set aside too')


class Duplicates(unittest.TestCase):
    def test_a_second_layer_with_the_same_words_is_a_blocker(self):
        # (Fire Punch c1: copies of a text left one over the other, found by the person)
        ls = [{'name': 'fragment_3_1', 'text': '¡Hola!\nAmigo'}, {'name': 'fragment_3_2', 'text': '¡HOLA! AMIGO'}, {'name': 'fragment_3_3', 'text': 'Otro'}]
        got = R.duplicates(ls, 'es', 3)
        self.assertEqual([p['kind'] for p in got], ['duplicate'])
        self.assertIn('fragment_3_2', got[0]['fix'])
        self.assertEqual(R.duplicates(ls[:1] + ls[2:], 'es', 3), [])

    def test_letters_side_by_side_are_no_copy(self):
        # (Fire Punch c005 p133: BRRRRR lettered letter by letter, R beside R)
        ls = [{'name': f'fragment_5_{i}', 'text': 'R', 'bounds': [100 + 60 * i, 50, 150 + 60 * i, 120]} for i in range(1, 5)]
        self.assertEqual(R.duplicates(ls, 'es', 5), [])
        ls.append({'name': 'fragment_5_9', 'text': 'R', 'bounds': [162, 52, 212, 121]})
        self.assertEqual([p['kind'] for p in R.duplicates(ls, 'es', 5)], ['duplicate'])
