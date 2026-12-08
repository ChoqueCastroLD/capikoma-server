"""fontfind.py's choices that need no Capishot: what a font lacks counts against it, effects scale with the letters."""
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fontfind  # noqa: E402


class Reorder(unittest.TestCase):
    def test_lacking_counts_as_farther_but_can_still_win(self):
        got = fontfind.reorder([{'family': 'a', 'distance': 1.0, 'lacks': 'ñ'}, {'family': 'b', 'distance': 1.1, 'lacks': ''}, {'family': 'c', 'distance': 2.0, 'lacks': ''}])
        self.assertEqual([o['family'] for o in got], ['b', 'a', 'c'])
        got = fontfind.reorder([{'family': 'a', 'distance': 1.0, 'lacks': 'ñ'}, {'family': 'b', 'distance': 3.0, 'lacks': ''}])
        self.assertEqual(got[0]['family'], 'a', 'far closer: it stays first, and says what it lacks')

    def test_equal_distances_keep_the_finders_order(self):
        o = [{'family': n, 'distance': 1.0, 'lacks': ''} for n in 'xyz']
        self.assertEqual(fontfind.reorder(o), o)


class Scaled(unittest.TestCase):
    P = {'font': 'F', 'size': 20.0, 'color': '#000000', 'stroke': {'color': '#ffffff', 'width': 3}, '__roleEffects': [['dropShadow', {'distance': 4, 'color': '#ff0000'}], ['gradientOverlay', {'from': '#000000', 'to': '#ffffff'}]]}

    def test_outline_and_shadow_keep_their_share(self):
        s = fontfind.scaled(self.P, 2.0)
        self.assertEqual((s['size'], s['stroke']['width'], s['__roleEffects'][0][1]['distance']), (40.0, 6, 8))
        self.assertEqual(s['__roleEffects'][1][0], 'gradientOverlay')
        self.assertEqual(self.P['size'], 20.0, 'the option itself stays')

    def test_plain_is_the_letters_alone(self):
        s = fontfind.scaled(self.P, 1.0, True)
        self.assertIsNone(s['stroke'])
        self.assertNotIn('__roleEffects', s)
        self.assertEqual((s['font'], s['color']), ('F', '#000000'))


class Library(unittest.TestCase):
    def test_a_family_is_found_in_the_manifest_with_its_faces(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, 'fuentes'))
            with open(os.path.join(d, 'fuentes', 'manifest.txt'), 'w', encoding='utf-8') as f:
                f.write('# a comment\nA Font | Regular | fonts/x/a.ttf | latin\nA Font | Bold | fonts/x/ab.ttf | latin\nnot | a | line\n')
            self.assertEqual(fontfind.library(d), {'A Font': {'Regular': 'x/a.ttf', 'Bold': 'x/ab.ttf'}})


class AgentOption(unittest.TestCase):
    def test_it_goes_to_text_style_as_it_is(self):
        o = {'family': 'F', 'style': 'Bold', 'file': 'x/f.ttf', 'distance': 0.9, 'px': 30.04, 'rotation': 2.0, 'lacks': 'ñ',
             'gradient': {'top': '#ff0000', 'bottom': '#0000ff'}, 'shadow': {'color': '#000000', 'offset': [3, 4]},
             'params': {'color': '#111111', 'stroke': {'color': '#ffffff', 'width': 3}}}
        a = fontfind.agent_option(o, True)
        st = a['text_style']
        self.assertEqual((st['font'], st['size'], st['color']), ('F', 30.0, '#111111'))
        self.assertEqual(st['gradient']['stops'], [[0, '#0000ff'], [1, '#ff0000']], 'angle 90 runs up: its first colour at the bottom')
        self.assertEqual((st['shadow']['distance'], st['shadow']['blur']), (5.0, 0))
        self.assertEqual(st['shadow']['angle'], 127, 'the light from up and left: it falls down and right')
        self.assertEqual(a['stroke'], {'size': 3, 'color': '#ffffff'})
        self.assertEqual((a['font_file'], a['close'], a['of_work'], a['lacks']), ('x/f.ttf', 'very close', True, 'ñ'))
        self.assertNotIn('distance', a, 'in words, not a number')

    def test_a_plain_option_says_only_what_it_has(self):
        a = fontfind.agent_option({'family': 'F', 'style': '', 'distance': 3.0, 'px': 10, 'params': {'color': '#000000', 'stroke': None}})
        self.assertEqual(a['close'], 'far')
        for k in ('stroke', 'of_work', 'lacks', 'caps_only'):
            self.assertNotIn(k, a)
        self.assertEqual(set(a['text_style']), {'font', 'size', 'color'})


class NoModel(unittest.TestCase):
    def test_nothing_of_ai_is_on_its_path(self):
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fontfind.py'), encoding='utf-8').read()
        for word in ('onnx', 'llmcall', 'import ocr', 'detect_page', 'torch', 'embedding'):
            self.assertNotIn(word, src)


if __name__ == '__main__':
    unittest.main()
