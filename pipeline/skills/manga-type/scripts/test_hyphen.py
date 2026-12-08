"""typeset.py's hyphen breaks and line pitch (the module runs as a script: its functions are taken alone)."""
import ast, os, unittest

_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'typeset.py'), encoding='utf-8').read()
_ns = {}
_want = lambda n: (isinstance(n, ast.FunctionDef) and n.name in ('unhyphen', 'line_pitch', 'syllable_split')) or (
    isinstance(n, ast.Assign) and (any(getattr(t, 'id', '') == 'PITCH_MIN' for t in getattr(n.targets[0], 'elts', [])) or getattr(n.targets[0], 'id', '') == 'VOW'))
exec(compile(ast.Module([n for n in ast.parse(_src).body if _want(n)], []), 'typeset.py', 'exec'), _ns)
unhyphen, line_pitch = _ns['unhyphen'], _ns['line_pitch']


class Unhyphen(unittest.TestCase):
    def test_halves_on_one_line_join(self):
        self.assertEqual(unhyphen(['¡NO ME', 'ATRA- PASTE!'], {'ATRA-'}), ['¡NO ME', 'ATRAPASTE!'])

    def test_a_break_at_the_end_of_a_line_stays(self):
        self.assertEqual(unhyphen(['ATRA-', 'PASTE!'], {'ATRA-'}), ['ATRA-', 'PASTE!'])

    def test_a_word_cut_twice_and_dashes_of_the_text(self):
        self.assertEqual(unhyphen(['A- B- C'], {'A-', 'B-'}), ['ABC'])
        self.assertEqual(unhyphen(['X- Y'], set()), ['X- Y'])


class LinePitch(unittest.TestCase):
    def test_tight_or_wrong_pitch_is_kept_readable(self):
        # a font with capitals at 0.72 of its size
        lo = _ns['PITCH_MIN'] * 0.72
        self.assertAlmostEqual(line_pitch({'cap': 30, 'pitch': 39}, 0.72, 1.3), 1.3 * 0.72)  # the raw's own stays
        self.assertAlmostEqual(line_pitch({'cap': 30, 'pitch': 12}, 0.72, 1.3), lo)   # measured wrong
        self.assertAlmostEqual(line_pitch({'cap': 30, 'pitch': 54}, 0.72, 1.3), 1.8 * 0.72)  # a roomy one stays
        self.assertEqual(line_pitch(None, 0.72, 1.3), 1.3)

if __name__ == '__main__':
    unittest.main()


class NarrowTail(unittest.TestCase):
    def test_two_letters_after_the_cut_only_when_asked(self):
        self.assertEqual(_ns['syllable_split']('VALIOSO!'), [])
        self.assertEqual(_ns['syllable_split']('VALIOSO!', 2), [5])
