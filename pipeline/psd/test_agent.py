#!/usr/bin/env python3
"""Unit tests of agent.py's pure parts (no Capishot): python3 -m unittest pipeline/psd/test_agent.py"""
import os, shutil, sys, tempfile, types, unittest
from unittest import mock

# (agent imports page, which reads CAPIKOMA_ROOT once: imported in the tests, after test_page set its own)
TMP = tempfile.mkdtemp(prefix='capikoma-test-agent-')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(TMP, 'fuentes'), exist_ok=True)
open(os.path.join(TMP, 'fuentes', 'manifest.txt'), 'w', encoding='utf-8').write(
    'CC Wild Words Int | Bold Italic | fonts/Comic/CC Wild Words Int Bold Italic.ttf | Latn\n'
    'CC Wild Words Int | Italic | fonts/Comic/CC Wild Words Int Italic.ttf | Latn\n')


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


class _Fonts(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault('CAPIKOMA_ROOT', TMP)
        self.old = os.environ.get('MANGAS_DIR')
        os.environ['MANGAS_DIR'] = TMP

    def tearDown(self):
        if self.old is None:
            os.environ.pop('MANGAS_DIR', None)
        else:
            os.environ['MANGAS_DIR'] = self.old


class FaceSaid(_Fonts):
    def test_the_face_asked_and_applied_is_said(self):
        import agent
        got = {'font': 'CC Wild Words Int', 'fontStyle': 'Bold Italic'}
        self.assertIn('(applied)', agent._Page.face_said('CC Wild Words Int Bold Italic', got))
        self.assertIn('(applied)', agent._Page.face_said('Comic/CC Wild Words Int Bold Italic.ttf', got))

    def test_another_face_is_a_check(self):
        import agent
        said = agent._Page.face_said('CC Wild Words Int Bold Italic', {'font': 'CC Wild Words Int', 'fontStyle': ''})
        self.assertIn('CHECK face', said)
        self.assertIn('(no face)', said)

    def test_a_bare_family_says_nothing(self):
        import agent
        self.assertEqual(agent._Page.face_said('CC Wild Words Int', {'font': 'CC Wild Words Int', 'fontStyle': 'Italic'}), '')



class RejectSaid(unittest.TestCase):
    def test_the_reject_is_said_with_whats_rejected_now(self):
        import agent
        got = {'items': [], 'rejected': [{'n': 6, 'box': [0, 0, 1, 1]}, {'n': 7, 'box': [0, 0, 1, 1]}, {'n': None, 'box': [0, 0, 1, 1]}]}
        s = agent.reject_said(got, [7, 6], [])
        self.assertTrue(s.startswith('rejected 6, 7: not lettering'))
        self.assertIn('detect {"unreject":[6, 7]}', s)
        self.assertTrue(s.endswith('Rejected now: 6, 7'))
        self.assertIn('put back 3', agent.reject_said({'rejected': []}, [], [3]))
        self.assertTrue(agent.reject_said({'rejected': []}, [], [3]).endswith('Rejected now: none'))


class OpeningMarks(unittest.TestCase):
    def test_a_question_and_shout_without_their_openings(self):
        import agent
        self.assertEqual(agent.opening_marks('¿ME ESTÁS OYENDO MALDITO?!'), ['¡'])
        self.assertEqual(agent.opening_marks('SOY MÁS RÁPIDO QUE TÚ!'), ['¡'])
        self.assertEqual(agent.opening_marks('QUÉ?'), ['¿'])

    def test_right_ones_runs_and_ellipses_pass(self):
        import agent
        for t in ('¡¿ME ESTÁS OYENDO, MALDITO?!', '¡¡NO!!', '¿Y TÚ?\n¡VETE!', '¡NO... ME DIGAS!', 'YA VOY...'):
            self.assertEqual(agent.opening_marks(t), [], t)


FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'


class _FakeType:
    """A Capishot session holding one type layer of three lines (pitch `lead` pt, 1 pt = 1 px): type.info, setStyle."""

    def __init__(self, text, size, lead):
        self.text, self.size, self.lead, self.calls = text, size, lead, []

    def inspect(self):
        return {'layers': [{'id': 1, 'kind': 'Group', 'name': 'lang_es', 'children': [{'id': 2, 'name': 'fragment_1_1', 'kind': 'Type', 'bounds': [0, 0, 10, 10]}]}]}

    def run(self, cmd, **kw):
        self.calls.append((cmd, kw))
        if cmd == 'type.setStyle' and 'leading' in kw:
            self.lead = kw['leading']
        if cmd != 'type.info':
            return {}
        lines, at = [], 0
        for i, ln in enumerate(self.text.split('\n')):
            lines.append({'start': at, 'end': at + len(ln), 'baseline': i * self.lead, 'ascent': 0.8 * self.size, 'descent': 0.2 * self.size, 'x0': 0, 'x1': 100})
            at += len(ln) + 1
        return {'text': self.text, 'lines': lines, 'pxPerPt': 1.0, 'bounds': [0, -self.size, 100, 3 * self.lead],
                'runs': [{'style': {'size_pt': self.size, 'leading_pt': self.lead, 'font_family': 'DejaVu Sans', 'font_style': 'Bold'}}]}


@unittest.skipUnless(os.path.exists(FONT), 'no DejaVu Sans Bold')
class Unoverlap(unittest.TestCase):
    def page(self, c):
        import agent
        pg = agent._Page.__new__(agent._Page)
        pg.c, pg.s = c, 1
        pg.face_path = lambda fam, sty: FONT
        return pg

    def test_accented_lines_too_close_get_a_leading_that_clears_them(self):
        c = _FakeType('¡SOY MÁS\nRÁPIDO\nQUE TÚ!', 40, 34)  # (0.85: the owner's overlapping lines)
        said = self.page(c).unoverlap('es', 'fragment_1_1')
        self.assertIn('Fixed fragment_1_1', said)
        import agent
        from PIL import ImageFont
        f = ImageFont.truetype(FONT, 40)
        # the next line's accents a tenth of the size below the ink over them, at least
        a, b = agent.glyph_columns(f, '¡SOY MÁS', 0, pad=2), agent.glyph_columns(f, 'RÁPIDO', 0, pad=2)
        self.assertGreaterEqual(c.lead - max(a[x][1] - b[x][0] for x in a if x in b), 0.1 * 40 - 0.6)
        self.assertTrue(any(x[0] == 'type.edit' and 'move' in x[1] for x in c.calls))  # (centred where it was)

    def test_an_accent_far_from_the_comma_above_it_keeps_the_lines_tight(self):
        # (a comma ending a line, an accent starting the next: New Wild Words' lines were set 1.6 capitals apart)
        from PIL import ImageFont
        f = ImageFont.truetype(FONT, 40)
        lead = f.getbbox('H', anchor='ls')[3] - f.getbbox('Í', anchor='ls')[1] + 0.1 * 40 + 1
        c = _FakeType('HMMMMMMM,\nÍMMMMMMMM', 40, round(lead, 1))
        self.assertEqual(self.page(c).unoverlap('es', 'fragment_1_1'), '')
        c = _FakeType('MMMMMMMM,\nMMMMMMMMÍ', 40, round(lead, 1))
        self.assertIn('Fixed fragment_1_1', self.page(c).unoverlap('es', 'fragment_1_1'))

    def test_loose_lines_are_left_as_they_are(self):
        c = _FakeType('SOY\nRAPIDO\nQUE TU', 40, 60)
        self.assertEqual(self.page(c).unoverlap('es', 'fragment_1_1'), '')
        self.assertEqual(c.lead, 60)


class EditOp(unittest.TestCase):
    def test_point_lines_keep_the_size_and_leading(self):
        import agent
        op = agent.edit_op('es', {'lang': 'es', 'name': 'fragment_4_1', 'text': '¿QUÉ…?\nESO…', 'point': True})
        self.assertTrue(op['nofit'])
        self.assertNotIn('size', op)
        self.assertNotIn('leading', op)

    def test_a_size_asked_or_a_text_to_wrap_is_as_before(self):
        import agent
        self.assertNotIn('nofit', agent.edit_op('es', {'name': 'f', 'text': 'A\nB', 'point': True, 'size': 30}))
        self.assertNotIn('nofit', agent.edit_op('es', {'name': 'f', 'text': 'A B'}))
        self.assertEqual(agent.edit_op('es', {'name': 'f', 'dx': 3, 'rotate': 4})['op'], 'text')




class TakeBack(unittest.TestCase):
    """A token without Borrar: its own work it takes back, anyone else's not."""

    def setUp(self):
        import flow
        self.flow = flow
        self.pg = types.SimpleNamespace(project='p', ch='c', pg='1', may_delete=False)

    def test_own_yes_others_no(self):
        made = {'layers': {'clean/fragment_3_1': 'agente:a', 'lang_es/fragment_3_1': 'agente:a'}, 'last': {'clean': 'agente:a'}}
        with mock.patch.object(self.flow.P, 'made_load', lambda *a: made):
            self.assertIsNone(self.flow.own_only(self.pg, {'name': 'clean/fragment_3_1'}, 'remove_clean', 'agente:a'))
            with self.assertRaisesRegex(ValueError, 'Borrar'):
                self.flow.own_only(self.pg, {'name': 'fragment_3_1'}, 'remove_clean', 'agente:b')
            with self.assertRaisesRegex(ValueError, 'Borrar'):
                self.flow.own_only(self.pg, {'name': 'fragment_9_1'}, 'remove_clean', 'agente:a')
            self.pg.may_delete = True
            self.assertIsNone(self.flow.own_only(self.pg, {'name': 'fragment_9_1'}, 'remove_clean', 'agente:a'))

    def test_undo_only_your_own_last(self):
        made = {'layers': {}, 'last': {'clean': 'agente:b'}}
        with mock.patch.object(self.flow.P, 'made_load', lambda *a: made):
            with self.assertRaisesRegex(ValueError, 'not yours'):
                self.flow.undo(self.pg, {}, 'agente:a')
            ops = []
            self.pg.do = ops.append
            self.flow.undo(self.pg, {'n': 3}, 'agente:b')
            self.assertEqual(ops, [{'op': 'revert', 'group': 'clean', 'n': 3}])

if __name__ == '__main__':
    unittest.main()


class SkewAbout(unittest.TestCase):
    def test_leans_the_top_right_about_the_middle(self):
        import math
        import agent
        t = agent.skew_about([1, 0, 0, 1, 10, 20], 20, 50, 40)
        ap = lambda t, x, y: (t[0] * x + t[2] * y + t[4], t[1] * x + t[3] * y + t[5])
        # (a point on the middle's row stays; one 30 px above it moves right by 30 tan 20°)
        self.assertEqual([round(v, 6) for v in ap(t, 40, 20)], [50, 40])
        x, y = ap(t, 40, -10)
        self.assertAlmostEqual(x, 50 + 30 * math.tan(math.radians(20)))
        self.assertEqual(y, 10)
        self.assertEqual(agent.skew_about([1, 0, 0, 1, 10, 20], 0, 50, 40), [1, 0, 0, 1, 10, 20])


class NoLocalImportShadows(unittest.TestCase):
    def test_no_function_uses_a_module_before_its_own_import_of_it(self):
        # (an `import flow` deep in agent._run made every earlier `flow.` in it an error: ai_remove failed and page_auto queued no mask)
        import ast
        import glob
        for path in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), '*.py')):
            if os.path.basename(path).startswith('test_'):
                continue
            tree = ast.parse(open(path, encoding='utf-8').read())
            top = {(a.asname or a.name).split('.')[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
            for f in ast.walk(tree):
                if not isinstance(f, ast.FunctionDef):
                    continue
                for imp in [n for n in ast.walk(f) if isinstance(n, ast.Import)]:
                    for a in imp.names:
                        name = (a.asname or a.name).split('.')[0]
                        if name not in top:
                            continue
                        used = [n.lineno for n in ast.walk(f) if isinstance(n, ast.Name) and n.id == name]
                        self.assertFalse(used and min(used) < imp.lineno, f'{os.path.basename(path)} {f.name}: {name} used at {min(used or [0])}, imported at {imp.lineno}')


class OffCentreTest(unittest.TestCase):
    def test_the_tightest_row_counts_not_only_the_middle_one(self):
        # (Fire Punch c010 p030: a balloon narrowing on the right at its top; the middle row looked centred and the
        # top line touched the outline)
        import numpy as np
        filled = np.zeros((200, 200), np.uint8)
        for y in range(20, 180):
            right = 180 - max(0, 100 - y) // 2  # (narrower near the top)
            filled[y, 20:right] = 1
        ink = np.zeros((200, 200), bool)
        ink[60:140, 50:150] = True
        import agent as agent_
        dx, dy, cv_, rv_ = agent_._Page.off_centre(filled, ink, (0, 0))
        self.assertLess(dx, -3)
