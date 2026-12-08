import json
import os
import shutil
import tempfile
import unittest

import script

CASES = json.load(open(os.path.join(os.path.dirname(__file__), 'testdata', 'script_cases.json'), encoding='utf-8'))['cases']


class TagsAreTheFonts(unittest.TestCase):
    def work(self, tag_list=None):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        if tag_list is not None:
            os.makedirs(os.path.join(d, '.capikoma'))
            json.dump({'tags': tag_list}, open(os.path.join(d, '.capikoma', 'tags.json'), 'w'))
        return d

    def test_no_tags_saved_the_defaults_with_their_fonts(self):
        d = self.work()
        self.assertEqual(script.role_fonts(d), {r: f for _, r, f in script.TAG_DEFAULTS})
        self.assertEqual([t['name'] for t in script.tags(d)], script.DEFAULT_TAGS)

    def test_the_first_tag_of_a_role_with_a_font_and_texto_for_one_without(self):
        d = self.work([{'name': 'TEXTO', 'role': 'dialogue', 'font': 'a/T.ttf'}, {'name': 'GRITO', 'role': 'shout', 'font': ''},
                       {'name': 'OTRO', 'role': 'shout', 'font': 'a/O.ttf'}, {'name': 'SFX', 'role': 'sound', 'font': ''}])
        f = script.role_fonts(d)
        self.assertEqual((f['dialogue'], f['shout'], f['sound'], f['title']), ('a/T.ttf', 'a/O.ttf', 'a/T.ttf', 'a/T.ttf'))

    def rows(self, d, tag='SFX'):
        self.assertTrue(script.write_new(d, 'c1', 'p001', 'es', [{'tag': tag, 'text': 'pum'}]))
        os.makedirs(os.path.join(d, '.capikoma', 'detect', 'c1'), exist_ok=True)
        with open(os.path.join(d, '.capikoma', 'detect', 'c1', 'p001.order.json'), 'w') as f:
            json.dump({'items': [{'n': 4, 'box': [0, 0, 9, 9], 'kind': 'sfx'}]}, f)
        return script.letter_items(d, 'c1', 'p001', 'es')

    def test_an_empty_font_letters_with_textos_as_a_role(self):
        d = self.work([{'name': 'TEXTO', 'role': 'dialogue', 'font': 'a/T.ttf'}, {'name': 'SFX', 'role': 'sound', 'font': ''}])
        self.assertNotIn('font', self.rows(d)[0], 'not forced: the role font, which is TEXTO')
        self.assertEqual(script.role_fonts(d)['sound'], 'a/T.ttf')

    def test_a_font_someone_chose_is_that_and_a_soft_one_the_roles(self):
        d = self.work([{'name': 'SFX', 'role': 'sound', 'font': 'a/S.ttf'}])
        self.assertEqual(self.rows(d)[0]['font'], 'a/S.ttf')
        d = self.work([{'name': 'SFX', 'role': 'sound', 'font': 'a/S.ttf', 'soft_font': True}])
        self.assertNotIn('font', self.rows(d)[0], 'letterfit may read the raw: as with the old rules')
        self.assertEqual(script.role_fonts(d)['sound'], 'a/S.ttf')

    def test_a_new_works_first_fonts_stay_in_its_tags_once(self):
        d = self.work()
        self.assertEqual(script.learn_fonts(d, {'shout': 'D:/biblioteca/fuentes/x/G.ttf'}), [{'rol': 'shout', 'fuente': 'x/G.ttf'}])
        self.assertEqual(script.role_fonts(d)['shout'], 'x/G.ttf')
        self.assertEqual(script.role_fonts(d)['sound'], script.TAG_DEFAULTS[5][2])
        self.assertEqual(script.learn_fonts(d, {'shout': 'y/H.ttf'}), [], 'someone may have chosen since')


class TestParse(unittest.TestCase):
    def test_cases(self):
        for c in CASES:
            with self.subTest(c['name']):
                got = [[e['tag'], e['text'], e['note'], e['page'], e['line'], e['unknown']] for e in script.parse(c['text'], c['tags'])]
                self.assertEqual(got, c['entries'])

    def test_norm(self):
        self.assertEqual(script.norm_tag(' Narración '), 'NARRACION')
        self.assertEqual(script.parse('pensamiento: hm')[0]['tag'], 'PENSAMIENTO')


class TestStored(unittest.TestCase):
    def test_letter_items_from_the_guion(self):
        import tempfile
        d = tempfile.mkdtemp()
        script.write_order(d, 'c1', 'p001', [{'n': 1, 'box': [0, 0, 9, 9]}, {'n': 2, 'box': [0, 0, 9, 9], 'in_art': 'logo'}, {'n': 3, 'box': [1, 1, 5, 5], 'kind': 'balloon', 'hint': {'letter_height': 20}}])
        os.makedirs(os.path.join(d, '.capikoma'), exist_ok=True)
        json.dump({'tags': [{'name': 'GRITO', 'role': 'shout', 'font': 'x/Grito.ttf', 'size': 'auto', 'case': 'MAYÚSCULAS'},
                            {'name': 'TEXTO', 'role': 'dialogue', 'font': '', 'size': 30, 'case': 'como está'}]}, open(os.path.join(d, '.capikoma', 'tags.json'), 'w'))
        self.assertTrue(script.write_new(d, 'c1', 'p001', 'es', [{'tag': 'GRITO', 'text': '¡oye!'}, {'tag': 'TEXTO', 'text': 'y así ocurrió'}, {'tag': 'TEXTO', 'text': 'sin item'}]))
        self.assertFalse(script.write_new(d, 'c1', 'p001', 'es', [{'tag': 'TEXTO', 'text': 'otra'}]), 'a guion is never replaced')
        self.assertEqual(script.stored(d, 'c1', 'p001', 'es')['text'], 'GRITO: ¡oye!\n\nTEXTO: y así ocurrió\n\nTEXTO: sin item')
        self.assertEqual(script.letter_items(d, 'c1', 'p001', 'es'), [
            {'n': 1, 'text': '¡OYE!', 'tag': 'GRITO', 'role': 'shout', 'font': 'x/Grito.ttf'},
            {'n': 3, 'text': 'y así ocurrió', 'tag': 'TEXTO', 'role': 'dialogue', 'size': 30}])
        fonts = script.role_fonts(d)
        self.assertEqual(fonts['shout'], 'x/Grito.ttf')
        self.assertEqual(fonts['title'], script.TAG_DEFAULTS[0][2], 'a role with no tag letters with the font of TEXTO')
        self.assertEqual(script.letter_items(d, 'c1', 'p001', 'en'), [])
        # placed by hand: its item kept from the others, never lettered again; a point text takes no item
        st = script.stored(d, 'c1', 'p001', 'es')
        st['entries'][0].update(n=3, layer='lang_es/fragment_3_2')
        st['entries'].insert(1, {'id': 'e9', 'tag': 'TEXTO', 'text': 'suelto', 'layer': 'lang_es/guion_e9'})
        json.dump(st, open(os.path.join(d, '.capikoma', 'script', 'c1', 'p001.es.json'), 'w'))
        self.assertEqual([(r['n'], r['text']) for r in script.letter_items(d, 'c1', 'p001', 'es')], [(1, 'y así ocurrió')])
        # pinned to its item (`item`, beside its words): lettered there, the rest take the others; one pinned to the in_art item 2 none
        st['entries'] = [{'id': 'e1', 'tag': 'TEXTO', 'text': 'logo', 'item': 2}, {'id': 'e2', 'tag': 'TEXTO', 'text': 'tres', 'item': 3},
                         {'id': 'e3', 'tag': 'TEXTO', 'text': 'uno'}]
        json.dump(st, open(os.path.join(d, '.capikoma', 'script', 'c1', 'p001.es.json'), 'w'))
        self.assertEqual([(r['n'], r['text']) for r in script.letter_items(d, 'c1', 'p001', 'es')], [(3, 'tres'), (1, 'uno')])


class OrderText(unittest.TestCase):
    def test_the_ocr_text_goes_with_the_order(self):
        with tempfile.TemporaryDirectory() as d:
            items = [{'n': 1, 'box': [0, 0, 9, 9], 'text': 'WHY YOU', 'kind': 'balloon'}, {'n': 2, 'box': [0, 0, 9, 9], 'text': '[?]'}, {'n': 3, 'box': [0, 0, 9, 9], 'in_art': 'logo', 'text': 'X'}]
            script.write_order(d, 'c1', 'p1', items)
            rows = json.load(open(script.order_path(d, 'c1', 'p1'), encoding='utf-8'))['items']
            self.assertEqual([r.get('text') for r in rows], ['WHY YOU', None], 'an unread one has none, in_art takes no entry')


if __name__ == '__main__':
    unittest.main()


class Marks(unittest.TestCase):
    """The guion's **bold**, *italic*, ***both***: off the words, kept beside them (Fire Punch c007's *VERDADERO*)."""
    def test_marks(self):
        import script as S
        self.assertEqual(S.split_marks('A LA *VERDADERA* NENETO'), ('A LA VERDADERA NENETO', [{'words': 'VERDADERA', 'bold': False, 'italic': True}]))
        t, m = S.split_marks('**MUY BIEN**, ***YA***. ¡*NO*!')
        self.assertEqual(t, 'MUY BIEN, YA. ¡NO!')
        self.assertEqual([(x['words'], x['bold'], x['italic']) for x in m], [('MUY BIEN', True, False), ('YA', True, True), ('NO', False, True)])
        self.assertEqual(S.split_marks('5 * 3 y un * suelto'), ('5 * 3 y un * suelto', []))
