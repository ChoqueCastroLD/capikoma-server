#!/usr/bin/env python3
"""What a guion's write says before lettering (flow.fit_*): a text that won't fit at the raw's letter height, measured by lettering's own planners. No Capishot, no fonts."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix='capikoma-test-fit-')
os.environ['CAPIKOMA_ROOT'] = TMP
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = ['page.py']
import flow
import letterfit
import script


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


ROOM = ('f.ttf', 40.0, True, 100, [0, 0, 100, 100], 2, 'oval', None, 1.15, None, None, True)


class FitSize(unittest.TestCase):
    def test_the_first_planner_fits_it_and_the_second_is_not_asked(self):
        with mock.patch('flow.broken_text', return_value=('A\nB', None)), mock.patch('letterfit.plan_ladder') as pl:
            self.assertEqual(flow.fit_size(None, {}, 'A B', ROOM), 40.0)
        pl.assert_not_called()

    def test_a_low_number_from_one_alone_does_not_stand(self):
        # (broken_text measures at full width: yeo's narrowed lines read 0.7 there, 0.92 as lettered)
        with mock.patch('flow.broken_text', return_value=('A\nB', 28.0)), mock.patch('letterfit.plan_ladder', return_value={'size': 36.0}):
            self.assertEqual(flow.fit_size(None, {}, 'A B', ROOM), 36.0)

    def test_neither_fits(self):
        with mock.patch('flow.broken_text', return_value=None), mock.patch('letterfit.plan_ladder', return_value=None):
            self.assertIsNone(flow.fit_size(None, {}, 'A B', ROOM))

    def test_its_own_lines_may_be_broken_again_as_rebroken_does(self):
        plans = [{'size': 34.0}, None]
        with mock.patch('flow.broken_text') as bt, mock.patch('letterfit.plan_ladder', side_effect=plans) as pl:
            self.assertEqual(flow.fit_size(None, {}, 'A\nB', ROOM), 34.0)
        bt.assert_not_called()
        self.assertEqual(pl.call_args_list[0].args[2], 'A B')
        self.assertTrue(pl.call_args_list[1].kwargs['forced'])


class FitItem(unittest.TestCase):
    TEXT = 'UNA FRASE MUCHO MAS LARGA QUE SU GLOBO'

    def fit(self, sizes, text=None, it=None, e=None, sure=True):
        """fit_item with the planners' answer by the letters given."""
        look = {'ff': 'f.ttf', 'h0': 100, 'lh': 40.0, 'capr': 1.0, 'raw_lh': 40.0, 'ground': None, 'role': 'dialogue', 'text': text or self.TEXT, 'want_size': None, 'bx': False, 'inside': None, 'sure': sure}
        room = (40.0, [0, 0, 9, 9], 2, 'oval', None, None, 1.15, text or self.TEXT, None, None, True)
        with mock.patch('flow.lettering_look', return_value=look), mock.patch('flow.text_area', return_value=[0, 0, 9, 9]), mock.patch('flow.item_ring', return_value=(False, None, None)), \
                mock.patch('flow.lettering_room', return_value=room), mock.patch('flow.fit_size', side_effect=lambda pg_, it_, w, r: sizes(len(w))), \
                mock.patch('flow.side_column', return_value=False):
            return flow.fit_item(None, 'es', {'n': 10, 'kind': 'balloon', **(it or {})}, {'text': text or self.TEXT, **(e or {})}, 30, {})

    def test_what_fits_near_the_raws_size_says_nothing(self):
        self.assertIsNone(self.fit(lambda k: 40.0))
        self.assertIsNone(self.fit(lambda k: flow.FIT_ALARM * 40.0))

    def test_too_long_says_how_many_letters_fit_at_about_the_raws_size(self):
        got = self.fit(lambda k: 40.0 if k <= 15 else 20.0)
        self.assertEqual(got, {'n': 10, 'of_raw': 0.5, 'letters': len(self.TEXT), 'fit': 15})

    def test_cut_anywhere_not_only_between_words(self):
        self.assertEqual(self.fit(lambda k: 40.0 if k <= 12 else 20.0, text='¡¡EH!! ¡¿CAFE~?!')['fit'], 12)

    def test_nothing_fits_at_all_is_said_too(self):
        got = self.fit(lambda k: 40.0 if k <= 9 else None)
        self.assertEqual((got['of_raw'], got['fit']), (None, 9))

    def test_a_room_that_holds_not_even_its_first_word_is_the_rooms_fault(self):
        self.assertIsNone(self.fit(lambda k: None))

    def test_a_raw_height_not_measured_surely_says_nothing(self):
        self.assertIsNone(self.fit(lambda k: 40.0 if k <= 15 else 20.0, sure=False))

    def test_a_signs_or_sounds_words_and_a_size_asked_are_not_asked_to_shorten(self):
        for it in ({'sign': True}, {'sfx': 'x'}, {'hand': True}, {'in_art': 'x'}):
            self.assertIsNone(self.fit(lambda k: None, it=it), it)
        for e in ({'size': 30}, {'letter_height': 30}, {'box': [0, 0, 9, 9]}):
            self.assertIsNone(self.fit(lambda k: None, e=e), e)

    def test_a_few_letters_leave_nothing_to_cut(self):
        for text in ('UNA', 'SÍ, NO', 'INCOMPRENSIBLEMENTE', 'G R E E S R A'):
            self.assertIsNone(self.fit(lambda k: 1.0 if k == 1 else None, text=text), text)


class FitPages(unittest.TestCase):
    def test_each_entry_read_by_its_tag_and_a_failed_page_says_nothing(self):
        def fit_items(project, ch, pg, lang, entries):
            if pg == 'p002':
                raise OSError('no raw')
            self.assertEqual(entries[0], {'n': 3, 'text': 'HOLA', 'tag': 'GRITO', 'role': 'shout'})
            return [{'n': 3, 'letters': 4, 'fit': 2, 'of_raw': 0.5}]
        tags = [{'name': 'GRITO', 'role': 'shout', 'case': 'MAYÚSCULAS'}]
        with mock.patch('script.tags', return_value=tags), mock.patch('flow.fit_items', side_effect=fit_items):
            got = flow.fit_pages('w', 't01', 'es', {'p001': [{'n': 3, 'tag': 'GRITO', 'text': 'hola'}], 'p002': [{'n': 1, 'tag': 'TEXTO', 'text': 'x'}]})
        self.assertEqual(json.loads(json.dumps(got)), {'p001': [{'n': 3, 'letters': 4, 'fit': 2, 'of_raw': 0.5}]})

    def test_lettering_reads_an_entry_the_same_way(self):
        by = {script.norm_tag('NOTA'): {'name': 'NOTA', 'font': 'a.ttf', 'size': 20, 'look': {'x': 1}}}
        self.assertEqual(script.entry_row({'tag': 'NOTA', 'text': ' hola '}, 2, by), {'n': 2, 'text': 'hola', 'tag': 'NOTA', 'font': 'a.ttf', 'size': 20, 'look': True})


class WiderAfter(unittest.TestCase):
    def test_lettering_says_it_only_where_review_will(self):
        self.assertEqual(flow.__name__, 'flow')
        import auto
        self.assertEqual(auto.WIDE_OF_RAW, letterfit.SIZE_ALARM)
        self.assertEqual(auto.room_said({'of_raw': 0.8}, 'UNA FRASE'), {})
        self.assertIn('wider', auto.room_said({'of_raw': 0.7}, 'UNA FRASE'))


if __name__ == '__main__':
    unittest.main()
