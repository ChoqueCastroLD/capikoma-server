#!/usr/bin/env python3
"""textform.py's pure parts: the corners a tool takes, a contour's points, one word's range, what a shape hides."""
import unittest

import textform as T


class Corners(unittest.TestCase):
    def test_an_edge_moves_its_pair_only(self):
        self.assertEqual(T.edge_quad([10, 20, 110, 70], 'top', -5), [[15, 20], [105, 20], [110, 70], [10, 70]])
        self.assertEqual(T.edge_quad([10, 20, 110, 70], 'bottom', 8), [[10, 20], [110, 20], [118, 70], [2, 70]])
        self.assertEqual(T.edge_quad([10, 20, 110, 70], 'left', 4), [[10, 16], [110, 20], [110, 70], [10, 74]])
        self.assertEqual(T.edge_quad([10, 20, 110, 70], 'right', -4), [[10, 20], [110, 24], [110, 66], [10, 70]])
        with self.assertRaises(ValueError):
            T.edge_quad([0, 0, 1, 1], 'middle', 1)

    def test_bad_corners_are_refused(self):
        self.assertIsNone(T.bad_quad([[0, 0], [10, 1], [12, 9], [-1, 8]]))
        self.assertIn('clockwise', T.bad_quad([[0, 0], [0, 10], [10, 10], [10, 0]]), 'the other way round')
        self.assertIn('clockwise', T.bad_quad([[0, 0], [10, 10], [10, 0], [0, 10]]), 'crossing')
        self.assertIn('four', T.bad_quad([[0, 0], [1, 1]]))


class Shape(unittest.TestCase):
    def test_an_ellipse_touches_its_box(self):
        k = T.ellipse_knots([0, 0, 100, 40])
        self.assertEqual([p['anchor'] for p in k], [[50, 0], [100, 20], [50, 40], [0, 20]])
        self.assertTrue(all(p['smooth'] for p in k))

    def test_what_a_shape_hides_and_its_lines_as_breaks(self):
        self.assertEqual(T.hidden_letters({'text': 'HOLA MUNDO', 'lines': [{'start': 0, 'end': 5}]}), 5)
        self.assertEqual(T.hidden_letters({'text': 'HOLA', 'lines': [{'start': 0, 'end': 4}]}), 0)
        self.assertEqual(T.soft_breaks('HOLA MUNDO', [{'start': 0, 'end': 5}, {'start': 5, 'end': 10}]), 'HOLA\nMUNDO')
        self.assertEqual(T.soft_breaks('A\nB', [{'start': 0, 'end': 2}, {'start': 2, 'end': 3}]), 'A\nB')


class Word(unittest.TestCase):
    def test_a_word_by_its_place(self):
        self.assertEqual(T.word_range('nunca, NUNCA más', 'nunca'), [0, 5])
        self.assertEqual(T.word_range('nunca, NUNCA más', 'nunca', 2), [7, 12])
        with self.assertRaises(ValueError) as e:
            T.word_range('hola', 'nunca')
        self.assertIn('hola', str(e.exception))


class TagLook(unittest.TestCase):
    def keys(self, t):
        return {'font': t.get('font') or '', 'color': t.get('color') or '#000000', 'fauxBold': bool(t.get('bold')), 'fauxItalic': bool(t.get('italic')), 'caps': 'all' if t.get('case') == T.CAPS else 'normal'}

    def setUp(self):
        self.was = T.tag_keys
        T.tag_keys = self.keys

    def tearDown(self):
        T.tag_keys = self.was

    def test_a_change_says_what_changed_and_what_it_said(self):
        old = {'name': 'GRITO', 'font': 'A', 'color': '#000000', 'stroke': {'width': 0}, 'align': 'center'}
        new = dict(old, font='B', color='#ffdd00', stroke={'width': 3, 'color': '#000000'}, shadow={'color': '#cc0000', 'distance': 4})
        c = T.tag_change(old, new)
        self.assertEqual((c['font'], c['fontStyle'], c['color']), ('B', 'Regular', '#ffdd00'))
        self.assertEqual(c['from']['font'], 'A')
        self.assertEqual(c['from']['color'], '#000000')
        self.assertEqual(c['stroke'], {'width': 3.0, 'color': '#000000'})
        self.assertEqual(c['from']['stroke'], {'width': 0.0, 'color': '#ffffff'})
        self.assertEqual(c['shadow']['distance'], 4)
        self.assertIsNone(c['from']['shadow'])
        self.assertNotIn('align', c)
        self.assertEqual(T.tag_change(old, dict(old)), {})

    def test_a_size_follows_only_between_two_numbers(self):
        old = {'font': 'A', 'size': 'auto'}
        self.assertEqual(T.tag_change(old, dict(old, size=30)), {})
        c = T.tag_change(dict(old, size=20), dict(old, size=30))
        self.assertEqual((c['size'], c['from']['size']), (30.0, 20.0))

    def test_what_left_its_tag_in_words(self):
        tag = {'font': 'Komika', 'color': '#000000', 'align': 'center'}
        row = {'style': {'font': 'Komika', 'color': '#000000', 'fauxBold': False, 'fauxItalic': False}}
        self.assertEqual(T.off_keys(row, tag), [])
        row = {'style': {'font': 'Other', 'color': '#ff0000', 'fauxBold': True, 'fauxItalic': False, 'shadow': {'distance': 2}}}
        self.assertEqual(T.off_keys(row, tag), ['font', 'color', 'bold', 'shadow'])


class LookBack(unittest.TestCase):
    WAS = {'color': '#ff0000', 'fauxBold': True, 'fauxItalic': False, 'caps': 'normal', 'align': 'center', 'tracking': 0.0, 'verticalScale': 110.0, 'baselineShift': None, 'underline': False, 'strikethrough': False,
           'stroke': {'width': 3.0, 'color': '#ffffff'}, 'gradient': None, 'shadow': {'distance': 4}}

    def test_only_what_lettering_read_otherwise(self):
        self.assertEqual(T.look_changes(self.WAS, dict(self.WAS)), {})
        now = dict(self.WAS, color='#000000', stroke=None, shadow=None)
        self.assertEqual(set(T.look_changes(self.WAS, now)), {'color', 'stroke', 'shadow'})
        self.assertEqual(T.look_changes(self.WAS, dict(self.WAS, color='#fa0505')), {})
        self.assertEqual(T.look_changes(self.WAS, dict(self.WAS, fauxBold=False)), {'fauxBold': True})
        self.assertEqual(T.look_changes(dict(self.WAS, stroke=None), dict(self.WAS, stroke=None)), {})


class OffSaid(unittest.TestCase):
    def test_which_what_differs_and_the_call(self):
        row = {'style': {'font': 'B', 'color': '#ff0000', 'fauxBold': True, 'fauxItalic': False}}
        tag = {'name': 'TEXTO', 'font': 'A.ttf', 'color': '#000000', 'bold': False, 'italic': False}
        said = T.off_said(row, tag, ['bold', 'color', 'stroke'])
        self.assertIn('bold: the tag no, this text yes', said)
        self.assertIn('colour: the tag #000000, this text #ff0000', said)
        self.assertIn('stroke: changed on this text', said)


if __name__ == '__main__':
    unittest.main()
