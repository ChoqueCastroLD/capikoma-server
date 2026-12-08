"""auto.py (page_auto): review's fixes read as calls, turned into letter_items' input or edits, an item's badness;
page.py's remembered regions give the same masks as a new search."""
import unittest
import unittest.mock

import cv2
import numpy as np

import auto
import page as P


class Fixes(unittest.TestCase):
    def test_calls_in_a_fix_and_sketches_left_out(self):
        self.assertEqual(auto.calls_in('edit_text {"n":4,"size":34.2} (a shorter translation if it does not fit)'), [('edit_text', {'n': 4, 'size': 34.2})])
        self.assertEqual(auto.calls_in('edit_text {"n":2,"text":"…\\n…","point":true} with about 5 lines'), [])
        got = auto.calls_in('center_in_balloon {"n":3} (or edit_text {"n":3,"dx":4,"dy":0})')
        self.assertEqual([x[0] for x in got], ['center_in_balloon', 'edit_text'])
        self.assertEqual(auto.calls_in('edit_text {"n":7,"stroke":{"size":3,"color":"#ffffff"}}'), [('edit_text', {'n': 7, 'stroke': {'size': 3, 'color': '#ffffff'}})])
        self.assertEqual(auto.calls_in(''), [])
        self.assertEqual(auto.calls_in('match_font {"n":7,"new_text":"…"}: its pick, or one as heavy as the raw\'s'), [('match_font', {'n': 7, 'new_text': '…'})])

    def test_a_size_goes_to_letter_items_and_a_colour_is_an_edit(self):
        cur = {'n': 4, 'text': 'HOLA', 'letter_height': 25}
        new, ed = auto.plan_fix(4, [{'kind': 'size', 'fix': 'edit_text {"n":4,"size":34.2}'},
                                    {'kind': 'colour', 'fix': 'edit_text {"n":4,"color":"#ffffff"}'}], cur)
        self.assertEqual(new, {'n': 4, 'text': 'HOLA', 'size': 34.2})
        self.assertEqual(ed, [('edit_text', {'n': 4, 'color': '#ffffff'})])
        self.assertEqual(cur, {'n': 4, 'text': 'HOLA', 'letter_height': 25})

    def test_lines_far_apart_get_reviews_leading(self):
        new, ed = auto.plan_fix(15, [{'kind': 'leading', 'fix': 'edit_text {"n":15,"leading":1.18} (kept centred where it is)'}], {'n': 15, 'text': 'X'})
        self.assertIsNone(new)
        self.assertEqual(ed, [('edit_text', {'n': 15, 'leading': 1.18})])

    def test_only_a_problems_first_call_and_never_a_sketch(self):
        new, ed = auto.plan_fix(3, [{'kind': 'off_centre', 'fix': 'center_in_balloon {"n":3} (or edit_text {"n":3,"dx":4,"dy":0})'},
                                    {'kind': 'block', 'fix': 'edit_text {"n":3,"text":"…\\n…","point":true}, or letter_items again'},
                                    {'kind': 'waiting', 'fix': 'wait for it'}], {'n': 3, 'text': 'X'})
        self.assertIsNone(new)
        self.assertEqual(ed, [('center_in_balloon', {'n': 3})])

    def test_the_next_rung_of_a_fix_and_its_other_way(self):
        # (outline_cross's chain: centred, then smaller and centred again; off_centre's "(or …)": the move alone)
        p = [{'kind': 'outline_cross', 'fix': 'center_in_balloon {"n":3}; if it still crosses: edit_text {"n": 3, "size": 26.2}, then center_in_balloon {"n":3}'}]
        self.assertEqual(auto.plan_fix(3, p, {'n': 3, 'text': 'X'}), (None, [('center_in_balloon', {'n': 3})]))
        new, ed = auto.plan_fix(3, p, {'n': 3, 'text': 'X', 'letter_height': 20}, depth=3)
        self.assertEqual(new, {'n': 3, 'text': 'X', 'size': 26.2})
        self.assertEqual(ed, [('center_in_balloon', {'n': 3}), ('center_in_balloon', {'n': 3})])
        o = [{'kind': 'off_centre', 'fix': 'center_in_balloon {"n":3} (or edit_text {"n":3,"dx":-13,"dy":0})'}]
        self.assertEqual(auto.plan_fix(3, o, {'n': 3, 'text': 'X'}, depth=2), (None, [('edit_text', {'n': 3, 'dx': -13, 'dy': 0})]))
        # (a font for match_font to choose is no font)
        f = [{'kind': 'font', 'fix': 'match_font {"n":8}, then letter_items {"lang":"es","items":[{"n":8,"text":"…","font":"<its pick>"}]}'}]
        self.assertEqual(auto.plan_fix(8, f, {'n': 8, 'text': 'X'}, pick=lambda n: 'Brushed', depth=2)[0], {'n': 8, 'text': 'X', 'font': 'Brushed'})

    def test_a_font_from_review_and_bold_off(self):
        new, _ = auto.plan_fix(5, [{'kind': 'font', 'fix': 'letter_items {"lang":"es","items":[{"n":5,"text":"…","font":"Dear Santa"}]} (its font_hint)'},
                                   {'kind': 'bold', 'fix': 'edit_text {"n":5,"bold":false}'}], {'n': 5, 'text': 'NYAN~'})
        self.assertEqual(new, {'n': 5, 'text': 'NYAN~', 'font': 'Dear Santa', 'bold': False})

    def test_reviews_plan_sets_its_lines_an_ellipsis_in_words_is_no_sketch(self):
        # (review's "lines" and "block" fixes plan the text's lines: letter_items sets them as given, at that size)
        fix = 'edit_text {"n": 4, "text": "¿Q-QUÉ…?\\nESO…\\n¡NADA\\nMÁS!", "point": true, "size": 30.1}, then center_in_balloon {"n":4}'
        new, ed = auto.plan_fix(4, [{'kind': 'lines', 'fix': fix}], {'n': 4, 'text': '¿Q-QUÉ…? ESO… ¡NADA MÁS!', 'letter_height': 25})
        self.assertEqual(new, {'n': 4, 'text': '¿Q-QUÉ…?\nESO…\n¡NADA\nMÁS!', 'size': 30.1})
        self.assertEqual(ed, [])
        self.assertTrue(auto.sketched({'n': 1, 'text': '…\n…'}))
        self.assertTrue(auto.sketched({'n': 1, 'shapes': ['…']}))
        self.assertFalse(auto.sketched({'n': 1, 'text': 'ASÍ ES…'}))
        self.assertTrue(auto.sketched({'n': 1, 'font': '<the closest>'}))
        self.assertEqual(auto.calls_in('match_font {"n":14}, then edit_text {"n":14,"font":"<the closest>"}'), [('match_font', {'n': 14})])

    def test_match_font_is_its_pick(self):
        p = [{'kind': 'font', 'fix': 'match_font {"n":14}, then edit_text {"n":14,"font":"<the closest>"}'}]
        new, _ = auto.plan_fix(14, p, {'n': 14, 'text': 'A'}, pick=lambda n: 'Anime Ace Italic' if n == 14 else None)
        self.assertEqual(new, {'n': 14, 'text': 'A', 'font': 'Anime Ace Italic'})
        self.assertEqual(auto.plan_fix(14, p, {'n': 14, 'text': 'A'}), (None, []))
        self.assertEqual(auto.plan_fix(14, p, {'n': 14, 'text': 'A'}, pick=lambda n: None), (None, []))

    def test_near_items_are_reviewed_again(self):
        rows = [{'n': 1, 'crop': [0, 0, 100, 100]}, {'n': 2, 'crop': [90, 90, 200, 200]}, {'n': 3, 'crop': [300, 300, 400, 400]}, {'n': 4}]
        self.assertEqual(auto.near(rows, {1: set()}), [1, 2])
        self.assertEqual(auto.near(rows, {3: set()}), [3])
        self.assertEqual(auto.near(rows, {}), [])

    def test_left_says_what_page_auto_tried(self):
        final = {'items': [{'n': 4, 'problems': [{'kind': 'block', 'measure': 'm', 'fix': 'edit_text {"n":4,"text":"A\\nB","point":true}'}]},
                           {'n': 5, 'problems': []}]}
        back = [{'n': 4, 'round': 1, 'tried': {'n': 4, 'size': 27.9}, 'edits': [], 'said': ['lines']}]
        left, waits = auto.left_of(final, {4, 5}, {}, back)
        self.assertEqual([x['n'] for x in left], [4])
        self.assertIn('no better, review then said lines', left[0]['tried'])
        self.assertIn('"size": 27.9', left[0]['tried'])
        self.assertNotIn('tried', auto.left_of(final, {4, 5}, {}, [])[0][0])
        # (review's own plan for its words set and no better: other words)
        self.assertTrue(left[0]['problems'][0]['fix'].startswith('a shorter translation'))
        self.assertEqual(auto.left_of(final, {4, 5}, {}, [])[0][0]['problems'][0]['fix'], 'edit_text {"n":4,"text":"A\\nB","point":true}')
        size = {'items': [{'n': 4, 'problems': [{'kind': 'size', 'measure': 'm', 'fix': 'edit_text {"n":4,"size":38.6} (a shorter translation if it does not fit)'}]}]}
        self.assertTrue(auto.left_of(size, {4}, {}, back)[0][0]['problems'][0]['fix'].startswith('a shorter translation:'))
        colour = {'items': [{'n': 4, 'problems': [{'kind': 'colour', 'measure': 'm', 'fix': 'edit_text {"n":4,"color":"#ffffff"}'}]}]}
        self.assertIn('color', auto.left_of(colour, {4}, {}, back)[0][0]['problems'][0]['fix'])

    def test_detects_unsure_proposals_untouched_are_not_left(self):
        # (q12: 6 and 7, detect's proposals on the art, no text given: not in left, said apart with the call that clears them)
        unt = {'kind': 'untouched', 'measure': 'no clean, no text', 'fix': 'not lettering: measure detect {"reject":[6]}'}
        final = {'items': [{'n': 5, 'problems': [{'kind': 'lines', 'measure': 'm', 'fix': 'f'}]}, {'n': 6, 'problems': [unt]}, {'n': 7, 'problems': [unt]},
                           {'n': 8, 'problems': [unt]}]}
        left, _ = auto.left_of(final, {5}, {}, [], unsure={6, 7})
        self.assertEqual([x['n'] for x in left], [5, 8])
        pr = auto.proposals_of(final, {6, 7})
        self.assertEqual(pr['n'], [6, 7])
        self.assertIn('detect {"reject":[6, 7]}', pr['said'])
        self.assertIsNone(auto.proposals_of(final, set()))
        # (one with another problem than untouched is still left)
        final['items'][1]['problems'].append({'kind': 'stain', 'measure': 'm', 'fix': 'f'})
        self.assertEqual([x['n'] for x in auto.left_of(final, {5}, {}, [], unsure={6, 7})[0]], [5, 6, 8])

    def test_an_unsure_balloon_with_letters_and_no_text_is_left_to_translate(self):
        its = {5: {'n': 5}, 6: {'n': 6, 'sure': False, 'lettering': True}, 7: {'n': 7, 'sure': False}, 9: {'n': 9, 'sure': False, 'lettering': True}}
        left = [{'n': 9, 'problems': [{'kind': 'no_text', 'measure': 'm', 'fix': 'f'}], 'note': 'not lettered'}]
        add = auto.untranslated(its, {5}, left)
        self.assertEqual([(e['n'], e['problems'][0]['kind']) for e in add], [(6, 'untranslated')])
        self.assertIn('translate it: letter_items {"items":[{"n":6,', add[0]['problems'][0]['fix'])
        self.assertIn('translate it', left[0]['note'])
        # (given a text, or not lettering: nothing)
        self.assertEqual(auto.untranslated(its, {5, 6, 9}, []), [])

    def test_another_items_fix_is_not_taken(self):
        self.assertEqual(auto.plan_fix(2, [{'kind': 'size', 'fix': 'edit_text {"n":9,"size":30}'}], {'n': 2, 'text': 'A'}), (None, []))

    def test_badness_weighs_crossing_the_outline_and_not_waiting(self):
        self.assertGreater(auto.badness({'problems': [{'kind': 'outline_cross'}]}), auto.badness({'problems': [{'kind': 'size'}]}))
        self.assertEqual(auto.badness({'problems': [{'kind': 'waiting'}]}), 0)
        self.assertEqual(auto.badness({'ok': True, 'problems': []}), 0)


class Regions(unittest.TestCase):
    def test_remembered_regions_are_the_same_and_new_masks(self):
        im = np.full((400, 500), 255, np.uint8)
        cv2.ellipse(im, (250, 200), (120, 80), 0, 0, 360, 0, 3)
        cv2.putText(im, 'HI', (215, 215), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 3)
        box = [210, 180, 290, 220]
        P._REGIONS.clear()
        a = P.region_for_box(im, box)
        fresh = P.region_for_box_of(im, box)
        self.assertTrue(np.array_equal(a, fresh) and a.dtype == fresh.dtype)
        a[:] = 0  # (a caller's change stays its own)
        b = P.region_for_box(im, box)
        self.assertTrue(np.array_equal(b, fresh))
        self.assertTrue(np.array_equal(P.own_region(im, box, [125, 115, 375, 285]), P.own_region_of(im, box, [125, 115, 375, 285])))
        # (another image: searched again)
        im2 = im.copy(); cv2.ellipse(im2, (250, 200), (120, 80), 0, 0, 360, 255, 5)
        self.assertTrue(np.array_equal(P.region_for_box(im2, box), P.region_for_box_of(im2, box)) if P.region_for_box_of(im2, box) is not None
                        else P.region_for_box(im2, box) is None)


class LikeTheRaw(unittest.TestCase):
    """Review's "lines" left to a shorter translation: page_auto first sets the raw's lines at the smallest size like
    the raw's (q3-q8's item 4, "6 lines vs 9" every run)."""

    SHORTER = {'kind': 'lines', 'fix': 'a shorter translation, as short as the raw\'s lines: letter_items {"items":[{"n":4,"text":"…"}]}'}

    def test_only_a_lines_left_to_a_shorter_translation(self):
        self.assertTrue(auto.shorter_only([self.SHORTER]))
        self.assertFalse(auto.shorter_only([{'kind': 'lines', 'fix': 'edit_text {"n":4,"size":30}, then center_in_balloon {"n":4}'}]))
        self.assertFalse(auto.shorter_only([dict(self.SHORTER, kind='size')]))

    def run_(self, plan):
        from unittest import mock
        with mock.patch.object(P, 'font_index', lambda: [('New Wild Words', '/f/NewWildWordsRoman.TTF')]), \
                mock.patch('fontpick.cap_ratio', lambda fp: 0.86), mock.patch.object(auto.flow, 'item', lambda pg_, n: {'n': n}), \
                mock.patch('letterfit.plan_ladder', lambda *a, **k: plan):
            return auto.like_input(None, 4, '¿Q-QUÉ...? ¡ES SOLO PORQUE ERES UN MIEMBRO DEL LAB, NADA MÁS!',
                                   {'font': 'NewWildWordsRoman.TTF', 'raw_letter_height': 28.0}, {'n': 4, 'text': 'x', 'letter_height': 28})

    def test_the_raws_lines_at_the_smallest_size_like_the_raws(self):
        got = self.run_({'size': 27.8, 'hscale': 85, 'text': '¿Q-QUÉ...?\n¡ES SOLO\nPORQUE', 'low': False})
        self.assertEqual(got, {'n': 4, 'text': '¿Q-QUÉ...?\n¡ES SOLO\nPORQUE', 'size': 27.8, 'hscale': 85})

    def test_none_under_it(self):
        self.assertIsNone(self.run_({'size': 26.5, 'hscale': 85, 'text': 'a\nb', 'low': True}))
        self.assertIsNone(self.run_(None))


class KeptAside(unittest.TestCase):
    """A try that comes out no better is shown again as it was from a hidden copy, not lettered again."""

    class Session:
        def __init__(self):
            self.layers = [{'id': 1, 'name': 'fragment_4_1', 'kind': 'Type', 'visible': True}]
            self.sel, self.next = None, 10

        def run(self, method, **kw):
            if method == 'layer.select':
                self.sel = kw['layer']
            elif method == 'layer.duplicate':
                src = next(x for x in self.layers if x['id'] == self.sel)
                self.layers.append(dict(src, id=self.next))
                self.next += 1
                return {'layer': self.next - 1}
            elif method == 'layer.setProps':
                next(x for x in self.layers if x['id'] == kw['layer']).update({k: v for k, v in kw.items() if k != 'layer'})

    def test_kept_then_shown_again(self):
        from unittest import mock
        import flow
        c = self.Session()

        class Pg:
            pass
        pg_ = Pg()
        pg_.c, pg_.log = c, lambda *a: None
        pg_.do = lambda op: c.layers.remove(next(x for x in c.layers if x['name'] == op['name']))
        tree = lambda c_: {'lang_es': {'children': list(c.layers)}}
        with mock.patch.object(P, 'tree', tree), \
                mock.patch.object(flow, 'text_names', lambda pg, lang, n: [x['name'] for x in c.layers if P.fragment_n(x['name']) == n]):
            kept = auto.keep(pg_, 'es', 4)
            self.assertEqual(kept, [('auto_keep_4_0', 'fragment_4_1')])
            self.assertIsNone(P.fragment_n('auto_keep_4_0'))
            self.assertFalse(next(x for x in c.layers if x['name'] == 'auto_keep_4_0')['visible'])
            # (the try: the item lettered again as another layer)
            c.layers[0]['id'] = 99
            auto.restore(pg_, 'es', 4, kept)
            self.assertEqual([(x['id'], x['name'], x['visible']) for x in c.layers], [(10, 'fragment_4_1', True)])
            kept = auto.keep(pg_, 'es', 4)
            auto.drop(pg_, 'es', kept)
            self.assertEqual([x['name'] for x in c.layers], ['fragment_4_1'])


class SaidBeforeRound1(unittest.TestCase):
    """page_auto's answer per item: a text wider than the raw's room, an OCR line it could not read."""

    def test_a_text_set_smaller_than_the_raw_is_said_wider(self):
        self.assertIn('33% wider', auto.room_said({'of_raw': 0.75})['wider'])
        # (a sign's words aren't cut: yeo p001's "MA AQUÍ" asked for fewer)
        self.assertIn("it stays at this size", auto.room_said({'of_raw': 0.75}, 'MA AQUI', True)['wider'])
        self.assertIn('cut about', auto.room_said({'of_raw': 0.75}, 'MA AQUI')['wider'])
        self.assertEqual(auto.room_said({'of_raw': 0.95}), {})
        self.assertEqual(auto.room_said({}), {})

    def test_an_unread_line_asks_for_the_raw_crop(self):
        got = auto.unread_said({'text': 'MESS [?]!!', 'text_box': [1, 2, 3, 4], 'box': [0, 0, 9, 9]})
        self.assertIn('view=raw&box=0,0,9,9', got['look'])
        self.assertEqual(auto.unread_said({'text': 'MESS AWAY!!', 'text_box': [1, 2, 3, 4]}), {})
        self.assertEqual(auto.unread_said(None), {})


class AnswersFromTheBrief(unittest.TestCase):
    def test_a_fix_the_groups_rule_refuses_is_given_for_the_group(self):
        got = auto.group_fix('edit_text {"n":3,"font":"Komika Hand"}', [3, 5])
        self.assertIn('letter_items {"items": [{"n": 3, "font": "Komika Hand"}, {"n": 5, "font": "Komika Hand"}]}', got)
        self.assertIn('"alone": true', got)
        self.assertEqual(auto.group_fix('edit_text {"n":3,"size":24}', [3, 5]), 'edit_text {"n":3,"size":24}', 'a size is its own')
        self.assertEqual(auto.group_fix('a mano: look', [3, 5]), 'a mano: look')
        # (a size beside them is the one item's: review's weight fix on sbr p001's item 2 was refused whole)
        got = auto.group_fix('edit_text {"n": 2, "font": "c.TTF", "size": 33.0, "hscale": 85}, then center_in_balloon {"n":2}', [2, 5])
        self.assertIn('letter_items {"items": [{"n": 2, "font": "c.TTF", "hscale": 85}, {"n": 5, "font": "c.TTF", "hscale": 85}]}', got)

    def test_wider_says_how_many_letters(self):
        self.assertEqual(auto.room_said({'of_raw': 0.95}, 'HOLA'), {})
        w = auto.room_said({'of_raw': 0.74}, 'UNA FRASE DE VEINTE LETRAS')['wider']
        self.assertIn('about 14 of its 26 letters fit: cut about 12', w)

    def test_a_piece_of_a_sign_is_no_proposal_to_reject(self):
        final = {'items': [{'n': 4, 'problems': [{'kind': 'untouched'}]}, {'n': 7, 'problems': [{'kind': 'untouched'}]}]}
        got = auto.proposals_of(final, {4, 7}, {4: {'sign': True}, 7: {}})
        self.assertEqual(got['n'], [7])
        self.assertIsNone(auto.proposals_of(final, {4}, {4: {'sign': True}}))

    def test_minor_notes_are_said(self):
        final = {'items': [{'n': 1, 'problems': [{'kind': 'weight', 'measure': 'x', 'severity': 'minor'}, {'kind': 'size', 'severity': 'blocker'}]}]}
        self.assertEqual(auto.minors_of(final), [{'n': 1, 'kind': 'weight', 'measure': 'x'}])


class WiderSays(unittest.TestCase):
    def test_how_many_letters_fit(self):
        import auto
        said = auto.room_said({'of_raw': 0.74}, 'una frase de veinte letras')['wider']
        self.assertIn('of its 26 letters fit', said)
        self.assertIn('cut about', said)

    def test_one_word_has_nothing_to_cut(self):
        import auto
        said = auto.room_said({'of_raw': 0.5}, 'FLAP')['wider']
        self.assertIn('of its 4 letters fit', said)
        self.assertIn('a shorter word if there is one', said)
        self.assertNotIn('cut about', said)


if __name__ == '__main__':
    unittest.main()


class HiddenLikeRaw(unittest.TestCase):
    """q12: page_auto sets detect's partial sound effect with occlude "like_raw" itself."""
    def test_a_partial_sfx_by_a_wall_is_hidden_like_the_raw(self):
        import types
        import flow
        g = np.full((300, 500), 255, np.uint8)
        cv2.putText(g, 'TAP', (60, 180), cv2.FONT_HERSHEY_SIMPLEX, 3.0, 20, 10)
        g[:, 200:260] = 70
        its = {4: {'n': 4, 'sfx': True, 'partial': True, 'text_box': [55, 110, 200, 185], 'hint': {'letter_height': 70}},
               5: {'n': 5, 'sfx': True, 'text_box': [55, 110, 200, 185]}}
        pg_ = types.SimpleNamespace(raw=cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), _items=its, log=print)
        items = [{'n': 4, 'text': 'Tap'}, {'n': 5, 'text': 'Tap'}]
        self.assertEqual(auto.hidden_like_raw(pg_, items), [4])
        self.assertEqual(items, [{'n': 4, 'text': 'Tap', 'occlude': 'like_raw'}, {'n': 5, 'text': 'Tap'}])
        # (the agent's own box or occlude kept)
        mine = [{'n': 4, 'text': 'Tap', 'box': [0, 0, 9, 9]}]
        self.assertEqual(auto.hidden_like_raw(pg_, mine), [])
        self.assertNotIn('occlude', mine[0])
        self.assertIs(flow.items_of(pg_), its)


class NoNewCut(unittest.TestCase):
    def test_a_fix_cuts_no_word_it_had_whole(self):
        self.assertTrue(auto.new_cut('PATÉ-\nTICO.', 'PATÉTICO.'))
        self.assertFalse(auto.new_cut('EL\nTIEMPO', 'EL TIEMPO'))
        self.assertFalse(auto.new_cut('MIEM-\nBROS', 'MIEM-\nBROS'))


class Twins(unittest.TestCase):
    """Sound effects lettered alike in the raw set alike (q15's two "FLIP"s: review's fixes gave each its font)."""
    items = {1: {'n': 1, 'kind': 'on_art', 'text': 'FLP', 'hint': {'letter_height': 65.0}},
             2: {'n': 2, 'kind': 'on_art', 'text': 'FLIP', 'hint': {'letter_height': 66.0}},
             3: {'n': 3, 'kind': 'on_art', 'text': 'FLIP', 'hint': {'letter_height': 30.0}},
             # (one word read as a balloon by the halo round it, Hiyoku's "Fuish"s: alike too; more words in a balloon are lettering)
             4: {'n': 4, 'kind': 'balloon', 'text': 'FLIP', 'hint': {'letter_height': 65.0}},
             5: {'n': 5, 'kind': 'balloon', 'text': 'FLIP FLIP FLIP', 'hint': {'letter_height': 65.0}}}
    lrows = {n: {'font': 'a.otf', 'size': 100.0, 'state': 'ok'} for n in (1, 2, 3, 4, 5)}

    def test_alike_on_the_art_lead_by_reviews_best(self):
        words = {1: 'FLAP', 2: 'flap', 3: 'FLAP', 4: 'FLAP', 5: 'FLAP FLAP FLAP'}
        rows = {1: {'problems': [{'kind': 'size'}]}, 2: {'problems': []}}
        self.assertEqual(auto.twins(self.items, words, rows, self.lrows), [(2, [1, 4])])

    def test_other_words_are_no_twins(self):
        self.assertEqual(auto.twins(self.items, {1: 'FLAP', 2: 'FLIP'}, {}, self.lrows), [])
        other = {**self.items, 2: dict(self.items[2], text='BAM')}
        self.assertEqual(auto.twins(other, {1: 'FLAP', 2: 'FLAP'}, {}, self.lrows), [])

    def test_an_item_without_a_hint_is_no_twin(self):
        # (detect's hint None when its typography failed: page_auto stopped there, SBR's last items never cleaned)
        items = {**self.items, 3: dict(self.items[3], hint=None)}
        self.assertEqual(auto.twins(items, {1: 'FLAP', 2: 'FLAP', 3: 'FLAP'}, {}, self.lrows), [(1, [2])])

    def test_like_twin_takes_font_size_width_and_lean(self):
        self.assertEqual(auto.like_twin({'font': 'a.otf', 'size': 118.0, 'hscale': 92}),
                         {'font': 'a.otf', 'size': 118.0, 'hscale': 92, 'skew': 0.0})


class AnswersFromTheBrief(unittest.TestCase):
    def test_a_fix_the_groups_rule_refuses_is_given_for_the_group(self):
        got = auto.group_fix('edit_text {"n":3,"font":"Komika Hand"}', [3, 5])
        self.assertIn('letter_items {"items": [{"n": 3, "font": "Komika Hand"}, {"n": 5, "font": "Komika Hand"}]}', got)
        self.assertIn('"alone": true', got)
        self.assertEqual(auto.group_fix('edit_text {"n":3,"size":24}', [3, 5]), 'edit_text {"n":3,"size":24}', 'a size is its own')
        self.assertEqual(auto.group_fix('a mano: look', [3, 5]), 'a mano: look')

    def test_wider_says_how_many_letters(self):
        self.assertEqual(auto.room_said({'of_raw': 0.95}, 'HOLA'), {})
        w = auto.room_said({'of_raw': 0.74}, 'UNA FRASE DE VEINTE LETRAS')['wider']
        self.assertIn('about 14 of its 26 letters fit: cut about 12', w)

    def test_a_piece_of_a_sign_is_no_proposal_to_reject(self):
        final = {'items': [{'n': 4, 'problems': [{'kind': 'untouched'}]}, {'n': 7, 'problems': [{'kind': 'untouched'}]}]}
        got = auto.proposals_of(final, {4, 7}, {4: {'sign': True}, 7: {}})
        self.assertEqual(got['n'], [7])
        self.assertIsNone(auto.proposals_of(final, {4}, {4: {'sign': True}}))

    def test_minor_notes_are_said(self):
        final = {'items': [{'n': 1, 'problems': [{'kind': 'weight', 'measure': 'x', 'severity': 'minor'}, {'kind': 'size', 'severity': 'blocker'}]}]}
        self.assertEqual(auto.minors_of(final), [{'n': 1, 'kind': 'weight', 'measure': 'x'}])


class TagFonts(unittest.TestCase):
    """The letterer's bugs 6 and 7 (una obra de prueba): a tag's chosen font always wins in page_auto, in its family's face as heavy as the raw's."""

    def test_a_tags_font_is_set_apart_from_a_group_of_other_fonts(self):
        items = [{'n': 1, 'text': 'a', 'tag': 'RELATO', 'font': 'F/Lora-Regular.ttf'}, {'n': 2, 'text': 'b', 'tag': 'TEXTO'},
                 {'n': 3, 'text': 'c', 'tag': 'RELATO', 'font': 'F/Lora-Regular.ttf'}, {'n': 4, 'text': 'd', 'font': 'F/X.ttf'}]
        held = auto.tag_fonts(items, {1: [1, 2], 2: [1, 2], 3: [3, 1], 4: [4]})
        self.assertEqual(held, {1: 'F/Lora-Regular.ttf', 3: 'F/Lora-Regular.ttf'}, 'a font the agent gave with no tag is not the tag\'s')
        self.assertTrue(items[0].get('alone'), 'its group holds a text of another font')
        self.assertNotIn('alone', items[2], 'its group is its own tag\'s')
        self.assertNotIn('alone', items[1])

    def test_a_fix_never_takes_a_tags_font_out_of_its_family(self):
        fam = {'F/Lora-Regular.ttf': 'lora', 'F/Lora-Bold.ttf': 'lora', 'Graveside BB': 'graveside bb'}
        now = {'n': 1, 'text': 'a', 'font': 'F/Lora-Regular.ttf'}
        with unittest.mock.patch.object(auto, 'family_of', lambda f, index: fam.get(f)):
            self.assertEqual(auto.hold_font(dict(now, font='Graveside BB', size=20), now, [])['font'], 'F/Lora-Regular.ttf')
            self.assertEqual(auto.hold_font(dict(now, font='Graveside BB', size=20), now, [])['size'], 20, 'the rest of the fix stays')
            self.assertEqual(auto.hold_font(dict(now, font='F/Lora-Bold.ttf'), now, [])['font'], 'F/Lora-Bold.ttf', 'a face of its family is taken')
            self.assertIsNone(auto.hold_font(None, now, []))

    def test_the_familys_face_as_heavy_as_the_raw(self):
        index = [('Lora', 'D:/biblioteca/fuentes/F/Lora-Regular.ttf', '/x/Lora-Regular.ttf', {'sw': 0.08, 'slant': 0}),
                 ('Lora Bold', 'D:/biblioteca/fuentes/F/Lora-Bold.ttf', '/x/Lora-Bold.ttf', {'sw': 0.13, 'slant': 0}),
                 ('Lora Italic', 'D:/biblioteca/fuentes/F/Lora-Italic.ttf', '/x/Lora-Italic.ttf', {'sw': 0.08, 'slant': 12}),
                 ('Lora Bold Italic', 'D:/biblioteca/fuentes/F/Lora-BoldItalic.ttf', '/x/Lora-BoldItalic.ttf', {'sw': 0.13, 'slant': 12}),
                 ('Open Sans Bold', 'D:/biblioteca/fuentes/O/OpenSans-Bold.ttf', '/x/OpenSans-Bold.ttf', {'sw': 0.13, 'slant': 0})]
        import agent
        with unittest.mock.patch.object(agent, '_font_file_of', lambda f: 'D:/biblioteca/fuentes/' + f), unittest.mock.patch.object(P, 'font_file', lambda p: str(p).lower()):
            # (Regular measured 0.6 of the raw's weight: Bold, upright like it; never another family)
            self.assertEqual(auto.family_face(index, 'F/Lora-Regular.ttf', 0.6), 'F/Lora-Bold.ttf')
            self.assertIsNone(auto.family_face(index, 'F/Lora-Regular.ttf', 0.95), 'as heavy already')
            self.assertEqual(auto.family_face(index, 'F/Lora-Bold.ttf', 1.6), 'F/Lora-Regular.ttf', 'a lighter face too')
            self.assertEqual(auto.family_face(index, 'F/Lora-Italic.ttf', 0.6), 'F/Lora-BoldItalic.ttf')
            # (by the raw's letters' weight as the font index measures a font's, before lettering)
            self.assertEqual(auto.family_face(index, 'F/Lora-Regular.ttf', want=0.14), 'F/Lora-Bold.ttf')
            self.assertIsNone(auto.family_face(index, 'F/Lora-Regular.ttf', want=0.09))


class OneSize(unittest.TestCase):
    def test_the_balloons_of_a_role_off_its_median_are_lettered_again_at_it(self):
        # (SBR c5: «ESTUVO CORRIENDO» tiny beside its neighbours, each sized on its own raw)
        lh = {'dialogue': {'median': 20.0, 'items': {'1': 20.0, '2': 21.0, '3': 15.0, '4': 25.0}}, 'sound': {'median': 60.0, 'items': {'9': 30.0}}}
        odd, med = auto.one_size(lh)
        self.assertEqual(odd, [3, 4])
        self.assertEqual(med, {'dialogue': 20.0})
