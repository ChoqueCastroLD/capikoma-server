"""Máxima calidad: a held mask's measures, the rule that needs no eyes, its text and picture, and deciding it."""
import json
import os
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

import maskcheck
import page as P
import textmask


def pieces(boxes, suggested, shape=(200, 300)):
    lab = np.zeros(shape, np.uint16)
    ps = []
    for i, (b, s) in enumerate(zip(boxes, suggested), 1):
        lab[b[1]:b[3], b[0]:b[2]] = i
        ps.append({'id': i, 'group': i, 'box': list(b), 'area': (b[2] - b[0]) * (b[3] - b[1]), 'score': 0.9 if s else 0.4, 'suggested': s})
    return textmask.Pieces(ps, lab)


IT = {'n': 5, 'text': 'THOK', 'sfx': True, 'text_box': [40, 40, 160, 80], 'lines': [[40, 40, 160, 80]], 'hint': {'letter_height': 40}}


class Measure(unittest.TestCase):
    def setUp(self):
        # three letters of item 5, a doubted piece over the drawing far right
        self.got = pieces([(45, 45, 75, 78), (85, 45, 115, 78), (125, 45, 155, 78), (230, 60, 290, 150)], [True, True, True, False])
        self.owned = {1: 5, 2: 5, 3: 5}

    def mask(self, *ids):
        return self.got.grown(list(ids), 2)

    def test_a_right_mask_is_ok(self):
        me = maskcheck.measure(self.mask(1, 2, 3), IT, self.got, None, self.owned)
        self.assertEqual((me['in'], me['item_out'], me['doubted_in']), ([1, 2, 3], [], []))
        self.assertEqual(maskcheck.advice(me, IT)[0], 'ok')

    def test_a_letter_left_out_is_added_by_its_piece(self):
        me = maskcheck.measure(self.mask(1, 2), IT, self.got, None, self.owned)
        self.assertEqual(me['item_out'], [3])
        self.assertEqual(maskcheck.advice(me, IT)[0], {'add': [3]})
        self.assertIn('letters of the item outside the mask: pieces [3]', maskcheck.said({'id': 'm1', 'n': 5, 'box': [0, 0, 1, 1]}, IT, me, maskcheck.advice(me, IT)))

    def test_a_doubted_piece_past_the_letters_goes_out(self):
        me = maskcheck.measure(self.mask(1, 2, 3, 4), IT, self.got, None, self.owned)
        self.assertEqual(me['doubted_in'], [4])
        self.assertGreater(me['beyond'], maskcheck.BEYOND)
        dec, why = maskcheck.advice(me, IT)
        self.assertEqual(dec, {'out': [4]})
        self.assertIn('drawing', why)

    def test_letters_the_code_reads_outside_ask_for_from_letters(self):
        # (the model read the third letter as no text: only the code's letters find it)
        got = pieces([(45, 45, 75, 78), (85, 45, 115, 78), (125, 45, 155, 78)], [True, True, False])
        m = got.grown([1, 2], 2)
        letters = np.zeros(m.shape, bool)
        letters[45:78, 125:155] = True
        me = maskcheck.measure(m, IT, got, None, {1: 5, 2: 5}, letters)
        self.assertGreater(me['letters_out'], 40)
        self.assertEqual(maskcheck.advice(me, IT)[0], {'from': 'letters'})

    def test_the_drawing_the_code_reads_as_letters_is_no_doubt(self):
        # (FP p018: hatching beside a whole R, read by the code as 24 k px of letters outside)
        m = self.mask(1, 2, 3)
        letters = np.zeros(m.shape, bool)
        letters[45:78, 45:75] = True
        for x in range(40, 160, 3):
            letters[40:80, x] = True  # (thin hatching through the whole zone: one big component)
        letters[45:78, 45:75] |= True
        me = maskcheck.measure(m, IT, self.got, None, self.owned, letters)
        self.assertEqual(maskcheck.advice(me, IT)[0], 'ok', me)

    def test_a_halo_wider_than_the_strokes_asks_a_tighter_grow(self):
        # (thin letters, a 12 px halo round 6 px strokes: the ground round them goes to Manga LaMa)
        got = pieces([(50, 50, 56, 90), (70, 50, 76, 90)], [True, True])
        it = dict(IT, text_box=[45, 45, 80, 95], lines=[[45, 45, 80, 95]], hint={'letter_height': 40})
        wide = maskcheck.measure(got.grown([1, 2], 12), it, got, None, {1: 5, 2: 5})
        self.assertGreater(wide['halo'], wide['stroke'])
        dec, why = maskcheck.advice(wide, it)
        self.assertEqual(dec, {'grow': 3})
        self.assertIn('halo', why)
        tight = maskcheck.measure(got.grown([1, 2], 2), it, got, None, {1: 5, 2: 5})
        self.assertEqual(maskcheck.advice(tight, it)[0], 'ok')
        self.assertEqual(maskcheck.advice(wide, dict(it, sign=True))[0], 'ok', "a sign's mask holds the balloons over it: made again it would lose them")

    def test_a_mask_on_nothing_that_reads_as_text_is_no(self):
        me = maskcheck.measure(self.mask(4) & False | (np.arange(300)[None, :] > 280) & (np.arange(200)[:, None] > 180), None, self.got, None, {})
        self.assertEqual(maskcheck.advice(me, None)[0], 'no')


class Sheet(unittest.TestCase):
    def test_a_pages_held_masks_in_one_picture_and_a_line_each(self):
        with tempfile.TemporaryDirectory() as d:
            raw = np.full((200, 300, 3), 255, np.uint8)
            cv2.putText(raw, 'THOK', (45, 78), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 4)
            rp = os.path.join(d, 'r.png'); cv2.imwrite(rp, raw)
            got = pieces([(45, 45, 75, 78), (85, 45, 115, 78), (125, 45, 155, 78)], [True, True, True])
            m = got.grown([1, 2], 2).astype(np.uint8) * 255
            with mock.patch.object(P, 'proj_dir', lambda p: d), mock.patch.object(P, 'chown', lambda p: None):
                meta = P.aimask_save('o', 't01', 'p001', m, 1, 'x', 'pieces', 5)
                P.aimask_mark('o', 't01', 'p001', meta['id'], held=True)
                other = P.aimask_save('o', 't01', 'p001', m, 1, 'x', 'pieces', 5)
                self.assertEqual([x['id'] for x in maskcheck.held('o', 't01', 'p001')], [meta['id']])
                w = maskcheck.waiting('o', 't01', 'p001')
                self.assertEqual((w[0]['n'], w[0]['held'], w[0]['name']), (5, meta['id'], f"{meta['id']} (held)"))
                with mock.patch.object(P, 'raw_path', lambda *a: rp), mock.patch.object(P, 'page_pieces', lambda *a: got), \
                        mock.patch.object(P, 'detect_page', lambda *a, **k: {'items': [IT]}), mock.patch.object(P, 'aimask_letters', lambda *a, **k: np.zeros((200, 300), np.uint8)):
                    s = maskcheck.sheet('o', 't01', 'p001')
            self.assertEqual([r['mask'] for r in s['masks']], [meta['id']])
            self.assertEqual(s['masks'][0]['without_looking'], {'add': [3]})
            self.assertIn('«THOK»', s['text'])
            pic = cv2.imdecode(np.frombuffer(__import__('base64').b64decode(s['image']), np.uint8), cv2.IMREAD_COLOR)
            self.assertGreater(pic.shape[1], maskcheck.VIEW * 0.9)  # (a small mask enlarged: its outline readable)
            self.assertNotIn(other['id'], s['text'])


class Decide(unittest.TestCase):
    def test_ok_queues_no_rejects_a_change_stays_held_and_rest_queues(self):
        pg_ = mock.Mock(project='o', ch='t01', pg='p001')
        held = [{'id': 'm1', 'n': 1}, {'id': 'm2', 'n': 2}, {'id': 'm3', 'n': 3}, {'id': 'm4', 'n': 4}]
        left = [held[2:3]]
        import flow
        with mock.patch.object(maskcheck, 'held', side_effect=[held, held[2:3]]), mock.patch.object(flow, 'call') as call, \
                mock.patch.object(P, 'aimask_delete') as dele, mock.patch.object(P, 'detect_reject') as rej, \
                mock.patch.object(P, 'load_aimasks', return_value={'masks': {'m3': {'id': 'm3', 'n': 3, 'held': True, 'covers': [3, 6]}}}), \
                mock.patch.object(P, 'aimask_mark') as mark, mock.patch.object(maskcheck, 'sheet', return_value={'text': 'm3 …', 'masks': [{'mask': 'm3'}], 'image': 'AA'}):
            out = json.loads(maskcheck.decide(pg_, {'masks': {'m2': 'no', 'm3': {'out': [7], 'grow': 3}, 'm9': 'ok'}, 'rest': 'ok'}, 'x'))
        self.assertEqual(out['queued'], [{'n': 1, 'mask': 'm1'}, {'n': 4, 'mask': 'm4'}])
        self.assertEqual(out['no'], [{'n': 2, 'mask': 'm2'}])
        self.assertEqual((out['changed'], out['held'], out.get('image')), (['m3'], ['m3'], 'AA'), out)
        dele.assert_called_once_with('o', 't01', 'p001', 'm2')
        self.assertEqual(rej.call_args.kwargs['reject'], [2])
        names = [(c.args[1], c.args[2]) for c in call.call_args_list]
        self.assertIn(('ai_mask', {'mask': 'm3', 'n': 3, 'grow': 3.0, 'mode': 'new'}), names)
        self.assertIn(('ai_mask', {'mask': 'm3', 'pieces': [7], 'mode': 'subtract'}), names)
        self.assertEqual(mark.call_args.kwargs, {'held': True, 'covers': [3, 6]})
        self.assertIn('m9: not held', out['summary'])

    def test_what_nobody_decided_and_the_queue_refuses_is_no_longer_held(self):
        pg_ = mock.Mock(project='o', ch='t01', pg='p001')
        import flow
        with mock.patch.object(maskcheck, 'held', return_value=[{'id': 'm1', 'n': 1}, {'id': 'm2', 'n': 2}]), \
                mock.patch.object(flow, 'call', side_effect=ValueError('not queued: too deep')), mock.patch.object(P, 'aimask_mark') as mark:
            out = json.loads(maskcheck.decide(pg_, {'masks': {'m2': 'ok'}, 'rest': 'ok'}, 'x'))
        # (m1 nobody named: a draft again; m2 the agent's own "ok": still held, its answer says why)
        mark.assert_called_once_with('o', 't01', 'p001', 'm1', held=False)
        self.assertIn('m2: not queued: too deep', out['summary'])

    def test_ai_mask_keeps_its_item(self):
        import flow
        self.assertEqual(flow.item_input(None, 'ai_mask', {'mask': 'm3', 'n': 13, 'grow': 5.0, 'mode': 'new'}), {'mask': 'm3', 'n': 13, 'grow': 5.0, 'mode': 'new'})

    def test_a_change_with_nothing_to_do_says_its_shape(self):
        pg_ = mock.Mock(project='o', ch='t01', pg='p001')
        with mock.patch.object(P, 'load_aimasks', return_value={'masks': {'m1': {'id': 'm1', 'n': 1}}}):
            with self.assertRaisesRegex(ValueError, 'a change is'):
                maskcheck.change(pg_, 'm1', {'bigger': 2}, 'x')


if __name__ == '__main__':
    unittest.main()
