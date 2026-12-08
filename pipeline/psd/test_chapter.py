"""A chapter's pages side by side: what no one read says so from one process, a chapter's clean queues its sure masks, the mask model's slots, what a process keeps of a raw's measures."""
import json
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

import cv2
import numpy as np

import auto
import flow
import page as P
import textmask


class ItemsRead(unittest.TestCase):
    def test_a_page_nobody_read_is_none_and_no_model_runs(self):
        with tempfile.TemporaryDirectory() as d:
            raw = os.path.join(d, 'p1.png')
            cv2.imwrite(raw, np.zeros((4, 4, 3), np.uint8))
            kept = os.path.join(d, 'p1.json')
            json.dump({'v': P.DETECT_V, 'raw_mtime': os.path.getmtime(raw), 'model': 'off', 'textmask': True, 'items': []}, open(kept, 'w'))
            with mock.patch.object(P, 'raw_path', lambda *a: raw), mock.patch.object(P, 'detect_path', lambda _p, _c, pg: os.path.join(d, pg + '.json')), \
                    mock.patch.object(P, 'detect_page', side_effect=lambda *a, **k: {'items': [{'n': 1}]}) as read, \
                    mock.patch.object(P.layout, 'enabled', lambda: False), mock.patch.object(P.textmask, 'available', lambda: False):
                got = P.detect_read('o', 't01', ['p1', 'p2'])
            self.assertEqual(got, {'p1': {'items': [{'n': 1}]}, 'p2': None})
            self.assertEqual(read.call_count, 1)

    def test_what_was_kept_stands_only_for_its_raw_and_models(self):
        with tempfile.TemporaryDirectory() as d:
            raw = os.path.join(d, 'r.png')
            cv2.imwrite(raw, np.zeros((4, 4, 3), np.uint8))
            good = {'v': P.DETECT_V, 'raw_mtime': os.path.getmtime(raw), 'model': 'ok', 'textmask': True}
            self.assertTrue(P.detect_fresh('o', 't', 'p', good, raw))
            self.assertFalse(P.detect_fresh('o', 't', 'p', dict(good, raw_mtime=1), raw))
            self.assertFalse(P.detect_fresh('o', 't', 'p', dict(good, v=-1), raw))
            with mock.patch.object(P.textmask, 'available', lambda: True):
                self.assertFalse(P.detect_fresh('o', 't', 'p', dict(good, textmask=False), raw))


class Queue(unittest.TestCase):
    def test_sure_masks_go_an_unsure_ones_only_with_a_text(self):
        rows = [{'n': 2, 'state': 'mask_proposed', 'masks': ['m2']}, {'n': 1, 'state': 'mask_proposed', 'masks': ['m1'], 'sure': False}, {'n': 3, 'state': 'ok', 'in_mask': 2}]
        with mock.patch.object(flow, 'call') as call:
            q, un, _ = flow.queue_masks(None, rows, (), 'x')
        self.assertEqual(q, [{'n': 2, 'mask': 'm2'}])
        self.assertEqual(un, [{'n': 1, 'mask': 'm1'}])
        self.assertEqual([c.args[2] for c in call.call_args_list], [{'mask': 'm2'}])
        self.assertEqual([r['state'] for r in rows], ['waiting_lama', 'mask_proposed', 'waiting_lama'])
        with mock.patch.object(flow, 'call'):
            q, un, _ = flow.queue_masks(None, [{'n': 1, 'state': 'mask_proposed', 'masks': ['m1'], 'sure': False}], {1}, 'x')
        self.assertEqual((q, un), ([{'n': 1, 'mask': 'm1'}], []))

    def test_a_mask_that_cant_queue_says_so_on_its_row(self):
        rows = [{'n': 2, 'state': 'mask_proposed', 'masks': ['m2']}]
        with mock.patch.object(flow, 'call', side_effect=ValueError('no')):
            self.assertEqual(flow.queue_masks(None, rows, (), 'x'), ([], [], []))
        self.assertIn('ai_remove m2: no', rows[0]['said'][0])

    def test_in_maxima_calidad_a_mask_is_held_never_queued(self):
        rows = [{'n': 2, 'state': 'mask_proposed', 'masks': ['m2']}, {'n': 3, 'state': 'ok', 'in_mask': 2}]
        pg_ = mock.Mock(project='o', ch='t01', pg='p001')
        import maskcheck
        with mock.patch.object(flow, 'call') as call, mock.patch.object(P, 'aimask_mark') as mark, mock.patch.object(P, 'aimask_delete') as gone, \
                mock.patch.object(maskcheck, 'held', return_value=[{'id': 'm1', 'n': 2}, {'id': 'm9', 'n': 4}]):
            q, un, held = flow.queue_masks(pg_, rows, (), 'x', hold=True)
        gone.assert_called_once_with('o', 't01', 'p001', 'm1')  # (item 2's mask held before: replaced, item 4's stays)
        self.assertEqual((q, un, held), ([], [], [{'n': 2, 'mask': 'm2'}]))
        call.assert_not_called()
        mark.assert_called_once_with('o', 't01', 'p001', 'm2', held=True)
        self.assertEqual([r['state'] for r in rows], ['held', 'held'])
        self.assertIn('vchmasks', flow.held_said(held))
        self.assertEqual(flow.held_said([]), '')

    def test_page_auto_uses_the_same_queue(self):
        self.assertIn('flow.queue_masks', open(auto.__file__, encoding='utf-8').read())


class ModelSlots(unittest.TestCase):
    def test_as_many_runs_as_slots_never_more(self):
        with tempfile.TemporaryDirectory() as d:
            root = os.path.join(d, 'obra')
            os.mkdir(root)
            now = [0, 0]
            lock = threading.Lock()

            def run():
                with textmask.run_lock(root):
                    with lock:
                        now[0] += 1
                        now[1] = max(now[1], now[0])
                    time.sleep(0.15)
                    with lock:
                        now[0] -= 1
            # (flock is per open file: threads count like processes here)
            ts = [threading.Thread(target=run) for _ in range(textmask.RUNS * 3)]
            [t.start() for t in ts]
            [t.join() for t in ts]
            self.assertLessEqual(now[1], textmask.RUNS)
            self.assertGreater(now[1], 1, 'side by side')
            self.assertEqual(now[0], 0)
            self.assertEqual(len([f for f in os.listdir(d) if f.startswith('.textmask.lock')]), textmask.RUNS)


class Threads(unittest.TestCase):
    def test_a_process_doesnt_take_every_core(self):
        self.assertLessEqual(cv2.getNumThreads(), 4)


if __name__ == '__main__':
    unittest.main()
