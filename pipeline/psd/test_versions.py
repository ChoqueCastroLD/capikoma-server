#!/usr/bin/env python3
"""A page's versions as differences (versions.py, page.py `history_shrink`): python3 -m unittest test_versions"""
import importlib.util, os, random, shutil, sys, tempfile, unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix='capikoma-versions-')
os.environ['CAPIKOMA_ROOT'] = TMP
_spec = importlib.util.spec_from_file_location('page_v', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'page.py'))
page = importlib.util.module_from_spec(_spec)
sys.argv = ['page.py']
_spec.loader.exec_module(page)
page.ROOT = TMP
import versions

# (a real-sized page of the suite's seeds, when this machine has them: its PSD and two versions)
SEED = '/ruta/local notas del equipo'


def layers(rng, n=40, size=60_000):
    return [rng.randbytes(size) for _ in range(n)]


class Delta(unittest.TestCase):
    def test_a_version_comes_back_to_the_byte(self):
        rng = random.Random(1)
        ls = layers(rng)
        newer = b'8BPS' + b''.join(ls)
        # one layer redrawn, one gone, one longer: everything after it moves
        older = ls[:]
        older[3] = rng.randbytes(60_000)
        del older[10]
        older[20] = older[20] + rng.randbytes(777)
        older = b'8BPS' + b''.join(older)
        d = versions.encode(older, newer, 123)
        self.assertEqual(versions.decode(d, newer), older)
        self.assertLess(len(d), len(older) // 10, 'what changed, not the whole')
        self.assertEqual(versions.head(d)[0]['base'], 123)
        self.assertEqual(versions.decode(versions.encode(b'', newer, 1), newer), b'')
        self.assertEqual(versions.decode(versions.encode(b'abc', b'', 1), b''), b'abc')

    def test_a_wrong_base_or_a_broken_delta_is_an_error_never_other_bytes(self):
        rng = random.Random(2)
        a, b = rng.randbytes(200_000), rng.randbytes(200_000)
        d = versions.encode(a, a[:100_000] + b[:100_000], 1)
        with self.assertRaises(ValueError):
            versions.decode(d, b)
        with self.assertRaises(Exception):
            versions.decode(d[:-5], a[:100_000] + b[:100_000])


class Shrink(unittest.TestCase):
    P, CH, PG = 'obra', 'c1', 'p001'

    def setUp(self):
        shutil.rmtree(os.path.join(TMP, self.P), ignore_errors=True)
        self.psd = page.psd_path(self.P, self.CH, self.PG)
        os.makedirs(os.path.dirname(self.psd), exist_ok=True)
        self.d = page.history_dir(self.P, self.CH, self.PG)

    def save(self, b, at):
        with mock.patch('time.time', return_value=at):
            page.snapshot(self.P, self.CH, self.PG, 'ana')
        open(self.psd, 'wb').write(b)

    def test_the_newest_whole_the_others_as_differences_each_back_exactly(self):
        rng = random.Random(3)
        ls = layers(rng)
        saved = []
        for i in range(7):
            ls[i] = rng.randbytes(60_000 + i)
            b = b'8BPS' + b''.join(ls)
            if saved:
                self.save(b, 1000 + i)
            else:
                open(self.psd, 'wb').write(b)
            saved.append(b)
        files = sorted(os.listdir(self.d))
        self.assertEqual(len(files), page.HISTORY_KEEP)
        self.assertEqual([f.endswith('.delta') for f in files], [True] * 4 + [False], files)
        e = page.history_entries(self.P, self.CH, self.PG)
        self.assertEqual([x['ms'] for x in e], [1006000, 1005000, 1004000, 1003000, 1002000])
        # each version is the PSD the page had before that save
        for x, want in zip(e, reversed(saved[1:-1])):
            self.assertEqual(page.history_bytes(self.d, x['file']), want)
            p = page.history_file(self.P, self.CH, self.PG, x['file'])
            self.assertEqual(open(p, 'rb').read(), want)
        self.assertEqual(page.history_file(self.P, self.CH, self.PG, e[0]['file']), os.path.join(self.d, e[0]['file']), 'the newest: itself')
        whole = sum(len(b) for b in saved[1:-1])
        kept = sum(os.path.getsize(os.path.join(self.d, f)) for f in files)
        self.assertLess(kept, whole // 3)
        # a version made from its delta goes from the cache once it's no longer kept
        made = os.path.join(TMP, self.P, '.capikoma', 'cache', 'history', self.CH, self.PG)
        self.assertEqual(len(os.listdir(made)), 4)
        self.save(saved[-1] + b'x', 2000)
        self.assertEqual(len(os.listdir(made)), 3)

    def test_a_folder_of_whole_versions_from_before_shrinks_on_the_next_save(self):
        rng = random.Random(4)
        ls = layers(rng)
        old = []
        for i in range(4):
            ls[i] = rng.randbytes(60_000)
            old.append(b'8BPS' + b''.join(ls))
            os.makedirs(self.d, exist_ok=True)
            open(os.path.join(self.d, f'psd@{100 + i}@human@clean.psd'), 'wb').write(old[-1])
        open(self.psd, 'wb').write(old[-1] + b'now')
        self.save(b'next', 5000)
        self.assertEqual(sum(f.endswith('.delta') for f in os.listdir(self.d)), 4)
        for i, b in enumerate(old):
            self.assertEqual(page.history_bytes(self.d, f'psd@{100 + i}@human@clean.psd'), b)

    def test_restoring_a_version_kept_as_a_delta_gives_the_page_that_psd(self):
        rng = random.Random(5)
        ls = layers(rng)
        saved = []
        for i in range(4):
            ls[i] = rng.randbytes(60_000)
            b = b'8BPS' + b''.join(ls)
            if saved:
                self.save(b, 1000 + i)
            else:
                open(self.psd, 'wb').write(b)
            saved.append(b)
        e = page.history_entries(self.P, self.CH, self.PG)
        oldest = e[-1]
        self.assertTrue(os.path.exists(os.path.join(self.d, oldest['file'] + versions.SUFFIX)), 'kept as a delta')
        raw = os.path.join(TMP, self.P, 'raw', self.CH, self.PG + '.png')
        os.makedirs(os.path.dirname(raw), exist_ok=True)
        open(raw, 'wb').write(b'')
        with mock.patch.object(page, 'Capi'), mock.patch.object(page, 'write_cache'), mock.patch.object(page, 'cmd_render'):
            page.cmd_restore(self.P, self.CH, self.PG, oldest['file'])
        self.assertEqual(open(self.psd, 'rb').read(), saved[0])
        # (the page before the restore is the newest version now, whole; the one before it a delta, the same bytes)
        e = page.history_entries(self.P, self.CH, self.PG)
        self.assertEqual(page.history_bytes(self.d, e[0]['file']), saved[-1])
        self.assertTrue(os.path.exists(os.path.join(self.d, e[0]['file'])))
        self.assertEqual(page.history_bytes(self.d, e[1]['file']), saved[-2])

    @unittest.skipUnless(os.path.isdir(os.path.join(SEED, '.capikoma', 'history')), 'the suite seeds are not on this machine')
    def test_bytes_on_a_seed_page(self):
        h = os.path.join(SEED, '.capikoma', 'history', 't01', 'p001')
        os.makedirs(self.d, exist_ok=True)
        for f in os.listdir(h):
            shutil.copy(os.path.join(h, f), self.d)
        shutil.copy(os.path.join(SEED, 'pages', 't01', 'p001.psd'), self.psd)
        before = {f: open(os.path.join(self.d, f), 'rb').read() for f in os.listdir(self.d) if f.startswith('psd@')}
        whole = sum(map(len, before.values())) + os.path.getsize(self.psd)
        self.save(open(self.psd, 'rb').read(), 1794000000)
        kept = sum(os.path.getsize(os.path.join(self.d, f)) for f in os.listdir(self.d) if f.startswith('psd@'))
        whole += os.path.getsize(self.psd)
        for f, b in before.items():
            self.assertEqual(page.history_bytes(self.d, f), b)
        print(f'\nseed qsbr t01/p001: 3 versions whole {whole - os.path.getsize(self.psd)} bytes, as differences {kept} bytes', file=sys.stderr)
        self.assertLess(kept, (whole - os.path.getsize(self.psd)) // 2)


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()


class Chunked(unittest.TestCase):
    def test_cuts_in_blocks_are_the_cuts_of_the_whole(self):
        # (memory: the backlog's shrink took 5.5 GB hashing whole PSDs at once)
        import numpy as np
        b = np.random.default_rng(3).integers(0, 256, 300_000, dtype=np.uint8).tobytes()
        whole = versions.cuts(b)
        old = versions.CHUNK
        try:
            versions.CHUNK = 10_007
            self.assertEqual(versions.cuts(b), whole)
        finally:
            versions.CHUNK = old
