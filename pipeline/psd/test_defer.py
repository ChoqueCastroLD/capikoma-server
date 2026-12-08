import json
#!/usr/bin/env python3
"""page.py's edits left unsaved in the page's session (docs/realtime.md, phase 2): which may, the views' time, the
flush that writes or replays them. No Capishot."""
import importlib.util, json, os, shutil, sys, tempfile, unittest

TMP = tempfile.mkdtemp(prefix='capikoma-test-')
os.environ['CAPIKOMA_ROOT'] = TMP
_spec = importlib.util.spec_from_file_location('page', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'page.py'))
page = importlib.util.module_from_spec(_spec)
sys.argv = ['page.py']
_spec.loader.exec_module(page)
import capi


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


class Session:
    def __init__(self, defer):
        self.defer = defer

    def can_defer(self):
        return self.defer


class Deferrable(unittest.TestCase):
    def test_only_ops_that_redo_the_same(self):
        c = Session(True)
        self.assertTrue(page.deferrable(c, [{'op': 'text', 'text': 'Hola'}, {'op': 'merge_kit', 'path': 'k.psd'}]))
        self.assertFalse(page.deferrable(c, [{'op': 'text'}, {'op': 'retype'}]), 'an AI op is saved at once')
        self.assertFalse(page.deferrable(c, [{'op': 'clean', 'shapes': []}]))
        self.assertFalse(page.deferrable(c, []))
        self.assertFalse(page.deferrable(Session(False), [{'op': 'text'}]), 'no page session: saved at once')
        try:
            capi.REPLAY = True
            self.assertFalse(page.deferrable(c, [{'op': 'text'}]), 'a replay saves')
        finally:
            capi.REPLAY = False


class TouchViews(unittest.TestCase):
    def test_the_view_and_its_previews_get_the_time(self):
        root = os.environ.get('CAPIKOMA_ROOT')
        os.environ['CAPIKOMA_ROOT'] = page.ROOT  # (another test module may have set its own)
        self.addCleanup(os.environ.__setitem__, 'CAPIKOMA_ROOT', root)
        out = page.render_path('obra', 'es', 'c001', 'p001'); page.makedirs_for(out)
        with open(out, 'wb') as f:
            f.write(b'png')
        old = os.stat(out).st_mtime_ns // 1_000_000
        prev = os.path.join(page.ROOT, '.capikoma', 'cache', 'obra', 'c001', 'p001'); os.makedirs(prev, exist_ok=True)
        with open(os.path.join(prev, f'es-900-{old}.jpg'), 'wb') as f:
            f.write(b'jpg')
        ns = (old + 5000) * 1_000_000
        page.touch_views('obra', 'c001', 'p001', ['es', 'en'], ns)
        self.assertEqual(os.stat(out).st_mtime_ns, ns)
        self.assertEqual(os.listdir(prev), [f'es-900-{old + 5000}.jpg'])
        self.assertEqual(page.newest_view_ns('obra', 'c001', 'p001'), ns)


class RenderCountsNoChange(unittest.TestCase):
    def test_views_rendered_from_a_jobs_session_leave_its_change_count(self):
        root = os.environ.get('CAPIKOMA_ROOT')
        os.environ['CAPIKOMA_ROOT'] = page.ROOT
        self.addCleanup(os.environ.__setitem__, 'CAPIKOMA_ROOT', root)
        psd = page.psd_path('obra', 'c001', 'p002'); page.makedirs_for(psd)
        with open(psd, 'wb') as f:
            f.write(b'8BPS')

        class C:
            shared, changes = None, 7

            def call(self, method, **p):
                if method == 'doc.save':
                    open(p['path'], 'wb').write(b'png')
                else:
                    self.changes += 1

            def run(self, cmd, **p):
                self.changes += 1
        tree = page.tree
        page.tree = lambda c: {'lang_es': {'id': 3, 'children': []}}
        self.addCleanup(setattr, page, 'tree', tree)
        c = C()
        page.cmd_render('obra', 'c001', 'p002', views=['es'], log=lambda *a: None, only=True, c=c)
        self.assertEqual(c.changes, 7, 'a job that saved and then rendered keeps its document as the PSD (capi.py close)')

    def test_a_text_over_what_waits_for_lama_stays_in_the_picture(self):
        # (the app shows it over the raw's letters and the agent API marks its spot «Esperando limpieza»: the views hide nothing)
        root = os.environ.get('CAPIKOMA_ROOT')
        os.environ['CAPIKOMA_ROOT'] = page.ROOT
        self.addCleanup(os.environ.__setitem__, 'CAPIKOMA_ROOT', root)
        psd = page.psd_path('obra', 'c001', 'p003'); page.makedirs_for(psd)
        open(psd, 'wb').write(b'8BPS')
        pend = page.pending_path('obra', 'c001', 'p003'); page.makedirs_for(pend)
        json.dump([{'name': 'fragment_7_1', 'n': 7}, {'name': 'fragment_9_1'}], open(pend, 'w'))
        seen = []

        class C:
            shared, changes = None, 0

            def call(self, method, **p):
                if method == 'doc.save':
                    seen.append('save')
                    open(p['path'], 'wb').write(b'png')

            def run(self, cmd, **p):
                if p.get('layer') in (10, 11, 12):
                    seen.append((p['layer'], p['visible']))
        tree = page.tree
        kids = [{'id': 10, 'name': 'fragment_7_1', 'visible': True}, {'id': 11, 'name': 'fragment_8_1', 'visible': True}, {'id': 12, 'name': 'fragment_9_2', 'visible': True}]
        page.tree = lambda c: {'lang_es': {'id': 3, 'children': kids}}
        self.addCleanup(setattr, page, 'tree', tree)
        page.cmd_render('obra', 'c001', 'p003', views=['es'], log=lambda *a: None, only=True, c=C())
        self.assertIn('save', seen)
        self.assertEqual([x for x in seen if x != 'save'], [], 'no text hidden for the picture')


class Flush(unittest.TestCase):
    def setUp(self):
        self.log = os.path.join(page.ROOT, 'ops.jsonl')
        os.environ['CAPIKOMA_CAPI_OPLOG'] = self.log
        self.capi, self.edit = page.Capi, page.cmd_edit

    def tearDown(self):
        page.Capi, page.cmd_edit = self.capi, self.edit
        capi.REPLAY = False
        capi.oplog_clear(self.log)
        os.environ.pop('CAPIKOMA_CAPI_OPLOG', None)

    def test_nothing_logged_nothing_done(self):
        said = []
        page.cmd_flush('obra', 'c001', 'p001', log=said.append)
        self.assertEqual(said, ['nothing unsaved'])

    def test_lost_changes_are_done_again_from_the_psd(self):
        capi.oplog_append(self.log, {'ops': [{'op': 'text', 'name': 'a'}], 'by': 'ana'})
        capi.oplog_append(self.log, {'ops': [{'op': 'delete', 'name': 'b'}], 'by': 'luis'})

        class Lost:
            reused, shared = False, None

            def __init__(self, root):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

            def call(self, *a, **k):
                pass
        page.Capi = Lost
        got = []
        page.cmd_edit = lambda project, ch, pg, ops, by: got.append((ops, by, capi.REPLAY))
        page.cmd_flush('obra', 'c001', 'p001', log=lambda *a: None)
        self.assertEqual(got, [([{'op': 'text', 'name': 'a'}, {'op': 'delete', 'name': 'b'}], 'luis', True)], 'one edit, saved')
        self.assertEqual(capi.oplog_read(self.log), [])


if __name__ == '__main__':
    unittest.main()
