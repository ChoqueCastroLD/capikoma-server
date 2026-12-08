"""capi.py: doc.inspect's answer kept until a request that may change the document."""
import json
import os
import unittest

import capi


class FakeSession:
    """A capishot-cli serve stand-in: answers each request line, counting doc.inspect."""

    def __init__(self):
        self.inspected, self.layers, self.last = 0, ['a'], None
        self.stdin, self.stdout = self, self

    def poll(self):
        return None

    def write(self, line):
        self.last = json.loads(line)

    def flush(self):
        pass

    def readline(self):
        m, res = self.last['method'], None
        if m == 'doc.inspect':
            self.inspected += 1
            res = {'layers': list(self.layers)}
        elif m == 'engine.execute' and self.last['params']['command'] == 'layer.new.layer':
            self.layers.append('b')
        return json.dumps({'id': self.last['id'], 'result': res}) + '\n'


class Inspect(unittest.TestCase):
    def test_kept_until_a_change(self):
        c = capi.Capi('/tmp')
        c.proc = FakeSession()
        self.assertEqual(c.inspect()['layers'], ['a'])
        c.run('type.info', layer=1)
        c.call('doc.save', path='/tmp/x.ppm')
        got = c.inspect()
        self.assertEqual(c.proc.inspected, 1)
        got['layers'].append('mine')
        self.assertEqual(c.inspect()['layers'], ['a'], 'a copy each time')
        c.run('layer.new.layer')
        self.assertEqual(c.inspect()['layers'], ['a', 'b'])
        self.assertEqual(c.proc.inspected, 2)

    def test_changes_count_what_may_change_the_document(self):
        c = capi.Capi('/tmp')
        c.proc = FakeSession()
        c.inspect(); c.run('type.info', layer=1); c.call('doc.save', path='/tmp/x.ppm')
        self.assertEqual(c.changes, 0)
        c.run('layer.setProps', layer=1, visible=False)
        self.assertEqual(c.changes, 1)


class FakeServer(FakeSession):
    """The page's kept session (capi.Shared) stand-in: its open documents, each with a path and whether it changed."""

    def __init__(self, docs=()):
        super().__init__()
        self.docs, self.log = [dict(d) for d in docs], []

    def readline(self):
        m, p, res = self.last['method'], self.last['params'], None
        self.log.append(m if m != 'engine.execute' else p['command'])
        if m == 'session.list':
            res = {'documents': [dict(d, index=i) for i, d in enumerate(self.docs)]}
        elif m == 'doc.open':
            self.docs.append({'path': p['path'], 'dirty': False})
        elif m == 'doc.close':
            self.docs.pop(p['index'])
        elif m == 'doc.save' and p['path'].endswith('.psd'):
            self.docs[-1].update(path=p['path'], dirty=False)
        elif m == 'engine.execute' and p['command'] == 'layer.setProps':
            self.docs[-1]['dirty'] = True
            self.docs[-1]['revision'] = self.docs[-1].get('revision', 0) + 1
        return json.dumps({'id': self.last['id'], 'result': res}) + '\n'


class SharedSession(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.dir = tempfile.mkdtemp()
        self.psd = os.path.join(self.dir, 'p001.psd')
        with open(self.psd, 'wb') as f:
            f.write(b'8BPS saved by the last job')

    def client(self, server):
        sh = capi.Shared(1, '', self.psd, os.path.join(self.dir, 'stamp'), os.path.join(self.dir, 'ops.jsonl'))
        sh.sock, sh.stdin, sh.stdout = type('Sock', (), {'close': lambda self: None, 'setsockopt': lambda self, *a: None})(), server, server
        sh.fresh = lambda: None
        c = capi.Capi(self.dir)
        c.shared = c.proc = sh
        return c, sh

    def job(self, server, edit=True, save=True):
        c, sh = self.client(server)
        c.call('doc.open', path=self.psd)
        if edit:
            c.run('layer.setProps', layer=1, visible=False)
        if save:
            c.call('doc.save', path=self.psd)
        sh.close(c._send)
        return c

    def test_the_next_job_finds_the_psd_open(self):
        s = FakeServer()
        self.assertFalse(self.job(s).reused, 'the first job opens it')
        s.log.clear()
        self.assertTrue(self.job(s).reused)
        self.assertNotIn('doc.open', s.log)
        self.assertEqual(len(s.docs), 1)

    def test_a_failed_job_leaves_nothing_behind(self):
        s = FakeServer()
        self.job(s, save=False)  # changed and never saved: it fails
        self.assertEqual(s.docs, [], 'its document with the changes is closed')
        self.assertFalse(self.job(s).reused, 'the next job reads the PSD again')

    def test_a_psd_written_from_outside_is_read_again(self):
        s = FakeServer()
        self.job(s)
        with open(self.psd, 'wb') as f:
            f.write(b'8BPS a restore wrote this one')
        c = self.job(s)
        self.assertFalse(c.reused)
        self.assertEqual(len(s.docs), 1)

    def test_a_job_that_saved_and_then_rendered_its_views_leaves_the_psd_open(self):
        s = FakeServer()
        c, sh = self.client(s)
        c.call('doc.open', path=self.psd)
        c.run('layer.setProps', layer=1, visible=False)
        c.call('doc.save', path=self.psd)
        n = c.changes
        c.run('layer.setProps', layer=1, visible=True)  # (a view rendered: page.py render_view counts no change)
        c.changes = n
        c.close()
        self.assertEqual(len(s.docs), 1, 'kept: dirty only for the views it rendered after its save')
        self.assertTrue(self.job(s, edit=False, save=False).reused, 'the next job (or a long job let go meanwhile) finds it')
        c, sh = self.client(s)
        c.call('doc.open', path=self.psd)
        c.call('doc.save', path=self.psd)
        c.run('layer.setProps', layer=1, visible=False)  # (a change after the save, never written)
        c.close()
        self.assertEqual(s.docs, [], 'a change past its save: the document goes')

    def test_a_job_that_starts_with_another_document_gets_a_new_session(self):
        s = FakeServer()
        self.job(s)
        c, sh = self.client(s)
        c.call('doc.open', path=os.path.join(self.dir, 'raw.png'))
        self.assertEqual([d['path'] for d in s.docs], [os.path.join(self.dir, 'raw.png')], 'index 0 is its own first document')
        sh.close(c._send)

    def test_documents_a_job_opened_for_itself_go_at_its_end(self):
        s = FakeServer()
        c, sh = self.client(s)
        c.call('doc.open', path=self.psd); c.call('doc.open', path=os.path.join(self.dir, 'kit.psd'))
        sh.close(c._send)
        self.assertEqual([d['path'] for d in s.docs], [self.psd])

    @unittest.skipIf(capi.fcntl is None, 'no flock here')
    def test_the_page_session_has_one_client_at_a_time(self):
        import threading
        stamp = os.path.join(self.dir, 'stamp')
        a, b = capi.Shared(1, '', self.psd, stamp), capi.Shared(1, '', self.psd, stamp)
        a.hold()
        got = threading.Event()
        t = threading.Thread(target=lambda: (b.hold(), got.set()))
        t.start()
        self.assertFalse(got.wait(0.2), 'the second waits while the first is on the document')
        a.release()
        self.assertTrue(got.wait(2), 'and takes it once the first is done')
        b.release(); t.join()

    def test_a_client_that_could_not_connect_leaves_the_session_free(self):
        stamp = os.path.join(self.dir, 'stamp')
        a = capi.Shared(1, '', self.psd, stamp)
        a._connect = lambda: (_ for _ in ()).throw(OSError('refused'))
        with self.assertRaises(OSError):
            a.connect()
        self.assertIsNone(a.held)

    def test_only_the_first_capi_of_a_process_shares(self):
        env = {'CAPIKOMA_CAPI_PORT': '1', 'CAPIKOMA_CAPI_ROOT': self.dir, 'CAPIKOMA_CAPI_DOC': self.psd}
        old = dict(os.environ)
        try:
            os.environ.update(env)
            self.assertIsNotNone(capi.Shared.from_env(self.dir))
            self.assertIsNone(capi.Shared.from_env('/elsewhere'), 'another root: its own session')
            capi.Shared.in_use = True
            self.assertIsNone(capi.Shared.from_env(self.dir), 'a Capi inside another one')
        finally:
            capi.Shared.in_use = False
            os.environ.clear(); os.environ.update(old)


class Paused(SharedSession):
    """A long job lets the page's session go between its steps when someone waits: the one waiting takes the document
    with the job's unsaved changes as it is, and the job goes on from what that one left."""

    @unittest.skipIf(capi.fcntl is None, 'no flock here')
    def test_a_waiting_edit_goes_in_between_two_steps_of_a_long_job(self):
        import threading
        s = FakeServer()
        self.job(s)
        a, sha = self.client(s)
        sha.hold()
        a.call('doc.open', path=self.psd)
        a.run('layer.setProps', layer=1, visible=False)  # (its first step, unsaved)
        self.assertFalse(a.pause(), 'nobody waits: it keeps the session')
        b, shb = self.client(s)
        shb.connect = shb.hold  # (no socket here)
        done = threading.Event()

        def edit():
            shb.connect()
            b.call('doc.open', path=self.psd)
            b.run('layer.setProps', layer=2, visible=False)
            b.defer_save({'page': 'o/c/p001', 'ops': [{'op': 'visible'}], 'by': 'ana', 'tags': ['lang_es']})
            shb.close(b._send)
            done.set()
        t = threading.Thread(target=edit)
        t.start()
        for _ in range(100):
            if sha.waiting():
                break
            import time; time.sleep(0.02)
        sock = sha.sock
        sha._connect = lambda: setattr(sha, 'sock', sock)
        self.assertTrue(a.pause(), 'someone waits: it lets the session go')
        self.assertTrue(done.is_set(), 'the edit ran meanwhile')
        t.join()
        self.assertTrue(b.reused, "it took the job's document as it was, not a new one")
        self.assertEqual(len(s.docs), 1)
        self.assertEqual(s.docs[0]['revision'], 3, 'its change on top of the job\'s (the first job saved one)')
        self.assertEqual(s.log[-1], 'doc.select', 'the job takes its document back')
        self.assertEqual((sha.stamp() or {}).get('jobs'), [sha.mark()], "the job's mark stays while it runs")
        sha.close(a._send)
        self.assertNotIn('jobs', sha.stamp(), 'and goes with its end')

    def test_a_dead_jobs_mark_never_keeps_its_changes(self):
        s = FakeServer([{'path': self.psd, 'dirty': True, 'revision': 3}])
        c, sh = self.client(s)
        sh._stamp({'disk': capi.file_stamp(self.psd), 'rev': 3, 'jobs': [f'{2 ** 22 + 12345}.1']})
        c.call('doc.open', path=self.psd)
        self.assertFalse(c.reused, 'the job that left them is gone: a new document')

    def test_a_job_killed_while_let_go_takes_its_half_work_away_and_the_log_comes_back(self):
        s = FakeServer([{'path': self.psd, 'dirty': True, 'revision': 3}])
        c, sh = self.client(s)
        capi.oplog_append(sh.oplog, {'page': 'o/c/p001', 'ops': [], 'by': 'ana', 'tags': []})
        sh._stamp({'disk': capi.file_stamp(self.psd), 'rev': 3, 'jobs': [f'{2 ** 22 + 12345}.1']})
        self.assertIsNone(sh.reusable(s.docs), 'at the revision the log names, but with the dead job in it too')
        try:
            capi.REPLAY = True
            c.call('doc.open', path=self.psd)
            self.assertEqual(len(s.docs), 1)
            self.assertFalse(s.docs[0]['dirty'], 'the PSD read again; the flush does the log')
        finally:
            capi.REPLAY = False
            capi.Shared.in_use = False


    def paused_job(self, s):
        """A long job let go, as pause leaves the stamp, its work unsaved in the document."""
        a, sha = self.client(s)
        a.call('doc.open', path=self.psd)
        a.run('layer.setProps', layer=1, visible=False)
        sha._stamp({'disk': capi.file_stamp(self.psd), 'rev': s.docs[0]['revision'], 'jobs': [sha.mark()]})
        return a, sha

    def test_nobody_closes_the_document_of_a_job_that_let_go(self):
        s = FakeServer()
        self.job(s)
        for what in ('failed on top', 'saved, then changed it', 'another document first', 'its PSD touched', 'a save of a deferred one'):
            with self.subTest(what):
                a, sha = self.paused_job(s)
                docs = list(s.docs)
                b, shb = self.client(s)
                if what == 'another document first':
                    b.call('doc.open', path=os.path.join(self.dir, 'raw.png'))
                else:
                    if what == 'its PSD touched':
                        os.utime(self.psd, ns=(1, 1))
                    b.call('doc.open', path=self.psd)
                    self.assertTrue(b.reused, "the job's document, as it is")
                    b.run('layer.setProps', layer=2, visible=False)
                    if what == 'saved, then changed it':
                        b.call('doc.save', path=self.psd)
                        b.run('layer.setProps', layer=3, visible=False)
                    if what == 'a save of a deferred one':
                        b.defer_save({'page': 'o/c/p001', 'ops': [], 'by': 'ana', 'tags': []})
                        b.call('doc.save', path=self.psd)
                shb.close(b._send)
                self.assertEqual([d for d in s.docs if d['path'] == self.psd], [d for d in docs], 'still open')
                self.assertEqual(sha.stamp().get('jobs'), [sha.mark()], 'its mark kept')
                self.assertEqual(sha.stamp().get('rev'), s.docs[0].get('revision'), 'the revision as it was left')
                sha.close(a._send)
                self.assertNotIn('jobs', sha.stamp())
                s.docs = [d for d in s.docs if d['path'] == self.psd][:1]
                self.job(s)

    def test_two_long_jobs_each_keep_the_document_for_the_other(self):
        s = FakeServer()
        self.job(s)
        a, sha = self.paused_job(s)
        b, shb = self.client(s)
        b.call('doc.open', path=self.psd)
        self.assertTrue(b.reused)
        b.run('layer.setProps', layer=2, visible=False)
        shb._stamp({'disk': capi.file_stamp(self.psd), 'rev': s.docs[0]['revision'], 'jobs': [shb.mark()]})
        self.assertEqual(set(sha.stamp()['jobs']), {sha.mark(), shb.mark()})
        shb.close(b._send)
        self.assertEqual(len(s.docs), 1, 'the second ended, the first still has it')
        self.assertEqual(sha.stamp()['jobs'], [sha.mark()])

    def test_the_log_is_never_saved_over_with_a_document_without_it(self):
        s = FakeServer()
        self.job(s)
        c, sh = self.client(s)
        sh.write_stamp()
        capi.oplog_append(sh.oplog, {'page': 'o/c/p001', 'ops': [], 'by': 'ana', 'tags': []})
        with self.assertRaises(capi.CapiError, msg='not dirty, but it lacks what the log holds'):
            c.call('doc.open', path=self.psd)
        capi.Shared.in_use = False

    def test_another_document_at_the_same_path_is_not_the_jobs(self):
        s = FakeServer([{'path': self.psd, 'dirty': False, 'id': 7, 'revision': 1}])
        c, sh = self.client(s)
        sh.held = open(os.path.join(self.dir, 'l'), 'a')
        calls = iter([True])
        sh.waiting = lambda: next(calls, False)
        sh.hold = lambda: None
        sh._connect = lambda: s.docs.__setitem__(0, dict(s.docs[0], id=8))
        with self.assertRaises(capi.PageLost) as e:
            sh.pause(c._send)
        self.assertNotIn('session', str(e.exception))
        sh.release()

    def test_a_capishot_gone_is_said_and_the_end_of_the_job_stays_clean(self):
        s = FakeServer([{'path': self.psd, 'dirty': False, 'id': 7, 'revision': 1}])
        c, sh = self.client(s)
        sh.held = open(os.path.join(self.dir, 'l'), 'a')
        calls = iter([True])
        sh.waiting = lambda: next(calls, False)
        sh.hold = lambda: None
        sh._connect = lambda: (_ for _ in ()).throw(ConnectionRefusedError())
        with self.assertRaises(capi.PageLost):
            sh.pause(c._send)
        sh.close(c._send)
        self.assertFalse(capi.Shared.in_use)
        self.assertIsNone(getattr(sh, 'held', None))


class Deferred(SharedSession):
    """Phase 2: an edit left unsaved in the session, logged; the next job takes it as it is."""

    def deferred_job(self, server):
        c, sh = self.client(server)
        c.call('doc.open', path=self.psd)
        c.run('layer.setProps', layer=1, visible=False)
        self.assertTrue(c.can_defer())
        c.defer_save({'page': 'o/c/p001', 'ops': [{'op': 'visible'}], 'by': 'ana', 'tags': ['lang_es'], 'burst': False})
        sh.close(c._send)
        return c

    def test_the_next_job_finds_the_unsaved_changes(self):
        s = FakeServer()
        self.job(s)
        self.deferred_job(s)
        self.assertTrue(s.docs[0]['dirty'], 'kept open with its changes')
        self.assertEqual(len(capi.oplog_read(os.path.join(self.dir, 'ops.jsonl'))), 1)
        s.log.clear()
        c = self.job(s, edit=False, save=False)
        self.assertTrue(c.reused)
        self.assertNotIn('doc.open', s.log)

    def test_a_save_through_the_session_empties_the_log(self):
        s = FakeServer()
        self.job(s)
        self.deferred_job(s)
        c = self.job(s)
        self.assertTrue(c.reused)
        self.assertEqual(capi.oplog_read(os.path.join(self.dir, 'ops.jsonl')), [])

    def test_a_job_that_failed_on_top_leaves_the_log_to_replay(self):
        s = FakeServer()
        self.job(s)
        self.deferred_job(s)
        self.job(s, save=False)  # changed it again and failed: the revision is not the logged one
        self.assertEqual(s.docs, [], 'its document goes')
        self.assertEqual(len(capi.oplog_read(os.path.join(self.dir, 'ops.jsonl'))), 1, 'the log stays')
        c, sh = self.client(s)
        with self.assertRaises(capi.CapiError, msg='an edit from the PSD would save over the logged changes'):
            c.call('doc.open', path=self.psd)
        try:
            capi.REPLAY = True
            c, sh = self.client(s)
            c.call('doc.open', path=self.psd)
            self.assertFalse(c.reused, 'the replay reads the PSD again')
        finally:
            capi.REPLAY = False
            capi.Shared.in_use = False

    def test_a_stamp_of_phase_1_still_reads(self):
        with open(os.path.join(self.dir, 'stamp'), 'w') as f:
            json.dump(capi.file_stamp(self.psd), f)
        s = FakeServer([{'path': self.psd, 'dirty': False}])
        self.assertTrue(self.job(s, edit=False, save=False).reused)

    def test_defers_only_with_the_page_session_and_its_log(self):
        c, sh = self.client(FakeServer())
        self.assertTrue(c.can_defer())
        sh.oplog = None
        self.assertFalse(c.can_defer(), 'no op log: nothing to replay after a crash, so it saves')
        self.assertFalse(capi.Capi(self.dir).can_defer(), 'its own Capishot always saves')

    def test_a_line_cut_by_a_crash_is_skipped(self):
        p = os.path.join(self.dir, 'ops.jsonl')
        capi.oplog_append(p, {'ops': [1]})
        with open(p, 'a') as f:
            f.write('{"ops": [2')
        self.assertEqual(capi.oplog_read(p), [{'ops': [1]}])


if __name__ == '__main__':
    unittest.main()
