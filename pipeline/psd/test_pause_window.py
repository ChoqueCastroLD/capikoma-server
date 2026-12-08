#!/usr/bin/env python3
"""A long job lets the page's session go (capi.py Shared.pause) with its work unsaved: whatever comes in that window, on
a real Capishot session and real `page.py` processes, the job's work and the others' are in the PSD at the end, once.
The window is forced: the other client is already waiting when the job lets go. Needs the real CLI ($CAPISHOT_CLI, or
/data/tools/capishot-cli in the production image); test_capi.py has the same rules on a stand-in."""
import importlib.util, json, os, shutil, signal, socket, subprocess, sys, tempfile, time, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp(prefix='capikoma-window-')
CLI = os.environ.get('CAPISHOT_CLI') or '/data/tools/capishot-cli'
HERE_ENV = {'CAPIKOMA_ROOT': TMP, 'CAPISHOT_CLI': CLI}  # (only while these tests run: discover loads every test module first)
_was = {k: os.environ.get(k) for k in HERE_ENV}
os.environ.update(HERE_ENV)
_spec = importlib.util.spec_from_file_location('page', os.path.join(HERE, 'page.py'))
page = importlib.util.module_from_spec(_spec)
sys.argv = ['page.py']
_spec.loader.exec_module(page)
capi = page.capi


def _back():
    for k, v in _was.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


_back()

PROJECT, CH, PG = 'obra', 't01', 'p001'
PAGE = f'{PROJECT}/{CH}/{PG}'
ENV_KEYS = ('CAPIKOMA_CAPI_PORT', 'CAPIKOMA_CAPI_TOKEN', 'CAPIKOMA_CAPI_ROOT', 'CAPIKOMA_CAPI_DOC', 'CAPIKOMA_CAPI_STAMP', 'CAPIKOMA_CAPI_OPLOG')


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def text_op(name, words, x=20, y=20):
    return {'layer': f'lang_es/{name}', 'kind': 'create', 'data': {'type': 'text', 'text': words, 'x': x, 'y': y, 'size': 20}}


@unittest.skipUnless(os.access(CLI, os.X_OK) and capi.fcntl, 'needs the real capishot-cli')
class Window(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        os.environ.update(HERE_ENV)
        cls.addClassCleanup(_back)
        from PIL import Image
        cls.proj = os.path.join(TMP, PROJECT)
        os.makedirs(os.path.join(cls.proj, 'raw', CH), exist_ok=True)
        with open(os.path.join(cls.proj, 'rules.yaml'), 'w') as f:
            f.write('obra:\n  titulo: "Ventana"\n  idioma_base: es\n  idiomas: [es, en, pt]\n')
        Image.fromarray(np.full((400, 300, 3), 200, 'uint8')).save(os.path.join(cls.proj, 'raw', CH, f'{PG}.png'))
        r = subprocess.run([sys.executable, os.path.join(HERE, 'page.py'), 'init', PROJECT, CH, PG], env=cls.clean_env(), capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr
        cls.seed = cls.psd() + '.seed'
        shutil.copy2(cls.psd(), cls.seed)

    @classmethod
    def psd(cls):
        return page.psd_path(PROJECT, CH, PG)

    @staticmethod
    def clean_env():
        return {k: v for k, v in os.environ.items() if k not in ENV_KEYS}

    def setUp(self):
        shutil.copy2(self.seed, self.psd())
        self.dir = tempfile.mkdtemp(dir=TMP)
        self.cli = None
        self.start_session()
        self.addCleanup(self.finish)

    def finish(self):
        if self.cli:
            self.cli.kill(); self.cli.wait()
        for k in ENV_KEYS:
            os.environ.pop(k, None)
        capi.Shared.in_use = False
        capi.REPLAY = False

    def start_session(self):
        """As capisess.rs: a session with a port and a token file, the stamp file gone."""
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            self.port = s.getsockname()[1]
        token, self.stamp = os.path.join(self.dir, 'token'), os.path.join(self.dir, 'stamp')
        self.oplog = os.path.join(self.dir, 'ops.jsonl')
        for f in (token, self.stamp):
            if os.path.exists(f):
                os.unlink(f)
        self.cli = subprocess.Popen([CLI, 'serve', '--port', str(self.port), '--control-token-file', token, '--automation-read-root', self.proj,
                                     '--automation-write-root', self.proj, '--idle-timeout', '0', '--server-idle-timeout', '0'],
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(200):
            try:
                if os.path.exists(token):
                    socket.create_connection(('127.0.0.1', self.port), timeout=1).close()
                    break
            except OSError:
                pass
            time.sleep(0.05)
        os.environ.update({'CAPIKOMA_CAPI_PORT': str(self.port), 'CAPIKOMA_CAPI_TOKEN': token, 'CAPIKOMA_CAPI_ROOT': self.proj, 'CAPIKOMA_CAPI_DOC': self.psd(),
                           'CAPIKOMA_CAPI_STAMP': self.stamp, 'CAPIKOMA_CAPI_OPLOG': self.oplog})

    # ---- the clients

    def job(self, name='hecho_por_el_trabajo'):
        """A long job's start: the page open, its work in it unsaved."""
        c = capi.Capi(self.proj)
        c.start()
        self.assertTrue(c.shared, 'the page session')
        page.open_psd(c, self.psd())
        page.apply_live(c, text_op(name, 'TRABAJO'))
        return c

    def proc(self, *args, stdin=None):
        return subprocess.Popen([sys.executable, os.path.join(HERE, 'page.py'), *args, PROJECT, CH, PG], env=dict(os.environ, PYTHONIOENCODING='utf-8'),
                                stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def live(self, *ops, ids=(1,)):
        p = self.proc('live', stdin=True)
        p.stdin.write(json.dumps({'runs': [{'by': 'ana', 'ops': list(ops), 'ids': list(ids)}]}) + '\n')
        p.stdin.close()
        p.stdin = None
        return p

    def edit(self, ops):
        f = os.path.join(self.dir, f'ops-{time.monotonic_ns()}.json')
        with open(f, 'w') as o:
            json.dump(ops, o)
        return subprocess.Popen([sys.executable, os.path.join(HERE, 'page.py'), 'edit', PROJECT, CH, PG, f], env=dict(os.environ, PYTHONIOENCODING='utf-8'),
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def wait_wanted(self, c, others, may_end=False):
        for _ in range(600):
            if c.shared.waiting():
                return True
            if may_end and all(p.poll() is not None for p in others):
                return False
            if all(p.poll() is not None for p in others):
                self.fail('no one came: ' + ' | '.join((p.communicate()[1] or '')[-300:] for p in others))
            time.sleep(0.02)
        self.fail('nobody waits for the session')

    def let_in(self, c, *others, may_end=False):
        """The job lets go with the others waiting, and takes the page back when they are done."""
        if not self.wait_wanted(c, others, may_end):
            return
        self.assertTrue(c.pause(), 'it let the session go')

    def ended(self, p):
        out, err = p.communicate(timeout=120)
        return p.returncode, out, err

    def job_end(self, c, name='fin_del_trabajo'):
        page.apply_live(c, text_op(name, 'FIN', y=60))
        page.save_page(c, PROJECT, CH, PG, 'agente', merged='fast')
        c.close()

    def in_psd(self):
        """The PSD as a new reader finds it: {language layer's name: (how many, [left, top])}."""
        env = {k: os.environ.pop(k) for k in ENV_KEYS if k in os.environ}
        try:
            with capi.Capi(self.proj) as r:
                r.call('doc.open', path=self.psd())
                kids = page.tree(r).get('lang_es', {}).get('children', [])
        finally:
            os.environ.update(env)
        out = {}
        for k in kids:
            n = out.setdefault(k['name'], [0, k.get('bounds')])
            n[0] += 1
        return out

    def assertAll(self, *names):
        got = self.in_psd()
        for n in names:
            self.assertEqual(got.get(n, [0])[0], 1, f'{n} once in the PSD: {sorted(got)}')
    def stamp_now(self):
        with open(self.stamp) as f:
            return json.load(f)

    def left_of(self, name):
        env = {k: os.environ.pop(k) for k in ENV_KEYS if k in os.environ}
        try:
            with capi.Capi(self.proj) as r:
                r.call('doc.open', path=self.psd())
                t = next(k for k in page.tree(r)['lang_es']['children'] if k['name'] == name)
                return round(r.run('type.info', layer=t['id'])['bounds'][0])
        finally:
            os.environ.update(env)

    # ---- what can come in the window

    def test_a_flush_in_the_window(self):
        """The one seen with the app on the page: a tool's texts told as ops, in the session, then the delayed write comes while the job has let go."""
        c = self.job()
        p = self.live(text_op('de_ana', 'ANA', y=100), {'layer': 'lang_es/hecho_por_el_trabajo', 'kind': 'text', 'data': {'text': 'TRABAJO 2'}},
                      {'layer': 'lang_es/hecho_por_el_trabajo', 'kind': 'props', 'data': {'visible': True}})
        self.let_in(c, p)
        self.assertEqual(self.ended(p)[0], 0)
        self.assertTrue(capi.oplog_read(self.oplog), 'her op unsaved, logged')
        page.apply_live(c, text_op('mas_trabajo', 'MAS', y=140))
        f = self.proc('flush')
        self.let_in(c, f)
        code, out, err = self.ended(f)
        self.assertEqual(code, 0, err)
        self.assertEqual((self.stamp_now() or {}).get('jobs'), [c.shared.mark()], 'the job still named')
        self.job_end(c)
        self.assertAll('hecho_por_el_trabajo', 'de_ana', 'mas_trabajo', 'fin_del_trabajo')

    def test_a_live_batch_that_fails_in_the_window(self):
        c = self.job()
        bad = {'layer': 'lang_es/de_ana', 'kind': 'props', 'data': {'blend': 'no es un modo'}}
        p = self.live(text_op('de_ana', 'ANA', y=100), bad, text_op('de_ana_2', 'ANA 2', y=140))
        self.let_in(c, p)
        self.ended(p)
        self.job_end(c)
        self.assertAll('hecho_por_el_trabajo', 'fin_del_trabajo', 'de_ana', 'de_ana_2')

    def test_a_job_that_saves_and_changes_after_in_the_window(self):
        """A clean_zone's kind of job: it saves at once, and its views or a later step change the document after."""
        c = self.job()
        e = self.edit([{'op': 'add_text', 'lang': 'es', 'box': [20, 200, 120, 260], 'text': 'OTRO', 'free': True}])
        self.let_in(c, e)
        code, out, err = self.ended(e)
        self.assertEqual(code, 0, out + err)
        self.job_end(c)
        self.assertAll('hecho_por_el_trabajo', 'fin_del_trabajo')

    def test_an_edit_that_fails_in_the_window(self):
        c = self.job()
        e = self.edit([{'op': 'text', 'group': 'lang_es', 'name': 'hecho_por_el_trabajo', 'text': 'CAMBIADO'}, {'op': 'text', 'group': 'lang_es', 'name': 'no_existe', 'text': 'x'}])
        self.let_in(c, e)
        self.ended(e)
        self.job_end(c)
        self.assertAll('hecho_por_el_trabajo', 'fin_del_trabajo')

    def test_a_render_in_the_window(self):
        c = self.job()
        r = self.proc('render')
        self.let_in(c, r)
        self.assertEqual(self.ended(r)[0], 0)
        self.job_end(c)
        self.assertAll('hecho_por_el_trabajo', 'fin_del_trabajo')

    def test_a_second_long_job_that_ends_in_the_window(self):
        """Two agents: the second lets go too, then ends while the first is still let go."""
        c = self.job()
        code = (f"import sys; sys.argv=['page.py']\nimport importlib.util as u\ns=u.spec_from_file_location('page',{os.path.join(HERE, 'page.py')!r}); page=u.module_from_spec(s); s.loader.exec_module(page)\n"
                f"capi=page.capi\nc=capi.Capi({self.proj!r}); c.start()\npage.open_psd(c,{self.psd()!r})\npage.apply_live(c,{text_op('del_segundo', 'SEGUNDO', y=180)!r})\n"
                "import time\nend=time.time()+20\nwhile not c.shared.waiting() and time.time()<end: time.sleep(0.01)\nc.shared.pause(c._send, wait=0.0)\n"
                "page.save_page(c,'obra','t01','p001','otro',merged='fast')\nc.run('layer.new.layer')\nc.close()\n")
        p = subprocess.Popen([sys.executable, '-c', code], env=dict(os.environ), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.let_in(c, p)  # (it starts, lets go in turn: the first takes the page back)
        # (it ends with the first let go; on a busy machine it may have ended by now, with no need to ask again: one full run in three)
        self.let_in(c, p, may_end=True)
        code_, out, err = self.ended(p)
        self.assertEqual(code_, 0, err)
        self.job_end(c)
        self.assertAll('hecho_por_el_trabajo', 'del_segundo', 'fin_del_trabajo')

    def test_a_document_made_new_is_never_taken_for_the_jobs(self):
        """Silently: someone closed the job's document and opened the PSD again. The same path, none of its work."""
        c = self.job()
        sneak = (f"import json,socket\ns=socket.create_connection(('127.0.0.1',{self.port}));f=s.makefile('rw',newline='\\n')\n"
                 f"def call(m,**k):\n f.write(json.dumps({{'id':m,'method':m,'params':k}})+'\\n');f.flush();return json.loads(f.readline())\n"
                 f"call('auth',token=open({os.environ['CAPIKOMA_CAPI_TOKEN']!r}).read().strip());call('doc.close',index=0,force=True);call('doc.open',path={self.psd()!r})\n")
        orig_sleep, done = time.sleep, []

        def in_window(s):
            if not done:
                done.append(1)
                subprocess.run([sys.executable, '-c', sneak], check=True, timeout=30)
            orig_sleep(s)
        was_waiting = c.shared.waiting
        c.shared.waiting = lambda: not done
        time.sleep = in_window
        try:
            with self.assertRaises(capi.PageLost) as e:
                c.pause()
        finally:
            time.sleep = orig_sleep
            c.shared.waiting = was_waiting
        self.assertNotIn('session', str(e.exception), 'said in plain words')

    def test_a_save_takes_a_persons_move_before_the_flush_that_waited_runs(self):
        """A flush reads the op log only once it holds the page: what a save took meanwhile is not done a second time."""
        c = self.job()
        page.save_page(c, PROJECT, CH, PG, 'agente', merged='fast')
        start = self.left_of('hecho_por_el_trabajo')
        p = self.live({'layer': 'lang_es/hecho_por_el_trabajo', 'kind': 'props', 'data': {'dx': 40, 'dy': 0}})
        self.let_in(c, p)
        self.assertEqual(self.ended(p)[0], 0)
        f = self.proc('flush')  # (it read the log, then waits for the page)
        self.wait_wanted(c, [f])
        page.save_page(c, PROJECT, CH, PG, 'agente', merged='fast')  # (the job's save takes her move in; the log is empty)
        self.assertEqual(capi.oplog_read(self.oplog), [])
        c.close()
        self.assertEqual(self.ended(f)[0], 0)
        self.assertEqual(self.left_of('hecho_por_el_trabajo') - start, 40, 'moved 40, once')

    def test_capishot_dies_while_the_job_talks_to_it(self):
        c = self.job()
        self.cli.send_signal(signal.SIGKILL); self.cli.wait()
        with self.assertRaises(capi.PageLost):  # (past every `except Exception` of a tool)
            page.apply_live(c, text_op('otro', 'OTRO', y=60))
        c.close()
        self.assertFalse(capi.Shared.in_use, 'and its end leaves the page free')

    def test_the_session_dies_in_the_window_and_the_others_ops_come_back(self):
        c = self.job()
        p = self.live(text_op('de_ana', 'ANA', y=100))
        self.let_in(c, p)
        self.assertEqual(self.ended(p)[0], 0)
        was_waiting, orig_sleep, done = c.shared.waiting, time.sleep, []

        def in_window(s):
            if not done:
                done.append(1)
                self.cli.send_signal(signal.SIGKILL); self.cli.wait()
            orig_sleep(s)
        c.shared.waiting = lambda: not done
        time.sleep = in_window
        try:
            with self.assertRaises(capi.PageLost) as e:
                c.pause()
        finally:
            time.sleep = orig_sleep
            c.shared.waiting = was_waiting
        self.assertNotIn('session', str(e.exception), 'said in plain words')
        c.close()
        # (the server's next flush, its session new or none: her op from the log, once; the job's work is gone and it said so)
        self.start_session()
        f = self.proc('flush')
        self.assertEqual(self.ended(f)[0], 0)
        self.assertAll('de_ana')
        self.assertEqual(self.in_psd().get('hecho_por_el_trabajo', [0])[0], 0)
        self.assertEqual(capi.oplog_read(self.oplog), [])
        # (and the job again does the right thing)
        c = self.job()
        self.job_end(c)
        self.assertAll('de_ana', 'hecho_por_el_trabajo', 'fin_del_trabajo')


if __name__ == '__main__':
    unittest.main()
