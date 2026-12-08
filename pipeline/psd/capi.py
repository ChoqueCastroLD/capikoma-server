"""Client for one headless Capishot session (`capishot-cli serve`, JSON lines on stdio).

Every edit of a page PSD goes through here: the session keeps the document and the AI models
loaded between commands, so building or editing a page costs one start-up.

    with Capi(root) as c:
        c.call('doc.open', path='page.psd')
        c.run('layer.new.group', name='clean')
        c.call('doc.save')

Environment: CAPISHOT_CLI (the binary), PHOTOCRAFT_AI_MODELS / CAPISHOT_LAMA_WEIGHTS (local
model weights), CAPISHOT_FONTS (folders searched for fonts by family name).

A job of the server (src/capisess.rs) gets the page's session, kept open between jobs: CAPIKOMA_CAPI_PORT and
CAPIKOMA_CAPI_TOKEN (its token file), CAPIKOMA_CAPI_ROOT (the folder it may read and write), CAPIKOMA_CAPI_DOC (the page
PSD) and CAPIKOMA_CAPI_STAMP (a file saying what the PSD on disk was when the session last opened or saved it). The
first Capi of the process on that root uses it (see Shared); any other one starts its own, as before.

The session is the page's truth (docs/realtime.md, phase 2): an edit of the few ops that
replay the same (DEFER_OPS in page.py) leaves its changes unsaved in the session and appends them to the page's op
log (CAPIKOMA_CAPI_OPLOG, JSON lines); the server writes the PSD once the page is quiet (`page.py flush`). A save of
the page PSD through the session empties the log; a crash, or a job that failed on top, replays it from the PSD.
"""
import json, os, socket, subprocess, threading

try:
    import fcntl
except ImportError:  # (Windows: one job at a time there, the server's own lock is enough)
    fcntl = None


class CapiError(RuntimeError):
    pass


class PageLost(BaseException):
    """A job can't go on: the page's Capishot died under it, and its unsaved work with it. Not an Exception: no step of
    a tool that skips what it can't do goes on without its work. page.py main says it as it is, the words a person
    reads in the job's row."""


# (a row of the Agente tab shows two lines of about 50 letters: the way out has to fit)
LOST_WORDS = 'Se cerró el programa que tenía la página y se perdió lo no guardado. Puedes lanzarlo de nuevo.'


REPLAY = False  # `page.py flush`: this process replays the op log (it may open the PSD under it, never defers)


def oplog_read(path):
    """The op log's entries ({page, ops, by, tags, burst}), oldest first ([] without one)."""
    out = []
    try:
        with open(path, encoding='utf-8') as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass  # (a line a crash cut short: its job never ended)
    except (OSError, TypeError):
        pass
    return out


def oplog_append(path, entry):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        f.flush(); os.fsync(f.fileno())


def oplog_clear(path):
    if path:
        try:
            os.unlink(path)
        except OSError:
            pass


def file_stamp(path):
    """What says the file is the one the session saved: size and modification time (ns)."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return [st.st_size, st.st_mtime_ns]


def alive(pid):
    """Whether process `pid` still runs (a job's mark: `<pid>.<its client>`)."""
    try:
        pid = int(str(pid).split('.')[0])
    except (ValueError, TypeError):
        return False
    if os.name == 'nt':  # (os.kill there stops the process: asked to Windows instead)
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class Shared:
    """The page's session kept open by the server, over 127.0.0.1. A job finds the page PSD open as the last job saved
    it: its first request, `doc.open` of that PSD, selects it instead of reading the file again (~200 ms and the
    document's layer ids). Anything else first makes the session as new (every document closed): a document with
    changes nobody saved (a job that failed) or a PSD written by someone else (the stamp differs) is never reused.
    Unsaved changes are reused only when they are exactly the ones the op log holds: the stamp names the session's
    revision at the end of the job that logged them (a job that failed after it changed it again).

    A long job that let the page go (pause) is named in the stamp (`jobs`, while its process lives): that document is
    its work, and no client closes it. Whoever comes takes it as it is, whatever it did to it stays in it, and the
    job's save writes it all (a client that failed leaves what it changed, against minutes of the job's work). Only
    Capishot itself dying can take it away: the job finds another document (its `id`) or none, and says so (PageLost).

    One client at a time on a page's session (docs/realtime.md, phase 7): a client holds the page's lock file from
    connect to close, so the processes of a page (two jobs of different steps, live ops, a flush) take turns on the
    document while what they do away from it (an AI call, image work) runs at once."""
    in_use = False  # one client per process: a Capi inside another one starts its own session
    passed_hold = None  # (a flush's replay: the page's lock kept from the client that found the log to the one that does it)

    def __init__(self, port, token_file, doc, stamp_file, oplog=None):
        self.port, self.token_file, self.doc, self.stamp_file = int(port), token_file, os.path.abspath(doc), stamp_file
        self.oplog = oplog or None
        self.sock = self.stdin = self.stdout = None
        self.first = True

    @classmethod
    def from_env(cls, root):
        e = os.environ
        if cls.in_use or not e.get('CAPIKOMA_CAPI_PORT') or os.path.abspath(e.get('CAPIKOMA_CAPI_ROOT') or '') != os.path.abspath(root):
            return None
        return cls(e['CAPIKOMA_CAPI_PORT'], e.get('CAPIKOMA_CAPI_TOKEN', ''), e.get('CAPIKOMA_CAPI_DOC', ''), e.get('CAPIKOMA_CAPI_STAMP', ''),
                   e.get('CAPIKOMA_CAPI_OPLOG'))

    def hold(self):
        """Waits for the page's session to be free and takes it (released by close). A client that has to wait says
        so (a `.want.<pid>` file beside the lock) for the long job on the session to let it go at its next step."""
        if fcntl is None or not self.stamp_file or getattr(self, 'held', None):
            return
        if Shared.passed_hold:
            self.held, Shared.passed_hold = Shared.passed_hold, None
            return
        self.held = open(self.stamp_file + '.lock', 'a')
        try:
            fcntl.flock(self.held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError:
            pass
        want = f'{self.stamp_file}.lock.want.{os.getpid()}.{threading.get_ident()}'
        open(want, 'a').close()
        try:
            fcntl.flock(self.held.fileno(), fcntl.LOCK_EX)
        finally:
            try:
                os.unlink(want)
            except OSError:
                pass

    def waiting(self):
        """Whether another process waits for the page's session (its want file, the process alive)."""
        if not self.stamp_file:
            return False
        d, base = os.path.split(self.stamp_file + '.lock.want.')
        mine = f'{os.getpid()}.{threading.get_ident()}'
        for f in os.listdir(d or '.'):
            if not f.startswith(base) or f[len(base):] == mine:
                continue
            if alive(f[len(base):]):
                return True
            try:
                os.unlink(os.path.join(d, f))  # (one a killed process left)
            except OSError:
                pass
        return False

    def mark(self):
        return f'{os.getpid()}.{id(self)}'

    def pause(self, call, wait=30.0):
        """Between two steps of a long job (page_auto): the session let go when another client waits for it (a
        tab's live ops, a translator's edit_text), taken back once they are done. The job's changes stay unsaved in
        the document, the job named in the stamp so the others take the document as it is instead of making the session
        as new (reusable); what they change goes on top. -> whether it let it go; PageLost when its document is gone."""
        if fcntl is None or not getattr(self, 'held', None) or not self.waiting():
            return False
        docs = (call('session.list') or {}).get('documents') or []
        mine = [d for d in docs if os.path.abspath(d.get('path') or '') == self.doc]
        if len(docs) != 1 or len(mine) != 1:
            return False  # (another document open: the next client would close it)
        old, doc_id = self.stamp() or {}, mine[0].get('id')
        self._stamp({'disk': old.get('disk', file_stamp(self.doc)), 'rev': mine[0].get('revision'), 'jobs': [self.mark()]})
        try:
            self.sock.close()
        except OSError:
            pass
        self.sock = None
        self.release()
        import time
        end = time.monotonic() + wait
        while self.waiting() and time.monotonic() < end:
            time.sleep(0.05)
        self.hold()
        try:
            self._connect()
            docs = (call('session.list') or {}).get('documents') or []
        except (OSError, ValueError, CapiError) as e:
            self.sock = None
            raise PageLost(LOST_WORDS) from e
        mine = [d for d in docs if os.path.abspath(d.get('path') or '') == self.doc and d.get('id') == doc_id]
        if len(mine) != 1:
            raise PageLost(LOST_WORDS)  # (the same PSD open again is not its document: none of its work is in it)
        call('doc.select', index=mine[0]['index'])
        return True

    def jobs(self):
        """The long jobs (their marks) that have let the page go and still run."""
        return [m for m in (self.stamp() or {}).get('jobs') or [] if alive(m)]

    def _stamp(self, s, drop=None):
        """The stamp written. No client's write forgets a long job that has let the page go (Shared's last paragraph)."""
        jobs = [m for m in dict.fromkeys(self.jobs() + (s.get('jobs') or [])) if m != drop]
        s = {k: v for k, v in s.items() if k != 'jobs'}
        tmp = self.stamp_file + '.tmp'
        with open(tmp, 'w') as f:
            json.dump({**s, **({'jobs': jobs} if jobs else {})}, f)
        os.replace(tmp, self.stamp_file)

    def release(self):
        f, self.held = getattr(self, 'held', None), None
        if f:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            f.close()

    def connect(self):
        self.hold()
        try:
            self._connect()
        except BaseException:
            self.release()
            raise

    def _connect(self):
        self.sock = socket.create_connection(('127.0.0.1', self.port), timeout=5)
        self.sock.settimeout(None)
        f =self.sock.makefile('rw', encoding='utf-8', newline='\n')
        self.stdin = self.stdout = f
        with open(self.token_file) as t:
            token = t.read().strip()
        f.write(json.dumps({'id': 'auth', 'method': 'auth', 'params': {'token': token}}) + '\n'); f.flush()
        r = json.loads(f.readline())
        if r.get('error'):
            raise CapiError(f"capishot session refused: {r['error']}")
        Shared.in_use = True

    def poll(self):
        return None if self.sock else 1

    def stamp(self):
        """{disk: the PSD's file_stamp then, rev: the session's revision with the op log's changes, or None}."""
        try:
            with open(self.stamp_file) as f:
                s = json.load(f)
        except (OSError, ValueError):
            return None
        return s if isinstance(s, dict) else {'disk': s, 'rev': None}

    def write_stamp(self, rev=None):
        if self.stamp_file:
            self._stamp({'disk': file_stamp(self.doc), 'rev': rev})

    def reusable(self, docs):
        """The index of the page PSD when it can be taken as it is (as on disk, or with just the op log's changes on
        top), or a long job's that let the page go, whatever is in it; or None."""
        mine = [d for d in docs if os.path.abspath(d.get('path') or '') == self.doc]
        s = self.stamp()
        if len(mine) != 1 or s is None:
            return None
        d = mine[0]
        if self.jobs():
            return d['index']
        # (a job killed while let go, cancelled or out of time: its half done work is nobody's, the log is done from the PSD)
        if s.get('jobs') or s.get('disk') != file_stamp(self.doc):
            return None
        at_rev = s.get('rev') is not None and d.get('revision') == s['rev']
        # (changes the log holds and this document doesn't: a save on it would lose them, a flush does them first)
        if oplog_read(self.oplog):
            return d['index'] if at_rev else None
        # (or as on disk but for the views a job rendered after its save: `same`, close)
        return d['index'] if not d.get('dirty') or (at_rev and s.get('same')) else None

    def pending(self):
        """Whether the open page PSD holds changes not saved yet (the op log's)."""
        return bool(oplog_read(self.oplog))

    def close(self, call, saved=False):
        """The end of a job: the page PSD stays open only as it is on disk (or with the op log's changes); every other
        document goes. `saved`: the job changed nothing but its views since it saved the PSD (Capi.close): the
        document is kept as the PSD, dirty only for the views it rendered. A long job's that let the page go stays, as
        whoever ends here left it."""
        try:
            s = self.stamp() or {}
            # (past its end the mark names nobody's work; changes neither saved nor logged are no one's now, the
            # document goes and the log is done again from the PSD)
            self._stamp(s, drop=self.mark())
            docs = (call('session.list') or {}).get('documents') or []
            mine = [d for d in docs if os.path.abspath(d.get('path') or '') == self.doc]
            if len(mine) == 1 and self.jobs():
                self._stamp({'disk': s.get('disk', file_stamp(self.doc)), 'rev': mine[0].get('revision')})
            elif saved and len(mine) == 1 and mine[0].get('dirty') and not oplog_read(self.oplog):
                self._stamp({'disk': file_stamp(self.doc), 'rev': mine[0].get('revision'), 'same': True})
            keep = self.reusable(docs)
            for d in sorted(docs, key=lambda d: -d['index']):
                if d['index'] != keep:
                    call('doc.close', index=d['index'], force=True)
        finally:
            try:
                if self.sock:
                    self.sock.close()
            except OSError:
                pass
            self.sock = None
            Shared.in_use = False
            self.release()

    def pass_hold(self):
        """This client's close leaves the page's lock to the next client of the process (Shared.passed_hold)."""
        Shared.passed_hold, self.held = getattr(self, 'held', None), None


class Capi:
    def __init__(self, root, cli=None, write_root=None, env=None):
        self.cli = cli or os.environ.get('CAPISHOT_CLI', 'capishot-cli')
        self.env = dict(os.environ, **env) if env else None  # extra environment for this Capishot only
        self.root = os.path.abspath(root)
        self.write_root = os.path.abspath(write_root or root)
        self.proc = None
        self.next_id = 0
        self.stderr = []
        self.shared = None
        self.reused = False  # the page PSD was found open (not read again)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.close()

    def start(self):
        sh = Shared.from_env(self.root) if self.env is None and self.write_root == self.root else None
        if sh:
            try:
                sh.connect()
                self.shared = self.proc = sh
                return
            except (OSError, ValueError, CapiError) as e:
                self.stderr.append(f'shared session not used: {e}')
        self.proc = subprocess.Popen(
            [self.cli, 'serve', '--automation-read-root', self.root, '--automation-write-root', self.write_root],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8', bufsize=1, env=self.env)
        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self):
        for line in self.proc.stderr:
            self.stderr.append(line.rstrip())
            del self.stderr[:-200]

    def close(self):
        if self.shared:
            try:
                self.shared.close(self._send, saved=self.saved_at is not None and self.saved_at == self.changes)
            except (Exception, PageLost) as e:
                self.stderr.append(f'shared session close: {e}')
            self.shared = self.proc = None
            return
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=30)
            except Exception:
                self.proc.kill()
        self.proc = None

    # (requests that leave the document as it was: doc.inspect's answer is kept across them)
    READS = {'doc.inspect', 'doc.save', 'doc.render', 'session.list'}
    READ_COMMANDS = {'type.info'}
    _inspected = None
    changes = 0  # requests so far that may have changed the document (a view rendered since none is the same)
    saved_at = None  # `changes` when the page PSD was last read or saved (the same at the end: nothing but views since)

    def call(self, method, **params):
        """One request; returns its `result` or raises CapiError with the session's message."""
        if method not in self.READS and not (method == 'engine.execute' and params.get('command') in self.READ_COMMANDS):
            self._inspected = None
            self.changes += 1
        if not self.proc or self.proc.poll() is not None:
            raise CapiError('capishot session is not running: ' + ' | '.join(self.stderr[-5:]))
        sh = self.shared
        if sh and sh.first:
            sh.first = False
            docs = (self._send('session.list') or {}).get('documents') or []
            keep = sh.reusable(docs) if len(docs) == 1 or sh.jobs() else None
            if method == 'doc.open' and keep is not None and os.path.abspath(params.get('path') or '') == sh.doc:
                self._send('doc.select', index=keep)
                try:  # (a selection the last job left: a new document has none)
                    self._send('engine.execute', command='select.deselect', params={}, wait=True)
                except CapiError:
                    pass
                self.reused = True
                return {'reused': True}
            if sh.pending() and not REPLAY:
                # (the changes the log holds are in no document now: an edit on the PSD would save over them)
                raise CapiError('the page has unsaved changes to replay first (page.py flush)')
            for d in sorted(docs, key=lambda d: -d['index']) if not sh.jobs() else []:
                self._send('doc.close', index=d['index'], force=True)
        res = self._send(method, **params)
        if sh and method in ('doc.open', 'doc.save') and os.path.abspath(params.get('path') or '') == sh.doc:
            sh.write_stamp()
            self.saved_at = self.changes
            if method == 'doc.save':
                oplog_clear(sh.oplog)  # (everything it held is in the PSD now)
        return res

    def can_defer(self):
        """Whether this job may leave the page PSD unsaved in the page's session (the server saves it later)."""
        return bool(self.shared and self.shared.oplog)

    def pause(self):
        """Between two steps of a long job: the page's session let go to whoever waits for it, and taken back
        (Shared.pause). -> whether it was let go (the document may have changed meanwhile)."""
        if not self.shared or not self.shared.pause(self._send):
            return False
        self._inspected = None
        self.changes += 1
        return True

    def defer_save(self, entry):
        """The end of a job that leaves its changes unsaved: logged (replayed after a crash) and the session's
        revision now named in the stamp, so the next job takes the document as it is."""
        sh = self.shared
        docs = (self._send('session.list') or {}).get('documents') or []
        mine = [d for d in docs if os.path.abspath(d.get('path') or '') == sh.doc]
        oplog_append(sh.oplog, entry)
        old = sh.stamp() or {}
        sh._stamp({'disk': old.get('disk', file_stamp(sh.doc)), 'rev': mine[0].get('revision') if len(mine) == 1 else None})

    def _send(self, method, **params):
        self.next_id += 1
        rid = self.next_id
        try:
            self.proc.stdin.write(json.dumps({'id': rid, 'method': method, 'params': params}, ensure_ascii=False) + '\n')
            self.proc.stdin.flush()
        except (OSError, ValueError) as e:
            if self.shared:
                raise PageLost(LOST_WORDS) from e
            raise
        while True:
            try:
                line = self.proc.stdout.readline()
            except (OSError, ValueError) as e:
                if self.shared:
                    raise PageLost(LOST_WORDS) from e
                raise
            if not line:
                if self.shared:
                    raise PageLost(LOST_WORDS)
                raise CapiError(f'capishot exited during {method}: ' + ' | '.join(self.stderr[-5:]))
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get('id') != rid:
                continue
            if msg.get('error'):
                e = msg['error']
                raise CapiError(f"{method}: {e.get('message', e) if isinstance(e, dict) else e}")
            return msg.get('result')

    def run(self, command, wait=True, **params):
        """An engine command on the active document."""
        return self.call('engine.execute', command=command, params=params, wait=wait)

    JOB_WAIT_MS = 60000

    def run_long(self, command, **params):
        """A long engine command (Manga LaMa, an AI upscale) as the session's background job, waited for in steps
        (jobs.wait): no request is held for minutes. -> the command's result, or CapiError as `run`."""
        res = self.run(command, wait=False, **params)
        if not (isinstance(res, dict) and res.get('job') is not None and res.get('pending')):
            return res  # (it ended at once)
        while True:
            st = self.call('jobs.wait', job=res['job'], timeoutMs=self.JOB_WAIT_MS) or {}
            if st.get('state') == 'running':
                continue
            if st.get('state') == 'done':
                return st.get('result')
            raise CapiError(f"{command}: {st.get('error') or st.get('state')}")

    def batch(self, steps, stop_on_error=True):
        """steps: [(command, params), …]; one round trip."""
        res = self.call('batch', steps=[{'command': c, 'params': p} for c, p in steps], stopOnError=stop_on_error)
        if res and res.get('failed'):
            raise CapiError(f"batch failed: {json.dumps(res.get('results', [])[-1:], ensure_ascii=False)[:600]}")
        return res

    def inspect(self):
        """doc.inspect, asked again only after a request that may change the document (a page_auto job asked it 451
        times, most with nothing changed between): a copy each time."""
        if self._inspected is None:
            self._inspected = json.dumps(self.call('doc.inspect'))
        return json.loads(self._inspected)
