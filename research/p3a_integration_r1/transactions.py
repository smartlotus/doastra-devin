"""Durable precharges with incremental summaries; never replay UNKNOWN work."""
import json
import os
from pathlib import Path
import sqlite3
import uuid
from . import io


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


class PendingUnknown(RuntimeError):
    pass


class CallLedger:
    def __init__(self, folder, caps, writer_identity, *, store=None, max_bytes=None):
        self.folder = Path(folder)
        self.store = store or io.STORE
        self.path = self.folder / 'calls.db'
        self.lock = self.folder / 'WRITER.json'
        if self.lock.exists():
            raise FileExistsError('Native writer is already owned; never auto-delete its lock')
        self.caps = dict(caps)
        if not caps or any(type(v) is not int or v < 0 for v in caps.values()):
            raise ValueError('Finite integer caps required')
        max_bytes = max_bytes or self.store.limits['ledger_max_bytes']
        if type(max_bytes) is not int or max_bytes < 32768:
            raise ValueError('Explicit SQLite capacity bound required')
        self.folder.mkdir(parents=True, exist_ok=True)
        self.closed, self.failed, self.db = False, False, None
        self.token = dict(writer=writer_identity, pid=os.getpid(), nonce=uuid.uuid4().hex)
        self.hold_key = 'sqlite:' + str(self.path.resolve())
        # FULL + DELETE uses at most the bounded DB pages plus a rollback copy
        # of those pages, page headers, and a fixed safety margin.
        self.store.hold(self.hold_key, 2 * max_bytes + 1024**2,
                        2 * max_bytes + 1024**2 if self.store.is_raw(self.path.resolve()) else 0)
        self.owns_lock = False
        try:
            self.store.write(self.lock, self.token)
            self.owns_lock = True
            self.db = sqlite3.connect(self.path, timeout=.1, isolation_level=None)
            self.db.execute('PRAGMA journal_mode=DELETE')
            self.db.execute('PRAGMA synchronous=FULL')
            page = self.db.execute('PRAGMA page_size').fetchone()[0]
            self.db.execute('PRAGMA max_page_count=' + str(max_bytes // page))
            self.db.execute('CREATE TABLE IF NOT EXISTS meta (id INTEGER PRIMARY KEY CHECK(id=1), body TEXT NOT NULL)')
            self.db.execute('CREATE TABLE IF NOT EXISTS tx (id INTEGER PRIMARY KEY, body TEXT NOT NULL)')
            row = self.db.execute('SELECT body FROM meta WHERE id=1').fetchone()
            if row:
                self.summary = json.loads(row[0])
                if self.summary['caps'] != self.caps:
                    raise ValueError('Frozen native caps changed')
            else:
                if self.db.execute('SELECT COUNT(*) FROM tx').fetchone()[0]:
                    raise ValueError('Transaction history without summary')
                self.summary = dict(schema='p3a-call-ledger-r1', caps=self.caps,
                                    next_transaction_id=1, last_committed_transaction_id=0,
                                    pending=None, failed=False,
                                    charged={k: 0 for k in caps}, confirmed={k: 0 for k in caps})
                self.db.execute('INSERT INTO meta VALUES(1,?)', (canonical(self.summary),))
            self.failed = self.summary['failed'] or self.summary['pending'] is not None
            self._record()
        except BaseException:
            self.close()
            raise

    def _record(self):
        self.store.register(self.path, self.path.with_name(self.path.name + '-journal'), self.lock)

    @property
    def state(self):
        # No history reconstruction on reserve, commit, persist or pending query.
        return json.loads(canonical(self.summary))

    def _persist(self, summary, row, *, insert=False):
        self.store.capacity()
        self.db.execute('BEGIN IMMEDIATE')
        try:
            if insert:
                self.db.execute('INSERT INTO tx VALUES(?,?)', (row['id'], canonical(row)))
            else:
                self.db.execute('UPDATE tx SET body=? WHERE id=?', (canonical(row), row['id']))
            self.db.execute('UPDATE meta SET body=? WHERE id=1', (canonical(summary),))
            self.db.execute('COMMIT')
        except BaseException:
            self.failed = True
            if self.db.in_transaction:
                self.db.execute('ROLLBACK')
            raise
        finally:
            self._record()
        self.summary = summary

    def reserve(self, amounts, label):
        if self.closed or self.failed or self.summary['pending'] is not None:
            raise PendingUnknown('Closed/UNKNOWN writer; no automatic replay or refund')
        if not amounts or any(k not in self.caps or type(n) is not int or n < 0 for k, n in amounts.items()):
            raise ValueError('Explicit integer counts required')
        if any(self.summary['charged'][k] + n > self.caps[k] for k, n in amounts.items()):
            raise RuntimeError('Native cap exceeded before action')
        s = self.state
        ident = s['next_transaction_id']
        row = dict(id=ident, label=label, reserved=dict(amounts), confirmed={k: 0 for k in amounts},
                   status='RESERVED_UNCONFIRMED')
        s['next_transaction_id'] += 1
        s['pending'] = row
        for k, n in amounts.items():
            s['charged'][k] += n
        self._persist(s, row, insert=True)
        return ident

    def confirm_call(self, key, count=1):
        row = self.summary['pending']
        if self.closed or self.failed or row is None:
            raise PendingUnknown('No admitted native call')
        if type(count) is not int or count < 0 or key not in row['reserved'] or row['confirmed'][key] + count > row['reserved'][key]:
            raise ValueError('Actual call exceeds reservation')
        # A crash before commit leaves the durable full reservation UNKNOWN.
        row['confirmed'][key] += count

    def commit(self, ident, *, complete=True):
        row = self.summary['pending']
        if self.closed or self.failed or row is None or row['id'] != ident:
            raise PendingUnknown('Wrong or unresolved transaction')
        s = self.state
        row = s['pending']
        row['unknown'] = {k: n - row['confirmed'][k] for k, n in row['reserved'].items()}
        ok = complete and not any(row['unknown'].values())
        row['status'] = 'COMPLETE_CONFIRMED' if ok else 'INCOMPLETE_UNKNOWN'
        for k, n in row['confirmed'].items():
            s['confirmed'][k] += n
        s['pending'] = None if ok else row
        s['failed'] = not ok
        s['last_committed_transaction_id'] = ident
        self._persist(s, row)
        self.failed = not ok
        return row

    def execute(self, amounts, label, callback):
        ident = self.reserve(amounts, label)
        try:
            value = callback(self.confirm_call)
        except BaseException:
            self.commit(ident, complete=False)
            raise
        if self.commit(ident)['status'] != 'COMPLETE_CONFIRMED':
            raise PendingUnknown('Incomplete callback; reserved allowance remains charged')
        return value

    def close(self):
        if self.closed:
            return
        try:
            if self.db is not None:
                self.db.close()
            if self.owns_lock and self.lock.exists():
                if json.loads(self.lock.read_text(encoding='utf8')) != self.token:
                    raise RuntimeError('Native writer identity changed')
                self.lock.unlink()
        finally:
            self._record()
            self.store.release(self.hold_key)
            self.closed = True


def read_history(folder):
    """Independent read-only recomputation, used only at audit boundaries."""
    path = (Path(folder) / 'calls.db').resolve()
    with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as db:
        if db.execute('PRAGMA quick_check').fetchone() != ('ok',):
            raise ValueError('SQLite integrity failure')
        summary = json.loads(db.execute('SELECT body FROM meta WHERE id=1').fetchone()[0])
        rows = [json.loads(body) for (body,) in db.execute('SELECT body FROM tx ORDER BY id')]
    return summary, rows
