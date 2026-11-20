"""Can adapter for the existing bounded CallLedger; no simulator imports."""
from contextlib import contextmanager,closing
import functools
import inspect
import json
from pathlib import Path
import sqlite3

from research.p3a_integration_r1.io import Store
from research.p3a_integration_r1.transactions import CallLedger, PendingUnknown


def read_history(folder):
    """Independent read-only audit that closes SQLite handles on Windows."""
    path=(Path(folder)/'calls.db').resolve()
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
        if db.execute('PRAGMA quick_check').fetchone()!=('ok',):raise ValueError('SQLite integrity failure')
        summary=json.loads(db.execute('SELECT body FROM meta WHERE id=1').fetchone()[0])
        rows=[json.loads(body) for (body,) in db.execute('SELECT body FROM tx ORDER BY id')]
    return summary,rows


class NativeCalls:
    """One durable transaction per Python-visible native API invocation.

    Nested Python/native callbacks are refused. C-internal work is not counted
    separately. Unconfirmed native exceptions stay charged and block replay.
    """
    def __init__(self, folder, caps, writer, *, output_bytes, ledger_bytes, free_floor_bytes):
        self.store=Store(folder,dict(new_cap_bytes=output_bytes,raw_cap_bytes=output_bytes,
                                     free_floor_bytes=free_floor_bytes))
        self.tx=CallLedger(self.store.run/'native_calls',caps,writer,store=self.store,max_bytes=ledger_bytes)
        self.closed=False
        if self.tx.failed:
            self.tx.close();self.closed=True
            raise PendingUnknown('Prior failed/unconfirmed Can native attempt; no replay')

    def call(self, key, function, *args, **kwargs):
        if self.closed:raise PendingUnknown('Closed Can native writer')
        ident=self.tx.reserve({key:1},key)
        try:
            result=function(*args,**kwargs)
        except BaseException:
            self.tx.commit(ident,complete=False)
            raise
        self.tx.confirm_call(key)
        self.tx.commit(ident)
        return result

    @property
    def state(self):return self.tx.state

    def close(self):
        if not self.closed:self.tx.close();self.closed=True


@contextmanager
def function_hooks(counter, specifications):
    """Install declared module/method/static hooks or fail before invocation.

    Actual MuJoCo type mutability remains a native G0 qualification; CPU fixtures
    only prove adapter semantics. No module-level type proxy/substitution is used.
    """
    installed=[]
    try:
        for target,name,key,style in specifications:
            if style not in ('module','method','static'):raise ValueError('Explicit supported hook style required')
            descriptor=inspect.getattr_static(target,name)
            original=getattr(target,name)
            @functools.wraps(original)
            def wrapped(*args,_function=original,_key=key,**kwargs):
                return counter.call(_key,_function,*args,**kwargs)
            setattr(target,name,staticmethod(wrapped) if style=='static' else wrapped)
            installed.append((target,name,descriptor))
        yield
    finally:
        failures=[]
        for target,name,original in reversed(installed):
            try:setattr(target,name,original)
            except BaseException as exc:failures.append(repr(exc))
        if failures:raise RuntimeError('Can hook restoration failed: '+repr(failures))
