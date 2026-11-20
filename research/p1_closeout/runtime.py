"""Reuse project ownership/control; finite budgets and bounded safe boundaries."""
from pathlib import Path
import time
from research.skill_recovery import common
from .contract import ROOT, digest


class Paused(Exception):
    pass


class Budget:
    """Cumulative wall time includes model load, committed work and replayed work."""
    def __init__(self, run, cap_hours):
        self.run = Path(run)
        self.path = self.run / 'budget_ledger.json'
        self.cap = float(cap_hours) * 3600
        self.state = common.read_json(self.path) if self.path.exists() else {
            'spent_seconds': 0., 'cap_seconds': self.cap, 'entries': []}
        if self.state['cap_seconds'] != self.cap: raise ValueError('frozen budget changed')
        self.last = time.perf_counter()

    def tick(self):
        now = time.perf_counter()
        self.state['spent_seconds'] += now - self.last
        self.last = now
        common.write_json(self.path, self.state)
        exhausted = self.state['spent_seconds'] >= self.cap
        scopes = [self.run, *[p for p in self.run.parents if p.is_relative_to(ROOT)]]
        stopped = any((p / 'STOP').exists() for p in scopes)
        if exhausted or stopped:
            common.write_json(self.run / ('BUDGET_EXHAUSTED.json' if exhausted else 'PAUSE_REQUEST.json'),
                              {'updated_utc': common.now_utc(), 'spent_seconds': self.state['spent_seconds'],
                               'boundary': 'optimizer update or at most six executed simulation steps'})
            raise Paused('budget exhausted' if exhausted else 'pause requested')


def progress(run, stage, **details):
    path = Path(run) / 'heartbeat.json'
    previous = common.read_json(path) if path.exists() else {}
    common.write_json(path, dict(previous, status='RUNNING', stage=stage,
                                updated_utc=common.now_utc(), **details))


def bind(run, cfg, *, extra=None):
    from .contract import source_identity
    sources=cfg['runtime_sources'] if 'runtime_sources' in cfg else source_identity()
    identity = {'contract_digest': cfg['digest'], 'sources': sources, 'extra': extra}
    path = Path(run) / 'P1_IDENTITY.json'
    if path.exists() and common.read_json(path) != identity:
        raise ValueError('run identity changed; refusing to alter frozen evidence')
    common.write_json(path, identity)
    return digest(identity)
