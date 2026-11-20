"""Append-only operational admission for the original N21 run."""
from pathlib import Path
from research.terminal_horizon import config as frozen
from research.skill_recovery import common

ROOT, PLAN, RUN = frozen.ROOT, frozen.PLAN, frozen.RUN
REVISION = RUN / 'contract_runtime_revisions/001.json'

def sources():
    out = {p.relative_to(ROOT).as_posix(): common.sha256_file(p)
            for folder in ('research/terminal_horizon_repair', 'operations/terminal_horizon_repair')
            for p in (ROOT/folder).glob('*') if p.suffix in ('.py', '.ps1')}
    out.update({p.name:common.sha256_file(p) for p in ROOT.glob('*N21前缀修复.bat')})
    return out

def load(): return frozen.load()

def prepare():
    raise ValueError('N21 original identity retained; no reprepare allowed')

def validate(cfg):
    frozen.validate(cfg)
    revision = common.read_json(REVISION)
    if revision['contract_digest'] != cfg['digest'] or revision['original_sources'] != cfg['sources']:
        raise ValueError('N21 revision not bound to original identity')
    if revision['runtime_sources'] != sources() or revision['scientific_inputs_changed'] or revision['budget_changed']:
        raise ValueError('N21 repair scope drift')
    ticket=Path(revision['verification_path'])
    if common.sha256_file(ticket) != revision['verification_sha256'] or common.read_json(ticket)['status'] != 'PASS':
        raise ValueError('N21 repair verification invalid')

def decide(cfg, rows): return frozen.decide(cfg, rows)
