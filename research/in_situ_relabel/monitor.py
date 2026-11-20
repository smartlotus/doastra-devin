from research.p1_closeout import monitor as shared
from . import config
ORIGINAL=shared.snapshot

def snapshot(run):
    from pathlib import Path
    from research.p1_closeout.monitor import read
    lines=ORIGINAL(run).replace('P1 research and paper closeout','N13 原位教师标注 / 只读')
    ledger=read(Path(run)/'relabel/teacher_query_ledger.json')
    return lines+f"\nAttempted teacher calls: {ledger.get('attempted_calls',0)}/{ledger.get('cap_calls',36)}\nPhase attempts: {ledger.get('phase_attempts',{})}"

def main(argv=None):
    shared.snapshot=snapshot
    try:return shared.main(['--run',str(config.RUN)]+list(argv or []))
    finally:shared.snapshot=ORIGINAL

if __name__=='__main__':raise SystemExit(main())
