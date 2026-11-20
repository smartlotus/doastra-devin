"""Launch a fresh finite evaluation through the existing detached Windows guard."""
from pathlib import Path
import argparse
import json
import sys
from .host import validate,ROOT
from research.pusht_formal_eval_20261024.ledger import durable_new
from research.pusht_formal_eval_20261024.models import sha

def launch(binding,ticket):
    b,_,_=validate(binding,ticket)
    if Path(b['run_dir']).exists():raise FileExistsError('Fresh evaluation run required')
    from scripts.colab_maintenance_20261021.runtime.windows_guard_v1 import launch as start
    guard=ROOT/'scripts/colab_maintenance_20261021/runtime/windows_guard_v1.py'
    if b['source_sha256'].get(guard.relative_to(ROOT).as_posix())!=sha(guard):raise ValueError('Guard source differs')
    argv=[sys.executable,'-B','-m','research.act_eval_suffix_20261024.host',
          '--binding',str(Path(binding).resolve()),'--ticket',str(Path(ticket).resolve())]
    spec=dict(run=b['run_dir'],controller_command=argv,closeout_command=argv+['--closeout'],cwd=str(ROOT),
        credential_path=b['access_path'],stop_path=str(Path(b['run_dir'])/'STOP'),
        safety_reserve_seconds=600,stop_grace_seconds=300,closeout_timeout_seconds=120)
    path=Path(binding).with_name('EVAL_GUARD_SPEC.json');durable_new(path,spec)
    return start(path)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True);a=p.parse_args()
    print(json.dumps(launch(a.binding,a.ticket)))
