"""One explicit fresh formal launch or original guard closeout; no automatic retry."""
import argparse
import json
from pathlib import Path
import sys
from .formal_host import ROOT,Plan,shared
from .formal_contract import file_sha
from .formal_ledger import durable_new


def launch(binding,ticket):
    if sys.platform!='win32':raise RuntimeError('Native Windows host required')
    plan=Plan();b,inputs,_=plan.validate(binding,ticket)
    run=Path(b['run_dir'])
    if run.exists():raise FileExistsError('Fresh formal run only; never replay closed/unknown attempts')
    guard_path=ROOT/'scripts/colab_maintenance_20261021/runtime/windows_guard_v1.py'
    if b['source_sha256'].get(guard_path.relative_to(ROOT).as_posix())!=file_sha(guard_path):raise ValueError('Original guard is not pinned')
    shared();from binding import load_module
    guard=load_module(guard_path,'act_formal_original_guard')
    argv=[sys.executable,'-B','-m','research.act_time_20261021.formal_entry','run',
          '--binding',str(Path(binding).resolve()),'--ticket',str(Path(ticket).resolve())]
    spec=dict(run=str(run),controller_command=argv,closeout_command=argv[:4]+['closeout']+argv[5:],cwd=str(ROOT),
              credential_path=b['access_path'],stop_path=str(run/'STOP'),safety_reserve_seconds=300,
              stop_grace_seconds=inputs['stop_grace_seconds'],closeout_timeout_seconds=inputs['closeout_timeout_seconds'])
    path=Path(binding).with_name(Path(binding).stem+'_GUARD_SPEC.json');durable_new(path,spec)
    return guard.launch(path)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['launch','run','closeout'])
    p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True);a=p.parse_args()
    if a.mode=='launch':print(json.dumps(launch(a.binding,a.ticket)))
    else:
        shared();from host_runner import run
        raise SystemExit(run(Plan(),a.binding,a.ticket,only_closeout=a.mode=='closeout'))
