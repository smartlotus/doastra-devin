"""Fresh guarded successor launch. Existing attempts are never replayed."""
import argparse
import json
from pathlib import Path
import sys
from binding import ROOT,write,sha,load_module
from act_kernel_timeout_v5 import plan


def launch(binding_path,ticket_path):
    if sys.platform!='win32':raise RuntimeError('Native Windows entry required')
    b,_,_=plan(binding_path).validate(binding_path,ticket_path)
    if b.get('qualification_only') is not False:raise ValueError('Fixture cannot launch live')
    run=Path(b['run_dir'])
    if run.exists():raise FileExistsError('Fresh successor run required')
    module=ROOT/'scripts/colab_maintenance_20261021/runtime/windows_guard_v1.py'
    if b['source_sha256'].get(module.relative_to(ROOT).as_posix())!=sha(module):raise ValueError('Frozen guard required')
    guard=load_module(module,'successor_owned_guard');entry=Path(__file__).with_name('act_kernel_entry_v5.py')
    argv=[sys.executable,'-B',str(entry),'--binding',str(Path(binding_path).resolve()),'--ticket',str(Path(ticket_path).resolve())]
    spec=dict(run=str(run),controller_command=argv,closeout_command=argv+['--closeout'],cwd=str(ROOT),
              credential_path=b['access_path'],stop_path=str(run/'STOP'),safety_reserve_seconds=300,
              stop_grace_seconds=10,closeout_timeout_seconds=120)
    path=Path(binding_path).with_name(Path(binding_path).stem+'_GUARD_SPEC.json');write(path,spec)
    return guard.launch(path)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True);a=p.parse_args()
    print(json.dumps(launch(a.binding,a.ticket)))
