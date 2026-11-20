"""Original-owner fresh Smol CPU entry, no changes to the four frozen launchers."""
import argparse
from pathlib import Path
import sys
import json
from binding import ROOT,write,sha,load_module
from smol_adapter import validate


def launch(binding_path,ticket_path):
    b,_,_=validate(binding_path,ticket_path)
    if b.get('qualification_only') is not False:raise ValueError('Fixture cannot launch live')
    run=Path(b['run_dir'])
    if run.exists():raise FileExistsError('Fresh Smol run required; no replay')
    module=ROOT/'scripts/colab_maintenance_20261021/runtime/windows_guard_v1.py'
    if b['source_sha256'].get(module.relative_to(ROOT).as_posix())!=sha(module):raise ValueError('Frozen original Windows guard required')
    guard=load_module(module,'smol_owned_retained_guard');entry=Path(__file__).with_name('smol_entry.py')
    argv=[sys.executable,'-B',str(entry),'--binding',str(Path(binding_path).resolve()),'--ticket',str(Path(ticket_path).resolve())]
    spec=dict(run=str(run),controller_command=argv,closeout_command=argv+['--closeout'],cwd=str(ROOT),
        credential_path=b['access_path'],stop_path=str(run/'STOP'),safety_reserve_seconds=300,
        stop_grace_seconds=10,closeout_timeout_seconds=120)
    path=Path(binding_path).with_name(Path(binding_path).stem+'_GUARD_SPEC.json');write(path,spec)
    return guard.launch(path)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True);a=p.parse_args()
    print(json.dumps(launch(a.binding,a.ticket)))
