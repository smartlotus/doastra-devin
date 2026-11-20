"""Original-owner entry for a fresh B1 Windows host binding; never resumes old V3."""
import argparse
import json
from pathlib import Path
import sys
from binding import ROOT,read,sha,write,validate,load_module
from consumer import validate_binding


def launch(binding_path,ticket_path):
    if sys.platform!='win32':raise RuntimeError('Native Windows entry required')
    b,_,_=validate_binding(binding_path,ticket_path)
    if b.get('qualification_only') is not False:raise ValueError('Qualification fixture cannot launch')
    run=Path(b['run_dir'])
    if run.exists():raise FileExistsError('Fresh run required; existing attempt needs original owner reconciliation')
    guard_source=ROOT/'scripts/colab_maintenance_20261021/runtime/windows_guard_v1.py'
    name=guard_source.relative_to(ROOT).as_posix()
    if b['source_sha256'].get(name)!=sha(guard_source):raise ValueError('Exact qualified Windows guard source required')
    guard=load_module(guard_source,'b1_windows_retained_guard')
    consumer=Path(__file__).with_name('consumer.py')
    spec_path=Path(binding_path).with_name(Path(binding_path).stem+'_GUARD_SPEC.json')
    spec=dict(run=str(run),controller_command=[sys.executable,'-B',str(consumer),'--binding',str(Path(binding_path).resolve()),'--ticket',str(Path(ticket_path).resolve())],
        closeout_command=[sys.executable,'-B',str(consumer),'--binding',str(Path(binding_path).resolve()),'--ticket',str(Path(ticket_path).resolve()),'--closeout'],
        cwd=str(ROOT),credential_path=b['access_path'],stop_path=str(run/'STOP'),safety_reserve_seconds=300,
        stop_grace_seconds=10,closeout_timeout_seconds=120)
    write(spec_path,spec)
    return guard.launch(spec_path)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True);a=p.parse_args()
    print(json.dumps(launch(a.binding,a.ticket)))
