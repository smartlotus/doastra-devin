"""Original retained Windows guard; fresh launches cannot adopt an existing run."""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.pusht_vm_loss_recovery_20261024.recovery_host import validate
from binding import write,load_module,sha


def launch(binding,ticket):
    b,_,_=validate(binding,ticket)
    if Path(b['run_dir']).exists():raise FileExistsError('Fresh run required; explicit recovery only')
    guard=ROOT/'scripts/colab_maintenance_20261021/runtime/windows_guard_v1.py'
    if b['source_sha256'].get(guard.relative_to(ROOT).as_posix())!=sha(guard):raise ValueError('Guard source differs')
    argv=[sys.executable,'-B',str(Path(__file__).with_name('gpu_entry.py')),'--binding',str(Path(binding).resolve()),'--ticket',str(Path(ticket).resolve())]
    spec=dict(run=b['run_dir'],controller_command=argv,closeout_command=argv+['--closeout'],cwd=str(ROOT),
        credential_path=b['access_path'],stop_path=str(Path(b['run_dir'])/'STOP'),
        safety_reserve_seconds=600,stop_grace_seconds=300,closeout_timeout_seconds=120)
    path=Path(binding).with_name('RECOVERY_GUARD_SPEC.json');write(path,spec)
    return load_module(guard,'formal_existing_retained_guard').launch(path)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True)
    a=p.parse_args();print(json.dumps(launch(a.binding,a.ticket)))
