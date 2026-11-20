from pathlib import Path
import sys,argparse,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from adapter import validate,ROOT,HERE,sdk_expiry
from binding import read,write,sha,load_module

def launch(binding,ticket):
    b,_,_=validate(binding,ticket)
    if b.get('qualification_only') is not False or Path(b['run_dir']).exists():raise ValueError('Only new exact ACT loss readback CPU scope may launch')
    source=ROOT/'scripts/colab_maintenance_20261021/runtime/windows_guard_v1.py'
    if b['source_sha256'].get(source.relative_to(ROOT).as_posix())!=sha(source):raise ValueError('Qualified guard bytes differ')
    command=[sys.executable,'-B',str(HERE/'entry.py'),'--binding',str(Path(binding).resolve()),'--ticket',str(Path(ticket).resolve())]
    cutoff=Path(b['private_dir'])/'CONTROL_EXPIRY.json'
    write(cutoff,dict(expires_at_epoch=min(read(b['access_path'])['expires_at_epoch'],sdk_expiry(b)),source='Minimum actual SDK and Drive expiries; no invented lease'))
    spec=dict(run=b['run_dir'],controller_command=command,closeout_command=command+['--closeout'],cwd=str(ROOT),credential_path=str(cutoff),stop_path=str(Path(b['run_dir'])/'STOP'),safety_reserve_seconds=900,stop_grace_seconds=600,closeout_timeout_seconds=120)
    p=Path(binding).with_name(Path(binding).stem+'_GUARD_SPEC.json');write(p,spec)
    return load_module(source,'act_loss_retained_guard').launch(p)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True);a=p.parse_args();print(json.dumps(launch(a.binding,a.ticket)))
