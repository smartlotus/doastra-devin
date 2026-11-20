from pathlib import Path
import argparse,json
from host_v4 import ROOT,HERE,validate
from binding import write,sha,load_module

def launch(binding,ticket):
    b,_,_=validate(binding,ticket)
    if b.get('qualification_only') is not False or Path(b['run_dir']).exists():raise ValueError('Fresh exact DATA192 scope required')
    source=ROOT/'scripts/colab_maintenance_20261021/runtime/windows_guard_v1.py'
    if b['source_sha256'].get(source.relative_to(ROOT).as_posix())!=sha(source):raise ValueError('Original guard source differs')
    import sys
    argv=[sys.executable,'-B',str(HERE/'entry_v4.py'),'--binding',str(Path(binding).resolve()),'--ticket',str(Path(ticket).resolve())]
    spec=dict(run=b['run_dir'],controller_command=argv,closeout_command=argv+['--closeout'],cwd=str(ROOT),credential_path=b['access_path'],
        stop_path=str(Path(b['run_dir'])/'STOP'),safety_reserve_seconds=600,stop_grace_seconds=300,closeout_timeout_seconds=120)
    target=Path(binding).with_name('GUARD_SPEC_EXPORT_FIX_V4.json');write(target,spec)
    return load_module(source,'data192_direct_guard_v3').launch(target)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True);a=p.parse_args()
    print(json.dumps(launch(a.binding,a.ticket)))

