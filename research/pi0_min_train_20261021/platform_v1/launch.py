import argparse,json,sys
from pathlib import Path
from .host import ROOT,validate
from binding import write,load_module
def launch(binding,ticket):
 b,_,_=validate(binding,ticket)
 if b.get('qualification_only') is not False:raise ValueError('Fixture cannot launch')
 run=Path(b['run_dir'])
 if run.exists():raise FileExistsError('Fresh attempt only, no launch replay')
 guard=load_module(ROOT/'scripts/colab_maintenance_20261021/runtime/windows_guard_v1.py','pi0_retained_guard')
 argv=[sys.executable,'-B',str(Path(__file__).with_name('host_entry.py')),'--binding',str(Path(binding).resolve()),'--ticket',str(Path(ticket).resolve())]
 spec=dict(run=str(run),controller_command=argv,closeout_command=argv+['--closeout'],cwd=str(ROOT),credential_path=b['access_path'],stop_path=str(run/'STOP'),
  safety_reserve_seconds=900,stop_grace_seconds=b['stop_grace_seconds'],closeout_timeout_seconds=120)
 path=Path(binding).with_name(Path(binding).stem+'_GUARD_SPEC.json');write(path,spec)
 return guard.launch(path)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True);a=p.parse_args();print(json.dumps(launch(a.binding,a.ticket)))
