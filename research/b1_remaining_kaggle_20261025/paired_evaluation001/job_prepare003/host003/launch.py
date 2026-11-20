"""Retained original Windows guard, with the new task host command."""
import argparse,sys,time
from pathlib import Path
from .host import validate,write,sha,ROOT
from scripts.colab_maintenance_20261021.runtime.windows_guard_v1 import supervise
def launch(binding,ticket):
 binding=Path(binding).resolve();ticket=Path(ticket).resolve();b,_,_=validate(binding,ticket)
 folder=Path(b['run_dir'])
 if folder.exists():raise FileExistsError('No repeated assignment/controller attempt')
 argv=[sys.executable,'-B','-m',__package__+'.host','--binding',str(binding),'--ticket',str(ticket)]
 spec=dict(run=str(folder),controller_command=argv,closeout_command=argv+['--closeout'],cwd=str(ROOT),
  credential_path=b['access_path'],stop_path=str(folder/'STOP'),safety_reserve_seconds=900,
  stop_grace_seconds=600,closeout_timeout_seconds=120)
 write(binding.with_name('RETAINED_GUARD_SPEC.json'),spec)
 write(folder/'LOCAL_DISPATCH_INTENT.json',dict(epoch=time.time(),source_sha256=sha(__file__),mode='RETAINED_EXEC_SESSION'))
 return supervise(**spec)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True);a=p.parse_args();launch(a.binding,a.ticket)
