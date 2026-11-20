"""Retain original Windows guard for the single admitted B1 assignment."""
from pathlib import Path
import sys,time,argparse
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.b1_range_successor_20261024.host import validate
from scripts.colab_maintenance_20261021.runtime.windows_guard_v1 import supervise
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,sha


def main(binding,ticket):
    binding,ticket=Path(binding).resolve(),Path(ticket).resolve();b,_,_=validate(binding,ticket)
    run=Path(b['run_dir'])
    if run.exists():raise FileExistsError('No repeated B1 allocation/controller dispatch')
    if b['source_sha256'].get(Path(__file__).relative_to(ROOT).as_posix())!=sha(__file__):raise ValueError('Frozen launcher differs')
    argv=[sys.executable,'-B',str(Path(__file__).with_name('host_entry.py')),'--binding',str(binding),'--ticket',str(ticket)]
    spec=dict(run=str(run),controller_command=argv,closeout_command=argv+['--closeout'],cwd=str(ROOT),
        credential_path=b['access_path'],stop_path=str(run/'STOP'),safety_reserve_seconds=900,
        stop_grace_seconds=600,closeout_timeout_seconds=120)
    atomic(binding.with_name('RETAINED_GUARD_SPEC.json'),spec)
    atomic(run/'LOCAL_DISPATCH_INTENT.json',dict(epoch=time.time(),source_sha256=sha(__file__),
        mode='RETAINED_EXEC_SESSION',parent_exit_independence_claim=False))
    return supervise(**spec)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--binding',required=True);parser.add_argument('--ticket',required=True)
    args=parser.parse_args();main(args.binding,args.ticket)
