"""Fresh formal scope only; refuse incomplete binding before any guard/API call."""
import argparse
from pathlib import Path
import sys
from research.pusht_act_pool_20261021.portable_unit.manifest import atomic,read,sha
from .host_plan import Plan,ROOT


def launch(binding,ticket):
    b,_,_=Plan().validate(binding,ticket)
    if sys.platform!='win32':raise RuntimeError('Windows host required')
    run=Path(b['run_dir'])
    if run.exists():raise FileExistsError('Do not replay existing formal scope')
    from scripts.colab_maintenance_20261021.runtime.windows_guard_v1 import launch as retained_launch
    command=[sys.executable,'-B','-m','research.mx_formal_archive_20261024.host_entry',
             '--binding',str(Path(binding).resolve()),'--ticket',str(Path(ticket).resolve())]
    settings=b['guard']
    if settings['stop_grace_seconds']<b['job']['worst_case_safe_boundary_seconds']:
        raise ValueError('Guard closeout grace does not cover worst safe boundary')
    spec=dict(run=str(run),controller_command=command,closeout_command=command+['--closeout'],cwd=str(ROOT),
              credential_path=b['access_path'],stop_path=str(run/'STOP'),
              safety_reserve_seconds=b['job']['save_reserve_seconds'],stop_grace_seconds=settings['stop_grace_seconds'],
              closeout_timeout_seconds=settings['closeout_timeout_seconds'])
    path=Path(binding).with_name(Path(binding).stem+'_GUARD_SPEC.json');atomic(path,spec)
    return retained_launch(path)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True);a=p.parse_args()
    print(launch(a.binding,a.ticket))
