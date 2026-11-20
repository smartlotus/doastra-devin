"""Small operator view and cooperative STOP through the existing retained guard."""
import argparse
import json
from pathlib import Path
from .host import ROOT, validate
from .portable_unit.manifest import read
from scripts.colab_maintenance_20261021.runtime.lifecycle_v2 import process_observation


def control(binding, ticket, action):
    b, _, _ = validate(binding, ticket, require_access=False)
    run=Path(b['run_dir']).resolve(); run.relative_to(ROOT)
    result=dict(run=str(run), action=action, cloud_state='UNKNOWN_WITHOUT_LIVE_OBSERVATION')
    if action=='pause':
        owner=read(run/'guard/OWNER.json')
        if process_observation(owner)['status']!='MATCH':
            recoveries=sorted(run.glob('recovery[0-9][0-9][0-9]/OWNER.json'))
            if not recoveries or process_observation(read(recoveries[-1]))['status']!='MATCH':
                raise ValueError('No live original guard or recovery observer to deliver STOP')
        with (run/'STOP').open('a',encoding='utf8'): pass
        result['status']='LOCAL_STOP_REQUESTED_NOT_YET_CONFIRMED'
    for name in ('guard/OWNER.json','CONTROLLER_FINAL.json','GUARD_CLOSEOUT_RESULT.json',
                 'TRAINING_ACCEPTANCE.json','FINAL_ACCEPTANCE.json','RECOVERY_RELEASE_RESULT.json'):
        path=run/name
        if path.is_file():
            value=read(path)
            result[name]=process_observation(value) if name=='guard/OWNER.json' else value
    result['stop_requested']=(run/'STOP').exists()
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('status','pause'))
    p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True)
    a=p.parse_args(); print(json.dumps(control(a.binding,a.ticket,a.action),indent=2))
