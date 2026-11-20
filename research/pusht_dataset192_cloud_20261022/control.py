"""Exact local owner status/STOP only; no allocation, replay or account IO."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.pusht_dataset192_cloud_20261022.common import read

def control(binding,stop=False):
    b=read(binding);run=Path(b['run_dir']).resolve();run.relative_to(ROOT/'reports/pusht_dataset192_cloud_20261022')
    if b['scientific_task_id']!='DATA192-CPU-EXPORT-01':raise ValueError('Exact DATA192 binding required')
    final=read(run/'CONTROLLER_FINAL.json') if (run/'CONTROLLER_FINAL.json').exists() else None
    if stop and run.exists() and not final:
        (run/'STOP').touch(exist_ok=True)
    observations=sorted(run.glob('OBSERVATION_*.json'),key=lambda p:p.stat().st_mtime)
    state=read(observations[-1]).get('files',{}).get('STATE.json') if observations else None
    return dict(run=str(run),state=state,controller_final=final,stop_requested=(run/'STOP').exists(),
                prepared_not_started=not run.exists(),control='LOCAL_STOP_ONLY' if stop else 'READ_ONLY')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--stop',action='store_true');a=p.parse_args();print(json.dumps(control(a.binding,a.stop),indent=2))
