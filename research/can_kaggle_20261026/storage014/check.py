"""Read-only exact candidate and current capacity check; never deletes or calls provider."""
import importlib.util
import json
from pathlib import Path
import shutil
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/can_kaggle_20261026/storage014'
CAN_READBACK_FLOOR=4137635300

def main():
    plan=json.loads((OUT/'CANDIDATES.json').read_text())
    path=ROOT/'scripts/maintenance/verified_hardlink_dedup.py'
    spec=importlib.util.spec_from_file_location('existing_dedup',path)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    rows=[]
    for op in plan['operations']:
        source=helper.checked_path(ROOT/'.runtime',ROOT/op['source'])
        target=helper.checked_path(ROOT/'.runtime',ROOT/op['target'])
        before=helper.verified(source,op['sha256']);after=helper.verified(target,op['sha256'])
        same=before['device']==after['device'] and before['inode']==after['inode']
        if before['device']!=after['device']:raise ValueError('Cross-volume candidate')
        rows.append(dict(source=op['source'],target=op['target'],sha256=op['sha256'],
                         source_identity=before,target_identity=after,already_hardlinked=same,
                         potential_released_bytes=0 if same or after['links']!=1 else after['bytes']))
    capacity_path=ROOT/'.runtime/b1_remaining_kaggle_20261025/formal_batch001/LOCAL_CAPACITY.json'
    b1=json.loads(capacity_path.read_text());pending=b1['next_unit_reserve_bytes']
    if not isinstance(pending,int) or pending<=0:raise ValueError('Missing actual B1 reservation')
    free=shutil.disk_usage(ROOT).free;gain=sum(x['potential_released_bytes'] for x in rows)
    required=CAN_READBACK_FLOOR+pending
    result=dict(observed_utc=datetime.now(timezone.utc).isoformat(),status='READ_ONLY_NO_RECLAIM',
        free_bytes=free,can_original_readback_floor_bytes=CAN_READBACK_FLOOR,
        b1_capacity_receipt_sha256=helper.sha(capacity_path),b1_capacity_unit=b1['unit_id'],
        pending_b1_reserve_bytes=pending,pending_policy='Entire current recorded reserve retained conservatively; no deduction for writes already materialized; root must reconcile actual active unit before action.',
        combined_required_free_bytes=required,shortfall_before_bytes=max(0,required-free),
        candidate_potential_bytes=gain,shortfall_after_all_candidates_bytes=max(0,required-free-gain),
        ready_after_candidates=free+gain>=required,candidates=rows,provider_calls=0,mutation_calls=0)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
