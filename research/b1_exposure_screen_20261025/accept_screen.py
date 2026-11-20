"""Bind provider proof and independently recompute the original screen output."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .screen_readback import audit
from .staging import METADATA_SHA
from .submit_screen import NOTEBOOK_SHA,SLUG

def main():
    report=Path('reports/kaggle_adapter_20261024')
    source=json.loads((report/'B1_EXPOSURE_SCREEN_SOURCE_READBACK_001.json').read_text())
    status=json.loads((report/'B1_EXPOSURE_SCREEN_TERMINAL_STATUS_001.json').read_text())
    if (source['kernel_id'],source['version'],source['ref'],source['notebook_sha256'],source['source_verified'])!=(140704441,1,SLUG,NOTEBOOK_SHA,True):
        raise ValueError('Source identity differs')
    if (status['kernel_id'],status['version'],status['provider']['status'])!=(140704441,1,'COMPLETE'):
        raise ValueError('Original terminal status required')
    schedule=Path('.runtime/b1_exposure_screen_20261025/SCHEDULE.json')
    anchors=json.loads(schedule.read_bytes())['anchors']
    data=Path('.runtime/b1_exposure_screen_20261025/staged_training001')
    raw=(data/'cubeplace_contract.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=METADATA_SHA['cubeplace_contract.json']:raise ValueError('Original metadata differs')
    contract=json.loads(raw);rows={r['id']:r for r in contract['episodes']};targets={};arrays={}
    for anchor in anchors:
        eid=anchor['episode_id']
        if eid not in contract['data']['expanded_ids']:raise ValueError('Non-training anchor')
        if eid not in arrays:
            ref=rows[eid]['files']['action'];path=data/ref['path']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=ref['sha256']:raise ValueError('Original action differs')
            arrays[eid]=np.load(path,allow_pickle=False)
        targets[eid,anchor['frame']]=arrays[eid][anchor['frame']].tolist()
    result=audit(report/'b1_exposure_screen_output001/b1_exposure_screen001',schedule,targets)
    result.update(provider_identity=source,provider_terminal=status,
        original_targets_verified=len(targets),held_out_arrays_opened=0,
        independent_generalization=False,native_success_measured=False)
    destination=report/'B1_EXPOSURE_SCREEN_ACCEPTANCE_001.json'
    with destination.open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result['decision']))

if __name__=='__main__':main()
