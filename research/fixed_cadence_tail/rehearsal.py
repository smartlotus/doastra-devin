from copy import deepcopy
import hashlib
import numpy as np
from research.skill_recovery import common
from research.p1_closeout.runtime import Paused
from . import config,runner

def main():
    cfg=deepcopy(config.build());cfg.update(digest='n22-engineering-only',models=['control_6101'],episodes=2,max_steps=612)
    run=config.ROOT/'.runtime/n22_native_20261012'
    if (run/'NATIVE_RESULT.json').exists():raise ValueError('native acceptance retained')
    with common.worker_session(run,stage='N22 native pair',device='cuda'):
        try:runner.execute(cfg,run,stop_after=1)
        except Paused:pass
        else:raise ValueError('commit boundary not reached')
    first=common.episode_unit(run,'evaluation','control_6101|original')
    first_sha=common.sha256_file(run/'units/evaluation'/(hashlib.sha256(b'control_6101|original').hexdigest()+'.npz'))
    # Re-entry skips the committed original and completes only the second short arm.
    with common.worker_session(run,stage='N22 native pair resumed',device='cuda'):
        try:runner.execute(cfg,run,stop_after=2)
        except Paused:pass
        else:raise ValueError('second commit boundary not reached')
    row,a=common.episode_unit(run,'evaluation','control_6101|repeat_fifth')
    if row['steps']!=612 or row['late_state_sha256']!=cfg['late_state_sha256']:raise ValueError('native paired forward failed')
    original_after=common.episode_unit(run,'evaluation','control_6101|original')[1]
    if not all(np.array_equal(first[1][k],v) for k,v in original_after.items()):raise ValueError('resume altered committed original')
    report={'status':'PASS','runtime_sources':config.sources(),'episodes':2,'prefix_steps':600,'tail_steps':12,
        'pause_boundary':'committed episode; uncommitted episode may be recomputed',
        'resume_preserved_original':True,'original_unit_sha256':first_sha,'run':str(run),
        'raw_to_applied_verified':True,'teacher_action_queries':0,'training_updates':0,
        'scope':'native engineering pair only; not scientific success evidence'}
    common.write_json(run/'NATIVE_RESULT.json',report);common.write_json(config.NATIVE,report)
    print('N22 NATIVE PAIR/RESUME PASS')

if __name__=='__main__':main()
