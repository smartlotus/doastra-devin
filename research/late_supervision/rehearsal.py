"""Bounded native acquisition-to-serving smoke on an old training-development case."""
from copy import deepcopy
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.p1_closeout.runtime import Paused
from . import config,data,training,evaluation

def main():
    cfg=deepcopy(config.load());cfg.update(digest='n15-native-engineering-only',selection=cfg['selection'][:1],minimum_eligible_labels=1,seeds=[6101],
        models=['control_6101','candidate_6101'],episodes=2)
    cfg['caps_hours']={k:.15 for k in cfg['caps_hours']};cfg['train'].update(updates=8,checkpoint_every=4)
    cfg['pool']={'low':20287007,'high':20287010,'count':1}
    run=common.ROOT/'.runtime/n15_native_rehearsal_20261011'
    if (run/'SMOKE_RESULT.json').exists():raise ValueError('preserve completed rehearsal')
    with common.worker_session(run/'collection',stage='N15 native acquisition pause',device='cuda'):
        try:data.collect(cfg,run/'collection',stop_after=1)
        except Paused:pass
        else:raise ValueError('native collection pause did not reach committed boundary')
    cycle_control.request_pause(run/'collection',note='isolated committed-boundary STOP')
    cycle_control.resume(run/'collection',note='isolated exact native collection resume')
    with common.worker_session(run/'collection',stage='N15 native acquisition resume',device='cuda'):
        collection=data.collect(cfg,run/'collection')
    if not collection['qualified']:raise ValueError('isolated known teacher recovery unexpectedly unqualified')
    with common.worker_session(run/'features',stage='N15 native real-input feature extraction',device='cuda'):features=data.features(cfg,run/'features')
    with common.worker_session(run/'pool',stage='N15 native old-state smoke materialization',device='cuda'):evaluation.materialize(cfg,run/'pool')
    results=[]
    for arm in ('control','candidate'):
        path=run/'training'/f'{arm}_6101'
        with common.worker_session(path,stage='N15 native tiny ordinary continuation',device='cuda'):
            if arm=='candidate':
                try:training.train(cfg,path,6101,arm,pause_after=4)
                except Paused:pass
                else:raise ValueError('native training pause failed')
            results.append(training.train(cfg,path,6101,arm))
    cfg['max_steps']=12
    with common.worker_session(run/'evaluation',stage='N15 native finite student serving',device='cuda'):served=evaluation.evaluate(cfg,run/'evaluation')
    receipt={'status':'PASS','scope':'isolated one teacher recovery, genuine saved inputs/features, two8-update heads and two12-step forwards; not learning evidence',
        'collection':{'eligible_labels':collection['eligible_labels'],'teacher_calls':collection['teacher_query_ledger']},'features':features,
        'initializations_match':results[0]['initialization']==results[1]['initialization'],'served_episodes':served['episodes']}
    if not receipt['initializations_match'] or served['episodes']!=2:raise ValueError('native matched initialization/serving failure')
    common.write_json(run/'SMOKE_RESULT.json',receipt);common.write_json(common.ROOT/'reports/late_supervision_20261011/NATIVE_REHEARSAL.json',receipt)
    print('N15 native data/feature/checkpoint/finite serving PASS',receipt['collection'])

if __name__=='__main__':main()
