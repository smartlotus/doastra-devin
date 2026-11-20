from copy import deepcopy
from research.skill_recovery import common
from research.p1_closeout.runtime import Paused
from . import config,compute

def main():
    cfg=deepcopy(config.load());cfg.update(digest='n18-native-engineering-only',seeds=[6101],models=['control_6101','candidate_6101'],episodes=2)
    cfg['train'].update(updates=8,checkpoint_every=4);cfg['caps_hours']={key:1/12 for key in cfg['caps_hours']}
    run=common.ROOT/'.runtime/n18_native_smoke_20261011'
    if (run/'NATIVE_RESULT.json').exists():raise ValueError('preserve completed N18 smoke')
    with common.worker_session(run/'features',stage='N18 native exact feature binding'):feature_result=compute.features(cfg,run/'features')
    initial=[]
    for arm in ('control','candidate'):
        path=run/'training'/f'{arm}_6101'
        with common.worker_session(path,stage='N18 native tiny continuation',device='cuda'):
            if arm=='candidate':
                try:compute.train(cfg,path,6101,arm,pause_after=4)
                except Paused:pass
                else:raise ValueError('N18 candidate pause failed')
            initial.append(compute.train(cfg,path,6101,arm)['initialization'])
    cfg['max_steps']=612
    with common.worker_session(run/'evaluation',stage='N18 native known-state finite serving',device='cuda'):result=compute.evaluate(cfg,run/'evaluation')
    if initial[0]!=initial[1] or result['episodes']!=2:raise ValueError('N18 matched initialization or finite matrix failed')
    receipt={'status':'PASS','scope':'same-input feature reuse, two8-update heads, candidate resume and two600-prefix/12-tail episodes; engineering only',
        'feature_samples':feature_result['samples'],'matched_initialization':True,'episodes_verified':2,'late_state_sha256':result['rows'][0]['late_state_sha256'],'teacher_queries':0}
    common.write_json(run/'NATIVE_RESULT.json',receipt);common.write_json(common.ROOT/'reports/known_endgame_learning_20261011/NATIVE_ACCEPTANCE.json',receipt)
    print('N18 native reuse/matched checkpoint/known-state serving PASS')

if __name__=='__main__':main()
