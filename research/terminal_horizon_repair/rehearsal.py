"""Native replay admission: one 600-step prefix, ten endpoint tail steps."""
from copy import deepcopy
from research.skill_recovery import common
from research.p1_closeout.runtime import Paused
from . import config, evaluation

def main():
    cfg=deepcopy(config.load())
    run=common.ROOT/'.runtime/n21_prefix_repair_native_20261012'
    if (run/'NATIVE_RESULT.json').exists():
        raise ValueError('completed native evidence retained')
    cfg['digest']='n21-native-replay-only'
    cfg['models']=['control_6101']; cfg['max_steps']=610
    with common.worker_session(run, stage='N21 native prefix repair', device='cuda'):
        try: evaluation.evaluate(cfg,run,stop_after=1)
        except Paused: pass
        else: raise ValueError('engineering episode boundary not observed')
    row,a=common.episode_unit(run,'evaluation','control_6101')
    if row['steps']!=610 or row['late_state_sha256']!=cfg['late_state_sha256']:
        raise ValueError('native paired late state not established')
    report={'status':'PASS','scope':'engineering-only 600-prefix/ten-tail forward; not scientific evidence',
            'run':str(run),'late_state_sha256':row['late_state_sha256'],
            'prefix_steps':600,'teacher_action_queries':0,'training_updates':0,
            'raw_action_reconstruction_max_error':row['provenance']['max_abs_error'],
            'scientific_cap_seconds':1200,'original_budget_retained':True}
    common.write_json(run/'NATIVE_RESULT.json',report)
    common.write_json(common.ROOT/'reports/terminal_execution_diagnostic_20261012/NATIVE_REPAIR_VERIFICATION.json',report)
    print('N21 NATIVE PREFIX REPAIR PASS')

if __name__=='__main__': main()
