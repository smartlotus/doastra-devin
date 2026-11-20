from copy import deepcopy
from pathlib import Path
import time
from research.skill_recovery import common,cycle_control
from . import config,runner
def main():
 cfg=deepcopy(config.build());cfg.update(digest='n29-native-engineering-only',engineering_only=True,continuation_steps=12,max_teacher_calls=2,scheduled_max_calls=1)
 run=config.ROOT/'.runtime/n29_native_20261012_r2';child=run/'evaluation'
 if (run/'NATIVE_RESULT.json').exists():raise ValueError('native evidence retained')
 common.write_json(run/'request.json',cfg);start=time.monotonic()
 with common.worker_session(run/'bank',stage='N29 native bank',device='cuda'):runner.bank(cfg,run/'bank')
 with common.worker_session(child,stage='N29 native teacher query',device='cuda'):runner.evaluate(cfg,child)
 result=common.read_json(child/'RESULT.json')
 if result['teacher_action_queries']<1:raise ValueError('native teacher call missing')
 proof={'status':'PASS','runtime_sources':config.sources(),'bank_before_query':True,'teacher_queries':result['teacher_action_queries'],'zero_training':True,'zero_new_resets':True,'wall_seconds':time.monotonic()-start,'run':str(run),'scope':'native bank/one DDPM100 query; engineering only'}
 common.write_json(run/'NATIVE_RESULT.json',proof);common.write_json(config.NATIVE,proof);print('N29 NATIVE BANK/TEACHER PASS',proof['wall_seconds'])
if __name__=='__main__':main()
