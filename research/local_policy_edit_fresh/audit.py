from pathlib import Path
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research import lane_provenance
from research.local_policy_edit.model import Patch as BasePatch
from research.local_policy_edit_v2.model import Patch as EditPatch
from . import config,runner


def main():
    cfg=config.load();config.validate(cfg)
    state=common.read_json(config.RUN/'PIPELINE_STATE.json')
    if state['status']!='COMPLETE' or common.owner_alive(config.RUN):raise ValueError('released complete fresh matrix required')
    rows=[];expected={r['seed']:r for r in cfg['resets']};stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
    with np.load(cfg['patch_file'],allow_pickle=False) as f:bank={k:f[k] for k in f.files}
    for name in cfg['models']:
        arm,seed=name.rsplit('_',1);patch=(BasePatch if arm=='base' else EditPatch)(bank,int(seed))
        for reset,r in expected.items():
            row,a=common.episode_unit(config.RUN/'evaluation','evaluation',f'{name}|home|{reset}')
            n=row['steps'];d=np.linalg.norm(a['block_xy']-a['target_xy'],axis=1);hits=np.flatnonzero((d<=.015)&(a['yaw_error_deg']<=5))
            if row['initial_state_sha256']!=r['initial_state_sha256'] or row['base_sha256']!=cfg['base'][seed]['sha256'] or row['contract_digest']!=cfg['digest']:raise ValueError('fresh paired identity')
            if not row['valid'] or not lane_provenance.reconcile(a)['matches'] or not np.allclose(d,a['dxy'],atol=1e-12,rtol=0):raise ValueError('fresh physical/action validity')
            if bool(len(hits))!=row['success'] or (len(hits) and hits[0]!=n) or (not len(hits) and n!=1000):raise ValueError('fresh first simultaneous success differs')
            if row['policy_generations']!=(n+5)//6 or len(a['edit_z'])!=row['policy_generations']:raise ValueError('fresh H6/call count differs')
            for i,(z,b) in enumerate(zip(a['edit_z'],a['edit_base'])):
                pred,info=patch.apply(z,b,arm);out=stats.unnormalize(pred).astype(np.float32)
                if not np.array_equal(pred,a['edit_prediction'][i]) or not np.array_equal(out,a['edit_out'][i]):raise ValueError('fresh residual/gate reconstruction')
                actual=a['action_xy'][i*6:min(n,(i+1)*6)]
                if not np.array_equal(out[:len(actual)],actual):raise ValueError('fresh command not executed')
            if not all(v['healthy'] for frames in row['camera_receipts'] for f in frames for v in f.values()):raise ValueError('fresh camera health')
            rows.append(row)
    calls=common.read_json(config.RUN/'evaluation/CALLS.json')['attempted'];used=sum(r['policy_generations'] for r in rows)
    if not used<=calls<=cfg['max_forward_attempts'] or calls-used>cfg['replay_allowance']:raise ValueError('fresh scientific counts')
    result={'status':'PASS','episodes':len(rows),'reading':runner.decide(cfg,rows),'actual_calls':calls,'committed_calls':used,
        'summaries':{n:{'successes':sum(r['success'] for r in rows if r['model']==n),'n':20} for n in cfg['models']},
        'teacher_queries':0,'optimizer_updates':0,'contract_digest':cfg['digest'],'scope':'new physical reset pairing and saved-evidence/gate audit;two retained heads,not new training cohorts;RGB receipts not all pixels'}
    common.write_json(config.REPORT/'RAW_AUDIT.json',result);print('Fresh raw audit PASS:',len(rows),result['reading']['reading']);return result
