import hashlib
from pathlib import Path
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research import lane_provenance
from . import config,runner

def audit(cfg,run):
    run=Path(run);rows=[];calls=0;groups={};hashes={};fingerprints={}
    for name in cfg['models']:
        seed=name.rsplit('_',1)[1]
        for reset in cfg['resets']:
            key=f'{name}|home|{reset["seed"]}';unit=common.episode_unit(run,'evaluation',key)
            if unit is None:raise ValueError('missing reference unit')
            row,a=unit;n=row['steps'];q=(n+5)//6
            if row['model']!=name or row['reset_seed']!=reset['seed'] or not row['valid'] or row['contract_digest']!=cfg['digest'] or row['endpoint_sha256']!=cfg['endpoints'][seed]['sha256']:raise ValueError('reference scientific identity')
            if row['optimizer_updates'] or row['teacher_queries']:raise ValueError('forbidden reference work')
            physical={k[len('initial_physical__'):]:v for k,v in a.items() if k.startswith('initial_physical__')}
            required={'qpos','qvel','act','ctrl','mocap_pos','mocap_quat','qacc_warmstart','time','target_body_position','wrapper_step'}
            if set(physical)!=required:raise ValueError('full reference physics required')
            h=hashlib.sha256()
            for k,v in sorted(physical.items()):h.update(k.encode());h.update(str(v.dtype).encode());h.update(repr(v.shape).encode());h.update(np.ascontiguousarray(v).tobytes())
            if h.hexdigest()!=reset['initial_state_sha256'] or row['initial_state_sha256']!=h.hexdigest():raise ValueError('reference initial fingerprint')
            if not cfg.get('engineering_only'):
                _,old=common.episode_unit(config.ANCHOR,'evaluation',f'component_center_{seed}|home|{reset["seed"]}')
                if any(not np.array_equal(v,old['initial_physical__'+k]) for k,v in physical.items()):raise ValueError('reference/G1 physical arrays differ')
            d=np.linalg.norm(a['block_xy']-a['target_xy'],axis=1);y=a['yaw_error_deg'];hits=np.flatnonzero((d<=.015)&(y<=5.))
            if len(d)!=n+1 or len(a['action_xy'])!=n or not np.allclose(d,a['dxy'],rtol=0,atol=1e-12):raise ValueError('reference lengths/distance')
            if not np.allclose(np.abs(a['signed_yaw_error_deg']),y,rtol=0,atol=1e-12):raise ValueError('reference signed yaw')
            if bool(len(hits))!=row['success'] or (len(hits) and hits[0]!=n) or (not len(hits) and n!=cfg['max_steps']):raise ValueError('reference first attainment')
            if not all(np.isfinite(v).all() for v in a.values() if v.dtype.kind in 'fc'):raise ValueError('reference nonfinite arrays')
            if not lane_provenance.reconcile(a)['matches'] or row['policy_generations']!=q or len(a['reference_z'])!=q:raise ValueError('reference H6 provenance')
            if len(row['camera_receipts'])!=q or any(not v['healthy'] for r in row['camera_receipts'] for f in r for v in f.values()):raise ValueError('reference camera receipts')
            stats=bridge.ActionStats(common.read_json(Path(cfg['endpoints'][seed]['run'])/'ACTION_STATS.json'))
            if not np.array_equal(stats.unnormalize(a['reference_normalized']).astype(np.float32),a['reference_out']):raise ValueError('reference action coordinates')
            if not np.array_equal(a['reference_out'].reshape(-1,2)[:n],a['action_xy']):raise ValueError('reference applied targets')
            groups.setdefault(seed,[]).append((a['reference_z'],a['reference_normalized']));rows.append(row);calls+=q
            stem=hashlib.sha256(key.encode()).hexdigest();hashes[key]=common.sha256_file(run/'units/evaluation'/f'{stem}.npz')
    attempted=common.read_json(run/'CALLS.json')['attempted']
    if len(rows)!=cfg['episodes'] or not calls<=attempted<=cfg['max_forward_attempts'] or attempted-calls>cfg['replay_allowance']:raise ValueError('reference count/budget')
    receipts=common.read_json(run/'GPU_RECEIPTS.json')
    if not receipts or any(x['compute_device']!='cuda:0' or 'NVIDIA' not in x['gl_vendor'].upper() or 'RTX 5060' not in x['gl_renderer'] for x in receipts):raise ValueError('reference NVIDIA proof')
    worst=0.
    with common.worker_session(run/'audit',stage='reference saved-input head audit',device='cuda'):
        import torch
        from research.action_effect.model import require_gpu,assert_cuda
        gpu=require_gpu()
        for seed,entries in groups.items():
            end=cfg['endpoints'][seed]
            if common.sha256_file(end['file'])!=end['sha256']:raise ValueError('reference endpoint checksum')
            head=bridge.build_head(266,common.read_json(Path(end['run'])/'BRIDGE_CONFIG.json')).to('cuda:0')
            head.load_state_dict(torch.load(end['file'],map_location='cpu',weights_only=False)['head']);head.eval()
            for z,n in entries:
                with torch.inference_mode():x=torch.as_tensor(z,device='cuda:0');assert_cuda(head,x);out=head(x).cpu().numpy()
                error=float(np.max(np.abs(out-n)));worst=max(worst,error)
                if error>1e-5:raise ValueError('reference archived head output differs')
            del head
    effects,reading=runner.decide(cfg,rows)
    result=common.read_json(run/'RESULT.json')
    if result['effects']!=effects or result['reading']!=reading:raise ValueError('reference reading differs')
    return {'status':'PASS','episodes':len(rows),'contract_digest':cfg['digest'],'summaries':{name:{'n':sum(r['model']==name for r in rows),'successes':sum(r['success'] for r in rows if r['model']==name)} for name in cfg['models']},'effects':effects,'reading':reading,'attempted_calls':attempted,'committed_calls':calls,'unit_sha256':hashes,'saved_head_max_abs_error':worst,'audit_gpu':gpu,'optimizer_updates':0,'teacher_queries':0,'scope':'current-pool fixed baseline recipes;not independent confirmation or new method'}
