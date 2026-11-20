"""Recompute physical endpoints, noise intervention, pairing and budget ledgers."""
import hashlib
from pathlib import Path
import numpy as np
from research.skill_recovery import common, teacher_feature_bridge as bridge
from research import lane_provenance
from . import runner


def audit(cfg,run):
    run=Path(run);rows=[];stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
    groups={};fingerprints={};units={}
    for name in cfg['models']:
        rule,seed=name.rsplit('_',1)
        for reset in cfg['resets']:
            key=name+'|home|'+str(reset['seed']);unit=common.episode_unit(run,'evaluation',key)
            if unit is None:raise ValueError('missing required unit:'+key)
            row,a=unit;n=row['steps'];q=(n+5)//6
            if row['contract_digest']!=cfg['digest'] or row['endpoint_sha256']!=cfg['endpoints'][seed]['sha256']:raise ValueError('unit scientific identity')
            if row['reset_seed']!=reset['seed'] or row['model']!=name or not row['valid']:raise ValueError('unit matrix identity')
            if row['optimizer_updates'] or row['teacher_action_queries']:raise ValueError('forbidden scientific work')
            physical={k[len('initial_physical__'):]:v for k,v in a.items() if k.startswith('initial_physical__')}
            required={'qpos','qvel','act','ctrl','mocap_pos','mocap_quat','qacc_warmstart','time','target_body_position','wrapper_step'}
            if set(physical)!=required:raise ValueError('incomplete physical fingerprint')
            h=hashlib.sha256()
            for k,v in sorted(physical.items()):
                h.update(k.encode());h.update(str(v.dtype).encode());h.update(repr(v.shape).encode());h.update(np.ascontiguousarray(v).tobytes())
            if h.hexdigest()!=reset['initial_state_sha256'] or row['initial_state_sha256']!=h.hexdigest():raise ValueError('physical pairing drift')
            if reset['seed'] in fingerprints:
                for k,v in physical.items():
                    if not np.array_equal(v,fingerprints[reset['seed']][k]):raise ValueError('cross-arm physical arrays differ')
            else:fingerprints[reset['seed']]=physical
            d=np.linalg.norm(a['block_xy']-a['target_xy'],axis=1);yaw=a['yaw_error_deg']
            if len(d)!=n+1 or len(a['action_xy'])!=n or not np.allclose(d,a['dxy'],rtol=0,atol=1e-12):raise ValueError('physical trajectory length/distance')
            if not all(np.isfinite(a[k]).all() for k in a if a[k].dtype.kind in 'fc'):raise ValueError('nonfinite trace')
            hits=np.flatnonzero((d<=.015)&(yaw<=5))
            if bool(len(hits))!=row['success'] or (len(hits) and hits[0]!=n) or (not len(hits) and n!=cfg['max_steps']):raise ValueError('first physical success')
            if row['policy_generations']!=q or len(a['mixture_z'])!=q or not lane_provenance.reconcile(a)['matches']:raise ValueError('H6 provenance/calls')
            if len(row['camera_receipts'])!=q:raise ValueError('camera receipt count')
            for receipt in row['camera_receipts']:
                if len(receipt)!=2:raise ValueError('two frames required')
                for frame in receipt:
                    if set(frame)!=set(('cam_top','cam_side')):raise ValueError('two cameras required')
                    for c in frame.values():
                        if not c['healthy'] or c['std']<cfg['camera_health']['min_std_uint8'] or c['zero_fraction']>cfg['camera_health']['max_zero_fraction']:raise ValueError('camera health')
            chosen=a['mixture_component']
            if chosen.shape!=(q,) or not np.isin(chosen,[0,1,2,3]).all():raise ValueError('invalid categorical indices')
            if not np.array_equal(a['mixture_center']+a['mixture_noise'],a['mixture_sampled']):raise ValueError('sample construction')
            expected=a['mixture_sampled'] if rule=='sample' else a['mixture_center']
            if not np.array_equal(expected.reshape(q,6,2),a['mixture_normalized']):raise ValueError('noise intervention')
            out=stats.unnormalize(a['mixture_normalized']).astype(np.float32)
            if not np.array_equal(out,a['mixture_out']):raise ValueError('physical denormalization')
            for i in range(q):
                executed=a['action_xy'][6*i:min(n,6*i+6)]
                if not np.array_equal(out[i,:len(executed)],executed):raise ValueError('declared action not applied')
            groups.setdefault(seed,[]).append({k:a['mixture_'+k] for k in ('z','logits','logstd','center','component')})
            stem=hashlib.sha256(key.encode()).hexdigest()
            units[key]=common.sha256_file(run/'units/evaluation'/f'{stem}.npz')
            rows.append(row)
    calls=common.read_json(run/'CALLS.json')['attempted'];used=sum(r['policy_generations'] for r in rows)
    if len(rows)!=cfg['episodes'] or not used<=calls<=cfg['max_forward_attempts'] or calls-used>cfg['replay_allowance']:raise ValueError('scientific count/budget')
    gpu=common.read_json(run/'GPU_RECEIPTS.json')
    if not gpu or any(x['compute_device']!='cuda:0' or 'NVIDIA' not in x['gl_vendor'].upper() or 'RTX 5060' not in x['gl_renderer'] for x in gpu):raise ValueError('dedicated GPU proof')
    # A separate frozen-head forward pass verifies that archived centers/logits
    # actually belong to each pinned endpoint. No stochastic draw or training.
    with common.worker_session(run/'audit',stage='G1 saved-conditioning endpoint audit',device='cuda'):
        import torch
        from research.p1_closeout.long_term import build_mixture
        from research.action_effect.model import require_gpu,assert_cuda
        gpu_compute=require_gpu();worst=0.
        for seed,items in groups.items():
            file=cfg['endpoints'][seed]['file']
            if common.sha256_file(file)!=cfg['endpoints'][seed]['sha256']:raise ValueError('endpoint hash')
            head=build_mixture(266,4).to('cuda:0');head.load_state_dict(torch.load(file,map_location='cpu',weights_only=False)['model']);head.eval()
            for item in items:
                with torch.inference_mode():
                    x=torch.as_tensor(item['z'],device='cuda:0');assert_cuda(head,x)
                    logits,means,scale=head.distribution(x)
                recomputed={'logits':logits.cpu().numpy(),'logstd':scale.cpu().numpy(),
                    'center':means.cpu().numpy()[np.arange(len(x)),item['component']]}
                for k,value in recomputed.items():
                    error=float(np.max(np.abs(value-item[k])));worst=max(worst,error)
                    if error>1e-5:raise ValueError('saved forward differs:'+k)
            del head
    effects,reading=runner.decide(cfg,rows)
    original=common.read_json(run/'RESULT.json')
    if original['reading']!=reading or original['effects']!=effects:raise ValueError('registered reading differs')
    return {'status':'PASS','contract_digest':cfg['digest'],'episodes':len(rows),'effects':effects,'reading':reading,
            'summaries':{name:{'n':sum(r['model']==name for r in rows),'successes':sum(r['success'] for r in rows if r['model']==name)} for name in cfg['models']},
            'attempted_calls':calls,'committed_calls':used,'unit_npz_sha256':units,'saved_forward_max_abs_error':worst,
            'audit_gpu':gpu_compute,'optimizer_updates':0,'teacher_queries':0,
            'scope':'paired raw physical/action/camera receipts and independent saved-conditioning endpoint inference;no full RGB replay or population novelty claim'}
