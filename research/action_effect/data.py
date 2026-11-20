from pathlib import Path
import hashlib
import numpy as np
from research.skill_recovery import common
from research import lane_provenance
from research.shared_cut import config as prior
from . import config


def split_resets(seeds,exclude=20310020):
    ids=sorted(set(int(s) for s in seeds)-{exclude})
    if len(ids)!=19:raise ValueError('expected19 non-heldout resets')
    return ids[3:],ids[:3]


def progress_value(distance,yaw):
    return np.log1p(np.maximum(np.asarray(distance)/.015,np.asarray(yaw)/5.))


def transition_arrays(a,*,mean,scale):
    steps=len(a['action_xy']);n=len(a['edit_z']);starts=np.arange(n,dtype=np.int64)*6;ends=np.minimum(starts+6,steps)
    if not np.array_equal(a['replan_steps'],starts) or np.any(ends<=starts):raise ValueError('transition H6 boundaries')
    if a['edit_prediction'].shape!=(n,6,2) or a['edit_z'].shape!=(n,266):raise ValueError('proposed-feature shape')
    x=np.concatenate([((a['edit_z'].astype(np.float64)-mean)/scale).astype(np.float32),a['edit_prediction'].reshape(n,12)],axis=1)
    y=(progress_value(a['dxy'][ends],a['yaw_error_deg'][ends])-progress_value(a['dxy'][starts],a['yaw_error_deg'][starts])).astype(np.float32)
    lengths=ends-starts;masks=(np.arange(6)[None,:]<lengths[:,None]).astype(np.uint8)
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('nonfinite supervised transition')
    return x,y,starts,lengths,masks


def compile_data():
    target=config.REPORT/'TRANSITIONS.npz';receipt=config.REPORT/'DATA_MANIFEST.json'
    if target.exists() or receipt.exists():raise ValueError('existing compiled dataset retained')
    cfg=prior.load();prior.validate(cfg)
    fresh=common.read_json(common.ROOT/'plans/20261013_local_policy_edit_fresh/CONTRACT.json')
    audit=common.read_json(common.ROOT/'reports/local_policy_edit_fresh_20261013/RAW_AUDIT.json')
    if audit['status']!='PASS':raise ValueError('completed source raw audit required')
    train,validation=split_resets([r['seed'] for r in fresh['resets']])
    with np.load(fresh['patch_file'],allow_pickle=False) as f:mean=f['mean'];scale=f['scale']
    sources={};parts={k:[] for k in ('x','y','reset','model','start','length','mask')};units=[];models={name:i for i,name in enumerate(fresh['models'])}
    excluded=[]
    for name in fresh['models']:
        for reset in fresh['resets']:
            sid=reset['seed'];key=f'{name}|home|{sid}'
            row,a=common.episode_unit(common.ROOT/'runs/local_policy_edit_fresh_20261013/evaluation','evaluation',key)
            if row['contract_digest']!=fresh['digest'] or row['initial_state_sha256']!=reset['initial_state_sha256'] or not row['valid'] or not lane_provenance.reconcile(a)['matches']:raise ValueError('source identity/actions')
            if not np.allclose(np.linalg.norm(a['block_xy']-a['target_xy'],axis=1),a['dxy'],atol=1e-12,rtol=0):raise ValueError('source distance differs')
            if not all(v['healthy'] for fs in row['camera_receipts'] for frame in fs for v in frame.values()):raise ValueError('source camera health')
            hits=np.flatnonzero((a['dxy']<=.015)&(a['yaw_error_deg']<=5))
            if bool(len(hits))!=row['success'] or (len(hits) and hits[0]!=row['steps']):raise ValueError('source first success')
            stem=hashlib.sha256(key.encode()).hexdigest()
            for ext in ('.json','.npz'):
                p=common.ROOT/'runs/local_policy_edit_fresh_20261013/evaluation/units/evaluation'/f'{stem}{ext}'
                sources[str(p)]=common.sha256_file(p)
            if sid==20310020:excluded.append(key);continue
            x,y,start,length,mask=transition_arrays(a,mean=mean,scale=scale)
            for k,v in [('x',x),('y',y),('reset',np.full(len(y),sid,dtype=np.int64)),('model',np.full(len(y),models[name],dtype=np.int64)),('start',start),('length',length),('mask',mask)]:parts[k].append(v)
            units.append({'model':name,'reset':sid,'transitions':len(y),'terminal_length':int(length[-1]),'split':'train' if sid in train else 'validation'})
    arrays={k:np.concatenate(v) for k,v in parts.items()}
    arrays['is_train']=np.isin(arrays['reset'],train);arrays['mean']=mean;arrays['scale']=scale
    ys=arrays['y'][arrays['is_train']]
    norm={'mean':float(ys.mean(dtype=np.float64)),'scale':max(float(ys.std(dtype=np.float64)),1e-3)}
    common.atomic_npz(target,**arrays)
    # Held-out proposal inputs contain no physical label coordinates.
    s=cfg['states'][0];_,cache=common.episode_unit(s['bank_run'],'first_prediction','common_input')
    from research.shared_cut.model import Patch
    with np.load(cfg['patch_file'],allow_pickle=False) as f:patch=Patch({k:f[k] for k in f.files},6102)
    one,_=patch.apply(cache['z'],cache['base'],'one',first=True)
    held=np.stack([np.concatenate([((cache['z']-mean)/scale).astype(np.float32),b.reshape(12)]) for b in (cache['base'],one)])
    common.atomic_npz(config.REPORT/'HELDOUT.npz',x=held)
    out={'status':'PASS_COMPILED','source_contract':fresh['digest'],'source_episodes':120,'retained_episodes':len(units),
         'train_resets':train,'validation_resets':validation,'excluded_reset':20310020,'excluded_source_keys':excluded,
         'transitions':len(arrays['y']),'train_transitions':int(arrays['is_train'].sum()),'validation_transitions':int((~arrays['is_train']).sum()),
         'model_ids':models,'units':units,'label_normalization':norm,'source_files':sources,
         'dataset_sha256':common.sha256_file(target),'heldout_sha256':common.sha256_file(config.REPORT/'HELDOUT.npz'),
         'scope':'extra archived learner transitions/physical-supervised labels;no new RGB dataset,teacher labels or actor gradient'}
    common.write_json(receipt,out);print({k:out[k] for k in ('transitions','train_transitions','validation_transitions','train_resets','validation_resets')});return out
