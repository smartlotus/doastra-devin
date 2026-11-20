"""ACT adapter for the exact FTE24/4 simulated demonstrations, no default dataset."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/fte_paper_act_baseline_20261017'
SPLIT=ROOT/'runs/fte_bridge_20261007/FTE_SPLIT.json'
MATERIAL=ROOT/'runs/rbc_teacher_rollouts_20261006/material'
KEYS=('cam_top','cam_side','joint_state','action_xy')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def normalize(values,stat):
    return (values-np.asarray(stat['mean'],dtype=np.float32))/np.asarray(stat['std'],dtype=np.float32)


def unnormalize(values,stat):
    return values*np.asarray(stat['std'],dtype=np.float32)+np.asarray(stat['mean'],dtype=np.float32)


def action_window(actions,t,steps,chunk_size=16):
    if not 0<=t<steps or steps>len(actions):raise ValueError('Invalid executed-action anchor')
    indices=np.arange(t,t+chunk_size)
    return np.asarray(actions[np.minimum(indices,steps-1)],dtype=np.float32).copy(),indices>=steps


def observation_numpy(images,joints,stats):
    mean=np.asarray(stats['images']['mean'],dtype=np.float32)[:,None,None]
    std=np.asarray(stats['images']['std'],dtype=np.float32)[:,None,None]
    out={}
    for camera in ('cam_top','cam_side'):
        raw=np.asarray(images[camera])
        if raw.dtype!=np.uint8 or raw.shape!=(224,224,3):raise ValueError('Actual RGB224 observation differs')
        out['observation.images.'+camera]=(raw.astype(np.float32).transpose(2,0,1)/255.-mean)/std
    joints=np.asarray(joints,dtype=np.float32)
    if joints.shape!=(5,) or not np.isfinite(joints).all():raise ValueError('Actual5joint observation differs')
    out['observation.state']=normalize(joints,stats['state'])
    return out


def prepare():
    import time
    start=time.monotonic();split=json.loads(SPLIT.read_text(encoding='utf8'))
    if len(split['train'])!=24 or len(split['validation'])!=4:raise ValueError('Expected exactFTE24/4')
    rows=[];train_state=[];train_action=[];identities={str(SPLIT):sha(SPLIT)}
    train_ids={v['episode_id'] for v in split['train']};validation_ids={v['episode_id'] for v in split['validation']}
    if train_ids&validation_ids:raise ValueError('Episode split leakage')
    for part in ('train','validation'):
        for item in sorted(split[part],key=lambda x:x['episode_id']):
            if time.monotonic()-start>300:raise TimeoutError('300second ACT source preparation cap')
            folder=MATERIAL/item['episode_id'];steps=item['steps']
            arrays={k:np.load(folder/(k+'.npy'),mmap_mode='r',allow_pickle=False) for k in KEYS}
            for camera in ('cam_top','cam_side'):
                if arrays[camera].dtype!=np.uint8 or arrays[camera].shape[1:]!=(224,224,3) or len(arrays[camera])<steps:
                    raise ValueError('Camera identity/shape/dtype differs')
            if arrays['joint_state'].shape[1:]!=(5,) or arrays['action_xy'].shape[1:]!=(2,) or min(len(arrays['joint_state']),len(arrays['action_xy']))<steps:
                raise ValueError('Joint/action shape differs')
            if not np.isfinite(arrays['joint_state'][:steps]).all() or not np.isfinite(arrays['action_xy'][:steps]).all():
                raise ValueError('Nonfinite executed input')
            files={k:sha(folder/(k+'.npy')) for k in KEYS}
            identities.update({str(folder/(k+'.npy')):v for k,v in files.items()})
            rows.append(dict(episode_id=item['episode_id'],split=part,steps=steps,condition=item['condition'],
                reset_seed=item['reset_seed'],folder=str(folder),files_sha256=files,
                source_array_lengths={k:len(a) for k,a in arrays.items()},
                legal_anchor_count=steps,excluded_terminal_observation_count=len(arrays['cam_top'])-steps,
                terminal_action_rows_excluded=len(arrays['action_xy'])-steps))
            if part=='train':
                train_state.append(np.array(arrays['joint_state'][:steps],dtype=np.float64))
                train_action.append(np.array(arrays['action_xy'][:steps],dtype=np.float64))
    stats={}
    for key,values in [('state',train_state),('action',train_action)]:
        a=np.concatenate(values);stats[key]=dict(mean=a.mean(0).tolist(),std=np.maximum(a.std(0),1e-6).tolist(),
            min=a.min(0).tolist(),max=a.max(0).tolist(),count=len(a),source='train executed rows only; no validation/test')
    stats['images']=dict(mean=[.485,.456,.406],std=[.229,.224,.225],source='fixed ImageNet initialization convention, not heldout estimated')
    manifest=dict(schema='short01-exactFTE-ACT-source-v1',train_episode_ids=sorted(train_ids),validation_episode_ids=sorted(validation_ids),
        rows=rows,stats=stats,raw_action_semantics='absolute planar mocap XY targets in meters, not joint or relative actions',
        camera_order=['cam_top','cam_side'],camera_source='uint8 RGB224; one currentframe per camera, no silent history stacking',
        chunk_size=16,execution_horizon=6,temporal_ensembling=None,
        native_window_counts={part:sum(r['steps'] for r in rows if r['split']==part) for part in ('train','validation')},
        fte_legal_windows=dict(train=945,validation=223),
        note='Same24/4trajectories, differentnativeanchor/horizon count; no dataset-size or temporal-interface equivalence claim',
        source_hashes=identities,elapsed_s=time.monotonic()-start,no_training_forward_render_physics=True)
    target=REPORT/'ACT_DATA_MANIFEST.json'
    with target.open('x',encoding='utf8') as f:json.dump(manifest,f,indent=2);f.write('\n')
    print(json.dumps(dict(status='PREPARED_EXACT_FTE24_4',native_window_counts=manifest['native_window_counts'],
                         files_hashed=len(identities),elapsed_s=manifest['elapsed_s']),indent=2))


class Dataset:
    def __init__(self,manifest,split):
        self.manifest=manifest;self.rows=[v for v in manifest['rows'] if v['split']==split]
        self.stats=manifest['stats'];self.arrays=[]
        for row in self.rows:
            folder=Path(row['folder'])
            self.arrays.append({k:np.load(folder/(k+'.npy'),mmap_mode='r',allow_pickle=False) for k in KEYS})
    def batch_numpy(self,indices):
        out={k:[] for k in ('observation.images.cam_top','observation.images.cam_side','observation.state','action','action_is_pad')}
        for episode,t in indices:
            row=self.rows[episode];a=self.arrays[episode];steps=row['steps']
            if not 0<=t<steps:raise ValueError('Anchor outside executedsource')
            normalized=observation_numpy({camera:a[camera][t] for camera in ('cam_top','cam_side')},a['joint_state'][t],self.stats)
            for key,value in normalized.items():out[key].append(value)
            actions,pad=action_window(a['action_xy'],t,steps,self.manifest['chunk_size'])
            out['action'].append(normalize(actions,self.stats['action']));out['action_is_pad'].append(pad)
        return {key:np.stack(value) for key,value in out.items()}
    def batch(self,indices,device):
        import torch
        return {key:torch.from_numpy(value).to(device) for key,value in self.batch_numpy(indices).items()}


if __name__=='__main__':prepare()
