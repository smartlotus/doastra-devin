"""Fixed old-main and episode-balanced supplement inputs for one data comparison."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PLAN=ROOT/'plans/20261018_same_source_data_learning'
REPORT=ROOT/'reports/same_source_data_learning_20261018'
COLLECT=ROOT/'runs/same_source_demo_availability_20261018'
MAIN=ROOT/'runs/readout_formal_pilot_20261017/BATCH_PLAN.npy'
OLD=ROOT/'plans/20261017_readout_pilot_preparation/FULL_CACHE_CONTRACT.json'
SUPPLEMENT_SEEDS=dict(control=830101,candidate=830102)


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def collection_arrays(folder):
    folder=Path(folder);m=read(folder/'MANIFEST.json');n=m['observation_frames']
    result={cam:np.memmap(folder/(cam+'.u8'),dtype=np.uint8,mode='r',shape=(n,224,224,3))
            for cam in ('cam_top','cam_side')}
    result.update({name:np.load(folder/(name+'.npy'),allow_pickle=False,mmap_mode='r')
                   for name in ('joint_state','action_xy')})
    if result['action_xy'].shape!=(n-1,2) or result['joint_state'].shape!=(n,5):
        raise ValueError('Genuine actions/observations count mismatch')
    return result


def window(arrays,anchor):
    from research.skill_recovery import common
    if anchor<0 or anchor+6>len(arrays['action_xy']) or anchor%6:
        raise ValueError('No complete real H6 target at anchor')
    result=[]
    for t in (max(0,anchor-1),anchor):
        item={cam:np.array(arrays[cam][t],copy=True) for cam in ('cam_top','cam_side')}
        item.update({name:float(v) for name,v in zip(common.STATE_NAMES,arrays['joint_state'][t])})
        result.append(item)
    return result


def inventory():
    result=read(COLLECT/'RESULT.json');audit=read(REPORT.parent/'same_source_demo_availability_20261018/FINAL_SAVED_AUDIT.json')
    if not result['availability_pass'] or audit['status']!='PASS':raise ValueError('Complete source not qualified')
    windows=[];episodes=[]
    for row in result['rows']:
        if not row['usable_demo']:continue
        folder=COLLECT/'attempts'/str(row['reset_seed']);m=read(folder/'MANIFEST.json')
        if m['row']!=row:raise ValueError('Collection result/manifest mismatch')
        entry=dict(episode_id=str(row['reset_seed']),folder=folder.relative_to(ROOT).as_posix(),
                   reset_seed=row['reset_seed'],actual_actions=row['actions'],windows=len(row['legal_H6_anchors']))
        episodes.append(entry)
        windows.extend(dict(episode_id=entry['episode_id'],folder=entry['folder'],anchor=a,
                            reset_seed=row['reset_seed']) for a in row['legal_H6_anchors'])
    if len(episodes)!=5 or len(windows)!=171:raise ValueError('Frozen five-episode171window source differs')
    return episodes,windows


def balanced_plan(windows,seed):
    groups={eid:np.array([i for i,w in enumerate(windows) if w['episode_id']==eid],dtype=np.int64)
            for eid in sorted({w['episode_id'] for w in windows})}
    if any(len(v)==0 for v in groups.values()):raise ValueError('Empty episode')
    rng=np.random.default_rng(seed);ids=list(groups);out=np.empty((3000,16),np.int64)
    for step in range(3000):
        ep=rng.integers(0,len(ids),size=16)
        for j,e in enumerate(ep):
            pool=groups[ids[e]];out[step,j]=pool[int(rng.integers(0,len(pool)))]
    return out


def prepare():
    from research.skill_recovery import common
    PLAN.mkdir(exist_ok=True);REPORT.mkdir(exist_ok=True)
    if (PLAN/'INPUTS.json').exists():raise FileExistsError('Preserve fixed data preparation')
    old=read(OLD);episodes,new=inventory();oldtrain=old['train_windows']
    full=np.load(MAIN,allow_pickle=False);assert full.shape==(3000,64) and full.min()==0 and full.max()==944
    if len(oldtrain)!=945 or len(old['validation_windows'])!=223 or len({x['episode_id'] for x in oldtrain})!=24:
        raise ValueError('Original24/4/945/223 changed')
    arrays=dict(main48=full[:,:48].copy(),control16=balanced_plan(oldtrain,SUPPLEMENT_SEEDS['control']),
                candidate16=balanced_plan(new,SUPPLEMENT_SEEDS['candidate']))
    path=PLAN/'FIXED_BATCH_INDICES.npz'
    with path.open('xb') as f:np.savez(f,**arrays)
    files={str(MAIN):sha(MAIN),str(OLD):sha(OLD),str(COLLECT/'RESULT.json'):sha(COLLECT/'RESULT.json'),
           str(REPORT.parent/'same_source_demo_availability_20261018/FINAL_SAVED_AUDIT.json'):sha(REPORT.parent/'same_source_demo_availability_20261018/FINAL_SAVED_AUDIT.json')}
    for e in episodes:
        folder=ROOT/e['folder'];m=read(folder/'MANIFEST.json');files[str(folder/'MANIFEST.json')]=sha(folder/'MANIFEST.json')
        for name,item in m['files'].items():
            p=folder/name
            if sha(p)!=item['sha256']:raise ValueError('New input drift: '+str(p))
            if name in ('cam_top.u8','cam_side.u8','joint_state.npy','action_xy.npy'):files[str(p)]=item['sha256']
    tokenframes={(w['episode_id'],max(0,w['anchor']+lag)) for w in new for lag in (-1,0)}
    c=dict(status='FIXED_DATA_AND_EXPOSURE_PREPARATION',new_episodes=episodes,new_windows=new,
        old_train=oldtrain,old_validation=old['validation_windows'],main48='Exact first48 columns of previous plain3000x64 uniform-window batch plan; no supplement RNG calls affect it',
        supplement='Independent declared NumPy PCG64 streams; episode uniformly then a legal window uniformly, with replacement',
        supplement_seeds=SUPPLEMENT_SEEDS,batch_indices_sha256=sha(path),source_sha256=files,
        unique_new_control_frames=len(tokenframes),feature_extraction=dict(windows=171,shared_backbone_forwards=171,camera_images=684,
            source_spatial_forwards=342,source_spatial_image_units=1368,
            fixed_new_rechecks=2,additional_shared_backbone_forwards=2,additional_camera_images=8,
            additional_source_spatial_forwards=4,additional_source_spatial_image_units=16),
        predicted_final_diagnostic_windows=4*(945+223+171),training_exposures=4*3000*64,
        old_source_referenced_not_copied=True,failed_episode_excluded_from_supervised_actions='2310180103 remains in collection denominator and costs')
    common.write_json(PLAN/'INPUTS.json',c)
    print(json.dumps(dict(old=945,new=171,new_episodes=5,unique_new_frames=len(tokenframes),diagnostics=c['predicted_final_diagnostic_windows'],fixed_indices_sha256=c['batch_indices_sha256'])))


if __name__=='__main__':prepare()
