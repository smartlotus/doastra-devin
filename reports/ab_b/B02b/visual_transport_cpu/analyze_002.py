"""Read bounded historical NPZs and compare past-block observation features."""
import argparse
from collections import Counter
from hashlib import sha256, file_digest
import json
from pathlib import Path
import time
import numpy as np

HERE = Path(__file__).resolve().parent

def centroid(image, color):
    r,g,b = [image[:,:,i].astype(np.float32) for i in range(3)]
    mask = (g>=60)&(g>=1.3*r)&(g>=1.2*b) if color=='green' else (r>=100)&(g>=100)&(b<=.7*np.minimum(r,g))&(r>=.7*g)&(r<=1.4*g)
    y,x=np.nonzero(mask); count=len(x)
    return dict(count=count,available=25<=count<=10000,xy=[float(x.mean()),float(y.mean())] if count else None)

def fit(rows, augmented):
    counts=Counter(r['ancestor'] for r in rows)
    x=np.asarray([r['action_features']+(r['visual_features'] if augmented else []) for r in rows]); y=np.asarray([r['truth'] for r in rows])
    w=np.asarray([1/np.sqrt(counts[r['ancestor']]) for r in rows])
    coef,_,rank,singular=np.linalg.lstsq(x*w[:,None],y*w[:,None],rcond=1e-10)
    return dict(coefficients=coef.tolist(),rank=int(rank),singular_values=singular.tolist(),training_windows=len(rows),training_roots=len(counts))

def metrics(rows, model, augmented):
    if not rows:return None
    y=np.asarray([r['truth'] for r in rows]); x=np.asarray([r['action_features']+(r['visual_features'] if augmented else []) for r in rows]); p=x@np.asarray(model['coefficients'])
    norm=np.linalg.norm(y[:,:2],axis=1); pred=np.linalg.norm(p[:,:2],axis=1)
    sign=lambda z:np.where(z>=.001,1,np.where(z<=-.001,-1,0))
    a,b=sign(y[:,2]),sign(p[:,2])
    return dict(windows=len(rows),mean_displacement_error_mm=float(np.linalg.norm(p[:,:2]-y[:,:2],axis=1).mean()*1000),progress_mae_mm=float(np.abs(p[:,2]-y[:,2]).mean()*1000),true_translation_windows=int(sum(norm>=.001)),translation_misses=int(sum((norm>=.001)&(pred<.001))),true_stationary_windows=int(sum(norm<.001)),translation_false_positives=int(sum((norm<.001)&(pred>=.001))),nonneutral_truth_progress=int(sum(a!=0)),opposite_progress_signs=int(sum(a*b==-1)),all_progress_sign_mismatches=int(sum(a!=b)),progress_sign_confusion={f'{i},{j}':int(sum((a==i)&(b==j))) for i in (-1,0,1) for j in (-1,0,1)})

def run(root,output):
    start=time.monotonic(); manifest_path=root/'.runtime/ops_ab_b_b02a/reports/ab_b/B02a/BOTTLENECK_INPUT_BYTES_001.json'; raw=manifest_path.read_bytes(); manifest=json.loads(raw)
    assert len(manifest['episodes'])==28 and Counter(r['partition'] for r in manifest['episodes'])==dict(train=24,validation=4)
    rows=[]; proofs=[]; max_top=0
    for e in manifest['episodes']:
        folder=root/e['relative_material']; path=folder/'episode.npz'
        with path.open('rb') as stream: digest=file_digest(stream,'sha256').hexdigest()
        assert dict(bytes=path.stat().st_size,sha256=digest)==e['source_episode']
        with np.load(path,allow_pickle=False) as source:
            top=source['cam_top']; actions=source['action_xy']; block=source['block_xy']; target=source['target_xy']; joints=source['joint_state']
            n=e['steps']; assert top.shape==(n+1,224,224,3) and top.dtype==np.uint8 and actions.shape==(n+1,2) and block.shape==target.shape==(n+1,2) and joints.shape==(n+1,5)
            assert e['h6_windows']==n//6 and sha256(np.ascontiguousarray(actions[:n//6*6]).tobytes()).hexdigest()==e['executed_h6_label_sha256']
            max_top=max(max_top,top.nbytes)
            times=sorted({i for t in range(6,n//6*6+1,6) for i in (t-6,t-1,t)}); seen={t:{c:centroid(top[t],c) for c in ('green','yellow')} for t in times}
            for t in range(6,n//6*6+1,6):
                past=actions[t-6:t].astype(float); features=[1.,*past[0],*past[-1],*past.mean(axis=0),*(past[3:].mean(axis=0)-past[:3].mean(axis=0))]
                variants={}
                for mode,previous in [('adjacent',t-1),('memory',t-6)]:
                    pair=[seen[previous],seen[t]]; reasons=[]
                    for color in ('green','yellow'):
                        if not all(z[color]['available'] for z in pair): reasons.append(color+'_unavailable')
                        elif not .5<=pair[1][color]['count']/pair[0][color]['count']<=2: reasons.append(color+'_count_change')
                    vf=None
                    if not reasons:
                        g0,g1=[np.asarray(z['green']['xy']) for z in pair]; y0,y1=[np.asarray(z['yellow']['xy']) for z in pair]
                        vf=np.concatenate((g1-g0,y0-g0,(y1-g1)-(y0-g0)))/224
                    variants[mode]=dict(visual_features=vf.tolist() if vf is not None else None,pixel_observations=pair,abstention_reasons=reasons)
                truth=[*(block[t].astype(float)-block[t-6]),float(np.linalg.norm(block[t-6].astype(float)-target[t-6])-np.linalg.norm(block[t].astype(float)-target[t]))]
                rows.append(dict(ancestor=e['ancestor'],partition=e['partition'],reset_seed=e['reset_seed'],start=t-6,end=t,action_features=features,truth=truth,variants=variants))
            del top
        proofs.append(dict(ancestor=e['ancestor'],partition=e['partition'],source_episode=e['source_episode'],path=str(path.relative_to(root))))
    train=[r for r in rows if r['partition']=='train']; diagnostic=[r for r in rows if r['partition']=='validation']; assert (len(train),len(diagnostic))==(945,223)
    def subset(seq,mode,common=False):
        return [r | r['variants'][mode] for r in seq if not r['variants'][mode]['abstention_reasons'] and (not common or all(not v['abstention_reasons'] for v in r['variants'].values()))]
    all_model=fit(train,False); comparisons={}; root_results=[]
    for common in (False,True):
        label='common' if common else 'own'
        for mode in ('adjacent','memory'):
            tr=subset(train,mode,common); va=subset(diagnostic,mode,common)
            baseline=fit(tr,False); augmented=fit(tr,True)
            comparisons[label+'_'+mode]=dict(eligible_train=len(tr),eligible_diagnostic=len(va),action_model=baseline,visual_model=augmented,action=metrics(va,baseline,False),visual=metrics(va,augmented,True))
    for e in manifest['episodes']:
        rr=[r for r in rows if r['ancestor']==e['ancestor']]; detail={}
        for name,c in comparisons.items():
            group,mode=name.split('_'); ee=subset(rr,mode,group=='common')
            detail[name]=dict(eligible=len(ee),action=metrics(ee,c['action_model'],False),visual=metrics(ee,c['visual_model'],True))
        root_results.append(dict(ancestor=e['ancestor'],partition=e['partition'],reset_seed=e['reset_seed'],windows=len(rr),comparisons=detail,abstentions={mode:dict(Counter(reason for r in rr for reason in r['variants'][mode]['abstention_reasons'])) for mode in ('adjacent','memory')}))
    result=dict(schema='ab-b-historical-visual-transport-v2',manifest_sha256=sha256(raw).hexdigest(),rules_sha256={f:sha256((HERE/f).read_bytes()).hexdigest() for f in ('RULES_001.md','RULES_002.md')},code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_seconds=time.monotonic()-start,max_single_top_array_bytes=max_top,source_episodes=proofs,all_action_model=all_model,all_action_diagnostic=metrics(diagnostic,all_model,False),comparisons=comparisons,root_results=root_results,windows=rows,new_work=dict(simulation_controls=0,teacher_calls=0,neural_forward_calls=0,neural_training_updates=0,network_calls=0))
    with output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:result[k] for k in ('elapsed_seconds','max_single_top_array_bytes','all_action_diagnostic','comparisons')},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);parser.add_argument('output',type=Path);a=parser.parse_args();run(a.root,a.output)
