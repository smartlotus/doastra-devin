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
            times=range(0,n//6*6+1,6); seen={t:{c:centroid(top[t],c) for c in ('green','yellow')} for t in times}
            for t in range(6,n//6*6+1,6):
                past=actions[t-6:t].astype(float); features=[1.,*past[0],*past[-1],*past.mean(axis=0),*(past[3:].mean(axis=0)-past[:3].mean(axis=0))]
                pair=[seen[t-6],seen[t]]; reasons=[]
                for color in ('green','yellow'):
                    if not all(s[color]['available'] for s in pair):reasons.append(color+'_unavailable')
                    elif not .5<=pair[1][color]['count']/pair[0][color]['count']<=2:reasons.append(color+'_count_change')
                vf=None
                if not reasons:
                    g0,g1=[np.asarray(s['green']['xy']) for s in pair]; y0,y1=[np.asarray(s['yellow']['xy']) for s in pair]; vf=np.concatenate((g1-g0,y0-g0,(y1-g1)-(y0-g0)))/224
                truth=[*(block[t].astype(float)-block[t-6]),float(np.linalg.norm(block[t-6].astype(float)-target[t-6])-np.linalg.norm(block[t].astype(float)-target[t]))]
                rows.append(dict(ancestor=e['ancestor'],partition=e['partition'],reset_seed=e['reset_seed'],start=t-6,end=t,action_features=features,visual_features=vf.tolist() if vf is not None else None,pixel_observations=pair,abstention_reasons=reasons,truth=truth))
            del top
        proofs.append(dict(ancestor=e['ancestor'],partition=e['partition'],source_episode=e['source_episode'],path=str(path.relative_to(root))))
    train=[r for r in rows if r['partition']=='train']; diagnostic=[r for r in rows if r['partition']=='validation']; assert (len(train),len(diagnostic))==(945,223)
    eligible=lambda seq:[r for r in seq if not r['abstention_reasons']]
    models=dict(action_all=fit(train,False),action_matched=fit(eligible(train),False),visual_action=fit(eligible(train),True))
    by_root=[]
    for e in manifest['episodes']:
        rr=[r for r in rows if r['ancestor']==e['ancestor']]; ee=eligible(rr)
        by_root.append(dict(ancestor=e['ancestor'],partition=e['partition'],reset_seed=e['reset_seed'],windows=len(rr),eligible=len(ee),abstentions=dict(Counter(reason for r in rr for reason in r['abstention_reasons'])),action_all=metrics(rr,models['action_all'],False),action_matched=metrics(ee,models['action_matched'],False),visual_action=metrics(ee,models['visual_action'],True)))
    result=dict(schema='ab-b-historical-visual-transport-v1',manifest_sha256=sha256(raw).hexdigest(),rules_sha256=sha256((HERE/'RULES_001.md').read_bytes()).hexdigest(),code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_seconds=time.monotonic()-start,max_single_top_array_bytes=max_top,source_episodes=proofs,models=models,root_results=by_root,diagnostic_all=metrics(diagnostic,models['action_all'],False),diagnostic_matched_action=metrics(eligible(diagnostic),models['action_matched'],False),diagnostic_visual_action=metrics(eligible(diagnostic),models['visual_action'],True),windows=rows,new_work=dict(simulation_controls=0,teacher_calls=0,neural_forward_calls=0,neural_training_updates=0,network_calls=0))
    with output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:result[k] for k in ('elapsed_seconds','max_single_top_array_bytes','diagnostic_all','diagnostic_matched_action','diagnostic_visual_action')},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);parser.add_argument('output',type=Path);a=parser.parse_args();run(a.root,a.output)
