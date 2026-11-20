"""ACT exact-source imitation preparation and scoring. No provider or native calls.

`prepare` is CPU only. `run_loaded` is an inference kernel for an existing qualified
owner: it does not load models, provision resources, or resume historical runs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'reports/project_status_20261028/act_resume_science019'
INDEX = ROOT/'reports/project_status_20261028/act_expert_projection001/SOURCE_INDEX.json'
DATA = ROOT/'research/pusht_formal_act_20261024/data_manifest.json'
CONFIG = ROOT/'reports/pusht_formal_eval_20261024/suffix001/run/RETURNED/CONFIG.json'
GROUPS = {'offset0': [0], 'offset1_5': list(range(1,6)), 'offset6_15': list(range(6,16))}
MODELS = ['24_7101','96_7101','24_7102','96_7102']

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''): h.update(b)
    return h.hexdigest()

def read(path): return json.loads(Path(path).read_bytes())
def require(ok, message):
    if not ok: raise ValueError(message)

def save(name, value):
    OUT.mkdir(exist_ok=True)
    with (OUT/name).open('x',encoding='utf8') as f:
        json.dump(value,f,indent=2,allow_nan=False); f.write('\n')

def metrics(prediction, labels, std):
    """Only actual outgoing labels; never padded terminal labels in denominators."""
    p=np.asarray(prediction,dtype=float); y=np.asarray(labels,dtype=float)
    require(p.shape==(16,2) and 0<len(y)<=16 and y.shape==(len(y),2), 'H16 prediction / actual suffix')
    std=np.asarray(std,dtype=float)
    require(std.shape==(2,) and np.isfinite(std).all() and (std>0).all(), 'Action scales')
    require(np.isfinite(p).all() and np.isfinite(y).all(), 'Finite commands')
    result={}
    for name,offsets in GROUPS.items():
        valid=[j for j in offsets if j<len(y)]
        error=p[valid]-y[valid]
        result[name]=dict(valid_vectors=len(valid),
            mean_l2_mm=float(np.linalg.norm(error,axis=1).mean()*1000) if valid else None,
            normalized_l1=float(np.abs(error/std).mean()) if valid else None)
    return result

def prepare():
    require(sha(INDEX)=='899dc3afd6cc204875abe1cf4ac62670323fa053feb565f865e3f824bf9c73af','Fixed source index')
    require(sha(DATA)=='b20b551eadb3f385c5a3a00e83deec553a913a8ce64a2cd8b4f1fb2fb0ed4304','Original data manifest')
    index,data,config=read(INDEX),read(DATA),read(CONFIG)
    selected=data['data']['small_episode_ids']
    require(set(selected)==set(index['base24_roots']) and len(selected)==24,'Common training base24')
    assets={a['relative_path']:a for a in data['assets']}
    by={str(r['root']):r for r in data['episodes']}
    rows=[]; required=[]; projections=[]
    for root in selected:
        r=by[root]; path=INDEX.parent/'projections'/(root+'.json'); d=read(path)
        require(d['root']==int(root) and d['steps']==r['steps'] and d['base24'] is True,'Projection selection')
        n=r['steps']; a=np.asarray(d['actions_xy'],dtype=float)
        require(a.shape==(n,2) and np.isfinite(a).all(),'Actual labels')
        projections.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path)))
        required.extend(assets[p] for p in r['arrays'].values())
        for quarter in range(4):
            t=(quarter*(n-1))//4
            labels=a[t:min(n,t+16)]
            rows.append(dict(root=int(root),condition=r['condition'],quarter=quarter,t=t,
                available_labels=len(labels),labels_xy_m=labels.tolist(),
                repeat_current_expert_action=metrics(np.repeat(a[t][None],16,axis=0),labels,data['stats']['action']['std'])))
    require(len(rows)==96,'Fixed query count')
    plan=dict(schema='ACT_SOURCE_IMITATION019_V1',status='PREPARED_NOT_EXECUTED',
        question='Does the unchanged deployed zero-latent policy imitate shared training sources, particularly H6 executed offsets?',
        selection='All frozen base24 roots; t=floor(q*(N-1)/4), q=0,1,2,3. Same 96 inputs for all four models.',
        controls='Same original RGB224 two cameras, 5 joints, normalization, checkpoint5000, eval mode, no future/label input.',
        interpretation='Source imitation distinguishes a source-fit deficit from failure despite source fit; cannot separate representation from optimization or prove closed-loop shift.',
        seed=7101,model_order=MODELS,model_bindings=config['models'],training=config['training'],
        data_manifest=dict(path=str(DATA.relative_to(ROOT)),sha256=sha(DATA)),
        input_array_assets=required,projection_refs=projections,groups=GROUPS,queries=rows,
        budget=dict(model_loads=4,neural_queries=384,training_updates=0,native_calls=0,provider_calls=0,
                    inference_kernel_wall_seconds=900,wall_guard='Checked before and after each call; external owner must bound a hung call.'),
        full_target_matrix_unchanged=384,old_unknown_and_stopped_runs_unchanged=True,
        stop='One complete fixed pass. STOP/error/budget ends kernel with partial rows; no scientific aggregate from partial matrix. No adaptive replacements.',
        launch_readiness='Kernel only. Actual assets, qualified model runtime, owner lifecycle/resource binding required; no GPU launched here.')
    save('PLAN.json',plan)
    # Descriptive label calibration only; offset0 is exactly zero by construction.
    summary=[]
    for condition in ('home','target_x_p030'):
        for group in GROUPS:
            values=[r['repeat_current_expert_action'][group]['mean_l2_mm'] for r in rows if r['condition']==condition]
            valid=[v for v in values if v is not None]
            summary.append(dict(condition=condition,group=group,queries=len(values),available_queries=len(valid),
                                median_query_mean_l2_mm=float(np.median(valid)) if valid else None))
    save('LABEL_CALIBRATION.json',dict(status='EXACT_SOURCE_LABEL_CALIBRATION_ONLY',rows=96,summary=summary,
        limitations='Repeat-current-expert-action uses oracle current action; diagnostic target-variation scale, not a deployable baseline or student prediction. No causal conclusion.',
        new_model_queries=0,new_native_calls=0))
    inventory=[]
    for asset in required:
        p=DATA.parent/asset['relative_path']
        inventory.append(dict(**asset,checked_path=str(p.relative_to(ROOT)),present=p.is_file()))
    for model,b in config['models'].items():
        p=CONFIG.parent/b['checkpoint']['path']
        inventory.append(dict(model=model,**b['checkpoint'],checked_path=str(p.relative_to(ROOT)),present=p.is_file()))
    save('LOCAL_INPUT_INVENTORY.json',dict(status='EXPLICIT_PATH_INVENTORY_NOT_GLOBAL_SEARCH',assets=inventory,
         missing=sum(not x['present'] for x in inventory),note='Only original manifest-relative data root and saved config-relative model root inspected. No claim assets are absent on remote storage. Numeric projections omit RGB.'))

def run_loaded(plan, dataset, models, stop=lambda:False, deadline_seconds=900):
    """Exact next callable entry. Caller supplies original Dataset and validated models.load outputs.

    Generator yields each measured row immediately for owner persistence; final
    COMPLETE requires all384 rows. Caller owns qualified lifecycle and receipts.
    """
    import torch
    from research.pusht_act_pool_20261021.portable_unit.manifest import digest
    from research.pusht_act_pool_20261021.portable_unit.state import fingerprint
    from research.act_time_20261021.serving import observation_hash
    require(plan==read(OUT/'PLAN.json'),'Exact saved plan; altered anchors or labels refused')
    require(plan['schema']=='ACT_SOURCE_IMITATION019_V1' and len(plan['queries'])==96,'Frozen plan')
    require(list(models)==MODELS and 0<deadline_seconds<=900,'Four models / finite wall cap')
    start=time.monotonic(); count=0
    def guard():
        if stop() or time.monotonic()-start>=deadline_seconds: raise RuntimeError('STOP_OR_WALL_LIMIT')
    lookup={str(r['root']):i for i,r in enumerate(dataset.rows)}
    expected_data=read(DATA)
    require([str(r['root']) for r in dataset.rows]==expected_data['data']['small_episode_ids'],'Exact base24 dataset order')
    assets={a['relative_path']:a for a in plan['input_array_assets']}
    # All original camera/joint/action files checked before the first forward.
    # Dataset uses read-only mmap, so verify those actual files, not a parallel copy.
    for row,arrays in zip(dataset.rows,dataset.arrays):
        for key,relative in row['arrays'].items():
            guard(); bound=assets[relative]; path=Path(arrays[key].filename)
            require(path.stat().st_size==bound['size_bytes'] and sha(path)==bound['sha256'],'Original array bytes: '+relative)
    torch.manual_seed(plan['seed'])
    for model_id in MODELS:
        guard(); model,stats,identity=models[model_id]
        require(not model.training and not any(p.requires_grad for p in model.parameters()),'Frozen eval model')
        require(identity['model_id']==model_id and identity['step']==5000,'Exact model')
        expected=read(ROOT/'reports/act_eval_resume_20261024/RESTORE_PLAN_001.json')['contract']['model_bindings'][model_id]
        require(identity['checkpoint_sha256']==expected['checkpoint_sha256'] and digest(stats)==expected['normalization_sha256'],'Original checkpoint/statistics')
        require(digest(dataset.stats)==digest(stats),'Shared dataset statistics')
        before=fingerprint(model.state_dict())
        require(before==expected['tensor_fingerprint'],'Original final model tensors')
        device=next(model.parameters()).device
        for query in plan['queries']:
            guard(); ep=lookup[str(query['root'])]; t=query['t']
            batch=dataset.batch([(ep,t)],device)
            labels=np.asarray(query['labels_xy_m']); actual=dataset.arrays[ep]['action_xy'][t:t+len(labels)]
            require(np.array_equal(actual.astype(np.float32),labels.astype(np.float32)),'Exact original source label alignment')
            # Critically: predict_action_chunk receives observations ONLY. A CVAE
            # must never see future actions or padding when measuring deployment.
            obs={k:v for k,v in batch.items() if k.startswith('observation.')}
            require(set(obs)=={'observation.images.cam_top','observation.images.cam_side','observation.state'},'No label leakage')
            with torch.inference_mode(): prediction=model.predict_action_chunk(obs)
            guard(); require(tuple(prediction.shape)==(1,16,2),'Chunk shape')
            pred=prediction.detach().cpu().numpy()[0]*np.asarray(stats['action']['std'])+np.asarray(stats['action']['mean'])
            count+=1
            yield dict(model=model_id,root=query['root'],condition=query['condition'],quarter=query['quarter'],t=t,
                       checkpoint_sha256=identity['checkpoint_sha256'],observation_sha256=observation_hash(obs),
                       predicted_absolute_xy_m=pred.tolist(),metrics=metrics(pred,labels,stats['action']['std']))
        require(fingerprint(model.state_dict())==before,'No model mutation')
    require(count==384,'Complete fixed matrix')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['prepare']); p.parse_args()
    prepare(); print('Prepared96 common expert queries; no neural/native/provider calls')
