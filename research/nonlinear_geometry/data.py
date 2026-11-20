from pathlib import Path
import hashlib,json
import numpy as np
from research.skill_recovery import common

ROOT=common.ROOT
MATERIAL=ROOT/'.runtime/nonlinear_geometry_material_20261013'

def prepare():
    if (MATERIAL/'MANIFEST.json').exists():
        manifest=common.read_json(MATERIAL/'MANIFEST.json');validate(manifest);return manifest
    MATERIAL.mkdir(parents=True,exist_ok=True)
    pools=[(ROOT/'runs/g1_noise_removal_20261013/evaluation',ROOT/'reports/chunk_mixture_20261013/RAW_AUDIT.json','mixture_z','unit_npz_sha256'),
           (ROOT/'runs/g1_fte_reference_20261013/evaluation',ROOT/'reports/g1_fte_reference_20261013/RAW_AUDIT.json','reference_z','unit_sha256')]
    x=[];y=[];ids=[];inputs={};units=[]
    for run,proof_path,feature,key in pools:
        proof=common.read_json(proof_path)
        if proof['status']!='PASS':raise ValueError('completed source audit required')
        inputs[str(proof_path)]=common.sha256_file(proof_path)
        for identity,h in sorted(proof[key].items()):
            p=run/'units/evaluation'/f'{hashlib.sha256(identity.encode()).hexdigest()}.npz'
            if common.sha256_file(p)!=h:raise ValueError('source unit changed')
            meta=p.with_suffix('.json');row=common.read_json(meta)['row']
            if row['model'].startswith('sample_'):continue
            inputs[str(p)]=h;inputs[str(meta)]=common.sha256_file(meta)
            with np.load(p,allow_pickle=False) as a:
                t=a['replan_steps'].astype(int);previous=np.maximum(t-1,0);signed=a['signed_yaw_error_deg']
                angle=np.deg2rad(signed[t]);delta=(signed[t]-signed[previous]+180)%360-180
                target=np.column_stack((a['block_xy'][t]-a['target_xy'][t],a['ee_xy'][t]-a['block_xy'][t],np.sin(angle),np.cos(angle),a['block_xy'][t]-a['block_xy'][previous],delta))
                if a[feature].shape!=(len(t),266):raise ValueError('feature/target alignment')
                x.append(a[feature].astype(np.float64));y.append(target);ids.extend([row['reset_seed']]*len(t))
            units.append({'identity':identity,'model':row['model'],'reset_seed':row['reset_seed'],'contexts':len(t)})
    x=np.concatenate(x);y=np.concatenate(y);ids=np.asarray(ids);groups=sorted(set(ids.tolist()));validation=groups[:4];train=~np.isin(ids,validation)
    baseline_path=ROOT/'reports/g1_fte_reference_20261013/GEOMETRY_PROBE_CALIBRATED.json';baseline=common.read_json(baseline_path)
    inputs[str(baseline_path)]=common.sha256_file(baseline_path)
    if len(units)!=80 or len(groups)!=20 or len(x)!=9979 or int(train.sum())!=7840 or validation!=baseline['validation_resets']:raise ValueError('fixed calibrated corpus/split mismatch')
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('nonfinite probe material')
    xm=x[train].mean(0);xs=x[train].std(0);xs=np.where(xs<1e-8,1,xs)
    ym=y[train].mean(0);ys=y[train].std(0);ys=np.where(ys<1e-8,1,ys)
    weights=np.array([1./(ids[train]==s).sum() for s in ids[train]])
    constant=np.average(y[train],axis=0,weights=weights)
    macro=float(np.mean([np.sqrt(np.mean((y[(ids==s),4:6]-constant[4:6])**2)) for s in validation]))
    if abs(macro-baseline['macro']['constant_training_baseline']['yaw_sincos_rmse'])>1e-12:raise ValueError('constant baseline target mismatch')
    dataset=MATERIAL/'DATA.npz';common.atomic_npz(dataset,x=x,y=y,reset=ids,is_train=train,x_mean=xm,x_std=xs,y_mean=ym,y_std=ys,constant=constant)
    manifest={'dataset':str(dataset),'dataset_sha256':common.sha256_file(dataset),'inputs':inputs,'units':units,'contexts':len(x),'train_contexts':int(train.sum()),'validation_contexts':int((~train).sum()),'train_resets':groups[4:],'validation_resets':validation,'baseline_macro':baseline['macro'],'label_order':['block_goal_dx_m','block_goal_dy_m','ee_block_dx_m','ee_block_dy_m','yaw_error_sin','yaw_error_cos','observed_previous_control_block_dx_m','observed_previous_control_block_dy_m','observed_previous_control_yaw_delta_deg'],'normalization':'training contexts only; sampling weights equal reset groups','scope':'inspected calibrated development corpus;not independent confirmation or actor supervision'}
    common.write_json(MATERIAL/'MANIFEST.json',manifest);return manifest

def validate(manifest):
    for p,h in manifest['inputs'].items():
        if common.sha256_file(p)!=h:raise ValueError('saved input drift:'+p)
    if common.sha256_file(manifest['dataset'])!=manifest['dataset_sha256']:raise ValueError('prepared dataset drift')
