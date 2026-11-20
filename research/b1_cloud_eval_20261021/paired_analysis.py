"""Registered root-paired dose analysis. Unknown/NOT_RUN never become policy failures."""
import argparse
import json
from pathlib import Path
import numpy as np

SEEDS=[886101,886102,886103]
VALID_TERMINATIONS={'SUCCESS','TIMEOUT','POLICY_FAILURE','CONTROL_CAP'}
UNOBSERVED={'TECHNICAL_UNKNOWN','NOT_RUN','RESOURCE_CENSORED'}


def analyze(registration,rows,*,phase,bootstrap_seed=20261021,replicates=20000):
    if phase not in ('development','confirmation'):raise ValueError('Separate registered phases required')
    if registration['optimizer_seeds']!=SEEDS:raise ValueError('Do not select/drop optimizer seeds')
    roots=registration[phase+'_roots']
    expected=list(range(941000,941020)) if phase=='development' else list(range(942000,942040))
    if roots!=expected:raise ValueError('Exact merged-plan roots required')
    if type(replicates)is not int or not 1000<=replicates<=100000:raise ValueError('Bounded root resampling count required')
    models={f'dose{dose}_seed{seed}':(dose,seed) for seed in SEEDS for dose in (30,120)}
    indexed={}
    for row in rows:
        key=(row['model_id'],row['root'])
        if row.get('phase')!=phase or key[0] not in models or key[1] not in roots or key in indexed:
            raise ValueError('Duplicate, unregistered model/root, or cross-phase result')
        status=row['status']
        if status=='VALID':
            if type(row.get('full_success'))is not bool or row.get('termination') not in VALID_TERMINATIONS:
                raise ValueError('Valid original full-success outcome/termination required')
            if row['full_success']!=(row['termination']=='SUCCESS'):
                raise ValueError('Full-success label contradicts terminal reason')
        elif status not in UNOBSERVED or row.get('full_success') is not None:
            raise ValueError('Technical or unrun cases cannot supply false policy outcomes')
        indexed[key]=row
    n=len(roots);matrix=np.full((n,3,2),np.nan);tables=[];missing=[]
    for model,(dose,seed) in models.items():
        counts=dict(VALID=0,TECHNICAL_UNKNOWN=0,NOT_RUN=0,RESOURCE_CENSORED=0);successes=0
        for i,root in enumerate(roots):
            row=indexed.get((model,root))
            status=row['status'] if row is not None else 'NOT_RUN'
            counts[status]+=1
            if status=='VALID':
                value=int(row['full_success']);successes+=value;matrix[i,SEEDS.index(seed),int(dose==120)]=value
            else:missing.append(dict(model_id=model,root=root,status=status))
        unknown=n-counts['VALID']
        tables.append(dict(model_id=model,dose=dose,optimizer_seed=seed,registered_roots=n,
            observed_valid=counts['VALID'],observed_successes=successes,status_counts=counts,
            full_registered_success_rate=successes/n if unknown==0 else None,
            conservative_success_bounds=[successes/n,(successes+unknown)/n]))
    low=np.nan_to_num(matrix[:,:,1],nan=0)-np.nan_to_num(matrix[:,:,0],nan=1)
    high=np.nan_to_num(matrix[:,:,1],nan=1)-np.nan_to_num(matrix[:,:,0],nan=0)
    per_seed=[]
    for j,seed in enumerate(SEEDS):
        complete=np.isfinite(matrix[:,j,:]).all()
        per_seed.append(dict(optimizer_seed=seed,registered_paired_roots=n,
            observed_complete_pairs=int(np.isfinite(matrix[:,j,:]).all(axis=1).sum()),
            paired_difference_pp=float((matrix[:,j,1]-matrix[:,j,0]).mean()*100) if complete else None,
            conservative_registered_difference_bounds_pp=[float(low[:,j].mean()*100),float(high[:,j].mean()*100)]))
    complete=not missing
    result=dict(schema='doastra.b1.root_paired_dose_analysis.v1',phase=phase,
        status='COMPLETE_REGISTERED_FIXED_MODEL_COMPARISON' if complete else ('NOT_EVALUATED' if len(missing)==6*n else 'INCOMPLETE_REGISTERED_COMPARISON'),
        independent_root_clusters=n,fixed_optimizer_seeds=SEEDS,registered_cases=6*n,model_tables=tables,
        per_seed=per_seed,missing_or_technical_cases=missing,
        paired_difference_mean_over_fixed_seeds_pp=None,root_cluster_95CI_pp=None,
        conservative_registered_difference_bounds_pp=[float(low.mean()*100),float(high.mean()*100)],
        bootstrap_unit='root; retain all doses and all three fixed optimizer seeds for each sampled root',
        estimand_scope='Conditional on this dataset, these three fixed optimizer seeds, fixed-final models and implementation',
        optimizer_seed_population_claim=False,development_is_confirmation=False,execution_or_spending_gate=False)
    result.update(success_rate_unit='fraction_0_to_1',effect_unit='percentage_points',bootstrap_degenerate=None)
    if complete:
        differences=matrix[:,:,1]-matrix[:,:,0]
        # One index row selects whole root clusters, never individual seed/case cells.
        indices=np.random.default_rng(bootstrap_seed).integers(0,n,size=(replicates,n))
        values=differences[indices].mean(axis=(1,2))*100
        result.update(paired_difference_mean_over_fixed_seeds_pp=float(differences.mean()*100),
            root_cluster_95CI_pp=np.quantile(values,[.025,.975],method='linear').tolist(),
            bootstrap_seed=bootstrap_seed,replicates=replicates,
            bootstrap_degenerate=bool(np.ptp(differences.mean(axis=1))==0),
            bootstrap_scope_note='Empirical root-cluster interval; a constant observed root difference gives a degenerate interval, not proof of population equivalence or perfect performance',
            seed_sensitivity=dict(per_seed_range_pp=[float(differences.mean(0).min()*100),float(differences.mean(0).max()*100)],
                leave_one_fixed_seed_out_pp=[float(np.delete(differences,j,axis=1).mean()*100) for j in range(3)]))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True)
    p.add_argument('--admitted-cases',type=Path,required=True);p.add_argument('--phase',choices=['development','confirmation'],required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    registry=json.loads(a.registration.read_text());cases=json.loads(a.admitted_cases.read_text())
    if cases.get('schema')!='doastra.b1.admitted_fixed_model_cases.v1' or cases.get('registration_contract_id')!=registry['contract_id']:
        raise ValueError('Source-admitted result ledger bound to exact registration required')
    value=analyze(registry,cases['rows'],phase=a.phase)
    with a.output.open('x',encoding='utf8') as f:json.dump(value,f,indent=2,allow_nan=False)
