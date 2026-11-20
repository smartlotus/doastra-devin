"""Analyze actual037 per-root exceptions and freeze a finite six-case diagnostic."""
import hashlib
import json
from pathlib import Path
import tarfile
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/project_status_20261028/act_feedback038'
PREVIOUS=ROOT/'reports/project_status_20261028/act_recovery037'
CASES=('2036103201/home/24_7101','2036103201/home/96_7101',
       '2036103201/home/96_7102','2036103201/home/24_7102',
       '2036103202/target_x_p030/96_7101','2036103202/target_x_p030/24_7101')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_bytes())
def save(path,value):
    with Path(path).open('x',encoding='utf8') as f:json.dump(value,f,indent=2,allow_nan=False)


def source_analysis():
    accepted=read(PREVIOUS/'ACCEPTED_OUTPUT037.json')
    for item in accepted['files']:
        if sha(PREVIOUS/item['path'])!=item['sha256']:raise ValueError('Actual037 bytes differ')
    numeric=read(PREVIOUS/'NUMERIC_READBACK037.json')
    rows=[json.loads(line) for line in (PREVIOUS/'ROWS.jsonl').read_text().splitlines()]
    if len(rows)!=384 or numeric['rows']!=384:raise ValueError('Actual full384 required')
    by={(r['model'],r['condition'],r['group']):r for r in numeric['summaries']}
    comparisons=[];groups=[];distributions=[]
    for seed in (7101,7102):
        for condition in ('home','target_x_p030'):
            for group in ('offset0','offset1_5','offset6_15'):
                a,b=[by[(f'{dose}_{seed}',condition,group)] for dose in (24,96)]
                pairs=[]
                for left,right in zip(a['roots'],b['roots']):
                    if left['root']!=right['root']:raise ValueError('Root pairing differs')
                    delta=right['student_mean_l2_mm']-left['student_mean_l2_mm']
                    item=dict(seed=seed,condition=condition,group=group,root=left['root'],
                        error24_mm=left['student_mean_l2_mm'],error96_mm=right['student_mean_l2_mm'],
                        delta96_minus24_mm=delta,available_queries=left['available_queries'])
                    comparisons.append(item);pairs.append(item)
                groups.append(dict(seed=seed,condition=condition,group=group,
                    roots96_lower=[x['root'] for x in pairs if x['delta96_minus24_mm']<0],
                    roots96_higher=[x['root'] for x in pairs if x['delta96_minus24_mm']>0],
                    mean_delta_mm=float(np.mean([x['delta96_minus24_mm'] for x in pairs]))))
    for model,condition,group in by:
        values=[r['metrics'][group]['mean_l2_mm'] for r in rows if r['model']==model and r['condition']==condition and r['metrics'][group]['mean_l2_mm'] is not None]
        distributions.append(dict(model=model,condition=condition,group=group,n_dependent_anchors=len(values),
            median_mm=float(np.median(values)),p90_mm=float(np.quantile(values,.9)),max_mm=max(values)))
    return dict(status='ACTUAL037_DESCRIPTIVE_ALL_ROOTS',paired_root_comparisons=comparisons,
        group_comparisons=groups,anchor_distributions=distributions,
        no_new_success_threshold=True,no_causal_dose_claim=True,
        source_rows_sha256=sha(PREVIOUS/'ROWS.jsonl'),numeric_readback_sha256=sha(PREVIOUS/'NUMERIC_READBACK037.json'))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    result=source_analysis();save(OUT/'SOURCE_FIT037.json',result)
    prior_path=ROOT/'reports/project_status_20261028/act_behavior_mechanism001/RESULT.json'
    if sha(prior_path)!='fe38cab2d04a99ac87743cd188dc3e147791a309cc014e923f1eaefa27ee5a06':raise ValueError('Original six-case evidence changed')
    by={r['unit']:r for r in read(prior_path)['rows']};cases=[];prefixes=[]
    for index,unit in enumerate(CASES):
        row=by[unit];path=ROOT/row['source']['path']
        if sha(path)!=row['source']['sha256']:raise ValueError('Historical archive changed')
        with tarfile.open(path) as archive:
            raw=archive.extractfile('RESULT.json').read();trace_raw=archive.extractfile('TRAJECTORY.json').read()
        if hashlib.sha256(raw).hexdigest()!=row['result_member_sha256'] or hashlib.sha256(trace_raw).hexdigest()!=row['trajectory_sha256']:raise ValueError('Historical member changed')
        r=json.loads(raw);t=json.loads(trace_raw)
        cases.append(dict(index=index,historical_unit=unit,root=r['root'],condition=r['condition'],model=r['model_id'],
            seed=r['root']+1000000+7101,initial_sha256=r['initial_sha256'],initial_pixels_sha256=r['initial_pixels_sha256'],
            identity=r['identity'],historical_category=row['category'],historical_controls=row['controls'],
            historical_source=row['source'],max_controls=180))
        prefixes.append(dict(unit=unit,states=t['states'][:181],actions=t['actions'][:180]))
    save(OUT/'HISTORICAL_PREFIX.json',prefixes)
    config=read(ROOT/'reports/pusht_formal_eval_20261024/suffix001/run/RETURNED/CONFIG.json')
    source_names=['research/act_continuation_20261027/feedback038/'+n for n in ('prepare.py','collect.py','analyze.py')]
    source_names+=['research/act_time_20261021/serving.py','research/act_time_20261021/formal_native.py',
        'research/pusht_formal_eval_20261024/models.py','research/pusht_act_pool_20261021/portable_unit/vendor_data.py',
        'research/pusht_act_pool_20261021/portable_unit/vendor_act.py','research/pusht_act_pool_20261021/portable_unit/state.py',
        'research/act_continuation_20261027/cloud026/entry.py']
    plan=dict(schema='ACT_FEEDBACK038_V1',status='FROZEN_NOT_EXECUTED',authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',
        question='On exact historical starts, does actual queued H6 execution agree with recorded commands, and how much does a fresh same-policy offset0 action disagree on the true visited observation?',
        actual_arm='ACT_H6',shadow='Same frozen policy fresh chunk on actual current RGB/proprio; NEVER applied; no expert labels',
        controls='Same six temporal005 cases, reset/initial RGB identities, checkpoint5000, original seed, native WorldA/MuJoCo3.3.7, original normalization and no training',
        cases=cases,model_order=['24_7101','96_7101','24_7102','96_7102'],
        native_manifest=config['native_manifest'],training=config['training'],
        model_contract=read(ROOT/'reports/act_eval_resume_20261024/RESTORE_PLAN_001.json')['contract']['model_bindings'],
        budget=dict(setup_seconds=900,measurement_seconds=900,total_seconds=2400,closeout_seconds=600,
            per_case_seconds=150,controls=1080,physics_steps=54000,model_forwards=1080,h6_forwards=180,shadow_forwards=900,
            native_resets=6,render_frames=2172,raw_observation_samples=1086,output_bytes=512*1024**2,training_updates=0),
        stop='STOP/error/deadline/output cap stops whole attempt; partial evidence retained, no scientific aggregate from incomplete six cases; no replay or adaptive replacement',
        finish='Each case first original task success or180controls; cap completion is not task failure. Never transfer historical phenotype when actual trajectory differs.',
        limitation='Shadow disagreement is a diagnostic action difference, not expert error, state distribution support, contact cause or H1 intervention benefit. Source037 residuals remain possible contributors.',
        next_decision='Application mismatch prioritizes execution repair; repeated fresh-vs-queued divergence preceding actual stalling motivates separately budgeted applied-feedback control; small divergence weakens stale-queue explanation only in these windows.',
        historical_prefix_sha256=sha(OUT/'HISTORICAL_PREFIX.json'),source_fit037_sha256=sha(OUT/'SOURCE_FIT037.json'),
        source_sha256={name:sha(ROOT/name) for name in source_names})
    save(OUT/'PLAN.json',plan)
    print(json.dumps(dict(status=plan['status'],cases=6,root_comparisons=len(result['paired_root_comparisons']),new_model_calls=0)))


if __name__=='__main__':main()
