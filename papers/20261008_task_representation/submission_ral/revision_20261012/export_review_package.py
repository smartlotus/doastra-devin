"""Prepare anonymous numerical/statistical review data; never publish externally."""
from pathlib import Path
import json
import csv
import shutil
import hashlib
import zipfile
import numpy as np
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT))


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def build():
    original=read(HERE/'EVIDENCE_AUDIT.json');sampler=read(HERE/'SAMPLER_PUBLICATION.json');robot=read(HERE/'ROBOT_PRIOR_AUDIT.json')
    if any(a['status']!='PASS' for a in (original,robot)):raise ValueError('all raw evidence audits required')
    out=HERE/'review_data';out.mkdir(exist_ok=True)
    p1=read(ROOT/'runs/p1_closeout_20261008/ANALYSIS.json');groups=dict(p1['rows']);groups['ddim25']=sampler['rows'];groups.update(robot['rows'])
    rows=[]
    for name,records in groups.items():
        if len(records)!=100:raise ValueError('incomplete review model')
        for r in records:rows.append({'model':name,'reset_seed':r['reset_seed'],'success':int(r['success']),'steps':r['steps']})
    with (out/'outcomes.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    samples={}
    for name in p1['rows']:
        c=read(ROOT/f'runs/p1_closeout_20261008/cost/{name}/RESULT.json')
        samples[name]={'warm_ms':c['warm_raw_ms'],'parameters':c['parameters_total'],'hardware':c['hardware'],'torch':c['torch'],'protocol':c['protocol']}
    for name,c in [('ddim25',sampler['cost']),*robot['costs'].items()]:
        samples[name]={'warm_ms':c['warm_raw_ms'],'parameters':c['parameters_total'],'hardware':c['hardware'],'torch':c['torch'],'protocol':c['protocol']}
    (out/'cost_samples.json').write_text(json.dumps(samples,indent=2)+'\n',encoding='utf-8')
    shutil.copy2(HERE/'reproduce_statistics.py',out/'reproduce_statistics.py')
    development={
        'development_local_pilot.json':ROOT/'reports/local_policy_edit_20261012/RAW_AUDIT.json',
        'development_factor_pilot.json':ROOT/'reports/local_policy_edit_v2_20261012/RAW_AUDIT.json'}
    for name,p in development.items():
        if read(p)['status']!='PASS':raise ValueError('completed developmental audit required')
        shutil.copy2(p,out/name)
    shutil.copy2(HERE/'reproduce_development.py',out/'reproduce_development.py')
    fresh=read(ROOT/'reports/local_policy_edit_fresh_20261013/RAW_AUDIT.json')
    coverage=read(ROOT/'reports/local_policy_edit_fresh_20261013/COVERAGE_AND_DAMAGE.json')
    if fresh['status']!='PASS' or coverage['status']!='PASS':raise ValueError('fresh completed audit required')
    outcomes=read(ROOT/'runs/local_policy_edit_fresh_20261013/evaluation/RESULT.json')['rows']
    fresh_data={'contract_digest':fresh['contract_digest'],
        'outcomes':[{k:r[k] for k in ('model','reset_seed','success','steps','initial_state_sha256')} for r in outcomes],
        'coverage':[{k:r[k] for k in ('seed','reset_seed','arm','base_success','candidate_success','active_calls','calls')} for r in coverage['records']]}
    (out/'development_fresh.json').write_text(json.dumps(fresh_data,indent=2)+'\n',encoding='utf-8')
    shutil.copy2(HERE/'reproduce_fresh.py',out/'reproduce_fresh.py')
    temporal=read(ROOT/'reports/temporal_policy_edit_20261013/RAW_AUDIT.json')
    if temporal['status']!='PASS':raise ValueError('temporal raw audit required')
    records=read(ROOT/'runs/temporal_policy_edit_20261013/evaluation/RESULT.json')['rows']
    (out/'development_temporal.json').write_text(json.dumps({'contract_digest':temporal['contract_digest'],
        'outcomes':[{k:r[k] for k in ('model','reset_seed','success','steps','initial_state_sha256')} for r in records]},indent=2)+'\n',encoding='utf-8')
    from research.skill_recovery import common
    _,seq=common.episode_unit(ROOT/'runs/temporal_policy_edit_20261013/evaluation','evaluation','sequence_6102|home|20310020')
    _,old=common.episode_unit(ROOT/'runs/local_policy_edit_fresh_20261013/evaluation','evaluation','hardself_6102|home|20310020')
    np.savez_compressed(out/'development_temporal_traces.npz',sequence_block=seq['block_xy'],old_hard_block=old['block_xy'],
        sequence_yaw=seq['yaw_error_deg'],old_hard_yaw=old['yaw_error_deg'],sequence_action=seq['action_xy'],old_hard_action=old['action_xy'],
        sequence_ee=seq['ee_xy'],old_hard_ee=old['ee_xy'],sequence_replan_steps=seq['replan_steps'],sequence_weight=seq['edit_weight'],old_hard_weight=old['edit_weight'])
    shutil.copy2(HERE/'reproduce_temporal.py',out/'reproduce_temporal.py')
    shared=read(ROOT/'reports/shared_cut_20261013/RAW_AUDIT.json')
    if shared['status']!='PASS':raise ValueError('shared-cut raw audit required')
    cfg=read(ROOT/'plans/20261013_shared_cut/CONTRACT.json');state=cfg['states'][0]
    _,bank=common.episode_unit(state['bank_run'],'bank',state['bank_key'])
    material={'bank_'+k:bank[k] for k in ('cam_top','cam_side','joint_state')}
    for arm in ('base','one','persistent'):
        _,a=common.episode_unit(ROOT/'runs/shared_cut_20261013/evaluation','evaluation',f'{arm}_6102|'+state['id'])
        for short,key in [('block','block_xy'),('target','target_xy'),('yaw','yaw_error_deg'),('actions','action_xy')]:material[arm+'_'+short]=a[key]
        material[arm+'_first_base']=a['edit_base'][0];material[arm+'_first_out']=a['edit_out'][0]
        for key,value in a.items():
            if key.startswith('cut_physical__'):material[arm+'_cut_'+key[len('cut_physical__'):]]=value
    np.savez_compressed(out/'development_shared_cut_traces.npz',**material)
    (out/'development_shared_cut.json').write_text(json.dumps({'outcomes':shared['behavior'],
        'common_first_input_sha256':shared['common_first_input_sha256'],'common_cut_physical_sha256':shared['common_cut_physical_sha256']},indent=2)+'\n',encoding='utf-8')
    shutil.copy2(HERE/'reproduce_shared_cut.py',out/'reproduce_shared_cut.py')
    effect=read(ROOT/'reports/action_effect_20261013/RAW_AUDIT.json')
    action_coverage=read(ROOT/'reports/action_effect_20261013/COVERAGE_AUDIT.json')
    if effect['status']!='PASS' or action_coverage['status']!='PASS':raise ValueError('action-effect audit required')
    with np.load(ROOT/'reports/action_effect_20261013/PREDICTIONS.npz',allow_pickle=False) as p:
        np.savez_compressed(out/'development_action_effect.npz',**{k:p[k] for k in (
            'validation_indices','validation_y','validation_prediction','validation_reset','validation_model',
            'validation_start','validation_length','validation_mask','heldout_prediction')})
    (out/'development_action_effect.json').write_text(json.dumps({
        'updates':2000,'train_resets':16,'validation_resets':3,'train_transitions':7193,'validation_transitions':1650,
        'scope':'separate supervised offline predictor;no actor update or new rollout',
        'unique_input_action_comparisons':action_coverage['unique_input_action_comparisons']},indent=2)+'\n',encoding='utf-8')
    shutil.copy2(HERE/'reproduce_action_effect.py',out/'reproduce_action_effect.py')
    paired=read(ROOT/'reports/paired_effect_20261013/RESULT.json')
    paired_audit=read(ROOT/'reports/paired_effect_20261013/RAW_AUDIT.json')
    paired_fit=read(ROOT/'reports/paired_effect_20261013/FIT_DIAGNOSIS.json')
    if paired['status']!='PASS' or paired_audit['status']!='PASS':raise ValueError('paired-effect audit required')
    with np.load(ROOT/'reports/paired_effect_20261013/PREDICTIONS.npz',allow_pickle=False) as pred:
        np.savez_compressed(out/'paired_effect_data.npz',y=pred['y'],reset=pred['reset'],actor=pred['actor'],cell_id=pred['cell_id'],
            pointwise_prediction=pred['pointwise_prediction'],differential_prediction=pred['differential_prediction'])
    (out/'paired_effect_summary.json').write_text(json.dumps({'contract_digest':paired['contract_digest'],'reading':paired['reading'],
        'fit_diagnosis':{'pointwise':paired_fit['arms']['pointwise']['scores'],'differential':paired_fit['arms']['differential']['scores']},
        'fit_records':{arm:paired_fit['arms'][arm]['records'] for arm in ('pointwise','differential')},
        'scope':'fixed offline paired-action comparison; no actor update or closed-loop deployment'},indent=2)+'\n',encoding='utf-8')
    shutil.copy2(HERE/'reproduce_paired_effect.py',out/'reproduce_paired_effect.py')
    (out/'README.md').write_text('''# Anonymous numerical review data

Run `python reproduce_statistics.py` with Python and NumPy. The script has no network, model or repository dependency. It recomputes all success counts, Wilson intervals, paired bootstrap intervals, exact McNemar tests, separately labeled Holm families and measured warm cost quantiles from the source-data records.

Each model has the same100 physical reset identifiers. Original eight-policy outcomes are distinct from the later DDIM25 and two R3M retained-pool studies. Bootstrap intervals are pointwise and conditional on fixed trained endpoints; this package is not new independent confirmation. Cold-start and initialization-memory context remain in the manuscript tables.

Run `python reproduce_development.py` for the separate36 known-state method-pilot outcomes. Their four recovery/two retention cells are correlated,selected development cases;no iid interval or significance claim is produced. Historical soft/demo factor cells reuse the first pilot and are not extra repeats.

Run `python reproduce_fresh.py` for the separate120 prospective full-reset method outcomes,four conditional paired contrasts and intervention-coverage counts. The frozen edit did not rescue any baseline failure. A degenerate empirical bootstrap interval [0,0] does not prove population equivalence. These are the same two retained heads,not a new training cohort. Do not pool this denominator with the original1100 or the36 known-state continuations.

Run reproduce_temporal.py for a further20 selected-development outcomes. The supplied NPZ contains complete block/yaw/action/effector traces of the temporal loss and historical hard comparator. They show identical block/yaw trajectories despite122 versus2 corrections;block motion stops at166,prior to the second sequence correction at168. This weakens a repetition-only explanation,but does not isolate the first correction from incoming-state differences. It is not an independent trial pool.

Run reproduce_shared_cut.py for three separate common-bank branches. The supplied NPZ includes the actual common first-window pixels/joints,full cut arrays,shared first predictions,first proposed targets and observed physical trajectories. It reproduces base success at3 controls versus one/persistent failure within180 controls. Base states after its task termination are not invented.

Run reproduce_action_effect.py for the separate 2,000-update auxiliary-predictor experiment. It recomputes validation errors and the failed held-out action ranking from saved predictions. The paired coverage table collapses duplicate action pairs;later cut comparisons match saved observations and executed prefixes but lack a directly saved full simulator state. This is a numerical audit,not a training rerun or an independent action-intervention study. No new rollout outcomes enter the earlier denominators.

Run reproduce_paired_effect.py for the separate paired-action supervision comparison. It recomputes the six validation pair-difference RMSE values and direction counts from anonymous predictions. The accompanying summary records the failed registered reading and the saved-endpoint training-versus-validation diagnosis. This is a fixed offline development comparison,not a closed-loop result or independent confirmation.

This archive supports numerical/statistical reproduction. It does not include trained models, original teacher pretraining data, every source pixel, or an end-to-end simulator rerun. No private repository URL, local username, author identity or access credential is included. Public release and anonymous reviewer access require the authors' separate decision. Human factual declarations are not inferred by this package.
''',encoding='utf-8')
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='MANIFEST.json'}
    (out/'MANIFEST.json').write_text(json.dumps({'files':hashes,'models':len(groups),'outcomes':len(rows),
        'separate_development_outcomes':36,'separate_fresh_outcomes':120,'separate_temporal_outcomes':20,'separate_common_cut_branches':3,'separate_paired_effect_contexts':6,
        'role':'anonymous numerical source data; denominators separate; not public release'},indent=2)+'\n')
    archive=HERE/'anonymous_review_data.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file():z.write(p,'review_data/'+p.name)
    with zipfile.ZipFile(archive) as z:
        for n,h in hashes.items():
            if hashlib.sha256(z.read('review_data/'+n)).hexdigest()!=h:raise ValueError('review archive hash differs')
    print('Anonymous statistical package ready:',len(rows),'outcomes; no external publication.')
    return out


if __name__=='__main__':build()
