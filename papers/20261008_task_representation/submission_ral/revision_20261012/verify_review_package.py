"""Compare standalone reviewer calculations against separately audited evidence."""
from pathlib import Path
import hashlib
import json
import zipfile
import subprocess
import sys
import tempfile
import numpy as np

HERE=Path(__file__).resolve().parent


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def equal(a,b,label):
    if not np.allclose(a,b,rtol=0,atol=1e-12):raise ValueError(label)


def execute_archive_scripts():
    """Recalculate from packaged inputs after removing all cached outputs."""
    scripts=('statistics','development','fresh','temporal','shared_cut','action_effect','paired_effect')
    reproduced={}
    with tempfile.TemporaryDirectory(prefix='full_review_',dir=HERE) as tmp:
        folder=Path(tmp)
        with zipfile.ZipFile(HERE/'anonymous_review_data.zip') as z:
            for member in z.namelist():
                path=Path(member)
                if len(path.parts)!=2 or path.parts[0]!='review_data':
                    raise ValueError('unexpected archive path:'+member)
                if path.name.startswith('reproduced_'):continue
                (folder/path.name).write_bytes(z.read(member))
        for name in scripts:
            result=subprocess.run([sys.executable,'-B',f'reproduce_{name}.py'],cwd=folder,
                                  capture_output=True,text=True,check=True,timeout=120)
            if name=='paired_effect':
                reproduced[name]=json.loads(result.stdout)
            else:
                actual=read(folder/f'reproduced_{name}.json')
                expected=read(HERE/'review_data'/f'reproduced_{name}.json')
                if actual!=expected:raise ValueError('archived recalculation differs:'+name)
                reproduced[name]=actual
    return reproduced


def verify():
    archived=execute_archive_scripts()
    original=read(HERE/'EVIDENCE_AUDIT.json')
    sampler=read(HERE/'SAMPLER_PUBLICATION.json')
    robot=read(HERE/'ROBOT_PRIOR_AUDIT.json')
    data=read(HERE/'review_data/reproduced_statistics.json')
    models=dict(original['models']);models['ddim25']=sampler;models.update(robot['summary'])
    if set(models)!=set(data['summary']) or len(models)!=11:raise ValueError('review model membership')
    for name,s in models.items():
        t=data['summary'][name]
        if t['n']!=100 or t['successes']!=s['successes']:raise ValueError('outcome count:'+name)
        equal(t['wilson95'],s['wilson_95'],'Wilson interval:'+name)
    checks={}
    for seed in (6101,6102):
        for arm in ('imagenet_frozen','imagenet_finetuned','teacher'):
            a=f'fte_{seed}_vs_{arm}' if arm=='teacher' else f'fte_{seed}_vs_{arm}_{seed}'
            checks[a.replace('_vs_','_minus_')]=(original['contrasts'][a],'holm_four_bc_p' if arm!='teacher' else None)
    for name,v in sampler['contrasts'].items():
        checks['ddim25_minus_'+name]=(v,'holm_three_followup_p')
    for name,v in robot['contrasts'].items():
        checks[name.replace('_vs_','_minus_')]=(v,'holm_four_followup_p')
    if set(checks)!=set(data['contrasts']):raise ValueError('review contrast membership')
    for name,(s,holm) in checks.items():
        t=data['contrasts'][name]
        for metric in ('difference_pp','wins','losses'):equal(t[metric],s[metric],name+metric)
        equal(t['exact_mcnemar_p'],s['mcnemar_p'],name+' McNemar')
        equal(t['pointwise_paired_bootstrap_95_pp'],s['paired_bootstrap_95_pp'],name+' bootstrap')
        if holm:equal(t['holm_p'],s[holm],name+' Holm')
    costs=dict(original['costs']);costs['ddim25']=sampler['cost'];costs.update(robot['costs'])
    for name,s in costs.items():
        t=data['costs'][name]
        equal(t['p50_ms'],s['warm_ms_p50'],name+' p50')
        equal(t['p95_ms'],s['warm_ms_p95'],name+' p95')
        equal(t['parameters'],s['parameters_total'],name+' parameters')
    manifest=read(HERE/'review_data/MANIFEST.json')
    effect=read(HERE.parents[3]/'reports/action_effect_20261013/RAW_AUDIT.json')
    effect_reproduced=read(HERE/'review_data/reproduced_action_effect.json')
    for k in ('macro_rmse','zero_macro_rmse','heldout_corrected_minus_base'):
        equal(effect_reproduced[k],effect[k],'action effect:'+k)
    effect_source=read(HERE.parents[3]/'reports/action_effect_20261013/RESULT.json')
    for k in ('macro_mae','zero_macro_mae'):
        # The training report reduced float32; the independent script uses
        # float64. Require agreement at float32 precision and published digits.
        source=effect_source['validation'][k]
        if abs(effect_reproduced[k]-source)>1e-8 or f'{effect_reproduced[k]:.6f}'!=f'{source:.6f}':
            raise ValueError('action-effect MAE:'+k)
    if effect_reproduced['reading']!=effect['reading']:raise ValueError('action-effect registered reading')
    paired=read(HERE.parents[3]/'reports/paired_effect_20261013/RESULT.json')
    paired_summary=read(HERE/'review_data/paired_effect_summary.json')
    if paired_summary['reading']!=paired['reading']:raise ValueError('paired-effect registered reading')
    fit=read(HERE.parents[3]/'reports/paired_effect_20261013/FIT_DIAGNOSIS.json')
    for arm in ('pointwise','differential'):
        if paired_summary['fit_records'][arm]!=fit['arms'][arm]['records']:
            raise ValueError('paired fit source records:'+arm)
        if paired_summary['fit_diagnosis'][arm]!=fit['arms'][arm]['scores']:
            raise ValueError('paired fit source scores:'+arm)
    reproduced=archived['paired_effect']
    if reproduced['reading']!=paired['reading']['reading']:raise ValueError('archived paired verdict')
    for arm in ('pointwise','differential'):
        got=reproduced['arms'][arm]
        equal(got['training_rmse'],fit['arms'][arm]['scores']['train']['rmse'],'archived training RMSE')
        equal(got['training_correct'],fit['arms'][arm]['scores']['train']['correct'],'archived training signs')
        for metric in ('pair_difference_rmse','correct_informative_signs'):
            equal(got[metric],paired['reading']['metrics'][arm][metric],'archived validation:'+metric)
    with np.load(HERE/'review_data/paired_effect_data.npz',allow_pickle=False) as p:
        true=p['y'].astype(np.float64)[:,1]-p['y'].astype(np.float64)[:,0]
        informative=np.abs(true)>=0.001
        for arm in ('pointwise','differential'):
            delta=p[arm+'_prediction'].astype(np.float64)[:,1]-p[arm+'_prediction'].astype(np.float64)[:,0]
            equal(float(np.sqrt(np.mean((delta-true)**2))),paired['reading']['metrics'][arm]['pair_difference_rmse'],'paired RMSE')
            if int(((np.sign(delta)==np.sign(true))&informative).sum())!=paired['reading']['metrics'][arm]['correct_informative_signs']:raise ValueError('paired signs')
    temporal=read(HERE.parents[3]/'reports/temporal_policy_edit_20261013/RAW_AUDIT.json')
    shared=read(HERE.parents[3]/'reports/shared_cut_20261013/RAW_AUDIT.json')
    shared_mechanism=read(HERE.parents[3]/'reports/shared_cut_20261013/MECHANISM_ANALYSIS.json')
    shared_reproduced=read(HERE/'review_data/reproduced_shared_cut.json')
    if shared_reproduced['common_first_input_sha256']!=shared['common_first_input_sha256']:raise ValueError('shared first input')
    for source in shared['behavior']:
        computed=shared_reproduced['outcomes'][source['arm']]
        for k in ('success','continuation_steps','final_dxy_mm','final_yaw_deg'):
            equal(computed[k],source[k],'shared outcome:'+k)
        three=shared_mechanism['three_control_outcomes'][source['arm']]
        equal(computed['three_control_dxy_mm'],three['dxy_mm'],'shared three-control distance')
        equal(computed['three_control_yaw_deg'],three['yaw_deg'],'shared three-control angle')
    equal(shared_reproduced['first_correction_lane_l2_mm'],shared_mechanism['first_correction_lane_l2_mm'],'shared first target differences')
    mechanism=read(HERE.parents[3]/'reports/temporal_policy_edit_20261013/MECHANISM_ANALYSIS.json')
    t=read(HERE/'review_data/reproduced_temporal.json')
    if t['summary']!=mechanism['summaries'] or t['pairs']!=temporal['reading']['per_head']:raise ValueError('temporal developmental counts')
    for k,v in t['loss_case'].items():
        if isinstance(v,(bool,list)):
            if v!=mechanism['loss_case'][k]:raise ValueError('temporal trace:'+k)
        else:equal(v,mechanism['loss_case'][k],'temporal trace:'+k)
    development=read(HERE/'review_data/reproduced_development.json')
    for file,arms in {'development_local_pilot.json':{'base':(0,2),'ungated':(4,1),'gated':(2,2)},
                     'development_factor_pilot.json':{'harddemo':(4,2),'softself':(1,2),'hardself':(4,2)}}.items():
        for arm,(recovery,retention) in arms.items():
            if development['counts'][file][arm]!={'recovery':{'successes':recovery,'n':4},'retention':{'successes':retention,'n':2}}:
                raise ValueError('development counts:'+file+arm)
    fresh=read(HERE.parents[3]/'reports/local_policy_edit_fresh_20261013/RAW_AUDIT.json')
    coverage=read(HERE.parents[3]/'reports/local_policy_edit_fresh_20261013/COVERAGE_AND_DAMAGE.json')
    new=read(HERE/'review_data/reproduced_fresh.json')
    if new['summary']!=fresh['summaries'] or new['coverage']!=coverage['summaries']:raise ValueError('fresh counts/coverage')
    for name,s in fresh['reading']['effects'].items():
        t=new['contrasts'][name]
        for target,source in [('difference_pp','difference_pp'),('wins','candidate_only_wins'),('losses','reference_only_wins'),
                              ('exact_mcnemar_p','exact_two_sided_mcnemar_p'),('pointwise_paired_bootstrap_95_pp','paired_bootstrap_95_percent_interval_pp')]:
            equal(t[target],s[source],'fresh contrast:'+name+target)
    with zipfile.ZipFile(HERE/'anonymous_review_data.zip') as z:
        for name,h in manifest['files'].items():
            disk=(HERE/'review_data'/name).read_bytes();packed=z.read('review_data/'+name)
            if hashlib.sha256(disk).hexdigest()!=h or disk!=packed:raise ValueError('archive checksum:'+name)
            if any(word in disk.lower() for word in (b'28389',b'smartlotus',b'github.com/smartlotus',b'c:\\users')):
                raise ValueError('identity string in anonymous package:'+name)
    receipt={'status':'PASS','outcomes':1100,'models':11,'contrasts':len(checks),'cost_records':11,
             'separate_development_outcomes':36,'separate_fresh_outcomes':120,'separate_fresh_contrasts':4,
             'separate_temporal_outcomes':20,'temporal_physical_suffix_reproduction':True,
             'separate_common_cut_branches':3,'common_cut_raw_pixel_physics_command_verification':True,
             'action_effect_validation_transitions':1650,'action_effect_prediction_reproduction':True,'paired_effect_validation_contexts':6,
             'paired_effect_training_records_source_verified':True,'paired_effect_archived_script_executed':True,
             'all_seven_archived_scripts_executed_without_cached_outputs':True,
             'action_effect_macro_mae_reproduced':True,
             'mae_float32_source_absolute_tolerance':1e-8,
             'absolute_numeric_tolerance':1e-12,'statistics_sha256':hashlib.sha256((HERE/'review_data/reproduced_statistics.json').read_bytes()).hexdigest(),
             'archive_sha256':hashlib.sha256((HERE/'anonymous_review_data.zip').read_bytes()).hexdigest(),
             'scope':'standalone statistical calculations agree with separate raw evidence audits; not a full simulator rerun'}
    (HERE/'REVIEW_PACKAGE_AUDIT.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print('Reviewer package PASS:',len(checks),'contrasts,1100 outcomes,11 cost records; archive hashes verified.')
    return receipt


if __name__=='__main__':verify()
