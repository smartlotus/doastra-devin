"""Join accepted ACT descriptors; no model/native/provider or raw archive IO."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/act_continuation_20261029/mechanism091'
PATHS={
 'behavior':'reports/project_status_20261028/act_behavior_mechanism001/RESULT.json',
 'expert':'reports/project_status_20261028/act_expert_analysis004/RESULT.json',
 'support':'reports/project_status_20261028/act_expert_analysis004/compare.py',
 'original4':'reports/act_continuation_20261029/mechanism090/RESULT.json',
 'temporal':'reports/project_status_20261028/act_temporal005/SUMMARY.json',
}
PINNED={
 'behavior':'fe38cab2d04a99ac87743cd188dc3e147791a309cc014e923f1eaefa27ee5a06',
 'expert':'ad5532d299ca781da5add63e078031459345e62c8a483d232d679d0ac95f2cdd',
 'support':'8e232960beb397cde1762f6be2f34a40964b5470a445c631f1b46d76e672636c',
 'original4':'9885dde47f204259af34e7cdd75a61b30028215f3995c165738d375bb97de1bb',
 'temporal':'3ff694fb61885911229bbadd027bc13f565d79d7985b671e40368aafdf0a8ea3',
}


def require(v,message):
    if not v: raise ValueError(message)


def ref(p):
    p=ROOT/p
    raw=p.read_bytes()
    return dict(path=p.relative_to(ROOT).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read(p): return json.loads((ROOT/p).read_bytes())


def stats(values):
    a=np.array(values,dtype=float)
    return dict(n=len(a),minimum=float(a.min()),q25=float(np.quantile(a,.25)),median=float(np.median(a)),q75=float(np.quantile(a,.75)),maximum=float(a.max()))


def spans(indices):
    result=[]
    for i in indices:
        if result and i==result[-1][1]+1:result[-1][1]=i
        else:result.append([i,i])
    return result


def run():
    require(shutil.disk_usage(ROOT).free>=3*1024**3,'3GiB reserve before bounded descriptor analysis')
    inputs={k:ref(p) for k,p in PATHS.items()}
    for k,r in inputs.items():require(r['sha256']==PINNED[k],'Pinned input '+k)
    b,e,o,t=[read(PATHS[k]) for k in ('behavior','expert','original4','temporal')]
    require(e['status']=='COMPLETE_FIXED_DESCRIPTIVE_COMPARISON' and e['complete_fixed96_numeric_validation_passed'],'Actual completed analysis004')
    require(e['prior_behavior_source']==inputs['behavior'],'004 exact behavior source')
    require(b['sources'][0]['sha256']==next(x['sha256'] for x in o['metadata_sources'] if x['path']==b['sources'][0]['path']),'Same inherited matrix identity')
    require(o['thresholds']['dxy_m']==.015 and o['thresholds']['yaw_error_deg']==5,'Compatible task thresholds')
    spec=importlib.util.spec_from_file_location('act091_geometry_only',ROOT/PATHS['support'])
    support=importlib.util.module_from_spec(spec);spec.loader.exec_module(support)
    require(support.XY_SCALE==.015 and math.isclose(support.YAW_SCALE,math.radians(5)),'Same frozen geometry scales')
    index=read(e['source_index']['path'])
    require(ref(e['source_index']['path'])==e['source_index'],'Fixed expert index bytes')
    indexed={str(x['root']):x for x in index['episodes']}
    expert=[];projection_refs=[]
    for r in e['committed_projection_refs']:
        require(ref(r['path'])==r,'Accepted original digital projection bytes')
        p=read(r['path']);support.validate_projection(p,indexed[str(p['root'])])
        projection_refs.append(r)
        for j,s in enumerate(p['states'][:-1]):
            expert.append(dict(root=p['root'],condition=p['condition'],base24=p['base24'],t=j,f=support.features(s)))
    require(len(projection_refs)==96 and len(expert)==8934,'Complete96 source pool, all legal labels')
    original={r['unit']:r for r in o['rows']}
    old={r['unit']:r for r in b['rows']}
    require(len(old)==31 and len(original)==4 and set(original)<=set(old),'Exact31 denominator and original4 subset')
    landmarks=defaultdict(dict)
    for l in e['student_landmarks']:
        require(l['unit'] in old and l['landmark'] not in landmarks[l['unit']],'Unique accepted landmark per ID/name')
        landmarks[l['unit']][l['landmark']]=l
    temporal={r['unit']:r for r in t['cases']}
    require(len(temporal)==6 and set(temporal)<=set(landmarks),'All6 fixed temporal cases, no substitution')
    joined=[];nearest=[];action_cases=[]
    for unit,r in old.items():
        row=dict(unit=unit,outcome=r['outcome'],model=r['model'],condition=r['condition'],root=int(unit.split('/')[0]),checkpoint_sha256=r['checkpoint_sha256'],training_step=r['training_step'],descriptor_source=PATHS['behavior'],trajectory_sha256=r.get('trajectory_sha256',r.get('expected_trajectory_sha256')),raw_descriptor_available=r['trajectory_readable'],temporal_action_context_available=unit in temporal)
        if unit in original:
            z=original[unit]
            require(not r['trajectory_readable'] and r['outcome']=='FAILURE' and r['expected_trajectory_sha256']==z['original_member_sha256']['TRAJECTORY.json'],'Newly readable original exact trace')
            require(z['model_identity']['checkpoint_sha256']==r['checkpoint_sha256'],'Same original model')
            point=z['closest_position']
            row.update(raw_descriptor_available=True,descriptor_source=PATHS['original4'],position_state_count=z['position_state_count'],yaw_state_count=z['yaw_state_count'],first_joint_state=None,position_intervals=[[x['start'],x['end']] for x in z['position_intervals']],first_yaw_state=z['yaw_intervals'][0]['start'] if z['yaw_intervals'] else None,yaw_intervals=[[x['start'],x['end']] for x in z['yaw_intervals']],tolerance_gap_controls=z['nearest_tolerance_states']['gap_controls'] if z['nearest_tolerance_states'] else None,minimum_distance_mm=point['dxy_m']*1000,minimum_yaw_deg=z['closest_yaw']['yaw_error_deg'],closest_position_state=point['state_index'],yaw_at_closest_position_deg=point['yaw_error_deg'],controls=z['controls'])
            q=support.features(point)
            comparisons={}
            for dose in (24,96):
                pool=[a for a in expert if a['condition']==row['condition'] and (dose==96 or a['base24'])]
                comparisons[str(dose)]={mode:support.nearest(q,pool,mode) for mode in ('pose_only','pose_plus_ee_relative')}
            near=dict(unit=unit,outcome=r['outcome'],model=r['model'],condition=r['condition'],landmark='closest_position',t=point['state_index'],task_features=q.tolist(),comparisons=comparisons,origin='computed from090 saved original state and004 exact numeric expert projections')
        elif r['trajectory_readable']:
            row.update(position_state_count=len(r['position_states']),yaw_state_count=r['orientation_state_count'],first_joint_state=r['first_joint_state'],position_intervals=spans(r['position_states']),first_yaw_state=r['first_orientation_state'],yaw_intervals=None,tolerance_gap_controls=r['position_yaw_temporal_gap_states'],minimum_distance_mm=r['minimum_distance_mm'],minimum_yaw_deg=r['minimum_yaw_deg'],closest_position_state=r['closest_state_index'],yaw_at_closest_position_deg=r['yaw_at_closest_deg'],controls=r['controls'])
            near=dict(landmarks[unit]['closest_position'],origin='reused004 accepted closest-position descriptor')
            require(near['t']==r['closest_state_index'] and near['outcome']==r['outcome'],'Compatible exact landmark')
        else:
            row.update(phenotype='UNCLASSIFIED_MISSING_HOME_ORIGINAL',position_state_count=None,yaw_state_count=None,first_joint_state=None,position_intervals=None,first_yaw_state=None,yaw_intervals=None,tolerance_gap_controls=None,minimum_distance_mm=None,minimum_yaw_deg=None,closest_position_state=None,yaw_at_closest_position_deg=None,controls=None)
            joined.append(row);continue
        pos=row['position_state_count']>0; yaw=row['yaw_state_count']>0; joint=row['first_joint_state'] is not None
        row['phenotype']='joint_pose_reached' if joint else 'both_separate_never_joint' if pos and yaw else 'position_only' if pos else 'yaw_only' if yaw else 'neither_component'
        require(joint==(r['outcome']=='SUCCESS'),'Outcome agrees with common component definition')
        require(yaw==(row['minimum_yaw_deg']<=5) and pos==(row['minimum_distance_mm']<=15),'Counts and extrema agree')
        row['closest_position_support']=near['comparisons'];near['phenotype']=row['phenotype'];nearest.append(near)
        if unit in temporal:
            case=temporal[unit]
            require(case['outcome']==r['outcome'] and case['controls']==row['controls'],'Temporal case exact identity')
            m=case['metrics']['96/pose_plus_ee_relative']
            action_cases.append(dict(unit=unit,outcome=r['outcome'],phenotype=row['phenotype'],controls=case['controls'],queries=case['queries'],ee_aware_distance_tolerance_units=m['distance_tolerance_units'],ee_relative_residual_mm=m['ee_minus_block_residual_mm'],full_six_relative_command_gap_mm=m['full_six_relative_command_mean_l2_difference_mm'],expert_short_suffix_contexts=m['expert_suffix_shorter_than_six'],student_short_suffix_contexts=m['student_suffix_shorter_than_six']))
        joined.append(row)
    readable=[r for r in joined if r['raw_descriptor_available']]
    failure=[r for r in readable if r['outcome']=='FAILURE']
    require(len(readable)==28 and len(failure)==16 and len(nearest)==28,'28 readable=12S16F,3 missing retained')
    summaries={}
    # A single common named landmark per episode: no duplicate landmark pooling.
    for group in ('SUCCESS','FAILURE'):
        selected=[r for r in nearest if r['outcome']==group]
        summaries[group]={dose:{mode:{metric:stats([x['comparisons'][dose][mode][metric] for x in selected]) for metric in ('distance_tolerance_units','pose_xy_residual_mm','yaw_residual_deg','ee_minus_block_residual_mm','mocap_minus_ee_residual_mm')} for mode in ('pose_only','pose_plus_ee_relative')} for dose in ('24','96')}
    counts=dict(Counter(r['phenotype'] for r in failure))
    require(counts==dict(neither_component=6,yaw_only=2,position_only=2,both_separate_never_joint=6),'All failure phenotypes retained')
    return dict(status='COMPLETE_FIXED_31_DESCRIPTOR_JOIN',scope='Accepted31 measured IDs;28 readable descriptive cases; no new measurements or causal/dose inference',sources=inputs,analysis_source=ref(Path(__file__)),expert_projection_refs=projection_refs,expert_anchor_states=8934,formal_denominator=384,measured_counts=b['measured_counts'],readable_counts=dict(Counter(r['outcome'] for r in readable)),failure_phenotypes=counts,missing_home_originals=[dict(unit=r['unit'],trajectory_sha256=r['trajectory_sha256']) for r in joined if not r['raw_descriptor_available']],unknown_units=o['reconciliation']['unknown_units'],uncleared_historical_suffix=351,exposure_cleared=False,threshold_definition=dict(dxy_m=.015,wrapped_yaw_deg=5,success='simultaneous <= at observed state; first joint reach, no hold10'),old24_missing_fields='Full yaw-threshold interval endpoints and count of disjoint yaw intervals absent; exact orientation count/first entry, full position-state list, first joint hit and nearest tolerance-state gap are present and sufficient for this finite component classification. No raw read needed.',closest_position_summaries=summaries,temporal_context_selection='All6 previously fixed cases, not representative; retain4 failures2 successes and all available full-six query summaries',temporal_action_contexts=action_cases,joined_rows=joined,closest_position_rows=nearest,new_measurements=0,new_native_calls=0,new_model_calls=0,new_provider_calls=0,raw_archive_reads=0),joined


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
    result,rows=run()
    flat=[{k:r.get(k) for k in ('unit','outcome','phenotype','raw_descriptor_available','descriptor_source','position_state_count','yaw_state_count','first_joint_state','first_yaw_state','tolerance_gap_controls','minimum_distance_mm','minimum_yaw_deg','closest_position_state','yaw_at_closest_position_deg','controls','temporal_action_context_available')} for r in rows]
    if args.verify_only:
        require(result==read(OUT/'RESULT.json'),'Exact recomputed joined result')
        with (OUT/'JOINED.csv').open(encoding='utf8',newline='') as f:actual=list(csv.DictReader(f))
        require(actual==[{k:'' if v is None else str(v) for k,v in r.items()} for r in flat],'Exact recomputed31-row CSV')
        print(json.dumps(dict(verification='PASS',readable_counts=result['readable_counts'],failure_phenotypes=result['failure_phenotypes'],missing=3,measured=31,denominator=384)));return
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'RESULT.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    with (OUT/'JOINED.csv').open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    print(json.dumps(dict(status=result['status'],readable_counts=result['readable_counts'],failure_phenotypes=result['failure_phenotypes'])))


if __name__=='__main__':main()
