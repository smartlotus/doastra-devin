"""Cloud-only root analysis and the prospectively fixed predictor admission gate."""

from collections import Counter
import hashlib
import io
import json
import lzma
import math
from pathlib import Path
import tarfile
import time

from full_prefix_analysis import BRANCH_Y, HEADS, NEW, OLD, FIRST, label_class, summarize
from prospective_strata import assign
from scoped_pilot_audit import records,require,verify_archive


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def gate(plan,cuts,branches):
    cut={(r['root_id'],r['head']):r['status'] for r in cuts}
    values={(r['root_id'],r['head'],r['arm']):BRANCH_Y.get(r['status']) for r in branches}
    labels=[]; split={s:Counter() for s in ('fit','validation','held_out')}; strata=set()
    categories=Counter(); identified=True; excluded=0
    for row in plan['roots']:
        if not row['primary_eligible']:continue
        root=row['root_id']; statuses=[cut.get((root,h),'NOT_RUN') for h in HEADS]
        if any(status in ('UNKNOWN','NOT_RUN') for status in statuses):
            identified=False
        for head,status in zip(HEADS,statuses,strict=True):
            if status=='ELIGIBLE' and any(values.get((root,head,arm)) is None for arm in (NEW,OLD,FIRST)):
                identified=False
        if any(s in ('PARENT_SUCCESS','INVALID_INITIAL','PARENT_ENVELOPE_REFUSAL') for s in statuses):
            excluded+=1
            # A known unavailable head excludes this root from the paired estimand.
            # A technical absence elsewhere is still preserved in the full ledger.
            continue
        if statuses!=['ELIGIBLE','ELIGIBLE']:
            identified=False;continue
        delta=None if any(values.get((root,h,a)) is None for h in HEADS for a in (NEW,OLD)) else sum(
            values[(root,h,NEW)]-values[(root,h,OLD)] for h in HEADS)/2
        category=label_class(delta); categories[category]+=1;split[row['split']][category]+=1
        if category in ('positive','negative'):strata.add((row['nominal_time_epoch'],row['old_age']))
        labels.append(dict(root_id=root,split=row['split'],primary_label=delta,category=category,
                           nominal_time_epoch=row['nominal_time_epoch'],old_age=row['old_age']))
    rules=plan['predictor_admission'];eligible=len(labels)
    tie_fraction=categories['tie']/eligible if eligible else None
    checks=dict(
        eligible_primary_roots=eligible>=rules['minimum_eligible_primary_roots'],
        nonzero_root_labels=categories['positive']+categories['negative']>=rules['minimum_nonzero_root_labels'],
        strata_with_nonzero=len(strata)>=rules['minimum_strata_with_nonzero'],
        maximum_tie_fraction=tie_fraction is not None and tie_fraction<=rules['maximum_tie_fraction'],
        positive_root_labels=categories['positive']>=rules['minimum_positive_root_labels'],
        negative_root_labels=categories['negative']>=rules['minimum_negative_root_labels'],
        fit_positive=split['fit']['positive']>=rules['fit_minimum_positive'],
        fit_negative=split['fit']['negative']>=rules['fit_minimum_negative'],
        validation_positive=split['validation']['positive']>=rules['validation_minimum_positive'],
        validation_negative=split['validation']['negative']>=rules['validation_minimum_negative'],
        all_primary_branch_statuses_identified=identified)
    return dict(status='A3_PREPARATION_ADMITTED' if all(checks.values()) else 'CURRENT_FULL_PREFIX_LEARNING_VERSION_CLOSED',
        checks=checks,failed_conditions=[k for k,v in checks.items() if not v],
        eligible_primary_roots=eligible,excluded_primary_roots=excluded,root_label_counts=dict(categories),
        tie_fraction=tie_fraction,strata_with_nonzero=len(strata),split_support={k:dict(v) for k,v in split.items()},
        independent_unit='physical root',thresholds=rules,root_labels=labels,automatic_replay=False)


def pose_endpoints(controls,geometry):
    """Measure sampled post-step qpos. Native site-cache flags remain the task outcome."""
    address=geometry['block_qpos_address']
    target_xy=geometry['target_home_xy_m']
    position_first=yaw_first=simultaneous_first=None
    min_position=min_yaw=None
    disagreements=0
    for row in controls:
        truth=row['truth_after'];qpos=truth['qpos'];control=truth['control']
        require(len(qpos)==geometry['qpos_width'] and control==row['control']+1
                and all(math.isfinite(x) for x in qpos),'Finite aligned physical sample required')
        position=math.dist(qpos[address:address+2],target_xy)
        w,x,y,z=qpos[address+3:address+7]
        require(math.isclose(w*w+x*x+y*y+z*z,1.,abs_tol=1e-9),'Block quaternion must be normalized')
        yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        error=abs(math.degrees((yaw+math.pi)%(2*math.pi)-math.pi))
        inside_position=position<=.015
        inside_yaw=error<=5.
        if inside_position and position_first is None:position_first=control
        if inside_yaw and yaw_first is None:yaw_first=control
        if inside_position and inside_yaw and simultaneous_first is None:simultaneous_first=control
        min_position=position if min_position is None else min(min_position,position)
        min_yaw=error if min_yaw is None else min(min_yaw,error)
        disagreements+=bool(row['terminated'])!=(inside_position and inside_yaw)
    return dict(source='Recorded post-step qpos projected using the pinned home scene',
        first_position_band_control=position_first,first_yaw_band_control=yaw_first,
        first_simultaneous_band_control=simultaneous_first,min_xy_error_m=min_position,min_yaw_error_deg=min_yaw,
        native_flag_disagreements=disagreements,recorded_samples=len(controls),
        native_success_reclassified=False)


def secondary(read,root,head,planned,geometry):
    prefix=f"{root['root_id']}/head_{head['head']}/"
    slot=f"{root['root_id']}-h{head['head']}-t{planned['cut_control']:03d}"
    captured=records(read(prefix+f"capture_{root['root_id']}.jsonl.gz"))
    parent_steps=[r for r in captured if r['kind']=='control']
    before=parent_steps[-1]['action'] if parent_steps else None
    traces={};rows=[]
    for branch in head['branches']:
        arm=branch['arm'];trace=records(read(prefix+f'A2_BRANCH_{slot}_{arm}.jsonl.gz'))
        controls=[r for r in trace if r['kind']=='control']; traces[arm]=controls
        previous=before;increments=[]
        for row in controls:
            if previous is not None:
                increments.append(math.dist(row['action'],previous))
            previous=row['action']
        refused=[r for r in trace if r['kind']=='invalid_action']
        rows.append(dict(root_id=root['root_id'],head=head['head'],split=planned['split'],arm=arm,
            cut_control=planned['cut_control'],status=branch['status'],
            committed_controls=len(controls),queries=branch['branch_costs']['active_queries'],
            absolute_success_control=branch['next_absolute_control'] if branch['status']=='SUCCESS' else None,
            controls_to_success=len(controls) if branch['status']=='SUCCESS' else None,
            refusal_control=refused[0]['control'] if refused else None,
            action_increment_total_m=sum(increments),action_increment_mean_m=sum(increments)/len(increments) if increments else None,
            action_increment_max_m=max(increments) if increments else None,
            target_xy_range_m=[[min(r['action'][k] for r in controls),max(r['action'][k] for r in controls)]
                               for k in range(2)] if controls else None,
            pose_projection=pose_endpoints(controls,geometry),
            source='Frozen native journals; truth never enters deployable features'))
    comparisons=[]
    for other in (OLD,FIRST):
        one,two=traces.get(NEW,[]),traces.get(other,[])
        pairs=list(zip(one,two))
        changed=next((a['control'] for a,b in pairs if a['integration_sha256']!=b['integration_sha256']),None)
        first=one[0]['action'] if one else None
        second=two[0]['action'] if two else None
        angle=None
        if before is not None and first is not None and second is not None:
            a,b=(tuple(value[k]-before[k] for k in range(2)) for value in (first,second))
            if math.hypot(*a)>0 and math.hypot(*b)>0:
                angle=math.degrees(math.atan2(abs(a[0]*b[1]-a[1]*b[0]),a[0]*b[0]+a[1]*b[1]))
        comparisons.append(dict(root_id=root['root_id'],head=head['head'],comparator=other,
            first_integration_divergence_control=changed,shared_observed_controls=len(pairs),
            first_action_distance_m=math.dist(first,second) if first is not None and second is not None else None,
            first_action_increment_angle_deg=angle))
    features=None
    if head['cut_status']=='ELIGIBLE':
        metadata=json.loads(read(prefix+f'CUT_{slot}.json'))
        features=dict(root_id=root['root_id'],head=head['head'],split=planned['split'],
            schema='ab-a-a04-aligned-features-v1',features=metadata['features'],
            label_by_arm={r['arm']:BRANCH_Y.get(r['status']) for r in head['branches']},
            source_sha256=hashlib.sha256(read(prefix+f'CUT_{slot}.json')).hexdigest(),
            privileged_truth_in_features=False)
    return rows,comparisons,features


def run(work,inputs,deadline):
    plan=inputs['scientific_plan'];require(canonical({k:v for k,v in plan.items() if k!='binding'})==plan['binding'],
        'Frozen scientific plan binding differs')
    geometry=inputs['pose_geometry']
    qualification=inputs.get('mode')=='CPU_ANALYSIS_TRANSPORT_QUALIFICATION'
    require(len(inputs['parents'])==(1 if qualification else 8),'Exact analysis input population required')
    design=assign([r['root_id'] for r in plan['roots']])
    for expected,actual in zip(design,plan['roots'],strict=True):
        require(all(actual[k]==v for k,v in expected.items() if k!='branch_order')
            and actual['branch_order']==[a for a in expected['branch_order'] if a!='NOOP_OR_PREVIOUS_ACTION'],
            'Prospective strata or treatment order changed')
    cuts=[];branches=[];cost=Counter();features=[];endpoints=[];comparisons=[];archives=[]
    dispositions=Counter();active_seconds=0.
    for number,parent in enumerate(inputs['parents'],1):
        require(number==parent['shard'] and time.monotonic()<deadline,'Exact source order or CPU deadline differs')
        pin=parent['archive'];found=list(Path('/kaggle/input').rglob(pin['name']))
        require(len(found)==1,'Exact parent archive missing or ambiguous')
        path=found[0];require(path.stat().st_size==pin['bytes'],'Parent archive size differs')
        digest=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024**2),b''):digest.update(block)
        require(digest.hexdigest()==pin['sha256'],'Parent full-byte archive digest differs')
        with tarfile.open(path,'r:gz') as archive:
            def read(name):
                entry=archive.getmember(name)
                require(entry.isfile() and entry.size<=68*1024**2,'Bounded cloud archive member required')
                with archive.extractfile(entry) as stream:return stream.read()
            source=json.loads(read('INPUTS.json'));result=json.loads(read('THROUGHPUT_RESULT.json'))
            require(source['scientific_plan']==plan and source['binding']==parent['binding']
                and result['binding']==source['binding'] and source['shard']==number,'Parent scientific identity differs')
            require(source['runtime']['native_paths']==geometry['native_paths'],
                    'Pose projection requires the exact native home scene')
            process=json.loads(read('PROCESS_MANIFEST.json')); packed=read('PROCESS.tar.gz')
        if result['status']=='SCOPED_SCIENTIFIC_SHARD_COMPUTED':
            fresh=verify_archive(io.BytesIO(packed),process['files'],source,result)
            require(fresh==result['native_journal_audit'],'Repeated cloud native journal proof differs')
        cuts.extend(result.get('normalized',{}).get('cut_rows',[]))
        branches.extend(result.get('normalized',{}).get('branch_rows',[]))
        dispositions.update(r['status'] for r in result.get('normalized',{}).get('branch_rows',[]))
        cost.update(result['budget']['counts']);active_seconds+=result['active_seconds']
        planned={r['root_id']:r for r in source['roots']}
        with tarfile.open(fileobj=io.BytesIO(packed),mode='r:gz') as archive:
            def read(name):
                entry=archive.getmember(name)
                require(entry.isfile() and entry.size<=16*1024**2,'Bounded scientific diagnostic member required')
                with archive.extractfile(entry) as stream:return stream.read()
            for root in result.get('roots',[]):
                for head in root['heads']:
                    rows,pairs,feat=secondary(read,root,head,planned[root['root_id']],geometry)
                    endpoints.extend(rows);comparisons.extend(pairs)
                    if feat is not None:features.append(feat)
        archives.append(dict(shard=number,archive=pin,active_seconds=result['active_seconds'],status=result['status']))
    if qualification:
        require(len(cuts)==8 and len(endpoints)==len(branches)==24 and len(features)==8
                and len(comparisons)==16,'First durable shard did not exercise every analysis reader')
        outcome=dict(status='SCOPED_A2_ANALYSIS_INPUT_QUALIFIED',run_id=inputs['run_id'],
            scientific_plan_binding=plan['binding'],verified_archives=archives,head_cuts=len(cuts),
            branch_journals=len(endpoints),cut_feature_packets=len(features),pair_comparisons=len(comparisons),
            post_step_pose_samples=sum(row['pose_projection']['recorded_samples'] for row in endpoints),
            native_journal_charges=dict(cost),
            fit_validation_or_held_out_model_selection=False,scientific_labels_generated=0,automatic_replay=False)
        (work/'PROBE_RESULT.json').write_text(json.dumps(outcome,separators=(',',':'),allow_nan=False)+'\n',encoding='utf-8')
        return outcome
    require(len(archives)==8 and active_seconds<=plan['cumulative_active_seconds_cap'],
            'Eight closed shards inside the original cumulative active cap required')
    statistics=summarize([r['root_id'] for r in plan['roots']],cuts,branches,hold_qualified=False,
                         bootstrap=plan['analysis']['bootstrap'])
    admission=gate(plan,cuts,branches)
    root_labels=admission.pop('root_labels')
    pose_summary=dict(branches_with_controls=sum(row['pose_projection']['recorded_samples']>0 for row in endpoints),
        first_position_band_recorded=sum(row['pose_projection']['first_position_band_control'] is not None for row in endpoints),
        first_yaw_band_recorded=sum(row['pose_projection']['first_yaw_band_control'] is not None for row in endpoints),
        first_simultaneous_band_recorded=sum(row['pose_projection']['first_simultaneous_band_control'] is not None for row in endpoints),
        native_flag_disagreements=sum(row['pose_projection']['native_flag_disagreements'] for row in endpoints),
        limitation='Post-step qpos projection can differ from the native cached site/body fields; native journal outcomes remain authoritative.')
    result=dict(status='SCOPED_A2_ROOT_ANALYSIS_COMPLETE',run_id=inputs['run_id'],scientific_plan_binding=plan['binding'],
        statistics=statistics,predictor_admission=admission,branch_dispositions=dict(dispositions),
        planned_roots=32,planned_head_cuts=64,planned_branch_cells=192,
        observed_normalized_cuts=len(cuts),observed_normalized_branch_cells=len(branches),
        scientific_interpretation=plan['scientific_interpretation'],automatic_replay=False,
        model_training_executed=False,pose_diagnostics=pose_summary)
    output=lambda name,value:(work/name).write_text(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n',encoding='utf-8')
    output('FINAL_ANALYSIS.json',result)
    output('COST_REPORT.json',dict(counts=dict(cost),active_seconds=active_seconds,active_seconds_cap=12000,
        session_seconds_cap=13920,archives=archives,scientific_replay=False,training_updates=0))
    output('ROOT_LEDGER.json',dict(root_ids=[r['root_id'] for r in plan['roots']],cut_rows=cuts,branch_rows=branches))
    output('SECONDARY_ENDPOINTS.json',dict(rows=endpoints,comparisons=comparisons,pose_geometry=geometry,
                                           post_hoc_diagnostics_only=True))
    (work/'FEATURE_LABELS.xz').write_bytes(lzma.compress(json.dumps(dict(rows=features,root_labels=root_labels,
        held_out_access='Evaluation only; never predictor fitting or model selection'),separators=(',',':'),allow_nan=False).encode()))
    return result
