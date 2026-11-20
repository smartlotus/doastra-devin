"""Bounded qualification planning and journal comparison, no cloud driver.

Root supplies independent worker dispatch, context, shared existing budget and
decoded native journals. Calling this module never establishes runtime/process
qualification by itself. No ledger, model or native environment is constructed.
"""
import json
import math
import re


ARMS=('COMPLETE_OLD_TAIL','COMPLETE_NEW_PREFIX','NEW_FIRST_ACTION_ONLY','NOOP_OR_PREVIOUS_ACTION')
MODES=('CONTINUOUS','STOP_AFTER_3','STOP_POST_QUERY')
CAPS={'controls':288,'active_queries':24,'restores':40}


def require(condition,message):
    if not condition:raise ValueError(message)


def canonical(value):
    return json.loads(json.dumps(value,sort_keys=True,allow_nan=False))


def worker_identity(value,source_sha256):
    require(type(value)is dict and type(value.get('pid'))is int and value['pid']>0
        and type(value.get('creation_time'))in (int,float) and math.isfinite(value['creation_time']) and value['creation_time']>0
        and isinstance(value.get('evidence'),str) and bool(value['evidence'])
        and value.get('source_sha256')==source_sha256 and re.fullmatch('[a-f0-9]{64}',source_sha256),
        'Worker PID/creation/evidence/source identity missing or invalid')
    return value['pid'],value['creation_time']


def normalize_native(records,cut,*,complete=True):
    """Normalize physical control/query content, excluding operation/restore logs.

    Old A04 step writes flat control records; A03-style trace wrapping is also
    accepted. Native flags/truth are compared as recorded, never recomputed.
    """
    steps=[];queries=[];query_evidence=[];terminals=[];terminal_rng=None
    for row in records:
        kind=row.get('kind')
        if kind=='query':
            plan=row['plan'];control=plan['queried_at']
            require(type(control)is int and control==cut+len(steps) and control==cut+6
                and control not in queries and plan['available_at']==control and len(plan['actions'])==6,
                'Duplicate/misaligned continuation query')
            queries.append(control)
            require(type(row.get('nonce'))is int and 0<=row['nonce']<2**63,'Continuation query RNG nonce missing')
            for field in ('feature_sha256','raw_model_input_sha256','observation_sha256'):
                require(isinstance(row.get(field),str) and re.fullmatch('[a-f0-9]{64}',row[field]),'Continuation query input/feature proof missing')
            require(isinstance(plan.get('plan_id'),str) and isinstance(plan.get('source_id'),str),'Continuation plan identity missing')
            query_evidence.append(canonical(dict(plan=plan,nonce=row['nonce'],feature_sha256=row['feature_sha256'],
                raw_model_input_sha256=row['raw_model_input_sha256'],observation_sha256=row['observation_sha256'])))
        elif kind=='control':
            value=row.get('trace',row);control=value['control']
            require(control==cut+len(steps) and type(control)is int,'Native step order differs')
            require(type(value.get('terminated'))is bool and type(value.get('truncated'))is bool,'Native terminal flags missing')
            for field in ['observation_sha256','integration_sha256']:
                require(isinstance(value.get(field),str) and re.fullmatch('[a-f0-9]{64}',value[field]),'Native hash missing')
            action=value['action'];require(len(action)==2 and all(type(x)in (int,float) and math.isfinite(x) for x in action),'Invalid native action')
            if control>=cut+6:require(queries==[cut+6],'Control executed before due continuation query')
            truth=value.get('truth') if 'truth' in value else dict(before=value.get('truth_before'),after=value.get('truth_after'))
            require(isinstance(truth,dict) and truth.get('before') is not None and truth.get('after') is not None,'Native truth fields missing')
            steps.append(canonical(dict(control=control,action=action,observation_sha256=value['observation_sha256'],
                integration_sha256=value['integration_sha256'],terminated=value['terminated'],truncated=value['truncated'],truth=truth)))
        elif kind=='terminal':
            require(row['status'] in {'PAUSED','QUALIFICATION_PREFIX_COMPLETE'},'Native mode failed/early success/refusal/unknown')
            require(row.get('pending_budget_operation') is None,'Uncertain pending native operation')
            terminal_rng={key:row.get(key) for key in ('policy_rng_sha256','ambient_rng_sha256')}
            require(all(isinstance(v,str) and re.fullmatch('[a-f0-9]{64}',v) for v in terminal_rng.values()),'Terminal RNG state proof missing')
            terminals.append(row['status'])
        elif kind in {'technical_unknown','invalid_action','invalid'}:
            raise ValueError('Native mode contains failure/refusal/unknown')
    require(len(steps)<=12 and not any(s['terminated'] or s['truncated'] for s in steps),'Early native terminal cannot qualify prefix')
    if complete:
        require(len(steps)==12 and queries==[cut+6] and terminals and terminals[-1]=='QUALIFICATION_PREFIX_COMPLETE',
                'Incomplete12-control prefix')
    return dict(steps=steps,query_controls=queries,query_evidence=query_evidence,terminal=terminals[-1] if terminals else None,terminal_rng=terminal_rng)


def compare(reference,resumed,*,cut,start_identity,resume_identity,source_sha256):
    left=worker_identity(start_identity,source_sha256);right=worker_identity(resume_identity,source_sha256)
    require(left!=right,'Resume must use a different PID/creation worker identity')
    require(start_identity['evidence']!=resume_identity['evidence'],'Resume journal segment must be distinct')
    require(normalize_native(reference,cut)==normalize_native(resumed,cut),'Native action/observation/integration/truth/query replay differs')
    return dict(status='ENGINEERING_PREFIX_REPLAY_COMPARISON_PASS',native_qualified=False,actual_cloud_driver_complete=False,
                compared_controls=12,continuation_query_controls=[cut+6],process_identity_claim='CALLER_SUPPLIED_NOT_OS_VERIFIED')


def planned_units(proposal):
    cuts=proposal['historical_cut_inputs']
    require([(r['cut_id'],r['head'],r['control'],r['source_id']) for r in cuts]==[
        ('a04-train-01-t007',6101,7,'fte6101'),('a04-train-02-t007',6102,7,'fte6102')], 'Only two frozen historical cuts admitted')
    require(tuple(proposal['arms'])==ARMS and len(proposal['execution_modes'])==3
        and proposal['per_branch_max_controls']==12,'Qualification unit order/prefix differs')
    require(proposal['max_native_controls']==288 and proposal['max_continuation_policy_queries']==24
        and proposal['max_native_restores']==40,'Fixed qualification matrix requires its exact finite ceilings')
    return [dict(order=i,cut=dict(cut),arm=arm,mode=mode,status='NOT_RUN')
        for i,(cut,arm,mode) in enumerate((cut,arm,mode) for cut in cuts for arm in ARMS for mode in MODES)]


def check_budget(budget,previous):
    require(getattr(budget,'value',{}).get('pending') is None,'Pending shared budget operation')
    counts=dict(budget.counts)
    require(all(type(v)is int and v>=0 for v in counts.values()) and all(k in counts for k in CAPS),'Missing/negative budget count')
    require(all(counts[k]>=v for k,v in previous.items()),'Cumulative shared budget rolled back')
    require(all(counts[k]<=cap for k,cap in CAPS.items()),'Qualification hard operation ceiling exceeded')
    return counts


def run(proposal,*,budget,worker_run,source_sha256):
    """Run fixed24 units through caller-owned workers and one existing budget.

    worker_run(unit, stage, budget, receipt=None) returns identity, records,
    terminal and budget_counts, plus checkpoint_receipt for paused starts.
    The driver owns context/codec construction, durable snapshots and fresh OS
    processes. A start request carries stop_rule (None, committed3 or paid_query).
    Callbacks must enforce the supplied ceilings before actual operations.
    """
    units=planned_units(proposal);previous=check_budget(budget,{})
    references={};failure=None
    for unit in units:
        key=(unit['cut']['cut_id'],unit['arm']);cut=unit['cut']['control']
        unit['qualification_spec']=dict(mode='A2_NATIVE_QUALIFICATION',qualification_controls_per_branch=12,qualification_end_control=cut+12)
        unit['stop_rule']={MODES[0]:None,MODES[1]:'AFTER_3_COMMITTED',MODES[2]:'AFTER_CUT_PLUS_6_QUERY_BEFORE_LANE0'}[unit['mode']]
        unit['attempts']=[]
        try:
            previous=check_budget(budget,previous)
            before=dict(previous)
            first=worker_run(unit,stage='start',budget=budget,receipt=None)
            unit['attempts'].append(dict(stage='start',identity=first.get('identity'),terminal=first.get('terminal'),
                budget_counts=first.get('budget_counts'),checkpoint_receipt=first.get('checkpoint_receipt')))
            previous=check_budget(budget,previous)
            require(first['budget_counts']==previous,'Worker/shared cumulative counts differ')
            worker_identity(first['identity'],source_sha256)
            if unit['mode']=='CONTINUOUS':
                require(first['terminal']['status']=='QUALIFICATION_PREFIX_COMPLETE','Continuous prefix failed')
                normalize_native(first['records'],cut)
                references[key]=first['records']
                unit.update(status='ENGINEERING_PREFIX_REFERENCE_RECORDED',workers=[first['identity']])
            else:
                require(first['terminal']['status']=='PAUSED' and first.get('checkpoint_receipt'),'Paused checkpoint missing')
                partial=normalize_native(first['records'],cut,complete=False)
                expected=3 if unit['mode']=='STOP_AFTER_3' else 6
                require(len(partial['steps'])==expected and partial['query_controls']==([] if expected==3 else [cut+6]),'Wrong STOP boundary')
                second=worker_run(unit,stage='resume',budget=budget,receipt=first['checkpoint_receipt'])
                unit['attempts'].append(dict(stage='resume',identity=second.get('identity'),terminal=second.get('terminal'),
                    budget_counts=second.get('budget_counts'),checkpoint_receipt=second.get('checkpoint_receipt')))
                previous=check_budget(budget,previous)
                require(second['budget_counts']==previous,'Resume/shared cumulative counts differ')
                require(second['terminal']['status']=='QUALIFICATION_PREFIX_COMPLETE','Resumed prefix failed')
                proof=compare(references[key],first['records']+second['records'],cut=cut,start_identity=first['identity'],
                    resume_identity=second['identity'],source_sha256=source_sha256)
                unit.update(status=proof['status'],comparison=proof,workers=[first['identity'],second['identity']])
            expected=dict(controls=12,active_queries=1,restores=1 if unit['mode']=='CONTINUOUS' else 2)
            require(all(previous[k]-before[k]==v for k,v in expected.items()),'Unit committed operation charges differ')
            for key,value in [('physics_steps',600),('branch_controls',12),('resets',0),('optimizer_updates',0),('shadow_queries',0)]:
                if key in before:require(previous[key]-before[key]==value,'Unexpected native work or accounting drift: '+key)
        except Exception as error:
            unit.update(status='FAILED_OR_INCONCLUSIVE',reason=type(error).__name__+': '+str(error)[:500])
            failure=unit['order'];break
    return dict(schema='ab-a-next-native-prefix-qualification-v1',status='ENGINEERING_PREFIX_REPLAY_COMPARISON_PASS' if failure is None else 'INCOMPLETE_STOPPED',
        units=units,failed_order=failure,cumulative_counts=dict(budget.counts),native_qualified=False,
        actual_cloud_driver_complete=False,automatic_replay=False,new_Y_labels=0,
        limitation='Caller worker identities require actual OS/provider evidence; synthetic comparison is not native qualification')
