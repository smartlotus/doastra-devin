"""Independent CPU-only reload and reconciliation of the engineering evidence."""
import hashlib
import numpy as np
from .budget import ROOT, RUN, REPORT, read, write
from .prepare import load_contract
from .packet import load_evidence


def cpu_value(node, arrays):
    kind=node['kind']
    if kind=='scalar':return node['value']
    if kind=='dict':return {key:cpu_value(value,arrays) for key,value in node['items'].items()}
    if kind in ('list','tuple','deque'):return [cpu_value(value,arrays) for value in node['items']]
    if kind in ('array','tensor'):return arrays[node['key']].copy()
    if kind=='bytes':return arrays[node['key']].tobytes()
    raise ValueError('Unknown evidence tree')


def evidence(path):
    tree,arrays,meta=load_evidence(path)
    return cpu_value(tree,arrays),meta


def verify():
    c=load_contract()
    if any((RUN/name).exists() for name in ['owner.json','ERROR.json','DEADLINE.json']):
        raise ValueError('Live or incomplete engineering attempt')
    supervision=read(ROOT/'.runtime/matched_labeler_qualification_20261020_v2/SUPERVISION.json')
    manifest,budget=read(RUN/'RAW_QUALIFICATION.json'),read(RUN/'BUDGET.json')
    if supervision['expired'] or supervision['exit_code']!=0 or supervision['contract_digest']!=c['digest']:
        raise ValueError('Exact supervisor did not observe clean completion')
    owner=manifest['owner']
    if supervision['pid']!=owner['pid'] or supervision['created']!=owner['created']:
        raise ValueError('Native worker identity differs')
    if budget['status']!='CAPTURE_COMPLETE' or manifest['contract_digest']!=budget['contract_digest'] or budget['contract_digest']!=c['digest']:
        raise ValueError('Qualification contract/terminal state differs')
    for name,value in manifest['files_sha256'].items():
        if hashlib.sha256((RUN/name).read_bytes()).hexdigest()!=value:raise ValueError('Raw file drift: '+name)
    initial,imeta=evidence(RUN/'initial_packet')
    after_one,ameta=evidence(RUN/'after_one_packet')
    reference,rmeta=evidence(RUN/'reference_trace')
    restored,smeta=evidence(RUN/'restored_trace')
    if rmeta['fingerprint']!=smeta['fingerprint'] or len(reference)!=6 or len(restored)!=6:
        raise ValueError('Continuous and restored trajectories differ')
    if not np.array_equal(reference[0]['before'],initial['integration']):raise ValueError('Reference entry differs')
    if not np.array_equal(after_one['integration'],reference[0]['after']['integration']):raise ValueError('Partial queue packet state differs')
    if len(initial['controller']['queues']['action'])!=0 or len(after_one['controller']['queues']['action'])!=5:
        raise ValueError('Empty/nonempty action queue coverage differs')
    for i,row in enumerate(reference):
        state=row['after']
        raw=state['controller']['metadata']['raw16'];served=state['controller']['metadata']['served6']
        if raw.shape!=(1,16,2) or served.shape!=(1,6,2) or not np.array_equal(raw[:,1:7],served):
            raise ValueError('Saved raw16/served6 identity differs')
        if state['controller']['metadata']['query_count']!=1 or state['controller']['metadata']['action_cursor']!=i+1:
            raise ValueError('Reference generation or action cursor differs')
        queue=state['controller']['queues']['action']
        if len(queue)!=5-i or any(not np.array_equal(value,served[:,i+1+j]) for j,value in enumerate(queue)):
            raise ValueError('Remaining action queue does not match generated lanes')
        if row['action'].shape!=(2,) or row['action'].dtype!=np.float32 or not np.isfinite(row['action']).all() or np.abs(row['action']).max()>1:
            raise ValueError('Physical action invalid')
        expected_previous=initial['integration'] if i==0 else reference[i-1]['after']['integration']
        if not np.array_equal(row['before'],expected_previous):raise ValueError('Native transition chain broken')
        if not np.isclose(state['integration'][0]-row['before'][0],.1,atol=1e-12,rtol=0):
            raise ValueError('Actual simulation time did not advance exactly50substeps')
    for name in ('reference','restored'):
        trial,_=evidence(RUN/('trial_'+name))
        if len(trial)!=6 or any(not np.array_equal(actual,row['after']['integration']) for actual,row in zip(trial,reference)):
            raise ValueError('Independent trial/live equality fails')
    for i,expected in enumerate((initial['obs'],after_one['obs'])):
        actual,_=evidence(RUN/('actual_restore_observation_'+str(i)))
        if set(actual)!=set(expected) or any(not np.array_equal(actual[key],expected[key]) for key in actual):
            raise ValueError('Actual restored observation differs')
    queued,_=evidence(RUN/'queued_action_check')
    if not np.array_equal(queued['action'],reference[1]['action']) or not np.array_equal(queued['native'],after_one['integration']):
        raise ValueError('Nonempty queue check differs')
    events=read(RUN/'CALL_EVENTS.json')
    counts={key:0 for key in c['qualification_caps']}
    for i,event in enumerate(events):
        if event['ordinal']!=i or event['amount']<0:raise ValueError('Call chronology malformed')
        counts[event['counter']]+=event['amount']
    if counts!=manifest['actual'] or counts!=budget['actual'] or any(counts[key]!=value for key,value in manifest['expected'].items()):
        raise ValueError('Actual operation ledger differs')
    if any(value>c['qualification_caps'][key] for key,value in counts.items()) or budget['qualification_wall_s']>=c['qualification_wall_s']:
        raise ValueError('Qualification caps exceeded')
    for key,limit in c['parent_caps'].items():
        if budget['parent_remaining'][key]!=limit-counts.get(key,0):raise ValueError('Parent allowances reset or not deducted')
    if budget['parent_wall_s_remaining']!=3600 or budget['qualification_parent_time_reservation_s']!=600:
        raise ValueError('Parent wall reservation did not cover preparation/qualification/audit')
    result=dict(status='PASS_MATCHED_STATE_AND_TEACHER_RESTORATION_QUALIFICATION',contract_digest=c['digest'],
        evidence_scope='One technical initial, continuous6vsrestored6; one nonempty queued select; two trial/live paths. Not arbitrary-state or cross-process restoration qualification.',
        actual=counts,parent_remaining=budget['parent_remaining'],qualification_wall_s=budget['qualification_wall_s'],
        scientific_prefixes=0,scientific_prefixes_allowed=False,teacher_qualified_for_supervision=False,
        student_learning_established=False,old_runs_changed=False,native_supervision=supervision,
        raw_manifest_sha256=hashlib.sha256((RUN/'RAW_QUALIFICATION.json').read_bytes()).hexdigest())
    write(REPORT/'QUALIFICATION_RESULT.json',result)
    return result
