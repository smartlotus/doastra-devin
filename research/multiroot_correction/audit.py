"""Recompute matrix statistics and trace lineage from saved artifacts; no models."""
import json
import numpy as np
from research.skill_recovery import common
from . import data,selection,evaluation
from . import codec


def inspect(c,run,result,budget):
    if 'storage' in c and (run/'native_anchor').exists():codec.anchor(run,c,force=True)
    if budget['contract_digest']!=c['digest']:raise ValueError('foreign budget ledger')
    for name,cap in c['caps'].items():
        if not 0<=budget['used'][name]<=cap:raise ValueError('resource cap violated: '+name)
    if any(budget[n] is not None for n in ('pending_live','pending_forward','pending_external')):
        raise ValueError('unresolved scientific work cannot be complete')
    seal=common.read_json(run/'SOURCE_POOL_SEAL.json')
    if seal['selected']!=selection.source_pool(c,seal['rows']):raise ValueError('source membership changed')
    for row in seal['rows']:
        if common.episode_unit(run,'source_membership',row['key'])[0]!=row:raise ValueError('source seal differs from receipt')
        if row['initial_valid']:
            actual,a=common.episode_unit(run,'sources',row['key'])
            if actual!=row:raise ValueError('source trajectory differs from membership')
            case=dict(key=row['key'],start_step=0,limit=78,endpoint_sha256=row['endpoint_sha256'])
            data.validate_rollout(c,case,row,a);data.joined(run,row['key'],c)
    for row in common.read_json(run/'CORRECTIVE_GATE.json')['rows']:
        if row['outcome']=='FIRST_JOINT_SUCCESS_WITNESSED':
            actual,trace=common.episode_unit(run,'cases',row['key'])
            observed=data.expert_observations(run,c,dict(key=row['key'],cut_step=72),trace)
            if (not np.array_equal(observed['joint_state'][1:],trace['joint_state'].astype(np.float32))
                or not np.array_equal(trace['mocap_xy'][1:].astype(np.float32),trace['action_xy'])):
                raise ValueError('saved expert action/input alignment differs')
    gate=common.read_json(run/'CORRECTIVE_GATE.json');recomputed=selection.corrective_gate(c,gate['rows'])
    if any(gate[k]!=v for k,v in recomputed.items()):raise ValueError('corrective gate changed')
    counts={};physical=0
    # Every unit receipt includes an NPZ checksum. Re-read all saved evidence once.
    for stage in (run/'units').iterdir():
        if not stage.is_dir():continue
        counts[stage.name]=0
        for path in stage.glob('*.json'):
            receipt=common.read_json(path);row,a=common.episode_unit(run,stage.name,receipt['key'])
            if row.get('contract_digest')!=c['digest']:raise ValueError('foreign saved unit: '+str(path))
            counts[stage.name]+=1
            if stage.name in ('roll_chunks','expert_chunks'):physical+=row['controls']
    if physical!=budget['actual_live_controls']:raise ValueError('physical receipt/counter mismatch')
    if physical>budget['used']['live_controls']:raise ValueError('actual physical work exceeds reservations')
    if not gate['admitted']:
        if counts.get('features',0) or (run/'training').exists() or counts.get('rollouts',0)>24:
            raise ValueError('downstream work after failed data gate')
    elif result.get('evaluation_episodes')==80:
        measured=common.read_json(run/'EVALUATION_RESULT.json');rows={};retained={}
        for model in c['models']:
            rows[model]=[]
            for row in measured['rows'][model]:
                actual,a=common.episode_unit(run,'rollouts',row['case_key'])
                if actual!=row:raise ValueError('evaluation summary differs from raw receipt')
                case=dict(key=row['case_key'],start_step=0,limit=1000,endpoint_sha256=row['endpoint_sha256'])
                data.validate_rollout(c,case,row,a);data.joined(run,row['case_key'],c);rows[model].append(row)
            row=measured['retention_rows'][model];actual,a=common.episode_unit(run,'rollouts',row['case_key'])
            if actual!=row:raise ValueError('retention summary differs from raw receipt')
            data.validate_rollout(c,dict(key=row['case_key'],start_step=870,limit=1000,endpoint_sha256=row['endpoint_sha256']),row,a)
            data.joined(run,row['case_key'],c);retained[model]=row
        stats=evaluation.statistics(c,rows,retained)
        if any(measured[k]!=v for k,v in stats.items()):raise ValueError('matrix statistics do not recompute')
        from research.late_supervision.training import state_digest
        from .models import endpoint
        sampler=[]
        for model in c['models']:
            info=common.read_json(run/'training'/model/'RESULT.json')
            saved,_=endpoint(run/'training'/model,info['endpoint_sha256'],3800)
            if saved['identity']!=c['digest']+'|'+model:raise ValueError('trained endpoint identity changed')
            if state_digest(saved['sampler_rng'])!=info['sampler_sha256']:raise ValueError('training RNG differs')
            sampler.append((model,saved['sampler_rng']))
        for seed in (6101,6102):
            pair=[v for m,v in sampler if m.endswith(str(seed))]
            if state_digest(pair[0])!=state_digest(pair[1]):raise ValueError('paired exposure streams differ')
    return dict(status='PASS_SAVED_TECHNICAL_AUDIT',contract_digest=c['digest'],unit_counts=counts,
        actual_live_controls=physical,resource_caps_preserved=True,reading=result['reading'],
        scope='Saved byte/lineage/count/statistic checks; not independent scientific confirmation or GPU lifecycle qualification.')


def saved(c,run):
    result=common.read_json(run/'RESULT.json')
    if result['contract_digest']!=c['digest']:raise ValueError('foreign result')
    budget=common.read_json(run/'budget_ledger.json')
    if budget['session_open']:raise ValueError('worker ledger still open')
    return inspect(c,run,result,budget)
