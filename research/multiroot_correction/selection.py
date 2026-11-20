"""Outcome-blind source membership and explicit partial-supervision gates."""
import numpy as np
from .config import source_key

def source_pool(c,rows):
    indexed={r['key']:r for r in rows}
    expected={source_key(int(seed),root) for seed,roots in c['training_root_ids'].items() for root in roots}
    if len(indexed)!=len(rows) or set(indexed)!=expected:raise ValueError('complete fixed24-source accounting required')
    selected=[]
    for seed,roots in c['training_root_ids'].items():
        count=0
        for root in roots:
            r=indexed[source_key(int(seed),root)]
            if r['root_seed']!=root or r['source_seed']!=int(seed):raise ValueError('source assignment changed')
            if r['entry_available']:
                if r['entry_step']!=c['source_cut'] or not r['initial_valid']:raise ValueError('illegal72entry')
                if count<c['expert_attempts_per_source_seed']:
                    selected.append(dict(key=r['key'],source_seed=int(seed),root_seed=root,cut_step=c['source_cut']))
                    count+=1
    return selected

def corrective_gate(c,rows):
    eligible=[];rejected=[]
    for r in rows:
        reason=None
        if r['outcome']!='FIRST_JOINT_SUCCESS_WITNESSED':reason='no_first_joint_success_within_finite_cap'
        elif r['controls']<c['minimum_corrective_actions']:reason='fewer_than_six_actual_actions'
        elif not r.get('synchronized_rgb_valid',False):reason='synchronized_observations_not_qualified'
        elif not r.get('executed_h6_labels_valid',False):reason='executed_labels_not_qualified'
        if reason:rejected.append(dict(key=r['key'],reason=reason))
        else:eligible.append(r)
    if len({r['root_seed'] for r in eligible})!=len(eligible):raise ValueError('duplicate root cannot fill correction quota')
    sources={r['source_seed'] for r in eligible}
    admitted=len(eligible)>=c['minimum_corrective_roots'] and sources==set(c['optimization_seeds'])
    return dict(admitted=admitted,qualified_root_count=len(eligible),source_seeds=sorted(sources),
        eligible=[r['key'] for r in eligible],rejected=rejected,
        reading='CORRECTIVE_DATA_FEASIBLE' if admitted else 'CORRECTIVE_SOURCE_SHORTAGE_CLOSE_VERSION')

def balanced_indices(groups,count,cursor,uniforms,permutation):
    """Round-robin root exposure; per-context random draws never depend on root count."""
    groups=np.asarray(groups);unique=np.unique(groups)
    u=np.asarray(uniforms);order=np.asarray(permutation)
    if (not len(unique) or u.shape!=(count,) or order.shape!=(count,) or not np.array_equal(np.sort(order),np.arange(count))
        or not np.isfinite(u).all() or (u<0).any() or (u>=1).any()):raise ValueError('explicit complete sampling draws required')
    selected=[]
    for i in range(count):
        members=np.flatnonzero(groups==unique[(cursor+i)%len(unique)])
        selected.append(int(members[int(u[i]*len(members))]))
    return np.asarray(selected,dtype=np.int64)[order],int((cursor+count)%len(unique))

def h6_windows(data):
    n=len(data['action_xy'])
    if n<6:raise ValueError('short fragments cannot produce padded H6')
    if any(len(data[k])!=n+2 for k in ('cam_top','cam_side','joint_state')):raise ValueError('genuine previous/current timeline required')
    for i in range(n-5):
        yield i,{k:data[k][i:i+2].copy() for k in ('cam_top','cam_side','joint_state')},data['action_xy'][i:i+6].copy()
