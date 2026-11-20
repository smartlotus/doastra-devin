"""Outcome-blind state selection and fixed small-screen interpretation.

Pure saved-array/receipt operations. No simulator, model, training or launch.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np


@dataclass(frozen=True)
class Selection:
    first_step: int = 300
    last_step: int = 900
    decision_stride: int = 6
    absolute_horizon: int = 1000
    recovery_distance_min_m: float = .015
    near_distance_max_m: float = .035
    yaw_above_deg: float = 5.
    motion_window_controls: int = 12
    max_block_net_m: float = .0002


RULE = Selection()
TARGET_RECOVERY = 12
TARGET_SENTINEL = 8
RECOVERY_ROOT_CAP = 24
SENTINEL_ROOT_CAP = 12


def first_entry(block_xy, dxy, yaw_deg, *, purpose='recovery', rule=RULE):
    """Select the FIRST eligible H6 boundary using only control-prefix truth.

    Small net displacement is the selection rule. It does not prove absence
    of motion: a returning/oscillating path may have a small net displacement.
    The path length is retained as a separate descriptive measurement.
    """
    block=np.asarray(block_xy,dtype=np.float64)
    distance=np.asarray(dxy,dtype=np.float64);yaw=np.asarray(yaw_deg,dtype=np.float64)
    if (purpose not in ('recovery','finishing_sentinel') or block.ndim!=2 or block.shape[1]!=2
        or distance.shape!=(len(block),) or yaw.shape!=(len(block),)
        or not np.isfinite(block).all() or not np.isfinite(distance).all() or not np.isfinite(yaw).all()
        or (distance<0).any() or (yaw<0).any()):
        raise ValueError('finite matched control-prefix physical arrays required')
    hits=np.flatnonzero((distance<=.015)&(yaw<=5.))
    if len(hits) and hits[0]!=len(block)-1:
        raise ValueError('source Control trace continued beyond first task success')
    for step in range(rule.first_step,min(rule.last_step,len(block)-1)+1):
        if step%rule.decision_stride or step<rule.motion_window_controls:continue
        if distance[step]>rule.near_distance_max_m or yaw[step]<=rule.yaw_above_deg:continue
        window=block[step-rule.motion_window_controls:step+1]
        net=float(np.linalg.norm(window[-1]-window[0]))
        path=float(np.linalg.norm(np.diff(window,axis=0),axis=1).sum())
        if purpose=='recovery' and (distance[step]<rule.recovery_distance_min_m or net>rule.max_block_net_m):continue
        return {'step':step,'distance_m':float(distance[step]),'yaw_deg':float(yaw[step]),
                'recent_block_net_m':net,'recent_block_path_m':path,'purpose':purpose}
    return None


def outcome_cells(rows, expected_n):
    seen=set();counts={'both_success':0,'both_failure':0,'candidate_only':0,'control_only':0}
    for row in rows:
        key=row['root_seed']
        if key in seen:raise ValueError('one state per source root and optimization seed required')
        seen.add(key)
        if row.get('valid') is not True:raise ValueError('technical invalidity is not a policy failure')
        a,b=row['control_success'],row['candidate_success']
        if type(a) is not bool or type(b) is not bool:raise ValueError('Boolean physical outcomes required')
        counts['both_success' if a and b else 'both_failure' if not a and not b else 'control_only' if a else 'candidate_only']+=1
    if len(rows)>expected_n:raise ValueError('predeclared sample quota exceeded')
    n=len(rows);w=counts['candidate_only'];loss=counts['control_only']
    return dict(counts,n=n,net_wins=w-loss,paired_difference_pp=(w-loss)/n*100 if n else None,
                zero_rescue_pointwise_95_upper=1-.05**(1/n) if n and w==0 else None)


def interpret(recovery, sentinel):
    """A route-screening rule, not a formal significance/generalization claim."""
    if set(recovery)!={'6101','6102'} or set(sentinel)!=set(recovery):raise ValueError('both fixed seeds required')
    rec={s:outcome_cells(recovery[s],TARGET_RECOVERY) for s in recovery}
    ret={s:outcome_cells(sentinel[s],TARGET_SENTINEL) for s in sentinel}
    if any(v['candidate_only'] or v['both_failure'] for v in ret.values()):raise ValueError('sentinel membership requires a completed Control success')
    if any(v['control_only'] for v in ret.values()):reading='FINISHING_SENTINEL_DAMAGE'
    elif any(v['n']!=TARGET_RECOVERY for v in rec.values()):reading='INSUFFICIENT_RECOVERY_OPPORTUNITIES'
    elif any(v['n']!=TARGET_SENTINEL for v in ret.values()):reading='INSUFFICIENT_FINISHING_SENTINELS'
    elif all(v['net_wins']>=4 and v['control_only']<=1 for v in rec.values()):reading='CONDITIONAL_TRANSFER_SCREEN_SIGNAL'
    elif all(v['candidate_only']==0 for v in rec.values()):reading='NO_RESCUES_AT_BOTH_SEEDS'
    else:reading='CONDITIONAL_TRANSFER_NOT_ESTABLISHED'
    return {'reading':reading,'recovery':rec,'finishing_sentinel':ret,
            'scope':'Conditional Control-induced state distribution; small development-transfer screen. No full-reset efficacy, broad retention noninferiority, strict historical disjointness or novelty established.'}


def budget_geometry():
    # Reuse source-Control suffixes for the paired Control outcome. Candidate
    # starts from a full cut snapshot; NO prefix replay is included here.
    recovery_source=2*RECOVERY_ROOT_CAP*RULE.absolute_horizon
    recovery_candidate=2*TARGET_RECOVERY*(RULE.absolute_horizon-RULE.first_step)
    sentinel_source=2*SENTINEL_ROOT_CAP*RULE.absolute_horizon
    sentinel_candidate=2*TARGET_SENTINEL*(RULE.absolute_horizon-RULE.first_step)
    return {'selection':asdict(RULE),'distinct_root_id_cap':36,'control_source_rollouts_cap':72,
            'candidate_branches_cap':40,'nominal_control_steps':recovery_source+recovery_candidate+sentinel_source+sentinel_candidate,
            'components':dict(recovery_source=recovery_source,recovery_candidate=recovery_candidate,
                              sentinel_source=sentinel_source,sentinel_candidate=sentinel_candidate),
            'total_actual_control_cap_proposed':100000,'qualification_controls_proposed':2000,
            'qualification_separate_from_main':True,
            'critical_assumption':'Exact direct native cut restoration and reused source-Control suffixes. Any replay/retry consumes the same100000 cap and may leave an incomplete result; no implicit budget extension.',
            'execution_enabled':False}
