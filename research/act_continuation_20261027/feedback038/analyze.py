"""Offline complete-window verification; shadow commands are never expert labels."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .prepare import ROOT,OUT,read,sha,save
from .collect import application,decoded
from research.pusht_act_pool_20261021.portable_unit.vendor_data import observation_numpy
from research.act_time_20261021.serving import OBS_KEYS


def normalized_hash(arrays):
    h=hashlib.sha256()
    for key in OBS_KEYS:
        value=np.ascontiguousarray(arrays[key][None])
        h.update(key.encode());h.update(str(value.shape).encode());h.update(str(value.dtype).encode());h.update(value.tobytes())
    return h.hexdigest()


def distribution(values):
    return dict(n=len(values),median=float(np.median(values)) if values else None,
        p90=float(np.quantile(values,.9)) if values else None,max=max(values) if values else None)


def analyze(directory,plan_path):
    directory=Path(directory);plan=read(plan_path);terminal=read(directory/'TERMINAL.json')
    if terminal['status']!='COMPLETE_FIXED_SIX_CASE_WINDOWS' or terminal['completed_cases']!=6 or terminal['plan_sha256']!=sha(plan_path):
        raise ValueError('Complete original six-case owner evidence required')
    if sha(OUT/'HISTORICAL_PREFIX.json')!=plan['historical_prefix_sha256']:raise ValueError('Historical comparison changed')
    prefixes={r['unit']:r for r in read(OUT/'HISTORICAL_PREFIX.json')}
    inventory=read(directory/'INVENTORY.json')['files']
    expected={r['path'] for r in inventory}
    if len(expected)!=len(inventory) or sum(r['bytes'] for r in inventory)>plan['budget']['output_bytes']:raise ValueError('Inventory budget/membership')
    for item in inventory:
        path=(directory/item['path']).resolve();path.relative_to(directory.resolve())
        if path.is_symlink() or path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:raise ValueError('Actual evidence bytes changed')
    # The original deployment adapter and original train-only statistics.
    stats=read(ROOT/'research/pusht_formal_act_20261024/data_manifest.json')['stats']
    from research.pusht_act_pool_20261021.portable_unit.manifest import digest
    if any(digest(stats)!=m['normalization_sha256'] for m in plan['model_contract'].values()):raise ValueError('Original normalization changed')
    results=[]
    for case in plan['cases']:
        base=directory/f"case{case['index']:02d}";result=read(base/'RESULT.json')
        rows=[json.loads(line) for line in (base/'STEPS.jsonl').read_text().splitlines()]
        if result['status']!='CASE_COMPLETE' or result['historical_unit']!=case['historical_unit'] or len(rows)!=result['controls']:
            raise ValueError('Case identity/count differs')
        if not (1<=len(rows)<=180) or (not result['observed_success'] and len(rows)!=180):raise ValueError('Partial window')
        history=prefixes[case['historical_unit']];old_actions=history['actions']
        differences=[];action_deltas=[];state_deltas=[];block_motion=[]
        for t,row in enumerate(rows):
            if row['t']!=t or row['served']['t']!=t or row['served']['arm']!='ACT_H6' or row['shadow_applied'] is not False or row['expert_label'] is not None:
                raise ValueError('Actual H6/no-expert semantics differ')
            for sample in (row['observation'],row['next_observation']):
                if sample['path'] not in expected:raise ValueError('Uninventoried actual observation')
                path=directory/sample['path']
                if path.stat().st_size!=sample['bytes'] or sha(path)!=sample['sha256']:raise ValueError('Per-step sample binding differs')
            with np.load(directory/row['observation']['path'],allow_pickle=False) as sample:
                if set(sample.files)!={'cam_top','cam_side','joint_state'}:raise ValueError('Raw observation inventory')
                values=observation_numpy({k:sample[k] for k in ('cam_top','cam_side')},sample['joint_state'],stats)
                if not np.array_equal(sample['joint_state'],np.asarray(row['state_before']['joint_state'],np.float32)):
                    raise ValueError('Actual proprioception/state chronology differs')
                if normalized_hash(values)!=row['served']['observation_sha256']:raise ValueError('Recorded input differs from real RGB/proprio')
            command=np.asarray(row['applied_float32_xy_m'],np.float32)
            if not np.array_equal(command,np.asarray(row['served']['action_xy_m'],np.float32)):raise ValueError('Served/applied action differs')
            application(command,row['state_after'])
            fresh=decoded(row['fresh_chunk_normalized'][0],stats['action'])
            delta=float(np.linalg.norm(fresh.astype(float)-command.astype(float))*1000)
            if not np.array_equal(fresh,np.asarray(row['fresh_offset0_float32_xy_m'],np.float32)) or not np.isclose(delta,row['fresh_minus_queued_l2_mm'],rtol=1e-12,atol=1e-12):raise ValueError('Fresh/queued calculation differs')
            if t%6==0 and (row['fresh_kind']!='REUSED_ACTUAL_H6_QUERY' or delta!=0):raise ValueError('Query-boundary reuse differs')
            if t%6 and row['fresh_kind']!='NON_APPLIED_SHADOW':raise ValueError('Non-query shadow required')
            if t and (row['observation']!=rows[t-1]['next_observation'] or row['state_before']!=rows[t-1]['state_after']):raise ValueError('Observation chronology differs')
            differences.append(delta)
            if t<len(old_actions):action_deltas.append(float(np.linalg.norm(command.astype(float)-np.asarray(old_actions[t],float))*1000))
            if t+1<len(history['states']):state_deltas.append(float(np.linalg.norm(np.asarray(row['state_after']['block_xy'])-history['states'][t+1]['block_xy'])*1000))
            block_motion.append(float(np.linalg.norm(np.asarray(row['state_after']['block_xy'])-row['state_before']['block_xy'])))
        final=rows[-1]['state_after'];success=final['dxy']<=.015 and final['yaw_error_deg']<=5
        if success!=result['observed_success']:raise ValueError('Original first-hit success semantics')
        windows=[]
        for start,end in ((0,60),(60,120),(120,180)):
            indices=list(range(start,min(end,len(rows))))
            windows.append(dict(start=start,end_exclusive=end,available_controls=len(indices),
                shadow_only_difference_mm=distribution([differences[t] for t in indices if t%6]),
                block_xy_step_mm=distribution([block_motion[t]*1000 for t in indices]),
                minimum_task_distance_mm=min((rows[t]['state_after']['dxy']*1000 for t in indices),default=None),
                minimum_yaw_error_deg=min((rows[t]['state_after']['yaw_error_deg'] for t in indices),default=None)))
        results.append(dict(case=case,controls=len(rows),actual_observed_success=success,
            diagnostic_cap_not_task_failure=not success,windows=windows,
            by_h6_offset=[dict(offset=j,queued_vs_fresh_mm=distribution(differences[j::6])) for j in range(6)],
            historical_action_delta_mm=distribution(action_deltas),historical_block_xy_delta_mm=distribution(state_deltas),
            first_historical_action_difference_index=next((i for i,x in enumerate(action_deltas) if x!=0),None),
            actual_last_block_xy_change_control=next((i for i in range(len(block_motion)-1,-1,-1) if block_motion[i]>1e-9),None),
            raw_step_records=len(rows)))
    return dict(status='VERIFIED_SIX_REAL_OBSERVATION_WINDOWS_NOT_CAUSAL_H1_TEST',cases=results,
        plan_sha256=sha(plan_path),limitations=plan['limitation'],expert_labels_created=0,
        provider_identity_verified_here=False,provider_release_verified_here=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--directory',required=True);p.add_argument('--plan',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();save(a.output,analyze(a.directory,a.plan))
