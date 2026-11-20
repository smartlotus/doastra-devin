"""Bounded offline timing decomposition of committed batch04; no simulation."""
import csv
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from .intake import sha, need
from . import predicate_core as core

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'reports/b2_kaggle_20261026'
SOURCE=BASE/'batch04_recovery002'


def read(p):return json.loads(Path(p).read_bytes())


def decompose(a,spec):
    n=len(a['action'])
    need(len(a['phase'])==n and len(a['time'])==n+1,'ACTION_STATE_PHASE_ALIGNMENT')
    need(np.allclose(a['time'],np.arange(n+1)/spec['control_hz'],rtol=0,atol=1e-12),'ACCEPTED_CLOCK')
    ticks=[];history=False;streak=0;phase_tick=0;last=None
    initial_xy=a['object_pose'][0][:2]
    for i in range(1,n+1):
        phase=str(a['phase'][i-1]);phase_tick=phase_tick+1 if phase==last else 1;last=phase
        obj=a['object_pose'][i][:3];ee=a['ee_pose'][i][:3]
        finite=all(math.isfinite(float(x)) for k in core.FIELDS[:5] for x in np.asarray(a[k][i]).ravel())
        grasp=bool(a['fixed_contact'][i] and a['moving_contact'][i])
        elevated=bool(obj[2]>=spec['cube_half_size']+spec['lift_height'])
        history=history or (finite and grasp and elevated and not a['table_contact'][i])
        linear=bool(a['linear_speed'][i]<=spec['max_linear_speed'])
        angular=bool(a['angular_speed'][i]<=spec['max_angular_speed'])
        components=dict(finite=finite,historical_lifted=bool(history),elevated=elevated,grasped=grasp,
                        linear_stable=linear,angular_stable=angular)
        ready=all(components.values());streak=streak+1 if ready else 0
        ticks.append(dict(frame=i,time=float(a['time'][i]),action_index=i-1,action_phase=phase,
            phase_action_ordinal=phase_tick,next_action_phase=str(a['phase'][i]) if i<n else None,
            components=components,not_ready=[k for k,v in components.items() if not v],
            ready=ready,streak=streak,z=float(obj[2]),linear_speed=float(a['linear_speed'][i]),
            angular_speed=float(a['angular_speed'][i]),table_contact=bool(a['table_contact'][i]),
            action=[float(v) for v in a['action'][i-1]],
            lift_target_ee_error=float(np.linalg.norm(ee-np.array([*initial_xy,.085])))))
    intervals=[]
    for t in ticks:
        if t['ready'] and (not intervals or intervals[-1]['end']!=t['frame']-1):
            intervals.append(dict(start=t['frame'],end=t['frame']))
        elif t['ready']:intervals[-1]['end']=t['frame']
    for q in intervals:
        q.update(count=q['end']-q['start']+1,
                 timestamp_span=float(a['time'][q['end']]-a['time'][q['start']]),
                 accepted_tick_credit=(q['end']-q['start']+1)/spec['control_hz'],
                 before=ticks[q['start']-2] if q['start']>1 else None,
                 first=ticks[q['start']-1],last=ticks[q['end']-1],
                 after=ticks[q['end']] if q['end']<n else None)
    switches=[dict(action_index=i,post_action_frame=i+1,time_before_action=float(a['time'][i]),
                   previous=str(a['phase'][i-1]),current=str(a['phase'][i]))
              for i in range(1,n) if a['phase'][i]!=a['phase'][i-1]]
    return dict(accepted_actions=n,states=n+1,clock_max_error=float(np.max(np.abs(a['time']-np.arange(n+1)/spec['control_hz']))),
                max_ready=max([t['streak'] for t in ticks],default=0),intervals=intervals,switches=switches,ticks=ticks)


def main():
    cpu=time.process_time();wall=time.monotonic()
    scope=read(BASE/'TIMING_SCOPE_004.json');out=BASE/'timing004'
    need(not out.exists(),'OUTPUT_EXISTS_NO_RECOMPUTE')
    commit=SOURCE/'processed/COMMITTED.json'
    need(sha(commit)==scope['input_commit_sha256'],'ORIGINAL_COMMIT_IDENTITY')
    inputs={str(commit.relative_to(ROOT)):sha(commit)}
    c=read(commit)
    for name,digest in c['files'].items():
        path=commit.parent/name;need(sha(path)==digest,'COMMITTED_MEMBER_DRIFT');inputs[str(path.relative_to(ROOT))]=digest
    parents=read(commit.parent/'PARENT_MAP.json')
    need([p['root'] for p in parents]==scope['roots'],'EXACT_TWENTY_ROOTS')
    old_rows={int(r['root']):r for r in csv.DictReader((commit.parent/'STAGE_TABLE.csv').open(encoding='utf-8-sig'))}
    expert=ROOT/'extensions/manipulation_lab/src/manipulation_lab/expert.py'
    worker=ROOT/'reports/branch1_fresh_batch04_20261023/runtime/cloud_root.py'
    need(sha(SOURCE/'incremental.py')==sha(Path(core.__file__))==c['core_sha256'],'PREDICATE_IDENTITY')
    details=[];rows=[]
    for p in parents:
        need(time.process_time()-cpu<scope['limits']['cpu_seconds'],'CPU_CAP')
        root=p['root'];folder=SOURCE/'inputs'/f'source_{root}'
        contract_path=folder/'CONTRACT.json';contract=read(contract_path)
        need(sha(contract_path)==p['source_contract_sha256'],'SOURCE_CONTRACT')
        need(sha(expert)==contract['source_identity']['files']['src/manipulation_lab/expert.py']
             and sha(worker)==contract['worker_revision_sha256'],'PHASE_PRODUCER_SOURCE')
        raw=folder/'episodes'/str(root)/'trace.npz';episode_path=raw.with_name('episode.json')
        need(sha(raw)==p['original_trace_sha256'] and sha(episode_path)==p['original_receipt_sha256'],'RAW_SOURCE_IDENTITY')
        for path in (contract_path,raw,episode_path):inputs[str(path.relative_to(ROOT))]=sha(path)
        with np.load(raw,allow_pickle=False) as z:
            a={k:z[k].copy() for k in scope['read_fields']}
        episode=read(episode_path);spec=contract['task_spec']
        need(len(a['action'])==episode['steps'],'EPISODE_COUNT')
        # Validate finite/typed arrays using the exact original predicates.
        original=core.predicates({k:a[k].tolist() for k in (*core.FIELDS,'time')},episode['steps'],spec)
        need(original['status']=='VALID' and original['full_success']==episode['success'],'PARENT_RECONCILIATION')
        d=decompose(a,spec)
        need(d['max_ready']==int(old_rows[root]['max_lift_ready_streak'])==original['max_lift_ready_streak'],'STREAK_RECONCILIATION')
        d.update(root=root,trace_sha256=sha(raw),source_role='simulation_expert',original_full_place=episode['success'],
                 committed_stable_lift5=old_rows[root]['stable_lift5'],spec=spec)
        details.append(d)
        longest=[q for q in d['intervals'] if q['count']==d['max_ready']]
        rows.append(dict(root=root,trace_sha256=d['trace_sha256'],accepted_actions=d['accepted_actions'],states=d['states'],
            clock_max_error=d['clock_max_error'],max_ready=d['max_ready'],interval_count=len(d['intervals']),
            all_ready_intervals=json.dumps([[q['start'],q['end'],q['count']] for q in d['intervals']]),
            longest_phase_sequences=json.dumps([[t['action_phase'] for t in d['ticks'][q['start']-1:q['end']]] for q in longest]),
            entrance_missing=json.dumps([q['before']['not_ready'] if q['before'] else ['NO_PREVIOUS_ACCEPTED_SAMPLE'] for q in longest]),
            exit_missing=json.dumps([q['after']['not_ready'] if q['after'] else ['TERMINAL'] for q in longest]),
            longest_timestamp_spans=json.dumps([q['timestamp_span'] for q in longest]),
            original_full_place=episode['success'],stable_lift5=original['stable_lift5']))
    for path in (expert,worker,Path(core.__file__),BASE/'TIMING_SCOPE_004.json'):
        inputs[str(path.relative_to(ROOT))]=sha(path)
    # Verify inputs remained unchanged throughout the read-only calculation.
    need(all(sha(ROOT/path)==h for path,h in inputs.items()),'INPUT_CHANGED_DURING_ANALYSIS')
    outputs={'DETAILS.json':json.dumps(details,indent=2).encode(),
             'INPUT_IDENTITIES.json':json.dumps(inputs,indent=2).encode()}
    import io
    s=io.StringIO();writer=csv.DictWriter(s,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    outputs['TWENTY_ROOTS.csv']=s.getvalue().encode()
    outputs['SUMMARY.json']=json.dumps(dict(status='OFFLINE_TIMING_DECOMPOSITION_COMPLETE',existing_expert_roots=20,
        new_samples=0,new_native_model_optimizer_calls=0,phase_label_semantics='phase[i-1] is captured before expert.action at state[i-1], whose accepted action yields state[i]',
        max_ready_counts={str(k):sum(r['max_ready']==k for r in rows) for k in sorted({r['max_ready'] for r in rows})},
        exit_components=[dict(root=r['root'],missing=json.loads(r['exit_missing'])) for r in rows],
        cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,code_sha256=sha(Path(__file__))),indent=2).encode()
    need(sum(map(len,outputs.values()))<=scope['limits']['output_bytes'],'OUTPUT_CAP')
    need(time.process_time()-cpu<scope['limits']['cpu_seconds'],'CPU_CAP')
    out.mkdir()
    for name,data in outputs.items():(out/name).write_bytes(data)
    (out/'MANIFEST.json').write_text(json.dumps({name:dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest()) for name,data in outputs.items()},indent=2))
    print(outputs['SUMMARY.json'].decode())


if __name__=='__main__':main()
