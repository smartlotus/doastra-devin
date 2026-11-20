"""Recompute raw archive, native totals, first-hit/hold and numeric replay on CPU."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import math
import tarfile
import numpy as np
try:
    from pusht_r2.packet import decode, fingerprint
    from pusht_r2.rules import replay_errors
except ImportError:
    from research.matched_labeler.packet import decode, fingerprint
    from research.standard_reset_labeler.rules import replay_errors

TX={'live_controls','live_physics','replay_controls','replay_physics','trial_controls',
    'trial_physics','candidates','candidate_restores'}


def audit(archive,expected_root,contract_id):
    with tarfile.open(archive) as tf:
        members={m.name:m for m in tf.getmembers()}
        assert len(members)==len(tf.getmembers()) and all(m.isfile() for m in members.values())
        def raw(name): return tf.extractfile(members[name]).read()
        def obj(name): return json.loads(raw(name))
        manifest=obj('ARTIFACT_MANIFEST.json')
        assert len(manifest)+1==len(members)
        for a in manifest:
            content=raw(a['path'])
            assert len(content)==a['bytes'] and hashlib.sha256(content).hexdigest()==a['sha256']
        def packet(stem):
            envelope=obj(stem+'.json');content=raw(stem+'.npz')
            assert hashlib.sha256(content).hexdigest()==envelope['archive_sha256']
            with np.load(io.BytesIO(content),allow_pickle=False) as zipped:
                arrays={key:zipped[key] for key in zipped.files}
            assert len(arrays)==envelope['array_count']
            assert fingerprint(envelope['tree'],arrays)==envelope['fingerprint']
            return decode(envelope['tree'],arrays)
        row=obj('UNIT_RESULT.json');budget=obj('NATIVE_BUDGET.json')
        assert row['root']==expected_root and row['source_contract']==contract_id
        assert budget['pending'] is None
        totals={k:0 for k in budget['caps']};confirmed=dict(totals)
        txs=[json.loads(line) for line in raw('TRANSACTIONS.jsonl').splitlines()]
        for index,t in enumerate(txs,1):
            assert t['id']==index and t['status']=='COMPLETE_CONFIRMED'
            assert set(t['reserved'])<=TX and t['reserved']==t['confirmed']
            for key,n in t['reserved'].items(): totals[key]+=n;confirmed[key]+=n
        for line in raw('DIRECT_CHARGES.jsonl').splitlines():
            direct=json.loads(line);assert direct['key'] not in TX
            totals[direct['key']]+=direct['count']
        assert len(totals)==22 and totals==budget['charged']==row['native_charged']
        assert confirmed==budget['confirmed']==row['native_confirmed']
        assert all(budget['completed_physics'][k]==confirmed[k+'_physics'] for k in ('live','trial','replay'))
        stem=row['stem'];trace=packet(stem+'_trajectory');initial=packet(stem+'_initial')
        states=trace['states'];actions=np.asarray(trace['actions'],dtype=np.float32)
        assert len(states)==len(actions)+1 and len(actions)==row['steps']
        candidate_controls=0;candidate_count=0;selected_candidates=[];planned_actions=[]
        for plan_name in row['plans']:
            plan=obj(plan_name)
            assert plan['rule']=='Firststrictminimumoriginalscore' and len(plan['trials'])==48
            costs=[];paths=[]
            for index,trial_ref in enumerate(plan['trials']):
                trial=packet(trial_ref['stem']);path=np.asarray(trial['path'],dtype=np.float32)
                records=trial['records'];final=records[-1];truth=records[0]
                assert trial['candidate']==index and len(path)==trial_ref['controls']
                assert len(records)==len(path)+1 and 1<=len(path)<=429 and np.isfinite(path).all()
                assert np.all(path>=np.array([.075,-.17])-1e-7) and np.all(path<=np.array([.39,.17])+1e-7)
                assert np.linalg.norm(np.diff(np.vstack([truth['mocap_xy'],path]),axis=0),axis=1).max()<=.012+1e-7
                angle=math.atan2(math.sin(final['block_yaw']-truth['target_yaw']),
                                 math.cos(final['block_yaw']-truth['target_yaw']))
                expected_cost=float(np.sum((final['block_xy']-truth['target_xy'])**2)+.0036*angle**2)
                if final['block_z']<0 or final['block_z']>.08:expected_cost+=1.
                expected_cost+=len(path)*1e-7
                assert abs(expected_cost-trial['cost'])<1e-12 and trial_ref['cost']==trial['cost']
                for previous,current,action in zip(records,records[1:],path):
                    assert abs((current['time']-previous['time'])-.1)<1e-10
                    assert np.array_equal(current['mocap_xy'],action.astype(np.float64))
                costs.append(expected_cost);candidate_count+=1;candidate_controls+=len(path)
                paths.append(path)
            # np.argmin returns the first strict minimum, including exact ties.
            assert int(np.argmin(costs))==plan['selected']
            selected_candidates.append(plan['selected'])
            planned_actions.extend(paths[plan['selected']])
        assert candidate_count==totals['candidates']==totals['candidate_restores']
        assert candidate_controls==totals['trial_controls'] and candidate_controls*50==totals['trial_physics']
        assert len(row['plans'])==totals['sweeps']
        assert len(actions)==totals['live_controls'] and len(actions)*50==totals['live_physics']
        assert 2*(len(actions)+1)==totals['renders']
        assert totals['model_constructors']==1 and totals['data_constructors']==2 and totals['renderer_constructors']==1
        assert totals['scientific_reset']==1 and totals['teacher_calls']==totals['neural_calls']==totals['optimizer_updates']==0
        hits=[]
        for state in states:
            distance=np.linalg.norm(state['block_xy']-state['target_xy'])
            yaw=abs(np.degrees(np.arctan2(np.sin(state['block_yaw']-state['target_yaw']),
                                         np.cos(state['block_yaw']-state['target_yaw']))))
            assert abs(distance-state['dxy'])<1e-12 and abs(yaw-state['yaw_error_deg'])<1e-10
            hits.append(bool(distance<=.015 and yaw<=5))
        assert not hits[0]
        first=next((i for i,v in enumerate(hits) if v),None)
        assert first==row['first_hit']
        if row['status']=='QUALIFIED':
            assert first is not None and len(hits)>=first+11 and all(hits[first:first+11])
            assert row['held_controls']==10 and row['replay_ok']
            assert len(trace['replay_checks'])==len(actions)
            assert totals['replay_controls']==len(actions) and totals['replay_physics']==len(actions)*50
            assert totals['replay_reset']==totals['replay_initial_restores']==1 and totals['forward_calls']==2
            assert np.array_equal(np.asarray(planned_actions[:first],dtype=np.float32),actions[:first])
            assert np.array_equal(actions[first:],np.repeat(actions[first-1:first],10,axis=0))
        cameras_checked=0;replays_checked=0
        for i,state in enumerate(states):
            frame=initial if i==0 else packet('steps/'+stem+'_'+str(i).zfill(4))
            assert np.array_equal(frame['state']['joint_state'],state['joint_state'])
            for key in ('cam_top','cam_side'):
                image=frame['pixels'][key]
                assert image.shape==(224,224,3) and image.dtype==np.uint8 and float(image.std())>0
                cameras_checked+=1
            if i:
                assert np.array_equal(frame['action'],actions[i-1])
                if row['status']=='QUALIFIED':
                    replay=packet('steps/'+stem+'_replay_'+str(i).zfill(4))
                    checks=replay_errors(state,replay['state'])
                    assert all(v['passed'] for v in checks.values())
                    assert np.array_equal(replay['action'],actions[i-1])
                    replays_checked+=1
        return dict(status='PASS_RAW_HASH_COUNTER_HOLD_REPLAY_RECOMPUTE',root=expected_root,
                    source_contract=contract_id,native_fields=22,native_charged=totals,
                    frames_checked=cameras_checked,replay_controls_checked=replays_checked,
                    first_hit=first,held_controls=row['held_controls'],label_qualified=row['label_qualified'],
                    steps=row['steps'],files_checked=len(members),native_calls_by_audit=0,formal_updates=0,
                    candidates_recomputed=candidate_count,trial_controls_recomputed=candidate_controls,
                    selected_first_strict_minimum_by_sweep=selected_candidates,
                    all_candidate_scores_paths_timing_checked=True,live_selected_path_and_hold_actions_checked=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--root',type=int,required=True);p.add_argument('--contract',required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=audit(a.archive,a.root,a.contract)
    with a.output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
