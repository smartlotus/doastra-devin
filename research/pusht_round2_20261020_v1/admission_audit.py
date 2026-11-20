"""Read-only, state-specific raw admission checks; safe under python -O.

No environment is constructed. Censored prefixes are audited as prefixes and
never upgraded to qualified demonstrations. Unknown work remains quarantined.
"""
from pathlib import PurePosixPath
import hashlib
import io
import json
import math
import re
import tarfile
import numpy as np
try:
    from pusht_r2.packet import decode,fingerprint
    from pusht_r2.rules import TaskHold,replay_errors
except ImportError:
    from research.matched_labeler.packet import decode,fingerprint
    from research.standard_reset_labeler.rules import TaskHold,replay_errors

TX={'live_controls','live_physics','replay_controls','replay_physics','trial_controls',
    'trial_physics','candidates','candidate_restores'}


class AuditError(ValueError):pass


def require(value,message):
    if not value:raise AuditError(message)


def audit(archive,expected_root,contract_id):
    with tarfile.open(archive) as tf:
        all_members=tf.getmembers();members={m.name:m for m in all_members}
        require(len(members)==len(all_members),'Duplicate archive members')
        for m in all_members:
            p=PurePosixPath(m.name)
            require(m.isfile() and not p.is_absolute() and '..' not in p.parts and '\\' not in m.name,
                    'Unsafe archive member')
        def raw(name):
            require(name in members,'Missing raw artifact: '+name)
            return tf.extractfile(members[name]).read()
        def obj(name):return json.loads(raw(name))
        inventory=obj('ARTIFACT_MANIFEST.json')
        require(len(inventory)+1==len(members),'Manifest cardinality differs')
        require(len({r['path'] for r in inventory})==len(inventory),'Duplicate manifest path')
        require({r['path'] for r in inventory}==set(members)-{'ARTIFACT_MANIFEST.json'},'Manifest set differs')
        for r in inventory:
            b=raw(r['path']);require(len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256'],
                                   'Raw artifact hash differs: '+r['path'])
        def packet(stem):
            meta=obj(stem+'.json');b=raw(stem+'.npz')
            require(meta['schema']=='matched-labeler-packet-v1','Packet schema differs')
            require(hashlib.sha256(b).hexdigest()==meta['archive_sha256'],'Packet archive hash differs')
            with np.load(io.BytesIO(b),allow_pickle=False) as zipped:
                arrays={k:zipped[k] for k in zipped.files}
            require(len(arrays)==meta['array_count'] and fingerprint(meta['tree'],arrays)==meta['fingerprint'],
                    'Packet array/tree fingerprint differs')
            return decode(meta['tree'],arrays)
        row=obj('UNIT_RESULT.json');b=obj('NATIVE_BUDGET.json')
        require(row['root']==expected_root and row['source_contract']==contract_id,'Root/source contract differs')
        require(row['status'] in {'QUALIFIED','LABEL_FAIL','RESOURCE_CENSORED','UNKNOWN'},'Unrecognized unit status')
        require(len(b['caps'])==22 and set(b['charged'])==set(b['confirmed'])==set(b['caps']),'Native22field shape')
        require(all(type(n)is int and 0<=n<=b['caps'][k] for k,n in b['charged'].items()),'Native cap/type')
        totals={k:0 for k in b['caps']};actual=dict(totals)
        txs=[json.loads(line) for line in raw('TRANSACTIONS.jsonl').splitlines()] if 'TRANSACTIONS.jsonl' in members else []
        for index,t in enumerate(txs,1):
            require(t['id']==index and t['status']=='COMPLETE_CONFIRMED','Transaction sequence/status')
            require(set(t['reserved'])<=TX and t['reserved']==t['confirmed'],'Transaction reserved/actual differs')
            for k,n in t['reserved'].items():totals[k]+=n;actual[k]+=n
        direct=[json.loads(line) for line in raw('DIRECT_CHARGES.jsonl').splitlines()] if 'DIRECT_CHARGES.jsonl' in members else []
        for r in direct:
            require(r['key'] not in TX and r['key'] in totals and type(r['count'])is int and r['count']>=0,'Direct partition/type')
            totals[r['key']]+=r['count']
        pending=b['pending']
        if pending is not None:
            require(row['status']=='UNKNOWN','Pending native work cannot be qualified/censored')
            for k,n in pending['reserved'].items():totals[k]+=n
        accounting=(totals==b['charged'] and actual==b['confirmed'] and row.get('native_charged')==b['charged'])
        if row['status']=='UNKNOWN':
            return dict(status='UNKNOWN_QUARANTINED_NOT_TRAINABLE',original_status='UNKNOWN',root=expected_root,source_contract=contract_id,
                        archive_hashes_verified=True,accounting_reconciled=accounting,pending=pending,
                        charged=b['charged'],confirmed=b['confirmed'],label_qualified=False,
                        scientific_replay_performed=False,formal_updates=0)
        require(pending is None and accounting,'Completed unit accounting does not reconcile')
        require(all(b['completed_physics'][k]==actual[k+'_physics'] for k in ('live','trial','replay')),
                'Actual physics callbacks differ')
        initial_names=[n[:-5] for n in members if re.fullmatch(r'unit_\d+_initial\.json',n)]
        require(len(initial_names)==1,'Unique initial packet required')
        stem=initial_names[0][:-8];initial=packet(stem+'_initial')
        expected_delta=[0.,0.] if row['condition']=='home' else [.03,0.]
        require(row['condition'] in {'home','target_x_p030'} and row['delta']==expected_delta,'Registered condition/delta differs')
        require(initial['packet']['seed']==expected_root and initial['packet']['delta']==expected_delta,'Initial seed/delta packet differs')
        rng=np.random.default_rng(expected_root)
        expected_x=rng.uniform(.2,.3);expected_y=rng.uniform(-.05,.05);angle=rng.uniform(-.5,.5)
        free_pose=np.array([expected_x,expected_y,.01,np.cos(angle),0,0,np.sin(angle)])
        require(np.asarray(initial['state']['qpos']).shape==(13,) and
                np.allclose(initial['state']['qpos'][-7:],free_pose,rtol=0,atol=1e-12),'Actual root/reset distribution differs')
        expected_target=np.array([.25,0.])+expected_delta
        require(np.allclose(initial['state']['target_xy'],expected_target,rtol=0,atol=1e-12),'Actual reset target differs')
        frames=[initial];actions=[]
        step_names=sorted(n[:-5] for n in members if re.fullmatch(r'steps/'+stem+r'_\d{4}\.json',n))
        for index,name in enumerate(step_names,1):
            require(name=='steps/'+stem+'_'+str(index).zfill(4),'Missing/gapped actual live frame')
            frame=packet(name);frames.append(frame);actions.append(np.asarray(frame['action'],np.float32))
        states=[frame['state'] for frame in frames];actions=np.asarray(actions,np.float32)
        require(len(actions)==totals['live_controls'] and len(actions)*50==totals['live_physics'],'Live raw counter differs')
        require(2*len(frames)==totals['renders'],'Raw camera count differs')
        require(totals['model_constructors']==1 and totals['data_constructors']==2 and totals['renderer_constructors']==1,
                'Native constructors differ')
        require(totals['scientific_reset']==1 and totals['teacher_calls']==totals['neural_calls']==totals['optimizer_updates']==0,
                'Unregistered reset/neural/optimizer calls')
        first=None;hold=TaskHold();hits=[]
        for index,(frame,state) in enumerate(zip(frames,states)):
            require(np.array_equal(state['target_xy'],initial['state']['target_xy']),'Goal identity drift within episode')
            distance=float(np.linalg.norm(state['block_xy']-state['target_xy']))
            yaw=float(abs(np.degrees(np.arctan2(np.sin(state['block_yaw']-state['target_yaw']),np.cos(state['block_yaw']-state['target_yaw'])))))
            require(abs(distance-state['dxy'])<1e-12 and abs(yaw-state['yaw_error_deg'])<1e-10,'Pose predicate differs')
            hit=distance<=.015 and yaw<=5;hits.append(hit)
            hold.observe(index,hit,initial=index==0)
            if hit and first is None:first=index
            for camera in ('cam_top','cam_side'):
                image=frame['pixels'][camera]
                require(image.shape==(224,224,3) and image.dtype==np.uint8 and float(image.std())>0,'RGB health/shape')
            if index:
                require(abs((state['time']-states[index-1]['time'])-.1)<1e-10,'Live physics/observation timestamp differs')
        if hits[0]:
            require(row['status']=='LABEL_FAIL' and row.get('outcome')=='INITIAL_SUCCESS_INVALID',
                    'Initial success must remain an invalid label, never a qualified attempt')
        first=hold.first_hit
        fingerprint_initial=hashlib.sha256(states[0]['qpos'].tobytes()).hexdigest()
        if 'initial_fingerprint' in row:require(row['initial_fingerprint']==fingerprint_initial,'Initial physical identity differs')
        # Audit all saved candidate packets, including a final incomplete sweep.
        trials={};candidate_controls=0
        for name in sorted(n[:-5] for n in members if re.fullmatch(r'trials/'+stem+r'_sweep_\d+_trial_\d+\.json',n)):
            trial=packet(name);path=np.asarray(trial['path'],np.float32);records=trial['records'];truth=records[0];last=records[-1]
            require(1<=len(path)<=429 and len(records)==len(path)+1 and path.shape[1:]==(2,) and np.isfinite(path).all(),'Trial length/action')
            require(np.all(path>=np.array([.075,-.17])-1e-7) and np.all(path<=np.array([.39,.17])+1e-7),'Action workspace')
            require(np.linalg.norm(np.diff(np.vstack([truth['mocap_xy'],path]),axis=0),axis=1).max()<=.012+1e-7,'Action speed')
            angle=math.atan2(math.sin(last['block_yaw']-truth['target_yaw']),math.cos(last['block_yaw']-truth['target_yaw']))
            cost=float(np.sum((last['block_xy']-truth['target_xy'])**2)+.0036*angle**2)
            cost+=(1. if last['block_z']<0 or last['block_z']>.08 else 0.)+len(path)*1e-7
            require(abs(cost-trial['cost'])<1e-12,'Original candidate score differs')
            for previous,current,action in zip(records,records[1:],path):
                require(abs((current['time']-previous['time'])-.1)<1e-10 and np.array_equal(current['mocap_xy'],action.astype(np.float64)),
                        'Trial timestamp/action differs')
            trials[name]=dict(path=path,cost=trial['cost'],recomputed_cost=cost,trial=trial);candidate_controls+=len(path)
        require(len(trials)==totals['candidates']==totals['candidate_restores'],'Raw candidate count differs')
        require(candidate_controls==totals['trial_controls'] and candidate_controls*50==totals['trial_physics'],'Trial raw controls differ')
        plans=sorted(n for n in members if re.fullmatch(stem+r'_sweep_\d+\.json',n))
        plans.sort(key=lambda n:int(n.rsplit('_',1)[1][:-5]));chosen=[]
        for index,name in enumerate(plans):
            require(name==stem+'_sweep_'+str(index)+'.json','Complete sweep gap')
            plan=obj(name);require(plan['rule']=='Firststrictminimumoriginalscore' and len(plan['trials'])==48,'Original48candidate rule')
            costs=[];paths=[]
            for candidate,ref in enumerate(plan['trials']):
                t=trials[ref['stem']]
                require(t['trial']['candidate']==candidate and t['trial']['sweep']==index,'Candidate/sweep identity')
                require(ref['cost']==t['cost'] and ref['controls']==len(t['path']),'Candidate reference differs')
                costs.append(t['cost']);paths.append(t['path'])
            require(int(np.argmin(costs))==plan['selected'],'Selected first strict minimum differs')
            chosen.extend(paths[plan['selected']])
        if row['status']=='RESOURCE_CENSORED':
            require(not row['label_qualified'] and first is None,'Censored prefix cannot be a successful label')
            require(totals['replay_controls']==totals['replay_physics']==0,'Unexpected censored replay')
            require(len(plans)<=totals['sweeps']<=len(plans)+1,'Partial final sweep accounting')
            if row.get('error')=='PER_UNIT_TRIAL_CAP':
                require(0<totals['trial_controls']<=25000 and len(plans)<totals['sweeps'],'Trial-cap censoring evidence')
            require(np.array_equal(np.asarray(chosen[:len(actions)],np.float32),actions),'Censored live actions differ from completed selected plans')
            outcome='RESOURCE_CENSORED_PREFIX_AUDITED_NOT_TRAINABLE'
        else:
            require(row['first_hit']==first and row['held_controls']==hold.held_controls,'First-hit/hold terminal differs')
            require(row['outcome']==hold.outcome,'Actual TaskHold outcome differs')
            require(totals['sweeps']==len(plans) and len(trials)==48*len(plans),'Complete sweep/candidate cardinality')
            trace=packet(stem+'_trajectory')
            require(len(trace['states'])==len(states) and np.array_equal(np.asarray(trace['actions'],np.float32),actions),'Trajectory/live frame mismatch')
            for actual_state,stored in zip(states,trace['states']):
                require(all(v['passed'] for v in replay_errors(actual_state,stored).values()),'Trajectory state mismatch')
            if first is not None:
                require(np.array_equal(np.asarray(chosen[:first],np.float32),actions[:first]),'Selected/live actions mismatch')
                require(np.array_equal(actions[first:],np.repeat(actions[first-1:first],len(actions)-first,axis=0)),'Hold action mismatch')
            if row['status']=='QUALIFIED':
                require(hold.outcome=='FIRST_HIT_AND_HOLD_PASS' and row['label_qualified'] and row['replay_ok'],'Qualified task gate')
                require(totals['replay_controls']==len(actions) and totals['replay_physics']==50*len(actions),'Replay raw count differs')
                require(totals['replay_reset']==totals['replay_initial_restores']==1 and totals['forward_calls']==2,'Replay reset/forward count')
                for index,state in enumerate(states[1:],1):
                    r=packet('steps/'+stem+'_replay_'+str(index).zfill(4))
                    require(all(v['passed'] for v in replay_errors(state,r['state']).values()),'Numeric replay mismatch')
                    require(np.array_equal(r['action'],actions[index-1]),'Replay action mismatch')
                outcome='QUALIFIED_RAW_ADMISSION_PASS'
            else:
                require(not row['label_qualified'] and not row['replay_ok'] and totals['replay_controls']==0,'Failed label promoted')
                outcome='LABEL_FAIL_RAW_OUTCOME_CONFIRMED_NOT_TRAINABLE'
        return dict(status=outcome,root=expected_root,source_contract=contract_id,
                    label_qualified=row['status']=='QUALIFIED',original_status=row['status'],
                    native_fields=22,raw_hashes_verified=True,initial_fingerprint=fingerprint_initial,
                    first_hit=first,held_controls=hold.held_controls,live_controls=len(actions),
                    candidates_recomputed=len(trials),trial_controls_recomputed=candidate_controls,
                    complete_sweeps=len(plans),charged_sweeps=totals['sweeps'],
                    frames_checked=2*len(frames),files_checked=len(members),
                    native_calls_by_audit=0,formal_updates=0)
