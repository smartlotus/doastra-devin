"""Independent saved-evidence checks, with no native or learned-model calls."""
import hashlib
import copy
import time
from pathlib import Path
import numpy as np
from research.matched_labeler.verify import evidence
from research.matched_labeler.budget import read
from .io import write
from research.standard_reset_labeler.rules import TaskHold,replay_errors
from research.p3a_data_scale.analysis import analyse
from .counters import full_counter_audit


class Inputs:
    """Snapshot and a read-only deadline; the reducer cannot persist a budget."""
    def __init__(self,b):
        self.run=b.run;self.s=copy.deepcopy(b.s)
        remaining=min(b.c['total_s']-sum(b.s['spent_s'].values()),b.c['stage_caps_s'][b.phase]-b.s['spent_s'][b.phase])
        self.deadline=time.monotonic()+remaining
    def guard(self):
        if time.monotonic()>=self.deadline:raise RuntimeError('Saved audit deadline reached')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_collection(c,b):
    folder=b.run/'collection';raw=read(folder/'RESULT.json');rows=raw['rows'];budget=read(folder/'NATIVE_BUDGET.json')
    if len(rows)!=len(c['collection_units']) or raw['contract_digest']!=c['digest'] or budget['contract_digest']!=c['digest'] or budget['pending']:raise ValueError('Collection identity/completion differs')
    totals=dict(live_controls=0,replay_controls=0,trial_controls=0,candidates=0,sweeps=0,renders=0)
    fingerprints=set();raw_files={}
    def load(stem):
        b.guard();data,meta=evidence(stem)
        for suffix in ('.json','.npz'):
            p=Path(stem).with_suffix(suffix);raw_files[str(p.relative_to(folder))]=sha(p)
        return data
    for number,(unit,row) in enumerate(zip(c['collection_units'],rows)):
        if any(row[k]!=unit[k] for k in ('key','root','condition','delta','ordinal')):raise ValueError('Registered root/order identity differs')
        if read(folder/(row['stem']+'_receipt.json'))!=row:raise ValueError('Receipt differs from collected row')
        if row['initial_fingerprint'] in fingerprints:raise ValueError('Duplicate physical initial state')
        fingerprints.add(row['initial_fingerprint'])
        initial=load(folder/(row['stem']+'_initial'));trace=load(folder/(row['stem']+'_trajectory'))
        states=trace['states'];actions=trace['actions'];n=len(actions)
        if len(states)!=n+1 or n>1000 or n!=row['controls'] or n!=row['steps']:raise ValueError('Executed trace length')
        if not np.array_equal(initial['state']['integration'],states[0]['integration']):raise ValueError('Initial trajectory alignment')
        if hashlib.sha256(states[0]['qpos'].tobytes()).hexdigest()!=row['initial_fingerprint']:raise ValueError('Initial fingerprint recomputation')
        task=TaskHold()
        for index,state in enumerate(states):
            distance=float(np.linalg.norm(state['block_xy']-state['target_xy']))
            yaw=float(abs(np.degrees(np.arctan2(np.sin(state['block_yaw']-state['target_yaw']),np.cos(state['block_yaw']-state['target_yaw'])))))
            if abs(distance-state['dxy'])>1e-12 or abs(yaw-state['yaw_error_deg'])>1e-10:raise ValueError('Predicate geometry differs')
            outcome=task.observe(index,distance<=.015 and yaw<=5,initial=index==0)
            if outcome!='RUNNING' and index!=n:raise ValueError('Execution beyond first terminal state')
            saved=initial if index==0 else load(folder/'steps'/(row['stem']+'_'+str(index).zfill(4)))
            if index:
                if not np.array_equal(saved['action'],actions[index-1]) or not np.array_equal(saved['state']['integration'],state['integration']):raise ValueError('Actual saved action/state differs')
                if abs(state['time']-states[index-1]['time']-.1)>1e-12:raise ValueError('Control physics clock differs')
            for camera in ('cam_top','cam_side'):
                image=saved['pixels'][camera]
                if image.shape!=(224,224,3) or image.dtype!=np.uint8 or float(image.std())<1:raise ValueError('Malformed/constant actual RGB')
            totals['renders']+=2
        if row['outcome']!=task.outcome or row['first_hit']!=task.first_hit or row['held_controls']!=task.held_controls:raise ValueError('Firsthit/hold evidence differs')
        qualified=task.outcome=='FIRST_HIT_AND_HOLD_PASS'
        if row['label_qualified']!=qualified or row['replay_ok']!=qualified:raise ValueError('Label/replay scope differs')
        if qualified:
            for index,(state,action) in enumerate(zip(states[1:],actions),1):
                saved=load(folder/'steps'/(row['stem']+'_replay_'+str(index).zfill(4)))
                if not np.array_equal(saved['action'],action) or not all(x['passed'] for x in replay_errors(state,saved['state']).values()):raise ValueError('Replay evidence differs')
            totals['replay_controls']+=n
        totals['live_controls']+=n;unit_trial=0
        for name in row['plans']:
            plan=read(folder/name);raw_files[name]=sha(folder/name);trials=plan['trials']
            if len(trials)!=48 or plan['selected']!=min(range(48),key=lambda i:trials[i]['cost']):raise ValueError('Firststrictminimum candidate selection differs')
            totals['sweeps']+=1
            for trial_row in trials:
                trial=load(folder/trial_row['stem']);records=trial['records'];path=trial['path']
                if len(records)!=len(path)+1 or not 1<=len(path)<=429:raise ValueError('Saved candidate path differs')
                end,origin=records[-1],records[0]
                angle=np.arctan2(np.sin(end['block_yaw']-origin['target_yaw']),np.cos(end['block_yaw']-origin['target_yaw']))
                cost=float(np.sum((end['block_xy']-origin['target_xy'])**2)+.0036*angle**2+len(path)*1e-7)
                if end['block_z']<0 or end['block_z']>.08:cost+=1.
                if abs(cost-trial['cost'])>1e-12 or cost!=trial_row['cost']:raise ValueError('Candidate score differs')
                totals['candidates']+=1;totals['trial_controls']+=len(path);unit_trial+=len(path)
        if unit_trial>25000:raise ValueError('Perattempt trial cap differs')
    for key,total in totals.items():
        if budget['used'][key]!=total:raise ValueError('Saved native counter differs:'+key)
    for kind in ('live','trial','replay'):
        if budget['completed_physics'][kind]!=50*totals[kind+'_controls'] or budget['used'][kind+'_physics']!=50*totals[kind+'_controls']:raise ValueError('Actual physics count differs')
    full_counter_audit(c,b,folder,budget)
    if any(budget['used'][k]>v for k,v in c['collection_native_caps'].items()):raise ValueError('Native cap exceeded')
    result=dict(status='PASS_SAVED_COLLECTION_AUDIT',contract_digest=c['digest'],attempts=len(rows),qualified=sum(r['label_qualified'] for r in rows),totals=totals,
        files_sha256=raw_files,scope='Saved predicate/hold/pixels/replay/candidatechoice/costs;nativecopyqualification reused unchanged')
    return result


def audit_evaluation(c,b):
    # Imports only torch/CPU utilities; no policy or simulator is instantiated.
    from . import serving as qualified
    saved=[];totals=dict(controls=0,physics=0,renders=0,queries=0)
    for entry in b.s['evaluation_completed'].values():
        b.guard();row=qualified.saved_row(entry);p=Path(entry['receipt']);receipt=read(p)
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as values:
            arrays={k:values[k] for k in values.files};chunks=arrays['physical_chunks']
            qualified.validate_action_receipts(row,arrays,chunks)
            qualified.validate_predictions(arrays['normalized_ACT16'],chunks,read(b.run/'SELECTION.json')['stats'])
            if len(receipt['camera_hashes'])!=row['steps']+1 or len(receipt['input_hashes'])!=(row['steps']+5)//6:raise ValueError('Camera/input receipt coverage differs')
        saved.append(row)
        for key in totals:totals[key]+=row['actual_native_counts'][key]
    for path in (b.run/'constructor_receipts').glob('*.json'):
        receipt=read(path)
        for key in ('physics','renders'):totals[key]+=receipt['actual_calls'][key]
    if any(b.s['actual'].get(key,0)!=value for key,value in totals.items()):raise ValueError('Evaluation raw/native/setup costs differ')
    if b.s['actual'].get('resets')!=96 or b.s['actual'].get('forwards')!=192:raise ValueError('Evaluation reset/forward call graph differs')
    result=analyse(saved,c)
    return result
