"""Saved-evidence CPU adjudication; no simulator/model and no labels by assumption."""
import hashlib
import time
import numpy as np
from research.matched_labeler.verify import evidence
from research.matched_labeler.budget import read
from research.bounded_evidence_io import write_json as write
from .config import ROOT,RUN,REPORT,load_contract
from .rules import TaskHold,screen_exit,replay_errors


def verify():
    started=time.monotonic();c=load_contract()
    if any((RUN/name).exists() for name in ('owner.json','ERROR.json','DEADLINE.json')):raise ValueError('Incomplete or live native run; do not report label qualification')
    sup=read(ROOT/'.runtime/standard_reset_labeler_20261020_v2a/SUPERVISION.json');raw=read(RUN/'RAW_RESULT.json');budget=read(RUN/'BUDGET.json');manifest=read(RUN/'RAW_MANIFEST.json')
    if sup['expired'] or sup['exit_code']!=0 or sup['pid']!=raw['owner']['pid'] or sup['created']!=raw['owner']['created']:raise ValueError('Native process identity/termination differs')
    if any(row['contract_digest']!=c['digest'] for row in (raw,budget,sup,manifest)):raise ValueError('Contract differs')
    for relative,value in manifest['files'].items():
        path=(RUN/relative).resolve()
        if RUN.resolve() not in path.parents or hashlib.sha256(path.read_bytes()).hexdigest()!=value:raise ValueError('Raw evidence hash differs')
    qualification=read(RUN/'QUALIFICATION.json')
    if qualification['status']!='PASS_FIXED_TWO_DATA_COPY_AND_NUMERIC_REPLAY' or qualification['actual_qualification_elapsed_s']>=c['qualification_remaining_s']:raise ValueError('Withinbudget qualification missing')
    if len(raw['rows'])!=4:raise ValueError('Registered denominator incomplete')
    used=budget['used'];states_count=6;replay_controls=6;trial_controls=6;candidates=0;all_labels=[]
    for number,(unit,row) in enumerate(zip(c['units'],raw['rows'])):
        if unit['key']!=row['key']:raise ValueError('Unit order/membership differs')
        if row.get('not_run'):
            if row['outcome']!='RESOURCE_CENSORED':raise ValueError('Unrun unit not explicitly censored')
            all_labels.append(row);continue
        stem='unit_'+str(number);trace,_=evidence(RUN/(stem+'_trajectory'));initial,_=evidence(RUN/(stem+'_initial'))
        states=trace['states'];actions=trace['actions']
        if len(states)!=len(actions)+1 or len(actions)>1000 or len(actions)!=row['controls']:raise ValueError('Live horizon/trace alignment differs')
        task=TaskHold()
        for index,state in enumerate(states):
            distance=float(np.linalg.norm(state['block_xy']-state['target_xy']))
            yaw=float(abs(np.degrees(np.arctan2(np.sin(state['block_yaw']-state['target_yaw']),np.cos(state['block_yaw']-state['target_yaw'])))))
            if abs(distance-state['dxy'])>1e-12 or abs(yaw-state['yaw_error_deg'])>1e-10:raise ValueError('Task geometry recomputation differs')
            outcome=task.observe(index,distance<=.015 and yaw<=5,initial=index==0)
            if outcome!='RUNNING' and index!=len(actions):raise ValueError('Execution continued after task/hold terminal state')
            if index:
                saved,_=evidence(RUN/'steps'/(stem+'_'+str(index).zfill(4)))
                if not np.array_equal(saved['state']['integration'],state['integration']) or not np.array_equal(saved['action'],actions[index-1]):raise ValueError('Immutable live step differs from unit trace')
                for cam in ('cam_top','cam_side'):
                    image=saved['pixels'][cam]
                    if image.shape!=(224,224,3) or image.dtype!=np.uint8:raise ValueError('Actual live RGB malformed')
                if abs(state['time']-states[index-1]['time']-.1)>1e-12:raise ValueError('Control time is not50substeps')
        if row['outcome']!='RESOURCE_CENSORED' and row['outcome']!=task.outcome:raise ValueError('Task firsthit/hold classification differs')
        if row['first_hit']!=task.first_hit or row['held_controls']!=task.held_controls:raise ValueError('Task/hold counters differ')
        if row['label_qualified']:
            if task.outcome!='FIRST_HIT_AND_HOLD_PASS' or not row['replay_ok']:raise ValueError('Label admitted without all criteria')
            for index,state in enumerate(states[1:],1):
                saved,_=evidence(RUN/'steps'/(stem+'_replay_'+str(index).zfill(4)))
                if not all(v['passed'] for v in replay_errors(state,saved['state']).values()):raise ValueError('Numericreplay differs')
            replay_controls+=len(actions)
        for name in row['plans']:
            selection=read(RUN/name)
            if len(selection['trials'])!=48 or selection['selected']!=min(range(48),key=lambda i:selection['trials'][i]['cost']):raise ValueError('Candidate selection is not fixedfirstminimum')
        states_count+=len(actions);all_labels.append(row)
    for path in (RUN/'trials').glob('*.json') if (RUN/'trials').exists() else []:
        trial,_=evidence(path.with_suffix(''));records=trial['records'];actions=trial['path']
        if not 1<=len(actions)<=429 or len(records)!=len(actions)+1:raise ValueError('Trial path size differs')
        final,initial=records[-1],records[0];angle=np.arctan2(np.sin(final['block_yaw']-initial['target_yaw']),np.cos(final['block_yaw']-initial['target_yaw']))
        cost=float(np.sum((final['block_xy']-initial['target_xy'])**2)+.0036*angle**2+len(actions)*1e-7)
        if final['block_z']<0 or final['block_z']>.08:cost+=1.
        if abs(cost-trial['cost'])>1e-12:raise ValueError('Trial score recomputation differs')
        trial_controls+=len(actions);candidates+=1
    if used['live_controls']!=states_count or used['replay_controls']!=replay_controls or used['trial_controls']!=trial_controls or used['candidates']!=candidates:raise ValueError('Saved cost/controls disagree')
    if any(value>c['caps'][name] for name,value in used.items()):raise ValueError('Finite call cap exceeded')
    if budget['pending'] or any(budget['unknown'].values()):raise ValueError('Unknown native transaction cannot produce complete qualification')
    for kind in ('live','trial','replay'):
        if budget['completed_physics'][kind]!=used[kind+'_physics'] or used[kind+'_physics']!=used[kind+'_controls']*50:raise ValueError('Actual physics ledger differs')
    if time.monotonic()-started>=180:raise ValueError('180s audit cap')
    result=dict(status='PASS_COMPLETE_LABELER_EVIDENCE',screen_exit=screen_exit(all_labels),contract_digest=c['digest'],rows=all_labels,used=used,
        native_supervision=sup,qualification_elapsed_s=raw['qualification_elapsed_s'],science_elapsed_s=raw['science_elapsed_s'],audit_wall_s=time.monotonic()-started,
        root_clusters=2,independent_confirmation=False,student_training=0,P3_admitted=False,qualified_demonstrations=sum(row['label_qualified'] for row in all_labels))
    write(REPORT/'FINAL_AUDIT.json',result);return result
