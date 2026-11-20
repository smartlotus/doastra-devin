"""CPU-only audit: all attempts, selection chronology, actual paths and inherited cost."""
import hashlib
import math
import time
import numpy as np
from research.matched_labeler.budget import read
from research.bounded_evidence_io import write_json as write
from research.matched_labeler.packet import load_evidence
from research.matched_labeler.verify import cpu_value
from .config import ROOT,RUN,REPORT,load_contract
from .rules import CutSelector,final_exit,live_path_take


def evidence(stem):
    tree,arrays,envelope=load_evidence(RUN/stem)
    return cpu_value(tree,arrays),envelope


def verify():
    started=time.monotonic();c=load_contract()
    if any((RUN/name).exists() for name in ['owner.json','ERROR.json','DEADLINE.json']):raise ValueError('Science incomplete or live; no complete science claim')
    supervision=read(ROOT/'.runtime/single_root_labeler_20261020_v1/SUPERVISION.json')
    raw=read(RUN/'RAW_SCIENCE_RESULT.json');budget=read(RUN/'BUDGET.json');manifest=read(RUN/'RAW_MANIFEST.json')
    if supervision['expired'] or supervision['exit_code']!=0 or supervision['pid']!=raw['owner']['pid'] or supervision['created']!=raw['owner']['created']:
        raise ValueError('Science worker exit/identity not accepted')
    if any(row['contract_digest']!=c['digest'] for row in (raw,budget,manifest,supervision)) or budget['status']!='CAPTURE_COMPLETE':
        raise ValueError('Science contract/terminal mismatch')
    for relative,value in manifest['files_sha256'].items():
        path=(RUN/relative).resolve()
        if RUN.resolve() not in path.parents or hashlib.sha256(path.read_bytes()).hexdigest()!=value:raise ValueError('Raw science hash/path differs')
    if len(raw['prefixes'])!=2:raise ValueError('Registered prefix denominator incomplete')
    ledger_counts={key:0 for key in c['call_caps']}
    events=read(RUN/'CALL_EVENTS.json')
    for index,event in enumerate(events):
        if event['ordinal']!=index:raise ValueError('Call event chronology differs')
        for name,value in event['amounts'].items():ledger_counts[name]+=value
    if ledger_counts!=budget['actual'] or ledger_counts!=raw['actual']:raise ValueError('Call events disagree with ledger')
    if any(value>c['call_caps'][key] for key,value in ledger_counts.items()):raise ValueError('Counter cap exceeded')
    if budget['actual_python_substeps']!={'live':ledger_counts['live_physics'],'trial':ledger_counts['trial_physics']}:
        raise ValueError('Actual Python substep accounting differs')
    if ledger_counts['live_controls']*50!=ledger_counts['live_physics'] or ledger_counts['trial_controls']*50!=ledger_counts['trial_physics']:
        raise ValueError('Control/substep ratio differs')
    if budget['pending_trial'] is not None or budget['historical_costs']!=c['historical_costs']:raise ValueError('Historical cost changed or pending trial')
    for name in ('generation_accounting','control_accounting'):
        account=budget[name]
        if account['pending_id'] is not None or any(account['unknown'].values()) or account['charged']!=account['confirmed']:
            raise ValueError('Unresolved transaction is not exact completed work')
    generation_ledger=read(RUN/'generation_transactions/LEDGER.json')
    control_ledger=read(RUN/'control_transactions/LEDGER.json')
    if generation_ledger['pending'] or control_ledger['pending']:raise ValueError('Durable pending transaction')
    previous_hash='0'*64
    for index,row in enumerate(control_ledger['transactions'],1):
        unit,meta=evidence('control_journal/control_'+str(index).zfill(6))
        if row['id']!=index or unit['transaction_id']!=index or unit['previous_control_hash']!=previous_hash or row['status']!='COMPLETE_CONFIRMED':
            raise ValueError('Immutable control journal hash/transaction chain differs')
        previous_hash=meta['fingerprint']
    if len(control_ledger['transactions'])!=ledger_counts['live_controls']:raise ValueError('Missing durable control records')
    if budget['elapsed_worker_s']>=1340 or supervision['wall_s']>=1380:raise ValueError('Science wall cap exceeded')
    source_generations=0;live_controls=0;trials_controls=0;trial_count=0;cut_by_root={};selected=set();roots_seen={}
    def check_trace(trace):
        nonlocal source_generations,live_controls
        states,actions=trace['states'],trace['actions'];n=len(actions)
        if len(states)!=n+1:raise ValueError('Trace state/action alignment differs')
        truth_hit=[]
        for i,state in enumerate(states):
            truth=state['truth']
            d=float(np.linalg.norm(np.asarray(truth['block_xy'])-truth['target_xy']))
            angle=abs(float(np.degrees(np.arctan2(np.sin(truth['block_yaw']-truth['target_yaw']),np.cos(truth['block_yaw']-truth['target_yaw'])))))
            if abs(d-truth['dxy'])>1e-12 or abs(angle-truth['yaw_error_deg'])>1e-10:raise ValueError('Stored predicate geometry differs')
            if not np.isfinite(state['integration']).all() or state['integration'][0]!=state['sim_time']:raise ValueError('Actual simulation TIME differs')
            if i:
                previous=states[i-1]
                if state['absolute_step']!=previous['absolute_step']+1 or abs(state['sim_time']-previous['sim_time']-.1)>1e-12:
                    raise ValueError('Live absolute cursor/time not50substeps')
                action=np.asarray(actions[i-1])
                if action.shape!=(2,) or action.dtype!=np.float32 or not np.isfinite(action).all():raise ValueError('Invalid live ABSXY')
            for camera in ('cam_top','cam_side'):
                pixels=state['observation'][camera]
                if pixels.shape!=(224,224,3) or pixels.dtype!=np.uint8:raise ValueError('Actual RGB missing')
            truth_hit.append(bool(d<=.015 and angle<=5))
        hits=np.flatnonzero(truth_hit)
        if len(hits) and hits[0]!=n:raise ValueError('Trajectory continued after first joint hit')
        if states[-1]['absolute_step']>1000:raise ValueError('Absolute task horizon exceeded')
        for query in trace['queries']:
            raw16,served=query['raw16'],query['served6']
            if raw16.shape!=(1,16,2) or served.shape!=(1,6,2) or not np.array_equal(raw16[:,1:7],served):
                raise ValueError('Raw16/served6 generating call differs')
            local=query['at_local_control']
            if not 0<=local<n or len(query['actual_input_history'])!=2:raise ValueError('Query/input history time differs')
            for camera in ('cam_top','cam_side'):
                if not np.array_equal(query['actual_input_history'][-1][camera],states[local]['observation'][camera]):
                    raise ValueError('Teacher query did not use current genuine RGB')
        source_generations+=len(trace['queries']);live_controls+=n
        return bool(len(hits)),n
    for index,(registered,row) in enumerate(zip(c['prefixes'],raw['prefixes'])):
        if row['key']!=registered['key'] or row['root']!=registered['root'] or row['condition']!=registered['condition']['id']:
            raise ValueError('Original prefix membership/order differs')
        trace,_=evidence(row['stem']);hit,n=check_trace(trace)
        if n!=row['controls'] or n>400 or hit!=row['success']:raise ValueError('Prefix outcome/cap differs')
        selector=CutSelector(selected=row['root'] in selected);first_cut=None
        for at,state in enumerate(trace['states']):
            truth=state['truth']
            if selector.observe(truth['dxy'],truth['yaw_error_deg']):
                first_cut=at;break
        if row['cut_selected']!=(first_cut is not None) or (first_cut is not None and first_cut!=n):raise ValueError('Cut was not first prospective eligible state')
        state=trace['states'][0]
        physical_hash=hashlib.sha256(state['qpos'].tobytes()).hexdigest()
        if physical_hash!=row['initial_qpos_sha256']:raise ValueError('Actual initial qpos fingerprint differs')
        if row['condition']=='home':
            if physical_hash in {value['hash'] for value in roots_seen.values()}:raise ValueError('Two new roots share initial physical fingerprint')
            roots_seen[row['root']]=dict(hash=physical_hash,block=state['truth']['block_xy'],target=state['truth']['target_xy'])
        else:
            home=roots_seen[row['root']]
            if physical_hash!=home['hash'] or not np.array_equal(state['truth']['block_xy'],home['block']) or not np.allclose(state['truth']['target_xy']-home['target'],[.03,0.],atol=1e-14,rtol=0):
                raise ValueError('Same-root target-only intervention differs')
        if first_cut is not None:
            selected.add(row['root']);cut=next(item for item in raw['cuts'] if item['root']==row['root'])
            packet,meta=evidence(cut['packet_stem'])
            if meta['fingerprint']!=cut['packet_fingerprint'] or packet['native_sha256']!=cut['native_sha256']:
                raise ValueError('Prospective cut identity differs')
            if not np.array_equal(packet['integration'],trace['states'][-1]['integration']) or packet['wrapper']['current_step']!=n:
                raise ValueError('Cut full state does not match actual prefix endpoint')
            cut_by_root[row['root']]=packet
    if len(raw['cuts'])!=len(cut_by_root):raise ValueError('Unregistered/duplicate cuts')
    for row in raw['branches']:
        packet=cut_by_root[row['root']];trace,_=evidence(row['stem']);hit,n=check_trace(trace)
        if n>120 or n!=row['controls'] or hit!=row['success']:raise ValueError('Branch cap/firsthit differs')
        actual_entry,_=evidence(row['stem']+'_actual_entry')
        if not np.array_equal(trace['states'][0]['integration'],packet['integration']):raise ValueError('Paired full integration entry differs')
        if row['cut_native_sha256']!=packet['native_sha256'] or trace['states'][0]['absolute_step']!=packet['wrapper']['current_step']:
            raise ValueError('Branch initial native identity differs')
        for camera in ('cam_top','cam_side'):
            if not np.array_equal(actual_entry[camera],packet['obs'][camera]) or not np.array_equal(actual_entry[camera],trace['states'][0]['observation'][camera]):
                raise ValueError('Branch actual rerender/input differs')
        if row['controller']=='primitive':
            if trace['queries']:raise ValueError('Primitive made teacher calls')
            for selection_file in trace['selection_files']:
                choice=read(RUN/selection_file)
                if len(choice['trials'])!=48:raise ValueError('Primitive sweep candidate denominator differs')
                first_best=min(range(48),key=lambda k:choice['trials'][k]['cost'])
                if first_best!=choice['selected_candidate_index']:raise ValueError('Primitive selected a non-first-minimum candidate')
                for tr in choice['trials']:
                    trial,_=evidence(tr['stem']);path=trial['path'];integrations=trial['integration']
                    if len(path)!=tr['controls'] or len(path)>429 or len(integrations)!=len(path)+1:raise ValueError('Candidate path length invalid')
                    final,initial=trial['truth'][-1],trial['truth'][0]
                    dyaw=math.atan2(math.sin(final['block_yaw']-initial['target_yaw']),math.cos(final['block_yaw']-initial['target_yaw']))
                    cost=float(np.sum((final['block_xy']-initial['target_xy'])**2)+.0036*dyaw**2+len(path)*1e-7)
                    if final['block_z']<0 or final['block_z']>.08:cost+=1.
                    if abs(cost-trial['cost'])>1e-12 or trial['cost']!=tr['cost']:raise ValueError('Candidate score recomputation differs')
                    trials_controls+=len(path);trial_count+=1
            links=trace['selected_live_links']
            if len(links)!=n:raise ValueError('Primitive live action lineage incomplete')
            cached={}
            for at,link in enumerate(links):
                if link['local_control']!=at:raise ValueError('Primitive live lane chronology differs')
                if link['trial_stem'] not in cached:cached[link['trial_stem']]=evidence(link['trial_stem'])[0]
                trial=cached[link['trial_stem']];lane=link['trial_lane']
                if not np.array_equal(trace['actions'][at],trial['path'][lane]) or not np.array_equal(trace['states'][at]['integration'],trial['integration'][lane]) or not np.array_equal(trace['states'][at+1]['integration'],trial['integration'][lane+1]):
                    raise ValueError('Trial/actual live path identity differs')
    if live_controls!=ledger_counts['live_controls'] or trials_controls!=ledger_counts['trial_controls'] or trial_count!=ledger_counts['candidate_attempts'] or source_generations!=ledger_counts['generations']:
        raise ValueError('Raw traces do not reconcile total controls/teacher/candidates')
    if ledger_counts['denoising_steps']!=100*source_generations or ledger_counts['unet_forwards']!=100*source_generations or ledger_counts['cnn_forwards']!=source_generations:
        raise ValueError('Actual teacher generation/denoising/CNN count differs')
    state=final_exit(2,len(cut_by_root),raw['branches'])
    if state!=raw['candidate_scientific_exit']:raise ValueError('Scientific exit differs on independent recomputation')
    if time.monotonic()-started>=120:raise ValueError('Independent CPU audit exceeded reserved30seconds')
    result=dict(status='PASS_COMPLETE_SCIENCE_EVIDENCE_AUDIT',scientific_exit=state,contract_digest=c['digest'],
        prefixes=raw['prefixes'],cuts=raw['cuts'],branches=raw['branches'],actual=ledger_counts,
        remaining_new_caps={k:v-ledger_counts[k] for k,v in c['call_caps'].items()},historical_costs=c['historical_costs'],root_clusters=1,
        teacher_qualified_for_general_supervision=False,stable_hold_demonstrations=0,student_training=0,
        P3_admitted=False,independent_confirmation=False,wall_s=time.monotonic()-started,
        native_supervision=supervision,raw_manifest_sha256=hashlib.sha256((RUN/'RAW_MANIFEST.json').read_bytes()).hexdigest())
    write(REPORT/'FINAL_AUDIT.json',result)
    return result
