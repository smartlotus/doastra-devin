"""Adapt the existing native primitive search to prospective source cuts and RGB blocks."""
from pathlib import Path
from copy import deepcopy
import time
import numpy as np
from research.skill_recovery import common
from research.privileged_native_cut import native,search,storage
from research.privileged_native_cut.ledger import Ledger as OldLedger,Paused as OldPaused,Exhausted as OldExhausted
from research.privileged_native_cut.runner import finish_case
from research.teacher_state_effect.branch import integration
from research.perception_lifecycle.probe import camera_stats
from research.synchronized_visual_capture.worker import make_backend,release
from research.p1_closeout.runtime import progress
from . import data,selection
from .runtime import Paused,Exhausted,UnknownWork
from .storage import StorageLow

def specialist_config(c,selected):
    caps=dict(live_controls=2880,live_substeps=144000,trial_controls=240072,trial_substeps=12003600,
        qualification_controls=72,planning_sweeps=120,candidate_attempts=5760,trial_copies=5772,
        live_restores=26,backend_initializations=0)
    per=dict(live_controls=240,live_substeps=12000,trial_controls=20006,trial_substeps=1000300,
        qualification_controls=6,planning_sweeps=10,candidate_attempts=480,trial_copies=481,live_restores=15)
    return dict(digest=c['digest'],caps=caps,case_caps={x['key']:dict(per) for x in selected},cases=selected,
        cap_seconds=5400,case_seconds_cap=450,expert=c['expert'],source_run=c['run'],camera_health=c['camera_health'],
        parity_atol=c['parity_atol'],truth_atol=c['truth_atol'],scope=c['scope'])

class SpecialistLedger(OldLedger):
    """Same worker owns this bounded expert-detail ledger and the small parent totals."""
    def __init__(self,run,c,parent,clock=time.monotonic,wall=time.time):
        self.run=Path(run);self.path=self.run/'expert_budget_ledger.json';self.c=c;self.parent=parent
        self.clock=clock;self.wall=wall;self.last=clock();keys=[x['key'] for x in c['cases']]
        self.state=common.read_json(self.path) if self.path.exists() else dict(contract_digest=c['digest'],caps=c['caps'],
            spent_seconds=0.,case_seconds={k:0. for k in keys},used={n:0 for n in c['caps']},case_used={k:{} for k in keys},
            active_case=None,trial_attempts={},trial_specs={},pending_trial=None,accounted_trials=[],sweeps_reserved=[],
            actual_trial_controls=0,actual_trial_substeps=0,unknown_trial_reserved_controls=0,unknown_trials={},unknown_events=[],session_open=False)
        s=self.state
        if s['contract_digest']!=c['digest'] or s['caps']!=c['caps'] or set(s['case_used'])!=set(keys):raise ValueError('expert selection/budget identity changed')
        if s['session_open']:
            gap=wall()-s['last_accounted_wall']
            if gap<0:raise ValueError('expert wall clock moved backward')
            s['spent_seconds']+=gap
            if s['active_case'] is not None:s['case_seconds'][s['active_case']]+=gap
        s['session_open']=True;self.save()
    def boundary(self):
        self.parent.boundary();super().boundary()
    def preflight(self,amounts):
        s=self.state;key=s['active_case']
        for n,v in amounts.items():
            if s['used'][n]+v>s['caps'][n] or s['case_used'][key].get(n,0)+v>self.c['case_caps'][key].get(n,10**30):
                raise OldExhausted(n+' expert cap')
    def reserve(self,amounts):
        self.preflight(amounts)
        restores=amounts.get('live_restores',0)
        if restores:self.parent.reserve(native_restores=restores,rendered_pairs=restores)
        super().reserve(amounts)
    def reserve_sweep(self,key):
        if key in self.state['sweeps_reserved']:return
        self.preflight(dict(planning_sweeps=1));self.parent.reserve(planning_sweeps=1)
        super().reserve_sweep(key)
    def begin_trial(self,key,identity,length,qualification=False):
        if type(length) is not int or not 1<=length<=429:raise ValueError('bounded trial path required')
        self.boundary();self.reconcile_pending();s=self.state
        attempts=s['trial_attempts'].get(key,0)
        if attempts>=1:raise UnknownWork('an unknown native trial is not automatically repeated')
        amounts=dict(trial_controls=length,trial_substeps=length*50,trial_copies=1)
        amounts['qualification_controls' if qualification else 'candidate_attempts']=length if qualification else 1
        self.preflight(amounts);self.parent.begin_external('trials',key,amounts)
        for n,v in amounts.items():
            s['used'][n]+=v;s['case_used'][s['active_case']][n]=s['case_used'][s['active_case']].get(n,0)+v
        s['trial_attempts'][key]=1;s['trial_specs'][key]=dict(length=length,qualification=qualification,case_key=s['active_case'])
        row=dict(identity,attempt=1,reserved_controls=length,reserved_substeps=length*50,qualification=qualification)
        s['pending_trial']=dict(key=key,row=row);self.save();return row
    def reconcile_pending(self):
        p=self.state['pending_trial']
        if p and common.episode_unit(self.run,'trials',p['key']) is None:
            raise UnknownWork('uncommitted specialist trial retained; no physical retry')
        super().reconcile_pending();self.parent.finish_external()

def qualify(run,c,case,world,history,ledger,source_loader=None):
    source=(source_loader(case) if source_loader else common.episode_unit(run,'sources',case['key']))[1];cut=case['cut_step'];path=source['action_xy'][cut:cut+6].copy()
    n=len(path)
    if not 1<=n<=6:raise ValueError('one to six genuinely executed source successors required')
    row,a=search.trial(run,c,case,world,history,ledger,'qualification|'+case['key'],path,qualification=True)
    if row['status']!='COMPLETE' or row['completed_controls']!=n:raise ValueError('source qualification trial incomplete')
    for name in ('integration','block_xy','target_xy','ee_xy','joint_state','dxy','yaw_error_deg','signed_yaw_error_deg'):
        tolerance=c['parity_atol'] if name=='integration' else c['truth_atol']
        if not np.allclose(a[name],source[name][cut:cut+n+1],atol=tolerance,rtol=0):raise ValueError('native trial/source parity failed: '+name)
    proof=dict(contract_digest=c['digest'],case_key=case['key'],actual_source_controls=n,status='PASS_ACTUAL_SOURCE_LOOKAHEAD_PARITY')
    old=common.episode_unit(run,'qualification',case['key'])
    if old:
        if old[0]!=proof:raise ValueError('qualification receipt changed')
    else:common.episode_unit(run,'qualification',case['key'],row=proof,arrays={})

def persist(run,c,case,world,history,state,trace):
    state['revision']+=1;storage.save_checkpoint(run,c,case,native.capture(world.backend,history),state,trace)

def continue_case(run,c,case,world,ledger,*,initial_packet=None,source_loader=None,restore_callback=None):
    if restore_callback is None:restore_callback=native.restore
    saved=storage.load_checkpoint(run,c,case)
    if saved:state,packet,trace=saved
    else:
        if initial_packet is None:
            _,raw=common.episode_unit(run,'cuts',case['key']);packet=native.from_arrays(raw)
        else:packet=initial_packet
        trace=None
        state=dict(revision=0,phase='qualification',sweep=0,candidate_cursor=0,selected_trial=None,path_offset=0)
    ledger.boundary();history=restore_callback(world.backend,packet,lambda:ledger.reserve(dict(live_restores=1)))
    if native.reached(world.truth()):raise ValueError('nonterminal expert entry already successful')
    if trace is None:
        trace=storage.trace_arrays([world.truth()],[integration(world.backend)],[])
        trace.update(trial_key=np.asarray([],dtype='<U200'),trial_lane=np.asarray([],np.int64))
        persist(run,c,case,world,history,state,trace)
    trace={n:list(v) for n,v in trace.items()}
    try:
        if state['phase']=='qualification':
            qualify(run,c,case,world,history,ledger,**({'source_loader':source_loader} if source_loader else {}));state['phase']='search';persist(run,c,case,world,history,state,trace)
        while world.env.current_step<1000:
            ledger.boundary()
            if state['phase']=='search':
                search.select(run,c,case,world,history,state,ledger,lambda i,n:progress(run,'expert candidate trials',
                    case_key=case['key'],candidate_cursor=i,candidates_planned=n,episode_step=int(world.env.current_step)))
                persist(run,c,case,world,history,state,trace)
            tr,prediction=common.episode_unit(run,'trials',state['selected_trial']);offset=state['path_offset'];path=prediction['action_xy']
            if (tr['status']!='COMPLETE' or tr['contract_digest']!=c['digest'] or tr['case_key']!=case['key']
                or not 0<=offset<len(path) or not state['selected_trial'].startswith(case['key']+'|sweep|'+str(state['sweep'])+'|')
                or tr['step']+offset!=world.env.current_step
                or not np.allclose(integration(world.backend),prediction['integration'][offset],atol=c['parity_atol'],rtol=0)):
                raise ValueError('selected primitive/native cursor differs')
            used=ledger.state['case_used'][case['key']].get('live_controls',0)
            take=min(6,len(path)-offset,240-used,1000-world.env.current_step)
            if take<1:raise OldExhausted('expert live240 ceiling')
            start=int(world.env.current_step);block_key=case['key']+'|live|'+str(start)
            ledger.parent.begin_live(block_key,start,take,'expert_chunks')
            initial_history=deepcopy(history);states=[world.truth()];integrations=[integration(world.backend)];actions=[];frames=[];lanes=[]
            hit=False
            for action in path[offset:offset+take]:
                ledger.reserve(dict(live_controls=1,live_substeps=50));obs,_,terminated,truncated,_=world.env.step(action)
                actual=world.truth();hit=native.reached(actual);k=state['path_offset']+1
                if bool(terminated)!=hit or (truncated and not hit and world.env.current_step!=1000):raise ValueError('expert original task predicate changed')
                if not np.allclose(integration(world.backend),prediction['integration'][k],atol=c['parity_atol'],rtol=0):raise ValueError('trial/live full integration differs')
                for name in storage.TRACE:
                    if not np.allclose(np.asarray(actual[name]),prediction[name][k],atol=c['truth_atol'],rtol=0):raise ValueError('trial/live truth differs: '+name)
                    trace[name].append(np.asarray(actual[name]).copy())
                if not np.array_equal(actual['mocap_xy'].astype(np.float32),action):raise ValueError('expert applied target differs')
                trace['integration'].append(integration(world.backend));trace['action_xy'].append(action.copy())
                trace['trial_key'].append(state['selected_trial']);trace['trial_lane'].append(state['path_offset'])
                states.append(actual);integrations.append(integration(world.backend));actions.append(action.copy());frames.append(deepcopy(obs));lanes.append(state['path_offset'])
                history=[history[-1],deepcopy(obs)];state['path_offset']+=1
                if hit:break
            selected_trial=state['selected_trial']
            if not all(camera_stats(f[v],c['camera_health'])['healthy'] for f in [*initial_history,*frames] for v in ('cam_top','cam_side')):
                raise ValueError('actual expert capture camera health failed')
            if state['path_offset']==len(path):state.update(phase='search',sweep=state['sweep']+1,candidate_cursor=0,selected_trial=None,path_offset=0)
            if hit:row=finish_case(run,c,case,state,trace,'FIRST_JOINT_SUCCESS_WITNESSED')
            else:persist(run,c,case,world,history,state,trace)
            data.expert_chunk(run,c,case,start,initial_history,frames,states,integrations,actions,selected_trial,lanes)
            ledger.parent.finish_live()
            if hit:return row
    except (Paused,OldPaused,StorageLow) as exc:
        persist(run,c,case,world,history,state,trace)
        if isinstance(exc,StorageLow):raise
        raise Paused('expert safe native checkpoint')
    except (Exhausted,OldExhausted) as exc:
        if ledger.parent.state['spent_seconds']>=ledger.parent.c['seconds_cap']:raise
        return finish_case(run,c,case,state,trace,'INCOMPLETE_RESOURCE_OR_PLANNING_CAP',str(exc))

def qualified_fragment(run,c,case,row):
    valid=False;labels=False
    if row['outcome']=='FIRST_JOINT_SUCCESS_WITNESSED':
        _,trace=common.episode_unit(run,'cases',case['key']);observed=data.expert_observations(run,c,case,trace)
        valid=all(camera_stats(f,c['camera_health'])['healthy'] for v in ('cam_top','cam_side') for f in observed[v])
        aligned=(np.array_equal(observed['joint_state'][1:],trace['joint_state'].astype(np.float32))
            and np.array_equal(trace['mocap_xy'][1:].astype(np.float32),trace['action_xy']))
        if not aligned:raise ValueError('expert observation/action alignment is technically invalid')
        labels=len(trace['action_xy'])>=6
        if not valid:raise ValueError('captured expert camera health invalid')
        arrays=dict(trace,physical_joint_state=trace['joint_state']);arrays.update(observed)
        meta=dict(contract_digest=c['digest'],qualified=bool(valid and labels),root_seed=case['root_seed'],source_seed=case['source_seed'],controls=row['controls'])
        old=common.episode_unit(run,'corrective_fragments',case['key'])
        if old:
            if old[0]!=meta or set(old[1])!=set(arrays) or any(not np.array_equal(old[1][n],v) for n,v in arrays.items()):
                raise ValueError('committed corrective fragment changed')
        else:common.episode_unit(run,'corrective_fragments',case['key'],row=meta,arrays=arrays)
    return dict(row,key=case['key'],source_seed=case['source_seed'],root_seed=case['root_seed'],
        synchronized_rgb_valid=bool(valid),executed_h6_labels_valid=bool(labels))

def collect(c,ledger,seal,backend_factory=make_backend,release_backend=release):
    done=ledger.run/'CORRECTIVE_GATE.json'
    if done.exists():
        result=common.read_json(done)
        if result['contract_digest']!=c['digest']:raise ValueError('foreign corrective gate')
        return result
    ledger.phase('expert');special=specialist_config(c,seal['selected']);detail=SpecialistLedger(ledger.run,special,ledger)
    backend=None;rows=[]
    try:
        detail.reconcile_pending()
        for case in special['cases']:
            saved=common.episode_unit(ledger.run,'cases',case['key'])
            if saved:rows.append(qualified_fragment(ledger.run,special,case,saved[0]));continue
            attempt=common.episode_unit(ledger.run,'expert_attempts',case['key'])
            if attempt is None:
                ledger.begin_external('expert_attempts',case['key'],dict(expert_attempts=1))
                common.episode_unit(ledger.run,'expert_attempts',case['key'],row=dict(contract_digest=c['digest']),arrays={})
                ledger.finish_external()
            try:
                detail.activate(case['key'])
                if backend is None:
                    ledger.reserve(backends=1);backend,gpu=backend_factory();common.write_json(ledger.run/'EXPERT_GPU.json',gpu)
                row=continue_case(ledger.run,special,case,native.World(backend),detail)
            except OldExhausted as exc:
                checkpoint=storage.load_checkpoint(ledger.run,special,case)
                if checkpoint:
                    state,packet,trace=checkpoint
                    row=finish_case(ledger.run,special,case,state,trace,'INCOMPLETE_RESOURCE_OR_PLANNING_CAP',str(exc))
                else:
                    row=dict(contract_digest=c['digest'],case_key=case['key'],outcome='INCOMPLETE_RESOURCE_OR_PLANNING_CAP',
                        reason=str(exc),controls=0,last_step=None)
                    common.episode_unit(ledger.run,'cases',case['key'],row=row,arrays={})
            rows.append(qualified_fragment(ledger.run,special,case,row))
        result=dict(contract_digest=c['digest'],rows=rows,**selection.corrective_gate(c,rows))
        common.write_json(done,result);return result
    finally:
        if backend is not None:release_backend(backend)
        detail.close()
