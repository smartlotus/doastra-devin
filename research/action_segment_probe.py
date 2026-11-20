"""Four fixed native H6 action-source interventions; no inference or training."""
from copy import deepcopy
import argparse,hashlib,json,subprocess,time
import numpy as np
from research.skill_recovery import common,cycle_control
from research.privileged_native_cut import native
from research.rotation_reference.runner import query_data,arrays_digest
from research.synchronized_visual_capture.ledger import Ledger,Paused,Exhausted
from research.synchronized_visual_capture.worker import make_backend,release
from research.perception_lifecycle.probe import camera_stats
from research.teacher_state_effect.branch import integration
from research.p1_closeout.runtime import progress

ROOT=common.ROOT;PLAN=ROOT/'plans/20261016_action_segment_probe';RUN=ROOT/'runs/action_segment_probe_20261016'
FROZEN=PLAN/'CONTRACT_FROZEN_V2.json';SOURCE_KEY='6102|recovery|2161015008'
CAPS=dict(controls=24,substeps=1200,rendered_pairs=28,native_restores=4,backend_initializations=2)
LABEL='首六步分段动作'

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def mixed(expert,student,mode):
    if expert.shape!=(6,2) or student.shape!=(6,2) or expert.dtype!=np.float32 or student.dtype!=np.float32:
        raise ValueError('six physical float32 lanes required')
    if mode not in ('expert_first','expert_tail'):raise ValueError('unknown segment')
    a=student.copy() if mode=='expert_first' else expert.copy()
    a[0]=expert[0] if mode=='expert_first' else student[0]
    if not np.isfinite(a).all() or (a<np.array([.075,-.17])).any() or (a>np.array([.39,.17])).any():
        raise ValueError('unclipped action-source composition outside original bounds')
    return a

def sources(seed):
    _,entry=common.episode_unit(ROOT/'runs/control_induced_transfer_20261015','cuts',SOURCE_KEY)
    er,expert=common.episode_unit(ROOT/'runs/privileged_native_cut_feasibility_20261015','cases',SOURCE_KEY)
    model=f'candidate_{seed}';key=model+'|recovery_1'
    sr,student=common.episode_unit(ROOT/'runs/partial_recovery_eval_20261016','continuations',key)
    qr,q=common.episode_unit(ROOT/'runs/partial_recovery_eval_20261016','queries',key+'|300')
    if (er['controls']!=36 or sr['start_step']!=300 or qr['step']!=300
        or not np.array_equal(entry['integration'],expert['integration'][0])
        or not np.array_equal(entry['integration'],student['integration'][0])
        or not np.array_equal(entry['integration'],q['pre_integration'])
        or not np.array_equal(q['prediction'],student['action_xy'][:6])):raise ValueError('saved native/query/action lineage mismatch')
    for n in ('cam_top','cam_side','joint_state'):
        if not np.array_equal(q[n],entry[n]):raise ValueError('source student input differs')
    return native.from_arrays(entry),expert,q,student

def prepare():
    if FROZEN.exists():raise ValueError('frozen experiment retained')
    prior=common.read_json(ROOT/'plans/20261016_partial_recovery_eval/CONTRACT_FROZEN.json')
    cases=[];inputs={}
    def pin_unit(run,stage,key):
        stem=ROOT/run/'units'/stage/hashlib.sha256(key.encode()).hexdigest()
        for suffix in ('.json','.npz'):
            p=stem.with_suffix(suffix);inputs[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    pin_unit('runs/control_induced_transfer_20261015','cuts',SOURCE_KEY)
    pin_unit('runs/privileged_native_cut_feasibility_20261015','cases',SOURCE_KEY)
    for seed in (6101,6102):
        _,e,q,_=sources(seed)
        for stage,key in [('queries',f'candidate_{seed}|recovery_1|300'),('continuations',f'candidate_{seed}|recovery_1')]:
            pin_unit('runs/partial_recovery_eval_20261016',stage,key)
        for mode in (('expert_first','expert_tail') if seed==6101 else ('expert_tail','expert_first')):
            proposal=mixed(e['action_xy'][:6],q['prediction'],mode)
            cases.append(dict(key=f'{seed}|{mode}|300',seed=seed,mode=mode,proposal=proposal.tolist(),
                proposal_sha256=arrays_digest(dict(proposal=proposal))))
    for n in ['runs/partial_recovery_eval_20261016/RESULT.json','reports/partial_recovery_eval_20261016/INDEPENDENT_SAVED_AUDIT.json',
              'reports/synchronized_visual_capture_20261016/INDEPENDENT_SAVED_CAPTURE_AUDIT.json',
              'webhelp/chatgpt_review/partial_recovery_closed_loop_direction_20261016_v1/LOCAL_REVIEW.md']:
        inputs[n]=common.sha256_file(ROOT/n)
    names=set(prior['sources'])|{'research/action_segment_probe.py','tests/test_action_segment_probe.py','operations/action_segment_probe/entry.ps1'}
    names.update(a+LABEL+b+'.bat' for a,b in [('发车',''),('暂停',''),('恢复',''),('监控',''),('查看','状态'),('检查','准备')])
    c=dict(schema='native-h6-action-segment-v1',status='FROZEN_AUTHORIZED',launch_authorized=True,
        authorization_source='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',run=RUN.relative_to(ROOT).as_posix(),
        cases=cases,case_controls={x['key']:6 for x in cases},caps=CAPS,seconds_cap=300,
        cut_step=300,absolute_horizon=1000,substeps_per_control=50,camera_health=prior['camera_health'],
        question='Which cached action segment can introduce a reference-direction block response at the same short recovery entry?',
        primary='Continuous block displacement vector, expert-direction projection, transverse motion, direction cosine and fraction of full-expert response.',
        descriptive_screen='Reference-direction projection >0.05mm, a reporting-resolution convention only. Always report full vector and magnitude; not task success or statistical efficacy.',
        outcome='First-only versus tail-only patterns across both seeds prioritize a new hypothesis; both/none/seed disagreement indicate interaction or uncertainty. No direct learning/novelty inference.',
        controls_reused='Historical full expert firstH6 and both full student firstH6 traces; no re-execution.',
        inputs=inputs,sources={n:common.sha256_file(ROOT/n) for n in sorted(names)},native_resources=prior['native_resources'],
        resets=0,teacher_queries=0,student_forwards=0,training_updates=0,new_roots=0,dataset_admitted=False,automatic_downstream=False,
        scope='Four at-most-six-control interventions on ONE opened native cut; no full recovery continuation or stable hold. STOP at complete H6 units; unknown physical work refuses replay.')
    c['digest']=digest(c);common.write_json(FROZEN,c);return c

def contract():
    c=common.read_json(FROZEN)
    if c['digest']!=digest({k:v for k,v in c.items() if k!='digest'}):raise ValueError('contract digest changed')
    if c['schema']!='native-h6-action-segment-v1' or c['caps']!=CAPS or c['cut_step']!=300 or c['seconds_cap']!=300:
        raise ValueError('fixed local probe scope changed')
    if c['authorization_source']!='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016' or not c['launch_authorized']:
        raise ValueError('standing authority binding missing')
    for n,h in {**c['inputs'],**c['sources'],**c['native_resources']}.items():
        if common.sha256_file(ROOT/n)!=h:raise ValueError('source/input changed: '+n)
    for case in c['cases']:
        _,e,s,_=sources(case['seed']);a=mixed(e['action_xy'][:6],s['prediction'],case['mode'])
        if not np.array_equal(a,np.asarray(case['proposal'],np.float32)) or arrays_digest(dict(proposal=a))!=case['proposal_sha256']:
            raise ValueError('action composition drift')
    return c

def validate_unit(c,case,row,a):
    n=row['controls'];packet,e,s,_=sources(case['seed']);proposal=mixed(e['action_xy'][:6],s['prediction'],case['mode'])
    if row['contract_digest']!=c['digest'] or row['case_key']!=case['key'] or not 1<=n<=6:raise ValueError('foreign/partial unit')
    if not np.array_equal(a['action_xy'],proposal[:n]) or not np.array_equal(a['mocap_xy'].astype(np.float32),a['action_xy']):
        raise ValueError('actual actions differ from registered source lanes')
    if not np.array_equal(a['integration'][0],packet['integration']) or a['integration'].shape!=(n+1,130):raise ValueError('native entry changed')
    hits=np.flatnonzero((a['dxy']<=.015)&(a['yaw_error_deg']<=5)).tolist()
    if hits!=([n] if row['short_branch_task_success'] else []) or (n!=6 and not hits):raise ValueError('task predicate/partial unit changed')
    if a['cam_top'].shape!=(n+2,224,224,3) or a['cam_side'].shape!=(n+2,224,224,3):raise ValueError('missing actual frames')
    for name in ('cam_top','cam_side','joint_state'):
        if not np.array_equal(a[name][:2],query_data(packet['window'])[name]):raise ValueError('genuine source history changed')
    for value in a.values():
        if not np.isfinite(value).all():raise ValueError('nonfinite saved trace')

def unit(c,case,backend,ledger):
    packet,e,s,_=sources(case['seed']);key=case['key'];ledger.boundary()
    ledger.reserve(native_restores=1,rendered_pairs=1)
    history=native.restore(backend,packet,lambda:None);world=native.World(backend)
    if world.substeps!=50:raise ValueError('physical timestep changed')
    proposal=mixed(e['action_xy'][:6],s['prediction'],case['mode'])
    state=world.truth();states=[state];native_trace=[integration(backend)];frames=list(deepcopy(history));actions=[];mocap=[]
    for name in ('block_xy','target_xy','joint_state','dxy','yaw_error_deg'):
        if not np.allclose(state[name],e[name][0],atol=1e-12,rtol=0):raise ValueError('actual source physical entry differs')
    ledger.begin(key,0)
    for action in proposal:
        ledger.control();obs,_,terminated,truncated,_=backend.env.step(action)
        state=world.truth();success=native.reached(state)
        if bool(terminated)!=success or truncated:raise ValueError('original horizon/predicate changed')
        frames.append(deepcopy(obs));states.append(state);native_trace.append(integration(backend));actions.append(action.copy())
        mocap.append(backend.env.data.mocap_pos[backend.env.mocap_id,:2].copy())
        if success:break
    n=len(actions)
    a={name:np.asarray([v[name] for v in states]) for name in ('block_xy','target_xy','ee_xy','joint_state','dxy','yaw_error_deg','signed_yaw_error_deg')}
    # Store inference-input joint encoding separately from physical truth.
    a['physical_joint_state']=a.pop('joint_state')
    raw=[query_data([f,f]) for f in frames]
    a.update({name:np.stack([v[name][0] for v in raw]) for name in ('cam_top','cam_side','joint_state')})
    a.update(integration=np.asarray(native_trace),action_xy=np.asarray(actions,np.float32),mocap_xy=np.asarray(mocap),proposal=proposal)
    for view in ('cam_top','cam_side'):
        if not all(camera_stats(f,c['camera_health'])['healthy'] for f in a[view]):raise ValueError('actual camera health failed')
    row=dict(contract_digest=c['digest'],case_key=key,seed=case['seed'],mode=case['mode'],controls=n,
        short_branch_task_success=bool(success),last_step=backend.env.current_step,proposal_sha256=case['proposal_sha256'])
    validate_unit(c,case,row,a);common.episode_unit(RUN,'interventions',key,row=row,arrays=a)
    ledger.committed(key,n);return row

def analysis(c,rows):
    output=[]
    for case in c['cases']:
        row,a=common.episode_unit(RUN,'interventions',case['key']);_,e,_,_=sources(case['seed']);n=row['controls']
        d=a['block_xy'][-1]-a['block_xy'][0];ref=e['block_xy'][n]-e['block_xy'][0];length=float(np.linalg.norm(ref))
        if length<=0:raise ValueError('positive reference response absent')
        projection=float(np.dot(d,ref/length));net=float(np.linalg.norm(d))
        output.append(dict(row,delta_xy_mm=(d*1000).tolist(),block_net_mm=net*1000,
            block_path_mm=float(np.linalg.norm(np.diff(a['block_xy'],axis=0),axis=-1).sum()*1000),
            expert_projection_mm=projection*1000,transverse_mm=float(np.linalg.norm(d-projection*ref/length)*1000),
            direction_cosine=projection/net if net else None,expert_response_fraction=projection/length,
            positive_reference_component=bool(projection*1000>.05),
            ee_path_mm=float(np.linalg.norm(np.diff(a['ee_xy'],axis=0),axis=-1).sum()*1000),
            distance_change_mm=float((a['dxy'][-1]-a['dxy'][0])*1000),yaw_change_deg=float(a['yaw_error_deg'][-1]-a['yaw_error_deg'][0])))
    flags={(r['seed'],r['mode']):r['positive_reference_component'] for r in output}
    first=all(flags[s,'expert_first'] for s in (6101,6102));tail=all(flags[s,'expert_tail'] for s in (6101,6102))
    reading='FIRST_SEGMENT_LOCAL_RESPONSE' if first and not any(flags[s,'expert_tail'] for s in (6101,6102)) else (
        'TAIL_SEGMENT_LOCAL_RESPONSE' if tail and not any(flags[s,'expert_first'] for s in (6101,6102)) else 'INTERACTION_OR_UNRESOLVED')
    return dict(status='COMPLETE',contract_digest=c['digest'],rows=output,reading=reading,
        scope=c['scope'],student_recovery_established=False,method_novelty_established=False,dataset_admitted=False,automatic_downstream=False)

def execute(c):
    if (RUN/'RESULT.json').exists():raise ValueError('completed experiment stays closed')
    with common.worker_session(RUN,stage='H6 action-segment probe',device='cuda:0'):
        ledger=Ledger(RUN,c);backend=None
        try:
            def cursor(key):
                u=common.episode_unit(RUN,'interventions',key);return u[0]['controls'] if u else None
            ledger.reconcile(cursor)
            common.write_json(RUN/'PIPELINE_STATE.json',dict(status='RUNNING',contract_digest=c['digest']))
            rows=[]
            for case in c['cases']:
                ledger.boundary();u=common.episode_unit(RUN,'interventions',case['key'])
                if u:validate_unit(c,case,*u);rows.append(u[0]);continue
                if backend is None:
                    ledger.reserve(backend_initializations=1);backend,gpu=make_backend();common.write_json(RUN/'GPU_IDENTITIES.json',gpu)
                progress(RUN,'fixed action segment',case_key=case['key'],units_done=len(rows),units_planned=4)
                rows.append(unit(c,case,backend,ledger))
            contract();ledger.boundary();common.write_json(RUN/'RESULT.json',analysis(c,rows))
            common.write_json(RUN/'PIPELINE_STATE.json',dict(status='COMPLETE',contract_digest=c['digest']))
        except (Paused,Exhausted) as exc:
            state='PAUSED' if isinstance(exc,Paused) else 'BUDGET_EXHAUSTED'
            common.write_json(RUN/'PIPELINE_STATE.json',dict(status=state,reason=str(exc),contract_digest=c['digest']))
            common.write_json(RUN/('PAUSE_REQUEST.json' if state=='PAUSED' else 'BUDGET_EXHAUSTED.json'),dict(reason=str(exc)))
        except BaseException as exc:
            common.write_json(RUN/'PIPELINE_STATE.json',dict(status='FAILED_TECHNICAL',reason=str(exc),contract_digest=c['digest']));raise
        finally:
            if backend is not None:release(backend)
            ledger.close()

def snapshot():
    def read(n):return common.read_json(RUN/n) if (RUN/n).exists() else {}
    state=read('PIPELINE_STATE.json');b=read('budget_ledger.json');h=read('heartbeat.json')
    lines=['首六步分段动作 — observation only',str(RUN),f"Status: {state.get('status','PREPARED')} | owner live: {common.owner_alive(RUN)}",
        f"Current unit: {h.get('case_key','--')} | committed: {sum(v>0 for v in b.get('committed',{}).values())}/4",
        f"Worker seconds: {b.get('spent_seconds',0):.3f}/300 | pending: {b.get('pending')}"]
    lines += [f"{n}: {b.get('used',{}).get(n,0)}/{cap}" for n,cap in CAPS.items()]
    lines += ['One development cut; no learning or recovery claim. Q closes monitor only.']
    return '\n'.join(lines)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','check','launch','resume','pause','worker','status','monitor']);p.add_argument('--once',action='store_true');a=p.parse_args()
    if a.action=='prepare':print(json.dumps(dict(digest=prepare()['digest'])));return
    if a.action=='status':print(snapshot());return
    if a.action=='monitor':
        from research.p1_closeout import monitor
        monitor.snapshot=lambda _:snapshot();monitor.main(['--run',str(RUN)]+(['--once'] if a.once else []));return
    c=contract()
    if a.action=='check':print(json.dumps(dict(status='PASS_STATIC_SEGMENT_PROBE',digest=c['digest'])));return
    if a.action=='worker':execute(c);return
    if a.action=='pause':
        if not (RUN/'MANIFEST.json').exists() or (RUN/'RESULT.json').exists():raise ValueError('no unfinished exact run')
        print(cycle_control.request_pause(RUN,note='H6 segment probe pause'));return
    from research.synchronized_visual_capture.control import same_process
    if (ROOT/'STOP').exists():raise ValueError('global STOP retained')
    with common.worker_session(RUN/'control',stage='action segment probe dispatch'):
        if common.owner_alive(RUN) or same_process(common.read_json(RUN/'DISPATCH.json') if (RUN/'DISPATCH.json').exists() else None):raise ValueError('existing writer retained')
        if (RUN/'RESULT.json').exists():raise ValueError('closed run retained')
        manifest=dict(task='native-h6-action-segment',contract_digest=c['digest'])
        if a.action=='launch':
            if (RUN/'MANIFEST.json').exists():raise ValueError('exact resume required')
            common.write_json(RUN/'MANIFEST.json',manifest)
        else:
            if common.read_json(RUN/'MANIFEST.json')!=manifest or common.read_json(RUN/'PIPELINE_STATE.json')['status']!='PAUSED':raise ValueError('clean exact PAUSED run required')
            cycle_control.resume(RUN,note='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; unchanged scope')
        log=RUN/'logs'/f'probe-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True);request=RUN/f'DISPATCH_REQUEST_{time.time_ns()}.json'
        common.write_json(request,dict(module='research.action_segment_probe',args=['worker'],log=str(log)))
        out=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/fte_detach.ps1'),'-Request',str(request)],capture_output=True,text=True,check=True)
        import psutil
        pid=int(out.stdout.strip().splitlines()[-1]);created=psutil.Process(pid).create_time()
        common.write_json(RUN/'DISPATCH.json',dict(pid=pid,created=created,log=str(log)))
        print(json.dumps(dict(status='DISPATCHED',pid=pid,created=created,run=str(RUN))))

if __name__=='__main__':main()
