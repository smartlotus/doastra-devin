"""Two fresh train-root producer qualifications: actual student error -> original expert.

One attempt per root. No reset/state replacement at expert takeover; no training.
The native worker alone writes scientific state; a host WMI broker binds its PID.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

LAB=Path(__file__).resolve().parent; PROJECT=LAB.parents[1]
RUN=LAB/'.runtime/branch1_corrective_qualification_20261020_v1'
sys.path[:0]=[str(LAB),str(LAB/'src')]
from manipulation_lab.storage import read_json,write_json,file_hash,digest,atomic_write
from branch1_phase_v2 import claim_json,release_claim,state_vector,admission


def high_close(command,fk_xyz,already_closed,threshold=.042):
    return bool(not already_closed and command[3]>.5 and fk_xyz[2]>threshold)


def label_window(start,n,t,horizon=16):
    """Only future teacher actions are labels; prefix remains causal history."""
    import numpy as np
    if not 0<=start<n or not start<=t<n: raise ValueError('Window crosses student/expert label boundary')
    indices=t+np.arange(horizon)
    return np.minimum(indices,n-1),indices>=n


def prepare():
    from manipulation_lab.operator import fingerprint
    from manipulation_lab.learning import runtime_identity
    if RUN.exists(): frozen();return {'status':'EXISTING_EXACT_PREPARATION','run':str(RUN)}
    entered=time.monotonic()
    report=PROJECT/'reports/branch1_cubeplace_20261019'
    gate=read_json(report/'POSTCONTACT_ZFIT_RESULT.json');exposure=read_json(report/'CORRECTIVE_ROOT_EXPOSURE.json')
    if gate['branch']!='B' or exposure['status']!='PASS_METADATA_NO_PRIOR_REGISTERED_EXPOSURE':raise ValueError('B/root gate did not pass')
    if exposure['proposed_roots']!=[919100,919101]:raise ValueError('Root identity changed')
    prior=read_json(LAB/'.runtime/control/operations/20261010_140459_placement_4e85dc1b/request.json')['plan']
    model=next(m for m in prior['models'] if m['arm']=='B' and m['seed']==886101)
    endpoint=LAB/model['checkpoint']
    if file_hash(endpoint/'state.pt')!=model['checkpoint_sha256']:raise ValueError('Frozen endpoint changed')
    files={str((LAB/p).relative_to(PROJECT)).replace('\\','/'):h for p,h in fingerprint().items()}
    paths=[Path(__file__),LAB/'branch1_corrective_entry.ps1',LAB/'branch1_phase_v2.py',endpoint/'state.pt',endpoint/'checkpoint.json',
           LAB/'assets/so100/so_arm100_leader.xml',report/'POSTCONTACT_ZFIT_RESULT.json',report/'CORRECTIVE_ROOT_EXPOSURE.json',
           PROJECT/'webhelp/chatgpt_review/b1_phase_next_20261020_v2/response.md']
    paths += [p for p in (LAB/'assets/so100/assets').glob('*') if p.is_file()]
    for p in paths:files[p.relative_to(PROJECT).as_posix()]=file_hash(p)
    plan={'schema':'B1_3_ERROR_STATE_PRODUCER_QUALIFICATION_V1','created_at':datetime.now(timezone.utc).isoformat(),
          'authority':'USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016','roots':[919100,919101],
          'purpose':'train_only_producer_qualification_not_independent_confirmation','model':model,'task_spec':prior['task_spec'],
          'question':'Can the unchanged simulation expert recover from an actually executed high closing error of frozen101?',
          'trigger':{'first_executed_close':'>.5','FK_z_gt_m':.042,'student_rollin_cap':80,
                     'definition':'FirstclosingcommandwhiledeploymentFKabovepubliccubehalfsize+liftheight; takeoverafteracceptedcommandonly'},
          'teacher':'Original ScriptedExpert, constructor phase approach; same physical state, no reset/reposition/fallback',
          'caps':{'active_seconds':300,'total_controls_per_root':240,'teacher_queries_per_root':160,'attempts_per_root':1,
                  'training_updates':0,'disk_floor_bytes':2*1024**3,'output_bytes':2*1024**3},
          'student_inputs':'Original2RGB/6q/knownresetgoal/causalacceptedcommandmemory only',
          'label_boundary':'Full student prefix stored as history with label_valid=False; all supervised starts>=teacher_start, H16 pads only at episode end',
          'current_dataset_consumer':'No direct concatenation into old ChunkDataset; teacher-only starts and prefix memory adapter must qualify before training',
          'success_gate':'Both roots trigger, original full success after expert takeover, >=16teachercommands and valid teacher-only H16/H4 windows',
          'on_pass':'Separate12attemptcorrectivecollectiononlyafterdata-interfaceeligibility; no automatic training',
          'on_fail':'Close this producer version; no extra seed/stronger teacher/window search',
          'pause':'Observe everycontrol; finish active root within240controls, commit then PAUSED; no unclean replay',
          'files':files,'runtime':runtime_identity(),'preparation_seconds':time.monotonic()-entered}
    RUN.mkdir(parents=True)
    write_json(RUN/'CONTRACT.json',{'payload':plan,'sha256':digest(plan)})
    write_json(RUN/'STATE.json',{'status':'PREPARED','contract_digest':digest(plan)})
    return {'status':'PREPARED','run':str(RUN),'contract_digest':digest(plan)}


def frozen():
    envelope=read_json(RUN/'CONTRACT.json');plan=envelope['payload'];key=envelope['sha256']
    if digest(plan)!=key:raise ValueError('Corrective contract drift')
    for path,expected in plan['files'].items():
        if file_hash(PROJECT/path)!=expected:raise ValueError('Frozen producer input changed: '+path)
    return plan,key


def verify_committed(directory,plan,key):
    import numpy as np
    from manipulation_lab.specs import TaskSpec,SuccessTracker,Truth
    row=read_json(directory/'episode.json')
    if row.get('contract_digest')!=key or row.get('root') not in plan['roots'] or directory.name!=str(row['root']):
        raise ValueError('Corrective committed identity/root mismatch')
    if file_hash(directory/'trace.npz')!=row.get('trace_sha256'):raise ValueError('Corrective trace changed')
    if row.get('termination') not in ('SUCCESS','TIMEOUT','POLICY_FAILURE','TEACHER_QUERY_CAP','NO_HIGH_CLOSE_TRIGGER'):
        raise ValueError('Unknown corrective termination')
    with np.load(directory/'trace.npz',allow_pickle=False) as data:
        n=len(data['action']);start=row['teacher_start']
        if n!=row['controls'] or n>240:raise ValueError('Corrective control count mismatch')
        if data['action'].shape!=(n,4) or not np.isfinite(data['action']).all():raise ValueError('Invalid corrective action')
        if np.abs(data['action']).max(initial=0)>1:raise ValueError('Unbounded corrective action')
        for name in ('time','command_target','memory_channel','observation.state',*Truth.__dataclass_fields__):
            if len(data[name])!=n+1 or not np.isfinite(data[name]).all():raise ValueError('Corrective state alignment/finite failure')
        for camera in ('cam_top','cam_side'):
            pixels=data['observation.images.'+camera]
            if pixels.shape!=(n+1,128,128,3) or pixels.dtype!=np.uint8:raise ValueError('Corrective RGB shape/type mismatch')
        if data['observation.state'].shape!=(n+1,6):raise ValueError('Corrective q shape mismatch')
        target=np.vstack([np.zeros(3),np.cumsum(data['action'][:,:3],axis=0)])*.008+[.22,-.04,.09]
        np.testing.assert_allclose(data['command_target'],target,rtol=0,atol=1e-12)
        np.testing.assert_allclose(data['memory_channel'],(target-[.22,-.04,.09])/.1,rtol=0,atol=1e-7)
        np.testing.assert_allclose(data['time'],np.arange(n+1)/10,rtol=0,atol=1e-12)
        teacher_mask=np.arange(n)>=start if start is not None else np.zeros(n,dtype=bool)
        np.testing.assert_array_equal(data['label_valid'],teacher_mask)
        np.testing.assert_array_equal(data['source_role'],np.where(teacher_mask,'simulation_expert','student'))
        if start is not None:
            if not 1<=start<=80 or start>n:raise ValueError('Invalid student/expert boundary')
            if file_hash(RUN/'switch_states'/f"{row['root']}.npz")!=row.get('switch_state_sha256'):
                raise ValueError('Switch-state bytes changed')
            with np.load(RUN/'switch_states'/f"{row['root']}.npz",allow_pickle=False) as switch:
                np.testing.assert_array_equal(switch['joint_state'],data['observation.state'][start])
                np.testing.assert_array_equal(switch['command_target'],data['command_target'][start])
                np.testing.assert_array_equal(switch['command_memory'],data['memory_channel'][start])
        tracker=SuccessTracker(TaskSpec(**plan['task_spec']))
        for t in range(n+1):tracker.update(Truth(**{k:data[k][t] for k in Truth.__dataclass_fields__}))
        if type(row.get('full_task_success')) is not bool or tracker.success!=row['full_task_success']:
            raise ValueError('Corrective full task differs from rawTruth')
        eligible=start is not None and n-start>=16 and tracker.success
        if type(row.get('producer_eligible')) is not bool or row['producer_eligible']!=eligible or row.get('student_prefix_is_label') is not False:
            raise ValueError('False corrective supervision eligibility')
        rejected_teacher=bool(row['rejected_attempt'] and row['rejected_attempt']['role']=='simulation_expert')
        if row['teacher_queries']!=int(teacher_mask.sum())+int(rejected_teacher) or row['teacher_queries']>160:
            raise ValueError('Teacher query accounting mismatch')
    return row


def request(resume=False):
    import psutil
    plan,key=frozen()
    state=read_json(RUN/'STATE.json')['status']
    if state!=('PAUSED' if resume else 'PREPARED'):raise ValueError('Attempted/terminal producer cannot be relaunched')
    for p in (PROJECT/'STOP',LAB/'.runtime/STOP',PROJECT/'.runtime/campaign.lock',LAB/'.runtime/worker.lock'):
        if p.exists():raise ValueError('STOP/resource owner active: '+str(p))
    if (RUN/'STOP').exists() and not resume:raise ValueError('Scoped pause active')
    if (RUN/'owner.json').exists():
        from manipulation_lab.runtime import owner_alive
        if not resume or owner_alive(read_json(RUN/'owner.json')):raise ValueError('Owner already registered; inspect exact identity')
    if psutil.virtual_memory().available<1600*1024**2:raise ValueError('Insufficient free RAM')
    claim={'contract_digest':key,'run':str(RUN),'action':'worker','at':time.time(),
           'pid':os.getpid(),'created':psutil.Process().create_time(),'consume_pause':resume and (RUN/'STOP').exists(),
           'pause_sha256':file_hash(RUN/'STOP') if (RUN/'STOP').exists() else None}
    claim_json(RUN/'dispatch.claim',claim)
    pending={'status':'PENDING_HOST_WMI_DISPATCH','contract_digest':key,'run':str(RUN),
             'source':str(Path(__file__)),'source_sha256':file_hash(Path(__file__)),
             'command_line':subprocess.list2cmdline([psutil.Process().exe(),'-u','-B',str(Path(__file__)),'worker']),
             'action':'worker','created_at':claim['at']}
    write_json(RUN/('RESUME_REQUEST_'+str(time.time_ns())+'.json' if resume else 'DISPATCH_REQUEST.json'),pending)
    return pending


def student_batch(obs,goal,memory,stats,device):
    import numpy as np
    import torch
    from manipulation_lab.dataset import FEATURES,normalize
    from manipulation_lab.control_memory import append_channels
    batch={'observation.state':torch.as_tensor(np.r_[obs['observation.state'],goal][None].copy(),device=device)}
    for camera in FEATURES[1:3]:batch[camera]=torch.as_tensor(obs[camera].transpose(2,0,1)[None].copy(),device=device)
    return append_channels(normalize(batch,stats,'goal_position_v1'),memory.channel()[None])


def worker():
    entered=time.monotonic()
    import numpy as np
    import torch
    import psutil
    from manipulation_lab.env import CubeEnv
    from manipulation_lab.specs import TaskSpec
    from manipulation_lab.learning import TrainSpec,load_checkpoint,model,seed_all
    from manipulation_lab.control_memory import ControlMemory
    from manipulation_lab.ee_fk import EeSiteFK
    from manipulation_lab.expert import ScriptedExpert
    from manipulation_lab.runtime import RunLock
    from manipulation_lab.runner import append_state,packed
    plan,key=frozen(); caps=plan['caps']
    for _ in range(100):
        if (RUN/'owner.json').exists() and read_json(RUN/'owner.json')['pid']==os.getpid():break
        time.sleep(.05)
    else:raise ValueError('No matching actual native owner')
    owner=read_json(RUN/'owner.json');claim=read_json(RUN/'dispatch.claim')
    if owner['contract_digest']!=key or abs(owner['created']-psutil.Process().create_time())>=.01 or claim['contract_digest']!=key:
        raise ValueError('Corrective owner/claim mismatch')
    old=read_json(RUN/'BUDGET.json') if (RUN/'BUDGET.json').exists() else {}
    prior=old.get('active_seconds',plan['preparation_seconds'])+max(0,time.time()-claim['at'])
    controls=old.get('controls',0);queries=old.get('teacher_queries',0)
    terminal='INCOMPLETE';lease=PROJECT/'.runtime/campaign.lock';leased=False;pause=False
    token={'pid':os.getpid(),'created':psutil.Process().create_time(),'run':str(RUN),'contract_digest':key}
    def check(stage):
        nonlocal pause
        elapsed=prior+time.monotonic()-entered
        write_json(RUN/'BUDGET.json',{'contract_digest':key,'status':'RUNNING','session_open':True,
            'active_seconds':elapsed,'cap_seconds':300,'controls':controls,'teacher_queries':queries,'stage':stage,'updated_at':time.time()},replace=True)
        write_json(RUN/'STATE.json',{'status':'RUNNING','contract_digest':key,'stage':stage,'updated_at':time.time()},replace=True)
        if elapsed>=300 or controls>480 or queries>320:raise TimeoutError('Producer frozen budget reached')
        if sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())>caps['output_bytes'] or shutil.disk_usage(RUN).free<caps['disk_floor_bytes']:
            raise RuntimeError('Producer output/disk cap')
        pause |= any(p.exists() for p in (PROJECT/'STOP',LAB/'.runtime/STOP',RUN/'STOP'))
    def append(history,env,obs,memory):
        append_state(history,env,obs)
        history['command_target'].append(env.target.copy());history['memory_channel'].append(memory.channel().copy())
    try:
        torch.set_num_threads(1);admission(plan);claim_json(lease,token);leased=True
        if claim.get('consume_pause'):
            if not (RUN/'STOP').exists() or file_hash(RUN/'STOP')!=claim.get('pause_sha256'):raise ValueError('Pause request changed during resume')
            (RUN/'STOP').unlink()
        with RunLock(RUN):
            check('load_original101')
            base=load_checkpoint(LAB/plan['model']['checkpoint']);spec=TrainSpec(**base['train_spec'])
            if base['task_spec']!=plan['task_spec'] or (spec.chunk_size,spec.action_steps,spec.task_reference,spec.control_memory,spec.device)!=(16,4,'goal_position_v1','executed_target_v1','cuda'):
                raise ValueError('Frozen student task/H16/H4/input/device semantics mismatch')
            task=TaskSpec(**plan['task_spec']);policy=model(spec,task.image_size);policy.load_state_dict(base['model']);policy.eval()
            fk=EeSiteFK(task);results=[]
            for root in plan['roots']:
                dest=RUN/'episodes'/str(root)
                if dest.exists():results.append(verify_committed(dest,plan,key));continue
                if pause:terminal='PAUSED';return
                check(f'root{root}_reset')
                seed_all(root+1000000);policy.reset();teacher=None;teacher_start=None;already_closed=False
                trigger_info=None;teacher_queries=0;rejected=None;reason=None
                history={'action':[],'raw_action':[],'source_role':[],'label_valid':[],'phase':[],
                         'command_target':[],'memory_channel':[]}
                with CubeEnv(task,render=True) as env:
                    obs=env.reset(root);memory=ControlMemory('executed_target_v1',max_delta=.008)
                    goal=np.asarray(env.model.body_pos[env.goal_body][:2],dtype=np.float32)
                    append(history,env,obs,memory)
                    for t in range(240):
                        check(f'root{root}_'+('expert' if teacher else 'student')+f'_t{t}')
                        if teacher is None and t>=80:reason='NO_HIGH_CLOSE_TRIGGER';break
                        if teacher is not None and teacher_queries>=160:reason='TEACHER_QUERY_CAP';break
                        trigger=False
                        if teacher is None:
                            with torch.no_grad():raw=policy.select_action(student_batch(obs,goal,memory,base['stats'],spec.device))[0].cpu().numpy()*np.asarray(base['stats']['action']['std'])+np.asarray(base['stats']['action']['mean'])
                            if not np.isfinite(raw).all():raise ValueError('Nonfinite student command')
                            action=np.clip(raw,-1,1);role='student';phase='student_rollin'
                            before_fk=fk.site_xyz(obs['observation.state'])
                            trigger=high_close(action,before_fk,already_closed,plan['trigger']['FK_z_gt_m'])
                        else:
                            role='simulation_expert';phase=teacher.phase
                            raw=action=teacher.action(env.truth(),env.target);teacher_queries+=1;queries+=1
                        try:newobs,reward,done,truncated,info=env.step(action)
                        except ValueError as error:
                            rejected={'control_t':t,'role':role,'raw':np.asarray(raw).tolist(),'clipped':np.asarray(action).tolist(),
                                      'target_before':env.target.tolist(),'candidate_target':(env.target+np.asarray(action[:3])*.008).tolist(),'error':str(error)}
                            reason='POLICY_FAILURE';break
                        controls+=1;memory.commit(action)
                        history['action'].append(np.asarray(action).copy());history['raw_action'].append(np.asarray(raw).copy())
                        history['source_role'].append(role);history['label_valid'].append(role=='simulation_expert');history['phase'].append(phase)
                        obs=newobs;append(history,env,obs,memory)
                        if teacher is None:
                            already_closed |= bool(action[3]>.5)
                            if trigger and fk.site_xyz(obs['observation.state'])[2]>plan['trigger']['FK_z_gt_m']:
                                teacher_start=t+1
                                trigger_info={'accepted_close_action_t':t,'fk_before':before_fk.tolist(),
                                    'fk_after':fk.site_xyz(obs['observation.state']).tolist(),'known_goal':goal.tolist(),
                                    'target':env.target.tolist(),'memory':memory.state()}
                                before=state_vector(env); teacher=ScriptedExpert(task);after=state_vector(env)
                                np.testing.assert_array_equal(before,after)
                                atomic_write(RUN/'switch_states'/f'{root}.npz',packed({'integration_state':before,
                                    'command_target':env.target.copy(),'joint_state':obs['observation.state'].copy(),
                                    'command_memory':memory.channel().copy(),'control_step':np.asarray(t+1),
                                    'model_goal':env.model.body_pos[env.goal_body].copy(),
                                    'tracker_state_json':np.asarray(json.dumps(env.tracker.state())),
                                    'memory_state_json':np.asarray(json.dumps(memory.state()))}))
                        if done or truncated:reason='SUCCESS' if done else 'TIMEOUT';break
                    n=len(history['action']);valid_length=n-(teacher_start or n)
                    eligible=teacher_start is not None and valid_length>=16 and bool(env.tracker.success)
                    if eligible:
                        for frame in range(teacher_start,n):
                            idx,pad=label_window(teacher_start,n,frame)
                            if not np.asarray(history['label_valid'])[idx[~pad]].all():raise ValueError('Teacher labels cross into student prefix')
                    arrays={k:np.asarray(v) for k,v in history.items()};arrays['action']=arrays['action'].reshape(-1,4);arrays['raw_action']=arrays['raw_action'].reshape(-1,4)
                    staging=RUN/'episodes'/f'.pending_{root}';staging.mkdir(parents=True,exist_ok=False)
                    atomic_write(staging/'trace.npz',packed(arrays))
                    row={'contract_digest':key,'root':root,'triggered':teacher_start is not None,'teacher_start':teacher_start,
                         'trigger':trigger_info,'controls':n,'teacher_queries':teacher_queries,'termination':reason,
                         'full_task_success':bool(env.tracker.success),'producer_eligible':bool(eligible),
                         'teacher_label_frames':valid_length,'student_prefix_is_label':False,'rejected_attempt':rejected,
                         'switch_state_sha256':file_hash(RUN/'switch_states'/f'{root}.npz') if teacher_start is not None else None,
                         'trace_sha256':file_hash(staging/'trace.npz'),'autonomous_student_success_claim':False}
                    write_json(staging/'episode.json',row);check(f'root{root}_commit');staging.rename(dest)
                    results.append(verify_committed(dest,plan,key))
            check('result_commit')
            if {r['root'] for r in results}!=set(plan['roots']) or len(results)!=2:raise ValueError('Producer root denominator incomplete')
            passed=all(r['producer_eligible'] for r in results)
            write_json(RUN/'RESULT.json',{'status':'COMPLETE','complete':True,'contract_digest':key,'rows':results,
                 'qualified':passed,'verdict':'BOTH_ERROR_STATES_RECOVERABLE' if passed else 'CLOSE_PRODUCER_VERSION',
                 'new_training':0,'controls':controls,'teacher_queries':queries,'actual_attempts':2,
                 'scope':'Expert recovery producer qualification, not student learning/data training acceptance'})
            terminal='COMPLETE'
    except Exception as error:
        write_json(RUN/'FAILURE.json',{'type':type(error).__name__,'error':str(error),'contract_digest':key},replace=True);raise
    finally:
        if leased:release_claim(lease,token)
        release_claim(RUN/'dispatch.claim',claim)
        write_json(RUN/'BUDGET.json',{'contract_digest':key,'status':terminal,'session_open':False,
            'active_seconds':prior+time.monotonic()-entered,'cap_seconds':300,'controls':controls,'teacher_queries':queries},replace=True)
        write_json(RUN/'STATE.json',{'status':terminal,'contract_digest':key,'updated_at':time.time()},replace=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','request','resume-request','worker','status','pause'))
    action=parser.parse_args().action
    if action=='worker':
        from manipulation_lab.cubeplace_operation import worker_environment
        os.environ.update(worker_environment());log=(RUN/'worker.log').open('a',encoding='utf-8',buffering=1);sys.stdout=sys.stderr=log
        return worker()
    if action=='prepare':result=prepare()
    elif action=='request':result=request()
    elif action=='resume-request':result=request(True)
    elif action=='pause':
        if not (RUN/'CONTRACT.json').exists():raise ValueError('Producer not prepared; no pause marker created')
        write_json(RUN/'STOP',{'scope':str(RUN),'at':time.time()},replace=True);result={'pause_requested':True}
    else:result={'state':read_json(RUN/'STATE.json') if (RUN/'STATE.json').exists() else {'status':'NOT_PREPARED'},
                 'budget':read_json(RUN/'BUDGET.json') if (RUN/'BUDGET.json').exists() else {},'run':str(RUN),'readonly':True}
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
