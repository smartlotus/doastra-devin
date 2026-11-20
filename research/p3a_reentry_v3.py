"""Human-resumed, one-shot real ACT/native qualification; no scientific model.

Four actual optimizer calls compare continuous2 against a separate initial
instance1+full saved restore1. Old qualification demonstrations are fixtures.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from research.bounded_evidence_io import write_json as write
from research.matched_labeler.budget import read
from research.matched_labeler.packet import canonical

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/20261020_p3a_reentry_v3'
PLAN=ROOT/'plans/20261020_p3a_reentry_v3'
RUN=ROOT/'runs/p3a_real_qualification_20261020_v3'
HOST=ROOT/'.runtime/p3a_real_qualification_20261020_v3'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare():
    start=read(REPORT/'START.json')
    if time.time()-start['start_wall']>=600:raise RuntimeError('New600s preparation/qualification cap')
    old=read(ROOT/'plans/20261020_standard_reset_labeler_v2a/CONTRACT.json')
    paths={Path(p) for p in old['source_sha256']}
    paths.update((ROOT/'research/p3a_data_scale').glob('*.py'))
    paths.update([Path(__file__),ROOT/'research/short01_act_model_20261017.py',ROOT/'research/short01_act_data_20261017.py',
        ROOT/'research/state_robust_visual_control_20261018/recovery_runtime.py',ROOT/'research/state_robust_visual_control_20261018/recovery_evaluation.py',
        ROOT/'research/state_robust_visual_control_20261018/masking.py',ROOT/'research/skill_recovery/rollout.py',ROOT/'src/spatial/backend.py',
        ROOT/'reports/20261020_standard_reset_labeler_v2/FINAL_AUDIT.json',REPORT/'START.json'])
    # The only historical bytes allowed to change here are the shared dispatcher.
    for p in paths:
        previous=old['source_sha256'].get(str(p))
        if previous and p!=ROOT/'scripts/run.ps1' and sha(p)!=previous:raise ValueError('Qualified primitive source drift:'+str(p))
    raw=ROOT/'runs/standard_reset_labeler_20261020_v2a'
    paths.update(p for p in raw.rglob('*') if p.is_file() and p.suffix in ('.json','.npz') and p.name not in ('STATUS.json','BUDGET.json'))
    external=Path('C:/Users/28389/Desktop/lerobot/so101-workspace')
    paths.update([external/'envs/so101/Lib/site-packages/lerobot/policies/act/modeling_act.py',
        external/'work/outputs/01-new-stage/training/act/checkpoints_2026-08-27_23-14/final_model/config.json',
        external/'work/pushT-so100/src/env_gym_ee.py',external/'work/pushT-so100/src/helper.py',
        external/'cache/torch/hub/checkpoints/resnet18-f37072fd.pth'])
    c=dict(schema='p3a-real-qualification-v3',authority=start['authority'],start_wall=start['start_wall'],start_monotonic=start['start_monotonic'],
        activity_cap_s=600,output_cap_bytes=1024**3,free_floor_bytes=4*1024**3,
        caps=dict(model_constructions=2,optimizer_updates=4,training_microforwards=16,queries=8,
            backend_constructions=1,attempts=1,controls=6,physics=300,renders=16,resets=1,forwards=2,constructor_cnn=0),
        seed=7101,technical_root=2036102029,scene=old['scene'],engineering_data='Existing4labelerunitsONLY;neverformalscience',
        comparison='Exact full model/Adam/scheduler/RNG/sampler state digest after2; numerical field tolerance0',
        minibatch='Existingact.update4microbatchx4=16windows;4optimizercalls;16trainingforwards,additionalqueriesseparate',
        cleanup='AfterPASSandhashreceipt remove exactlythisfixturecapsule only;no old/scienceartifact cleanup',
        source_sha256={str(p):sha(p) for p in sorted(paths)})
    c['digest']=hashlib.sha256(canonical(c).encode()).hexdigest();write(PLAN/'QUALIFICATION_CONTRACT.json',c)
    return c


def load():
    c=read(PLAN/'QUALIFICATION_CONTRACT.json')
    if hashlib.sha256(canonical({k:v for k,v in c.items() if k!='digest'}).encode()).hexdigest()!=c['digest']:raise ValueError('Qualification seal differs')
    for p,h in c['source_sha256'].items():
        if sha(p)!=h:raise ValueError('Qualification source/input drift:'+p)
    return c


class Budget:
    def __init__(self,c):
        self.c=c;self.run=RUN;self.s=dict(status='RUNNING',actual={k:0 for k in c['caps']},pending=None,evaluation_completed={})
        self.wall=time.time();self.mono=time.monotonic();self.persist()
    def persist(self):
        self.s['elapsed_from_start_s']=time.time()-self.c['start_wall']
        write(RUN/'BUDGET.json',self.s,replace=True)
    def tick(self,force=False):
        if abs((time.time()-self.wall)-(time.monotonic()-self.mono))>2:raise RuntimeError('Wall/monotonic discontinuity')
        if time.time()-self.c['start_wall']>=600 or time.monotonic()-self.c['start_monotonic']>=600:raise RuntimeError('Qualification600s cap')
        if (ROOT/'STOP').exists() or (RUN/'STOP').exists():raise RuntimeError('ScopedSTOP')
        if any(self.s['actual'][k]>v for k,v in self.c['caps'].items()):raise RuntimeError('Qualification call cap')
        self.storage()
        if force:self.persist()
    def storage(self,temp=0):
        used=sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())
        if used+temp>self.c['output_cap_bytes'] or shutil.disk_usage(ROOT).free<self.c['free_floor_bytes']+temp:raise RuntimeError('Qualification1GiB/freefloor cap')
        return used
    def charge(self,k,n=1):
        if self.s['actual'][k]+n>self.c['caps'][k]:raise RuntimeError('Precall cap:'+k)
        self.s['actual'][k]+=n;self.tick();self.persist()
    def reserve(self,key,counts):
        if self.s['pending']:raise RuntimeError('UNKNOWN no replay')
        self.s['pending']=key
        for k,n in counts.items():self.charge(k,n)
        self.persist()
    def commit(self):self.s['pending']=None;self.tick(True)
    def stopping(self):self.tick();return False


def run():
    from spatial.runtime import check_runtime,ProjectLock
    import psutil
    check_runtime();c=load()
    if RUN.exists():raise FileExistsError('One-shotqualification neverreplay')
    from research.deployment_efficiency.g05_train import admit_or_wait
    admission=admit_or_wait(0)
    if admission.get('admission')!='capacity_available' or admission.get('telemetry',{}).get('free_memory_bytes',0)<6000*1024**2:raise RuntimeError('Measured6000MiBGPUheadroomrequired')
    with ProjectLock(RUN):
        RUN.mkdir();b=Budget(c);owner=dict(pid=os.getpid(),created=psutil.Process().create_time(),run=str(RUN),contract_digest=c['digest'])
        write(RUN/'owner.json',owner);write(RUN/'ADMISSION.json',admission)
        policy=opt=sched=native=None
        try:
            import numpy as np
            import torch
            from research import short01_act_model_20261017 as act
            from research.p3a_data_scale.data import Dataset,Sampler
            from research.state_robust_visual_control_20261018 import recovery_runtime as rt
            from research.state_robust_visual_control_20261018 import recovery_evaluation as ev
            from research.matched_labeler.verify import evidence
            torch.set_num_threads(2)
            rows=[]
            for i,row in enumerate(read(ROOT/'reports/20261020_standard_reset_labeler_v2/FINAL_AUDIT.json')['rows']):
                rows.append(dict(**row,steps=row['controls'],stem='unit_'+str(i),run=str(ROOT/'runs/standard_reset_labeler_20261020_v2a')))
            dataset=Dataset(rows,{})
            stats={}
            for name,arrays in [('state',[a['joint_state'][:-1] for a in dataset.arrays]),('action',[a['action_xy'] for a in dataset.arrays])]:
                values=np.concatenate(arrays).astype(np.float64)
                stats[name]=dict(mean=values.mean(0).tolist(),std=np.maximum(values.std(0),1e-6).tolist(),scope='Engineering4demosonly')
            stats['images']=dict(mean=[.485,.456,.406],std=[.229,.224,.225]);dataset.stats=stats
            expected=None;initial=None;losses=[]
            for branch in range(2):
                b.reserve('ACTconstruct'+str(branch),dict(model_constructions=1))
                policy=ev.metered_constructor('qualificationACT'+str(branch),lambda:act.make_model(c['seed']),b);b.commit()
                identity=act.tensor_digest(policy.state_dict())
                if initial is not None and identity!=initial:raise ValueError('Matched ACT initialization differs')
                initial=identity;opt,sched=act.optimizer_and_scheduler(policy,updates=5000);stream=Sampler(rows,c['seed'])
                def counted_forward(module,args):b.charge('training_microforwards')
                hook=policy.register_forward_pre_hook(counted_forward)
                branchloss=[]
                for step in (1,2):
                    if branch==1 and step==2:
                        b.storage(734003200)
                        cp=RUN/'fixture_full_state.pt'
                        rec=rt.save_checkpoint(cp,rt.payload(1,policy,opt,sched,stream,'engineering',c['digest']))
                        write(RUN/'CHECKPOINT_IDENTITY.json',dict(path=str(cp),**rec))
                        state=rt.restore(cp,policy,opt,sched,stream,rec['sha256'],1);del state
                    b.reserve('optimizer'+str(branch)+'_'+str(step),dict(optimizer_updates=1))
                    metrics=act.update(policy,opt,sched,dataset,stream,guard=b.tick);branchloss.append(metrics['stochastic_cvae_loss']);b.commit()
                hook.remove();value=rt.fingerprint(rt.payload(2,policy,opt,sched,stream,'engineering',c['digest']))
                if branch==0:
                    expected=value;policy.cpu();del policy,opt,sched;policy=opt=sched=None;gc.collect();torch.cuda.empty_cache()
                elif value!=expected:raise ValueError('RealACT fullstate continuation differs')
                losses.append(branchloss)
            if losses[0]!=losses[1]:raise ValueError('RealACT stochasticloss differs')
            # Two fixed legal source windows, including the final executed anchor.
            offline=[]
            for anchor in (0,rows[0]['steps']-1):
                a=dataset.arrays[0];obs=dict(dataset.pixels(0,anchor));obs.update(dict(zip(('Rotation','Pitch','Elbow','Wrist_Pitch','Wrist_Roll'),a['joint_state'][anchor])))
                probe=ev.PredictionReceipt(policy);server=rt.Server(probe,stats,'FULL',guard=b.tick)
                b.charge('queries');chunk=server.chunk([obs]);batch=dataset.batch_numpy([(0,anchor)])
                if any(server.inputs[0][k]!=rt.sha_array(batch[k][0]) for k in server.inputs[0]):raise ValueError('Actual train/serve preprocessing differs')
                ev.validate_predictions(probe.predictions,[chunk],stats)
                if int(batch['action_is_pad'].sum())!=(15 if anchor==rows[0]['steps']-1 else 0):raise ValueError('Endpadding differs')
                offline.append(dict(anchor=anchor,input_hashes=server.inputs[0],chunk_sha=rt.sha_array(chunk)))
            from spatial.backend import RealBackend
            b.reserve('nativeconstruct',dict(backend_constructions=1))
            backend=ev.metered_constructor('qualificationNative',lambda:RealBackend('cuda'),b);b.commit()
            native=ev.NativeRecorder(backend,b,{})
            original_record=native.record_cameras
            def record(obs):
                original_record(obs)
                from research.matched_labeler.packet import dump
                b.storage(2*1024**2)
                dump(RUN/('RGB_'+str(len(native.camera_receipts))),dict(images={k:obs[k] for k in ('cam_top','cam_side')},
                    joint_state=np.asarray([obs[k] for k in ('Rotation','Pitch','Elbow','Wrist_Pitch','Wrist_Roll')]),
                    actual_simtime=float(backend.env.data.time),integration=native.snapshot()))
            native.record_cameras=record
            import mujoco
            def counter(name,original):
                def invoke(*args,**kw):b.charge(name);return original(*args,**kw)
                return invoke
            with ev.installed_hooks([(mujoco,'mj_resetDataKeyframe',counter('resets',mujoco.mj_resetDataKeyframe)),(mujoco,'mj_forward',counter('forwards',mujoco.mj_forward))]):
                row=ev.episode(b,native,policy,stats,'ENGINEERING','FULL',c['seed'],c['technical_root'],dict(id='home',kind='home',delta=[0.,0.]),max_controls=6,engineering=True)
            if not row['valid']:raise ValueError('Engineering initial success invalid; no replacement')
            if row['steps']<1 or row['steps']>6:raise ValueError('Actual serving/native step coverage')
            native.close();native=None
            b.tick(True)
            result=dict(status='PASS_REAL_ACT_RESTORE_AND_NATIVE_SERVING',contract_digest=c['digest'],owner=owner,
                full_state_identity=expected,initial_tensor_identity=initial,losses=losses,offline=offline,native=row,
                actual=b.s['actual'],qualification_not_student_learning=True,scientific_models_created=0,
                timing=dict(wall_elapsed=time.time()-c['start_wall'],monotonic_elapsed=time.monotonic()-c['start_monotonic']))
            write(RUN/'QUALIFICATION_PASS.json',result)
            cp=(RUN/'fixture_full_state.pt').resolve();cp.relative_to(RUN.resolve())
            cleanup=dict(path=str(cp),bytes=cp.stat().st_size,sha256=sha(cp),purpose='Onefullengineeringcapsuleverifiedbeforecleanup',deleted=False)
            if cleanup['sha256']!=read(RUN/'CHECKPOINT_IDENTITY.json')['sha256']:raise ValueError('Fixture changed before cleanup')
            cp.unlink();cleanup['deleted']=True;write(RUN/'FIXTURE_CLEANUP.json',cleanup)
            b.s['status']='COMPLETE';b.persist();write(REPORT/'REAL_QUALIFICATION.json',result)
        except BaseException as exc:
            b.s.update(status='INCOMPLETE_NO_REPLAY',error=repr(exc));b.persist();write(RUN/'ERROR.json',dict(error=repr(exc),pending=b.s['pending']));raise
        finally:
            if native is not None:native.close()
            if policy is not None:policy.cpu()
            gc.collect()
            if 'torch' in locals():torch.cuda.empty_cache()
            if (RUN/'owner.json').exists() and read(RUN/'owner.json')==owner:(RUN/'owner.json').unlink()
    return result


def launch():
    c=load();request=HOST/'REQUEST.json'
    write(request,dict(module='research.p3a_reentry_v3',args=['supervise'],log=str(HOST/'supervisor.log'),contract_digest=c['digest']))
    answer=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/fte_detach.ps1'),'-Request',str(request)],capture_output=True,text=True,timeout=30)
    if answer.returncode:raise RuntimeError('Dispatch uncertain; inspect original request:'+answer.stderr)
    return dict(status='DISPATCHED_NOT_COMPLETION',reply=answer.stdout)


def supervise():
    import psutil
    c=load();started=time.monotonic()
    with (HOST/'native.log').open('xb') as log:
        child=subprocess.Popen([sys.executable,'-u','-B','-m','research.p3a_reentry_v3','worker'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        created=psutil.Process(child.pid).create_time();write(HOST/'CHILD.json',dict(pid=child.pid,created=created,run=str(RUN)))
        expired=False
        try:code=child.wait(timeout=max(.001,600-(time.time()-c['start_wall'])))
        except subprocess.TimeoutExpired:expired=True;child.kill();code=child.wait()
    result=dict(exit_code=code,expired=expired,pid=child.pid,created=created,wall_s=time.monotonic()-started,contract_digest=c['digest'])
    write(HOST/'SUPERVISION.json',result);return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','launch','supervise','worker']);a=parser.parse_args()
    if a.action=='prepare':result=dict(status='FROZEN',digest=prepare()['digest'])
    elif a.action=='launch':result=launch()
    elif a.action=='supervise':result=supervise()
    else:result=run()
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
