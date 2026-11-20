"""A single finite SmolVLA adaptation lineage, independent of the agent UI."""
from __future__ import annotations
import argparse
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

from research.smolvla_repair_20261018 import core as c
from .storage import (CompactStore,ExactSampler,atomic,apply_trainable,frozen_manifest,
                      rng_state,restore_rng,sha,tensor_digest,trainable_state)

PLAN=c.ROOT/'plans/20261018_smolvla_compact_pilot'
RUN=c.ROOT/'runs/smolvla_compact_pilot_20261018'
REPORT=c.ROOT/'reports/smolvla_compact_pilot_20261018'
PARENT=c.ROOT/'plans/20261018_smolvla_small_adaptation_pilot'


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def jsonl(path,row):
    with Path(path).open('a',encoding='utf8') as f:f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()


def bootstrap():
    c.offline_environment()
    for key,suffix in {'TEMP':'tmp','TMP':'tmp','TMPDIR':'tmp','CUDA_CACHE_PATH':'cuda',
                       'TORCH_EXTENSIONS_DIR':'extensions','MPLCONFIGDIR':'mpl','NUMBA_CACHE_DIR':'numba'}.items():
        path=c.ROOT/'.runtime/smolvla_compact'/suffix;path.mkdir(parents=True,exist_ok=True);os.environ[key]=str(path)
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    os.environ['PYTHONUTF8']='1'


def recursive_hash(value):
    import torch
    import numpy as np
    h=hashlib.sha256()
    def add(v):
        if torch.is_tensor(v):
            h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(tensor_digest(v).encode())
        elif isinstance(v,np.ndarray):
            h.update(str(v.dtype).encode());h.update(str(v.shape).encode());h.update(v.tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=str):h.update(str(k).encode());add(v[k])
        elif isinstance(v,(tuple,list)):
            for x in v:add(x)
        else:h.update(repr(v).encode())
    add(value);return h.hexdigest()


class CleanPause(RuntimeError):pass


class Budget:
    def __init__(self,contract,state):
        self.c=contract;self.s=state;self.last=time.monotonic();self.stage='setup';self.last_disk=0;self.defer_stop=False

    def tick(self,force=False,allow_stop=True):
        import psutil
        now=time.monotonic();elapsed=now-self.last;self.last=now
        self.s['spent_s'][self.stage]=self.s['spent_s'].get(self.stage,0)+elapsed
        total=sum(self.s['spent_s'].values())
        cap=self.c['caps']
        if total>cap['wall_total_s']:raise TimeoutError('Total wall budget exhausted')
        if self.s['spent_s'].get('training',0)>cap['training_s']:raise TimeoutError('Training wall budget exhausted')
        if self.s['step']<250 and self.s['spent_s'].get('training',0)>cap['first250_training_s']:raise TimeoutError('Stage250 training budget exhausted')
        if self.s['spent_s'].get('evaluation',0)>cap['evaluation_s']:raise TimeoutError('Evaluation wall budget exhausted')
        if force or now-self.last_disk>10:
            self.last_disk=now
            free=psutil.disk_usage(str(RUN)).free
            size=sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())
            self.s['disk_free_bytes']=free;self.s['output_bytes']=size
            if free<cap['free_floor_bytes'] or size>cap['output_bytes']:raise OSError('Frozen disk floor/output cap reached')
        self.s['stage']=self.stage;self.s['observed_unix']=time.time()
        atomic(RUN/'BUDGET.json',self.s)
        atomic(RUN/'PIPELINE_STATE.json',{'contract_digest':self.c['contract_digest'],'status':self.s['status'],
               'stage':self.stage,'step':self.s['step'],'used':self.s['used'],'pending':self.s['pending'],'session_open':self.s['session_open']})
        atomic(RUN/'heartbeat.json',{'contract_digest':self.c['contract_digest'],'updated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'stage':self.stage,'updates':self.s['step'],'episodes_done':self.s['used']['episodes_committed'],
            'episodes_planned':36,'episode_step':self.s.get('episode_step',0),'case_key':self.s.get('case_key'),
            'disk_free_bytes':self.s.get('disk_free_bytes'),'spent_s':self.s['spent_s']})
        if allow_stop and not self.defer_stop and ((c.ROOT/'STOP').exists() or (RUN/'STOP').exists()):raise CleanPause('STOP requested at safe boundary')

    def reserve(self,kind,limit,key):
        self.tick()
        if self.s['pending'] is not None:raise RuntimeError('Uncommitted work remains UNKNOWN')
        if self.s['used'].get(kind,0)>=limit:raise RuntimeError('Frozen count cap: '+kind)
        self.s['used'][kind]=self.s['used'].get(kind,0)+1
        self.s['pending']={'kind':kind,'key':key,'status':'RESERVED_UNKNOWN_UNTIL_COMMITTED'}
        self.tick(allow_stop=False)

    def commit(self):self.s['pending']=None;self.tick(allow_stop=False)


def seeded(seed):
    import numpy as np
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_initialized():torch.cuda.manual_seed_all(seed)


def optimizer_for(model):
    import torch
    optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-10)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda i:max(.05,.5*(1+math.cos(math.pi*i/1000))))
    return optimizer,scheduler


def actual_training_step(model,optimizer,scheduler,provider,index,seed=None):
    import torch
    if seed is not None:seeded(seed)
    batch=provider(index)
    model.train();optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):loss,_=model.forward(batch)
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
    loss.backward()
    group_grad={}
    for name,param in model.named_parameters():
        if not param.requires_grad:
            if param.grad is not None:raise RuntimeError('Frozen VLM gradient')
            continue
        if param.grad is None or not torch.isfinite(param.grad).all():raise FloatingPointError('Missing/nonfinite gradient: '+name)
        category='expert' if '.lm_expert.' in name else name.split('.')[1]
        group_grad[category]=group_grad.get(category,0.)+float(param.grad.detach().float().square().sum())
    if any(v<=0 for v in group_grad.values()):raise RuntimeError('Zero trainable-group gradient')
    norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],10.)
    if not torch.isfinite(norm) or norm<=0:raise FloatingPointError('Invalid gradient norm')
    lr=optimizer.param_groups[0]['lr']
    optimizer.step();scheduler.step()
    for name,p in model.named_parameters():
        if p.requires_grad and not torch.isfinite(p).all():raise FloatingPointError('Nonfinite updated weight: '+name)
    return {'loss':float(loss.detach()),'grad_norm_before_clip':float(norm),'group_gradient_norms':{k:math.sqrt(v) for k,v in group_grad.items()},
            'lr':lr,'data_index':int(index),'valid_actions':int((~batch['action_is_pad']).sum()),
            'padded_actions':int(batch['action_is_pad'].sum()),'action_dimensions_in_loss':2}


def qualify_actual_restore(model,provider,store,indices,base_state,budget):
    """Three real engineering updates: u1,u2 then restoreu1 and repeatu2."""
    import torch
    start=time.monotonic();initial_rng=rng_state();opt,sched=optimizer_for(model);sampler=ExactSampler(indices)
    for i in range(2):
        budget.reserve('qualification_updates',3,f'continuous_{i+1}')
        row=actual_training_step(model,opt,sched,provider,sampler.peek());sampler.commit();budget.commit()
        if i==0:
            payload=store.payload(model,opt,sched,sampler,1,copy.deepcopy(budget.s))
            receipt=store.save(payload,'qualification.pt');del payload
    continuous={'trainable':recursive_hash(trainable_state(model)),'optimizer':recursive_hash(opt.state_dict()),
                'scheduler':recursive_hash(sched.state_dict()),'sampler':sampler.state_dict(),'loss':row['loss']}
    payload=store.load(receipt);store.restore(payload,model,opt,sched,sampler);del payload
    budget.reserve('qualification_updates',3,'restored_u2')
    resumed_row=actual_training_step(model,opt,sched,provider,sampler.peek());sampler.commit();budget.commit()
    resumed={'trainable':recursive_hash(trainable_state(model)),'optimizer':recursive_hash(opt.state_dict()),
             'scheduler':recursive_hash(sched.state_dict()),'sampler':sampler.state_dict(),'loss':resumed_row['loss']}
    if continuous!=resumed:raise RuntimeError('Actual optimizer/RNG/sampler restore mismatch')
    if frozen_manifest(model)!=store.frozen:raise RuntimeError('Frozen VLM changed during qualification')
    atomic(REPORT/'ACTUAL_RESTORE_QUALIFICATION.json',{'pass':True,'optimizer_calls':3,'continuous':continuous,'resumed':resumed,
           'checkpoint':receipt,'elapsed_s':time.monotonic()-start,'not_scientific_training':True,
           'retirement':'temporary qualification recovery archive removed only after equality receipt committed'})
    apply_trainable(model,base_state);restore_rng(initial_rng)
    del opt,sched;model.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
    # This is this function's disposable test archive, never an old run.
    (store.root/'qualification.pt').unlink();(store.root/'qualification.json').unlink()
    if time.monotonic()-start>120:raise TimeoutError('Actual restore qualification time cap120s')


class Pilot:
    def __init__(self,contract,state):
        import torch
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.policies.factory import make_pre_post_processors
        self.c=contract;self.b=Budget(contract,state);self.torch=torch;self.env=None
        self.b.tick(force=True)
        seeded(18102030)
        self.model,self.initial_loading=c.load_pretrained('cpu')
        self.model.to('cuda');self.model.config.device='cuda'
        self.config=self.model.config;c.validate_policy_features(self.config)
        stats=read(PARENT/'TRAIN_ONLY_STATS.json')['stats']
        self.pre,self.post=make_pre_post_processors(self.config,dataset_stats=stats)
        delta={**{k:[0.] for k in self.config.input_features},'action':[i/10 for i in range(16)]}
        self.dataset=LeRobotDataset('local/so100-pusht',root=c.DATA,delta_timestamps=delta,video_backend='pyav')
        self.indices=read(PLAN/'BATCH_PLAN.json')['indices'];self.sampler=ExactSampler(self.indices)
        self.base=trainable_state(self.model);frozen=frozen_manifest(self.model)
        self.store=CompactStore(RUN/'checkpoints',contract['contract_digest'],contract['base_binding'],frozen)
        self.optimizer,self.scheduler=optimizer_for(self.model)
        if not (RUN/'INITIALIZATION.json').exists():
            atomic(RUN/'INITIALIZATION.json',{'frozen_manifest':frozen,'base_binding':contract['base_binding'],
                   'trainable_hash':recursive_hash(self.base),'trainable_bytes':sum(v.numel()*v.element_size() for v in self.base.values()),
                   'loaded_parameters':self.initial_loading['matched_tensors'],'qualification':c.file_sha(c.ROOT/'reports/smolvla_c_stage_20261018/CONFIG_QUALIFICATION.json')})
            self.config.save_pretrained(RUN/'processors');self.pre.save_pretrained(RUN/'processors');self.post.save_pretrained(RUN/'processors')
        else:
            saved=read(RUN/'INITIALIZATION.json')
            if frozen!=saved['frozen_manifest'] or recursive_hash(self.base)!=saved['trainable_hash']:raise RuntimeError('Base reconstruction mismatch')

    def provider(self,index):
        batch=self.torch.utils.data.default_collate([self.dataset[int(index)]])
        return self.pre(c.canonical_batch(batch))

    def head(self,step):
        path=self.store.root/f'head_{step}.json'
        if path.exists():return read(path)
        payload=self.store.payload(self.model,None,None,self.sampler,step,copy.deepcopy(self.b.s))
        result=self.store.save(payload,f'head_{step}.pt');del payload
        atomic(path,result);return result

    def recovery(self):
        if self.b.s['pending']:raise RuntimeError('Cannot save clean recovery with pending work')
        self.b.tick(allow_stop=False)
        payload=self.store.payload(self.model,self.optimizer,self.scheduler,self.sampler,self.b.s['step'],copy.deepcopy(self.b.s))
        result=self.store.recovery(payload,self.b.s['recovery_generation']);del payload
        self.b.s['recovery_generation']+=1;self.b.tick(allow_stop=False);return result

    def validate(self,step):
        output=RUN/f'VALIDATION_{step}.json'
        if output.exists():return read(output)
        self.b.stage='validation';prior=rng_state();rows=[];self.model.eval();self.b.defer_stop=True
        try:
            for i,index in enumerate(read(PARENT/'VALIDATION_ANCHORS.json')['indices']):
                self.b.reserve('validation_forwards',252,f'{step}:{index}');seeded(18102031+i)
                with self.torch.inference_mode(),self.torch.autocast('cuda',dtype=self.torch.bfloat16):loss,_=self.model.forward(self.provider(index))
                if not self.torch.isfinite(loss):raise FloatingPointError('Nonfinite validation')
                rows.append({'index':index,'loss':float(loss)});self.b.commit()
        finally:restore_rng(prior);self.b.defer_stop=False
        result={'step':step,'rows':rows,'mean_loss':sum(x['loss'] for x in rows)/len(rows)};atomic(output,result);self.b.tick();return result

    def native_state(self):
        import numpy as np
        import mujoco
        kind=mujoco.mjtState.mjSTATE_INTEGRATION
        data=np.empty(mujoco.mj_stateSize(self.env.model,kind))
        mujoco.mj_getState(self.env.model,self.env.data,data,kind)
        return data

    def episode(self,step,seed):
        import numpy as np
        import mujoco
        from PIL import Image
        sys.path.insert(0,str(c.SOURCE/'work/pushT-so100/src'))
        from env_gym_ee import PushT
        from helper import check_xy_pose_match
        if self.env is None:self.env=PushT(c.XML,max_steps=1000)
        folder=RUN/'evaluation'/str(step);folder.mkdir(parents=True,exist_ok=True)
        result_path=folder/f'{seed}.json'
        if result_path.exists():return read(result_path)
        self.b.reserve('episode_resets',36,f'{step}:{seed}')
        self.b.defer_stop=True
        obs,_=self.env.reset(seed=seed);self.model.eval();self.model.reset();seeded(18102032+seed)
        initial=self.native_state();initial_hash=hashlib.sha256(initial.tobytes()).hexdigest()
        init_file=RUN/'initial_states'/f'{seed}.npy';init_file.parent.mkdir(parents=True,exist_ok=True)
        if init_file.exists():
            if not np.array_equal(np.load(init_file,allow_pickle=False),initial):raise RuntimeError('Paired initial state differs')
        else:np.save(init_file,initial,allow_pickle=False)
        initial_success,dxy,dyaw=check_xy_pose_match(self.env.model,self.env.data,'T_sign_anchor','T_block_anchor',pos_tol=.015,yaw_tol_deg=5.)
        block=self.env.model.body('T_block').id;origin=self.env.data.xpos[block].copy()
        self.b.commit();records=[];states=[initial];chunks=[];camera_rows=[];rejected=None;terminated=False;truncated=False
        proposed=0;legal=0;ood=0;rawstats=read(PARENT/'TRAIN_ONLY_STATS.json')['stats']['action']
        original_chunk=self.model._get_action_chunk
        def observed_chunk(batch,noise=None):
            # The outer action call has already reserved its query before
            # selecting; native select_action/queue are otherwise unchanged.
            result=original_chunk(batch,noise)
            chunks.append(result.detach().float().cpu().numpy().copy())
            return result
        self.model._get_action_chunk=observed_chunk
        try:
            for t in range(1000 if not initial_success else 0):
                self.b.s['case_key']=f'{step}:{seed}';self.b.s['episode_step']=t
                self.b.tick()
                camera_row={}
                for key,short in zip(c.IMAGE_KEYS,('cam_top','cam_side')):
                    image=obs[short]
                    if image.shape!=(224,224,3) or image.max()==image.min():raise RuntimeError('Invalid/black live camera')
                    camera_row[key]={'sha256':hashlib.sha256(image.tobytes()).hexdigest(),'mean':float(image.mean()),'std':float(image.std())}
                    if t<3 or t%100==0:
                        image_file=folder/f'{seed}_{t:04}_{short}.png';Image.fromarray(image).save(image_file)
                        camera_row[key]['saved']=image_file.relative_to(RUN).as_posix()
                camera_rows.append(camera_row)
                inputs=c.inference_batch(obs,self.pre,c.metadata().features,device='cuda')
                queried=len(self.model._queues['action'])==0
                if queried:self.b.reserve('chunk_queries',6012,f'{step}:{seed}:{t}')
                with self.torch.inference_mode():
                    normalized=self.model.select_action(inputs)
                    physical=self.post(normalized)
                if queried:self.b.commit()
                a=physical[0].detach().cpu().numpy();n=normalized[0].detach().cpu().numpy();proposed+=1
                row={'t':t,'chunk_id':len(chunks)-1,'chunk_lane':t%6,'normalized':n.tolist(),'physical':a.tolist(),
                     'time_before':float(self.env.data.time),'mocap_before':self.env.data.mocap_pos[self.env.mocap_id].tolist()}
                finite=normalized.shape==physical.shape==(1,2) and np.isfinite(a).all() and np.isfinite(n).all()
                if not finite:raise FloatingPointError('Nonfinite/shape-invalid policy output')
                if np.any(a < -1) or np.any(a > 1):rejected=row;break
                legal+=1;ood+=int(np.any(a<np.array(rawstats['min'])) or np.any(a>np.array(rawstats['max'])))
                self.b.reserve('controls',36000,f'{step}:{seed}:{t}')
                obs,reward,terminated,truncated,info=self.env.step(a)
                after=self.env.data.mocap_pos[self.env.mocap_id].copy()
                if not np.allclose(after[:2],a,rtol=0,atol=2e-8) or after[2]!=row['mocap_before'][2]:raise RuntimeError('Physical action write mismatch')
                if abs(float(self.env.data.time)-row['time_before']-.1)>1e-8:raise RuntimeError('Control cadence mismatch')
                state=self.native_state()
                if not np.isfinite(state).all():raise FloatingPointError('Nonfinite MuJoCo state')
                states.append(state)
                row.update(time_after=float(self.env.data.time),mocap_after=after.tolist(),block_xyz=self.env.data.xpos[block].tolist(),
                           dxy=float(info['dxy']),dyaw=float(info['dyaw']),success=bool(info['success']),reward=float(reward))
                records.append(row);dxy,dyaw=info['dxy'],info['dyaw'];self.b.commit()
                if terminated or truncated:break
        finally:self.model._get_action_chunk=original_chunk;self.b.defer_stop=False
        for short in ('cam_top','cam_side'):Image.fromarray(obs[short]).save(folder/f'{seed}_final_{short}.png')
        result={'step':step,'seed':seed,'initial_state_sha256':initial_hash,'initial_success':bool(initial_success),
                'valid_for_primary':not bool(initial_success),'success':bool(terminated) if not initial_success else True,
                'controls':len(records),'proposals':proposed,'legal':legal,'ood':ood,'rejected':rejected,
                'final_distance_m':float(dxy),'final_yaw_deg':float(dyaw),'block_net_displacement_m':float(np.linalg.norm(self.env.data.xpos[block]-origin)),
                'termination':'invalid_action' if rejected else 'success' if terminated else 'initial_success_invalid' if initial_success else 'timeout',
                'queries':len(chunks),'contract_digest':self.c['contract_digest']}
        trace=folder/f'{seed}.npz'
        np.savez_compressed(trace,native_states=np.asarray(states),predicted_chunks=np.asarray(chunks),
                            physical_actions=np.asarray([r['physical'] for r in records]),
                            normalized_actions=np.asarray([r['normalized'] for r in records]))
        atomic(folder/f'{seed}_TRACE.json',{'actions':records,'cameras':camera_rows,'trace_sha256':sha(trace)})
        atomic(result_path,result)
        self.b.s['used']['episodes_committed']+=1;self.b.tick()
        print(f'[eval] endpoint={step} root={seed} success={int(result["success"])} controls={len(records)} end={result["termination"]} dxy={float(dxy):.4f}',flush=True)
        return result

    def evaluate(self,step):
        self.b.stage='evaluation';prior=rng_state()
        try:rows=[self.episode(step,seed) for seed in self.c['roots']]
        finally:restore_rng(prior)
        result={'step':step,'registered':12,'valid_n':sum(r['valid_for_primary'] for r in rows),
                'success':sum(r['success'] for r in rows if r['valid_for_primary']),'rows':rows,
                'legal_rate':sum(r['legal'] for r in rows)/max(1,sum(r['proposals'] for r in rows))}
        atomic(RUN/f'EVALUATION_{step}.json',result);return result

    def train_to(self,target):
        self.b.stage='training';self.model.train()
        while self.b.s['step']<target:
            step=self.b.s['step'];index=self.sampler.peek();self.b.reserve('optimizer_updates',1000,str(step+1))
            row=actual_training_step(self.model,self.optimizer,self.scheduler,self.provider,index)
            self.sampler.commit();self.b.s['step']+=1;row['step']=self.b.s['step'];row['contract_digest']=self.c['contract_digest']
            jsonl(RUN/'TRAINING.jsonl',row);self.b.commit()
            if self.b.s['step']%25==0:self.recovery();print(f'[train] {self.b.s["step"]}/1000 loss={row["loss"]:.6g}',flush=True)
        if frozen_manifest(self.model)!=self.store.frozen:raise RuntimeError('Frozen VLM changed')

    def promotion(self,base,candidate):
        pairs=[(a,b) for a,b in zip(base['rows'],candidate['rows']) if a['valid_for_primary'] and b['valid_for_primary']]
        net=sum(int(b['success'])-int(a['success']) for a,b in pairs)
        improved=sum(a['final_distance_m']-b['final_distance_m']>=.010 for a,b in pairs)
        moved=sum(b['block_net_displacement_m']>=.010 for a,b in pairs)
        promote=candidate['legal_rate']>=.95 and (net>=2 or (len(pairs)==12 and improved>=8 and moved>=4))
        return {'promote':promote,'net_success_gain':net,'paired_valid':len(pairs),'distance_improved_10mm':improved,
                'block_moved_10mm':moved,'legal_rate':candidate['legal_rate'],'screen_only_not_significance':True}

    def execute(self,resume=False):
        s=self.b.s
        if resume:
            receipt=read(self.store.root/'LATEST.json');payload=self.store.load(receipt)
            step,saved=self.store.restore(payload,self.model,self.optimizer,self.scheduler,self.sampler);del payload
            # Resume only cleanpause, and never lose counted wall/attempt costs.
            saved['spent_s']=s['spent_s'];saved['status']='RUNNING';saved['session_open']=True;saved['pending']=None
            self.b.s=saved;s=saved;s['step']=step
        else:
            qualification=read(REPORT/'ACTUAL_RESTORE_QUALIFICATION.json')
            if not qualification['pass'] or qualification['fresh_process_equivalence'] is not True or qualification['optimizer_calls']!=3:
                raise RuntimeError('Fresh-process real compact recovery qualification absent')
            s['used']['qualification_updates']=3
            seeded(18102030);self.head(0);self.recovery()
        if s['phase']=='base':
            self.validate(0);self.evaluate(0);s['phase']='train250';self.recovery()
        if s['phase']=='train250':
            self.train_to(250);self.head(250);s['phase']='eval250';self.recovery()
            self.store.save(self.store.payload(self.model,self.optimizer,self.scheduler,self.sampler,250,copy.deepcopy(s)),'milestone_250_full.pt')
        if s['phase']=='eval250':
            self.validate(250);candidate=self.evaluate(250);base=read(RUN/'EVALUATION_0.json')
            decision=self.promotion(base,candidate);atomic(RUN/'PROMOTION_250.json',decision)
            s['phase']='train1000' if decision['promote'] else 'closed250';self.recovery()
        if s['phase']=='train1000':
            self.train_to(500);self.head(500);self.validate(500);atomic(RUN/'MIDPOINT_500.json',{'step':500,'latest':read(self.store.root/'LATEST.json'),'retention':'named compact head and rolling full recovery'})
            self.train_to(1000);self.head(1000);s['phase']='eval1000';self.recovery()
        if s['phase']=='eval1000':
            self.validate(1000);self.evaluate(1000);s['phase']='closed1000';self.recovery()
        decision=read(RUN/'PROMOTION_250.json')
        return {'status':'COMPLETE','contract_digest':self.c['contract_digest'],'step':s['step'],
                'disposition':'PILOT_STOPPED_AT_250_NO_QUALIFIED_BEHAVIOR_GAIN' if s['phase']=='closed250' else 'PILOT_1000_COMPLETE',
                'promotion250':decision,'used':s['used'],'spent_s':s['spent_s'],
                'initializations':'full pinnedBase+trainonlyprocessors; no randomcontrolarm','performance_claim':'developmentonly; not independent pretrainingcausality or publicationbenchmark'}


def admission(contract):
    import psutil
    free=psutil.disk_usage(str(c.ROOT)).free;available=psutil.virtual_memory().available
    raw=__import__('subprocess').check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
    gpu,util=map(int,raw.split(','))
    if free<contract['caps']['output_bytes']+contract['caps']['free_floor_bytes']:raise RuntimeError('Insufficient reserved disk')
    if available<contract['caps']['host_available_min_bytes'] or gpu<6000:raise RuntimeError('Insufficient RAM/VRAM')
    return {'free_disk':free,'available_ram':available,'gpu_free_MiB':gpu,'gpu_util_percent':util}


def run(resume=False):
    bootstrap()
    import psutil
    import torch
    from spatial.runtime import ProjectLock
    contract=read(PLAN/'CONTRACT.json');state=read(RUN/'BUDGET.json')
    if state['status']!=('PAUSED' if resume else 'PREPARED') or state['pending'] or state['session_open']:raise RuntimeError('Run is not clean prepared/paused')
    c.require_qualification()
    from .control_support import verify_seal
    verify_seal(PLAN)
    if resume and (RUN/'STOP').exists():(RUN/'STOP').rename(RUN/f'STOP_consumed_{time.time_ns()}.json')
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
    REPORT.mkdir(parents=True,exist_ok=True)
    pilot=None
    with ProjectLock(RUN):
        resource=admission(contract);atomic(REPORT/f'ADMISSION_{time.time_ns()}.json',resource)
        token={'pid':os.getpid(),'created':psutil.Process().create_time(),'run':str(RUN),'contract_digest':contract['contract_digest']}
        atomic(RUN/'owner.json',token);state.update(status='RUNNING',session_open=True);atomic(RUN/'BUDGET.json',state)
        try:
            pilot=Pilot(contract,state);result=pilot.execute(resume)
            pilot.b.tick(force=True,allow_stop=False);state=pilot.b.s;state.update(status='COMPLETE',session_open=False,pending=None)
            result.update(peak_rss_bytes=psutil.Process().memory_info().peak_wset,gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved())
            atomic(RUN/'RESULT.json',result);atomic(REPORT/'RESULT.json',result)
        except CleanPause as exc:
            if pilot is not None and pilot.b.s['pending'] is None:
                pilot.recovery();state=pilot.b.s;state.update(status='PAUSED',session_open=False,reason=str(exc))
            else:
                state.update(status='FAILED',session_open=False,reason='STOP during an uncommitted atomic work unit; pendingUNKNOWN preserved')
        except BaseException as exc:
            if pilot:state=pilot.b.s
            state.update(status='FAILED',session_open=False,reason=repr(exc),traceback=traceback.format_exc())
            atomic(RUN/f'FAILURE_{time.time_ns()}.json',state)
            traceback.print_exc()
        finally:
            if pilot and pilot.env is not None:pilot.env.close()
            atomic(RUN/'BUDGET.json',state)
            atomic(RUN/'PIPELINE_STATE.json',{'status':state['status'],'stage':state.get('stage'),'contract_digest':contract['contract_digest'],
                    'step':state['step'],'used':state['used'],'pending':state['pending'],'session_open':False})
            if (RUN/'owner.json').exists() and read(RUN/'owner.json')==token:(RUN/'owner.json').unlink()
    print(json.dumps({'status':state['status'],'step':state['step'],'used':state['used'],'reason':state.get('reason')},indent=2),flush=True)
    if state['status']=='FAILED':raise SystemExit(1)


def qualify_process(part):
    """Two fresh processes perform3real updates with a shared u1 snapshot."""
    global RUN
    bootstrap()
    import psutil
    import torch
    from spatial.runtime import ProjectLock
    contract=read(PLAN/'CONTRACT.json')
    RUN=RUN/'qualification';RUN.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    state={'status':'RUNNING','session_open':True,'step':0,'pending':None,'phase':'qualification','recovery_generation':0,'spent_s':{},
           'used':{'qualification_updates':0,'episodes_committed':0}}
    if part=='second':state['used']['qualification_updates']=2
    with ProjectLock(RUN):
        resource=admission(contract);pilot=Pilot(contract,state);pilot.b.stage='qualification';pilot.b.defer_stop=True
        seeded(18102033)
        optimizer,scheduler=optimizer_for(pilot.model);sampler=ExactSampler(pilot.indices)
        if part=='first':
            pilot.b.reserve('qualification_updates',3,'continuous_u1')
            first=actual_training_step(pilot.model,optimizer,scheduler,pilot.provider,sampler.peek());sampler.commit();pilot.b.commit()
            receipt=pilot.store.save(pilot.store.payload(pilot.model,optimizer,scheduler,sampler,1,copy.deepcopy(pilot.b.s)),'qualification_u1.pt')
            pilot.b.reserve('qualification_updates',3,'continuous_u2')
            row=actual_training_step(pilot.model,optimizer,scheduler,pilot.provider,sampler.peek());sampler.commit();pilot.b.commit()
        else:
            receipt=read(pilot.store.root/'qualification_u1.json');payload=pilot.store.load(receipt)
            pilot.store.restore(payload,pilot.model,optimizer,scheduler,sampler);del payload
            pilot.b.reserve('qualification_updates',3,'fresh_process_restored_u2')
            row=actual_training_step(pilot.model,optimizer,scheduler,pilot.provider,sampler.peek());sampler.commit();pilot.b.commit()
        evidence={'trainable_sha256':recursive_hash(trainable_state(pilot.model)),
                  'optimizer_sha256':recursive_hash(optimizer.state_dict()),'scheduler_sha256':recursive_hash(scheduler.state_dict()),
                  'sampler_sha256':recursive_hash(sampler.state_dict()),'rng_sha256':recursive_hash(rng_state()),'last_update':row,
                  'frozen_unchanged':frozen_manifest(pilot.model)==pilot.store.frozen}
        if not evidence['frozen_unchanged']:raise RuntimeError('Frozen Base drift in qualification')
        record={'part':part,'pid':os.getpid(),'created':psutil.Process().create_time(),'evidence':evidence,'resource':resource,
                'optimizer_calls_in_process':2 if part=='first' else 1,'elapsed_s':time.monotonic()-started,
                'peak_rss_bytes':psutil.Process().memory_info().peak_wset,'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated()}
        if time.monotonic()-started>120:raise TimeoutError('Qualification process120s cap')
        atomic(REPORT/f'QUALIFICATION_{part}.json',record)
        if part=='second':
            first=read(REPORT/'QUALIFICATION_first.json')
            if first['pid']==record['pid'] or first['evidence']!=evidence:raise RuntimeError('Fresh-process restoration is not exactly equal')
            atomic(REPORT/'ACTUAL_RESTORE_QUALIFICATION.json',{'pass':True,'fresh_process_equivalence':True,'optimizer_calls':3,
                   'first':first,'second':record,'contract_digest':contract['contract_digest']})
            # Retire only this run's now-unneeded engineering binary, after
            # committing its manifest/hash/equality records. Never touch oldruns.
            (pilot.store.root/'qualification_u1.pt').unlink()
        print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['run','resume','qualify-first','qualify-second']);args=parser.parse_args()
    if args.action.startswith('qualify-'):qualify_process(args.action.split('-')[1])
    else:run(args.action=='resume')
