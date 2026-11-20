"""Native four-action second-task calibration and single-factor transfer."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import hashlib
import random
import sys
import numpy as np
from research.skill_recovery import common
from research.p1_closeout.runtime import Budget,Paused,bind,progress
from research.p1_closeout.training import save_checkpoint,load_checkpoint
from research.p1_closeout.long_term import perturbations
from research.fte_followup.recovery_validation import paired_effect
from .config import ROOT,RUNS,evidence,bind_upstream,normalized_weights


def native_modules(cfg):
    # A private namespace loads the preserved source snapshot, never the active lab package.
    src=Path(cfg['cube_snapshot'])/'src/manipulation_lab'
    stamp=hashlib.sha256(str(src.resolve()).encode()+b''.join(common.sha256_file(src/n).encode() for n in ('env.py','expert.py','specs.py'))).hexdigest()
    name='followup_cube_native_'+stamp[:12]
    spec=importlib.util.spec_from_file_location(name,src/'__init__.py',submodule_search_locations=[str(src)])
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return importlib.import_module(name+'.env'),importlib.import_module(name+'.expert'),importlib.import_module(name+'.specs')


def frame(env,observation,previous):
    return {'cam_top':np.asarray(observation['observation.images.cam_top']).copy(),
            'cam_side':np.asarray(observation['observation.images.cam_side']).copy(),
            'state':np.asarray(observation['observation.state']).copy(),'control_target':env.target.copy(),
            'previous_action':np.asarray(previous).copy(),
            'goal':np.r_[env.model.body_pos[env.goal_body,:2],env.spec.cube_half_size].copy()}


def episode(env,server,seed,budget,run,label,*,expert=False,record_rgb=False,structure='baseline',spec=None):
    observation=env.reset(seed);previous=np.array([0.,0.,0.,-1.]);history=[frame(env,observation,previous)] if env.render_enabled else []
    actions=[];states=[];phases=[];noise=[];rgb_top=[];rgb_side=[];vectors=[];queue=[];termination='timeout';noise_block=None
    rng=np.random.default_rng(seed)
    import hashlib
    physical={name:np.asarray(getattr(env.data,name)).copy() for name in ('qpos','qvel','act','ctrl')}
    physical['goal']=env.model.body_pos[env.goal_body].copy();physical['control_target']=env.target.copy()
    initial_hash=hashlib.sha256(b''.join(name.encode()+np.ascontiguousarray(value).tobytes() for name,value in sorted(physical.items()))).hexdigest()
    while env.step_count<env.spec.max_steps and not env.tracker.success:
        budget.tick()
        if expert:
            raw=server.action(env.truth(),env.target)
            command=raw.copy()
            if env.step_count%6==0:noise_block=perturbations(structure,rng,0. if structure=='baseline' else spec['perturb_rms_m'],lanes=6,dimensions=3)
            eps=noise_block[env.step_count%6]
            command[:3]=np.clip(command[:3]+eps/env.spec.max_delta,-1,1)
            pending_noise=(command[:3]-raw[:3])*env.spec.max_delta
        else:
            if not queue:
                window=history[-2:]
                while len(window)<2:window.insert(0,window[0])
                chunk=np.asarray(server.chunk(window))
                if chunk.shape!=(6,4) or not np.isfinite(chunk).all():raise ValueError('nonfinite or wrong native policy output')
                queue=list(np.clip(chunk,-1,1))
            command=np.asarray(queue.pop(0))
        if record_rgb:
            current=history[-1];rgb_top.append(current['cam_top']);rgb_side.append(current['cam_side']);vectors.append(vector(current))
        states.append(np.r_[env.truth().object_pose[:3],env.truth().ee_pose[:3]])
        phases.append(server.phase if expert else ('lifted' if env.tracker.lifted else 'before_lift'))
        try:observation,_,_,_,_=env.step(command)
        except ValueError as exc:
            termination='invalid_action:'+str(exc);break  # Native workspace/IK rejection is this policy's failure.
        actions.append(command);previous=command
        if expert:noise.append(pending_noise)
        if env.render_enabled:history.append(frame(env,observation,previous))
        progress(run,label,seed=seed,episode_step=env.step_count)
    if env.tracker.success:termination='success'
    row={'reset_seed':seed,'valid':True,'success':bool(env.tracker.success),'steps':len(actions),
         'lifted':bool(env.tracker.lifted),'stage':'complete' if env.tracker.success else 'after_lift' if env.tracker.lifted else 'before_lift',
         'termination':termination,'saturation_count':int(sum(np.any(np.abs(a)>=1) for a in actions)),
         'initial_state_sha256':initial_hash}
    arrays={'action':np.asarray(actions,dtype='float32').reshape(-1,4),
            'object_ee_xyz':np.asarray(states,dtype='float32').reshape(-1,6),'phase':np.asarray(phases,dtype='U32')}
    if noise:
        arrays['actual_noise_xyz']=np.asarray(noise);row['actual_vector_rms_mm']=float(np.sqrt(np.square(noise).sum(-1).mean())*1000)
    if record_rgb and row['success']:
        current=history[-1];rgb_top.append(current['cam_top']);rgb_side.append(current['cam_side']);vectors.append(vector(current))
        arrays.update(cam_top=np.asarray(rgb_top),cam_side=np.asarray(rgb_side),state_vector=np.asarray(vectors,dtype='float32'))
        if len(arrays['state_vector'])!=len(actions)+1:raise ValueError('native observation/action alignment mismatch')
    return row,arrays


def vector(observation):
    return np.r_[observation['state'],observation['control_target'],observation['previous_action'],observation['goal']].astype('float32')


def collect(cfg,run):
    run=Path(run);s=cfg['suite']['g4'];envmod,expmod,specmod=native_modules(cfg)
    env=envmod.CubeEnv(specmod.TaskSpec(),render=True);budget=Budget(run,s['collect_cap_hours']);qualified=[];attempts=[]
    try:
        bind(run,cfg,extra={'cube_task':env.spec.to_dict(),'attempt_base':s['data_base']})
        for index in range(s['attempts_max']):
            seed=s['data_base']+index;key=str(seed);saved=common.episode_unit(run,'collection',key)
            if saved:row,arrays=saved
            else:
                budget.tick();expert=expmod.ScriptedExpert(env.spec)
                row,arrays=episode(env,expert,seed,budget,run,'G4 collect',expert=True,record_rgb=True,structure='baseline',spec=s)
                common.episode_unit(run,'collection',key,row=row,arrays=arrays)
            attempts.append(row)
            if row['success'] and row['steps']>=6:qualified.append(seed)
            progress(run,'G4 expert data',attempts_done=len(attempts),qualified=len(qualified),qualified_planned=s['qualified_episodes'])
            if len(qualified)==s['qualified_episodes']:break
        ready=len(qualified)==s['qualified_episodes'];validation=qualified[::7][:4]
        result={'status':'COMPLETE' if ready else 'BASELINE_NOT_QUALIFIED','attempts':attempts,'qualified':qualified,
            'train':[seed for seed in qualified if seed not in validation],'validation':validation,
            'data_source':'simulation_expert','task_spec':env.spec.to_dict(),'contract_digest':cfg['digest']}
        common.write_json(run/'RESULT.json',result);return result
    except Paused:return None
    finally:env.close()


def encoder(cfg,device='cuda'):
    import torch
    from torchvision.models import resnet18
    torch.set_num_threads(4)
    net=resnet18(weights=None);net.load_state_dict(torch.load(cfg['backbone_path'],map_location='cpu',weights_only=True));net.fc=torch.nn.Identity()
    net.eval().to(device)
    for p in net.parameters():p.requires_grad_(False)
    return net


def image_features(net,images,device):
    import torch
    import torch.nn.functional as F
    tensor=torch.as_tensor(np.asarray(images),device=device).permute(0,3,1,2).float()/255.
    tensor=F.interpolate(tensor,size=(224,224),mode='bilinear',align_corners=False)
    tensor=(tensor-tensor.new_tensor([.485,.456,.406])[None,:,None,None])/tensor.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.inference_mode():return net(tensor).detach().cpu().numpy()


def cache(cfg,root_run,run):
    import torch
    root_run=Path(root_run);run=Path(run);manifest=common.read_json(root_run/'data/RESULT.json')
    if manifest['status']!='COMPLETE':raise ValueError('not enough qualified native expert data')
    bind_upstream(run,[root_run/'data/RESULT.json']);budget=Budget(run,cfg['suite']['g4']['cache_cap_hours'])
    net=encoder(cfg);blocks={};vectors=[]
    try:
        for seed in manifest['qualified']:
            saved=common.episode_unit(root_run/'data','collection',str(seed));row,a=saved
            out=run/f'episode_{seed}.npz'
            if out.exists():
                receipt=common.read_json(run/f'episode_{seed}.json')
                if common.sha256_file(out)!=receipt['sha256']:raise ValueError('native feature-cache drift')
            else:
                z=[]
                for start in range(0,len(a['state_vector']),16):
                    budget.tick();f=[]
                    for camera in ('cam_top','cam_side'):f.append(image_features(net,a[camera][start:start+16],'cuda'))
                    z.append(np.concatenate(f,-1));progress(run,'G4 feature cache',seed=seed,frames_done=start)
                common.atomic_npz(out,features=np.concatenate(z),vectors=a['state_vector'],actions=a['action'])
                common.write_json(run/f'episode_{seed}.json',{'sha256':common.sha256_file(out),'seed':seed,'steps':row['steps']})
            with np.load(out,allow_pickle=False) as blob:
                if seed in manifest['train']:vectors.append(blob['vectors'][:-1])
            blocks[str(seed)]={'file':str(out),'sha256':common.sha256_file(out),'split':'train' if seed in manifest['train'] else 'validation'}
        value=np.concatenate(vectors);result={'status':'COMPLETE','episodes':blocks,'state_mean':value.mean(0).tolist(),
             'state_std':np.maximum(value.std(0),1e-6).tolist(),'horizon':6,'input_dim':2080,
             'task_spec':manifest['task_spec'],'contract_digest':cfg['digest']}
        common.write_json(run/'RESULT.json',result);return result
    except Paused:return None
    finally:net.cpu();torch.cuda.empty_cache()


def pools(root_run):
    root_run=Path(root_run);cache_doc=common.read_json(root_run/'cache/RESULT.json');parts={'train':[],'validation':[]}
    for seed,item in cache_doc['episodes'].items():
        if common.sha256_file(item['file'])!=item['sha256']:raise ValueError('native cached input drift')
        with np.load(item['file'],allow_pickle=False) as a:
            for anchor in range(0,len(a['actions'])-5,6):
                indices=[max(0,anchor-1),anchor]
                state=(a['vectors'][indices]-cache_doc['state_mean'])/cache_doc['state_std']
                z=np.concatenate([a['features'][indices].reshape(-1),state.reshape(-1)])
                parts[item['split']].append((z.astype('float32'),a['actions'][anchor:anchor+6]))
    return {name:(np.stack([p[0] for p in value]),np.stack([p[1] for p in value])) for name,value in parts.items()},cache_doc


def head():
    import torch
    return torch.nn.Sequential(torch.nn.Linear(2080,256),torch.nn.LayerNorm(256),torch.nn.GELU(),
        torch.nn.Linear(256,256),torch.nn.LayerNorm(256),torch.nn.GELU(),torch.nn.Linear(256,24))


def train(cfg,root_run,run,seed,weights=(1.,1.,1.,1.),*,device='cuda',limit=None):
    import torch
    run=Path(run);spec=cfg['suite']['g4'];data,cache_doc=pools(root_run);budget=Budget(run,spec['train_cap_hours'])
    identity=bind(run,cfg,extra={'seed':seed,'weights':list(weights),'cache_sha':common.sha256_file(Path(root_run)/'cache/RESULT.json')})
    torch.set_num_threads(4);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    net=head().to(device);opt=torch.optim.AdamW(net.parameters(),lr=spec['head_lr'],weight_decay=0.);rng=np.random.default_rng(seed);step=0
    pointer=run/'CHECKPOINT.json';stub=SimpleNamespace(state_min=np.asarray(cache_doc['state_mean']),state_span=np.asarray(cache_doc['state_std']))
    if pointer.exists():
        saved=load_checkpoint(pointer)
        if saved['identity']!=identity:raise ValueError('native training checkpoint identity drift')
        net.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);step=saved['step']
        random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng']);torch.set_rng_state(saved['torch_rng'])
        if saved['cuda_rng']:torch.cuda.set_rng_state_all(saved['cuda_rng'])
        rng.bit_generator.state=saved['sampler_rng']
    z,y=data['train'];z=torch.as_tensor(z,device=device);y=torch.as_tensor(y,device=device);updates=spec['updates'] if limit is None else limit
    try:
        while step<updates:
            budget.tick();ids=rng.integers(len(z),size=spec['effective_batch']);opt.zero_grad(set_to_none=True)
            total=0.;micro=spec['microbatch'];accum=spec['effective_batch']//micro
            for start in range(0,len(ids),micro):
                selected=ids[start:start+micro];prediction=net(z[selected]).reshape(-1,6,4)
                values=torch.nn.functional.smooth_l1_loss(prediction,y[selected],beta=spec['beta'],reduction='none')
                loss=(values*values.new_tensor(weights)).mean()/accum
                if not torch.isfinite(loss):raise ValueError('native objective nonfinite')
                loss.backward();total+=loss.item()
            opt.step();step+=1
            if step%100==0 or step==updates:save_checkpoint(run,net,opt,step,rng,stub,identity)
            progress(run,'G4 native policy training',updates=step,updates_planned=updates,loss=total)
        net.eval();error=[]
        with torch.inference_mode():
            vx,vy=data['validation']
            for start in range(0,len(vx),64):
                budget.tick();prediction=net(torch.as_tensor(vx[start:start+64],device=device)).reshape(-1,6,4).cpu().numpy()
                error.append(np.abs(prediction-vy[start:start+64]))
        mae=np.concatenate(error).mean((0,1))
        result={'status':'COMPLETE','seed':seed,'updates':step,'weights':list(weights),'checkpoint_sha256':common.read_json(pointer)['current']['sha256'],
                'diagnostic_validation_coord_mae_normalized':mae.tolist(),
                'diagnostic_validation_delta_xyz_mae_mm':(mae[:3]*cache_doc['task_spec']['max_delta']*1000).tolist(),
                'jaw_error_is_not_a_distance':True,'validation_used_to_select_checkpoint':False,
                'task':'CubePlace native delta XYZ/jaw','normalization':'actions already in [-1,1]; state stats train-only','contract_digest':cfg['digest']}
        common.write_json(run/'RESULT.json',result);return result
    except Paused:save_checkpoint(run,net,opt,step,rng,stub,identity);return None


class Server:
    def __init__(self,cfg,root_run,run):
        import torch
        saved=load_checkpoint(Path(run)/'CHECKPOINT.json');verify_training_context(cfg,root_run,run,saved)
        self.cfg=cfg;self.net=head().cuda()
        self.net.load_state_dict(saved['model']);self.net.eval();self.encoder=encoder(cfg);self.stats=common.read_json(Path(root_run)/'cache/RESULT.json')
    def chunk(self,window):
        import torch
        features=[]
        for camera in ('cam_top','cam_side'):features.append(image_features(self.encoder,[f[camera] for f in window],'cuda'))
        per_frame=np.concatenate(features,-1);state=(np.asarray([vector(f) for f in window])-self.stats['state_mean'])/self.stats['state_std']
        z=np.r_[per_frame.reshape(-1),state.reshape(-1)].astype('float32')
        with torch.inference_mode():return self.net(torch.as_tensor(z,device='cuda')[None]).reshape(6,4).cpu().numpy()


def verify_training_context(cfg,root_run,run,saved):
    if saved['step']!=cfg['suite']['g4']['updates']:raise ValueError('native endpoint incomplete')
    result=common.read_json(Path(run)/'RESULT.json');pointer=common.read_json(Path(run)/'CHECKPOINT.json')['current']
    identity=common.read_json(Path(run)/'P1_IDENTITY.json')
    from research.p1_closeout.contract import digest
    if pointer['sha256']!=result['checkpoint_sha256'] or saved['identity']!=digest(identity):raise ValueError('native selected training identity/checkpoint drift')
    if identity['extra']['cache_sha']!=common.sha256_file(Path(root_run)/'cache/RESULT.json'):raise ValueError('native serving statistics drift from training')


def evaluate(cfg,root_run,run,models,*,confirmation=False,expert=False):
    from research.p1_closeout.evaluation import summarize
    envmod,expmod,specmod=native_modules(cfg);s=cfg['suite']['g4'];run=Path(run)
    budget=Budget(run,s['expert_cap_hours'] if expert else s['confirmation_cap_hours'] if confirmation else s['eval_cap_hours'])
    env=envmod.CubeEnv(specmod.TaskSpec(),render=not expert);count=s['confirmation_states'] if confirmation else s['states'];base=s['confirmation_base'] if confirmation else s['dev_base'];rows={name:[] for name in models}
    try:
        for name,source in models.items():
            server=None
            for index in range(count):
                seed=base+index;key=f'{name}|{seed}';saved=common.episode_unit(run,'native_eval',key)
                if saved:rows[name].append(saved[0]);continue
                budget.tick()
                if expert:server=expmod.ScriptedExpert(env.spec)
                elif server is None:server=Server(cfg,root_run,source)
                row,arrays=episode(env,server,seed,budget,run,'G4 '+name,expert=expert,structure=name if expert else 'baseline',spec=s)
                common.episode_unit(run,'native_eval',key,row=row,arrays=arrays);rows[name].append(row)
                progress(run,'G4 '+name,episodes_done=sum(map(len,rows.values())),episodes_planned=count*len(models))
        result={'status':'COMPLETE','rows':rows,'summary':{name:summarize(value) for name,value in rows.items()},
                'task':'CubePlace native tracker (lift/place/stable/retreat); no PushT success thresholds','expert_diagnostic':expert,'confirmation':confirmation}
        common.write_json(run/'RESULT.json',result);return result
    except Paused:return None
    finally:env.close()


def transfer_weights(cfg,run):
    g2=evidence(RUNS['g2_mechanism']/'RESULT.json')['result'];g3=evidence(RUNS['g3_weighting']/'RESULT.json')['result']
    bind_upstream(run,[RUNS['g2_mechanism']/'RESULT.json',RUNS['g3_weighting']/'RESULT.json'])
    if not g3.get('transfer_admitted',False):return None
    return normalized_weights(g2['gate']['sensitive_axis'],4,cfg['suite']['g3']['weight'])


def baseline_admitted(cfg,result):
    minimum=cfg['suite']['g4']['baseline_gate_each_seed_successes_min']
    return all(result['summary'][f'uniform_{seed}']['successes']>=minimum for seed in cfg['suite']['g4']['seeds'])


def native_mechanism(cfg,result,axis):
    effect=paired_effect(result['rows']['y'],result['rows']['x'])
    lo,hi=effect['paired_bootstrap_95_percent_interval_pp']
    inferred='y' if lo>0 else 'x' if hi<0 else None
    rms={name:np.mean([r.get('actual_vector_rms_mm',0) for r in result['rows'][name]]) for name in ('x','y')}
    comparable=min(rms.values())>0 and abs(rms['x']-rms['y'])/max(rms.values())<=cfg['suite']['g4']['native_dose_relative_tolerance']
    return {'paired_x_minus_y':effect,'inferred_axis':inferred,'actual_rms_mm':rms,'dose_comparable':bool(comparable),
        'mechanism_replicated':bool(inferred==axis and comparable),'boundary':'native privileged-expert diagnostic; not student transfer or universal mechanism evidence'}


def compare(cfg,result,*,confirmation=False):
    pairs={str(seed):paired_effect(result['rows'][f'uniform_{seed}'],result['rows'][f'weighted_{seed}']) for seed in cfg['suite']['g4']['seeds']}
    supported=all(p['paired_bootstrap_95_percent_interval_pp'][0]>0 for p in pairs.values())
    return {'paired':pairs,'supported_at_two_fixed_seeds':supported,'confirmation':confirmation,
        'training_seed_population_inference':False,'novelty_established':False}


def verify_result_units(run,result):
    fingerprints=None
    for name,rows in result['rows'].items():
        keys={r['reset_seed'] for r in rows}
        if len(keys)!=len(rows) or not all(r['valid'] for r in rows):raise ValueError('native result has duplicate/invalid reset')
        own={r['reset_seed']:r['initial_state_sha256'] for r in rows}
        if fingerprints is not None and own!=fingerprints:raise ValueError('native physical-state pairing differs')
        fingerprints=own
        for row in rows:
            saved=common.episode_unit(run,'native_eval',f'{name}|{row["reset_seed"]}')
            if not saved or saved[0]!=row:raise ValueError('native trajectory checksum/row differs')


def final_report(cfg,run,result,status):
    run=Path(run);output={'status':status,'result':result,'contract_digest':cfg['digest'],
        'scope':'native CubePlace four-action simulation, two fixed train seeds, new reset confirmation conditional on development',
        'physical_robot_tested':False,'novelty_established':False}
    common.write_json(run/'RESULT.json',output)
    (run/'RESULT_REPORT.md').write_text('# Second-task learning and mechanism transfer\n\nStatus: '+status+
        '\n\n'+str(result)+'\n\nData source is simulation_expert. Student actions are normalized delta XYZ/jaw, not PushT absolute XY. '
        'Native success requires lift, placement, stability and retreat. Loss weighting is the only trained-arm change; both arms receive the same explicit goal/control-memory information. '
        'Qualification misses, saturation, policy-invalid actions, negative comparisons and uncertainty are retained. A valid local confirmation does not establish algorithmic novelty or real-robot transfer.\n',encoding='utf-8')
    return output
