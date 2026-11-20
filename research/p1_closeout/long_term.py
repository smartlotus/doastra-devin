"""Separate long-term baseline, mechanism and conditional single-factor method."""
from pathlib import Path
from types import SimpleNamespace
import random
import sys
import time
import numpy as np
from research.skill_recovery import common, teacher_feature_bridge as bridge, rollout
from research.fte_followup.recovery_validation import ResetGuard, physical_initial_state, paired_effect
from .contract import ROOT, FTE_RUNS, read, digest
from .runtime import Budget, Paused, progress, bind
from .training import save_checkpoint, load_checkpoint
from .evaluation import close, summarize


def build_mixture(dim, components=4):
    import torch
    nn=torch.nn
    class Mixture(nn.Module):
        def __init__(self):
            super().__init__()
            self.net=nn.Sequential(nn.Linear(dim,256),nn.LayerNorm(256),nn.GELU(),
                nn.Linear(256,256),nn.LayerNorm(256),nn.GELU(),nn.Linear(256,components*25))
        def distribution(self,z):
            value=self.net(z).reshape(-1,components,25)
            return value[:,:,0],value[:,:,1:13],value[:,:,13:].clamp(-4.6,0.)
        def nll(self,z,y):
            logits,mean,logstd=self.distribution(z)
            target=y.flatten(1)[:,None,:]
            logp=-.5*((target-mean)/logstd.exp()).square()-logstd-.5*np.log(2*np.pi)
            return -torch.logsumexp(logp.sum(-1)+logits.log_softmax(-1),dim=-1).mean()
        def forward(self,z):
            logits,mean,logstd=self.distribution(z)
            index=torch.multinomial(logits.softmax(-1),1).squeeze(-1)
            row=torch.arange(len(z),device=z.device)
            return (mean[row,index]+torch.randn_like(mean[row,index])*logstd[row,index].exp()).reshape(-1,6,2)
    return Mixture()


def cached_train(cfg, run, seed, *, generative=True, weights=(1.,1.), device='cuda', limit=None):
    import torch
    run=Path(run)
    count=cfg['long_term']['train_updates'] if limit is None else limit
    ident=bind(run,cfg,extra={'seed':seed,'generative':generative,'weights':list(weights),'updates':count})
    budget=Budget(run,cfg['long_term']['head_train_cap_hours'])
    torch.set_num_threads(4);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    cache,_=bridge.load_cache(FTE_RUNS[0]);stats=bridge.ActionStats(read(FTE_RUNS[0]/'ACTION_STATS.json'))
    z=torch.as_tensor(cache['train']['z'],device=device)
    y=torch.as_tensor(stats.normalize(cache['train']['labels']),device=device)
    head=(build_mixture(z.shape[1],cfg['long_term']['mixture_components']) if generative else
          bridge.build_head(z.shape[1],read(FTE_RUNS[0]/'BRIDGE_CONFIG.json'))).to(device)
    optimizer=torch.optim.AdamW(head.parameters(),lr=cfg['train']['head_lr'],weight_decay=0.)
    rng=np.random.default_rng(seed);step=0;pointer=run/'CHECKPOINT.json'
    if pointer.exists():
        saved=load_checkpoint(pointer)
        if saved['identity']!=ident:raise ValueError('long-term checkpoint identity drift')
        head.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);step=saved['step']
        random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng']);torch.set_rng_state(saved['torch_rng'])
        if saved['cuda_rng']:torch.cuda.set_rng_state_all(saved['cuda_rng'])
        rng.bit_generator.state=saved['sampler_rng']
    stub=SimpleNamespace(state_min=np.zeros(5,dtype='float32'),state_span=np.ones(5,dtype='float32'))
    try:
        while step<count:
            budget.tick();indices=rng.integers(len(z),size=64)
            optimizer.zero_grad(set_to_none=True)
            if generative:loss=head.nll(z[indices],y[indices])
            else:
                values=torch.nn.functional.smooth_l1_loss(head(z[indices]),y[indices],beta=.02,reduction='none')
                loss=(values*values.new_tensor(weights)).mean()
            if not torch.isfinite(loss):raise ValueError('nonfinite cached-head objective')
            loss.backward();optimizer.step();step+=1
            if step%100==0 or step==count:save_checkpoint(run,head,optimizer,step,rng,stub,ident)
            progress(run,'conditional generative baseline' if generative else 'single-factor action weighting',
                     updates=step,updates_planned=count,loss=float(loss.item()))
            budget.tick()
    except Paused:
        save_checkpoint(run,head,optimizer,step,rng,stub,ident);return None
    result={'status':'COMPLETE','seed':seed,'generative':generative,'weights':list(weights),
        'updates':step,'feature_dim':z.shape[1],'head_parameters':sum(p.numel() for p in head.parameters()),
        'checkpoint_sha256':read(pointer)['current']['sha256'],
        'recipe':'conditional mixture-density action head; a competitive baseline, not a novelty claim' if generative else
                 'same frozen encoder and deterministic head; only action-coordinate loss weights differ',
        'contract_digest':cfg['digest']}
    common.write_json(run/'RESULT.json',result)
    return result


class CachedHeadServer:
    def __init__(self,cfg,run,device='cuda'):
        import torch
        self.torch=torch;self.device=device;run=Path(run)
        result=read(run/'RESULT.json');saved=load_checkpoint(run/'CHECKPOINT.json')
        if saved['step']!=cfg['long_term']['train_updates']:raise ValueError('head endpoint incomplete')
        self.head=(build_mixture(result['feature_dim'],cfg['long_term']['mixture_components']) if result['generative'] else
                   bridge.build_head(result['feature_dim'],read(FTE_RUNS[0]/'BRIDGE_CONFIG.json'))).to(device)
        self.head.load_state_dict(saved['model']);self.head.eval()
        self.teacher=bridge.TeacherConditioningServer(bridge.load_protocol(),device=device);self.teacher.load()
        self.stats=bridge.ActionStats(read(FTE_RUNS[0]/'ACTION_STATS.json'))
    def chunk(self,window):
        z=self.teacher.conditioning(window)
        with self.torch.inference_mode():prediction=self.head(self.torch.as_tensor(z,device=self.device)[None])[0].cpu().numpy()
        return self.stats.unnormalize(prediction).astype('float32')
    def synchronize(self):
        if self.device.startswith('cuda'):self.torch.cuda.synchronize()
    def close(self):self.teacher.close()


def perturbations(structure,rng,rms_m,*,lanes=6,dimensions=2):
    """Exactly matched vector RMS across structures; no output-dependent rescaling."""
    if structure=='baseline':return np.zeros((lanes,dimensions),dtype='float32')
    if structure=='iid':value=rng.normal(size=(lanes,dimensions))
    elif structure=='persistent':value=np.tile(rng.normal(size=(1,dimensions)),(lanes,1))
    elif structure in ('x','y'):
        value=np.zeros((lanes,dimensions));value[:,0 if structure=='x' else 1]=rng.normal(size=lanes)
    else:raise ValueError('unknown perturbation structure')
    value*=rms_m/np.sqrt(np.square(value).sum(-1).mean())
    return value.astype('float32')


class Perturbed:
    def __init__(self,server,structure,rms):self.server=server;self.structure=structure;self.rms=rms;self.noise=[]
    def synchronize(self):self.server.synchronize()
    def chunk(self,window):
        values=self.server.chunk(window)
        noise=perturbations(self.structure,np.random,self.rms)
        self.noise.append(noise)
        return values+noise


def head_evaluation(cfg,run,models,*,base,count=20,device='cuda'):
    from spatial.backend import RealBackend
    run=Path(run);budget=Budget(run,cfg['long_term']['development_eval_cap_hours']);backend=RealBackend(device)
    rows={name:[] for name in models}
    try:
        path=run/'RESETS_MATERIALIZED.json'
        if path.exists():payload=read(path)
        else:
            payload=rollout.materialize_dev_resets(backend,count=count,base_seed=base,max_probe=500)
            for entry in payload['resets']:
                backend.reset(common.condition_for_cell('home'),entry['seed']);entry['initial_state_sha256']=physical_initial_state(backend)[0]
            common.write_json(path,payload)
        bind(run,cfg,extra={'models':list(models),'base':base,'count':count,'states':digest(payload)})
        for name,factory in models.items():
            server=None
            try:
                for entry in payload['resets']:
                    key=f'{name}|{entry["seed"]}'
                    saved=common.episode_unit(run,'longterm',key)
                    if saved:rows[name].append(saved[0]);continue
                    budget.tick()
                    if server is None:server=factory()
                    if isinstance(server,Perturbed):server.noise=[]
                    guard=ResetGuard(backend,entry['initial_state_sha256'])
                    def callback(event):
                        budget.tick();progress(run,name,seed=entry['seed'],episode_step=event['step'],episodes_done=sum(map(len,rows.values())),episodes_planned=count*len(models))
                    row,arrays=rollout.trajectory(guard,server,condition=common.condition_for_cell('home'),
                        reset_seed=entry['seed'],inference_seed=1000000+entry['seed'],mode='h6',horizon=6,
                        max_steps=1000,on_replan=callback,record_images=False)
                    if isinstance(server,Perturbed):
                        arrays['noise_chunks']=np.asarray(server.noise)
                        row['perturb_vector_rms_mm']=float(np.sqrt(np.square(arrays['noise_chunks']).sum(-1).mean())*1000)
                    row['initial_state_sha256']=guard.fingerprint
                    common.episode_unit(run,'longterm',key,row=row,arrays=arrays);rows[name].append(row)
            finally:
                if server is not None:close(server.server if isinstance(server,Perturbed) else server)
        result={'status':'COMPLETE','summary':{k:summarize(v) for k,v in rows.items()},'rows':rows,
                'scope':'fixed home development states; independent training-seed confirmation and novelty not established'}
        common.write_json(run/'RESULT.json',result);return result
    except Paused:return None
    finally:backend.close()


def fte_server(cfg,seed=6101):
    index=cfg['train_seeds'].index(seed)
    return bridge.FTE6Server(read(FTE_RUNS[index]/'BRIDGE_CONFIG.json'),cfg['fte_checkpoints'][index],device='cuda',run_dir=FTE_RUNS[index])


def mechanism(cfg,run):
    structures=['baseline',*cfg['long_term']['perturb_structures']]
    rms=cfg['long_term']['perturb_rms_mm']/1000
    models={s:(lambda structure=s:Perturbed(fte_server(cfg),structure,rms)) for s in structures}
    result=head_evaluation(cfg,run,models,base=cfg['long_term']['mechanism_base'],count=cfg['long_term']['mechanism_count'])
    if result is None:return
    paired=paired_effect(result['rows']['y'],result['rows']['x'])
    lo,hi=paired['paired_bootstrap_95_percent_interval_pp']
    # A directional contrast motivates one weighted-loss intervention only.
    result['directional_contrast_x_minus_y']=paired
    result['method_admitted']=lo>0 or hi<0
    result['sensitive_axis']='y' if lo>0 else 'x' if hi<0 else None
    result['causal_scope']='controlled perturbation of this FTE version, not proof that actual student errors have this structure'
    result['actual_student_error_followup']='compare predicted/executed errors and phase traces; original teacher action targets are available only on demonstrations'
    common.write_json(Path(run)/'RESULT.json',result)


def sensitive_method(cfg,root_run,run):
    root_run=Path(root_run);run=Path(run)
    evidence=read(root_run/'long_term/mechanism/RESULT.json')
    if not evidence['method_admitted']:
        common.write_json(run/'RESULT.json',{'status':'CONDITION_NOT_MET','training_executed':False,
            'reason':'fixed x/y contrast did not resolve directional sensitivity; no unsupported weighted-loss training',
            'mechanism_sha256':common.sha256_file(root_run/'long_term/mechanism/RESULT.json')});return
    weight=cfg['long_term']['sensitive_coordinate_weight']
    weights=(weight,1.) if evidence['sensitive_axis']=='x' else (1.,weight)
    models={}
    for seed in cfg['train_seeds']:
        for name,w in [('uniform',(1.,1.)),('weighted',weights)]:
            target=run/f'{name}_{seed}'
            progress(run,'sensitive method training',current_run=str(target))
            if not (target/'RESULT.json').exists():
                # Parent retains run ownership; child subdirectories share this single writer.
                target.mkdir(parents=True,exist_ok=True)
                with common.worker_session(target,stage='sensitive weighted training'):
                    trained=cached_train(cfg,target,seed,generative=False,weights=w)
                if trained is None:
                    name='BUDGET_EXHAUSTED.json' if (target/'BUDGET_EXHAUSTED.json').exists() else 'PAUSE_REQUEST.json'
                    common.write_json(run/name,{'child_run':str(target)});return
            models[f'{name}_{seed}']=(lambda p=target:CachedHeadServer(cfg,p))
    progress(run,'sensitive method evaluation',current_run=str(run/'evaluation'))
    with common.worker_session(run/'evaluation',stage='sensitive weighted evaluation'):
        result=head_evaluation(cfg,run/'evaluation',models,base=cfg['long_term']['weighted_eval_base'],count=cfg['long_term']['weighted_eval_count'])
    if result is None:
        target=run/'evaluation'
        name='BUDGET_EXHAUSTED.json' if (target/'BUDGET_EXHAUSTED.json').exists() else 'PAUSE_REQUEST.json'
        common.write_json(run/name,{'child_run':str(target)});return
    result['paired']={str(seed):paired_effect(result['rows'][f'uniform_{seed}'],result['rows'][f'weighted_{seed}']) for seed in cfg['train_seeds']}
    result['mechanism_sha256']=common.sha256_file(root_run/'long_term/mechanism/RESULT.json')
    result['novelty_established']=False
    common.write_json(run/'RESULT.json',result)


def second_task(cfg,run,*,count=20,max_steps=None):
    """Native CubePlace four-action expert perturbation; transfer diagnostic, not learned transfer."""
    sys.path.insert(0,str(ROOT/'extensions/manipulation_lab/src'))
    from manipulation_lab.env import CubeEnv
    from manipulation_lab.expert import ScriptedExpert
    from manipulation_lab.specs import TaskSpec
    run=Path(run);spec=TaskSpec();env=CubeEnv(spec,render=False);budget=Budget(run,cfg['long_term']['second_task_cap_hours'])
    structures=['baseline','iid','x','y','persistent'];rows={s:[] for s in structures}
    limit=max_steps or spec.max_steps
    try:
        bind(run,cfg,extra={'task_spec':spec.to_dict(),'structures':structures,'count':count,'max_steps':limit})
        for index in range(count):
            seed=cfg['long_term']['second_task_base']+index
            for structure in structures:
                key=f'{structure}|{seed}'
                saved=common.episode_unit(run,'cubeplace',key)
                if saved:rows[structure].append(saved[0]);continue
                budget.tick();env.reset(seed);expert=ScriptedExpert(spec)
                rng=np.random.default_rng(seed);noise=perturbations(structure,rng,.002,lanes=limit,dimensions=3)
                actions=[];actual_noise=[];phases=[];error=None
                for step in range(limit):
                    budget.tick();raw=expert.action(env.truth(),env.target)
                    command=raw.copy();command[:3]+=noise[step]/spec.max_delta;command[:3]=np.clip(command[:3],-1,1)
                    try:env.step(command)
                    except ValueError as exc:
                        error=str(exc);break
                    actions.append(command);actual_noise.append((command[:3]-raw[:3])*spec.max_delta);phases.append(expert.phase)
                    progress(run,'CubePlace '+structure,seed=seed,episode_step=step,episodes_done=sum(map(len,rows.values())),episodes_planned=count*5)
                    if env.tracker.success:break
                row={'reset_seed':seed,'success':bool(env.tracker.success),'valid':error is None,
                     'technical_error':error,'steps':len(actions),'lifted':bool(env.tracker.lifted),
                     'requested_vector_rms_mm':0 if structure=='baseline' else 2.,
                     'actual_vector_rms_mm':float(np.sqrt(np.square(actual_noise).sum(-1).mean())*1000) if actual_noise else None,
                     'normalization':'xyz metres / max_delta; jaw unchanged; saturation logged, not hidden',
                     'scope':'privileged simulation expert, not learned student or method transfer'}
                arrays={'action':np.asarray(actions).reshape(-1,4),'actual_noise_xyz':np.asarray(actual_noise).reshape(-1,3),
                        'phase':np.asarray(phases,dtype='U32')}
                common.episode_unit(run,'cubeplace',key,row=row,arrays=arrays);rows[structure].append(row)
        valid_keys=set.intersection(*[{r['reset_seed'] for r in rows[s] if r['valid']} for s in structures])
        result={'status':'COMPLETE','rows':rows,'paired_valid_states':len(valid_keys),
            'constraint_rejections':{s:sum(not r['valid'] for r in rows[s]) for s in structures},
            'successes_all_attempts':{s:sum(r['success'] for r in rows[s]) for s in structures},
            'equal_requested_rms_does_not_ensure_equal_executed_rms_after_saturation':True,
            'strong_cross_task_mechanism_claim':False,'student_transfer_established':False}
        common.write_json(run/'RESULT.json',result)
        return result
    except Paused:return None
    finally:env.close()


def execute(command,cfg,root_run,run,seed):
    root_run=Path(root_run)
    if command=='generative':cached_train(cfg,run,seed)
    elif command=='generative-eval':
        models={'fte':lambda:fte_server(cfg,seed),'mixture':lambda:CachedHeadServer(cfg,root_run/'long_term'/f'generative_{seed}')}
        result=head_evaluation(cfg,run,models,base=cfg['long_term']['generative_eval_base'],count=cfg['long_term']['generative_eval_count'])
        if result:
            result['paired']=paired_effect(result['rows']['fte'],result['rows']['mixture'])
            result['historical_fte_had_pilot_training']=True
            common.write_json(Path(run)/'RESULT.json',result)
    elif command=='mechanism':mechanism(cfg,run)
    elif command=='sensitive-method':sensitive_method(cfg,root_run,run)
    elif command=='second-task':second_task(cfg,run,count=cfg['long_term']['second_task_count'])
    else:raise ValueError(command)


def report(cfg,root_run):
    root_run=Path(root_run)
    records={p.parent.name:read(p) for p in (root_run/'long_term').glob('*/RESULT.json')}
    mechanism_result=records['mechanism'];method=records['sensitive_method'];cube=records['second_task']
    text=f'''# Long-term fixed-cycle report

## Question and comparisons

Two conditional mixture action heads were compared with the matching retained FTE training seeds on a separate 20-state development set. Equal requested 2 mm vector RMS perturbations (iid, x, y and persistent across six actions) were compared on 20 fixed home states. One coordinate-weighted training intervention was conditional on a resolved directional perturbation contrast. CubePlace supplied a native four-action expert perturbation diagnostic, not learned student transfer.

## Failure explanation

The controlled directional contrast is {mechanism_result['directional_contrast_x_minus_y']['difference_pp']:+.1f} percentage points (x minus y). The fixed reset-bootstrap interval is {mechanism_result['directional_contrast_x_minus_y']['paired_bootstrap_95_percent_interval_pp']}. Weighted-loss training was admitted: {mechanism_result['method_admitted']}. These perturbations do not establish that actual student errors have the same direction or temporal structure. The weighted branch status is {method['status']}. Raw summaries and all outcomes are retained in the linked local RESULT/units records; no samples or thresholds were added after outcomes.

## Student behavior

Generative-head closed-loop success and stage breakdowns are in generative_eval_6101/RESULT.json and generative_eval_6102/RESULT.json. These are two fixed trained models on home development states. The CubePlace diagnostic has {cube['paired_valid_states']} common valid states; actual perturbations after saturation and every action/IK rejection are preserved. Student transfer, independent effectiveness and novelty remain unestablished.

## Next budget decision

No additional experiments are automatically authorized by this report. Use the fixed head and mechanism comparisons to decide whether a new single-factor intervention has a distinguishable prediction. Retain unresolved differences and unsuccessful branches. Stronger student-transfer or independent-confirmation claims require their own task-specific protocol and explicit launch instruction; they are not prerequisites for the completed P1 manuscript.

## Local evidence

Run: {root_run}. Contract digest: {cfg['digest']}. Structured records: LONG_TERM_SUMMARY.json. P1 manuscript is produced before this separate branch.
'''
    (root_run/'LONG_TERM_REPORT.md').write_text(text,encoding='utf-8')
    common.write_json(root_run/'LONG_TERM_SUMMARY.json',records)
