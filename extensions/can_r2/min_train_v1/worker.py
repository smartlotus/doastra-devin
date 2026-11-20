"""Finite Can engineering3+1. No allocator/simulator/formal-dose or behavior evaluation."""
from pathlib import Path
import os,json,time,sys,hashlib,importlib.metadata as md
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from extensions.can_r2.min_train_v1.data import Dataset,Sampler,digest,batch_digest,sha
from extensions.can_r2.min_train_v1 import capsule_state as state

def read(p):return json.loads(Path(p).read_bytes())
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f:json.dump(value,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def require_compute(root,unit):
    if sys.platform!='linux':raise RuntimeError('Actual admitted Linux CUDA boundary required; no local model')
    b=read(Path(root)/'COMPUTE_BINDING.json')
    if b.get('status')!='OWNED_CAN_ACT_MIN_COMPUTE_ADMITTED' or b.get('task')!='CAN-ACT-MIN-TRAIN-3PLUS1' or b.get('work_unit_id')!=unit['contract_id'] or not b.get('actual_GPU_resource_grant_sha256'):raise ValueError('Exact new GPU resource admission required')
    return b

def platform_id():
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; never CPU fallback')
    return dict(versions={n:md.version(n) for n in ('torch','torchvision','lerobot','numpy','pillow')},python=sys.version,boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),CUDA=torch.version.cuda,GPU=torch.cuda.get_device_name(0),device='cuda')

def publication(output,path,label,binding):
    # Synchronous existing public transport, one unconfirmed generation maximum.
    source=Path(binding['public_drive_transport_path']);access=Path(binding['access_path']);expiry=read(access)['expires_at_epoch']
    if time.time()+300>=expiry:raise TimeoutError('Actual credential requires closeout; stop new update')
    if sha(source)!=binding['public_drive_transport_sha256']:raise ValueError('Frozen public transport changed')
    import subprocess
    raw=subprocess.run([binding['provider_python'],'-B',str(source),'--max-seconds',str(min(600,int(expiry-time.time()-60))),'--short-token',str(access),'put','--line','can','--generation',binding['generation_prefix']+'-'+label,'--source',str(path),'--sha256',sha(path),'--max-bytes',str(Path(path).stat().st_size)],capture_output=True,text=True,timeout=min(610,int(expiry-time.time()-50)))
    try:receipt=json.loads(raw.stdout.strip().splitlines()[-1])
    except Exception:raise RuntimeError('Publication response unavailable; no next update') from None
    if raw.returncode or receipt.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or receipt.get('sha256')!=sha(path) or receipt.get('bytes')!=Path(path).stat().st_size:raise RuntimeError('Complete checkpoint provider publication not confirmed')
    write(Path(output)/(label+'_DRIVE_RECEIPT.json'),receipt);return receipt

def runtime_flags():
    import torch
    return dict(CUBLAS_WORKSPACE_CONFIG=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_deterministic=torch.backends.cudnn.deterministic,matmul_TF32=torch.backends.cuda.matmul.allow_tf32,cudnn_TF32=torch.backends.cudnn.allow_tf32,torch_threads=torch.get_num_threads())

def can_start_update(binding):
    access=read(binding['access_path'])
    if time.time()+900>=access['expires_at_epoch']:raise TimeoutError('Actual credential cannot fit one bounded600s publication plus300s closeout; no new update')
    if Path(binding.get('STOP_PATH','/nonexistent_can_scope_stop')).exists():raise RuntimeError('Scoped owner STOP before new update')

def capsule(step,policy,opt,stream,unit,config,platform):
    return dict(schema='doastra.can.act_min.capsule.v1',step=step,model=policy.state_dict(),optimizer=opt.state_dict(),scheduler=None,scaler=None,precision='fp32',gradient_accumulation_count=0,gradient_boundary='Applied optimizer update; next update zero_grad(set_to_none=True)',training_mode=policy.training,runtime_flags=runtime_flags(),rng=state.rng(),sampler=stream.state(),stats=read(stream.dataset_root/'STATS.json'),work_unit_id=unit['contract_id'],recipe=unit['recipe'],config=config,platform=platform,sampled_windows=step,new_independent_sources=0,formal_training=False)

def update(policy,opt,dataset,stream):
    import torch
    policy.train();opt.zero_grad(set_to_none=True);frame=stream.draw();npy=dataset.batch(frame);batch={k:torch.as_tensor(v,device='cuda') for k,v in npy.items()};tensor_input=state.fingerprint(batch)
    loss,parts=policy(batch)
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite Can ACT loss')
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(policy.parameters(),10.,error_if_nonfinite=True);opt.step()
    return dict(frame=frame,numpy_batch_digest=batch_digest(npy),tensor_input_fingerprint=tensor_input,padded_targets=int(npy['action_is_pad'].sum()),valid_action_targets=int((~npy['action_is_pad']).sum()),loss=float(loss.detach()),loss_components=parts,gradient_norm=float(norm),policy_training_forwards=1,backwards=1,optimizer_updates=1)

def run(root,output,mode):
    dataset=Dataset(root);unit=dataset.unit;binding=require_compute(root,unit)
    import torch
    from extensions.can_r2.min_train_v1.model import construct
    output=Path(output);output.mkdir(parents=True,exist_ok=True);owner=output/(mode+'_OWNER.json')
    write(owner,dict(pid=os.getpid(),mode=mode,work_unit_id=unit['contract_id'],epoch=time.time(),native_calls=0))
    platform=platform_id()
    if platform['boot_id']!=binding['boot_id'] or any(platform['versions'][k]!=v for k,v in unit['target_versions'].items()):raise ValueError('Actual fixed same-VM training platform differs')
    can_start_update(binding)
    policy,opt,config=construct(unit,output,mode);stream=Sampler(dataset);stream.dataset_root=Path(root)
    write(output/('MODEL_CONSTRUCTED_'+mode+'.json'),dict(parameters=sum(p.numel() for p in policy.parameters()),trainable_parameters=sum(p.numel() for p in policy.parameters() if p.requires_grad),config=config,random_initialization_seed=unit['optimizer_seed'],pretrained_weights=None,device='cuda'))
    if mode=='main':
        initial=state.fingerprint(policy.state_dict());records=[];frozen={n:state.fingerprint(p) for n,p in policy.named_parameters() if not p.requires_grad}
        value=capsule(0,policy,opt,stream,unit,config,platform);state.save(output/'step0.pt',value);publication(output,output/'step0.pt','step0',binding)
        for step in (1,2,3):
            can_start_update(binding)
            write(output/('UPDATE_OPENED_'+str(step)+'.json'),dict(step=step,epoch=time.time(),optimizer_attempt_opened=True))
            record=update(policy,opt,dataset,stream);record['logical_step']=step;records.append(record);write(output/('UPDATE_FINISHED_'+str(step)+'.json'),record)
            if any(state.fingerprint(p)!=frozen[n] for n,p in policy.named_parameters() if n in frozen):raise ValueError('Frozen parameter changed')
            value=capsule(step,policy,opt,stream,unit,config,platform);state.save(output/('step'+str(step)+'.pt'),value);publication(output,output/('step'+str(step)+'.pt'),'step'+str(step),binding)
        if state.fingerprint(policy.state_dict())==initial:raise ValueError('No actual model-state change')
        write(output/'MAIN_RESULT.json',dict(status='MAIN3_COMPLETE_NOT_OVERALL_MINTRAIN_PASS',records=records,optimizer_updates=3,training_forwards=3,backwards=3,model_state_changed=True,checkpoint_sha256={str(i):sha(output/('step'+str(i)+'.pt')) for i in range(4)},work_unit_id=unit['contract_id'],platform=platform,config=config,formal_training=False))
    elif mode=='restore':
        closed=read(output/'MAIN_PROCESS_EXIT.json')
        if closed['exit_code']!=0 or closed['pid']==os.getpid():raise ValueError('Actual independent first process exit required')
        main=read(output/'MAIN_RESULT.json')
        if sha(output/'step2.pt')!=main['checkpoint_sha256']['2'] or sha(output/'step3.pt')!=main['checkpoint_sha256']['3']:raise ValueError('Immutable main checkpoint bytes changed')
        value=torch.load(output/'step2.pt',map_location='cpu',weights_only=False)
        if value['step']!=2 or value['work_unit_id']!=unit['contract_id'] or value['platform']!=platform or value['recipe']!=unit['recipe'] or value['config']!=config or value['stats']!=read(Path(root)/'STATS.json') or value['scheduler'] is not None or value['scaler'] is not None or value['gradient_accumulation_count']!=0 or value['runtime_flags']!=runtime_flags():raise ValueError('Complete capsule semantic identity differs')
        policy.load_state_dict(value['model'],strict=True);opt.load_state_dict(value['optimizer']);stream.restore(value['sampler']);policy.train(value['training_mode']);state.restore_rng(value['rng'])
        for key,current in [('model',policy.state_dict()),('optimizer',opt.state_dict()),('sampler',stream.state()),('rng',state.rng())]:
            if state.fingerprint(current)!=state.fingerprint(value[key]):raise ValueError('Full strict restore mismatch:'+key)
        can_start_update(binding)
        write(output/'REPLAY_UPDATE_OPENED.json',dict(logical_step=3,epoch=time.time(),optimizer_attempt_opened=True));record=update(policy,opt,dataset,stream);write(output/'REPLAY_UPDATE_FINISHED.json',record)
        actual=capsule(3,policy,opt,stream,unit,config,platform);reference=torch.load(output/'step3.pt',map_location='cpu',weights_only=False);tolerance=unit['comparison'];max_abs=0.
        def compare(x,y):
            nonlocal max_abs
            if torch.is_tensor(x):
                if not torch.is_tensor(y) or x.shape!=y.shape or x.dtype!=y.dtype:raise ValueError('Tensor structure mismatch')
                x=x.detach().cpu();y=y.detach().cpu()
                if x.is_floating_point():
                    if x.numel():max_abs=max(max_abs,float((x-y).abs().max()))
                    if not torch.allclose(x,y,rtol=tolerance['rtol'],atol=tolerance['atol']):raise ValueError('Next-step tensor outside frozen comparison')
                elif not torch.equal(x,y):raise ValueError('Exact nonfloat tensor mismatch')
            elif isinstance(x,dict):
                if set(x)!=set(y):raise ValueError('State keys mismatch')
                for k in x:compare(x[k],y[k])
            elif isinstance(x,(list,tuple)):
                if type(x)!=type(y) or len(x)!=len(y):raise ValueError('Sequence structure mismatch')
                for a,b in zip(x,y):compare(a,b)
            elif x!=y:raise ValueError('State scalar mismatch')
        if record['numpy_batch_digest']!=main['records'][2]['numpy_batch_digest'] or record['tensor_input_fingerprint']!=main['records'][2]['tensor_input_fingerprint'] or record['frame']!=117:raise ValueError('Actual next input differs')
        if state.fingerprint(actual['rng'])!=state.fingerprint(reference['rng']) or state.fingerprint(actual['sampler'])!=state.fingerprint(reference['sampler']):raise ValueError('Next RNG/sampler differs')
        compare(actual['model'],reference['model']);compare(actual['optimizer'],reference['optimizer']);ref_loss=main['records'][2]['loss']
        if abs(record['loss']-ref_loss)>tolerance['atol']+tolerance['rtol']*abs(ref_loss):raise ValueError('Next loss differs')
        state.save(output/'replay_step3.pt',actual);publication(output,output/'replay_step3.pt','replay-step3',binding)
        write(output/'MIN_LOOP_RESULT.json',dict(status='CAN_ACT_MIN3PLUS1_COMPUTE_AND_CAPSULE_PERSISTENCE_PASS_RELEASE_PENDING',actual_optimizer_updates=4,policy_training_forwards=4,backwards=4,model_constructions=2,strict_model_loads=1,actual_torch_saves=5,actual_torch_loads=7,same_VM=True,fresh_process=True,input_equal=True,RNG_sampler_equal=True,max_state_abs_difference=max_abs,comparison=tolerance,main_loss3=ref_loss,restored_loss3=record['loss'],engineering_episode_sources=1,new_independent_sources=0,native_calls=0,behavior_evaluation=0,formal_training=False,student_behavior='NOT_MEASURED',work_unit_id=unit['contract_id']))
    else:raise ValueError('Only finite main or restore mode permitted')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['main','restore']);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.root,a.output,a.mode)
