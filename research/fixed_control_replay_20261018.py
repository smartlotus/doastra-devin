"""Finite32forward current-path replay; no simulator or training."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research import geometry_auxiliary_20261018 as aux
from research import relative_geometry_20261017 as g
from research import relative_geometry_aligned_20261018 as aligned
from research import relative_geometry_io_recovery_20261018 as robust
from research.readout_full_cost_20261017 import load_arrays
from research.skill_recovery import teacher_feature_bridge as bridge,common

PLAN=ROOT/'plans/20261018_fixed_control_replay'
RUN=ROOT/'runs/fixed_control_replay_20261018'
REPORT=ROOT/'reports/fixed_control_replay_20261018'
CAP_BYTES=128*1024**2
CAP_S=180
atomic=robust.atomic


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return aux.runtime.data.sha(p)


def flags(torch):
    return dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        conv_tf32=torch.backends.cudnn.allow_tf32,matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        matmul_precision=torch.get_float32_matmul_precision(),benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,algorithms_deterministic=torch.are_deterministic_algorithms_enabled(),
        default_dtype=str(torch.get_default_dtype()))


def rng_hash(torch):
    h=hashlib.sha256(torch.get_rng_state().numpy().tobytes())
    for state in torch.cuda.get_rng_state_all():h.update(state.cpu().numpy().tobytes())
    return h.hexdigest()


def prepare():
    started=time.monotonic()
    if (PLAN/'CONTRACT.json').exists():raise FileExistsError('Preserve replay contract')
    windows=read(ROOT/'plans/20261017_readout_pilot_preparation/FULL_CACHE_CONTRACT.json')['train_windows']
    selected=[dict(index=i,**windows[i]) for i in (0,31)]
    files={Path(__file__),ROOT/'scripts/run.ps1',ROOT/'plans/20261017_readout_pilot_preparation/FULL_CACHE_CONTRACT.json',
           ROOT/'reports/geometry_auxiliary_baseline_20261018/REPRODUCIBILITY_SCOPE_AUDIT.json'}
    baseline=read(aux.PLAN/'CONTRACT.json')
    files.update(Path(p) for p in baseline['source_manifest'])
    for item in selected:
        files.update(Path(item['folder'])/n for n in ('cam_top.npy','cam_side.npy','joint_state.npy'))
    for source in (6101,6102):
        files.add(aux.PARENT/f'control_{source}_step3000.pt')
        files.add(aux.RUN/f'control_{source}_step3000.pt')
    files.add(ROOT/'data/standalone_fte_20261017/policy_preprocessor.json')
    files.add(ROOT/'data/standalone_fte_20261017/policy_preprocessor_step_3_normalizer_processor.safetensors')
    PLAN.mkdir(parents=True,exist_ok=True);RUN.mkdir(exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    c=dict(authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; Astra fixedinput current-path replay',
        sources=[6101,6102],windows=selected,fresh_processes=2,construction_orders=[['P','A'],['A','P']],
        source_order=[6101,6102],call_order=['P','A'],repeats=2,
        forward_cap=32,total_activity_cap_s=180,persistent_bytes=CAP_BYTES,physics=0,render=0,teacher=0,newroot=0,optimizer=0,
        scope='Present puremodel serving paths on current fixed inputs; not reconstruction of historical online RGB or process context.',
        qualification='No warmup/profile/constructor forwards; everyforward reserved. Hooks only snapshot data/RNG and returnNone, do not mutate.',
        prediction='First differing saved layer distinguishes currently observed processing/backbone/coords/head/physical-output differences; allsame does not prove historical bugfixed.',
        source_sha256={str(p):sha(p) for p in sorted(files)},preparation_s=time.monotonic()-started)
    c['contract_sha256']=aux.runtime.digest(c);atomic(PLAN/'CONTRACT.json',c)
    atomic(RUN/'BUDGET.json',dict(status='PREPARED',contract_digest=c['contract_sha256'],charged_activity_s=c['preparation_s'],reserved_forwards=0,pending=None,completed_processes=[]))
    print(json.dumps(dict(prepared=True,contract=c['contract_sha256'],inputs=len(files),preparation_s=c['preparation_s'])))


class Ledger:
    def __init__(self,c):
        self.c=c;self.path=RUN/'BUDGET.json';self.last=time.monotonic();self.state=read(self.path)
    def tick(self):
        now=time.monotonic();self.state['charged_activity_s']+=now-self.last;self.last=now
        atomic(self.path,self.state)
        if self.state['charged_activity_s']>=180:raise TimeoutError('180s activity cap, no retry')
        used=sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())
        if used+6*1024**2>CAP_BYTES:raise RuntimeError('128MiB storage cap including nextcall temporary')
        if (ROOT/'STOP').exists() or (RUN/'STOP').exists():raise RuntimeError('STOP; no automatic replay')
    def reserve(self,key):
        self.tick()
        if self.state['pending'] is not None:raise RuntimeError('Prior reserved forward UNKNOWN; no replay')
        if self.state['reserved_forwards']>=32:raise RuntimeError('32forward cap')
        self.state['reserved_forwards']+=1;self.state['pending']=key;atomic(self.path,self.state)
    def commit(self):self.state['pending']=None;self.tick()


def child(index):
    import torch
    from research.readout_recovery_20261017 import tensor_hash
    c=read(PLAN/'CONTRACT.json');ledger=Ledger(c);ledger.state['status']='RUNNING';ledger.tick()
    aux.g.verify_sources(c['source_sha256'])
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=False
    # CUDA initialization and RNG inspection are not modelforward calls.
    torch.cuda.init()
    manifest=read(g.assets.OUT/'BACKBONE_ASSET_MANIFEST.json')
    meta=dict(process=index,pid=os.getpid(),order=c['construction_orders'][index],initial_flags=flags(torch),models={},calls=[],
        driver=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True).strip(),
        environment={k:os.environ.get(k) for k in ('CUBLAS_WORKSPACE_CONFIG','CUDA_VISIBLE_DEVICES','NVIDIA_TF32_OVERRIDE')})
    snapshots={};active={};count={'backbone':0,'head':0}
    def snapshot(key,value):
        snapshots[key]=value.detach().cpu().numpy().copy()
        active.setdefault('tensors',{})[key]=dict(shape=list(value.shape),stride=list(value.stride()),dtype=str(value.dtype),device=str(value.device))
    def hook(key,is_head=False):
        def capture(module,args,output):
            before=rng_hash(torch)
            if key=='backbone':count['backbone']+=1;snapshot('processed_images',args[0])
            if is_head:count['head']+=1;snapshot('head_input',args[0])
            snapshot(key,output)
            assert before==rng_hash(torch),'Snapshot hook changed RNG'
            return None
        return capture
    for source in (6101,6102):
        paths={}
        for route in c['construction_orders'][index]:
            before=flags(torch)
            server=aligned.AlignedServer('task','spatial',source,manifest)
            if route=='P':
                head=g.build('control',source)
                state=torch.load(aux.PARENT/f'control_{source}_step3000.pt',map_location='cpu',weights_only=False)['head']
                head.load_state_dict(state)
            else:
                head=aux.build(source)
                state=torch.load(aux.RUN/f'control_{source}_step3000.pt',map_location='cpu',weights_only=False)['head']
                head.load_state_dict(state)
            head=head.cuda().eval();head.requires_grad_(False);server.readout.eval();server.readout.requires_grad_(False)
            handles=[server.backbone.register_forward_hook(hook('backbone')),
                     server.readout[0].register_forward_hook(hook('coords')),
                     head.register_forward_hook(hook('normalized_action',is_head=True))]
            paths[route]=(server,head,handles)
            policy=head if route=='P' else head.policy
            meta['models'][f'{source}_{route}']=dict(flags_before_constructor=before,flags_after_constructor=flags(torch),
                backbone_state_sha256=tensor_hash(server.backbone.state_dict()),readout_state_sha256=tensor_hash(server.readout[0].state_dict()),
                action_state_sha256=tensor_hash(policy.state_dict()),module_structure=str(head),
                training_modules=[k for k,m in head.named_modules() if m.training],
                camera_order=server.camera_order,action_stats=server.stats.document,
                input_normalizer_sha256=sha(ROOT/'data/standalone_fte_20261017/policy_preprocessor_step_3_normalizer_processor.safetensors'))
        assert meta['models'][f'{source}_P']['action_state_sha256']==meta['models'][f'{source}_A']['action_state_sha256']
        for item in c['windows']:
            arrays=load_arrays(item['folder']);window=bridge.window_observation(arrays,item['anchor'])
            for repeat in range(2):
                for route in ('P','A'):
                    key=f'p{index}_s{source}_w{item["index"]}_r{repeat}_{route}'
                    ledger.reserve(key);server,head,_=paths[route]
                    snapshots.clear();active.clear()
                    for frame_no,frame in enumerate(window):
                        for camera in ('cam_top','cam_side'):snapshots[f'raw_{frame_no}_{camera}']=np.array(frame[camera],copy=True)
                        snapshots[f'raw_{frame_no}_joint']=np.array([frame[k] for k in common.STATE_NAMES],dtype=np.float32)
                    rng=rng_hash(torch);actual_flags=flags(torch);before_count=dict(count)
                    with torch.inference_mode():
                        images,state=server.prepare_window(window);snapshot('processed_state',state)
                        coords=server.readout[0](server.backbone(images)).reshape(1,4,32,2)
                        x=g.features(coords,state.reshape(1,2,5),'control')
                        normalized=head(x)
                        physical=server.stats.unnormalize(normalized.cpu().numpy())[0]
                    snapshots['physical_action']=physical.copy()
                    assert count['backbone']==before_count['backbone']+1 and count['head']==before_count['head']+1
                    assert rng==rng_hash(torch),'Inference altered RNG on this fixedinput'
                    target=RUN/f'{key}.npz';temp=target.with_name(target.name+'.'+uuid.uuid4().hex+'.tmp')
                    with temp.open('xb') as f:np.savez_compressed(f,**snapshots);f.flush();os.fsync(f.fileno())
                    robust.replace(temp,target)
                    meta['calls'].append(dict(key=key,source=source,window=item['index'],repeat=repeat,route=route,
                        flags_before=actual_flags,rng_sha256_before=rng,rng_sha256_after=rng_hash(torch),
                        tensors=copy_dict(active.get('tensors',{})),arrays_sha256=sha(target),file_bytes=target.stat().st_size))
                    ledger.commit()
        for server,head,handles in paths.values():
            for h in handles:h.remove()
        del paths;torch.cuda.empty_cache()
    assert count['backbone']==count['head']==16
    meta['actual_forward_calls']=16;atomic(RUN/f'PROCESS_{index}.json',meta)
    ledger.state['completed_processes'].append(index);ledger.tick()


def copy_dict(value):return json.loads(json.dumps(value))


def compare(c):
    order=['raw_0_cam_top','raw_0_cam_side','raw_0_joint','raw_1_cam_top','raw_1_cam_side','raw_1_joint',
           'processed_images','processed_state','backbone','coords','head_input','normalized_action','physical_action']
    def pair(a,b,label):
        values=[]
        with np.load(RUN/f'{a}.npz',allow_pickle=False) as x,np.load(RUN/f'{b}.npz',allow_pickle=False) as y:
            for key in order:
                assert x[key].shape==y[key].shape
                delta=abs(x[key].astype(np.float64)-y[key].astype(np.float64))
                values.append(dict(layer=key,exact=bool(np.array_equal(x[key],y[key])),maxabs=float(delta.max()),
                    relative_linf=float(delta.max()/max(float(abs(x[key].astype(np.float64)).max()),1e-30))))
        return dict(label=label,left=a,right=b,earliest_difference=next((v['layer'] for v in values if not v['exact']),None),layers=values)
    comparisons=[]
    for source in (6101,6102):
        for window in (0,31):
            for process in (0,1):
                for repeat in (0,1):
                    comparisons.append(pair(f'p{process}_s{source}_w{window}_r{repeat}_P',f'p{process}_s{source}_w{window}_r{repeat}_A','sameprocess_paths'))
                for route in ('P','A'):
                    comparisons.append(pair(f'p{process}_s{source}_w{window}_r0_{route}',f'p{process}_s{source}_w{window}_r1_{route}','sameinstance_repeat'))
            for route in ('P','A'):
                for repeat in (0,1):
                    comparisons.append(pair(f'p0_s{source}_w{window}_r{repeat}_{route}',f'p1_s{source}_w{window}_r{repeat}_{route}','freshprocess_construction_order'))
    same=all(v['earliest_difference'] is None for v in comparisons)
    return dict(all_layer_arrays_exact=same,comparisons=comparisons,
        reading='CURRENT_FIXED_INPUTS_DO_NOT_REPRODUCE_ARCHIVED_DIFFERENCE' if same else 'CURRENT_LAYER_DIFFERENCE_OBSERVED',
        historical_cause_identified=False,
        limits=['Only two existing trainwindows, bothsource conditions; not historical online RGB reconstruction.',
                'Construction order and freshprocess context are confounded; no universal numerical equivalence claim.',
                'No new training, simulator, renderer, expert or independent root.'])


def run():
    c=read(PLAN/'CONTRACT.json');state=read(RUN/'BUDGET.json')
    if state['status']!='PREPARED' or state['reserved_forwards'] or state['pending']:raise ValueError('No replay of partial or completed diagnostic')
    started=time.monotonic();REPORT.mkdir(exist_ok=True)
    with common.worker_session(RUN,stage='fixedinput-replay32',device='cuda'):
        try:
            for process in (0,1):
                before=time.monotonic()
                log=RUN/f'PROCESS_{process}.log'
                remaining=max(1.,180-read(RUN/'BUDGET.json')['charged_activity_s'])
                with log.open('x',encoding='utf8') as f:
                    child_result=subprocess.run([sys.executable,'-u','-B',str(Path(__file__)),'child','--process',str(process)],
                        cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=remaining)
                state=read(RUN/'BUDGET.json')
                # Charge full actual child walltime, including imports, once.
                prior_charged=state['charged_activity_s']
                state['charged_activity_s']=c['preparation_s']+time.monotonic()-started
                state.setdefault('child_charged_activities',[]).append(dict(process=process,measured_wall_s=time.monotonic()-before,previous_child_ledger_s=prior_charged))
                atomic(RUN/'BUDGET.json',state)
                if child_result.returncode:raise RuntimeError(f'Freshprocess{process}failed; no retry. See{log}')
                if state['charged_activity_s']>=180:raise TimeoutError('180s cap')
            result=compare(c);state=read(RUN/'BUDGET.json')
            if state['reserved_forwards']!=32 or state['pending'] or state['completed_processes']!=[0,1]:raise ValueError('Forward accounting differs')
            state.update(status='COMPLETE',charged_activity_s=c['preparation_s']+time.monotonic()-started)
            if state['charged_activity_s']>=180:raise TimeoutError('180s cap')
            size=sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())
            if size>=CAP_BYTES:raise RuntimeError('128MiB cap')
            atomic(RUN/'BUDGET.json',state)
            result.update(status='COMPLETE',contract_digest=c['contract_sha256'],forwards=32,activity_s=state['charged_activity_s'],persistent_bytes=size)
            atomic(RUN/'RESULT.json',result);atomic(REPORT/'RESULT.json',result)
            print(json.dumps({k:result[k] for k in ('status','reading','forwards','activity_s','persistent_bytes','all_layer_arrays_exact')}))
        except BaseException as error:
            state=read(RUN/'BUDGET.json');state.update(status='INCOMPLETE',charged_activity_s=c['preparation_s']+time.monotonic()-started)
            atomic(RUN/'BUDGET.json',state);atomic(RUN/'INCOMPLETE.json',dict(type=type(error).__name__,error=str(error),no_retry=True));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','child']);p.add_argument('--process',type=int,choices=[0,1]);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='child':child(a.process)
    else:run()
