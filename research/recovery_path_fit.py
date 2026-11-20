"""Fixed teacher-path fitting diagnostic; CUDA-only, no policy learning/rollout."""
import argparse
import time
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from research.skill_recovery import common, cycle_control, teacher_feature_bridge as bridge
from research.p1_closeout.contract import digest
from research.p1_closeout.runtime import Budget, Paused, progress
from research.action_effect.model import require_gpu, assert_cuda
from research.g2_diagnostic.control import status
from research.recovery_path_fit_gpu import session as gpu_session, POLICY as GPU_POLICY

PLAN = ROOT/'plans/20261014_recovery_path_fit'
REPORT = ROOT/'reports/recovery_path_fit_20261014'
RUN = ROOT/'runs/recovery_path_fit_20261014'
MODELS = ['control_6101', 'candidate_6101', 'candidate_6102', 'control_6102']
STEPS = list(range(600,648,6))


def sources():
    files = ['research/recovery_path_fit.py','research/recovery_path_fit_gpu.py','research/p1_closeout/pipeline.py',
        'research/p1_closeout/runtime.py','research/action_effect/model.py','research/g2_diagnostic/control.py',
        'research/p1_closeout/contract.py','research/followup_suite/resources.py',
        'src/spatial/runtime.py','src/spatial/core.py',
        'operations/recovery_path_fit/entry.ps1', 'research/recovery_learning/features.py',
        'research/recovery_learning/training.py']
    files += [p.name for p in ROOT.glob('*恢复路径拟合*.bat')]
    return {f:common.sha256_file(ROOT/f) for f in files} | common.runtime_source_identity()


def dataset():
    prior = ROOT/'runs/recovery_learning_20261012'
    receipt = common.read_json(prior/'features/RESULT.json')
    path = prior/'features/FEATURES.npz'
    if common.sha256_file(path)!=receipt['feature_sha256']: raise ValueError('N33 feature drift')
    with np.load(path,allow_pickle=False) as f: pool={k:f[k] for k in f.files}
    indices=np.flatnonzero(pool['reset_seeds']==20300005)
    support=common.read_json(ROOT/'reports/failure_recovery_20261012/SUPERVISION_MANIFEST.json')['samples']
    if len(indices)!=8 or [support[i]['step'] for i in indices]!=STEPS: raise ValueError('fixed eight B contexts required')
    a={k:pool[k][indices].copy() for k in ('z','labels','masks')}
    a['teacher_steps']=np.asarray(STEPS,dtype=np.int64)
    stats=bridge.ActionStats(common.read_json(ROOT/'runs/fte_bridge_20261007/ACTION_STATS.json'))
    physical=[]
    for j,i in enumerate(indices):
        s=support[i]
        if common.sha256_file(s['query_file'])!=s['query_sha256']: raise ValueError('teacher query drift')
        with np.load(s['query_file'],allow_pickle=False) as f:
            if not np.array_equal(f['label'],f['teacher_raw_chunk'][1:7]): raise ValueError('teacher serving slice')
            if not np.array_equal(stats.normalize(f['label']).astype(np.float32),a['labels'][j]): raise ValueError('normalized target mismatch')
            physical.append(f['label'].copy())
        mask=np.zeros((6,2),dtype=np.float32);mask[:s['valid_lanes']]=1
        if not np.array_equal(mask,a['masks'][j]): raise ValueError('terminal mask mismatch')
    a['target_physical']=np.asarray(physical,dtype=np.float32)
    if a['z'].shape!=(8,266) or int(a['masks'].sum())!=90: raise ValueError('fixed8/45 executed-lane data')
    return a,stats


def build_config():
    old=common.read_json(ROOT/'plans/20261012_recovery_learning/CONTRACT.json')
    if old['digest']!=digest({k:v for k,v in old.items() if k!='digest'}):raise ValueError('N33 contract digest')
    old_state=common.read_json(ROOT/'runs/recovery_learning_20261012/PIPELINE_STATE.json')
    if old_state['status']!='COMPLETE' or old_state['contract_digest']!=old['digest']: raise ValueError('closed N33 required')
    old_audit=common.read_json(ROOT/'reports/recovery_learning_20261012/N33_RAW_AUDIT.json')
    if old_audit['status']!='PASS' or old_audit['contract_digest']!=old['digest']:raise ValueError('N33 original audit required')
    for f,s in old['sources'].items():
        if common.sha256_file(ROOT/f)!=s:raise ValueError('N33 preserved source changed: '+f)
    if old['models']!=MODELS: raise ValueError('four fixed endpoints required')
    a,_=dataset();inputs={};checkpoints={};anchors={}
    def pin(p):
        p=Path(p);p=p if p.is_absolute() else ROOT/p;p=p.resolve();p.relative_to(ROOT)
        inputs[str(p.relative_to(ROOT))]=common.sha256_file(p);return p
    for f in ['plans/20261012_recovery_learning/CONTRACT.json','runs/recovery_learning_20261012/PIPELINE_STATE.json',
              'runs/recovery_learning_20261012/features/FEATURES.npz','runs/recovery_learning_20261012/features/RESULT.json',
              'runs/fte_bridge_20261007/ACTION_STATS.json','reports/failure_recovery_20261012/SUPERVISION_MANIFEST.json',
              'reports/recovery_learning_20261012/N33_RAW_AUDIT.json',
              'reports/n34_handoff_preparation_20261014/PREDICTION_AVAILABILITY_AUDIT.json',
              'webhelp/chatgpt_review/n34_priming_decision_20261014_v2/LOCAL_REVIEW.md']:
        pin(f)
    support=common.read_json(ROOT/'reports/failure_recovery_20261012/SUPERVISION_MANIFEST.json')['samples']
    for s in support:
        if s['reset_seed']==20300005:
            for k in ('query_file','receipt_file'):pin(s[k])
    for model in MODELS:
        folder=ROOT/'runs/recovery_learning_20261012/training'/model
        pointer=common.read_json(pin(folder/'CHECKPOINT.json'))['current'];p=pin(folder/pointer['file'])
        result=common.read_json(pin(folder/'RESULT.json'))
        if pointer['step']!=200 or result['contract_digest']!=old['digest'] or result['endpoint_sha256']!=common.sha256_file(p) or old_audit['endpoints'][model]['sha256']!=pointer['sha256']:raise ValueError('actual complete N33 endpoint')
        checkpoints[model]={'file':str(p.relative_to(ROOT)), 'sha256':pointer['sha256'],
            'identity':f"{old['digest']}|{model.split('_')[0]}|{model.split('_')[1]}"}
        key=model+'|candidate_6102|20300005|cut600';stem=__import__('hashlib').sha256(key.encode()).hexdigest()
        prefix=ROOT/'runs/recovery_learning_20261012/evaluation/units/evaluation'/stem
        rr=common.read_json(pin(prefix.with_suffix('.json')));pin(prefix.with_suffix('.npz'))
        if rr['arrays_sha256']!=common.sha256_file(prefix.with_suffix('.npz')) or rr['row']['endpoint_sha256']!=pointer['sha256']:raise ValueError('anchor drift')
        anchors[model]=str(prefix.with_suffix('.npz').relative_to(ROOT))
    return {'schema':'fixed-recovery-path-fit-v1','models':MODELS,'teacher_steps':STEPS,'feature_dim':266,
        'head':old['head'],'sources':sources(),'inputs':inputs,'checkpoints':checkpoints,'anchors':anchors,'gpu_policy':GPU_POLICY,
        'cap_seconds':120,'max_attempted_batches':4,'outputs_per_batch':8,'planned_H6_predictions':32,
        'precision':'float32; TF32 matmul disabled; inference_mode; unchanged head and stored conditioning',
        'first_cut_identity_tolerance_m':1e-6,'new_training_updates':0,'new_encoder_calls':0,'new_teacher_queries':0,
        'new_resets':0,'new_rollouts':0,'automatic_downstream':False,
        'phase_bins':{'initial':[600],'pre_motion':[606,612,618,624,630],'motion_onset':[636],'terminal':[642]},
        'scope':'eight correlated already-supervised teacher-path contexts; no independent confirmation or behavior gain'}


def validate(cfg):
    if cfg['digest']!=digest({k:v for k,v in cfg.items() if k!='digest'}):raise ValueError('contract drift')
    if cfg['sources']!=sources():raise ValueError('runtime source drift')
    for p,s in cfg['inputs'].items():
        if common.sha256_file(ROOT/p)!=s:raise ValueError('input drift: '+p)
    if cfg['models']!=MODELS or cfg['teacher_steps']!=STEPS or cfg['planned_H6_predictions']!=32:raise ValueError('fixed comparison drift')


def metrics(a,predicted,stats):
    if predicted.shape!=(8,6,2) or not np.isfinite(predicted).all():raise ValueError('prediction shape/finite')
    physical=stats.unnormalize(predicted).astype(np.float32);rows=[]
    for i,step in enumerate(a['teacher_steps']):
        valid=a['masks'][i].astype(bool);lanes=valid.all(1)
        delta=physical[i]-a['target_physical'][i]
        rows.append({'teacher_step':int(step),'valid_lanes':int(lanes.sum()),
            'first_lane_l2_mm':float(np.linalg.norm(delta[0])*1000),
            'legal_H6_normalized_coordinate_MAE':float(np.abs(predicted[i]-a['labels'][i])[valid].mean()),
            'legal_H6_mean_lane_target_l2_mm':float(np.linalg.norm(delta[lanes],axis=1).mean()*1000)})
    return physical,rows


def prediction_provider(cfg,a,model):
    import torch
    entry=cfg['checkpoints'][model];path=ROOT/entry['file']
    if common.sha256_file(path)!=entry['sha256']:raise ValueError('endpoint changed')
    saved=torch.load(path,map_location='cpu',weights_only=False)
    if saved['identity']!=entry['identity'] or saved['step']!=200:raise ValueError('endpoint identity')
    head=bridge.build_head(266,{'head':cfg['head']}).to(device='cuda:0',dtype=torch.float32)
    head.load_state_dict(saved['head'],strict=True);head.eval();head.requires_grad_(False)
    z=torch.as_tensor(a['z'],device='cuda:0',dtype=torch.float32);assert_cuda(head,z)
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode():out=head(z)
    if out.device.type!='cuda' or out.device.index!=0:raise ValueError('CUDA output required')
    torch.cuda.synchronize()
    return out.cpu().numpy()


def batch_loop(cfg,run,a,stats,provider,budget,*,pause_after=None,engineering=False):
    run=Path(run);results={}
    for index,model in enumerate(cfg['models']):
        budget.tick();p=run/(model+'.npz');receipt=run/(model+'.json');attempt=run/(model+'.ATTEMPT.json')
        if receipt.exists():
            rr=common.read_json(receipt)
            if rr['digest']!=cfg['digest'] or common.sha256_file(p)!=rr['sha256']:raise ValueError('committed batch drift')
            with np.load(p,allow_pickle=False) as f:pred=f['prediction'].copy()
        else:
            # No repeat of an uncertain inference; preserve the attempted32 ceiling.
            if attempt.exists():raise ValueError('uncommitted attempted batch; no implicit re-forward')
            if len(list(run.glob('*.ATTEMPT.json')))>=cfg['max_attempted_batches']:raise ValueError('fixed batch allowance exhausted')
            with attempt.open('x',encoding='utf-8') as f:
                __import__('json').dump({'digest':cfg['digest'],'model':model,'reserved_output_slots':8,'utc':common.now_utc()},f)
            pred=provider(cfg,a,model)
            physical,values=metrics(a,pred,stats)
            if not engineering:
                with np.load(ROOT/cfg['anchors'][model],allow_pickle=False) as f:
                    i=int(np.flatnonzero(f['captured_replan_steps']==600)[0]);anchor=f['captured_predicted_chunks'][i]
                if np.max(np.abs(physical[0]-anchor))>cfg['first_cut_identity_tolerance_m']:raise ValueError('batched GPU vs historical single-input anchor mismatch')
                validate(cfg)
            common.atomic_npz(p,prediction=pred,physical_prediction=physical,teacher_steps=a['teacher_steps'],masks=a['masks'])
            common.write_json(receipt,{'digest':cfg['digest'],'model':model,'sha256':common.sha256_file(p),'outputs':8})
        _,values=metrics(a,pred,stats);results[model]=values
        state=common.read_json(run/'PIPELINE_STATE.json');state['stages'][model]={'status':'COMPLETE','run':str(run),'sha256':common.sha256_file(p)}
        state.update(current_stage=model,current_run=str(run));common.write_json(run/'PIPELINE_STATE.json',state)
        progress(run,'fixed teacher-path inference',model=model,samples_done=8*(index+1),samples_planned=32)
        if pause_after==index+1:
            if not run.is_relative_to(ROOT/'.runtime'):raise ValueError('injected pause only in engineering run')
            cycle_control.request_pause(run,note='Synthetic qualification: pause after committed batch')
        budget.tick()
    return results


def execute(cfg,run=RUN,*,provider=prediction_provider,a=None,stats=None,pause_after=None,engineering=False):
    run=Path(run);state=common.read_json(run/'PIPELINE_STATE.json')
    if state['status']=='COMPLETE':raise ValueError('completed run retained')
    if not engineering:validate(cfg)
    with gpu_session(run):
        gpu=require_gpu();budget=Budget(run,cfg['cap_seconds']/3600.)
        state.update(status='RUNNING');common.write_json(run/'PIPELINE_STATE.json',state)
        try:
            import torch
            torch.cuda.reset_peak_memory_stats(0)
            budget.tick()
            if not engineering and gpu!=cfg['native_gpu']:raise ValueError('qualified CUDA runtime changed')
            if a is None:a,stats=dataset()
            values=batch_loop(cfg,run,a,stats,provider,budget,pause_after=pause_after,engineering=engineering)
            budget.tick()
            result={'status':'COMPLETE','contract_digest':cfg['digest'],'gpu':gpu,'records':values,
                'attempted_batches':len(list(run.glob('*.ATTEMPT.json'))),'distinct_H6_outputs':32,
                'elapsed_seconds':budget.state['spent_seconds'],'new_training_updates':0,'new_encoder_calls':0,
                'new_teacher_queries':0,'new_resets':0,'new_rollouts':0,'scope':cfg['scope'],
                'peak_torch_allocated_bytes':torch.cuda.max_memory_allocated(0),'peak_torch_reserved_bytes':torch.cuda.max_memory_reserved(0),
                'reading':'synthetic_engineering_only' if engineering else 'teacher_path_fit_diagnostic_only',
                'automatic_downstream':False}
            common.write_json(run/'RESULT.json',result)
            state=common.read_json(run/'PIPELINE_STATE.json')
            state.update(status='COMPLETE',result_sha256=common.sha256_file(run/'RESULT.json'),completed_utc=common.now_utc())
        except Paused as e:
            state=common.read_json(run/'PIPELINE_STATE.json');state.update(status='PAUSED',reason=str(e))
        except BaseException as e:
            state=common.read_json(run/'PIPELINE_STATE.json');state.update(status='FAILED',reason=f'{type(e).__name__}:{e}');raise
        finally:common.write_json(run/'PIPELINE_STATE.json',state)


def native(native_id):
    import re
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,32}',native_id):raise ValueError('simple engineering identity required')
    REPORT.mkdir(parents=True,exist_ok=True);proof=REPORT/('NATIVE_ACCEPTANCE_'+native_id+'.json')
    if proof.exists():raise ValueError('native receipt retained; use explicit new engineering identity')
    prefix=ROOT/'.runtime'/('recovery_path_fit_native_20261014_'+native_id)
    if prefix.exists():raise ValueError('engineering identity already exists')
    rng=np.random.default_rng(641034)
    a={'z':rng.normal(size=(8,266)).astype(np.float32),'labels':rng.normal(size=(8,6,2)).astype(np.float32),
       'masks':np.ones((8,6,2),dtype=np.float32),'teacher_steps':np.asarray(STEPS)}
    a['masks'][-1,3:]=0;a['target_physical']=(a['labels']+1)/2
    stats=bridge.ActionStats({'action':{'min':[0,0],'max':[1,1]}})
    cfg={'models':MODELS,'head':{'hidden':256},'max_attempted_batches':4,'cap_seconds':60,
         'scope':'synthetic engineering only; no project learner endpoints, features, labels or science result'}
    cfg['digest']=digest(cfg)
    def fake_provider(cfg,a,model):
        import torch
        torch.manual_seed(641034+MODELS.index(model));torch.backends.cuda.matmul.allow_tf32=False
        h=bridge.build_head(266,{'head':cfg['head']}).to('cuda:0');h.eval();h.requires_grad_(False)
        z=torch.as_tensor(a['z'],device='cuda:0');assert_cuda(h,z)
        with torch.inference_mode():out=h(z)
        torch.cuda.synchronize();return out.cpu().numpy()
    started=time.perf_counter()
    for name in ('continuous','split'):
        target=prefix/name;common.write_json(target/'PIPELINE_STATE.json',{'status':'READY','stages':{},'contract_digest':cfg['digest']})
        execute(cfg,target,provider=fake_provider,a=a,stats=stats,pause_after=1 if name=='split' else None,engineering=True)
    split=prefix/'split';before=common.sha256_file(split/(MODELS[0]+'.npz'));spent=common.read_json(split/'budget_ledger.json')['spent_seconds']
    if common.read_json(split/'PIPELINE_STATE.json')['status']!='PAUSED':raise ValueError('pause qualification failed')
    cycle_control.resume(split,note='Synthetic continuation qualification')
    execute(cfg,split,provider=fake_provider,a=a,stats=stats,engineering=True)
    for model in MODELS:
        with np.load(prefix/'continuous'/(model+'.npz'),allow_pickle=False) as a0,np.load(split/(model+'.npz'),allow_pickle=False) as a1:
            if a0.files!=a1.files or any(not np.array_equal(a0[k],a1[k]) for k in a0.files):raise ValueError('native resume differs')
    if before!=common.sha256_file(split/(MODELS[0]+'.npz')):raise ValueError('committed batch was overwritten')
    if common.read_json(split/'budget_ledger.json')['spent_seconds']<spent:raise ValueError('budget reset')
    common.write_json(proof,{'status':'PASS','sources':sources(),'native_id':native_id,
        'wall_seconds':time.perf_counter()-started,'gpu':common.read_json(split/'RESULT.json')['gpu'],
        'GPU_admission':common.read_json(split/'GPU_ADMISSION.json'),
        'peak_torch_reserved_bytes':common.read_json(split/'RESULT.json')['peak_torch_reserved_bytes'],
        'synthetic_H6_outputs':64,'scientific_project_endpoint_outputs':0,
        'checks':['real NVIDIA CUDA:0 placement','continuous vs pause/resume arrays exactly equal',
                  'committed first batch retained','four attempts per run, no duplicate inference','cumulative budget retained'],
        'scope':'engineering; formal trained-head forward not yet run'})
    print('SYNTHETIC CUDA QUALIFICATION PASS',proof)


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('action',choices=['native','prepare','launch','run','resume','pause','status','monitor','audit'])
    p.add_argument('--native-id',default='v1');p.add_argument('--user-note');p.add_argument('--detach',action='store_true');p.add_argument('--once',action='store_true');args=p.parse_args(argv)
    if args.action=='native':return native(args.native_id)
    if args.action=='prepare':
        if (PLAN/'CONTRACT.json').exists() or (RUN/'PIPELINE_STATE.json').exists():raise ValueError('existing preparation retained')
        cfg=build_config();proofpath=REPORT/('NATIVE_ACCEPTANCE_'+args.native_id+'.json');proof=common.read_json(proofpath)
        if proof['status']!='PASS' or proof['sources']!=sources():raise ValueError('native/source mismatch')
        cfg['inputs'][str(proofpath.relative_to(ROOT))]=common.sha256_file(proofpath);cfg['native_gpu']=proof['gpu'];cfg['digest']=digest(cfg)
        common.write_json(PLAN/'CONTRACT.json',cfg);common.write_json(RUN/'PIPELINE_STATE.json',{'status':'READY','contract_digest':cfg['digest'],'stages':{},'current_run':str(RUN),'current_stage':'four fixed inference batches'})
        print({'status':'PREPARED_NOT_LAUNCHED','digest':cfg['digest']});return
    if args.action=='status':print(status(RUN));return
    if args.action=='monitor':
        from research.p1_closeout.monitor import main as monitor
        return monitor(['--run',str(RUN)]+(['--once'] if args.once else []))
    if args.action=='pause':
        if status(RUN)['status'] in ('COMPLETE','READY','PREPARED_NOT_LAUNCHED'):raise ValueError('no running work to pause')
        return cycle_control.request_pause(RUN,note='User requested fixed inference pause')
    cfg=common.read_json(PLAN/'CONTRACT.json');validate(cfg)
    if args.action=='audit':return audit(cfg)
    if not args.user_note:raise ValueError('specific user execution instruction required; flags do not supply authorization')
    if args.action in ('launch','resume'):
        import psutil
        with common.worker_session(RUN/'dispatch',stage='fixed inference launch reservation'):
            st=status(RUN)
            if st['status'] not in (['READY'] if args.action=='launch' else ['PAUSED','FAILED']) or any(st[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('only inactive unfinished exact run can dispatch')
            if (ROOT/'STOP').exists() or (RUN/'BUDGET_EXHAUSTED.json').exists():raise ValueError('STOP/budget retained')
            if args.action=='resume' and ((RUN/'STOP').exists() or (RUN/'PAUSE_REQUEST.json').exists()):cycle_control.resume(RUN,note=args.user_note)
            common.write_json(RUN/'AUTHORIZATION.json',{'user_note':args.user_note,'digest':cfg['digest'],'scope':cfg['scope']})
            state=common.read_json(RUN/'PIPELINE_STATE.json');state.update(status='STARTING');common.write_json(RUN/'PIPELINE_STATE.json',state)
            common.detach_entry('research.p1_closeout.pipeline',['recovery-path-fit','run','--user-note',args.user_note,'--detach'],RUN)
            d=common.read_json(RUN/'DISPATCH.json');d['created']=psutil.Process(d['pid']).create_time();common.write_json(RUN/'DISPATCH.json',d)
        return
    try:execute(cfg)
    except BaseException as e:
        if not common.owner_alive(RUN):
            s=common.read_json(RUN/'PIPELINE_STATE.json')
            if s['status']!='COMPLETE':s.update(status='FAILED',reason=f'{type(e).__name__}:{e}');common.write_json(RUN/'PIPELINE_STATE.json',s)
        raise


def audit(cfg):
    a,stats=dataset();records={};paths={}
    if common.read_json(RUN/'PIPELINE_STATE.json')['status']!='COMPLETE' or common.owner_alive(RUN):raise ValueError('complete released run required')
    for model in MODELS:
        p=RUN/(model+'.npz');rr=common.read_json(RUN/(model+'.json'))
        if rr['digest']!=cfg['digest'] or common.sha256_file(p)!=rr['sha256']:raise ValueError('batch integrity')
        with np.load(p,allow_pickle=False) as f:
            physical,records[model]=metrics(a,f['prediction'],stats)
            if not np.array_equal(physical,f['physical_prediction']) or not np.array_equal(a['masks'],f['masks']):raise ValueError('saved physical/mask mismatch')
        paths[model]=common.sha256_file(p)
    result=common.read_json(RUN/'RESULT.json')
    if records!=result['records'] or result['attempted_batches']!=4 or len(list(RUN.glob('*.ATTEMPT.json')))!=4:raise ValueError('aggregate/attempt discrepancy')
    common.write_json(REPORT/'SAVED_ARRAY_AUDIT.json',{'status':'PASS','contract_digest':cfg['digest'],'result_sha256':common.sha256_file(RUN/'RESULT.json'),'batches':paths,'records':records,'H6_outputs':32,'new_forward':0,'independent_confirmation':False})
    print('FIXED FIT SAVED ARRAY AUDIT PASS')


if __name__=='__main__':main()
