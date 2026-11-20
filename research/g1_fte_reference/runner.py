from pathlib import Path
import numpy as np
from research.skill_recovery import common,rollout,teacher_feature_bridge as bridge
from research.fte_followup.recovery_validation import ResetGuard,paired_effect
from research.angular_supervision.runtime import Budget,Paused,progress
from research.shared_cut.runner import dedicated_backends
from research.perception_lifecycle.probe import bound_release,camera_stats
from research.action_effect.model import require_gpu,assert_cuda
from research import lane_provenance
from . import config

class Server:
    def __init__(self,cfg,name,run):
        import torch
        self.torch=torch;self.cfg=cfg;self.run=Path(run);self.trace=[];self.gpu=require_gpu()
        entry=cfg['endpoints'][name.rsplit('_',1)[1]];source=Path(entry['run'])
        if common.sha256_file(entry['file'])!=entry['sha256']:raise ValueError('FTE reference endpoint differs')
        document=common.read_json(source/'BRIDGE_CONFIG.json');self.head=bridge.build_head(266,document).to('cuda:0')
        payload=torch.load(entry['file'],map_location='cpu',weights_only=False)
        if payload['step']!=3000:raise ValueError('not original FTE3000 endpoint')
        self.head.load_state_dict(payload['head']);self.head.eval();self.head.requires_grad_(False)
        self.stats=bridge.ActionStats(common.read_json(source/'ACTION_STATS.json'))
        self.teacher=bridge.TeacherConditioningServer(bridge.load_protocol(),device='cuda:0');self.teacher.load()
    def chunk(self,window):
        p=self.run/'CALLS.json';calls=common.read_json(p)['attempted'] if p.exists() else 0
        if calls>=self.cfg['max_forward_attempts']:raise Paused('fixed reference forward ceiling')
        common.write_json(p,{'attempted':calls+1});z=self.teacher.conditioning(window)
        with self.torch.inference_mode():
            x=self.torch.as_tensor(z,device='cuda:0')[None];assert_cuda(self.head,x);n=self.head(x)[0].cpu().numpy()
        out=self.stats.unnormalize(n).astype(np.float32)
        if out.shape!=(6,2) or not np.isfinite(out).all():raise ValueError('invalid FTE reference action')
        self.trace.append({'z':z.copy(),'normalized':n.copy(),'out':out.copy()});return out
    def synchronize(self):self.torch.cuda.synchronize()
    def close(self):
        if self.teacher._server.backend is not None:bound_release(self.teacher._server.backend);self.teacher._server.backend=None
        self.head.cpu();del self.head;self.torch.cuda.empty_cache()

def decide(cfg,rows):
    if cfg.get('engineering_only'):return {},'engineering_only'
    anchor=common.read_json(config.ANCHOR/'RESULT.json')['rows'];effects={}
    for s in (6101,6102):
        effects[str(s)]=paired_effect([r for r in rows if r['model']==f'fte_{s}'],[r for r in anchor if r['model']==f'component_center_{s}'])
    previous=0.
    for i,k in enumerate(sorted(effects,key=lambda k:effects[k]['exact_two_sided_mcnemar_p'])):
        previous=max(previous,min(1.,(2-i)*effects[k]['exact_two_sided_mcnemar_p']));effects[k]['holm_two_contrast_p']=previous
    if all(v['paired_bootstrap_95_percent_interval_pp'][0]>0 for v in effects.values()):reading='mixture_center_advantage_over_fte'
    elif all(v['paired_bootstrap_95_percent_interval_pp'][1]<0 for v in effects.values()):reading='fte_advantage_over_mixture_center'
    else:reading='baseline_recipe_advantage_unresolved'
    return effects,reading

def execute(cfg,run,pause_after=None):
    run=Path(run);budget=Budget(run,1.);rows=[];backend=server=None;identities=[]
    if pause_after is not None and not run.is_relative_to(config.ROOT/'.runtime'):raise ValueError('native pause injection only')
    try:
        with dedicated_backends() as identities:
            from spatial.backend import RealBackend
            for name in cfg['models']:
                for reset in cfg['resets']:
                    key=f'{name}|home|{reset["seed"]}';saved=common.episode_unit(run,'evaluation',key)
                    if saved:
                        if saved[0]['contract_digest']!=cfg['digest'] or not lane_provenance.reconcile(saved[1])['matches']:raise ValueError('committed reference unit differs')
                        rows.append(saved[0]);continue
                    budget.tick();calls=common.read_json(run/'CALLS.json')['attempted'] if (run/'CALLS.json').exists() else 0
                    if calls-sum(r['policy_generations'] for r in rows)>cfg['replay_allowance']:raise Paused('reference replay allowance exhausted')
                    backend=RealBackend('cuda:0')
                    if server is None:server=Server(cfg,name,run)
                    server.trace=[];receipts=[];guard=ResetGuard(backend,reset['initial_state_sha256'])
                    class Observed:
                        def synchronize(self):server.synchronize()
                        def chunk(self,window):
                            budget.tick();r=[{c:camera_stats(f[c],cfg['camera_health']) for c in ('cam_top','cam_side')} for f in window]
                            if not all(x['healthy'] for f in r for x in f.values()):raise ValueError('unhealthy reference camera')
                            receipts.append(r);return server.chunk(window)
                    def callback(event):budget.tick();progress(run,'G1 contemporaneous FTE reference',model=name,reset_seed=reset['seed'],episode_step=event['step'],episodes_done=len(rows),episodes_planned=cfg['episodes'])
                    callback,capture=lane_provenance.instrument(callback)
                    row,a=rollout.trajectory(guard,Observed(),condition=common.condition_for_cell('home'),reset_seed=reset['seed'],inference_seed=1000000+reset['seed'],mode='h6',horizon=6,executed_length=6,max_steps=cfg['max_steps'],on_replan=callback)
                    if not row['valid']:raise ValueError('reference reset invalid')
                    a,proof=lane_provenance.finalize(capture,a)
                    for k in ('z','normalized','out'):a['reference_'+k]=np.asarray([r[k] for r in server.trace])
                    a.update({'initial_physical__'+k:v for k,v in guard.initial.items()})
                    row.update(model=name,contract_digest=cfg['digest'],initial_state_sha256=guard.fingerprint,endpoint_sha256=cfg['endpoints'][name.rsplit('_',1)[1]]['sha256'],policy_generations=len(server.trace),camera_receipts=receipts,provenance=proof,teacher_queries=0,optimizer_updates=0)
                    common.episode_unit(run,'evaluation',key,row=row,arrays=a);rows.append(row);bound_release(backend);backend=None
                    progress(run,'G1 contemporaneous FTE reference',episodes_done=len(rows),episodes_planned=cfg['episodes'])
                    if len(rows)==pause_after:common.write_json(run/'STOP',{'reason':'native committed-unit pause'})
                    budget.tick()
                server.close();server=None
        effects,reading=decide(cfg,rows);result={'status':'COMPLETE','contract_digest':cfg['digest'],'episodes':len(rows),'rows':rows,'effects':effects,'reading':reading,'attempted_calls':common.read_json(run/'CALLS.json')['attempted'],'optimizer_updates':0,'teacher_queries':0}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        if server is not None:server.close()
        if backend is not None:bound_release(backend)
        old=common.read_json(run/'GPU_RECEIPTS.json') if (run/'GPU_RECEIPTS.json').exists() else []
        common.write_json(run/'GPU_RECEIPTS.json',old+identities);budget.account()
