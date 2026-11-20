from pathlib import Path
import numpy as np
from research.skill_recovery import common,rollout
from research.banked_rotation.runner import PairServer
from research.rotation_reference.runner import arrays_digest,seed_for
from research.banked_rotation import config as n26
from research.baseline_stability.compute import SeededServer
from research.fte_followup.recovery_validation import ResetGuard
from research.perception_lifecycle.probe import bound_release
from research.angular_supervision.runtime import Budget,progress,Paused
from research.angular_supervision.evaluation import forbidden_teacher
from research import lane_provenance
from . import config


def teacher_block(cfg,cell):
    query=cell['teacher_query']
    if common.sha256_file(query['query_file'])!=query['query_sha256']:raise ValueError('teacher first query SHA')
    receipt=common.read_json(query['receipt_file']);row=receipt['row']
    with np.load(query['query_file'],allow_pickle=False) as raw:a={k:raw[k] for k in raw.files}
    bank,_=common.episode_unit(cell['bank_run'],'bank',cell['bank_key'])
    if arrays_digest({k:a[k] for k in ('cam_top','cam_side','joint_state')})!=query['input_sha256'] or row['input_sha256']!=bank['input_sha256'] or row['physical_sha256']!=bank['physical_sha256']:raise ValueError('teacher input/physical bank identity')
    if row['teacher_seed']!=seed_for(n26.load(),cell,cell['cut_step']) or row['scheduler']!='DDPMScheduler' or row['nfe']!=100 or a['teacher_raw_chunk'].shape!=(16,2) or not np.array_equal(a['label'],a['teacher_raw_chunk'][1:7]):raise ValueError('teacher seed/raw16 slice identity')
    if query['valid_lanes']!=6 or not np.isfinite(a['label']).all():raise ValueError('teacher block not fully executed')
    return a['label'].astype(np.float64)


def transform(raw,step,teacher,cut):
    raw=np.asarray(raw,dtype=np.float64);teacher=np.asarray(teacher,dtype=np.float64)
    if raw.shape!=(6,2) or teacher.shape!=(6,2) or not np.isfinite(raw).all() or not np.isfinite(teacher).all():raise ValueError('invalid initial-block chunk')
    return teacher.copy() if step==cut else raw.copy()


def verify(a,teacher,cut):
    steps=a['captured_replan_steps'];raw=a['raw_predicted_chunks'];applied=a['captured_predicted_chunks']
    if raw.shape!=applied.shape or len(raw)!=len(steps) or list(steps).count(cut)!=1:raise ValueError('single cut capture required')
    for step,r,p in zip(steps,raw,applied):
        if not np.array_equal(transform(r,int(step),teacher,cut),p):raise ValueError('substitution beyond initial block or wrong source')
    if not np.array_equal(steps,np.arange(0,len(a['action_xy']),6)):raise ValueError('H6 cadence drift')
    proof=lane_provenance.reconcile(a)
    if not proof['matches']:raise ValueError('applied/executed action mismatch')
    return proof


class Server(PairServer):
    def __init__(self,*args,teacher,request_stop=False,**kwargs):
        super().__init__(*args,**kwargs);self.teacher_block=teacher;self.raw=[];self.request_stop=request_stop
    def chunk(self,window):
        step=self.calls*6;raw=super().chunk(window)
        self.raw.append(np.asarray(raw,dtype=np.float64).copy())
        applied=transform(raw,step,self.teacher_block,self.cell['cut_step'])
        if self.request_stop and step==self.cell['cut_step']+6:
            (self.run/'STOP').write_text('engineering STOP after teacher block, before subsequent student block\n',encoding='utf-8')
        return applied


def execute(cfg,run,*,request_stop=False):
    from spatial.backend import RealBackend
    run=Path(run)
    if request_stop and not run.is_relative_to(common.ROOT/'.runtime'):raise ValueError('STOP injection only in native run')
    budget=Budget(run,cfg['cap_hours']);backend=None;rows=[]
    try:
        for index,model in enumerate(cfg['models']):
            inner=None;path=cfg['endpoints'][model]['run'];pointer=common.read_json(Path(path)/'CHECKPOINT.json')['current']
            if pointer['sha256']!=cfg['endpoints'][model]['endpoint_sha256']:raise ValueError('fixed N27 endpoint changed')
            try:
                for cell in (cfg['states'] if index%2==0 else list(reversed(cfg['states']))):
                    budget.tick();block=teacher_block(cfg,cell);key=model+'|'+cell['id'];saved=common.episode_unit(run,'evaluation',key)
                    if saved:
                        row,a=saved;verify(a,block,cell['cut_step'])
                        if row['endpoint_sha256']!=pointer['sha256']:raise ValueError('saved endpoint changed')
                    else:
                        if backend is None:backend=RealBackend('cuda')
                        if inner is None:inner=SeededServer(cfg,path,'cuda')
                        source=common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])[1]
                        bank=common.episode_unit(cell['bank_run'],'bank',cell['bank_key'])
                        server=Server(cfg,run,dict(cell,model=model),'student',source,backend,budget,bank,forbidden_teacher,lambda:inner,teacher=block,request_stop=request_stop)
                        guard=ResetGuard(backend,cell['initial_state_sha256'])
                        def callback(event):
                            budget.tick();progress(run,'N28 one teacher block then student',episodes_done=len(rows),episodes_planned=cfg['episodes'],model=model,state_id=cell['id'],episode_step=event['step'])
                        callback,capture=lane_provenance.instrument(callback)
                        row,a=rollout.trajectory(guard,server,condition=common.condition_for_cell('home'),reset_seed=cell['seed'],inference_seed=1000000+cell['seed'],
                            mode='h6',horizon=6,executed_length=6,max_steps=cell['cut_step']+cfg['continuation_steps'],record_images=False,on_replan=callback)
                        if not row['valid'] or not server.cut:raise ValueError('cut bank not admitted')
                        a,_=lane_provenance.finalize(capture,a);a['raw_predicted_chunks']=np.asarray(server.raw)
                        proof=verify(a,block,cell['cut_step'])
                        a.update({'initial_physical__'+k:v for k,v in guard.initial.items()});a.update({'cut_physical__'+k:v for k,v in server.cut['physical'].items()})
                        row.update(model=model,state_id=cell['id'],endpoint_sha256=pointer['sha256'],cut_step=cell['cut_step'],
                            initial_state_sha256=guard.fingerprint,cut_physical_sha256=server.cut['sha'],first_policy_input_sha256=server.first_input_sha,
                            teacher_query_sha256=cell['teacher_query']['query_sha256'],camera_receipts=server.receipts,camera_health_all_valid=True,provenance=proof,
                            teacher_action_queries=0,substituted_blocks=1,capture_semantics='raw_predicted_chunks: saved prefix then actual student; captured_predicted_chunks: applied server output')
                        common.episode_unit(run,'evaluation',key,row=row,arrays=a)
                    rows.append(row);budget.tick();progress(run,'N28 one teacher block then student',episodes_done=len(rows),episodes_planned=cfg['episodes'])
            finally:
                if inner is not None and inner.teacher._server.backend is not None:bound_release(inner.teacher._server.backend);inner.teacher._server.backend=None
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'rows':rows,'episodes':len(rows),
            'reading':{'reading':'engineering_only'} if cfg.get('engineering_only') else config.decide(cfg,rows),
            'teacher_action_queries':0,'training_updates':0,'new_reset_states':0,'scope':cfg['scope'],'elapsed_time_is_advisory':True}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        if backend is not None:bound_release(backend)
        budget.account()
