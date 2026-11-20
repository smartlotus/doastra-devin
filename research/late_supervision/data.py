from pathlib import Path
import numpy as np
from research.skill_recovery import common,rollout,teacher_feature_bridge as bridge
from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state
from research.perception_lifecycle.probe import bound_release,camera_stats
from research.teacher_reachability.evaluate import reserve_query
from research.p1_closeout.runtime import Budget,progress
from research import lane_provenance

def query_window(data):
    return [{'cam_top':data['cam_top'][i].copy(),'cam_side':data['cam_side'][i].copy(),
        **{key:float(data['joint_state'][i,j]) for j,key in enumerate(common.STATE_NAMES)}} for i in range(2)]

class Collector:
    def __init__(self,cfg,run,teacher,source,seed):self.cfg=cfg;self.run=Path(run);self.teacher=teacher;self.source=source;self.seed=seed;self.calls=0;self.queries=[];self.cameras=[]
    def chunk(self,window):
        step=self.calls*6;self.calls+=1
        receipt=[{c:camera_stats(f[c],self.cfg['camera_health']) for c in ('cam_top','cam_side')} for f in window]
        if not all(v['healthy'] for f in receipt for v in f.values()):raise ValueError('N15 collection unhealthy camera')
        self.cameras.append(receipt)
        if step<self.cfg['prefix_steps']:return self.source['action_xy'][step:step+6].copy()
        ledger=reserve_query(self.run,self.cfg);attempt=ledger['attempted_calls']
        images={c:np.stack([f[c] for f in window]).copy() for c in ('cam_top','cam_side')}
        joint=np.asarray([[f[k] for k in common.STATE_NAMES] for f in window],dtype=np.float32)
        private=[dict(f,cam_top=np.asarray(f['cam_top']).copy(),cam_side=np.asarray(f['cam_side']).copy()) for f in window]
        teacher_seed=int(self.teacher.server.torch.randint(0,2**31-1,()).item())
        raw=np.asarray(self.teacher.server.chunk(private,teacher_seed),dtype=np.float32)
        if raw.shape!=(16,2) or not np.isfinite(raw).all():raise ValueError('N15 raw teacher shape/finite failure')
        file=f'queries/attempt_{attempt:04d}.npz';path=self.run/file
        if path.exists():raise ValueError('N15 refuses attempted query overwrite')
        common.atomic_npz(path,teacher_raw_chunk=raw,label=raw[1:7],joint_state=joint,**images)
        q={'attempt':attempt,'step':step,'reset_seed':self.seed,'teacher_seed':teacher_seed,'file':file,'sha256':common.sha256_file(path)}
        common.write_json(path.with_suffix('.json'),q);self.queries.append(q)
        return raw[1:7]
    def synchronize(self):self.teacher.synchronize()

def qualify(cfg,rows):
    if len(rows)!=len(cfg['selection']) or any(not r['valid'] or not r['success'] for r in rows):return False
    return sum(sum(q['eligible'] for q in r['queries']) for r in rows)>=cfg['minimum_eligible_labels']

def collect(cfg,run,*,backend_factory=None,teacher_factory=None,trajectory=None,stop_after=None):
    from spatial.backend import RealBackend
    from research.p1_closeout.runtime import Paused
    run=Path(run);budget=Budget(run,cfg['caps_hours']['collect']);budget.tick();backend=teacher=None;rows=[]
    try:
        for entry in cfg['selection']:
            budget.tick();key=str(entry['seed']);saved=common.episode_unit(run,'collection',key)
            if saved:
                verify_collection_unit(cfg,run,*saved,entry);rows.append(saved[0]);continue
            if backend is None:
                backend=(backend_factory or RealBackend)('cuda');teacher=(teacher_factory or rollout.TeacherSixServer)('cuda')
            source=common.episode_unit(entry['source_run'],'relabel',entry['source_key'])[1]
            server=Collector(cfg,run,teacher,source,entry['seed']);late={}
            def callback(event):
                budget.tick();step=event['step']
                progress(run,'N15 teacher recovery data',episodes_done=len(rows),episodes_planned=len(cfg['selection']),seed=entry['seed'],episode_step=step)
                if step<=cfg['prefix_steps']:
                    for field in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
                        if not np.allclose(event['truth'][field],source[field][step],atol=cfg['prefix_tolerance'],rtol=0):raise ValueError('N15 prefix dynamics mismatch')
                if step==cfg['prefix_steps']:
                    sha,physical=physical_initial_state(backend)
                    hashes=[{k:v['sha256'] for k,v in f.items()} for f in server.cameras[-1]]
                    if sha!=entry['late_state_sha256'] or hashes!=entry['late_camera_sha256']:raise ValueError('N15 N14 late-state input drift')
                    late.update(sha=sha,physical=physical)
            callback,capture=lane_provenance.instrument(callback)
            guard=ResetGuard(backend,entry['initial_state_sha256'])
            row,arrays=(trajectory or rollout.trajectory)(guard,server,condition=common.condition_for_cell('home'),reset_seed=entry['seed'],inference_seed=1000000+entry['seed'],
                mode='h6',horizon=6,executed_length=6,max_steps=cfg['max_steps'],record_images=False,on_replan=callback)
            if not late or not row['valid']:raise ValueError('N15 collection missing late state')
            arrays,proof=lane_provenance.finalize(capture,arrays)
            for q in server.queries:q['eligible']=q['step']+6<=row['steps']
            row.update(queries=server.queries,late_state_sha256=late['sha'],initial_state_sha256=entry['initial_state_sha256'],camera_receipts=server.cameras,
                camera_health_all_valid=True,provenance=proof)
            arrays.update({'late_physical__'+k:v for k,v in late['physical'].items()})
            common.episode_unit(run,'collection',key,row=row,arrays=arrays);rows.append(row);budget.tick()
            if stop_after and len(rows)>=stop_after:raise Paused('isolated collection commit boundary')
        budget.tick();result={'status':'COMPLETE','contract_digest':cfg['digest'],'qualified':qualify(cfg,rows),'rows':rows,
            'eligible_labels':sum(sum(q['eligible'] for q in r['queries']) for r in rows),'teacher_query_ledger':common.read_json(run/'teacher_query_ledger.json')}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        if teacher is not None and teacher.server.backend is not None:bound_release(teacher.server.backend);teacher.server.backend=None
        if backend is not None:bound_release(backend)

def verify_collection_unit(cfg,run,row,arrays,entry):
    if row['initial_state_sha256']!=entry['initial_state_sha256'] or row['late_state_sha256']!=entry['late_state_sha256'] or not lane_provenance.reconcile(arrays)['matches']:raise ValueError('N15 committed collection drift')
    for q in row['queries']:
        path=Path(run)/q['file']
        if common.sha256_file(path)!=q['sha256']:raise ValueError('N15 query file drift')
        with np.load(path,allow_pickle=False) as d:
            if not np.array_equal(d['label'],d['teacher_raw_chunk'][1:7]):raise ValueError('N15 raw serving slice drift')
            for cam in ('cam_top','cam_side'):
                if not all(camera_stats(x,cfg['camera_health'])['healthy'] for x in d[cam]):raise ValueError('N15 stored unhealthy pixels')
            if q['eligible'] and not np.array_equal(d['label'],arrays['action_xy'][q['step']:q['step']+6].astype(np.float32)):raise ValueError('N15 eligible target was not executed')

def label_rows(root):
    result=common.read_json(Path(root)/'collection/RESULT.json')
    if not result['qualified']:raise ValueError('N15 data unqualified; no feature/training budget')
    return [q for r in result['rows'] for q in r['queries'] if q['eligible']]

def features(cfg,run,*,server_factory=None):
    run=Path(run);root=run.parent;budget=Budget(run,cfg['caps_hours']['features']);budget.tick();server=None;zs=[];ys=[];seeds=[]
    stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
    try:
        queries=label_rows(root)
        for q in queries:
            budget.tick();key=str(q['attempt']);saved=common.episode_unit(run,'features',key)
            if saved:
                row,d=saved
                if row['query_sha256']!=q['sha256']:raise ValueError('N15 saved feature input drift')
            else:
                if server is None:
                    server=(server_factory or bridge.TeacherConditioningServer)(bridge.load_protocol(),device='cuda');server.load()
                path=root/'collection'/q['file']
                if common.sha256_file(path)!=q['sha256']:raise ValueError('N15 feature input SHA drift')
                with np.load(path,allow_pickle=False) as raw:
                    z=np.asarray(server.conditioning(query_window(raw)),dtype=np.float32)
                    y=stats.normalize(raw['label']).astype(np.float32)
                if z.shape!=(cfg['feature_dim'],) or not np.isfinite(z).all():raise ValueError('N15 feature shape/finite drift')
                row={'query_sha256':q['sha256'],'seed':q['reset_seed'],'attempt':q['attempt']};d={'z':z,'label':y}
                common.episode_unit(run,'features',key,row=row,arrays=d)
            zs.append(d['z']);ys.append(d['label']);seeds.append(q['reset_seed'])
            progress(run,'N15 genuine input feature extraction',samples_done=len(zs),samples_planned=len(queries))
        common.atomic_npz(run/'FEATURES.npz',z=np.stack(zs),labels=np.stack(ys),reset_seeds=np.asarray(seeds,dtype=np.int64))
        budget.tick();result={'status':'COMPLETE','contract_digest':cfg['digest'],'samples':len(zs),'feature_sha256':common.sha256_file(run/'FEATURES.npz'),'teacher_action_queries':0}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        if server is not None and server._server.backend is not None:bound_release(server._server.backend);server._server.backend=None
