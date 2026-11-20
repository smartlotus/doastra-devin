from pathlib import Path
import hashlib
import numpy as np
from research.skill_recovery import common,rollout
from research.late_supervision.data import query_window
from research.perception_lifecycle.probe import camera_stats,bound_release
from research.fte_followup.recovery_validation import physical_initial_state,ResetGuard
from research.teacher_reachability.evaluate import reserve_query
from research.p1_closeout.runtime import Budget,progress,Paused
from . import config

def array_hash(a):
    a=np.asarray(a);h=hashlib.sha256();h.update(str(a.dtype).encode());h.update(repr(a.shape).encode());h.update(np.ascontiguousarray(a).tobytes());return h.hexdigest()

def comparison(a,b):
    return {'raw16_exact':bool(np.array_equal(a,b)),'served_exact':bool(np.array_equal(a[1:7],b[1:7])),
        'max_served_abs_error_m':float(np.abs(a[1:7].astype(np.float64)-b[1:7]).max()),'raw16_a_sha256':array_hash(a),'raw16_b_sha256':array_hash(b)}

def camera_hashes(data):
    return {c:[array_hash(im) for im in data[c]] for c in ('cam_top','cam_side')}

def capture(cfg,run,index,source,backend_factory):
    key=f'render_{index}';saved=common.episode_unit(run,'rendering',key)
    if saved:return saved
    backend=backend_factory('cuda');observations=[]
    try:
        guard=ResetGuard(backend,cfg['initial_state_sha256']);obs=guard.reset(common.condition_for_cell('home'),cfg['seed'])
        for step,action in enumerate(source['action_xy'][:cfg['replay_steps']]):
            if step%6==0:
                cfg['_budget'].tick();progress(run,'N16 scripted camera replay',instance=index+1,instances_planned=cfg['replay_instances'],episode_step=step)
            obs,_,terminated,truncated,_=backend.env.step(action)
            if terminated or truncated:raise ValueError('N16 replay ended before fixed cut')
            if step+1 in (cfg['replay_steps']-1,cfg['replay_steps']):
                observations.append({k:np.array(v,copy=True) if isinstance(v,np.ndarray) else v for k,v in obs.items()})
        truth=backend.truth(obs)
        for field in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
            if not np.allclose(truth[field],source[field][cfg['replay_steps']],atol=cfg['physical_tolerance'],rtol=0):raise ValueError('N16 replay physical trace mismatch: '+field)
        physical_hash,physical=physical_initial_state(backend)
        images={c:np.stack([f[c] for f in observations]) for c in ('cam_top','cam_side')}
        if not all(camera_stats(im,cfg['camera_health'])['healthy'] for a in images.values() for im in a):raise ValueError('N16 captured camera unhealthy')
        material=images|{'joint_state':np.asarray([[f[k] for k in common.STATE_NAMES] for f in observations],dtype=np.float32),
            'replayed_actions':source['action_xy'][:cfg['replay_steps']].copy()}|{'physical__'+k:v for k,v in physical.items()}
        row={'instance':index,'physical_sha256':physical_hash,'camera_hashes':camera_hashes(material),'replayed_actions_sha256':array_hash(material['replayed_actions']),
            'policy_queries_during_replay':0,'captured_step':cfg['replay_steps']}
        common.episode_unit(run,'rendering',key,row=row,arrays=material);return row,material
    finally:bound_release(backend)

def query(cfg,run,key,images,teacher_seed,teacher,budget,*,boundary=True):
    input_hashes={**camera_hashes(images),'joint_state':array_hash(images['joint_state'])}
    saved=common.episode_unit(run,'forwards',key)
    if saved:
        row,d=saved
        if row['input_hashes']!=input_hashes or row['teacher_seed']!=teacher_seed:raise ValueError('N16 committed forward input/seed mismatch')
        return row,d['raw16']
    if boundary:budget.tick()
    ledger=reserve_query(run,cfg)
    raw=np.asarray(teacher.server.chunk(query_window(images),teacher_seed),dtype=np.float32)
    if raw.shape!=(16,2) or not np.isfinite(raw).all():raise ValueError('N16 invalid teacher raw16')
    import psutil
    row={'key':key,'input_hashes':input_hashes,'teacher_seed':teacher_seed,'attempt':ledger['attempted_calls'],'raw16_sha256':array_hash(raw),
        'process':{'pid':psutil.Process().pid,'created':psutil.Process().create_time()}}
    common.episode_unit(run,'forwards',key,row=row,arrays={'raw16':raw})
    if boundary:budget.tick()
    return row,raw

def execute(cfg,run,*,backend_factory=None,teacher_factory=None,pause_after=None):
    from spatial.backend import RealBackend
    run=Path(run);budget=Budget(run,cfg['cap_hours']);budget.tick();teacher=None;within=True;historical=True;static=[];captures=[];replay=[];committed=0
    _,source=common.episode_unit(cfg['source_run'],'collection',cfg['source_key'])
    try:
        for chosen in cfg['windows']:
            with np.load(chosen['path'],allow_pickle=False) as d:images={k:d[k] for k in d.files}
            pair_key=str(chosen['step']);saved_pair=common.episode_unit(run,'pairs',pair_key)
            if saved_pair:
                pair,arrays=saved_pair;outputs=[arrays['raw16_0'],arrays['raw16_1']]
                if pair['input_hashes']!={**camera_hashes(images),'joint_state':array_hash(images['joint_state'])} or pair['teacher_seed']!=chosen['teacher_seed']:raise ValueError('N16 duplicate-pair input drift')
            else:
                budget.tick();first=common.read_json(run/'teacher_query_ledger.json')['attempted_calls']+1 if (run/'teacher_query_ledger.json').exists() else 1
                outputs=[];forward_rows=[]
                for rep in range(cfg['repetitions_per_archived_window']):
                    if teacher is None:teacher=(teacher_factory or rollout.TeacherSixServer)('cuda')
                    key=f'archived_{chosen["step"]}_generation_{first}_{rep}'
                    row,raw=query(cfg,run,key,images,chosen['teacher_seed'],teacher,budget,boundary=False);outputs.append(raw);forward_rows.append(row)
                if forward_rows[0]['process']!=forward_rows[1]['process']:raise ValueError('N16 duplicate pair crosses process identity')
                pair={'input_hashes':forward_rows[0]['input_hashes'],'teacher_seed':chosen['teacher_seed'],'forward_keys':[r['key'] for r in forward_rows],'process':forward_rows[0]['process']}
                common.episode_unit(run,'pairs',pair_key,row=pair,arrays={'raw16_0':outputs[0],'raw16_1':outputs[1]})
            committed+=2;progress(run,'N16 fixed-input teacher forwards',samples_done=committed,samples_planned=7);budget.tick()
            if pause_after is not None and committed==pause_after:raise Paused('isolated fixed pair commit pause')
            within &= comparison(outputs[0],outputs[1])['raw16_exact']
            original=images['teacher_raw_chunk'];historical &= all(comparison(original,x)['raw16_exact'] for x in outputs)
            static.append({'step':chosen['step'],'duplicate':comparison(outputs[0],outputs[1]),'versus_saved':[comparison(original,x) for x in outputs]})
        reference=next(q for q in cfg['windows'] if q['step']==618)
        with np.load(reference['path'],allow_pickle=False) as d:ref_images={k:d[k] for k in d.files}
        prior=None
        for index in range(cfg['replay_instances']):
            row,images=capture({**cfg,'_budget':budget},run,index,source,backend_factory or RealBackend)
            if prior is not None and row['physical_sha256']!=prior:raise ValueError('N16 fresh rendering instances have different physical states')
            prior=row['physical_sha256'];captures.append(row)
            if teacher is None and common.episode_unit(run,'forwards',f'replay_{index}') is None:teacher=(teacher_factory or rollout.TeacherSixServer)('cuda')
            forward,raw=query(cfg,run,f'replay_{index}',images,reference['teacher_seed'],teacher,budget)
            diffs={c:{'changed_values':int(np.count_nonzero(images[c]!=ref_images[c])),'max_uint8_difference':int(np.abs(images[c].astype('int16')-ref_images[c].astype('int16')).max())} for c in ('cam_top','cam_side')}
            replay.append({'instance':index,'pixels_versus_archived':diffs,'output_versus_archived':comparison(ref_images['teacher_raw_chunk'],raw)})
            progress(run,'N16 paired replay input forwards',samples_done=committed+len(replay),samples_planned=7,replays_done=len(replay),replays_planned=cfg['replay_instances'])
        rendering_variation=any(v['changed_values'] for r in replay for v in r['pixels_versus_archived'].values())
        rendering_output_variation=any(not r['output_versus_archived']['raw16_exact'] for r in replay)
        reading=config.decide(cfg,within,historical,bool(rendering_variation),rendering_output_variation)
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'reading':reading,'static':static,'renders':captures,'replay_comparisons':replay,
            'teacher_query_ledger':common.read_json(run/'teacher_query_ledger.json'),'training_updates':0,'new_reset_states':0,'scope':cfg['scope']}
        budget.tick();common.write_json(run/'RESULT.json',result);return result
    finally:
        if teacher is not None and teacher.server.backend is not None:bound_release(teacher.server.backend);teacher.server.backend=None
