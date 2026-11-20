from pathlib import Path
import numpy as np
from research.skill_recovery import common,rollout
from research.baseline_stability.compute import SeededServer
from research.matched_execution_loss import config as n11
from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state
from research.perception_lifecycle.probe import bound_release,camera_stats
from research.teacher_stability.runner import query,array_hash,comparison,camera_hashes
from research.late_supervision.data import query_window
from research.p1_closeout.runtime import Budget,Paused,progress
from . import config

def replay(backend,entry,actions,cfg,run,budget,*,capture=False,source=None):
    guard=ResetGuard(backend,entry['initial_state_sha256']);obs=guard.reset(common.condition_for_cell('home'),entry['seed']);frames=[]
    for step,action in enumerate(actions):
        if step%6==0:budget.tick();progress(run,'N17 scripted history/target replay',cell=cfg['_cell'],seed=entry['seed'],episode_step=step,history_replay=not capture)
        obs,_,terminated,truncated,_=backend.env.step(action)
        if (terminated or truncated) and step!=len(actions)-1:raise ValueError('N17 history/prefix ends early')
        if capture and step+1 in (cfg['replay_steps']-1,cfg['replay_steps']):
            frames.append({k:np.array(v,copy=True) if isinstance(v,np.ndarray) else v for k,v in obs.items()})
    if not capture:
        if bool(terminated)!=entry['success']:raise ValueError('N17 historical scripted physical outcome differs')
        return None
    if terminated or truncated:raise ValueError('N17 target prefix should remain active')
    truth=backend.truth(obs)
    for key in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
        if not np.allclose(truth[key],source[key][cfg['replay_steps']],atol=cfg['physical_tolerance'],rtol=0):raise ValueError('N17 target source trace mismatch')
    sha,physical=physical_initial_state(backend)
    data={c:np.stack([f[c] for f in frames]) for c in ('cam_top','cam_side')}
    if not all(camera_stats(x,cfg['camera_health'])['healthy'] for a in data.values() for x in a):raise ValueError('N17 target camera unhealthy')
    data.update(joint_state=np.asarray([[f[k] for k in common.STATE_NAMES] for f in frames],dtype=np.float32),target_actions=actions.copy())
    data.update({'physical__'+k:v for k,v in physical.items()})
    return sha,data

def contrasts(material):
    pairs={'extra_at_cold':('cold_minimal','cold_extra'),'extra_at_warm':('warm_minimal','warm_extra'),
        'history_at_minimal':('cold_minimal','warm_minimal'),'history_at_extra':('cold_extra','warm_extra')}
    result={}
    for name,(a,b) in pairs.items():
        x=material[a];y=material[b]
        if not np.array_equal(x['joint_state'],y['joint_state']):raise ValueError('N17 joint pairing mismatch')
        changed={c:int(np.count_nonzero(x[c]!=y[c])) for c in ('cam_top','cam_side')}
        output=comparison(x['raw16'],y['raw16'])
        result[name]={'reference':a,'candidate':b,'changed_pixel_values':changed,'pixels_changed':bool(sum(changed.values())),
            'raw16_changed':not output['raw16_exact'],'served_changed':not output['served_exact'],'max_served_abs_error_m':output['max_served_abs_error_m']}
    return result

def execute(cfg,run,*,backend_factory=None,extra_factory=None,teacher_factory=None,pause_after=None):
    from spatial.backend import RealBackend
    run=Path(run);budget=Budget(run,cfg['cap_hours']);budget.tick();rows=[];material={};paired=None
    _,source=common.episode_unit(cfg['source_run'],'collection',cfg['source_key'])
    with np.load(cfg['window']['path'],allow_pickle=False) as d:archived={k:d[k] for k in d.files}
    for cell in cfg['cells']:
        budget.tick();key=cell['id'];saved=common.episode_unit(run,'cells',key)
        if saved:
            row,arrays=saved
            if row['cell']!=cell or row['target_actions_sha256']!=array_hash(source['action_xy'][:cfg['replay_steps']]):raise ValueError('N17 committed cell source/config mismatch')
        else:
            backend=extra=teacher=None
            try:
                # Order is part of the registered apparatus: primary, optional student auxiliary, teacher auxiliary.
                backend=(backend_factory or RealBackend)('cuda')
                if cell['extra_provider']:extra=(extra_factory or (lambda:SeededServer(n11.load(),Path(cfg['extra_provider_run']),'cuda')))()
                teacher=(teacher_factory or rollout.TeacherSixServer)('cuda')
                local={**cfg,'_cell':key};history_arrays={}
                if cell['warm_history']:
                    for index,entry in enumerate(cfg['history']):
                        _,old=common.episode_unit(entry['source_run'],entry['source_stage'],entry['source_key']);actions=old['action_xy']
                        if len(actions)!=entry['steps']:raise ValueError('N17 history length differs from fixed source')
                        replay(backend,entry,actions,local,run,budget);history_arrays[f'history_{index}_actions']=actions.copy()
                sha,arrays=replay(backend,{'seed':cfg['seed'],'initial_state_sha256':cfg['initial_state_sha256']},source['action_xy'][:cfg['replay_steps']],local,run,budget,capture=True,source=source)
                if paired is not None and sha!=paired:raise ValueError('N17 apparatus/history changed target physical state')
                arrays.update(history_arrays)
                ledger_path=run/'teacher_query_ledger.json'
                next_attempt=common.read_json(ledger_path)['attempted_calls']+1 if ledger_path.exists() else 1
                forward_key=f'cell_{key}_attempt_{next_attempt}'
                forward,raw=query(cfg,run,forward_key,arrays,cfg['window']['teacher_seed'],teacher,budget)
                arrays['raw16']=raw
                receipts=[{c:camera_stats(arrays[c][i],cfg['camera_health']) for c in ('cam_top','cam_side')} for i in range(2)]
                old_pixels=all(receipts[i][c]['sha256']==cfg['historical_camera_receipts'][i][c]['sha256'] for i in range(2) for c in ('cam_top','cam_side'))
                row={'cell':cell,'physical_sha256':sha,'camera_hashes':camera_hashes(arrays),'target_actions_sha256':array_hash(arrays['target_actions']),
                    'teacher_attempt':forward['attempt'],'forward_key':forward_key,'teacher_seed':cfg['window']['teacher_seed'],'queries_during_scripted_replays':0,
                    'matches_n14_pixel_hashes':old_pixels,'matches_n14_served_chunk':bool(np.array_equal(raw[1:7],np.asarray(cfg['historical_served_chunk'],dtype=np.float32))),
                    'matches_n15_pixels':all(np.array_equal(arrays[c],archived[c]) for c in ('cam_top','cam_side')),'matches_n15_raw16':bool(np.array_equal(raw,archived['teacher_raw_chunk']))}
                common.episode_unit(run,'cells',key,row=row,arrays=arrays)
            finally:
                if teacher is not None and teacher.server.backend is not None:bound_release(teacher.server.backend);teacher.server.backend=None
                if extra is not None and extra.teacher._server.backend is not None:bound_release(extra.teacher._server.backend);extra.teacher._server.backend=None
                if backend is not None:bound_release(backend)
        if paired is not None and row['physical_sha256']!=paired:raise ValueError('N17 committed/fresh physical pairing mismatch')
        paired=row['physical_sha256'];rows.append(row);material[key]=arrays
        progress(run,'N17 apparatus/history cells',samples_done=len(rows),samples_planned=len(cfg['cells']));budget.tick()
        if pause_after is not None and len(rows)==pause_after:raise Paused('isolated complete-cell pause')
    effects=contrasts(material);result={'status':'COMPLETE','contract_digest':cfg['digest'],'rows':rows,'contrasts':effects,'reading':config.decide(cfg,effects),
        'teacher_query_ledger':common.read_json(run/'teacher_query_ledger.json'),'training_updates':0,'new_reset_states':0,'scope':cfg['scope']}
    budget.tick();common.write_json(run/'RESULT.json',result);return result
