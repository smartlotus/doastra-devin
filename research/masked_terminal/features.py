from pathlib import Path
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.late_supervision.data import query_window
from research.perception_lifecycle.probe import bound_release
from research.p1_closeout.runtime import Budget,progress

def execute(cfg,run,*,server_factory=None):
    run=Path(run);budget=Budget(run,cfg['caps_hours']['features']);budget.tick();q=cfg['terminal'];source=Path(cfg['full_features'])
    full=common.read_json(source/'RESULT.json')
    if common.sha256_file(source/'FEATURES.npz')!=full['feature_sha256']:raise ValueError('N20 complete feature cache drift')
    with np.load(source/'FEATURES.npz',allow_pickle=False) as f:z=f['z'];labels=f['labels'];seeds=f['reset_seeds']
    if len(z)!=12 or set(seeds.tolist())!={20287007}:raise ValueError('N20 complete feature window set mismatch')
    saved=common.episode_unit(run,'terminal_feature','672');server=None
    try:
        if saved:
            r,d=saved
            if r['query_sha256']!=q['sha256']:raise ValueError('N20 terminal feature input mismatch')
        else:
            if common.sha256_file(q['path'])!=q['sha256']:raise ValueError('N20 terminal actual input SHA drift')
            server=(server_factory or bridge.TeacherConditioningServer)(bridge.load_protocol(),device='cuda');server.load()
            stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
            with np.load(q['path'],allow_pickle=False) as raw:
                vector=np.asarray(server.conditioning(query_window(raw)),dtype=np.float32);target=stats.normalize(raw['label']).astype(np.float32)
            if vector.shape!=(cfg['feature_dim'],) or not np.isfinite(vector).all():raise ValueError('N20 terminal encoder output invalid')
            d={'z':vector,'label':target};r={'query_sha256':q['sha256'],'valid_lanes':q['valid_lanes']};common.episode_unit(run,'terminal_feature','672',row=r,arrays=d)
        masks=np.ones((13,6,2),dtype=np.float32);masks[-1,q['valid_lanes']:]=0
        common.atomic_npz(run/'FEATURES.npz',z=np.concatenate([z,d['z'][None]]),labels=np.concatenate([labels,d['label'][None]]),
            reset_seeds=np.concatenate([seeds,np.asarray([20287007],dtype=np.int64)]),masks=masks)
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'samples':13,'full_windows':12,'terminal_valid_lanes':5,'invalid_terminal_lanes':1,
            'feature_sha256':common.sha256_file(run/'FEATURES.npz'),'teacher_action_queries':0}
        budget.tick();common.write_json(run/'RESULT.json',result);progress(run,'N20 valid terminal input features',samples_done=13,samples_planned=13);return result
    finally:
        if server is not None and server._server.backend is not None:bound_release(server._server.backend);server._server.backend=None
