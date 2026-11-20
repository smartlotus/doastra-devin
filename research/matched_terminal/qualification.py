from pathlib import Path
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.baseline_stability.training import load_checkpoint
from research.late_supervision.training import state_digest
from research.p1_closeout.runtime import Budget

def execute(cfg,run):
    run=Path(run);budget=Budget(run,cfg['caps_hours']['qualification']);budget.tick()
    feature=Path(cfg['features_source'])/'FEATURES.npz';full=Path(cfg['full_features'])/'FEATURES.npz'
    with np.load(feature,allow_pickle=False) as f:arrays={k:f[k] for k in f.files}
    with np.load(full,allow_pickle=False) as f:
        if not np.array_equal(arrays['z'][:12],f['z']) or not np.array_equal(arrays['labels'][:12],f['labels']):raise ValueError('twelve full features differ')
    masks=arrays['masks']
    if arrays['z'].shape!=(13,cfg['feature_dim']) or masks.shape!=(13,6,2) or not np.all(masks[:12]==1) or not np.all(masks[-1,:5]==1) or not np.all(masks[-1,5:]==0):raise ValueError('thirteen-window mask mismatch')
    terminal_row,terminal_arrays=common.episode_unit(cfg['terminal_feature_run'],'terminal_feature','672')
    if terminal_row['query_sha256']!=cfg['terminal']['sha256'] or not np.array_equal(terminal_arrays['z'],arrays['z'][-1]):raise ValueError('terminal cached input/features mismatch')
    stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
    with np.load(cfg['terminal']['path'],allow_pickle=False) as raw:
        if not np.array_equal(stats.normalize(raw['label']),arrays['labels'][-1]):raise ValueError('terminal normalization mismatch')
    # Confirm only physically executed lanes are supervised.
    source_row,source_arrays=common.episode_unit(common.ROOT/'runs/late_supervision_20261011/collection','collection','20287007')
    if not source_row['success'] or source_row['steps']!=677:raise ValueError('genuine terminal source changed')
    with np.load(cfg['terminal']['path'],allow_pickle=False) as raw:
        if not np.array_equal(raw['label'][:5],source_arrays['action_xy'][672:677].astype(np.float32)):raise ValueError('terminal label is not executed raw action')
    retained={}
    for model,item in cfg['retained_controls'].items():
        p,pointer=load_checkpoint(item['run'])
        if pointer['sha256']!=item['endpoint_sha256'] or p['step']!=200:raise ValueError('retained control changed')
        retained[model]={'run':item['run'],'endpoint_sha256':pointer['sha256'],
            'head_sha256':state_digest(p['head']),'optimizer_sha256':state_digest(p['optimizer']),
            'behavior':'existing endpoint used directly; no write or optimization'}
    common.atomic_npz(run/'FEATURES.npz',**arrays)
    budget.tick();result={'status':'COMPLETE','contract_digest':cfg['digest'],'samples':13,'feature_sha256':common.sha256_file(run/'FEATURES.npz'),
        'retained_controls':retained,'teacher_action_queries':0}
    common.write_json(run/'RESULT.json',result);return result
