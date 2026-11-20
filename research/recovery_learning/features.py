from pathlib import Path
import numpy as np
from research.skill_recovery import common, teacher_feature_bridge as bridge
from research.late_supervision.data import query_window
from research.rotation_reference.runner import arrays_digest
from research.perception_lifecycle.probe import bound_release
from .runtime import Budget, progress


def validate_masks(labels, masks, lanes):
    if labels.shape != masks.shape or labels.shape != (len(lanes),6,2) or not np.isfinite(labels).all():
        raise ValueError('recovery label/mask shape or finiteness')
    expected = np.zeros_like(masks)
    for i,n in enumerate(lanes):
        if not 1 <= n <= 6:
            raise ValueError('invalid physically executed lane count')
        expected[i,:n] = 1
    if not np.array_equal(masks,expected):
        raise ValueError('unexecuted terminal lane supervised')


def execute(cfg, run):
    run = Path(run)
    budget = Budget(run, cfg['caps_hours']['features'])
    budget.tick()
    support = common.read_json(cfg['angular_manifest'])
    stats = bridge.ActionStats(common.read_json(cfg['action_stats']))
    server = None
    zs, ys, masks, seeds = [], [], [], []
    try:
        for sample in support['samples']:
            budget.tick()
            if common.sha256_file(sample['query_file']) != sample['query_sha256']:
                raise ValueError('recovery query changed')
            saved = common.episode_unit(run,'features',sample['key'])
            if saved:
                row, data = saved
                if row['query_sha256'] != sample['query_sha256'] or row['valid_lanes'] != sample['valid_lanes']:
                    raise ValueError('committed recovery feature drift')
            else:
                if server is None:
                    server = bridge.TeacherConditioningServer(bridge.load_protocol(),device='cuda')
                    server.load()
                with np.load(sample['query_file'],allow_pickle=False) as raw:
                    inputs = {k:raw[k] for k in ('cam_top','cam_side','joint_state')}
                    if arrays_digest(inputs) != sample['input_sha256'] or not np.array_equal(raw['label'],raw['teacher_raw_chunk'][1:7]):
                        raise ValueError('recovery archived input/raw slice')
                    z = np.asarray(server.conditioning(query_window(raw)),dtype=np.float32)
                    label = stats.normalize(raw['label']).astype(np.float32)
                mask = np.zeros((6,2),dtype=np.float32)
                mask[:sample['valid_lanes']] = 1
                if z.shape != (cfg['feature_dim'],) or not np.isfinite(z).all():
                    raise ValueError('recovery conditioning shape/finite')
                row = {'query_sha256':sample['query_sha256'],'valid_lanes':sample['valid_lanes'],'key':sample['key']}
                data = {'z':z,'label':label,'mask':mask}
                common.episode_unit(run,'features',sample['key'],row=row,arrays=data)
            zs.append(data['z']);ys.append(data['label']);masks.append(data['mask']);seeds.append(sample['reset_seed'])
            progress(run,'N33 frozen conditioning only',samples_done=len(zs),samples_planned=len(support['samples']))
        validate_masks(np.asarray(ys),np.asarray(masks),[s['valid_lanes'] for s in support['samples']])
        common.atomic_npz(run/'FEATURES.npz',z=np.asarray(zs),labels=np.asarray(ys),masks=np.asarray(masks),reset_seeds=np.asarray(seeds,dtype=np.int64))
        budget.tick()
        result = {'status':'COMPLETE','contract_digest':cfg['digest'],'samples':len(zs),'executed_lanes':sum(s['valid_lanes'] for s in support['samples']),
            'feature_sha256':common.sha256_file(run/'FEATURES.npz'),'teacher_action_queries':0,'feature_dim':cfg['feature_dim']}
        common.write_json(run/'RESULT.json',result)
        return result
    finally:
        if server is not None and server._server.backend is not None:
            bound_release(server._server.backend);server._server.backend=None
        budget.account()
