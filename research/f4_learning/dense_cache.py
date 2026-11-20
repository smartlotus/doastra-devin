"""Materialize every legal six-context group from the fixed 24/4 teacher split."""
from pathlib import Path
import json
import numpy as np
from research.skill_recovery import common, teacher_feature_bridge as bridge
from research.p1_closeout import contract
from research.p1_closeout.runtime import Paused, progress

HORIZON=6


def legal_targets(steps):
    """Target t has contexts t-5..t and complete labels through t+5."""
    return list(range(HORIZON - 1, int(steps) - HORIZON + 1))


def group_anchors(target):
    return list(range(int(target) - HORIZON + 1, int(target) + 1))


def materialize(cfg, run, *, server_factory=None, device='cuda'):
    """Build an atomic dense cache; this function is only called after F4 launch."""
    run=Path(run);run.mkdir(parents=True,exist_ok=True)
    split=contract.read(contract.FTE_RUNS[0]/'FTE_SPLIT.json')
    stats = bridge.ActionStats(common.read_json(cfg['action_stats']))
    receipt=cfg['receipt'];server=(server_factory or bridge.TeacherConditioningServer)(bridge.load_protocol(),device=device)
    if server_factory is None:server.load()
    manifest={'schema':'f4-dense-cache-v1','horizon':6,'groups':{},'feature_dim':None,
              'source_split_sha256':common.sha256_file(contract.FTE_RUNS[0]/'FTE_SPLIT.json')}
    root_run=run.parent
    try:
        for split_name in ('train','validation'):
            for entry in split[split_name]:
                if (root_run/'STOP').exists() or (run/'STOP').exists():
                    raise Paused('F4 dense cache pause requested')
                arrays,steps=bridge.load_episode_arrays(receipt,entry)
                groups=[];labels=[];targets=[]
                for target in legal_targets(steps):
                    z_group=[];y_group=[]
                    for anchor in group_anchors(target):
                        z_group.append(server.conditioning(bridge.window_observation(arrays,anchor)))
                        y_group.append(stats.normalize(np.asarray(arrays['action_xy'][anchor:anchor+HORIZON],dtype='float32')))
                    groups.append(np.stack(z_group).astype('float32'));labels.append(np.stack(y_group))
                    targets.append(target)
                if not groups:continue
                z=np.stack(groups);y=np.stack(labels)
                path=run/'episodes'/f"{split_name}-{entry['episode_id']}.npz";path.parent.mkdir(parents=True,exist_ok=True)
                common.atomic_npz(path,z=z,labels=y,targets=np.asarray(targets,dtype='int64'))
                key=entry['episode_id'];manifest['groups'][key]={'split':split_name,'file':str(path.relative_to(run)),
                    'groups':len(targets),'steps':steps,'sha256':common.sha256_file(path)}
                manifest['feature_dim']=int(z.shape[-1])
                progress(root_run,'F4 dense cache',episodes_done=len(manifest['groups']),
                         episodes_planned=len(split['train'])+len(split['validation']),
                         groups_done=sum(item['groups'] for item in manifest['groups'].values()))
        common.write_json(run/'MANIFEST.json',manifest)
        return manifest
    finally:
        if hasattr(server,'close'):server.close()


def load_pool(run, split):
    manifest=common.read_json(Path(run)/'MANIFEST.json');z=[];labels=[];targets=[]
    for key,item in manifest['groups'].items():
        if item['split']!=split:continue
        path=Path(run)/item['file']
        if common.sha256_file(path)!=item['sha256']:raise ValueError('dense cache hash drift')
        with np.load(path,allow_pickle=False) as data:
            z.append(data['z']);labels.append(data['labels']);targets.append(data['targets'])
    if not z:raise ValueError('empty F4 dense pool')
    return {'z':np.concatenate(z),'labels':np.concatenate(labels),'targets':np.concatenate(targets)}
