"""Read-only exploratory metrics; does not change formal evaluation decisions."""
import hashlib
import json
from pathlib import Path
import numpy as np


def analyze(path,commit):
    path=Path(path);raw=path.read_bytes();checksum=hashlib.sha256(raw).hexdigest()
    if checksum!=commit['files']['TRAJECTORY.json']:raise ValueError('Committed trajectory differs')
    value=json.loads(raw);states=value['states'];actions=np.asarray(value['actions'])
    xy=np.asarray([s['block_xy'] for s in states]);target=np.asarray([s['target_xy'] for s in states])
    d=np.asarray([s['dxy'] for s in states]);yaw=np.asarray([s['yaw_error_deg'] for s in states])
    ee=np.asarray([s['ee_xy'] for s in states])
    if (len(states)!=len(actions)+1 or len(actions)!=commit['row']['steps']
            or not all(np.isfinite(a).all() for a in (xy,target,d,yaw,ee,actions))
            or not np.allclose(np.linalg.norm(xy-target,axis=1),d)):
        raise ValueError('Original trajectory counters/geometry differ')
    return dict(unit=commit['unit'],trajectory_sha256=checksum,controls=len(actions),
        queries=commit['row']['counters']['query_returned'],
        initial_dxy_mm=float(d[0]*1000),minimum_dxy_mm=float(d.min()*1000),
        minimum_dxy_step=int(d.argmin()),final_dxy_mm=float(d[-1]*1000),
        initial_yaw_deg=float(yaw[0]),minimum_yaw_deg=float(yaw.min()),final_yaw_deg=float(yaw[-1]),
        position_within_15mm_frames=int((d<=.015).sum()),yaw_within_5deg_frames=int((yaw<=5).sum()),
        joint_success_frames=int(((d<=.015)&(yaw<=5)).sum()),
        net_block_displacement_mm=((xy[-1]-xy[0])*1000).tolist(),
        closest_ee_block_distance_mm=float(np.linalg.norm(ee-xy,axis=1).min()*1000))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--commits',required=True)
    parser.add_argument('--trajectories',required=True);args=parser.parse_args()
    commits=json.loads(Path(args.commits).read_text(encoding='utf8'))['commits']
    rows=[];missing=[]
    for entry in commits:
        path=Path(args.trajectories)/(entry['id']+'.json')
        if not path.exists():missing.append(entry['commit']['unit']);continue
        rows.append(analyze(path,entry['commit']))
    print(json.dumps(dict(rows=rows,missing_trajectories=missing,
        status='EXPLORATORY_PARTIAL_NOT_FORMAL_AGGREGATE'),indent=2))
