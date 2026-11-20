"""Causal index and actual cached-feature assembly parity, no model calls."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from research import temporal_memory_model_20261018 as memory

ROOT=Path(__file__).resolve().parents[1]


def verify(frame_mapping,window_mapping,features=None):
    from research.skill_recovery import common
    start=time.monotonic();offset={(r['split'],r['episode_id'],r['frame']):i for i,r in enumerate(frame_mapping)}
    records=[]
    for split in ('train','validation'):
        episodes=sorted({w['episode_id'] for w in window_mapping[split]})
        for eid in episodes:
            requested=[w for w in window_mapping[split] if w['episode_id']==eid]
            # Selected existing anchors, not selected by policy outcomes.
            selected=[w for w in requested if w['anchor'] in (0,6,12)]
            folder=ROOT/next(r['folder'] for r in frame_mapping if r['split']==split and r['episode_id']==eid)
            top=np.load(folder/'cam_top.npy',mmap_mode='r');side=np.load(folder/'cam_side.npy',mmap_mode='r')
            joints=np.load(folder/'joint_state.npy',mmap_mode='r')
            buffer=memory.ObservationBuffer();by_anchor={w['anchor']:w for w in selected}
            for t in range(max(by_anchor)+1):
                frame={'cam_top':top[t],'cam_side':side[t]}
                frame.update({k:float(joints[t,j]) for j,k in enumerate(common.STATE_NAMES)})
                buffer.observe(frame)
                if t not in by_anchor:continue
                expected=memory.history_positions(t);assert buffer.indices()==expected
                assert by_anchor[t]['indices']==[offset[split,eid,f] for f in expected]
                available=buffer.available()
                for i in sorted(set(expected)):
                    assert np.array_equal(available[i]['cam_top'],top[i])
                    assert np.array_equal(available[i]['cam_side'],side[i])
                    assert all(available[i][k]==float(joints[i,j]) for j,k in enumerate(common.STATE_NAMES))
                short=[max(0,t-1)]*7+[t]
                a=np.asarray(expected,dtype=np.int64).reshape(1,8,1)
                assert memory.restrict_to_short_history(a).reshape(-1).tolist()==short
                exact=None
                if features is not None:
                    for source_index in (0,1):
                        offline=features[source_index,by_anchor[t]['indices']]
                        assembled=np.stack([features[source_index,offset[split,eid,i]] for i in buffer.indices()])
                        assert np.array_equal(offline,assembled)
                        constrained=memory.restrict_to_short_history(assembled[None])[0]
                        expected_short=features[source_index,[offset[split,eid,i] for i in short]]
                        assert np.array_equal(constrained,expected_short)
                    exact=True
                records.append(dict(split=split,episode_id=eid,anchor=t,real_indices=expected,short_indices=short,
                    copied_pixels_and_raw_joints_exact=True,cached_feature_assembly_exact=exact))
            buffer.reset();assert buffer.current==-1 and not buffer.frames and not buffer.features
    assert all(all(f<=r['anchor'] for f in r['real_indices']) for r in records)
    return dict(status='PASS_HISTORY_INDEX_PARITY' if features is None else 'PASS_ACTUAL_FRAME_CACHE_ASSEMBLY_PARITY',
        activity_s=time.monotonic()-start,records=records,episodes=28,sources=2,
        camera_order=['observation.images.cam_top','observation.images.cam_side'],
        no_future_or_cross_episode_leak=True,model_forward_calls=0,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        interpretation='Index/pixel/joint and same cached numeric feature assembly check; no second encoder call or claim of historical numerical equivalence.')


if __name__=='__main__':
    prep=json.loads((ROOT/'reports/temporal_memory_preparation_20261018/PREPARATION.json').read_text(encoding='utf8'))
    frames,windows=memory.index_windows(prep);result=verify(frames,windows)
    path=ROOT/'reports/temporal_memory_preparation_20261018/HISTORY_INDEX_PARITY.json'
    with path.open('x',encoding='utf8') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],checks=len(result['records']),activity_s=result['activity_s'])))
