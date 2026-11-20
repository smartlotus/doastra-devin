"""Bounded saved-array audit of the actual teacher source, no model/simulator."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).with_name('TEACHER_RAW_STATS_DENSE_LINEAGE_20261015.json')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    base=ROOT/'runs/fte_bridge_20261007'
    cfg=read(base/'BRIDGE_CONFIG.json');split=read(base/'FTE_SPLIT.json')
    receipt=Path(cfg['source']['receipt']).resolve();receipt.relative_to(ROOT)
    assert sha(receipt)==cfg['source']['receipt_sha256']==split['source_receipt_sha256']
    raw_receipt=read(receipt);qualified={r['episode_id']:r for r in raw_receipt['qualified_rows']}
    manifest_path=ROOT/'runs/f4_learning_20261010/dense_cache/MANIFEST.json'
    dense=read(manifest_path)
    assert dense['source_split_sha256']==sha(base/'FTE_SPLIT.json')
    stats=read(base/'ACTION_STATS.json')
    minimum=np.asarray(stats['action']['min'],dtype=np.float32)
    span=np.asarray(stats['action']['max'],dtype=np.float32)-minimum
    span=np.where(span==0,np.float32(1e-8),span)
    rows=[];lows=[];highs=[];checked=set();sources={}
    for kind in ('train','validation'):
        for item in split[kind]:
            eid=item['episode_id'];q=qualified[eid]
            assert q['success'] and q['valid'] and q['steps']==item['steps'] and q['reset_seed']==item['reset_seed']
            folder=receipt.parent/'material'/eid
            meta=read(folder/'episode_meta.json');cache=read(folder/'cache.json')
            # The collection's generic split tag precedes the later FTE24/4
            # split. Preserve both tags; verify actual membership via FTE_SPLIT.
            assert meta['episode_id']==eid and meta['seed']==item['reset_seed']
            assert meta['source']=='teacher_executed_trajectory'
            path=folder/'action_xy.npy'
            assert sha(path)==cache['files']['action_xy.npy']
            actions=np.load(path,mmap_mode='r',allow_pickle=False)
            steps=item['steps'];assert len(actions) in (steps,steps+1) and np.isfinite(actions).all()
            if kind=='train':
                lows.append(actions[:steps].astype(np.float64).min(0));highs.append(actions[:steps].astype(np.float64).max(0))
            targets=np.arange(5,steps-5,dtype=np.int64)
            record={'episode_id':eid,'split':kind,'reset_seed':item['reset_seed'],'steps':steps,
                    'raw_source':meta['source'],'raw_collection_split':meta.get('split'),
                    'expected_dense_groups':len(targets)}
            if len(targets):
                entry=dense['groups'][eid];file=manifest_path.parent/entry['file']
                assert entry['steps']==steps and entry['split']==kind and sha(file)==entry['sha256']
                with np.load(file,allow_pickle=False) as data:
                    assert np.array_equal(data['targets'],targets)
                    indices=targets[:,None,None]+np.arange(-5,1)[None,:,None]+np.arange(6)[None,None,:]
                    labels=np.asarray(actions[indices],dtype=np.float32)
                    labels=2.*(labels-minimum)/span-1.
                    assert np.array_equal(labels,data['labels']),eid
                record['dense_labels_equal_raw_executed_actions']=True;checked.add(eid)
            else:assert eid not in dense['groups']
            rows.append(record)
            for f in (path,folder/'episode_meta.json',folder/'cache.json'):sources[f.relative_to(ROOT).as_posix()]=sha(f)
    assert len(split['train'])==stats['episodes']==24 and len(split['validation'])==4
    assert checked==set(dense['groups']) and len(checked)==27
    low=np.stack(lows).min(0);high=np.stack(highs).max(0)
    assert np.array_equal(low,np.asarray(stats['action']['min'])) and np.array_equal(high,np.asarray(stats['action']['max']))
    for p in (receipt,base/'BRIDGE_CONFIG.json',base/'FTE_SPLIT.json',base/'ACTION_STATS.json',manifest_path):sources[p.relative_to(ROOT).as_posix()]=sha(p)
    result={'status':'PASS_ACTUAL_TEACHER_RAW_STATS_AND_DENSE_LABEL_LINEAGE','checked_rows':rows,
            'raw_teacher_attempts':raw_receipt['attempts'],'raw_teacher_qualified':raw_receipt['qualified'],
            'train_episodes_in_stats':24,'validation_episodes':4,'dense_groups':27,
            'recomputed_action_min':low.tolist(),'recomputed_action_max':high.tolist(),
            'all_27_dense_label_arrays_match_raw':True,'source_sha256':sources,
            'scientific_disposition':'The operative FTE/F4 source is the separate teacher-executed collection at reset IDs46000-46039. The G05 simulation_expert bundle is a different source; do not force it into this dense-cache lineage.',
            'limits':['No historical physical-state disjointness or complete teacher-pretraining provenance is certified.',
                      'This verifies stored executed action arrays, normalization and dense labels; no new encoder feature computation or semantic image equivalence test.',
                      'No model forward, optimizer update, reset, simulation, teacher query or change to an experiment.']}
    OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print({k:result[k] for k in ('status','train_episodes_in_stats','validation_episodes','dense_groups','all_27_dense_label_arrays_match_raw')})


if __name__=='__main__':main()
