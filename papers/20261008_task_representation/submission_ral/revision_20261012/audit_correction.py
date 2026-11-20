"""CPU-only recomputation of historical correction-label MAE and provenance."""
from pathlib import Path
import hashlib
import json
from collections import Counter
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
RUN=ROOT/'runs/fte_correction_20261008'


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def audit():
    torch.set_num_threads(1)
    sources={}
    def pin(p):sources[Path(p).relative_to(ROOT).as_posix()]=sha(p)
    cfg=read(RUN/'CORRECTION_CONFIG.json');pin(RUN/'CORRECTION_CONFIG.json')
    rows=read(RUN/'CORRECTION_ROWS.json');pin(RUN/'CORRECTION_ROWS.json')
    label_receipt_path=Path(cfg['label_run'])/'RELABEL_RECEIPT.json'
    label_receipt=read(label_receipt_path);pin(label_receipt_path)
    assert sha(label_receipt_path)==cfg['label_receipt_sha256'] and label_receipt['student']=='fte6'
    assert len(rows)==52 and len({r['query_index'] for r in rows})==52
    with np.load(RUN/'CORRECTION_FEATURES.npz',allow_pickle=False) as a:
        features=a['z'].copy();labels=a['labels'].copy()
    pin(RUN/'CORRECTION_FEATURES.npz')
    assert features.shape==(52,266) and labels.shape==(52,6,2)
    for i,row in enumerate(rows):
        key=str(row['query_index']);stem=hashlib.sha256(key.encode()).hexdigest()
        p=RUN/'units/correction_features'/(stem+'.json');unit=read(p);pin(p)
        a=p.with_suffix('.npz');assert sha(a)==unit['arrays_sha256'];pin(a)
        assert unit['row']==row and row['label_valid'] and row['error'] is None
        with np.load(a,allow_pickle=False) as z:
            assert np.array_equal(features[i],z['z']) and np.array_equal(labels[i],z['label'])
        original=Path(cfg['label_run'])/f'correction_{int(key):04d}.npz'
        assert sha(original)==row['query_file_sha256']==cfg['query_files'][key];pin(original)
        with np.load(original,allow_pickle=False) as q:
            assert np.array_equal(q['label'],q['teacher_chunk_raw'][1:7])
            assert np.array_equal(labels[i],q['label'])
    stats_path=Path(cfg['bridge_run'])/'ACTION_STATS.json';stats=read(stats_path);pin(stats_path)
    assert sha(stats_path)==cfg['action_stats_sha256']
    minimum=np.asarray(stats['action']['min'],dtype=np.float32)
    span=np.asarray(stats['action']['max'],dtype=np.float32)-minimum
    span=np.where(span==0,np.float32(1e-8),span)
    result={}
    for arm in cfg['arms']:
        pointer_path=RUN/arm/'HEAD_POINTER.json';pointer=read(pointer_path);pin(pointer_path)
        path=Path(pointer['checkpoint']);assert sha(path)==pointer['sha256'];pin(path)
        state=torch.load(path,map_location='cpu',weights_only=False)
        assert pointer['step']==state['step']==1000
        model=nn.Sequential(nn.Linear(266,256),nn.LayerNorm(256),nn.GELU(),
                            nn.Linear(256,256),nn.LayerNorm(256),nn.GELU(),nn.Linear(256,12))
        model.load_state_dict({k.removeprefix('net.'):v for k,v in state['head'].items()});model.eval()
        with torch.inference_mode():normalized=model(torch.from_numpy(features)).numpy().reshape(52,6,2)
        physical=(normalized+1.)/2.*span+minimum
        mae=float(np.mean(np.abs(physical-labels))*1000)
        receipt_path=RUN/arm/'RESULT_CORRECTION.json';receipt=read(receipt_path);pin(receipt_path)
        reported=receipt['student_state_fit_metrics']['mae_coord_mm']
        assert abs(mae-reported)<=.0001,(arm,mae,reported)
        result[arm]={'cpu_recomputed_mae_mm':mae,'reported_mae_mm':reported,
                     'endpoint_sha256':pointer['sha256'],'updates':state['step']}
    closed_path=ROOT/'runs/fte_correction_20261008_dev/DEV_CLOSED_LOOP.json';closed=read(closed_path);pin(closed_path)
    successes={k:sum(r['success'] for r in v) for k,v in closed['rows'].items()}
    assert successes=={'fte6_original':12,'teacher_only_continuation':10,'student_state_correction':10}
    report={'status':'PASS','labels':52,'coordinates':624,'device':'cpu','arms':result,'development_successes':successes,
        'conditions':dict(Counter(r['condition'] for r in rows)),
        'phases':dict(Counter(r['phase'] for r in rows)),
        'collection_student_checkpoint':label_receipt['student_identity']['checkpoint'],
        'collection_episodes':label_receipt['rollout_attempts'],
        'label_semantics':'teacher-proposed raw16[1:7] commands at saved learner inputs; not teacher-executed recovery demonstrations',
        'scope_limits':['Cached features are checksum-bound; the visual encoder was not rerun.',
                        'CPU forward roundoff tolerance is0.0001mm versus rounded CUDA metrics.',
                        'The20-state closed-loop counts are recomputed from historical rows; this is not new rollout evidence.'],
        'sources_sha256':sources}
    (HERE/'CORRECTION_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('Correction audit PASS:52 raw-slice labels and both1000-update endpoints; MAE recomputed on CPU.')
    return report


if __name__=='__main__':audit()
