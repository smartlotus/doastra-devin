"""Reuse the real reader and expose a fixed-batch, restorable sampler interface."""
from pathlib import Path

from research.pusht_act_pool_20261021.portable_unit.manifest import verify, sha, digest
from research.pusht_act_pool_20261021.portable_unit.dataset_adapter import Dataset


class FixedBatchCursor:
    def __init__(self, case):
        self.case_id=case['case_id'];self.anchors=list(case['anchors']);self.calls=0
        if len(self.anchors)!=4 or len(set(self.anchors))!=4:
            raise ValueError('Four fixed actual anchors required')

    def draw(self,count):
        if count!=4 or self.calls>=3:
            raise ValueError('MIN adapter allows one batch4 per logical step, at most3 steps')
        self.calls+=1
        return [(0,anchor) for anchor in self.anchors]

    def state(self):
        return dict(case_id=self.case_id,anchors=list(self.anchors),batch_calls=self.calls)

    def restore(self,value):
        if (value['case_id']!=self.case_id or value['anchors']!=self.anchors
                or type(value['batch_calls']) is not int or not 0<=value['batch_calls']<=3):
            raise ValueError('Frozen engineering batch/cursor differs')
        self.calls=value['batch_calls']


def open_input(dataset_root,case):
    root=Path(dataset_root)
    if case['case_id']!=digest({k:v for k,v in case.items() if k!='case_id'}):
        raise ValueError('Frozen engineering case identity differs')
    if (case['batch_size'],case['accumulation'],case['logical_optimizer_steps'])!=(4,1,3):
        raise ValueError('Frozen minimal batch/update schedule differs')
    if case['scope']!='ENGINEERING_ONLY_NOT_FORMAL_24_96':
        raise ValueError('Explicit engineering-only case required')
    if sha(root/'manifest.json')!=case['dataset_manifest_sha256']:
        raise ValueError('Actual source manifest differs')
    manifest=verify(root)
    if manifest['status']!='DIAGNOSTIC_ONLY_NOT_TRAINABLE' or len(manifest['episodes'])!=1:
        raise ValueError('Expected the existing one-root diagnostic data interface')
    row=manifest['episodes'][0]
    if (row['root']!=case['root'] or row['source_contract']!=case['source_contract']
            or row['label_qualified'] is not True or digest(manifest['stats'])!=case['stats_sha256']
            or any(type(t) is not int or not 0<=t<row['steps'] for t in case['anchors'])):
        raise ValueError('Existing qualified source, statistics or executed anchors differ')
    return Dataset(root,manifest,[row['id']]),FixedBatchCursor(case)


def bind_checkpoint_accounting(payload,cursor,step):
    """Used after existing state.payload; leaves tensor/RNG restoration unchanged.

    The original helper hard-codes16 windows/update. This MIN-only adapter binds
    batch4 accounting explicitly, without changing formal training's batch16.
    """
    fields={'model','optimizer','scheduler','rng','sampler','identity','platform','precision','scaler'}
    if not fields<=set(payload) or payload['step']!=step or cursor.calls!=step:
        raise ValueError('Complete optimizer-boundary payload and matching cursor required')
    if payload['precision']!='fp32' or payload['scaler'] is not None:
        raise ValueError('Registered ACT FP32/noAMP checkpoint expected')
    value=dict(payload, sampled_windows=step*4,
               engineering_scope='MIN_TRAIN_ACT_NOT_FORMAL',
               engineering_case_id=cursor.case_id,effective_batch=4,accumulation=1)
    if payload['sampler']!=cursor.state():raise ValueError('Payload sampler identity differs')
    return value
