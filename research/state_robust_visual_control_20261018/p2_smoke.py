"""Bounded real ACT CUDA input smoke for the two-source P2 route."""
import gc
import json
import time
from pathlib import Path

import torch

from research import short01_act_model_20261017 as model
from .p2_worker import ROOT, OUT, load_contract
from .source_dataset import SourceDataset


def run():
    contract = load_contract()
    started = time.monotonic(); rows=[]
    from spatial.runtime import prepare_local_backbone
    prepare_local_backbone()
    for source_id, item in contract['source_bundles'].items():
        bundle = json.loads((ROOT / item['path']).read_text(encoding='utf8'))
        for arm in ('FULL', 'MASK'):
            policy = model.make_model(7101)
            dataset = SourceDataset(bundle, 'train', arm)
            batch = dataset.batch([(0, 0)], 'cuda')
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                loss, details = policy(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite P2 smoke loss')
            rows.append(dict(source_id=source_id, arm=arm, loss=float(loss.detach().cpu()),
                             input_shapes={k:list(v.shape) for k,v in batch.items()},
                             state_zero=bool(torch.count_nonzero(batch['observation.state']).item() == 0),
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                             peak_reserved_bytes=torch.cuda.max_memory_reserved()))
            policy.cpu(); del policy, batch, dataset; gc.collect(); torch.cuda.empty_cache()
    result = dict(status='PASS_P2_CUDA_INPUT_SMOKE_NO_TRAINING', contract_digest=contract['contract_digest'],
                  rows=rows, optimizer_updates=0, policy_queries=0, physics_steps=0,
                  model_constructions=len(rows), elapsed_s=time.monotonic()-started)
    path = OUT / 'P2_CUDA_INPUT_SMOKE.json'
    if path.exists():
        old = json.loads(path.read_text(encoding='utf8'))
        if old != result:
            raise ValueError('Existing smoke result differs; do not overwrite')
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    return result


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, indent=2))
