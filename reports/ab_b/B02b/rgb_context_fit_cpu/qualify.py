"""One bounded real-input initial parity and CPU training-cost qualification."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from head import CachedActionHead

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
WORK = ROOT / '.runtime/ab_b_local_20261110/rgb_context_fit_cpu_001'


def proof(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def run():
    require = lambda condition: condition or (_ for _ in ()).throw(ValueError('qualification identity differs'))
    require(not (WORK / 'QUALIFICATION_ATTEMPT_001.json').exists())
    prepared = json.loads((WORK / 'PACKET_001.json').read_bytes())
    raw = (WORK / 'input/RGB_CONTEXT_INPUT.npz').read_bytes()
    require(proof(raw) == prepared['packet'])
    intent = dict(invoked_utc=datetime.now(timezone.utc).isoformat(),
                  code=proof(Path(__file__).read_bytes()), head=proof((HERE / 'head.py').read_bytes()),
                  packet=prepared['packet'], limits=dict(wall_seconds=30, engineering_optimizer_updates=6,
                        batch_size=16, native_controls=0, teacher_calls=0),
                  note='Six engineering updates on a disposable model; no scientific endpoint or selected weights.')
    with (WORK / 'QUALIFICATION_ATTEMPT_001.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(intent, stream, indent=2)
        stream.write('\n')
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(WORK / 'input/RGB_CONTEXT_INPUT.npz', allow_pickle=False) as source:
        x = torch.from_numpy(source['conditions'].copy())
        y = torch.from_numpy(source['labels'].copy())
        minimum, span = source['minimum'], source['span']
    baseline, context = (CachedActionHead(minimum, span, 954111001, context=value) for value in (False, True))
    max_difference, forward_calls = 0., 0
    with torch.no_grad():
        for batch in (1, 16, 64, 1168):
            left, right = baseline(x[:batch, :266].contiguous()), context(x[:batch])
            forward_calls += 2
            require(torch.equal(left, right))
            max_difference = max(max_difference, float((left-right).abs().max()))
        normalized = baseline.normalize_actions(y)
        expected = (y-torch.from_numpy(minimum)) / torch.from_numpy(span) * 2 - 1
        require(torch.equal(normalized, expected))
        roundtrip = float((baseline.denormalize_actions(normalized)-y).abs().max())
        require(roundtrip <= 5e-8)
    optimizer = torch.optim.AdamW(context.parameters(), lr=3e-4, weight_decay=0.)
    batch = x[:16]
    target = context.normalize_actions(y[:16])
    optimizer_started = time.monotonic()
    for _ in range(6):
        require(time.monotonic()-started < 25)
        optimizer.zero_grad(set_to_none=True)
        output = context(batch)
        forward_calls += 1
        loss = torch.nn.functional.smooth_l1_loss(output, target, beta=.02)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(context.parameters(), 10.)
        optimizer.step()
    duration = time.monotonic()-optimizer_started
    result = dict(**intent, status='REAL_CACHE_INITIAL_PARITY_PASS', torch_version=torch.__version__,
                  cpu_threads=2, batches_checked=[1, 16, 64, 1168], normalized_outputs_bitwise_equal=True,
                  max_normalized_difference=max_difference, original_normalization_bitwise_equal=True,
                  max_physical_roundtrip_error_m=roundtrip, engineering_optimizer_updates=6,
                  engineering_presentations=96, head_forward_calls=forward_calls,
                  optimizer_seconds=duration, projected_4000_update_seconds=duration / 6 * 4000,
                  elapsed_seconds=time.monotonic()-started, baseline_parameters=sum(p.numel() for p in baseline.parameters()),
                  context_parameters=sum(p.numel() for p in context.parameters()),
                  limitations='Local CPU head/cache qualification only; no cloud serving or scientific fit endpoint. '
                  'A six-update projection is noisy and does not guarantee a cloud runtime.')
    require(result['elapsed_seconds'] < 30)
    with (WORK / 'QUALIFICATION_001.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    run()
