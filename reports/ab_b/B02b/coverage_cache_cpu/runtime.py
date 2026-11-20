"""Run a bounded original RGB encoder over hash-verified historical inputs."""
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
import tarfile
import time

from cache_runtime_base import notebook_main, proof, require, write


def atomic(path, value):
    pending = path.with_suffix('.pending')
    with pending.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def find(name, pin):
    paths = [path for path in Path('/kaggle/input').rglob(name) if path.is_file() and proof(path) == pin]
    require(len(paths) == 1, 'exact input absent or ambiguous')
    return paths[0]


def child(spec, scene, archive, output, deadline):
    import numpy as np
    import torch
    from ab_b.native_policy import FTE6, _conditioning, encoder_tensor_digest
    from ab_b.coverage_extract import extract

    require(np.__version__ == '2.2.6' and not torch.cuda.is_available(), 'pinned CPU encoder environment required')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled = True
    teacher = find('model.safetensors', spec['teacher_files']['model.safetensors']).parent
    heads = find('features.json', spec['head_files']['features.json']).parent
    historical = find('AB_B_BOTTLENECK_INPUT.json', spec['historical_manifest_pin'])
    require(json.loads(historical.read_bytes()) == spec['historical_manifest'], 'historical manifest differs')

    def guard():
        require(time.monotonic() < deadline and not Path('/kaggle/working/STOP').exists()
                and not (output/'STOP.json').exists(), 'cache deadline or scoped STOP')

    guard()
    ledger_path = output/'ENCODER_LEDGER.json'
    ledger = dict(contract_id=spec['contract_id'], attempted=0, returned=0, validated=0, pending=None,
                  unique_histories=0, determinism_repeats=0, seconds_in_encoder=0., profile=None)
    atomic(ledger_path, ledger)
    reference = FTE6(teacher, heads, spec['teacher_files'], spec['head_files'], 6101, 'cpu',
                     teacher_encoder_tensor_sha=spec['encoder_tensor_sha256'])
    encoder = reference.model.rgb_encoder
    expected = spec['encoder_tensor_sha256']
    require(encoder_tensor_digest(encoder.state_dict()) == expected, 'encoder identity differs before caching')
    members = {}
    inventory = {row['path']: row for row in spec['recovery_source']['archive']['members']}
    require(proof(archive) == {key: spec['recovery_source']['archive'][key] for key in ('bytes', 'sha256')},
            'accepted recovery archive differs')
    with tarfile.open(archive, 'r:') as stream:
        seen = set()
        for member in stream:
            require(member.isfile() and member.name in inventory and member.name not in seen
                    and member.size == inventory[member.name]['bytes'], 'recovery member inventory differs')
            seen.add(member.name)
            with stream.extractfile(member) as body:
                raw = body.read(member.size+1)
            require(len(raw) == member.size and sha256(raw).hexdigest() == inventory[member.name]['sha256'],
                    'accepted recovery member differs')
            if member.name.endswith('_RECOVERED.npz'):
                members[member.name] = raw
        require(seen == set(inventory) and len(members) == 4, 'recovery archive is incomplete')

    def forward(frames, repeat=False):
        guard()
        require(ledger['pending'] is None and ledger['attempted'] < 1524, 'encoder attempt requires reconciliation')
        ledger['attempted'] += 1
        ledger['pending'] = dict(call=ledger['attempted'], repeated_history=repeat, returned=False)
        atomic(ledger_path, ledger)
        started = time.monotonic()
        with torch.inference_mode():
            value = _conditioning(reference.model, reference.pre, reference.features, frames, reference.device)
        ledger['seconds_in_encoder'] += time.monotonic()-started
        ledger['returned'] += 1
        ledger['pending']['returned'] = True
        atomic(ledger_path, ledger)
        array = value[0].detach().cpu().numpy().copy()
        require(array.shape == (266,) and array.dtype == np.float32 and np.isfinite(array).all(),
                'invalid original encoder condition')
        ledger['validated'] += 1
        ledger['pending'] = None
        atomic(ledger_path, ledger)
        return array

    def encode(frames):
        value = forward(frames)
        if ledger['unique_histories'] < 2:
            repeated = forward(frames, repeat=True)
            require(np.array_equal(value, repeated), 'same-history CPU conditioning is not deterministic')
            ledger['determinism_repeats'] += 1
        ledger['unique_histories'] += 1
        if ledger['unique_histories'] == 8:
            remaining = (1522-8)*ledger['seconds_in_encoder']/ledger['validated']*2+60
            ledger['profile'] = dict(histories=8, elapsed_encoder_seconds=ledger['seconds_in_encoder'],
                calls=ledger['validated'], projected_remaining_seconds=remaining,
                remaining_active_seconds=deadline-time.monotonic())
            atomic(ledger_path, ledger)
            require(remaining <= deadline-time.monotonic(), 'measured CPU encoding projection exceeds remaining budget')
        return value

    result = extract(spec, historical.parent, members, encode, output/'CONDITION_CACHE.npz', guard)
    require(result['status'] == 'COMPLETE' and result['total_windows'] == result['encoder_calls'] == 1522,
            'extraction returned an incomplete cache')
    write(output/'CACHE_RECEIPT.json', result)
    require(ledger['unique_histories'] == 1522 and ledger['determinism_repeats'] == 2
            and ledger['attempted'] == ledger['returned'] == ledger['validated'] == 1524
            and ledger['pending'] is None, 'complete encoder cache dose differs')
    require(encoder_tensor_digest(encoder.state_dict()) == expected, 'frozen encoder changed during cache generation')
    ledger['complete'] = True
    atomic(ledger_path, ledger)
    value = dict(contract_id=spec['contract_id'], status='COMPLETE', cache=result, counts=spec['limits'],
                 encoder_ledger=ledger, teacher_queries=0, policy_queries=0, optimizer_updates=0)
    write(output/'RECOVERY_RESULT.json', value)
    write(output/'NATIVE_RUNTIME.json', dict(schema='ab-b-coverage-condition-cache-runtime-v1',
        python=sys.version, torch_version=torch.__version__, numpy_version=np.__version__,
        contract_id=spec['contract_id'], encoder_tensor_sha256=expected, encoder_tensor_unchanged=True,
        encoder_conditioning_calls=1524, unique_histories=1522, repeated_histories=2,
        diffusion_policy_queries=0, student_head_forwards=0, optimizer_updates=0, native_controls=0,
        peak_child_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == '__main__':
    contract, scene, archive, output = map(Path, sys.argv[1:5])
    child(json.loads(contract.read_bytes()), scene, archive, output, float(sys.argv[5]))
