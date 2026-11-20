"""Run two disposable updates per endpoint with both real private source archives in RAM."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
import types

import numpy as np
import torch

import entry


def fetch(source, maximum=16*1024**2):
    from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
    from research.kaggle_adapter_20261024.account import authenticated_api
    request = ApiDownloadKernelOutputRequest()
    request.owner_slug, request.kernel_slug = source['compute']['ref'].split('/')
    request.file_path, request.version_number = 'AB_B_B02A_NATIVE.tar', source['compute']['version']
    capacity = source['archive']['bytes']
    if capacity > maximum:
        raise ValueError('RAM qualification archive capacity exceeded')
    with authenticated_api().build_kaggle_client() as client:
        with client.kernels.kernels_api_client.download_kernel_output(request) as response:
            raw = response.raw.read(capacity+1, decode_content=True)
    if sha256(raw).hexdigest() != source['archive']['sha256'] or len(raw) != capacity:
        raise ValueError('exact source download differs')
    return raw


def main():
    target = entry.HERE/'QUALIFICATION_001.json'
    entry.require(not target.exists(), 'qualification already recorded')
    sys.path.append(str(entry.ROOT/'.runtime/kaggle_adapter_20261024/venv/Lib/site-packages'))
    for name, code in entry.sources().items():
        module = types.ModuleType(Path(name).stem)
        sys.modules[module.__name__] = module
        exec(compile(code, name, 'exec'), module.__dict__)
    worker = sys.modules['matched_worker']
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    full = entry.spec_for_dose()
    cache, parent = (fetch(full[key]) for key in ('cache', 'parent'))
    inputs = worker.load_cache(cache, full)
    data, training, diagnostic, recovery, cuts = inputs
    schedules = {}
    for seed in full['seeds']:
        matrices = worker.schedules(training, recovery, seed, 500)
        assert not any(np.isin(matrix, diagnostic).any() for matrix in matrices.values())
        assert np.isin(matrices['HISTORICAL'], training).all()
        assert len(np.unique(matrices['HISTORICAL'])) == 945
        for group, index in zip(recovery, range(4), strict=True):
            values = matrices['RECOVERY'][:, 8+2*index:10+2*index]
            assert np.isin(values, group).all() and len(np.unique(values)) == len(group)
            counts = np.unique(values, return_counts=True)[1]
            assert int(counts.max()-counts.min()) <= 1
        schedules[str(seed)] = {name: worker.array_proof(value) for name, value in matrices.items()}
    spec = dict(full, contract_id='disposable_real_source_qualification',
                optimizer=dict(full['optimizer'], updates_per_endpoint=2),
                limits=dict(full['limits'], optimizer_updates=8, presentations=128))
    counts = {key: 0 for key in spec['limits'] if key != 'presentations'}
    ledger = dict(contract_id=spec['contract_id'], counts=counts, attempts=0, presentations=0, pending=None)
    temp_root = entry.WORK.parent
    with tempfile.TemporaryDirectory(dir=temp_root, prefix='matched_fit_smoke_') as path:
        rows = worker.run(spec, Path(path), *inputs, parent, lambda: None, ledger)
        for row in rows:
            pin = row['trained']['checkpoint']
            body = (Path(path)/pin['path']).read_bytes()
            assert worker.proof(body) == {key: pin[key] for key in ('bytes', 'sha256')}
            state = torch.load(Path(path)/pin['path'], map_location='cpu', weights_only=False)
            assert state['completed_updates'] == 2 and state['committed_ledger']['pending'] is None
    result = dict(status='REAL_CACHE_MATCHED_PAIR_SMOKE_PASS', observed_utc=datetime.now(timezone.utc).isoformat(),
        source_hashes=entry.file_pins(), cache=full['cache']['archive'], parent=full['parent']['archive'],
        optimizer_updates=counts['optimizer_updates'], presentations=ledger['presentations'],
        initial_pair_hashes={str(row['seed']): row['initial']['physical_sha256'] for row in rows},
        recovery_root_sizes=[len(group) for group in recovery], schedules=schedules,
        raw_input_archives_persisted=False, disposable_checkpoints_removed=True,
        torch_version=str(torch.__version__), numpy_version=np.__version__)
    worker.write(target, result)
    print(json.dumps({key: result[key] for key in ('status', 'optimizer_updates', 'presentations', 'initial_pair_hashes')}))


if __name__ == '__main__':
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    try:
        main()
    except Exception as error:
        detail = str(error)[:220] if isinstance(error, ValueError) else None
        print(json.dumps(dict(error_type=type(error).__name__, safe_detail=detail)))
        raise SystemExit(1) from None
