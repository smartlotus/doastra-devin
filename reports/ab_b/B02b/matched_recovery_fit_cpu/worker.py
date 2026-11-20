"""Matched CPU supervision comparison using the byte-verified common cache."""
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import signal
import tarfile
import time
import zipfile

import numpy as np
import torch

from head import CachedActionHead
from rgb_worker import atomic, proof, require, save_checkpoint, write


def array_proof(array):
    return dict(**proof(np.ascontiguousarray(array).tobytes()), shape=list(array.shape), dtype=str(array.dtype))


def archive_member(raw, name, pin):
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as archive:
        matches = [item for item in archive if item.name == name]
        require(len(matches) == 1 and matches[0].isfile() and matches[0].size == pin['bytes'],
                'pinned archive member absent or ambiguous')
        with archive.extractfile(matches[0]) as stream:
            body = stream.read(pin['bytes'] + 1)
    require(proof(body) == pin, 'archive member bytes differ')
    return body


def mounted_archive(root, pin):
    name = 'AB_B_B02A_NATIVE.tar'
    matches = []
    for path in root.rglob(name):
        if path.stat().st_size == pin['bytes']:
            raw = path.read_bytes()
            if proof(raw) == pin:
                matches.append(raw)
    require(len(matches) == 1, 'exact mounted archive absent or ambiguous')
    return matches[0]


def load_cache(raw, spec):
    source = spec['cache']
    require(proof(raw) == source['archive'], 'cache archive identity differs')
    payload = archive_member(raw, 'CONDITION_CACHE.npz', source['member'])
    expected = source['arrays']
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        require(len(names) == len(expected) and set(names) == {key+'.npy' for key in expected}
                and sum(row.file_size for row in archive.infolist()) <= 4*1024**2, 'cache expansion differs')
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        data = {name: archive[name] for name in expected}
    require({name: array_proof(array) for name, array in data.items()} == expected, 'cache array bytes differ')
    require(data['conditions'].shape == (1522, 266) and data['labels'].shape == (1522, 6, 2)
            and np.isfinite(data['conditions']).all() and np.isfinite(data['labels']).all(), 'invalid cache')
    historical, recovery = data['source_kind'] == 'historical', data['source_kind'] == 'recovery'
    training = np.flatnonzero(historical & data['train'])
    diagnostic = np.flatnonzero(historical & ~data['train'])
    groups = [np.flatnonzero(recovery & (data['ancestors'] == row['physical_root_sha256']))
              for row in source['roots']]
    require(len(training) == 945 and len(diagnostic) == 223 and int(recovery.sum()) == 354
            and len({row['physical_root_sha256'] for row in source['roots']}) == 4
            and [len(group) for group in groups] == [49, 99, 129, 77]
            and data['train'][recovery].all(), 'cache group or split differs')
    cuts = np.array([group[0] for group in groups])
    require(np.array_equal(data['anchors'][cuts], [row['cut_after_executed_control'] for row in source['roots']]),
            'initial cut identities differ')
    lower, upper = (np.asarray(row, dtype=np.float32) for row in spec['action_bounds_m'])
    outside = np.any((data['labels'] < lower) | (data['labels'] > upper), axis=-1)
    require(int(outside[historical].sum()) == 7 and not outside[recovery].any(),
            'unexpected action bounds counts')
    return data, training, diagnostic, groups, cuts


def cycling_batches(indices, size, rng):
    """Yield complete draws while consuming every row of each permutation."""
    permutation = rng.permutation(indices)
    cursor = 0
    while True:
        tail = permutation[cursor:cursor+size]
        if len(tail) == size:
            yield tail
            cursor += size
        else:
            permutation = rng.permutation(indices)
            if len(tail):
                # Move overlaps after the current draw. Keep the complete next cycle.
                front = ~np.isin(permutation, tail)
                permutation = np.concatenate((permutation[front], permutation[~front]))
            cursor = size - len(tail)
            yield np.concatenate((tail, permutation[:cursor]))


def schedules(training, groups, seed, steps):
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    historical = cycling_batches(training, 16, rngs[0])
    recovery = [cycling_batches(group, 2, rng) for group, rng in zip(groups, rngs[1:], strict=True)]
    control = np.stack([next(historical) for _ in range(steps)])
    treatment = np.concatenate((control[:, :8], np.stack([
        np.concatenate([next(stream) for stream in recovery]) for _ in range(steps)])), axis=1)
    require(np.array_equal(control[:, :8], treatment[:, :8])
            and all(len(set(row)) == 16 for matrix in (control, treatment) for row in matrix),
            'matched batch schedule differs')
    return {'HISTORICAL': control, 'RECOVERY': treatment}


def parent_model(raw, spec, seed, data):
    source = spec['parent']
    row = next(item for item in source['endpoints'] if item['seed'] == seed)
    pin = row['checkpoint']
    body = archive_member(raw, pin['path'], {key: pin[key] for key in ('bytes', 'sha256')})
    # This private byte-verified original checkpoint contains numpy sampler state.
    state = torch.load(io.BytesIO(body), map_location='cpu', weights_only=False)
    binding = state['binding']
    require(state['schema'] == 'ab-b-rgb-context-training-v1'
            and (binding['contract_id'], binding['arm'], binding['seed']) == (source['contract_id'], 'BASE', seed)
            and state['step'] == 1000 and state['presentations'] == 16000
            and array_proof(np.asarray(state['batches'], dtype='<i8'))['sha256'] == row['sampler_sha256'],
            'starting checkpoint training identity differs')
    model = CachedActionHead(data['minimum'], data['span'], seed)
    model.load_state_dict(state['model'], strict=True)
    require(np.array_equal(model.minimum.numpy(), data['minimum'])
            and np.array_equal(model.span.numpy(), data['span'])
            and sum(p.numel() for p in model.parameters()) == 138252, 'starting head changed')
    return model


def measure(model, x, y, groups, path, guard):
    model.eval()
    with torch.inference_mode():
        predictions = []
        for chunk in x.split(64):
            guard()
            predictions.append(model(chunk))
        normalized = torch.cat(predictions)
        physical = model.denormalize_actions(normalized).numpy()
    per_window = np.abs(physical.astype('f8') - y.numpy()).mean(axis=(1, 2))*1000
    with path.open('xb') as stream:
        np.savez_compressed(stream, normalized=normalized.numpy(), physical_m=physical)
    return dict(physical_sha256=array_proof(physical)['sha256'],
        by_partition={name: dict(windows=len(index), mae_mm=float(per_window[index].mean()))
                      for name, index in groups.items()})


def train(model, x, y, batches, output, binding, guard, ledger, spec):
    tag = binding['tag']
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec['optimizer']['lr'], weight_decay=0.)
    checkpoint = output/(tag+'_CURRENT.pt')
    count = 0

    def save():
        save_checkpoint(checkpoint, dict(schema='ab-b-matched-recovery-head-v1', binding=binding,
            model=model.state_dict(), optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
            schedule=batches, completed_updates=count, committed_ledger=ledger))

    try:
        model.train()
        for indices in batches:
            guard()
            require(ledger['attempts'] < spec['limits']['optimizer_updates'], 'optimizer cap')
            ledger['attempts'] += 1
            ledger['pending'] = dict(tag=tag, update=count+1, reserved_presentations=16)
            atomic(output/'LEDGER.json', ledger)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.smooth_l1_loss(model(x[indices]), model.normalize_actions(y[indices]), beta=.02)
            require(torch.isfinite(loss).item(), 'nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
            optimizer.step()
            count += 1
            ledger['counts']['optimizer_updates'] += 1
            ledger['presentations'] += 16
            ledger['pending'] = None
            if count % 100 == 0 or count == len(batches):
                save()
                atomic(output/'LEDGER.json', ledger)
    except Exception:
        if ledger['pending'] is None:
            save()
            atomic(output/'LEDGER.json', ledger)
        raise
    return dict(updates=count, presentations=count*16, checkpoint=dict(path=checkpoint.name, **proof(checkpoint.read_bytes())),
                schedule=array_proof(batches), retention=array_proof(batches[:, :8]),
                additional_unique=int(np.unique(batches[:, 8:]).size))


def run(spec, output, data, training, diagnostic, recovery, cuts, parent, guard, ledger):
    x, y = (torch.from_numpy(data[name]) for name in ('conditions', 'labels'))
    recovery_rows = np.concatenate(recovery)
    groups = {'historical_train': training, 'historical_diagnostic': diagnostic,
              'student_cuts': cuts, 'teacher_followed': np.setdiff1d(recovery_rows, cuts)}
    groups.update({f'recovery_root_{i+1}': rows for i, rows in enumerate(recovery)})
    endpoints = []
    starts = {}
    for seed in spec['seeds']:
        matrices = schedules(training, recovery, seed, spec['optimizer']['updates_per_endpoint'])
        pair = []
        for arm, matrix in matrices.items():
            guard()
            model = parent_model(parent, spec, seed, data)
            tag = f'{arm}_{seed}'
            initial = measure(model, x, y, groups, output/(tag+'_INITIAL.npz'), guard)
            pair.append((arm, matrix, model, tag, initial))
        require(pair[0][-1] == pair[1][-1], 'paired initialization differs')
        starts[seed] = pair
    for seed, pair in starts.items():
        for arm, matrix, model, tag, initial in pair:
            binding = dict(tag=tag, arm=arm, seed=seed, contract_id=spec['contract_id'],
                           input_cache=spec['cache']['member'], parent=next(
                               row['checkpoint'] for row in spec['parent']['endpoints'] if row['seed'] == seed))
            trained = train(model, x, y, matrix, output, binding, guard, ledger, spec)
            final = measure(model, x, y, groups, output/(tag+'_FINAL.npz'), guard)
            trained['initial_cut_presentations'] = int(np.isin(matrix, cuts).sum())
            trained['recovery_root_presentations'] = [int(np.isin(matrix, rows).sum()) for rows in recovery]
            row = dict(seed=seed, arm=arm, initial=initial, final=final, trained=trained)
            endpoints.append(row)
            write(output/(tag+'_ENDPOINT.json'), row)
    require(ledger['counts']['optimizer_updates'] == ledger['attempts'] == spec['limits']['optimizer_updates']
            and ledger['presentations'] == spec['limits']['presentations'] and ledger['pending'] is None,
            'completed update/presentation counts differ')
    return endpoints


def cloud_job(spec):
    require(Path.cwd() == Path('/kaggle/working'), 'cloud working directory required')
    started = time.monotonic()
    output = Path('MATCHED_RECOVERY_FIT_EVIDENCE')
    output.mkdir()
    counts = {key: 0 for key in spec['limits'] if key != 'presentations'}
    ledger = dict(contract_id=spec['contract_id'], counts=counts, attempts=0, presentations=0, pending=None)
    active = spec['shards'][0]['active_seconds']

    def guard():
        require(time.monotonic()-started < active and not (output/'STOP.json').exists(), 'CPU limit or scoped STOP')

    def timeout(*_):
        raise TimeoutError('CPU fit wall cap')

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(active)
    failure = None
    try:
        require(datetime.now(timezone.utc) < datetime.fromisoformat(spec['latest_compute_start_utc']), 'start window expired')
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        require(not torch.cuda.is_available() and not torch.cuda.is_initialized(), 'CPU-only process required')
        root = Path('/kaggle/input')
        inputs = load_cache(mounted_archive(root, spec['cache']['archive']), spec)
        parent = mounted_archive(root, spec['parent']['archive'])
        require(len(parent) == spec['parent']['archive']['bytes'], 'parent archive size differs')
        endpoints = run(spec, output, *inputs, parent, guard, ledger)
    except Exception as error:
        failure = dict(type=type(error).__name__, message=str(error)[:300])
        endpoints = [json.loads(path.read_bytes()) for path in sorted(output.glob('*_ENDPOINT.json'))]
    finally:
        signal.alarm(60)
    atomic(output/'LEDGER.json', ledger)
    result = dict(status='COMPLETE' if failure is None else 'INCOMPLETE', endpoints=endpoints,
        contract_id=spec['contract_id'], shard=1, diagnostic_type='matched_recovery_supervision_fit',
        counts=counts, presentations=ledger['presentations'], optimizer_attempts=ledger['attempts'],
        pending=ledger['pending'], failure=failure, episodes=[], samples=[], automatic_replay=False,
        elapsed_seconds=time.monotonic()-started, torch_version=str(torch.__version__),
        numpy_version=np.__version__, cpu_threads=torch.get_num_threads(), gpu_enabled=False)
    write(output/'TERMINAL.json', result)
    files = sorted(path for path in output.iterdir() if path.is_file() and path.suffix != '.pending')
    members = [dict(path=path.name, **proof(path.read_bytes())) for path in files]
    require(sum(512+((row['bytes']+511)//512)*512 for row in members)+10240 <= spec['shards'][0]['archive_cap_bytes'],
            'evidence archive exceeds cap')
    archive = Path('AB_B_B02A_NATIVE.tar')
    with tarfile.open(archive, 'x', format=tarfile.USTAR_FORMAT) as tar:
        for path in files:
            tar.add(path, arcname=path.name, recursive=False)
    result['archive'] = dict(name=archive.name, **proof(archive.read_bytes()), members=members)
    write(Path('AB_B_B02A_RESULT.json'), result)
    signal.alarm(0)
