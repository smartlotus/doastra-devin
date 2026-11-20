"""CPU-only fixed-dose ordinary RGB context comparison, with full checkpoints."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import tarfile
import time
import zipfile

import numpy as np
import torch

from head import CachedActionHead


def require(condition, message):
    if not condition:
        raise ValueError(message)


def proof(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def write(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def atomic(path, value):
    temporary = path.with_suffix('.pending')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def inputs(spec, input_root):
    candidates = [p for p in input_root.rglob('RGB_CONTEXT_INPUT.npz')
                  if p.stat().st_size == spec['input_packet']['bytes']
                  and proof(p.read_bytes()) == spec['input_packet']]
    require(len(candidates) == 1, 'exact private input packet is absent or ambiguous')
    path = candidates[0]
    with zipfile.ZipFile(path) as archive:
        require(len(archive.infolist()) == 7 and sum(i.file_size for i in archive.infolist()) <= 4 * 1024**2
                and all(i.filename == Path(i.filename).name for i in archive.infolist()), 'input expansion differs')
    with np.load(path, allow_pickle=False) as packet:
        require(set(packet.files) == {'conditions', 'labels', 'train', 'ancestors', 'anchors', 'minimum', 'span'},
                'unexpected input field')
        values = {name: packet[name] for name in packet.files}
    for name, pin in spec['input_arrays'].items():
        array = values[name]
        require(list(array.shape) == pin['shape'] and str(array.dtype) == pin['dtype']
                and proof(np.ascontiguousarray(array).tobytes()) == {key: pin[key] for key in ('bytes', 'sha256')},
                'mounted array identity differs: ' + name)
    require(values['conditions'].shape == (1168, 278) and values['labels'].shape == (1168, 6, 2)
            and int(values['train'].sum()) == 945 and len(set(values['ancestors'])) == 28,
            'original partition inventory differs')
    return values


def fit(model, x, y, train, ancestors, output, tag, guard):
    rows, predictions = {}, []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), 64):
            guard()
            predictions.append(model(x[start:start+64]))
        normalized = torch.cat(predictions)
        physical = model.denormalize_actions(normalized)
        error = (physical-y).abs().double().numpy()*1000
        for name, mask in (('train', train), ('validation', ~train)):
            rows[name] = dict(windows=int(mask.sum()), physical_xy_mae_mm=float(error[mask].mean()),
                              normalized_predictions_sha256=sha256(normalized[mask].contiguous().numpy().tobytes()).hexdigest())
        rows['ancestors'] = {str(root): dict(windows=int((ancestors == root).sum()),
                                             physical_xy_mae_mm=float(error[ancestors == root].mean()))
                              for root in sorted(set(ancestors))}
        with (output / (tag + '_PREDICTIONS.npz')).open('xb') as stream:
            np.savez_compressed(stream, normalized_predictions=normalized.numpy(), physical_predictions_m=physical.numpy(),
                                physical_labels_m=y.numpy(), train=train, ancestors=ancestors)
    return rows


def save_checkpoint(path, payload):
    temporary = path.with_suffix('.pending')
    with temporary.open('wb') as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    previous = path.with_name(path.stem + '_PREVIOUS.pt')
    if path.exists():
        os.replace(path, previous)
    os.replace(temporary, path)


def train(model, x, y, train_indices, seed, binding, output, tag, guard, ledger, *, total=1000, resume=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.)
    sampler = np.random.default_rng(seed)
    permutation = sampler.permutation(train_indices)
    cursor = step = presentations = 0
    digest = sha256()
    # Save the exact ordered batches rather than an unrecoverable hasher state.
    batches = []
    if resume is not None:
        state = torch.load(resume, map_location='cpu', weights_only=False)
        require(state['binding'] == binding, 'resume input/arm/seed binding differs')
        require(state['committed_ledger'] == ledger and ledger['pending'] is None,
                'resume requires the exact committed cumulative ledger; reconcile outstanding attempts separately')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        sampler.bit_generator.state = state['sampler_rng']
        permutation, cursor = state['permutation'], state['cursor']
        step, presentations, batches = state['step'], state['presentations'], state['batches']
        torch.set_rng_state(state['torch_rng'])
        require(step <= total and presentations == 16 * step and len(batches) == step,
                'checkpoint counters differ')
    checkpoint = output / (tag + '_CURRENT.pt')
    def save():
        save_checkpoint(checkpoint, dict(schema='ab-b-rgb-context-training-v1', binding=binding,
            model=model.state_dict(), optimizer=optimizer.state_dict(), sampler_rng=sampler.bit_generator.state,
            permutation=permutation, cursor=cursor, step=step, presentations=presentations,
            batches=batches, torch_rng=torch.get_rng_state(),
            committed_ledger=json.loads(json.dumps(ledger))))
    try:
        model.train()
        while step < total:
            guard()
            if cursor+16 > len(permutation):
                permutation = sampler.permutation(train_indices)
                cursor = 0
            indices = permutation[cursor:cursor+16]
            ledger['optimizer_attempts'] = ledger.get('optimizer_attempts', 0) + 1
            ledger['pending'] = dict(endpoint=tag, next_step=step+1, reserved_presentations=16)
            atomic(output / 'LEDGER.json', ledger)
            optimizer.zero_grad(set_to_none=True)
            predicted = model(x[indices])
            target = model.normalize_actions(y[indices])
            loss = torch.nn.functional.smooth_l1_loss(predicted, target, beta=.02)
            require(torch.isfinite(loss).item(), 'training loss is nonfinite')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
            optimizer.step()
            cursor += 16
            step += 1
            presentations += 16
            batches.append(indices.tolist())
            ledger['counts']['optimizer_updates'] += 1
            ledger['presentations'] += 16
            ledger['pending'] = None
            if step % 100 == 0 or step == total:
                save()
                atomic(output / 'LEDGER.json', ledger)
    except Exception:
        # The last fully returned optimizer step is checkpointed only if no
        # attempt is outstanding. Otherwise retain the previous safe file.
        if ledger['pending'] is None:
            save()
        raise
    batch_raw = np.asarray(batches, dtype='<i8').tobytes()
    return dict(step=step, presentations=presentations, sampler_batches_sha256=sha256(batch_raw).hexdigest(),
                checkpoint=dict(path=checkpoint.name, **proof(checkpoint.read_bytes())))


def run(spec, output, input_root, guard, ledger):
    data = inputs(spec, input_root)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    require(not torch.cuda.is_initialized(), 'CPU-only process required')
    x, y = torch.from_numpy(data['conditions']), torch.from_numpy(data['labels'])
    indices = np.flatnonzero(data['train'])
    endpoints = []
    for seed in spec['seeds']:
        models = {name: CachedActionHead(data['minimum'], data['span'], seed, context=(name == 'RGB_CONTEXT'))
                  for name in ('BASE', 'RGB_CONTEXT')}
        with torch.no_grad():
            for start in range(0, len(x), 64):
                guard()
                require(torch.equal(models['BASE'](x[start:start+64, :266].contiguous()),
                                    models['RGB_CONTEXT'](x[start:start+64])), 'cloud initial parity differs')
        sampler_digest = None
        for arm, model in models.items():
            guard()
            tag = f'{arm}_{seed}'
            condition = x if arm == 'RGB_CONTEXT' else x[:, :266].contiguous()
            initial = fit(model, condition, y, data['train'], data['ancestors'], output, tag+'_INITIAL', guard)
            binding = dict(contract_id=spec['contract_id'], input_packet=spec['input_packet'],
                           arm=arm, seed=seed, total_updates=1000, batch_size=16,
                           optimizer='AdamW', lr=3e-4, weight_decay=0., beta=.02, grad_clip=10.)
            trained = train(model, condition, y, indices, seed, binding, output, tag, guard, ledger)
            if sampler_digest is None:
                sampler_digest = trained['sampler_batches_sha256']
            require(sampler_digest == trained['sampler_batches_sha256'], 'paired sample order differs')
            final = fit(model, condition, y, data['train'], data['ancestors'], output, tag+'_FINAL', guard)
            row = dict(arm=arm, seed=seed, initial=initial, final=final, training=trained,
                       initial_pair_parity=True, parameters=sum(p.numel() for p in model.parameters()))
            endpoints.append(row)
            write(output / (tag+'_ENDPOINT.json'), row)
    checks = []
    for seed in spec['seeds']:
        pair = {row['arm']: row for row in endpoints if row['seed'] == seed}
        base, context = pair['BASE'], pair['RGB_CONTEXT']
        gate = dict(seed=seed,
            diagnostic=context['final']['validation']['physical_xy_mae_mm'] <= .95*base['final']['validation']['physical_xy_mae_mm'],
            train_retention=context['final']['train']['physical_xy_mae_mm'] <= 1.05*base['final']['train']['physical_xy_mae_mm'],
            all_improve=all(row['final'][part]['physical_xy_mae_mm'] < row['initial'][part]['physical_xy_mae_mm']
                            for row in pair.values() for part in ('train', 'validation')))
        checks.append(gate)
    require(ledger['counts']['optimizer_updates'] == 4000 and ledger['presentations'] == 64000
            and ledger['pending'] is None, 'complete training dose differs')
    return dict(status='COMPLETE', endpoints=endpoints, checks=checks,
                decision='RGB_CONTEXT_FIT_SIGNAL_ONLY' if all(all(v for k, v in row.items() if k != 'seed')
                    for row in checks) else 'CLOSE_THIS_RGB_CONTEXT_FIT_RECIPE')


def cloud_job(spec):
    require(Path.cwd() == Path('/kaggle/working'), 'cloud working directory required')
    started = time.monotonic()
    output = Path('RGB_CONTEXT_FIT_EVIDENCE')
    output.mkdir(exist_ok=False)
    counts = dict(controls=0, physics_steps=0, teacher_queries=0, teacher_nfe=0, fte_queries=0, resets=0, optimizer_updates=0)
    ledger = dict(contract_id=spec['contract_id'], counts=counts, presentations=0, optimizer_attempts=0, pending=None)
    def guard():
        require(time.monotonic()-started < spec['shards'][0]['active_seconds'], 'active CPU deadline reached')
        require(not (output / 'STOP.json').exists(), 'scoped STOP before next optimizer attempt')
    def timeout(*_):
        raise TimeoutError('CPU fit wall cap')
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(spec['shards'][0]['active_seconds'])
    failure = None
    try:
        require(datetime.now(timezone.utc) < datetime.fromisoformat(spec['latest_compute_start_utc']), 'start window expired')
        result = run(spec, output, Path('/kaggle/input'), guard, ledger)
    except Exception as error:
        failure = dict(type=type(error).__name__, message=str(error)[:300])
        result = dict(status='INCOMPLETE', endpoints=[json.loads(path.read_bytes()) for path in sorted(output.glob('*_ENDPOINT.json'))])
    finally:
        signal.alarm(60)
    atomic(output / 'LEDGER.json', ledger)
    result.update(contract_id=spec['contract_id'], shard=1, diagnostic_type='rgb_context_cpu_fit', counts=counts,
                  presentations=ledger['presentations'], pending=ledger['pending'], episodes=[], samples=[], failure=failure,
                  automatic_replay=False, elapsed_seconds=time.monotonic()-started,
                  torch_version=torch.__version__, numpy_version=np.__version__, cpu_threads=torch.get_num_threads(), gpu_enabled=False,
                  scope='Historical action fit only; no encoder execution, native behavior or new-method conclusion.')
    write(output / 'TERMINAL.json', result)
    files = sorted(path for path in output.iterdir() if path.is_file() and path.suffix != '.pending')
    members = [dict(path=path.name, **proof(path.read_bytes())) for path in files]
    require(sum(512+((row['bytes']+511)//512)*512 for row in members)+10240 <= spec['shards'][0]['archive_cap_bytes'],
            'full evidence archive exceeds cap')
    archive = Path('AB_B_B02A_NATIVE.tar')
    with tarfile.open(archive, 'x', format=tarfile.USTAR_FORMAT) as tar:
        for path in files:
            tar.add(path, arcname=path.name, recursive=False)
    result['archive'] = dict(name=archive.name, **proof(archive.read_bytes()), members=members)
    write(Path('AB_B_B02A_RESULT.json'), result)
    signal.alarm(0)
