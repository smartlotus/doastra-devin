"""Fit the frozen paired-label gate in the cloud and save optimizer recovery state."""
from __future__ import annotations

import hashlib
import math
import os

import numpy as np

from .a04_pair_data import FEATURE_FIELDS, FEATURE_SCHEMA, VALID_OUTCOMES
from .native_interface import commit, read, sha


def training_data(spec, labels):
    if (labels['run_id'] != spec['run_id'] or labels['binding'] != spec['binding']
            or labels['feature_schema'] != FEATURE_SCHEMA or tuple(labels['feature_fields']) != FEATURE_FIELDS):
        raise ValueError('A04 training labels have a different run or feature identity')
    rows = labels['rows']
    if [row['slot'] for row in rows] != spec['slots']:
        raise ValueError('A04 training input changed the frozen cut denominator or order')
    recipe = spec['training']
    roots = {slot['root_id'] for slot in spec['slots']}
    fit, validate = set(recipe['fit_roots']), set(recipe['validation_roots'])
    if not fit or not validate or fit & validate or fit | validate != roots:
        raise ValueError('A04 training and validation require a complete split by root')
    groups = {'fit': [], 'validation': []}
    for row in rows:
        label = row['label']
        if label is None:
            if not row['missing_reasons']:
                raise ValueError('Missing A04 label requires a disposition')
            continue
        if type(label) is not int or label not in (-1, 0, 1) or row['missing_reasons']:
            raise ValueError('A04 training requires a known paired success difference')
        if row['cut_identity']['slot'] != row['slot']:
            raise ValueError('A04 training label refers to another cut')
        outcomes = []
        for action in ('continue', 'replace'):
            branch = row['branches'][action]
            if (branch['committed'] is not True or branch['status'] not in VALID_OUTCOMES
                    or type(branch['full_success']) is not bool
                    or branch['full_success'] != (branch['status'] == 'SUCCESS')):
                raise ValueError('A04 training label requires both committed full outcomes')
            outcomes.append(int(branch['full_success']))
        if label != outcomes[1]-outcomes[0]:
            raise ValueError('A04 label disagrees with the native paired outcomes')
        features = np.asarray(row['features'], dtype=np.float32)
        if features.shape != (len(FEATURE_FIELDS),) or not np.isfinite(features).all():
            raise ValueError('A04 training feature vector is incomplete or nonfinite')
        key = 'fit' if row['slot']['root_id'] in fit else 'validation'
        groups[key].append((row['slot']['cut_id'], features, label))
    return groups


def checkpoint_paths(evidence, seed, slot):
    base = evidence/f'GATE_{seed}_CHECKPOINT_{slot}'
    return base.with_suffix('.pt'), base.with_suffix('.json')


def latest_checkpoint(evidence, seed, binding):
    records = []
    for slot in (0, 1):
        path, metadata = checkpoint_paths(evidence, seed, slot)
        if not metadata.exists():
            continue
        value = read(metadata)
        if value['binding'] != binding or value['seed'] != seed:
            raise ValueError('Foreign A04 optimizer checkpoint')
        if path.is_file() and path.stat().st_size == value['bytes'] and sha(path) == value['sha256']:
            records.append((value['updates'], path, value))
    return max(records, key=lambda record: record[0], default=(0, None, None))


def save_checkpoint(torch, evidence, binding, seed, updates, model, optimizer, sampler):
    path, metadata = checkpoint_paths(evidence, seed, updates % 2)
    temporary = path.with_suffix('.part')
    with temporary.open('xb') as stream:
        torch.save(dict(binding=binding, seed=seed, updates=updates,
            model=model.state_dict(), optimizer=optimizer.state_dict(),
            torch_rng=torch.get_rng_state(), sampler_rng=sampler.get_state()), stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    proof = dict(binding=binding, seed=seed, updates=updates, file=path.name,
                 bytes=path.stat().st_size, sha256=sha(path))
    commit(metadata, proof)
    return proof


def train(spec, label_path, evidence, budget, *, resume=False):
    """Execute only the frozen training recipe, using the same A04 budget writer."""
    import torch

    if (evidence/'TRAINING_RESULT.json').exists():
        raise FileExistsError('Reconcile the accepted A04 training result')
    recipe = spec['training']
    seeds, updates, width = recipe['seeds'], recipe['updates_per_seed'], recipe['hidden_width']
    learning_rate = recipe['learning_rate']
    if (len(seeds) != 2 or len(set(seeds)) != 2 or any(type(seed) is not int or seed < 0 for seed in seeds)
            or type(updates) is not int or not 1 <= updates <= 1000 or recipe['batch_size'] != 64
            or type(width) is not int or width <= 0 or (len(FEATURE_FIELDS)+2)*width+1 > 500000
            or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError('A04 training recipe exceeds the frozen architecture or cost bounds')
    if budget.value['pending'] is not None:
        raise ValueError('Resolve the existing UNKNOWN operation before fitting')
    groups = training_data(spec, read(label_path))
    dataset = dict(run_id=spec['run_id'], binding=spec['binding'], labels_sha256=sha(label_path),
                   fit_cut_ids=[row[0] for row in groups['fit']],
                   validation_cut_ids=[row[0] for row in groups['validation']], recipe=recipe)
    result = dict(schema='ab-a-a04-training-v1', input=dataset, endpoints=[], automatic_replay=False)
    if not groups['fit'] or not groups['validation'] or not any(row[2] for row in groups['fit']):
        if budget.counts['optimizer_updates']:
            raise ValueError('A04 incomplete labels conflict with prior fitting costs')
        result.update(status='INCONCLUSIVE', reason='MISSING_KNOWN_SPLIT_OR_ONLY_TIES_IN_FIT', optimizer_updates=0)
        commit(evidence/'TRAINING_RESULT.json', result)
        return result
    x = np.stack([row[1] for row in groups['fit']])
    center, scale = x.mean(axis=0, dtype=np.float64), x.std(axis=0, dtype=np.float64)
    scale[scale == 0] = 1
    dataset.update(center=center.tolist(), scale=scale.tolist(), feature_fields=list(FEATURE_FIELDS))
    input_path = evidence/'TRAINING_INPUT.json'
    if resume:
        if read(input_path) != dataset:
            raise ValueError('A04 optimizer input differs from the original fitting manifest')
    else:
        if input_path.exists() or any(evidence.glob('GATE_*_CHECKPOINT_*')):
            raise FileExistsError('Reconcile the same A04 optimizer run')
        commit(input_path, dataset)
    binding = hashlib.sha256(input_path.read_bytes()).hexdigest()
    states = [latest_checkpoint(evidence, seed, binding) for seed in seeds]
    cursors = [state[0] for state in states]
    if (sum(cursors) != budget.counts['optimizer_updates'] or any(n > updates for n in cursors)
            or (cursors[1] and cursors[0] != updates)):
        raise ValueError('A04 optimizer checkpoint does not reconcile with charged updates')
    fit_x = torch.from_numpy(((x-center)/scale).astype(np.float32))
    fit_y = torch.tensor([row[2] for row in groups['fit']], dtype=torch.float32)
    validation_x = torch.from_numpy(((np.stack([row[1] for row in groups['validation']])-center)/scale).astype(np.float32))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for seed, (cursor, path, endpoint) in zip(seeds, states, strict=True):
        budget.guard()
        torch.manual_seed(seed)
        model = torch.nn.Sequential(torch.nn.Linear(len(FEATURE_FIELDS), width), torch.nn.ReLU(), torch.nn.Linear(width, 1))
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        sampler = torch.Generator(device='cpu').manual_seed(seed)
        if path is not None:
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            if (checkpoint['binding'], checkpoint['seed'], checkpoint['updates']) != (binding, seed, cursor):
                raise ValueError('A04 saved optimizer state has a different identity')
            model.load_state_dict(checkpoint['model'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            torch.set_rng_state(checkpoint['torch_rng'])
            sampler.set_state(checkpoint['sampler_rng'])
        for index in range(cursor, updates):
            budget.reserve(f'gate:{seed}:update{index+1}', optimizer_updates=1)
            sample = torch.randint(len(fit_y), (64,), generator=sampler)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(fit_x[sample]).squeeze(1), fit_y[sample])
            if not torch.isfinite(loss):
                raise ValueError('A04 gate loss became nonfinite')
            loss.backward()
            optimizer.step()
            endpoint = save_checkpoint(torch, evidence, binding, seed, index+1, model, optimizer, sampler)
            budget.completed()
        with torch.inference_mode():
            predictions = model(validation_x).squeeze(1).tolist()
        result['endpoints'].append(dict(seed=seed, checkpoint=endpoint,
            validation=[dict(cut_id=row[0], target=row[2], score=score)
                        for row, score in zip(groups['validation'], predictions, strict=True)]))
    result.update(status='A04_FIT_COMPLETE_PENDING_VALIDATION', optimizer_updates=budget.counts['optimizer_updates'])
    commit(evidence/'TRAINING_RESULT.json', result)
    return result
