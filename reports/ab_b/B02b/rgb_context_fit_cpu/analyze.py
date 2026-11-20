"""Independently recompute the paired decision from bounded original prediction tables."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
WORK = ROOT / '.runtime/ab_b_local_20261110/rgb_context_fit_cpu_001'
TABLES = WORK / 'prediction_readback'


def read(path):
    return json.loads(path.read_bytes())


def proof(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    spec, collection = read(WORK / 'CONTRACT_FROZEN.json'), read(WORK / 'PREDICTION_COLLECTION_001.json')
    compact_raw = (TABLES / 'AB_B_B02A_RESULT.json').read_bytes()
    result = json.loads(compact_raw)
    require(proof(compact_raw) == collection['compact'] and result['contract_id'] == spec['contract_id']
            and collection['compute']['kernel_id'] == 145157970 and collection['compute']['version'] == 1
            and result['status'] == 'COMPLETE' and result['failure'] is result['pending'] is None,
            'exact completed compute differs')
    expected_counts = dict(controls=0, physics_steps=0, teacher_queries=0, teacher_nfe=0,
                           fte_queries=0, resets=0, optimizer_updates=4000)
    require(result['counts'] == expected_counts and result['presentations'] == 64000
            and result['elapsed_seconds'] <= 360 and result['gpu_enabled'] is False,
            'complete CPU dose or budget differs')
    raw = (WORK / 'input/RGB_CONTEXT_INPUT.npz').read_bytes()
    require(proof(raw) == spec['input_packet'], 'qualified original input changed')
    with np.load(WORK / 'input/RGB_CONTEXT_INPUT.npz', allow_pickle=False) as packet:
        labels, train, ancestors, minimum, span = (packet[name] for name in
            ('labels', 'train', 'ancestors', 'minimum', 'span'))
    require(labels.shape == (1168, 6, 2) and int(train.sum()) == 945, 'original partition differs')
    members = {row['path']: row for row in result['archive']['members']}
    expected_endpoints = {(arm, seed) for arm in ('BASE', 'RGB_CONTEXT') for seed in spec['seeds']}
    require({(row['arm'], row['seed']) for row in result['endpoints']} == expected_endpoints
            and len(result['endpoints']) == 4, 'fixed endpoint roster differs')
    rows, initial_hashes, tables_checked, max_conversion_difference = [], {}, 0, 0.
    for row in result['endpoints']:
        arm, seed = row['arm'], row['seed']
        require(row['training']['step'] == 1000 and row['training']['presentations'] == 16000
                and row['initial_pair_parity'] is True, 'endpoint dose or initial parity differs')
        checkpoint = row['training']['checkpoint']
        require({key: members[checkpoint['path']][key] for key in ('bytes', 'sha256')}
                == {key: checkpoint[key] for key in ('bytes', 'sha256')}
                and checkpoint['path'].replace('_CURRENT.pt', '_CURRENT_PREVIOUS.pt') in members,
                'full current/previous checkpoints missing from cloud archive')
        record = dict(arm=arm, seed=seed, sampler_batches_sha256=row['training']['sampler_batches_sha256'])
        for point in ('INITIAL', 'FINAL'):
            name = f'{arm}_{seed}_{point}_PREDICTIONS.npz'
            path = TABLES / name
            raw = path.read_bytes()
            pin = proof(raw)
            require(pin == collection['tables'][name]
                    and pin == {key: members[name][key] for key in ('bytes', 'sha256')}, 'original table bytes differ')
            with zipfile.ZipFile(path) as archive:
                require(sum(item.file_size for item in archive.infolist()) < 1024**2, 'prediction expansion exceeds bound')
            with np.load(path, allow_pickle=False) as source:
                require(set(source.files) == {'normalized_predictions', 'physical_predictions_m', 'physical_labels_m',
                                               'train', 'ancestors'}, 'table fields differ')
                normalized, physical = source['normalized_predictions'], source['physical_predictions_m']
                require(normalized.shape == physical.shape == labels.shape and normalized.dtype == physical.dtype == np.float32
                        and np.isfinite(normalized).all() and np.isfinite(physical).all()
                        and np.array_equal(source['physical_labels_m'], labels)
                        and np.array_equal(source['train'], train) and np.array_equal(source['ancestors'], ancestors),
                        'original labels/partition/table values differ')
            expected_physical = (normalized+np.float32(1))/np.float32(2)*span+minimum
            difference = float(np.max(np.abs(expected_physical-physical)))
            require(difference <= 5e-8, 'physical normalization differs')
            max_conversion_difference = max(max_conversion_difference, difference)
            if point == 'INITIAL':
                digest = sha256(normalized.tobytes()).hexdigest()
                require(seed not in initial_hashes or initial_hashes[seed] == digest, 'paired initialization predictions differ')
                initial_hashes[seed] = digest
            errors = np.abs(physical-labels).astype(np.float64)*1000
            values = {}
            for partition, mask in (('train', train), ('validation', ~train)):
                predicted = row[point.lower()][partition]
                value = float(errors[mask].mean())
                require(predicted['windows'] == int(mask.sum())
                        and np.isclose(value, predicted['physical_xy_mae_mm'], rtol=0, atol=1e-12)
                        and sha256(normalized[mask].tobytes()).hexdigest() == predicted['normalized_predictions_sha256'],
                        'independent partition metric differs')
                values[partition] = value
            for ancestor in sorted(set(ancestors)):
                expected = row[point.lower()]['ancestors'][str(ancestor)]
                mask = ancestors == ancestor
                require(expected['windows'] == int(mask.sum()) and np.isclose(float(errors[mask].mean()),
                        expected['physical_xy_mae_mm'], rtol=0, atol=1e-12), 'per-ancestor metric differs')
            record[point.lower()] = values
            tables_checked += 1
        rows.append(record)
    comparisons = []
    for seed in spec['seeds']:
        pair = {row['arm']: row for row in rows if row['seed'] == seed}
        baseline, context = pair['BASE'], pair['RGB_CONTEXT']
        require(baseline['sampler_batches_sha256'] == context['sampler_batches_sha256'], 'matched sample order differs')
        ratio = context['final']['validation']/baseline['final']['validation']
        checks = dict(diagnostic=ratio <= .95,
                      train_retention=context['final']['train']/baseline['final']['train'] <= 1.05,
                      all_improve=all(row['final'][partition] < row['initial'][partition]
                                      for row in pair.values() for partition in ('train', 'validation')))
        actual = next(row for row in result['checks'] if row['seed'] == seed)
        require(actual == dict(seed=seed, **checks), 'registered gate differs')
        comparisons.append(dict(seed=seed, diagnostic_context_over_base_ratio=ratio,
                                diagnostic_relative_change_percent=100*(ratio-1), checks=checks))
    decision = ('RGB_CONTEXT_FIT_SIGNAL_ONLY' if all(all(row['checks'].values()) for row in comparisons)
                else 'CLOSE_THIS_RGB_CONTEXT_FIT_RECIPE')
    require(decision == result['decision'], 'registered decision differs')
    accepted_path = WORK / 'shard_01/ARCHIVE_ACCEPTANCE.json'
    archive_accepted = False
    if accepted_path.exists():
        accepted = read(accepted_path)
        require(accepted['contract_id'] == spec['contract_id'] and accepted['provider_readback'] == 'FULL_BYTE_SHA256_PASS'
                and accepted['compute']['kernel_id'] == 145157970 and accepted['compute']['version'] == 1
                and accepted['compact_result'] == proof(compact_raw)
                and all(accepted['uploaded'][key] == result['archive'][key] for key in ('bytes', 'sha256')),
                'durable original archive acceptance differs')
        archive_accepted = True
    answer = dict(status='INDEPENDENT_CPU_FIT_METRICS_PASS', decision=decision, contract_id=spec['contract_id'],
                  observed_utc=datetime.now(timezone.utc).isoformat(), source=collection['compute'],
                  compact=proof(compact_raw), tables_checked=tables_checked, ancestor_metric_checks=224,
                  original_initial_predictions_bitwise_equal=True, max_conversion_difference_m=max_conversion_difference,
                  endpoints=rows, comparisons=comparisons, counts=expected_counts, presentations=64000,
                  active_seconds=result['elapsed_seconds'], torch_version=result['torch_version'],
                  durable_archive_accepted=archive_accepted,
                  scope='Offline action fit; no new student task behavior, serving parity or method novelty.',
                  code=proof(Path(__file__).read_bytes()))
    filename = 'INDEPENDENT_FIT_ACCEPTED_001.json' if archive_accepted else 'INDEPENDENT_FIT_COMPUTE_001.json'
    with (HERE / filename).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(answer, stream, indent=2)
        stream.write('\n')
    print(json.dumps({key: value for key, value in answer.items() if key not in ('endpoints', 'code')}))


if __name__ == '__main__':
    main()
