"""Recompute the privileged fit decision from exact collected prediction tables.

No model imports, provider reads, checkpoint downloads or fitting. Archive
checkpoint verification covers pinned member identities, not tensor contents.
"""
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
WORK = ROOT / '.runtime/ab_b_local_20261110/privileged_state_fit_cpu_001'
OLD_WORK = ROOT / '.runtime/ab_b_local_20261110/rgb_context_fit_cpu_001'
TABLES = WORK / 'prediction_readback'
CONTRACT = 'f165c0626ec36788adb24b94fa52c368ac50b22e3b474fc4fc6d171ef7b6d07c'
CONTROL = 'ba5f3c9e4f546512dbd28b7ac8e3d9677a18af516fc9acbf9af34b9c8a13caa6'
REF = 'lotus30/doastra-ab-b-state-oracle-cpu-20261115-001'
SEEDS = [954111001, 954111002]


def read(path):
    return json.loads(path.read_bytes())


def proof(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pin(member):
    return {key: member[key] for key in ('bytes', 'sha256')}


def same_compute(actual, expected):
    return all(actual.get(key) == expected[key] for key in ('ref', 'kernel_id', 'version'))


def packet(path, expected):
    require(proof(path.read_bytes()) == expected, 'qualified original packet bytes differ')
    with np.load(path, allow_pickle=False) as source:
        require(set(source.files) == {'conditions', 'labels', 'train', 'ancestors', 'anchors', 'minimum', 'span'},
                'original packet fields differ')
        return {key: source[key] for key in source.files}


def main():
    spec = read(WORK / 'CONTRACT_FROZEN.json')
    canonical = json.dumps({k: v for k, v in spec.items() if k != 'contract_id'},
                           sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    require(spec['contract_id'] == CONTRACT == sha256(canonical).hexdigest()
            and spec['cloud_ref'] == REF and spec['seeds'] == SEEDS and spec['arms'] == ['ORACLE_STATE'],
            'fixed privileged contract identity differs')
    saved = read(WORK / 'shard_01/SAVE_RESPONSE.json')
    require(saved['ref'].removeprefix('/code/').lstrip('/') == REF and saved['versionNumber'] == 1
            and type(saved['kernelId']) is int and saved['kernelId'] > 0, 'saved private compute identity differs')
    compute = dict(ref=REF, kernel_id=saved['kernelId'], version=1)
    collection = read(WORK / 'PREDICTION_COLLECTION_001.json')
    compact_raw = (TABLES / 'AB_B_B02A_RESULT.json').read_bytes()
    result = json.loads(compact_raw)
    require(collection['status'] == 'EXACT_SAVED_PREDICTION_TABLES_COLLECTED'
            and same_compute(collection['compute'], compute)
            and collection['compute']['private'] is True and collection['compute']['provider_status'] == 'COMPLETE'
            and collection['compact'] == proof(compact_raw) and result['contract_id'] == CONTRACT
            and result['status'] == 'COMPLETE' and result['failure'] is result['pending'] is None,
            'exact completed compute or compact differs')
    control = spec['matched_control']
    require(result['schema'] == 'ab-b-privileged-state-fit-v1'
            and result['diagnostic_scope'] == 'privileged_state_upper_reference'
            and result['privileged_information'] is True and result['deployment_information_admitted'] is False
            and result['diagnostic_type'] == 'rgb_context_cpu_fit'
            and result['legacy_envelope_label'] == 'rgb_context_cpu_fit from byte-pinned common packager only'
            and result['matched_control'] == control, 'privileged scientific identity differs from inherited envelope')
    counts = dict(controls=0, physics_steps=0, teacher_queries=0, teacher_nfe=0,
                  fte_queries=0, resets=0, optimizer_updates=2000)
    require(result['counts'] == counts and result['presentations'] == 32000
            and math.isfinite(result['elapsed_seconds']) and 0 <= result['elapsed_seconds'] <= 240
            and result['gpu_enabled'] is False and result['cpu_threads'] == 2
            and result['episodes'] == result['samples'] == [] and result['automatic_replay'] is False
            and result['torch_version'] == control['torch_version'] == '2.11.0+cpu'
            and result['numpy_version'] == control['numpy_version'] == '2.1.3', 'CPU dose/budget/runtime differs')

    old_raw = (HERE.parent / 'rgb_context_fit_cpu/cloud001/AB_B_B02A_RESULT.json').read_bytes()
    old = json.loads(old_raw)
    old_acceptance_path = OLD_WORK / 'shard_01/ARCHIVE_ACCEPTANCE.json'
    old_acceptance = read(old_acceptance_path)
    require(proof(old_raw) == control['compact'] and proof(old_acceptance_path.read_bytes()) == control['acceptance']
            and old['contract_id'] == control['contract_id'] == CONTROL and old['status'] == 'COMPLETE'
            and old['failure'] is old['pending'] is None
            and old['torch_version'] == control['torch_version'] and old['numpy_version'] == control['numpy_version']
            and old_acceptance['contract_id'] == CONTROL and old_acceptance['compute'] == control['compute']
            and old_acceptance['compact_result'] == control['compact']
            and old_acceptance['provider_readback'] == old_acceptance['uploaded']['provider_readback'] == 'FULL_BYTE_SHA256_PASS'
            and pin(old_acceptance['uploaded']) == pin(old['archive']), 'accepted historical control source differs')
    baselines = {row['seed']: row for row in old['endpoints'] if row['arm'] == 'BASE'}
    require(len(baselines) == 2 and set(baselines) == set(SEEDS) and len(control['endpoints']) == 2
            and {row['seed'] for row in control['endpoints']} == set(SEEDS), 'matched BASE roster differs')
    for accepted in control['endpoints']:
        baseline = baselines[accepted['seed']]
        require(accepted['parameters'] == baseline['parameters'] == 138252
                and accepted['sampler_batches_sha256'] == baseline['training']['sampler_batches_sha256']
                and baseline['training']['step'] == 1000 and baseline['training']['presentations'] == 16000
                and all(accepted[phase][part] == baseline[phase][part]
                        for phase in ('initial', 'final') for part in ('train', 'validation')),
                'embedded matched control differs from original accepted BASE')

    data = packet(WORK / 'input/RGB_CONTEXT_INPUT.npz', spec['input_packet'])
    for key, expected in spec['input_arrays'].items():
        array = data[key]
        require(list(array.shape) == expected['shape'] and str(array.dtype) == expected['dtype']
                and proof(np.ascontiguousarray(array).tobytes()) == pin(expected), 'original input array identity differs')
    old_spec = read(OLD_WORK / 'CONTRACT_FROZEN.json')
    original = packet(OLD_WORK / 'input/RGB_CONTEXT_INPUT.npz', old_spec['input_packet'])
    require(old_spec['contract_id'] == CONTROL
            and np.array_equal(data['conditions'][:, :266], original['conditions'][:, :266])
            and all(np.array_equal(data[key], original[key]) for key in ('labels', 'train', 'ancestors', 'anchors', 'minimum', 'span')),
            'original condition prefix, labels, normalization or source partition changed')
    labels, train, ancestors, minimum, span = (data[key] for key in ('labels', 'train', 'ancestors', 'minimum', 'span'))
    require(labels.shape == (1168, 6, 2) and labels.dtype == np.float32 and np.isfinite(labels).all()
            and train.shape == (1168,) and train.dtype == np.bool_ and int(train.sum()) == 945
            and ancestors.shape == (1168,) and len(set(ancestors)) == 28
            and minimum.shape == span.shape == (2,) and np.isfinite(minimum).all()
            and np.isfinite(span).all() and (span > 0).all(), 'original partition or normalization differs')
    members = {row['path']: row for row in result['archive']['members']}
    require(len(members) == len(result['archive']['members']), 'duplicate archive member names')
    require(len(result['endpoints']) == 2 and {(r['arm'], r['seed']) for r in result['endpoints']}
            == {('ORACLE_STATE', seed) for seed in SEEDS}, 'extra or missing endpoint: BASE must not be fitted again')
    expected_tables = {f'ORACLE_STATE_{seed}_{point}_PREDICTIONS.npz' for seed in SEEDS for point in ('INITIAL', 'FINAL')}
    require(set(collection['tables']) == expected_tables, 'collected table roster differs')
    expected_checkpoints = {f'ORACLE_STATE_{seed}_{suffix}.pt' for seed in SEEDS
                            for suffix in ('CURRENT', 'CURRENT_PREVIOUS')}
    require({name for name in members if name.endswith('.pt')} == expected_checkpoints,
            'exact two current and two previous checkpoints missing')
    rows, tables_checked, ancestor_checks, max_difference = [], 0, 0, 0.
    for row in result['endpoints']:
        seed, tag = row['seed'], f"ORACLE_STATE_{row['seed']}"
        baseline = baselines[seed]
        training = row['training']
        require(row['parameters'] == 141324 and row['initial_matched_control_parity'] is True
                and row['privileged_information'] is True and row['deployment_information_admitted'] is False
                and training['step'] == 1000 and training['presentations'] == 16000
                and training['sampler_batches_sha256'] == baseline['training']['sampler_batches_sha256'],
                'endpoint dose, head identity, or matched sampler differs')
        checkpoint = training['checkpoint']
        require(checkpoint['path'] == tag+'_CURRENT.pt' and pin(checkpoint) == pin(members[checkpoint['path']])
                and checkpoint['bytes'] > 0 and members[tag+'_CURRENT_PREVIOUS.pt']['bytes'] > 0,
                'pinned current/previous checkpoint identity differs')
        record = dict(arm='ORACLE_STATE', seed=seed, sampler_batches_sha256=training['sampler_batches_sha256'])
        for point in ('INITIAL', 'FINAL'):
            name = f'{tag}_{point}_PREDICTIONS.npz'
            path = TABLES / name
            require(proof(path.read_bytes()) == collection['tables'][name] == pin(members[name]),
                    'original prediction table bytes differ')
            with zipfile.ZipFile(path) as archive:
                require(len(archive.infolist()) == 5 and sum(i.file_size for i in archive.infolist()) < 1024**2
                        and all(i.filename == Path(i.filename).name for i in archive.infolist()), 'prediction expansion differs')
            with np.load(path, allow_pickle=False) as source:
                require(set(source.files) == {'normalized_predictions', 'physical_predictions_m', 'physical_labels_m', 'train', 'ancestors'},
                        'prediction table fields differ')
                normalized, physical = source['normalized_predictions'], source['physical_predictions_m']
                require(normalized.shape == physical.shape == labels.shape
                        and normalized.dtype == physical.dtype == np.float32
                        and np.isfinite(normalized).all() and np.isfinite(physical).all()
                        and all(source[key].dtype == expected.dtype and np.array_equal(source[key], expected)
                                for key, expected in (('physical_labels_m', labels), ('train', train), ('ancestors', ancestors))),
                        'original labels, partition, ancestor membership or predictions differ')
            converted = (normalized+np.float32(1))/np.float32(2)*span+minimum
            difference = float(np.max(np.abs(converted-physical)))
            require(difference <= 5e-8, 'physical action conversion differs')
            max_difference = max(max_difference, difference)
            errors = np.abs(physical-labels).astype(np.float64)*1000
            values = {}
            for partition, mask in (('train', train), ('validation', ~train)):
                summary = row[point.lower()][partition]
                mae = float(errors[mask].mean())
                digest = sha256(np.ascontiguousarray(normalized[mask]).tobytes()).hexdigest()
                require(summary['windows'] == int(mask.sum()) and digest == summary['normalized_predictions_sha256']
                        and math.isclose(mae, summary['physical_xy_mae_mm'], rel_tol=0, abs_tol=1e-12),
                        'independent partition metric differs')
                if point == 'INITIAL':
                    accepted = next(r for r in control['endpoints'] if r['seed'] == seed)['initial'][partition]
                    require(digest == accepted['normalized_predictions_sha256'] == baseline['initial'][partition]['normalized_predictions_sha256']
                            and math.isclose(mae, accepted['physical_xy_mae_mm'], rel_tol=0, abs_tol=1e-12),
                            'initial predictions differ from both accepted control sources')
                values[partition] = mae
            require(set(row[point.lower()]['ancestors']) == set(map(str, ancestors)), 'per-ancestor roster differs')
            for ancestor in sorted(set(ancestors)):
                expected = row[point.lower()]['ancestors'][str(ancestor)]
                mask = ancestors == ancestor
                require(expected['windows'] == int(mask.sum()) and math.isclose(float(errors[mask].mean()),
                        expected['physical_xy_mae_mm'], rel_tol=0, abs_tol=1e-12), 'per-ancestor metric differs')
                ancestor_checks += 1
            record[point.lower()] = values
            tables_checked += 1
        rows.append(record)
    require(len(result['checks']) == 2 and {r['seed'] for r in result['checks']} == set(SEEDS), 'gate roster differs')
    comparisons = []
    for row in rows:
        seed, final = row['seed'], row['final']
        baseline = baselines[seed]['final']
        checks = dict(diagnostic=final['validation'] <= .95*baseline['validation']['physical_xy_mae_mm'],
            train_retention=final['train'] <= 1.05*baseline['train']['physical_xy_mae_mm'],
            all_improve=all(final[p] < row['initial'][p] for p in ('train', 'validation')))
        require(next(r for r in result['checks'] if r['seed'] == seed) == dict(seed=seed, **checks), 'registered fixed gate differs')
        ratio = final['validation']/baseline['validation']['physical_xy_mae_mm']
        comparisons.append(dict(seed=seed, diagnostic_oracle_over_base_ratio=ratio,
                                diagnostic_relative_change_percent=100*(ratio-1), checks=checks))
    decision = ('PRIVILEGED_STATE_FIT_SIGNAL_ONLY' if all(all(r['checks'].values()) for r in comparisons)
                else 'CLOSE_THIS_PRIVILEGED_STATE_FIT_RECIPE')
    require(decision == result['decision'] and tables_checked == 4 and ancestor_checks == 112, 'registered decision/check count differs')
    accepted_path = WORK / 'shard_01/ARCHIVE_ACCEPTANCE.json'
    archive_accepted = False
    if accepted_path.exists():
        accepted = read(accepted_path)
        require(accepted['contract_id'] == CONTRACT and same_compute(accepted['compute'], compute)
                and accepted['compute']['source_sha256'] == collection['source']['sha256']
                and accepted['provider_readback'] == accepted['uploaded']['provider_readback'] == 'FULL_BYTE_SHA256_PASS'
                and accepted['compact_result'] == proof(compact_raw) and pin(accepted['uploaded']) == pin(result['archive'])
                and accepted['automatic_replay'] is False, 'durable original archive acceptance differs')
        archive_accepted = True
    answer = dict(status='INDEPENDENT_CPU_PRIVILEGED_FIT_METRICS_PASS', decision=decision, contract_id=CONTRACT,
        observed_utc=datetime.now(timezone.utc).isoformat(), source=collection['compute'], compact=proof(compact_raw),
        matched_control=control['compact'], tables_checked=tables_checked, ancestor_metric_checks=ancestor_checks,
        checkpoint_member_pins_checked=4, checkpoint_contents_downloaded=False,
        original_initial_predictions_bitwise_equal=True, max_conversion_difference_m=max_difference,
        endpoints=rows, comparisons=comparisons, counts=counts, presentations=32000,
        active_seconds=result['elapsed_seconds'], torch_version=result['torch_version'], numpy_version=result['numpy_version'],
        durable_archive_accepted=archive_accepted, privileged_information=True, deployment_information_admitted=False,
        scope='Offline privileged action fit only; no deployed pose recovery, student behavior, or new-method conclusion.',
        code=proof(Path(__file__).read_bytes()))
    filename = 'INDEPENDENT_FIT_ACCEPTED_001.json' if archive_accepted else 'INDEPENDENT_FIT_COMPUTE_001.json'
    with (HERE / filename).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(answer, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({key: value for key, value in answer.items() if key not in ('endpoints', 'code')}))


if __name__ == '__main__':
    main()
