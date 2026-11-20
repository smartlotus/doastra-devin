"""Privileged simulator-state diagnostic; never a deployment policy.

The notebook stages the immutable RGB worker as ``rgb_worker.py`` and its
original head as ``head.py``. Packet preparation owns pose units/scaling.
"""
import math

import rgb_worker


CONTROL_ID = 'ba5f3c9e4f546512dbd28b7ac8e3d9677a18af516fc9acbf9af34b9c8a13caa6'
SEEDS = [954111001, 954111002]
SCOPE = 'Privileged same-decision simulator pose; offline action-fit diagnostic only; unavailable to deployment.'
PARTITIONS = {'train': 945, 'validation': 223}
ZERO_COUNTS = ('controls', 'physics_steps', 'teacher_queries', 'teacher_nfe', 'fte_queries', 'resets')
require = rgb_worker.require


def _summary(summary, partition):
    value = summary['physical_xy_mae_mm']
    require(summary['windows'] == PARTITIONS[partition]
            and math.isfinite(value) and value >= 0, 'invalid matched partition summary')
    digest = summary['normalized_predictions_sha256']
    require(isinstance(digest, str) and len(digest) == 64
            and all(c in '0123456789abcdef' for c in digest), 'invalid prediction digest')


def _controls(spec):
    control = spec['matched_control']
    require(spec['seeds'] == SEEDS and control['contract_id'] == CONTROL_ID,
            'matched seeds or accepted control contract differ')
    require(control['torch_version'] == '2.11.0+cpu' and control['numpy_version'] == '2.1.3'
            and rgb_worker.torch.__version__ == control['torch_version']
            and rgb_worker.np.__version__ == control['numpy_version'], 'accepted control runtime version differs')
    require(control['compact']['bytes'] > 0 and len(control['compact']['sha256']) == 64,
            'missing accepted compact proof')
    rows = control['endpoints']
    require(len(rows) == 2 and {row['seed'] for row in rows} == set(SEEDS),
            'accepted BASE endpoint roster differs')
    for row in rows:
        require(row['parameters'] == 138252, 'accepted BASE parameter count differs')
        for phase in ('initial', 'final'):
            for partition in PARTITIONS:
                _summary(row[phase][partition], partition)
        require(len(row['sampler_batches_sha256']) == 64, 'missing accepted sampler digest')
    return {row['seed']: row for row in rows}


def run(spec, output, input_root, guard, ledger):
    controls = _controls(spec)  # Before inputs, model construction, or updates.
    require(spec['limits']['optimizer_updates'] == 2000
            and spec['limits']['presentations'] == 32000, 'privileged fixed dose differs')
    require(all(spec['limits'][name] == 0 and ledger['counts'][name] == 0 for name in ZERO_COUNTS)
            and ledger['counts']['optimizer_updates'] == 0 and ledger['presentations'] == 0
            and ledger.get('optimizer_attempts', 0) == 0 and ledger['pending'] is None,
            'fresh zero-work ledger required')
    guard()
    data = rgb_worker.inputs(spec, input_root)
    torch, np = rgb_worker.torch, rgb_worker.np
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    require(not torch.cuda.is_initialized(), 'CPU-only process required')
    x, y = torch.from_numpy(data['conditions']), torch.from_numpy(data['labels'])
    require(x.device.type == y.device.type == 'cpu' and x.dtype == y.dtype == torch.float32,
            'float32 CPU packet required')
    indices = np.flatnonzero(data['train'])
    prepared = []
    # Both initialization checks pass before paying for either endpoint.
    for seed in SEEDS:
        guard()
        tag = f'ORACLE_STATE_{seed}'
        model = rgb_worker.CachedActionHead(data['minimum'], data['span'], seed, context=True)
        parameters = list(model.parameters())
        require(sum(p.numel() for p in parameters) == 141324
                and all(p.device.type == 'cpu' and p.dtype == torch.float32 for p in parameters),
                'privileged head parameter count/device/dtype differs')
        initial = rgb_worker.fit(model, x, y, data['train'], data['ancestors'], output, tag+'_INITIAL', guard)
        for partition in PARTITIONS:
            actual, accepted = initial[partition], controls[seed]['initial'][partition]
            _summary(actual, partition)
            require(actual['normalized_predictions_sha256'] == accepted['normalized_predictions_sha256']
                    and abs(actual['physical_xy_mae_mm'] - accepted['physical_xy_mae_mm']) <= 1e-12,
                    'accepted BASE initial parity differs')
        prepared.append((seed, tag, model, initial))
    endpoints, checks = [], []
    for seed, tag, model, initial in prepared:
        guard()
        control = controls[seed]
        binding = dict(contract_id=spec['contract_id'], input_packet=spec['input_packet'],
            matched_control=spec['matched_control']['compact'], matched_control_contract=CONTROL_ID,
            arm='ORACLE_STATE', seed=seed, total_updates=1000, batch_size=16,
            optimizer='AdamW', lr=3e-4, weight_decay=0., beta=.02, grad_clip=10.)
        trained = rgb_worker.train(model, x, y, indices, seed, binding, output, tag, guard, ledger, total=1000)
        require(trained['step'] == 1000 and trained['presentations'] == 16000
                and trained['sampler_batches_sha256'] == control['sampler_batches_sha256'],
                'accepted BASE sampler or endpoint dose differs')
        final = rgb_worker.fit(model, x, y, data['train'], data['ancestors'], output, tag+'_FINAL', guard)
        for partition in PARTITIONS:
            _summary(final[partition], partition)
        gate = dict(seed=seed,
            diagnostic=final['validation']['physical_xy_mae_mm'] <= .95*control['final']['validation']['physical_xy_mae_mm'],
            train_retention=final['train']['physical_xy_mae_mm'] <= 1.05*control['final']['train']['physical_xy_mae_mm'],
            all_improve=all(final[p]['physical_xy_mae_mm'] < initial[p]['physical_xy_mae_mm'] for p in PARTITIONS))
        row = dict(arm='ORACLE_STATE', seed=seed, initial=initial, final=final, training=trained,
            initial_matched_control_parity=True, parameters=141324, privileged_information=True,
            deployment_information_admitted=False)
        rgb_worker.write(output / (tag+'_ENDPOINT.json'), row)
        endpoints.append(row)
        checks.append(gate)
    require(ledger['counts']['optimizer_updates'] == 2000 and ledger['presentations'] == 32000
            and ledger['pending'] is None and all(ledger['counts'][name] == 0 for name in ZERO_COUNTS),
            'complete privileged training dose differs')
    return dict(schema='ab-b-privileged-state-fit-v1', status='COMPLETE', endpoints=endpoints,
        matched_control=spec['matched_control'], checks=checks,
        diagnostic_scope='privileged_state_upper_reference', privileged_scope_description=SCOPE,
        legacy_envelope_label='rgb_context_cpu_fit from byte-pinned common packager only',
        privileged_information=True, deployment_information_admitted=False,
        decision='PRIVILEGED_STATE_FIT_SIGNAL_ONLY' if all(all(v for k, v in row.items() if k != 'seed')
            for row in checks) else 'CLOSE_THIS_PRIVILEGED_STATE_FIT_RECIPE')


def cloud_job(spec):
    """Reviewed run adapter; retain original ledger/checkpoint/archive packaging.

    The inherited outer envelope keeps its historical RGB diagnostic_type/name;
    the successful run's explicit schema and privileged scope remain authoritative.
    """
    original = rgb_worker.run
    rgb_worker.run = run
    try:
        return rgb_worker.cloud_job(spec)
    finally:
        rgb_worker.run = original
