"""Independently reconcile exact-version fit bytes, sampling and physical MAE."""
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch

import entry
from qualify import fetch


def sha(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def pinned_members(raw, rows):
    pins = {row['path']: row for row in rows}
    assert len(pins) == len(rows)
    result = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as archive:
        for member in archive:
            assert member.isfile() and Path(member.name).name == member.name and member.name not in result
            pin = pins[member.name]
            assert member.size == pin['bytes']
            with archive.extractfile(member) as stream:
                body = stream.read(member.size+1)
            assert len(body) == member.size and sha256(body).hexdigest() == pin['sha256']
            result[member.name] = body
    assert set(result) == set(pins)
    return result


def main():
    spec = entry.load()
    source = entry.WORK/'shard_01'
    accepted = entry.base.read(source/'ARCHIVE_ACCEPTANCE.json')
    path = source/'drive_relay/AB_B_B02A_RESULT.json'
    compact = entry.base.read(path)
    saved = entry.base.read(source/'SAVE_RESPONSE.json')
    compute = accepted['compute']
    assert accepted['contract_id'] == compact['contract_id'] == spec['contract_id']
    assert accepted['provider_readback'] == 'FULL_BYTE_SHA256_PASS' and accepted['compact_result'] == entry.base.proof(path)
    assert (compute['ref'], compute['kernel_id'], compute['version'], compute['provider_status']) == (
        spec['cloud_ref'], saved['kernelId'], saved['versionNumber'], 'COMPLETE')
    assert compact['status'] == 'COMPLETE' and compact['pending'] is compact['failure'] is None
    assert compact['gpu_enabled'] is False and compact['cpu_threads'] == 2
    assert compact['counts'] == {key: value for key, value in spec['limits'].items() if key != 'presentations'}
    assert compact['presentations'] == 32000 and compact['optimizer_attempts'] == 2000 and compact['elapsed_seconds'] < 240
    archive_pin = {key: accepted['uploaded'][key] for key in ('bytes', 'sha256')}
    assert archive_pin == {key: compact['archive'][key] for key in archive_pin}
    sys.path.append(str(entry.ROOT/'.runtime/kaggle_adapter_20261024/venv/Lib/site-packages'))
    raw = fetch(dict(compute=compute, archive=archive_pin))
    contents = pinned_members(raw, compact['archive']['members'])
    assert json.loads(contents['TERMINAL.json']) == {key: value for key, value in compact.items() if key != 'archive'}
    ledger = json.loads(contents['LEDGER.json'])
    assert ledger['counts'] == compact['counts'] and ledger['attempts'] == 2000 and ledger['presentations'] == 32000
    assert ledger['pending'] is None and ledger['contract_id'] == spec['contract_id']
    cache = fetch(spec['cache'])
    with tarfile.open(fileobj=io.BytesIO(cache), mode='r:') as archive:
        member = archive.extractfile('CONDITION_CACHE.npz').read()
    assert sha256(member).hexdigest() == spec['cache']['member']['sha256']
    with np.load(io.BytesIO(member), allow_pickle=False) as packet:
        data = {key: packet[key] for key in packet.files}
    for name, pin in spec['cache']['arrays'].items():
        assert sha(data[name]) == pin['sha256']
    historical = data['source_kind'] == 'historical'
    recovery = [np.flatnonzero(data['ancestors'] == row['physical_root_sha256']) for row in spec['cache']['roots']]
    cuts = np.array([group[0] for group in recovery])
    parts = {'historical_train': np.flatnonzero(historical & data['train']),
             'historical_diagnostic': np.flatnonzero(historical & ~data['train']),
             'student_cuts': cuts, 'teacher_followed': np.setdiff1d(np.concatenate(recovery), cuts)}
    parts.update({f'recovery_root_{i+1}': group for i, group in enumerate(recovery)})
    qual = entry.base.read(entry.HERE/'QUALIFICATION_001.json')
    endpoints = {}
    for row in compact['endpoints']:
        seed, arm = row['seed'], row['arm']
        tag = f'{arm}_{seed}'
        assert (seed, arm) not in endpoints and json.loads(contents[tag+'_ENDPOINT.json']) == row
        trained = row['trained']
        assert trained['updates'] == 500 and trained['presentations'] == 8000
        latest = trained['checkpoint']
        checkpoint = contents[latest['path']]
        assert len(checkpoint) == latest['bytes'] and sha256(checkpoint).hexdigest() == latest['sha256']
        state = torch.load(io.BytesIO(checkpoint), map_location='cpu', weights_only=False)
        assert state['schema'] == 'ab-b-matched-recovery-head-v1' and state['completed_updates'] == 500
        assert (state['binding']['contract_id'], state['binding']['seed'], state['binding']['arm']) == (spec['contract_id'], seed, arm)
        assert state['binding']['input_cache'] == spec['cache']['member']
        assert state['binding']['parent'] == next(item['checkpoint'] for item in spec['parent']['endpoints'] if item['seed'] == seed)
        assert all(int(record['step']) == 500 for record in state['optimizer']['state'].values())
        assert all(torch.isfinite(tensor).all().item() for tensor in state['model'].values())
        schedule = state['schedule']
        assert schedule.shape == (500, 16) and schedule.dtype == np.int64
        assert sha(schedule) == trained['schedule']['sha256'] == qual['schedules'][str(seed)][arm]['sha256']
        assert sha(schedule[:, :8]) == trained['retention']['sha256']
        assert np.isin(schedule[:, :8], parts['historical_train']).all()
        assert not np.isin(schedule, parts['historical_diagnostic']).any()
        if arm == 'HISTORICAL':
            assert np.isin(schedule, parts['historical_train']).all() and trained['recovery_root_presentations'] == [0]*4
        else:
            for i, group in enumerate(recovery):
                assert np.isin(schedule[:, 8+i*2:10+i*2], group).all()
            assert trained['recovery_root_presentations'] == [1000]*4
            assert trained['initial_cut_presentations'] == int(np.isin(schedule, cuts).sum())
        for stage in ('initial', 'final'):
            with np.load(io.BytesIO(contents[tag+'_'+stage.upper()+'.npz']), allow_pickle=False) as predictions:
                normalized, physical = predictions['normalized'], predictions['physical_m']
            assert normalized.shape == physical.shape == (1522, 6, 2)
            assert np.isfinite(physical).all() and sha(physical) == row[stage]['physical_sha256']
            assert np.array_equal((normalized+1)/2*data['span']+data['minimum'], physical)
            for label, index in parts.items():
                error = np.abs(physical[index].astype(np.float64)-data['labels'][index]).mean()*1000
                metric = row[stage]['by_partition'][label]
                assert metric['windows'] == len(index) and math.isclose(error, metric['mae_mm'], abs_tol=1e-9)
        endpoints[seed, arm] = row
    assert set(endpoints) == {(seed, arm) for seed in spec['seeds'] for arm in spec['arms']}
    comparisons = []
    for seed in spec['seeds']:
        before, after = (endpoints[seed, arm] for arm in spec['arms'])
        assert before['initial'] == after['initial'] and before['trained']['retention'] == after['trained']['retention']
        historical_mae, recovery_mae = (row['final']['by_partition']['historical_diagnostic']['mae_mm'] for row in (before, after))
        comparisons.append(dict(seed=seed, historical_diagnostic_ratio=recovery_mae/historical_mae,
            meets_historical_fit_retention=recovery_mae <= 1.05*historical_mae))
    result = dict(status='MATCHED_FIT_BYTES_SCHEDULES_AND_MAE_VERIFIED', observed_utc=datetime.now(timezone.utc).isoformat(),
        contract_id=spec['contract_id'], compute=compute, archive=accepted['uploaded'],
        compact=accepted['compact_result'], endpoints=list(endpoints.values()), comparisons=comparisons,
        counts=compact['counts'], active_seconds=compact['elapsed_seconds'], native_cells=0,
        raw_archives_persisted=False)
    entry.base.write(entry.HERE/'INDEPENDENT_FIT_AUDIT_001.json', result)
    print(json.dumps({key: result[key] for key in ('status', 'active_seconds', 'comparisons')}))


if __name__ == '__main__':
    main()
