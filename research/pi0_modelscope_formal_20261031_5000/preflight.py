"""Read-only 5000 preflight: verify measured bytes against the frozen gate.

The shell driver measures rocm-smi, free space and full-byte hashes, then calls this
module.  A value that was not measured is UNAVAILABLE and is never filled in.  Any
mismatch refuses the attempt; nothing here imports torch or touches the GPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from . import (CONTRACT_5000_BYTES, CONTRACT_5000_SHA, DATA_BINDING_BYTES,
               DATA_BINDING_SHA, SCHEMA_PREFLIGHT, SOURCE_MANIFEST_BYTES,
               SOURCE_MANIFEST_SHA, UPDATES_5000)
from . import admission_5000
from .engine_integrity import TRACKED
from .gate import (load_gate, parse_schedule, read_json, resolve_profile, sha_path,
                   write_json_once)


def _file(measured, key):
    value = measured.get('files', {}).get(key)
    if not isinstance(value, dict):
        return None
    return value


def _compare_file(problems, measured, key, label, expected_bytes, expected_sha):
    row = _file(measured, key)
    if row is None:
        problems.append(label + ': UNAVAILABLE (not measured)')
        return dict(label=label, status='UNAVAILABLE')
    if row.get('bytes') != expected_bytes or row.get('sha256') != expected_sha:
        problems.append(label + ': measured bytes/sha differ from the frozen value')
        return dict(label=label, status='MISMATCH', measured=row,
                    expected=dict(bytes=expected_bytes, sha256=expected_sha))
    return dict(label=label, status='MATCH', measured=row)


def _tokenizer_checks(problems, measured, expected):
    files = measured.get('files', {}).get('tokenizer_files')
    if not isinstance(files, dict):
        problems.append('tokenizer files: UNAVAILABLE (not measured)')
        return []
    rows = []
    for name, value in sorted(expected.items()):
        got = files.get(name)
        if got is None:
            problems.append('tokenizer file missing from measurement: ' + name)
            rows.append(dict(name=name, status='UNAVAILABLE'))
            continue
        if got.get('bytes') != value['bytes'] or got.get('sha256') != value['sha256']:
            problems.append('tokenizer file differs: ' + name)
            rows.append(dict(name=name, status='MISMATCH', measured=got, expected=value))
        else:
            rows.append(dict(name=name, status='MATCH'))
    extra = sorted(set(files) - set(expected))
    if extra:
        problems.append('unexpected tokenizer files measured: ' + ','.join(extra))
    return rows


def _gate_file_checks(problems, measured):
    rows = []
    expected = {
        'CONTRACT_5000.json': (CONTRACT_5000_BYTES, CONTRACT_5000_SHA),
        'DATA_BINDING.json': (DATA_BINDING_BYTES, DATA_BINDING_SHA),
        'SOURCE_MANIFEST.json': (SOURCE_MANIFEST_BYTES, SOURCE_MANIFEST_SHA),
    }
    files = measured.get('files', {}).get('gate_files', {})
    for name, (expected_bytes, expected_sha) in expected.items():
        got = files.get(name)
        if got is None:
            problems.append('gate file not measured: ' + name)
            rows.append(dict(name=name, status='UNAVAILABLE'))
        elif got.get('bytes') != expected_bytes or got.get('sha256') != expected_sha:
            problems.append('gate file differs: ' + name)
            rows.append(dict(name=name, status='MISMATCH', measured=got))
        else:
            rows.append(dict(name=name, status='MATCH'))
    return rows


def _engine_checks(problems, measured):
    rows = []
    files = measured.get('files', {}).get('engine_files', {})
    for relative, (expected_bytes, expected_sha) in sorted(TRACKED.items()):
        got = files.get(relative)
        if got is None:
            problems.append('engine file not measured: ' + relative)
            rows.append(dict(path=relative, status='UNAVAILABLE'))
        elif got.get('bytes') != expected_bytes or got.get('sha256') != expected_sha:
            problems.append('engine file differs: ' + relative)
            rows.append(dict(path=relative, status='MISMATCH', measured=got))
        else:
            rows.append(dict(path=relative, status='MATCH'))
    return rows


def budget_fit(gate, measured, costs):
    if not isinstance(costs, dict):
        return dict(status='UNAVAILABLE', reason='no measured cost file')
    per_update = costs.get('per_update_seconds')
    per_eval = costs.get('per_eval_seconds')
    lease = costs.get('lease_seconds', gate.reserve_seconds + 1)
    if not all(isinstance(value, (int, float)) and value > 0 for value in
               (per_update, per_eval, lease)):
        return dict(status='UNAVAILABLE', reason='cost values are not finite positive numbers')
    estimated = per_update * gate.updates + per_eval * len(gate.schedule)
    required = estimated + gate.reserve_seconds
    status = 'MEASURED_FIT' if required <= lease else 'MEASURED_OVER'
    return dict(status=status, per_update_seconds=per_update, per_eval_seconds=per_eval,
                lease_seconds=lease, reserve_seconds=gate.reserve_seconds,
                estimated_seconds=estimated, required_seconds=required,
                source=costs.get('source', 'UNAVAILABLE'))


def preflight(root, binding_path, contract_path, data_binding_path, source_manifest_path,
              updates, schedule_text, measured_path, output, *, costs_path=None,
              allow_unverified_budget=False):
    output = Path(output)
    problems = []
    gate = load_gate(contract_path, data_binding_path, source_manifest_path)
    profile = resolve_profile(updates, contract_path, gate=gate)
    schedule = parse_schedule(schedule_text, profile)
    binding = read_json(binding_path)
    admitted = None
    admission_error = None
    try:
        admitted = admission_5000.validate(root, binding_path, contract_path, data_binding_path,
                                           source_manifest_path, check_native=False)
    except BaseException as error:
        admission_error = type(error).__name__ + ': ' + str(error)
        problems.append('admission: ' + admission_error)
    measured = read_json(measured_path) if measured_path and Path(measured_path).is_file() else {}
    if not measured:
        problems.append('measured record: UNAVAILABLE')
    if measured and measured.get('schema') != 'pi0.modelscope.5000.preflight_measured.v1':
        problems.append('measured record schema differs')
    checks = []
    common = gate.data_binding['inputs']['common96']
    checks.append(_compare_file(problems, measured, 'base_model', 'base/model.safetensors',
                                gate.base_bytes, gate.base_sha))
    checks.append(_compare_file(problems, measured, 'data_tar', 'common96 dataset tar',
                                int(common['tar']['bytes']), common['tar']['sha256']))
    checks.append(_compare_file(problems, measured, 'data_manifest', 'common96 manifest',
                                int(common['manifest']['bytes']), common['manifest']['sha256']))
    config_path = Path(root) / 'base/config.json'
    checks.append(_compare_file(problems, measured, 'config', 'base/config.json',
                                config_path.stat().st_size if config_path.is_file() else -1,
                                sha_path(config_path) if config_path.is_file() else 'UNAVAILABLE'))
    stats = measured.get('files', {}).get('stats_sha256')
    if stats != gate.stats_sha:
        problems.append('common96 statistics canonical hash differs or is unavailable')
    checks.append(dict(label='common96 statistics', status='MATCH' if stats == gate.stats_sha
                       else 'MISMATCH', measured=stats, expected=gate.stats_sha))
    checks.extend(_tokenizer_checks(problems, measured,
                                   gate.data_binding['inputs']['tokenizer']['files']))
    checks.extend(_gate_file_checks(problems, measured))
    checks.extend(_engine_checks(problems, measured))
    disk = measured.get('disk', {})
    for name, value in (('package root', disk.get('package_free_bytes')),
                        ('durable root', disk.get('durable_free_bytes'))):
        if not isinstance(value, int) or value < gate.disk_minimum_free_bytes:
            problems.append('free space on ' + name + ' is below '
                            + str(gate.disk_minimum_free_bytes))
    rocm = measured.get('rocm_smi', {})
    if rocm.get('returncode') != 0 or not rocm.get('product_names'):
        problems.append('rocm-smi did not report a device')
    session = measured.get('session', {})
    for key in ('session_id', 'session_start_epoch', 'deadline_epoch'):
        got = session.get(key)
        if got == 'UNAVAILABLE':
            # A resume reuses the original binding's clock; the measured record may
            # not repeat it.  It is recorded as unavailable, not invented.
            continue
        if got != binding.get(key):
            problems.append('measured session ' + key + ' differs from the binding')
    costs = read_json(costs_path) if costs_path and Path(costs_path).is_file() else None
    budget = budget_fit(gate, measured, costs)
    if budget['status'] == 'MEASURED_OVER':
        problems.append('measured budget does not fit the lease')
    elif budget['status'] == 'UNAVAILABLE' and not allow_unverified_budget:
        problems.append('budget fit is UNAVAILABLE (no measured cost file)')
    record = dict(
        schema=SCHEMA_PREFLIGHT, generated_epoch=time.time(),
        status='AMD_5000_PREFLIGHT_GREEN_NOT_EXECUTED' if not problems else 'REFUSED',
        problems=problems, requested_updates=updates, effective_updates=profile.updates,
        contract=dict(path=str(gate.contract_path), bytes=gate.contract_path.stat().st_size,
                      sha256=gate.contract_sha),
        data_binding=dict(path=str(gate.data_binding_path),
                          bytes=gate.data_binding_path.stat().st_size,
                          sha256=gate.data_binding_sha),
        source_manifest=dict(path=str(gate.source_manifest_path),
                             bytes=gate.source_manifest_path.stat().st_size,
                             sha256=gate.source_manifest_sha,
                             canonical_sha256=gate.source_manifest_canonical_sha),
        binding=dict(path=str(Path(binding_path).resolve()),
                     bytes=Path(binding_path).stat().st_size, sha256=sha_path(binding_path)),
        schedule=list(schedule), checkpoint_schema=profile.schema,
        identity=admitted['identity'] if admitted else 'UNAVAILABLE',
        admission=('PASS' if admitted else 'REFUSED'),
        admission_error=admission_error,
        native_gate=('DEFERRED_TO_WORKER' if admitted else 'NOT_ADMITTED'),
        checks=checks, budget=budget, measured=dict(
            path=str(Path(measured_path).resolve()) if measured_path else 'UNAVAILABLE',
            schema=measured.get('schema', 'UNAVAILABLE'),
            base_model=_file(measured, 'base_model'),
            data_tar=_file(measured, 'data_tar'),
            data_manifest=_file(measured, 'data_manifest'),
            rocm_smi=rocm, disk=disk, session=session),
        training_started=False, model_calls=0, provider_calls=0, native_calls=0,
        note='read-only preflight; no model, no provider call, no training')
    write_json_once(output, record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--binding', type=Path, required=True)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--data-binding', type=Path, required=True)
    parser.add_argument('--source-manifest', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=UPDATES_5000)
    parser.add_argument('--checkpoint-schedule')
    parser.add_argument('--measured', type=Path)
    parser.add_argument('--costs', type=Path)
    parser.add_argument('--allow-unverified-budget', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    record = preflight(args.root, args.binding, args.contract, args.data_binding,
                       args.source_manifest, args.updates, args.checkpoint_schedule,
                       args.measured, args.output, costs_path=args.costs,
                       allow_unverified_budget=args.allow_unverified_budget)
    print(json.dumps(record, indent=2))
    return 0 if record['status'].startswith('AMD_5000_PREFLIGHT_GREEN') else 2


if __name__ == '__main__':
    raise SystemExit(main())
