"""Measure original B1 prepared-VM operations without opening scientific work.

Run only on a root-owned prepared Linux VM with its original exchange/host.
No credentials, provider allocation, environment installation or host replacement
are implemented here. All scientific consumers remain NOT_ADMITTED.
"""
import time
ENTRY_EPOCH = time.time()  # before heavyweight original lifecycle imports

import argparse
from copy import deepcopy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tarfile

from ..job_prepare004 import block_job
from ..job_prepare004.entry_block import immutable, read, require_closed, sha
from ..launch010.freeze import freeze_prepared_vm
from ..phased011 import contracts, evidence
from ..phased011.runner import PhaseHooks
from ..provider_persistence010.publisher import Publisher
from research.b1_formal30_20261024.runtime import create, restore_exchange
from .deadline import until

SCHEMA = 'doastra.b1.qualification012.v1'
CAP = 2400
CLOSEOUT = 900
CHILD_BOUND = 60
MAX_PAYLOAD = 480 * 1024 ** 2  # leaves TAR/metadata room below original512MiB
ZERO = dict(student_queries=0, diagnostic_queries=0, native_calls=0,
            optimizer_updates=0, diagnostic_allowance_consumed=0)


def sources():
    values = contracts.sources()
    for name in (__package__, __package__ + '.measure', __package__ + '.deadline',
                 'research.b1_remaining_kaggle_20261025.paired_evaluation001.launch010.freeze',
                 'research.b1_remaining_kaggle_20261025.paired_evaluation001.launch010.run_vm'):
        module = importlib.import_module(name)
        values[name] = sha(module.__file__)
    return dict(sorted(values.items()))


def seal(config):
    """Pure public config helper; Root supplies exact VM/freeze paths and hashes."""
    value = deepcopy(config)
    value.update(schema=SCHEMA, sources=sources(), max_seconds=CAP,
                 closeout_seconds=CLOSEOUT, scientific_admission=False)
    value['qualification_id'] = block_job.digest({k: v for k, v in value.items()
                                                if k != 'qualification_id'})
    validate(value)
    return value


def validate(value):
    if (value.get('schema') != SCHEMA or value.get('max_seconds') != CAP
            or value.get('closeout_seconds') != CLOSEOUT
            or value.get('scientific_admission') is not False
            or value.get('sources') != sources()
            or value.get('qualification_id') != block_job.digest(
                {k: v for k, v in value.items() if k != 'qualification_id'})):
        raise ValueError('Exact source-bound qualification config and2400/900 required')
    if type(value.get('payload_bytes')) is not int or not 34 <= value['payload_bytes'] <= MAX_PAYLOAD:
        raise ValueError('Explicit opaque payload34..480MiB required')
    if (not isinstance(value.get('attempt'), str) or not value['attempt']
            or len(value['attempt']) > 100):
        raise ValueError('Explicit unique finite attempt name required; no automatic retry')
    if not isinstance(value.get('freeze'), dict) or not isinstance(value.get('phase_code_root'), str):
        raise ValueError('Root-bound original freeze arguments and phase code root required')
    for key in ('destination', 'kernel_seconds'):
        if key in value['freeze']:
            raise ValueError('Qualification controls its own freeze destination and cap')


def prepared(config, directory, began, deadline):
    """Actual010 freeze then011 preflight; byte verification invokes no model."""
    frozen = directory / 'prepared'
    freeze_prepared_vm(**config['freeze'], destination=frozen, kernel_seconds=CAP)
    successor, reg, staging = (read(frozen / name) for name in
                              ('JOB.json', 'REGISTRATION.json', 'STAGING.json'))
    staging['phase_code_root'] = str(Path(config['phase_code_root']).resolve())
    immutable(directory / 'STAGING.json', staging)
    pipeline = contracts.build_pipeline(successor, reg)
    candidate = contracts.build_phase(pipeline, reg, 0,
                                      staging_sha256=sha(directory / 'STAGING.json'))
    contracts.validate_phase(candidate, reg)
    immutable(directory / 'CANDIDATE_NOT_ADMITTED.json', candidate)
    # The original hook needs its matrix/pipeline, but its public JOB is clearly
    # qualification-only. Its ID cannot reserve a scientific candidate identity.
    job = dict(candidate, schema=SCHEMA, job_id=config['qualification_id'],
               qualification_only=True, scientific_admission=False,
               identities=[], diagnostics={}, budget=dict(max_job_seconds=CAP, closeout_seconds=CLOSEOUT))
    immutable(directory / 'JOB.json', job)
    immutable(directory / 'REGISTRATION.json', reg)
    outer = read(Path(staging['deployment']) / 'manifest.json')
    _, boundary = create(staging['deployment'], outer)
    publisher = Publisher.from_boundary(boundary, job['job_id'], directory / 'provider_journal', deadline)
    hooks = PhaseHooks(job, reg, staging, directory, started_epoch=began, publisher=publisher)
    return hooks, boundary


def opaque_files(directory, total):
    """Exactly34 bounded opaque records; never fake diagnostic STARTED/RESULT."""
    output = directory / 'qualification_payload'
    output.mkdir(exist_ok=False)
    files = {}
    for index in range(34):
        path = output / ('QUALIFICATION_%02d.bin' % index)
        amount = total // 34 + int(index < total % 34)
        with path.open('xb') as stream:
            while amount:
                data = os.urandom(min(amount, 1024 ** 2))
                stream.write(data)
                amount -= len(data)
        files[path.name] = path
    marker = output / 'QUALIFICATION_ONLY.json'
    immutable(marker, dict(schema=SCHEMA, **ZERO, opaque_records=34,
                           payload_bytes=total, scientific_evidence=False))
    files[marker.name] = marker
    return files


def consumer(target, proof, publisher, *, fixture):
    """Original011 independent full readback plus exact packed-member hashes."""
    evidence.readback(target, proof, publisher, generation=proof['generation'],
                      pipeline=dict(fixture_only=fixture), allow_fixture=fixture)
    with tarfile.open(target) as stream:
        rows = stream.getmembers()
        if len(rows) != 35 or len({row.name for row in rows}) != 35 or any(not row.isfile() for row in rows):
            raise ValueError('Exact35 qualification members required')
        expected = {'QUALIFICATION_%02d.bin' % i for i in range(34)} | {'QUALIFICATION_ONLY.json'}
        if {row.name for row in rows} != expected:
            raise ValueError('Qualification shape differs')
        for row in rows:
            with stream.extractfile(row) as source:
                if hashlib.file_digest(source, 'sha256').hexdigest() != sha(target.parent.parent / 'qualification_payload' / row.name):
                    raise ValueError('Qualification consumer member differs')


def execute(config, directory, *, fixture=False, preparation=prepared, started_epoch=None):
    """One finite measurement. An uncertain operation is preserved, never retried.

    ``preparation`` supplies the ORIGINAL hooks/boundary; injection exists solely
    for explicit fixture tests. CLI always uses ``prepared``. Measurements are
    observations for this exact attempt, never future operation upper bounds.
    """
    began = time.time() if started_epoch is None else started_epoch
    validate(config)
    if (type(began) not in (int, float) or not math.isfinite(began)
            or began > time.time() or time.time() - began >= CAP - CLOSEOUT):
        raise ValueError('Original VM entry clock required; cannot reset after setup')
    if not fixture and (sys.platform != 'linux' or preparation is not prepared):
        raise ValueError('Production requires original prepared-VM adapter on Linux')
    directory = Path(directory).absolute()
    protected = [Path(v).resolve() for key, v in config['freeze'].items()
                 if key in ('packet', 'deployment')]
    protected.append(Path(config['phase_code_root']).resolve())
    if any(directory.resolve() == p or p in directory.resolve().parents for p in protected):
        raise ValueError('Qualification output cannot modify frozen inputs')
    directory.mkdir(parents=True, exist_ok=False)
    immutable(directory / 'CONFIG.json', config)
    deadline, compute_deadline = began + CAP, began + CAP - CLOSEOUT
    rows, hooks, boundary, error, closeout_error = [], None, None, None, None
    proof, t1_before, t1_after = None, None, None

    def step(name, callback, *, closing=False):
        limit = deadline if closing else compute_deadline
        if not closing:
            stop_files = [directory / 'STOP']
            exchange = os.environ.get('B1_EXCHANGE_BASE')
            if exchange:
                stop_files.append(Path(exchange) / 'STOP')
            if any(path.exists() for path in stop_files):
                raise RuntimeError('STOP_NO_REPLAY')
        opened = time.time()
        intent = dict(name=name, started_epoch=opened, deadline_epoch=limit)
        immutable(directory / ('MEASURE_' + name + '_STARTED.json'), intent)
        try:
            with until(limit, fixture=fixture):
                value = callback()
        except BaseException as exc:
            row = dict(intent, status='UNKNOWN_OR_FAILED_NO_REPLAY',
                       elapsed_seconds=time.time() - opened, error_type=type(exc).__name__)
            rows.append(row)
            immutable(directory / ('MEASURE_' + name + '_FINISHED.json'), row)
            raise
        row = dict(intent, status='OBSERVED_COMPLETE', elapsed_seconds=time.time() - opened)
        rows.append(row)
        immutable(directory / ('MEASURE_' + name + '_FINISHED.json'), row)
        return value

    try:
        hooks, boundary = step('setup', lambda: preparation(config, directory, began, deadline))
        if (getattr(hooks.publisher.store, 'fixture_only', False) is True) != fixture:
            raise ValueError('Fixture Store cannot produce actual cloud evidence')
        t1_before = getattr(boundary.controlled, 'state', {}).get('credential_renewals')
        step('admission', hooks.preflight)
        immutable(directory / 'JOB_STARTED.json', dict(job_id=config['qualification_id'],
            deadline_epoch=deadline, qualification_only=True, scientific_identities_reserved=0, **ZERO))
        step('scope_reservation', lambda: hooks.reserve_job(directory / 'JOB_STARTED.json', hooks.job))
        # Same original search/publication interfaces as011 claim_identity,
        # intentionally a qualification identity outside scientific key space.
        claim = block_job.digest(dict(qualification_id=config['qualification_id'], kind='qualification_only'))
        claimant = Publisher(hooks.publisher.store, claim, directory / 'identity_claims' / claim / 'journal', deadline,
                              hooks.publisher.operation)
        def claim_once():
            claimant.assert_new_job()
            path = directory / 'QUALIFICATION_CLAIM.json'
            immutable(path, dict(qualification_id=config['qualification_id'], scientific_identity=False, **ZERO))
            immutable(directory / 'QUALIFICATION_CLAIM_PROVIDER.json',
                      claimant.publish(path, 'qualification_claim', hooks.staging['max_small_archive_bytes']))
        step('claim', claim_once)
        # A real finite supervised no-op exercises closure, never a model/native worker.
        child = directory / 'qualification_child'
        child.mkdir()
        code = step('supervised_closure', lambda: hooks.run(
            [sys.executable, '-B', '-c', 'pass'], child, CHILD_BOUND))
        if code != 0:
            raise RuntimeError('Qualification child did not close normally')
        require_closed(child)
        def make_payload():
            if shutil.disk_usage(directory).free < hooks.staging['min_free_bytes'] + 2 * config['payload_bytes'] + 1024 ** 2:
                raise OSError('Preserve original floor plus source and TAR storage')
            return opaque_files(directory, config['payload_bytes'])
        files = step('payload_creation', make_payload)
        delivery = directory / 'qualification_delivery'
        # Use original hook packing/storage floor and actual Store PUT+full GET.
        target, proof = step('pack_put_readback', lambda: hooks._publish_provider(
            delivery, files, 'qualification_artifact'))
        step('consumer', lambda: consumer(target, proof, hooks.publisher, fixture=fixture))
        step('exchange_closed', lambda: restore_exchange(boundary.controlled))
        t1_after = getattr(boundary.controlled, 'state', {}).get('credential_renewals')
    except BaseException as exc:
        error = dict(type=type(exc).__name__)  # no exception messages/credential content
    finally:
        measured = dict(schema=SCHEMA, qualification_id=config['qualification_id'],
            status='MEASURED_OPERATIONS_COMPLETE' if error is None else 'UNKNOWN_OR_FAILED_NO_REPLAY',
            fixture_only=fixture, scientific_admission=False, error=error, measurements=rows,
            measured_payload_bytes=config['payload_bytes'], measured_archive_bytes=None if proof is None else proof['bytes'],
            artifact=None if proof is None else proof, **ZERO,
            elapsed_before_closeout_seconds=time.time() - began,
            t1_renewals_before=t1_before, t1_renewals_after=t1_after,
            t1_renewal_measured=(type(t1_before) is int and type(t1_after) is int and t1_after > t1_before),
            setup_scope='original010 freeze and boundary construction on already prepared VM',
            unmeasured=['cold provisioning/install/download', 'actual diagnostic output shape/size',
                        'diagnostic/model execution', 'native execution', 'future latency upper bound',
                        'new VM consumer setup', 'host provider terminal/release',
                        'T1 renewal latency unless an actual renewal occurs'],
            required_external_evidence=['Root original Host terminal/release receipt',
                                        'Root matching original T1 confirmation history'])
        immutable(directory / 'JOB_FINISHED.json', measured)
        if hooks is not None:
            try:
                #011 consumer reserves900 even during final closeout. That call
                # cannot work in closeout; use010's original independent readback
                # in Publisher.publish, which already streams every byte instead.
                def close_original():
                    closure = {p.name: read(p) for p in
                               (directory / 'qualification_child/supervised').glob('*.json')}
                    immutable(directory / 'QUALIFICATION_CHILD_CLOSURE.json', closure)
                    hooks.persist_job(directory, directory / 'JOB_FINISHED.json')
                    hooks.publisher.assert_closed()
                step('closeout', close_original, closing=True)
            except BaseException as exc:
                closeout_error = dict(type=type(exc).__name__)
        else:
            closeout_error = dict(type='NO_ORIGINAL_BOUNDARY_OR_HOOKS')
        final = dict(qualification_id=config['qualification_id'], fixture_only=fixture,
            status=('FIXTURE_ONLY' if fixture else 'VM_OPERATIONS_MEASURED_HOST_RELEASE_UNVERIFIED')
                   if error is None and closeout_error is None else 'UNKNOWN_OR_FAILED_NO_REPLAY',
            scientific_admission=False, error=error, closeout_error=closeout_error,
            measurements=rows, elapsed_seconds=time.time() - began,
            within_total_cap=time.time() <= deadline, **ZERO)
        immutable(directory / 'QUALIFICATION_RESULT.json', final)
    return final


def main(argv=None):
    began = ENTRY_EPOCH  # includes original module imports/config read/setup
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--run', required=True)
    args = parser.parse_args(argv)
    final = execute(read(args.config), args.run, started_epoch=began)
    print(json.dumps(final, sort_keys=True))
    return 0 if final['error'] is None and final['closeout_error'] is None and final['within_total_cap'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
