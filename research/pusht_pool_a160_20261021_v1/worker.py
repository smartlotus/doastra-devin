"""One finite CPU pipeline: oldraw audit, compatibility, new32, audit/export."""
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import signal
import sys
import tarfile
import time
import traceback
import numpy as np
from pusht_r2.worker import verify_package, one_unit
from .admission_audit import audit
from .old_export import packet
from .common import read, write, sha, require, guard, copy_verified, selection, validate_old
from .compatibility_scope import MeasuredScope


class Deadline:
    def __init__(self, seconds):
        require(seconds > 0, 'No remaining stage deadline')
        self.seconds = float(seconds)
    def __enter__(self):
        self.previous = signal.signal(signal.SIGALRM, self.expired)
        signal.setitimer(signal.ITIMER_REAL, self.seconds)
    def expired(self, *_):
        raise TimeoutError('Frozen CPU-only stage deadline')
    def __exit__(self, *_):
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, self.previous)


class FixtureLedger:
    def __init__(self, deadline):
        self.deadline = deadline
        self.used = {}
        self.limits = dict(model_constructors=1, data_constructors=2, renderer_constructors=1,
                           renders=6, engineering_restores=3, forward_calls=3)
    def charge(self, key, count=1):
        require(time.time() < self.deadline and key in self.limits and type(count) is int and count >= 0,
                'Compatibility call/deadline not registered')
        value = self.used.get(key, 0)+count
        require(value <= self.limits[key], 'Compatibility native cap')
        self.used[key] = value


def compatibility(package, c, work, durable, deadline):
    from pusht_r2.world import World
    from pusht_r2.rules import replay_errors
    import mujoco
    old = read(package/'metadata/OLD_NATIVE_ENVIRONMENT.json')
    versions = {name: importlib.metadata.version(name) for name in old['versions']}
    require(versions == old['versions'] and sys.version == old['python'], 'Native environment identity differs')
    library = Path(mujoco.__file__).parent/'libmujoco.so.3.3.7'
    require(sha(library) == old['mujoco_library_sha256'], 'Actual MuJoCo library changed')
    fixture = package/'qualification_fixture.tar'
    require(sha(fixture) == c['compatibility']['fixture_sha256'], 'Saved fixture bytes differ')
    committed_fixture = read(Path(c['old_durable']).parent/'qualification/root_2036102999.COMMITTED.json')
    require(committed_fixture['sha256'] == c['compatibility']['fixture_sha256'] and
            committed_fixture['bytes'] == fixture.stat().st_size and
            committed_fixture['row']['root'] == 2036102999 and
            committed_fixture['row']['source_contract'] == c['parent_contract_id'] and
            committed_fixture['row']['label_qualified'], 'Known qualification fixture original commit binding')
    ledger = FixtureLedger(min(deadline, time.time()+c['compatibility_wall_s']))
    require(c['compatibility']['frames'] == [0, 1, 49], 'Fixed unique compatibility frame identities')
    measured = MeasuredScope(mujoco)
    result = dict(status='COMPATIBILITY_NOT_ESTABLISHED', comparisons=[], versions=versions,
                  formal_updates=0, fixture_only_not_new_episode=True)
    world = None
    try:
        with measured, tarfile.open(fixture) as tf:
            initial = packet(tf, 'unit_0_initial')
            world = World(dict(c, scene=str(package/c['scene'])), ledger)
            for index in c['compatibility']['frames']:
                frame = initial if index == 0 else packet(tf, 'steps/unit_0_'+str(index).zfill(4))
                expected = frame['state']
                ledger.charge('engineering_restores')
                world.model.body_pos[:] = initial['packet']['model_body_pos']
                mujoco.mj_setState(world.model, world.live, expected['integration'], world.spec)
                ledger.charge('forward_calls')
                mujoco.mj_forward(world.model, world.live)
                numeric = replay_errors(expected, world.record(world.live))
                actual = world.images()
                comparisons = {camera: dict(equal=bool(np.array_equal(actual[camera], frame['pixels'][camera])),
                    differing_values=int(np.count_nonzero(actual[camera] != frame['pixels'][camera])),
                    actual_sha256=hashlib.sha256(actual[camera].tobytes()).hexdigest(),
                    expected_sha256=hashlib.sha256(frame['pixels'][camera].tobytes()).hexdigest())
                    for camera in ('cam_top', 'cam_side')}
                result['comparisons'].append(dict(frame=index, numeric=numeric, cameras=comparisons))
                require(all(x['passed'] for x in numeric.values()) and all(x['equal'] for x in comparisons.values()),
                        'Frozen exact rendering/numeric compatibility gate failed')
            require(ledger.used == ledger.limits and len(result['comparisons']) == 3 and
                    measured.counts['mj_setState'] == measured.counts['mj_forward'] == 3 and
                    all(measured.counts[k] == 0 for k in measured.forbidden),
                    'Incomplete actual compatibility counts or forbidden call')
            result['status'] = 'PASS_SAVED_STATE_RENDER_COMPATIBILITY_NO_PHYSICS'
    finally:
        if world is not None:
            world.close()
        result['native_calls'] = ledger.used
        result['measured_public_api_calls'] = measured.counts
        no_forbidden = all(measured.counts[k] == 0 for k in measured.forbidden)
        result['physics_steps'] = 0 if no_forbidden else 'FORBIDDEN_BOUNDARY_ATTEMPT_BLOCKED'
        result['resets'] = 0 if no_forbidden else 'FORBIDDEN_BOUNDARY_ATTEMPT_BLOCKED'
        result['measurement_scope'] = 'PublicPythonAPI call counters plus frozen source paths; not C-internal instrumentation'
        write(durable/'SOURCE_COMPATIBILITY.json', result)
    return result


def run(package, work, durable, lease_deadline, resume=False):
    package, work, durable = Path(package), Path(work), Path(durable)
    c = verify_package(package)
    require(sys.platform == 'linux', 'Linux only')
    if resume:
        prior = read(durable/'OWNER.json')
        exited = read(durable/'OWNER_EXIT.json')
        require(exited['status'] == 'PAUSED_AT_BOUNDARY' and exited['pid'] == prior['pid'] and
                prior['host'] == platform.node() and prior['contract_id'] == c['contract_id'] and
                prior['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip() and
                prior['lease_deadline'] == lease_deadline and not Path('/proc/'+str(prior['pid'])).exists(),
                'Resume only exact clean paused same-VM owner within original lease')
        suffix = str(prior['started_wall'])
        (durable/'OWNER.json').rename(durable/('OWNER_'+suffix+'.json'))
        (durable/'OWNER_EXIT.json').rename(durable/('OWNER_EXIT_'+suffix+'.json'))
        (durable/'RESULT.json').rename(durable/('RESULT_'+suffix+'.json'))
        if (durable/'STOP').exists():
            (durable/'STOP').rename(durable/('STOP_'+suffix))
    else:
        work.mkdir(exist_ok=False)
        durable.mkdir(exist_ok=False)
    owner = dict(pid=os.getpid(), host=platform.node(), started_wall=time.time(),
                 boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                 contract_id=c['contract_id'], lease_deadline=lease_deadline)
    write(durable/'OWNER.json', owner)
    old = read(package/'metadata/OLD_RECONCILIATION.json')
    old_dir = Path(c['old_durable'])
    records, audits, archives = [], {}, {}
    prior_receipts = package/'metadata/old_receipts'
    for old_unit in old['units']:
        path = prior_receipts/(f"root_{old_unit['root']}.COMMITTED.json")
        if path.exists():
            records.append(dict(read(path)['row'], stratum='historical'))
        else:
            registered = c['historical_units'][old_unit['ordinal']]
            records.append(dict(registered,
                status='UNKNOWN' if old_unit['disposition'] == 'OPENED_WITHOUT_DURABLE_COMMIT' else 'NOT_RUN',
                label_qualified=False, source_contract=c['parent_contract_id'],
                stratum='historical',
                actual_native_exposure='UNKNOWN_ORIGINAL_VM_EXIT_MISSING'))
    stage, status, error = 'OLD_RAW_AUDIT', 'INCOMPLETE', None
    def control(native=False):
        guard(lease_deadline-90, work)
        require(not (durable/'STOP').exists(), 'Scoped user/safety STOP')
        instruction = read('/content/pusht_pool_a160_control.json')
        require(instruction['contract_id'] == c['contract_id'] and instruction['valid_until'] >= time.time(),
                'Cost-controller receipt missing/stale')
        require(instruction['continue_work'], 'Conservative account/lease guard')
        if native:
            require(instruction['allow_native'], 'Native cost reserve not available')
    def state():
        write(durable/'STATE.json', dict(status='RUNNING', stage=stage, contract_id=c['contract_id'],
            old_audited=sum(str(u['root']) in audits for u in c['historical_units']),
            new_committed=sum((durable/(f"root_{u['root']}.COMMITTED.json")).exists() for u in c['collection_units']),
            audit_count=len(audits), formal_updates=0, lease_deadline=lease_deadline,
            observed_utc=datetime.now(timezone.utc).isoformat()), replace=True)
    def admit(receipt, source, expected_root, audit_deadline):
        control()
        name = receipt['archive']
        require(Path(name).name == name and not Path(name).is_absolute(), 'Unsafe archive reference')
        cache = work/'raw_cache'/name
        result_path = durable/'audits'/(str(expected_root)+'.json')
        if resume and cache.exists() and result_path.exists():
            audit_receipt = read(result_path.with_suffix('.COMMITTED.json'))
            require(sha(result_path) == audit_receipt['sha256'] and
                    audit_receipt['archive_sha256'] == receipt['sha256'] and
                    audit_receipt['auditor_sha256'] == sha(package/'pool_a160/admission_audit.py'),
                    'Paused audit content/source binding differs')
            require(sha(source/name) == receipt['sha256'] == sha(cache), 'Paused input/archive changed')
            result = read(result_path)
            require(result['root'] == expected_root and result['source_contract'] == receipt['row']['source_contract'],
                    'Paused audit binding differs')
            require(result['original_status'] == receipt['row']['status'] and
                    result['label_qualified'] == receipt['row']['label_qualified'], 'Paused outcome differs')
            audits[str(expected_root)] = result
            archives[str(expected_root)] = dict(local=str(cache), original_archive=str(source/name),
                sha256=receipt['sha256'], bytes=receipt['bytes'], source_contract=receipt['row']['source_contract'])
            return
        require(not cache.exists(), 'Partial cached audit is not automatically replayed')
        cache = copy_verified(source/name, cache, receipt)
        with Deadline(min(600, audit_deadline-time.time(), lease_deadline-time.time()-120)):
            result = audit(cache, expected_root, receipt['row']['source_contract'])
        require(result['original_status'] == receipt['row']['status'] and
                result['label_qualified'] == receipt['row']['label_qualified'], 'Raw/committed outcome differs')
        audits[str(expected_root)] = result
        archives[str(expected_root)] = dict(local=str(cache), original_archive=str(source/name),
            sha256=receipt['sha256'], bytes=receipt['bytes'], source_contract=receipt['row']['source_contract'])
        write(durable/'audits'/(str(expected_root)+'.json'), result)
        write(durable/'audits'/(str(expected_root)+'.COMMITTED.json'), dict(
            sha256=sha(result_path), archive_sha256=receipt['sha256'],
            auditor_sha256=sha(package/'pool_a160/admission_audit.py')))
    try:
        control()
        for pattern in ('root_*.COMMITTED.json', 'root_*.OPENED.json'):
            require({p.name for p in old_dir.glob(pattern)} == {p.name for p in prior_receipts.glob(pattern)},
                    'Original durable registry changed; stop before new native work')
        for source in prior_receipts.glob('root_*.json'):
            require(sha(old_dir/source.name) == sha(source), 'Original receipt drift')
        phase_times = durable/'PHASE_TIMES.json'
        times = read(phase_times) if resume else dict(old_audit_started=time.time())
        if not resume:
            write(phase_times, times)
        audit_deadline = min(lease_deadline-120, times['old_audit_started']+c['raw_audit_wall_s'])
        for old_unit in old['units']:
            guard(lease_deadline-120 if resume and (durable/'OLD_RAW_ADMISSION.json').exists()
                  else audit_deadline, work)
            root = old_unit['root']
            path = prior_receipts/(f'root_{root}.COMMITTED.json')
            if path.exists():
                receipt = read(path)
                row = receipt['row']
                admit(receipt, old_dir, root, audit_deadline)
            state()
        if not (durable/'OLD_RAW_ADMISSION.json').exists():
            validate_old(records, old, c, audits)
            write(durable/'OLD_RAW_ADMISSION.json', dict(status='PASS_ALL112_COMMITTED_RAW_AUDITS',
                source_contract=c['parent_contract_id'], registered=128, raw_committed=112,
                outcomes=dict(Counter(r['status'] for r in records)), audits=audits, native_calls=0))
        validate_old(records, old, c, audits)
        stage = 'SOURCE_COMPATIBILITY'
        state()
        control(native=True)
        if resume and (durable/'SOURCE_COMPATIBILITY.json').exists():
            require(sha(durable/'SOURCE_COMPATIBILITY.json') ==
                    read(durable/'SOURCE_COMPATIBILITY.COMMITTED.json')['sha256'], 'Compatibility receipt changed')
            require(read(durable/'SOURCE_COMPATIBILITY.json')['status'] ==
                    'PASS_SAVED_STATE_RENDER_COMPATIBILITY_NO_PHYSICS', 'Earlier compatibility failed')
        else:
            with Deadline(min(c['compatibility_wall_s'], lease_deadline-time.time()-120)):
                compatibility(package, c, work, durable, lease_deadline)
            write(durable/'SOURCE_COMPATIBILITY.COMMITTED.json', dict(
                sha256=sha(durable/'SOURCE_COMPATIBILITY.json'), fixture_sha256=c['compatibility']['fixture_sha256']))
        stage = 'NEW32_COLLECTION'
        state()
        if 'collection_started' not in times:
            times['collection_started'] = time.time()
            write(phase_times, times, replace=True)
        collection_deadline = min(lease_deadline-300, times['collection_started']+c['collection_active_wall_s'])
        seen = {a['initial_fingerprint'] for a in audits.values() if 'initial_fingerprint' in a}
        for unit in c['collection_units']:
            control(native=True)
            committed = durable/(f"root_{unit['root']}.COMMITTED.json")
            if resume and committed.exists():
                receipt = read(committed)
                records.append(dict(receipt['row'], stratum='prospective'))
                admit(receipt, durable, unit['root'], lease_deadline-120)
                if 'initial_fingerprint' in receipt['row']:
                    seen.add(receipt['row']['initial_fingerprint'])
                continue
            require(not (durable/(f"root_{unit['root']}.OPENED.json")).exists(), 'Opened root must never replay')
            require(collection_deadline-time.time() >= c['unit_wall_s'], 'Insufficient remaining full-unit reservation')
            require(sum(v['bytes'] for v in archives.values())+2*1024**3 <= c['output_cap_bytes'],
                    'Aggregate old+new raw storage reservation exceeds frozen16GiB')
            receipt = one_unit(c, package, work/'new_raw', durable, unit, unit['ordinal'],
                               c['unit_wall_s'], 'new_amended_pool', seen)
            row = receipt['row']
            records.append(dict(row, stratum='prospective'))
            if 'initial_fingerprint' in row:
                seen.add(row['initial_fingerprint'])
            admit(receipt, durable, unit['root'], min(lease_deadline-120, collection_deadline))
            state()
        require(len(records) == 160, 'Complete registered160 dispositions before export')
        stage = 'DATASET_EXPORT'
        state()
        control()
        require(selection(records, audits, c) is not None, 'INSUFFICIENT_QUALIFIED_DATA_NO_MORE_ROOTS')
        from .export import export_pool
        export_pool(c, records, audits, archives, work/'dataset', min(lease_deadline-120, time.time()+c['export_wall_s']))
        # Keep the full arrays and raw audits on Drive; no model state is claimed.
        shutil_target = durable/'dataset'
        import shutil
        shutil.copytree(work/'dataset', shutil_target)
        manifest = read(work/'dataset/DATASET_DIGEST.json')
        for a in manifest['assets']:
            guard(lease_deadline-60, work)
            target = shutil_target/a['relative_path']
            require(target.stat().st_size == a['size_bytes'] and sha(target) == a['sha256'], 'Drive dataset readback differs')
        status = 'DATA_ADMITTED_CONDITIONAL_DRIVE_MOUNT_READBACK'
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        status = 'PAUSED_AT_BOUNDARY' if str(exc) == 'Scoped user/safety STOP' else 'STOPPED_NOT_ADMITTED'
    finally:
        known = {r['root']: r for r in records}
        for unit in c['historical_units']+c['collection_units']:
            if unit['root'] not in known:
                opened = durable/(f"root_{unit['root']}.OPENED.json")
                commit = durable/(f"root_{unit['root']}.COMMITTED.json")
                if commit.exists():
                    row = read(commit)['row']
                else:
                    row = dict(unit, status='UNKNOWN' if opened.exists() else 'NOT_RUN',
                        label_qualified=False, actual_native_exposure='UNKNOWN' if opened.exists() else 'NOT_OPENED_BY_THIS_VERSION')
                row = dict(row, stratum='historical' if unit['ordinal'] < 128 else 'prospective')
                known[unit['root']] = row
        ordered = [known[u['root']] for u in c['historical_units']+c['collection_units']]
        result = dict(status=status, contract_id=c['contract_id'], stage=stage, error=error,
            registered=160, units=ordered, audited_count=len(audits),
            outcomes=dict(Counter(r['status'] for r in ordered)), formal_updates=0,
            source_compatibility='SOURCE_COMPATIBILITY.json', completed_wall=time.time(),
            persistence_tier='DRIVE_MOUNT_READBACK_NOT_PROVIDER_OR_FRESH_VM_DATASET_RESTORE')
        write(durable/'RESULT.json', result)
        write(durable/'OWNER_EXIT.json', dict(pid=os.getpid(), contract_id=c['contract_id'],
            status=status, exited_wall=time.time()))
        print(json.dumps(dict(status=status, stage=stage, error=error, registered=160,
                              outcomes=result['outcomes'], formal_updates=0)), flush=True)
    return status


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for arg in ('package', 'work', 'durable', 'lease-deadline'):
        p.add_argument('--'+arg, required=True)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    result = run(a.package, a.work, a.durable, float(a.lease_deadline), a.resume)
    if result != 'DATA_ADMITTED_CONDITIONAL_DRIVE_MOUNT_READBACK':
        raise SystemExit(1)
