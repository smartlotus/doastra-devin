"""Build once, without altering the old collector or its contract."""
from pathlib import Path
from datetime import datetime, timezone
import copy
import hashlib
import json
import shutil
import tarfile
import argparse
from .common import read, write, sha, require

ROOT = Path(__file__).resolve().parents[2]
NAME = 'pusht_pool_a160_20261021_v1'


def build(revision=1):
    plan = ROOT/'plans'/NAME
    report = ROOT/'reports'/NAME
    bundle = ROOT/'.runtime'/NAME/('package' if revision == 1 else 'package_revision'+str(revision).zfill(3))
    require(not bundle.exists(), 'Do not silently rebuild frozen source revision')
    prior_preparation = None
    if revision == 1:
        require(not plan.exists(), 'Original preparation already frozen')
    else:
        if revision == 2:
            require(not (ROOT/'.runtime'/NAME/'control/ALLOCATION_REQUEST.json').exists(),
                    'First correction before allocation only')
        elif revision == 3:
            extension = read(plan/'AUTHORIZATION_EXTENSION_002.json')
            closed = read(report/'CONTROLLER_EXIT.json')
            require(extension['status'] == 'USER_AUTHORIZED' and closed['status'] == 'CLOSED_RELEASE_CONFIRMED' and
                    not (report/'DISPATCH.json').exists(), 'Explicit resource recovery after zero-dispatch failure only')
        else:
            raise ValueError('Unregistered preparation revision')
        prior_preparation = read(plan/'CONTRACT.json')
        if revision == 2:
            write(plan/'CONTRACT_REVISION_001.json', prior_preparation)
            write(report/'PACKAGE_REVISION_001.json', read(report/'PACKAGE.json'))
    old = ROOT/'.runtime/pusht_round2_20261020_v1/bundle'
    parent = read(old/'ROUND2_CONTRACT.json')
    reconciliation = ROOT/'reports/pusht_round2_20261020_v1/DURABLE_ATTEMPT_RECONCILIATION_20261021.json'
    prior = read(reconciliation)
    require(prior['durable_committed'] == 112 and len(prior['units']) == 128, 'Prior denominator differs')
    for asset in parent['assets']:
        require(sha(old/asset['path']) == asset['sha256'], 'Original frozen asset differs')
    bundle.mkdir(parents=True)
    for directory in ('pusht_r2', 'scene'):
        shutil.copytree(old/directory, bundle/directory, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    module = bundle/'pool_a160'
    module.mkdir()
    for path in Path(__file__).parent.glob('*.py'):
        if path.name != 'build.py':
            shutil.copyfile(path, module/path.name)
    for name, source in [('admission_audit.py', ROOT/'research/pusht_round2_20261020_v1/admission_audit.py'),
                         ('old_export.py', ROOT/'research/pusht_round2_20261020_v1/export_dataset.py')]:
        shutil.copyfile(source, module/name)
    meta = bundle/'metadata'
    meta.mkdir()
    shutil.copyfile(reconciliation, meta/'OLD_RECONCILIATION.json')
    shutil.copyfile(ROOT/'reports/pusht_round2_20261020_v1/NATIVE_ENVIRONMENT.json', meta/'OLD_NATIVE_ENVIRONMENT.json')
    shutil.copyfile(ROOT/'reports/pusht_round2_20261020_v1/DURABLE_OWNER_READBACK_20261021.json', meta/'OLD_OWNER.json')
    shutil.copyfile(old/'ROUND2_CONTRACT.json', meta/'OLD_CONTRACT.json')
    fixture = ROOT/'.runtime/pusht_round2_20261020_v1/qualification_root.tar'
    shutil.copyfile(fixture, bundle/'qualification_fixture.tar')
    source_meta = ROOT/'reports/pusht_round2_20261020_v1/TERMINAL_METADATA_20261021'
    shutil.copytree(source_meta, meta/'old_receipts')
    new_units = [dict(ordinal=128+i, root=2036104000+i,
        key=str(2036104000+i)+'|'+('home' if i%2 == 0 else 'target_x_p030'),
        condition='home' if i%2 == 0 else 'target_x_p030', delta=[0., 0.] if i%2 == 0 else [.03, 0.])
        for i in range(32)]
    require(not ({u['root'] for u in new_units} &
                 ({u['root'] for u in parent['collection_units']} | set(parent['holdout_roots']) |
                  {parent['qualification_unit']['root']})), 'New roots overlap parent namespaces')
    c = copy.deepcopy(parent)
    c.pop('contract_id')
    c.update(schema='pusht-explicit-amended160-source-pool-v1',
        preparation_revision=revision,
        supersedes_preparation_contract=prior_preparation['contract_id'] if prior_preparation else None,
        authority='USER_20261021_EXPLICIT_OPTION_A_32_NEW_ROOTS_CPU_4H_1CU',
        parent_contract_id=parent['contract_id'], collection_units=new_units,
        historical_units=parent['collection_units'], pool_registered=160,
        statistical_disclosure='Retrospective_old128_outcomes_known_plus_prospective_new32;not_original_preregistration',
        session='pusht-mainline-pool-a160-recovery-cpu-20261021' if revision == 3 else 'pusht-mainline-pool-a160-cpu-20261021',
        collection_active_wall_s=7200, session_wall_s=14400,
        total_lease_s=14400, conservative_global_cu_decrease=1., maximum_assignments=2 if revision == 3 else 1,
        old_durable='/content/drive/MyDrive/doastra_round2/mainline_pusht/cohort_'+parent['contract_id'][:16]+'/collection',
        environment_archive='/content/drive/MyDrive/doastra_round2/environment/linux_cp313_33fd64f0cedd5373_461a04f0.tar',
        environment_archive_sha256='2827b64e9e1a98e5fdc84c198ede4e617e2e61e396893cbbdcaa98a3b20b8b7f',
        raw_audit_wall_s=3600, compatibility_wall_s=180, export_wall_s=3600,
        max_export_array_bytes=32*1024**3, disk_floor_bytes=8*1024**3,
        compatibility=dict(fixture_root=2036102999, frames=[0, 1, 49],
            physics_steps=0, resets=0, models=1, data_objects=2, renderers=1,
            integration_restores=3, forwards=3, renders=6, rgb_comparison='EXACT_UINT8_BYTES',
            fixture_sha256=sha(fixture)),
        source_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in Path(__file__).parent.glob('*.py')},
        changes=['New explicitly registered32roots and160pool',
                 'Read-only full audit of old112archives; no old root execution',
                 'Bounded known-state rendering compatibility, no physics/reset',
                 'New orchestration only; original scientific modules byte-identical'],
        assets=[dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
                for p in sorted(bundle.rglob('*')) if p.is_file()])
    c['contract_id'] = hashlib.sha256(json.dumps(c, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    write(bundle/'ROUND2_CONTRACT.json', c)
    if revision == 1:
        write(plan/'CONTRACT.json', c)
    else:
        write(plan/('CONTRACT_REVISION_'+str(revision).zfill(3)+'.json'), c)
        (plan/'CONTRACT.json').write_text(json.dumps(c, indent=2)+'\n', encoding='utf8')
    if revision == 1:
        write(plan/'AUTHORIZATION.json', dict(status='USER_AUTHORIZED_OPTION_A',
        observed_utc=datetime.now(timezone.utc).isoformat(),
        source='Direct human reply to call_1360b917ecbd44bbbb308febad180778: A finite scope approved',
        new_native_roots=32, original_roots_replayed=0, cpu_assignments=1,
        total_lease_s=14400, maximum_global_account_decrease_cu=1,
            gpu_assignments=0, formal_updates=0))
    archive = bundle.parent/('pool_a160_package.tar' if revision == 1 else 'pool_a160_package_revision'+str(revision).zfill(3)+'.tar')
    with tarfile.open(archive, 'x') as tf:
        for path in sorted(bundle.rglob('*')):
            if path.is_file():
                tf.add(path, arcname=path.relative_to(bundle).as_posix(), recursive=False)
    descriptor = dict(status='SOURCE_FROZEN_NOT_EXECUTED', contract_id=c['contract_id'], preparation_revision=revision,
        package_dir=str(bundle.relative_to(ROOT)),
        archive=str(archive.relative_to(ROOT)), bytes=archive.stat().st_size, sha256=sha(archive),
        original_scientific_asset_sha256_unchanged=True, native_calls=0, formal_updates=0)
    if revision == 1:
        write(report/'PACKAGE.json', descriptor)
    else:
        write(report/('PACKAGE_REVISION_'+str(revision).zfill(3)+'.json'), descriptor)
        (report/'PACKAGE.json').write_text(json.dumps(descriptor, indent=2)+'\n', encoding='utf8')
    print(json.dumps(descriptor))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--revision', type=int, default=1)
    build(parser.parse_args().revision)
