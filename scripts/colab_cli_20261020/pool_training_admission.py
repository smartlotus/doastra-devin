"""Read-only admission of the amended PushT pool; no allocation or training."""
from collections import Counter
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import math
import time

from research.pusht_pool_a160_20261021_v1.common import (
    read, require, selection, validate_old, validate_registry, write,
)

SUCCESS = 'DATA_ADMITTED_CONDITIONAL_DRIVE_MOUNT_READBACK'


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def validate_metadata(c, result, owner, exit_receipt, reconciliation, old_admission,
                      compatibility, audits, selected, quality, episodes, fit_roots):
    """Keep both original source identities; rederive selection from all160 rows."""
    cid = c['contract_id']
    require(canonical_digest({k: v for k, v in c.items() if k != 'contract_id'}) == cid,
            'Frozen pool contract digest differs')
    require(result['status'] == SUCCESS and result.get('error') is None,
            'Dataset producer has no successful terminal result')
    require(result['contract_id'] == owner['contract_id'] == exit_receipt['contract_id'] == cid,
            'Terminal/owner contract differs')
    require(exit_receipt['status'] == SUCCESS and owner['pid'] == exit_receipt['pid'],
            'Exact owner exit is missing')
    require(all(type(v) in (int, float) and math.isfinite(v) for v in
                (owner['started_wall'], result['completed_wall'], exit_receipt['exited_wall'])) and
            owner['started_wall'] <= result['completed_wall'] <= exit_receipt['exited_wall'],
            'Terminal wall ordering differs')
    require(result['registered'] == 160 and result['formal_updates'] == 0,
            'Dataset-only full160 result required')
    rows = result['units']
    validate_registry(rows, c)
    require(result['outcomes'] == dict(Counter(r['status'] for r in rows)),
            'Terminal denominator counts differ')
    expected_status = dict(QUALIFIED='QUALIFIED_RAW_ADMISSION_PASS',
        LABEL_FAIL='LABEL_FAIL_RAW_OUTCOME_CONFIRMED_NOT_TRAINABLE',
        RESOURCE_CENSORED='RESOURCE_CENSORED_PREFIX_AUDITED_NOT_TRAINABLE')
    known = [r for r in rows if r['status'] in expected_status]
    require(all(r['status'] in expected_status for r in rows[128:]),
            'All32 prospective attempts must be committed before training admission')
    require(set(audits) == {str(r['root']) for r in known} and result['audited_count'] == len(known),
            'Every committed outcome needs its own audit, including negatives')
    for r in known:
        a = audits[str(r['root'])]
        require(a['root'] == r['root'] and a['source_contract'] == r['source_contract'] and
                a['original_status'] == r['status'] and a['status'] == expected_status[r['status']] and
                a['label_qualified'] is (r['status'] == 'QUALIFIED') and
                a['raw_hashes_verified'] is True and a['native_fields'] == 22,
                'Per-outcome raw audit/source identity differs')
    require(reconciliation['contract_id'] == c['parent_contract_id'] and
            old_admission['status'] == 'PASS_ALL112_COMMITTED_RAW_AUDITS' and
            old_admission['source_contract'] == c['parent_contract_id'] and
            old_admission['raw_committed'] == 112 and old_admission['registered'] == 128,
            'Original112 raw admission is incomplete')
    old_audits = {str(r['root']): audits[str(r['root'])] for r in rows[:128]
                  if str(r['root']) in audits}
    require(old_admission['audits'] == old_audits, 'Old admission and per-root audits disagree')
    validate_old(rows[:128], reconciliation, c, old_audits)
    require(compatibility['status'] == 'PASS_SAVED_STATE_RENDER_COMPATIBILITY_NO_PHYSICS' and
            compatibility['physics_steps'] == compatibility['resets'] == compatibility['formal_updates'] == 0,
            'Saved-state source compatibility has not passed')
    require(compatibility['native_calls'] == dict(model_constructors=1, data_constructors=2,
            renderer_constructors=1, renders=6, engineering_restores=3, forward_calls=3),
            'Compatibility native counts differ')
    calls = compatibility['measured_public_api_calls']
    require(calls['mj_setState'] == calls['mj_forward'] == 3 and all(calls[k] == 0 for k in
            ('mj_step', 'mj_step1', 'mj_step2', 'mj_resetData', 'mj_resetDataKeyframe')),
            'Compatibility forbidden/positive API counts differ')
    require([v['frame'] for v in compatibility['comparisons']] == [0, 1, 49],
            'Compatibility fixture frame identities differ')
    for frame in compatibility['comparisons']:
        require(bool(frame['numeric']) and all(v['passed'] is True for v in frame['numeric'].values()),
                'Saved-state numeric compatibility failed')
        require(set(frame['cameras']) == {'cam_top', 'cam_side'} and all(
            v['equal'] is True and v['differing_values'] == 0 and
            v['actual_sha256'] == v['expected_sha256'] for v in frame['cameras'].values()),
            'Saved-state RGB compatibility failed')
    expected = selection(rows, audits, c)
    require(expected is not None and selected == expected, 'First48/first12 registered selection differs')
    require(fit_roots == expected['small_roots'], 'Stats must fit base24 in registered order')
    require(quality['contract_id'] == cid and quality['status'] == 'SEALED_WITH_MISSING' and
            quality['registered'] == 160 and quality['outcomes'] == result['outcomes'] and
            quality['selected'] == 96 and quality['base'] == 24 and quality['formal_updates'] == 0 and
            quality['retrospective_stratum_disclosed'] is True and
            quality['source_contracts'] == sorted({e['source_contract'] for e in episodes}),
            'Dataset quality disclosure differs')
    require(len(episodes) == 96 and [e['root'] for e in episodes] == expected['large_roots'],
            'Exported episode order/identity differs')
    by_root = {r['root']: r for r in rows}
    for e in episodes:
        r, a = by_root[e['root']], audits[str(e['root'])]
        require(e['id'] == str(e['root']) and e['source'] == 'simulation_expert' and
                e['source_contract'] == r['source_contract'] and e['pool_contract'] == cid and
                e['stratum'] == r['stratum'] and e['condition'] == r['condition'] and
                e['initial_fingerprint'] == a['initial_fingerprint'] and
                e['label_qualified'] is True and e['split'] == 'train',
                'Export relabelled or lost original source/physical identity')
    require(not {e['root'] for e in episodes} & set(c['holdout_roots']), 'Holdout leakage')
    return dict(status='POOL_METADATA_ADMITTED_NOT_GPU_QUALIFIED', pool_contract=cid,
        registered=160, selected=96, base=24, source_contracts=sorted({e['source_contract'] for e in episodes}),
        source_counts=dict(Counter(e['source_contract'] for e in episodes)),
        physical_scope='New initial states in trained home/targetX+30 conditions',
        original_unknowns_preserved=True, formal_updates=0)


def verify_files(durable, contract_path, reconciliation_path, max_seconds):
    """Stream exported assets on the data-owning machine after producer exit."""
    require(type(max_seconds) in (int, float) and math.isfinite(max_seconds) and max_seconds > 0,
            'Finite positive read-only audit budget required')
    deadline = time.monotonic()+max_seconds
    durable = Path(durable).resolve()
    dataset = durable/'dataset'
    def check_time():
        require(time.monotonic() < deadline, 'Read-only admission wall budget exhausted')
    def file_hash(path):
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(1024**2), b''):
                check_time(); h.update(block)
        return h.hexdigest()
    c = read(contract_path)
    result = read(durable/'RESULT.json')
    require(result['status'] == SUCCESS, 'No successful closed dataset producer; training inputs refused')
    owner, exited = [read(durable/n) for n in ('OWNER.json', 'OWNER_EXIT.json')]
    require(exited['status'] == SUCCESS and
            result['contract_id'] == exited['contract_id'] == owner['contract_id'] == c['contract_id'],
            'No successful closed dataset producer; training inputs refused')
    digest = read(dataset/'DATASET_DIGEST.json')
    require(digest['contract_id'] == c['contract_id'] and digest['status'] == 'DATA_ADMITTED_CONDITIONAL' and
            digest['historical_outcomes_known_before_amendment'] is True, 'Dataset digest/disclosure differs')
    seen = set()
    for asset in digest['assets']:
        rel = asset['relative_path']; p = PurePosixPath(rel)
        require(rel not in seen and p.as_posix() == rel and not p.is_absolute() and
                '..' not in p.parts and '\\' not in rel and ':' not in rel, 'Unsafe/duplicate asset')
        seen.add(rel); path = dataset.joinpath(*p.parts)
        path.resolve().relative_to(dataset)
        require(not any(v.is_symlink() for v in [path, *path.parents] if v != dataset.parent),
                'Symlink in dataset asset')
        require(path.stat().st_size == asset['size_bytes'] and file_hash(path) == asset['sha256'],
                'Export asset size/hash mismatch')
    require(sum(a['size_bytes'] for a in digest['assets']) <= c['max_export_array_bytes'],
            'Exported assets exceed the frozen capacity')
    required = {'EPISODES.json', 'ATTEMPT_MANIFEST.json', 'SELECTION_24_96.json',
                'BASE24_STATS.json', 'DATA_QUALITY_REPORT.json'}
    require(required <= seen, 'Required dataset metadata outside digest')
    require(read(dataset/'ATTEMPT_MANIFEST.json') == dict(registered=160, units=result['units']),
            'Dataset and terminal attempts disagree')
    audits = {}
    for r in result['units']:
        check_time()
        if r['status'] not in {'QUALIFIED', 'LABEL_FAIL', 'RESOURCE_CENSORED'}:
            continue
        path = durable/'audits'/(str(r['root'])+'.json')
        commit = read(path.with_suffix('.COMMITTED.json'))
        original_dir = Path(c['old_durable']) if r['stratum'] == 'historical' else durable
        raw_commit = read(original_dir/(f"root_{r['root']}.COMMITTED.json"))
        require(file_hash(path) == commit['sha256'] and
                commit['archive_sha256'] == raw_commit['sha256'] and
                dict(raw_commit['row'], stratum=r['stratum']) == r and
                commit['auditor_sha256'] == c['source_sha256'][
                    'research/pusht_pool_a160_20261021_v1/admission_audit.py'],
                'Audit commit/source binding differs')
        audits[str(r['root'])] = read(path)
    compatibility = durable/'SOURCE_COMPATIBILITY.json'
    receipt = read(durable/'SOURCE_COMPATIBILITY.COMMITTED.json')
    require(file_hash(compatibility) == receipt['sha256'] and
            receipt['fixture_sha256'] == c['compatibility']['fixture_sha256'],
            'Compatibility commit/fixture binding differs')
    selected = read(dataset/'SELECTION_24_96.json')
    episodes = read(dataset/'EPISODES.json')
    stats = read(dataset/'BASE24_STATS.json')
    verdict = validate_metadata(c, result, owner, exited, read(reconciliation_path),
        read(durable/'OLD_RAW_ADMISSION.json'), read(compatibility), audits, selected,
        read(dataset/'DATA_QUALITY_REPORT.json'), episodes, stats['fit_roots'])
    # This does not replace a later real ACT input/preprocessing/optimizer qualification.
    import numpy as np
    qparts, aparts = [], []
    for e in episodes:
        check_time()
        refs = [*e['arrays'].values(), e['timestamps'], f"episodes/{e['root']}/SOURCE_RECEIPT.json"]
        require(set(refs) <= seen, 'Episode arrays/provenance outside content whitelist')
        source = read(dataset/f"episodes/{e['root']}/SOURCE_RECEIPT.json")
        require(source['raw_audit'] == audits[str(e['root'])] and
                source['row'] == next(r for r in result['units'] if r['root'] == e['root']) and
                source['original_archive']['sha256'] == read(durable/'audits'/(
                    str(e['root'])+'.COMMITTED.json'))['archive_sha256'] and
                source['pool_contract'] == c['contract_id'], 'Export source receipt differs')
        arrays = {k: np.load(dataset/v, mmap_mode='r', allow_pickle=False) for k, v in e['arrays'].items()}
        n = e['steps']; q, a = arrays['joint_state'], arrays['action_xy']
        require(q.shape == (n+1, 5) and a.shape == (n, 2) and n > 0 and
                np.isfinite(q).all() and np.isfinite(a).all(), 'N+1/N finite state-action alignment differs')
        for camera in ('cam_top', 'cam_side'):
            require(arrays[camera].dtype == np.uint8 and arrays[camera].shape == (n+1,224,224,3),
                    'Actual raw RGB observations differ')
        times = np.load(dataset/e['timestamps'], mmap_mode='r', allow_pickle=False)
        require(times.shape == (n+1,) and np.isfinite(times).all(), 'N+1 finite timestamps differ')
        if e['root'] in selected['small_roots']:
            qparts.append(q[:-1].astype(np.float64)); aparts.append(a.astype(np.float64))
    for key, parts in (('state', qparts), ('action', aparts)):
        v = np.concatenate(parts); saved = stats['stats'][key]
        require(saved['count'] == len(v) and np.allclose(v.mean(0), saved['mean'], rtol=0, atol=1e-12) and
                np.allclose(np.maximum(v.std(0),1e-6), saved['std'], rtol=0, atol=1e-12),
                'Base24 unpadded executed-row statistics differ')
    require(stats['stats']['images']['mean'] == [.485,.456,.406] and
            stats['stats']['images']['std'] == [.229,.224,.225], 'Fixed ImageNet statistics differ')
    verdict.update(status='POOL_ARRAYS_AND_STATS_VERIFIED_NOT_GPU_QUALIFIED',
        dataset_digest_sha256=file_hash(dataset/'DATASET_DIGEST.json'), verified_assets=len(seen),
        persistence_tier='READ_OF_SUPPLIED_FILES_ONLY_NOT_PROVIDER_OR_FRESH_VM_PROOF')
    return verdict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('durable', 'contract', 'reconciliation', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--max-seconds', type=float, required=True)
    a = p.parse_args()
    require(not a.output.exists(), 'Do not overwrite an earlier admission result')
    verdict = verify_files(a.durable, a.contract, a.reconciliation, a.max_seconds)
    write(a.output, verdict)
    print(json.dumps(verdict))


if __name__ == '__main__':
    main()
