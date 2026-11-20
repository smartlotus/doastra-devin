"""Extend the accepted exclusion catalog with the accepted ACT/B pose witness."""
import copy
import hashlib
import json
import lzma
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def sha(body):
    return hashlib.sha256(body).hexdigest()


def raw(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def require(value, message):
    if not value:
        raise ValueError(message)


def select_home_rows(table, summary, home_target):
    import numpy as np
    from prospective_admission import _configuration
    from reset_configuration_cpu import TOLERANCES
    require(table['role'] == 'SOURCE_SUPPORTED_PROJECTIONS_NOT_EXECUTED_EPISODES'
            and summary['status'] == 'ACT_B_HISTORICAL_POSE_ASSIGNMENT_PASS'
            and summary['numpy_version'] == '2.2.6'
            and all(summary[key] == 0 for key in ('native_calls', 'policy_queries', 'model_loads', 'optimizer_updates', 'new_Y_labels')),
            'Accepted pose-assignment witness required')
    indexed = {}
    for row in table['rows']:
        key = (row['pool'], row['reset_seed'], row['condition'])
        require(key not in indexed and type(row['reset_seed']) is int, 'Duplicate or malformed historical pose key')
        indexed[key] = _configuration(row['configuration'])
    expected = {('ACT', seed, condition) for seed in range(2036103200, 2036103248)
                for condition in ('home', 'target_x_p030')}
    expected.update(('B6', seed, 'home') for seed in range(955113001, 955113007))
    require(set(indexed) == expected, 'All 102 original historical configurations required')
    homes = []
    for pool, seed, condition in sorted(indexed):
        value = indexed[(pool, seed, condition)]
        if condition == 'home':
            require(np.max(np.abs(value['target_body_position'] - home_target)) <= 1e-12,
                    'Historical home target differs from the qualified A target')
            homes.append(dict(pool_id='ACT_REGISTERED_HOME' if pool == 'ACT' else 'B_NATIVE_CALIBRATION_HOME',
                              reset_seed=seed, configuration={key: values.tolist() for key, values in value.items()}))
        else:
            home = indexed[(pool, seed, 'home')]
            require(np.max(np.abs(value['qpos'] - home['qpos'])) <= 1e-12
                    and np.max(np.abs(value['target_body_position'] - home_target - np.array([.03, 0., 0.]))) <= 1e-12
                    and np.max(np.abs(value['target_body_position'] - home_target)) > TOLERANCES['target_position_m'],
                    'Registered ACT shifted target is not separated from A home')
    return homes


def worker(site, work, pins):
    sys.path.insert(0, str(site))
    import numpy as np
    require(np.__version__ == '2.2.6' and Path(np.__file__).resolve().is_relative_to(site.resolve()),
            'Pinned NumPy runtime required')
    sys.path.insert(0, str(work))
    import prospective_admission as admission
    import frozen_rng_cpu as frozen

    def parent(key):
        pin = pins[key]
        path = frozen.exact_file(pin['file']['name'], pin['file'], pin['run_id'])
        body = path.read_bytes()
        return body, dict(id=key.upper(), path=pin['source'] + '/' + pin['file']['name'],
                          bytes=len(body), sha256=sha(body))

    packed, catalog_pin = parent('catalog_parent')
    decoder = lzma.LZMADecompressor()
    body = decoder.decompress(packed, max_length=16 * 1024 * 1024 + 1)
    require(len(body) <= 16 * 1024 * 1024 and decoder.eof and not decoder.unused_data, 'Parent catalog expansion bound')
    previous = json.loads(body)
    old = previous['catalog']
    admission.validate_catalog(old)
    native_body, native_pin = parent('native_parent')
    actual = json.loads(native_body)['rows']
    require(len(actual) == 104 and native_pin['sha256'] == previous['actual_source_sha256'], 'Original native reference source differs')
    original_pin, = [row for row in old['source_manifest'] if row['id'] == 'NATIVE_REFERENCE']
    require(original_pin['bytes'] == len(native_body) and original_pin['sha256'] == native_pin['sha256'],
            'Original catalog native reference binding differs')
    table_body, table_pin = parent('pose_parent')
    summary_body, summary_pin = parent('pose_summary_parent')
    table, summary = json.loads(table_body), json.loads(summary_body)
    require(summary['full_table'] == pins['pose_parent']['file']
            and summary['unknown_units'] == pins['unknown_units'], 'Accepted pose table or UNKNOWN binding differs')
    home_target = np.asarray(old['actual'][0]['configuration']['target_body_position'])
    require(all(np.max(np.abs(np.asarray(row['configuration']['target_body_position']) - home_target)) <= 1e-12
                for row in old['actual']), 'Parent home reference targets differ')
    homes = select_home_rows(table, summary, home_target)
    sources = copy.deepcopy(old['source_manifest'])
    sources.extend([catalog_pin, table_pin, summary_pin])
    ids = {row['id'] for row in sources}
    require(len(ids) == len(sources), 'Parent/extension source identifiers overlap')
    trusted = [copy.deepcopy(row) for row in previous['trusted_evidence']
               if row['source_id'] in ids and row['source_id'] != 'DERIVED_INPUTS']
    derived = copy.deepcopy(previous['derived_inputs'])
    original_virtual_count = len(derived['virtual'])
    require(original_virtual_count == 4669, 'Original potential-pool row count differs')
    for row in homes:
        row.update(context=admission.CONTEXT,
                   provenance=dict(source_ids=[table_pin['id'], summary_pin['id']],
                                   method='Accepted historical source-supported home pose projection'))
        derived['virtual'].append(row)
    resolved = ('ACT_48_GENERATOR_CONTEXT', 'B_NATIVE_LOADER_AND_CONDITION_APPLICATION')
    require(set(resolved) <= {row['scope'] for row in derived['coverage']['unresolved']}, 'Original ACT/B unresolved scope differs')
    derived['resolutions'].extend([
        dict(scope=resolved[0], context=admission.CONTEXT, source_ids=[table_pin['id'], summary_pin['id']],
             method='All 48 ACT home projections included; all 48 registered shifted targets separated from the qualified A home target'),
        dict(scope=resolved[1], context=admission.CONTEXT, source_ids=[table_pin['id'], summary_pin['id']],
             method='All six B home projections included from the frozen caller and dependency witness'),
    ])
    for index, row in enumerate(homes):
        candidate = copy.deepcopy(derived['checks'][0]['record'])
        candidate.update(id='VALIDATION_ONLY_HISTORICAL_ALIAS_' + str(index), reset_seed=4000000100 + index)
        candidate['native_fields'].update(row['configuration'])
        candidate['native_vector_sha256'] = admission.field_hash(admission._native_fields(candidate['native_fields']), admission.FIELDS)
        derived['checks'].append(dict(label='historical_geometry_alias_' + str(index), record=candidate,
                                     expected='REJECTED_GEOMETRY_COLLISION', expected_historical_seed=row['reset_seed']))

    def bind(record, kind, selector):
        evidence = dict(source_id='DERIVED_INPUTS', selector=selector)
        trusted.append(dict(**evidence, kind=kind, record_sha256=admission.canonical_sha256(record)))
        return dict(record=record, evidence=evidence)

    resolutions = [bind(row, 'CONTEXT_COVERAGE', '$.resolutions[' + str(index) + ']')
                   for index, row in enumerate(derived['resolutions'])]
    coverage = dict(derived['coverage'], resolutions=resolutions,
                    unresolved=[row for row in derived['coverage']['unresolved'] if row['scope'] not in resolved])
    derived['coverage'] = coverage
    virtual = [bind(row, 'SOURCE_SUPPORTED_PROJECTION', '$.virtual[' + str(index) + ']')
               for index, row in enumerate(derived['virtual'])]
    coverage_envelope = bind(coverage, 'DECLARED_SCOPE', '$.coverage')
    reservation = bind(derived['reservation'], 'NUMERIC_RESET_RESERVATIONS', '$.reservation')
    candidates = [bind(row['record'], 'ACTUAL_NATIVE_CANDIDATE', '$.checks[' + str(index) + '].record')
                  for index, row in enumerate(derived['checks'])]
    derived_body = raw(derived)
    source, = [row for row in sources if row['id'] == 'DERIVED_INPUTS']
    source.update(bytes=len(derived_body), sha256=sha(derived_body))
    references = [dict(record=row, evidence=dict(source_id='NATIVE_REFERENCE', selector='$.rows[' + str(index) + ']'))
                  for index, row in enumerate(actual)]
    catalog = admission.build_catalog(references, reservation, admission.CONTEXT, sources, trusted, coverage_envelope, virtual)
    require(catalog['actual'] == old['actual'] and catalog['alias_differences'] == old['alias_differences']
            and catalog['seed_ranges'] == old['seed_ranges']
            and catalog['virtual'][:original_virtual_count] == old['virtual'], 'Original catalog records changed')
    catalog_body = raw(catalog)
    evaluation_sources = sources + [dict(id='CURRENT_CATALOG', path='ADMISSION_CATALOG.xz::catalog',
                                         bytes=len(catalog_body), sha256=sha(catalog_body))]
    trusted.append(dict(source_id='CURRENT_CATALOG', selector='$', kind='EXCLUSION_CATALOG',
                        record_sha256=admission.canonical_sha256(catalog)))
    checks = []
    for check, candidate in zip(derived['checks'], candidates):
        stage = 'FINAL' if check['label'] == 'unresolved_scope_blocks_final' else 'DRAFT'
        decision = admission.evaluate_candidate(catalog, candidate, evaluation_sources, trusted, stage=stage)
        require(decision['status'] == check['expected'] and decision['admitted'] is False, 'Historical admission validation differs')
        if 'expected_historical_seed' in check:
            require(any(row['reset_seed'] == check['expected_historical_seed'] for row in decision['collisions']),
                    'New historical pose missing from collision evidence')
        checks.append(dict(label=check['label'], status=decision['status'], admitted=False))
    full = dict(schema='ab-a-next-cloud-exclusion-extension-v1', catalog=catalog, derived_inputs=derived,
                trusted_evidence=trusted, evaluation_sources=evaluation_sources,
                actual_source_sha256=previous['actual_source_sha256'], parent_catalog_file=pins['catalog_parent']['file'],
                projection_file=pins['pose_parent']['file'], unknown_units=pins['unknown_units'], automatic_replay=False)
    packed = lzma.compress(raw(full))
    require(len(packed) <= 512 * 1024, 'Extended catalog compressed size exceeds frozen bound')
    (work / 'ADMISSION_CATALOG.xz').write_bytes(packed)
    (work / 'ADMISSION_CHECKS.json').write_bytes(raw(dict(validation_only=True, rows=checks)))
    return dict(status='EXCLUSION_CATALOG_ACT_B_RESOLVED_OTHER_CONTEXTS_PENDING', actual_native_references=104,
                numeric_seed_reservations=9038, retained_prior_virtual_rows=original_virtual_count,
                new_home_pose_rows=len(homes), shifted_target_rows_accounted_by_separation=48,
                potential_pose_rows=len(catalog['virtual']), original_native_digest_differences=len(catalog['alias_differences']),
                validation_only_checks=len(checks), all_validation_decisions_pass=True,
                declared_scope_blockers=coverage['unresolved'], global_limitations=coverage['global_limitations'],
                preserved_UNKNOWN_ids=pins['unknown_units'], cloud_catalog=dict(bytes=len(packed), sha256=sha(packed)),
                catalog_sha256=catalog['catalog_sha256'], inputs_pinned=False, new_roots_selected=False,
                native_calls=0, model_loads=0, policy_queries=0, optimizer_updates=0, new_Y_labels=0, automatic_replay=False)


def run(work, pins, deadline):
    import frozen_rng_cpu as frozen
    require(Path.cwd().resolve() == Path('/kaggle/working'), 'Cloud working directory required')
    manifest = frozen.exact_file('manifest.json', pins['training_manifest'])
    asset, = [row for row in json.loads(manifest.read_bytes())['assets'] if row['relative_path'] == pins['numpy_asset']['path']]
    body = (manifest.parent / asset['relative_path']).read_bytes()
    require(sha(body) == asset['sha256'] == pins['numpy_asset']['sha256']
            and len(body) == asset['size_bytes'] == pins['numpy_asset']['bytes'], 'Original NumPy wheel differs')
    with tempfile.TemporaryDirectory(prefix='catalog-extend-numpy-') as directory:
        site = Path(directory) / 'site'
        site.mkdir()
        frozen.unpack_numpy(body, site)
        result = subprocess.run([sys.executable, '-I', '-B', str(work / 'catalog_extend_cpu.py'),
                                 '--worker', str(site), str(work)], capture_output=True,
                                timeout=max(1, min(180, deadline - time.monotonic())))
        require(result.returncode == 0, 'Isolated catalog extension failed: ' + result.stderr.decode(errors='replace')[-500:])
    return json.loads((work / 'ADMISSION_AUDIT.json').read_bytes())


if __name__ == '__main__':
    require(sys.argv[1] == '--worker', 'Explicit isolated worker entry required')
    site, work = map(Path, sys.argv[2:])
    result = worker(site, work, json.loads((work / 'INPUTS.json').read_bytes()))
    (work / 'ADMISSION_AUDIT.json').write_bytes(raw(result))
