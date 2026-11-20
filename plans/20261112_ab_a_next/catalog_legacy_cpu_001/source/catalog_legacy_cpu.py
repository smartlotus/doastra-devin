"""Cloud-only conservative legacy projections, preserving unresolved history."""
import base64
import copy
import hashlib
import json
import lzma
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(body):
    return hashlib.sha256(body).hexdigest()


def raw(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def unpack(body):
    decoder = lzma.LZMADecompressor()
    output = decoder.decompress(body, max_length=24*1024*1024+1)
    require(len(output) <= 24*1024*1024 and decoder.eof and not decoder.unused_data, 'Bounded catalog/capsule required')
    return json.loads(output)


def worker(site, work, pins):
    sys.path.insert(0, str(site))
    import numpy as np
    require(np.__version__ == '2.2.6' and Path(np.__file__).resolve().is_relative_to(site.resolve()), 'Pinned NumPy required')
    sys.path.insert(0, str(work))
    import frozen_rng_cpu as frozen
    import prospective_admission as admission
    from reset_configuration_cpu import projection, TOLERANCES

    def parent(key):
        pin = pins[key]
        path = frozen.exact_file(pin['file']['name'], pin['file'], pin['run_id'])
        body = path.read_bytes()
        return body, dict(id='LEGACY_'+key.upper(), path=pin['source']+'/'+pin['file']['name'], bytes=len(body), sha256=sha(body))

    body, parent_pin = parent('catalog_parent')
    previous = unpack(body)
    old = previous['catalog']
    admission.validate_catalog(old)
    require(len(old['virtual']) == 4723, 'Exact accepted ACT/B extension required')
    native, native_pin = parent('native_parent')
    actual = json.loads(native)['rows']
    require(len(actual) == 104 and sha(native) == previous['actual_source_sha256'], 'Original104 native reference differs')
    witness, witness_pin = parent('rng_parent')
    xml = json.loads(witness)['scene_xml']
    require(sha(xml.encode()) == admission.CONTEXT['scene_sha256'], 'Accepted original scene differs')
    capsule = (work/'LEGACY_SOURCES.xz').read_bytes()
    require(sha(capsule) == pins['source_sha256']['LEGACY_SOURCES.xz'], 'Legacy capsule differs')
    encoded = unpack(capsule)
    require(set(encoded) == {row['name'] for row in pins['scope_members']}, 'Legacy source membership differs')
    files = {}
    for pin in pins['scope_members']:
        body = base64.b64decode(encoded[pin['name']], validate=True)
        require(len(body) == pin['bytes'] and sha(body) == pin['sha256'], 'Legacy source bytes differ')
        files[pin['name']] = body
    scope = json.loads(files['LEGACY_SCOPE.json'])
    require(scope['context'] == admission.CONTEXT and scope['numeric_seed_count'] == 9420
            and scope['new_numeric_seed_count'] == 382, 'Bounded conservative scope differs')
    require(sum(b-a+1 for a, b in scope['numeric_seed_ranges']) == 9420, 'Legacy numeric count differs')
    old_seeds = {seed for a, b in old['seed_ranges'] for seed in range(a, b+1)}
    seeds = {seed for a, b in scope['numeric_seed_ranges'] for seed in range(a, b+1)}
    require(len(old_seeds) == 9038 and old_seeds <= seeds and len(seeds-old_seeds) == 382, 'Historical reservations were removed or expanded differently')
    sources = copy.deepcopy(old['source_manifest'])
    source_ids = {row['id'] for row in sources}
    for pin in (parent_pin, witness_pin):
        require(pin['id'] not in source_ids, 'Legacy source ID overlaps prior catalog')
        sources.append(pin)
        source_ids.add(pin['id'])
    for name, body in files.items():
        identifier = 'LEGACY::'+name
        require(identifier not in source_ids, 'Duplicate legacy source')
        sources.append(dict(id=identifier, path=name, bytes=len(body), sha256=sha(body)))
        source_ids.add(identifier)
    trusted = [copy.deepcopy(row) for row in previous['trusted_evidence']
               if row['source_id'] in source_ids and row['source_id'] != 'DERIVED_INPUTS']
    derived = copy.deepcopy(previous['derived_inputs'])
    derived['reservation']['seed_ranges'] = scope['numeric_seed_ranges']
    home_target = np.asarray(old['actual'][0]['configuration']['target_body_position'])
    for condition in scope['shifted_conditions']:
        require(condition['kind'] == 'joint' and len(condition['delta']) == 2
                and max(abs(value) for value in condition['delta']) == .02
                and max(abs(value) for value in condition['delta']) > TOLERANCES['target_position_m'],
                'Registered old shifted target must be separated from A home')
    added = []
    for pool in scope['pools']:
        require(pool['condition'] == 'home' and pool['projection_role'] == 'SOURCE_SUPPORTED_CONSERVATIVE_VIRTUAL'
                and all(key in files for key in pool['source_ids']), 'Source-supported conservative home pool required')
        for seed in range(pool['low'], pool['high']+1):
            require(seed in seeds, 'Virtual legacy seed is not reserved')
            value = projection(seed, xml)
            require(np.max(np.abs(value['target_body_position']-home_target)) <= 1e-12, 'Legacy home target differs')
            added.append(dict(pool_id='LEGACY_CONSERVATIVE_'+pool['label'], reset_seed=seed,
                configuration={key: values.tolist() for key, values in value.items()}, context=admission.CONTEXT,
                provenance=dict(source_ids=['LEGACY::'+key for key in pool['source_ids']]+[witness_pin['id']],
                    method='Source-supported conservative virtual exclusion; original early execution context not fully restored')))
    require(len(added) == 2007, 'All seven bounded legacy home pools required')
    derived['virtual'].extend(added)
    limitation = 'Early original caller/runtime identities are not fully restored; conservative Oct13 source-supported projections do not prove original native execution context'
    derived['coverage']['global_limitations'] = list(dict.fromkeys(derived['coverage']['global_limitations']+[limitation]))
    for item in derived['coverage']['unresolved']:
        if item['scope'] in ('DEFAULT_DEVELOPMENT_CALLER_CONTEXT', 'OLDER_REGISTERED_RESET_CONTEXTS'):
            item['reason'] = 'Conservative source-supported virtual exclusions added; exact original early caller/runtime identity remains unverified'
    for index in (0, 200, 803, 804, 1004, 1005, 1505, 1506, 2006):
        row = added[index]
        candidate = copy.deepcopy(derived['checks'][0]['record'])
        candidate.update(id='VALIDATION_ONLY_LEGACY_ALIAS_'+str(index), reset_seed=4000001000+index)
        candidate['native_fields'].update(row['configuration'])
        candidate['native_vector_sha256'] = admission.field_hash(admission._native_fields(candidate['native_fields']), admission.FIELDS)
        derived['checks'].append(dict(label='legacy_geometry_alias_'+str(index), record=candidate,
            expected='REJECTED_GEOMETRY_COLLISION', expected_historical_seed=row['reset_seed']))

    def bind(record, kind, selector):
        evidence = dict(source_id='DERIVED_INPUTS', selector=selector)
        trusted.append(dict(**evidence, kind=kind, record_sha256=admission.canonical_sha256(record)))
        return dict(record=record, evidence=evidence)

    resolutions = [bind(row, 'CONTEXT_COVERAGE', '$.resolutions['+str(i)+']') for i, row in enumerate(derived['resolutions'])]
    derived['coverage']['resolutions'] = resolutions
    coverage = bind(derived['coverage'], 'DECLARED_SCOPE', '$.coverage')
    reservation = bind(derived['reservation'], 'NUMERIC_RESET_RESERVATIONS', '$.reservation')
    virtual = [bind(row, 'SOURCE_SUPPORTED_PROJECTION', '$.virtual['+str(i)+']') for i, row in enumerate(derived['virtual'])]
    candidates = [bind(row['record'], 'ACTUAL_NATIVE_CANDIDATE', '$.checks['+str(i)+'].record') for i, row in enumerate(derived['checks'])]
    derived_body = raw(derived)
    derived_source, = [row for row in sources if row['id'] == 'DERIVED_INPUTS']
    derived_source.update(bytes=len(derived_body), sha256=sha(derived_body))
    references = [dict(record=row, evidence=dict(source_id='NATIVE_REFERENCE', selector='$.rows['+str(i)+']')) for i, row in enumerate(actual)]
    catalog = admission.build_catalog(references, reservation, admission.CONTEXT, sources, trusted, coverage, virtual)
    require(catalog['actual'] == old['actual'] and catalog['alias_differences'] == old['alias_differences']
            and catalog['virtual'][:4723] == old['virtual'], 'Original actual/projection catalog changed')
    body = raw(catalog)
    evaluation_sources = sources+[dict(id='CURRENT_CATALOG', path='ADMISSION_CATALOG.xz::catalog', bytes=len(body), sha256=sha(body))]
    trusted.append(dict(source_id='CURRENT_CATALOG', selector='$', kind='EXCLUSION_CATALOG', record_sha256=admission.canonical_sha256(catalog)))
    results = []
    for check, candidate in zip(derived['checks'], candidates):
        decision = admission.evaluate_candidate(catalog, candidate, evaluation_sources, trusted,
            stage='FINAL' if check['label'] == 'unresolved_scope_blocks_final' else 'DRAFT')
        require(decision['status'] == check['expected'] and decision['admitted'] is False, 'Legacy validation decision differs')
        if 'expected_historical_seed' in check:
            require(any(row['reset_seed'] == check['expected_historical_seed'] for row in decision['collisions']), 'Historical alias not retained')
        results.append(dict(label=check['label'], status=decision['status'], admitted=False))
    full = dict(schema='ab-a-next-conservative-legacy-exclusions-v1', catalog=catalog, derived_inputs=derived,
        trusted_evidence=trusted, evaluation_sources=evaluation_sources, actual_source_sha256=previous['actual_source_sha256'],
        parent_catalog_file=pins['catalog_parent']['file'], unknown_units=pins['unknown_units'], automatic_replay=False)
    packed = lzma.compress(raw(full))
    require(len(packed) <= 1024*1024, 'Frozen one-MiB compressed catalog bound exceeded')
    (work/'ADMISSION_CATALOG.xz').write_bytes(packed)
    (work/'ADMISSION_CHECKS.json').write_bytes(raw(dict(validation_only=True, rows=results)))
    return dict(status='CONSERVATIVE_LEGACY_EXCLUSIONS_ADDED_ORIGINAL_CONTEXTS_PENDING',
        actual_native_references=104, retained_prior_virtual_rows=4723, added_conservative_virtual_rows=len(added),
        potential_pose_rows=len(catalog['virtual']), numeric_seed_reservations=9420, newly_reserved_numeric_seeds=382,
        validation_only_checks=len(results), all_validation_decisions_pass=True,
        declared_scope_blockers=derived['coverage']['unresolved'], global_limitations=derived['coverage']['global_limitations'],
        cloud_catalog=dict(bytes=len(packed), sha256=sha(packed)), catalog_sha256=catalog['catalog_sha256'],
        preserved_UNKNOWN_ids=pins['unknown_units'], original_actual_execution_identity_recovered=False,
        formal_inputs_pinned=False, new_roots_selected=False, native_calls=0, model_loads=0, policy_queries=0,
        optimizer_updates=0, new_Y_labels=0, automatic_replay=False)


def run(work, pins, deadline):
    import frozen_rng_cpu as frozen
    require(Path.cwd().resolve() == Path('/kaggle/working'), 'Cloud working directory required')
    manifest = frozen.exact_file('manifest.json', pins['training_manifest'])
    asset, = [row for row in json.loads(manifest.read_bytes())['assets'] if row['relative_path'] == pins['numpy_asset']['path']]
    body = (manifest.parent/asset['relative_path']).read_bytes()
    require(sha(body) == asset['sha256'] == pins['numpy_asset']['sha256']
            and len(body) == asset['size_bytes'] == pins['numpy_asset']['bytes'], 'Original NumPy wheel differs')
    with tempfile.TemporaryDirectory(prefix='catalog-legacy-numpy-') as temporary:
        site = Path(temporary)/'site'
        site.mkdir()
        frozen.unpack_numpy(body, site)
        result = subprocess.run([sys.executable, '-I', '-B', str(work/'catalog_legacy_cpu.py'), '--worker', str(site), str(work)],
            capture_output=True, timeout=max(1, min(180, deadline-time.monotonic())))
        require(result.returncode == 0, 'Isolated legacy compiler failed: '+result.stderr.decode(errors='replace')[-500:])
    return json.loads((work/'ADMISSION_AUDIT.json').read_bytes())


if __name__ == '__main__':
    require(sys.argv[1] == '--worker', 'Explicit isolated worker required')
    site, work = map(Path, sys.argv[2:])
    result = worker(site, work, json.loads((work/'INPUTS.json').read_bytes()))
    (work/'ADMISSION_AUDIT.json').write_bytes(raw(result))
