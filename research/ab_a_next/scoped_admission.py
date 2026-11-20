"""Technical candidate exclusion check for the separate, scoped A2."""

import copy

try:
    from . import prospective_admission as original
    from .reset_configuration_cpu import same_configuration
except ImportError:
    import prospective_admission as original
    from reset_configuration_cpu import same_configuration


SCOPE_ID = 'AB11.12-A2-SCOPED-001'
CATALOG_SHA256 = '5d3ad654a76520356530201ec23a43c7fbc3cc505a905fb03d00c54ac76028a3'
CAPTURE_RUN = 'ab_a_next_capture_20261115_002'
CAPTURE_ARCHIVE_SHA256 = '1ec63db3b1d4248e240df3f31745302a8fc526460368e1c1992351712abe55af'
EXTRACTION_RUN = 'ab_a_next_a2_capture_projection_20261116_001'
CONFIGURATIONS_NAME = 'CONDITIONAL_CONFIGURATIONS.json'
RECONSTRUCTION_KIND = 'CONDITIONAL_CAPTURE_CONFIGURATIONS'
RECONSTRUCTION_ROLE = 'CONDITIONAL_PINNED_RECONSTRUCTION_VETO_ONLY'
ACT_UNKNOWN_IDS = ('2036103200/home/24_7101', '2036103204/home/24_7101')


def _reconstruction_rows(reconstruction, sources, trusted, reconstruction_pin, capture_source):
    payload = original._bound(reconstruction, RECONSTRUCTION_KIND, sources, trusted)
    evidence = reconstruction['evidence']
    source = sources[evidence['source_id']]
    original.require(
        set(reconstruction_pin) == {'name', 'bytes', 'sha256'}
        and reconstruction_pin['name'] == CONFIGURATIONS_NAME
        and evidence['selector'] == '$'
        and source['bytes'] == reconstruction_pin['bytes']
        and source['sha256'] == reconstruction_pin['sha256'],
        'Reconstruction source pin differs from the verified extraction member',
    )
    original.require(
        payload.get('schema') == 'ab-a-next-capture-conditional-configurations-v1'
        and payload.get('scope_id') == SCOPE_ID and payload.get('run_id') == EXTRACTION_RUN
        and payload.get('context') == original.CONTEXT and payload.get('role') == RECONSTRUCTION_ROLE
        and payload.get('historical_physical_states_admitted') is False
        and payload.get('physical_exclusions_admitted') is False
        and payload.get('original_native_state') == 'UNKNOWN'
        and payload.get('preserved_UNKNOWN_ids') == list(ACT_UNKNOWN_IDS),
        'Scoped conditional reconstruction identity differs',
    )
    archive = capture_source['archive']
    compute = capture_source['compute']
    original.require(
        capture_source['run_id'] == CAPTURE_RUN and capture_source['context'] == original.CONTEXT
        and compute['kernel_id'] == 145145744 and compute['version'] == 18
        and compute['provider_status'] == 'COMPLETE' and archive['sha256'] == CAPTURE_ARCHIVE_SHA256,
        'Exact v18 capture source required',
    )
    members = {item['name']: item for item in archive['files']}
    ordered = capture_source['ordered_rows']
    rows = payload['rows']
    original.require(
        len(members) == len(archive['files']) and isinstance(rows, list) and len(rows) == len(ordered) == 50
        and len({item['member'] for item in ordered}) == len({item['reset_seed'] for item in ordered}) == 50,
        'Exact fifty distinct ordered v18 reconstruction rows required',
    )
    for index, (row, expected) in enumerate(zip(rows, ordered)):
        member = members[expected['member']]
        source_pin = dict(run_id=CAPTURE_RUN, archive_sha256=CAPTURE_ARCHIVE_SHA256,
                          member=member['name'], member_sha256=member['sha256'], member_bytes=member['bytes'])
        original.require(
            type(row['order']) is int and row['order'] == index and row['role'] == RECONSTRUCTION_ROLE
            and expected['cohort'] == ('G03' if index < 25 else 'G04')
            and type(row['reset_seed']) is int and row['reset_seed'] == expected['reset_seed']
            and row['cohort'] == expected['cohort'] and row['observation_id'] == expected['observation_id']
            and row['source_pin'] == source_pin and row['original_native_state'] == 'UNKNOWN',
            'Reconstruction row differs from the original v18 manifest order or member pin',
        )
        original._configuration(row['configuration'])
    return rows


def evaluate_candidate(catalog, candidate, reconstruction, source_manifest, trusted_evidence, *,
                       reconstruction_pin, capture_source):
    """Compare one bound native reset to the accepted scoped evidence.

    The caller verifies cloud archive/member bytes and derives the trusted
    evidence index from those bytes. Pass the extraction member pin from its
    accepted receipt and the v18 inventory from the independently frozen
    source. The original evaluator is used only in its draft mode.
    """
    original.require(catalog.get('catalog_sha256') == CATALOG_SHA256, 'Exact accepted legacy catalog required')
    trusted_evidence = list(trusted_evidence)
    sources, trusted = original._sources(source_manifest, trusted_evidence)
    rows = _reconstruction_rows(reconstruction, sources, trusted, reconstruction_pin, capture_source)
    legacy = original.evaluate_candidate(catalog, candidate, source_manifest, trusted_evidence)
    row = candidate['record']
    fields = row['native_fields']
    original.require(fields['wrapper_step'] == 0 and fields['time'] == 76.026,
                     'Scoped candidate must be an actual initial native reset')
    result = dict(scope_id=SCOPE_ID, admitted=False, candidate_id=row['id'], reset_seed=row['reset_seed'],
                  catalog_sha256=catalog['catalog_sha256'], reconstruction_sha256=reconstruction_pin['sha256'],
                  unresolved_registered_exposures=copy.deepcopy(catalog['coverage']['unresolved']),
                  global_limitations=copy.deepcopy(catalog['coverage']['global_limitations']),
                  capture_original_native_state='UNKNOWN', captured_historical_rows=len(rows),
                  preserved_UNKNOWN_ids=list(ACT_UNKNOWN_IDS), legacy_precheck_status=legacy['status'],
                  direct_native_collisions=[], conservative_projection_collisions=[], conditional_reconstruction_collisions=[])
    if row['id'] in ACT_UNKNOWN_IDS:
        return dict(result, status='REJECTED_ACT_UNKNOWN_ID')
    if legacy['status'] in ('REJECTED_NUMERIC_RESERVATION', 'PENDING_UNKNOWN_CONTEXT'):
        return dict(result, status=legacy['status'])
    original.require(legacy['status'] in ('REJECTED_GEOMETRY_COLLISION', 'PENDING_DECLARED_SCOPE_COVERAGE',
                                          'DRAFT_PRECHECK_CLEAR_NOT_ADMITTED'),
                     'Unexpected result from the legacy exclusion precheck')
    for collision in legacy.get('collisions', ()):
        key = 'direct_native_collisions' if collision['role'] == 'actual' else 'conservative_projection_collisions'
        result[key].append(collision)
    result['conditional_reconstruction_collisions'] = [
        {key: copy.deepcopy(reference[key]) for key in ('role', 'reset_seed', 'cohort', 'observation_id', 'source_pin')}
        for reference in rows if same_configuration(fields, reference['configuration'])
    ]
    collisions = any(result[key] for key in ('direct_native_collisions', 'conservative_projection_collisions',
                                             'conditional_reconstruction_collisions'))
    status = 'REJECTED_GEOMETRY_COLLISION' if collisions else 'SCOPED_TECHNICAL_PRECHECK_CLEAR_NOT_ADMITTED'
    return dict(result, status=status)
