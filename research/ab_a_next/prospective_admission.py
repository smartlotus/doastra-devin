"""Pure, source-bound reset exclusion and prospective admission.

The caller authenticates original bytes and constructs the trusted evidence
index. This module checks those bindings; it does not authenticate providers,
read files, generate resets, select roots, or assert global exposure coverage.
"""
import copy
import hashlib
import json
import math
import re

import numpy as np

try:
    from .reset_configuration_cpu import FIELDS, SHAPES, NO_CLOCK, CONFIG, field_hash, same_configuration, TOLERANCES
except ImportError:
    from reset_configuration_cpu import FIELDS, SHAPES, NO_CLOCK, CONFIG, field_hash, same_configuration, TOLERANCES

CONTEXT = dict(env_sha256='142a110df4dc6f30428bbe696123ead50c1c5cc2f60cfe4a4781dd9bc21a9284',
    scene_sha256='bc51a5c52f53c5544fa700af6bb14244e98c5b7596c8dbd70cba981ae5dda77a',
    library_sha256='23841520ecf60ad648405674a757f260949f7cf6b44deb284398b9851b3f061d',
    numpy_version='2.2.6', mujoco_version='3.3.7', condition='home')
CURRENT_DECLARED_GAPS = ('default_development', 'ACT48_context', 'B6_reset_application', 'older_contexts')
ACTUAL_KEYS = {'reset_seed','group','configuration_matches','per_configuration_field_max_abs_error','time','wrapper_step',
    'reset_info_empty','original_vector_sha256','native_vector_sha256','full_state_digest_equal',
    'full_state_equality_is_descriptive','retained_full_field_differences_available','native_fields'}
CANDIDATE_KEYS = {'id','reset_seed','native_fields','native_vector_sha256','context','provenance'}
FORBIDDEN = {'outcome','outcomes','loss','success','teacher','teacher_action','teacher_actions','truth','future_frames','metrics','Y'}


def require(value, message):
    if not value:
        raise ValueError(message)


def canonical_sha256(value):
    """Canonical JSON binding, distinct from original source-file byte SHA."""
    body = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(body).hexdigest()


def _digest(value):
    require(isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value), 'Invalid SHA256')
    return value


def _seed(value):
    require(type(value) is int and 0 <= value < 2**32, 'Reset seed must be a non-bool uint32 integer')
    return value


def _no_outcomes(value):
    if isinstance(value, dict):
        for key, child in value.items():
            require(isinstance(key, str) and key not in FORBIDDEN and not key.lower().startswith(('outcome', 'teacher', 'loss', 'success')),
                    'Outcome/teacher fields forbidden in admission inputs')
            _no_outcomes(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _no_outcomes(child)


def _sources(source_manifest, trusted_evidence):
    require(isinstance(source_manifest, list) and source_manifest, 'Source metadata is mandatory')
    sources = {}
    for row in source_manifest:
        require(set(row) == {'id','path','bytes','sha256'} and isinstance(row['id'],str) and row['id']
            and row['id'] not in sources and isinstance(row['path'], str) and row['path']
            and type(row['bytes']) is int and row['bytes'] > 0, 'Malformed/duplicate source pin')
        _digest(row['sha256']); sources[row['id']] = copy.deepcopy(row)
    trusted = {}
    for row in trusted_evidence:
        require(set(row) == {'source_id','selector','kind','record_sha256'} and row['source_id'] in sources
            and isinstance(row['selector'],str) and row['selector'].startswith('$') and isinstance(row['kind'],str), 'Invalid trusted evidence entry')
        key = (row['source_id'], row['selector'])
        require(key not in trusted, 'Duplicate trusted evidence selector')
        _digest(row['record_sha256']); trusted[key] = copy.deepcopy(row)
    return sources, trusted


def _bound(envelope, kind, sources, trusted):
    require(isinstance(envelope,dict) and set(envelope) == {'record','evidence'}, 'Record/evidence envelope required')
    evidence = envelope['evidence']
    require(isinstance(evidence,dict) and set(evidence) == {'source_id','selector'}, 'Exact evidence reference required')
    key = (evidence['source_id'],evidence['selector'])
    require(key in trusted and evidence['source_id'] in sources, 'Evidence not in caller-authenticated index')
    pin = trusted[key]
    require(pin['kind'] == kind and canonical_sha256(envelope['record']) == pin['record_sha256'], 'Evidence kind/payload binding differs')
    _no_outcomes(envelope['record'])
    return envelope['record']


def _native_fields(raw):
    require(isinstance(raw,dict) and set(raw) == set(FIELDS), 'Exact ten native fields required')
    values = {}
    for key in FIELDS:
        value = np.asarray(raw[key])
        # JSON empty mocap arrays lose their shape, but the qualified layout is nonempty.
        require(value.shape == SHAPES[key] and value.dtype.kind in 'ifu' and value.dtype.kind != 'b', 'Native field shape/numeric type differs: '+key)
        require(np.isfinite(value).all(), 'Native field is nonfinite: '+key)
        if key == 'wrapper_step':
            require(value.dtype.kind in 'iu' and value.item() >= 0, 'Integer wrapper step required')
            value = value.astype(np.int64)
        else:
            value = value.astype(np.float64)
        values[key] = value
    require(np.linalg.norm(values['qpos'][9:13]) > 0 and np.linalg.norm(values['mocap_quat'][0]) > 0,
            'Zero quaternion invalid')
    return values


def _configuration(raw):
    require(isinstance(raw,dict) and set(raw) == set(CONFIG), 'Exact qpos/target configuration required')
    require(all(np.asarray(raw[key]).dtype.kind in 'ifu' for key in CONFIG), 'Numeric configuration required')
    values = {key:np.asarray(raw[key],dtype=np.float64) for key in CONFIG}
    require(all(values[k].shape == SHAPES[k] and np.isfinite(values[k]).all() for k in CONFIG)
        and np.linalg.norm(values['qpos'][9:13]) > 0, 'Malformed/nonfinite configuration')
    return values


def _coverage(envelope, sources, trusted):
    record = _bound(envelope, 'DECLARED_SCOPE', sources, trusted)
    require(set(record) == {'scope_id','required','resolutions','unresolved','global_limitations'}
        and isinstance(record['scope_id'],str) and record['scope_id'] and isinstance(record['required'],list)
        and record['required'] and len(set(record['required'])) == len(record['required'])
        and all(isinstance(s,str) and s for s in record['required'])
        and isinstance(record['global_limitations'],list) and all(isinstance(s,str) for s in record['global_limitations']), 'Invalid declared scope')
    resolved = set()
    for item in record['resolutions']:
        proof = _bound(item, 'CONTEXT_COVERAGE', sources, trusted)
        require(set(proof) == {'scope','context','source_ids','method'} and proof['scope'] in record['required']
            and proof['scope'] not in resolved and proof['context'] == CONTEXT and proof['source_ids']
            and all(s in sources for s in proof['source_ids']) and isinstance(proof['method'],str) and proof['method'], 'Invalid context coverage proof')
        resolved.add(proof['scope'])
    unresolved = set()
    for item in record['unresolved']:
        require(set(item) == {'scope','reason'} and item['scope'] in record['required'] and item['scope'] not in unresolved
            and isinstance(item['reason'],str) and item['reason'], 'Invalid unresolved scope')
        unresolved.add(item['scope'])
    require(not resolved & unresolved and resolved | unresolved == set(record['required']), 'Declared scope not fully accounted for')
    return record


def build_catalog(actual_records, seed_reservations, context, source_manifest, trusted_evidence, coverage, virtual_records=()):
    """Build a JSON-serializable catalog; actual rows are never virtual counts.

    Every input envelope is bound to a source pin and an externally verified
    selector/hash. Current unresolved sources belong in coverage.unresolved.
    Merely supplying the four named blockers is not a substitute for the
    caller's complete immutable declared scope.
    """
    require(context == CONTEXT, 'Only exact qualified home context supported')
    sources, trusted = _sources(source_manifest,trusted_evidence)
    scope = _coverage(coverage,sources,trusted)
    reservation = _bound(seed_reservations,'NUMERIC_RESET_RESERVATIONS',sources,trusted)
    require(set(reservation) == {'role','seed_ranges'} and reservation['role'] == 'NUMERIC_RESET_RESERVATION', 'Typed reset reservations required')
    ranges = []
    for pair in reservation['seed_ranges']:
        require(isinstance(pair,list) and len(pair)==2, 'Invalid seed interval')
        low,high = map(_seed,pair); require(low<=high, 'Reversed seed interval')
        require(not ranges or low>ranges[-1][1], 'Overlapping/unsorted seed intervals')
        ranges.append([low,high])
    actual, virtual, aliases = [], [], []
    actual_source_seeds, actual_evidence, seed_rows = set(), set(), {}
    for envelope in actual_records:
        row = _bound(envelope,'ACCEPTED_NATIVE_REFERENCE',sources,trusted)
        require(set(row)<=ACTUAL_KEYS and {'reset_seed','native_fields','original_vector_sha256','native_vector_sha256',
            'configuration_matches','per_configuration_field_max_abs_error','time','wrapper_step'}<=set(row), 'Native reference fields differ')
        seed = _seed(row['reset_seed']); values = _native_fields(row['native_fields'])
        native = field_hash(values,FIELDS); original = _digest(row['original_vector_sha256'])
        require(native == _digest(row['native_vector_sha256']), 'Native reference digest differs from numeric fields')
        errors = row['per_configuration_field_max_abs_error']
        require(row['configuration_matches'] is True and isinstance(errors,dict) and set(errors)==set(CONFIG)
            and all(type(v) in (float,int) and math.isfinite(v) and 0<=v<=1e-12 for v in errors.values()), 'Reference configuration acceptance missing')
        require(type(row['wrapper_step']) is int and row['wrapper_step']==values['wrapper_step'].item()==0
            and type(row['time']) in (float,int) and row['time']==values['time'].item()==76.026, 'Reference clocks differ')
        if 'full_state_digest_equal' in row:
            require(type(row['full_state_digest_equal']) is bool and row['full_state_digest_equal']==(original==native), 'Alias equality flag differs')
        evidence=envelope['evidence']; source_seed=(evidence['source_id'],seed); source_selector=(evidence['source_id'],evidence['selector'])
        require(source_seed not in actual_source_seeds and source_selector not in actual_evidence, 'Duplicate actual source row')
        actual_source_seeds.add(source_seed); actual_evidence.add(source_selector)
        entry=dict(reset_seed=seed,configuration={k:values[k].tolist() for k in CONFIG},
            original_vector_sha256=original,native_vector_sha256=native,
            clock_free_dynamic_sha256=field_hash(values,NO_CLOCK,'SO100_CLOCK_FREE_DYNAMIC_STATE_V1'),
            evidence=copy.deepcopy(evidence))
        if seed in seed_rows:
            prior=seed_rows[seed]
            require(prior['native_vector_sha256']==native, 'Conflicting actual seed across sources')
            prior.setdefault('additional_evidence',[]).append(copy.deepcopy(evidence))
        else:
            seed_rows[seed]=entry;actual.append(entry)
        if original!=native: aliases.append(dict(reset_seed=seed,original_vector_sha256=original,native_vector_sha256=native))
    require(actual, 'At least one trusted actual native reference required')
    virtual_keys = set()
    for envelope in virtual_records:
        row = _bound(envelope,'SOURCE_SUPPORTED_PROJECTION',sources,trusted)
        require(set(row)=={'pool_id','reset_seed','configuration','context','provenance'} and row['context']==CONTEXT
            and isinstance(row['pool_id'],str) and row['pool_id'] and isinstance(row['provenance'],dict)
            and row['provenance'].get('source_ids') and all(s in sources for s in row['provenance']['source_ids']), 'Unsupported virtual context/provenance')
        seed = _seed(row['reset_seed']); key=(row['pool_id'],seed)
        require(key not in virtual_keys and any(a<=seed<=b for a,b in ranges), 'Duplicate/unreserved virtual state')
        virtual_keys.add(key); values = _configuration(row['configuration'])
        virtual.append(dict(pool_id=row['pool_id'],reset_seed=seed,configuration={k:values[k].tolist() for k in CONFIG},
            role='POTENTIAL_IMPUTED_CONFIGURATION_NOT_ACTUAL_EXPOSURE',evidence=copy.deepcopy(envelope['evidence'])))
    body = dict(schema='ab-a-next-prospective-exclusion-catalog-v1',context=copy.deepcopy(context),tolerances=copy.deepcopy(TOLERANCES),
        actual=actual,virtual=virtual,alias_differences=aliases,seed_ranges=ranges,coverage=copy.deepcopy(scope),
        source_manifest=copy.deepcopy(source_manifest),actual_count=len(actual),potential_configuration_count=len(virtual),
        inputs_pinned=False,formal_roots_chosen=False,status='EXCLUSION_CATALOG_NOT_INPUTS_PINNED')
    return dict(**body,catalog_sha256=canonical_sha256(body))


def validate_catalog(catalog):
    body={k:v for k,v in catalog.items() if k!='catalog_sha256'}
    require(canonical_sha256(body)==catalog.get('catalog_sha256') and catalog['context']==CONTEXT
        and catalog['tolerances']==TOLERANCES and catalog['inputs_pinned'] is False and catalog['formal_roots_chosen'] is False,
        'Catalog identity/context differs')
    return True


def evaluate_candidate(catalog, candidate, source_manifest, trusted_evidence, *, stage='DRAFT', frozen_plan=None):
    """DRAFT is a non-admitting precheck. FINAL needs a trusted frozen plan.

    No replacement, sampling, model call or outcome-dependent selection occurs.
    A FINAL_ADMITTED result applies only to the exact candidate and plan;
    this function never marks the catalog or an entire scientific pool pinned.
    """
    validate_catalog(catalog); require(stage in ('DRAFT','FINAL'), 'Invalid admission stage')
    sources,trusted=_sources(source_manifest,trusted_evidence)
    require(any(row['kind']=='EXCLUSION_CATALOG' and row['record_sha256']==canonical_sha256(catalog)
        for row in trusted.values()),'Catalog lacks caller-authenticated source binding')
    require(all(sources.get(p['id'])==p for p in catalog['source_manifest']), 'Catalog source pins missing/replaced')
    row=_bound(candidate,'ACTUAL_NATIVE_CANDIDATE',sources,trusted)
    require(set(row)==CANDIDATE_KEYS and isinstance(row['id'],str) and row['id'] and isinstance(row['provenance'],dict)
        and row['provenance'].get('source_ids') and all(s in sources for s in row['provenance']['source_ids']), 'Actual candidate identity/provenance required')
    seed=_seed(row['reset_seed']); values=_native_fields(row['native_fields'])
    require(field_hash(values,FIELDS)==_digest(row['native_vector_sha256']), 'Candidate native digest differs')
    if row['context']!=CONTEXT:
        return dict(status='PENDING_UNKNOWN_CONTEXT',admitted=False,stage=stage)
    if any(a<=seed<=b for a,b in catalog['seed_ranges']):
        return dict(status='REJECTED_NUMERIC_RESERVATION',admitted=False,stage=stage)
    collisions=[]
    for role in ('actual','virtual'):
        for reference in catalog[role]:
            if same_configuration(values,reference['configuration']):
                collisions.append(dict(role=role,reset_seed=reference['reset_seed'],evidence=reference['evidence']))
    if collisions:
        return dict(status='REJECTED_GEOMETRY_COLLISION',admitted=False,stage=stage,collisions=collisions)
    if catalog['coverage']['unresolved']:
        return dict(status='PENDING_DECLARED_SCOPE_COVERAGE',admitted=False,stage=stage,blockers=copy.deepcopy(catalog['coverage']['unresolved']))
    if stage=='DRAFT':
        return dict(status='DRAFT_PRECHECK_CLEAR_NOT_ADMITTED',admitted=False,stage=stage)
    require(values['wrapper_step'].item()==0 and values['time'].item()==76.026,
        'Final candidate must be an actual initial native state,not a progressed snapshot')
    if frozen_plan is None:
        return dict(status='PENDING_FROZEN_PLAN',admitted=False,stage=stage)
    plan=_bound(frozen_plan,'FROZEN_SCIENTIFIC_PLAN',sources,trusted)
    require(set(plan)=={'schema','status','scope_id','context','catalog_sha256','roots','order','budget','no_outcome_replacement'}
        and plan['schema']=='ab-a-next-immutable-admission-plan-v1' and plan['status']=='FROZEN'
        and plan['scope_id']==catalog['coverage']['scope_id'] and plan['context']==CONTEXT
        and plan['catalog_sha256']==catalog['catalog_sha256'] and plan['no_outcome_replacement'] is True, 'Frozen plan binding differs')
    roots=plan['roots']; require(isinstance(roots,list) and roots, 'Explicit planned roots required')
    for root in roots:
        require(set(root)=={'id','reset_seed'} and isinstance(root['id'],str) and root['id'], 'Invalid planned root')
        _seed(root['reset_seed'])
    ids=[r['id'] for r in roots]; seeds=[r['reset_seed'] for r in roots]
    require(len(set(ids))==len(ids) and len(set(seeds))==len(seeds) and plan['order']==ids, 'Explicit unique frozen root order required')
    require(all(not any(a<=s<=b for a,b in catalog['seed_ranges']) for s in seeds), 'Frozen plan contains reserved seeds')
    require({'id':row['id'],'reset_seed':seed} in roots, 'Candidate not in frozen plan')
    budget=plan['budget']; require(set(budget)=={'max_native_calls','max_controls','max_active_seconds'}
        and type(budget['max_native_calls']) is int and budget['max_native_calls']>=len(roots)
        and type(budget['max_controls']) is int and budget['max_controls']>0
        and type(budget['max_active_seconds']) in (float,int) and math.isfinite(budget['max_active_seconds'])
        and budget['max_active_seconds']>0, 'Finite scientific budget required')
    return dict(status='FINAL_ADMITTED_DECLARED_SCOPE_ONLY',admitted=True,stage=stage,candidate_id=row['id'],reset_seed=seed,
        catalog_sha256=catalog['catalog_sha256'],plan_sha256=canonical_sha256(plan),
        global_limitations=copy.deepcopy(catalog['coverage']['global_limitations']))
