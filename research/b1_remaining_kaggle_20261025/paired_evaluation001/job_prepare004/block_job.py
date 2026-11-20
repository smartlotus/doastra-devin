"""Bounded six-cell Kaggle B1 development block: declaration, job transform, freeze.

Scope. `contract.validate_matrix` admits only the exact 360-key registered matrix
and all six models, so a *matrix* can never be a subset. A *job* may execute a
bounded development prefix instead: `execution.run_phase` walks
`matrix_blueprint['cases']` in insertion order and stops at
`budget.max_new_cases` / `budget.max_new_native_seconds`. This module therefore
keeps the full 360-case blueprint (so `validate_job` still passes) and makes the
executed prefix exactly one root of the matrix by

1. freezing the block matrix budget (6 cases / 1500 s), and
2. reordering the case dict root-major so the six root-941000 cells of the six
   registered models come first.

`digest()` sorts keys, so reordering does not change `contract_id`/`job_id`; the
budget change does, which is deviation D1.

No provider, network, GPU or native call happens here. Deviation D5: this block
writes **local filesystem receipts only**. Nothing in it is provider evidence,
an admission of the 119-cell matrix, or a historical replay.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

SCHEMA = 'doastra.b1.bounded_evaluation_job.v1'
BLOCK_SCHEMA = 'doastra.b1.block_declaration.v1'
SPEC_SCHEMA = 'doastra.b1.block_freeze_spec.v1'
RESULT_SCHEMA = 'doastra.b1.block_job_result.v1'
BLOCK_ID = 'b1_devblock001'
CREATED_UTC = '2026-10-28'
AUTHORITY = 'USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016'
NATIVE_MODULE = 'research.b1_remaining_kaggle_20261025.paired_evaluation001.native_matrix001'

ROOT = 941000
ROOTS_DEFERRED = (
    (941001, 'RETAINED_NO_REPLAY: closed historical failure, never replayed'),
    (941002, 'deferred to a later block; requires a fresh contract and diagnostics'),
)
SEEDS = (886101, 886102, 886103)
DOSES = (30, 120)
# root_major_then_seed_then_dose, computed from the frozen iteration order.
MODELS = tuple(f'dose{dose}_seed{seed}' for seed in SEEDS for dose in DOSES)
HISTORICAL = 'dose30_seed886101'
DIAGNOSTIC_MODELS = tuple(model for model in MODELS if model != HISTORICAL)
INFERENCE_SEED = 1941000
DIAGNOSTIC_SEED = 1941001

CELL_PARTS = dict(technical_native_seconds_cap=180, audit_seconds=30, pack_seconds=40)
CELL_RESERVED_SECONDS = sum(CELL_PARTS.values())
CELL_WALL_SECONDS = 850
MAX_CONTROLS = 240
DIAGNOSTIC_RESERVED_SECONDS = 300
DIAGNOSTIC_QUERIES = 16

# 180+30+40 from B1_FIRST_FORMAL30_STUDENT_SCOPE_20261023.json; 850 = 250 compute
# + 300 dispatch + 300 result (job_prepare003/entry.py:115). Six cells at 250 s
# reserve fit 1500 s exactly: used+reserve > budget must stay False on cell 6.
MATRIX_BUDGET = dict(max_new_cases=6, max_new_native_seconds=1500.0,
                     historical_native_seconds=97.19236277499976,
                     max_total_native_seconds=1597.192362775)
JOB_BUDGET = dict(max_job_seconds=9900, closeout_seconds=900, max_attempted_queries=80)
PROVIDER_LEASE_REQUIRED_SECONDS = 11700
# Local (non-provider) staging bounds used by the new local hooks.
STAGING_LOCAL = dict(termination_grace_seconds=30, max_small_archive_bytes=64 * 1024 ** 2,
                     max_result_archive_bytes=512 * 1024 ** 2, min_free_bytes=2 * 1024 ** 3)

DEVIATIONS = (
    dict(id='D1', code='D1_BLOCK_MATRIX_BUDGET', severity='contract_scope',
         what='matrix budget 119 cases / 29750 s becomes 6 cases / 1500 s, producing a new contract_id',
         admissible_by_code=True,
         why='validate_matrix only bounds 0<max_new_cases<=359 and max_new_native_seconds>0 (contract.py:54-62); '
             'validate_job requires max_job_seconds >= diagnostics+matrix+closeout (evaluation_job.py:59-61)',
         consequence='this is a block admission, not the 119-cell full-matrix admission; later blocks need '
                     'fresh contracts and repeat the five offline16 diagnostics'),
    dict(id='D2', code='D2_ROOT_MAJOR_ORDER', severity='ordering',
         what='case insertion order changes from seed->dose->root to root_major_then_seed_then_dose',
         admissible_by_code=True,
         why='validate_matrix compares case key sets and identities only (contract.py:30-37); digest() sorts keys '
             'so contract_id and job_id are order-invariant (adapter.py:15)',
         consequence='no frozen entry or test exercised this order before; verify_block asserts the first six keys'),
    dict(id='D3', code='D3_BLOCK_JOB_BUDGET', severity='entry_policy',
         what='new entry with a 9900 s job budget instead of the frozen 33050 s access-token gate',
         admissible_by_code=True,
         why='32150 is the frozen job budget plus its derived formula, not a job schema field (job_prepare003/entry.py:29,41,67)',
         consequence='job_prepare003/entry.py is untouched and still refuses a Kaggle access token; 11700 s of '
                     'session life is the block requirement'),
    dict(id='D4', code='D4_REPEATED_DIAGNOSTICS', severity='cost',
         what='all five offline16 diagnostics repeat inside every block job',
         admissible_by_code=True,
         why='exactly five models and 80 attempted queries are mandatory (evaluation_job.py:41-43,57-58)',
         consequence='about 3000 s of fixed cost per block; no cross-job diagnostic carry exists'),
    dict(id='D5', code='D5_LOCAL_RECEIPTS_ONLY', severity='evidence_identity',
         what='provider-persisted receipts are NOT implemented in this block: local filesystem receipts only',
         admissible_by_code=False,
         why='the frozen verify_reservation (evaluation_job.py:21-27) accepts only the tier token '
             'PROVIDER_API_FULL_BYTE_SHA256_READBACK; no Kaggle job store or host-mediated T1 renewal exists, so the '
             'local reservation record carries that token together with tier_actual=LOCAL_FILESYSTEM_FULL_BYTE_SHA256_READBACK, '
             'provider_persisted=false and provider=null. The bytes/sha256 pair is a real readback of the local file, '
             'not of a provider object.',
         consequence='no receipt in this block may be cited as provider persistence, as job admission, as historical '
                     'equivalence, or as evidence that a Colab T1 transaction occurred; any scientific claim must state '
                     'D5 explicitly. The frozen deployment still names the original Colab task/owner, and the local '
                     'binding declares that identity with no endpoint and no credential.'),
)

NOT_CLAIMED = (
    'admission of the 119-cell development matrix: only six cells at one root are budgeted',
    'any confirmation cell: phase stays development and confirmation_cells_opened is 0',
    'provider persistence, provider receipts, or a Colab T1 transaction',
    'historical equivalence: no byte/observation replay of the OSMesa Colab runs is claimed, and the Kaggle '
    'renderer/MuJoCo version must be frozen for the whole block before any comparison is made',
    'a finished experiment: this module only freezes and prepares the block; no cell is executed here',
    'inference: three within-root paired dose contrasts at one root are smoke-level only',
)

STOP_CONDITIONS = (
    'STOP file present -> STOP_NO_REPLAY, no replay, no successor',
    'remaining job budget below the next complete operation -> refuse before dispatch',
    'first non-VALID native outcome ends the matrix block',
    'STARTED without DURABLE blocks every successor and re-entry',
    'job closeout reserve (900 s) is never consumed by compute',
    'any uncertain local write is terminal; no retry, no replacement cell',
    'a pre-existing case receipt refuses the whole block before JOB_STARTED',
)


def digest(value):
    """The frozen job/contract digest: sorted keys, compact separators."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def block_case_keys():
    """The six executed cells, in root-major/seed/dose order."""
    return tuple(model + '_root' + str(ROOT) for model in MODELS)


def diagnostics():
    return {model: dict(inference_seed=DIAGNOSTIC_SEED, max_attempted_queries=DIAGNOSTIC_QUERIES,
                        reserved_seconds=DIAGNOSTIC_RESERVED_SECONDS) for model in DIAGNOSTIC_MODELS}


def order_block(job):
    """Return a block-ordered copy of a frozen job; never mutates the input.

    The blueprint keeps every registered cell (a matrix subset is inadmissible);
    only insertion order and the matrix budget select the executed prefix.
    """
    job = deepcopy(job)
    matrix = job['matrix_blueprint']
    cases = matrix['cases']
    if not cases:
        raise ValueError('Empty matrix blueprint')
    block = block_case_keys()
    missing = [key for key in block if key not in cases]
    if missing:
        raise ValueError('Block cells absent from the registered matrix: ' + ','.join(missing))
    ordered = {key: cases[key] for key in block}
    for key, case in cases.items():
        ordered.setdefault(key, case)
    if len(ordered) != len(cases) or set(ordered) != set(cases):
        raise ValueError('Block reorder changed the registered case set')
    matrix['cases'] = ordered
    matrix['budget'] = dict(MATRIX_BUDGET)
    matrix['contract_id'] = digest({k: v for k, v in matrix.items() if k != 'contract_id'})
    job['budget'] = dict(JOB_BUDGET)
    job.pop('job_id', None)
    job['job_id'] = digest(job)
    return job


def verify_block(job, *, total=360, registration=None):
    """Fail closed unless the job is exactly this block over the full matrix."""
    if job.get('schema') != SCHEMA:
        raise ValueError('Actual bounded evaluation job required')
    if job.get('phase') != 'development':
        raise ValueError('Block jobs stay in the development phase; confirmation is closed')
    if job.get('job_id') != digest({k: v for k, v in job.items() if k != 'job_id'}):
        raise ValueError('Frozen job digest differs')
    matrix = job['matrix_blueprint']
    cases = matrix['cases']
    if len(cases) != total:
        raise ValueError(f'Exactly {total} registered cells must remain represented; a block is a prefix, not a subset')
    if set(matrix['models']) != set(MODELS):
        raise ValueError('All six registered models must be frozen before any cell opens')
    prefix = list(cases)[:len(MODELS)]
    if tuple(prefix) != block_case_keys():
        raise ValueError('Executed prefix is not the six root-941000 cells in root-major order')
    for key in prefix:
        case = cases[key]
        if (case['root'], case['phase'], case['disposition']) != (ROOT, 'development', 'NOT_RUN_ADMITTED'):
            raise ValueError('Block cell identity/disposition differs: ' + key)
        if type(case['inference_seed']) is not int:
            raise ValueError('Explicit prospective inference seed required: ' + key)
    if {cases[key]['model_id'] for key in prefix} != set(MODELS):
        raise ValueError('Block cells must cover the six registered models exactly once')
    if dict(matrix['budget']) != MATRIX_BUDGET:
        raise ValueError('Block matrix budget differs')
    if set(matrix.get('offline16', {})) != {HISTORICAL}:
        raise ValueError('Only the original historical diagnostic may preexist in the blueprint')
    if job['budget'] != JOB_BUDGET:
        raise ValueError('Block job budget differs')
    if set(job['diagnostics']) != set(DIAGNOSTIC_MODELS):
        raise ValueError('Exactly the five remaining offline16 diagnostics are required')
    need = (sum(row['reserved_seconds'] for row in job['diagnostics'].values()) +
            matrix['budget']['max_new_native_seconds'] + job['budget']['closeout_seconds'])
    if need > job['budget']['max_job_seconds']:
        raise ValueError('Diagnostics/native/closeout must fit the same job budget')
    if CELL_RESERVED_SECONDS * len(MODELS) != int(MATRIX_BUDGET['max_new_native_seconds']):
        raise ValueError('Six reserved cells must consume the block matrix budget exactly')
    if registration is not None:
        from importlib import import_module
        validate_job = import_module(NATIVE_MODULE + '.evaluation_job').validate_job
        validate_job(job, registration)
    return prefix


def build_block_job(matrix_contract, *, historical_reference, diagnostics, staging_sha256,
                    diagnostic_worker_sha256, diagnostic_source_sha256, production_sources,
                    registration=None):
    """Canonical block job dict; the digest is over content, never over a clock."""
    job = dict(schema=SCHEMA, matrix_blueprint=deepcopy(matrix_contract),
               historical_reference=deepcopy(historical_reference), phase='development',
               diagnostics=deepcopy(diagnostics), budget=dict(JOB_BUDGET),
               diagnostic_worker_sha256=diagnostic_worker_sha256,
               diagnostic_source_sha256=diagnostic_source_sha256,
               staging_sha256=staging_sha256, production_sources=deepcopy(production_sources))
    job = order_block(job)
    verify_block(job, registration=registration)
    return job


def result_record(*, mode, job, final=None, error=None, refusal=None, receipts=None,
                  checks=None, contract_ids=None):
    """JOB_RESULT / PREFLIGHT record. Names the deviation in every copy."""
    error = error or (final or {}).get('error')
    if refusal:
        status = 'BLOCK_REFUSED_' + refusal
    elif error:
        status = 'STOP_NO_REPLAY' if 'STOP_NO_REPLAY' in str(error.get('message', '')) else \
            'JOB_STOPPED_OR_UNKNOWN_NO_REPLAY'
    elif final:
        status = 'BOUNDED_JOB_RETURNED'
    else:
        status = 'BLOCK_PREFLIGHT_ONLY_NOT_EXECUTED'
    return dict(schema=RESULT_SCHEMA, block_id=BLOCK_ID, created_utc=CREATED_UTC, mode=mode, status=status,
                job_id=job['job_id'], matrix_contract_id=job['matrix_blueprint']['contract_id'],
                contract_ids=contract_ids or {}, case_keys=list(block_case_keys()),
                native_outcomes=(final or {}).get('native_outcomes'), error=error,
                diagnostics_durable=(final or {}).get('diagnostics_durable'),
                elapsed_seconds=(final or {}).get('elapsed_seconds'), receipts=receipts or {},
                checks=checks or {},
                provider_persisted_receipts=False, deviation='D5_LOCAL_RECEIPTS_ONLY',
                admission_claimed=False, historical_equivalence_claimed=False,
                scientific_matrix_complete=False, confirmation_cells_opened=0,
                note='Local filesystem receipts only (D5): not provider evidence, not job admission, '
                     'not historical equivalence. Six cells at one root are smoke-level, not inference.')


def declaration():
    return dict(schema=BLOCK_SCHEMA, block_id=BLOCK_ID, status='FROZEN_BLOCK_NOT_EXECUTED',
                created_utc=CREATED_UTC, authority=AUTHORITY, job_schema=SCHEMA, phase='development',
                root_set=[ROOT], roots_deferred=[dict(root=root, reason=why) for root, why in ROOTS_DEFERRED],
                models=list(MODELS), cells=len(MODELS), case_order='root_major_then_seed_then_dose',
                case_keys=list(block_case_keys()), inference_seed=INFERENCE_SEED,
                matrix_scope='full 360-key registered blueprint; the block is the executed prefix',
                budget=dict(matrix=dict(MATRIX_BUDGET), job=dict(JOB_BUDGET),
                            cell=dict(CELL_PARTS, reserved_native_seconds=CELL_RESERVED_SECONDS,
                                      complete_operation_wall_seconds=CELL_WALL_SECONDS,
                                      max_controls=MAX_CONTROLS),
                            diagnostics=dict(models=list(DIAGNOSTIC_MODELS), inference_seed=DIAGNOSTIC_SEED,
                                             max_attempted_queries_each=DIAGNOSTIC_QUERIES,
                                             reserved_seconds_each=DIAGNOSTIC_RESERVED_SECONDS,
                                             total_queries=5 * DIAGNOSTIC_QUERIES,
                                             historical_reuse=HISTORICAL)),
                provider_lease_required_seconds=PROVIDER_LEASE_REQUIRED_SECONDS,
                staging_local=dict(STAGING_LOCAL), stop_conditions=list(STOP_CONDITIONS),
                receipts=dict(persistence='LOCAL_FILESYSTEM_ONLY', provider_persisted_receipts=False,
                              deviation='D5', job_started='JOB_STARTED.json + local receipt per block',
                              per_case='STARTED/FINISHED/DURABLE + NATIVE_LOCAL_RECEIPT.json with SHA-256'),
                deviations=[dict(item) for item in DEVIATIONS], not_claimed=list(NOT_CLAIMED),
                job_id=None,
                job_id_note='computed at execution from the packet source SHA-256s and staging_sha256; '
                            'not derivable without the verified packet')


def spec_block():
    """The freeze() spec overlay consumed by entry_block; deterministic bytes."""
    return dict(schema=SPEC_SCHEMA, block_id=BLOCK_ID, created_utc=CREATED_UTC, authority=AUTHORITY,
                base_spec='SPEC_PROSPECTIVE.json', matrix_budget=dict(MATRIX_BUDGET),
                job_budget=dict(JOB_BUDGET), diagnostics=diagnostics(),
                case_order='root_major_then_seed_then_dose', root_set=[ROOT],
                case_keys=list(block_case_keys()),
                cell_budgets=dict(CELL_PARTS, reserved_native_seconds=CELL_RESERVED_SECONDS,
                                  complete_operation_wall_seconds=CELL_WALL_SECONDS),
                staging_local=dict(STAGING_LOCAL),
                provider_binding='LOCAL_DECLARATION_OF_FROZEN_TASK_OWNER_NO_ENDPOINT_NO_CREDENTIAL',
                deviations=[dict(item) for item in DEVIATIONS], not_claimed=list(NOT_CLAIMED))


def verify_spec_block(spec):
    """A tampered SPEC_BLOCK must not silently resize the block."""
    if spec.get('schema') != SPEC_SCHEMA or spec.get('block_id') != BLOCK_ID:
        raise ValueError('Frozen block spec required')
    if dict(spec['matrix_budget']) != MATRIX_BUDGET:
        raise ValueError('Block matrix budget differs from the frozen declaration')
    if dict(spec['job_budget']) != JOB_BUDGET:
        raise ValueError('Block job budget differs from the frozen declaration')
    if spec['diagnostics'] != diagnostics():
        raise ValueError('Block diagnostics differ from the frozen declaration')
    if tuple(spec['case_keys']) != block_case_keys():
        raise ValueError('Block case keys differ from the frozen declaration')
    if list(spec['root_set']) != [ROOT]:
        raise ValueError('Block root set differs from the frozen declaration')
    return spec


def canonical(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False) + '\n').encode()


def freeze_block(destination=None, *, overwrite=False):
    """Write BLOCK001.json + SPEC_BLOCK.json deterministically.

    Same content -> no-op; different content -> refuse unless overwrite=True.
    A frozen declaration is never silently rewritten.
    """
    destination = Path(destination) if destination is not None else Path(__file__).resolve().parent
    destination.mkdir(parents=True, exist_ok=True)
    written, digests = [], {}
    for name, value in (('BLOCK001.json', declaration()), ('SPEC_BLOCK.json', spec_block())):
        raw = canonical(value)
        path = destination / name
        if path.exists():
            if path.read_bytes() != raw:
                if not overwrite:
                    raise FileExistsError('Frozen block declaration differs; refusing to rewrite: ' + str(path))
                path.write_bytes(raw)
                written.append(str(path))
        else:
            path.write_bytes(raw)
            written.append(str(path))
        digests[name] = hashlib.sha256(raw).hexdigest()
    return dict(block_id=BLOCK_ID, destination=str(destination), written=written, sha256=digests,
                bytes={name: len(canonical(value)) for name, value in
                       (('BLOCK001.json', declaration()), ('SPEC_BLOCK.json', spec_block()))},
                provider_calls=0, model_queries=0, status='BLOCK_DECLARATION_FROZEN_NOT_EXECUTED')


if __name__ == '__main__':
    print(json.dumps(freeze_block(), indent=2))
