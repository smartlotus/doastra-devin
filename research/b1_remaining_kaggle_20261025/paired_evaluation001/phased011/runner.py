"""Diagnostic producers and native-only consumers; real budget NOT_ADMITTED."""
from copy import deepcopy
from pathlib import Path
import shutil
import sys
import time

from ..job_prepare004 import block_job
from ..job_prepare004.entry_block import immutable, read, sha, verify_environment
from ..native_matrix001.contract import validate_case, verify_diagnostic
from ..native_matrix001.deployment_binding import verify_deployment
from ..native_matrix001.evaluation_job import HISTORICAL
from ..native_matrix001.execution import classify
from ..native_matrix001.model_diagnostics import inputs as verify_teacher_inputs
from ..provider_persistence010.entry import verify_exchange, verify_sources as verify_original_sources
from ..provider_persistence010.hooks import ProviderBlockHooks
from ..provider_persistence010.publisher import Publisher
from research.b1_cloud_eval_20261021.adapter import verify_package
from research.b1_formal30_20261024.runtime import verify_integration_sources
from .contracts import (validate_phase, verify_sources, build_phase, provenance,
                        native_matrix, MODELS, digest)
from .evidence import (fixture_guard, readback, diagnostic_reference, verify_product,
                       continuation_reference, verify_continuation)


class PhaseHooks(ProviderBlockHooks):
    """Reuse010 Store publications, supervision, staging and native semantics."""
    fixture_only = False

    def __init__(self, job, registration, staging, directory, **kwargs):
        target = Path(directory).resolve()
        inputs = [staging.get(key) for key in ('deployment', 'historical_base', 'teacher_root', 'phase_code_root')]
        inputs.extend(staging.get('models', {}).values())
        for value in inputs:
            if value:
                source = Path(value).resolve()
                if target == source or source in target.parents:
                    raise ValueError('Phase outputs cannot modify immutable input/code roots')
        super().__init__(job, registration, staging, directory, **kwargs)

    def environment(self):
        value = super().environment()
        value['PYTHONPATH'] = str(Path(self.staging['phase_code_root']).resolve()) + ':' + str(self.deployment)
        return value

    def preflight(self):
        if sys.platform != 'linux' or sys.version_info[:2] != (3, 13):
            raise ValueError('Actual prepared LinuxCPython3.13 required')
        if (Path(self.staging['python']).resolve() != Path(sys.executable).resolve()
                or sha(sys.executable) != self.staging['python_sha256']):
            raise ValueError('Actual prepared interpreter differs')
        for key, minimum in block_job.STAGING_LOCAL.items():
            if self.staging[key] != minimum:
                raise ValueError('Original storage/termination bounds unchanged')
        verify_sources(self.staging['phase_code_root'], self.job['pipeline']['sources'])
        matrix = self.job['matrix_blueprint']
        for model_id, model in matrix['models'].items():
            outer = verify_deployment(self.deployment, matrix, model)
            if outer.get('fixture_only') is not False:
                raise ValueError('Actual nonfixture deployment required')
            package = Path(self.staging['models'][model_id])
            verify_package(package, model, self.deployment / 'native_source/lab/src/manipulation_lab/env.py')
            if read(package / 'TRAINING_CONTRACT.json')['checkpoint_sha256'] != matrix['checkpoint_sha256'][model_id]:
                raise ValueError('Original model checkpoint differs')
        verify_integration_sources(self.deployment, outer)
        verify_original_sources(self.deployment, outer, self.job['pipeline']['successor']['production_sources'])
        if (sha(self.staging['native_template']) != matrix['native_template_sha256']
                or sha(self.staging['single_scope']) != matrix['original_single_scope_sha256']):
            raise ValueError('Original native semantics differ')
        verify_environment(outer, read(self.staging['native_template']))
        verify_teacher_inputs(self.staging['teacher_root'], self.staging['teacher_contract'])
        verify_diagnostic(Path(self.staging['historical_base']), matrix, HISTORICAL)
        verify_exchange(self.staging, outer)
        if shutil.disk_usage(self.directory).free < self.staging['min_free_bytes']:
            raise OSError('Original2GiB storage floor unmet')

    def prepare_diagnostic(self, model_id, job):
        base = super().prepare_diagnostic(model_id, job)
        immutable(base / 'DIAGNOSTIC_PROVENANCE.json', provenance(job, model_id))
        return base

    def claim_identity(self, kind, key):
        """Stable per-scientific-identity claim, independent of VM/staging/job ID."""
        matrix = self.job['matrix_blueprint']
        model_id = key if kind == 'diagnostic' else matrix['cases'][key]['model_id']
        model = matrix['models'][model_id]
        identity = dict(kind=kind, registration_contract_id=self.registration['contract_id'],
            model_id=model_id, model_sha256=model['model_sha256'],
            checkpoint_sha256=matrix['checkpoint_sha256'][model_id])
        if kind == 'diagnostic':
            identity.update(teacher_contract_sha256=provenance(self.job, model_id)['teacher_contract_sha256'],
                            inference_seed=self.job['diagnostics'][model_id]['inference_seed'])
        else:
            identity.update(root=matrix['cases'][key]['root'], inference_seed=matrix['cases'][key]['inference_seed'])
        claim_id = digest(identity)
        folder = self.directory / 'identity_claims' / claim_id
        publisher = Publisher(self.publisher.store, claim_id, folder / 'journal',
                              self.publisher.deadline, self.publisher.operation)
        if self.remaining_compute() < 600:
            raise TimeoutError('Search+claim complete operations must preserve900 closeout')
        publisher.assert_new_job()  # remote stable identity, not local absence or new staging
        marker = folder / 'CLAIM.json'
        immutable(marker, dict(identity=identity, job_id=self.job['job_id'],
            pipeline_id=self.job['pipeline']['pipeline_id'], no_replay=True))
        immutable(folder / 'PROVIDER.json', publisher.publish(marker, 'identity_claim', self.staging['max_small_archive_bytes']))

    def reserve_job(self, started, job):
        if self.remaining_compute() < 900:
            raise TimeoutError('Original search/scope/reservation bounds must preserve900 closeout')
        return super().reserve_job(started, job)

    def _publish_provider(self, folder, files, label):
        if label != 'job_closeout' and self.remaining_compute() < 300:
            raise TimeoutError('Result provider operation must preserve900 closeout')
        return super()._publish_provider(folder, files, label)

    def persist_job(self, directory, finished):
        # Include public claim intents/terminals even on uncertain publication.
        # Store's original private upload journal still requires root's separate
        # collection; it is never scanned/copied as evidence by this adapter.
        files = {p.relative_to(self.directory).as_posix(): read(p)
                 for p in (self.directory / 'identity_claims').rglob('*.json') if p.is_file() and not p.is_symlink()}
        immutable(self.directory / 'IDENTITY_CLAIM_JOURNALS.json', files)
        return super().persist_job(directory, finished)

    def persist_diagnostic(self, base, finished):
        ref = super().persist_diagnostic(base, finished)
        return None if ref is None else diagnostic_reference(base, self.job, Path(base).name, ref)


def collect_prior(job, registration, prior, publisher, *, fixture=False):
    """prior = ordered(job, restored_run_directory, continuation_ref) tuples."""
    if len(prior) != job['phase_index']:
        raise ValueError('Every exact preceding phase must have a durable continuation')
    refs, bases, native, results = {}, {}, [], []
    for index, (producer, base, receipt) in enumerate(prior):
        validate_phase(producer, registration)
        if producer['pipeline'] != job['pipeline'] or producer['phase_index'] != index:
            raise ValueError('No skipped, reordered or foreign pipeline predecessor')
        result = verify_continuation(base, receipt, producer, publisher, allow_fixture=fixture)
        results.append(result)
        for model_id, ref in result['diagnostic_refs'].items():
            if model_id in refs:
                raise ValueError('Diagnostic identity cannot be attempted twice')
            diagnostic_base = Path(base) / 'diagnostics' / model_id
            verify_product(diagnostic_base, ref, producer, publisher, allow_fixture=fixture)
            refs[model_id], bases[model_id] = ref, diagnostic_base
        for row in result['native_outcomes']:
            native.append(dict(row, continuation_sha256=receipt['result_sha256']))
    return refs, bases, native, results


def run(job, registration, staging, directory, hooks, *, prior=(), fixture=False, started_epoch=None):
    """Candidate runner; production refuses until a measured budget is registered.

    Offline execution requires fixture markers on pipeline, hooks and Store;
    all resulting references remain fixture-only and fail production consumers.
    No caller can turn a NOT_ADMITTED real budget into a launch by passing True.
    """
    validate_phase(job, registration)
    if (fixture is not True or job['fixture_only'] is not True
            or getattr(hooks, 'fixture_only', False) is not True):
        raise RuntimeError('NOT_ADMITTED: no VM setup/admission throughput evidence; no phase launch')
    fixture_guard(job['pipeline'], hooks.publisher, fixture)
    directory = Path(directory).resolve()
    if hooks.job != job or hooks.directory != directory or hooks.publisher.job_id != job['job_id']:
        raise ValueError('Exact phase hooks/run/publisher binding required')
    if (directory / 'STOP').exists():
        raise RuntimeError('STOP_NO_REPLAY')
    if any(directory.iterdir()):
        raise FileExistsError('Original phase evidence exists; reconcile without replay')
    began = time.time() if started_epoch is None else started_epoch
    if began > time.time() or hooks.deadline > began + 2400 + .001:
        raise ValueError('No phase clock reset or expanded deadline')
    deadline = began + job['budget']['max_job_seconds']
    def ensure(seconds):
        if hooks.stop_requested():
            raise RuntimeError('STOP_NO_REPLAY')
        if time.time() + seconds + 900 > deadline:
            raise TimeoutError('Complete operation cannot consume original900 closeout')
    hooks.preflight()
    # No allocations until preceding provider evidence is complete and verified.
    refs, bases, previous_native, previous_results = collect_prior(job, registration, prior, hooks.publisher, fixture=fixture)
    if job['phase_kind'] == 'native' and set(refs) != set(MODELS):
        raise ValueError('Native-only phase requires all five qualified diagnostics')
    for key, value in (('JOB.json', job), ('REGISTRATION.json', registration), ('STAGING.json', staging)):
        immutable(directory / key, value)
    if sha(directory / 'STAGING.json') != job['staging_sha256']:
        raise ValueError('Frozen exact prepared staging bytes differ')
    immutable(directory / 'JOB_STARTED.json', dict(job_id=job['job_id'],
        pipeline_id=job['pipeline']['pipeline_id'], deadline_epoch=deadline, reserved_seconds=2400,
        attempted_queries_reserved=16 * len(job['identities']) if job['phase_kind'] == 'diagnostic' else 0))
    attempted, products, outcomes, error = [], {}, [], None
    try:
        ensure(1)
        hooks.reserve_job(directory / 'JOB_STARTED.json', job)
        proof = read(directory / 'JOB_PROVIDER_RECEIPT.json')
        readback(directory / 'JOB_STARTED.json', proof, hooks.publisher,
            generation='b1eval_' + job['job_id'] + '_reserved', pipeline=job['pipeline'], allow_fixture=fixture)
        if job['phase_kind'] == 'diagnostic':
            for model_id in job['identities']:
                if model_id in refs:
                    raise RuntimeError('Already reserved diagnostic; no replay')
                spec = job['diagnostics'][model_id]
                ensure(spec['reserved_seconds'])
                attempted.append(model_id)  # retain full16-query reservation even if staging fails
                hooks.claim_identity('diagnostic', model_id)
                base = Path(hooks.prepare_diagnostic(model_id, job))
                immutable(base / 'DIAGNOSTIC_DISPATCH.json', dict(job_id=job['job_id'],
                    pipeline_id=job['pipeline']['pipeline_id'], model_id=model_id, job_directory=str(directory),
                    deadline_epoch=deadline, reserved_seconds=spec['reserved_seconds'],
                    max_attempted_queries=16, inference_seed=spec['inference_seed']))
                code, child_error = None, None
                try:
                    code = hooks.run([sys.executable, '-B', '-m', __package__ + '.worker', '--base', str(base)],
                                     base, spec['reserved_seconds'])
                except Exception as exc:
                    child_error = dict(type=type(exc).__name__, message=str(exc))
                finished = base / 'DIAGNOSTIC_FINISHED.json'
                immutable(finished, dict(job_id=job['job_id'], model_id=model_id, exit_code=code, error=child_error))
                ref = hooks.persist_diagnostic(base, finished)  # failures and partial34 records retained too
                if child_error or code != 0 or ref is None:
                    raise RuntimeError('Diagnostic incomplete/unknown; reserved16, no replay')
                verify_product(base, ref, job, hooks.publisher, allow_fixture=fixture)
                immutable(base / 'DIAGNOSTIC_DURABLE.json', dict(reference=ref, finished_sha256=sha(finished)))
                products[model_id] = ref
        else:
            matrix = native_matrix(job['pipeline'], registration, refs, previous_native)
            immutable(directory / 'MATRIX_CONTRACT.json', matrix)
            hooks.diagnostic_bases.update(bases)
            native = hooks.native_hooks(matrix, deadline - time.time() - 900)
            for key in job['identities']:
                ensure(850)
                case = matrix['cases'][key]
                if case['disposition'] != 'NOT_RUN_ADMITTED':
                    raise RuntimeError('Retained or previously reserved case; no replay')
                case_dir = directory / 'matrix' / key
                case_dir.mkdir(parents=True, exist_ok=False)
                start = dict(case_id=key, matrix_contract_id=matrix['contract_id'],
                    model_id=case['model_id'], root=case['root'], phase='development',
                    state='ATTEMPT_RESERVED_NO_REPLAY', reserved_native_seconds=250)
                immutable(case_dir / 'STARTED.json', start)
                outcome = dict(start, status='TECHNICAL_UNKNOWN', reason='RESERVATION_OR_WORKER_UNCERTAIN', full_success=None)
                outcomes.append(outcome)  # includes uncertain identity claim/staging
                hooks.claim_identity('native', key)
                base = Path(native.prepare(key, case))
                scope = read(base / 'NATIVE_CONTRACT.json')
                validate_case(base, scope)
                if scope['case_id'] != key or scope['matrix_contract_id'] != matrix['contract_id']:
                    raise ValueError('Prepared wrong native identity')
                reserve = scope['technical_native_seconds_cap'] + scope['audit_seconds'] + scope['pack_seconds']
                if reserve != 250 or len(previous_native) + len(outcomes) > 5:
                    raise ValueError('Original five250-second reservations cannot expand')
                native.reserve(case_dir / 'STARTED.json', base)
                code = native.run([sys.executable, '-m', block_job.NATIVE_MODULE + '.worker', '--base', str(base)], base, 250)
                outcome.update(classify(base, code), exit_code=code)
                immutable(case_dir / 'FINISHED.json', outcome)
                native.persist(base, case_dir / 'FINISHED.json')
                immutable(case_dir / 'DURABLE.json', dict(finished_sha256=sha(case_dir / 'FINISHED.json')))
                if outcome['status'] != 'VALID':
                    raise RuntimeError('First nonvalid native outcome ends pipeline; no replay')
    except Exception as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        previous_queries = sum(16 * len(row['diagnostic_attempts']) for row in previous_results)
        native_reserved = 250 * (len(previous_native) + len(outcomes))
        final = dict(schema='doastra.b1.phased011.phase_result.v1', job_id=job['job_id'],
            pipeline_id=job['pipeline']['pipeline_id'], phase_index=job['phase_index'], phase_kind=job['phase_kind'],
            fixture_only=job['fixture_only'], status='COMPLETE' if error is None else 'UNKNOWN_OR_FAILED_NO_REPLAY',
            error=error, diagnostic_attempts=attempted, diagnostic_refs=products, native_outcomes=outcomes,
            elapsed_seconds=time.time() - began,
            accounting=dict(new_diagnostic_queries_reserved=previous_queries + 16 * len(attempted),
                cumulative_diagnostic_queries_exact=None,
                # Reservations are not observed queries on an incomplete worker.
                cumulative_diagnostic_queries_known_lower_bound=160 + previous_queries + 16 * len(products),
                historical_plus_reserved_native_seconds=job['pipeline']['accounting']['historical_native_seconds'] + native_reserved,
                new_native_seconds_remaining=1250 - native_reserved,
                max_total_native_seconds=job['pipeline']['accounting']['max_total_native_seconds'],
                prior_native_or_gpu_elapsed_seconds_exact=None,
                new_phase_elapsed_seconds_observed=sum(row['elapsed_seconds'] for row in previous_results) + time.time() - began),
            optimizer_updates=0, confirmation_cells_opened=0, scientific_matrix_complete=False)
        immutable(directory / 'JOB_FINISHED.json', final)
        hooks.persist_job(directory, directory / 'JOB_FINISHED.json')
    return final, continuation_reference(directory, job)
