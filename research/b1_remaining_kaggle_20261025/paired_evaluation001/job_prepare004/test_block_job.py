"""Fixture tests for the bounded six-cell B1 development block.

No provider, network, GPU, MuJoCo or real root. The 360-cell fixture is built
from the *real* registration and the *real* 360 exposure decisions so that the
frozen `validate_matrix`/`validate_job` run for real; only byte identities that
belong to the packet (models, deployment, staging) are labelled `fixture`.
"""
from copy import deepcopy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import block_job, entry_block

ROOT = Path(__file__).resolve().parents[4]
REGISTRATION = ROOT / '.runtime/b1_remaining_kaggle_20261025/original_inputs001/EVALUATION_REGISTRATION.json'
EXPOSURES = (ROOT / 'reports/b1_remaining_kaggle_20261025/paired_evaluation001/execution_wrapper002'
                   '/exposure_review001/EXPOSURE_DECISIONS.json')
HISTORICAL_REF = dict(result_sha256='fixture-historical', provider_receipt_sha256='fixture-historical-receipt',
                      persistence_kind='ARCHIVE_MEMBER', archive_prefix='offline_prefix',
                      archive_path='model_offline16/PROVIDER_ARCHIVE.tar')


def registration():
    return entry_block.read(REGISTRATION)


def blueprint(budget=None, offline=True):
    """A structurally complete 360-cell matrix; identities are fixture strings."""
    from research.b1_remaining_kaggle_20261025.paired_evaluation001.prepare import matrix
    reg = registration()
    decisions = entry_block.read(EXPOSURES)
    cases = {}
    for row in matrix(reg):
        key = row['model_id'] + '_root' + str(row['root'])
        decision = decisions[key]
        cases[key] = dict(row, disposition=decision['disposition'], inference_seed=decision['inference_seed'],
                          exposure_evidence_sha256='fixture-exposure-evidence',
                          model_sha256=decision['model_sha256'])
    models = {}
    for seed in block_job.SEEDS:
        for dose in block_job.DOSES:
            model = f'dose{dose}_seed{seed}'
            identity = cases[model + '_root' + str(block_job.ROOT)]['model_sha256']
            models[model] = dict(item=dict(id=model, dose=dose, seed=seed), model_sha256=identity,
                                 shared_stats_sha256='fixture-shared-stats', data_contract_id='fixture-data',
                                 inference_contract_id='fixture-inference')
    contract = dict(schema='doastra.b1.native_matrix.v1', status='FROZEN_ADMITTED_MATRIX',
                    registration_contract_id=reg['contract_id'], cases=cases, models=models,
                    checkpoint_sha256={model: 'fixture-checkpoint' for model in models},
                    native_source_files={},
                    execution_deployment=dict(contract_id='fixture-execution', manifest_sha256='fixture-manifest'),
                    analysis_sha256='fixture-analysis', native_template_sha256='fixture-template',
                    original_single_scope_sha256='fixture-single',
                    historical_cost_evidence_sha256='fixture-cost',
                    budget=dict(block_job.MATRIX_BUDGET if budget is None else budget),
                    offline16={block_job.HISTORICAL: deepcopy(HISTORICAL_REF)} if offline else {})
    contract['contract_id'] = block_job.digest({k: v for k, v in contract.items() if k != 'contract_id'})
    return contract


def diagnostic_shas():
    from research.b1_remaining_kaggle_20261025.paired_evaluation001.native_matrix001 import (diagnostic_worker,
                                                                                           model_diagnostics)
    return dict(diagnostic_worker_sha256=entry_block.sha(diagnostic_worker.__file__),
                diagnostic_source_sha256=entry_block.sha(model_diagnostics.__file__))


def build(contract=None, *, diagnostics=None, registration_=None, **overrides):
    values = dict(historical_reference=deepcopy(HISTORICAL_REF), diagnostics=diagnostics or block_job.diagnostics(),
                  staging_sha256='fixture-staging', production_sources={'fixture.module': 'fixture-sha'},
                  registration=registration_)
    values.update(diagnostic_shas())
    values.update(overrides)
    return block_job.build_block_job(contract or blueprint(), **values)


def reseal(job):
    job.pop('job_id', None)
    job['job_id'] = block_job.digest(job)
    return job


def hooks(job=None, *, clock=None, supervise=None, base=None):
    job = job or build()
    staging = dict(deployment=str(Path(base or tempfile.gettempdir()) / 'deployment'),
                   models={model: str(Path(base or tempfile.gettempdir()) / 'models' / model)
                           for model in block_job.MODELS},
                   historical_base=str(Path(base or tempfile.gettempdir()) / 'historical'),
                   termination_grace_seconds=30, max_result_archive_bytes=10 * 1024 ** 2,
                   native_template='fixture-template', single_scope='fixture-single',
                   teacher_contract='fixture-teacher', teacher_root='fixture-teacher-root', python='python')
    return entry_block.LocalBlockHooks(job, registration(), staging, Path(base) / 'run',
                                       started_epoch=entry_block.time.time(), clock=clock or (lambda: 0.0),
                                       supervise=supervise or (lambda *a, **k: 0))


class BlockJobTests(unittest.TestCase):
    def test_digest_matches_frozen_adapter_and_job_is_deterministic(self):
        from research.b1_cloud_eval_20261021.adapter import digest as frozen
        sample = {'schema': 'x', 'nested': {'b': [1, 2.5, None], 'a': 'z'}, 'list': [dict(k=1)]}
        self.assertEqual(block_job.digest(sample), frozen(sample))
        contract = blueprint()
        first, second = build(contract), build(contract)
        self.assertEqual(first['job_id'], second['job_id'])
        self.assertEqual(first, second)
        # job_id is over content only: a different diagnostic seed changes it.
        other = dict(block_job.diagnostics())
        other[block_job.DIAGNOSTIC_MODELS[0]] = dict(other[block_job.DIAGNOSTIC_MODELS[0]], inference_seed=1941002)
        self.assertNotEqual(build(contract, diagnostics=other)['job_id'], first['job_id'])
        # Reordering is digest-safe: the blueprint contract_id survives it.
        self.assertEqual(first['matrix_blueprint']['contract_id'], contract['contract_id'])

    def test_exactly_six_cells_root941000_six_models(self):
        from research.b1_remaining_kaggle_20261025.paired_evaluation001.native_matrix001.contract import validate_matrix
        contract = blueprint()
        rows = validate_matrix(contract, registration())          # frozen: 6/1500 is an admissible budget
        self.assertEqual(len(rows), 360)
        job = build(contract, registration_=registration())       # frozen validate_job runs inside
        prefix = block_job.verify_block(job)
        cases = job['matrix_blueprint']['cases']
        self.assertEqual(len(cases), 360)
        self.assertEqual(set(cases), set(contract['cases']))
        self.assertEqual(list(list(cases)[:6]), list(prefix))
        self.assertEqual(tuple(prefix), block_job.block_case_keys())
        opened = [cases[key] for key in prefix]
        self.assertEqual({case['root'] for case in opened}, {block_job.ROOT})
        self.assertEqual([case['model_id'] for case in opened], list(block_job.MODELS))
        self.assertEqual(set(job['matrix_blueprint']['models']), set(block_job.MODELS))
        self.assertTrue(all(case['disposition'] == 'NOT_RUN_ADMITTED' for case in opened))
        self.assertEqual(job['matrix_blueprint']['budget'], block_job.MATRIX_BUDGET)
        self.assertEqual(job['budget'], block_job.JOB_BUDGET)
        # exactly six reserved cells consume 1500 s, and a seventh cannot fit.
        self.assertEqual(6 * block_job.CELL_RESERVED_SECONDS, int(block_job.MATRIX_BUDGET['max_new_native_seconds']))
        self.assertGreater(7 * block_job.CELL_RESERVED_SECONDS, block_job.MATRIX_BUDGET['max_new_native_seconds'])
        # 941001 (historical failure) is deferred, never opened in this block.
        self.assertNotIn('dose30_seed886101_root941001', prefix)
        self.assertEqual(cases['dose30_seed886101_root941001']['disposition'], 'RETAINED_NO_REPLAY')
        # Mirror execution.run_phase:73-87 exactly (skip retained, stop at the caps).
        used = count = 0
        executed = []
        for case in cases.values():
            if case['phase'] != 'development' or case['disposition'] == 'RETAINED_NO_REPLAY':
                continue
            if count + 1 > job['matrix_blueprint']['budget']['max_new_cases'] or \
                    used + block_job.CELL_RESERVED_SECONDS > job['matrix_blueprint']['budget']['max_new_native_seconds']:
                break
            used += block_job.CELL_RESERVED_SECONDS
            count += 1
            executed.append(case)
        self.assertEqual([case['model_id'] for case in executed], list(block_job.MODELS))
        self.assertEqual({case['root'] for case in executed}, {block_job.ROOT})
        self.assertEqual(used, int(block_job.MATRIX_BUDGET['max_new_native_seconds']))

    def test_subset_matrix_and_tampered_declarations_rejected(self):
        job = build(registration_=registration())
        broken = deepcopy(job)
        broken['matrix_blueprint']['cases'].pop(next(iter(broken['matrix_blueprint']['cases'])))
        reseal(broken)
        with self.assertRaisesRegex(ValueError, 'prefix, not a subset'):
            block_job.verify_block(broken)
        moved = deepcopy(job)
        moved['matrix_blueprint']['cases'] = dict(reversed(list(moved['matrix_blueprint']['cases'].items())))
        reseal(moved)
        with self.assertRaisesRegex(ValueError, 'prefix is not'):
            block_job.verify_block(moved)
        spec = block_job.spec_block()
        block_job.verify_spec_block(spec)
        inflated = deepcopy(spec)
        inflated['matrix_budget']['max_new_cases'] = 119
        with self.assertRaisesRegex(ValueError, 'matrix budget'):
            block_job.verify_spec_block(inflated)

    def test_freeze_block_is_deterministic_and_never_rewritten(self):
        with tempfile.TemporaryDirectory() as td:
            first = block_job.freeze_block(Path(td))
            self.assertEqual(len(first['written']), 2)
            second = block_job.freeze_block(Path(td))
            self.assertEqual(second['written'], [])
            self.assertEqual(first['sha256'], second['sha256'])
            block = json.loads((Path(td) / 'BLOCK001.json').read_text(encoding='utf8'))
            self.assertEqual(block['root_set'], [block_job.ROOT])
            self.assertEqual(block['cells'], 6)
            self.assertEqual(sorted(block['models']), sorted(block_job.MODELS))
            self.assertFalse(block['receipts']['provider_persisted_receipts'])
            self.assertIn('D5_LOCAL_RECEIPTS_ONLY', json.dumps(block['deviations']))
            (Path(td) / 'SPEC_BLOCK.json').write_text('{"tampered": true}', encoding='utf8')
            with self.assertRaisesRegex(FileExistsError, 'refusing to rewrite'):
                block_job.freeze_block(Path(td))


class EntryBlockTests(unittest.TestCase):
    def test_rejects_preexisting_case_receipt(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / 'run'
            key = block_job.block_case_keys()[2]
            (run / 'matrix' / key).mkdir(parents=True)
            (run / 'matrix' / key / 'STARTED.json').write_text('{"state": "ATTEMPT_RESERVED_NO_REPLAY"}')
            self.assertEqual(entry_block.case_receipts(run), {key: ['STARTED.json']})
            with self.assertRaisesRegex(RuntimeError, 'no replay'):
                entry_block.block_preflight(run)
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / 'run'
            run.mkdir()
            (run / 'JOB_STARTED.json').write_text('{}')
            with self.assertRaisesRegex(RuntimeError, 'Existing evaluation attempt'):
                entry_block.block_preflight(run)
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / 'run'
            run.mkdir()
            (run / 'STOP').touch()
            with self.assertRaisesRegex(RuntimeError, 'STOP'):
                entry_block.block_preflight(run)

    def test_no_replay_on_uncertain_state(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            run = base / 'run'
            key = block_job.block_case_keys()[0]
            # STARTED without DURABLE is the uncertain state: the block refuses.
            (run / 'matrix' / key).mkdir(parents=True)
            (run / 'matrix' / key / 'STARTED.json').write_text('{}')
            self.assertEqual(entry_block.case_receipts(run), {key: ['STARTED.json']})
            with self.assertRaises(RuntimeError):
                entry_block.block_preflight(run)
            # The reservation receipt is exclusive: a second attempt cannot be written.
            case = base / key
            case.mkdir()
            (case / 'NATIVE_CONTRACT.json').write_text(json.dumps(
                dict(technical_native_seconds_cap=180, audit_seconds=30, pack_seconds=40, root=block_job.ROOT,
                     model_sha256='fixture-model', model_id=block_job.MODELS[0])))
            started = case / 'STARTED.json'
            started.write_text(json.dumps(dict(reserved_native_seconds=250)))
            local = hooks(base=str(base))
            native = local.native_hooks(dict(contract_id='fixture-contract'), 0)
            local.cells[key] = dict(clock_start=0.0)
            native.reserve(started, case)
            self.assertTrue((case / 'STUDENT_DISPATCH_LOCAL_RECEIPT.json').exists())
            receipt = json.loads((case / 'STUDENT_DISPATCH_LOCAL_RECEIPT.json').read_text(encoding='utf8'))
            self.assertFalse(receipt['provider_persisted'])
            self.assertEqual(receipt['tier_actual'], entry_block.LOCAL_TIER)
            self.assertEqual(receipt['bytes'], (case / 'STUDENT_DISPATCH.json').stat().st_size)
            with self.assertRaises(FileExistsError):
                native.reserve(started, case)

    def test_stop_is_terminal(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            local = hooks(base=str(base))
            local.matrix = dict(contract_id='fixture-contract')
            (Path(local.directory) / 'STOP').touch()
            with self.assertRaisesRegex(RuntimeError, 'STOP_NO_REPLAY'):
                local.run(['python', '-c', 'pass'], base / 'case', 250)
            job = build()
            with self.assertRaisesRegex(RuntimeError, 'STOP_NO_REPLAY'):
                local.reserve_job(base / 'JOB_STARTED.json', job)
            stopped = block_job.result_record(mode='execute', job=job,
                                              error=dict(type='RuntimeError', message='STOP_NO_REPLAY'))
            self.assertEqual(stopped['status'], 'STOP_NO_REPLAY')
            self.assertFalse(stopped['provider_persisted_receipts'])
            self.assertFalse(stopped['admission_claimed'])
            self.assertEqual(stopped['confirmation_cells_opened'], 0)
            unknown = block_job.result_record(mode='execute', job=job, final=dict(
                status='JOB_STOPPED_OR_UNKNOWN_NO_REPLAY', error=dict(type='RuntimeError', message='child unknown')))
            self.assertEqual(unknown['status'], 'JOB_STOPPED_OR_UNKNOWN_NO_REPLAY')

    def test_cell_wall_enforced(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            now = {'t': 0.0}
            local = hooks(base=str(base), clock=lambda: now['t'])
            case = base / block_job.block_case_keys()[0]
            native = local.native_hooks(dict(contract_id='fixture-contract'), 0)
            key = case.name
            case.mkdir()
            (case / 'NATIVE_CONTRACT.json').write_text(json.dumps(
                dict(technical_native_seconds_cap=180, audit_seconds=30, pack_seconds=40, root=block_job.ROOT,
                     model_sha256='fixture-model', model_id=block_job.MODELS[0])))
            started = case / 'STARTED.json'
            started.write_text('{}')
            local.cells[key] = dict(clock_start=0.0)
            local.case_of[str(case.resolve())] = key
            # The 250 s reservation still fits the 850 s wall ...
            now['t'] = 600.0
            native.reserve(started, case)
            # ... but one more second plus the child bound no longer does.
            now['t'] = 601.0
            with self.assertRaisesRegex(TimeoutError, 'wall'):
                native.run(['python', '-c', 'pass'], case, 250)
            now['t'] = 900.0
            with self.assertRaisesRegex(TimeoutError, 'wall'):
                native.run(['python', '-c', 'pass'], case, 250)
            # A cell that overshoots the wall keeps its evidence but gets no receipt.
            overshoot = hooks(base=str(base), clock=lambda: 900.0)
            over = overshoot.native_hooks(dict(contract_id='fixture-contract'), 0)
            overshoot.cells[key] = dict(clock_start=0.0)
            finished = case / 'FINISHED.json'
            finished.write_text(json.dumps(dict(status='VALID')))
            with self.assertRaisesRegex(TimeoutError, 'wall exceeded'):
                over.persist(case, finished)
            self.assertTrue((case / 'native_delivery' / 'FULL_RESULT.tar').exists())
            self.assertFalse((case / 'NATIVE_LOCAL_RECEIPT.json').exists())

    def test_local_reservation_satisfies_frozen_gate_and_stays_marked_local(self):
        with tempfile.TemporaryDirectory() as td:
            local = hooks(base=td)
            run = Path(local.directory)
            for name in ('JOB.json', 'REGISTRATION.json', 'STAGING.json'):
                (run / name).write_text('{}')
            started = run / 'JOB_STARTED.json'
            started.write_text(json.dumps(dict(job_id='fixture', deadline_epoch=1.0, reserved_seconds=9900,
                                               attempted_queries_reserved=80)))
            local.reserve_job(started, build())
            from research.b1_remaining_kaggle_20261025.paired_evaluation001.native_matrix001.evaluation_job \
                import verify_reservation
            verify_reservation(run)  # the frozen gate accepts the *local* record
            receipt = json.loads((run / 'JOB_PROVIDER_RECEIPT.json').read_text(encoding='utf8'))
            self.assertFalse(receipt['provider_persisted'])
            self.assertIsNone(receipt['provider'])
            self.assertEqual(receipt['tier_actual'], entry_block.LOCAL_TIER)
            self.assertIn('NOT_A_PROVIDER_RECEIPT', receipt['claim'])
            self.assertEqual(receipt['bytes'], started.stat().st_size)
            self.assertEqual(receipt['sha256'], entry_block.sha(started))
            self.assertTrue((run / 'JOB_SCOPE.tar').exists())

    def test_diagnostic_archive_uses_the_frozen_member_layout(self):
        import tarfile
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / 'model_offline16_base'
            out = base / 'model_offline16'
            out.mkdir(parents=True)
            names = ['OPENED.json', 'RESULT.json'] + [f'FRAME_{i:02d}_{kind}.json'
                                                      for i in range(16) for kind in ('STARTED', 'RESULT')]
            for name in names:
                (out / name).write_text(json.dumps(dict(name=name)))
            local = hooks(base=td)
            finished = base / 'DIAGNOSTIC_FINISHED.json'
            finished.write_text('{}')
            ref = local.persist_diagnostic(base, finished)
            self.assertEqual(ref['persistence_kind'], 'ARCHIVE_MEMBER')
            self.assertEqual(ref['archive_prefix'], 'offline_prefix')
            self.assertFalse(ref['provider_persisted'])
            with tarfile.open(base / ref['archive_path']) as stream:
                members = {member.name: member for member in stream.getmembers()}
                for name in names:
                    member = members['offline_prefix/' + name]
                    self.assertEqual(member.size, (out / name).stat().st_size)
            receipt = json.loads((out / 'PROVIDER_RECEIPT.json').read_text(encoding='utf8'))
            self.assertFalse(receipt['provider_persisted'])
            self.assertEqual(receipt['tier_actual'], entry_block.LOCAL_TIER)

    def test_environment_and_provider_store_refuse_closed(self):
        outer = dict(runtime=dict(versions={'torch': '2.10.0+cu128', 'mujoco': '3.17.0'},
                                  lerobot_source_hashes={}))
        contract = dict(required_native_packages={'mujoco': '3.3.7'})
        try:
            entry_block.verify_environment(outer, contract)
        except ValueError as exc:
            self.assertRegex(str(exc), 'CPython3.13|version differs')
        else:
            self.fail('Pinned environment must not accept different interpreter/version pins')
        available, reason = entry_block.provider_store_available({})
        self.assertFalse(available)
        self.assertIn('B1_EXCHANGE_BASE', reason)
        with tempfile.TemporaryDirectory() as td:
            available, reason = entry_block.provider_store_available({'B1_EXCHANGE_BASE': td})
            self.assertFalse(available)
            self.assertIn('JOB_CONFIG.json', reason)
            Path(td, 'JOB_CONFIG.json').write_text('{}')
            Path(td, 'private').mkdir()
            Path(td, 'private/access.json').write_text('{}')
            self.assertEqual(entry_block.provider_store_available({'B1_EXCHANGE_BASE': td})[0], True)
        with tempfile.TemporaryDirectory() as td:
            local = hooks(base=td)
            (Path(local.directory) / 'JOB_STARTED.json').write_text(json.dumps(dict(deadline_epoch=1e18)))
            with self.assertRaisesRegex(ValueError, 'extend'):
                local.reserve_job(Path(local.directory) / 'JOB_STARTED.json', build())


if __name__ == '__main__':
    unittest.main()
