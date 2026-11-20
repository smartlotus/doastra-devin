"""Memory Store/CPU fixtures: zero provider, GPU, credentials or real inference."""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import time
import unittest

from . import contracts as c, evidence as e, runner
from ..job_prepare004 import block_job
from ..job_prepare004.entry_block import immutable, read, sha
from ..job_prepare004.test_block_job import build, registration
from ..native_matrix001.contract import make_scope
from ..native_matrix001.model_diagnostics import CONTRACT_SHA
from ..provider_persistence010.publisher import Publisher
from ..provider_persistence010.hooks import ProviderNativeHooks
from ..provider_persistence010.test_provider import FixtureStore, Response
from ..successor_scope010.scope import build_successor, UNKNOWN_KEY, HISTORICAL_KEY, REMAINING_KEYS


class MemoryStore(FixtureStore):
    fixture_only = True

    def __init__(self, private):
        super().__init__(private)
        self.names = {}
        self.api.request = self.request
        self.api.verify_bytes = self.verify_bytes

    def request(self, method, url, **kwargs):
        if method != 'GET':
            raise AssertionError('Memory fixture never performs provider calls')
        self.api.queries.append(kwargs)
        query = kwargs['params']['q']
        prefix = query.split("name contains '", 1)[1].split("'", 1)[0]
        return Response({'files': [dict(id=key, name=value) for key, value in self.names.items() if prefix in value]})

    def put(self, *args):
        proof = super().put(*args)
        self.names[proof['file_id']] = proof['generation']
        return proof

    def verify_bytes(self, file_id, digest, maximum, output=None):
        raw = self.api.objects[file_id]
        self.api.readbacks.append(file_id)
        if self.api.corrupt:
            raw = b'X' + raw[1:]
        if output:
            for index in range(0, len(raw), 65536):
                output.write(raw[index:index + 65536])
        return len(raw) - int(self.api.wrong_count)


@contextmanager
def operation(*, closeout=False):
    yield


class FixtureHooks(runner.PhaseHooks):
    """Never invokes a subprocess or scientific model; evidence explicitly fixture."""
    fixture_only = True

    def preflight(self):
        pass

    def prepare_diagnostic(self, model_id, job):
        base = self.directory / 'diagnostics' / model_id
        base.mkdir(parents=True, exist_ok=False)
        immutable(base / 'DIAGNOSTIC_PROVENANCE.json', c.provenance(job, model_id))
        self.diagnostic_bases[model_id] = base
        return base

    def run(self, command, base, bound):
        self.commands.append(command)
        base = Path(base)
        if 'phased011.worker' in command[3]:
            model_id = base.name
            if getattr(self, 'fail_child', False):
                return 2
            out = base / 'model_offline16'
            out.mkdir()
            model = self.job['matrix_blueprint']['models'][model_id]
            binding = dict(root=944001, frames=list(range(16)), model_id=model_id,
                model_sha256=model['model_sha256'], stats_sha256=model['shared_stats_sha256'],
                contract_sha256=CONTRACT_SHA)
            immutable(out / 'OPENED.json', binding)
            for index in range(16):
                immutable(out / ('FRAME_%02d_STARTED.json' % index), dict(frame=index, model_sha256=model['model_sha256']))
                immutable(out / ('FRAME_%02d_RESULT.json' % index), dict(frame=index, generated_H16_chunks=1,
                           fixture_only=True, no_actual_model_query=True))
            immutable(out / 'RESULT.json', dict(binding,
                status='OFFLINE_TEACHER_PREFIX16_COMPLETE_NOT_CLOSED_LOOP_EVIDENCE', model_queries=16,
                generated_H16_chunks=16, native_calls=0, optimizer_updates=0,
                row_sha256={str(i): sha(out / ('FRAME_%02d_RESULT.json' % i)) for i in range(16)}))
            immutable(base / 'DIAGNOSTIC_WORKER_RESULT.json', dict(job_id=self.job['job_id'],
                pipeline_id=self.job['pipeline']['pipeline_id'], model_id=model_id,
                inference_seed=self.job['diagnostics'][model_id]['inference_seed'],
                status='OFFLINE16_COMPLETE', error=None, attempted_queries=16, native_calls=0,
                optimizer_updates=0, fixture_only=True))
            return 0
        out = base / 'native'
        out.mkdir()
        if getattr(self, 'native_unknown', False):
            return 0  # missing terminal must remain UNKNOWN even with exit0
        immutable(out / 'WORKER_RESULT.json', dict(status='STUDENT_TRACE_COMMITTED', opened=True, fixture_only=True))
        immutable(out / 'episode.json', dict(full_success=False, termination='CPU_FIXTURE_NO_NATIVE_EXECUTION'))
        (out / 'trace.npz').write_bytes(b'CPU_FIXTURE_NOT_A_SCIENTIFIC_TRAJECTORY')
        immutable(out / 'COMMITTED.json', dict(episode_sha256=sha(out / 'episode.json'), trace_sha256=sha(out / 'trace.npz')))
        immutable(out / 'AUDIT.json', dict(status='INDEPENDENT_STUDENT_ARRAY_AND_CALL_AUDIT_PASS', fixture_only=True))
        return 0

    def native_hooks(self, matrix, remaining_seconds):
        self.matrix = matrix
        return FixtureNative(self)


class FixtureNative(ProviderNativeHooks):
    def prepare(self, key, case):
        parent = self.parent
        base = parent.directory / 'cases' / key
        base.mkdir(parents=True, exist_ok=False)
        for name, value in [('MATRIX_CONTRACT.json', parent.matrix),
                            ('EVALUATION_REGISTRATION.json', parent.registration),
                            ('NATIVE_TEMPLATE.json', read(parent.staging['native_template'])),
                            ('ORIGINAL_SINGLE_SCOPE.json', read(parent.staging['single_scope'])),
                            ('STUDENT_BINDING.json', dict(model=parent.matrix['models'][case['model_id']]))]:
            immutable(base / name, value)
        diagnostic = parent.diagnostic_bases[case['model_id']]
        shutil.copytree(diagnostic / 'model_offline16', base / 'model_offline16')
        ref = parent.matrix['offline16'][case['model_id']]
        target = base / ref['archive_path']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(diagnostic / ref['archive_path'], target)
        scope = make_scope(parent.matrix, parent.registration, key,
                           read(parent.staging['native_template']), read(parent.staging['single_scope']), {})
        immutable(base / 'NATIVE_CONTRACT.json', scope)
        parent.cells[key] = dict(clock_start=parent.clock())
        return base


class PhaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='.phase-fixture-', dir=Path(__file__).parent)
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.reg = registration()
        self.parent = build(registration_=self.reg)
        template = self.base / 'template.json'
        single = self.base / 'single.json'
        immutable(template, dict(task_spec={}, qualification_caps={}, reset_caps={}, step_caps={}, required_native_packages={}))
        immutable(single, dict(student_delivery=dict(caps={}, technical_native_seconds_cap=180, audit_seconds=30, pack_seconds=40)))
        matrix = self.parent['matrix_blueprint']
        matrix['native_template_sha256'], matrix['original_single_scope_sha256'] = sha(template), sha(single)
        c.seal(matrix, 'contract_id')
        c.seal(self.parent, 'job_id')
        terminal = self.base / '009.json'
        immutable(terminal, dict(job_id=self.parent['job_id'], case_keys=list(block_job.block_case_keys()),
            native_outcomes=[dict(case_id=UNKNOWN_KEY, state='ATTEMPT_RESERVED_NO_REPLAY', status='TECHNICAL_UNKNOWN',
                reason='MISSING_WORKER_TERMINAL', reserved_native_seconds=250)],
            receipts=dict(cases={k: dict(started=k == UNKNOWN_KEY, finished=False, durable=False) for k in block_job.block_case_keys()})))
        self.successor = build_successor(self.parent, self.reg, terminal,
            production_sources={'CPU_NEW': 'CPU_SOURCE'}, staging_sha256='CPU_STAGE', cost_evidence_sha256='CPU_COST')
        self.pipeline = c.build_pipeline(self.successor, self.reg, fixture_only=True)
        self.store = MemoryStore(self.base / 'private')
        self.staging = dict(deployment=str(self.base / 'CPU_DEPLOYMENT'), models={}, historical_base='CPU_HISTORY',
            native_template=str(template), single_scope=str(single), max_small_archive_bytes=1 << 20,
            max_result_archive_bytes=16 << 20, min_free_bytes=1, termination_grace_seconds=30)
        immutable(self.base / 'STAGING_TEMPLATE.json', self.staging)
        self.staging_sha = sha(self.base / 'STAGING_TEMPLATE.json')
        self.records, self.hook_list = [], []

    def phase(self, index):
        return c.build_phase(self.pipeline, self.reg, index, staging_sha256=self.staging_sha)

    def hooks(self, job, suffix=''):
        folder = self.base / ('phase_' + str(job['phase_index']) + suffix)
        start = time.time()
        pub = Publisher(self.store, job['job_id'], self.base / ('journal_' + str(job['phase_index']) + suffix), start + 2400, operation)
        hooks = FixtureHooks(job, self.reg, self.staging, folder, started_epoch=start, publisher=pub,
                             supervise=lambda *args, **kwargs: self.fail('No real subprocess permitted'))
        hooks.commands = []
        self.hook_list.append(hooks)
        return hooks

    def execute(self, index, *, prior=None, **options):
        job = self.phase(index)
        hooks = self.hooks(job)
        for key, value in options.items():
            setattr(hooks, key, value)
        final, ref = runner.run(job, self.reg, self.staging, hooks.directory, hooks,
                                prior=self.records if prior is None else prior, fixture=True)
        self.records.append((job, hooks.directory, ref))
        return final, ref, hooks

    def test_candidate_budgets_and_exact_scope_retained(self):
        self.assertEqual(self.pipeline['budget']['status'], 'NOT_ADMITTED')
        self.assertIsNone(self.pipeline['budget']['measured_setup_seconds'])
        self.assertEqual(self.pipeline['budget']['closeout_seconds'], 900)
        self.assertEqual(self.pipeline['budget']['max_job_seconds'], 2400)
        matrix = self.pipeline['successor']['matrix_blueprint']
        self.assertEqual(len(matrix['cases']), 360)
        for key in (UNKNOWN_KEY, HISTORICAL_KEY):
            self.assertEqual(matrix['cases'][key]['disposition'], 'RETAINED_NO_REPLAY')
        self.assertEqual(self.pipeline['accounting']['new_native_seconds_cap'], 1250)

    def test_exact_partition_no_replay_replacement_or_omitted_model(self):
        for db, nb in (([c.MODELS[:-1]], [REMAINING_KEYS]),
                       ([c.MODELS + (c.MODELS[0],)], [REMAINING_KEYS]),
                       ([c.MODELS], [[UNKNOWN_KEY, *REMAINING_KEYS[1:]]])):
            with self.assertRaisesRegex(ValueError, 'partition'):
                c.build_pipeline(self.successor, self.reg, diagnostic_batches=db, native_batches=nb, fixture_only=True)

    def test_budget_cannot_be_marked_admitted_or_closeout_lowered_by_reseal(self):
        for key, value in (('status', 'ADMITTED'), ('closeout_seconds', 800), ('max_job_seconds', 2401),
                           ('measured_admission_seconds', 10)):
            pipeline = deepcopy(self.pipeline)
            pipeline['budget'][key] = value
            c.seal(pipeline, 'pipeline_id')
            with self.assertRaisesRegex(ValueError, 'NOT_ADMITTED'):
                c.validate_pipeline(pipeline, self.reg)

    def test_production_and_fixture_flags_cannot_launch_unmeasured_budget(self):
        job = self.phase(0)
        hooks = self.hooks(job)
        with self.assertRaisesRegex(RuntimeError, 'NOT_ADMITTED'):
            runner.run(job, self.reg, self.staging, hooks.directory, hooks)
        self.assertEqual(self.store.calls, [])
        self.assertFalse((hooks.directory / 'JOB_STARTED.json').exists())
        hooks.fixture_only = False
        with self.assertRaises(RuntimeError):
            runner.run(job, self.reg, self.staging, hooks.directory, hooks, fixture=True)

    def test_diagnostic_products_full34_independent_readback_and_native_consumption(self):
        first, _, producer = self.execute(0)
        self.assertEqual(first['status'], 'COMPLETE', first['error'])
        self.assertEqual(set(first['diagnostic_refs']), set(c.MODELS))
        for model, ref in first['diagnostic_refs'].items():
            base = producer.directory / 'diagnostics' / model
            self.assertEqual(e.verify_product(base, ref, self.phase(0), producer.publisher, allow_fixture=True), ref)
            with tarfile.open(base / ref['archive_path']) as stream:
                self.assertEqual(len([m for m in stream.getmembers() if m.name.startswith('offline_prefix/')]), 34)
        native, _, consumer = self.execute(1)
        self.assertEqual(native['status'], 'COMPLETE', native['error'])
        self.assertEqual([r['case_id'] for r in native['native_outcomes']], list(REMAINING_KEYS))
        self.assertEqual(native['diagnostic_attempts'], [])
        self.assertEqual(len(consumer.commands), 5)
        self.assertTrue(all('native_matrix001.worker' in command[2] for command in consumer.commands))
        self.assertEqual(native['accounting']['new_diagnostic_queries_reserved'], 80)
        self.assertEqual(native['accounting']['cumulative_diagnostic_queries_known_lower_bound'], 240)
        self.assertIsNone(native['accounting']['cumulative_diagnostic_queries_exact'])
        self.assertAlmostEqual(native['accounting']['historical_plus_reserved_native_seconds'], 1597.192362775)
        self.assertEqual(native['accounting']['new_native_seconds_remaining'], 0)

    def test_missing_prior_receipt_blocks_native_before_started_or_child(self):
        self.execute(0)
        job = self.phase(1)
        hooks = self.hooks(job)
        with self.assertRaisesRegex(ValueError, 'preceding'):
            runner.run(job, self.reg, self.staging, hooks.directory, hooks, prior=[], fixture=True)
        self.assertFalse((hooks.directory / 'JOB_STARTED.json').exists())
        self.assertEqual(hooks.commands, [])

    def test_child_failure_retains16_and_no_native_or_retry(self):
        final, ref, hooks = self.execute(0, fail_child=True)
        self.assertEqual(final['status'], 'UNKNOWN_OR_FAILED_NO_REPLAY')
        self.assertEqual(final['accounting']['new_diagnostic_queries_reserved'], 16)
        self.assertEqual(final['accounting']['cumulative_diagnostic_queries_known_lower_bound'], 160)
        self.assertEqual(len(hooks.commands), 1)
        self.assertTrue((hooks.directory / 'closeout/FULL_RESULT.tar').is_file())
        with self.assertRaisesRegex(ValueError, 'incomplete/unknown'):
            e.verify_continuation(hooks.directory, ref, self.phase(0), hooks.publisher, allow_fixture=True)
        with self.assertRaises(FileExistsError):
            runner.run(self.phase(0), self.reg, self.staging, hooks.directory, hooks, fixture=True)

    def test_first_missing_native_terminal_stops_retains250(self):
        self.execute(0)
        final, _, hooks = self.execute(1, native_unknown=True)
        self.assertEqual(final['status'], 'UNKNOWN_OR_FAILED_NO_REPLAY')
        self.assertEqual(len(hooks.commands), 1)
        self.assertEqual(len(final['native_outcomes']), 1)
        self.assertEqual(final['native_outcomes'][0]['status'], 'TECHNICAL_UNKNOWN')
        self.assertEqual(final['accounting']['new_native_seconds_remaining'], 1000)
        self.assertAlmostEqual(final['accounting']['historical_plus_reserved_native_seconds'], 597.192362775)

    def test_corrupted_remote_product_blocks_native_before_started(self):
        self.execute(0)
        job = self.phase(1)
        hooks = self.hooks(job)
        product = self.records[0][1] / 'diagnostics' / c.MODELS[0] / 'model_offline16/PROVIDER_RECEIPT.json'
        proof = read(product)
        self.store.api.objects[proof['file_id']] += b'CORRUPTION'
        with self.assertRaisesRegex(ValueError, 'readback'):
            runner.run(job, self.reg, self.staging, hooks.directory, hooks, prior=self.records, fixture=True)
        self.assertFalse((hooks.directory / 'JOB_STARTED.json').exists())
        self.assertEqual(hooks.commands, [])

    def test_fixture_product_cannot_be_production_evidence(self):
        final, _, hooks = self.execute(0)
        model = c.MODELS[0]
        with self.assertRaisesRegex(ValueError, 'fixture'):
            e.verify_product(hooks.directory / 'diagnostics' / model,
                final['diagnostic_refs'][model], self.phase(0), hooks.publisher)

    def test_foreign_seed_or_producer_reference_rejected(self):
        final, _, hooks = self.execute(0)
        model = c.MODELS[0]
        base = hooks.directory / 'diagnostics' / model
        for key, value in (('inference_seed', -1), ('producer_job_id', '0' * 64), ('pipeline_id', '0' * 64)):
            ref = dict(final['diagnostic_refs'][model], **{key: value})
            with self.assertRaisesRegex(ValueError, 'producer'):
                e.verify_product(base, ref, self.phase(0), hooks.publisher, allow_fixture=True)

    def test_missing_started_record_does_not_pass_summary_only_evidence(self):
        final, _, hooks = self.execute(0)
        model = c.MODELS[0]
        base = hooks.directory / 'diagnostics' / model
        (base / 'model_offline16/FRAME_00_STARTED.json').unlink()
        with self.assertRaises((FileNotFoundError, ValueError)):
            e.verify_product(base, final['diagnostic_refs'][model], self.phase(0), hooks.publisher, allow_fixture=True)

    def test_multiple_native_phases_carry_cumulative_reservations(self):
        self.pipeline = c.build_pipeline(self.successor, self.reg, fixture_only=True,
            native_batches=[[REMAINING_KEYS[0]], list(REMAINING_KEYS[1:])])
        self.execute(0)
        first, _, _ = self.execute(1)
        self.assertEqual(len(first['native_outcomes']), 1)
        second, _, hooks = self.execute(2)
        self.assertEqual(second['status'], 'COMPLETE', second['error'])
        self.assertEqual(len(hooks.commands), 4)
        matrix = read(hooks.directory / 'MATRIX_CONTRACT.json')
        self.assertEqual(matrix['cases'][REMAINING_KEYS[0]]['disposition'], 'RETAINED_NO_REPLAY')
        self.assertEqual(matrix['budget']['max_new_native_seconds'], 1000)
        self.assertAlmostEqual(matrix['budget']['historical_native_seconds'], 597.192362775)
        self.assertEqual(second['accounting']['new_native_seconds_remaining'], 0)

    def test_new_vm_staging_cannot_replay_a_claimed_diagnostic_identity(self):
        self.execute(0)
        self.staging['cpu_fixture_instance'] = 'different VM staging must not reset identity'
        immutable(self.base / 'RETRY_STAGING.json', self.staging)
        self.staging_sha = sha(self.base / 'RETRY_STAGING.json')
        job = self.phase(0)
        hooks = self.hooks(job, suffix='_cold_retry')
        final, _ = runner.run(job, self.reg, self.staging, hooks.directory, hooks, fixture=True)
        self.assertEqual(final['status'], 'UNKNOWN_OR_FAILED_NO_REPLAY')
        self.assertIn('Existing provider job objects', final['error']['message'])
        self.assertEqual(hooks.commands, [])
        self.assertEqual(final['diagnostic_refs'], {})

    def test_uncertain_identity_claim_blocks_retry_with_original_journal(self):
        job = self.phase(0)
        hooks = self.hooks(job)
        self.store.fail = True
        with self.assertRaisesRegex(RuntimeError, 'uncertain'):
            hooks.claim_identity('diagnostic', c.MODELS[0])
        self.store.fail = False
        with self.assertRaisesRegex(RuntimeError, 'UNCERTAIN'):
            hooks.claim_identity('diagnostic', c.MODELS[0])
        self.assertEqual(hooks.commands, [])

    def test_diagnostic_partitions_carry_once_and_native_still_requires_all_five(self):
        self.pipeline = c.build_pipeline(self.successor, self.reg, fixture_only=True,
            diagnostic_batches=[list(c.MODELS[:2]), list(c.MODELS[2:])])
        first, _, h0 = self.execute(0)
        second, _, h1 = self.execute(1)
        native, _, h2 = self.execute(2)
        self.assertEqual(len(h0.commands), 2)
        self.assertEqual(len(h1.commands), 3)
        self.assertEqual(len(h2.commands), 5)
        self.assertEqual(set(first['diagnostic_refs']) | set(second['diagnostic_refs']), set(c.MODELS))
        self.assertEqual(native['status'], 'COMPLETE', native['error'])
        self.assertEqual(native['accounting']['new_diagnostic_queries_reserved'], 80)

    def test_duplicate_started_member_rejected_after_real_memory_readback(self):
        final, _, hooks = self.execute(0)
        model = c.MODELS[0]
        source = hooks.directory / 'diagnostics' / model
        base = self.base / 'duplicate_archive_fixture'
        shutil.copytree(source, base)
        ref = deepcopy(final['diagnostic_refs'][model])
        archive = base / ref['archive_path']
        with tarfile.open(archive, 'a') as stream:
            stream.add(base / 'model_offline16/FRAME_00_STARTED.json', arcname='offline_prefix/FRAME_00_STARTED.json')
        store = MemoryStore(self.base / 'duplicate_private')
        pub = Publisher(store, self.phase(0)['job_id'], self.base / 'duplicate_journal', time.time() + 2400, operation)
        proof = pub.publish(archive, 'offline_' + model, 16 << 20)
        receipt = base / 'model_offline16/PROVIDER_RECEIPT.json'
        receipt.write_text(json.dumps(proof, indent=2), encoding='utf8')
        ref['provider_receipt_sha256'] = sha(receipt)
        with self.assertRaisesRegex(ValueError, 'Complete34'):
            e.verify_product(base, ref, self.phase(0), pub, allow_fixture=True)
        self.assertGreaterEqual(len(store.api.readbacks), 2)

    def test_local_tier_spoof_cannot_be_carried_as_provider_ref(self):
        final, _, hooks = self.execute(0)
        model = c.MODELS[0]
        base = self.base / 'local_spoof_fixture'
        shutil.copytree(hooks.directory / 'diagnostics' / model, base)
        ref = deepcopy(final['diagnostic_refs'][model])
        receipt = base / 'model_offline16/PROVIDER_RECEIPT.json'
        proof = read(receipt)
        proof.update(provider_persisted=False, tier_actual='LOCAL_FILESYSTEM_FULL_BYTE_SHA256_READBACK')
        receipt.write_text(json.dumps(proof), encoding='utf8')
        ref['provider_receipt_sha256'] = sha(receipt)
        before = len(self.store.api.readbacks)
        with self.assertRaisesRegex(ValueError, 'provider identity'):
            e.verify_product(base, ref, self.phase(0), hooks.publisher, allow_fixture=True)
        self.assertEqual(len(self.store.api.readbacks), before)

    def test_readback_keeps_original900_closeout(self):
        final, _, hooks = self.execute(0)
        model = c.MODELS[0]
        base = hooks.directory / 'diagnostics' / model
        hooks.publisher.deadline = time.time() + 1199
        before = len(self.store.api.readbacks)
        with self.assertRaisesRegex(TimeoutError, 'preserve900'):
            e.verify_product(base, final['diagnostic_refs'][model], self.phase(0), hooks.publisher, allow_fixture=True)
        self.assertEqual(len(self.store.api.readbacks), before)

    def test_output_directory_cannot_modify_frozen_deployment(self):
        job = self.phase(0)
        start = time.time()
        pub = Publisher(self.store, job['job_id'], self.base / 'invalid_journal', start + 2400, operation)
        invalid = Path(self.staging['deployment']) / 'forbidden_run'
        with self.assertRaisesRegex(ValueError, 'immutable input'):
            FixtureHooks(job, self.reg, self.staging, invalid, started_epoch=start,
                         publisher=pub, supervise=lambda *a, **k: 0)
        self.assertFalse(invalid.exists())

    def test_direct_worker_cannot_bypass_not_admitted_gate(self):
        from . import worker
        final, _, hooks = self.execute(0)
        base = hooks.directory / 'diagnostics' / c.MODELS[0]
        before = sha(base / 'DIAGNOSTIC_WORKER_RESULT.json')
        with self.assertRaisesRegex(RuntimeError, 'NOT_ADMITTED'):
            worker.main(base)
        self.assertEqual(sha(base / 'DIAGNOSTIC_WORKER_RESULT.json'), before)
        self.assertFalse((base / 'DIAGNOSTIC_CHILD_STARTED.json').exists())


if __name__ == '__main__':
    unittest.main()
