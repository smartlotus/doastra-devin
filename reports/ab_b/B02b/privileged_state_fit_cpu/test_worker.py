"""Mock orchestration only: no optimizers, fitting, real packet or cloud calls."""
import copy
from contextlib import ExitStack
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
RGB = HERE.parent / 'rgb_context_fit_cpu'
sys.path.insert(0, str(RGB))
loader = importlib.util.spec_from_file_location('rgb_worker', RGB / 'worker.py')
common = importlib.util.module_from_spec(loader)
sys.modules['rgb_worker'] = common
loader.loader.exec_module(common)
sys.path.insert(0, str(HERE))
import worker as oracle


def summary(train, validation):
    return {p: dict(windows=n, physical_xy_mae_mm=value,
                    normalized_predictions_sha256=('a' if p == 'train' else 'b')*64)
            for p, n, value in (('train', 945, train), ('validation', 223, validation))}


def spec():
    return dict(contract_id='new-contract', seeds=oracle.SEEDS.copy(), input_packet={'sha256': 'p'*64},
        limits=dict(optimizer_updates=2000, presentations=32000, **dict.fromkeys(oracle.ZERO_COUNTS, 0)),
        matched_control=dict(contract_id=oracle.CONTROL_ID, torch_version='2.11.0+cpu', numpy_version='2.1.3',
            compact=dict(bytes=100, sha256='c'*64), endpoints=[dict(seed=seed, initial=summary(10, 20),
                final=summary(2, 3), sampler_batches_sha256=str(i)*64, parameters=138252)
                for i, seed in enumerate(oracle.SEEDS)]))


def ledger():
    return dict(counts=dict(optimizer_updates=0, **dict.fromkeys(oracle.ZERO_COUNTS, 0)),
                presentations=0, optimizer_attempts=0, pending=None)


class MockRun:
    def __init__(self, *, final=(1.8, 2.8), mismatch_seed=None, mismatch_hash=False,
                 sampler_mismatch=False, count_delta=0, pending=False):
        self.final, self.mismatch_seed = final, mismatch_seed
        self.mismatch_hash, self.sampler_mismatch = mismatch_hash, sampler_mismatch
        self.count_delta, self.pending = count_delta, pending

    def __enter__(self):
        self.stack = ExitStack()
        def mock(name, **kwargs):
            return self.stack.enter_context(patch.object(common, name, **kwargs))
        self.stack.enter_context(patch.object(common.torch, '__version__', '2.11.0+cpu'))
        self.stack.enter_context(patch.object(common.np, '__version__', '2.1.3'))
        for name in ('set_num_threads', 'set_num_interop_threads', 'use_deterministic_algorithms'):
            self.stack.enter_context(patch.object(common.torch, name))
        self.stack.enter_context(patch.object(common.torch.cuda, 'is_initialized', return_value=False))
        data = dict(conditions=common.np.zeros((1168, 278), dtype='float32'),
            labels=common.np.zeros((1168, 6, 2), dtype='float32'),
            train=common.np.arange(1168) < 945, ancestors=common.np.zeros(1168, dtype='int64'),
            minimum=[0, 0], span=[1, 1])
        self.inputs = mock('inputs', return_value=data)
        self.head = mock('CachedActionHead')
        self.head.return_value.parameters.return_value = [common.torch.empty(141324)]
        self.fit = mock('fit', side_effect=self.fit_result)
        self.train = mock('train', side_effect=self.train_result)
        self.write = mock('write')
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def fit_result(self, model, x, y, train, ancestors, output, tag, guard):
        result = summary(*(self.final if tag.endswith('_FINAL') else (10, 20)))
        if tag == f'ORACLE_STATE_{self.mismatch_seed}_INITIAL':
            if self.mismatch_hash:
                result['validation']['normalized_predictions_sha256'] = 'f'*64
            else:
                result['train']['physical_xy_mae_mm'] += 1e-8
        return result

    def train_result(self, model, x, y, indices, seed, binding, output, tag, guard, state, *, total):
        assert total == 1000 and binding['arm'] == 'ORACLE_STATE'
        assert binding['matched_control_contract'] == oracle.CONTROL_ID
        assert len(indices) == 945 and tag == f'ORACLE_STATE_{seed}'
        state['counts']['optimizer_updates'] += 1000 + self.count_delta
        state['presentations'] += 16000
        state['optimizer_attempts'] += 1000
        state['pending'] = {} if self.pending else None
        digest = str(oracle.SEEDS.index(seed))*64
        return dict(step=1000, presentations=16000,
                    sampler_batches_sha256='f'*64 if self.sampler_mismatch else digest,
                    checkpoint=dict(path='mock-only.pt', bytes=0, sha256='0'*64))


class WorkerTests(unittest.TestCase):
    def invoke(self, value=None, state=None):
        return oracle.run(spec() if value is None else value, Path('unused'), Path('unused'),
                          lambda: None, ledger() if state is None else state)

    def test_fixed_gate_pass_and_exact_complete_dose(self):
        state = ledger()
        with MockRun() as mocked:
            result = self.invoke(state=state)
            self.assertEqual(result['decision'], 'PRIVILEGED_STATE_FIT_SIGNAL_ONLY')
            self.assertEqual([r['arm'] for r in result['endpoints']], ['ORACLE_STATE']*2)
            self.assertEqual(mocked.train.call_count, 2)
            self.assertEqual(mocked.head.call_count, 2)
            self.assertEqual(mocked.write.call_count, 2)
            self.assertEqual(state['counts']['optimizer_updates'], 2000)
            self.assertEqual(state['presentations'], 32000)
            self.assertEqual(result['matched_control'], spec()['matched_control'])
            self.assertFalse(result['deployment_information_admitted'])
            self.assertEqual(result['diagnostic_scope'], 'privileged_state_upper_reference')

    def test_fixed_gate_failures_do_not_select_or_retry(self):
        for final, failed in (((2.2, 2.8), 'train_retention'), ((1.8, 3.0), 'diagnostic'),
                              ((10., 20.), 'all_improve')):
            with self.subTest(final=final), MockRun(final=final) as mocked:
                result = self.invoke()
                self.assertEqual(result['decision'], 'CLOSE_THIS_PRIVILEGED_STATE_FIT_RECIPE')
                self.assertTrue(all(not row[failed] for row in result['checks']))
                self.assertEqual(mocked.train.call_count, 2)

    def test_version_mismatch_rejected_before_inputs_or_training(self):
        for name in ('torch_version', 'numpy_version'):
            value = spec()
            value['matched_control'][name] = 'wrong'
            with self.subTest(name=name), MockRun() as mocked:
                with self.assertRaisesRegex(ValueError, 'runtime version'):
                    self.invoke(value)
                mocked.inputs.assert_not_called()
                mocked.head.assert_not_called()
                mocked.train.assert_not_called()

    def test_second_seed_initial_mismatch_prevents_all_training(self):
        for mismatch_hash in (False, True):
            with self.subTest(hash=mismatch_hash), MockRun(mismatch_seed=oracle.SEEDS[1],
                                                        mismatch_hash=mismatch_hash) as mocked:
                with self.assertRaisesRegex(ValueError, 'initial parity'):
                    self.invoke()
                self.assertEqual(mocked.fit.call_count, 2)
                mocked.train.assert_not_called()

    def test_sampler_mismatch_withholds_final_and_endpoint(self):
        with MockRun(sampler_mismatch=True) as mocked:
            with self.assertRaisesRegex(ValueError, 'sampler'):
                self.invoke()
            self.assertEqual(mocked.fit.call_count, 2)
            self.assertEqual(mocked.train.call_count, 1)
            mocked.write.assert_not_called()

    def test_complete_count_and_fresh_ledger_guards(self):
        for arguments in (dict(count_delta=-1), dict(pending=True)):
            with self.subTest(arguments=arguments), MockRun(**arguments):
                with self.assertRaisesRegex(ValueError, 'complete privileged'):
                    self.invoke()
        state = ledger()
        state['counts']['optimizer_updates'] = 1
        with MockRun() as mocked:
            with self.assertRaisesRegex(ValueError, 'fresh zero-work'):
                self.invoke(state=state)
            mocked.train.assert_not_called()
        value = spec()
        value['limits']['optimizer_updates'] = 4000
        with MockRun() as mocked:
            with self.assertRaisesRegex(ValueError, 'fixed dose'):
                self.invoke(value)
            mocked.train.assert_not_called()

    def test_cloud_adapter_restores_original_run_even_on_failure(self):
        original = common.run
        def wrapped(value):
            self.assertIs(common.run, oracle.run)
            raise RuntimeError('mock packaging failure')
        with patch.object(common, 'cloud_job', side_effect=wrapped):
            with self.assertRaisesRegex(RuntimeError, 'mock packaging'):
                oracle.cloud_job(spec())
        self.assertIs(common.run, original)


if __name__ == '__main__':
    unittest.main(verbosity=2)
