import json
from pathlib import Path
import tempfile
import unittest
from research.act_time_kaggle_20261026.prepare import ROOT, digest, units, inspect_run, environment, EXPECTED_PYTHON, prepare

CONTRACT = ROOT / '.runtime/kaggle_adapter_20261024/act_time_packet_bound024/CONTRACT_METADATA_BOUND.json'


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.contract = json.loads(CONTRACT.read_text())
        self.work = tempfile.TemporaryDirectory(dir=ROOT / 'reports/act_time_kaggle_20261026')
        self.folder = Path(self.work.name)

    def tearDown(self):
        self.work.cleanup()

    def test_empty_does_not_create_ledger(self):
        result = inspect_run(self.folder, self.contract)
        self.assertEqual(sum(r['status'] == 'NOT_RUN' for r in result['rows']), 36)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_unknown_open_stays_unknown(self):
        unit = units(self.contract)[0]
        directory = self.folder / 'episodes' / digest(unit['id'])
        directory.mkdir(parents=True)
        (directory / 'OPEN.json').write_text(json.dumps(dict(unit=unit['id'], contract_sha256=digest(self.contract))))
        self.assertEqual(inspect_run(self.folder, self.contract)['rows'][0]['status'], 'UNKNOWN_OPEN_NO_REPLAY')

    def test_wrong_resume_identity_rejected(self):
        (self.folder / 'CONTRACT.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Resume contract'):
            inspect_run(self.folder, self.contract)

    def test_cpu_pass_never_grants_scientific_admission(self):
        path = self.folder / 'cpu.json'
        row = dict(status='CPU_INTERPRETER_STDLIB_PASS_NOT_SCIENTIFIC_ADMISSION',
                   identity=dict(python=EXPECTED_PYTHON), model_calls=0, native_simulation_calls=0,
                   gpu_calls=0, qualification_calls=0)
        path.write_text(json.dumps(row))
        result = environment(path)
        self.assertEqual(result['status'], 'EXACT_CPU_RUNTIME_PASS')
        self.assertFalse(result['scientific_admission'])
        row['identity']['python'] = '3.13.15'
        path.write_text(json.dumps(row))
        self.assertEqual(environment(path)['status'], 'ENVIRONMENT_NOT_ACCEPTED')

    def test_real_consumption_cannot_be_reset(self):
        paths = [ROOT / f'reports/kaggle_adapter_20261024/act_time_output{n}/act_time_result{n}' for n in ('032', '035')]
        result = prepare(CONTRACT, paths)
        self.assertEqual(result['observed_model_loads'], 2)
        self.assertEqual(result['original_model_load_allowance'], 1)
        self.assertFalse(result['can_launch'])
        self.assertEqual([r['qualification_state'] for r in result['historical_runs']], ['OPEN_NO_RESULT_NO_REPLAY'] * 2)


if __name__ == '__main__':
    unittest.main()
