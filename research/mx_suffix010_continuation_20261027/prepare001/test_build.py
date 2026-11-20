import json
from pathlib import Path
import shutil
import tempfile
import unittest
from .build import install_successor, materialize_training, read, write, ADDED, sha

ROOT = Path(__file__).resolve().parents[3]
BUNDLE = ROOT / '.runtime/mx_suffix010_continuation_20261027/prepare001/build001/bundle'
OUT = ROOT / 'reports/mx_suffix010_continuation_20261027/prepare001'


class BuilderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=OUT)
        self.base = Path(self.temp.name)

    def tearDown(self): self.temp.cleanup()

    def prepared_fixture(self):
        # Explicit CPU fixture, never labelled as a real cloud preparation.
        prep = self.base / 'fixture_preparation'; prep.mkdir()
        package = prep / 'package'; package.mkdir()
        plan = read(BUNDLE / 'package/MX_ENVIRONMENT.json')
        for name in list(plan['files']) + ['MX_ENVIRONMENT.json']:
            target = package / name; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BUNDLE / 'package' / name, target)
        (prep / 'control').mkdir()
        execution = {'status': 'PREPARATION_EXITED', 'returncode': 0, 'group_closed': True, 'fixture_only': True}
        prepared = {'package': str(package.resolve()), 'environment_plan_sha256': sha(package / 'MX_ENVIRONMENT.json'), 'fixture_only': True}
        write(prep / 'control/EXIT.json', execution)
        write(prep / 'control/GROUP_CLOSED.json', {'live_group_members': [], 'fixture_only': True})
        write(prep / 'PREPARED_INPUTS.json', prepared)
        write(prep / 'CLOUD_PREPARATION_FINAL.json', {'status': 'MX_CLOUD_INPUTS_PREPARED', 'prepared': prepared, 'execution': execution, 'fixture_only': True})
        return prep

    def test_missing_sources_appended_without_changing_original(self):
        prep = self.prepared_fixture()
        before = sha(prep / 'CLOUD_PREPARATION_FINAL.json')
        result = install_successor(BUNDLE, prep)
        self.assertEqual(before, sha(prep / 'CLOUD_PREPARATION_FINAL.json'))
        self.assertTrue(set(ADDED) <= set(result['added']))
        self.assertTrue((prep / 'package/MX_EXECUTION_PACKET.json').exists())
        with self.assertRaises(ValueError): install_successor(BUNDLE, prep)

    def test_existing_byte_drift_refused_before_additions(self):
        prep = self.prepared_fixture()
        (prep / 'package/MX_CONTRACT.json').write_text('fixture corruption')
        with self.assertRaises(ValueError): install_successor(BUNDLE, prep)
        self.assertFalse((prep / 'package' / ADDED[0]).exists())

    def test_wrong_checkpoint_bytes_never_make_training_output(self):
        bad = self.base / 'bad.pt'; bad.write_bytes(b'fixture-not-a-checkpoint')
        target = self.base / 'training'
        with self.assertRaises(ValueError): materialize_training(BUNDLE, bad, bad, target)
        self.assertFalse(target.exists())


if __name__ == '__main__': unittest.main()
