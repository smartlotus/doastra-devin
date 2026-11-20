"""Offline tests for CONTRACT090's O1-O5 run script.

The install itself only runs inside an admitted Linux job, so these cover the
decision logic that must be able to go red here: the admission refusal, mount
inventory, disk floor, base-invariance proof, RECORD check and overlay identity.
"""
import json
from pathlib import Path
import tempfile
import unittest

from research.smol_probe_20261029 import probe090, run090


class RunTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=str(Path(__file__).resolve().parents[2]
                                                        / '.runtime'))
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_admission_gate_is_load_bearing(self):
        """CONTRACT090 is still a draft, so O1-O5 must refuse rather than proceed."""
        receipt = self.root / 'ROOT_RECEIPT.json'
        receipt.write_text(json.dumps({'authorized': True}), encoding='utf-8')
        with self.assertRaises(probe090.Refuse) as caught:
            run090.admit(receipt)
        self.assertEqual(caught.exception.code, 'CONTRACT_NOT_ADMITTED')
        self.assertEqual(caught.exception.observed['status'],
                         'DRAFT_NOT_FROZEN_NOT_ADMITTED_NOT_EXECUTED')

    def test_base_pin_matches_the_contract_it_cites(self):
        document = probe090.contract()
        recorded = document['frozen_inputs']['base_environment_manifest']
        self.assertEqual(run090.EXPECTED_BASE_MANIFEST_SHA, recorded['sha256'])
        self.assertTrue(run090.ROOT_BASE_MANIFEST.is_file())
        self.assertEqual(probe090.sha(run090.ROOT_BASE_MANIFEST), recorded['sha256'])
        self.assertEqual(recorded['bytes'], run090.ROOT_BASE_MANIFEST.stat().st_size)

    def test_mount_member_list_has_not_drifted_from_the_contract(self):
        filenames = [w['filename'] for w in probe090.contract()['frozen_inputs']['wheels']]
        self.assertEqual(sorted(run090.MOUNTED_MEMBERS), sorted(['overlay.lock'] + filenames))

    def test_check_mount_rejects_wrong_bytes_and_missing_members(self):
        mount = self.root / 'mount'
        mount.mkdir()
        wheels = probe090.contract()['frozen_inputs']['wheels']
        for wheel in wheels:
            (mount / wheel['filename']).write_bytes(b'placeholder')
        (mount / 'overlay.lock').write_bytes(b'-r x\n')
        with self.assertRaises(probe090.Refuse) as caught:
            run090.check_mount(mount)
        self.assertEqual(caught.exception.code, 'MOUNT_HASH_MISMATCH')
        (mount / 'docopt-0.6.2-py2.py3-none-any.whl').unlink()
        with self.assertRaises(probe090.Refuse) as caught:
            run090.check_mount(mount)
        self.assertEqual(caught.exception.code, 'MOUNT_INVENTORY')

    def test_check_disk_requires_an_absent_target_and_reports_the_floor(self):
        budget = probe090.contract()['budget']['disk']
        present = self.root / 'overlay'
        present.mkdir()
        with self.assertRaises(probe090.Refuse) as caught:
            run090.check_disk(present)
        self.assertEqual(caught.exception.code, 'TARGET_EXISTS')
        absent = present.parent / 'not-yet'
        result = run090.check_disk(absent)
        self.assertEqual(result['required_bytes'], budget['free_bytes_required_before_install'])
        self.assertEqual(result['retained_floor_bytes'], budget['retained_free_bytes_floor_after_install'])
        self.assertGreaterEqual(result['free_bytes_before_install'],
                                budget['free_bytes_required_before_install'])

    def test_invariance_detects_drift_replacement_and_leakage(self):
        document = probe090.contract()
        frozen = {'versions': {'numpy': '2.1.0', 'pillow': '11.0.0'}}
        preserved = document['frozen_inputs']['base_environment_manifest']['preserved_exact_versions']
        good_base = dict(preserved, **frozen['versions'])
        good_after = dict(good_base)
        proof = run090.invariance(good_base, good_after, frozen)
        self.assertEqual(proof['base_names_compared'], 2)
        drifted = dict(good_after, numpy='2.0.0')
        with self.assertRaises(probe090.Refuse) as caught:
            run090.invariance(good_base, drifted, frozen)
        self.assertEqual(caught.exception.code, 'BASE_DRIFT')
        replaced = dict(good_after)
        replaced['torchvision'] = '0.24.0'
        with self.assertRaises(probe090.Refuse) as caught:
            run090.invariance(good_base, replaced, frozen)
        self.assertEqual(caught.exception.code, 'EIGHT_CHANGED')
        leaked = dict(good_after, transformers='4.57.6')
        with self.assertRaises(probe090.Refuse) as caught:
            run090.invariance(good_base, leaked, frozen)
        self.assertEqual(caught.exception.code, 'OVERLAY_LEAKED_INTO_BASE')
        with self.assertRaises(probe090.Refuse) as caught:
            run090.invariance(good_base, dict(good_base, numpy=None), frozen)
        self.assertIn(caught.exception.code, ('BASE_DRIFT', 'EIGHT_CHANGED'))

    def test_records_check_requires_every_listed_file_to_exist(self):
        target = self.root / 'overlay'
        info = target / 'transformers-4.57.6.dist-info'
        info.mkdir(parents=True)
        (target / 'transformers').mkdir()
        (target / 'transformers' / '__init__.py').write_text('')
        (info / 'RECORD').write_text('transformers/__init__.py,,\n', encoding='utf-8')
        self.assertEqual(run090.records_check(target)['transformers-4.57.6.dist-info']['listed'], 1)
        (info / 'RECORD').write_text('transformers/__init__.py,,\ntransformers/gone.py,,\n',
                                     encoding='utf-8')
        with self.assertRaises(probe090.Refuse) as caught:
            run090.records_check(target)
        self.assertEqual(caught.exception.code, 'RECORD_MISMATCH')
        (info / 'RECORD').unlink()
        with self.assertRaises(probe090.Refuse) as caught:
            run090.records_check(target)
        self.assertEqual(caught.exception.code, 'RECORD_ABSENT')

    def test_overlay_identity_counts_rejects_the_wrong_distribution_set(self):
        target = self.root / 'overlay'
        target.mkdir()
        (target / 'transformers-4.57.6.dist-info').mkdir()
        with self.assertRaises(probe090.Refuse) as caught:
            run090.overlay_identity(target)
        self.assertEqual(caught.exception.code, 'OVERLAY_INVENTORY')
        for name in ('tokenizers-0.22.2.dist-info', 'num2words-0.5.14.dist-info',
                     'docopt-0.6.2.dist-info'):
            (target / name).mkdir()
        (target / 'transformers.py').write_text('')
        result = run090.overlay_identity(target)
        self.assertEqual(len(result['distributions']), 4)
        self.assertEqual(result['files'], 1)
        self.assertEqual(len(result['tree_digest']), 64)

    def test_stop_file_blocks_before_a_mutating_stage(self):
        stop = self.root / 'STOP'
        run090.require_stop_absent(None)
        run090.require_stop_absent(stop)
        stop.write_text('')
        with self.assertRaises(probe090.Refuse) as caught:
            run090.require_stop_absent(stop)
        self.assertEqual(caught.exception.code, 'STOP_PRESENT')

    def test_interpreter_gate_refuses_off_the_admitted_platform(self):
        with self.assertRaises(probe090.Refuse) as caught:
            run090.check_interpreter()
        self.assertEqual(caught.exception.code, 'ENVIRONMENT')
        self.assertIn(caught.exception.observed['system'], ('Linux', 'Windows', 'Darwin'))


    def test_install_timeout_is_classified_rather_than_crashing(self):
        import subprocess
        mount = self.root / 'mount'
        mount.mkdir()
        (mount / 'overlay.lock').write_text('', encoding='utf-8')

        def timeout_runner(argv, **kwargs):
            raise subprocess.TimeoutExpired(argv, 300)

        with self.assertRaises(probe090.Refuse) as caught:
            run090.install(mount, self.root / 'target', self.root / 'INSTALL.log',
                           runner=timeout_runner)
        self.assertEqual(caught.exception.code, 'RETRIEVAL_TIMEOUT')

        def crash_runner(argv, **kwargs):
            raise OSError('WinError 10048 ephemeral port exhausted')

        with self.assertRaises(probe090.Refuse) as caught:
            run090.install(mount, self.root / 'target2', self.root / 'INSTALL2.log',
                           runner=crash_runner)
        self.assertEqual(caught.exception.code, 'RETRIEVAL_FAILED')
        self.assertFalse((self.root / 'INSTALL.log').exists())

    def test_argv_is_the_single_frozen_offline_invocation(self):
        captured = {}

        def recorder(argv, **kwargs):
            captured['argv'] = argv
            captured['timeout'] = kwargs.get('timeout')
            return type('R', (), {'returncode': 1, 'stdout': '', 'stderr': ''})()

        mount = self.root / 'mount'
        mount.mkdir()
        (mount / 'overlay.lock').write_text('', encoding='utf-8')
        with self.assertRaises(probe090.Refuse) as caught:
            run090.install(mount, self.root / 'target', self.root / 'INSTALL.log',
                           runner=recorder)
        self.assertEqual(caught.exception.code, 'INSTALL_FAILED')
        argv = captured['argv']
        for flag in ('--no-index', '--no-deps', '--no-compile', '--require-hashes',
                     '--no-cache-dir'):
            self.assertIn(flag, argv)
        self.assertEqual([a for a in argv if a == 'install'], ['install'])
        self.assertEqual(captured['timeout'],
                         probe090.contract()['budget']['wall_clock']['install_seconds_max'])


if __name__ == '__main__':
    unittest.main()
