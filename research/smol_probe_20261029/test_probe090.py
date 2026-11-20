"""Offline tests for probe090's safety properties.

The probe itself can only run inside an admitted Linux CPython 3.13 job, but the
properties that make its claims meaningful are testable here: overlay-bound
imports, refusal on version/metadata/receipt/transport deviation, the write-once
and sorted-key rules, the contract's exact tree-digest algorithm, and the network
audit guard that turns 'network_requests: 0' from a literal into an observation.
Nothing here constructs or loads a model.
"""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.smol_probe_20261029 import probe090 as probe

CONTRACT = probe.contract()


def good_receipt(source_sha, contract_sha, overlay_digest=None):
    import time
    return {'authorized': True, 'contract_sha256': contract_sha,
            'probe_source_sha256': source_sha,
            'interpreter_path': '/usr/bin/python3.13',
            'overlay_tree_digest': overlay_digest or ('0' * 64),
            'wall_seconds': CONTRACT['budget']['wall_clock']['probe_inner_alarm_seconds'],
            'expiry_epoch': time.time() + 300,
            'model_constructions': 0, 'forwards': 0, 'optimizer_updates': 0}


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=str(
            Path(__file__).resolve().parents[2] / '.runtime'))
        self.root = Path(self.temp.name)
        self.overlay = self.root / 'overlay'
        self.overlay.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def test_refuses_import_resolving_outside_overlay(self):
        foreign = types.ModuleType('transformers')
        foreign.__file__ = str(self.root.parent / 'site-packages' / 'transformers.py')
        with self.assertRaises(probe.Refuse) as caught:
            probe.require_overlay(self.overlay, 'transformers', foreign)
        self.assertEqual(caught.exception.code, 'IMPORT_OUTSIDE_OVERLAY')

    def test_accepts_import_inside_overlay(self):
        inside = self.overlay / 'transformers' / '__init__.py'
        inside.parent.mkdir()
        inside.write_text('')
        module = types.ModuleType('transformers')
        module.__file__ = str(inside)
        self.assertTrue(probe.require_overlay(self.overlay, 'transformers', module)
                        .endswith('__init__.py'))

    def test_version_mismatch_is_refused(self):
        module = types.ModuleType('tokenizers')
        module.__version__ = '0.13.2'
        with self.assertRaises(probe.Refuse) as caught:
            probe.check_version('tokenizers', module, '0.22.2')
        self.assertEqual(caught.exception.code, 'VERSION_MISMATCH')
        self.assertEqual(caught.exception.observed['expected'], '0.22.2')

    def test_digest_matches_the_contract_algorithm(self):
        """Re-implement O5 from the contract prose and require agreement.

        Compared against the probe's own helper this would be circular, so the
        expected value is computed here from the documented shape only.
        """
        import hashlib
        (self.overlay / 'b.whl').write_bytes(b'two')
        (self.overlay / 'a' / 'c.py').parent.mkdir()
        (self.overlay / 'a' / 'c.py').write_text('x')
        records = []
        for path in sorted(p for p in self.overlay.rglob('*') if p.is_file()):
            raw = path.read_bytes()
            records.append([str(path.relative_to(self.overlay)).replace('\\', '/'),
                            len(raw), hashlib.sha256(raw).hexdigest()])
        expected = hashlib.sha256(
            json.dumps(records, separators=(',', ':')).encode('utf-8')).hexdigest()
        self.assertEqual(probe.overlay_digest(self.overlay), expected)

    def test_digest_changes_with_content_not_only_names(self):
        (self.overlay / 'a.whl').write_bytes(b'one')
        first = probe.overlay_digest(self.overlay)
        (self.overlay / 'a.whl').write_bytes(b'two')
        second = probe.overlay_digest(self.overlay)
        self.assertNotEqual(first, second)
        (self.overlay / 'b.whl').write_bytes(b'one')
        self.assertNotEqual(second, probe.overlay_digest(self.overlay))

    def test_write_once_never_overwrites(self):
        target = self.root / 'PROBE.json'
        self.assertEqual(probe.write_once(target, {'a': 1}), target.stat().st_size)
        with self.assertRaises(probe.Refuse) as caught:
            probe.write_once(target, {'a': 2})
        self.assertEqual(caught.exception.code, 'ARTIFACT_EXISTS')
        self.assertEqual(json.loads(target.read_text(encoding='utf-8')), {'a': 1})

    def test_json_is_canonical_sorted(self):
        rendered = probe.dumps({'b': 1, 'a': {'d': 2, 'c': 3}})
        self.assertLess(rendered.index('"a"'), rendered.index('"b"'))
        self.assertLess(rendered.index('"c"'), rendered.index('"d"'))

    def test_network_guard_records_and_raises(self):
        observations = []
        hook = probe.install_network_guard(observations)
        with self.assertRaises(probe.Refuse) as caught:
            hook('socket.connect', (object(), ('127.0.0.1', 80)))
        self.assertEqual(caught.exception.code, 'NETWORK_ATTEMPTED')
        self.assertEqual(len(observations), 1)
        self.assertEqual(observations[0]['event'], 'socket.connect')

    def test_network_guard_ignores_unrelated_events(self):
        observations = []
        hook = probe.install_network_guard(observations)
        hook('cpu_config', ('x86',))
        hook('import_hooks.entry', ('module', 'hook'))
        self.assertEqual(observations, [])

    def test_network_audit_event_raises_in_this_process(self):
        probe.install_network_guard([])
        with self.assertRaises(probe.Refuse) as caught:
            sys.audit('socket.connect', object(), ('127.0.0.1', 80))
        self.assertEqual(caught.exception.code, 'NETWORK_ATTEMPTED')
        sys.audit('doastra.internal', 'unrelated event must not raise')

    def test_refusal_payload_cannot_collide_with_its_arguments(self):
        """Four refusal sites once passed detail=/observed= as payload keys.

        With ordinary parameters those collide and raise TypeError at the refusal
        site, so the classified failure becomes a crash on the admitted VM. The
        signature keeps code and message positional-only instead of relying on the
        call sites avoiding three reserved words.
        """
        import inspect
        parameters = inspect.signature(probe.Refuse.__init__).parameters
        for name in ('code', 'message'):
            self.assertIs(parameters[name].kind, inspect.Parameter.POSITIONAL_ONLY,
                          name + ' must stay positional-only')
        for key in ('code', 'message', 'detail', 'observed'):
            refusal = probe.Refuse('X', 'the message', **{key: 'payload'})
            self.assertEqual(refusal.code, 'X', 'collision on ' + key)
            self.assertEqual(refusal.detail, 'the message', 'collision on ' + key)
            self.assertEqual(refusal.observed[key], 'payload')

    def test_receipt_deviations_each_refuse(self):
        source_sha, contract_sha = 'a' * 64, 'b' * 64
        cases = []
        wrong_contract = good_receipt(source_sha, 'c' * 64)
        cases.append((wrong_contract, 'RECEIPT_BINDING'))
        missing = good_receipt(source_sha, contract_sha)
        del missing['interpreter_path']
        cases.append((missing, 'RECEIPT_INCOMPLETE'))
        stale = good_receipt(source_sha, contract_sha)
        stale['expiry_epoch'] = stale['expiry_epoch'] - 6000
        cases.append((stale, 'RECEIPT_EXPIRY'))
        far_future = good_receipt(source_sha, contract_sha)
        far_future['expiry_epoch'] = far_future['expiry_epoch'] + 5000
        cases.append((far_future, 'RECEIPT_EXPIRY'))
        for name in ('model_constructions', 'forwards', 'optimizer_updates'):
            bad = good_receipt(source_sha, contract_sha)
            bad[name] = 1
            cases.append((bad, 'RECEIPT_COUNTER'))
        bad_budget = good_receipt(source_sha, contract_sha)
        bad_budget['wall_seconds'] = 3600
        cases.append((bad_budget, 'RECEIPT_BUDGET'))
        unauthorized = good_receipt(source_sha, contract_sha)
        unauthorized['authorized'] = False
        cases.append((unauthorized, 'RECEIPT_UNAUTHORIZED'))
        for receipt, code in cases:
            with self.subTest(code=code):
                with self.assertRaises(probe.Refuse) as caught:
                    probe.check_receipt(receipt, CONTRACT, contract_sha, source_sha)
                self.assertEqual(caught.exception.code, code)
        probe.check_receipt(good_receipt(source_sha, contract_sha), CONTRACT,
                            contract_sha, source_sha)

    def test_transport_inventory_and_hashes_are_checked(self):
        transport = self.root / 'transport'
        transport.mkdir()
        (transport / 'extra.txt').write_text('x')
        for wheel in CONTRACT['frozen_inputs']['wheels']:
            (transport / wheel['filename']).write_bytes(b'placeholder')
        with self.assertRaises(probe.Refuse) as caught:
            probe.read_transport(transport, CONTRACT)
        self.assertEqual(caught.exception.code, 'MOUNT_HASH_MISMATCH')
        (transport / 'extra.txt').unlink()
        (transport / 'docopt-0.6.2-py2.py3-none-any.whl').unlink()
        with self.assertRaises(probe.Refuse) as caught:
            probe.read_transport(transport, CONTRACT)
        self.assertEqual(caught.exception.code, 'MOUNT_INVENTORY')

    def test_cuda_visibility_is_a_refusal(self):
        torch_module = types.ModuleType('torch')
        torch_module.cuda = types.SimpleNamespace(
            is_available=lambda: True, is_initialized=lambda: False)
        with self.assertRaises(probe.Refuse) as caught:
            probe.check_cuda(torch_module)
        self.assertEqual(caught.exception.code, 'CUDA_OBSERVED')
        with self.assertRaises(probe.Refuse) as caught:
            probe.check_cuda(None)
        self.assertEqual(caught.exception.code, 'TORCH_ABSENT')
        quiet = types.ModuleType('torch')
        quiet.cuda = types.SimpleNamespace(is_available=lambda: False,
                                           is_initialized=lambda: False)
        self.assertEqual(probe.check_cuda(quiet), {'available': False, 'initialized': False})

    def test_stop_file_refuses_before_the_next_stage(self):
        stop = self.root / 'STOP'
        probe.require_stop_absent(None)
        probe.require_stop_absent(stop)
        stop.write_text('')
        with self.assertRaises(probe.Refuse) as caught:
            probe.require_stop_absent(stop)
        self.assertEqual(caught.exception.code, 'STOP_PRESENT')

    def test_stage_cap_refuses_only_after_its_budget(self):
        now = __import__('time').monotonic()
        probe.check_stage_cap({'imports': 60}, 'imports', now)
        with self.assertRaises(probe.Refuse) as caught:
            probe.check_stage_cap({'config': 10}, 'config', now - 11.0)
        self.assertEqual(caught.exception.code, 'STAGE_TIMEOUT')

    def test_declared_constants_are_read_from_the_contract(self):
        """The probe must not keep its own copy of the frozen values."""
        for name in ('PINS', 'DECLARED', 'STAGE_CAPS'):
            self.assertFalse(hasattr(probe, name), 'probe re-duplicates ' + name)
        assertions = probe.operation(CONTRACT, 'O7')['assertions']
        self.assertEqual(len(assertions), 7)
        self.assertEqual(assertions['resize_imgs_with_padding'], [512, 512])
        self.assertEqual(
            assertions['vlm_model_name'], 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct')
        self.assertEqual({w['name']: w['version'] for w in
                          CONTRACT['frozen_inputs']['wheels']},
                         {'transformers': '4.57.6', 'tokenizers': '0.22.2',
                          'num2words': '0.5.14', 'docopt': '0.6.2'})
        self.assertEqual(probe.operation(CONTRACT, 'O7')['parameter_shapes'],
                         'NOT_EVALUATED_NO_FROZEN_CHECKPOINT')

    def test_probe_source_never_claims_model_work(self):
        source = Path(probe.__file__).read_text(encoding='utf-8')
        controls = {'from_pretrained(': 'model = SmolVLAPolicy.from_pretrained(path)',
                    '.forward(': 'out = policy.select_action(batch).forward(x)',
                    'optimizer.step(': 'for group in optimizer.param_groups: optimizer.step()',
                    'SmolVLAPolicy(': 'policy = SmolVLAPolicy(config)',
                    'load_state_dict(': 'policy.load_state_dict(state)',
                    'safetensors': 'base = "model.safetensors"'}
        for phrase in controls:
            self.assertNotIn(phrase, source, 'probe must not contain ' + phrase)
        for phrase, sample in controls.items():
            self.assertIn(phrase, sample, 'positive control: scanner is blind to ' + phrase)
        self.assertIn('make_smolvla_pre_post_processors', source)
        self.assertIn('processor_factory_called', source)

    def test_run_probe_entry_path_refuses_on_a_bad_receipt(self):
        """Drive the real run_probe: its admission gate must fire before any import."""
        contract_path = probe.CONTRACT_PATH
        receipt = self.root / 'ROOT_RECEIPT.json'
        write = probe.write_once(receipt, {'authorized': False})
        with self.assertRaises(probe.Refuse) as caught:
            probe.run_probe(self.overlay, self.root / 'out', self.root / 'transport',
                            contract_path, receipt)
        self.assertEqual(caught.exception.code, 'RECEIPT_UNAUTHORIZED')
        self.assertEqual(write, receipt.stat().st_size)

    def test_missing_overlay_module_is_a_refusal_not_a_traceback(self):
        """With a valid receipt but no admitted overlay here, failure must be typed."""
        contract_path = probe.CONTRACT_PATH
        receipt = self.root / 'ROOT_RECEIPT.json'
        probe.write_once(receipt, good_receipt(probe.sha(Path(probe.__file__)),
                                               probe.sha(contract_path)))
        try:
            probe.run_probe(self.overlay, self.root / 'out', self.root / 'transport',
                            contract_path, receipt)
        except probe.Refuse as refusal:
            self.assertIn(refusal.code, {'IMPORT_FAILED', 'IMPORT_OUTSIDE_OVERLAY',
                                         'VERSION_MISMATCH', 'STOP_PRESENT'})
            print('run_probe refused on this host with ' + refusal.code)
        else:
            self.fail('run_probe passed on a host with no admitted overlay')

    @unittest.skipUnless(sys.platform == 'win32', 'platform guard is the Windows case')
    def test_unix_only_measurement_refuses_cleanly_here(self):
        with self.assertRaises(probe.Refuse) as caught:
            probe.peak_rss_bytes()
        self.assertEqual(caught.exception.code, 'PLATFORM_UNSUPPORTED')
        with self.assertRaises(probe.Refuse) as caught:
            probe.arm_inner_alarm(120)
        self.assertEqual(caught.exception.code, 'PLATFORM_UNSUPPORTED')

    def test_seal_binds_inputs_and_stays_write_once(self):
        output = self.root / 'out'
        output.mkdir()
        record = {'contract_sha256': 'b' * 64, 'receipt_sha256': 'c' * 64,
                  'contract_status': CONTRACT['status'],
                  'overlay_tree_digest': 'd' * 64, 'transport': {}}
        binding = probe.seal(record, output, CONTRACT)
        self.assertEqual(binding['probe_sha256'], probe.sha(output / 'PROBE.json'))
        self.assertEqual(binding['probe_source_sha256'], probe.sha(Path(probe.__file__)))
        self.assertFalse(binding['model_constructed'])
        self.assertFalse(binding['provider_release_verified'])
        self.assertEqual(sorted(p.name for p in output.iterdir()),
                         ['PROBE.json', 'PROBE_SHA256.json'])
        with self.assertRaises(probe.Refuse):
            probe.seal(record, output, CONTRACT)


if __name__ == '__main__':
    unittest.main()
