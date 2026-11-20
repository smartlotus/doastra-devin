import copy
import unittest
from unittest.mock import patch

from . import integrate as m


class IntegrationTest(unittest.TestCase):
    def test_actual_bindings_preserve_unknown_and_block(self):
        packet = m.inspect()
        self.assertEqual(len(packet['scope']['outstanding_units']), 18)
        self.assertEqual(packet['scope']['safely_executable_units'], [])
        self.assertFalse(packet['preserved_budget']['prior_native_residual_is_currently_available'])
        with self.assertRaisesRegex(RuntimeError, 'UNKNOWN012'):
            m.require_dispatchable(packet)

    def test_zero_declaration_does_not_clear_unknown(self):
        assessment = m.read(m.ROOT/m.ASSESSMENT)
        terminal = dict(status='FAILED_WRAPPER_REQUIRES_ROOT_RECONCILIATION', terminal_provider_commit=False,
                        new_optimizer_updates=0, wrapper_execution_closed=True, provider_release_verified=True)
        result = m.derive_scope(assessment, terminal)
        self.assertEqual(result['safely_executable_units'], [])
        self.assertEqual(result['actual012_exposure'], 'UNKNOWN')

    def test_source_or_terminal_digest_drift_rejected(self):
        original = m.digest
        for target in ['source002/upload/vm_runner.py', 'error_outputs001/files/MX_SUFFIX012_EVIDENCE.json']:
            with self.subTest(target=target):
                def changed(path):
                    return '0'*64 if str(path).replace('\\','/').endswith(target) else original(path)
                with patch.object(m, 'digest', side_effect=changed), self.assertRaises(ValueError):
                    m.inspect()

    def test_new_terminal_output_requires_reassessment(self):
        original = m.read
        def changed(path):
            result = original(path)
            if str(path).replace('\\','/').endswith('error_outputs001/RESULT.json'):
                result = copy.deepcopy(result)
                result['files'].append(dict(fileName='NATIVE_BUDGET.json'))
            return result
        with patch.object(m, 'read', side_effect=changed), self.assertRaisesRegex(ValueError, 'New output evidence'):
            m.inspect()


if __name__ == '__main__':
    unittest.main()
