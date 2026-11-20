"""Attempt 002 request identity: derivation evidence, structure gates, no drift.

Every test here is offline. The packet, the existing private-overlay readback
receipt and attempt 001's closed journal are read-only inputs.
"""
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from research.b1_objective017_deployment import request as request001
from research.b1_objective017_deployment.notebook import build
from research.b1_objective017_deployment.overlay import BASE, REF
from research.b1_objective017_deployment.revision002 import notebook002, request002

# What the provider actually named attempt 001, recorded twice today:
# the attempt 001 journal's SAVE_RESPONSE.json and request.ACTUAL_DERIVED_SLUG.
PAIR001_TITLE = 'Doastra B1 Objective017 Uniform vs dx4 Pair001'
PAIR001_OBSERVED_SLUG = 'doastra-b1-objective017-uniform-vs-dx4-pair001'
ORIGINAL_FROZEN_KERNEL = 'lotus30/doastra-b1-objective017-pair001'


class Request002Tests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(notebook002.READBACK.is_file(), 'local readback receipt required')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.notebook = self.root/'objective017_pair002.ipynb'
        build(BASE/'packet001', self.notebook)

    def mutated(self, mutate):
        """Write a copy of the accepted notebook with one structural change."""
        target = self.root/'variant.ipynb'
        value = json.loads(self.notebook.read_bytes())
        mutate(value)
        target.write_text(json.dumps(value), encoding='utf-8')
        return target

    # --- the derived slug rule ------------------------------------------------
    def test_derived_slug_rule_reproduces_the_observed_pair001_slug(self):
        self.assertEqual(request002.derive_slug(PAIR001_TITLE), PAIR001_OBSERVED_SLUG)
        saved = json.loads((request002.PAIR001_JOURNAL/'SAVE_RESPONSE.json').read_bytes())
        self.assertEqual(request002.derive_ref(PAIR001_TITLE),
                         'lotus30/' + PAIR001_OBSERVED_SLUG)
        self.assertEqual(saved['ref'].removeprefix('/code/'),
                         'lotus30/' + PAIR001_OBSERVED_SLUG)
        self.assertEqual(request001.ACTUAL_DERIVED_SLUG, 'lotus30/' + PAIR001_OBSERVED_SLUG)
        evidence = request002.verify_derivation_rule()
        self.assertEqual(evidence['provider_response']['kernel_id'], 141511588)
        self.assertEqual(evidence['derived_attempt_002']['kernel'], request002.KERNEL)

    def test_kernel_is_the_rule_applied_to_the_pair002_title(self):
        self.assertEqual(request002.TITLE_002, 'Doastra B1 Objective017 Uniform vs dx4 Pair002')
        self.assertEqual(request002.SLUG, 'doastra-b1-objective017-uniform-vs-dx4-pair002')
        self.assertEqual(request002.KERNEL, 'lotus30/doastra-b1-objective017-uniform-vs-dx4-pair002')
        self.assertNotIn(request002.KERNEL, (ORIGINAL_FROZEN_KERNEL,
                                            'lotus30/' + PAIR001_OBSERVED_SLUG))

    def test_rule_refuses_title_characters_with_no_observation(self):
        for title in ('Doastra B1 Objective017 Pair002!', 'Doastra  B1  Pair002/',
                      'Doastra_B1\tPair002'):
            with self.assertRaises(ValueError):
                request002.derive_slug(title)

    # --- the kernelspec / cell-id gate ---------------------------------------
    def test_prepare_refuses_a_notebook_without_a_kernelspec(self):
        # the exact attempt 001 shape: metadata present but empty
        without = self.mutated(lambda value: value.update(metadata={}))
        # the shared gate cannot see this defect, which is how attempt 001 died
        self.assertEqual(request001.prepare(without, notebook002.READBACK)['slug'],
                         ORIGINAL_FROZEN_KERNEL)
        with self.assertRaisesRegex(ValueError, 'metadata is empty'):
            request002.prepare(without, notebook002.READBACK)
        # metadata present with other keys but still no kernelspec
        empty = self.mutated(lambda value: value.update(metadata={'language_info': {'name': 'python'}}))
        with self.assertRaisesRegex(ValueError, 'carries no kernelspec name'):
            request002.prepare(empty, notebook002.READBACK)
        with self.assertRaisesRegex(ValueError, 'carries no kernelspec name'):
            request002.assert_executable_structure(json.loads(empty.read_bytes()))

    def test_prepare_refuses_wrong_kernelspec_or_missing_language_info(self):
        wrong = self.mutated(lambda value: value['metadata']['kernelspec'].update(name='python'))
        with self.assertRaisesRegex(ValueError, 'Unexpected kernelspec name'):
            request002.prepare(wrong, notebook002.READBACK)
        nolang = self.mutated(lambda value: value['metadata'].pop('language_info'))
        with self.assertRaisesRegex(ValueError, 'language_info'):
            request002.prepare(nolang, notebook002.READBACK)

    def test_prepare_refuses_cells_without_ids_at_nbformat_minor_5(self):
        unlabelled = self.mutated(lambda value: value['cells'][0].pop('id'))
        with self.assertRaisesRegex(ValueError, 'stable id'):
            request002.prepare(unlabelled, notebook002.READBACK)
        blank = self.mutated(lambda value: value['cells'][0].update(id=''))
        with self.assertRaisesRegex(ValueError, 'stable id'):
            request002.prepare(blank, notebook002.READBACK)

    def test_structure_gate_accepts_the_fixed_generator_output(self):
        value = json.loads(self.notebook.read_bytes())
        proven = request002.assert_executable_structure(value)
        self.assertEqual(proven['kernelspec'], 'python3')
        self.assertEqual(proven['language_info'], 'python')
        self.assertEqual(proven['cell_ids'], ['objective017-cell-00'])

    # --- the reused identity gate and the pinned scientific contract ---------
    def test_prepare_accepts_the_pair002_notebook_with_pinned_fields(self):
        fields = request002.prepare(self.notebook, notebook002.READBACK)
        self.assertEqual(fields['slug'], request002.KERNEL)
        self.assertEqual(fields['new_title'], request002.TITLE_002)
        self.assertEqual(fields['session_timeout_seconds'], 2400)
        self.assertEqual(fields['machine_shape'], 'NvidiaTeslaT4')
        self.assertTrue(fields['enable_gpu'])
        self.assertFalse(fields['enable_internet'])
        self.assertFalse(fields['enable_tpu'])
        self.assertTrue(fields['is_private'])
        self.assertEqual(fields['language'], 'python')
        self.assertEqual(fields['kernel_type'], 'notebook')
        self.assertEqual(fields['dataset_data_sources'], [
            'lotus30/doastra-b1-exposure-qual-20261025/1',
            'lotus30/doastra-original-cp313-environment-20261024-v2/1',
            REF + '/1'])
        self.assertIn('lotus30/doastra-b1-objective017-source001/1',
                      fields['dataset_data_sources'])
        self.assertEqual(len(fields['dataset_data_sources']), 3)

    def test_prepare_still_refuses_a_publication_intent_and_changed_code(self):
        intent = self.root/'intent.json'
        intent.write_text('{"status":"PUBLICATION_RETURNED_READBACK_REQUIRED"}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Full exact private overlay readback required'):
            request002.prepare(self.notebook, intent)
        drifted = self.mutated(lambda value: value['cells'][0]['source'].append(
            '\nraise RuntimeError("drift")\n'))
        with self.assertRaisesRegex(ValueError, 'reviewed current implementation'):
            request002.prepare(drifted, notebook002.READBACK)

    def test_prepare_refuses_the_attempt_001_notebook_still_on_disk(self):
        stale = BASE/'packet001/objective017_lifecycle002.ipynb'
        self.assertTrue(stale.is_file())
        request001.prepare(stale, notebook002.READBACK)  # accepted before, unchanged
        with self.assertRaisesRegex(ValueError, 'kernelspec|metadata'):
            request002.prepare(stale, notebook002.READBACK)

    # --- attempt 001 is never rewritten --------------------------------------
    def test_attempt_001_frozen_identity_survives_import_and_prepare(self):
        before = (request001.KERNEL, request001.ACTUAL_DERIVED_SLUG, list(request001.INPUTS))
        self.assertEqual(before[0], ORIGINAL_FROZEN_KERNEL)
        request002.verify_derivation_rule()
        request002.prepare(self.notebook, notebook002.READBACK)
        self.assertEqual((request001.KERNEL, request001.ACTUAL_DERIVED_SLUG,
                          list(request001.INPUTS)), before)
        binding = json.loads((request002.PAIR001_JOURNAL/'HOST_BINDING.json').read_bytes())
        self.assertEqual(binding['kernel_ref'], ORIGINAL_FROZEN_KERNEL)

    def test_revision002_sources_never_assign_to_the_shared_identity(self):
        """Static proof: no attribute store or setattr onto the shared request module."""
        owned = ('request', 'request001')
        targets = ('KERNEL', 'ACTUAL_DERIVED_SLUG', 'INPUTS', 'prepare')
        here = Path(__file__).resolve().parent
        offenders = []
        for module in sorted(here.glob('*.py')):
            if module.name.startswith('test_'):
                continue
            for node in ast.walk(ast.parse(module.read_text(encoding='utf-8'))):
                stored = (node.targets if isinstance(node, ast.Assign)
                          else [node.target] if isinstance(node, (ast.AugAssign, ast.Delete)) else [])
                for place in stored:
                    if isinstance(place, ast.Attribute) and place.attr in targets \
                            and isinstance(place.value, ast.Name) and place.value.id in owned:
                        offenders.append((module.name, ast.unparse(node)))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                        and node.func.id == 'setattr' and node.args \
                        and isinstance(node.args[0], ast.Name) and node.args[0].id in owned:
                    offenders.append((module.name, ast.unparse(node)))
        self.assertEqual(offenders, [], 'revision002 must read attempt 001, never rewrite it')

    def test_sdk_request_delegates_to_the_shared_pump(self):
        fields = request002.prepare(self.notebook, notebook002.READBACK)
        with patch.object(request001, 'sdk_request', Mock(return_value='pumped')) as pump:
            self.assertEqual(request002.sdk_request(fields), 'pumped')
            self.assertEqual(pump.call_args[0][0], fields)


if __name__ == '__main__':
    unittest.main()
