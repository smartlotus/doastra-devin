"""N9 acceptance-evidence, source-manifest and pause-contract tests.

The coordinator used to freeze on three things that are not evidence: a directory being present, a
config string reading `NOT RUN` or not, and a code fingerprint that covered neither the coordinator nor
the helpers it imports. Nothing here re-runs a rollout. Every test drives the real verification
functions against copies of the real receipts, so a check that silently stopped checking would show up
as a refusal that no longer arrives.

Two rules keep these tests honest:
  * fixtures live under `.runtime`, and the project `STOP` marker is asserted absent and untouched;
  * each negative names the check it expects to fail, because a `Blocked` raised for an unrelated
    reason would otherwise look like a pass.
"""
import copy
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))

import n9_spatial_eval as n9                     # noqa: E402
from spatial.core import digest, file_hash, inside, read_json, write_json  # noqa: E402

sys.path.insert(0, str(ROOT / 'tests'))
from test_n9_spatial_contract import cell_fixture  # noqa: E402
from test_n9_spatial_resume import simulator_available  # noqa: E402

REAL_PACKAGE = ROOT / 'reports' / 'post_n8_closure_v2_20260921'
REAL_RECEIPTS = ROOT / 'reports' / 'n9_rehearsal_20260922' / 'receipts'
REHEARSAL_CELLS = ('eval9_act_d24_3101_home', 'eval9_act_d24_3101_joint_x_p020',
                   'eval9_diffusion_d24_4301_home', 'eval9_diffusion_d24_4301_joint_x_p020')
_BASE = n9.validate(n9.read_json(n9.CONFIG))
_LIVE_CHECKPOINTS = {}


def live_checkpoints(config):
    """The processor digests of the two rehearsal models, read from disk once per process.

    Deliberately read from the checkpoints rather than copied from the identity receipts under test:
    an expectation taken from the field it is meant to judge verifies nothing.
    """
    missing = [m['id'] for m in config['models']
               if m['id'] in config['rehearsal']['models'] and m['id'] not in _LIVE_CHECKPOINTS]
    for model_id in missing:
        model = n9.model_of(config, model_id)
        _LIVE_CHECKPOINTS[model_id] = {'checkpoint': model['checkpoint'],
                                       'processors': n9.processor_hashes(inside(ROOT, model['checkpoint']))}
    return {key: value for key, value in _LIVE_CHECKPOINTS.items()
            if key in config['rehearsal']['models']}


def rel(path) -> str:
    return Path(path).relative_to(ROOT).as_posix()


def reseal(receipt_dir: Path) -> None:
    """Rewrite a bundle's hash manifest so a mutated receipt is self-consistent.

    Without this, a mutated fixture would be caught by its own hash manifest and the test would prove
    only that hashing works. With it, the bundle verifies and any refusal must come from the semantics.
    """
    directory = Path(receipt_dir)
    lines = [f'{file_hash(path)}  {path.name}'
             for path in sorted(directory.iterdir())
             if path.is_file() and path.name != 'SHA256.txt']
    (directory / 'SHA256.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def fixture_tree(tmp: Path) -> Path:
    """Copy the real N8 package receipts and rehearsal bundle into a scratch tree.

    Copies, not the originals: these tests edit evidence, and the rehearsal receipts are durable
    evidence for a run that already happened.
    """
    package = tmp / 'n8'
    package.mkdir(parents=True, exist_ok=True)
    for name in ('ACCEPTANCE.json', 'INTEGRITY_RECEIPT.json'):
        shutil.copy2(REAL_PACKAGE / name, package / name)
    receipts = tmp / 'rehearsal'
    receipts.mkdir(parents=True, exist_ok=True)
    for source in sorted(REAL_RECEIPTS.iterdir()):
        if source.is_file():
            shutil.copy2(source, receipts / source.name)
    return tmp


def fixture_config(tmp: Path) -> dict:
    """The real design, pointed at the copies instead of the originals.

    Only the evidence paths move. The matrix, budgets, checkpoints and windows are the live ones, so
    a refusal here cannot be blamed on a fixture that drifted away from what would actually run.
    """
    package, receipts = rel(tmp / 'n8'), rel(tmp / 'rehearsal')
    config = copy.deepcopy(_BASE)
    config['gates']['n8_closure_accepted'] = package
    config['acceptance_evidence']['n8'] = dict(
        config['acceptance_evidence']['n8'], package=package,
        acceptance=f'{package}/ACCEPTANCE.json', integrity_receipt=f'{package}/INTEGRITY_RECEIPT.json')
    config['acceptance_evidence']['rehearsal'] = dict(
        config['acceptance_evidence']['rehearsal'], receipt_dir=receipts,
        manifest=f'{receipts}/SHA256.txt')
    return config


class AcceptanceConfigTests(unittest.TestCase):
    """The config cannot quietly stop pointing at evidence."""

    def test_the_real_receipts_verify_against_the_real_design(self):
        evidence = n9.acceptance_evidence(_BASE, live_checkpoints(_BASE))
        self.assertEqual(evidence['verdict'], 'PASS')
        self.assertEqual(evidence['n8_closure']['verdict'], 'ACCEPTED')
        self.assertEqual(evidence['n8_closure']['coverage'], 'full')
        self.assertEqual(evidence['n8_closure']['nodes'], 10)
        self.assertEqual(evidence['n8_closure']['records'], 1500)
        self.assertEqual(evidence['n8_closure']['checkpoints_covered_by_receipt'],
                         ['diffusion_d24_4301', 'diffusion_d24_4302', 'diffusion_d24_4303',
                          'diffusion_d24_4304'])
        # The two ACT checkpoints are not N8 products, and the freeze says so instead of implying it.
        self.assertEqual(evidence['n8_closure']['checkpoints_from_other_provenance'],
                         ['act_d24_3101', 'act_d24_3102'])
        self.assertEqual(evidence['rehearsal']['cells_accepted'], 4)
        self.assertEqual(evidence['rehearsal']['episodes'], 40)
        self.assertEqual(evidence['rehearsal']['seed_window'], [90900, 90909])

    def test_a_config_without_an_evidence_block_or_pointing_elsewhere_is_refused(self):
        mutations = {
            'no evidence block at all': lambda c: c.pop('acceptance_evidence'),
            'no rehearsal receipts named': lambda c: c['acceptance_evidence'].pop('rehearsal'),
            'a rehearsal manifest outside its bundle': lambda c: c['acceptance_evidence']['rehearsal'].update(
                manifest='reports/elsewhere/SHA256.txt'),
            'a declaration disagreeing with the evidence': lambda c: c['gates'].update(
                n8_closure_accepted='reports/post_n8_closure_20260921'),
            'an absolute path': lambda c: c['acceptance_evidence']['n8'].update(package=str(ROOT)),
            'a package outside the project': lambda c: c['acceptance_evidence']['n8'].update(
                package='../doastra/whatever'),
        }
        for name, mutate in mutations.items():
            mutated = copy.deepcopy(_BASE)
            mutate(mutated)
            with self.assertRaises(ValueError, msg=f'accepted anyway: {name}') as caught:
                n9.validate(mutated)
            self.assertIn('N9 configuration is not the frozen design', str(caught.exception), name)

    def test_the_gate_text_is_a_declaration_and_never_becomes_a_verdict(self):
        """The failure this closes: `rehearsal: PASS` in a config is words, and words froze a matrix.

        A gate is rewritten to claim everything is fine while the rehearsal receipts are pointed at an
        empty directory. The freeze must refuse, and the gate text it writes must be derived from the
        receipts rather than copied from the config.
        """
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as tmp:
            tmp = Path(tmp)
            fixture_tree(tmp)
            config = fixture_config(tmp)
            empty = tmp / 'empty-bundle'
            empty.mkdir()
            config['gates']['rehearsal'] = 'PASS: the rehearsal accepted every cell, trust this string'
            config['gates']['n8_closure_accepted'] = rel(tmp / 'n8')
            config['acceptance_evidence']['rehearsal'].update(
                receipt_dir=rel(empty), manifest=f'{rel(empty)}/SHA256.txt')
            with self.assertRaises(n9.Blocked) as caught:
                n9.acceptance_evidence(config, live_checkpoints(config))
            self.assertIn('manifest', str(caught.exception).lower())
            self.assertNotIn('trust this string', str(caught.exception))


class N8AcceptanceTests(unittest.TestCase):
    """An accepted closure means something specific, or it means nothing."""

    def setUp(self):
        self._temp = tempfile.TemporaryDirectory(dir=ROOT / '.runtime')
        self.tmp = Path(self._temp.name)
        fixture_tree(self.tmp)
        self.config = fixture_config(self.tmp)

    def tearDown(self):
        self._temp.cleanup()

    def mutate_receipt(self, name='ACCEPTANCE.json', **overrides):
        path = self.tmp / 'n8' / name
        data = read_json(path)
        data.update(overrides)
        path.write_text(json.dumps(data, indent=1), encoding='utf-8')
        return data

    def refused(self, fragment, name='ACCEPTANCE.json', **overrides):
        self.mutate_receipt(name, **overrides)
        with self.assertRaises(n9.Blocked) as caught:
            n9.verify_n8_acceptance(self.config)
        self.assertIn(fragment, str(caught.exception),
                      f'refused for the wrong reason: {caught.exception}')

    def test_an_empty_directory_is_not_an_acceptance(self):
        for name in ('ACCEPTANCE.json', 'INTEGRITY_RECEIPT.json'):
            (self.tmp / 'n8' / name).unlink()
        with self.assertRaises(n9.Blocked) as caught:
            n9.verify_n8_acceptance(self.config)
        self.assertIn('not a file', str(caught.exception))

    def test_a_receipt_that_was_never_accepted_is_refused(self):
        receipt = read_json(self.tmp / 'n8' / 'INTEGRITY_RECEIPT.json')
        receipt['verdict'] = 'FAIL'
        receipt['blockers'] = ['the paired analysis did not reconcile']
        (self.tmp / 'n8' / 'INTEGRITY_RECEIPT.json').write_text(
            json.dumps(receipt, indent=1), encoding='utf-8')
        with self.assertRaises(n9.Blocked) as caught:
            n9.verify_n8_acceptance(self.config)
        self.assertIn('integrity_verdict', str(caught.exception))

    def test_partial_record_coverage_is_refused(self):
        audit = dict(read_json(self.tmp / 'n8' / 'ACCEPTANCE.json')['record_audit'])
        audit['coverage'] = 'sampled'
        self.refused('coverage_full', record_audit=audit)

    def test_a_closure_that_underrates_its_own_verification_is_refused(self):
        """The count of fully verified nodes must match the nodes listed, not merely be large."""
        audit = dict(read_json(self.tmp / 'n8' / 'ACCEPTANCE.json')['record_audit'])
        audit['eval_nodes_fully_verified'] = 3
        self.refused('every_node_fully_verified', record_audit=audit)

    def test_an_acceptance_contradicting_the_receipt_it_rests_on_is_refused(self):
        audit = dict(read_json(self.tmp / 'n8' / 'ACCEPTANCE.json')['record_audit'])
        audit['per_node'] = {'made_up/eval_node': 'FULL (150 records, 150 jobs)'}
        self.refused('per_node_agrees_with_receipt', record_audit=audit)

    def test_unreconciled_primary_numbers_are_refused(self):
        self.refused('numbers_reconciled',
                     primary_numbers_reconciled={'rows': 20, 'differences': ['PF2 4302 vs 4303']})

    def test_a_receipt_that_does_not_cover_the_matrix_it_is_used_for_is_refused(self):
        """Accepted N8 evidence for a different set of checkpoints is not acceptance for this one.

        The four Diffusion checkpoints N9 evaluates are named by the integrity receipt; drop one and
        the acceptance no longer speaks to the run being frozen, even though every verdict still reads
        PASS.
        """
        receipt = read_json(self.tmp / 'n8' / 'INTEGRITY_RECEIPT.json')
        audit = dict(receipt['checkpoint_audit'])
        audit['directories'] = [entry for entry in audit['directories']
                                if entry != 'train_b_d24_4301_r4000/step_004000']
        receipt['checkpoint_audit'] = audit
        (self.tmp / 'n8' / 'INTEGRITY_RECEIPT.json').write_text(json.dumps(receipt, indent=1),
                                                                encoding='utf-8')
        with self.assertRaises(n9.Blocked) as caught:
            n9.verify_n8_acceptance(self.config)
        self.assertIn('n8_checkpoints_covered', str(caught.exception))

    def test_a_missing_provenance_record_for_the_other_checkpoints_is_refused(self):
        """The ACT checkpoints are not covered by N8, so they need their own run record."""
        config = dict(self.config, acceptance_evidence=dict(
            self.config['acceptance_evidence'],
            checkpoint_provenance={'runs/n5_dose_response_but_there_is_no_such_run': 'claimed'}))
        with self.assertRaises(n9.Blocked) as caught:
            n9.verify_n8_acceptance(config)
        self.assertIn('provenance_', str(caught.exception))

    def test_the_derived_checks_are_all_recorded_rather_than_summarised(self):
        result = n9.verify_n8_acceptance(self.config)
        self.assertTrue(all(row['pass'] for row in result['checks']))
        for required in ('integrity_verdict', 'coverage_full', 'numbers_reconciled',
                         'per_node_agrees_with_receipt', 'n8_checkpoints_covered', 'episode_count_matches_receipt'):
            self.assertIn(required, [row['name'] for row in result['checks']], required)
        self.assertEqual(sorted(result['files']),
                         sorted([self.config['acceptance_evidence']['n8']['acceptance'],
                                 self.config['acceptance_evidence']['n8']['integrity_receipt']]))


class RehearsalAcceptanceTests(unittest.TestCase):
    """The rehearsal gate is the four cells the design registered, re-derived from their own receipts."""

    def setUp(self):
        self._temp = tempfile.TemporaryDirectory(dir=ROOT / '.runtime')
        self.tmp = Path(self._temp.name)
        fixture_tree(self.tmp)
        self.config = fixture_config(self.tmp)
        self.checkpoints = live_checkpoints(self.config)
        self.receipts = self.tmp / 'rehearsal'

    def tearDown(self):
        self._temp.cleanup()

    def refused(self, fragment):
        with self.assertRaises(n9.Blocked) as caught:
            n9.verify_rehearsal_acceptance(self.config, self.checkpoints)
        self.assertIn(fragment, str(caught.exception),
                      f'refused for the wrong reason: {caught.exception}')

    def test_the_four_gates_reproduce_from_their_own_identity_receipts(self):
        result = n9.verify_rehearsal_acceptance(self.config, self.checkpoints)
        self.assertEqual(sorted(result['cells']), sorted(REHEARSAL_CELLS))
        listed = [line for line in (self.receipts / 'SHA256.txt').read_text(
            encoding='utf-8').splitlines() if line.strip()]
        self.assertEqual(result['bundle_verified'], len(listed))
        self.assertEqual(result['unlisted_files'], [], 'an extra file in an evidence dir is a finding')
        for cell_id, row in result['cells'].items():
            self.assertEqual(row['verdict'], 'PASS', cell_id)
            self.assertEqual(row['episodes'], 10, cell_id)
            self.assertEqual(len(row['jobs_hash']), 64, cell_id)
            self.assertEqual(sorted(row['receipt_hashes']),
                             [f'{cell_id}.gate.json', f'{cell_id}.identity.json'], cell_id)

    def test_a_missing_cell_gate_receipt_is_refused(self):
        (self.receipts / 'eval9_diffusion_d24_4301_home.gate.json').unlink()
        reseal(self.receipts)
        self.refused('eval9_diffusion_d24_4301_home')

    def test_a_failed_cell_gate_is_refused_even_when_the_bundle_still_hashes(self):
        """A real failure recorded honestly must block, and a self-consistent bundle must not save it."""
        path = self.receipts / 'eval9_act_d24_3101_joint_x_p020.gate.json'
        gate = read_json(path)
        self.assertEqual(gate['verdict'], 'PASS')
        gate['verdict'] = 'FAIL'
        gate['errors'] = [{'key': 'a' * 64, 'error': 'record did not verify'}]
        path.write_text(json.dumps(gate, indent=1), encoding='utf-8')
        reseal(self.receipts)
        self.refused('eval9_act_d24_3101_joint_x_p020')

    def test_a_short_cell_is_refused_by_its_own_counts(self):
        path = self.receipts / 'eval9_diffusion_d24_4301_joint_x_p020.gate.json'
        gate = read_json(path)
        gate.update(observed=7, expected=7)
        path.write_text(json.dumps(gate, indent=1), encoding='utf-8')
        reseal(self.receipts)
        self.refused('eval9_diffusion_d24_4301_joint_x_p020')

    def test_an_orphan_episode_is_refused(self):
        path = self.receipts / 'eval9_act_d24_3101_home.gate.json'
        gate = read_json(path)
        gate['unexpected'] = ['e' * 64]
        path.write_text(json.dumps(gate, indent=1), encoding='utf-8')
        reseal(self.receipts)
        self.refused('unexpected')

    def test_a_rehearsal_on_the_formal_reset_window_is_refused(self):
        """The binding is to the intended scope, not to internal consistency.

        The identity is moved onto the formal 91,000 window and its gate hash recomputed so the pair
        agrees perfectly. Only the design still says the rehearsal runs on 90,900, and that
        disagreement is what has to stop the freeze.
        """
        path = self.receipts / 'eval9_act_d24_3101_home.identity.json'
        identity = read_json(path)
        identity['seed_base'] = _BASE['evaluation']['seed_base']
        jobs_hash = digest(n9.cell_jobs(identity, identity['mode']))
        path.write_text(json.dumps(identity, indent=1), encoding='utf-8')
        gate_path = self.receipts / 'eval9_act_d24_3101_home.gate.json'
        gate = read_json(gate_path)
        gate['jobs_hash'] = jobs_hash
        gate_path.write_text(json.dumps(gate, indent=1), encoding='utf-8')
        reseal(self.receipts)
        self.refused('seed_base')

    def test_a_condition_that_is_not_the_registered_one_is_refused(self):
        path = self.receipts / 'eval9_diffusion_d24_4301_home.identity.json'
        identity = read_json(path)
        identity['condition'] = n9.condition_of(_BASE, 'joint_x_m020')
        gate_path = self.receipts / 'eval9_diffusion_d24_4301_home.gate.json'
        gate = read_json(gate_path)
        gate['jobs_hash'] = digest(n9.cell_jobs(identity, identity['mode']))
        path.write_text(json.dumps(identity, indent=1), encoding='utf-8')
        gate_path.write_text(json.dumps(gate, indent=1), encoding='utf-8')
        reseal(self.receipts)
        self.refused('condition')

    def test_a_forged_pair_that_is_internally_consistent_is_still_refused(self):
        """Rewriting both files so their hashes agree is enough to beat a hash check and not the design.

        The invented cell names a checkpoint that is not in the config, which is the only kind of
        rehearsal a pasted verdict could otherwise buy.
        """
        cell_id = 'eval9_diffusion_d24_4301_home'
        identity = {'protocol': n9.PROTOCOL, 'cell': 'eval9_invented_home', 'model_id': 'invented',
                    'mode': 'diffusion', 'checkpoint': 'runs/invented/train/checkpoints/step_000010',
                    'processors': self.checkpoints['diffusion_d24_4301']['processors'],
                    'condition': n9.condition_of(_BASE, 'home'),
                    'seed_base': _BASE['rehearsal']['seed_base'], 'count': 10,
                    'max_steps': 1000, 'batch': 10, 'evaluator': n9.EVALUATOR_DIFFUSION,
                    'code': n9.code_fingerprint(),
                    'inference_seed_rule': _BASE['evaluation']['inference_seed_rule']}
        jobs = n9.cell_jobs(identity, 'diffusion')
        gate = {'verdict': 'PASS', 'expected': 10, 'observed': 10, 'errors': [], 'unexpected': [],
                'successes': 10, 'valid': 10, 'checkpoint': identity['checkpoint'],
                'jobs_hash': digest(jobs), 'evaluator': n9.EVALUATOR_DIFFUSION, 'batch_size': 10,
                'max_steps': 1000, 'condition': identity['condition'], 'excluded_reset_seeds': [],
                'cell': identity['cell'], 'model_id': identity['model_id'], 'protocol': n9.PROTOCOL}
        (self.receipts / f'{cell_id}.identity.json').write_text(json.dumps(identity, indent=1),
                                                                encoding='utf-8')
        (self.receipts / f'{cell_id}.gate.json').write_text(json.dumps(gate, indent=1), encoding='utf-8')
        reseal(self.receipts)
        self.refused('model_id')

    def test_a_receipt_edited_without_updating_the_manifest_is_refused(self):
        """The realistic tamper: change a verdict and leave the bundle's own hashes alone.

        Every other case here reseals the manifest, which makes the bundle internally valid again and
        forces refusal to come from the semantics. This one does not, so the hash comparison itself is
        what is under test.
        """
        path = self.receipts / 'eval9_act_d24_3101_home.gate.json'
        gate = read_json(path)
        gate['verdict'] = 'FAIL'
        path.write_text(json.dumps(gate, indent=1), encoding='utf-8')
        with self.assertRaises(n9.Blocked) as caught:
            n9.verify_rehearsal_acceptance(self.config, self.checkpoints)
        self.assertIn('no longer hashes to its own manifest', str(caught.exception))
        self.assertIn('mismatched', str(caught.exception))

    def test_a_receipt_removed_without_updating_the_manifest_is_refused(self):
        (self.receipts / 'eval9_diffusion_d24_4301_home.identity.json').unlink()
        with self.assertRaises(n9.Blocked) as caught:
            n9.verify_rehearsal_acceptance(self.config, self.checkpoints)
        self.assertIn('missing', str(caught.exception))
        self.assertIn('eval9_diffusion_d24_4301_home.identity.json', str(caught.exception))

    def test_a_bundle_with_no_manifest_at_all_is_refused(self):
        (self.receipts / 'SHA256.txt').unlink()
        with self.assertRaises(n9.Blocked) as caught:
            n9.verify_rehearsal_acceptance(self.config, self.checkpoints)
        self.assertIn('cannot be verified without its manifest', str(caught.exception))

    def test_a_rehearsal_recorded_under_other_processors_is_refused(self):
        """A rehearsal of different weights is not evidence about the checkpoints about to run."""
        identity_path = self.receipts / 'eval9_diffusion_d24_4301_joint_x_p020.identity.json'
        identity = read_json(identity_path)
        processors = dict(identity['processors'])
        processors['model.safetensors'] = '0' * 64
        identity['processors'] = processors
        gate_path = self.receipts / 'eval9_diffusion_d24_4301_joint_x_p020.gate.json'
        gate = read_json(gate_path)
        gate['jobs_hash'] = digest(n9.cell_jobs(identity, identity['mode']))
        identity_path.write_text(json.dumps(identity, indent=1), encoding='utf-8')
        gate_path.write_text(json.dumps(gate, indent=1), encoding='utf-8')
        reseal(self.receipts)
        self.refused('processors')

    def test_a_tampered_bundle_that_never_reached_the_design_is_refused_as_such(self):
        (self.receipts / 'eval9_act_d24_3101_home.gate.json').write_text('{"verdict": "PASS"}',
                                                                         encoding='utf-8')
        reseal(self.receipts)
        self.refused('eval9_act_d24_3101_home')


class EvidenceBindingTests(unittest.TestCase):
    """What the freeze recorded has to still be what the receipts say at launch."""

    def setUp(self):
        self._temp = tempfile.TemporaryDirectory(dir=ROOT / '.runtime')
        self.tmp = Path(self._temp.name)
        fixture_tree(self.tmp)
        self.config = fixture_config(self.tmp)
        self.checkpoints = live_checkpoints(self.config)

    def tearDown(self):
        self._temp.cleanup()

    def test_the_freeze_stores_paths_and_hashes_and_recheck_passes_unchanged(self):
        recorded = n9.acceptance_evidence(self.config, self.checkpoints)
        fresh = n9.check_acceptance_evidence(recorded, self.config, self.checkpoints)
        self.assertEqual(fresh['rehearsal']['cells_accepted'], 4)
        for path, value in recorded['n8_closure']['files'].items():
            self.assertEqual(value, file_hash(inside(ROOT, path)), path)

    def test_a_receipt_mutated_after_the_freeze_is_refused_at_launch(self):
        recorded = n9.acceptance_evidence(self.config, self.checkpoints)
        path = self.tmp / 'n8' / 'ACCEPTANCE.json'
        data = read_json(path)
        data['record_audit'] = dict(data['record_audit'], coverage='full, honestly it is not')
        path.write_text(json.dumps(data, indent=1), encoding='utf-8')
        with self.assertRaises(n9.Blocked) as caught:
            n9.check_acceptance_evidence(recorded, self.config, self.checkpoints)
        self.assertIn('changed since the freeze', str(caught.exception))

    def test_a_rehearsal_bundle_resealed_after_the_freeze_is_refused_at_launch(self):
        """Re-hashing the manifest makes the bundle internally valid again; the freeze still disagrees."""
        recorded = n9.acceptance_evidence(self.config, self.checkpoints)
        gate_path = self.receipts = self.tmp / 'rehearsal' / 'eval9_act_d24_3101_home.gate.json'
        gate = read_json(gate_path)
        gate['successes'] = 10
        gate_path.write_text(json.dumps(gate, indent=1), encoding='utf-8')
        reseal(self.tmp / 'rehearsal')
        with self.assertRaises(n9.Blocked) as caught:
            n9.check_acceptance_evidence(recorded, self.config, self.checkpoints)
        self.assertIn('changed since the freeze', str(caught.exception))

    def test_a_freeze_with_no_evidence_block_is_refused(self):
        """A freeze written before this existed proves nothing about acceptance, so it launches nothing.

        There is no compatibility path for it and there must not be one: the alternative is that the
        first formal matrix runs on exactly the trust the closure was meant to replace.
        """
        with self.assertRaises(n9.Blocked) as caught:
            n9.check_acceptance_evidence(None, self.config, self.checkpoints)
        self.assertIn('Re-freeze', str(caught.exception))

    def test_the_rehearsal_jobs_table_is_compared_not_just_its_counts(self):
        recorded = n9.acceptance_evidence(self.config, self.checkpoints)
        tampered = copy.deepcopy(recorded)
        first = sorted(tampered['rehearsal']['cells'])[0]
        tampered['rehearsal']['cells'][first]['jobs_hash'] = '0' * 64
        with self.assertRaises(n9.Blocked) as caught:
            n9.check_acceptance_evidence(tampered, self.config, self.checkpoints)
        self.assertIn('job tables', str(caught.exception))


class SourceManifestTests(unittest.TestCase):
    """The coordinator, its adapters and its helpers are now part of what a freeze means."""

    def test_the_manifest_covers_the_code_that_writes_evidence(self):
        manifest = n9.n9_source_manifest()
        runtime = set(manifest['runtime'])
        for required in ('scripts/n9_spatial_eval.py', 'scripts/n6c_batched_eval.py',
                         'src/spatial/core.py', 'src/spatial/backend.py', 'src/spatial/workflow.py',
                         'src/spatial/runtime.py', 'src/spatial/student_train.py'):
            self.assertIn(required, runtime, required)
        self.assertNotIn('scripts/n9_spatial_report.py', runtime)
        self.assertEqual(list(manifest['report_only']), ['scripts/n9_spatial_report.py'])
        # What P2 was actually about. The inherited fingerprint keys its files the way Windows spells
        # them and this manifest spells them with forward slashes, so comparing the raw sets would have
        # reported all twelve files as new and proved nothing. Normalized, the overlap is real and only
        # the two scripts are genuinely uncovered by anything that existed before.
        inherited = {key.replace('\\', '/') for key in n9.code_fingerprint()}
        self.assertEqual(sorted(set(runtime) - inherited),
                         ['operations/n9/entry.ps1', 'scripts/n6c_batched_eval.py',
                          'scripts/n9_operations.py', 'scripts/n9_recovery_check.py',
                          'scripts/n9_resume_support.py', 'scripts/n9_spatial_eval.py'])
        self.assertIn('src/spatial/core.py', inherited,
                      'the src overlap must be real, not an artifact of path spelling')

    def test_the_closure_follows_imports_instead_of_guessing_a_file_list(self):
        """A helper added to the runtime has to be frozen without anyone remembering to say so."""
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as tmp:
            root = Path(tmp)
            (root / 'entry.py').write_text('import helper_a\n', encoding='utf-8')
            (root / 'helper_a.py').write_text('import helper_b\n', encoding='utf-8')
            (root / 'helper_b.py').write_text('import numpy as np\n', encoding='utf-8')
            (root / 'unused.py').write_text('x = 1\n', encoding='utf-8')
            (root / 'late.py').write_text('if False:\n    import helper_a\n', encoding='utf-8')
            table = {'entry': rel(root / 'entry.py'), 'helper_a': rel(root / 'helper_a.py'),
                     'helper_b': rel(root / 'helper_b.py'), 'unused': rel(root / 'unused.py'),
                     'late': rel(root / 'late.py')}
            closure = n9.import_closure('entry', table)
            self.assertEqual(sorted(closure), sorted([table['entry'], table['helper_a'],
                                                      table['helper_b']]))
            # A package-relative import resolves against its own package, not the caller's, which is
            # the shape src/spatial actually uses (`from .core import ...`).
            (root / 'pkg.py').write_text('from .helper_a import thing\n', encoding='utf-8')
            table.update({'pkg': rel(root / 'pkg.py'), 'pkg.helper_a': rel(root / 'helper_a.py')})
            self.assertIn(table['helper_a'], n9.import_closure('pkg', table))
            self.assertEqual(set(n9.import_closure('late', table)),
                             {table['late'], table['helper_a'], table['helper_b']},
                             'a guarded or lazy import is still counted, and so is what it imports: '
                             'the closure over-approximates on purpose, because a refused launch is '
                             'recoverable and a stale one is not')

    def test_a_changed_runtime_hash_blocks_the_launch(self):
        """This is what any edit to the coordinator looks like: the frozen value goes stale.

        The live tree is never touched to prove it. Editing n9_spatial_eval.py is exactly the drift
        being refused, and the refusal names the file so the operator knows what to revert.
        """
        manifest = n9.n9_source_manifest()
        stale = copy.deepcopy(manifest)
        victim = 'scripts/n6c_batched_eval.py'
        stale['runtime'][victim] = '0' * 64
        with self.assertRaises(n9.Blocked) as caught:
            n9.check_source_manifest(stale)
        self.assertIn(victim, str(caught.exception))
        self.assertIn('changed since the freeze', str(caught.exception))

    def test_a_runtime_file_that_is_no_longer_imported_or_is_gone_is_refused(self):
        manifest = n9.n9_source_manifest()
        dropped = copy.deepcopy(manifest)
        dropped['runtime'].pop('src/spatial/workflow.py')
        with self.assertRaises(n9.Blocked) as caught:
            n9.check_source_manifest(dropped)
        self.assertIn('workflow.py', str(caught.exception))
        invented = copy.deepcopy(manifest)
        invented['runtime']['scripts/deleted_helper.py'] = '0' * 64
        with self.assertRaises(n9.Blocked) as caught:
            n9.check_source_manifest(invented)
        self.assertIn('deleted_helper', str(caught.exception))

    def test_an_unfrozen_runtime_and_a_missing_manifest_are_both_refused(self):
        manifest = n9.n9_source_manifest()
        self.assertEqual(n9.check_source_manifest(manifest)['runtime_files'], len(manifest['runtime']))
        for absent in (None, {}):
            with self.assertRaises(n9.Blocked) as caught:
                n9.check_source_manifest(absent)
            self.assertIn('Re-freeze', str(caught.exception))

    def test_a_report_only_edit_is_recorded_and_does_not_stop_the_rollout(self):
        """Aggregation prose cannot reach a committed record, so it must not invalidate evidence."""
        manifest = n9.n9_source_manifest()
        stale = copy.deepcopy(manifest)
        stale['report_only']['scripts/n9_spatial_report.py'] = '0' * 64
        result = n9.check_source_manifest(stale)
        self.assertEqual(result['report_only_changed'], ['scripts/n9_spatial_report.py'])
        self.assertEqual(result['runtime_drift'], [])


class PauseContractTests(unittest.TestCase):
    """STOP/resume on an unfinished cell, without the project marker being created or cleared.

    The project `STOP` is asserted absent before and after each case, and the tests stop if it is
    present: an operator's real pause outranks a test that wants to run.
    """

    def setUp(self):
        self.marker = ROOT / 'STOP'
        self.marker_before = self.marker.read_bytes() if self.marker.is_file() else None
        self._temp = tempfile.TemporaryDirectory(dir=ROOT / '.runtime')
        self.tmp = Path(self._temp.name)
        self.run = self.tmp / 'runs' / 'n9_spatial_response_pause'
        self.run.mkdir(parents=True)
        self.control = self.tmp / 'control'
        self.control.mkdir()
        self.config, self.cell, self.frozen = cell_fixture(self.tmp, count=4, batch=2)
        self.directory = self.run / self.cell['id']
        self.directory.mkdir()
        self.jobs = n9.cell_jobs(self.frozen, 'diffusion')
        write_json(self.directory / 'manifest.json', self.frozen)
        write_json(self.directory / 'jobs.json', self.jobs)
        write_json(self.directory / 'batches.json', n9.batch_plan(self.jobs, 2))

    def tearDown(self):
        self.assertEqual(self.marker.read_bytes() if self.marker.is_file() else None, self.marker_before,
                         'a test changed the project STOP marker')
        self._temp.cleanup()

    def commit(self, jobs):
        from test_n9_spatial_resume import committed_episode
        for job in jobs:
            committed_episode(self.directory, job)

    def episode_bytes(self):
        return {path.name: path.read_bytes()
                for path in sorted((self.directory / 'episodes').glob('*.json'))}

    def test_a_formal_run_refuses_a_redirected_control_root(self):
        self.assertEqual(n9.resolve_control_root(None, False), ROOT)
        self.assertEqual(n9.resolve_control_root(None, True), ROOT)
        with self.assertRaises(n9.Blocked) as caught:
            n9.resolve_control_root(self.control, False)
        self.assertIn('formal matrix', str(caught.exception))
        self.assertEqual(n9.resolve_control_root(self.control, True), inside(ROOT, self.control))

    def test_the_child_is_told_where_its_parent_pause_marker_is(self):
        cell = {'id': 'eval9_act_d24_3101_home'}
        plain = n9.stage_command(cell, '.runtime/n9_rehearsal', 'configs/n9.json', rehearsal=True)
        self.assertNotIn('--control-root', plain)
        moved = n9.stage_command(cell, '.runtime/n9_rehearsal', 'configs/n9.json', rehearsal=True,
                                 control_root=self.control)
        self.assertIn('--control-root', moved)
        self.assertEqual(moved[moved.index('--control-root') + 1], str(self.control))
        self.assertEqual(moved[:8], plain[:8], 'only the control flag may differ')

    def test_pausing_at_a_batch_boundary_keeps_every_committed_episode(self):
        """The boundary the operator guide promises: a whole batch lands, nothing is re-written.

        The marker appears while the first of two batches is finishing, which is the shape of an
        operator pressing the pause button during a run.
        """
        self.commit(self.jobs)
        seen = []

        def pause_after_first_batch(cell_id, batch, total):
            seen.append((cell_id, batch, total))
            if batch == 1:
                write_json(self.control / 'STOP', {'requested': 'test', 'stage': 'n9'}, overwrite=True)

        with self.assertRaises(n9.batched.Paused) as caught:
            n9.evaluate_cell(self.run, self.cell, self.config, progress=pause_after_first_batch,
                             control_root=self.control)
        self.assertIn('STOP', str(caught.exception))
        self.assertEqual([entry[1] for entry in seen], [1], 'the pause must land at a batch boundary')
        self.assertTrue((self.directory / 'elapsed.json').is_file())
        self.assertFalse((self.directory / 'gate.json').is_file(),
                         'a paused cell is unfinished and must not carry a gate')
        self.assertEqual(len(self.episode_bytes()), 4)

    def test_a_pause_before_any_batch_never_loads_a_policy(self):
        """Honouring a pause should not cost the minutes it is trying to save."""
        self.commit(self.jobs)
        write_json(self.control / 'STOP', {'requested': 'test'}, overwrite=True)
        started = __import__('time').monotonic()
        with self.assertRaises(n9.batched.Paused):
            n9.evaluate_cell(self.run, self.cell, self.config, control_root=self.control)
        self.assertLess(__import__('time').monotonic() - started, 5.0)

    def test_resuming_the_same_cell_keeps_the_committed_bytes_and_adds_no_duplicates(self):
        self.commit(self.jobs)
        write_json(self.control / 'STOP', {'requested': 'test'}, overwrite=True)
        with self.assertRaises(n9.batched.Paused):
            n9.evaluate_cell(self.run, self.cell, self.config, control_root=self.control)
        before = self.episode_bytes()
        traces_before = {path.name: path.read_bytes()
                         for path in sorted((self.directory / 'traces').glob('*.npz'))}
        elapsed_paused = read_json(self.directory / 'elapsed.json')['seconds']
        (self.control / 'STOP').unlink()
        gate = n9.evaluate_cell(self.run, self.cell, self.config, control_root=self.control)
        self.assertEqual(gate['verdict'], 'PASS')
        self.assertEqual(gate['observed'], 4)
        self.assertEqual(self.episode_bytes(), before, 'a resume rewrote a committed episode')
        self.assertEqual({path.name: path.read_bytes()
                          for path in sorted((self.directory / 'traces').glob('*.npz'))},
                         traces_before)
        keys = [job['key'] for job in self.jobs]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(sorted(self.episode_bytes()), sorted(f'{key}.json' for key in keys))
        resumed = read_json(self.directory / 'elapsed.json')['seconds']
        self.assertGreater(resumed, elapsed_paused)
        plan = read_json(self.directory / 'batches.json')
        self.assertEqual([slot['key'] for group in plan for slot in group['slots']], keys,
                         'the frozen batch table must survive the pause unchanged')

    def test_the_pause_command_writes_where_it_is_told_and_leaves_the_project_marker_alone(self):
        self.assertEqual(self.marker.read_bytes() if self.marker.is_file() else None, self.marker_before)
        self.assertEqual(n9.main(['--pause', '--control-root', str(self.control)]), n9.EXIT_DONE)
        self.assertTrue((self.control / 'STOP').is_file())
        self.assertEqual(self.marker.read_bytes() if self.marker.is_file() else None, self.marker_before,
                         'the project-wide STOP marker was touched')


class RecoveryConfigurationTests(unittest.TestCase):
    """The bounded development run a real pause/resume check needs, prepared but not executed.

    The frozen rehearsal is ten resets per cell against a batch of ten, so one Diffusion cell is one
    batch and a pause can only ever land after the cell is already finished. That is why the 40-episode
    rehearsal could not evidence a recovery: there was no unfinished state to recover from. These
    assertions pin the smallest configuration that does have one, and pin that it cannot be frozen.
    """

    path = ROOT / 'configs' / 'n9_recovery_check_dev.json'

    def config(self):
        return n9.validate(n9.read_json(self.path))

    def test_it_exists_and_is_marked_development_only(self):
        c = self.config()
        self.assertTrue(c['development_only'])
        self.assertEqual(c['identity'], 'n9-recovery-check-development-only')
        self.assertFalse(c['gates']['launch_authorized'])

    def test_the_scientific_matrix_is_the_frozen_one(self):
        """A recovery check may change how much development work exists, never what is measured."""
        formal, dev = n9.validate(n9.read_json(n9.CONFIG)), self.config()
        self.assertEqual(n9.matrix_digest(formal, n9.matrix(formal)),
                         n9.matrix_digest(dev, n9.matrix(dev)))
        self.assertEqual(n9.matrix(formal), n9.matrix(dev))
        self.assertEqual(dev['evaluation'], formal['evaluation'])
        self.assertEqual(dev['budget'], formal['budget'])
        self.assertEqual(dev['models'], formal['models'])
        self.assertEqual(dev['conditions'], formal['conditions'])
        self.assertEqual(dev['rehearsal']['models'], formal['rehearsal']['models'])
        self.assertEqual(dev['rehearsal']['conditions'], formal['rehearsal']['conditions'])

    def test_the_development_window_touches_no_seed_already_used(self):
        c = self.config()
        used = lambda base, count: set(range(base, base + count))
        rehearsal = used(_BASE['rehearsal']['seed_base'], _BASE['rehearsal']['count_per_cell'])
        formal = used(_BASE['evaluation']['seed_base'], _BASE['evaluation']['count_per_cell'])
        dev = used(c['rehearsal']['seed_base'], c['rehearsal']['count_per_cell'])
        self.assertEqual(len(dev), 20)
        self.assertFalse(dev & rehearsal, 'the 40-episode rehearsal window is already used')
        self.assertFalse(dev & formal)
        self.assertEqual(c['rehearsal']['root'], '.runtime/n9_recovery')
        self.assertNotEqual(c['rehearsal']['root'], _BASE['rehearsal']['root'])

    def test_one_diffusion_cell_holds_two_batches_so_a_pause_can_leave_work_behind(self):
        view = n9.rehearsal_view(self.config())
        model = n9.model_of(view, 'diffusion_d24_4301')
        identity = n9.cell_identity(
            view, {'id': 'c', 'model_id': 'diffusion_d24_4301', 'condition_id': 'home'}, model,
            n9.condition_of(view, 'home'),
            {'processors': {'model.safetensors': 'a' * 64, 'policy_preprocessor.json': 'b' * 64,
                            'policy_postprocessor.json': 'c' * 64, 'config.json': 'd' * 64},
             'seed_base': view['evaluation']['seed_base'],
             'count': view['evaluation']['count_per_cell'], 'code': {}})
        plan = n9.batch_plan(n9.cell_jobs(identity, 'diffusion'), model['batch'])
        self.assertEqual([group['batch'] for group in plan], [1, 2])
        self.assertEqual(len(n9.matrix(view)) * view['evaluation']['count_per_cell'],
                         view['rehearsal']['episodes'])

    def test_a_development_configuration_cannot_be_frozen(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as tmp:
            run = Path(tmp) / 'runs' / 'n9_spatial_response_dev'
            with self.assertRaises(n9.Blocked) as caught:
                n9.freeze(self.config(), run, self.path, root=Path(tmp))
            self.assertIn('cannot be frozen', str(caught.exception))
            self.assertFalse(run.exists(), 'the refusal must come before anything is written')


class FreezeGateTests(unittest.TestCase):
    """The whole chain through the gate a launch actually passes: freeze, then require_frozen.

    The function-level tests above could all pass while `freeze()` forgot to call them. These two
    close that hole: a real freeze into a scratch path has to carry the evidence, and the launch gate
    has to accept it once and refuse it after the evidence moves underneath.
    """

    def setUp(self):
        if not simulator_available():
            self.skipTest('the freeze opens MuJoCo; run this module under the project environment')
        self._temp = tempfile.TemporaryDirectory(dir=ROOT / '.runtime')
        self.tmp = Path(self._temp.name)
        fixture_tree(self.tmp)
        self.config = fixture_config(self.tmp)
        self.config_path = self.tmp / 'n9_recovery_freeze.json'
        write_json(self.config_path, self.config)
        self.run = self.tmp / 'runs' / 'n9_spatial_response_freezegate'
        # These cases isolate N8/rehearsal/source gates; strict recovery is tested against real
        # synthetic records in test_n9_recovery_probe, not against a live GPU campaign here.
        from unittest.mock import patch
        receipt = {'verdict': 'PASS', 'files': {str(self.config_path.relative_to(ROOT)):
                                              file_hash(self.config_path)}}
        substitute = patch.object(n9, 'verify_recovery_acceptance', return_value=receipt)
        substitute.start()
        self.addCleanup(substitute.stop)

    def tearDown(self):
        self._temp.cleanup()

    def test_a_freeze_carries_derived_evidence_and_clears_its_own_launch_gate(self):
        record = n9.freeze(self.config, self.run, self.config_path, root=self.tmp)
        self.assertEqual(record['verdict'], 'PASS')
        self.assertEqual(record['acceptance_evidence']['verdict'], 'PASS')
        self.assertEqual(record['acceptance_evidence']['rehearsal']['cells_accepted'], 4)
        self.assertEqual(len(record['source_manifest']['runtime']), len(n9.n9_source_manifest()['runtime']))
        # The gate text is derived from the receipts, never copied from the declaration it replaced.
        self.assertTrue(record['gates']['n8_closure_accepted'].startswith('VERIFIED AGAINST'),
                        record['gates']['n8_closure_accepted'])
        self.assertTrue(record['gates']['rehearsal'].startswith('VERIFIED AGAINST'),
                        record['gates']['rehearsal'])
        self.assertNotIn('DECLARATION ONLY', json.dumps(record['gates']))
        self.assertFalse(record['launch_authorized'], 'a freeze is never a launch authorization')
        checked = n9.require_frozen(self.run, self.config)
        self.assertEqual(checked['matrix_digest'], n9.matrix_digest(self.config, n9.matrix(self.config)))

    def test_evidence_moved_after_the_freeze_refuses_the_launch_and_says_which_file(self):
        n9.freeze(self.config, self.run, self.config_path, root=self.tmp)
        path = self.tmp / 'n8' / 'ACCEPTANCE.json'
        data = read_json(path)
        data['record_audit'] = dict(data['record_audit'], coverage='partial')
        path.write_text(json.dumps(data, indent=1), encoding='utf-8')
        with self.assertRaises(n9.Blocked) as caught:
            n9.require_frozen(self.run, self.config)
        self.assertIn('changed since the freeze', str(caught.exception))
        self.assertIn('ACCEPTANCE.json', str(caught.exception))

    def test_a_changed_runtime_source_refuses_the_launch_gate(self):
        """What editing the coordinator looks like to the gate: the frozen hash goes stale.

        The live tree is not touched to prove it. Rewriting one stored digest is the exact state a real
        edit leaves behind, and the refusal must name the file rather than report a bare mismatch.
        """
        record = n9.freeze(self.config, self.run, self.config_path, root=self.tmp)
        stale = copy.deepcopy(record)
        stale['source_manifest']['runtime']['scripts/n9_spatial_eval.py'] = '0' * 64
        write_json(self.run / 'frozen_protocol.json', stale, overwrite=True)
        with self.assertRaises(n9.Blocked) as caught:
            n9.require_frozen(self.run, self.config)
        self.assertIn('scripts/n9_spatial_eval.py', str(caught.exception))
        self.assertIn('changed since the freeze', str(caught.exception))

    def test_a_freeze_written_before_the_evidence_existed_refuses_to_launch(self):
        """No compatibility path for an old freeze record, and that is the point."""
        record = n9.freeze(self.config, self.run, self.config_path, root=self.tmp)
        stripped = {key: value for key, value in record.items()
                    if key not in ('acceptance_evidence', 'source_manifest')}
        write_json(self.run / 'frozen_protocol.json', stripped, overwrite=True)
        with self.assertRaises(n9.Blocked) as caught:
            n9.require_frozen(self.run, self.config)
        self.assertIn('Re-freeze', str(caught.exception))


if __name__ == '__main__':
    unittest.main()
