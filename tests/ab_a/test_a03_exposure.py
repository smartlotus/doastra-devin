import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from research.ab_a.a03_exposure import (Registry, PROPOSED, B_FREEZE, allowed_sources,
                                       audit, canonical, overlaps, parse_document)


class ExposureTests(unittest.TestCase):
    def test_inclusive_overlap_and_huge_ranges_without_expansion(self):
        registry = Registry()
        registry.seed(10, 10**15, 'historical', '$.seed_window', None, 'DECLARED_WINDOW')
        self.assertTrue(overlaps((1, 10), (10, 12)))
        self.assertFalse(overlaps((1, 9), (10, 12)))
        self.assertEqual(len(registry.conflicts(*PROPOSED)), 1)
        self.assertEqual(len(registry.ranges), 1)
        with self.assertRaises(ValueError):
            overlaps((2, 1), (1, 3))

    def test_substituted_seeds_and_probe_window_are_both_excluded(self):
        registry = Registry()
        parse_document(registry, dict(count=2, base_seed=10, condition='home',
            resets=[dict(seed=11), dict(seed=13)], substituted=[dict(seed=10), dict(seed=12)]),
            'runs/old/RESETS_MATERIALIZED.json', 'materialized')
        registry.compact()
        self.assertTrue(registry.conflicts(10, 10))
        self.assertTrue(registry.conflicts(12, 12))
        self.assertTrue(any(row['semantics'] == 'EXPOSED_SUBSTITUTED_CANDIDATE'
                            for row in registry.conflicts(12, 12)))
        registry.scan(dict(base_seed=100, max_probe=900), 'old-contract')
        self.assertTrue(registry.conflicts(1000, 1000))
        self.assertFalse(registry.conflicts(1001, 1001))

    def test_unknown_schema_never_becomes_acceptance_and_keeps_seed_evidence(self):
        registry = Registry()
        parse_document(registry, dict(schema='future-unrecognized', reset_seed=123,
                                      ancestor_root='not-a-physical-hash'), 'unknown', 'contract')
        self.assertTrue(registry.conflicts(123, 123))
        self.assertTrue(any(row['field'] == '$.schema' for row in registry.unresolved))
        self.assertEqual(registry.ancestors[0]['declared_value'], 'not-a-physical-hash')

    def test_raw_npz_and_declared_state_digests_are_not_same_namespace(self):
        registry = Registry()
        hashes = [f'{index:064x}' for index in range(100)]
        parse_document(registry, dict(spec=dict(forbidden_reset_sha256=hashes)), B_FREEZE, 'b_freeze')
        registry.scan(dict(seed=12, initial_state_sha256=hashes[0]), 'historical-reset')
        namespaces = {row['namespace'] for row in registry.hashes if row['sha256'] == hashes[0]}
        self.assertEqual(len(namespaces), 2)
        self.assertIn('P1_ORIGINAL_RESET_NPZ_SHA256', namespaces)

    def test_metadata_bytes_pinned_and_proposed_roots_never_enter_historical_registry(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'old.json'
            path.write_text(json.dumps(dict(count=1, seed_window=[100, 110], substituted=[])))
            result = audit(root, [('old.json', 'materialized')])
            self.assertEqual(result['source_pins'][0]['bytes'], path.stat().st_size)
            self.assertEqual(result['registry_sha256'], canonical(result['registry']))
            self.assertTrue(result['proposed']['metadata_seed_disjoint'])
            self.assertEqual(result['proposed']['status'], 'PROPOSED_NOT_MATERIALIZED')
            self.assertIsNone(result['proposed']['physical_root_sha256'])
            self.assertFalse(result['coverage']['complete'])
            self.assertTrue(all(row['high'] < PROPOSED[0] for row in result['registry']['seed_ranges']))

    def test_future_confirmation_and_referenced_arrays_are_never_opened(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sealed = root / 'runs/new_confirmation/RESETS_MATERIALIZED.json'
            sealed.parent.mkdir(parents=True)
            sealed.write_text('THIS MUST NOT BE PARSED')
            self.assertNotIn(sealed.relative_to(root).as_posix(), {path for path, _ in allowed_sources(root)})
            historical = root / 'old.json'
            historical.write_text(json.dumps(dict(count=1, resets=[dict(seed=1)],
                ancestor_file='runs/new_confirmation/RESETS_MATERIALIZED.json')))
            result = audit(root, [('old.json', 'materialized')])
            self.assertEqual(len(result['source_pins']), 1)
            self.assertFalse(result['coverage']['followed_metadata_references'])


if __name__ == '__main__':
    unittest.main()
