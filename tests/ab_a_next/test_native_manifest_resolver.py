import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'research/ab_a_next'))
from native_manifest_resolver import ResolutionError, resolve_bundle


def pin(body):
    return dict(bytes=len(body), sha256=hashlib.sha256(body).hexdigest())


class ResolverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.contexts = {'owner/heads/1': self.root / 'heads', 'owner/prior/2': self.root / 'prior'}
        for root in self.contexts.values(): root.mkdir()
        self.manifest = b'{"same":"source"}'
        self.payload = {'head.bin': b'head', 'features.json': b'features'}

    def bundle(self, ref, directory='', payload=None):
        parent = self.contexts[ref] / directory
        parent.mkdir(parents=True, exist_ok=True)
        (parent / 'manifest.json').write_bytes(self.manifest)
        for name, body in (self.payload if payload is None else payload).items():
            (parent / name).write_bytes(body)
        return parent / 'manifest.json'

    def resolve(self, **kwargs):
        return resolve_bundle(contexts=self.contexts, source_refs=tuple(self.contexts),
            manifest_name='manifest.json', manifest_pin=pin(self.manifest),
            members={name: pin(body) for name, body in self.payload.items()}, **kwargs)

    def test_identical_aliases_deterministic(self):
        expected = self.bundle('owner/heads/1', 'z')
        self.bundle('owner/prior/2', 'a')
        result = self.resolve()
        self.assertEqual(result.manifest, expected)
        self.assertEqual(result.evidence['complete_aliases'], 2)
        self.assertFalse(result.evidence['independent_sources'])
        self.assertEqual(self.resolve().evidence, result.evidence)

    def test_bad_lexically_first_parent_never_selected(self):
        self.bundle('owner/heads/1', 'a', {'head.bin': b'WRONG'})
        good = self.bundle('owner/heads/1', 'z')
        result = self.resolve()
        self.assertEqual(result.manifest, good)
        bad = result.evidence['candidates'][0]
        self.assertEqual(bad['status'], 'PAYLOAD_REJECTED')
        self.assertEqual(bad['members']['head.bin']['status'], 'PIN_MISMATCH')
        self.assertEqual(bad['members']['features.json']['status'], 'MISSING')

    def test_no_cross_parent_member_splicing(self):
        self.bundle('owner/heads/1', payload={'head.bin': b'head'})
        self.bundle('owner/prior/2', payload={'features.json': b'features'})
        with self.assertRaises(ResolutionError) as caught: self.resolve()
        self.assertEqual(len(caught.exception.evidence['candidates']), 2)

    def test_mismatched_manifest_retained_not_authority(self):
        bad = self.bundle('owner/heads/1')
        bad.write_bytes(b'{"different":true}')
        good = self.bundle('owner/prior/2')
        result = self.resolve()
        self.assertEqual(result.manifest, good)
        self.assertEqual(result.evidence['candidates'][0]['status'], 'MANIFEST_REJECTED')

    def test_preferred_ref_does_not_fall_back(self):
        self.bundle('owner/heads/1', payload={})
        good = self.bundle('owner/prior/2')
        with self.assertRaises(ResolutionError): self.resolve(preferred_ref='owner/heads/1')
        self.assertEqual(self.resolve(preferred_ref='owner/prior/2').manifest, good)

    def test_semantics_callback_rejects_with_evidence(self):
        self.bundle('owner/heads/1')
        def reject(path): raise ValueError('inventory differs')
        with self.assertRaises(ResolutionError) as caught: self.resolve(validate=reject)
        self.assertEqual(caught.exception.evidence['candidates'][0]['error'], 'inventory differs')

    def test_single_bundle_and_outside_copy(self):
        good = self.bundle('owner/heads/1')
        outside = self.root / 'unbound'
        outside.mkdir()
        (outside / 'manifest.json').write_bytes(self.manifest)
        result = self.resolve()
        self.assertEqual(result.manifest, good)
        self.assertEqual(len(result.evidence['candidates']), 1)

    def test_no_candidates_has_explicit_empty_evidence(self):
        with self.assertRaises(ResolutionError) as caught: self.resolve()
        self.assertEqual(caught.exception.evidence['candidates'], [])

    def test_overlapping_context_roots_rejected(self):
        self.contexts['owner/prior/2'] = self.contexts['owner/heads/1'] / 'nested'
        self.contexts['owner/prior/2'].mkdir()
        with self.assertRaises(ValueError): self.resolve()

    def test_wrong_size_even_with_correct_hash_rejected(self):
        self.bundle('owner/heads/1')
        with self.assertRaises(ResolutionError):
            resolve_bundle(contexts=self.contexts, source_refs=tuple(self.contexts),
                manifest_name='manifest.json', manifest_pin=dict(pin(self.manifest), bytes=0),
                members={'head.bin': pin(b'head')})

    def test_unbound_context_and_unsafe_member_rejected(self):
        with self.assertRaises(ValueError):
            resolve_bundle(contexts=self.contexts, source_refs=['owner/heads/1'], manifest_name='manifest.json',
                manifest_pin=pin(self.manifest), members={'head.bin': pin(b'head')})
        with self.assertRaises(ValueError):
            resolve_bundle(contexts=self.contexts, source_refs=tuple(self.contexts), manifest_name='manifest.json',
                manifest_pin=pin(self.manifest), members={'../head.bin': pin(b'head')})


if __name__ == '__main__': unittest.main()
