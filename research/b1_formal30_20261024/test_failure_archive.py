import json,tempfile,unittest
from pathlib import Path
from .failure_archive import select
from .runtime import CloseoutNamespaceLease
from research.pusht_formal_act_20261024.portable_unit.manifest import sha

ROOT=Path(__file__).resolve().parents[2]

class FailureSelectionTests(unittest.TestCase):
    def test_closeout_namespace_preserves_actual_expiry_failure(self):
        class Credential:
            def require(self,seconds,closeout=False):
                if not closeout:raise RuntimeError('USER_STOP')
                if seconds>60:raise TimeoutError('Actual expiry')
        raw=Credential()
        with self.assertRaises(RuntimeError):raw.require(60)
        lease=CloseoutNamespaceLease(raw);lease.require(60)
        with self.assertRaises(TimeoutError):lease.require(61)

    def test_only_exact_provider_backed_bytes_omitted(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as directory:
            base=Path(directory);run=base/'runs/model';run.mkdir(parents=True)
            capsule=run/'state.pt';capsule.write_bytes(b'saved full state')
            archive=run/'state.tar';archive.write_bytes(b'saved archive')
            unsaved=run/'partial.pt';unsaved.write_bytes(b'unsaved state')
            private=base/'private';private.mkdir();(private/'access.json').write_text('private fixture')
            proof=run/'provider/generation';proof.mkdir(parents=True)
            row=dict(status='B1_FULL_STATE_PROVIDER_VERIFIED',file_id='fixture',
                tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',sha256=sha(archive),bytes=archive.stat().st_size,
                checkpoint_sha256=sha(capsule),checkpoint_bytes=capsule.stat().st_size)
            (proof/'PROVIDER.json').write_text(json.dumps(row))
            files,omitted=select(base)
            self.assertEqual(set(omitted),{'runs/model/state.pt','runs/model/state.tar'})
            self.assertIn('runs/model/partial.pt',files)
            self.assertFalse(any('access.json' in p for p in files))
            capsule.write_bytes(b'changed state')
            files,omitted=select(base)
            self.assertIn('runs/model/state.pt',files)
            self.assertNotIn('runs/model/state.pt',omitted)

    def test_incomplete_provider_proof_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as directory:
            base=Path(directory);proof=base/'runs/model/provider/generation';proof.mkdir(parents=True)
            (proof/'PROVIDER.json').write_text('{"status":"UPLOAD_PENDING"}')
            with self.assertRaisesRegex(ValueError,'Incomplete'):select(base)

if __name__=='__main__':unittest.main()
