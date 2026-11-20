import json
from pathlib import Path
import tempfile
import unittest

from scripts.maintenance.b1_committed_dedup import digest, preflight, sha


class CommittedPreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / '.runtime')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'unit000/export').mkdir(parents=True)
        (self.root / 'unit001/predecessor_packet').mkdir(parents=True)
        source = self.root / 'unit000/export/state.pt';source.write_bytes(b'accepted capsule')
        target = self.root / 'unit001/predecessor_packet/state.pt';target.write_bytes(source.read_bytes())
        archive = self.root / 'unit000/archive.tar';archive.write_bytes(b'unique archive')
        receipt = dict(status='KAGGLE_SEGMENT_FULL_STATE_ACCEPTED_NOT_CAMPAIGN_ADMISSION',
                       provider_artifact_verified=True, capsule_sha256=sha(source),
                       capsule_bytes=source.stat().st_size, archive_sha256=sha(archive),
                       archive_bytes=archive.stat().st_size, runtime_revision_sha256='revision')
        receipt_path=source.parent/'B1_PREDECESSOR_ACCEPTANCE.json'
        receipt_path.write_text(json.dumps(receipt))
        self.controller = dict(schema='b1.segment-controller.v1',next_index=2,
                               runtime_revision_sha256='revision', committed_units=[dict(index=0,
                               receipt_sha256=digest(receipt), receipt_file_sha256=sha(receipt_path),
                               capsule_sha256=sha(source), archive_sha256=sha(archive))])
        self.pin = dict(index=0, receipt=digest(receipt), capsule=sha(source),
                        archive='unit000/archive.tar', target='unit001/predecessor_packet/state.pt')
        self.save()

    def save(self):
        (self.root/'controller.json').write_text(json.dumps(self.controller))

    def test_committed_copies_allowed(self):
        self.assertEqual(preflight(self.root,[self.pin])[0]['expected_reclaimed_bytes'],16)

    def test_active_or_uncommitted_refused(self):
        self.controller['next_index']=1;self.save()
        with self.assertRaises(ValueError):preflight(self.root,[self.pin])
        self.controller['next_index']=2;self.controller['committed_units']=[];self.save()
        with self.assertRaises(ValueError):preflight(self.root,[self.pin])

    def test_tampered_artifact_refused(self):
        (self.root/'unit000/archive.tar').write_bytes(b'tampered')
        with self.assertRaises(ValueError):preflight(self.root,[self.pin])


if __name__ == '__main__':unittest.main()
