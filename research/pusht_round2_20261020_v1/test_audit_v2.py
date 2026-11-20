"""Ensure valid hashes cannot hide an incorrect scientific candidate choice."""
from pathlib import Path
import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from .audit_archive_v2 import audit

ROOT=Path(__file__).resolve().parents[2]
ARCHIVE=ROOT/'.runtime/pusht_round2_20261020_v1/qualification_root.tar'
CONTRACT='a9136da136ec8dea2672a883b9018f76687210217d4296aca45c5e81e39530be'


class SemanticAuditTests(unittest.TestCase):
    @unittest.skipUnless(ARCHIVE.exists(),'Actual downloaded qualification archive required')
    def test_actual_qualification_full_candidate_and_action_audit(self):
        result=audit(ARCHIVE,2036102999,CONTRACT)
        self.assertEqual(result['candidates_recomputed'],96)
        self.assertEqual(result['trial_controls_recomputed'],2308)
        self.assertTrue(result['live_selected_path_and_hold_actions_checked'])

    @unittest.skipUnless(ARCHIVE.exists(),'Actual downloaded qualification archive required')
    def test_wrong_candidate_rejected_even_after_manifest_hashes_are_updated(self):
        with tarfile.open(ARCHIVE) as source:
            files={m.name:source.extractfile(m).read() for m in source.getmembers()}
        row=json.loads(files['UNIT_RESULT.json']);plan_name=row['plans'][0]
        plan=json.loads(files[plan_name]);plan['selected']=(plan['selected']+1)%48
        files[plan_name]=json.dumps(plan).encode()
        manifest=json.loads(files['ARTIFACT_MANIFEST.json'])
        item=next(a for a in manifest if a['path']==plan_name)
        item.update(bytes=len(files[plan_name]),sha256=hashlib.sha256(files[plan_name]).hexdigest())
        files['ARTIFACT_MANIFEST.json']=json.dumps(manifest).encode()
        temporary_root=ROOT/'.runtime/pusht_round2_20261020_v1/audit_tests'
        temporary_root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            mutated=Path(directory)/'wrong_selection_with_valid_manifest.tar'
            with tarfile.open(mutated,'x') as output:
                for name,content in files.items():
                    member=tarfile.TarInfo(name);member.size=len(content)
                    output.addfile(member,io.BytesIO(content))
            with self.assertRaises(AssertionError):audit(mutated,2036102999,CONTRACT)


if __name__=='__main__':unittest.main()
