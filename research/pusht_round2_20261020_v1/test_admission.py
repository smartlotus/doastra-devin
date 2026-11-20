"""Real saved outcome fixtures and optimized-mode adversarial admission test."""
from pathlib import Path
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from .admission_audit import audit

ROOT=Path(__file__).resolve().parents[2]
CACHE=ROOT/'.runtime/pusht_round2_20261020_v1'
CONTRACT='a9136da136ec8dea2672a883b9018f76687210217d4296aca45c5e81e39530be'


class AdmissionTests(unittest.TestCase):
    def test_actual_positive_and_hold_failure_remain_distinct(self):
        positive=audit(CACHE/'qualification_root.tar',2036102999,CONTRACT)
        negative=audit(CACHE/'hold_fail_root.tar',2036103011,CONTRACT)
        self.assertEqual(positive['status'],'QUALIFIED_RAW_ADMISSION_PASS')
        self.assertTrue(positive['label_qualified'])
        self.assertEqual(negative['first_hit'],53)
        self.assertEqual(negative['held_controls'],5)
        self.assertFalse(negative['label_qualified'])

    def test_actual_censored_missing_trajectory_is_not_corrupt_or_trainable(self):
        result=audit(CACHE/'censored_root.tar',2036103021,CONTRACT)
        self.assertEqual(result['status'],'RESOURCE_CENSORED_PREFIX_AUDITED_NOT_TRAINABLE')
        self.assertEqual(result['trial_controls_recomputed'],25000)
        self.assertEqual(result['complete_sweeps'],22)
        self.assertEqual(result['charged_sweeps'],23)
        self.assertEqual(result['frames_checked'],770)
        self.assertFalse(result['label_qualified'])

    def test_python_optimized_mode_rejects_wrong_choice_with_valid_hashes(self):
        with tarfile.open(CACHE/'qualification_root.tar') as archive:
            files={m.name:archive.extractfile(m).read() for m in archive.getmembers()}
        row=json.loads(files['UNIT_RESULT.json']);name=row['plans'][0];plan=json.loads(files[name])
        plan['selected']=(plan['selected']+1)%48;files[name]=json.dumps(plan).encode()
        manifest=json.loads(files['ARTIFACT_MANIFEST.json'])
        entry=next(x for x in manifest if x['path']==name)
        entry.update(bytes=len(files[name]),sha256=hashlib.sha256(files[name]).hexdigest())
        files['ARTIFACT_MANIFEST.json']=json.dumps(manifest).encode()
        directory=CACHE/'admission_tests';directory.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            target=Path(temporary)/'synthetic_wrong_selection_valid_hashes.tar'
            with tarfile.open(target,'x') as archive:
                for name,content in files.items():
                    member=tarfile.TarInfo(name);member.size=len(content)
                    archive.addfile(member,io.BytesIO(content))
            code=('from research.pusht_round2_20261020_v1.admission_audit import audit;'
                  'import sys;audit(sys.argv[1],2036102999,sys.argv[2])')
            process=subprocess.run([sys.executable,'-B','-O','-c',code,str(target),CONTRACT],
                                   cwd=ROOT,capture_output=True,text=True,timeout=60)
            self.assertNotEqual(process.returncode,0)
            self.assertIn('Selected first strict minimum differs',process.stderr)


if __name__=='__main__':unittest.main()
