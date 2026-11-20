import copy
import hashlib
import io
import tarfile
import unittest
from research.can_kaggle_20261026.resume_20261028 import prepare as p
from research.can_kaggle_20261026.resume_20261028 import successor as s


class PreparationTests(unittest.TestCase):
    def archive(self, entries):
        out = io.BytesIO()
        with tarfile.open(fileobj=out, mode='w:gz') as tar:
            for name, data in entries:
                m=tarfile.TarInfo(name);m.size=len(data)
                tar.addfile(m, io.BytesIO(data))
        return out.getvalue()

    def test_exact_hash_not_just_size(self):
        expected={'a':dict(bytes=1,sha256=hashlib.sha256(b'a').hexdigest())}
        with self.assertRaises(ValueError):
            p.payloads(self.archive([('a',b'b'),('INPUT_MANIFEST.json',b'{}')]),expected)

    def test_duplicates_and_escape_rejected(self):
        for rows in [[('a',b'a'),('a',b'a')],[('../outside',b'a')]]:
            with self.assertRaises(ValueError):p.payloads(self.archive(rows), {})

    def test_real_prepared_input_readback(self):
        config=p.read(p.REPORT/'prepared001/INPUT_CONFIGURATION.json')
        self.assertEqual(239380, config['input_bytes'])
        for name,row in config['input_files'].items():
            self.assertEqual(row['sha256'],p.sha(p.REPORT/'prepared001/inputs'/name))
        with self.assertRaises(FileExistsError):p.prepare(p.REPORT/'prepared001')

    def test_successor_semantics_and_old_identity_rejection(self):
        base=p.REPORT/'successor001'
        parent=p.read(base/'PARENT_REFERENCE.json'); c=p.read(base/'CONTRACT_CANDIDATE.json')
        self.assertTrue(s.validate(parent,c))
        for key,value in [('controls',2),('engineering_seed',0),('job','CAN_MIN_PATH_DIAG_R4')]:
            wrong=copy.deepcopy(c);wrong[key]=value
            with self.assertRaises(ValueError):s.validate(parent,wrong)
        wrong=copy.deepcopy(c);wrong['source_files'][s.OLD_CORE]='0'*64
        with self.assertRaises(ValueError):s.validate(parent,wrong)
        with self.assertRaises(ValueError):s.dispatch(base,'python',admit=lambda **kw:True,run_owned=lambda **kw:None)

    def test_derived_core_only_changes_identity_gate(self):
        base=p.REPORT/'successor001'; c=p.read(base/'CONTRACT_CANDIDATE.json')
        for rel,digest in c['source_files'].items():
            self.assertEqual(digest,p.sha(base/'source'/rel))
            compile((base/'source'/rel).read_text(),rel,'exec')
        old=(p.ROOT/s.OLD_CORE).read_text().splitlines()
        new=(base/'source'/s.CORE).read_text().splitlines()
        self.assertEqual(old[:110],new[:110])
        self.assertEqual(old[111:],new[112:])


if __name__=='__main__':unittest.main()
