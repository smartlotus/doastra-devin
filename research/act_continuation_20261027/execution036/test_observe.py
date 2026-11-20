"""Synthetic returned-slug reconciliation; no private or provider reads."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from . import observe
from .root import KERNEL


class TestReconciliation(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.base=Path(self.temp.name); (self.base/'submission').mkdir(); (self.base/'rendered').mkdir()
        self.submission=dict(ref='lotus30/provider-title-slug',kernelId=123,versionNumber=1)
        self.notebook=dict(nbformat=4,nbformat_minor=5,metadata={},cells=[dict(cell_type='code',source=['x=1\n','print(x)\n'],outputs=[],metadata={})])
        raw=json.dumps(self.notebook).encode(); digest=hashlib.sha256(raw).hexdigest()
        (self.base/'rendered/act019_cloud026.ipynb').write_bytes(raw)
        returned=copy.deepcopy(self.notebook); returned['cells'][0]['source']='x=1\nprint(x)\n'
        self.source=dict(metadata=dict(id=123,currentVersionNumber=1,ref=self.submission['ref'],isPrivate=True),blob=dict(source=json.dumps(returned)))
        self.write('ACTUAL_SAVE_RESPONSE.json',self.submission)
        self.write('INTENT.json',dict(ref=KERNEL,notebook_sha256=digest))
        self.write('RECONCILE_SOURCE.json',self.source)
        self.binding=dict(status='ACTUAL_RETURNED_ID_SOURCE_VERIFIED',requested_ref=KERNEL,actual_ref=self.submission['ref'],kernel_id=123,version=1,notebook_sha256=digest,automatic_resubmit=False,original_unknown_retained=True,comparison='not trusted')
        self.write('RECONCILED_BINDING.json',self.binding)

    def write(self,name,value): (self.base/'submission'/name).write_text(json.dumps(value))
    def tearDown(self): self.temp.cleanup()

    def test_returns_original_provider_slug_after_full_normalized_comparison(self):
        submission,notebook=observe.reconciled(self.base)
        module=observe.configured(submission=submission,notebook=notebook)
        self.assertEqual(module.KERNEL,'lotus30/provider-title-slug')
        self.assertFalse(observe.verify_source(self.source,submission,notebook)['provider_byte_identity_claimed'])

    def test_free_text_pass_cannot_override_changed_notebook_field(self):
        value=json.loads(self.source['blob']['source']);value['metadata']['changed']=True
        self.source['blob']['source']=json.dumps(value);self.write('RECONCILE_SOURCE.json',self.source)
        with self.assertRaises(ValueError):observe.reconciled(self.base)

    def test_wrong_returned_id_ref_version_or_privacy_refused(self):
        for key,value in [('id',124),('currentVersionNumber',2),('ref','lotus30/other'),('isPrivate',False)]:
            bad=copy.deepcopy(self.source);bad['metadata'][key]=value
            with self.assertRaises(ValueError):observe.verify_source(bad,self.submission,self.notebook)

    def test_changed_local_bytes_refused_even_when_json_equivalent(self):
        path=self.base/'rendered/act019_cloud026.ipynb';path.write_bytes(path.read_bytes()+b' ')
        with self.assertRaises(ValueError):observe.reconciled(self.base)

    def test_crlf_raw_intent_and_legacy_text_hash_need_append_only_proof(self):
        text=json.dumps(self.notebook,indent=2)+'\n'
        raw=text.replace('\n','\r\n').encode('utf8')
        path=self.base/'rendered/act019_cloud026.ipynb';path.write_bytes(raw)
        raw_sha=hashlib.sha256(raw).hexdigest();text_sha=hashlib.sha256(text.encode('utf8')).hexdigest()
        self.assertNotEqual(raw_sha,text_sha)
        self.write('INTENT.json',dict(ref=KERNEL,notebook_sha256=raw_sha))
        self.binding['notebook_sha256']=text_sha;self.write('RECONCILED_BINDING.json',self.binding)
        original=(self.base/'submission/RECONCILED_BINDING.json').read_bytes()
        with self.assertRaises(FileNotFoundError):observe.reconciled(self.base)
        proof=observe.reconciliation_byte_proof(self.base)
        self.assertEqual(proof['raw_notebook_sha256'],raw_sha)
        self.assertEqual(proof['utf8_universal_newline_sha256'],text_sha)
        self.write('RECONCILED_BYTE_IDENTITY037.json',proof)
        observe.reconciled(self.base)
        self.assertEqual((self.base/'submission/RECONCILED_BINDING.json').read_bytes(),original)
        # LF replacement preserves JSON and legacy text hash, but changes the
        # original raw bytes; the correction must never allow it.
        path.write_bytes(text.encode('utf8'))
        with self.assertRaises(ValueError):observe.reconciled(self.base)

    def test_correction_cannot_relabel_an_arbitrary_wrong_hash(self):
        self.binding['notebook_sha256']='0'*64;self.write('RECONCILED_BINDING.json',self.binding)
        with self.assertRaises(ValueError):observe.reconciliation_byte_proof(self.base)

    def test_live_source_is_verified_before_return_to_download_path(self):
        # operation runner is an injected subprocess result, no network call.
        module=observe.configured(submission=self.submission,notebook=self.notebook)
        bad=copy.deepcopy(self.source);bad['metadata']['id']=999
        class Result: returncode=0;stdout=json.dumps(bad)
        with self.assertRaisesRegex(ValueError,'identity/privacy'):
            module.operation(module.SOURCE_CODE,[],100,runner=lambda *a,**k:Result(),clock=lambda:0)


if __name__=='__main__':unittest.main()
