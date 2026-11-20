"""Synthetic tiny tar and local notebook assembly; no original installation."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import consume

class Tests(unittest.TestCase):
    def setUp(self):
        consume.REPORT.mkdir(parents=True,exist_ok=True)
        self.tmp=Path(tempfile.mkdtemp(prefix='synthetic_',dir=consume.REPORT))
        (self.tmp/'SYNTHETIC_ONLY').write_text('No original recovery/provider/native claims')
    def archive(self,corrupt=False):
        import tarfile
        p=self.tmp/'fake.tar';wheel=b'not a real wheel'
        lock=dict(package='psutil',version='7.2.2',file='fake.whl',bytes=len(wheel),sha256=hashlib.sha256(wheel).hexdigest())
        with tarfile.open(p,'w') as t:
            for name,raw in [('LOCK.json',json.dumps(lock).encode()),('fake.whl',wheel+b'x' if corrupt else wheel)]:
                m=tarfile.TarInfo(name);m.size=len(raw);t.addfile(m,io.BytesIO(raw))
        return p,dict(bytes=p.stat().st_size,sha256=consume.sha(p))
    def test_missing_original_does_not_mark_consumed(self):
        result=consume.prepare(self.tmp/'missing',recovery=self.tmp/'not_arrived')
        self.assertEqual(result['status'],'WAIT_OPS_ORIGINAL_PSUTIL');self.assertFalse(result['consumed'])
        self.assertFalse((self.tmp/'missing/LOCAL_INPUTS.json').exists())
    def test_wrong_outer_and_inner_hash_refused(self):
        p,row=self.archive(corrupt=True)
        with self.assertRaises(ValueError):consume.inspect_psutil(p)
        with patch.object(consume,'PSUTIL',row):
            with self.assertRaisesRegex(ValueError,'INNER_HASH'):consume.inspect_psutil(p)
    def test_consumption_and_original_builder(self):
        p,row=self.archive();intent=consume.read(consume.OLD/'INTENT.template.json');mounts=consume.read(consume.OLD/'MOUNTS.template.json')
        intent.update(nonce='a'*32,ref='lotus30/b2-hold010-synthetic',namespace_parent_id='synthetic')
        for key in ('python_root','native_environment','psutil_supplement','source_packet'):intent['launch_config'][key]='/kaggle/input/synthetic/'+key
        intent['launch_config']['libraries']={k:'/kaggle/input/synthetic/lib'+str(i) for i,k in enumerate(intent['launch_config']['libraries'])}
        for key in mounts:mounts[key]='b'*64 if key=='bootstrap_sha256' else '/kaggle/input/synthetic/'+key
        ip=self.tmp/'intent.json';mp=self.tmp/'mounts.json';consume.save(ip,intent);consume.save(mp,mounts)
        realverify=consume.verify
        def verify(path,expected):
            if Path(path)==consume.NATIVE_PATH or Path(path).name=='hold006_source_inputs.tar':
                return dict(expected,path=str(path),synthetic_only=True)
            return realverify(path,expected)
        with patch.object(consume,'PSUTIL',row),patch.object(consume,'verify',verify):
            pending=consume.prepare(self.tmp/'pending',psutil=p)
            self.assertEqual(pending['status'],'LOCAL_ORIGINAL_CONSUMED_WAIT_ROOT_CONFIG')
            self.assertFalse((self.tmp/'pending/notebook.ipynb').exists())
            result=consume.prepare(self.tmp/'ready',psutil=p,intent_path=ip,mounts_path=mp)
        self.assertEqual(result['status'],'LOCAL_NOTEBOOK_PREPARED_NOT_ADMITTED')
        self.assertEqual(result['notebook_sha256'],consume.sha(self.tmp/'ready/notebook.ipynb'))
        with self.assertRaises(FileExistsError):consume.prepare(self.tmp/'ready',psutil=p)

if __name__=='__main__':unittest.main(verbosity=2)
