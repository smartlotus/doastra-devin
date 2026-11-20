import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import bootstrap as b

REPORT = b.ROOT/'reports/smolvla_kaggle_20261026/execution038'


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        REPORT.mkdir(parents=True,exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=REPORT)
        self.private = Path(self.tmp.name)
    def tearDown(self): self.tmp.cleanup()

    def test_actual_packet_plan_and_no_replay(self):
        calls=[]
        def upload(path,target):
            calls.append(('upload',target))
            return dict(status='READBACK_VERIFIED',sha256=b.sha(path),bytes=path.stat().st_size)
        ready=b.prepare(operation='smol_execution038_test',private=self.private,
                        call=lambda code,label:calls.append((label,code)),upload=upload)
        self.assertEqual(calls[0][0],'CONTINUATION_L4_ADMISSION')
        self.assertEqual(calls[-1][0],'CONTINUATION_UNPACK')
        self.assertIn('p["unpack"]',calls[-1][1])
        self.assertEqual(len(ready['receipts']),5)
        before=len(calls)
        with self.assertRaises(FileExistsError):
            b.prepare(operation='smol_execution038_test',private=self.private,
                      call=lambda *a:calls.append(a),upload=upload)
        self.assertEqual(len(calls),before)
        b.dispatch(ready,private=self.private,call=lambda code,label:compile(code,label,'exec'))
        with self.assertRaises(FileExistsError):
            b.dispatch(ready,private=self.private,call=lambda *a:self.fail('replayed'))

    def test_bad_transfer_stops_before_unpack(self):
        labels=[]
        with self.assertRaisesRegex(ValueError,'Unverified'):
            b.prepare(operation='smol_execution038_bad',private=self.private,
                      call=lambda code,label:labels.append(label),upload=lambda *a:{})
        self.assertNotIn('CONTINUATION_UNPACK',labels)

    def test_real_unpack_executes_before_private_creation(self):
        stage=self.private/'stage';stage.mkdir();base=self.private/'restored'
        shutil.copyfile(b.ROOT/'research/smolvla_kaggle_20261026/packet.py',stage/'packet.py')
        payload=b'def preflight(root,runtime=False):\n assert not (root/".private").is_symlink()\n return {"pass":True,"missing_input_count":79}\n'
        manifest=json.dumps({'files':{'resume_entry.py':{'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}}}).encode()
        archive=stage/'continuation001.tar'
        with tarfile.open(archive,'w') as out:
            for name,data in [('resume_entry.py',payload),('CONTINUATION_MANIFEST.json',manifest)]:
                info=tarfile.TarInfo(name);info.size=len(data);out.addfile(info,io.BytesIO(data))
        with patch.object(b,'PACKET_SHA',b.sha(archive)):
            code=b.unpack_code(stage.as_posix(),base.as_posix())
            exec(code,{})
            self.assertEqual((base/'resume_entry.py').read_bytes(),payload)
            self.assertTrue((base/'.private').is_dir())
            with self.assertRaises(FileExistsError):exec(code,{})

    def test_launcher_preserves_envelope_and_resource_checks(self):
        original=(b.ROOT/'reports/smolvla_base250_20261023_readback_fix/remote_launcher.py').read_text()
        rendered=b.launcher_source(original,'/content/example_bootstrap')
        # Only one argv expression changes; everything after Popen remains identical.
        self.assertEqual(original.split('],cwd=base',1)[1],rendered.split('],cwd=base',1)[1])
        self.assertIn('--packet-code',rendered)
        with self.assertRaises(ValueError):b.launcher_source(original+original,'/content/x')
        code=b.resource_code();compile(code,'resource','exec')
        self.assertIn("'L4' in names[0]",code)
        self.assertIn("'3.13.15'",code)


if __name__=='__main__': unittest.main(verbosity=2)
