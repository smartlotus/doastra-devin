import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from . import entry,build,root,accept

class Deployment(unittest.TestCase):
    def setUp(self):
        build.OUT.mkdir(parents=True,exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(prefix='offline_test_',dir=build.OUT);self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)

    def test_measurement_roundtrip_and_no_models(self):
        measurement=self.base/'measurement';measurement.mkdir();out=self.base/'out';out.mkdir()
        (measurement/'case01/observations').mkdir(parents=True)
        (measurement/'case01/observations/000000.npz').write_bytes(b'fixture-only-not-real-observation')
        entry.save(measurement/'TERMINAL.json',{'status':'TEST_FIXTURE'})
        rows=[dict(path=p.relative_to(measurement).as_posix(),bytes=p.stat().st_size,sha256=entry.sha(p)) for p in sorted(measurement.rglob('*')) if p.is_file()]
        entry.save(measurement/'INVENTORY.json',dict(files=rows))
        entry.archive_measurement(measurement,out,time.monotonic(),self.base/'STOP')
        self.assertLessEqual(sum(p.stat().st_size for p in out.iterdir()),entry.CAP)
        restored=accept.extract(out/'MEASUREMENT.tar',entry.read(out/'ARCHIVE.json'),self.base/'restored')
        self.assertEqual((restored/'case01/observations/000000.npz').read_bytes(),b'fixture-only-not-real-observation')
        (measurement/'checkpoint.pt').write_bytes(b'not-allowed')
        with self.assertRaisesRegex(ValueError,'NON_MEASUREMENT'):entry.archive_measurement(measurement,out,time.monotonic(),self.base/'STOP')

    def test_closeout_deadline_and_secret_reject(self):
        measurement=self.base/'measurement';measurement.mkdir();out=self.base/'out';out.mkdir()
        entry.save(measurement/'ERROR.json',{'test':'synthetic-private-token'})
        with self.assertRaisesRegex(ValueError,'SECRET'):entry.archive_measurement(measurement,out,time.monotonic(),self.base/'STOP','synthetic-private-token')
        with self.assertRaises(TimeoutError):entry.archive_measurement(measurement,out,time.monotonic()-2401,self.base/'STOP')
        with patch.object(entry,'CAP',2):
            with self.assertRaisesRegex(ValueError,'CAP'):entry.archive_measurement(measurement,out,time.monotonic(),self.base/'STOP')
        with patch.object(entry,'CAP',65540):
            with self.assertRaisesRegex(ValueError,'ACTUAL_RETURN_OUTPUT_CAP'):entry.archive_measurement(measurement,out,time.monotonic(),self.base/'STOP')

    def test_rendered_route_and_observer_original_identity(self):
        base=self.base/'root';base.mkdir();private=base/'bootstrap/private';private.mkdir(parents=True)
        asset=dict(bytes=30,sha256='f'*64);expiry=time.time()+3600
        entry.save(private/'READBACK.json',dict(version=1,private=True,full_byte_readback_verified=True,files={'access.json':asset},expires_at_epoch=expiry))
        entry.save(private/'INTENT.json',dict(ref=root.ACCESS,version=1,private=True,**asset,expires_at_epoch=expiry))
        entry.save(base/'PLAN.json',dict(science_plan_sha256=entry.PLAN_SHA,source_binding_sha256=entry.sha(root.SOURCE/'BINDING026.json')))
        with patch.object(root,'BASE',base):
            root.render();fields=root.fields();self.assertEqual(fields['new_title'],root.REF.split('/')[1])
            notebook=entry.read(base/'rendered/act019_cloud026.ipynb')
            self.assertEqual(notebook['metadata']['kernelspec']['name'],'python3')
            code=''.join(notebook['cells'][0]['source']);compile(code,'fixture','exec')
            self.assertIn('feedback_deploy039.entry import notebook_main',code)
            self.assertEqual(len(fields['dataset_data_sources']),5)
            op=base/'submission';op.mkdir()
            entry.save(op/'ACTUAL_SAVE_RESPONSE.json',dict(ref=root.REF,kernelId=123,versionNumber=1))
            entry.save(op/'INTENT.json',dict(plan_sha256=entry.sha(base/'PLAN.json'),notebook_sha256=entry.sha(base/'rendered/act019_cloud026.ipynb')))
            observer=root.observer();compile(observer.OUTPUT_CODE,'fixture-observer','exec')
            self.assertIn('MEASUREMENT',observer.OUTPUT_CODE);self.assertNotIn('act019_results',observer.OUTPUT_CODE)
            with self.assertRaises(FileExistsError):root.submit(None)

    def test_source_package_frozen_closure(self):
        import tarfile
        binding=entry.read(root.SOURCE/'BINDING026.json')
        self.assertEqual(entry.sha(root.SOURCE/'source026.bin'),binding['archive_sha256'])
        entry_name='research/act_continuation_20261027/feedback_deploy039/entry.py'
        self.assertEqual(entry.sha(entry.ROOT/entry_name),binding['members'][entry_name])
        with tarfile.open(root.SOURCE/'source026.bin') as tar:
            members={m.name:tar.extractfile(m).read() for m in tar}
        plan=json.loads(members[entry.REPORT+'/PLAN.json'])
        for name,digest in plan['source_sha256'].items():self.assertEqual(build.sha(members[name]),digest)
        for name in ('research/act_time_20261021/formal_native.py','research/pusht_formal_eval_20261024/restore_environment.py','research/pusht_dataset192_cloud_20261022/common.py'):
            compile(members[name],name,'exec')

    def test_isolated_packet_imports_without_repository_fallback(self):
        import subprocess
        import sys
        import tarfile
        packet=self.base/'packet';packet.mkdir()
        with tarfile.open(root.SOURCE/'source026.bin') as tar:tar.extractall(packet,filter='data')
        code='import sys;from pathlib import Path;root=Path(sys.argv[1]).resolve();sys.path.insert(0,str(root));'
        code+='import research.act_continuation_20261027.feedback_deploy039.entry;'
        code+='import research.act_continuation_20261027.feedback038.collect;'
        code+='import research.act_continuation_20261027.feedback038.analyze;'
        code+='import research.pusht_formal_eval_20261024.restore_environment;'
        code+='import research.pusht_formal_eval_20261024.restore_model;'
        code+='import research.act_time_20261021.formal_native;'
        code+='import research.act_time_kaggle_20261026.revision007_launch.bootstrap;'
        code+='assert all(Path(m.__file__).resolve().is_relative_to(root) for n,m in sys.modules.items() if n.startswith("research") and getattr(m,"__file__",None));print("PACKET_IMPORTS_ONLY_NO_MODEL_OR_NATIVE_CALLS")'
        result=subprocess.run([sys.executable,'-I','-B','-c',code,str(packet)],cwd=packet,capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('PACKET_IMPORTS_ONLY',result.stdout)

if __name__=='__main__':unittest.main()
