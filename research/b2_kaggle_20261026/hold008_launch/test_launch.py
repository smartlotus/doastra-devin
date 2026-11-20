"""Injected fake setup/child only; never imports native dependencies."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import launch


class TestLaunch(unittest.TestCase):
    def setUp(self):
        # Synthetic allocation fixture only; production capacity guard unchanged.
        fake=patch.object(launch.shutil,'disk_usage',return_value=SimpleNamespace(free=8*1024**3))
        fake.start();self.addCleanup(fake.stop)
    def fixture(self):
        base=Path(tempfile.mkdtemp(prefix='synthetic_',dir=HERE.parents[2]/'reports/b2_kaggle_20261026/hold008_launch'))
        (base/'SYNTHETIC_ONLY').write_text('No provider, native, installation or real grant')
        source=base/'packet.tar'
        with tarfile.open(source,'w') as t:
            b=b'fixture only'; entry=tarfile.TarInfo('fixture.txt');entry.size=len(b);t.addfile(entry,io.BytesIO(b))
        dummy=base/'original.tar';dummy.write_bytes(b'not opened by fake installer')
        row=lambda p:{'bytes':p.stat().st_size,'sha256':launch.sha(p)}
        assets={'plan_sha256':'p','freeze_sha256':'f','source_packet':row(source),'source_files':{'fixture.txt':{'bytes':12,'sha256':hashlib.sha256(b'fixture only').hexdigest()}},'native_environment':row(dummy),'psutil_supplement':row(dummy),'python_files':{},'libraries':{}}
        provider={'kernel_id':123,'version':1,'ref':'SYNTHETIC_NOT_PROVIDER'}
        common={'owner':launch.ROOT_OWNER,**provider}
        receipts={'provider':{**common,'kind':'ROOT_ACTUAL_PROVIDER','source_verified':True,'accelerator':'none','observed_epoch':1000,'started_epoch':1000,'hard_deadline_epoch':3400},
            'resource':{**common,'kind':'ROOT_ACTUAL_RESOURCE','cpu_only':True,'render_slot_exclusive':True,'hard_deadline_epoch':3400},
            'storage':{**common,'kind':'ROOT_ACTUAL_STORAGE','output_cap_bytes':512*1024**2,'persistence':'KAGGLE_OUTPUT_ROOT_COLLECTION_REQUIRED','hard_deadline_epoch':3400},
            'short_grant':{**common,'kind':'ROOT_ACTUAL_SHORT_GRANT','issued_epoch':1000,'expires_at_epoch':3400,'native_authorized':True,'plan_sha256':'p','freeze_sha256':'f','source_packet_sha256':launch.sha(source)}}
        refs={}
        for name,value in receipts.items():
            path=base/(name+'.json');launch.save(path,value);refs[name]={'path':str(path),**row(path)}
        c={'owner':launch.ROOT_OWNER,'cpu_only':True,'provider':provider,'receipts':refs,'output':str(base/'output'),
           'python_root':str(base),'native_environment':str(dummy),'psutil_supplement':str(dummy),'source_packet':str(source),'libraries':{}}
        return base,c,assets

    def test_full_orchestration_uses_original_eight_unit_entry_once(self):
        base,c,a=self.fixture(); calls=[]; now=[1000.]
        def prepare(c,a,base,deadline,**kwargs):
            now[0]+=40; (base/'logs').mkdir();return Path('fake-python'),{}
        def run(argv,env,deadline,log):
            calls.append(argv);self.assertIn('--mode',argv);self.assertIn('native',argv)
            run=Path(argv[argv.index('--run')+1]);commits={}
            for i in range(8):
                path=run/'units'/str(i)/'COMMITTED.json';launch.save(path,{'files':{}});commits[str(i)]=launch.sha(path)
            launch.save(run/'COMMITTED.json',{'synthetic':False,'units':list(range(8)),'unit_commits':commits})
            return '', ''
        launch.execute(c,assets=a,mount=Path,prepare=prepare,run=run,clock=lambda:now[0],monotonic=lambda:now[0],boot=lambda:'FAKE_BOOT',check_host=False)
        self.assertEqual(len(calls),1)
        binding=launch.read(base/'output/ACTUAL_BINDING.json')
        self.assertEqual(binding['provider_deadline_epoch'],3400)
        self.assertEqual(binding['setup_elapsed_seconds'],40)
        with self.assertRaises(FileExistsError):
            launch.execute(c,assets=a,mount=Path,check_host=False)

    def test_setup_consumption_cannot_reset_provider_window(self):
        base,c,a=self.fixture();now=[1000.]
        def prepare(*args,**kwargs):now[0]+=361;return 'fake',{}
        with self.assertRaisesRegex(RuntimeError,'FAILED_NO_REPLAY'):
            launch.execute(c,assets=a,mount=Path,prepare=prepare,clock=lambda:now[0],monotonic=lambda:now[0],check_host=False)
        result=launch.read(base/'output/FAILED_NO_REPLAY.json')
        self.assertEqual(result['reason_code'],'SETUP_USED_FULL_EIGHT_ATTEMPT_MARGIN_NO_SCIENCE')
        self.assertFalse((base/'output/ACTUAL_BINDING.json').exists())

    def test_missing_expired_wrong_provider_and_secret_fields_refused(self):
        for fault in ('expired','provider','secret','hash'):
            base,c,a=self.fixture();ref=c['receipts']['short_grant'];path=Path(ref['path']);g=launch.read(path)
            if fault=='expired':g['expires_at_epoch']=1100
            if fault=='provider':g['kernel_id']=999
            if fault=='secret':g['access_token']='SYNTHETIC_SECRET_NEVER_ACCEPT'
            if fault=='hash':g['freeze_sha256']='changed'
            path.write_text(json.dumps(g));ref.update(bytes=path.stat().st_size,sha256=launch.sha(path))
            with self.assertRaises(ValueError):launch.admission(c,a,1000,mount=Path)

    def test_tampered_asset_and_traversal_do_not_launch(self):
        base,c,a=self.fixture();Path(c['source_packet']).write_bytes(b'corrupt')
        with self.assertRaises(RuntimeError):launch.execute(c,assets=a,mount=Path,check_host=False,clock=lambda:1000)
        tar=base/'bad.tar'
        with tarfile.open(tar,'w') as t:
            e=tarfile.TarInfo('../escape');e.size=1;t.addfile(e,io.BytesIO(b'x'))
        with self.assertRaises(ValueError):launch.unpack(tar,base/'unpack',1024)

    def test_science_failure_preserved_no_retry(self):
        base,c,a=self.fixture()
        def prepare(c,a,base,*args,**kwargs):(base/'logs').mkdir();return 'fake',{}
        def run(*args,**kwargs):raise TimeoutError('fake child uncertain')
        with self.assertRaises(RuntimeError):launch.execute(c,assets=a,mount=Path,prepare=prepare,run=run,clock=lambda:1000,boot=lambda:'fake',check_host=False)
        self.assertTrue((base/'output/FAILED_NO_REPLAY.json').exists())
        with self.assertRaises(FileExistsError):launch.execute(c,assets=a,check_host=False)

    def test_offline_restore_command_path_with_fake_process(self):
        base,c,a=self.fixture(); dest=base/'restore_test';dest.mkdir()
        def archive(path,files):
            with tarfile.open(path,'w') as t:
                for name,data in files.items():
                    entry=tarfile.TarInfo(name);entry.size=len(data);t.addfile(entry,io.BytesIO(data))
        lock=b'fixture==1 --hash=sha256:fake\n'
        manifest=json.dumps({'assets':[{'path':'requirements.lock','bytes':len(lock),'sha256':hashlib.sha256(lock).hexdigest()}]}).encode()
        environment=base/'env_test.tar';archive(environment,{'manifest.json':manifest,'requirements.lock':lock})
        wheel=b'synthetic wheel'; extra_lock=json.dumps({'file':'psutil.whl','bytes':len(wheel),'sha256':hashlib.sha256(wheel).hexdigest(),'package':'psutil','version':'7.2.2'}).encode()
        supplement=base/'extra_test.tar';archive(supplement,{'LOCK.json':extra_lock,'psutil.whl':wheel})
        c.update(native_environment=str(environment),psutil_supplement=str(supplement))
        a.update(environment_manifest_sha256=hashlib.sha256(manifest).hexdigest(),versions={'mujoco':'3.3.7','psutil':'7.2.2'})
        calls=[]
        def process(argv,env,deadline,log):
            calls.append(list(map(str,argv)))
            if argv[0]=='dpkg-deb' and not (dest/'runtime/usr/bin/python3.13').exists():
                binary=dest/'runtime/usr/bin/python3.13';binary.parent.mkdir(parents=True);binary.write_bytes(b'fake-python')
                hook=dest/'runtime/usr/lib/python3.13/sitecustomize.py';hook.parent.mkdir(parents=True);hook.symlink_to('/etc/python3.13/sitecustomize.py')
                target=dest/'runtime/etc/python3.13/sitecustomize.py';target.parent.mkdir(parents=True);target.write_bytes(b'')
            if '-c' in argv:return json.dumps({'python':launch.exact_runtime.EXPECTED,'versions':a['versions']}),''
            return '', ''
        with patch.object(launch.exact_runtime,'BINARY_SHA',hashlib.sha256(b'fake-python').hexdigest()):
            python,env=launch.prepare_environment(c,a,dest,9999,run=process,mount=Path)
        install=[args for args in calls if 'install' in args]
        self.assertEqual(len(install),2)
        self.assertIn('--require-hashes',install[0]);self.assertIn('--no-deps',install[1])
        self.assertTrue(all('--no-index' in args for args in install))
        self.assertEqual(env['MUJOCO_GL'],'osmesa')


if __name__=='__main__':unittest.main(verbosity=2)
