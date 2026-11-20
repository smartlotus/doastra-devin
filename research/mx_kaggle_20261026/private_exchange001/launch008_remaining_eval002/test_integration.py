import ast
import json
from pathlib import Path
import tempfile
import tarfile
import time
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from . import launch,remaining
from . import continuation

HERE=Path(__file__).parent
ROOT=HERE.resolve().parents[3]

class IntegrationTests(unittest.TestCase):
    def test_opaque_metadata_filename_preserves_original_bytes_and_science(self):
        old=HERE.parent/'launch008_remaining_eval001'
        manifest=remaining.read(HERE/'SOURCE_PACKET.json')
        self.assertEqual(manifest['schema'],'mx008.remaining-eval.source002')
        self.assertEqual(len(manifest['files']),7)
        self.assertIn('recovery_metadata.tar.bin',manifest['files'])
        self.assertNotIn('recovery_metadata.tar',manifest['files'])
        self.assertFalse(any(n.endswith(('.tar','.zip','.gz')) for n in manifest['files']))
        self.assertEqual(remaining.sha(HERE/'source/recovery_metadata.tar.bin'),remaining.sha(old/'source/recovery_metadata.tar'))
        with tarfile.open(HERE/'source/recovery_metadata.tar.bin') as archive:
            self.assertEqual(len(archive.getmembers()),544)
        self.assertEqual((HERE/'remaining.py').read_bytes(),(old/'remaining.py').read_bytes())
        self.assertEqual((HERE/'runtime.py').read_text(encoding='utf8'),
            (old/'runtime.py').read_text(encoding='utf8').replace('launch008_remaining_eval001','launch008_remaining_eval002'))
        self.assertEqual((HERE/'continuation.py').read_text(encoding='utf8'),
            (old/'continuation.py').read_text(encoding='utf8').replace('launch008_remaining_eval001','launch008_remaining_eval002').replace('recovery_metadata.tar','recovery_metadata.tar.bin'))
        for name,digest in remaining.read(HERE/'PREDECESSOR_FILES.json').items():
            self.assertEqual(remaining.sha(old/name),digest)

    def test_original_configure_gets_revision_and_exact_supervisor_route(self):
        from research.mx_kaggle_20261026.private_exchange001 import packet
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            base=Path(tmp).resolve();prep=base/'preparation';package=prep/'package';package.mkdir(parents=True)
            with tarfile.open(HERE/'source/packet010.tar.bin') as archive:
                (package/'MX_NAMESPACE.json').write_bytes(archive.extractfile('MX_NAMESPACE.json').read())
            cfg=dict(preparation=str(prep),job_profile={},run_root=str(base/'run'),access_path=str(base/'private/access'),
                exchange_base=str(base/'exchange'),endpoint='fixture@new',control=str(base/'control'),public_result=str(base/'result'),
                wall_seconds=3000,publication_seconds=600,stop_grace_seconds=600,logical_base='/fixture',boot_id='fixture',
                overlay_manifest_sha256='fixture',remaining_eval_revision={'restore':{'fixture':True}})
            settings=base/'settings.json';remaining.write(settings,cfg)
            module=continuation.load(HERE/'source/continuation_remaining.py','remaining_route_fixture',
                remaining.read(HERE/'SOURCE_PACKET.json')['files']['continuation_remaining.py']['sha256'])
            routes=[];process=SimpleNamespace(run=lambda argv,**kw:routes.append(argv))
            previous=SimpleNamespace(subprocess=process)
            def resume(*args):
                result=packet.configure(settings,remaining.sha(settings),base/'configured')
                actual=remaining.read(result['runtime_config'])
                self.assertEqual(actual['remaining_eval_revision'],cfg['remaining_eval_revision'])
                self.assertFalse(actual['resume'])
                self.assertFalse(remaining.read(actual['job_config'])['resume'])
                self.assertEqual(remaining.sha(result['runtime_config']),result['runtime_sha256'])
                previous.subprocess.run(['python','-B','-m','research.mx_kaggle_20261026.private_exchange001.runtime','supervise'])
                return result
            previous.resume=resume;original_configure=packet.configure
            with patch.object(module,'load',return_value=previous):
                module.continue_prepared('fixture','admission','sha','receipt',settings,remaining.sha(settings))
            self.assertIs(packet.configure,original_configure)
            self.assertIs(previous.subprocess,process)
            self.assertEqual(routes[0][3],module.PACKAGE+'.runtime')
            target=package/Path(module.PACKAGE.replace('.','/'))
            for name in ('runtime.py','remaining.py'):
                self.assertEqual(remaining.sha(target/name),module.EXPECTED[name])

    def test_actual_packet_transport_and_generated_settings(self):
        # Exercise the shipped source, real namespace/BoundaryAccess ABI and
        # metadata extraction. Only provider responses, capsules and flock are fixtures.
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            base=Path(tmp).resolve(); prep=base/'preparation';prep.mkdir()
            source=base/'source';source.mkdir()
            with tarfile.open(HERE/'source/packet010.tar.bin') as archive:
                for name in ('MX_DRIVE_TRANSPORT.py','MX_NAMESPACE.json'):
                    (source/name).write_bytes(archive.extractfile(name).read())
            module=continuation.load(HERE/'source/continuation_remaining.py','remaining_settings_fixture',
                remaining.read(HERE/'SOURCE_PACKET.json')['files']['continuation_remaining.py']['sha256'])
            original_load=module.load; calls=[]
            def fixture_load(path,name,digest):
                loaded=original_load(path,name,digest)
                if Path(path).name=='remaining.py':
                    loaded.CAPSULES={a:(__import__('hashlib').sha256(a.encode()).hexdigest(),2) for a in ('C0','C1')}
                else:
                    class API:
                        def __init__(self,auth):self.auth=auth
                        def metadata(self,identity):
                            calls.append(('namespace',identity))
                            return dict(mimeType='application/vnd.google-apps.folder',appProperties={'doastra_line':'mx01'})
                        def verify_bytes(self,identity,digest,size,sink):
                            arm=next(a for a,i in remaining.CAPSULE_IDS.items() if i==identity)
                            calls.append(('GET',arm));sink.write(arm.encode());return 2
                    loaded.DriveAPI=API
                    loaded.lock=lambda path:nullcontext()  # Windows-only fixture, no production lock mutation.
                return loaded
            access=base/'access.json';access.write_text(json.dumps({'expires_at_epoch':time.time()+5000}))
            cfg=dict(preparation=str(prep),bootstrap_path=str(access),bootstrap_sha256=remaining.sha(access),
                run_root=str(base/'newrun'),endpoint='fixture/new@fresh',boot_id='fixture-boot',
                logical_base='/fixture/new',provider_deadline_epoch=time.time()+4800,job_profile={})
            settings=base/'settings.json';remaining.write(settings,cfg)
            with patch.object(module,'load',side_effect=fixture_load),patch.object(module.shutil,'disk_usage',return_value=SimpleNamespace(free=20*1024**3)):
                result=module.compile_settings(settings,remaining.sha(settings),base/'compiled.json')
            actual=remaining.read(base/'compiled.json')
            self.assertEqual(result['settings_sha256'],remaining.sha(base/'compiled.json'))
            self.assertEqual(calls,[('namespace','1iR13YCRiZvHKdyEZzdFmTC0pwkWOGKHI'),('GET','C0'),('GET','C1')])
            self.assertTrue(1200<actual['wall_seconds']<=4710)
            self.assertEqual(actual['publication_seconds'],600)
            self.assertEqual(actual['stop_grace_seconds'],600)
            restore=actual['remaining_eval_revision']['restore']
            self.assertEqual(remaining.sha(Path(restore['evidence'])/'PARTIAL_READBACK.json'),remaining.READBACK)
            self.assertEqual(remaining.sha(restore['terminal']),remaining.TERMINAL)
            self.assertEqual(remaining.sha(restore['packet']),remaining.PACKET)
            self.assertEqual(Path(restore['c0']).read_bytes(),b'C0')
            self.assertFalse(Path(cfg['run_root']).exists())

    def test_generated_source_seals_and_exact_seven_file_freeze(self):
        manifest=remaining.read(HERE/'SOURCE_PACKET.json')
        self.assertEqual(remaining.sha(HERE/'launch.py'),manifest['launch_sha256'])
        self.assertEqual(set(p.name for p in (HERE/'source').iterdir() if p.is_file()),set(manifest['files']))
        for name,ref in manifest['files'].items():
            self.assertEqual(remaining.sha(HERE/'source'/name),ref['sha256'])
            self.assertEqual((HERE/'source'/name).stat().st_size,ref['bytes'])
        generated=continuation.load(HERE/'source/continuation_remaining.py','sealed_source_fixture',
            manifest['files']['continuation_remaining.py']['sha256'])
        expected=(HERE/'continuation.py').read_text(encoding='utf8').replace('EXPECTED = {}','EXPECTED = '+repr(generated.EXPECTED))
        self.assertEqual((HERE/'source/continuation_remaining.py').read_text(encoding='utf8'),expected)
        for name in ('remaining.py','runtime.py'):
            self.assertEqual(remaining.sha(HERE/name),manifest['files'][name]['sha256'])
        cfg=remaining.read(ROOT/'reports/mx_kaggle_20261026/private_exchange001/launch008_prefix_fix/frozen001/CONFIG.json')
        cfg.update(kernel_ref='lotus30/mx-remaining-fixture',nonce='fixture-new-nonce')
        cfg['source_input_receipt']=dict(private=True,version=1,full_byte_readback_verified=True,ref='lotus30/mx-remaining-fixture-source',files=manifest['files'])
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            base=Path(tmp);settings=base/'settings.json';remaining.write(settings,cfg)
            with patch.object(launch.time,'time',return_value=1793013959):
                launch.freeze(settings,remaining.sha(settings),base/'freeze')
            actual=remaining.read(base/'freeze/CONFIG.json')
            self.assertTrue(actual['revision_entry'].endswith('/continuation_remaining.py'))
            self.assertEqual(actual['job_sha256'],manifest['files']['job.py']['sha256'])
            self.assertEqual(actual['total_seconds'],4800)
            ast.parse(''.join(remaining.read(base/'freeze/notebook.ipynb')['cells'][0]['source']))
            cfg['source_input_receipt']['files'].pop('recovery_metadata.tar.bin')
            remaining.write(base/'bad.json',cfg)
            with patch.object(launch.time,'time',return_value=1793013959),self.assertRaises(ValueError):
                launch.freeze(base/'bad.json',remaining.sha(base/'bad.json'),base/'badfreeze')

    def test_generated_job_retains_original_bootstrap_and_deadline(self):
        old=ast.parse((HERE.parent/'launch008_prefix_fix/source/job.py').read_text(encoding='utf8'))
        new=ast.parse((HERE/'source/job.py').read_text(encoding='utf8'))
        for name in ['bootstrap','owned_run','run','refresh_after_setup','stage_source']:
            before=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name==name)
            after=next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name==name)
            self.assertEqual(ast.dump(before,include_attributes=False),ast.dump(after,include_attributes=False))

    def test_post_hydration_near_expiry_uses_original_boundary(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            path=Path(tmp)/'fixture-access.json';path.write_text(json.dumps({'expires_at_epoch':3705}))
            class Access:
                cfg={'next_unit_validity_seconds':{'initial':2700}}
                calls=[]
                def boundary(self,kind,unit):
                    self.calls.append((kind,unit,self.cfg['next_unit_validity_seconds']['initial']))
                    if remaining.read(path)['expires_at_epoch']<1000+self.cfg['next_unit_validity_seconds']['initial']:
                        path.write_text(json.dumps({'expires_at_epoch':4300}))
            access=Access();value={'bootstrap_path':str(path)}
            with patch.object(continuation.time,'time',return_value=1000):continuation.ready_access(access,value)
            self.assertEqual(access.calls,[('initial','RECOVERY-READY',3000)])
            self.assertEqual(value['bootstrap_sha256'],remaining.sha(path))
            self.assertEqual(remaining.read(path)['expires_at_epoch'],4300)

if __name__=='__main__':unittest.main()
