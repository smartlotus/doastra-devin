import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import controller as c
import bootstrap as b

REPORT=b.ROOT/'reports/smolvla_kaggle_20261026/execution038'


class ControllerTests(unittest.TestCase):
    def setUp(self):
        REPORT.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=REPORT);self.root=Path(self.temp.name)
        self.run=self.root/'run';self.run.mkdir();self.private=self.root/'private';self.private.mkdir()
    def tearDown(self):self.temp.cleanup()

    def exercise(self,prepare_failure=False):
        events=[]
        def write(path,value):
            Path(path).write_text(json.dumps(value))
        def read(path):return json.loads(Path(path).read_bytes())
        access=self.private/'fixture_access.json';write(access,{'expires_at_epoch':9999999999})
        write(self.run/'ACCOUNT_ADMISSION.json',{})
        owned={'endpoint':'fixture','notebook_uuid':'fixture','requested_epoch':1}
        binding={'alias':'fixture','access_path':str(access),'scientific_contract_sha256':'fixture',
                 'continuation_operation':'smol_fixture038'}
        def download(source,dest):
            if source.endswith('PUBLICATION_SLOT.json'):
                write(dest,dict(sha256=b.sha(access),directory_mode=0o700,slot_mode=0o600))
            elif source.endswith('/.private/access.json'):Path(dest).write_bytes(access.read_bytes())
            else:Path(dest).write_text('fixture log')
        client=SimpleNamespace(download=download)
        runtime=SimpleNamespace(execute_code=lambda *a,**k:[],stop=lambda:events.append('runtime.stop'))
        adapters=SimpleNamespace(live=False,store=SimpleNamespace(get=lambda alias:SimpleNamespace(endpoint='fixture')),
            contents=lambda s:client,runtime=lambda s:runtime,
            drive=SimpleNamespace(verify_bytes=lambda fid,digest,n,stream:stream.write(b'{}')))
        def prepare(**kwargs):
            events.append('prepare')
            if prepare_failure:raise RuntimeError('fixture preparation failure')
            return {'base':'/content/smol_fixture038'}
        def dispatch(*a,**k):
            events.append('dispatch');raise TimeoutError('fixture ambiguous dispatch')
        def observe(*a):
            events.append('observe')
            return {'results':{'CLOSEOUT_STATUS.json':{}},'terminal_manifest_commits':[{'file_id':'fixture','sha256':'fixture','bytes':2}]},{'exit_code':0},client
        ns=dict(Path=Path,io=io,json=json,time=__import__('time'),sys=__import__('sys'),
            acquire=lambda *a:owned,write=write,read=read,sha=b.sha,OWNER='new-owner',TASK='new-task',SCOPE='SMOL-BASE0-250-PILOT-V3',
            validate=lambda *a:None,upload_and_verify=lambda *a,**k:{},observation_timeout=lambda e:False,
            bootstrap=SimpleNamespace(prepare=prepare,dispatch=dispatch),
            RenewalBridge=lambda *a:events.append('bridge'),observe_until_closed=observe,
            classify_terminal=lambda r:{'kind':'COMPLETE_CANDIDATE'},accept=lambda *a:{})
        exec(c.rewrite_execute((c.ORIGINAL/'adapter.py').read_text()),ns)
        if prepare_failure:
            with self.assertRaises(RuntimeError):ns['execute'](binding,None,None,None,None,self.run,self.private,None,None,adapters,None,None)
        else:
            ns['execute'](binding,None,None,None,None,self.run,self.private,None,None,adapters,None,None)
            self.assertTrue((self.run/'DISPATCH_RETURN_UNKNOWN.json').exists())
            self.assertTrue((self.run/'PILOT_ACCEPTANCE.json').exists())
        return events

    def test_actual_adapted_execute_observes_unknown_and_stops_runtime(self):
        self.assertEqual(self.exercise(),['prepare','bridge','dispatch','observe','runtime.stop'])

    def test_actual_adapted_execute_preparation_failure_stops_runtime(self):
        self.assertEqual(self.exercise(True),['prepare','runtime.stop'])

    def test_new_public_binding_and_hardware_rejection(self):
        old=json.loads((c.ORIGINAL/'HOST_BINDING.json').read_bytes())
        binding=dict(old,owner_thread='fixture-new-owner',scientific_task_id='SMOL_CONTINUATION038',
            alias='smol_fixture038',continuation_operation='smol_fixture038',
            control_revision='CONTINUATION038_ORIGINAL_SCIENCE',continuation_packet_sha256=b.PACKET_SHA)
        for key in ('run_dir','private_dir','access_path','sdk_credential_path'):
            binding[key]=str(self.root/key)
        binding['source_sha256']=dict(old['source_sha256'])
        for p in (c.HERE/'controller.py',c.HERE/'bootstrap.py',b.ROOT/'research/smolvla_kaggle_20261026/packet.py',
                  b.ROOT/'research/smolvla_kaggle_20261026/resume_20261028/continuation_remote.py',
                  b.ROOT/'research/smolvla_kaggle_20261026/resume_20261028/restore_original_inputs.py'):
            binding['source_sha256'][p.relative_to(b.ROOT).as_posix()]=b.sha(p)
        c.validate_public(binding)
        binding['sdk_request']=dict(variant='GPU',accelerator='T4',shape=0)
        with self.assertRaisesRegex(ValueError,'hardware scope'):c.validate_public(binding)

    def test_original_host_runner_release_finally_retained(self):
        # Actual host lifecycle code, isolated services; no SDK imported or called.
        source=(b.ROOT/'scripts/colab_maintenance_20261021/execution/b1_windows_v2/host_runner.py').read_text()
        import ast
        tree=ast.parse(source);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        code='\n'.join(source.splitlines()[node.lineno-1:node.end_lineno])
        events=[]
        class Adapters:
            live=False
            client=None;store=None
            def setup(self,*a):events.append('setup')
        binding={'run_dir':str(self.run),'private_dir':str(self.private),'policy_mode':'fixture'}
        def failed(*a):events.append('execute');raise RuntimeError('fixture')
        plan=SimpleNamespace(validate=lambda *a,**k:(binding,None,None),guard_identity=lambda r:{},
             observation=lambda i:None,execute=failed,private_error=lambda *a:{'error':'fixture'},
             actual_updates=lambda r:0,acceptance_file='none')
        ns=dict(Path=Path,sys=SimpleNamespace(platform='win32'),ROOT=b.ROOT,time=__import__('time'),
             read=lambda p:json.loads(Path(p).read_bytes()),write=lambda p,v:Path(p).write_text(json.dumps(v)),
             protect=lambda p:None,OfficialProvider=lambda *a:None,make_capture=lambda p:None,
             closeout=lambda *a:(events.append('release') or {'status':'RELEASE_CONFIRMED'}))
        exec(code,ns)
        self.assertEqual(ns['run'](plan,'fixture','fixture',adapters=Adapters()),2)
        self.assertEqual(events,['setup','execute','release'])
        self.assertEqual(json.loads((self.run/'CONTROLLER_FINAL.json').read_bytes())['release']['status'],'RELEASE_CONFIRMED')


if __name__=='__main__':unittest.main(verbosity=2)
