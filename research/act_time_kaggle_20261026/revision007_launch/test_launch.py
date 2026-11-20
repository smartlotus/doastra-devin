import ast
import hashlib
from pathlib import Path
import tempfile
import time
import types
import unittest
from unittest.mock import patch
from . import bootstrap,launch,input_staging

class LaunchTests(unittest.TestCase):
    def test_absolute_deadline_no_reset(self):
        with patch.object(bootstrap.time,'monotonic',return_value=900):
            self.assertEqual(bootstrap.remaining(1000),100)
            with self.assertRaises(TimeoutError):bootstrap.remaining(899)
    def test_notebook_deadline_precedes_payload(self):
        code=''.join(launch.notebook({},'def run(payload,end): pass',43200)['cells'][0]['source'])
        compile(code,'notebook','exec')
        self.assertLess(code.index('_ACT_START='),code.index('_payload='))
        self.assertIn('_scope["run"](_payload,_ACT_END)',code)
    def test_path_escape_rejected(self):
        for path in ('../a','/a','x\\a'):
            with self.assertRaises(ValueError):bootstrap.childpath(Path('safe'),path)
    def test_six_page_actual_sdk_abi(self):
        calls=[]
        def page(ref,page_token,page_size):
            n=int(page_token or 0);calls.append(n)
            return types.SimpleNamespace(error_message='',dataset_files=[types.SimpleNamespace(name=str(n),total_bytes=1)],next_page_token=str(n+1) if n<5 else None)
        result=launch.indexed_complete(types.SimpleNamespace(dataset_list_files=page),'owner/ref/1')
        self.assertEqual(len(result),6);self.assertEqual(calls,list(range(6)))
    def test_staging_routes_isolated_no_credential_read(self):
        engine=input_staging.engine
        original={k:getattr(engine,k) for k in ('STATE','TARGETS','host','payload','admission')}
        try:
            input_staging.configure()
            self.assertEqual(engine.TARGETS,{'private':('lotus30/acttime-prospective006-private','access.json')})
            self.assertNotIn('cpu004',str(engine.STATE))
            with self.assertRaises(ValueError):engine.payload('source')
        finally:
            for k,v in original.items():setattr(engine,k,v)
    def test_private_admission_is_derived_from_readback(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(input_staging,'STATE',Path(temp)):
            with self.assertRaises(FileNotFoundError):input_staging.admission()
            row=dict(version=1,private=True,full_byte_readback_verified=True,expires_at_epoch=input_staging.BOOTSTRAP_EXPIRY,
                files={'access.json':dict(sha256=input_staging.BOOTSTRAP_SHA,bytes=450)})
            launch.write(Path(temp)/'private/READBACK.json',row)
            target=input_staging.admission()
            self.assertEqual(launch.read(target)['datasets'][input_staging.REF],row)
    def test_original_derived_lock_extraction(self):
        code,sha=launch.native_function();scope={};exec(code,scope)
        result=scope['native_lock_without_fsspec']('fsspec==2026.9.0 --hash=sha256:a\nnumpy==2.2.6 --hash=sha256:b\n')
        self.assertNotIn('fsspec',result);self.assertIn('numpy==2.2.6',result)
    def test_bootstrap_all_subprocesses_bounded(self):
        tree=ast.parse(Path(bootstrap.__file__).read_text())
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
               and isinstance(n.func.value,ast.Name) and n.func.value.id=='subprocess']
        self.assertEqual(len(calls),1)
        self.assertIn('timeout',{k.arg for k in calls[0].keywords})
    def test_failure_receipt_excludes_sensitive_error_and_command(self):
        import subprocess,json
        secret='SYNTHETIC_PRIVATE_TOKEN_NEVER_OUTPUT'
        error=subprocess.CalledProcessError(7,['/tmp/private/access.json',secret],output=secret,stderr=secret)
        with patch.object(bootstrap,'STAGES',[dict(stage='exact_python_restored',remaining_seconds=100)]),patch.object(bootstrap.time,'monotonic',return_value=1000):
            value=bootstrap.sanitized_receipt(999,error)
        text=json.dumps(value)
        self.assertNotIn(secret,text);self.assertNotIn('/tmp/private',text)
        self.assertEqual(value['returncode'],7);self.assertEqual(value['remaining_seconds'],0)
        self.assertEqual(set(value),{'status','stages','remaining_seconds','error_type','returncode'})
    def test_notebook_top_level_error_suppresses_secret(self):
        import io,json,traceback
        secret='SYNTHETIC_PRIVATE_TOKEN_NEVER_OUTPUT'
        source='def run(payload,end): raise ValueError('+repr(secret)+')\n'
        source+='def sanitized_receipt(end,error): return {"error_type":type(error).__name__}\n'
        code=''.join(launch.notebook({},source,300)['cells'][0]['source'])
        class Sink(io.StringIO):
            def close(self):pass
        sink=Sink()
        with patch('signal.signal'),patch('signal.setitimer',create=True),patch('signal.SIGALRM',14,create=True),patch('signal.ITIMER_REAL',0,create=True),patch('pathlib.Path.open',return_value=sink):
            try:exec(code,{'__name__':'synthetic_notebook'})
            except RuntimeError as error:
                self.assertEqual(str(error),'Bootstrap failed; see sanitized receipt')
                self.assertNotIn(secret,''.join(traceback.format_exception(error)))
            else:self.fail('Expected sanitized failure')
        self.assertEqual(json.loads(sink.getvalue()),{'error_type':'ValueError'})

if __name__=='__main__':unittest.main()
