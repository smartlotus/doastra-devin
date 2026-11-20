import shutil
import sys
import unittest
from unittest.mock import Mock,patch
from .test_closeout import CloseoutTests
from .ledger import durable_new,read
from .small_bundle import prepare
from .host_io import collect,dispatch,observe
from .outer_launcher import run


class HostTests(unittest.TestCase):
    def setUp(self):
        f=CloseoutTests();f.setUp();self.addCleanup(f.doCleanups);self.f=f
        self.local=f.root/'local';self.local.mkdir();self.private=f.root/'private';self.private.mkdir()

    def test_actual_outer_child_exit_is_recorded_and_not_replayed(self):
        base=self.local
        durable_new(base/'JOB_CONFIG.json',dict(task_id='test',endpoint='test',notebook_uuid='test',source_packet_sha256='a'*64))
        self.assertEqual(run(base,[sys.executable,'-B','-c','raise SystemExit(7)']),7)
        end=read(base/'OUTER_EXIT.json');self.assertEqual(end['exit_code'],7)
        self.assertEqual(end['child'],read(base/'OUTER_CHILD.json')['child'])
        with self.assertRaises(FileExistsError):run(base,[sys.executable,'-c','pass'])

    def test_collect_requires_original_outer_exit(self):
        f=self.f;prepare(f.base,f.base/'return_packet',f.context)
        client=Mock();client.download.side_effect=lambda source,target:shutil.copyfile(source,target)
        owner=dict(pid=1,start_ticks=2,boot_id='fixture')
        durable_new(self.local/'OUTER_CHILD.json',dict(context=f.context,child=owner))
        with self.assertRaises(FileNotFoundError):collect(client,str(f.base),f.context,self.local,self.private,f.contract,f.decision)
        client.download.assert_not_called()
        durable_new(self.local/'OUTER_EXIT.json',dict(context=f.context,child=owner,exit_code=0,stdout_closed=True))
        result=collect(client,str(f.base),f.context,self.local,self.private,f.contract,f.decision)
        self.assertEqual(result['completed'],0)
        self.assertFalse(result['actual_release_confirmed'])
        self.assertTrue((self.local/'SAFE_TO_RELEASE.json').exists())

    def test_dispatch_timeout_never_reissues_execute(self):
        runtime=Mock();runtime.execute_code.side_effect=TimeoutError()
        dispatch(runtime,'/content/fixture',self.f.context,self.local,self.private)
        self.assertTrue((self.local/'DISPATCH_RETURN_UNKNOWN.json').exists())
        with self.assertRaises(FileExistsError):dispatch(runtime,'/content/fixture',self.f.context,self.local,self.private)
        self.assertEqual(runtime.execute_code.call_count,1)

    def test_predispatch_stop_is_observable_without_fake_exit(self):
        f=self.f;context=dict(task_id='test',endpoint='test',notebook_uuid='test',source_packet_sha256='a'*64)
        durable_new(f.base/'JOB_CONFIG.json',context);(f.base/'STOP').touch()
        with self.assertRaises(RuntimeError):run(f.base)
        self.assertFalse((f.base/'OUTER_EXIT.json').exists())
        client=Mock();client.download.side_effect=lambda source,target:shutil.copyfile(source,target)
        wait=Mock()
        with self.assertRaisesRegex(RuntimeError,'was not dispatched'):
            observe(client,Mock(),str(f.base),context,self.local,self.private,wait)
        wait.assert_not_called()

    def test_release_reaudits_exact_allocation_and_changed_exit(self):
        import json
        from . import host
        f=self.f;f.context=dict(task_id=host.TASK,endpoint='fixture',notebook_uuid='uuid',source_packet_sha256='a'*64)
        final=read(f.base/'FINAL.json');final['context']=f.context
        (f.base/'FINAL.json').write_text(json.dumps(final))
        prepare(f.base,f.base/'return_packet',f.context)
        child=dict(pid=1,start_ticks=2,boot_id='fixture')
        durable_new(self.local/'OUTER_CHILD.json',dict(context=f.context,child=child))
        durable_new(self.local/'OUTER_EXIT.json',dict(context=f.context,child=child,exit_code=0,stdout_closed=True))
        client=Mock();client.download.side_effect=lambda source,target:shutil.copyfile(source,target)
        collect(client,str(f.base),f.context,self.local,self.private,f.contract,f.decision)
        durable_new(self.local/'REMOTE_BINDING.json',f.context)
        durable_new(self.local/'BINDING.json',dict(endpoint='fixture',notebook_uuid='uuid'))
        durable_new(self.local/'COMPUTE_DISPATCH_INTENT.json',dict(context=f.context))
        durable_new(f.root/'contract.json',f.contract);durable_new(f.root/'decision.json',f.decision)
        binding=dict(source_packet_sha256='a'*64,evaluation_contract_path='contract.json',qualification_path='decision.json')
        with patch.object(host,'ROOT',f.root):
            self.assertTrue(host.safe_release(self.local,binding))
            ended=read(self.local/'OUTER_EXIT.json');ended['child']['start_ticks']=99
            (self.local/'OUTER_EXIT.json').write_text(json.dumps(ended))
            with self.assertRaisesRegex(ValueError,'evidence changed'):host.safe_release(self.local,binding)

    def test_large_source_uses_actual_paired_reassembler(self):
        from .small_bundle import prepare_source
        from research.pusht_dataset192_export_fix_20261023.bootstrap_packet import materialize
        from .models import sha
        source=self.local/'source.tar';source.write_bytes(b'x'*(5*1024**2))
        directory=self.local/'upload';packet=prepare_source(source,directory)
        self.assertEqual(packet['schema'],'data192.bootstrap.gzip32k.v1')
        result=materialize(directory)
        self.assertEqual(result['sha256'],sha(source))

    def test_confirming_wrapper_survives_raw_proxy_renewal(self):
        import time
        from . import host
        raw=Mock();fresh=Mock()
        renew=host.RefreshingContents(raw,time.time()-1,'endpoint',
            lambda:dict(client=fresh,expiry=time.time()+3600,endpoint='endpoint'),Mock())
        confirm=host.original.base.ConfirmingContents(renew,base='/content/test',endpoint='endpoint',
            notebook_uuid='uuid',private=self.private/'confirmation')
        confirm.download('/content/test/state',str(self.local/'state'))
        self.assertEqual(renew.generation,1)
        fresh.download.assert_called_once()
        self.assertEqual(confirm.number,0)
