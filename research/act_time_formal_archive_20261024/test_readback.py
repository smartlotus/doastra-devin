import hashlib
import tarfile
import tempfile
import unittest
from pathlib import Path
from research.act_time_20261021.formal_contract import file_sha,digest
from research.act_time_20261021.formal_ledger import Ledger,durable_new
from research.act_time_20261021.formal_audit import audit
from .expected_contract import encode
from .readback import inspect


class RawReadbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.run=self.root/'run'
        self.contract=dict(development_roots=list(range(2036307000,2036307006)),max_controls=1000)
        ledger=Ledger(self.run,self.contract)
        for unit in ledger.units:
            ledger.open(unit);directory=ledger.directory(unit)
            state=dict(dxy=.1,yaw_error_deg=20)
            durable_new(directory/'TRAJECTORY.json',dict(states=[state,state],actions=[[0,0]]))
            ledger.commit(unit,'FAILURE',dict(steps=1,initial_sha256=digest(state)),['TRAJECTORY.json'])
        q=self.run/'attempts/attempt001/qualification';durable_new(q/'native/RESULT.json',{'fixture':True})
        qualification=dict(status='FORMAL_NATIVE_CALLER_PREFIX_PASS',identity={'fixture':True},counts={'queries':3},
            source_result_sha256=file_sha(q/'native/RESULT.json'))
        durable_new(q/'RESULT.json',qualification)
        raw=encode(self.contract);self.expected_contract=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        self.final=dict(status='FORMAL36_COMPLETE',actual_optimizer_updates=0,audit=audit(self.run,self.contract),
            qualification=qualification)
        self.archive=self.root/'result.tar';self.pack()

    def pack(self):
        with tarfile.open(self.archive,'w') as tf:
            for p in self.run.rglob('*'):
                if p.is_file():tf.add(p,arcname=p.relative_to(self.run).as_posix(),recursive=False)
        self.final['artifact']=dict(bytes=self.archive.stat().st_size,sha256=file_sha(self.archive),
            tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK')

    def inspect(self):
        return inspect(self.archive,self.root/'returned',self.final,dict(exit_code=0,stdout_closed=True),{},self.expected_contract)

    def test_all36_raw_failures_preserved(self):
        result=self.inspect();self.assertEqual(result['audit']['counts']['FAILURE'],36)
        self.assertEqual(result['audit']['independent_sample_size'],6)
        with self.assertRaises(FileExistsError):self.inspect()

    def test_false_claimed_outcome_rejected_from_raw_trajectory(self):
        path=next(self.run.glob('episodes/*/TRAJECTORY.json'))
        path.write_text('{"states":[],"actions":[]}');self.pack()
        with self.assertRaises(ValueError):self.inspect()

    def test_missing_ledger_contract_is_not_recreated(self):
        (self.run/'CONTRACT.json').unlink();self.pack()
        with self.assertRaisesRegex(ValueError,'contract missing'):self.inspect()


class PausedReadbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.run=self.root/'run'
        self.contract=dict(development_roots=list(range(2036307000,2036307006)),max_controls=1000)
        self.ledger=Ledger(self.run,self.contract)
        raw=encode(self.contract);self.expected=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

    def pack(self):
        local=dict(status='PAUSED_AT_UNIT_BOUNDARY',actual_optimizer_updates=0,
                   ledger=self.ledger.summary(),model_counts={})
        if getattr(self,'audit_form',False):
            del local['ledger']
            local['audit']=audit(self.run,self.contract)
            from research.act_time_20261021.formal_contract import read
            local['qualification']=read(self.run/'attempts/attempt001/qualification/RESULT.json')
        durable_new(self.run/'attempts/attempt001/LOCAL_RESULT.json',local)
        archive=self.root/'partial.tar'
        with tarfile.open(archive,'x') as tf:
            for p in self.run.rglob('*'):
                if p.is_file():tf.add(p,arcname=p.relative_to(self.run).as_posix(),recursive=False)
        final=dict(local,artifact=dict(bytes=archive.stat().st_size,sha256=file_sha(archive),
                   tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK'))
        return archive,final

    def verify(self):
        archive,final=self.pack()
        return inspect(archive,self.root/'returned',final,dict(exit_code=0,stdout_closed=True),{},self.expected)

    def test_pause_before_qualification_preserves_all36_not_run(self):
        result=self.verify()
        self.assertEqual(result['status'],'FORMAL36_PAUSED_RAW_AUDIT_PASS_RELEASE_NOT_CONFIRMED')
        self.assertEqual(result['audit']['counts']['NOT_RUN'],36)
        self.assertFalse(result['audit']['scientific_complete'])

    def test_unknown_open_cannot_be_treated_as_safe_pause(self):
        self.ledger.open(next(iter(self.ledger.units)))
        with self.assertRaisesRegex(ValueError,'closed-unit'):self.verify()

    def test_opened_qualification_without_result_is_retained(self):
        durable_new(self.run/'attempts/attempt001/QUALIFICATION_OPEN.json',{'fixture':True})
        with self.assertRaisesRegex(ValueError,'opened qualification'):self.verify()

    def test_partial_committed_unit_requires_and_preserves_qualification(self):
        unit=next(iter(self.ledger.units));self.ledger.open(unit);d=self.ledger.directory(unit)
        state=dict(dxy=.1,yaw_error_deg=20)
        durable_new(d/'TRAJECTORY.json',dict(states=[state,state],actions=[[0,0]]))
        self.ledger.commit(unit,'FAILURE',dict(steps=1,initial_sha256=digest(state)),['TRAJECTORY.json'])
        q=self.run/'attempts/attempt001/qualification'
        durable_new(q/'native/RESULT.json',{'fixture':True})
        durable_new(q/'RESULT.json',dict(status='FORMAL_NATIVE_CALLER_PREFIX_PASS',source_result_sha256=file_sha(q/'native/RESULT.json')))
        result=self.verify()
        self.assertEqual(result['audit']['counts']['FAILURE'],1)
        self.assertEqual(result['audit']['counts']['NOT_RUN'],35)

    def test_foreign_final_cannot_release_pause(self):
        archive,final=self.pack();final['endpoint']='foreign'
        with self.assertRaisesRegex(ValueError,'exact owner'):
            inspect(archive,self.root/'returned',final,dict(endpoint='ours',exit_code=0,stdout_closed=True),{'endpoint':'ours'},self.expected)

    def test_native_boundary_audit_and_qualification_form(self):
        self.audit_form=True
        self.test_partial_committed_unit_requires_and_preserves_qualification()
