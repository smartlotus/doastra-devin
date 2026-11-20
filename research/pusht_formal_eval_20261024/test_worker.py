import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from . import test_ledger
from .ledger import Ledger, durable_new, digest, file_sha
from .worker import execute_loaded, qualification_receipt, ScopedWorkerStop


class WorkerTests(unittest.TestCase):
    def setUp(self):
        fixture=test_ledger.LedgerTests();fixture.setUp();self.addCleanup(fixture.doCleanups)
        self.root=fixture.folder.parent;self.folder=self.root/'worker';self.contract=fixture.contract
        self.decision={'fixture':'local-test-only'};self.calls=[]
        def publish(path,generation):
            self.calls.append('publish')
            return dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',file_id='fixture',generation=generation,
                        sha256=file_sha(path),bytes=path.stat().st_size)
        self.publisher=SimpleNamespace(store=SimpleNamespace(private=self.root/'private'),publish=publish)
    def qualifier(self,root,contract,decision,output,models):
        self.calls.append('qualify')
        result=dict(status='FOUR_MODEL_NATIVE_PREFIX_PASS',contract_sha256=digest(contract),decision_sha256=digest(decision))
        durable_new(output/'RESULT.json',result)
        return result
    def test_stop_before_work_never_qualifies_or_publishes(self):
        self.folder.mkdir();(self.folder/'STOP').touch()
        result=execute_loaded(self.root,self.contract,self.decision,self.folder,{},None,self.publisher,qualifier=self.qualifier)
        self.assertEqual(result['status'],'PAUSED_BEFORE_WORK');self.assertEqual(self.calls,[])
    def test_provider_proof_precedes_evaluation_and_stop_precedes_open(self):
        def evaluator(contract,folder,models,native,publish,publish_open,before_unit):
            self.assertEqual(self.calls,['qualify','publish'])
            self.assertTrue((self.folder/'QUALIFICATION_PROVIDER.json').exists())
            (self.folder/'STOP').touch()
            before_unit(Ledger(folder,contract).next_unit())
            self.fail('STOP allowed episode work')
        result=execute_loaded(self.root,self.contract,self.decision,self.folder,{},None,self.publisher,
                              qualifier=self.qualifier,evaluator=evaluator)
        self.assertEqual(result['status'],'PAUSED_AT_EPISODE_BOUNDARY')
        self.assertEqual(result['summary']['counts']['NOT_RUN'],384)
    def test_qualification_response_loss_cannot_repeat_prefix_or_upload(self):
        self.folder.mkdir()
        def fail(*args):self.calls.append('publish');raise TimeoutError('fixture')
        self.publisher.publish=fail
        with self.assertRaises(TimeoutError):qualification_receipt(self.root,self.contract,self.decision,self.folder,{},self.publisher,self.qualifier)
        with self.assertRaises(ValueError):qualification_receipt(self.root,self.contract,self.decision,self.folder,{},self.publisher,self.qualifier)
        self.assertEqual(self.calls,['qualify','publish'])
    def test_saved_qualification_reused_and_mutation_rejected(self):
        self.folder.mkdir()
        for _ in range(2):qualification_receipt(self.root,self.contract,self.decision,self.folder,{},self.publisher,self.qualifier)
        self.assertEqual(self.calls,['qualify','publish'])
        (self.folder/'qualification/RESULT.json').write_text('{}')
        with self.assertRaises(ValueError):qualification_receipt(self.root,self.contract,self.decision,self.folder,{},self.publisher,self.qualifier)
    def test_unknown_episode_prevents_qualification(self):
        ledger=Ledger(self.folder/'evaluation',self.contract);ledger.open(ledger.next_unit()['id'])
        with self.assertRaises(ValueError):execute_loaded(self.root,self.contract,self.decision,self.folder,{},None,self.publisher,qualifier=self.qualifier)
        self.assertEqual(self.calls,[])

    def test_original_upload_journal_prevents_native_prefix_in_empty_directory(self):
        self.folder.mkdir()
        generation='eval384-qualification-'+digest([self.contract,self.decision])
        durable_new(self.root/'private/uploads'/('mainline-'+generation+'.json'),{'original':'fixture'})
        with self.assertRaises(ValueError):qualification_receipt(self.root,self.contract,self.decision,self.folder,{},self.publisher,self.qualifier)
        self.assertEqual(self.calls,[])

    def test_credential_boundary_stop_before_qualification_is_clean_pause(self):
        def stop(unit):raise ScopedWorkerStop()
        result=execute_loaded(self.root,self.contract,self.decision,self.folder,{},None,self.publisher,
                              qualifier=self.qualifier,before_unit=stop)
        self.assertEqual(result['status'],'PAUSED_BEFORE_WORK');self.assertEqual(self.calls,[])


if __name__=='__main__':unittest.main()
