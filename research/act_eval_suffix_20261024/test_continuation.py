import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from .continuation import factory,validate,FIRST,SuffixLedger
from .worker import execute_loaded,qualification_receipt
from research.pusht_formal_eval_20261024.ledger import read,digest,file_sha,durable_new

ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/'reports/pusht_formal_eval_20261024/SUFFIX_CONTINUATION_001.json'
CONTRACT=ROOT/'reports/pusht_formal_eval_20261024/suffix_inputs001/EVALUATION.json'
DECISION=ROOT/'reports/pusht_formal_eval_20261024/suffix_inputs001/QUALIFICATION.json'


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name)/'worker';self.contract=read(CONTRACT);self.manifest=read(MANIFEST)
        self.make=factory(ROOT,self.contract,self.manifest);self.calls=[];self.generations=[]
        self.deployment=dict(notebook_uuid='11111111-1111-4111-8111-111111111111',boot_id='22222222-2222-4222-8222-222222222222')
        def publish(path,generation):
            self.calls.append('publish');self.generations.append(generation)
            return dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',file_id='fixture',generation=generation,
                        sha256=file_sha(path),bytes=Path(path).stat().st_size)
        self.publisher=SimpleNamespace(store=SimpleNamespace(private=Path(self.tmp.name)/'private'),publish=publish)

    def qualifier(self,root,contract,decision,folder,models):
        self.calls.append('qualify')
        result=dict(status='FOUR_MODEL_NATIVE_PREFIX_PASS',contract_sha256=digest(contract),decision_sha256=digest(decision))
        durable_new(folder/'RESULT.json',result);return result

    def commit(self,ledger,unit):
        ledger.open(unit['id']);d=ledger.directory(unit['id']);row=dict(unit,success=False)
        durable_new(d/'RESULT.json',row)
        for name in ('PROVIDER.json','OPEN_PROVIDER.json'):
            durable_new(d/name,dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',file_id='fixture'))
        ledger.commit(unit['id'],'FAILURE',row,['RESULT.json','PROVIDER.json','OPEN_PROVIDER.json'])

    def test_exclusion_without_fabricated_historical_directory(self):
        ledger=self.make(self.folder/'evaluation',self.contract)
        self.assertEqual(ledger.next_unit()['id'],'2036103200/home/96_7101')
        self.assertEqual(ledger.summary()['denominator'],384)
        self.assertEqual(ledger.summary()['counts']['UNKNOWN_OPEN_NO_REPLAY'],1)
        with self.assertRaises(ValueError):ledger.open(FIRST)
        with self.assertRaises(ValueError):ledger.commit(FIRST,'FAILURE',{},[])
        self.assertFalse(ledger.directory(FIRST).exists())

    def test_new_unknown_blocks_worker_before_qualification(self):
        ledger=self.make(self.folder/'evaluation',self.contract);ledger.open(ledger.next_unit()['id'])
        with self.assertRaises(ValueError):
            execute_loaded(ROOT,self.contract,read(DECISION),self.folder,{},None,self.publisher,
                           ledger_factory=self.make,deployment_identity=self.deployment,qualifier=self.qualifier)
        self.assertEqual(self.calls,[])

    def test_corrupt_binding_and_wrong_suffix_rejected(self):
        bad=copy.deepcopy(self.manifest);bad['evidence']['open']['sha256']='0'*64
        with self.assertRaises(ValueError):validate(ROOT,self.contract,bad)
        bad=copy.deepcopy(self.manifest);bad['suffix']=bad['suffix'][1:]
        with self.assertRaises(ValueError):validate(ROOT,self.contract,bad)

    def test_restart_skips_committed_suffix_and_blocks_out_of_order(self):
        ledger=self.make(self.folder/'evaluation',self.contract);first=ledger.next_unit()
        with self.assertRaises(ValueError):ledger.open(self.manifest['suffix'][1]['id'])
        self.commit(ledger,first)
        ledger=self.make(self.folder/'evaluation',self.contract)
        self.assertEqual(ledger.next_unit()['id'],self.manifest['suffix'][1]['id'])

    def test_stop_before_work_preserves_denominator(self):
        self.folder.mkdir();(self.folder/'STOP').touch()
        result=execute_loaded(ROOT,self.contract,read(DECISION),self.folder,{},None,self.publisher,
                              ledger_factory=self.make,deployment_identity=self.deployment,qualifier=self.qualifier)
        self.assertEqual(result['status'],'PAUSED_BEFORE_WORK');self.assertEqual(self.calls,[])
        self.assertEqual(result['summary']['counts']['NOT_RUN'],383)

    def test_successor_qualification_generation_is_distinct(self):
        self.folder.mkdir();decision=read(DECISION)
        qualification_receipt(ROOT,self.contract,decision,self.folder,{},self.publisher,self.qualifier,
                              continuation_id=self.manifest['continuation_id'],deployment_identity=self.deployment)
        old='eval384-qualification-'+digest([self.contract,decision])
        self.assertNotEqual(self.generations[0],old)
        with self.assertRaises(ValueError):
            qualification_receipt(ROOT,self.contract,decision,self.folder,{},self.publisher,self.qualifier,
                                  continuation_id='act384-suffix-other',deployment_identity=self.deployment)
        self.assertEqual(self.calls,['qualify','publish'])

    def test_suffix_completion_withholds_complete_matrix_statistics(self):
        # Aggregate-state fixture: persistence/restart behavior is exercised separately.
        def evaluator(*args,**kwargs):pass
        with patch.object(SuffixLedger,'state',lambda ledger,unit:
                          'UNKNOWN_OPEN_NO_REPLAY' if unit==FIRST else 'FAILURE'):
            result=execute_loaded(ROOT,self.contract,read(DECISION),self.folder,{},None,self.publisher,
                ledger_factory=self.make,deployment_identity=self.deployment,
                qualifier=self.qualifier,evaluator=evaluator)
        self.assertEqual(result['status'],'SUFFIX383_COMPLETE_WITH_HISTORICAL_UNKNOWN')
        self.assertEqual(result['summary']['denominator'],384)
        self.assertEqual(result['summary']['counts']['FAILURE'],383)
        self.assertEqual(result['summary']['counts']['UNKNOWN_OPEN_NO_REPLAY'],1)
        self.assertNotIn('statistics',result)

    def test_run_worker_blocks_new_unknown_before_model_load(self):
        from . import run_worker
        ledger=self.make(self.folder/'evaluation',self.contract);ledger.open(ledger.next_unit()['id'])
        config={'continuation':dict(path=MANIFEST.relative_to(ROOT).as_posix(),bytes=MANIFEST.stat().st_size,sha256=file_sha(MANIFEST))}
        with patch.object(run_worker,'validate',return_value=({'contract':CONTRACT,'qualification':DECISION},self.folder)):
            with self.assertRaisesRegex(ValueError,'New suffix UNKNOWN'):
                run_worker.run(ROOT,config)

    def test_missing_suffix_source_seal_rejected_before_assets(self):
        from . import run_worker
        with self.assertRaisesRegex(ValueError,'source closure'):
            run_worker.validate(ROOT,dict(status='FROZEN_EVAL_DEPLOYMENT',source_sha256={}))

    def test_other_vm_cannot_reuse_qualification(self):
        self.folder.mkdir();decision=read(DECISION)
        qualification_receipt(ROOT,self.contract,decision,self.folder,{},self.publisher,self.qualifier,
            continuation_id=self.manifest['continuation_id'],deployment_identity=self.deployment)
        different=dict(self.deployment,boot_id='33333333-3333-4333-8333-333333333333')
        with self.assertRaisesRegex(ValueError,'qualification identity'):
            qualification_receipt(ROOT,self.contract,decision,self.folder,{},self.publisher,self.qualifier,
                continuation_id=self.manifest['continuation_id'],deployment_identity=different)
        self.assertEqual(self.calls,['qualify','publish'])
