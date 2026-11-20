from pathlib import Path
import tempfile
import unittest
from .design import specification
from .ledger import Ledger,durable_new


class LedgerTests(unittest.TestCase):
    def setUp(self):
        root=Path(__file__).resolve().parents[2]/'.runtime/formal_eval_20261024_tests';root.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=root);self.addCleanup(self.temp.cleanup);self.folder=Path(self.temp.name)/'ledger'
        self.contract=specification();self.contract.update(status='FROZEN_MODEL_INPUTS_BOUND',model_bindings={
            f'{dose}_{seed}':dict(model_id=f'{dose}_{seed}',dose=dose,seed=seed,step=5000,checkpoint_sha256='a'*64,
                tensor_fingerprint='b'*64,normalization_sha256='c'*64) for dose in (24,96) for seed in (7101,7102)})

    def test_open_survives_restart_and_refuses_replay(self):
        ledger=Ledger(self.folder,self.contract);unit=ledger.next_unit()['id'];ledger.open(unit)
        restarted=Ledger(self.folder,self.contract)
        self.assertEqual(restarted.summary()['denominator'],384)
        self.assertEqual(restarted.summary()['counts']['UNKNOWN_OPEN_NO_REPLAY'],1)
        with self.assertRaises(ValueError):restarted.next_unit()
        with self.assertRaises(ValueError):restarted.open(unit)

    def test_committed_failure_retained_and_tamper_detected(self):
        ledger=Ledger(self.folder,self.contract);unit=ledger.next_unit();ledger.open(unit['id']);d=ledger.directory(unit['id'])
        row=dict(unit,success=False);durable_new(d/'RESULT.json',row)
        for name in ('PROVIDER.json','OPEN_PROVIDER.json'):
            durable_new(d/name,dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',file_id='fixture'))
        ledger.commit(unit['id'],'FAILURE',row,['RESULT.json','PROVIDER.json','OPEN_PROVIDER.json'])
        self.assertEqual(ledger.summary()['counts']['FAILURE'],1)
        (d/'RESULT.json').write_text('{}',encoding='utf8')
        with self.assertRaises(ValueError):ledger.summary()


if __name__=='__main__':unittest.main()
