from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from .model_export import inspect,MODEL
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read
from research.pusht_formal_act_20261024.portable_unit.checkpoint_store import commit

ROOT=Path(__file__).resolve().parents[2]


class FirstExportTests(unittest.TestCase):
    def setUp(self):
        check=patch("research.b1_remaining_20261024.completed_prefix.scoped_order",return_value=[dict(id=MODEL,dose=120,seed=886101)])
        check.start();self.addCleanup(check.stop)
        tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name);self.root=self.base/'deployment';self.root.mkdir()
        self.outer=dict(contract_id='outer',execution_scope={'allowed_model_ids':[MODEL]})
        self.data=dict(contract_id='data',experiment={'campaign_id':'formal'})
        self.run=self.base/'runs/formal';self.folder=self.run/'models'/MODEL
        self.folder.mkdir(parents=True);self.child=self.base/'children/formal_train';self.child.mkdir(parents=True)
        owner=dict(pid=123,boot_id='fixture',start_ticks=12)
        atomic(self.child/'OWNER.json',owner);atomic(self.child/'EXIT.json',dict(child=owner,exit_code=0,stdout_closed=True))
        atomic(self.child/'INTENT.json',dict(argv=['python','--root',str(self.root),'--run',str(self.run),'--mode','train','--model-id',MODEL]))
        atomic(self.run/'RUN.json',dict(outer_contract='outer',cubeplace_contract='data',platform={},formal=True))
        obj=self.base/'state.pt';obj.write_bytes(b'fixture capsule, no actual model')
        self.receipt=commit(obj,self.folder/'checkpoints',dict(identity='fixture',step=10000,platform={}))
        atomic(self.folder/'RESULT.json',dict(status='COMPLETE_FIXED_FINAL',step=10000,sampled_windows=40000,
            checkpoint=str(self.receipt),identity='fixture'))
        atomic(self.run/'STATUS.json',dict(event='MODEL_COMPLETE',step=10000,receipt=str(self.receipt)))

    def test_first_model_does_not_require_or_create_six_model_terminal(self):
        result=inspect(self.base,self.root,self.outer,self.data)
        self.assertEqual(result[2],self.receipt);self.assertFalse((self.run/'TERMINAL.json').exists())

    def test_failed_actual_child_blocks_export(self):
        p=self.child/'EXIT.json';value=read(p);value['exit_code']=7;atomic(p,value,replace=True)
        with self.assertRaisesRegex(ValueError,'closure'):inspect(self.base,self.root,self.outer,self.data)

    def test_live_writer_blocks_export(self):
        atomic(self.run/'OWNER.json',dict(pid=123))
        with self.assertRaisesRegex(ValueError,'ownership'):inspect(self.base,self.root,self.outer,self.data)

    def test_foreign_model_dispatch_blocks_export(self):
        p=self.child/'INTENT.json';value=read(p);value['argv'][-1]='dose30_seed886101';atomic(p,value,replace=True)
        with self.assertRaisesRegex(ValueError,'dispatch'):inspect(self.base,self.root,self.outer,self.data)

    def test_nonfinal_result_blocks_export(self):
        p=self.folder/'RESULT.json';value=read(p);value['step']=9999;atomic(p,value,replace=True)
        with self.assertRaisesRegex(ValueError,'fixed10000'):inspect(self.base,self.root,self.outer,self.data)
