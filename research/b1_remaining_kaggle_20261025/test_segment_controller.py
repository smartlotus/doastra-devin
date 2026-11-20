import copy
import tempfile
import unittest
from pathlib import Path
from research.pusht_formal_act_20261024.portable_unit.manifest import read, atomic, digest
from .segment_controller import (STATUS_COMPLETE, STATUS_NEXT, STATUS_STOPPED,
    accept, export_state, initialize, next_unit, request_stop)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        root=Path(__file__).resolve().parents[2]
        self.contract=read(root/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json')
        self.prefix=read(root/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json')
        self.tmp=tempfile.TemporaryDirectory(dir=root/'.runtime');self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'CONTROLLER.json'
        initialize(self.path,contract=self.contract,prefix=self.prefix,
                   runtime_revision_sha256='a'*64,budget=44)

    def receipt(self, unit, predecessor=None):
        identity=digest(dict(contract_id=self.contract['contract_id'],model=unit['model'],
                             runtime_revision_sha256='a'*64))
        return dict(status='KAGGLE_SEGMENT_FULL_STATE_ACCEPTED_NOT_CAMPAIGN_ADMISSION',
            tier='KAGGLE_VERSIONED_OUTPUT_FULL_BYTE_HOST_READBACK',unit=copy.deepcopy(unit),
            identity=identity,runtime_revision_sha256='a'*64,predecessor=predecessor,archive_sha256='c'*64,
            capsule_sha256='d'*64,capsule_bytes=123,provider_artifact_verified=True,
            successor_admitted=False)

    def test_initial_unit_has_no_cross_model_predecessor(self):
        unit=next_unit(self.path,contract=self.contract,prefix=self.prefix)
        self.assertTrue(unit['fresh_initialization']);self.assertIsNone(unit['predecessor'])

    def test_acceptance_exposes_exact_successor_and_forbids_duplicate(self):
        first=next_unit(self.path,contract=self.contract,prefix=self.prefix)
        state=accept(self.path,contract=self.contract,prefix=self.prefix,receipt=self.receipt(first))
        self.assertEqual(state['status'],STATUS_NEXT)
        second=next_unit(self.path,contract=self.contract,prefix=self.prefix)
        self.assertEqual(second['id'],'dose30_seed886102/step1000')
        accept(self.path,contract=self.contract,prefix=self.prefix,
               receipt=self.receipt(second, {'unit_id':first['id'],'capsule_sha256':'d'*64}))
        with self.assertRaisesRegex(ValueError,'not bound'):
            accept(self.path,contract=self.contract,prefix=self.prefix,receipt=self.receipt(first))

    def test_later_model_initial0_remains_fresh_after_prior_model(self):
        for unused in range(11):
            unit=next_unit(self.path,contract=self.contract,prefix=self.prefix)
            prior=None if unit['fresh_initialization'] else {
                'unit_id':unit['restore_from'],'capsule_sha256':'d'*64}
            accept(self.path,contract=self.contract,prefix=self.prefix,
                   receipt=self.receipt(unit, prior))
        unit=next_unit(self.path,contract=self.contract,prefix=self.prefix)
        self.assertEqual(unit['id'],'dose120_seed886102/initial0')
        self.assertTrue(unit['fresh_initialization']);self.assertIsNone(unit['predecessor'])

    def test_stop_is_durable_and_blocks_successor(self):
        state=request_stop(self.path)
        self.assertEqual(state['status'],STATUS_STOPPED)
        self.assertIsNone(next_unit(self.path,contract=self.contract,prefix=self.prefix))
        with self.assertRaisesRegex(ValueError,'forbids successor'):
            accept(self.path,contract=self.contract,prefix=self.prefix,receipt={})

    def test_schedule_binding_and_state_export(self):
        view=export_state(self.path)
        self.assertEqual(view['committed_units'],0);self.assertFalse(view['formal_result'])
        state=read(self.path);state['schedule_sha256']='e'*64;atomic(self.path,state,replace=True)
        with self.assertRaisesRegex(ValueError,'schedule differs'):
            next_unit(self.path,contract=self.contract,prefix=self.prefix)

    def test_existing_writer_lock_fails_closed(self):
        lock=self.path.with_name(self.path.name+'.lock');lock.write_text('stale')
        self.addCleanup(lambda: lock.unlink(missing_ok=True))
        with self.assertRaisesRegex(ValueError,'Concurrent controller mutation'):
            request_stop(self.path)
        self.assertEqual(export_state(self.path)['status'],'READY_FOR_FIRST_SEGMENT')


if __name__=='__main__':unittest.main()
