"""Same-transfer push reconciliation and partial acceptance cannot create work."""
import copy
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

TASK=Path(__file__).resolve().parents[2];sys.path.insert(0,str(TASK/'research/ab_a_next'))
archive=importlib.import_module('operate_native_archive');op=archive.op


class ArchiveOperatorTests(unittest.TestCase):
    def setUp(self):
        local=TASK/'.ops/local';local.mkdir(exist_ok=True,parents=True)
        self.temp=tempfile.TemporaryDirectory(prefix='archive-operator-fixture-',dir=local);self.root=Path(self.temp.name)
        self.scope=patch.object(archive,'FOLDER',self.root);self.scope.start()
        self.attempt=dict(head='a'*40,branch='codex/ab-a-next-native-transfer-fixture',secret='AB_A_TRANSFER_FIXTURE',drive_file_id='original_object_123')
        op.write(self.root/'TRANSFER_ATTEMPT.json',self.attempt)
    def tearDown(self):self.scope.stop();self.temp.cleanup()

    def test_uncertain_push_uses_only_original_commit_branch_and_existing_secret(self):
        calls=[];reads=[0]
        def command(*args,**kwargs):
            calls.append(args)
            if args[:2]==('git','ls-remote'):
                reads[0]+=1;return '' if reads[0]==1 else self.attempt['head']+'\trefs/heads/'+self.attempt['branch']
            if args[:3]==('gh','secret','list'):return json.dumps([{'name':self.attempt['secret']}])
            return ''
        with patch.object(archive,'command',side_effect=command),patch.object(op,'guard'):
            result=archive.reconcile_push()
        self.assertEqual(result['drive_file_id'],self.attempt['drive_file_id']);self.assertFalse(result['automatic_replay'])
        self.assertEqual([c for c in calls if 'push' in c],[('git','-c','gc.auto=0','push','origin',self.attempt['head']+':refs/heads/'+self.attempt['branch'])])
        self.assertFalse(any('save' in c or ('secret','set')==c[1:3] for c in calls))
        self.assertTrue((self.root/'TRANSFER_PUSHED.json').exists())

    def test_remote_conflict_and_missing_original_secret_refuse_without_push(self):
        for state in ('conflict','no-secret'):
            calls=[]
            def command(*args,**kwargs):
                calls.append(args)
                if args[:2]==('git','ls-remote'):return ('b'*40+'\tbranch') if state=='conflict' else ''
                if args[:3]==('gh','secret','list'):return '[]'
                return ''
            with self.subTest(state=state),patch.object(archive,'command',side_effect=command),patch.object(op,'guard'),self.assertRaises(Exception):archive.reconcile_push()
            self.assertFalse(any('push' in c for c in calls))
        self.assertFalse((self.root/'TRANSFER_PUSHED.json').exists())

    def test_publisher_receipt_cannot_turn_partial_native_work_into_qualified(self):
        spec=json.loads((op.PROPOSAL/'SPEC.json').read_bytes());units=archive.indexed
        # The public compact validator supplies the scientific disposition; a
        # full-byte archive receipt alone never changes this incomplete status.
        import native_artifact_validate as v
        partial=dict(run_id=spec['run_id'],binding=spec['binding'],status='NATIVE_QUALIFICATION_INCOMPLETE',automatic_replay=False,
            native_qualified=False,new_Y_labels=0,optimizer_updates=0,active_seconds=3.,units=v.q.planned_units(spec['qualification']))
        self.assertFalse(v.validate_result(partial,spec))
        partial['status']='NATIVE_ENGINEERING_REPLAY_COMPUTED'
        with self.assertRaises((KeyError,ValueError)):v.validate_result(partial,spec)


if __name__=='__main__':unittest.main()
