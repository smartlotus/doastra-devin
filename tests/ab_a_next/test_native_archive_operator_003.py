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
archive=importlib.import_module('operate_native_archive_003');op=archive.op


class ArchiveOperatorTests(unittest.TestCase):
    def setUp(self):
        local=TASK/'.ops/local';local.mkdir(exist_ok=True,parents=True)
        self.temp=tempfile.TemporaryDirectory(prefix='archive-operator-fixture-',dir=local);self.root=Path(self.temp.name)
        self.scope=patch.object(archive,'FOLDER',self.root);self.scope.start()
        self.run_scope=patch.object(op,'FOLDER',self.root);self.run_scope.start()
        self.attempt=dict(head='a'*40,branch='codex/ab-a-next-native-transfer-fixture',secret='AB_A_TRANSFER_FIXTURE',drive_file_id='original_object_123')
        op.write(self.root/'TRANSFER_ATTEMPT.json',self.attempt)
    def tearDown(self):self.run_scope.stop();self.scope.stop();self.temp.cleanup()

    def test_completed_repair_is_idempotent_through_original_entrypoints(self):
        record = json.loads((TASK / 'reports/ab_a_next/native_gpu_003/ACCEPTANCE.json').read_bytes())
        receipt = record['receipt']
        result_body = (TASK / 'reports/ab_a_next/native_gpu_003/NATIVE_QUALIFICATION_RESULT.json').read_bytes()
        (self.root / archive.RESULT).write_bytes(result_body)
        op.write(self.root / 'NATIVE_ACCEPTANCE.json', record)
        original = dict(self.attempt, drive_file_id=receipt['uploaded']['file_id'])
        (self.root / 'TRANSFER_ATTEMPT.json').write_text(json.dumps(original))
        data = {key: receipt[key] for key in ('compute', 'archive', 'compact_results', 'folder_id', 'run_id')}
        data['expected_spec'] = json.loads((op.PROPOSAL / 'SPEC.json').read_bytes())
        with patch.object(archive, 'bound', return_value=data), patch.object(archive, 'command', side_effect=AssertionError('Provider call on completed run')):
            for method in (archive.dispatch, archive.observe, archive.reconcile_push):
                self.assertTrue(method()['native_qualified'])
            record['receipt']['uploaded']['sha256'] = '0' * 64
            (self.root / 'NATIVE_ACCEPTANCE.json').write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                archive.observe()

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

    def test_repair_receipt_parser_keeps_the_original_destination_checks(self):
        data = dict(compute={'version': 1}, archive={'name': 'fixture'}, expected_spec={},
                    compact_results=[], folder_id='original-folder')
        repair = dict(self.attempt, **{key: data[key] for key in ('compute', 'archive', 'expected_spec')})
        op.write(self.root / 'REPAIR.json', repair)
        receipt = dict(status='FULL_BYTE_SHA256_PASS', run_id=op.RUN, compute=data['compute'],
                       archive=data['archive'], compact_results=[], folder_id='wrong-folder')

        def command(*args, **kwargs):
            if args[:3] == ('gh', 'run', 'list'):
                return json.dumps([dict(headSha=repair['head'], headBranch=repair['branch'],
                                        event='push', status='completed', conclusion='success', databaseId=1)])
            if args[:3] == ('gh', 'secret', 'list'):
                return '[]'
            if args[:3] == ('gh', 'run', 'view'):
                return json.dumps(dict(jobs=[dict(name='transfer', conclusion='success', databaseId=2)]))
            return 'encoded fixture receipt'

        with patch.object(archive, 'bound', return_value=data), patch.object(archive, 'command', side_effect=command):
            with self.assertRaises(ValueError):
                archive.observe(attempt_file='REPAIR.json', receipt_parser=lambda _: receipt)
        self.assertFalse((self.root / 'ACCEPTANCE.json').exists())


if __name__=='__main__':unittest.main()
