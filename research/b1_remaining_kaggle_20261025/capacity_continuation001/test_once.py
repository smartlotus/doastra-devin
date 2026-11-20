import contextlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import once as m


class CapacityContinuationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=m.OWN)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.c = self.root/'campaign'; self.c.mkdir()
        self.j = self.root/'journal'
        for name,value in [('ROOT',self.root),('CAMPAIGN',self.c),('JOURNAL',self.j)]:
            p = patch.object(m,name,value);p.start();self.addCleanup(p.stop)
        self.state = dict(schema='b1.segment-controller.v1',automatic_replay=False,
            status='READY_FOR_NEXT_SEGMENT',next_index=38,stop_requested=False,provider_operations=[])
        self.unit = dict(id='exact-unit',fresh_initialization=False)
        self.capacity = dict(status=m.WAIT,next_unit_admissible=False,unit_id='exact-unit',headroom_bytes=1<<30)
        self.write(self.c/'controller.json',self.state)
        self.write(self.c/'HOST.json',dict(pid=999999,created_epoch=1,entry='scripts/run.ps1 b1-campaign-batch'))
        self.write(self.c/'out.log',self.capacity)
        (self.c/'err.log').write_text('')
        self.write(self.c/'LOCAL_CAPACITY.json',dict(self.capacity,index=38,observed_utc='2026-10-26T12:00:00+00:00'))
        self.args=(self.c/'HOST.json',self.c/'out.log',self.c/'err.log',m.sha(self.c/'controller.json'))
        for obj,name,value in [(m,'source_check',None),(m,'native_processes',[dict(ProcessId=42,CommandLine='unrelated')]),
                              (m,'next_unit',self.unit),(m.cache,'binding',{})]:
            p=patch.object(obj,name,return_value=value);p.start();self.addCleanup(p.stop)
        for name in ('CONTRACT','PREFIX_RECEIPT'):
            path=self.root/name;self.write(path,{})
            p=patch.object(m,name,path);p.start();self.addCleanup(p.stop)

    def write(self,path,value):
        path.write_text(json.dumps(value),encoding='utf-8')

    def state_change(self,**kwargs):
        self.state.update(kwargs);self.write(self.c/'controller.json',self.state)
        self.args=(*self.args[:3],m.sha(self.c/'controller.json'))

    def test_valid_read_only(self):
        self.assertEqual(m.inspect(*self.args)['status'],'VERIFIED_CAPACITY_EXIT')
        self.assertFalse(self.j.exists())

    def test_scope_refusal(self):
        for i in (37,44):
            self.state_change(next_index=i)
            with self.assertRaises(ValueError):m.inspect(*self.args)

    def test_complete_no_action(self):
        self.state_change(status=m.STATUS_COMPLETE,next_index=44)
        self.assertEqual(m.run(*self.args,apply=True)['status'],'CAMPAIGN_COMPLETE_NO_ACTION')
        self.assertFalse(self.j.exists())

    def test_stop_file(self):
        (self.c/'STOP').touch()
        with self.assertRaises(ValueError):m.inspect(*self.args)

    def test_unit_dir_refusal(self):
        (self.c/'unit038').mkdir()
        with self.assertRaises(ValueError):m.inspect(*self.args)

    def test_operation_refusal(self):
        self.state_change(provider_operations=[dict(index=38)])
        with self.assertRaises(ValueError):m.inspect(*self.args)

    def test_stale_sha_refusal(self):
        with self.assertRaises(ValueError):m.inspect(*self.args[:3],'bad')

    def test_error_log_refusal(self):
        (self.c/'err.log').write_text('Traceback')
        with self.assertRaises(ValueError):m.inspect(*self.args)

    def test_old_log_refusal(self):
        self.write(self.c/'out.log',dict(self.capacity,unit_id='other'))
        with self.assertRaises(ValueError):m.inspect(*self.args)

    def test_noncapacity_and_bad_exit(self):
        for text in ('{"status":"OTHER"}',json.dumps(self.capacity)+'\n{"exit_code":1}',json.dumps(self.capacity)+'\nnot-json'):
            with self.assertRaises(ValueError):m.parse_capacity_log(text)

    def test_native_owner_and_reuse_refused(self):
        with self.assertRaises(ValueError):m.owner_absent(dict(pid=7,created_epoch=1),[dict(ProcessId=7,CommandLine='unrelated reused PID')])
        with self.assertRaises(ValueError):m.owner_absent(dict(pid=7,created_epoch=1),[dict(ProcessId=8,CommandLine='python -m research.b1_remaining_kaggle_20261025.campaign --batch')])

    def test_reused_foreign_pid_allowed(self):
        m.owner_absent(dict(pid=7,created_epoch=100),[dict(ProcessId=7,created_epoch=200,CommandLine='conhost.exe 0x4')])

    def test_same_creation_owner_alive_refused(self):
        for created in (100,100.001,99):
            with self.assertRaises(ValueError):
                m.owner_absent(dict(pid=7,created_epoch=100),[dict(ProcessId=7,created_epoch=created,CommandLine='conhost.exe')])

    def test_unknown_creation_refused(self):
        for created in (None,'200',True,float('nan'),float('inf'),-1,10**20):
            with self.assertRaises(ValueError):
                m.owner_absent(dict(pid=7,created_epoch=100),[dict(ProcessId=7,created_epoch=created,CommandLine='conhost.exe')])

    def test_reused_b1_pid_still_refused(self):
        with self.assertRaises(ValueError):
            m.owner_absent(dict(pid=7,created_epoch=100),[dict(ProcessId=7,created_epoch=200,CommandLine='powershell -File scripts/run.ps1 b1-campaign-batch')])

    def test_reused_missing_command_refused(self):
        with self.assertRaises(ValueError):
            m.owner_absent(dict(pid=7,created_epoch=100),[dict(ProcessId=7,created_epoch=200,CommandLine=None)])

    def setup_apply(self):
        for j in (32,33,36,37):
            p=self.c/f'unit{j:03d}/export';p.mkdir(parents=True)
            (p/'state.pt').write_bytes(b'protected-fixture')
        stack=contextlib.ExitStack();self.addCleanup(stack.close)
        stack.enter_context(patch.object(m,'reclaim',return_value=[]))
        self.cap=stack.enter_context(patch.object(m,'capacity',return_value=dict(next_unit_admissible=True)))
        self.start=stack.enter_context(patch.object(m,'start_original',return_value=dict(status='MOCK_START')))

    def test_at_most_one_launch(self):
        self.setup_apply()
        self.assertEqual(m.run(*self.args,apply=True)['status'],'MOCK_START')
        with self.assertRaises(FileExistsError):m.run(*self.args,apply=True)
        self.start.assert_called_once()

    def test_insufficient_no_launch_no_retry(self):
        self.setup_apply();self.cap.return_value=dict(next_unit_admissible=False)
        self.assertEqual(m.run(*self.args,apply=True)['status'],'INSUFFICIENT_CAPACITY_NO_START_NO_RETRY')
        self.start.assert_not_called()
        with self.assertRaises(FileExistsError):m.run(*self.args,apply=True)

    def test_ambiguous_spawn_no_retry(self):
        self.setup_apply();self.start.side_effect=RuntimeError('unknown spawn outcome')
        with self.assertRaises(RuntimeError):m.run(*self.args,apply=True)
        with self.assertRaises(FileExistsError):m.run(*self.args,apply=True)
        self.start.assert_called_once()
        self.assertTrue((self.j/'unit038/FAILURE.json').exists())

    def test_cleanup_error_no_launch(self):
        self.setup_apply()
        with patch.object(m,'reclaim',side_effect=ValueError('archive mismatch')):
            with self.assertRaises(ValueError):m.run(*self.args,apply=True)
        self.start.assert_not_called()

    def test_reclaim_stops_after_original_capacity_satisfied(self):
        (self.root/'alias').write_bytes(b'x')
        archive=self.root/'archive';archive.write_bytes(b'archive')
        audit=dict(plan=dict(paths=[],archive='archive',archive_sha256=m.sha(archive)),physical_reclaim_bytes=10)
        attempt=self.root/'attempt';attempt.mkdir()
        with patch.object(m.cache,'paths_for',return_value=['alias']), \
             patch.object(m.cache,'audit',return_value=audit), \
             patch.object(m.cache,'record_map') as record, \
             patch.object(m.cache,'policy'), \
             patch.object(m.cache,'offline_readback',return_value=dict(release=dict(total_released_raw_bytes=10))) as release:
            checks=[]
            enough=iter([False,True])
            result=m.reclaim(38,attempt,lambda:checks.append('gate'),lambda:next(enough))
        self.assertEqual(result,[dict(index=34,bytes=10)])
        record.assert_called_once_with(34)
        release.assert_called_once()
        self.assertEqual(checks,['gate','gate'])


if __name__=='__main__':unittest.main()
