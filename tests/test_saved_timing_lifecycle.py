"""Cloud calls mocked; only the owned-child stop test creates a real toy process."""
from pathlib import Path
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
from unittest.mock import patch

from scripts.colab_cli_20261020 import saved_timing_control as ctl
from scripts.colab_cli_20261020 import timing_cli
from scripts.colab_cli_20261020.cloud_saved_timing import unpack,stop_owned_child


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


class LifecycleTests(unittest.TestCase):
    def test_no_new_authority_prevents_any_cloud_operation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);l={'diagnostic_contract_id':'new'};l['lifecycle_id']=ctl.digest(l)
            save(root/'SAVED_TIMING_LIFECYCLE.json',l)
            save(root/'SAVED_TIMING_RESOURCE_AUTHORIZATION.json',{'status':'PROPOSAL_ONLY'})
            with patch.object(ctl,'PLAN',root),patch.object(ctl,'cli') as cli:
                with self.assertRaises(ValueError):ctl.allocate()
                cli.assert_not_called()

    def test_actual_prepared_sources_and_bundle_validate_without_allocating(self):
        import time
        l=ctl.read(ctl.PLAN/'SAVED_TIMING_LIFECYCLE.json');now=time.time()
        a=dict(status='USER_AUTHORIZED',lifecycle_id=l['lifecycle_id'],contract_id=l['diagnostic_contract_id'],
            direct_human_authorization_reference='SYNTHETIC_IN_MEMORY_ONLY_NOT_AN_AUTHORIZATION_RECORD',
            maximum_cpu_assignments=1,maximum_gpu_assignments=0,maximum_lease_seconds=900,
            maximum_shared_account_decrease_cu=.5,native_seconds=180,
            allocation_authorization_expires_wall=now+30)
        with patch.object(ctl,'cli',side_effect=AssertionError('No cloud allowed')):
            path=ctl.verify_prepared(l,a,now)
            self.assertEqual(ctl.sha(path),l['bundle_sha256'])
            a['lifecycle_id']='different'
            with self.assertRaises(ValueError):ctl.verify_prepared(l,a,now)

    def test_successful_allocation_status_error_releases_exact_vm_without_retry(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);plan=root/'plan';local=root/'local';report=root/'report';private=root/'private'
            save(plan/'SAVED_TIMING_LIFECYCLE.json',dict(lifecycle_id='life',diagnostic_contract_id='contract'))
            save(plan/'SAVED_TIMING_RESOURCE_AUTHORIZATION.json',dict(status='SYNTHETIC_FIXTURE'))
            save(report/'LOCAL_CODE_ADMISSION.json',dict(lifecycle_id='life',status='ACCEPTED_FOR_AUTHORIZED_FINITE_EXECUTION'))
            save(private/'sessions.json',{})
            calls=[]
            def cli(*args,**kw):
                calls.append(args)
                if args[0]=='sessions':return '[?] unrelated-endpoint | Hardware: CPU | Shape: Standard | Variant: CPU'
                if args[0]=='usage':return 'Current balance: 200\nUsage rate: 0.08/hr'
                if args[0]=='new':
                    save(private/'sessions.json',{ctl.SESSION:dict(name=ctl.SESSION,endpoint='owned-endpoint',accelerator='NONE')})
                    return 'Allocated'
                if args[0]=='status':raise RuntimeError('synthetic postallocation status failure')
                if args[0]=='stop':
                    self.assertEqual(args,('stop','-s',ctl.SESSION));save(private/'sessions.json',{});return 'Stopped'
                raise AssertionError('Unexpected cloud operation')
            with patch.object(ctl,'PLAN',plan),patch.object(ctl,'LOCAL',local),patch.object(ctl,'REPORT',report),\
                 patch.object(ctl,'PRIVATE',private),patch.object(ctl,'cli',side_effect=cli),\
                 patch('subprocess.run',side_effect=AssertionError('Real CLI forbidden in synthetic test')),\
                 patch.object(ctl,'verify_prepared',return_value=root/'archive'):
                with self.assertRaises(RuntimeError):ctl.allocate()
            self.assertEqual(sum(x[0]=='new' for x in calls),1)
            self.assertEqual(sum(x[0]=='stop' for x in calls),1)
            self.assertFalse(any(x[0]=='exec' for x in calls))
            self.assertEqual(json.loads((report/'ALLOCATION_FAILURE.json').read_text())['status'],'RELEASE_CONFIRMED')

    def test_release_refuses_changed_alias_without_any_stop(self):
        with tempfile.TemporaryDirectory() as d:
            private=Path(d);save(private/'sessions.json',{ctl.SESSION:dict(name=ctl.SESSION,endpoint='different')})
            called=[]
            with patch.object(ctl,'PRIVATE',private):
                result=ctl.release_owned({'endpoint':'owned'},call=lambda *a,**kw:called.append(a))
            self.assertEqual(result['status'],'RELEASE_UNKNOWN');self.assertEqual(called,[])

    def test_release_alias_without_endpoint_or_ambiguous_inventory_stays_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            private=Path(d);save(private/'sessions.json',{ctl.SESSION:dict(name=ctl.SESSION,endpoint='owned-endpoint')})
            for inventory in (ctl.SESSION+' still active', '', 'status unavailable',
                              '[?] owned-endpoint | Hardware: CPU | Shape: Standard | Variant: CPU'):
                calls=[]
                def cli(*args,**kw):
                    calls.append(args)
                    return 'Stop requested' if args[0]=='stop' else inventory
                with self.subTest(inventory=inventory),patch.object(ctl,'PRIVATE',private):
                    result=ctl.release_owned({'endpoint':'owned-endpoint'},call=cli)
                self.assertEqual(result['status'],'RELEASE_UNKNOWN')
                self.assertEqual([c[0] for c in calls],['stop','sessions'])
            self.assertTrue(ctl.inventory_proves_absent('[colab] No active sessions found on server.','owned-endpoint'))
            self.assertTrue(ctl.inventory_proves_absent('[?] another-endpoint | Hardware: L4 | Shape: Standard | Variant: GPU','owned-endpoint'))

    def test_duplicate_controller_does_not_stop_first_controller(self):
        with tempfile.TemporaryDirectory() as d:
            local=Path(d);save(local/'ALLOCATION.json',{'endpoint':'owned'})
            save(local/'CONTROLLER_OWNER.json',{'pid':123})
            with patch.object(ctl,'LOCAL',local),patch.object(ctl,'release_owned') as release:
                with self.assertRaises(FileExistsError):ctl.serve()
                release.assert_not_called()

    def test_controller_startup_failure_has_cleanup_path(self):
        with tempfile.TemporaryDirectory() as d:
            local=Path(d)/'local';report=Path(d)/'report';save(local/'ALLOCATION.json',{'endpoint':'owned'})
            with patch.object(ctl,'LOCAL',local),patch.object(ctl,'REPORT',report),\
                 patch.object(ctl,'_serve',side_effect=ValueError('synthetic source drift')),\
                 patch.object(ctl,'release_owned',return_value={'status':'RELEASE_CONFIRMED'}) as release:
                with self.assertRaises(ValueError):ctl.serve()
                release.assert_called_once_with({'endpoint':'owned'})
            self.assertEqual(json.loads((report/'CONTROLLER_EXIT.json').read_text())['reason'],'CONTROLLER_STARTUP_FAILURE')

    def test_shared_cost_and_lease_stop_never_reset(self):
        a=dict(contract_id='c',endpoint='own',balance_before=196.93,hard_deadline=1000)
        self.assertTrue(ctl.cost_control(a,196.92,.08,100)['continue_work'])
        self.assertFalse(ctl.cost_control(a,196.42,.08,100)['continue_work'])
        self.assertFalse(ctl.cost_control(a,196.92,.08,800)['continue_work'])
        self.assertEqual(ctl.cost_control(a,196.92,.08,100)['hard_deadline'],1000)

    def test_diagnostic_cli_cannot_control_other_project_or_new_without_authority(self):
        with tempfile.TemporaryDirectory() as d,patch.object(timing_cli.base,'ROOT',Path(d)):
            with self.assertRaises(SystemExit):timing_cli.scoped(['new','-s',timing_cli.SESSION])
            with self.assertRaises(SystemExit):timing_cli.scoped(['stop','-s','other-project'])
            with self.assertRaises(SystemExit):timing_cli.scoped(['exec','-s',timing_cli.base.POOL_A_SESSION])

    def test_unsafe_archive_rejected_before_extraction(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);archive=root/'bad.tar';target=root/'output'
            with tarfile.open(archive,'w') as tf:
                item=tarfile.TarInfo('../escape');item.size=1;tf.addfile(item,io.BytesIO(b'x'))
            with self.assertRaises(ValueError):unpack(archive,target,1024)
            self.assertFalse(target.exists());self.assertFalse((root/'escape').exists())

    def test_only_retained_real_toy_child_is_stopped(self):
        child=subprocess.Popen([sys.executable,'-B','-c','import time; time.sleep(30)'])
        try:
            result=stop_owned_child(child)
            self.assertIn(result,('TERMINATED','KILLED_AFTER_TERMINATE_TIMEOUT','ALREADY_EXITED'))
            self.assertIsNotNone(child.poll())
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=5)

    def test_full_controller_fake_dispatch_fetch_and_release(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);plan=root/'plan';local=root/'local';report=root/'report';private=root/'private'
            save(plan/'SAVED_TIMING_LIFECYCLE.json',{'bundle_relative_path':'bundle.tar'})
            save(plan/'SAVED_TIMING_RESOURCE_AUTHORIZATION.json',{'status':'SYNTHETIC'})
            save(local/'RUNTIME_AUTHORIZATION.json',{'status':'SYNTHETIC'})
            save(private/'sessions.json',{ctl.SESSION:dict(name=ctl.SESSION,endpoint='owned')})
            (root/'bundle.tar').write_bytes(b'synthetic')
            a=dict(endpoint='owned',contract_id='c',allocated_wall=100.,hard_deadline=1000.,balance_before=200.)
            calls=[];child=types.SimpleNamespace(pid=123,poll=lambda:0)
            def cli(*args,**kw):
                calls.append(args)
                if args[0]=='usage':return 'Current balance: 200\nUsage rate: 0.08/hr'
                if args[0]=='upload':return 'Uploaded'
                raise AssertionError('Unexpected unmocked operation')
            with patch.object(ctl,'ROOT',root),patch.object(ctl,'PLAN',plan),patch.object(ctl,'LOCAL',local),\
                 patch.object(ctl,'REPORT',report),patch.object(ctl,'PRIVATE',private),\
                 patch.object(ctl,'verify_prepared'),patch.object(ctl,'mounted',return_value=True),\
                 patch.object(ctl,'cli',side_effect=cli),patch.object(ctl,'fetch',return_value={'status':'SYNTHETIC_EXIT'}),\
                 patch.object(ctl,'release_owned',return_value={'status':'RELEASE_CONFIRMED'}) as release,\
                 patch('subprocess.Popen',return_value=child),patch('subprocess.run',side_effect=AssertionError('No real cloud')),\
                 patch('time.time',return_value=100.),patch('time.sleep'):
                ctl._serve(a)
            release.assert_called_once_with(a)
            saved=json.loads((report/'CONTROLLER_EXIT.json').read_text())
            self.assertEqual(saved['status'],'RELEASE_CONFIRMED')
            self.assertTrue(saved['dispatched']);self.assertTrue(saved['cloud_observed'])
            self.assertIsNone(saved['error'])
            self.assertEqual(sum(c[0]=='upload' for c in calls),4)

    def test_expired_drive_wait_releases_without_dispatch(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);plan=root/'plan';local=root/'local';report=root/'report';private=root/'private'
            save(plan/'SAVED_TIMING_LIFECYCLE.json',{'bundle_relative_path':'bundle.tar'})
            save(plan/'SAVED_TIMING_RESOURCE_AUTHORIZATION.json',{'status':'SYNTHETIC'})
            save(private/'sessions.json',{ctl.SESSION:dict(name=ctl.SESSION,endpoint='owned')})
            a=dict(endpoint='owned',contract_id='c',allocated_wall=0.,hard_deadline=900.,balance_before=200.)
            with patch.object(ctl,'ROOT',root),patch.object(ctl,'PLAN',plan),patch.object(ctl,'LOCAL',local),\
                 patch.object(ctl,'REPORT',report),patch.object(ctl,'PRIVATE',private),patch.object(ctl,'verify_prepared'),\
                 patch.object(ctl,'mounted',return_value=False),\
                 patch.object(ctl,'cli',return_value='Current balance: 200\nUsage rate: 0.08/hr'),\
                 patch.object(ctl,'release_owned',return_value={'status':'RELEASE_CONFIRMED'}) as release,\
                 patch('subprocess.Popen') as popen,patch('time.time',return_value=650.):
                ctl._serve(a)
            popen.assert_not_called();release.assert_called_once_with(a)
            saved=json.loads((report/'CONTROLLER_EXIT.json').read_text())
            self.assertFalse(saved['dispatched']);self.assertIn('Drive authorization300s',saved['error']['message'])


if __name__=='__main__':unittest.main()
