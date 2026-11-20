from pathlib import Path
import tempfile
import unittest
from research.pusht_formal_act_20261024.recovery import ReleaseOnly, require_dead
from research.pusht_formal_act_20261024 import host
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read, sha
from unittest.mock import patch
import shutil
from research.pusht_formal_act_20261024 import small_bundle


class RecoveryTests(unittest.TestCase):
    def test_closed_collector_actual_bundle_and_boot_validation(self):
        root=Path(__file__).resolve().parents[3]/'.runtime/formal_act_20261024_tests'
        root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as directory:
            base=Path(directory); remote=base/'remote'; remote.mkdir()
            out=base/'evidence';out.mkdir(); private=base/'private';private.mkdir()
            context=dict(task_id=host.TASK,endpoint='fixture',notebook_uuid='uuid',source_packet_sha256='source')
            atomic(remote/'FINAL.json',dict(**context,status='PAUSED_SAFE_BOUNDARY',remote_boot_id='boot',
                all_training_children_closed=True,release_eligible=True,persistence_unknown_status_paths=[],
                uncommitted_compute_unknown=False))
            atomic(remote/'JOB_EXIT.json',dict(exit_code=0,stdout_closed=True,child=dict(pid=42,start_ticks=100,boot_id='boot')))
            small_bundle.prepare(remote,remote/'return_packet',context)
            class Contents:
                def download(self,source,target): shutil.copyfile(source,target)
            host.collect_closed(Contents(),str(remote),context,out,private)
            self.assertEqual(read(out/'SAFE_TO_RELEASE.json')['status'],'ACTUAL_CHILDREN_CLOSED_DURABLE_BOUNDARY')
            self.assertEqual(sha(out/'RETURNED/FINAL.json'),sha(remote/'FINAL.json'))

    def test_only_dead_identities_allow_takeover(self):
        require_dead([dict(status='ABSENT'),dict(status='IDENTITY_MISMATCH')])
        for status in ('MATCH','OBSERVATION_UNAVAILABLE','UNKNOWN'):
            with self.assertRaises(ValueError):
                require_dead([dict(status='ABSENT'),dict(status=status)])

    def test_exact_release_post_is_once_even_when_transport_fails(self):
        calls=[]
        def fail(*args, **kwargs): calls.append(args); raise TimeoutError()
        guard=ReleaseOnly(fail,'original')
        with self.assertRaises(ValueError): guard('POST','https://colab.research.google.com/tun/m/unassign/other')
        with self.assertRaises(ValueError): guard('POST','https://colab.research.google.com/tun/m/assign')
        with self.assertRaises(TimeoutError): guard('POST','https://colab.research.google.com/tun/m/unassign/original')
        with self.assertRaises(ValueError): guard('POST','https://colab.research.google.com/tun/m/unassign/original')
        self.assertEqual(len(calls),1)

    def test_release_rechecks_original_identity_and_exit(self):
        root=Path(__file__).resolve().parents[3]/'.runtime/formal_act_20261024_tests'
        root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as directory:
            run=Path(directory); evidence=run/'recovery001'; evidence.mkdir()
            context=dict(task_id=host.TASK,endpoint='fixture',notebook_uuid='fixture-uuid',source_packet_sha256='fixture-source')
            atomic(run/'REMOTE_BINDING.json',context); atomic(run/'BINDING.json',context)
            atomic(run/'COMPUTE_DISPATCH_INTENT.json',context)
            atomic(evidence/'RETURN_BUNDLE_MANIFEST.json',{})
            final=dict(status='PAUSED_SAFE_BOUNDARY',all_training_children_closed=True,release_eligible=True,
                       persistence_unknown_status_paths=[],uncommitted_compute_unknown=False)
            atomic(evidence/'RETURNED/FINAL.json',final)
            atomic(evidence/'RETURNED/JOB_EXIT.json',dict(exit_code=0))
            def proof():
                atomic(evidence/'SAFE_TO_RELEASE.json',dict(**context,status='ACTUAL_CHILDREN_CLOSED_DURABLE_BOUNDARY',
                    final_sha256=sha(evidence/'RETURNED/FINAL.json'),original_job_exit_sha256=sha(evidence/'RETURNED/JOB_EXIT.json'),
                    returned_bundle_sha256=sha(evidence/'RETURN_BUNDLE_MANIFEST.json')),replace=True)
            proof()
            # The existing valid_closed has separate identity/boot validation;
            # isolate these additional host barriers with a stub here.
            with patch.object(host,'valid_closed'):
                self.assertTrue(host.safe_release(run,context,evidence=evidence))
                atomic(evidence/'RETURNED/JOB_EXIT.json',dict(exit_code=1),replace=True);proof()
                self.assertFalse(host.safe_release(run,context,evidence=evidence))
                atomic(evidence/'RETURNED/JOB_EXIT.json',dict(exit_code=0),replace=True);proof()
                with self.assertRaises(ValueError): host.safe_release(run,dict(source_packet_sha256='other'),evidence=evidence)
                atomic(run/'COMPUTE_DISPATCH_INTENT.json',dict(context,endpoint='other'),replace=True)
                with self.assertRaises(ValueError): host.safe_release(run,context,evidence=evidence)


if __name__=='__main__': unittest.main()
