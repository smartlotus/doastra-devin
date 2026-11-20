"""M1-specific rejection and evidence cases; no network, paid VM or MuJoCo."""
from pathlib import Path
import json
import tempfile
import tarfile
import unittest
import types
from unittest.mock import patch

from scripts.colab_cli_20261020 import m1_control as control
from scripts.colab_cli_20261020 import m1_cli
from scripts.colab_cli_20261020.m1_transport import Provider, evidence_archive, verify_short_lease


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf8')


def gates():
    transport_path = control.PUBLIC.relative_to(control.ROOT).as_posix() + '/drive_transport.py'
    plan = dict(plan_id='plan', source_sha256={transport_path: 'source'},
                environment_sha256='environment', environment_bytes=34)
    tier = 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'
    t0 = dict(schema='doastra.drive.t0.v1', status='T0_PASS',
        login_result={'saved_real_login': True}, independent_process_refresh_result={
            'exit_code': 0, 'status': 'DRIVE_API_ACCESS_OK', 'separate_process': True},
        probe_receipt={'tier': tier, 'bytes': 100, 'file_id': 'probe', 'sha256': 'a'*64},
        source_sha256={'drive_transport.py': 'source'}, existing_input_receipt={
            'sha256': 'environment', 'bytes': 34, 'file_id': 'environment', 'tier': tier,
            'content_verification_required': False})
    ticket = dict(status='LAUNCH_ADMITTED_TO_ORIGINAL_OWNER', task_id='M1',
        owner_thread=control.OWNER, maximum_cpu_assignments=1, maximum_gpu_assignments=0,
        maximum_lease_seconds=900, maximum_shared_account_decrease_cu=.5, native_seconds=180,
        allocation_authorization_expires_wall=2000, m1_plan_id='plan', t0_sha256=control.old.digest(t0))
    return plan, t0, ticket


class Tests(unittest.TestCase):
    def test_missing_t0_or_ticket_refuses_before_any_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            plan_dir = Path(directory)
            save(plan_dir / 'PLAN.json', {})
            with patch.object(control, 'PLAN', plan_dir), patch.object(control, 'verify_plan'), \
                    patch.object(control.old, 'cli') as cli:
                with self.assertRaises(FileNotFoundError):
                    control.allocate()
                cli.assert_not_called()

    def test_offline_pass_without_real_provider_gate_is_refused(self):
        plan, t0, ticket = gates()
        self.assertTrue(control.admission(ticket, t0, plan, 1000))
        for update in ({'login_result': {'saved_real_login': False}},
                       {'independent_process_refresh_result': {'exit_code': 1}},
                       {'probe_receipt': dict(t0['probe_receipt'], tier='MOUNT_READBACK')},
                       {'existing_input_receipt': dict(t0['existing_input_receipt'], content_verification_required=True)}):
            broken = dict(t0, **update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                control.admission(dict(ticket, t0_sha256=control.old.digest(broken)), broken, plan, 1000)

    def test_old_ticket_other_owner_expiry_and_environment_refused(self):
        plan, t0, ticket = gates()
        for update in ({'status': 'CONDITIONAL_RESERVED_NOT_LAUNCH_ADMITTED'},
                       {'owner_thread': 'B1'}, {'maximum_gpu_assignments': 1},
                       {'allocation_authorization_expires_wall': 999}, {'m1_plan_id': 'different'}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                control.admission(dict(ticket, **update), t0, plan, 1000)
        altered = dict(t0, existing_input_receipt=dict(t0['existing_input_receipt'], sha256='wrong'))
        with self.assertRaises(ValueError):
            control.admission(dict(ticket, t0_sha256=control.old.digest(altered)), altered, plan, 1000)

    def test_access_only_covers_whole_lease_or_refuses(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'private.json'
            token = dict(access_token='synthetic-secret-not-real', expires_at_epoch=2020, scopes=[])
            save(path, token)
            self.assertNotIn('access_token', verify_short_lease(path, 1900, now=1000))
            save(path, dict(token, expires_at_epoch=2019))
            with self.assertRaises(ValueError):
                verify_short_lease(path, 1900, now=1000)
            save(path, dict(token, refresh_token='synthetic'))
            with self.assertRaises(ValueError):
                verify_short_lease(path, 1900, now=1000)

    def test_evidence_archive_excludes_credentials_logs_arrays(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save(root / 'CLOUD_EXIT.json', {'status': 'NATIVE_OPENED_CHECK_RAW_RESULT'})
            save(root / 'run/OPENED.json', {'fixture': 2036102999})
            save(root / 'private/access.json', {'access_token': 'synthetic-excluded'})
            (root / 'worker_stdout.log').write_text('synthetic-excluded')
            (root / 'data.npz').write_bytes(b'not an actual array')
            output = root / 'closed.tar'
            names = evidence_archive(root, output)
            self.assertEqual(set(names), {'CLOUD_EXIT.json', 'run/OPENED.json'})
            with tarfile.open(output) as archive:
                self.assertEqual(set(archive.getnames()), set(names))
            with self.assertRaises(ValueError):
                evidence_archive(root, root / 'too_large.tar', maximum=20)

    def test_wrapper_cannot_mount_or_control_another_branch(self):
        for args in (['drivemount', '-s', control.SESSION], ['stop', '-s', 'B1'],
                     ['exec', '-s', 'pusht-mainline-timing-diagnostic-cpu-20261021']):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                m1_cli.scoped(args)

    def test_provider_readback_length_mismatch_not_published(self):
        with tempfile.TemporaryDirectory() as directory:
            provider = Provider.__new__(Provider)
            class WrongLength:
                def verify_bytes(self, file_id, checksum, cap, output):
                    output.write(b'a')
                    return 1
            provider.api = WrongLength()
            with self.assertRaises(ValueError):
                provider.get({'file_id': 'synthetic', 'sha256': 'not_actual', 'bytes': 2},
                             Path(directory) / 'input.tar')

    def test_duplicate_controller_never_releases_first_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory)
            save(local / 'ALLOCATION.json', {'endpoint': 'synthetic'})
            save(local / 'CONTROLLER_OWNER.json', {'pid': 123})
            with patch.object(control, 'LOCAL', local), patch.object(control.old, 'release_owned') as release:
                with self.assertRaises(FileExistsError):
                    control.serve()
                release.assert_not_called()

    def test_postallocation_error_releases_exact_vm_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, local, report, private = [root / name for name in ('plan', 'local', 'report', 'private')]
            save(plan / 'PLAN.json', {'diagnostic_contract_id': 'science', 'plan_id': 'plan'})
            save(plan / 'PUBLIC_TICKET.json', {'mainline_namespace_sha256': 'hash'})
            save(plan / 'T0.json', {})
            save(plan / 'NAMESPACE.json', {'schema': 'doastra.drive.namespace.v1', 'line': 'mainline',
                 'app_property_key': 'doastra_line', 'app_property_value': 'mainline', 'parent_id': 'folder'})
            save(private / 'sessions.json', {})
            def cli(*args, **kwargs):
                if args[0] == 'sessions':
                    return '[colab] No active sessions found on server.'
                if args[0] == 'usage':
                    return 'Current balance: 194.96\nUsage rate: 0/hr'
                if args[0] == 'new':
                    save(private / 'sessions.json', {control.SESSION:
                        dict(name=control.SESSION, endpoint='owned', accelerator='NONE')})
                    return 'Allocated'
                if args[0] == 'status':
                    raise RuntimeError('synthetic status failure')
                raise AssertionError('Unexpected operation')
            with patch.object(control, 'PLAN', plan), patch.object(control, 'LOCAL', local), \
                    patch.object(control, 'REPORT', report), patch.object(control.old, 'PRIVATE', private), \
                    patch.object(control, 'verify_plan'), patch.object(control, 'admission'), \
                    patch.object(control, 'verify_short_lease'), patch.object(control, 'sha', return_value='hash'), \
                    patch.object(control.old, 'cli', side_effect=cli), \
                    patch.object(control.old, 'release_owned', return_value={'status': 'RELEASE_CONFIRMED'}) as release:
                with self.assertRaises(RuntimeError):
                    control.allocate()
                release.assert_called_once()
                self.assertEqual(release.call_args.args[0]['endpoint'], 'owned')
                self.assertFalse((local / 'AUTHORIZATION.json').exists())

    def test_new_controller_dispatch_and_transport_failure_both_close_lease(self):
        for fail_upload in (False, True):
            with self.subTest(fail_upload=fail_upload), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                plan, local, report, public = [root / n for n in ('plan', 'local', 'report', 'public')]
                save(plan / 'PLAN.json', {'bundle_relative_path': 'bundle.tar', 'bundle_sha256': 'bundle',
                    'overlay_sha256': 'overlay', 'overlay_members': {}, 'plan_id': 'plan'})
                save(plan / 'T0.json', {'existing_input_receipt': {}})
                save(plan / 'NAMESPACE.json', {})
                save(public / 'drive_transport.py', {})
                save(local / 'ALLOCATION.json', dict(contract_id='science', endpoint='owned',
                     allocated_wall=1000, hard_deadline=1900, balance_before=194.96, plan_id='plan'))
                save(local / 'private/access.json', {'access_token': 'synthetic-only'})
                calls = []
                def cli(*args, **kwargs):
                    calls.append(args)
                    if args[0] == 'usage':
                        return 'Current balance: 194.96\nUsage rate: 0/hr'
                    if args[0] == 'upload':
                        if fail_upload:
                            raise OSError('synthetic transport outage')
                        return 'Uploaded'
                    if args[0] == 'download':
                        raise OSError('synthetic missing evidence remains UNKNOWN')
                    raise AssertionError('Unexpected operation')
                with patch.object(control, 'ROOT', root), patch.object(control, 'PLAN', plan), \
                        patch.object(control, 'LOCAL', local), patch.object(control, 'REPORT', report), \
                        patch.object(control, 'PUBLIC', public), patch.object(control, 'verify_plan'), \
                        patch.object(control.old, 'exact_owner'), patch.object(control.old, 'cli', side_effect=cli), \
                        patch.object(control.old, 'release_owned', return_value={'status': 'RELEASE_CONFIRMED'}) as release, \
                        patch.object(control.subprocess, 'Popen', return_value=types.SimpleNamespace(pid=123, poll=lambda: 0)) as spawn, \
                        patch.object(control.time, 'time', return_value=1000):
                    control.serve()
                    release.assert_called_once()
                    self.assertEqual(spawn.call_count, 0 if fail_upload else 1)
                exit_record = json.loads((report / 'CONTROLLER_EXIT.json').read_text())
                self.assertFalse(exit_record['local_final_receipt_observed'])
                self.assertEqual(exit_record['scientific_roots'], 0)
                self.assertFalse(any(args[0] == 'new' for args in calls))


if __name__ == '__main__':
    unittest.main()
