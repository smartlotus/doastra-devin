from contextlib import contextmanager
import io
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from . import packet,runtime,entry
from research.pusht_act_pool_20261021.portable_unit.manifest import read,sha,atomic

ROOT=Path(__file__).resolve().parents[3]
COLD=ROOT/'reports/mx_kaggle_20261026/private_exchange001/packet010/cold'


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        base=ROOT/'reports/mx_kaggle_20261026/private_exchange001/runtime_fixtures';base.mkdir(parents=True,exist_ok=True)
        self.root=Path(tempfile.mkdtemp(dir=base))

    def configured(self):
        prepared=self.root/'preparation/package';prepared.mkdir(parents=True)
        shutil.copyfile(COLD/'MX_ENVIRONMENT.json',prepared/'MX_ENVIRONMENT.json')
        packet.stage(COLD,sha(COLD/'MX_EXECUTION_PACKET.json'),prepared)
        cfg=dict(preparation=str(prepared.parent),control=str(self.root/'control'),public_result=str(self.root/'PUBLIC.json'),
            wall_seconds=900,publication_seconds=120,stop_grace_seconds=30,endpoint='fixture/v1',logical_base='/fixture-mx',boot_id='fixture',
            run_root=str(self.root/'run'),access_path=str(self.root/'private/absent-access.json'),exchange_base=str(self.root/'private/exchange'),
            overlay_manifest_sha256=sha(COLD/'MX_EXECUTION_PACKET.json'),
            job_profile=dict(worst_case_safe_boundary_seconds=30,exchange_timeout_seconds=40,save_reserve_seconds=60,
                next_unit_validity_seconds=dict(initial=300,checkpoint=300,episode=300,save=300),
                storage=dict(min_free_bytes=1,checkpoint_reserve_bytes=1,max_output_bytes=100000)))
        path=self.root/'SETTINGS.json';atomic(path,cfg)
        result=packet.configure(path,sha(path),self.root/'config')
        return Path(result['runtime_config']),result['runtime_sha256']

    def test_actual_packet_stage_configure_validate_without_credentials(self):
        config,digest=self.configured();cfg,job=runtime.validate(config,digest)
        self.assertFalse(Path(job['access_path']).exists())
        self.assertEqual(job['contract_sha256'],runtime.CONTRACT)
        self.assertEqual(cfg['overlay_manifest_sha256'],sha(COLD/'MX_EXECUTION_PACKET.json'))

    def test_runtime_refuses_overlay_drift(self):
        config,digest=self.configured();cfg,job=runtime.validate(config,digest)
        path=Path(job['package_root'])/packet.PREFIX/'binding.py';path.write_text('# fixture corruption')
        with self.assertRaises(ValueError):runtime.validate(config,digest)

    def test_runtime_refuses_profile_and_resume_changes(self):
        config,digest=self.configured();cfg=read(config);cfg['resume']=True
        config.write_text(json.dumps(cfg))
        with self.assertRaises(ValueError):runtime.validate(config,sha(config))
        cfg['resume']=False;cfg['wall_seconds']=100;config.write_text(json.dumps(cfg))
        with self.assertRaises(ValueError):runtime.validate(config,sha(config))

    def test_archive_excludes_private_and_rejects_repeat(self):
        run=self.root/'run';(run/'private').mkdir(parents=True)
        (run/'private/credential.json').write_text('SYNTHETIC_SECRET')
        (run/'RESULT.json').write_text('{"fixture":true}')
        archive=self.root/'FINAL.tar';result=runtime.archive_run(run,archive,1)
        with tarfile.open(archive) as tf:self.assertEqual(tf.getnames(),['run/RESULT.json'])
        self.assertEqual(result['members'],1)
        with self.assertRaises(FileExistsError):runtime.archive_run(run,archive,1)

    def test_safe_event_relay_deduplicates_without_emitting_state_body(self):
        log=self.root/'child.log';log.write_text('private noise\n{"mx_boundary_request_id":"initial-1"}\n{"incomplete"')
        seen=set();stream=io.StringIO()
        with patch('sys.stdout',stream):
            cursor=runtime.relay_log(log,0,seen);runtime.relay_log(log,cursor,seen)
        self.assertEqual(stream.getvalue().splitlines(),['{"mx_boundary_request_id": "initial-1"}'])
        self.assertLess(cursor,log.stat().st_size)

    def test_worker_requires_exact_parent_before_original_science(self):
        config,digest=self.configured();cfg=read(config);control=Path(cfg['control']);control.mkdir()
        atomic(control/'SUPERVISOR_OWNER.json',dict(owner=dict(pid=-1),config_sha256=digest,science_deadline_monotonic=1e20))
        @contextmanager
        def bounded(_):yield
        # Pure interface fixture; native/scientific entry is never invoked.
        with patch.dict(sys.modules,{'mx_io_common':SimpleNamespace(bounded=bounded)}), patch('research.act_time_mix_20261021.formal_v1.cloud_entry.linux_identity',return_value=dict(pid=1)),patch.object(runtime.scientific_entry,'execute',side_effect=AssertionError('NO_SCIENCE')):
            with self.assertRaises(ValueError):runtime.worker(config,digest)

    def test_bootstrap_exact_access_only_no_overwrite(self):
        import time
        source=self.root/'SYNTHETIC_BOOTSTRAP.json';target=self.root/'private/active.json'
        atomic(source,dict(access_token='SYNTHETIC_ONLY',expires_at_epoch=time.time()+600,scopes=[]))
        entry.stage_access(source,sha(source),target,120)
        self.assertEqual(sha(source),sha(target))
        with self.assertRaises(FileExistsError):entry.stage_access(source,sha(source),target,120)
        with self.assertRaises(ValueError):entry.stage_access(source,'0'*64,self.root/'other',120)

    def test_entry_stops_before_science_on_incomplete_preparation(self):
        settings=self.root/'settings.json';mounts=self.root/'mounts.json'
        digest=sha(COLD/'MX_EXECUTION_PACKET.json')
        atomic(settings,dict(overlay_manifest_sha256=digest,preparation_seconds=60,provider_wall_seconds=1000,wall_seconds=900,preparation=str(self.root/'unused')))
        atomic(mounts,{})
        with patch.object(entry,'validate_settings'),patch.object(entry,'setup_grant_budget',return_value={}),patch.object(entry.cloud_prepare,'execute',return_value=dict(status='MX_CLOUD_INPUTS_INCOMPLETE')),patch.object(entry.runtime,'supervise',side_effect=AssertionError('NO_SCIENCE')):
            # The provider window is rejected even before preparation (60+900+60).
            with self.assertRaises(ValueError):entry.execute(COLD,digest,settings,sha(settings),mounts,sha(mounts))
            data=read(settings);data['provider_wall_seconds']=1100;settings.write_text(json.dumps(data))
            self.assertEqual(entry.execute(COLD,digest,settings,sha(settings),mounts,sha(mounts))['status'],'PREPARATION_INCOMPLETE_NO_SCIENCE')

    def test_bootstrap_setup_budget_before_any_setup(self):
        source=self.root/'SYNTHETIC_GRANT.json'
        atomic(source,dict(access_token='SYNTHETIC_ONLY',expires_at_epoch=2000,scopes=[]))
        cfg=dict(bootstrap_path=str(source),bootstrap_sha256=sha(source),preparation_seconds=300,
                 job_profile=dict(next_unit_validity_seconds=dict(initial=600),save_reserve_seconds=120))
        self.assertEqual(entry.setup_grant_budget(cfg,now=1000)['reserved_seconds'],615)
        with self.assertRaises(TimeoutError):entry.setup_grant_budget(cfg,now=1100)
        with self.assertRaises(ValueError):entry.setup_grant_budget(cfg,now=1990)

if __name__=='__main__':unittest.main()
