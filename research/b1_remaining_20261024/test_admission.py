import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import host  # Establish the existing Windows host imports without cloud calls.
from .admission import ROOT, TASK, OWNER, validate, sha
from binding import POLICY


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT/'.runtime')
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        staged = ROOT/'.runtime/b1_remaining_20261024/integration003'
        self.index = json.loads((staged/'SOURCE_INDEX.json').read_text())
        evidence = {}
        for key, name in [('acceptance','FINAL_ACCEPTANCE_RECOVERED.json'),
                          ('archive','STUDENT_RESULT.tar'),('registration','PREP_CONFIG.json')]:
            rel = 'evidence/predecessor/'+name
            row = self.index['sources'][rel]
            evidence[key] = dict(path=rel, bytes=row['size_bytes'], sha256=row['sha256'])
        self.spec = dict(allowed_model_ids=['dose120_seed886101'],formal_updates=10000,
            qualification_optimizer_calls=3,max_allocations=1,replacement_allocations=0,
            development_roots=[],offline_root=None,offline_frames=[],external_completed_prefix=evidence,
            resource_observations=dict(cu_available_observed=3,cu_per_hour_observed=1.07,
                seconds_per_update_observed=.1,prep_io_qualification_hours=.2),resource_evidence='fixture only')
        self.scope = dict(task_id=TASK,original_run_reopened=False,execution_specification=self.spec)
        self.write('scope.json',self.scope)
        packet = staged/'SOURCE_PACKET.tar'
        self.write('publication.json',dict(status='SOURCE_ASSET_PROVIDER_FULL_SHA_COMMITTED',
            provider_receipt=dict(file_id='fixture-no-cloud',line='b1',parent_id='1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh',
            tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',bytes=packet.stat().st_size,sha256=sha(packet))))
        self.inputs = dict(scope_path=self.rel(self.base/'scope.json'),scope_sha256=sha(self.base/'scope.json'),
            packet_path=self.rel(packet),packet_sha256=sha(packet),package_path=self.rel(staged/'package'),
            index_path=self.rel(staged/'SOURCE_INDEX.json'),index_sha256=sha(staged/'SOURCE_INDEX.json'),
            job_config=dict(source_index_sha256=sha(staged/'SOURCE_INDEX.json'),execution_specification=self.spec),
            source_publication_path=self.rel(self.base/'publication.json'),source_publication_sha256=sha(self.base/'publication.json'))
        for name,relative in [('bootstrap','research/pusht_dataset192_export_fix_20261023/bootstrap_packet.py'),
                              ('unpack','research/pusht_dataset192_cloud_20261022/common.py')]:
            self.inputs[name+'_path']=relative
            self.inputs[name+'_sha256']=sha(ROOT/relative)
        names=('admission','host','host_entry','launch_retained','readback','completed_prefix')
        sources={f'research/b1_remaining_20261024/{n}.py':sha(ROOT/f'research/b1_remaining_20261024/{n}.py') for n in names}
        self.binding=dict(schema='b1.next-model.host.v1',scope=TASK,scientific_task_id=TASK,owner_thread=OWNER,
            sdk_request=dict(variant='GPU',accelerator='T4',shape=0),max_new_assignments=1,replacement_attempts=0,
            policy_mode=POLICY,ownership_revision='REJECT_PREEXISTING_ENDPOINT_V2',canonical_project_root=str(ROOT),
            run_dir=str(self.base/'run'),private_dir=str(self.base/'private'),access_path=str(self.base/'access'),
            sdk_credential_path=str(self.base/'credential'),source_sha256=sources,
            inputs_path=self.rel(self.base/'inputs.json'),completed_predecessor_sha256=evidence['acceptance']['sha256'])

    def rel(self,p): return p.relative_to(ROOT).as_posix()
    def write(self,name,value): (self.base/name).write_text(json.dumps(value),encoding='utf-8')
    def check(self):
        self.write('scope.json',self.scope)
        self.inputs['scope_sha256']=sha(self.base/'scope.json')
        self.write('inputs.json',self.inputs)
        self.binding['inputs_sha256']=sha(self.base/'inputs.json')
        self.binding['original_contract_sha256']=self.inputs['scope_sha256']
        self.binding['input_sha256']=self.inputs['index_sha256']
        self.write('binding.json',self.binding)
        with patch('direct_live.validate_route'):
            return validate(self.base/'binding.json',require_access=False)

    def test_actual_staged_predecessor_checked_without_allocation(self):
        b,_,_=self.check()
        self.assertEqual(b['scientific_task_id'],TASK)
        self.assertFalse((self.base/'run').exists())

    def successor(self):
        prior=dict(is_assignment=False,model_calls=0,training_not_dispatched=True,notebook_uuid='fixture-original')
        self.write('prior.json',prior)
        self.allocation=dict(allocation_scope=TASK+'-ALLOCATION-002',scientific_task_id=TASK,
            authorization='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',max_new_assignments=1,
            replacement_attempts=0,prior_attempt_reopened=False,predecessor_notebook_uuid='fixture-original',
            predecessor_run=self.rel(self.base/'old_run'),predecessor_reconciliation=dict(
                path=self.rel(self.base/'prior.json'),sha256=sha(self.base/'prior.json')))
        self.write('allocation.json',self.allocation)
        self.binding.update(allocation_scope=self.allocation['allocation_scope'],
            allocation_contract_path=self.rel(self.base/'allocation.json'),allocation_contract_sha256=sha(self.base/'allocation.json'))

    def test_successor_changes_lifecycle_only(self):
        self.successor();b,_,_=self.check()
        adapted=host.lifecycle_binding(b)
        self.assertEqual(adapted['scientific_task_id'],TASK+'-ALLOCATION-002')
        self.assertEqual(b['scientific_task_id'],TASK)

    def test_successor_cannot_reopen_consumed_run(self):
        self.successor();self.binding['run_dir']=str(self.base/'old_run')
        with self.assertRaisesRegex(ValueError,'reopened'):self.check()

    def test_successor_rejects_existing_dispatch_intent(self):
        self.successor();old=self.base/'old_run';old.mkdir();(old/'COMPUTE_DISPATCH_INTENT.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'dispatch identity'):self.check()

    def test_successor_rejects_budget_expansion(self):
        self.successor();self.allocation['max_new_assignments']=2
        self.write('allocation.json',self.allocation)
        self.binding['allocation_contract_sha256']=sha(self.base/'allocation.json')
        with self.assertRaisesRegex(ValueError,'finite'):self.check()

    def test_consumed_development_root_refused(self):
        self.spec['development_roots']=[941001]
        with self.assertRaises(ValueError):self.check()

    def test_original_run_reopen_refused(self):
        self.binding['run_dir']=str(ROOT/'reports/b1_confirmed_bootstrap_20261024/run001')
        with self.assertRaises(ValueError):self.check()

    def test_missing_host_source_binding_refused(self):
        del self.binding['source_sha256']['research/b1_remaining_20261024/host.py']
        with self.assertRaises(ValueError):self.check()

    def test_prior_acceptance_substitution_refused(self):
        self.binding['completed_predecessor_sha256']='0'*64
        with self.assertRaises(ValueError):self.check()

    def test_wrong_source_publication_refused(self):
        pub=json.loads((self.base/'publication.json').read_text())
        pub['provider_receipt']['sha256']='0'*64
        self.write('publication.json',pub)
        self.inputs['source_publication_sha256']=sha(self.base/'publication.json')
        with self.assertRaises(ValueError):self.check()

    def test_missing_resource_observations_refused(self):
        del self.spec['resource_observations']
        with self.assertRaises(ValueError):self.check()

    def test_changed_bootstrap_identity_refused(self):
        self.inputs['bootstrap_sha256']='0'*64
        with self.assertRaises(ValueError):self.check()
