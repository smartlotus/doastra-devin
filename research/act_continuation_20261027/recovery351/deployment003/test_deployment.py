"""Read-only original inventory and small CPU fixtures; never builds large tar."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import build, binding, relay


class DeploymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files,cls.plan=build.inventory()
        build.REPORT.mkdir(parents=True,exist_ok=True)

    def test_real_four_provider_refs_no_checkpoint_copy(self):
        self.assertEqual(len(self.plan['model_provider_refs']),4)
        self.assertEqual(sum(r['bytes'] for r in self.plan['model_provider_refs'].values()),2475786240)
        self.assertFalse(any(n.endswith('.pt') for n in self.files))
        self.assertEqual(self.plan['budgets']['provider_seconds'],37810)
        self.assertEqual(self.plan['inheritance']['sha256'],
                         '20f9e5b2187cf6fabb28f8affd4f3983f1ba9cd9495b4beab70d4850d88cc21d')

    def test_entire_inheritance_inventory_present(self):
        value=json.loads(build.raw(self.files[self.plan['inheritance']['path']]))
        for ref in value['assets']:
            self.assertEqual(build.sha(self.files[ref['path']]),ref['sha256'])
        self.assertEqual((len(value['inherited']),len(value['unknown']),len(value['eligible'])),(31,2,351))

    def test_root_closure_limited_scope_and_current_adapter(self):
        value=json.loads(build.raw(self.files[self.plan['closure']['path']]))
        self.assertEqual(value['claim_scope'],'ACT004_INSPECTED_SOURCE_AND_SURVIVING_OBJECT_LINEAGE')
        self.assertFalse(value['resource_release_verified'])
        name='research/act_continuation_20261027/recovery351/adapter.py'
        ref=next(r for r in self.plan['source'] if r['path']==name)
        self.assertEqual(ref['sha256'],build.file_sha(build.ROOT/name))

    def test_no_guessed_deployment_or_runtime_time_in_plan(self):
        for key in ('actual_assignment','actual_boot','started_wall'):
            self.assertIsNone(self.plan[key])

    def test_assignment_requires_exact_observation_resource_and_packet(self):
        fixture=dict(status='ROOT_VERIFIED_ACT_RECOVERY351_ACTUAL_ASSIGNMENT',task_id=binding.TASK,
            source_packet_sha256='1'*64,resource_admitted=True,replacement=False,
            provider_observation_sha256='2'*64,endpoint='lotus30/cpu-fixture/version/1',
            notebook_uuid='11111111-1111-4111-8111-111111111111')
        self.assertEqual(binding.assignment(fixture,'1'*64)['task_id'],binding.TASK)
        for key,value in (('resource_admitted',False),('replacement',True),('source_packet_sha256','3'*64)):
            bad=dict(fixture);bad[key]=value
            with self.assertRaises(ValueError):binding.assignment(bad,'1'*64)

    def test_adapted_original_relay_context_and_exact_counts(self):
        with patch.object(relay,'policy',return_value=self.plan):
            ns=relay.functions(build.ROOT)
        context=dict(task_id=binding.TASK,endpoint='lotus30/cpu-fixture/version/1',
            notebook_uuid='11111111-1111-4111-8111-111111111111',source_packet_sha256='1'*64)
        ns['context_check'](context)
        with self.assertRaises(ValueError):ns['context_check'](dict(context,task_id='PUSHT-FORMAL-EVAL383-SUFFIX-20261024'))
        with tempfile.TemporaryDirectory(dir=build.REPORT,prefix='cpu-') as td:
            p=Path(td)/'CONFIG.json';p.write_bytes(build.raw(self.files['CONFIG.json']))
            cfg=dict(context=context,schema='act-recovery351-relay003',wall_seconds=37800,
                provider_cap_seconds=37810,eligible_episodes=351,preserved_measured=31,preserved_unknown=2,
                qualification_queries=4,prior_qualification_queries=12,retry=False,
                source_packet_sha256='1'*64,cold=td,config_sha256=build.file_sha(p))
            ns['validate'](cfg)
            with self.assertRaises(ValueError):ns['validate'](dict(cfg,preserved_unknown=1))
            self.assertIn('research.act_continuation_20261027.recovery351.deployment003.setup',ns['worker'].__code__.co_consts)


if __name__=='__main__':unittest.main()
