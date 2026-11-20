import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from . import runtime as r

ROOT=Path(__file__).resolve().parents[5]


class OperationalRevision(unittest.TestCase):
    def setUp(self):
        home=ROOT/'reports/mx_kaggle_20261026/private_exchange001/profile_binding001/continuation003/fixtures'
        home.mkdir(parents=True,exist_ok=True)
        self.root=Path(tempfile.mkdtemp(prefix='isolated_',dir=home))

    def compile(self,free=40*1024**3):
        cfg=r.read(ROOT/'research/mx_kaggle_20261026/private_exchange001/SETTINGS_TEMPLATE.json')
        cfg['preparation']=str(self.root)
        source=self.root/'settings.json';source.write_text(json.dumps(cfg))
        output=self.root/'operational.json'
        with patch.object(r.shutil,'disk_usage',return_value=SimpleNamespace(free=free,total=50*1024**3)):
            result=r.compile_settings(source,r.sha(source),output)
        return r.read(output),result

    def test_finite_bounds_not_fabricated_measurements(self):
        cfg,result=self.compile()
        self.assertFalse(result['measured_profile_pass'])
        self.assertFalse(cfg['operational_revision']['measured_profile_pass'])
        self.assertEqual(cfg['wall_seconds'],2400)
        self.assertEqual(cfg['job_profile']['next_unit_validity_seconds']['episode'],2700)
        self.assertGreater(2700,2400+180+60)
        self.assertEqual(cfg['operational_revision']['scientific_updates'],500)
        self.assertEqual(cfg['operational_revision']['scientific_episodes'],24)
        self.assertEqual(cfg['operational_revision']['extra_diagnostic_updates'],0)
        self.assertIsNone(cfg['bootstrap_sha256'])

    def test_actual_capacity_required_and_retained_archive_reserved(self):
        cfg,_=self.compile()
        cap=cfg['job_profile']['storage']
        self.assertLessEqual(2*cap['max_output_bytes']+cap['min_free_bytes']+64*1024**2,40*1024**3)

    def test_insufficient_capacity_rejects(self):
        with self.assertRaisesRegex(ValueError,'actual capacity'):self.compile(free=3*1024**3)

    def test_revision_source_change_rejects(self):
        cfg,_=self.compile()
        cfg['operational_revision']['source_sha256']='0'*64
        with patch.object(r.original,'validate',return_value=(cfg,cfg['job_profile'])):
            with self.assertRaisesRegex(ValueError,'revision/source'):r.validate_revision('x','y')

    def test_boundary_timing_preserves_original_result_and_semantics(self):
        instance=object.__new__(r.TimedBoundary);instance.run=self.root;instance.previous=3
        result={'status':'CURRENT_ACCESS_VALID'}
        with patch.object(r.binding.MailboxBoundaryAccess,'boundary',return_value=result) as original,\
             patch.object(r.time,'monotonic',side_effect=[10,12]):
            self.assertIs(instance.boundary('checkpoint','C0-step0025'),result)
        original.assert_called_once_with('checkpoint','C0-step0025',save_only=False)
        row=json.loads((self.root/'OPERATIONAL_BOUNDARY_TIMES.jsonl').read_text())
        self.assertEqual(row['elapsed_since_previous_accepted_boundary_s'],7)
        self.assertEqual(row['boundary_access_seconds'],2)
        self.assertFalse(row['measured_worst_case'])

    def test_original_supervisor_route_and_bindings_restore(self):
        previous=r.original.__package__;boundary=r.binding.MailboxBoundaryAccess
        def supervise(*args):
            self.assertEqual(r.original.__package__,r.PACKAGE)
            self.assertIs(r.binding.MailboxBoundaryAccess,r.TimedBoundary)
            return {'status':'ISOLATED'}
        with patch.object(r,'validate_revision'),patch.object(r.original,'supervise',side_effect=supervise):
            self.assertEqual(r.supervise('x','y')['status'],'ISOLATED')
        self.assertEqual(r.original.__package__,previous)
        self.assertIs(r.binding.MailboxBoundaryAccess,boundary)


if __name__=='__main__':unittest.main()
