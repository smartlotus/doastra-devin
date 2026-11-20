import unittest
from .recover import recover, MANIFEST


class EvidenceRecovery(unittest.TestCase):
    def test_no_historical_performance_promoted_to_settings(self):
        settings,evidence=recover()
        self.assertEqual(settings['overlay_manifest_sha256'],MANIFEST)
        self.assertTrue(all(v is None for v in settings['job_profile']['storage'].values()))
        self.assertTrue(all(v is None for v in settings['job_profile']['next_unit_validity_seconds'].values()))
        self.assertIsNone(settings['wall_seconds'])
        self.assertIsNone(settings['publication_seconds'])
        self.assertIsNone(settings['bootstrap_sha256'])
        self.assertEqual(evidence['scientific_scope']['updates'],500)

    def test_actual_receipts_and_explicit_estimate(self):
        _,evidence=recover()
        measured=evidence['measured_historical']
        self.assertEqual(measured['checkpoint_bytes'],[390568723,390568723])
        self.assertEqual(measured['final_archive_bytes'],987863040)
        self.assertAlmostEqual(measured['windows_drive_get_seconds'],280.8957038,places=5)
        self.assertEqual(evidence['derived_estimates']['checkpoint_payload_if_old_size_repeats'],7811374460)
        self.assertEqual(evidence['packet010_file_count'],120)


if __name__=='__main__':unittest.main()
