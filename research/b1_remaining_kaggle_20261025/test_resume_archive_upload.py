import unittest
from .resume_archive_upload import confirmed_offset


class PrefixTests(unittest.TestCase):
    def test_progress(self):
        self.assertEqual(confirmed_offset(308, 'bytes=0-511', 256, 1024), 512)
        self.assertEqual(confirmed_offset(200, '', 256, 1024), 1024)

    def test_ambiguous_or_regressed_prefix_rejected(self):
        for code, header in [(308,''), (308,'bytes=0-255'), (308,'bytes=0-127'),
                             (308,'bytes=0-1024'), (308,'bytes=1-511'), (500,'')]:
            with self.subTest(code=code,header=header), self.assertRaises(ValueError):
                confirmed_offset(code, header, 256, 1024)
