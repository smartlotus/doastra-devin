import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from research.b1_objective017_deployment import packet


class PacketTests(unittest.TestCase):
    def test_actual_frozen_packet_reproducible_and_refuses_overwrite(self):
        parent = packet.ROOT / '.runtime/b1_objective017_deployment'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temp:
            first = packet.build(Path(temp) / 'first')
            second = packet.build(Path(temp) / 'second')
            self.assertEqual(first['source_sha256'], second['source_sha256'])
            self.assertEqual(first['data_bytes_copied'], 0)
            self.assertEqual(first['provider_operations'], 0)
            self.assertNotIn('training.bin', first['source_members'])
            self.assertNotIn('state.bin', first['source_members'])
            self.assertIn('PAIR_CONTRACT.json', first['source_members'])
            with self.assertRaises(FileExistsError):
                packet.build(Path(temp) / 'first')

    def test_changed_historical_binding_rejected(self):
        with patch.object(packet, 'BASE_BINDING_SHA', '0' * 64):
            with self.assertRaisesRegex(ValueError, 'Historical binding changed'):
                packet.collect()

    def test_archive_paths_cannot_escape(self):
        for name in ('../a', '/a', 'C:/a', 'a\\b'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                packet.safe_name(name)


if __name__ == '__main__':
    unittest.main()
