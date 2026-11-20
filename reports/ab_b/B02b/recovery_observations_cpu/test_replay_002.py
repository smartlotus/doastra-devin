"""Run the frozen 14 fixtures against only replay_002, plus native-size checks.

The old test file is read, never changed. Its source is pinned; only its module
name, replay import target and the revised ZIP capacity fixture are substituted
before defining the fixture class.
"""
from hashlib import sha256
import io
from pathlib import Path
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
old_source = (HERE/'replay.py').read_bytes()
new_source = (HERE/'replay_002.py').read_bytes()
needle = b'sum(i.file_size for i in archive.infolist()) <= 8*1024**2'
replacement = b'sum(i.file_size for i in archive.infolist()) <= 24*1024**2'
assert sha256(old_source).hexdigest() == 'b42d728aed2934bb15a43aa770a3c31521c64bfe44a14ac0f70beb96b0e7265a'
assert old_source.count(needle) == 1 and new_source == old_source.replace(needle, replacement)
fixture_bytes = (HERE/'test_replay.py').read_bytes()
assert sha256(fixture_bytes).hexdigest() == '0ca2621008c373dddb1d3c40c43d736c5cbf19767fe98347d1323ad0a3a87888'
fixture_source = fixture_bytes.decode('utf-8')
assert fixture_source.count("HERE/'replay.py'") == 1
assert fixture_source.count("PACKAGE = '_recovery_synthetic_tests'") == 1
assert fixture_source.count("b'0'*(1024**2)") == 1
fixture_source = fixture_source.replace("HERE/'replay.py'", "HERE/'replay_002.py'").replace(
    "PACKAGE = '_recovery_synthetic_tests'", "PACKAGE = '_recovery_synthetic_tests_002'").replace(
    "b'0'*(1024**2)", "b'0'*(3*1024**2)")
fixtures = dict(__name__='replay_002_frozen_fixture_definitions', __file__=str(Path(__file__).resolve()))
exec(compile(fixture_source, str(HERE/'test_replay.py')+' [002 import substitution]', 'exec'), fixtures)
r = fixtures['r']
assert Path(r.__file__).resolve() == (HERE/'replay_002.py').resolve()


class ReplayRepair002Tests(fixtures['ReplayTests']):
    def test_original_sized_mjdata_and_128_byte_header_are_accepted(self):
        packet, _, _ = r.cut_packet(self.members['b02ag-r02_CUT.npz'])
        packet['mjdata'] = np.zeros(17_484_872, np.uint8)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **packet)
        raw = buffer.getvalue()
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            self.assertEqual(len(archive.infolist()), 9)
            self.assertEqual(archive.getinfo('mjdata.npy').file_size, 17_485_000)
            self.assertGreater(sum(i.file_size for i in archive.infolist()), 8*1024**2)
            self.assertLess(sum(i.file_size for i in archive.infolist()), 24*1024**2)
            with archive.open('mjdata.npy') as stream:
                self.assertEqual(np.lib.format.read_magic(stream), (1, 0))
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                self.assertEqual((shape, fortran, dtype, stream.tell()), ((17_484_872,), False, np.dtype('uint8'), 128))
        restored, frames, metadata = r.cut_packet(raw)
        self.assertEqual(restored['mjdata'].nbytes, 17_484_872)
        self.assertEqual(r.array_sha(restored['mjdata']), r.array_sha(packet['mjdata']))
        self.assertEqual(len(frames), 2)
        self.assertEqual(metadata['step'], 234)

    def test_total_expansion_over_24mib_is_refused_before_numpy_load(self):
        packet, _, _ = r.cut_packet(self.members['b02ag-r02_CUT.npz'])
        # Native member is under the limit, but the other eight members push
        # the total expansion over it. The zip check must reject before np.load.
        packet['mjdata'] = np.zeros(24*1024**2-128, np.uint8)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **packet)
        raw = buffer.getvalue()
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            self.assertEqual(len(archive.infolist()), 9)
            self.assertGreater(sum(i.file_size for i in archive.infolist()), 24*1024**2)
        with patch.object(r.np, 'load', side_effect=AssertionError('must refuse before np.load')):
            with self.assertRaisesRegex(r.InvalidEvidence, 'expansion'):
                r.cut_packet(raw)


if __name__ == '__main__':
    unittest.main(verbosity=2)
