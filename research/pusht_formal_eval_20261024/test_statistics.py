import unittest
from .design import matrix
from .statistics import contrasts


def fixture():
    return [dict(u,status='SUCCESS' if u['dose']==96 else 'FAILURE',success=u['dose']==96,
                 initial_sha256='a'*64,initial_pixels_sha256='b'*64) for u in matrix()]


class StatisticsTests(unittest.TestCase):
    def test_perfect_paired_effect_has_exact_interval(self):
        value=contrasts(fixture())
        self.assertEqual(value['independent_roots'],48)
        self.assertEqual(value['contrasts']['shift_96_minus24'],dict(mean=1.,percentile95=[1.,1.]))
        self.assertEqual(value['contrasts']['shift_minus_home_dose_effect'],dict(mean=0.,percentile95=[0.,0.]))

    def test_missing_failed_or_mismatched_pairs_cannot_be_silently_dropped(self):
        rows=fixture()
        with self.assertRaises(ValueError):contrasts(rows[:-1])
        rows[0]['status']='UNKNOWN_OPEN_NO_REPLAY'
        with self.assertRaises(ValueError):contrasts(rows)
        rows=fixture();rows[0]['initial_pixels_sha256']='c'*64
        with self.assertRaises(ValueError):contrasts(rows)


if __name__=='__main__':unittest.main()
