"""Reference checks for discrete root-paired design calculations."""
import importlib.util
from pathlib import Path
import unittest


SOURCE=Path(__file__).resolve().parents[2]/'research/ab_a_next/power_sensitivity.py'
spec=importlib.util.spec_from_file_location('ab_a_power_sensitivity',SOURCE)
power=importlib.util.module_from_spec(spec)
spec.loader.exec_module(power)


class ExactRootSignTest(unittest.TestCase):
    def test_small_discordance_counts_do_not_fake_power(self):
        table=power.exact_two_sided_table(8)
        self.assertEqual(table[0,0],1.)
        self.assertEqual(table[5,5],.0625)  # Five same-sign roots still cannot reject at0.05.
        self.assertEqual(table[6,6],.03125)
        self.assertEqual(table[6,5],.21875)
        self.assertEqual(table[6,3],1.)
        for n in range(9):
            for positive in range(n+1):
                self.assertEqual(table[n,positive],table[n,n-positive])
                self.assertGreater(table[n,positive],0.)
                self.assertLessEqual(table[n,positive],1.)


if __name__=='__main__':unittest.main()
