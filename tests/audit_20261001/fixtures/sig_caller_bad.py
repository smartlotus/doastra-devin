"""Positive control for the signature scan: the S3 defect in its two real shapes.

Shape A is exactly what happened: `method.pair_material_report(table, tau=..., **PAIR_FLOORS)` where
the floors dict also carries a documentation key.  Shape B is the same mistake written directly.
Both must be flagged, or a clean run on the drivers means nothing.
"""
import sig_target_lib as method_lib
from sig_target_lib import pair_material_report as direct_call

FLOORS = {'minimum_base_families': 24, 'minimum_pairs': 24, 'source': 'plan 04 section 12'}


def admission_shape_a(table):
    return method_lib.pair_material_report(table, tau=0.01, **FLOORS)


def admission_shape_b(table):
    return direct_call(table, minimum_base_families=1, minimum_pairs=1, tau_m=0.01)
