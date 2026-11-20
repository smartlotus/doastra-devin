"""P03 must refuse a widened contract and must judge attribution only by the registered table."""
import copy
import pytest

from manipulation_lab.storage import ROOT, write_json, digest
from manipulation_lab.horizon_runtime import ABLATION_PLAN_PATH, load_plan
from manipulation_lab.placement_results import _attribution, _reused_expert

SCRATCH = ROOT / '.runtime/tmp/p03_contract_probe/PLAN.json'


def plan():
    return load_plan(ABLATION_PLAN_PATH)


def comparison(pp):
    return {'equal_seed_mean_difference_pp': pp, 'per_seed': {'886101': {'difference_pp': 0.0}, '886102': {'difference_pp': pp}}}


def comparisons(xy, height):
    return {'B_xy_only_vs_hold': comparison(xy), 'B_height_only_vs_hold': comparison(height), 'B_align_vs_hold': comparison(15.0)}


def rejected(payload):
    """Load a mutated copy from scratch so the frozen plan file is never rewritten."""
    write_json(SCRATCH, {'payload': payload, 'sha256': digest(payload)}, replace=True)
    try:
        load_plan(SCRATCH)
        return False
    except Exception:
        return True


def test_registered_attribution_table():
    p = plan()
    assert _attribution(p, comparisons(20.0, 0.0), True)[0] == 'XY_DOMINANT'
    assert _attribution(p, comparisons(0.0, 20.0), True)[0] == 'HEIGHT_DOMINANT'
    assert _attribution(p, comparisons(7.5, 7.5), True)[0] == 'BOTH_PARTIAL'
    assert _attribution(p, comparisons(0.0, 2.5), True)[0] == 'INTERACTION_ONLY'
    assert _attribution(p, comparisons(20.0, 0.0), False)[0] == 'INDETERMINATE'
    details = _attribution(p, comparisons(20.0, 3.0), True)[1]
    assert details['combined_align_minus_hold_pp'] == 15.0
    assert details['height_nonnegative_every_B_seed'] is True


def test_reference_units_and_budgets_are_frozen():
    p = plan()
    for field, value in (('episode_cap', 80), ('active_cap_seconds', 3600), ('new_training_updates', 1000)):
        assert rejected({**p, field: value}), field
    assert rejected({**p, 'reference_units': p['reference_units'][:4]})
    assert rejected({**p, 'automatic_additional_budget': True})
    moved = [dict(u, source_operation=str(ROOT / '.runtime/control/operations/somewhere_else')) for u in p['reference_units']]
    assert rejected({**p, 'reference_units': moved})
    stale = copy.deepcopy(p)
    stale['initial_states'][0]['seed'] = 919000
    assert rejected(stale)


def test_reuse_refuses_when_closed_evidence_changed():
    p = plan()
    with pytest.raises(ValueError):
        _reused_expert({**p, 'closed_P02_results_manifest_sha256': '0' * 64})
    assert _reused_expert(p) == (p['expert_reuse']['successes'], p['expert_reuse']['eligible'])
