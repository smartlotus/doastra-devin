import pytest
from manipulation_lab.cubeplace_statistics import summarize, development_gate, SEEDS


def test_paired_gate_and_group_bootstrap():
    rows = [{'initial_id': i, 'optimizer_seed': s, 'arm': a, 'status': 'eligible',
             'success': i < (6 if a == 'B' else 2)} for i in range(20) for s in SEEDS for a in ('A', 'B')]
    result = summarize(rows, range(20))
    assert result['equal_seed_mean_difference_pp'] == 20
    assert result['complete_initial_groups'] == 20
    assert development_gate(result, expert_successes=16, expert_eligible=20)['eligible_for_conditional_budget']
    assert not development_gate(result, expert_successes=15, expert_eligible=20)['eligible_for_conditional_budget']


def test_missing_is_excluded_and_sensitivity_retained():
    rows = [{'initial_id': 1, 'optimizer_seed': s, 'arm': 'A', 'status': 'eligible', 'success': False} for s in SEEDS]
    rows.append({'initial_id': 1, 'optimizer_seed': SEEDS[0], 'arm': 'B', 'status': 'technical_missing'})
    result = summarize(rows, [1])
    assert result['counts'][f'B_{SEEDS[0]}']['policy_failures'] == 0
    assert result['counts'][f'B_{SEEDS[1]}']['not_started'] == 1
    assert result['per_seed'][str(SEEDS[0])]['missing_sensitivity_pp'] == [0, 100]
    assert result['equal_seed_mean_difference_pp'] is None
    assert result['group_bootstrap_interval_pp'] is None
    with pytest.raises(ValueError, match='Duplicate'):
        summarize(rows + [rows[0]], [1])


def test_wilson_boundary_rates_do_not_claim_certainty():
    from manipulation_lab.cubeplace_statistics import wilson_interval
    assert wilson_interval(0, 0) is None
    assert wilson_interval(0, 20)[1] > 0
    assert wilson_interval(20, 20)[0] < 100
