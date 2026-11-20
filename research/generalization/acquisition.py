"""Candidate paired-failure acquisition rule; an offline hypothesis, not a validated method."""
import math
from collections import defaultdict


def upper_wilson(k, n):
    z = 1.96
    p = k/n
    return (p + z*z/(2*n) + z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / (1+z*z/n)


def _validated_outcomes(payload, candidates, window, checkpoint_required=True):
    if payload.get('schema') != 'paired-development-outcomes-v1' or payload.get('split') != 'development':
        raise ValueError('acquisition accepts development outcomes only')
    if checkpoint_required and not payload.get('checkpoint_id'):
        raise ValueError('a single fixed checkpoint identity is required')
    if len(candidates) != len(set(candidates)) or 'home' not in candidates:
        raise ValueError('candidate IDs must be unique and include home')
    outcomes = defaultdict(dict)
    for row in payload['records']:
        if row['condition'] not in candidates:
            raise ValueError('unregistered candidate condition')
        seed = row['reset_seed']
        if type(seed) is not int or not window[0] <= seed <= window[1]:
            raise ValueError('outcome reset is outside the registered development window')
        if type(row['valid']) is not bool or type(row['success']) is not bool:
            raise ValueError('valid/success must be booleans, not strings')
        if seed in outcomes[row['condition']]:
            raise ValueError('duplicate condition/reset outcome')
        outcomes[row['condition']][seed] = row
    if not outcomes.get('home'):
        raise ValueError('paired acquisition requires home anchor outcomes')
    return outcomes


def paired_scores(payload, candidates, window, min_anchor_success=5):
    if type(min_anchor_success) is not int or min_anchor_success < 1:
        raise ValueError('positive minimum anchor count required')
    outcomes = _validated_outcomes(payload, candidates, window)
    home = outcomes.get('home')
    scores = []
    for condition in candidates:
        if condition == 'home':
            continue
        shifted = outcomes[condition]
        paired = [seed for seed in home.keys() & shifted.keys()
                  if home[seed]['valid'] and shifted[seed]['valid']]
        anchors = [seed for seed in paired if home[seed]['success']]
        loss = sum(not shifted[seed]['success'] for seed in anchors)
        gain = sum(shifted[seed]['success'] and not home[seed]['success'] for seed in paired)
        scores.append({'condition': condition, 'pairs': len(paired), 'anchor_successes': len(anchors),
                       'home_success_shift_failure': loss, 'home_failure_shift_success': gain,
                       'conditional_failure': loss/len(anchors) if anchors else None,
                       'score': upper_wilson(loss, len(anchors)) if len(anchors) >= min_anchor_success else None,
                       'status': 'ELIGIBLE' if len(anchors) >= min_anchor_success else 'FLOOR_OR_MISSING',
                       'score_note': 'Wilson upper endpoint used as a heuristic ranking, not calibrated confidence under batch dependence'})
    return scores


def raw_failure_scores(payload, candidates, window):
    """Ordinary shifted-failure frequency ranking: the control a paired score must beat.

    Ranks a condition by its own valid shifted failure rate alone; home outcomes enter only
    through the shared outcome contract, never through a paired denominator. A condition with
    no valid shifted outcome scores None and falls back like any other ineligible cell.
    """
    outcomes = _validated_outcomes(payload, candidates, window)
    scores = []
    for condition in candidates:
        if condition == 'home':
            continue
        shifted = outcomes[condition]
        valid = [row for row in shifted.values() if row['valid']]
        failures = sum(not row['success'] for row in valid)
        scores.append({'condition': condition, 'valid_outcomes': len(valid),
                       'shift_failures': failures, 'raw_failure_rate': failures/len(valid) if valid else None,
                       'score': failures/len(valid) if valid else None,
                       'status': 'ELIGIBLE' if valid else 'NO_VALID_OUTCOMES',
                       'score_note': 'Raw shifted-failure frequency; ignores which episodes also failed at home'})
    return scores


def aggregate_scores(score_sets, method='conservative_mean'):
    """Equal-weight aggregation across fixed teacher checkpoints.

    conservative_mean: one teacher without an eligible score makes the condition ineligible,
    so a union of teachers can never be cherry-picked into a preferred allocation.
    available_mean is a labelled development variant, not the default.
    """
    if method not in ('conservative_mean', 'available_mean'):
        raise ValueError('unknown teacher aggregation method')
    if not score_sets or len(score_sets) != len({s['checkpoint_id'] for s in score_sets}):
        raise ValueError('score sets need unique nonempty teacher checkpoint identities')
    names = None
    for teacher in score_sets:
        current = [row['condition'] for row in teacher['scores']]
        if names is None:
            names = current
        elif current != names:
            raise ValueError('teacher score sets must cover the same candidate conditions')
    if not names or 'home' in names:
        raise ValueError('aggregated scores require unique shifted candidates')
    aggregated = []
    for name in names:
        values = []
        missing = []
        for teacher in score_sets:
            row = next(r for r in teacher['scores'] if r['condition'] == name)
            if row['score'] is None:
                missing.append(teacher['checkpoint_id'])
            else:
                values.append(row['score'])
        if missing and method == 'conservative_mean':
            score, status = None, 'TEACHER_FLOOR_OR_MISSING'
        elif values:
            score, status = sum(values)/len(values), 'ELIGIBLE'
        else:
            score, status = None, 'NO_TEACHER_SCORE'
        aggregated.append({'condition': name, 'teacher_values': values, 'teachers_missing': missing,
                           'aggregation': method, 'score': score, 'status': status})
    return {'schema': 'generalization-aggregated-scores-v1', 'research_track': 'L1',
            'teachers': [t['checkpoint_id'] for t in score_sets], 'aggregation': method,
            'scores': aggregated,
            'limits': 'Averaged heuristics remain heuristics; aggregation does not create calibrated confidence.'}


def allocate(scores, budget, home_fraction=.2, max_per_cell=None, strategy='paired_risk'):
    if type(budget) is not int or budget <= 0 or not math.isfinite(home_fraction) or not 0 <= home_fraction <= 1:
        raise ValueError('finite positive budget and home fraction in [0,1] required')
    if strategy not in ('paired_risk', 'raw_failure', 'uniform'):
        raise ValueError('unknown acquisition strategy')
    names = [row['condition'] for row in scores]
    if len(names) != len(set(names)) or 'home' in names or not names:
        raise ValueError('unique shifted candidates required')
    cap = budget if max_per_cell is None else max_per_cell
    if type(cap) is not int or cap < 1 or cap*(len(names)+1) < budget:
        raise ValueError('per-cell capacity cannot satisfy the budget')
    protected = math.ceil(budget*home_fraction)
    if protected > cap:
        raise ValueError('capacity cannot satisfy protected home allocation')
    for row in scores:
        if row['score'] is not None and (not math.isfinite(row['score']) or not 0 <= row['score'] <= 1):
            raise ValueError('invalid acquisition score')
    quotas = {'home': protected, **{name: 0 for name in sorted(names)}}
    remaining = budget-protected
    # One exploration attempt per shifted cell, when the declared budget can cover it.
    for name in sorted(names):
        if not remaining:
            break
        quotas[name] += 1; remaining -= 1
    eligible = {row['condition']:row['score'] for row in scores if row['score'] is not None}
    while remaining:
        choices = [name for name in names if quotas[name] < cap]
        if not choices:
            if quotas['home'] < cap:
                quotas['home'] += 1; remaining -= 1; continue
            raise ValueError('allocation exhausted capacity')
        if strategy in ('paired_risk', 'raw_failure') and any(name in eligible for name in choices):
            ranked = [name for name in choices if name in eligible]
            chosen = sorted(ranked, key=lambda name: (-eligible[name]/(1+quotas[name]), name))[0]
        else:
            chosen = sorted(choices, key=lambda name: (quotas[name], name))[0]
        quotas[chosen] += 1; remaining -= 1
    return {'schema': 'generalization-acquisition-proposal-v1', 'research_track': 'L1',
            'status': 'PROPOSAL_ONLY', 'strategy': strategy,
            'expert_attempt_budget': budget, 'quotas': quotas,
            'mode': 'SCORED' if strategy in ('paired_risk', 'raw_failure') and eligible else 'UNIFORM_FALLBACK',
            'execution_enabled': False, 'method_validated': False,
            'limitations': ['Quotas count expert attempts, not guaranteed accepted demonstrations.',
                            'Home allocation is a data-budget constraint, not a retention guarantee.',
                            'Ranking needs controlled training and independent evaluation before any efficacy claim.']}
