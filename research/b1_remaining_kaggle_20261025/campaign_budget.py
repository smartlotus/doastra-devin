"""Finite quota accounting for the prospective B1 segmented campaign.

The planner uses SDK-normalized seconds supplied by a read-only quota query.
It never reserves, purchases, submits, or silently reduces the scientific scope.
"""
from math import isfinite
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic
from .segment_schedule import build


def _seconds(value, name):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError('Finite nonnegative seconds required: ' + name)
    return float(value)


def plan(*, contract, prefix, quota, provider_seconds, startup_seconds=0,
         reserve_seconds=0):
    schedule = build(contract, prefix)
    required_quota = _seconds(quota['total_seconds'], 'quota.total_seconds')
    used = _seconds(quota['used_seconds'], 'quota.used_seconds')
    reserved = _seconds(quota.get('reserved_seconds', 0), 'quota.reserved_seconds')
    per_unit = (_seconds(provider_seconds, 'provider_seconds')
                + _seconds(startup_seconds, 'startup_seconds')
                + _seconds(reserve_seconds, 'reserve_seconds'))
    campaign_units = len(schedule['units'])
    campaign_required = campaign_units * per_unit
    available = required_quota - used - reserved
    if available < 0:
        raise ValueError('Quota ledger is already negative')
    return dict(status=('WHOLE_CAMPAIGN_ADMITTED' if campaign_required <= available
                        else 'WHOLE_CAMPAIGN_NOT_ADMITTED_QUOTA_SHORTFALL'),
        contract_id=schedule['contract_id'], schedule_units=campaign_units,
        optimizer_updates=schedule['optimizer_updates'], provider_seconds=provider_seconds,
        startup_seconds=startup_seconds, reserve_seconds=reserve_seconds,
        per_unit_budget_seconds=per_unit, campaign_required_seconds=campaign_required,
        quota_total_seconds=required_quota, quota_used_seconds=used,
        quota_reserved_seconds=reserved, quota_available_seconds=available,
        first_unit_admissible=per_unit <= available,
        automatic_scope_reduction=False, automatic_replay=False,
        formal_dispatch=False)


def write_plan(path, **kwargs):
    result = plan(**kwargs)
    atomic(path, result)
    return result


def plan_next(*, contract, prefix, quota, provider_seconds=2400, next_index=0):
    """User-directed rolling admission, preserving all44units/40000updates.

    The sum of timeouts remains an upper bound, not a completion-time estimate.
    Only the next bounded unit is considered; all other runtime and stop gates
    remain the caller's responsibility. Insufficient quota pauses at a saved
    boundary without shrinking scope, extending timeouts or replaying a unit.
    """
    schedule=build(contract,prefix)
    if type(provider_seconds) is not int or provider_seconds!=2400:
        raise ValueError('Original per-unit2400second envelope required')
    if type(next_index) is not int or not 0<=next_index<=len(schedule['units']):
        raise ValueError('Exact next controller index required')
    total=_seconds(quota['total_seconds'],'quota.total_seconds')
    used=_seconds(quota['used_seconds'],'quota.used_seconds')
    reserved=_seconds(quota.get('reserved_seconds',0),'quota.reserved_seconds')
    available=total-used-reserved
    if available<0:raise ValueError('Quota ledger is already negative')
    remaining=schedule['units'][next_index:]
    admissible=bool(remaining) and available>=provider_seconds
    status=('ALL_UNITS_ACCOUNTED_FOR' if not remaining else
        'NEXT_UNIT_QUOTA_AVAILABLE' if admissible else 'SAVE_AND_PAUSE_NO_NEXT_UNIT_QUOTA')
    return dict(status=status,budget_revision='ACTUAL_USAGE_PER_UNIT_20261026',
        original_schedule_units=len(schedule['units']),original_optimizer_updates=schedule['optimizer_updates'],
        next_index=next_index,next_unit_id=remaining[0]['id'] if remaining else None,
        remaining_units=len(remaining),remaining_optimizer_updates=sum(u['optimizer_updates'] for u in remaining),
        per_unit_budget_seconds=provider_seconds,quota_available_seconds=available,
        remaining_timeout_upper_bound_seconds=len(remaining)*provider_seconds,
        estimated_remaining_seconds=None,completion_with_current_quota_guaranteed=False,
        next_unit_quota_admissible=admissible,automatic_scope_reduction=False,
        automatic_replay=False,formal_dispatch=False)
