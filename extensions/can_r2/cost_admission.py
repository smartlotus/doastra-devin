"""Account-wide CU admission; never estimates isolated endpoint fees."""
import math
import hashlib
import json
from pathlib import Path


def preparation_contract_path(report):
    report = Path(report)
    revised = report / 'CPU_PREPARATION_CONTRACT_COST_R1.json'
    return revised if revised.exists() else report / 'CPU_PREPARATION_CONTRACT.json'


def shared_cost_policy(report, contract):
    report = Path(report)
    original = report / 'RESOURCE_AUTHORIZATION.json'
    resource = json.loads(original.read_text())
    baseline = resource['account_balance_before_allocation']
    cap = resource.get('combined_v1_v2_cu_cap', .25)
    amendment = contract.get('cost_amendment')
    if amendment is not None:
        authority_file = report / 'COST_AUTHORIZATION.json'
        authority = json.loads(authority_file.read_text())
        digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        if (authority['status'] != 'USER_AUTHORIZED_SHARED_CU_CAP_2_ORIGINAL_BASELINE_19577'
                or authority['owner_chat'] != resource['owner_chat']
                or authority['original_resource_authorization_sha256'] != digest(original)
                or amendment['authority_sha256'] != digest(authority_file)
                or amendment['parent_contract_sha256'] != digest(report / 'CPU_PREPARATION_CONTRACT.json')
                or authority['original_baseline'] != baseline or baseline != 195.77
                or authority['shared_cu_cap'] != 2.0 or amendment['shared_cu_cap'] != 2.0):
            raise ValueError('Cost amendment identity or original baseline differs')
        cap = 2.0
    return dict(baseline=baseline, cap=cap)


def check_shared_budget(baseline, current_balance, cap):
    values = (baseline, current_balance, cap)
    if any(isinstance(x, bool) or not isinstance(x, (int, float))
           or not math.isfinite(x) for x in values):
        raise ValueError('Finite numeric cost fields required')
    if baseline < 0 or current_balance < 0 or cap <= 0:
        raise ValueError('Invalid account balance or cost ceiling')
    decrease = baseline - current_balance
    if decrease >= cap:
        raise ValueError('Shared account CU ceiling already reached; no allocation')
    return dict(baseline=baseline, current_balance=current_balance,
                shared_decrease=decrease, cap=cap,
                remaining=max(0.0, cap - max(0.0, decrease)),
                own_endpoint_fee='UNKNOWN')
