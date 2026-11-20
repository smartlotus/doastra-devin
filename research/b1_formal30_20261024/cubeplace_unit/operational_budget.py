"""B1 current scope: fixed updates, actual resources, no user time/CU total cap."""
import math

POLICY='NO_USER_TIME_OR_CU_CAPS_PARALLEL_MINIMAL_LOOPS'

def number(value,name,positive=False):
    if type(value) not in (int,float) or not math.isfinite(value) or value<0 or (positive and value==0):
        raise ValueError('Actual finite observation required: '+name)
    return float(value)

def budget_check(budget,models,updates):
    if models!=6 or updates!=10000:raise ValueError('Original six fixed10000 matrix required')
    if (budget.get('policy_mode')!=POLICY or budget.get('user_time_cap')!='NO_USER_CAP'
        or budget.get('user_CU_cap')!='NO_USER_CAP' or budget.get('max_cu') is not None
        or budget.get('max_wall_seconds_per_model') is not None):
        raise ValueError('Current no-user-total-cap policy required; historical caps stay historical')
    balance=number(budget['cu_available_observed'],'CU balance')
    rate=number(budget['cu_per_hour_observed'],'CU rate')
    speed=number(budget['seconds_per_update_observed'],'update time',True)
    overhead=number(budget['prep_io_qualification_hours'],'observed preparation/IO estimate')
    return dict(estimate_cu=(models*updates*speed/3600+overhead)*rate,
                observed_balance=balance,estimate_is_admission_cap=False,user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP')

def require_model_scope(outer,model_id):
    scope=outer.get('execution_scope',{})
    allowed=scope.get('allowed_model_ids',[])
    if scope.get('status')!='EXACT_MODEL_SCOPE_FROZEN' or model_id not in allowed:
        raise ValueError('Model not in this actual frozen execution scope')
    if len(allowed)!=len(set(allowed)):raise ValueError('Duplicate model scope')

def distinct_process(first,current):
    keys=('pid','created_epoch','boot_id')
    if any(k not in first or k not in current for k in keys):raise ValueError('Complete process identity required')
    if all(first[k]==current[k] for k in keys):raise ValueError('Independent process restore required')
