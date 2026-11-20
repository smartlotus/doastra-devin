"""New direct-human no-user-cap policy; real balances/credential boundaries remain."""
import math
import time

POLICY='NO_USER_TIME_OR_CU_CAPS_PARALLEL_MINIMAL_LOOPS'
PRECISION_SOURCE='get_consumption_user_info.paid_compute_units_balance'


def balance_decision(grant,sample):
    if grant.get('policy_mode')!=POLICY:raise ValueError('Latest direct human policy required')
    if grant.get('user_time_cap')!='NO_USER_CAP' or grant.get('user_CU_cap')!='NO_USER_CAP':raise ValueError('Typed no-user-cap grant fields required')
    value=sample.get('balance')
    if sample.get('precision_source')!=PRECISION_SOURCE or type(value) not in (int,float) or not math.isfinite(value):raise ValueError('Actual official balance unavailable; not zero')
    if value<0:raise ValueError('Invalid provider balance')
    available=value>0
    return dict(decision='ADMIT' if available else 'STOP',reason='ACTUAL_BALANCE_AVAILABLE' if available else 'ACTUAL_PROVIDER_BALANCE_EXHAUSTED',
                balance=value,precision_source=PRECISION_SOURCE,policy_mode=POLICY,
                user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',old_caps_applicable=False,
                historical_costs_preserved=True,own_endpoint_fee='UNKNOWN_SHARED_ACCOUNT')


def actual_boundaries(intent,binding=None,now=None,allow_expired=False):
    """No elapsed-run cap: derive solely from actually observed expiry epochs."""
    now=time.time() if now is None else now
    candidates={'drive_access':intent['actual_access_expires_epoch']}
    if binding:
        for key in ('actual_runtime_proxy_expires_epoch','actual_provider_lease_expires_epoch'):
            value=binding.get(key)
            if value is not None:candidates[key]=value
    if any(type(value) not in (int,float) or not math.isfinite(value) for value in candidates.values()):raise ValueError('Invalid observed expiry')
    expiry=min(candidates.values())
    if expiry<=now and not allow_expired:raise TimeoutError('Actual credential/provider boundary passed')
    return dict(actual_expiry_epoch=expiry,observed_boundaries=candidates,
                provider_lease_status='OBSERVED' if 'actual_provider_lease_expires_epoch' in candidates else 'NOT_EXPOSED_BY_INSTALLED_SDK',
                stop_new_native_epoch=expiry-180,restore_deadline_epoch=expiry-180,
                sync_deadline_epoch=expiry-60,release_trigger_epoch=expiry-60,
                hard_deadline_epoch=expiry-5,
                hard_deadline_kind='LOCAL_CONTROL_CREDENTIAL_BOUNDARY_NOT_VM_LEASE',
                buffer_role='Technical save/release reserve before real credential expiration, not user runtime cap')
