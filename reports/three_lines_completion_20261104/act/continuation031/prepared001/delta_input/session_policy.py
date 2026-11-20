"""Revision-bound engineering leases; scientific per-unit caps remain original."""
LARGE_BATCH_START = 46
LEGACY_STATUS = 'ROOT_FROZEN_NATIVE_BATCH027'
LARGE_STATUS = 'ROOT_FROZEN_NATIVE_BATCH046'
PER_UNIT = dict(controls=1000, physics_steps=50000, neural_queries=167)


def policy_for_revision(revision):
    if type(revision) is not int or not 29 <= revision < 1000:
        raise ValueError('Exact ACT revision required')
    large = revision >= LARGE_BATCH_START
    return dict(max_batch=16 if large else 4, provider_seconds=7200 if large else 2400,
                scope_wall_seconds=7190 if large else 2390,
                work_deadline_seconds=7010 if large else 2210,
                status=LARGE_STATUS if large else LEGACY_STATUS,
                qualification_queries=4, qualification_seconds=180,
                whole_case_wall_seconds=400)


def policy_for_admission(admission):
    status = admission.get('status')
    if status == LARGE_STATUS:
        revision = admission.get('engineering_revision')
        if type(revision) is not int or revision < LARGE_BATCH_START:
            raise ValueError('Large batch requires prospective revision >=046')
        policy = policy_for_revision(revision)
    elif status == LEGACY_STATUS:
        revision = admission.get('engineering_revision', 45)
        if type(revision) is not int or revision > 45:
            raise ValueError('Legacy admission cannot label prospective revision')
        policy = policy_for_revision(revision)
    else:
        raise ValueError('Draft is not formal dispatch admission')
    if admission.get('provider_seconds') != policy['provider_seconds']:
        raise ValueError('Revision-bound finite provider lease required')
    n, bound = admission.get('episodes'), admission.get('whole_case_wall_seconds')
    if type(n) is not int or not 1 <= n <= policy['max_batch']:
        raise ValueError('Exact finite prefix exceeds revision batch limit')
    if type(bound) not in (int, float) or not 0 < bound <= (400 if status == LARGE_STATUS else 1800):
        raise ValueError('Finite whole-case reserve required')
    if status == LARGE_STATUS and bound != 400:
        raise ValueError('Large batch retains 400-second whole-case reserve')
    if n * bound + 180 >= policy['work_deadline_seconds']:
        raise ValueError('Selected finite prefix exceeds whole-case admission reserve')
    return policy


def policy_for_history_admission(revision, admission):
    """ACT029's exact original BATCH026 receipt is history, not a new admission."""
    value = dict(admission)
    if revision == 29 and value.get('status') == 'ROOT_FROZEN_NATIVE_BATCH026':
        value['status'] = LEGACY_STATUS
    policy = policy_for_admission(value)
    if policy != policy_for_revision(revision):
        raise ValueError('Historical revision policy differs')
    if revision >= LARGE_BATCH_START and value.get('engineering_revision') != revision:
        raise ValueError('Historical engineering revision differs')
    return policy
