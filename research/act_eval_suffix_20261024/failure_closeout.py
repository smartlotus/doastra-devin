"""Release eligibility for a failed bootstrap; never infer closure from silence."""


def audit(context, outer, ended, error, group_probe):
    child=outer.get('child')
    if (not isinstance(child,dict) or not all(child.get(k) for k in ('pid','start_ticks','boot_id'))
            or outer.get('process_group')!=child['pid']):
        raise ValueError('Original bootstrap process identity required')
    if any(value.get('context')!=context for value in (outer,ended,error,group_probe)):
        raise ValueError('Failure closeout context differs')
    if (ended.get('child')!=child or type(ended.get('exit_code')) is not int
            or ended['exit_code']==0 or ended.get('stdout_closed') is not True):
        raise ValueError('Exact failed and closed bootstrap required')
    if (error.get('bootstrap')!=child
            or error.get('status')!='BOOTSTRAP_FAILED_BEFORE_LAUNCHER'):
        raise ValueError('Failure before launcher must be positively recorded')
    if (group_probe.get('boot_id')!=child['boot_id']
            or group_probe.get('child')!=child
            or group_probe.get('group_empty') is not True
            or group_probe.get('same_uuid_get_confirmed') is not True):
        raise ValueError('Fresh original UUID and boot group-empty evidence required')
    return dict(status='FAILED_BOOTSTRAP_RELEASE_ELIGIBLE',model_calls=0,
                actual_release_confirmed=False,context=context,child=child)
