"""Recompute confirmation eligibility from a specific completed development operation."""
from .storage import inside, read_json, file_hash
from .cubeplace_schedule import schedule, CONFIG_ROOT
from .cubeplace_results import paired_results


def admission(development_operation):
    from .cubeplace_operation import verify_request
    operation = inside(development_operation)
    request = verify_request(operation)
    if request['plan']['stage'] != 'development':
        raise ValueError('Confirmation requires a development operation')
    state = read_json(operation / 'state.json')
    if state['status'] != 'COMPLETE':
        raise ValueError('Development operation is not complete')
    units = request['plan']['units']
    from .cubeplace_dispatch import verify_unit
    for unit in units:
        verify_unit(unit)
    mapping = {(u['seed'], u['arm']): u['run'] for u in units if u['kind'] == 'evaluation'}
    expert = next(u['run'] for u in units if u['kind'] == 'expert')
    result = paired_results(mapping, CONFIG_ROOT / 'INITIAL_STATES.json', expert=expert)
    if not result['budget_gate']['eligible_for_conditional_budget']:
        raise ValueError('Registered development screen does not admit confirmation')
    saved = read_json(operation / 'CP3_RESULT.json')
    if saved != result:
        raise ValueError('Saved CP3 result differs from verified raw evidence')
    return {'development_operation': str(operation), 'development_result_sha256': file_hash(operation / 'CP3_RESULT.json'),
            'confirmation_plan': schedule('confirmation'), 'eligible': True,
            'execution_authorized': False, 'reason': 'A separate explicit confirmation launch instruction is required'}
