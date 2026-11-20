"""Serial coordinator body, to be hosted by the existing operation lifecycle."""
from .cubeplace_schedule import schedule
from .cubeplace_unit import execute_unit
from .storage import ROOT, inside, read_json, write_json
from .telemetry import durable_elapsed, progress
from .runtime import should_stop


def dispatch(operation, *, resume=False):
    operation = inside(operation)
    request = read_json(operation / 'request.json')
    stage = request['plan']['stage']
    plan = schedule(stage)
    path = operation / 'cubeplace_schedule.json'
    if resume:
        if read_json(path) != plan:
            raise ValueError('Frozen stage schedule changed')
    else:
        write_json(path, plan)
    # This body requires an already-owned operation. It does not claim a second writer.
    from .runtime import owner_alive
    claim = read_json(operation / 'coordinator.claim')
    import os
    if claim['pid'] != os.getpid() or not owner_alive(claim):
        raise ValueError('Existing operation coordinator must own this dispatch')
    total_cap = plan['active_cap_seconds']
    for index, unit in enumerate(plan['units']):
        runs = [ROOT / u['run'] for u in plan['units']]
        used = sum(durable_elapsed(r) for r in runs)
        if (operation / 'cubeplace_budget.json').exists():
            used = max(used, read_json(operation / 'cubeplace_budget.json')['session_seconds'])
        own = durable_elapsed(ROOT / unit['run'])
        # Reserve the remaining frozen budget for this unit before admitting it.
        required = max(0., unit['active_cap_seconds'] - own)
        if used + required > total_cap or should_stop(operation):
            progress(operation, 'CubePlace', 'PAUSED' if should_stop(operation) else 'BUDGET_EXHAUSTED',
                     index, len(plan['units']), elapsed=used, budget=total_cap)
            return {'complete': False, 'next_unit': unit['id']}
        run = ROOT / unit['run']
        prior = read_json(run / 'progress.json') if (run / 'progress.json').exists() else None
        # Completion must be verified by the unit's raw evidence, not the progress label.
        if prior and prior['status'] == 'COMPLETE':
            verify_unit(unit)
            continue
        progress(operation, 'CubePlace', 'RUNNING', index, len(plan['units']), elapsed=used,
                 budget=total_cap, unit=unit['id'])
        execute_unit(unit['id'], stage=stage, resume=(run / 'manifest.json').exists(),
                     confirmation_operation=operation if stage == 'confirmation' else None)
        prior = read_json(run / 'progress.json')
        if prior['status'] != 'COMPLETE':
            progress(operation, 'CubePlace', prior['status'], index, len(plan['units']),
                     elapsed=sum(durable_elapsed(r) for r in runs), budget=total_cap, unit=unit['id'])
            return {'complete': False, 'next_unit': unit['id']}
        verify_unit(unit)
    from .cubeplace_results import paired_results
    mapping = {(u['seed'], u['arm']): u['run'] for u in plan['units'] if u['kind'] == 'evaluation'}
    expert = next(u['run'] for u in plan['units'] if u['kind'] == 'expert')
    window = 'CP3' if stage == 'development' else 'CP4'
    result = paired_results(mapping, 'configs/cubeplace_memory_20261009/INITIAL_STATES.json', stage=window, expert=expert)
    write_json(operation / f'{window}_RESULT.json', result, replace=True)
    from .cubeplace_report import write_report
    if stage == 'development':
        write_report(operation / 'results', result)
    else:
        development = read_json(inside(request['confirmation_binding']['development_operation']) / 'CP3_RESULT.json')
        write_report(operation / 'results', development, confirmation=result)
    from .cubeplace_behavior import aggregate_run
    behavior = {f'{arm}_{seed}': aggregate_run(run) for (seed, arm), run in mapping.items()}
    write_json(operation / 'results/BEHAVIOR_RESULTS.json', behavior, replace=True)
    from .cubeplace_behavior import write_behavior_figure
    write_behavior_figure(operation / 'results', behavior)
    progress(operation, 'CubePlace', 'COMPLETE', len(plan['units']), len(plan['units']),
             elapsed=sum(durable_elapsed(ROOT / u['run']) for u in plan['units']), budget=total_cap)
    return result


def verify_unit(unit):
    if unit['kind'] == 'materials':
        from .cubeplace_acceptance import verify_cp1
        return verify_cp1(unit['run'], 'configs/cubeplace_memory_20261009/INITIAL_STATES.json')
    if unit['kind'] == 'evaluation':
        from .evaluation import eval_report
        result = eval_report(unit['run'])
        if not result['complete']:
            raise ValueError('Incomplete evaluation unit')
        return result
    if unit['kind'] == 'expert':
        from .runner import report
        result = report(unit['run'])
        if result['complete'] != unit['episode_cap']:
            raise ValueError('Incomplete expert reference')
        return result
    from .learning import load_checkpoint
    state = load_checkpoint(ROOT / unit['run'] / 'checkpoints/step_010000')
    if state['step'] != 10000 or state['train_spec'] != read_json(ROOT / unit['config']):
        # TrainSpec adds default fields absent from authored JSON; compare supplied fields.
        if state['step'] != 10000 or any(state['train_spec'].get(k) != v for k, v in read_json(ROOT / unit['config']).items()):
            raise ValueError('Final training unit differs from fixed recipe')
    return {'complete': True}
