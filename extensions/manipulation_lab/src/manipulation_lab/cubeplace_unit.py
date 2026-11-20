"""Execute one registered unit using existing lab workers; no implicit launch."""
import argparse

from .cubeplace_schedule import CONFIG_ROOT, schedule
from .storage import ROOT, file_hash, read_json


def execute_unit(unit_id, *, stage='development', resume=False, confirmation_operation=None):
    plan = schedule(stage)
    unit = next((u for u in plan['units'] if u['id'] == unit_id), None)
    if unit is None:
        raise ValueError('Unknown registered unit')
    freeze = CONFIG_ROOT / 'INITIAL_STATES.json'
    if file_hash(freeze) != plan['freeze_sha256']:
        raise ValueError('Frozen initial states changed')
    if stage == 'confirmation':
        if confirmation_operation is None:
            raise ValueError('Confirmation dispatch requires its separately bound authorization and CP3 result')
        from .cubeplace_operation import verify_request
        from .cubeplace_confirmation import admission
        request = verify_request(confirmation_operation)
        binding = request.get('confirmation_binding')
        if request['plan']['stage'] != 'confirmation' or not binding:
            raise ValueError('Missing confirmation operation authorization binding')
        if admission(binding['development_operation']) != binding:
            raise ValueError('Confirmation source evidence changed')
    if unit['kind'] != 'materials':
        from .cubeplace_acceptance import verify_cp1
        verify_cp1(ROOT / 'runs/cubeplace_memory_20261009/cp1', freeze)
    cap = unit['active_cap_seconds']
    if unit['kind'] == 'materials':
        from .cubeplace_cp1 import run_cp1
        return run_cp1(unit['run'], freeze, resume=resume, max_seconds=cap)
    if unit['kind'] == 'training':
        from .learning import TrainSpec, train
        config = ROOT / unit['config']
        if file_hash(config) != unit['config_sha256']:
            raise ValueError('Training config changed during dispatch')
        return train(unit['run'], 'datasets/c_base_v2_pool_20261001', TrainSpec(**read_json(config)), resume=resume)
    # All four final models must exist and match their registered training identity before CP3.
    verify_final_models()
    if unit['kind'] == 'expert':
        from .runner import rehearse
        from .specs import TaskSpec
        frozen = read_json(freeze)['payload']
        return rehearse(unit['run'], TaskSpec(**frozen['task_spec']), seeds=plan['seeds'], render=False,
                        resume=resume, max_seconds=cap, clear_stop=resume, purpose='research', initial_recipes=frozen['CP3' if stage == 'development' else 'CP4'])
    from .evaluation import evaluate
    return evaluate(unit['run'], unit['checkpoint'], plan['seeds'], resume=resume,
                    max_seconds=cap, purpose='research', initial_recipes=read_json(freeze)['payload']['CP3' if stage == 'development' else 'CP4'])


def verify_final_models():
    from dataclasses import asdict
    from .learning import load_checkpoint, TrainSpec
    from .storage import digest, inside
    prepared = read_json(CONFIG_ROOT / 'PREPARATION.json')
    dataset = inside(prepared['dataset'])
    initial = {}
    for job in prepared['jobs']:
        run = ROOT / job['run']
        manifest = read_json(run / 'manifest.json')
        identity = manifest['identity']
        if digest(identity) != manifest['identity_hash']:
            raise ValueError('Training manifest identity changed')
        state = load_checkpoint(run / 'checkpoints/step_010000')
        expected = asdict(TrainSpec(**read_json(ROOT / job['config'])))
        if expected['seed'] != job['seed'] or expected['control_memory'] != ('zero_v1' if job['arm'] == 'A' else 'executed_target_v1'):
            raise ValueError('Registered final model arm/seed mismatch')
        if state['step'] != 10000 or state['train_spec'] != expected or identity['training'] != expected:
            raise ValueError('Final model differs from complete registered recipe')
        if state['identity'] != manifest['identity_hash'] or inside(state['dataset']) != dataset:
            raise ValueError('Final model training identity/data path mismatch')
        if identity['dataset_sha256'] != file_hash(dataset / 'bundle.json'):
            raise ValueError('Final model training bundle changed')
        value = state.get('initial_digest')
        if not isinstance(value, str) or len(value) != 64:
            raise ValueError('Missing full initial tensor digest')
        key = job['seed']
        if key in initial and initial[key] != value:
            raise ValueError('Matched A/B models did not share identical initial tensors')
        initial[key] = value
    return {'verified_models': len(prepared['jobs']), 'initial_digests_per_seed': initial}


def main():
    parser = argparse.ArgumentParser(description='Registered CubePlace unit worker; dispatch integration incomplete')
    parser.add_argument('--unit', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        parser.error('Execution requires an explicit launch instruction and --execute')
    # Unit-level API is intentionally unavailable to user launch until the parent owns stage budget.
    parser.error('Stage budget/lifecycle dispatcher is not yet ready; no unit executed')


if __name__ == '__main__':
    main()
