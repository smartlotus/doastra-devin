"""Prepare four fixed training configs; this command never trains or evaluates."""
import json
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]


def main():
    bundle = json.loads((LAB / 'datasets/c_base_v2_pool_20261001/bundle.json').read_text())
    output = LAB / 'configs/cubeplace_memory_20261009'
    output.mkdir(exist_ok=True)
    jobs = []
    for seed in (886101, 886102):
        for arm, mode in (('A', 'zero_v1'), ('B', 'executed_target_v1')):
            recipe = dict(updates=10000, batch_size=4, learning_rate=1e-4,
                          chunk_size=16, action_steps=4, dim_model=128, encoder_layers=2,
                          checkpoint_every=250, device='cuda', purpose='research',
                          resource_scope='shared_project', sampling_mode='uniform',
                          task_reference='goal_position_v1', control_memory=mode,
                          seed=seed, sampler_seed=seed + 1, max_seconds=2400,
                          pretrained_backbone_weights=None)
            name = f'{arm}_seed{seed}'
            path = output / f'{name}.json'
            content = json.dumps(recipe, indent=2) + '\n'
            if path.exists() and path.read_text() != content:
                raise ValueError(f'Refusing to overwrite changed config: {path}')
            path.write_text(content)
            jobs.append({'arm': arm, 'seed': seed, 'config': path.relative_to(LAB).as_posix(),
                         'run': f'runs/training/cubeplace_memory_20261009_{name}'})
    plan = {'status': 'PREPARATION_INCOMPLETE_NO_LAUNCH', 'dataset': 'datasets/c_base_v2_pool_20261001',
            'bundle_identity': bundle['sha256'], 'train_members': bundle['payload']['splits']['train'],
            'jobs': jobs, 'development_active_seconds_cap': 14400,
            'confirmation_active_seconds_cap': 7200,
            'episode_caps': {'CP1': 8, 'CP3': 100, 'CP4': 200},
            'cp1_required_before_training': True, 'cp4_requires_new_authorization': True,
            'initial_state_lists': 'configs/cubeplace_memory_20261009/INITIAL_STATES.json',
            'remaining': ['materialize and verify physical initial states at authorized launch',
                          'integrate existing lifecycle and cumulative stage budget dispatch',
                          'prepare BAT controls and read-only monitoring',
                          'verify complete preparation against the plan']}
    path = output / 'PREPARATION.json'
    content = json.dumps(plan, indent=2) + '\n'
    if path.exists() and path.read_text() != content:
        raise ValueError(f'Refusing to overwrite changed preparation plan: {path}')
    path.write_text(content)
    print(str(path))


if __name__ == '__main__':
    main()
