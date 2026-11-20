"""Prepare one additional training seed, reusing verified frozen features."""
import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from research.skill_recovery import common, teacher_feature_bridge as bridge


def prepare(source, target, seed=6102):
    source, target = Path(source).resolve(), Path(target).resolve()
    target.relative_to(ROOT.resolve())
    config = bridge.read_json(source / 'BRIDGE_CONFIG.json')
    if bridge.bridge_config_digest(config) != config['config_digest']:
        raise ValueError('source recipe drift')
    manifest = bridge.read_json(source / 'FEATURES_MANIFEST.json')
    for entry in manifest['episodes'].values():
        if entry.get('file'):
            path = source / entry['file']
            if common.sha256_file(path) != entry['sha256']:
                raise ValueError('feature cache drift')
    second = copy.deepcopy(config)
    second['seed'] = int(seed)
    second['config_id'] += f'-REPLICATE-{seed}'
    second['config_digest'] = bridge.bridge_config_digest(second)
    if target.exists() and (target / 'BRIDGE_CONFIG.json').exists():
        if bridge.read_json(target / 'BRIDGE_CONFIG.json') != second:
            raise ValueError('replication recipe drift')
        return second
    target.mkdir(parents=True, exist_ok=True)
    common.write_json(target / 'BRIDGE_CONFIG.json', second)
    for name in ('FTE_SPLIT.json', 'ACTION_STATS.json'):
        common.write_json(target / name, common.read_json(source / name))
    reused = copy.deepcopy(manifest)
    for entry in reused['episodes'].values():
        if entry.get('file'):
            entry['file'] = str(source / entry['file'])
    common.write_json(target / 'FEATURES_MANIFEST.json', reused)
    common.write_json(target / 'REPLICATION_INPUTS.json', {
        'schema': 'fte-replication-inputs-v1', 'source_run': str(source),
        'source_config_digest': config['config_digest'],
        'source_feature_manifest_sha256': common.sha256_file(source / 'FEATURES_MANIFEST.json'),
        'source_head_sha256': common.sha256_file(bridge.selected_head_checkpoint(source)),
        'new_seed': seed, 'changed_training_factor': 'seed only',
        'teacher_features_reused': True, 'independent_confirmation': False,
        'development_resets_reused': True,
        'module_sha256': common.sha256_file(__file__)})
    return second


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default=str(ROOT / 'runs/fte_bridge_20261007'))
    parser.add_argument('--run', default=str(ROOT / 'runs/fte_bridge_seed6102_20261008'))
    parser.add_argument('--seed', type=int, default=6102)
    args = parser.parse_args(argv)
    with common.worker_session(args.run, stage='replication-prepare'):
        config = prepare(args.source, args.run, args.seed)
        print(f'Replication inputs verified; seed {config["seed"]}; {args.run}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
