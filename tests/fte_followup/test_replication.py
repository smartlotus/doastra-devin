import copy
import numpy as np
import pytest

from research.fte_followup.replication import prepare
from research.skill_recovery import common, teacher_feature_bridge as bridge


def test_replication_changes_seed_and_reuses_exact_features(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    config = {'config_id': 'FTE-test', 'seed': 6101, 'training': {'lr': .0003}}
    config['config_digest'] = bridge.bridge_config_digest(config)
    common.write_json(source / 'BRIDGE_CONFIG.json', config)
    common.write_json(source / 'FTE_SPLIT.json', {'train': ['a'], 'validation': ['b']})
    common.write_json(source / 'ACTION_STATS.json', {'action': {'min': [0, 0], 'max': [1, 1]}})
    common.atomic_npz(source / 'features.npz', z=np.ones((1, 266)), labels=np.zeros((1, 6, 2)))
    common.write_json(source / 'FEATURES_MANIFEST.json', {'episodes': {'a': {
        'file': 'features.npz', 'sha256': common.sha256_file(source / 'features.npz')}}})
    (source / 'head.pt').write_bytes(b'checkpoint fixture')
    common.write_json(source / 'HEAD_POINTER.json', {
        'checkpoint': str(source / 'head.pt'), 'sha256': common.sha256_file(source / 'head.pt')})
    target = tmp_path / 'second'
    replica = prepare(source, target)
    assert replica['seed'] == 6102
    assert replica['training'] == config['training']
    assert replica['config_digest'] != config['config_digest']
    manifest = common.read_json(target / 'FEATURES_MANIFEST.json')
    assert manifest['episodes']['a']['file'] == str(source / 'features.npz')
    assert common.read_json(target / 'FTE_SPLIT.json') == common.read_json(source / 'FTE_SPLIT.json')
    assert prepare(source, target) == replica
    (source / 'features.npz').write_bytes(b'broken')
    with pytest.raises(ValueError, match='cache drift'):
        prepare(source, target)
