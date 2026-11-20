"""Conditional correction sampler and lossless matched continuation tests."""
import copy
from pathlib import Path
import numpy as np
import torch

from research.fte_followup import correction
from research.skill_recovery import common, teacher_feature_bridge as bridge


def test_sampler_balances_episodes_instead_of_query_counts():
    rows = [{'phase': 'first_contact', 'episode_index': 0}]*90 + [
        {'phase': 'first_contact', 'episode_index': 1}]*10 + [
        {'phase': 'lost_contact', 'episode_index': 2}]
    rng = np.random.default_rng(6101)
    samples = correction.balanced_indices(rows, rng, 4000)
    episodes = np.array([rows[index]['episode_index'] for index in samples])
    assert .20 < (episodes == 0).mean() < .30
    assert .20 < (episodes == 1).mean() < .30
    assert .45 < (episodes == 2).mean() < .55


class Budget:
    state = {'spent_seconds': 0}
    @staticmethod
    def clock():
        import time
        return time.monotonic()
    def exhausted(self):
        return False
    def charge(self, label, seconds):
        self.state['spent_seconds'] += seconds


def source_fixture(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    config = {'head': {'hidden': 16}, 'seed': 6101, 'config_id': 'test',
              'training': {'lr': .0003, 'weight_decay': 0., 'beta_normalized': .02}}
    config['config_digest'] = bridge.bridge_config_digest(config)
    common.write_json(source / 'BRIDGE_CONFIG.json', config)
    common.write_json(source / 'ACTION_STATS.json', {'action': {'min': [-1., -1.], 'max': [1., 1.]}})
    rng = np.random.default_rng(1)
    manifest = {'feature_dim': 4, 'episodes': {}}
    for split in ('train', 'validation'):
        z = rng.normal(size=(18, 4)).astype('float32')
        y = np.repeat(z[:, None, :2]*.01, 6, axis=1)
        path = source / f'{split}.npz'
        common.atomic_npz(path, z=z, labels=y, anchors=np.arange(18))
        manifest['episodes'][split] = {'file': path.name, 'split': split,
            'condition': 'home', 'sha256': common.sha256_file(path)}
    common.write_json(source / 'FEATURES_MANIFEST.json', manifest)
    torch.manual_seed(1)
    head = bridge.build_head(4, config)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0003)
    bridge.save_head(source, head, optimizer, 3000, rng.bit_generator.state, 0, {'stage': 'full'})
    return source


def test_correction_continuation_resumes_identical_head_and_preserves_baseline(tmp_path):
    torch.set_num_threads(1)
    source = source_fixture(tmp_path)
    checkpoint = bridge.selected_head_checkpoint(source)
    before = common.sha256_file(checkpoint)
    contract = {'bridge_run': str(source), 'source_head': str(checkpoint),
        'source_head_sha256': before, 'digest': 'test', 'seed': 6101,
        'updates': 12, 'batch': 8, 'lr': .0003, 'beta': .02}
    for name in ('continuous', 'resumed'):
        run = tmp_path / name
        run.mkdir()
        rng = np.random.default_rng(5)
        z = rng.normal(size=(6, 4)).astype('float32')
        y = np.repeat(z[:, None, :2]*.02, 6, axis=1)
        common.atomic_npz(run / 'CORRECTION_FEATURES.npz', z=z, labels=y)
        common.write_json(run / 'CORRECTION_ROWS.json', [
            {'phase': 'contact', 'episode_index': index//2} for index in range(6)])
    arm = 'student_state_correction'
    correction.train_arm(tmp_path / 'continuous', contract, arm, Budget(), device='cpu')
    correction.train_arm(tmp_path / 'resumed', contract, arm, Budget(), device='cpu', limit=5)
    correction.train_arm(tmp_path / 'resumed', contract, arm, Budget(), device='cpu')
    first = torch.load(bridge.selected_head_checkpoint(tmp_path / 'continuous' / arm), weights_only=False)
    second = torch.load(bridge.selected_head_checkpoint(tmp_path / 'resumed' / arm), weights_only=False)
    assert all(torch.equal(first['head'][key], second['head'][key]) for key in first['head'])
    assert first['step'] == second['step'] == 12
    assert common.sha256_file(checkpoint) == before
