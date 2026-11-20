import numpy as np
import pytest

from manipulation_lab.control_memory import ControlMemory, causal_channels


def test_causal_prefix_and_resume_match_executed_actions():
    actions = np.asarray([[1, -.5, .25, 1], [-1, 1, 0, -1], [.2, 0, -.5, 1]])
    channels = causal_channels(actions)
    np.testing.assert_array_equal(channels[0], [0, 0, 0])
    np.testing.assert_allclose(channels[1], [.08, -.04, .02])
    changed_future = actions.copy()
    changed_future[1:] = 0
    np.testing.assert_array_equal(channels[:2], causal_channels(changed_future)[:2])
    worker = ControlMemory('executed_target_v1')
    worker.commit(actions[0])
    resumed = ControlMemory('executed_target_v1')
    resumed.restore(worker.state())
    for t, action in enumerate(actions[1:], start=1):
        np.testing.assert_allclose(resumed.channel(), channels[t])
        resumed.commit(action)
    np.testing.assert_allclose(resumed.channel(), channels[-1])


def test_zero_channel_and_rejected_action_do_not_change_memory():
    worker = ControlMemory('zero_v1')
    worker.commit([1, 1, 1, 1])
    np.testing.assert_array_equal(worker.channel(), [0, 0, 0])
    before = worker.state()
    with pytest.raises(ValueError):
        worker.commit([1.1, 0, 0, 0])
    assert worker.state() == before
    np.testing.assert_array_equal(causal_channels([[1, 1, 1, 1]], mode='zero_v1'), np.zeros((2, 3)))
    worker.reset()
    assert worker.executed_steps == 0


def test_real_train_batch_capacity_and_deployment_alignment():
    import torch
    from manipulation_lab.dataset import ChunkDataset
    from manipulation_lab.storage import ROOT, read_json
    from manipulation_lab.control_memory import append_channels
    path = ROOT / 'datasets/c_base_v2_pool_20261001'
    bundle = read_json(path / 'bundle.json')['payload']
    member = sorted(bundle['splits']['train'])[0]
    datasets = [ChunkDataset(path, 'train', 16, bundle=bundle, episode_ids=[member],
                             task_reference='goal_position_v1', control_memory=mode)
                for mode in ('zero_v1', 'executed_target_v1')]
    indices = [(0, 0), (0, 4), (0, datasets[0].rows[0]['frames'] - 1)]
    a, b = [data.batch(indices, 'cpu') for data in datasets]
    assert a['observation.state'].shape == b['observation.state'].shape == (3, 11)
    for key in a:
        if key != 'observation.state':
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    torch.testing.assert_close(a['observation.state'][:, :8], b['observation.state'][:, :8], rtol=0, atol=0)
    assert torch.count_nonzero(a['observation.state'][:, 8:]) == 0
    memory = ControlMemory('executed_target_v1')
    for action in datasets[1].arrays[0]['action'][:4]:
        memory.commit(action)
    deployed = append_channels({'observation.state': b['observation.state'][1:2, :8]}, memory.channel()[None])
    torch.testing.assert_close(deployed['observation.state'], b['observation.state'][1:2])
    assert b['action_is_pad'][-1].sum() == 15


def test_capacity_matched_models_have_identical_initial_tensors():
    from manipulation_lab.learning import TrainSpec, model, seed_all, tensor_digest
    identities, counts = [], []
    for mode in ('zero_v1', 'executed_target_v1'):
        seed_all(886101)
        policy = model(TrainSpec(device='cpu', task_reference='goal_position_v1', control_memory=mode), 128)
        identities.append(tensor_digest(policy))
        counts.append(sum(p.numel() for p in policy.parameters()))
        assert policy.config.input_features['observation.state'].shape == (11,)
    assert identities[0] == identities[1]
    assert counts[0] == counts[1]


def test_reserved_test_is_rejected_before_dataset_verification(monkeypatch):
    from manipulation_lab import dataset
    from manipulation_lab.storage import ROOT
    def forbidden(*args, **kwargs):
        raise AssertionError('Reserved partition must be rejected before reading payloads')
    monkeypatch.setattr(dataset, 'verify_dataset', forbidden)
    with pytest.raises(ValueError, match='reserved test'):
        dataset.ChunkDataset(ROOT / 'datasets/c_base_v2_pool_20261001', 'test', 16,
                             task_reference='goal_position_v1', control_memory='zero_v1')
