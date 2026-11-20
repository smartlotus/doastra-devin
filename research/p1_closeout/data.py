"""The identical legal FTE windows, labels and train-only statistics for BC."""
import numpy as np
from research.skill_recovery import common, teacher_feature_bridge as bridge
from .contract import FTE_RUNS, read


class Windows:
    def __init__(self, cfg):
        self.cfg = cfg
        self.split = read(FTE_RUNS[0] / 'FTE_SPLIT.json')
        self.arrays = {}
        self.pools = {}
        states = []
        for split_name in ('train', 'validation'):
            pool = []
            for entry in self.split[split_name]:
                arrays, steps = bridge.load_episode_arrays(cfg['receipt'], entry)
                self.arrays[entry['episode_id']] = arrays
                pool.extend((entry['episode_id'], t) for t in common.replan_boundaries(steps, horizon=6))
                if split_name == 'train': states.append(np.asarray(arrays['joint_state'][:steps]))
            self.pools[split_name] = pool
        raw = np.concatenate(states)
        self.state_min = raw.min(0).astype('float32')
        self.state_span = np.maximum(raw.max(0) - self.state_min, 1e-8).astype('float32')
        self.stats = bridge.ActionStats(read(FTE_RUNS[0] / 'ACTION_STATS.json'))
        if not self.pools['train'] or not self.pools['validation']:
            raise ValueError('empty legal action-window pool')

    def batch(self, indices, split='train', device='cpu'):
        import torch
        windows, labels = [], []
        for index in indices:
            episode, anchor = self.pools[split][int(index)]
            arrays = self.arrays[episode]
            windows.append(bridge.window_observation(arrays, anchor))
            labels.append(arrays['action_xy'][anchor:anchor + 6])
        x = observations(windows, self.state_min, self.state_span, device)
        y = torch.from_numpy(self.stats.normalize(np.asarray(labels, dtype='float32'))).to(device)
        return x, y


def observations(windows, state_min, state_span, device):
    import torch
    import torch.nn.functional as F
    images = []
    for window in windows:
        images.append(np.stack([np.asarray(frame[camera]) for frame in window
                                for camera in ('cam_top', 'cam_side')]))
    x = torch.from_numpy(np.asarray(images)).to(device).permute(0, 1, 4, 2, 3).float() / 255.
    b, t = x.shape[:2]
    x = F.interpolate(x.flatten(0, 1), size=(224, 224), mode='bilinear', align_corners=False)
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    x = ((x - mean) / std).reshape(b, t, 3, 224, 224)
    states = np.asarray([[ [float(frame[name]) for name in common.STATE_NAMES]
                          for frame in window] for window in windows], dtype='float32')
    states = 2. * (states - state_min) / state_span - 1.
    return {'images': x, 'states': torch.from_numpy(states).to(device)}
