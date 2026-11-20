"""Read the common ACT export's raw arrays without its ImageNet transform."""
from pathlib import Path
import numpy as np
from research.pusht_act_pool_20261021.portable_unit.manifest import verify, sha
from research.pusht_act_pool_20261021.portable_unit.dataset_adapter import (
    Dataset, Sampler, validate_selection, check_stats,
)
from research.pi0_min_train_20261021.core import CAMERAS


def raw_window(arrays, steps, anchor):
    if type(anchor) is not int or not 0 <= anchor < steps:
        raise ValueError('Only executed pre-action anchors are valid')
    result = {key: np.asarray(arrays[key.rsplit('.', 1)[1]][anchor:anchor+1]).copy()
              for key in CAMERAS}
    result['observation.state'] = np.asarray(arrays['joint_state'][anchor:anchor+1],np.float32).copy()
    count = min(16, steps-anchor)
    actions = np.zeros((1,16,2),np.float32)
    actions[0,:count] = arrays['action_xy'][anchor:anchor+count]
    mask = np.arange(16)[None] >= count
    result.update(action=actions, action_is_pad=mask)
    return result


class CommonData:
    def __init__(self, root, manifest_sha256, seed=7101):
        root = Path(root)
        if sha(root/'manifest.json') != manifest_sha256:
            raise ValueError('Exact common export manifest required')
        manifest = verify(root)
        validate_selection(manifest, root)
        check_stats(root, manifest)
        self.dataset = Dataset(root, manifest, manifest['data']['large_episode_ids'])
        self.sampler = Sampler(self.dataset.rows, seed)
        self.stats = manifest['stats']
        self.manifest_sha256 = manifest_sha256

    def next_raw(self):
        episode, anchor = self.sampler.draw(1)[0]
        row = self.dataset.rows[episode]
        return raw_window(self.dataset.arrays[episode], row['steps'], anchor), dict(
            episode_id=row['id'], root=row['root'], condition=row['condition'], anchor=anchor)

    def state(self):
        return dict(manifest_sha256=self.manifest_sha256, sampler=self.sampler.state())

    def restore(self, saved):
        if saved['manifest_sha256'] != self.manifest_sha256:
            raise ValueError('Cannot resume onto another data manifest')
        self.sampler.restore(saved['sampler'])
