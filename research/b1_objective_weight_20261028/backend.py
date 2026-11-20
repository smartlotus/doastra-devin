"""Reuse the original screen backend; change only its update loss expression."""
import json
import hashlib
from pathlib import Path
import numpy as np
from research.b1_exposure_screen_20261025.backend import Backend as OriginalBackend
from research.pusht_formal_act_20261024.portable_unit import state as capsule
from .objective import weighted_forward


class Backend(OriginalBackend):
    def __init__(self, *args, draft, **kwargs):
        self.draft = draft
        root=Path(__file__).resolve().parents[2]
        for name,expected in draft['reuse_source_hashes'].items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:
                raise ValueError('Use original source packet bytes: '+name)
        super().__init__(*args, **kwargs)
        expected = draft['control_reuse']['runtime']
        if self.runtime != expected:
            raise ValueError('Historical runtime differs; one-arm causal comparison refused')

    def restore_initial(self, arm):
        if arm != 'dx4_uniform':
            raise ValueError('Only the new dx4 arm is allowed')
        identity = super().restore_initial('uniform')
        if identity != self.draft['control_reuse']['initial_fingerprints']:
            raise ValueError('Historical initializer differs')
        self.arm = arm
        return identity

    def update(self, windows):
        import torch
        if len(windows) != 4 or self.step >= 1000:
            raise ValueError('Fixed batch/update cap exceeded')
        indices = [(self.indices[w['episode_id']], w['start_frame']) for w in windows]
        batch = self.dataset.batch(indices, 'cuda')
        raw = np.stack([self.dataset.arrays[i]['action'][np.minimum(t+np.arange(16), len(self.dataset.arrays[i]['action'])-1)]
                        for i,t in indices])
        self.policy.train(); self.optimizer.zero_grad(set_to_none=True)
        loss, _ = weighted_forward(self.policy, batch, torch.as_tensor(raw, device='cuda'))
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss before update')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 10., error_if_nonfinite=True)
        self.optimizer.step(); self.step += 1
        return float(loss.detach())

    def save(self, path):
        if self.policy is None or self.optimizer is None:
            raise ValueError('No restorable model')
        capsule.save(path, {'schema':'b1.dx-objective.draft.v1', 'arm':self.arm, 'step':self.step,
            'model':self.policy.state_dict(), 'optimizer':self.optimizer.state_dict(), 'rng':capsule.rng(),
            'schedule_sha256':self.draft['schedule']['sha256'],
            'original_checkpoint_sha256':self.draft['initializer']['member_sha256'],
            'recipe':self.recipe, 'stats':self.original['stats'], 'runtime':self.runtime,
            'objective':self.draft['intervention'], 'resume_authorized':False})
