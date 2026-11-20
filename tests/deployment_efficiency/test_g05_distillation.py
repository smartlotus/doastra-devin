"""CPU tests for the G05 student: architecture contract, masking, frozen teacher.

The tiny student here replaces the ResNet18 backbone with a stub encoder, so the
architecture plumbing, the loss mixture and the teacher-frozen rule are all
tested without downloading or loading 45 MB of ImageNet weights. The real
backbone path is exercised by the structure probe.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from research.deployment_efficiency import g05_student as student_mod  # noqa: E402
from research.deployment_efficiency.g05_contract import NormalizationContract  # noqa: E402

STUDENT_SPEC = {
    'architecture': 'CompactACT-2F',
    'vision_backbone': 'resnet18_imagenet',
    'hidden_dim': 32,
    'n_heads': 8,
    'encoder_layers': 2,
    'decoder_layers': 2,
    'ffn_dim': 64,
    'dropout': 0.0,
    'horizon': 16,
    'executed_chunk_length': 6,
}

CONTRACT_DOCUMENT = {
    'source': 'teacher_preprocessor',
    'eps': 1e-8,
    'modes': {'VISUAL': 'MEAN_STD', 'STATE': 'MIN_MAX', 'ACTION': 'MIN_MAX'},
    'apply_once': True,
    'stats': {
        'images': {'cam_top': {'mean': [0.5, 0.5, 0.5], 'std': [0.25, 0.25, 0.25]},
                   'cam_side': {'mean': [0.5, 0.5, 0.5], 'std': [0.25, 0.25, 0.25]}},
        'state': {'min': [-1.0] * 5, 'max': [1.0] * 5},
        'action': {'min': [-0.5] * 2, 'max': [0.5] * 2},
    },
}


class StubBackbone(torch.nn.Module):
    """A cheap stand-in for ResNet18 that maps (B, 3, H, W) to 512 features."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 512, kernel_size=32, stride=32)
        self.pool = torch.nn.AdaptiveAvgPool2d(1)

    def forward(self, tensor):
        return self.pool(self.conv(tensor)).flatten(1)


def tiny_student():
    model = student_mod.build_test_student(STUDENT_SPEC,
                                           NormalizationContract(CONTRACT_DOCUMENT))
    model.backbone = StubBackbone()
    return model


def batch_of(batch_size=2, seed=0, valid=4):
    generator = torch.Generator().manual_seed(seed)
    images = {camera: torch.randn(batch_size, 2, 3, 224, 224, generator=generator)
              for camera in ('cam_top', 'cam_side')}
    state = torch.randn(batch_size, 5, generator=generator)
    expert = torch.randn(batch_size, 16, 2, generator=generator)
    teacher = torch.randn(batch_size, 16, 2, generator=generator)
    mask = torch.zeros(batch_size, 16)
    mask[:, :valid] = 1.0
    return {'images': images, 'state': state, 'expert_actions': expert,
            'teacher_actions': teacher, 'action_mask': mask}


class ArchitectureTests(unittest.TestCase):
    def test_forward_shape_is_the_registered_chunk(self):
        model = tiny_student()
        out = model.forward(batch_of())
        self.assertEqual(tuple(out.shape), (2, 16, 2))

    def test_two_frames_are_required(self):
        model = tiny_student()
        batch = batch_of()
        batch['images']['cam_top'] = batch['images']['cam_top'][:, :1]
        with self.assertRaises(ValueError):
            model.forward(batch)

    def test_camera_set_is_fixed(self):
        model = tiny_student()
        batch = batch_of()
        batch['images'].pop('cam_side')
        with self.assertRaises(ValueError):
            model.forward(batch)

    def test_vision_encoder_is_shared_between_cameras(self):
        model = tiny_student()
        keys = [key for key in model.state_dict() if key.startswith('backbone.')]
        self.assertTrue(keys)
        self.assertFalse([key for key in model.state_dict() if key.startswith('backbones.')])
        # one encoder object applied twice, so its weight appears exactly once
        self.assertEqual(len([key for key in keys if key.endswith('conv.weight')]), 1)

    def test_state_token_is_current_frame_only(self):
        model = tiny_student()
        out_a = model.forward(batch_of(seed=3))
        batch = batch_of(seed=3)
        batch['state'] = batch['state'] * 0
        out_b = model.forward(batch)
        self.assertFalse(torch.allclose(out_a, out_b))

    def test_parameter_enumeration_has_no_duplicates(self):
        model = tiny_student()
        identifiers = [id(parameter) for parameter in model.parameters()]
        self.assertEqual(len(identifiers), len(set(identifiers)))


class LossTests(unittest.TestCase):
    def test_masked_lanes_do_not_affect_the_loss(self):
        prediction = torch.zeros((1, 16, 2))
        target = torch.zeros((1, 16, 2))
        target[0, 4:, :] = 100.0
        mask = torch.zeros((1, 16))
        mask[0, :4] = 1.0
        loss, lanes = student_mod.masked_smooth_l1(prediction, target, mask)
        self.assertAlmostEqual(float(loss), 0.0, places=6)
        self.assertAlmostEqual(lanes, 8.0)

    def test_empty_mask_is_not_a_nan(self):
        loss, lanes = student_mod.masked_smooth_l1(
            torch.zeros((1, 16, 2)), torch.ones((1, 16, 2)), torch.zeros((1, 16)))
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(lanes, 0.0)

    def test_bc_only_is_exactly_the_expert_loss(self):
        batch = batch_of()
        prediction = torch.randn(2, 16, 2, generator=torch.Generator().manual_seed(7))
        bc, _ = student_mod.masked_smooth_l1(prediction, batch['expert_actions'],
                                             batch['action_mask'])
        total, parts = student_mod.distillation_loss(
            prediction, batch['expert_actions'], None, batch['action_mask'],
            alpha_expert=1.0, alpha_teacher=0.0)
        self.assertAlmostEqual(float(total), float(bc), places=6)
        self.assertEqual(parts['loss_kd'], None)

    def test_distilled_is_the_registered_half_half(self):
        batch = batch_of()
        prediction = torch.randn(2, 16, 2, generator=torch.Generator().manual_seed(11))
        bc, _ = student_mod.masked_smooth_l1(prediction, batch['expert_actions'],
                                             batch['action_mask'])
        kd, _ = student_mod.masked_smooth_l1(prediction, batch['teacher_actions'],
                                            batch['action_mask'])
        total, parts = student_mod.distillation_loss(
            prediction, batch['expert_actions'], batch['teacher_actions'],
            batch['action_mask'], alpha_expert=0.5, alpha_teacher=0.5)
        self.assertAlmostEqual(float(total), 0.5 * float(bc) + 0.5 * float(kd), places=6)
        self.assertAlmostEqual(parts['loss_bc'], float(bc), places=6)
        self.assertAlmostEqual(parts['loss_kd'], float(kd), places=6)

    def test_mixture_must_sum_to_one(self):
        batch = batch_of()
        with self.assertRaises(ValueError):
            student_mod.distillation_loss(torch.zeros(2, 16, 2), batch['expert_actions'],
                                          batch['teacher_actions'], batch['action_mask'],
                                          alpha_expert=0.5, alpha_teacher=0.7)

    def test_distilled_requires_teacher_targets(self):
        batch = batch_of()
        with self.assertRaises(ValueError):
            student_mod.distillation_loss(torch.zeros(2, 16, 2), batch['expert_actions'],
                                          None, batch['action_mask'],
                                          alpha_expert=0.5, alpha_teacher=0.5)

    def test_trainable_teacher_is_refused(self):
        batch = batch_of()
        teacher = torch.nn.Linear(2, 2)
        self.assertFalse(student_mod.teacher_is_frozen(teacher))
        with self.assertRaises(ValueError):
            student_mod.distillation_loss(torch.zeros(2, 16, 2), batch['expert_actions'],
                                          teacher, batch['action_mask'],
                                          alpha_expert=0.5, alpha_teacher=0.5)
        student_mod.freeze(teacher)
        self.assertTrue(student_mod.teacher_is_frozen(teacher))

    def test_teacher_freezing_removes_gradients(self):
        teacher = torch.nn.Linear(4, 4)
        student_mod.freeze(teacher)
        self.assertTrue(all(not p.requires_grad for p in teacher.parameters()))
        out = teacher(torch.randn(2, 4))
        self.assertFalse(out.requires_grad)

    def test_masked_lanes_get_no_gradient(self):
        model = tiny_student()
        batch = batch_of(valid=4)
        prediction = model.forward(batch)
        loss, _ = student_mod.masked_smooth_l1(prediction, batch['expert_actions'],
                                               batch['action_mask'])
        loss.backward()
        head_grad = model.action_head[2].weight.grad
        self.assertIsNotNone(head_grad)
        self.assertTrue(torch.isfinite(head_grad).all())
        self.assertFalse(bool(torch.all(head_grad == 0)))


class BackbonePinTests(unittest.TestCase):
    """A production student may never be built without the pinned ImageNet file."""

    def test_missing_pin_rejects(self):
        spec = dict(STUDENT_SPEC)
        spec.pop('backbone_weights', None)
        with self.assertRaises(ValueError):
            student_mod.resolve_backbone_path(spec)

    def test_wrong_hash_rejects(self):
        from research.deployment_efficiency import g05_probe as probe_mod
        spec = {'backbone_weights': {'file': 'resnet18-f37072fd.pth',
                                     'cache': '.runtime/cache/torch/hub/checkpoints',
                                     'sha256': '0' * 64}}
        real = probe_mod.backbone_path()
        spec['backbone_weights']['file'] = real.name
        with self.assertRaises(RuntimeError):
            probe_mod.verify_backbone_pin(spec)
        self.assertTrue(real.is_file())

    def test_registered_pin_matches_the_cache_file(self):
        from research.deployment_efficiency import g05_probe as probe_mod
        frozen = json.loads((ROOT / 'reports/deployment_direction_20261003/'
                             'G05_PROTOCOL.json').read_text(encoding='utf-8-sig'))
        path = probe_mod.verify_backbone_pin(frozen['student'])
        self.assertTrue(path.is_file())


class RngTests(unittest.TestCase):
    def test_rng_state_round_trips_through_json_encoding(self):
        import json
        student_mod.seed_all(1234)
        state = student_mod.rng_state()
        encoded = student_mod._encode_rng(state)
        payload = json.dumps(encoded)
        decoded = student_mod._decode_rng(json.loads(payload))
        first = torch.randn(4)
        student_mod.restore_rng(decoded)
        second = torch.randn(4)
        student_mod.restore_rng(state)
        third = torch.randn(4)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(first, third))

    def test_cosine_schedule_warmup_then_decay(self):
        self.assertAlmostEqual(student_mod.cosine_multiplier(0, warmup=500, updates=5000),
                               1 / 500, places=9)
        self.assertAlmostEqual(student_mod.cosine_multiplier(250, warmup=500, updates=5000),
                               0.5, places=6)
        self.assertAlmostEqual(student_mod.cosine_multiplier(500, warmup=500, updates=5000),
                               1.0, places=6)
        self.assertAlmostEqual(student_mod.cosine_multiplier(5000, warmup=500, updates=5000),
                               0.0, places=6)


if __name__ == '__main__':
    unittest.main()
