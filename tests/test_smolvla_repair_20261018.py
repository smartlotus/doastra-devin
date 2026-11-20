"""Regression tests for concrete historical initialization/interface defects."""
import unittest
from research.smolvla_repair_20261018 import core as c
c.offline_environment()
import torch


class SmolVLARepairTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def batch(self):
        return {**{k: torch.zeros(1, 3, 224, 224) for k in c.IMAGE_KEYS},
                'observation.state': torch.zeros(1, 5), 'task': ['pushT']}

    def test_task_alias_empty_and_missing_resolve_before_tokens(self):
        for task in (['pushT'], [''], [None], [c.TASK], c.TASK + '\n'):
            b = self.batch(); b['task'] = task
            self.assertEqual(c.canonical_batch(b)['task'], [c.TASK])
        b = self.batch(); del b['task']
        self.assertEqual(c.canonical_batch(b)['task'], [c.TASK])

    def test_reject_foreign_task_stale_tokens_and_bad_images(self):
        b = self.batch(); b['task'] = ['pick up cup']
        with self.assertRaises(ValueError): c.canonical_batch(b)
        b = self.batch(); b['observation.language.tokens'] = torch.ones(1, 2)
        with self.assertRaises(ValueError): c.canonical_batch(b)
        b = self.batch(); b[c.IMAGE_KEYS[0]] = torch.full((1, 3, 224, 224), 255.)
        with self.assertRaises(ValueError): c.canonical_batch(b)

    def test_native_tokens_training_inference_and_historical_mismatch(self):
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.utils import build_inference_frame
        meta = c.metadata(); cfg = c.repaired_config()
        pre, _ = make_pre_post_processors(cfg, dataset_stats=meta.stats)
        import numpy as np
        obs = {k: np.zeros((224, 224, 3), np.uint8) for k in ('cam_top', 'cam_side')}
        obs.update({n: 0. for n in c.JOINTS})
        train = pre(c.canonical_batch(self.batch()))
        infer = c.inference_batch(obs, pre, meta.features)
        historical_train = pre(self.batch())
        historical_infer = pre(build_inference_frame(obs, torch.device('cpu'), meta.features))
        for k in ('observation.language.tokens', 'observation.language.attention_mask'):
            self.assertTrue(torch.equal(train[k], infer[k]))
        self.assertFalse(torch.equal(historical_train['observation.language.tokens'], historical_infer['observation.language.tokens']))
        # Changing task after preprocessing cannot repair existing token tensors.
        old_tokens = historical_infer['observation.language.tokens'].clone()
        historical_infer['task'] = [c.TASK]
        self.assertTrue(torch.equal(old_tokens, historical_infer['observation.language.tokens']))
        self.assertFalse(torch.equal(train['observation.language.tokens'], old_tokens))

    def test_other_policy_preprocessing_preserves_historical_frames(self):
        from lerobot.policies.utils import build_inference_frame
        import numpy as np
        obs = {k: np.zeros((224, 224, 3), np.uint8) for k in ('cam_top', 'cam_side')}
        obs.update({n: 0. for n in c.JOINTS})
        features = c.metadata().features
        for ptype in ('act', 'diffusion'):
            expected = build_inference_frame(obs, torch.device('cpu'), features)
            actual = c.inference_batch(obs, lambda x: x, features, ptype)
            self.assertEqual(actual['task'], expected['task'])
            for k in expected:
                if torch.is_tensor(expected[k]): self.assertTrue(torch.equal(actual[k], expected[k]))

    def test_task_width_and_episode_mask_loss_regression(self):
        losses = torch.full((1, 3, 32), 100., requires_grad=True)
        with torch.no_grad(): losses[0, :2, :2] = 2.
        is_pad = torch.tensor([[False, False, True]])
        fixed = c.masked_task_loss(losses, 2, is_pad).mean()
        self.assertEqual(fixed.item(), 2.)
        self.assertNotEqual(losses.mean().item(), fixed.item())
        fixed.backward()
        self.assertEqual(losses.grad[..., 2:].count_nonzero().item(), 0)
        self.assertEqual(losses.grad[:, 2].count_nonzero().item(), 0)
        self.assertEqual(losses.grad[:, :2, :2].count_nonzero().item(), 4)
        with self.assertRaises(ValueError): c.masked_task_loss(losses, 2, torch.ones(1, 3, dtype=torch.bool))

    def test_policy_forward_uses_correct_loss_with_native_padding_helpers(self):
        from types import SimpleNamespace
        cls = c.policy_class()
        policy = object.__new__(cls)
        torch.nn.Module.__init__(policy)
        policy.config = c.repaired_config()
        losses = torch.full((1, 16, 32), 50.)
        losses[:, :2, :2] = 3.
        observed = []
        def model_forward(images, masks, tokens, lang_masks, state, action, noise, time):
            observed.append((list(state.shape), list(action.shape)))
            return losses
        policy.model = SimpleNamespace(forward=model_forward)
        batch = self.batch()
        batch.update(action=torch.zeros(1, 16, 2), action_is_pad=torch.tensor([[False, False] + [True] * 14]),
                     **{'observation.language.tokens': torch.ones(1, 3, dtype=torch.long),
                        'observation.language.attention_mask': torch.ones(1, 3, dtype=torch.bool)})
        loss, _ = policy.forward(batch)
        self.assertEqual(loss.item(), 3.)
        self.assertEqual(observed, [([1, 32], [1, 16, 32])])

    def test_trainer_port_matches_source_and_uses_verified_loader(self):
        from research.smolvla_repair_20261018.port_legacy_entry import render
        path = c.ROOT / 'research/smolvla_repair_20261018/smolvla_train_clean.py'
        source = path.read_text(encoding='utf8')
        self.assertEqual(source, render())
        self.assertIn('repair.load_pretrained(str(device))', source)
        self.assertNotIn('policy = make_policy(cfg, ds_meta=ds_meta)', source)
        compile(source, str(path), 'exec')

    def test_training_cannot_start_under_repair_contract(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        args = SimpleNamespace(contract=c.ROOT / 'plans/20261018_smolvla_repair/CONTRACT.json')
        with patch.object(c, 'require_qualification', return_value={}):
            with self.assertRaisesRegex(ValueError, 'separately authorized'): c.validate_training_contract(args)

    def test_preflight_fails_on_every_missing_false_unknown_gate(self):
        checks = dict.fromkeys(('pretrained_values', 'freeze', 'language', 'vision', 'state', 'action', 'loss', 'input_identity'), True)
        self.assertTrue(c.preflight_decision(checks))
        for key in checks:
            for invalid in (False, None, 'PASS'):
                changed = dict(checks); changed[key] = invalid
                self.assertFalse(c.preflight_decision(changed))
            changed = dict(checks); del changed[key]
            self.assertFalse(c.preflight_decision(changed))

    def test_strict_initialization_has_no_silent_fallback(self):
        from unittest.mock import patch, MagicMock
        fake = MagicMock()
        fake.from_pretrained.side_effect = RuntimeError('missing expert tensor')
        with patch.object(c, 'policy_class', return_value=fake), patch.object(c, 'repaired_config', return_value=object()):
            with self.assertRaisesRegex(RuntimeError, 'missing expert tensor'): c.load_pretrained()
        self.assertTrue(fake.from_pretrained.call_args.kwargs['strict'])

    def test_output_scope(self):
        with self.assertRaises(ValueError): c.local_output(c.SOURCE / 'work/outputs/repair')
        self.assertEqual(c.local_output(c.REPORT), c.REPORT)

    def test_real_inference_entry_injects_task_and_unnormalizes_once(self):
        from research.smolvla_repair_20261018.eval_policies import select_physical_action
        from lerobot.policies.factory import make_pre_post_processors
        from types import SimpleNamespace
        import numpy as np
        cfg = c.repaired_config(); meta = c.metadata()
        pre, post = make_pre_post_processors(cfg, dataset_stats=meta.stats)
        expected = torch.tensor([[.25, -.02]])
        batch = self.batch(); batch['action'] = expected.unsqueeze(1)
        normalized = pre(c.canonical_batch(batch))['action'][:, 0]
        reference_tokens = pre(c.canonical_batch(self.batch()))['observation.language.tokens']
        seen = []
        def select(inputs):
            self.assertTrue(torch.equal(inputs['observation.language.tokens'], reference_tokens))
            seen.append(True)
            return normalized
        policy = SimpleNamespace(config=cfg, select_action=select)
        obs = {k: np.zeros((224, 224, 3), np.uint8) for k in ('cam_top', 'cam_side')}
        obs.update({n: 0. for n in c.JOINTS})
        action = select_physical_action(obs, policy, pre, post, meta.features)
        np.testing.assert_allclose(action, expected[0].numpy(), atol=1e-7)
        self.assertEqual(len(seen), 1)


if __name__ == '__main__':
    unittest.main()
