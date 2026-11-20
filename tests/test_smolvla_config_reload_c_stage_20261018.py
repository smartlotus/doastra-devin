"""Exercise the actual inference loader's config admission, without model loading."""
import unittest
from unittest.mock import MagicMock, patch
from research.smolvla_repair_20261018 import core as c
c.offline_environment()


class ActualReloadConfigTests(unittest.TestCase):
    def test_old_hwc_checkpoint_rejected_before_policy_instantiation(self):
        from research.smolvla_repair_20261018.eval_policies import load_policy
        source = c.ROOT / 'runs/smolvla_training_smoke_20261018_v2/checkpoints/final_model'
        before = c.file_sha(source / 'config.json')
        with patch.object(c, 'policy_class') as make_class:
            with self.assertRaisesRegex(ValueError, 'must be CHW'):
                load_policy(source)
            make_class.assert_not_called()
        self.assertEqual(c.file_sha(source / 'config.json'), before)

    def test_native_chw_reload_config_reaches_strict_loading_without_alteration(self):
        from research.smolvla_repair_20261018.eval_policies import load_policy
        source = c.ROOT / 'reports/smolvla_c_stage_20261018/trained_config_chw_v1'
        fake_class = MagicMock()
        pre, post = object(), object()
        with patch.object(c, 'policy_class', return_value=fake_class), \
             patch('lerobot.policies.factory.make_pre_post_processors', return_value=(pre, post)) as factory:
            policy, actual_pre, actual_post = load_policy(source)
        kwargs = fake_class.from_pretrained.call_args.kwargs
        self.assertTrue(kwargs['strict'])
        self.assertTrue(kwargs['local_files_only'])
        for key in c.IMAGE_KEYS:
            self.assertEqual(kwargs['config'].image_features[key].shape, (3, 224, 224))
        self.assertEqual(kwargs['config'].device, 'cpu')
        self.assertIs(policy, fake_class.from_pretrained.return_value)
        self.assertIs(actual_pre, pre)
        self.assertIs(actual_post, post)
        self.assertEqual(factory.call_args.kwargs['pretrained_path'], str(source))


if __name__ == '__main__': unittest.main()
