"""Config-only camera regression: no full model loading or training."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from research.smolvla_repair_20261018 import core as c
c.offline_environment()


class CameraConfigTests(unittest.TestCase):
    def setUp(self):
        self.meta = c.metadata()

    def test_both_camera_construction_and_raw_metadata_unchanged(self):
        raw = copy.deepcopy(self.meta.features)
        before = c.file_sha(c.DATA / 'meta/info.json')
        features = c.policy_features(raw)
        self.assertEqual(raw, self.meta.features)
        for key in c.IMAGE_KEYS:
            self.assertEqual(raw[key]['shape'], (224, 224, 3))
            self.assertEqual(raw[key]['names'], ['channels', 'height', 'width'])
            self.assertEqual(features[key].shape, (3, 224, 224))
        self.assertEqual(c.file_sha(c.DATA / 'meta/info.json'), before)

    def test_standard_hwc_names_use_same_native_mapping(self):
        raw = copy.deepcopy(self.meta.features)
        for key in c.IMAGE_KEYS: raw[key]['names'] = ['height', 'width', 'channels']
        features = c.policy_features(raw)
        for key in c.IMAGE_KEYS: self.assertEqual(features[key].shape, (3, 224, 224))

    def test_independent_constructor_save_native_reload_both_cameras(self):
        from lerobot.configs.policies import PreTrainedConfig
        config = c.repaired_config()
        runtime = c.ROOT / '.runtime/smolvla_c_stage_tests'
        runtime.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=runtime) as directory:
            config.save_pretrained(directory)
            saved = json.loads((Path(directory) / 'config.json').read_text(encoding='utf8'))
            loaded = PreTrainedConfig.from_pretrained(directory, local_files_only=True)
            c.validate_policy_features(loaded)
            for key in c.IMAGE_KEYS:
                self.assertEqual(config.image_features[key].shape, (3, 224, 224))
                self.assertEqual(saved['input_features'][key]['shape'], [3, 224, 224])
                self.assertEqual(loaded.image_features[key].shape, (3, 224, 224))
            self.assertEqual(config.input_features, loaded.input_features)
            self.assertEqual(config.output_features, loaded.output_features)

    def test_old_checkpoint_config_is_rejected_without_overwriting_it(self):
        from lerobot.configs.policies import PreTrainedConfig
        source = c.ROOT / 'runs/smolvla_training_smoke_20261018_v2/checkpoints/final_model'
        before = c.file_sha(source / 'config.json')
        old = PreTrainedConfig.from_pretrained(str(source), local_files_only=True)
        with self.assertRaisesRegex(ValueError, 'must be CHW'): c.validate_policy_features(old)
        self.assertEqual(c.file_sha(source / 'config.json'), before)

    def test_each_missing_or_non_rgb_camera_fails(self):
        for key in c.IMAGE_KEYS:
            raw = copy.deepcopy(self.meta.features)
            raw[key]['shape'] = (224, 224, 4)
            with self.assertRaises(ValueError): c.policy_features(raw)
            raw = copy.deepcopy(self.meta.features)
            del raw[key]
            with self.assertRaises(KeyError): c.policy_features(raw)


if __name__ == '__main__': unittest.main()
