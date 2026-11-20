"""CPU fixture for the single-factor initialisation knob added for C_BASELINE_COMPETENCE_V2.

Proves three things and nothing else: the historical random path is unchanged when the field is
omitted, an unresolvable weight name is refused rather than silently ignored, and the requested
pretrained weights really arrive from the locally cached file without any download.

Runs with CUDA hidden and the offline flags set. It never touches the GPU S1 is using.
"""
from __future__ import annotations

import hashlib
import os
import sys
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parents[2] / ".runtime/torch"))

LAB = Path(__file__).resolve().parents[2] / "extensions" / "manipulation_lab"
sys.path.insert(0, str(LAB / "src"))

from manipulation_lab.learning import TrainSpec, model  # noqa: E402

WEIGHT_FILE = Path("C:/Users/28389/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth")
EXPECTED_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
PRETRAINED_BYTES = 46_830_571
#: TORCH_HOME above points inside the project, so torchvision resolves the weight here. The file
#: must already exist; this test never tolerates an implicit network fetch.
PROJECT_WEIGHT = Path(os.environ["TORCH_HOME"]) / "hub" / "checkpoints" / "resnet18-f37072fd.pth"


def spec(**overrides):
    base = dict(updates=2, batch_size=2, seed=886101, device="cpu", max_seconds=120,
                purpose="development_only", resource_scope="manipulation_lab",
                dim_model=64, encoder_layers=1, chunk_size=16, action_steps=4)
    base.update(overrides)
    return TrainSpec(**base)


class test_pretrained_backbone_knob(unittest.TestCase):
    def test_default_keeps_the_random_path(self):
        self.assertIsNone(spec().pretrained_backbone_weights)
        policy = model(spec(), image_size=64)
        self.assertIsNone(policy.config.pretrained_backbone_weights)
        self.assertTrue(policy.model.backbone.conv1.weight.requires_grad)

    def test_unknown_weight_name_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            spec(pretrained_backbone_weights="ResNet18_Weights.NOT_A_THING")
        self.assertIn("pretrained_backbone_weights", str(caught.exception))

    def test_bare_imagenet_name_is_accepted(self):
        self.assertEqual(spec(pretrained_backbone_weights="IMAGENET1K_V1")
                         .pretrained_backbone_weights, "IMAGENET1K_V1")

    def test_local_weight_file_is_the_one_admitted(self):
        self.assertTrue(WEIGHT_FILE.is_file(), f"{WEIGHT_FILE} absent; the protocol must not "
                                               "download it implicitly")
        digest = hashlib.sha256(WEIGHT_FILE.read_bytes()).hexdigest()
        self.assertEqual(digest, EXPECTED_SHA256)

    def test_weights_are_provisioned_offline_before_any_request(self):
        """Fail closed instead of tolerating a network fetch.

        The first run of this test fetched the file over the network because TORCH_HOME points
        inside the project while the pre-existing copy sat in the user cache. The fix is local
        provisioning plus this assertion, so a future run cannot repeat that silently.
        """
        self.assertTrue(PROJECT_WEIGHT.is_file(),
                        f"{PROJECT_WEIGHT} is absent; copy the verified file there. This test must "
                        "never download it")
        self.assertEqual(hashlib.sha256(PROJECT_WEIGHT.read_bytes()).hexdigest(), EXPECTED_SHA256)
        self.assertEqual(WEIGHT_FILE.stat().st_size, PRETRAINED_BYTES)

    def test_requested_pretrained_weights_are_actually_loaded(self):
        import torch
        import torchvision

        self.assertTrue(PROJECT_WEIGHT.is_file(), f"{PROJECT_WEIGHT} must exist beforehand")

        pretrained = model(spec(pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1"),
                           image_size=64)
        reference = torchvision.models.resnet18(
            weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        self.assertTrue(torch.equal(pretrained.model.backbone.conv1.weight.detach(),
                                    reference.conv1.weight.detach()),
                        "the backbone was asked to be pretrained but its first conv does not "
                        "match the torchvision weights")
        random_policy = model(spec(), image_size=64)
        self.assertFalse(torch.equal(random_policy.model.backbone.conv1.weight.detach(),
                                     reference.conv1.weight.detach()),
                         "the default path accidentally loaded pretrained weights")
        self.assertFalse(torch.equal(pretrained.model.backbone.conv1.weight.detach(),
                                      random_policy.model.backbone.conv1.weight.detach()))

    def test_the_field_is_bound_into_the_spec_digest(self):
        from dataclasses import asdict
        left = asdict(spec())
        right = asdict(spec(pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1"))
        self.assertNotEqual(left, right,
                            "an initialisation change must alter the recorded spec, otherwise the "
                            "two arms could not be told apart after the fact")


if __name__ == "__main__":
    unittest.main(verbosity=2)
