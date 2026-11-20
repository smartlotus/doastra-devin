"""Fail-closed dedicated-GPU guard: CUDA work must resolve to the NVIDIA discrete GPU."""
import unittest
from unittest.mock import patch

import torch

from manipulation_lab.runtime import Blocked, device_identity, require_dedicated_gpu


class DeviceIdentityTests(unittest.TestCase):
    def test_identity_lists_the_discrete_gpu(self):
        identity = device_identity()
        self.assertIn("nvidia_smi_gpus", identity)
        self.assertTrue(any("nvidia" in entry.lower() for entry in identity["nvidia_smi_gpus"]))
        self.assertTrue(identity["torch_cuda_available"])

    def test_cuda_request_resolves_to_the_nvidia_device(self):
        record = require_dedicated_gpu("cuda")
        self.assertEqual(record["device"], "cuda")
        self.assertIn("nvidia", record["torch_device_name"].lower())
        self.assertTrue(any(record["torch_device_name"].lower() in entry.lower()
                            for entry in record["nvidia_smi_gpus"]))

    def test_cpu_request_reports_no_cuda_use(self):
        record = require_dedicated_gpu("cpu")
        self.assertEqual(record["device"], "cpu")
        self.assertFalse(record["torch_cuda_used"])


class RefusalTests(unittest.TestCase):
    def test_unavailable_cuda_is_refused_instead_of_falling_back(self):
        with patch("torch.cuda.is_available", return_value=False), \
                patch("manipulation_lab.runtime.device_identity",
                      return_value={"nvidia_smi_gpus": ["NVIDIA GeForce RTX 5060 Laptop GPU, 592.82"]}):
            with self.assertRaisesRegex(Blocked, "no CUDA device"):
                require_dedicated_gpu("cuda")

    def test_non_nvidia_device_is_refused(self):
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.get_device_name", return_value="Intel(R) UHD Graphics 770"):
            with self.assertRaisesRegex(Blocked, "non-NVIDIA compute device"):
                require_dedicated_gpu("cuda")

    def test_device_absent_from_nvidia_smi_is_refused(self):
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.get_device_name", return_value="NVIDIA GeForce RTX 5090"), \
                patch("manipulation_lab.runtime.device_identity",
                      return_value={"nvidia_smi_gpus": ["NVIDIA GeForce RTX 5060 Laptop GPU, 592.82"]}):
            with self.assertRaisesRegex(Blocked, "not listed by nvidia-smi"):
                require_dedicated_gpu("cuda")


class RunIdentityTests(unittest.TestCase):
    def test_training_identity_records_the_device(self):
        import tempfile
        from pathlib import Path

        from manipulation_lab.dataset import verify_dataset
        from manipulation_lab.learning import TrainSpec, train
        from manipulation_lab.storage import ROOT, inside, read_json

        dataset = ROOT / "datasets/learning_dev16_v1"
        base = ROOT / ".runtime/training"
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as temporary:
            run = inside(temporary) / "gpu_identity"
            spec = TrainSpec(updates=1, batch_size=1, chunk_size=4, action_steps=1, dim_model=64,
                             encoder_layers=1, checkpoint_every=1, max_seconds=600, device="cpu")
            with patch("manipulation_lab.learning.preflight", return_value={}), \
                    patch("manipulation_lab.learning.should_stop", return_value=False):
                train(run, dataset, spec)
            manifest = read_json(run / "manifest.json")
            self.assertEqual(manifest["identity"]["gpu"]["device"], "cpu")
            self.assertFalse(manifest["identity"]["gpu"]["torch_cuda_used"])
            report = read_json(run / "TRAINING_REPORT.json")
            self.assertTrue(report["complete"])
            self.assertEqual(verify_dataset(dataset)["purpose"], "development_only")
