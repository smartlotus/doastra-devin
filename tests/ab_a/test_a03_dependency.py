import hashlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/ab_a"))
import a03_baseline_cloud as cloud


class DependencyTests(unittest.TestCase):
    def test_wheel_is_fully_verified_before_cloud_install_and_import(self):
        body = b"synthetic dependency fixture"
        response = io.BytesIO(body)
        response.url = "https://files.pythonhosted.org/wheel"
        pin = dict(name="scipy-fixture.whl", bytes=len(body), sha256=hashlib.sha256(body).hexdigest(), url=response.url)
        location = Path(__file__).resolve().parents[2] / ".runtime"
        location.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=location) as directory, \
                patch.object(cloud, "urlopen", return_value=response), \
                patch.object(cloud.subprocess, "run", return_value=SimpleNamespace(stdout="SCIPY_PINNED_IMPORT_PASS\n")) as run:
            root = Path(directory)
            cloud.install_scipy(dict(scipy_wheel=pin), Path("cloud-python"), {}, root)
            self.assertEqual((root / "inputs/dependencies/scipy-fixture.whl").read_bytes(), body)
            self.assertEqual(run.call_count, 2)
            self.assertIn("--no-deps", run.call_args_list[0].args[0])
            self.assertEqual(cloud.read(root / "SCIPY_IMPORT.json")["scipy"], "1.16.3")

    def test_bad_wheel_cannot_reach_package_install(self):
        body = b"corrupt wheel fixture"
        response = io.BytesIO(body)
        response.url = "https://files.pythonhosted.org/wheel"
        pin = dict(name="scipy-fixture.whl", bytes=len(body), sha256="0"*64, url=response.url)
        location = Path(__file__).resolve().parents[2] / ".runtime"
        with tempfile.TemporaryDirectory(dir=location) as directory, \
                patch.object(cloud, "urlopen", return_value=response), patch.object(cloud.subprocess, "run") as run:
            with self.assertRaises(ValueError):
                cloud.install_scipy(dict(scipy_wheel=pin), Path("cloud-python"), {}, Path(directory))
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
