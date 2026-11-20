"""Offline stdlib fixtures only; never import Torch or invoke pip."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

SPEC = importlib.util.spec_from_file_location("hip_environment", Path(__file__).with_name("environment.py"))
env = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(env)


def state():
    result = {"platform": "linux", "python": [3, 12, 10], "hip": "7.1", "cuda": None,
            "available": True, "devices": ["fixture GPU"], "torch_version": "2.10.0+rocm7.1",
            "distributions": [{"name": name, "version": version,
                 "direct_url": json.dumps({"url": f"https://github.com/huggingface/{name}.git",
                     "vcs_info": {"commit_id": env.COMMITS[name]}}) if name in env.COMMITS else None}
                              for name, version in env.VERSIONS.items()]}
    result["active_distributions"] = {r["name"]: r for r in result["distributions"]}
    return result


def wheel(name="scipy", version="1.14.1"):
    return {"metadata": {"name": name, "version": version},
            "download_info": {"url": "https://files.pythonhosted.org/packages/test-cp312.whl",
                              "archive_info": {"hashes": {"sha256": "a" * 64}}}}


class EnvironmentTests(unittest.TestCase):
    def test_default_system_inheritance_disabled_before_probe(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(env, 'snapshot') as probe:
            with self.assertRaisesRegex(ValueError, 'inheritance disabled'):
                env.prepare(Path(tmp)/'new', tmp)
            probe.assert_not_called()
    def test_native_pins_match_original_metadata_and_refuse_drift(self):
        project = Path(__file__).resolve().parents[2]
        old = env.read(project/'reports/consumer_compat_review_20261022/pi0_005_clean/metadata/OLD_NATIVE_ENVIRONMENT.json')
        self.assertEqual(env.NATIVE_VERSIONS,{env.canonical(k):v for k,v in old['versions'].items()})
        for name,version in env.NATIVE_VERSIONS.items():
            item=state(); item['active_distributions'][name]['version']='999.0'
            with self.subTest(name=name), self.assertRaises(ValueError):
                env.audit_report({'install':[]},item)
            with self.subTest(name=name), self.assertRaises(ValueError):
                env.audit_report({'install':[wheel(name,'999.0')]},state())

    def test_probe_syntax_without_gpu_import(self):
        compile(env.PROBE, "hip_probe", "exec")

    def test_hip_required(self):
        for key, value in [("hip", None), ("cuda", "12"), ("available", False), ("devices", []), ("platform", "win32"), ("python", [3, 13, 0])]:
            item = state(); item[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                env.validate_host(item)

    def test_measured_hip_versions_allowed_for_diagnosis(self):
        for version in ["2.10.0+rocm7.1", "2.12.0+git123"]:
            item = state(); item["torch_version"] = version
            env.validate_host(item)

    def test_all_gpu_replacements_rejected(self):
        for name in ["torch", "TorchVision", "torchaudio", "nvidia_cublas_cu12", "triton", "pytorch-triton-rocm", "cuda-bindings"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                env.audit_report({"install": [wheel(name)]}, state())

    def test_hash_and_wheel_required(self):
        for url in ["http://files.pythonhosted.org/a.whl", "https://elsewhere.test/a.whl", "https://files.pythonhosted.org/a.tar.gz", "https://files.pythonhosted.org/a-cp313.whl"]:
            row = wheel(); row["download_info"]["url"] = url
            with self.subTest(url=url), self.assertRaises(ValueError):
                env.audit_report({"install": [row]}, state())
        row = wheel(); row["download_info"]["archive_info"] = {}
        with self.assertRaises(ValueError):
            env.audit_report({"install": [row]}, state())

    def test_exact_vcs_and_wheel_accepted(self):
        rows = [wheel()]
        for name, commit in env.COMMITS.items():
            rows.append({"metadata": {"name": name, "version": env.VERSIONS[name]},
                         "download_info": {"url": f"https://github.com/huggingface/{name}.git",
                                           "vcs_info": {"vcs": "git", "commit_id": commit}}})
        result = env.audit_report({"install": rows}, state())
        self.assertEqual(3, len(result))
        self.assertIn("#sha256=" + "a" * 64, result[0])
        rows[-1]["download_info"]["vcs_info"]["commit_id"] = "b" * 40
        with self.assertRaises(ValueError):
            env.audit_report({"install": rows}, state())

    def test_missing_or_fake_installed_identity(self):
        item = state(); item["distributions"][0]["direct_url"] = None
        with self.assertRaises(ValueError):
            env.audit_report({"install": []}, item)

    def test_inherited_stale_overlay_uses_active_identity(self):
        item = state()
        stale = {"name": "transformers", "version": "4.49.0", "direct_url": None}
        item["distributions"].insert(0, stale)
        self.assertEqual([], env.audit_report({"install": []}, item))
        item["active_distributions"]["transformers"] = stale
        with self.assertRaises(ValueError):
            env.audit_report({"install": []}, item)

    def test_overlay_version_and_duplicate_rejected(self):
        for rows in [[wheel(version="1.15.0")], [wheel(), wheel()]]:
            with self.assertRaises(ValueError):
                env.audit_report({"install": rows}, state())

    def test_plan_binds_state_report_hash_and_expiry(self):
        prepared = {"state": state()}; report = {"install": [wheel()]}
        plan = {"prepared": env.digest(prepared), "report": env.digest(report),
                "requirements": env.audit_report(report, state()), "created": 1000, "expires": 1900}
        env.validate_plan(plan, env.digest(plan), prepared, report, 1001)
        for now in [999, 1900, 2000]:
            with self.assertRaises(ValueError):
                env.validate_plan(plan, env.digest(plan), prepared, report, now)
        with self.assertRaises(ValueError):
            env.validate_plan(plan, "0" * 64, prepared, report, 1001)
        altered = copy.deepcopy(prepared); altered["state"]["torch_version"] = "2.9.0"
        with self.assertRaises(ValueError):
            env.validate_plan(plan, env.digest(plan), altered, report, 1001)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "receipt.json"
            env.write(path, {"a": 1})
            with self.assertRaises(FileExistsError):
                env.write(path, {"a": 2})
            self.assertEqual({"a": 1}, env.read(path))
            with self.assertRaises(FileExistsError), patch.object(env, "snapshot") as probe:
                env.prepare(temp, temp)
            probe.assert_not_called()

    def test_torch212_refuses_before_pip(self):
        with tempfile.TemporaryDirectory() as temp:
            prepared = {"state": state()}; prepared["state"]["torch_version"] = "2.12.0+rocm"
            with patch.object(env, "current", return_value=prepared), patch.object(env, "run") as run:
                with self.assertRaisesRegex(ValueError, "Frozen LeRobot"):
                    env.dry_run(temp)
                run.assert_not_called()
            self.assertEqual("REFUSED_BEFORE_NETWORK", env.read(Path(temp) / "resolution/conflict.json")["resolution"])

    def test_torch220_refuses_before_pip(self):
        with tempfile.TemporaryDirectory() as temp:
            prepared = {"state": state()}; prepared["state"]["torch_version"] = "2.2.0+rocm"
            with patch.object(env, "current", return_value=prepared), patch.object(env, "run") as run:
                with self.assertRaisesRegex(ValueError, "Frozen LeRobot"):
                    env.dry_run(temp)
                run.assert_not_called()

    def test_subprocess_timeout_propagates(self):
        process = MagicMock(pid=12345)
        process.communicate.side_effect = [subprocess.TimeoutExpired("fixture", 7), ("", "")]
        with patch.object(env.subprocess, "Popen", return_value=process) as call, patch.object(env.sys, "platform", "linux"), patch.object(env.os, "killpg", create=True) as kill, patch.object(env.signal, "SIGKILL", 9, create=True):
            with self.assertRaises(subprocess.TimeoutExpired):
                env.run(["fixture"], timeout=7)
            self.assertTrue(call.call_args.kwargs["start_new_session"])
            self.assertEqual(7, process.communicate.call_args_list[0].kwargs["timeout"])
            self.assertEqual(10, process.communicate.call_args_list[1].kwargs["timeout"])
            kill.assert_called_once_with(12345, env.signal.SIGKILL)
            process.kill.assert_not_called()

    def test_real_lock_inputs_offline(self):
        project = Path(__file__).resolve().parents[2]
        self.assertEqual({"source_lock", "overlay", "tool"}, set(env.inputs(project)))

    def test_existing_stack_refuses_system_inheritance_or_external_torch(self):
        with tempfile.TemporaryDirectory() as temp:
            prefix = Path(temp)/'venv'
            item = {'prefix': str(prefix), 'base_prefix': str(Path(temp)/'base'),
                    'torch_file': str(prefix/'lib/torch/__init__.py')}
            env.validate_existing_venv(item, 'include-system-site-packages = false\n')
            with self.assertRaises(ValueError):
                env.validate_existing_venv(item, 'include-system-site-packages = true\n')
            item['torch_file'] = str(Path(temp)/'system/torch.py')
            with self.assertRaises(ValueError):
                env.validate_existing_venv(item, 'include-system-site-packages = false\n')

    def test_existing_stack_adopted_without_nested_venv(self):
        with tempfile.TemporaryDirectory() as temp:
            prefix = Path(temp)/'venv'; prefix.mkdir()
            (prefix/'pyvenv.cfg').write_text('include-system-site-packages = false\n')
            item = {'prefix': str(prefix), 'base_prefix': str(Path(temp)/'base'),
                    'torch_file': str(prefix/'lib/torch/__init__.py')}
            root = Path(temp)/'preparation'
            with patch.object(env, 'inputs', return_value={}), patch.object(env, 'snapshot', return_value=item), patch.object(env, 'space'), patch.object(env, 'run') as run:
                env.prepare(root, temp, existing_venv=True)
                run.assert_not_called()
            receipt = env.read(root/'prepared.json')
            self.assertEqual('EXISTING_ISOLATED_HIP_STACK', receipt['mode'])
            self.assertEqual(env.sys.executable, receipt['python'])
            self.assertFalse((root/'venv').exists())


if __name__ == "__main__":
    unittest.main()
