"""Regression for setuptools wheels containing vendored dist-info metadata."""
import importlib.util
from pathlib import Path
import zipfile
import pytest
from portable_unit import manifest as m
from portable_unit.environment_setup import freeze_wheels

BASE = Path(__file__).resolve().parents[1]


def freezer(kind):
    if kind == "package":
        return freeze_wheels
    spec = importlib.util.spec_from_file_location("recovery_v2_freezer", BASE/"COLAB_ENV_RESUME_V2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.freeze_wheels


@pytest.mark.parametrize("kind", ["package", "recovery_v2"])
def test_vendored_metadata_cannot_become_a_locked_distribution(tmp_path, kind):
    wheels = tmp_path/"wheels"
    wheels.mkdir()
    wheel = wheels/"setuptools-80.10.2-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        # The real failing wheel has one top-level and twelve vendored records.
        for i in range(12):
            z.writestr(f"setuptools/_vendor/vendor{i}-1.0.dist-info/METADATA",
                       f"Name: vendor{i}\nVersion: 1.0\n")
        z.writestr("setuptools-80.10.2.dist-info/METADATA",
                   "Metadata-Version: 2.1\nName: setuptools\nVersion: 80.10.2\n")
    result = freezer(kind)(wheels, tmp_path)
    assert result["versions"] == {"setuptools": {"version": "80.10.2", "sha256": m.sha(wheel)}}
    assert (tmp_path/"linux_requirements.lock").read_text() == (
        "setuptools==80.10.2 --hash=sha256:"+m.sha(wheel)+"\n")
    assert m.verify(tmp_path)["contract_id"] == result["contract_id"]


@pytest.mark.parametrize("kind", ["package", "recovery_v2"])
@pytest.mark.parametrize("top_level_count", [0, 2])
def test_missing_or_ambiguous_root_metadata_is_still_rejected(tmp_path, kind, top_level_count):
    wheels = tmp_path/"wheels"
    wheels.mkdir()
    with zipfile.ZipFile(wheels/"broken.whl", "w") as z:
        z.writestr("pkg/_vendor/child.dist-info/METADATA", "Name: child\nVersion: 1\n")
        for i in range(top_level_count):
            z.writestr(f"root{i}.dist-info/METADATA", f"Name: root{i}\nVersion: 1\n")
    with pytest.raises(ValueError):
        freezer(kind)(wheels, tmp_path)
    assert not (tmp_path/"manifest.json").exists()
