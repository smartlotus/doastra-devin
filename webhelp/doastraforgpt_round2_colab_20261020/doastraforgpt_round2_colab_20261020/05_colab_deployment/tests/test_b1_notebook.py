"""Exercise the actual Notebook's staging and prepare path using the frozen data archive."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import zipfile
import pytest

BASE = Path(__file__).resolve().parents[1]


def code_cells():
    notebook = json.loads((BASE/"COLAB_B1_QUALIFICATION.ipynb").read_text(encoding="utf8"))
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


def test_actual_archive_prepare_and_repeated_staging_never_launch_work(tmp_path):
    cells = code_cells()
    for i, cell in enumerate(cells):
        ast.parse(cell, filename=f"b1_cell_{i}")
    assert 'ACTION = "prepare"' in cells[0] and "ENABLE_WORK = False" in cells[0]
    # This test runs the actual staging/prepare/dispatch cells. It doesn't replace
    # source loaders or model methods, and deliberately has no CUDA qualification.
    local = tmp_path/"local"
    drive = tmp_path/"drive"
    (drive/"uploads").mkdir(parents=True)
    original = BASE/"exports/b1_base30_qualification_v2.tar"
    os.link(original, drive/"uploads"/original.name)
    namespace = dict(Path=Path, os=os, sys=sys, json=json, subprocess=subprocess,
                     time=time, uuid=uuid, zipfile=zipfile, LOCAL=local, DRIVE=drive,
                     PYTHON=Path(sys.executable), ACTION="prepare", ENABLE_WORK=False)
    exec(cells[2], namespace)
    staged = namespace["ROOT"]
    before = (staged/"manifest.json").read_bytes()
    exec(cells[2], namespace)  # Existing valid directory must be reused.
    assert (staged/"manifest.json").read_bytes() == before
    exec(cells[3], namespace)
    exec(cells[4], namespace)
    exec(cells[5], namespace)
    assert not namespace["RUN"].exists()
    assert not (drive/"b1_qualification_logs").exists()
    assert not (local/"b1_diagnostics").exists()
    # Reusing a corrupt directory must reject it, rather than reinstall or overwrite.
    target = staged/"cubeplace_unit/worker.py"
    target.write_bytes(target.read_bytes()+b"\n# intentional fixture corruption\n")
    with pytest.raises(ValueError, match="changed asset"):
        exec(cells[2], namespace)


def test_disabled_and_closed_qualification_cannot_launch_process(tmp_path, monkeypatch):
    cells = code_cells()
    run = tmp_path/"run"
    run.mkdir()
    def forbidden(*a, **kw):
        raise AssertionError("Must not create a process")
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    namespace = dict(Path=Path, os=os, json=json, subprocess=subprocess,
                     ACTION="qualify-start", ENABLE_WORK=False, RUN=run)
    exec(cells[4], namespace)
    namespace["ENABLE_WORK"] = True
    for marker, message in (("OWNER.json", "运行所有者"), ("TERMINAL.json", "封口")):
        path = run/marker
        path.write_text("{}")
        with pytest.raises(RuntimeError, match=message):
            exec(cells[4], namespace)
        path.unlink()
