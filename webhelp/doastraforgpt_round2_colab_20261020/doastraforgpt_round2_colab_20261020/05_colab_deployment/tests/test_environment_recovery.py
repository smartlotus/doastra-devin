"""Recovery orchestration fixtures: no network installation, ACT or GPU work."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import subprocess
import zipfile
import pytest
from portable_unit import manifest as m
from portable_unit import environment_setup as env

BASE=Path(__file__).resolve().parents[1]


def fixture(tmp_path,monkeypatch,fail_install=False):
    spec=importlib.util.spec_from_file_location("colab_resume_fixture",BASE/"COLAB_ENV_RESUME_V2.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    work=tmp_path/"work";payload=tmp_path/"payload";drive=tmp_path/"drive/environment"
    (work/"frozen/wheels").mkdir(parents=True);(work/"venv/bin").mkdir(parents=True)
    (work/"venv/bin/python").write_text("not executed")
    (work/"logs").mkdir();(work/"logs/build_wheels.log").write_text("Successfully built evdev")
    payload.mkdir();(payload/"source.txt").write_text("fixture")
    p=dict(schema=m.SCHEMA,status="FIXTURE_ONLY",assets=[dict(relative_path="source.txt",size_bytes=7,sha256=m.sha(payload/"source.txt"))])
    p["contract_id"]=m.digest(p);m.atomic(payload/"manifest.json",p)
    wheel=work/"frozen/wheels/demo-1.2.3-py3-none-any.whl"
    with zipfile.ZipFile(wheel,"w") as z:z.writestr("demo-1.2.3.dist-info/METADATA","Metadata-Version: 2.1\nName: demo\nVersion: 1.2.3\n")
    frozen=env.freeze_wheels(work/"frozen/wheels",work/"frozen")
    drive.parent.mkdir(parents=True)
    module.WORK=work;module.PAYLOAD=payload;module.DRIVE=drive
    import psutil
    monkeypatch.setattr(psutil,"process_iter",lambda *a,**kw:[])
    monkeypatch.setattr(module.os.path,"ismount",lambda path:True)
    real_run=subprocess.run
    monkeypatch.setattr(module.subprocess,"run",lambda *a,**kw:SimpleNamespace(returncode=0))
    calls=[]
    def execute(args,log,**kw):
        calls.append([str(a) for a in args]);log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
        if "-c" in args:
            real_run(args,capture_output=True,text=True,check=True,timeout=30)
            log.write_text("Archive fixture completed")
        else:
            log.write_text("SIMULATED_INSTALL_FAILURE" if fail_install else "OFFLINE_INSTALL_FIXTURE")
            if fail_install:raise RuntimeError("simulated install error")
    def inspect(py,payload,out,gpu):
        assert gpu is True
        result=dict(status="SYNTHETIC_IMPORT_FIXTURE_NOT_GPU_VALIDATION",optimizer_updates=0)
        m.atomic(Path(out)/"ENVIRONMENT_RESULT.json",result)
        return result
    monkeypatch.setattr(env,"execute",execute)
    monkeypatch.setattr(env,"inspect_installed",inspect)
    return module,calls,work,drive,frozen


def test_reuses_wheels_and_preserves_existing_partial_archive(tmp_path,monkeypatch):
    module,calls,work,drive,frozen=fixture(tmp_path,monkeypatch)
    drive.mkdir()
    partial=drive/("linux_cp313_"+frozen["contract_id"][:16]+".tar")
    partial.write_bytes(b"uncommitted partial")
    module.main()
    assert partial.read_bytes()==b"uncommitted partial"
    report=m.read(work/"ENVIRONMENT_RESULT.json")
    assert report["reused_existing_wheels"] and report["optimizer_updates"]==0
    assert report["drive_environment_backup"]=="COMMITTED_READ_BACK"
    saved=report["saved_environment"]
    assert m.sha(Path(saved["archive"]))==saved["sha256"]
    assert all("--no-index" in args or "check" in args or "-c" in args for args in calls)
    assert not any("wheel" in args for args in calls)


def test_failure_packages_logs_and_preserves_wheels(tmp_path,monkeypatch):
    module,calls,work,drive,frozen=fixture(tmp_path,monkeypatch,True)
    before={p.name:m.sha(p) for p in (work/"frozen/wheels").glob("*")}
    with pytest.raises(RuntimeError,match="simulated"):module.main()
    archive=next(work.glob("recovery_*/ENV_RECOVERY_DIAGNOSTICS.zip"))
    with zipfile.ZipFile(archive) as z:
        assert "install.log" in z.namelist()
        assert b"SIMULATED_INSTALL_FAILURE" in z.read("install.log")
        assert "original_build_wheels.log" in z.namelist()
        failure=m.read(next(work.glob("recovery_*/RECOVERY_FAILURE.json")))
        assert "simulated install error" in failure["traceback"]
        assert "RECOVERY_FAILURE.json" in z.namelist()
    assert before=={p.name:m.sha(p) for p in (work/"frozen/wheels").glob("*")}


def test_active_environment_process_blocks_duplicate_work(tmp_path,monkeypatch):
    module,calls,work,drive,frozen=fixture(tmp_path,monkeypatch)
    import psutil,os
    proc=SimpleNamespace(pid=os.getpid()+100,info=dict(cmdline=["python","-m","pip","--find-links",str(work/"frozen/wheels")]))
    monkeypatch.setattr(psutil,"process_iter",lambda *a,**kw:[proc])
    with pytest.raises(RuntimeError,match="active"):module.main()
    assert not calls and not list(work.glob("recovery_*"))


def test_missing_wheelhouse_never_resolves_or_downloads(tmp_path):
    spec=importlib.util.spec_from_file_location("resume_missing_fixture",BASE/"COLAB_ENV_RESUME_V2.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.WORK=tmp_path/"not_created"
    with pytest.raises(FileNotFoundError):module.main()
    assert not module.WORK.exists()

