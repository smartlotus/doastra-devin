"""Resume the already downloaded Colab wheelhouse. No dependency resolution or training."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import uuid
import zipfile

PAYLOAD=Path("/content/doastra_round2/env_payload_68b79db1c8a32045")
WORK=Path("/content/doastra_round2/env_attempt_01")
DRIVE=Path("/content/drive/MyDrive/doastra_round2/environment")


def freeze_wheels(wheels, root):
    # setuptools vendors multiple nested dist-info directories. Only the root
    # distribution metadata describes the wheel being installed.
    import email
    from portable_unit.manifest import sha,digest,atomic
    entries=[];distributions={}
    for p in sorted(wheels.glob("*.whl")):
        with zipfile.ZipFile(p) as z:
            names=[n for n in z.namelist() if n.endswith(".dist-info/METADATA") and len(n.split("/"))==2]
            if len(names)!=1:raise ValueError("Expected one TOP-LEVEL wheel metadata file: "+p.name)
            meta=email.message_from_bytes(z.read(names[0]))
            if not meta.get("Name") or not meta.get("Version"):raise ValueError("Incomplete wheel metadata: "+p.name)
            name=meta["Name"].lower().replace("_","-");version=meta["Version"]
        if name in distributions:raise ValueError("Duplicate wheel distribution: "+name)
        distributions[name]=dict(version=version,sha256=sha(p))
        entries.append(dict(relative_path="wheels/"+p.name,size_bytes=p.stat().st_size,sha256=distributions[name]["sha256"]))
    if not entries:raise ValueError("No existing wheels found")
    lock=root/"linux_requirements.lock"
    lock.write_text("".join(name+"=="+v["version"]+" --hash=sha256:"+v["sha256"]+"\n" for name,v in sorted(distributions.items())),encoding="utf8")
    entries.append(dict(relative_path=lock.name,size_bytes=lock.stat().st_size,sha256=sha(lock)))
    import platform
    m=dict(schema="doastra.round2.portable.v1",status="FROZEN_LINUX_WHEELHOUSE_NOT_TRAINING_QUALIFIED",python=sys.version,platform=platform.platform(),assets=entries,versions=distributions)
    m["contract_id"]=digest(m);atomic(root/"manifest.json",m)
    print("Frozen",len(distributions),"existing wheels; nested vendor metadata excluded.",flush=True)
    return m


def main():
    if not (WORK/"frozen/wheels").is_dir():
        raise FileNotFoundError("Existing wheelhouse missing; preserve the runtime and send the diagnostic output")
    import psutil
    for process in psutil.process_iter(["pid","cmdline"]):
        if process.pid==os.getpid():continue
        args=" ".join(process.info["cmdline"] or [])
        if str(WORK) in args and any(word in args for word in ("pip","environment_setup","COLAB_ENV_RESUME")):
            raise RuntimeError("Another environment process is active: PID "+str(process.pid))
    sys.path.insert(0,str(PAYLOAD))
    from portable_unit.manifest import verify,read,sha,atomic
    from portable_unit.environment_setup import execute,inspect_installed
    verify(PAYLOAD)
    recovery=WORK/("recovery_"+time.strftime("%Y%m%dT%H%M%S")+"_"+uuid.uuid4().hex[:8])
    recovery.mkdir()
    try:
        frozen=WORK/"frozen"
        if (frozen/"manifest.json").exists():
            m=verify(frozen)
            print("Reusing verified frozen wheelhouse:",m["contract_id"],flush=True)
        else:
            if (frozen/"linux_requirements.lock").exists():
                shutil.copyfile(frozen/"linux_requirements.lock",recovery/"PREVIOUS_linux_requirements.lock")
            print("Freezing hashes of existing wheels; no downloads.",flush=True)
            m=freeze_wheels(frozen/"wheels",frozen)
            verify(frozen)
        py=WORK/"venv/bin/python"
        if not py.is_file():raise FileNotFoundError("Existing isolated Python missing")
        print("Installing existing hash-pinned wheels offline; detailed log:",recovery/"install.log",flush=True)
        execute([py,"-m","pip","install","--no-index","--require-hashes","--find-links",frozen/"wheels",
                 "-r",frozen/"linux_requirements.lock"],recovery/"install.log",timeout=900)
        execute([py,"-m","pip","check"],recovery/"pip_check.log",timeout=60)
        try:
            probe=subprocess.run(["nvidia-smi"],capture_output=True,text=True,timeout=15)
            gpu=probe.returncode==0
        except (FileNotFoundError,subprocess.TimeoutExpired):gpu=False
        print("Checking exact LeRobot sources, ACT import and"+(" actual CUDA kernels." if gpu else " CPU imports."),flush=True)
        result=inspect_installed(py,PAYLOAD,recovery,gpu)
        result["reused_existing_wheels"]=True
        result["frozen_environment_contract"]=m["contract_id"]
        result["recovery_directory"]=str(recovery)
        result["optimizer_updates"]=0
        result["drive_environment_backup"]="PENDING"
        if (WORK/"ENVIRONMENT_RESULT.json").exists():
            shutil.copyfile(WORK/"ENVIRONMENT_RESULT.json",recovery/"PREVIOUS_ENVIRONMENT_RESULT.json")
        atomic(recovery/"ENVIRONMENT_RESULT.json",result,replace=True)
        atomic(WORK/"ENVIRONMENT_RESULT.json",result,replace=True)
        if not os.path.ismount("/content/drive") or not DRIVE.parent.is_dir():
            raise RuntimeError("Environment installed locally, but Drive is not mounted. Mount Drive before saving/releasing this VM.")
        DRIVE.mkdir(parents=True,exist_ok=True)
        expected=DRIVE/("linux_cp313_"+m["contract_id"][:16]+".tar")
        committed=expected.with_name(expected.name+".COMMITTED.json")
        valid_saved=None
        candidates=[WORK/"FROZEN_ENVIRONMENT.json",committed]
        for candidate in candidates:
            if candidate.is_file():
                r=read(candidate);p=Path(r["archive"])
                if p.parent.resolve()==DRIVE.resolve() and r["contract_id"]==m["contract_id"] and p.is_file() and p.stat().st_size==r["bytes"] and sha(p)==r["sha256"]:
                    valid_saved=r;break
        if valid_saved is None and committed.is_file():
            r=read(committed)
            p=Path(r["archive"])
            if p.parent.resolve()==DRIVE.resolve() and r["contract_id"]==m["contract_id"] and p.is_file() and p.stat().st_size==r["bytes"] and sha(p)==r["sha256"]:
                valid_saved=r
        if valid_saved is None:
            # An existing uncommitted/partial tar is preserved; use a new immutable generation.
            target=DRIVE/("linux_cp313_"+m["contract_id"][:16]+"_"+uuid.uuid4().hex[:8]+".tar")
            print("Saving complete environment to a NEW Drive generation:",target.name,flush=True)
            archive_code="""import json,sys,tarfile,hashlib
from pathlib import Path
source,target,receipt=map(Path,sys.argv[1:])
with tarfile.open(target,"x") as tf:
 for p in sorted(source.rglob("*")):
  if p.is_file():tf.add(p,arcname=p.relative_to(source).as_posix(),recursive=False)
h=hashlib.sha256()
with target.open("rb") as f:
 for block in iter(lambda:f.read(1024**2),b""):h.update(block)
r={"archive":str(target),"sha256":h.hexdigest(),"bytes":target.stat().st_size,
"contract_id":json.loads((source/"manifest.json").read_text())["contract_id"],
"status":"COMMITTED_READ_BACK_THROUGH_DRIVE_MOUNT"}
with receipt.open("x") as out:json.dump(r,out,indent=2)
print(json.dumps(r))
"""
            commit_path=target.with_name(target.name+".COMMITTED.json")
            execute([sys.executable,"-B","-c",archive_code,frozen,target,commit_path],
                    recovery/"drive_save.log",timeout=1800)
            valid_saved=read(commit_path)
        result["drive_environment_backup"]="COMMITTED_READ_BACK"
        result["saved_environment"]=valid_saved
        atomic(WORK/"FROZEN_ENVIRONMENT.json",valid_saved,replace=True)
        atomic(recovery/"ENVIRONMENT_RESULT.json",result,replace=True)
        atomic(WORK/"ENVIRONMENT_RESULT.json",result,replace=True)
        atomic(DRIVE/("RECOVERY_RESULT_"+recovery.name+".json"),result)
        print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
        print("No model weights loaded, no training/optimizer calls. Download the environment result.",flush=True)
        try:
            from google.colab import files
            files.download(str(recovery/"ENVIRONMENT_RESULT.json"))
        except ImportError:pass
    except BaseException as exc:
        print("\nREAL RECOVERY ERROR:",repr(exc),flush=True)
        traceback.print_exc()
        atomic(recovery/"RECOVERY_FAILURE.json",dict(error=repr(exc),traceback=traceback.format_exc(),work=str(WORK),payload=str(PAYLOAD)))
        for p in sorted(recovery.rglob("*.log")):
            print("\n--- "+p.name+" ---\n"+p.read_text(errors="replace")[-8000:],flush=True)
        archive=recovery/"ENV_RECOVERY_DIAGNOSTICS.zip"
        with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for p in recovery.rglob("*"):
                if p.is_file() and p!=archive and p.suffix in (".log",".json",".lock"):
                    z.write(p,p.relative_to(recovery).as_posix())
            for p in (WORK/"logs").glob("*.log"):
                z.writestr("original_"+p.name,p.read_text(errors="replace")[-16000:])
        try:
            from google.colab import files
            files.download(str(archive))
        except ImportError:pass
        raise


if __name__=="__main__":main()

