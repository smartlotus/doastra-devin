"""Build a frozen Linux wheelhouse in an isolated venv, then perform an explicit GPU smoke."""
import argparse
import email
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import tarfile
import time
import zipfile
from .manifest import atomic, digest, inside, read, sha, stage, verify

PINNED = ("torch==2.10.0+cu128", "torchvision==0.25.0+cu128", "numpy==2.2.6",
          "Pillow==11.3.0", "safetensors==0.6.2")


def execute(args, log, timeout=1800, min_free=8*1024**3):
    import shutil
    log.parent.mkdir(parents=True, exist_ok=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PIP_DISABLE_PIP_VERSION_CHECK="1")
    # Only the subprocess created here is terminated on a bounded preparation failure.
    with log.open("x",encoding="utf8") as out:
        p=subprocess.Popen([str(a) for a in args],stdout=out,stderr=subprocess.STDOUT,
                           env=env,start_new_session=True)
        started=time.monotonic()
        try:
            while p.poll() is None:
                if time.monotonic()-started > timeout or shutil.disk_usage(log.parent).free < min_free:
                    raise RuntimeError("Preparation time/disk bound; inspect "+str(log))
                time.sleep(1)
        except BaseException:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=10)
            raise
    if p.returncode:
        print(log.read_text(encoding="utf8")[-6000:],flush=True)
        raise RuntimeError("Command failed; inspect "+str(log))


def make_venv(work):
    venv=work/"venv"
    subprocess.run([sys.executable,"-m","venv","--without-pip",str(venv)],check=True,timeout=60)
    py=venv/"bin/python"
    execute([sys.executable,"-m","pip","--python",py,"install","pip==25.2"],
            work/"logs/bootstrap_pip.log",timeout=180)
    return py


def freeze_wheels(wheels, root):
    entries=[]
    distributions={}
    for p in sorted(wheels.glob("*.whl")):
        with zipfile.ZipFile(p) as z:
            names=[n for n in z.namelist() if n.endswith(".dist-info/METADATA") and len(n.split("/"))==2]
            if len(names)!=1:raise ValueError("Invalid wheel metadata: "+p.name)
            meta=email.message_from_bytes(z.read(names[0]))
            name=meta["Name"].lower().replace("_","-")
            version=meta["Version"]
        if name in distributions:raise ValueError("Duplicate distribution: "+name)
        distributions[name]=dict(version=version,sha256=sha(p))
        entries.append(dict(relative_path="wheels/"+p.name,size_bytes=p.stat().st_size,sha256=sha(p)))
    if not entries:raise ValueError("No Linux wheels produced")
    lock=root/"linux_requirements.lock"
    lock.write_text("".join(name+"=="+r["version"]+" --hash=sha256:"+r["sha256"]+"\n"
                    for name,r in sorted(distributions.items())),encoding="utf8")
    entries.append(dict(relative_path=lock.name,size_bytes=lock.stat().st_size,sha256=sha(lock)))
    m=dict(schema="doastra.round2.portable.v1",status="FROZEN_LINUX_WHEELHOUSE_NOT_TRAINING_QUALIFIED",
           python=sys.version,platform=platform.platform(),assets=entries,versions=distributions)
    m["contract_id"]=digest(m);atomic(root/"manifest.json",m)
    return m


def inspect_installed(py, payload, output, require_cuda):
    code = r'''
import importlib.metadata as md,json,sys,hashlib
from pathlib import Path
import torch,torchvision,lerobot
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
expected=json.loads(Path(sys.argv[1]).read_text())
package=Path(lerobot.__file__).resolve().parent
actual={p.relative_to(package).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in package.rglob("*.py")}
if actual!=expected:raise ValueError("Exact local LeRobot implementation changed")
result={"status":"ENVIRONMENT_IMPORT_PASS_NOT_TRAINING_QUALIFIED","python":sys.version,
"versions":{k:md.version(k) for k in ("torch","torchvision","lerobot","numpy","pillow","safetensors")},
"cuda_available":torch.cuda.is_available(),"lerobot_sources":len(actual)}
if sys.argv[2]=="1":
 if not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
 x=torch.arange(64,device="cuda",dtype=torch.float32).reshape(8,8)
 y=x@x
 image=torch.ones((1,3,32,32),device="cuda")
 conv=torch.nn.Conv2d(3,4,3).cuda()(image)
 torch.cuda.synchronize()
 if not torch.isfinite(y).all() or not torch.isfinite(conv).all():raise ValueError("Nonfinite CUDA smoke")
 result.update(status="CUDA_KERNEL_AND_ACT_IMPORT_PASS_NOT_TRAINING_QUALIFIED",gpu=torch.cuda.get_device_name(0),
 cuda=torch.version.cuda,arch=torch.cuda.get_arch_list(),matmul=True,conv2d=True,optimizer_updates=0)
Path(sys.argv[3]).write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
'''
    execute([py,"-B","-c",code,payload/"lerobot_source_hashes.json","1" if require_cuda else "0",
             output/"ENVIRONMENT_RESULT.json"],output/("logs/gpu_smoke.log" if require_cuda else "logs/import_smoke.log"),timeout=120)
    return read(output/"ENVIRONMENT_RESULT.json")


def setup(payload,work,drive_output,mode,archive=None,expected_sha=None):
    payload,work,drive_output=Path(payload).resolve(),Path(work).resolve(),Path(drive_output).resolve()
    m=verify(payload)
    if sys.version_info[:2]!=(3,13) or platform.machine()!="x86_64" or sys.platform!="linux":
        raise ValueError("This candidate targets observed Linux x86_64 CPython3.13 only")
    if mode=="gpu-smoke":
        result=inspect_installed(work/"venv/bin/python",payload,work,True)
        atomic(drive_output/("GPU_SMOKE_"+str(time.time_ns())+".json"),result)
        return result
    if work.exists():
        raise FileExistsError("Use a new explicitly named environment attempt")
    work.mkdir(parents=True)
    py=make_venv(work)
    frozen=work/"frozen"
    if mode=="build":
        wheels=frozen/"wheels";wheels.mkdir(parents=True)
        requirements=work/"CANDIDATE_REQUIREMENTS.txt"
        requirements.write_text("\n".join(PINNED)+"\n"+str(inside(payload,m["lerobot_wheel"]))+"\n",
                                encoding="utf8")
        print("Building Linux wheels; no model/training. Detailed log:",work/"logs/build_wheels.log",flush=True)
        execute([py,"-m","pip","wheel","--prefer-binary","--wheel-dir",wheels,
                 "--index-url","https://pypi.org/simple","--extra-index-url","https://download.pytorch.org/whl/cu128",
                 "-r",requirements],work/"logs/build_wheels.log",timeout=1800)
        frozen_manifest=freeze_wheels(wheels,frozen)
        drive_output.mkdir(parents=True,exist_ok=True)
        target=drive_output/("linux_cp313_"+frozen_manifest["contract_id"][:16]+".tar")
        with tarfile.open(target,"x") as tf:
            for p in sorted(frozen.rglob("*")):
                if p.is_file():tf.add(p,arcname=p.relative_to(frozen).as_posix(),recursive=False)
        archive_receipt=dict(archive=str(target),sha256=sha(target),bytes=target.stat().st_size,
                             contract_id=frozen_manifest["contract_id"])
        atomic(target.with_name(target.name+".COMMITTED.json"),archive_receipt)
        # Read back before treating the externally saved environment as restorable.
        if sha(target)!=archive_receipt["sha256"]:raise ValueError("Drive environment archive readback drift")
        atomic(work/"FROZEN_ENVIRONMENT.json",archive_receipt)
    elif mode=="restore":
        if archive is None or expected_sha is None:raise ValueError("Explicit environment archive and SHA required")
        stage(archive,expected_sha,frozen)
    else:raise ValueError("Unknown setup mode")
    print("Installing only hash-locked local wheels into the isolated venv.",flush=True)
    execute([py,"-m","pip","install","--no-index","--require-hashes","--find-links",frozen/"wheels",
             "-r",frozen/"linux_requirements.lock"],work/"logs/install_locked.log",timeout=900)
    execute([py,"-m","pip","check"],work/"logs/pip_check.log",timeout=60)
    result=inspect_installed(py,payload,work,False)
    atomic(drive_output/("IMPORT_RESULT_"+str(time.time_ns())+".json"),result)
    print(json_str(result),flush=True)
    return result


def json_str(value):
    import json
    return json.dumps(value,indent=2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--payload",type=Path,required=True)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--drive-output",type=Path,required=True)
    p.add_argument("--mode",choices=("build","restore","gpu-smoke"),required=True)
    p.add_argument("--archive",type=Path)
    p.add_argument("--sha256")
    a=p.parse_args()
    setup(a.payload,a.work,a.drive_output,a.mode,a.archive,a.sha256)


if __name__=="__main__":
    main()

