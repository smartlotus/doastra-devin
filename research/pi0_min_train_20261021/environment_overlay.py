"""Pinned pi0-only dependency overlay for E's already restored isolated venv.

Resolve only small public package metadata locally. Actual installation is a
separate explicit cloud command; this module never modifies the shared env.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request
from .core import read, sha, verify_environment, write

ROOT=Path(__file__).resolve().parents[2]
GIT_COMMIT="dcddb970176382c0fcf4521b0c0e6fc15894dfe0"


def pip_command(installer_python,target_python,*args):
    # Preserve venv symlinks: resolving bin/python can select another Python
    # environment and silently lose the host's installed pip module.
    return [str(Path(installer_python).absolute()),"-m","pip","--python",
            str(Path(target_python).absolute()),*map(str,args)]


def resolve(output):
    selected=[]
    for name,version,tag in (("tokenizers","0.21.4","cp39-abi3-manylinux"),("scipy","1.14.1","cp313-cp313-manylinux")):
        with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json",timeout=30) as response:
            metadata=json.load(response)
        matches=[r for r in metadata["urls"] if tag in r["filename"] and "x86_64" in r["filename"]]
        if not matches: raise ValueError("Exact Linux cp313-compatible binary unavailable: "+name)
        # Prefer the earliest glibc baseline; do not choose a different version.
        chosen=sorted(matches,key=lambda r:r["filename"])[0]
        selected.append(dict(package=name,version=version,filename=chosen["filename"],url=chosen["url"],
            bytes=chosen["size"],sha256=chosen["digests"]["sha256"],requires_python=chosen["requires_python"]))
    value=dict(schema="pi0.isolated.environment.overlay.v1",python="CPython3.13",platform="Linux_x86_64",
        transformers=dict(version="4.53.3",git_url="https://github.com/huggingface/transformers.git",commit=GIT_COMMIT),
        wheels=selected,base_environment="EXISTING_SHARED_CP313_WHEELHOUSE_RESTORED_IN_TASK_LOCAL_VENV_ONLY",
        installed=False,pi0_model_constructed=False,shared_environment_mutations=0,
        install_order=["existing hash-locked wheelhouse","existing fixed LeRobot supplements","pinned transformer VCS and hash-verified overlay wheels","pip check","verify_environment"],
        no_smolfamily_environment_mutation=True)
    write(output,value)
    return value


def install(plan,case_root,log_root,installer_python):
    """Execute using E's selected venv Python, after base restore/provider probe."""
    plan=Path(plan).resolve();case_root=Path(case_root).resolve();log_root=Path(log_root).resolve()
    value=read(plan)
    if sys.platform!="linux" or sys.version_info[:2]!=(3,13):
        raise RuntimeError("Actual CPython3.13 Linux task venv required")
    if not case_root.is_relative_to(Path("/content")) or "pi0" not in str(case_root):
        raise ValueError("Only the explicitly bound pi0 cloud case may install")
    if Path(sys.prefix).resolve() != (case_root.parent/"venv").resolve():
        raise ValueError("Current interpreter is outside the task-local pi0 environment")
    log_root.relative_to(case_root.parent)
    installer_python=Path(installer_python).absolute()
    if not installer_python.is_file() or installer_python==Path(sys.executable).absolute():
        raise ValueError("Explicit host Python with pip is required for the without-pip venv")
    if value["transformers"]["commit"]!=GIT_COMMIT:
        raise ValueError("Overlay fixed source differs")
    log_root.mkdir(parents=True,exist_ok=False)
    wheels=log_root/"wheels";wheels.mkdir()
    requirements=[]
    for row in value["wheels"]:
        p=wheels/row["filename"]
        with urllib.request.urlopen(row["url"],timeout=90) as response,p.open("xb") as out:
            import shutil
            shutil.copyfileobj(response,out,4*1024**2)
        if p.stat().st_size!=row["bytes"] or sha(p)!=row["sha256"]:
            raise ValueError("Overlay wheel content differs")
        requirements.append(p)
    env=dict(os.environ,PIP_CACHE_DIR=str(log_root/".pip_cache"),PYTHONDONTWRITEBYTECODE="1")
    argv=pip_command(installer_python,sys.executable,"install","--no-deps",
          "git+https://github.com/huggingface/transformers.git@"+GIT_COMMIT,*requirements)
    with (log_root/"install.log").open("xb") as stream:
        subprocess.run(argv,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    with (log_root/"pip_check.log").open("xb") as stream:
        subprocess.run(pip_command(installer_python,sys.executable,"check"),env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    proof=verify_environment(case_root)
    import importlib.metadata
    proof.update(packages={name:importlib.metadata.version(name) for name in ("lerobot","transformers","tokenizers","scipy","torch","huggingface-hub")},
                 python=sys.version,venv=str(sys.prefix),overlay_sha256=sha(plan),actual_pi0_models=0)
    write(log_root/"ENVIRONMENT_VERIFIED.json",proof)
    return proof


if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("resolve");a.add_argument("--output",required=True)
    b=sub.add_parser("install");b.add_argument("--plan",required=True);b.add_argument("--case-root",required=True);b.add_argument("--logs",required=True);b.add_argument("--installer-python",required=True)
    args=p.parse_args()
    result=resolve(args.output) if args.command=="resolve" else install(args.plan,args.case_root,args.logs,args.installer_python)
    print(json.dumps(result))
