"""Real host-pip routing against an empty without-pip venv; no installs/VM."""
import argparse
from pathlib import Path
import subprocess
import sys
from .core import write
from .environment_overlay import pip_command


def run(root,output):
    root=Path(root).resolve()
    root.mkdir(parents=True,exist_ok=False)
    subprocess.run([sys.executable,"-m","venv","--without-pip",str(root/"venv")],check=True)
    target=root/"venv/bin/python"
    absent=subprocess.run([str(target),"-m","pip","--version"],capture_output=True,text=True)
    if absent.returncode==0 or "No module named pip" not in absent.stderr:
        raise ValueError("Negative control was not an actual without-pip environment")
    argv=pip_command(sys.executable,target,"--version")
    host=subprocess.run(argv,capture_output=True,text=True,check=True)
    check=subprocess.run(pip_command(sys.executable,target,"check"),capture_output=True,text=True,check=True)
    result=dict(status="REAL_EMPTY_VENV_HOST_PIP_TARGET_ROUTING_PASS",python=sys.version,
        production_helper_argv=argv,target_without_pip_exit=absent.returncode,
        pip_version=host.stdout.strip(),pip_check=check.stdout.strip(),
        tested_scope="installer routing only; not CPython3.13 pi0 environment installation",
        wheels_downloaded=0,packages_installed=0,VM_calls=0,model_constructions=0,optimizer_updates=0)
    write(output,result)
    print(__import__("json").dumps(result))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--output",required=True)
    a=p.parse_args();run(a.root,a.output)
