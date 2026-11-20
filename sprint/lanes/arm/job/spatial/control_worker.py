"""Detached supervisor persists exit status even when the TUI closes."""
import argparse,os,subprocess,time
from pathlib import Path
from .core import ROOT,inside,read_json,write_json
from .runtime import check_runtime
from .control import child_command,process_identity

def supervise(request_path,popen=subprocess.Popen):
    request_path=inside(ROOT,request_path)
    if request_path.name!="request.json" or ROOT/".runtime/control/operations" not in request_path.parents:
        raise ValueError("Invalid control request location")
    request=read_json(request_path);op=request_path.parent
    command=child_command(request,ROOT)
    state={"state":"STARTING","supervisor":process_identity(os.getpid()),"started":time.time(),"child":None}
    write_json(op/"status.json",state,overwrite=True)
    try:
        with open(op/"output.log","ab",buffering=0) as log:
            child=popen(command,cwd=str(ROOT),stdin=subprocess.DEVNULL,stdout=log,stderr=log,close_fds=True)
            state.update(state="RUNNING",child=process_identity(child.pid))
            write_json(op/"status.json",state,overwrite=True)
            code=child.wait()
        state.update(state="EXITED" if code==0 else "PAUSED" if code==3 else "FAILED",
                     exit_code=code,finished=time.time())
        if code not in (0,3):state["error"]=f"子进程退出码 {code}；见最新日志"
    except BaseException as exc:
        state.update(state="FAILED",error=repr(exc),finished=time.time())
        write_json(op/"status.json",state,overwrite=True)
        raise
    write_json(op/"status.json",state,overwrite=True)
    return state

if __name__=="__main__":
    check_runtime()
    ap=argparse.ArgumentParser();ap.add_argument("--request",required=True)
    supervise(ap.parse_args().request)


