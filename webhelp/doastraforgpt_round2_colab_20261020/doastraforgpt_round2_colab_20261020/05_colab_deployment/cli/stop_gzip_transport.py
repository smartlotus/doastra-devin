"""Stop only this task's local gzip uploader, preserving all partial remote bytes."""
from pathlib import Path
import json
import os
import signal

expected=str(Path(__file__).resolve().with_name("entry.py"))
matches=[]
for folder in Path("/proc").iterdir():
    if not folder.name.isdigit():continue
    try:
        args=[v.decode() for v in (folder/"cmdline").read_bytes().split(b"\0") if v]
        if (len(args)>=6 and args[1]=="-B" and args[2]==expected and args[3]=="upload-large"
                and args[4].endswith("/exports/b1_base30_qualification_v2.tar.gz")
                and args[5]=="/content/doastra_round2/incoming/b1_base30_qualification_v2.tar.gz"):
            matches.append((int(folder.name),(folder/"stat").read_text().split()[21],args))
    except (OSError,UnicodeDecodeError):continue
if len(matches)>1:raise RuntimeError("Ambiguous uploader ownership; no signal sent")
for pid,started,args in matches:
    folder=Path("/proc")/str(pid)
    current=[v.decode() for v in (folder/"cmdline").read_bytes().split(b"\0") if v]
    if current!=args or (folder/"stat").read_text().split()[21]!=started:
        raise RuntimeError("Uploader PID identity changed")
    os.kill(pid,signal.SIGINT)
print(json.dumps(dict(status="OWN_GZIP_UPLOADER_INTERRUPT_REQUESTED" if matches else "UPLOADER_ALREADY_ABSENT",
    pids=[p[0] for p in matches],remote_partial_preserved=True,reason="Lossless XZ reduces345MB to16.87MB; no scientific run started")))
