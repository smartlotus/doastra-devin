
from pathlib import Path
import os,signal,json
matches=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  a=[v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v]
  if len(a)>5 and a[1]=='-B' and a[2].endswith('/05_colab_deployment/cli/entry.py') and 'exec' in a and any(v.endswith('/cli/launch_base30.py') for v in a):
   matches.append((int(p.name),(p/'stat').read_text().split()[21],a))
 except OSError:continue
for pid,started,args in matches:
 p=Path('/proc')/str(pid)
 if (p/'stat').read_text().split()[21]!=started or [v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v]!=args:raise RuntimeError('Local PID changed')
 os.kill(pid,signal.SIGINT)
print(json.dumps({'interrupted_local_failed_transport_only':[m[0] for m in matches],'remote_vm_or_workers_signalled':False}))
