"""Fresh ACT-only successor; original scientific work and kernel selection retained."""
import argparse,json
from pathlib import Path
from binding import ROOT,read,write,sha
from act_readback_v4 import plan as parent_plan
from kernel_timeout_v5 import KernelTimeoutLiveV5
FILES=('act_kernel_timeout_v5.py','act_kernel_entry_v5.py','act_kernel_launch_v5.py','kernel_timeout_v5.py')

def plan(path):
    class Plan(type(parent_plan(path))):
        live_factory=KernelTimeoutLiveV5
        def validate(self,path,ticket_path=None,root=ROOT,require_access=True):
            result=super().validate(path,ticket_path,root,require_access);b=result[0]
            if b.get('kernel_http_timeout_seconds')!=[10,60]:raise ValueError('Explicit R6 kernel timeout required')
            for name in FILES:
                p=Path(__file__).with_name(name)
                if b['source_sha256'].get(p.relative_to(ROOT).as_posix())!=sha(p):raise ValueError('Kernel timeout source closure incomplete')
            return result
    return Plan()

def bind(parent,output,run_dir,private_dir,access):
    old=read(parent);parent_plan(parent).validate(parent,require_access=False)
    paths={k:str(Path(v).resolve()) for k,v in dict(run_dir=run_dir,private_dir=private_dir,access_path=access).items()}
    for key,value in paths.items():
        Path(value).relative_to(ROOT)
        if key!='access_path' and Path(value)==Path(old[key]).resolve():raise ValueError('New successor paths required')
    if Path(paths['run_dir']).exists():raise FileExistsError('Old attempt cannot be replayed')
    b=dict(old,**paths,alias='act-kernelv5-'+Path(run_dir).name,kernel_http_timeout_seconds=[10,60],
           supersedes_host_binding_sha256=sha(parent),source_sha256=dict(old['source_sha256']))
    for name in FILES:
        p=Path(__file__).with_name(name);b['source_sha256'][p.relative_to(ROOT).as_posix()]=sha(p)
    write(output,b);plan(output).validate(output,require_access=False)
    return dict(binding=str(output),sha256=sha(output),source_members=len(b['source_sha256']),actual_VM=0)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('parent','output','run-dir','private-dir','access'):p.add_argument('--'+name,required=True)
    a=p.parse_args();print(json.dumps(bind(a.parent,a.output,a.run_dir,a.private_dir,a.access)))
