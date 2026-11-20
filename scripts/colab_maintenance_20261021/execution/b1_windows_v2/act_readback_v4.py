"""ACT-only fresh host binding for bounded identical Contents readback."""
import argparse,json
from pathlib import Path
from binding import ROOT,read,write,sha
from successor_v3 import plan_for
from contents_readback_v4 import ReadbackLiveV4
FILES=('act_readback_v4.py','act_readback_entry_v4.py','act_readback_launch_v4.py','contents_readback_v4.py','oauth_evidence_v4.py')


def plan(path):
    parent=plan_for(path)
    class Plan(type(parent)):
        live_factory=ReadbackLiveV4
        def validate(self,path,ticket_path=None,root=ROOT,require_access=True):
            result=super().validate(path,ticket_path,root,require_access);b=result[0]
            if b.get('case_kind')!='act_time' or b.get('transport_revision')!='CONTENTS_IDENTICAL_GET_BAD_RECORD_V4':raise ValueError('Explicit ACT readback successor required')
            for name in FILES:
                p=Path(__file__).with_name(name)
                if b['source_sha256'].get(p.relative_to(ROOT).as_posix())!=sha(p):raise ValueError('New transport closure missing')
            return result
    return Plan()


def bind(parent,output,run_dir,private_dir,access):
    old=read(parent);plan_for(parent).validate(parent,require_access=False)
    paths={k:str(Path(v).resolve()) for k,v in dict(run_dir=run_dir,private_dir=private_dir,access_path=access).items()}
    for key,value in paths.items():
        Path(value).relative_to(ROOT)
        if key!='access_path' and Path(value)==Path(old[key]).resolve():raise ValueError('Fresh successor paths required')
    if Path(paths['run_dir']).exists():raise FileExistsError('Closed attempts cannot be replayed')
    b=dict(old,**paths,alias='act-readback-'+Path(run_dir).name,transport_revision='CONTENTS_IDENTICAL_GET_BAD_RECORD_V4',
           supersedes_host_binding_sha256=sha(parent),source_sha256=dict(old['source_sha256']))
    for name in FILES:
        p=Path(__file__).with_name(name);b['source_sha256'][p.relative_to(ROOT).as_posix()]=sha(p)
    write(output,b);plan(output).validate(output,require_access=False)
    return dict(binding=str(output),sha256=sha(output),source_members=len(b['source_sha256']),actual_VM=0)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('parent','output','run-dir','private-dir','access'):p.add_argument('--'+name,required=True)
    a=p.parse_args();print(json.dumps(bind(a.parent,a.output,a.run_dir,a.private_dir,a.access)))
