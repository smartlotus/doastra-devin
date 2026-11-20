"""Explicit B1 successor after R0's one-attempt instrumented MIN decision."""
import argparse
import json
from pathlib import Path
from binding import ROOT,read,sha,write
from consumer import B1Plan
from diagnostic_live_v3 import DiagnosticLiveV3
from send_diagnostics_v3 import protected_error

REVISION='B1_INSTRUMENTED_MIN_KERNEL_V3'
FILES=('b1_instrumented_v3.py','b1_instrumented_entry_v3.py','b1_instrumented_launch_v3.py',
       'diagnostic_live_v3.py','send_diagnostics_v3.py','kernel_entry_v3.py','runtime_diagnostics.py','error_evidence.py')


class Plan(B1Plan):
    live_factory=DiagnosticLiveV3
    private_error=staticmethod(protected_error)
    def validate(self,path,ticket_path=None,root=ROOT,require_access=True):
        result=super().validate(path,ticket_path,root,require_access);b=result[0]
        if b.get('entry_revision')!=REVISION or b.get('max_new_assignments')!=1 or b.get('replacement_attempts')!=0:
            raise ValueError('Only the explicit single instrumented B1 successor is accepted')
        for name in FILES:
            p=Path(__file__).with_name(name)
            if b['source_sha256'].get(p.relative_to(ROOT).as_posix())!=sha(p):raise ValueError('Missing diagnostic closure: '+name)
        return result


def bind(parent,output,run_dir,private_dir,access):
    old=read(parent)
    for name,digest in old['source_sha256'].items():
        p=(ROOT/name).resolve();p.relative_to(ROOT)
        if sha(p)!=digest:raise ValueError('Original frozen B1 source differs: '+name)
    paths={k:str(Path(v).resolve()) for k,v in dict(run_dir=run_dir,private_dir=private_dir,access_path=access).items()}
    for key,path in paths.items():
        Path(path).relative_to(ROOT)
        if key!='access_path' and Path(path)==Path(old[key]).resolve():raise ValueError('Fresh '+key+' required')
    if Path(paths['run_dir']).exists():raise FileExistsError('Existing attempt must stay closed')
    b=dict(old,**paths,entry_revision=REVISION,max_new_assignments=1,replacement_attempts=0,
           supersedes_host_binding_sha256=sha(parent),alias='b1-instrumented-'+Path(run_dir).name,
           counter_semantics='Original nested compute_result:4 optimizer/4 training forwards/4 backwards/2 constructions/1 strict weight load;16 physical windows is input bookkeeping, not16 forwards.')
    b['source_sha256']=dict(old['source_sha256'])
    for name in FILES:
        p=Path(__file__).with_name(name);b['source_sha256'][p.relative_to(ROOT).as_posix()]=sha(p)
    write(output,b);Plan().validate(output,require_access=False)
    return dict(binding=str(Path(output).resolve()),sha256=sha(output),dependencies=len(b['source_sha256']),actual_VM=0)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('parent','output','run-dir','private-dir','access'):p.add_argument('--'+name,required=True)
    a=p.parse_args();print(json.dumps(bind(a.parent,a.output,a.run_dir,a.private_dir,a.access)))
