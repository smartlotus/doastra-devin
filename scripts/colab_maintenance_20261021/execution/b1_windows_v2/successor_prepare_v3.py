"""Freeze a fresh owner-selected host identity without rewriting parent bindings."""
import argparse
import json
from pathlib import Path
from binding import ROOT,read,sha,write
from successor_v3 import FILES,REVISION,plan_for


def bind(parent,output,run_dir,private_dir,access):
    old=read(parent)
    # Verify every parent source before preserving its exact scientific mapping.
    for name,digest in old['source_sha256'].items():
        source=(ROOT/name).resolve();source.relative_to(ROOT)
        if sha(source)!=digest:raise ValueError('Frozen parent drift: '+name)
    paths={k:str(Path(v).resolve()) for k,v in dict(run_dir=run_dir,private_dir=private_dir,access_path=access).items()}
    for key,path in paths.items():
        Path(path).relative_to(ROOT)
        if key!='access_path' and Path(path)==Path(old[key]).resolve():raise ValueError('Fresh '+key+' required')
    if Path(paths['run_dir']).exists():raise FileExistsError('Existing run cannot become a successor')
    value=dict(old,**paths,entry_revision=REVISION,supersedes_host_binding_sha256=sha(parent),
               alias=old['case_kind']+'-win-'+Path(run_dir).name if 'case_kind' in old else 'can-win-'+Path(run_dir).name)
    value['source_sha256']=dict(old['source_sha256'])
    for name in FILES:
        p=Path(__file__).with_name(name);value['source_sha256'][p.relative_to(ROOT).as_posix()]=sha(p)
    # No access read or token export here: fresh S snapshot can arrive after mapping.
    write(output,value)
    plan_for(output).validate(output,require_access=False)
    return dict(binding=str(Path(output).resolve()),sha256=sha(output),entry_revision=REVISION,
                dependencies=len(value['source_sha256']),actual_VM=0,source_science_unchanged=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('parent','output','run-dir','private-dir','access'):p.add_argument('--'+name,required=True)
    a=p.parse_args();print(json.dumps(bind(a.parent,a.output,a.run_dir,a.private_dir,a.access)))
