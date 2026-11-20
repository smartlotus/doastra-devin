"""Build the local Python dependency closure for the prospective cloud packet."""
from pathlib import Path
import ast
import importlib.util
import shutil
from .ledger import durable_new
from .models import sha

PREFIXES=('research','scripts','src')
ENTRIES=('research.pusht_formal_eval_20261024.outer_launcher',
         'research.pusht_formal_eval_20261024.bootstrap',
         'research.pusht_formal_eval_20261024.job_launcher',
         'research.pusht_formal_eval_20261024.cloud_job',
         'research.pusht_formal_eval_20261024.run_worker',
         'research.pusht_observation_m2_20261021.gate')


def locate(root,module):
    p=root/Path(*module.split('.'))
    for path in (p.with_suffix('.py'),p/'__init__.py'):
        if path.is_file():return path
    return None


def closure(root,entries=ENTRIES):
    root=Path(root).resolve();pending=list(entries);found={};external=set()
    while pending:
        name=pending.pop()
        if name in found:continue
        path=locate(root,name)
        if path is None:raise ValueError('Missing explicit local module: '+name)
        path.resolve().relative_to(root);found[name]=path
        package=name if path.name=='__init__.py' else name.rpartition('.')[0]
        for i in range(1,len(name.split('.'))):
            parent='.'.join(name.split('.')[:i]);p=locate(root,parent)
            if p and p.name=='__init__.py' and parent not in found:pending.append(parent)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'),filename=str(path))):
            candidates=[]
            if isinstance(node,ast.Import):candidates=[v.name for v in node.names]
            elif isinstance(node,ast.ImportFrom):
                base=importlib.util.resolve_name('.'*node.level+(node.module or ''),package) if node.level else node.module or ''
                candidates=[base]+[base+'.'+v.name for v in node.names if v.name!='*']
            for candidate in candidates:
                if candidate.split('.')[0] in PREFIXES:
                    local=locate(root,candidate)
                    if local and candidate not in found:pending.append(candidate)
                elif candidate:external.add(candidate.split('.')[0])
    return found,sorted(external)


def stage(root,target):
    root=Path(root).resolve();target=Path(target).resolve();target.relative_to(root)
    found,external=closure(root);target.mkdir(parents=True,exist_ok=False)
    files={}
    for path in sorted(set(found.values())):
        relative=path.relative_to(root);dest=target/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest);compile(dest.read_text(encoding='utf-8-sig'),str(dest),'exec')
        files[relative.as_posix()]=dict(bytes=dest.stat().st_size,sha256=sha(dest))
    result=dict(status='STATIC_SOURCE_CLOSURE_STAGED_NOT_DEPLOYMENT_READY',files=files,
        modules=sorted(found),external_import_roots=external,
        limitations=['Dynamic file imports must be explicitly bound','Four original final5000 inputs remain required',
                     'Import checks do not prove cloud environment or native qualification'])
    durable_new(target/'SOURCE_CLOSURE.json',result)
    return result
