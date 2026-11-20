"""Fresh MX010 staging and scoped hooks around the archived original job.

No provider submission, credential acquisition, ledger restoration or retries.
"""
from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile

from research.mx_kaggle_20261026.private_exchange001.launch010_suffix001 import runtime as suffix
from research.mx_kaggle_20261026.private_exchange001.launch010_suffix001.accounting import ledger_factory

PACKET = '3eac9bbb59bc44f7888a632661d2fe35b2c13d947961e9438f4968a0aaa80fd9'
ASSESSMENT = 'b59625e333869395cd23a1fb38c1f7f609e21b30ea46fa8ccc64961be1cca4ce'
METADATA = 'd33a1920d9628ff98110bf7098c1168da1b587f6f8f3907d714f5ed44de47322'
CAPSULES = {'C0': ('e27f6c6b7730eedde5462c655cfc2887635457d95c1f6eb55ad0beaf14d4d837',390569489),
            'C1': ('cc844725e7208464227815b58fe61bdbf6aba8c62ed762e3dfa557e75b0d9302',390569489)}
PACKAGE = 'research.mx_kaggle_20261026.private_exchange001.launch010_lifecycle002'

def read(path): return json.loads(Path(path).read_bytes())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as stream: json.dump(value,stream,indent=2,allow_nan=False)
def require(path,digest):
    if Path(path).is_symlink() or sha(path)!=digest: raise ValueError('Pinned bytes differ: '+str(path))

def verify_source(root):
    """Pin the complete original packet manifest, not the ambient checkout."""
    root=Path(root).resolve()
    require(root/'MX_EXECUTION_PACKET.json','7f5c403dd1ab9d83b4554faf284338bcdc72315e6608618f43cbda2d9883dab8')
    for name,row in read(root/'MX_EXECUTION_PACKET.json')['files'].items():
        p=root/name;require(p,row['sha256'])
        if p.stat().st_size!=row['bytes']: raise ValueError('Original packet member size differs')
    return root

def verify_imports(root, *modules):
    root=verify_source(root)
    for module in modules:
        name=module.__name__.replace('.','/')+'.py'
        if Path(inspect.getfile(module)).resolve()!=root/name:
            raise ValueError('Ambient module outside original packet: '+name)

def load_inputs(assessment,proposal):
    require(assessment,ASSESSMENT)
    a=read(assessment);p=read(proposal)
    # Constructor factory validates every inherited/new cap and ordered unit.
    ledger_factory(object,a,p)
    return a,p

def verify_capsules(paths):
    if set(paths)!=set(CAPSULES): raise ValueError('Exactly both full final capsules required')
    for arm,path in paths.items():
        digest,size=CAPSULES[arm];require(path,digest)
        if Path(path).stat().st_size!=size: raise ValueError('Incomplete final capsule')

def metadata_files(path):
    require(path,METADATA);rows={}
    with tarfile.open(path) as archive:
        for member in archive:
            n=PurePosixPath(member.name)
            if not member.isfile() or n.is_absolute() or '..' in n.parts or ':' in member.name or '\\' in member.name or member.name in rows:
                raise ValueError('Unsafe recovery metadata')
            rows[member.name]=archive.extractfile(member).read()
    receipt=json.loads(rows['sparse_read001/PARTIAL_READBACK.json'])
    for name,row in receipt['members'].items():
        raw=rows['sparse_read001/evidence/'+name]
        if len(raw)!=row['bytes'] or hashlib.sha256(raw).hexdigest()!=row['sha256']:
            raise ValueError('Original metadata readback differs')
    terminal=json.loads(rows['MX_FINAL.json'])['child_exit']
    if terminal['returncode']!=0 or terminal['live_group_members'] or not terminal['stdout_closed']:
        raise ValueError('Original008 child not closed')
    return rows

def prepare(*,assessment,proposal,metadata,evaluation,capsules,output):
    a,p=load_inputs(assessment,proposal);out=Path(output)
    if out.exists(): raise FileExistsError('Fresh suffix only; no adoption or replay')
    suffix.verify_prefix(evaluation,a)
    rows=metadata_files(metadata);verify_capsules(capsules)
    # No old native ledger or OPENED is copied, even to the new live directory.
    selected={n.removeprefix('sparse_read001/evidence/run/'):raw for n,raw in rows.items()
              if n.startswith('sparse_read001/evidence/run/')}
    selected={n:raw for n,raw in selected.items() if n.startswith(('training/','prefix/')) or n=='PREFIX_ACCEPTANCE.json'}
    if any(n.endswith('.pt') for n in selected): raise ValueError('Metadata may not contain tensor payloads')
    out.mkdir(parents=True,exist_ok=False)
    for name,raw in selected.items():
        target=out/name;target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as stream: stream.write(raw)
    write(out/'IDENTITY.json',dict(endpoint=p['endpoint'],contract_sha256=a['contract_sha256']))
    refs={}
    for arm,path in capsules.items():
        checkpoint=out/f'training/{arm}/step0250.pt'
        shutil.copyfile(path,checkpoint);require(checkpoint,CAPSULES[arm][0])
        for name in ('FINAL','STATUS'):
            target=out/f'training/{arm}/{name}.json';value=read(target)
            write(out/f'origin008/training/{arm}/{name}.json',value)
            value['checkpoint']=str(checkpoint)
            if name=='FINAL':
                refs[arm]=value['provider']
                if value['provider']['sha256']!=CAPSULES[arm][0]: raise ValueError('Final capsule provider identity differs')
            target.write_text(json.dumps(value),encoding='utf8')
    (out/'evaluation').mkdir()
    for unit in a['completed_units']:
        for ext in ('.RESULT.json','.npz'):
            shutil.copyfile(Path(evaluation)/(unit+ext),out/'evaluation'/(unit+ext))
    suffix.verify_prefix(out/'evaluation',a)
    staged=dict(schema='mx010.fresh-suffix-stage002',endpoint=p['endpoint'],assessment_sha256=ASSESSMENT,
        proposal=p,metadata_sha256=METADATA,checkpoint_refs=refs,original009_ledger_restored=False,
        completed_units=a['completed_units'],new_units=p['units'],new_updates=0,
        initial_files={f.relative_to(out).as_posix():sha(f) for f in out.rglob('*') if f.is_file()})
    write(out/'STAGED.json',staged)
    return staged

@contextmanager
def installed_science(source_root,assessment,proposal):
    """Scoped process-local hook; original job retains access, STOP and saving."""
    from research.act_time_mix_20261021.formal_v1 import native,train,prefix,job
    verify_imports(source_root,native,train,prefix,job)
    prior=(native.run,train.run,prefix.run)
    def evaluate(root,contract,directory,training,publish,storage,*,boundary):
        return suffix.execute(source_root,assessment,proposal,root,contract,directory,training,publish,storage,boundary=boundary)
    def refused(*args,**kwargs): raise RuntimeError('MX010 forbids new training and prefix execution')
    native.run=evaluate;train.run=prefix.run=refused
    try: yield
    finally: native.run,train.run,prefix.run=prior

def archive_run(run,archive,min_free):
    """Original supervisor calls this after exact child closeout."""
    run=Path(run);archive=Path(archive);staged=read(run/'STAGED.json')
    paths={a:run/f'training/{a}/step0250.pt' for a in CAPSULES};verify_capsules(paths)
    write(run/'CHECKPOINT_EXTERNAL_REFS.json',dict(refs=staged['checkpoint_refs'],capsules=CAPSULES,
        requirement='Fetch and verify both original full capsules before any subsequent restoration'))
    omitted={p.relative_to(run).as_posix() for p in paths.values()};files=[]
    for path in sorted(run.rglob('*')):
        rel=path.relative_to(run)
        if 'private' in rel.parts: continue
        if path.is_symlink(): raise ValueError('Archive symlink refused')
        if not path.is_file() or rel.as_posix() in omitted: continue
        if path.suffix=='.pt': raise ValueError('Unexpected tensor in suffix evidence')
        files.append(path)
    if shutil.disk_usage(archive.parent).free<sum(p.stat().st_size for p in files)+min_free+64*1024**2:
        raise ValueError('Archive capacity insufficient')
    with tarfile.open(archive,'x') as out:
        for path in files: out.add(path,arcname='run/'+path.relative_to(run).as_posix(),recursive=False)
    return dict(bytes=archive.stat().st_size,sha256=sha(archive),members=len(files),checkpoint_storage='PINNED_ORIGINAL_FULL_CAPSULES')
