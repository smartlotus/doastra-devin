from pathlib import Path,PurePosixPath
import hashlib,json,os,shutil,tarfile,time

FLOOR=8*1024**3
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name('.'+p.name+'.'+str(time.time_ns()))
    with tmp.open('x',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def disk(path,extra=0):
    if shutil.disk_usage(path).free<FLOOR+extra:raise OSError('Actual free disk cannot preserve8GiB floor')
def unpack(archive,target,limit):
    target=Path(target)
    if target.exists():raise FileExistsError('Fresh restore target required')
    with tarfile.open(archive) as t:
        members=t.getmembers();names=[m.name for m in members]
        if len(names)!=len(set(names)) or sum(m.size for m in members)>limit:raise ValueError('Archive inventory/size differs')
        for m in members:
            p=PurePosixPath(m.name)
            if not m.isfile() or p.is_absolute() or '..' in p.parts or '\\' in m.name or ':' in m.name:raise ValueError('Unsafe archive member')
        disk(target.parent,sum(m.size for m in members));target.mkdir()
        for m in members:
            p=target/m.name;p.parent.mkdir(parents=True,exist_ok=True)
            with t.extractfile(m) as src,p.open('xb') as out:shutil.copyfileobj(src,out,8*1024**2)
def copy_evidence(source,target):
    for p in sorted(Path(source).rglob('*')):
        if p.is_symlink():raise ValueError('Evidence symlinks forbidden')
        if not p.is_file():continue
        dest=Path(target)/p.relative_to(source);dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            if sha(dest)!=sha(p):raise ValueError('Existing evidence differs:'+str(p.relative_to(source)))
        else:shutil.copyfile(p,dest)
def pack(root,target):
    files=sorted(p for p in Path(root).rglob('*') if p.is_file())
    if any(p.is_symlink() for p in files):raise ValueError('No symlink in portable export')
    reserve=sum(((p.stat().st_size+511)//512)*512+8192 for p in files)+10240
    disk(Path(target).parent,reserve)
    with tarfile.open(target,'x') as tar:
        for p in files:tar.add(p,arcname=p.relative_to(root).as_posix(),recursive=False)
    return dict(bytes=Path(target).stat().st_size,sha256=sha(target),members=len(files))
