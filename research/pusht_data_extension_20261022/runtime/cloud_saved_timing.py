"""Exact reused archive/owned-child primitives; no legacy launch policy."""
from pathlib import PurePosixPath
import tarfile,shutil,subprocess
from m2_common import require

def unpack(archive,target,maximum):
    require(not target.exists(),'Immutable extraction target exists')
    with tarfile.open(archive) as tf:
        members=tf.getmembers();seen=set();size=0
        for m in members:
            p=PurePosixPath(m.name);size+=m.size
            require(m.isfile() and p.as_posix()==m.name and not p.is_absolute() and
                    '..' not in p.parts and '\\' not in m.name and ':' not in m.name and
                    m.name not in seen and size<=maximum,'Unsafe or excessive archive')
            seen.add(m.name)
        target.mkdir(parents=True)
        for m in members:
            p=target.joinpath(*PurePosixPath(m.name).parts);p.parent.mkdir(parents=True,exist_ok=True)
            with tf.extractfile(m) as src,p.open('xb') as out:shutil.copyfileobj(src,out)

def stop_owned_child(child):
    """Only the retained Popen child; no PID search, descendant guessing or retry."""
    if child.poll() is not None:return 'ALREADY_EXITED'
    child.terminate()
    try:child.wait(timeout=5);return 'TERMINATED'
    except subprocess.TimeoutExpired:
        child.kill();child.wait(timeout=5);return 'KILLED_AFTER_TERMINATE_TIMEOUT'
