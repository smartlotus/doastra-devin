"""Single-owner Drive persistence with bounded streaming and mount readback."""
from pathlib import Path
import hashlib
import json
import os
import time

BASE=Path('/content/doastra_can_c1_recovery_v3')


def hash_file(p,deadline):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):
            assert time.time()<deadline
            h.update(b)
    return h.hexdigest()


def main():
    c=json.loads((BASE/'CONTRACT.json').read_text());deadline=c['sync_deadline_epoch']
    assert os.path.ismount('/content/drive') and Path('/content/drive/MyDrive').is_dir()
    final=json.loads((BASE/'run/FINAL_RESULT.json').read_text())
    files=[BASE/'CONTRACT.json',BASE/'run/FINAL_RESULT.json']
    files+=sorted(p for p in (BASE/'run').glob('*') if p.is_file() and p.suffix in ('.json','.log') and p.name!='FINAL_RESULT.json' and p.name!='persist_final_artifacts.log')
    if final['status']=='ENVIRONMENT_PACKAGED_STATIC_ONLY':
        archive=BASE/'ENVIRONMENT.tar'
        assert hash_file(archive,deadline)==final['archive']['sha256']
        files.insert(0,archive)
    target=Path(c['drive_directory']);target.relative_to('/content/drive/MyDrive/doastraforgpt')
    target.mkdir(parents=True,exist_ok=True);rows=[]
    for src in files:
        assert time.time()<deadline
        h=hash_file(src,deadline);dest=target/(h+'_'+src.name);part=target/(h+'_'+src.name+'.partial')
        assert not dest.exists() and not part.exists(), 'No implicit retry or overwrite'
        with src.open('rb') as source,part.open('xb') as out:
            for b in iter(lambda:source.read(1024**2),b''):
                assert time.time()<deadline
                out.write(b)
            out.flush();os.fsync(out.fileno())
        assert part.stat().st_size==src.stat().st_size and hash_file(part,deadline)==h
        part.rename(dest)
        rows.append(dict(path=str(dest),bytes=dest.stat().st_size,sha256=h))
    receipt=dict(status='DRIVE_MOUNT_READBACK',epoch=time.time(),files=rows,environment_saved=final['status']=='ENVIRONMENT_PACKAGED_STATIC_ONLY',provider_readback=False,fresh_vm_restore=False)
    with (target/'COMMITTED.json').open('x') as f:json.dump(receipt,f,indent=2);f.flush();os.fsync(f.fileno())
    with (BASE/'run/DRIVE_RECEIPT.json').open('x') as f:json.dump(receipt,f,indent=2);f.flush();os.fsync(f.fileno())
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
