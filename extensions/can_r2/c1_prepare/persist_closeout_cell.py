from pathlib import Path
import hashlib
import json
import os
import shutil
import time

base=Path('/content/doastra_can_c1_prepare_v1')
lock=base/'dependency_revision/lock_finalization/LOCK_RESULT.json'
root=Path('/content/drive/MyDrive')
result=dict(epoch=time.time(),lock=json.loads(lock.read_text()),drive='NOT_MOUNTED',environment_saved=False)
if root.is_dir() and os.path.ismount('/content/drive'):
    dest=root/'doastraforgpt/can_r2_20261020/c1_prepare_20261021_small_closeout'
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    for src in (base/'PREPARATION_EVIDENCE.zip',lock):
        target=dest/src.name
        assert not target.exists()
        shutil.copyfile(src,target)
        h=hashlib.sha256(src.read_bytes()).hexdigest()
        assert hashlib.sha256(target.read_bytes()).hexdigest()==h
        rows.append(dict(path=str(target),bytes=target.stat().st_size,sha256=h))
    result.update(drive='DRIVE_MOUNT_READBACK_SMALL_EVIDENCE_ONLY',files=rows)
print(json.dumps(result,indent=2))
