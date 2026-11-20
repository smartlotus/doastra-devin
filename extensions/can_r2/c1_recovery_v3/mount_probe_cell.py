from pathlib import Path
import hashlib
import json
import os
import time

assert os.path.ismount('/content/drive') and Path('/content/drive/MyDrive').is_dir()
root=Path('/content/drive/MyDrive/doastraforgpt/can_r2_20261020/c1_recovery_v3_20261021')
root.mkdir(parents=True,exist_ok=True)
raw=b'Can C1 recovery V3: actual Drive write and same-mount readback; no native calls.\n'
p=root/'MOUNT_PROBE.txt'
with p.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
assert p.read_bytes()==raw
print(json.dumps(dict(status='MOUNT_AND_SMALL_WRITE_READBACK_PASS',epoch=time.time(),path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),provider_readback=False)))
