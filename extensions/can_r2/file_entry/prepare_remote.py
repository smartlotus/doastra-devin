"""Cell-safe ownership/path setup only; no learner or native import."""
from pathlib import Path
import json
import os
import platform
import sys
import time

base=Path('/content/doastra_can_r2/file_entry_v1')
base.mkdir(parents=True)
owner=dict(owner_chat='01a15680-b37d-7193-9190-f5410765f9a7',
           session='doastra-can-r2-file-entry-cpu-20261020',endpoint=os.environ['CAN_C0_ENDPOINT'],
           purpose='Two standalone CPU Status/refusal conditions only',epoch=time.time(),
           python=sys.version,platform=platform.platform(),native_allowed=False)
with (base/'RUNTIME_OWNER.json').open('x') as f:
    json.dump(owner,f,indent=2);f.flush();os.fsync(f.fileno())
print(json.dumps(owner,indent=2))
