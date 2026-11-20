"""Create only the explicitly owned environment preparation namespace."""
from pathlib import Path
import json
import os
import platform
import sys
import time

base=Path('/content/doastra_can_c1_prepare_v1');base.mkdir()
owner=dict(owner_chat='01a15680-b37d-7193-9190-f5410765f9a7',session='doastra-can-c1-prepare-cpu-20261021',endpoint=os.environ['CAN_C1_ENDPOINT'],epoch=time.time(),python=sys.version,platform=platform.platform(),native_allowed=False)
with (base/'RUNTIME_OWNER.json').open('x') as f:json.dump(owner,f,indent=2);f.flush();os.fsync(f.fileno())
print(json.dumps(owner),flush=True)
