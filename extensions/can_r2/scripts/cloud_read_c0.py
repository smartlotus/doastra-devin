"""Read the failed CPU ingress only; no import, worker restart or native calls."""
import json
import os
from pathlib import Path
import platform
import sys

root = Path('/content/doastra_can_r2/c0_v1')
print(json.dumps(dict(scope='READ_ONLY_C0_FORENSIC_NO_RETRY', root_exists=root.exists(),
      files=[dict(name=p.name, bytes=p.stat().st_size) for p in root.iterdir()] if root.exists() else [],
      python=platform.python_version(), platform=platform.platform(),
      mujoco_imported='mujoco' in sys.modules,
      expected_script_exists=Path('/content/doastra_can_r2/cloud_c0.py').exists(),
      pid=os.getpid()), indent=2))
