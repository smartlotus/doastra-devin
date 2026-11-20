"""Admitted target-venv entry; importing does not execute work."""
from pathlib import Path
import sys
from research.pi0_min_train_20261021.storage import Storage
from research.pi0_min_train_20261021.core import write
from .entry import run

if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    result=run(root,root/'RUNTIME_BINDING.json',root/'SCIENCE_CONTRACT.json',Storage(root))
    write(root/'WORKER_RESULT.json',result)
