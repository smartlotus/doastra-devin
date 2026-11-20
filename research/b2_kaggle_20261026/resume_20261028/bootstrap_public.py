"""Generate only the public B2 binding via the original receipt consumer.

No credential or provider operation. Requires the original actual READBACK.
Root must reconcile/produce that receipt through existing bootstrap_route first.
"""
import hashlib
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'reports/b2_kaggle_20261026/launch011_root_reentry001/bootstrap_route.py'
OUT = ROOT / 'reports/b2_kaggle_20261026/resume_20261028/revision002'
RECEIPT = ROOT / '.runtime/b2_kaggle_20261026/launch011/bootstrap_input001/private/READBACK.json'


def main():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != 'a8efc3ba4ad58e7790df9647701c6426b92dc581d162afb253977c98d5f4c6ce':
        raise ValueError('ORIGINAL_BOOTSTRAP_ROUTE_CHANGED')
    if not RECEIPT.is_file():
        raise FileNotFoundError('ACTUAL_B2_PRIVATE_READBACK_REQUIRED: ' + str(RECEIPT))
    spec = importlib.util.spec_from_file_location('b2_resume_public_binding_only', SOURCE)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    original.HERE = OUT
    OUT.mkdir(parents=True, exist_ok=True)
    previous = sys.argv
    try:
        sys.argv = [str(SOURCE), 'public-binding']
        original.main()
    finally:
        sys.argv = previous


if __name__ == '__main__':
    main()
