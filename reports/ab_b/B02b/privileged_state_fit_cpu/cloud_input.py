"""Use the reviewed one-send private packet migration for an oracle-only input."""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
SOURCE = HERE.parent / 'rgb_context_fit_cpu/cloud_input.py'


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('create', 'observe'))
    operation = parser.parse_args().operation
    spec = importlib.util.spec_from_file_location('oracle_private_input_migration', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.HERE = HERE
    module.WORK = ROOT / '.runtime/ab_b_local_20261110/privileged_state_fit_cpu_001'
    module.REF = 'lotus30/doastra-ab-b-state-oracle-input-20261115-001'
    try:
        print(json.dumps(getattr(module, operation)()))
    except Exception as error:
        print(json.dumps(dict(status='PRIVATE_ORACLE_INPUT_UNVERIFIED', error_type=type(error).__name__)))
        raise SystemExit(1)
