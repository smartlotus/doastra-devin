"""Use existing ABI-matched host NumPy with the existing Kaggle SDK venv.

No installation, authentication or provider call on import. No submit command:
Can's live stop route still needs integration before the frozen save function.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
SDK = ROOT / '.runtime/kaggle_adapter_20261024/venv'


def actions():
    if Path(sys.prefix).resolve() != SDK.resolve():
        raise RuntimeError('Run with the existing Kaggle SDK venv interpreter')
    # venv and base interpreter share an ABI by construction; do not add paths
    # from an unrelated interpreter or alter global/user site configuration.
    base_site = Path(sys.base_prefix) / 'Lib/site-packages'
    if not (base_site / 'numpy/__init__.py').is_file():
        raise RuntimeError('Existing base-interpreter NumPy unavailable')
    if str(base_site) not in sys.path:
        sys.path.append(str(base_site))
    import numpy
    sdk_spec = importlib.util.find_spec('kaggle')
    if not Path(numpy.__file__).resolve().is_relative_to(base_site.resolve()):
        raise RuntimeError('Unexpected NumPy import identity')
    if sdk_spec is None or not Path(sdk_spec.origin).resolve().is_relative_to(SDK.resolve()):
        raise RuntimeError('Existing SDK must retain import precedence')
    from research.can_kaggle_20261026.runtime012_stage import root_actions
    return root_actions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['check', 'create', 'readback'])
    args = parser.parse_args()
    can = actions()
    if args.action == 'check':
        result = can.check()
        print(json.dumps(dict(status=result['status'], files=len(result['files']),
            expected_mounts=result['expected_mounts'], submit_admitted=False,
            numpy_path=sys.modules['numpy'].__file__, python=sys.executable)))
        return
    from research.kaggle_adapter_20261024.account import authenticated_api
    api = authenticated_api()
    print(json.dumps(can.create_once(api) if args.action == 'create' else can.input_readback(api)))


if __name__ == '__main__':
    main()
