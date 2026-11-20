"""One native/audit child, frozen production functions and no cloud credentials."""
from pathlib import Path
import importlib.util
import json
import os
import sys

from m2_common import read, write, require, sha


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    config = read(sys.argv[1])
    mode = sys.argv[2]
    contract = read(config['contract_path'])
    package = Path(config['package_path'])
    require(sys.flags.optimize == 0,'Optimized assertion-removal mode is not supported')
    for relative, checksum in contract['production_assets'].items():
        path = package / relative
        path.resolve().relative_to(package.resolve())
        require(sha(path) == checksum, 'Frozen production asset drift')
    if mode=='inspect':
        require('mujoco' not in sys.modules and 'torch' not in sys.modules,
                'Non-native payload inspection imported a model/runtime')
        print(json.dumps(dict(status='ACTUAL_PAYLOAD_CHILD_INSPECTION_PASS',
            production_assets=len(contract['production_assets']),registered_new=len(contract['collection_units']),
            native_calls=0,VM_allocations=0)))
        return
    require(sys.platform == 'linux' and sys.flags.optimize == 0
            and os.environ.get('MUJOCO_GL') == 'osmesa', 'Frozen Linux/native flags required')
    sys.path.insert(0, str(package))
    sys.path.insert(0, str(package.parent))
    if mode == 'qualify':
        module = load(config['gate_path'], 'm2_gate')
        status = module.run(package, config['qualification_output'],
                            read(config['observation_contract_path']), float(sys.argv[3]))
        if status != 'PASS_PRODUCTION_OBSERVATION_REPLAY_NOT_DATASET_ADMISSION':
            raise SystemExit(1)
    elif mode == 'unit':
        unit = read(sys.argv[3])
        require(unit in contract['collection_units'], 'Unregistered root request')
        from pusht_r2.worker import one_unit
        require(sha(Path(sys.modules['pusht_r2.worker'].__file__)) ==
                contract['production_assets']['pusht_r2/worker.py'], 'Actual imported producer differs')
        native_config = dict(contract['native_config'], contract_id=contract['contract_id'])
        one_unit(native_config, package, Path(config['raw_work']), Path(config['core_commits']),
                 unit, unit['ordinal'], 1800, 'M2_NEW32_ORIGINAL_PRODUCTION_OBSERVATION',
                 seen_fingerprints=read(config['seen_path']))
    elif mode == 'audit':
        archive, root, output = Path(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
        require(root in [unit['root'] for unit in contract['collection_units']], 'Audit root not registered')
        require(sha(config['auditor_path']) == contract['auditor_sha256'], 'State-specific raw auditor drift')
        audit = load(config['auditor_path'], 'm2_frozen_raw_audit')
        write(output, audit.audit(archive, root, contract['contract_id']))
    else:
        raise ValueError('Unknown owned child mode')


if __name__ == '__main__': main()
