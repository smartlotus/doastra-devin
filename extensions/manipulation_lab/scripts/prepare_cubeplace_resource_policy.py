"""Create a policy only from a real retained measurement; no GPU execution."""
import argparse
import json

from manipulation_lab.storage import ROOT, inside, read_json, file_hash, write_json, digest
from manipulation_lab.cubeplace_resources import policy_from_measurement


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--desktop-reserve-mib', type=float, required=True)
    parser.add_argument('--pressure-limit-percent', type=float, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--measurement', default='.runtime/resource_probes/cubeplace_memory_20261009/RESOURCE_MEASUREMENT.json')
    args = parser.parse_args()
    measurement = inside(args.measurement)
    measured = read_json(measurement)
    from manipulation_lab.operator import fingerprint
    from manipulation_lab.learning import runtime_identity
    if measured['project_code_fingerprint_sha256'] != digest(fingerprint()) or measured['runtime'] != runtime_identity():
        raise ValueError('Measurement code/runtime identity no longer matches')
    policy = policy_from_measurement(measured, measurement_path=measurement.relative_to(ROOT).as_posix(),
                                     measurement_sha256=file_hash(measurement), desktop_reserve_mib=args.desktop_reserve_mib,
                                     pressure_limit_percent=args.pressure_limit_percent)
    if args.execute:
        write_json(ROOT / 'configs/cubeplace_memory_20261009/GPU_ADMISSION_POLICY.json', policy)
    print(json.dumps({'executed': args.execute, 'policy': policy}, indent=2))


if __name__ == '__main__':
    main()
