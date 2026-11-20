"""Capacity/pressure decisions; calibration must be supplied by the caller."""
import math


def policy_from_measurement(measured, *, measurement_path, measurement_sha256,
                            desktop_reserve_mib, pressure_limit_percent, overhead_fraction=.2):
    """Derive a conservative capacity estimate without claiming empirical optimizer-state coverage."""
    if measured.get('schema') != 'cubeplace-memory-resource-probe-v1' or measured.get('optimizer_updates') != 0:
        raise ValueError('Expected bounded synthetic engineering measurement')
    baseline = measured.get('baseline_samples', [])
    combined = measured.get('act_and_renderer_samples', [])
    if len(baseline) < 3 or len(combined) < 3 or measured.get('renderer_shape') != [2, 128, 128, 3]:
        raise ValueError('Combined ACT/renderer measurement is incomplete')
    for sample in baseline + combined:
        if not all(type(sample.get(k)) in (int, float) and math.isfinite(sample[k]) and sample[k] >= 0
                   for k in ('free_mib', 'total_mib', 'utilization_percent')):
            raise ValueError('Invalid device memory measurement')
    if (not all(type(x) in (int, float) and math.isfinite(x) for x in (desktop_reserve_mib, pressure_limit_percent, overhead_fraction))
            or desktop_reserve_mib <= 0 or not 0 < pressure_limit_percent <= 100 or not 0 <= overhead_fraction <= 1):
        raise ValueError('Invalid engineering capacity policy')
    for key in ('peak_reserved_bytes', 'adam_moment_bytes_estimate'):
        if type(measured.get(key)) not in (int, float) or not math.isfinite(measured[key]) or measured[key] < 0:
            raise ValueError('Missing measured/estimated tensor capacity')
    device_delta = max(0., max(s['free_mib'] for s in baseline) - min(s['free_mib'] for s in combined))
    tensor_peak = measured['peak_reserved_bytes'] / 1024 ** 2
    moments = measured['adam_moment_bytes_estimate'] / 1024 ** 2
    capacity = max(device_delta, tensor_peak) + moments
    return {'schema': 'cubeplace-gpu-admission-policy-v1', 'measurement_path': measurement_path,
            'measurement_sha256': measurement_sha256,
            'required_free_mib': math.ceil(capacity * (1 + overhead_fraction) + desktop_reserve_mib),
            'pressure_limit_percent': pressure_limit_percent,
            'renderer_capacity_basis': {'device_delta_mib': device_delta, 'pytorch_peak_reserved_mib': tensor_peak,
                                        'adam_moments_mib_estimate': moments, 'overhead_fraction': overhead_fraction},
            'desktop_margin_basis': {'reserve_mib': desktop_reserve_mib, 'selection': 'explicit engineering parameter; not a scientific gate'},
            'limitation': 'Conservative short-probe estimate; optimizer moments analytical, telemetry includes desktop noise; not full training peak proof'}


def validate_policy(profile_path):
    """Check retained measurement and recompute policy without sampling or allocating GPU."""
    from .storage import ROOT, inside, read_json, file_hash, digest
    from .runtime import Blocked
    profile = read_json(inside(profile_path))
    if profile.get('schema') != 'cubeplace-gpu-admission-policy-v1':
        raise Blocked('Missing calibrated CubePlace GPU admission policy')
    measurement = inside(profile['measurement_path'])
    if file_hash(measurement) != profile['measurement_sha256']:
        raise Blocked('CubePlace GPU calibration bytes changed')
    measured = read_json(measurement)
    if not measured.get('synthetic') or measured.get('optimizer_updates') != 0:
        raise Blocked('Unexpected resource measurement provenance')
    if measured.get('config_sha256') != file_hash(ROOT / 'configs/cubeplace_memory_20261009/B_seed886101.json'):
        raise Blocked('GPU calibration training recipe changed')
    from .operator import fingerprint
    from .learning import runtime_identity
    if measured.get('project_code_fingerprint_sha256') != digest(fingerprint()) or measured.get('runtime') != runtime_identity():
        raise Blocked('GPU calibration code/runtime identity differs from current worker')
    # A renderer bound is separate from the synthetic ACT allocation probe.
    if not profile.get('renderer_capacity_basis') or not profile.get('desktop_margin_basis'):
        raise Blocked('GPU policy needs renderer capacity and desktop margin evidence')
    derived = policy_from_measurement(measured, measurement_path=profile['measurement_path'],
                                     measurement_sha256=profile['measurement_sha256'],
                                     desktop_reserve_mib=profile['desktop_margin_basis']['reserve_mib'],
                                     pressure_limit_percent=profile['pressure_limit_percent'],
                                     overhead_fraction=profile['renderer_capacity_basis']['overhead_fraction'])
    if profile != derived:
        raise Blocked('GPU policy differs from retained measurement derivation')
    return profile


def calibrated_preflight(profile_path, *, inventory):
    """Validate a measured policy and sample telemetry; never stop another owner."""
    from .storage import inside, file_hash
    profile = validate_policy(profile_path)
    return {'policy_sha256': file_hash(inside(profile_path)), **probe_capacity(profile, inventory=inventory)}


def probe_capacity(profile, *, inventory):
    """Shared telemetry/ownership check for validated capacity evidence."""
    from .runtime import Blocked, is_observer
    import subprocess
    import time
    conflicts = [r['pid'] for r in inventory if r.get('command') and not is_observer(r['command'])
                 and any(k in ' '.join(r['command']).lower() for k in ('spatial', 'train', 'eval', 'n9', 'manipulation_lab'))]
    if conflicts:
        raise Blocked(f'Exclusive experiment process conflict: {conflicts}')
    if any(not r.get('command') for r in inventory):
        raise Blocked('Cannot verify Python process ownership for resource admission')
    samples = []
    for index in range(3):
        raw = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=memory.free,utilization.gpu',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True,
                             timeout=10, check=True)
        parts = raw.stdout.strip().splitlines()[0].split(',')
        if len(parts) != 2:
            raise Blocked('Invalid GPU capacity telemetry')
        samples.append({'free_mib': float(parts[0]), 'utilization_percent': float(parts[1])})
        if index < 2:
            time.sleep(.25)
    decision = admission(samples, required_free_mib=profile['required_free_mib'],
                         pressure_limit_percent=profile['pressure_limit_percent'])
    if not decision['allowed']:
        raise Blocked('CubePlace GPU admission: ' + decision['reason'])
    return {'samples': samples, **decision}


def admission(samples, *, required_free_mib, pressure_limit_percent, exclusive_owner=None):
    if exclusive_owner is not None:
        return {'allowed': False, 'reason': 'exclusive_task_conflict', 'owner': exclusive_owner}
    if (type(required_free_mib) not in (int, float) or not math.isfinite(required_free_mib) or required_free_mib <= 0
            or type(pressure_limit_percent) not in (int, float) or not 0 < pressure_limit_percent <= 100):
        raise ValueError('A calibrated capacity and pressure policy is required')
    if len(samples) < 3:
        return {'allowed': False, 'reason': 'telemetry_window_incomplete'}
    for sample in samples:
        for field in ('free_mib', 'utilization_percent'):
            value = sample.get(field)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                return {'allowed': False, 'reason': 'telemetry_unavailable'}
        if sample['utilization_percent'] > 100:
            return {'allowed': False, 'reason': 'telemetry_invalid'}
    if min(s['free_mib'] for s in samples) < required_free_mib:
        return {'allowed': False, 'reason': 'insufficient_capacity'}
    if all(s['utilization_percent'] >= pressure_limit_percent for s in samples):
        return {'allowed': False, 'reason': 'sustained_compute_pressure'}
    return {'allowed': True, 'reason': 'capacity_available_desktop_coexistence_allowed',
            'minimum_free_mib': min(s['free_mib'] for s in samples)}
