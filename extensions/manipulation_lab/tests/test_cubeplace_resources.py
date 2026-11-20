from manipulation_lab.cubeplace_resources import admission


def test_nonzero_desktop_and_transient_peak_are_not_exclusive_conflicts():
    samples = [{'free_mib': 8000, 'utilization_percent': n} for n in (5, 90, 7)]
    policy = {'required_free_mib': 2000, 'pressure_limit_percent': 80}
    assert admission(samples, **policy)['allowed']
    assert not admission(samples, **policy, exclusive_owner='another_run')['allowed']
    assert admission([{'free_mib': 8000, 'utilization_percent': 95}] * 3, **policy)['reason'] == 'sustained_compute_pressure'
    assert admission([{'free_mib': 500, 'utilization_percent': 0}] * 3, **policy)['reason'] == 'insufficient_capacity'
    assert admission([{'free_mib': None, 'utilization_percent': 0}] * 3, **policy)['reason'] == 'telemetry_unavailable'


def test_changed_calibration_is_rejected_before_telemetry(tmp_path, monkeypatch):
    import json
    import pytest
    from manipulation_lab import storage
    from manipulation_lab.cubeplace_resources import calibrated_preflight
    monkeypatch.setattr(storage, 'inside', lambda p: p)
    measurement = tmp_path / 'measurement.json'
    measurement.write_text('{}')
    profile = tmp_path / 'policy.json'
    profile.write_text(json.dumps({'schema': 'cubeplace-gpu-admission-policy-v1',
                                  'measurement_path': str(measurement), 'measurement_sha256': 'wrong'}))
    with pytest.raises(RuntimeError, match='calibration bytes changed'):
        calibrated_preflight(profile, inventory=[])


def test_policy_requires_renderer_measurement_and_retains_estimate_basis():
    import pytest
    from manipulation_lab.cubeplace_resources import policy_from_measurement
    sample = {'free_mib': 7000, 'total_mib': 8000, 'utilization_percent': 3}
    measurement = {'schema': 'cubeplace-memory-resource-probe-v1', 'optimizer_updates': 0,
                   'baseline_samples': [sample] * 3, 'act_and_renderer_samples': [{**sample, 'free_mib': 6000}] * 3,
                   'renderer_shape': [2, 128, 128, 3], 'peak_reserved_bytes': 512 * 1024 ** 2,
                   'adam_moment_bytes_estimate': 100 * 1024 ** 2}
    options = {'measurement_path': 'fixture', 'measurement_sha256': 'fixture',
               'desktop_reserve_mib': 500, 'pressure_limit_percent': 90}
    policy = policy_from_measurement(measurement, **options)
    assert policy['required_free_mib'] == 1820
    assert policy['renderer_capacity_basis']['adam_moments_mib_estimate'] == 100
    measurement['act_and_renderer_samples'] = []
    with pytest.raises(ValueError, match='incomplete'):
        policy_from_measurement(measurement, **options)


def test_policy_derivation_is_rechecked_without_gpu_queries(tmp_path, monkeypatch):
    import json
    import pytest
    from manipulation_lab import storage, operator, learning
    from manipulation_lab.cubeplace_resources import policy_from_measurement, validate_policy
    monkeypatch.setattr(storage, 'inside', lambda p: p)
    monkeypatch.setattr(operator, 'fingerprint', lambda: {})
    monkeypatch.setattr(learning, 'runtime_identity', lambda: {})
    sample = {'free_mib': 7000, 'total_mib': 8000, 'utilization_percent': 3}
    measured = {'schema': 'cubeplace-memory-resource-probe-v1', 'synthetic': True, 'optimizer_updates': 0,
                'baseline_samples': [sample] * 3, 'act_and_renderer_samples': [{**sample, 'free_mib': 6000}] * 3,
                'renderer_shape': [2, 128, 128, 3], 'peak_reserved_bytes': 512 * 1024 ** 2,
                'adam_moment_bytes_estimate': 100 * 1024 ** 2,
                'project_code_fingerprint_sha256': storage.digest({}), 'runtime': {},
                'config_sha256': storage.file_hash(storage.ROOT / 'configs/cubeplace_memory_20261009/B_seed886101.json')}
    measurement = tmp_path / 'measurement.json'
    measurement.write_text(json.dumps(measured))
    policy = policy_from_measurement(measured, measurement_path=str(measurement), measurement_sha256=storage.file_hash(measurement),
                                     desktop_reserve_mib=500, pressure_limit_percent=90)
    path = tmp_path / 'policy.json'
    path.write_text(json.dumps(policy))
    assert validate_policy(path) == policy
    policy['required_free_mib'] = 1
    path.write_text(json.dumps(policy))
    with pytest.raises(RuntimeError, match='differs from retained measurement'):
        validate_policy(path)
