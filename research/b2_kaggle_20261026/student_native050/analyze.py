"""One retained fresh-student episode: offline native-time stage diagnostic."""
import argparse
from fractions import Fraction
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'reports/b2_kaggle_20261026/student_native050'
U = Fraction(1, 2**53)
DT = Fraction(1, 500)
FLOAT_DT = Fraction.from_float(0.002)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load_module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def time_bound(integration_steps):
    """Exact-rational forward-error bound, independent of observed residuals.

    n nonnegative binary64 additions of stored dt from zero: gamma_n*n*dt_f.
    Add n*abs(dt_f-1/500) for decimal-to-binary representation. Comparison uses
    exact Fraction values, introducing no additional rounded comparison error.
    """
    nu = integration_steps * U
    require(0 <= nu < 1, 'Invalid integration count')
    return nu / (1 - nu) * integration_steps * abs(FLOAT_DT) + integration_steps * abs(FLOAT_DT - DT)


def validate_time(values, controls):
    require(type(controls) is int and 0 <= controls <= 240, 'Controls outside original scope')
    require(len(values) == controls + 1, 'Missing or extra frame')
    rows = []
    for index, value in enumerate(values):
        require(type(value) is float and math.isfinite(value), 'Finite binary64 times required')
        if index:
            require(value > values[index - 1], 'Repeated or reversed time')
        n = 250 + 50 * index
        residual = abs(Fraction.from_float(value) - n * DT)
        bound = time_bound(n)
        require(residual <= bound, 'Time not on source-derived integration grid')
        rows.append(dict(control_index=index, integration_step=n, raw_time=value,
                         elapsed_time=value-values[0], nominal_control_time=index/10,
                         absolute_error_seconds=float(residual), bound_seconds=float(bound)))
    return rows


def stages(core, arrays, controls, spec):
    timeline = validate_time(arrays['time'], controls)
    # A separately named analytical axis, not rewritten source/elapsed time.
    # Stage predicates depend on accepted frame order and fixed sample counts.
    indexed = {**arrays, 'time': [row['nominal_control_time'] for row in timeline]}
    result = core.predicates(indexed, controls, spec)
    require(result['status'] == 'VALID', 'Invalid stage Truth: '+result['reason'])
    events = {}
    for key, value in result.items():
        if key.startswith('first_') and key.endswith('_frame') and value is not None:
            events[key] = timeline[value]
    return result, timeline, events


def analyze():
    import numpy as np
    intake = load_module('parent049', 'research/b2_kaggle_20261026/student_parent049/receive.py')
    parent = intake.inspect()  # Original commit/receipt/source checks; never old process().
    core = load_module('stage050_core', parent['processor']['path'])
    native = parent['archive_members']['NATIVE_CONTRACT.json']['value']
    worker = parent['archive_members']['native/WORKER_RESULT.json']['value']
    episode = parent['original_episode']
    source_root = ROOT / '.runtime/b1_remaining_20261024/integration003/package/native_source'
    evidence = {}
    for name in ('lab/src/manipulation_lab/env.py', 'lab/src/manipulation_lab/specs.py'):
        path = source_root / name
        raw = path.read_bytes()
        require(sha(raw) == native['source_files'][name]['sha256'], 'Native source changed')
        evidence[path.relative_to(ROOT).as_posix()] = sha(raw)
    worker_path = ROOT / 'research/b1_formal30_20261024/native_worker.py'
    require(sha(worker_path.read_bytes()) == native['worker_sha256'], 'Native worker changed')
    evidence[worker_path.relative_to(ROOT).as_posix()] = native['worker_sha256']
    require(native['task_spec']['control_hz'] == 10 and native['reset_caps']['mj_step'] == 250
            and native['step_caps']['mj_step'] == 50, 'Native timing contract differs')
    require(worker['status'] == 'STUDENT_TRACE_COMMITTED' and worker['error'] is None
            and not worker['calls']['unknown'], 'Incomplete native accounting')
    n = episode['accepted_controls']
    require(worker['calls']['confirmed']['mj_step'] == 250 + 50*n, 'Integration count differs')
    require(worker['calls']['confirmed']['accepted_controls'] == n, 'Control count differs')
    model = next(m for m in parent['six_models'] if m['model_id'] == 'dose30_seed886101')
    package = ROOT / model['package']
    manifest = json.loads((package / 'manifest.json').read_bytes())
    observation_refs = {}
    for name in ('TASK_CONTRACT.json', 'RECIPE.json', 'STATS.json', 'TRAINING_CONTRACT.json',
                 'frozen_model/vendor_data.py', 'frozen_model/control_memory.py'):
        raw = (package / name).read_bytes()
        expected = next(a['sha256'] for a in manifest['assets'] if a['relative_path'] == name)
        require(sha(raw) == expected, 'Observation identity changed: '+name)
        observation_refs[(package / name).relative_to(ROOT).as_posix()] = expected
    training = json.loads((package / 'TRAINING_CONTRACT.json').read_bytes())
    task = json.loads((package / 'TASK_CONTRACT.json').read_bytes())
    require(task['spec'] == native['task_spec'] and task['environment'] ==
            native['source_files']['lab/src/manipulation_lab/env.py']['sha256'], 'Task identity differs')
    require(training['data_contract'] == native['data_contract_id'] and
            training['checkpoint_sha256'] == episode['checkpoint_sha256'] and
            training['seed'] == 886101 and training['dose'] == 30, 'Fresh training lineage differs')
    with tarfile.open(ROOT / parent['source_archive']['path'], 'r:') as tar:
        raw = tar.extractfile('native/trace.npz').read()
    require(sha(raw) == episode['trace_sha256'], 'Trace changed after source reception')
    with np.load(io.BytesIO(raw), allow_pickle=False) as trace:
        require(trace['time'].dtype == np.dtype('float64'), 'Original clock is not binary64')
        require({'observation.images.cam_top', 'observation.images.cam_side'} <= set(trace.files), 'Dual observation missing')
        arrays = {key: trace[key].tolist() for key in (*core.FIELDS, 'time')}
        initial = dict(object_pose=trace['object_pose'][0].tolist(), goal_pose=trace['goal_pose'][0].tolist(),
                       robot_q=trace['observation.state'][0].tolist(), ee_pose=trace['ee_pose'][0].tolist())
    recorded = parent['archive_members']['native/INITIAL_STATE.json']['value']
    require(initial['object_pose'] == recorded['actual_object_pose'] and
            initial['goal_pose'] == recorded['actual_goal_pose'] and initial['robot_q'] == recorded['joints'],
            'Observed initial-state binding differs')
    result, timeline, events = stages(core, arrays, n, native['task_spec'])
    require(result['full_success'] == episode['full_success'] and
            result['historical_lifted'] == episode['lifted'], 'Stage/original outcome mismatch')
    registration_raw = (ROOT / intake.REGISTRY).read_bytes()
    require(sha(registration_raw) == parent['sources'][intake.REGISTRY]['sha256'], 'Registration changed')
    registration = json.loads(registration_raw)
    require(registration['optimizer_seeds'] == [886101, 886102, 886103], 'Fresh seed registration differs')
    binding = dict(fresh_data_contract_id=native['data_contract_id'],
        fresh_registration_contract_id=registration['contract_id'],
        fresh_registration_schema=registration['schema'], legacy_campaign_mapping_claimed=False,
        fresh_registration=parent['sources'][intake.REGISTRY], registration_path=intake.REGISTRY,
        model_id=model['model_id'], dose=training['dose'], optimizer_seed=training['seed'],
        checkpoint_sha256=episode['checkpoint_sha256'], model_sha256=episode['model_sha256'],
        root=episode['root'], split=episode['split'], source_archive=parent['source_archive'],
        native_contract_sha256=episode['contract_sha256'], original_episode_sha256=parent['archive_members']['native/episode.json']['sha256'],
        original_trace_sha256=episode['trace_sha256'], observed_initial_state=initial,
        observed_initial_state_sha256=sha(core.packed(initial)),
        initial_state_scope='Recorded object/goal/robot/EE frame0, not full simulator integration state',
        observation_identity_refs=observation_refs,
        observation_identity_sha256=sha(core.packed(observation_refs)),
        observation_scope='Frozen dual RGB128/joint6 + reset-known goalXY + past accepted-command memory; no Truth policy input')
    return dict(status='RETAINED_NATIVE_STUDENT_STAGE_DIAGNOSTIC', binding=binding,
        original_episode_unchanged=episode, legacy_result=parent['legacy_predicates_on_original_time'],
        native_time_policy=dict(integration_dt='1/500 second', binary64_unit_roundoff='2^-53',
            settle_steps=250, steps_per_control=50, evidence=evidence,
            formula='gamma_n*n*abs(float64(0.002)) + n*abs(float64(0.002)-1/500); gamma_n=n*u/(1-n*u)',
            maximum_bound_seconds=float(time_bound(250+50*n)),
            justification='Nonnegative binary64 repeated-addition forward bound plus dt representation error; exact rational comparison; not fitted to observed errors',
            raw_time_changed=False, elapsed_definition='raw_time[i]-raw_time[0]; no rounding',
            predicate_axis='Separate nominal accepted-control index/10 after raw-time validation; never claimed as original time'),
        timeline=timeline, stage_result=result, event_physical_times=events,
        reused_predicates=parent['processor'], task_spec=native['task_spec'],
        other_five_models='No complete native student trajectory established in indexed lineage',
        old_ledger_modified=False, external_admission=False, new_student_trial=False,
        authorization='Root delegated finite offline analysis under USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',
        training=0, simulation=0, provider_calls=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    target = p.parse_args().output.resolve()
    target.relative_to(OUT.resolve())
    require(not target.exists(), 'Refuse overwrite')
    result = analyze()
    raw = json.dumps(result, indent=2, ensure_ascii=False).encode('utf8')
    require(len(raw) < 1024**2, 'Diagnostic output cap')
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as out:
        out.write(raw)
    print(json.dumps(dict(status=result['status'], stages=result['stage_result'], output=str(target))))


if __name__ == '__main__':
    main()
