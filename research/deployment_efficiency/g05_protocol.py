"""G05 protocol document: schema, strict validation, digest, source closure.

``G05-LIGHTWEIGHT-PARAM-COMPRESSION-V1`` is the single registered source of
truth for the compact-policy arm: the student architecture and size budget, the
input contract (which must not be weaker than the teacher's), the fixed-target
teacher-cache rule, the BC_ONLY/DISTILLED training spec, the evaluation plan
and the acceptance gates. Report and admission code reads the thresholds from
here; nothing may carry a second hard-coded copy.

Unknown fields reject and missing fields reject, so a drifted document can never
be read as an older protocol. The digest is the canonical-JSON SHA256 of the
validated document and every dispatch authorization binds to it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Bytes a G05 run depends on. The G02-G04 closure in P_EVAL_V2 / G04_FEWSTEP_*
#: is deliberately NOT reused or rewritten: those documents stay verifiable
#: against the module bytes they pinned, and G05 pins its own set.
SOURCE_CLOSURE_FILES = (
    'research/deployment_efficiency/__init__.py',
    'research/deployment_efficiency/protocol.py',
    'research/deployment_efficiency/execution.py',
    'research/deployment_efficiency/analysis.py',
    'research/deployment_efficiency/latency_benchmark.py',
    'research/deployment_efficiency/fixed_policy_eval.py',
    'research/deployment_efficiency/g03_runner.py',
    'research/deployment_efficiency/g05_protocol.py',
    'research/deployment_efficiency/g05_contract.py',
    'research/deployment_efficiency/g05_data.py',
    'research/deployment_efficiency/g05_student.py',
    'research/deployment_efficiency/g05_teacher_cache.py',
    'research/deployment_efficiency/g05_train.py',
    'research/deployment_efficiency/g05_resume_probe.py',
    'research/deployment_efficiency/g05_probe.py',
    'research/deployment_efficiency/g05_rollout.py',
    'research/deployment_efficiency/g05_eval.py',
    'research/deployment_efficiency/g05_report.py',
    'research/deployment_efficiency/g05_accept.py',
    'research/deployment_efficiency/_g05_backbone_hash.py',
    'research/deployment_efficiency/_g05_norm_parity_probe.py',
    'research/deployment_efficiency/_g05_cache_shape_audit.py',
    'src/spatial/core.py',
    'src/spatial/backend.py',
    'src/spatial/student_data.py',
)

REQUIRED_TOP_LEVEL = frozenset({
    'schema', 'protocol_id', 'protocol_version', 'created_utc', 'task',
    'objective', 'claims', 'information_contract', 'teacher', 'normalization',
    'student', 'cache', 'training', 'evaluation', 'budget', 'admission',
    'freshness', 'seed_policy', 'prohibitions', 'source_closure', 'notes',
})
#: Optional top-level blocks. ``serving_contract`` is absent from the historical
#: G05 document and mandatory for the G05R serving-repair identity, so the allowed
#: set is wider than the required set: a legacy document must keep validating
#: byte-for-byte, and a repair document may not omit the block it exists to fix.
OPTIONAL_TOP_LEVEL = frozenset({'serving_contract', 'served_cache', 'pilot'})
ALLOWED_TOP_LEVEL = REQUIRED_TOP_LEVEL | OPTIONAL_TOP_LEVEL

#: The serving-repair identity. G05-F scored the compact students through an
#: execution path that did not implement the contract the protocol registered:
#: the closed loop never pushed a new observation into the two-frame history, and
#: it executed only the first lane of every generated chunk instead of the
#: registered six. This identity re-registers the same teacher, data, student
#: architecture and acceptance gates with the serving contract written down, so
#: the repair is auditable and the historical round stays untouched.
REPAIR_PROTOCOL_ID = 'G05R-SERVING-CONTRACT-REPAIR-V1'
REPAIR_PROTOCOL_VERSION = 2
REPAIR_SCHEMA = 'g05-lightweight-compression-protocol-v1'

# ------------------------------------------------------------ serving contract
# One source of truth for the closed-loop serving semantics. The teacher numbers
# are LeRobot 0.4.4's own: ``observation_delta_indices = range(1 - n_obs_steps, 1)``
# and ``action_delta_indices = range(1 - n_obs_steps, 1 - n_obs_steps + horizon)``,
# while ``generate_actions`` keeps ``full[n_obs_steps-1 : n_obs_steps-1+n_action_steps]``
# and ``select_action`` refills the action queue only when it is empty. The
# student emits its chunk in absolute episode time (lane 0 is the action for the
# current step), so its served slice starts at lane 0.
SERVING_CONTRACT_VERSION = 2
SERVING_HISTORY_UPDATE_RULE = 'push_the_new_observation_before_every_planning_call'
SERVING_HISTORY_FILL_RULE = 'replicate_the_oldest_frame_until_n_obs_steps'
SERVING_HISTORY_WINDOW_RULE = 'last_n_obs_steps_pushed_frames'
SERVING_QUEUE_MODE = 'action_queue'
SERVING_GENERATION_TRIGGER = 'plan_only_when_the_action_queue_is_empty'
SERVING_TEACHER_SLICE_RULE = ('lerobot_generate_actions_keeps_'
                              'full[n_obs_steps-1:n_obs_steps-1+n_action_steps]')
SERVING_KD_TARGET_RULE = 'teacher_served_lane_k := teacher_raw_full[n_obs_steps-1+k]'
SERVING_REPLAY_RULE = 'no_retraining; existing checkpoints re-scored under the repaired contract'
#: The aligned mixture loss identity. Not registered by the G05R repair identity
#: (whose DISTILLED arm must stay the arm the frozen checkpoints were trained
#: under); the G05R2 identity registers it, per ``prohibitions.single_factor_versions``.
ALIGNED_KD_LOSS = 'aligned_kd_executed_lanes_plus_full_horizon_bc'
LEGACY_KD_LOSS = 'weighted_smooth_l1_masked_expert_and_teacher'

#: The aligned-KD identity. Only this identity may register the aligned loss, and
#: only after the serving repair (G05R) and the target-alignment audit exist.
ALIGNED_PROTOCOL_ID = 'G05R2-ALIGNED-KD-V1'
ALIGNED_PROTOCOL_VERSION = 3

#: The pilot is not cleared by a falling loss. These four evidence items must all
#: exist and pass before a second seed or the full budget may be spent; the
#: clearance tool writes the receipt the training entry refuses to run without.
PILOT_EVIDENCE_ITEMS = (
    'held_out_episode_prediction_metric',
    'aligned_executable_six_metric',
    'development_closed_loop_prefix',
    'serving_contract_integration_test',
)
PILOT_CLEARANCE_RULE = ('all four evidence items measured and passing; loss descent alone '
                        'is not clearance')
SERVED_TARGETS_SHAPE_RULE = '[N, executed_chunk_length, 2]'
SERVING_CONTRACT_TEST_MODULE = 'tests/deployment_efficiency/test_g05r_serving_contract.py'
#: The served-equivalence check compares the aligned slice of the raw teacher sample
#: against what the real serving path returns. Its tolerance is registered *before*
#: the check runs: choosing it after seeing the number would make the check
#: unfalsifiable, and widening it later is exactly the move this rule forbids.
SERVED_EQUIVALENCE_CLAIM = 'teacher_aligned6 == teacher_served6 under the same fixed RNG'
SERVED_EQUIVALENCE_TOLERANCE = 'bit_identical'
SERVED_EQUIVALENCE_MAX_ABS_DIFF_M = 0.0
SERVED_EQUIVALENCE_FROZEN_BEFORE = 'the served-equivalence check runs'
SERVED_EQUIVALENCE_ON_MISMATCH = ('an implementation finding to explain; the tolerance may '
                                  'not be widened after seeing the number')
SERVING_CONTRACT_TESTS = {
    'observation_history': f'{SERVING_CONTRACT_TEST_MODULE}::ObservationHistoryContract',
    'action_execution': f'{SERVING_CONTRACT_TEST_MODULE}::SixActionExecutionContract',
    'time_origin': f'{SERVING_CONTRACT_TEST_MODULE}::TimeOriginContract',
}
SERVING_PROPRIOCEPTION = {
    'images': 'two_frame_history',
    'state': 'current_frame_only',
    'information_parity_with_teacher': False,
    'note': 'the student receives the same two frames and the same five width state '
            'vector as the teacher, but only the current frame of proprioception; the '
            'teacher conditions on both queued frames. The earlier "identical '
            'information contract" wording overstated this and is corrected here '
            'instead of silently shipping a claim the code does not implement',
}

#: Registered evaluation order. The set below is for membership tests; anything
#: written into the document must come from this tuple. Iterating a frozenset of
#: strings yields a hash-seed dependent order, which would make the protocol
#: digest irreproducible across processes and break the hash binding the whole
#: protocol depends on.
CONDITION_ORDER = ('home', 'joint_x_m020', 'joint_x_p020', 'joint_y_m020',
                   'joint_y_p020')
CONDITION_IDS = frozenset(CONDITION_ORDER)
ARMS = frozenset({'BC_ONLY', 'DISTILLED'})
CACHE_MODES = frozenset({'seeded_stochastic', 'frozen_noise_single_draw'})
VISION_BACKBONES = frozenset({'resnet18_imagenet'})


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def sha256_file(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def source_closure(root=None):
    root = Path(root) if root else ROOT
    return {name: sha256_file(root / name) for name in SOURCE_CLOSURE_FILES
            if (root / name).is_file()}


def check_source_closure(closure, root=None):
    """Re-hash the closure against disk; returns the drifted/missing names."""
    root = Path(root) if root else ROOT
    drifted = []
    for name, expected in closure.items():
        path = root / name
        if not path.is_file() or sha256_file(path) != expected:
            drifted.append(name)
    return drifted


def _positive_int(doc, key, value, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f'{key} must be an integer')
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f'{key} must be positive')


def serving_slice_student(protocol):
    """Lanes of one student chunk that the closed loop is allowed to execute.

    The compact student is trained against expert lanes ``a[t .. t+horizon-1]``,
    i.e. its lane 0 is already the action for the current step, so the executed
    chunk is the leading ``executed_chunk_length`` lanes.
    """
    info = protocol['information_contract']
    return (0, int(info['executed_chunk_length']))


def serving_slice_teacher(protocol):
    """Lanes of one raw teacher chunk that LeRobot's serving path would execute.

    ``generate_actions`` samples the whole horizon whose lanes are
    ``a[t-1 .. t+horizon-2]`` and then keeps
    ``full[n_obs_steps-1 : n_obs_steps-1+n_action_steps]``, so the served lanes
    start one lane later than the student's.
    """
    info = protocol['information_contract']
    start = int(info['n_obs_steps']) - 1
    return (start, start + int(info['executed_chunk_length']))


def align_teacher_target(protocol, teacher_full):
    """Map raw teacher lanes onto the student's lane origin (the KD alignment).

    ``teacher_served_lane_k := teacher_raw_full[n_obs_steps-1+k]``. This is the
    function the training side must call; indexing the raw array lane-for-lane is
    the defect the G05R identity exists to make impossible.
    """
    start, end = serving_slice_teacher(protocol)
    return teacher_full[..., start:end, :]


def _validate_served_cache_block(block, info):
    """The aligned target cache must be receivable as ``[N, executed, 2]``."""
    if not isinstance(block, dict):
        raise ValueError('served_cache must be a JSON object')
    if block.get('file') != 'SERVED_TARGETS.npy':
        raise ValueError('served_cache.file must be SERVED_TARGETS.npy')
    if block.get('shape') != SERVED_TARGETS_SHAPE_RULE:
        raise ValueError(f'served_cache.shape must be {SERVED_TARGETS_SHAPE_RULE}')
    if block.get('slice_rule') != SERVING_TEACHER_SLICE_RULE:
        raise ValueError('served_cache.slice_rule must name the registered teacher slice')
    if block.get('derivation') != ('offline slice of a raw full-horizon cache; the same '
                                   'per-window seed, so no teacher re-sampling'):
        raise ValueError('served_cache.derivation must record the offline derivation')
    if block.get('must_be_receipt_bound') is not True:
        raise ValueError('served_cache.must_be_receipt_bound must be true')
    source = block.get('source_cache')
    if not isinstance(source, str) or not source:
        raise ValueError('served_cache.source_cache must name the raw cache it derives from')
    if block.get('builder') is None:
        raise ValueError('served_cache.builder must name the entry point that writes it')
    if int(block.get('executed_chunk_length', 0)) != int(info['executed_chunk_length']):
        raise ValueError('served_cache.executed_chunk_length must match the information '
                         'contract')


def _validate_pilot_block(block, training):
    """The pilot gate: four measured evidence items, never a falling loss."""
    if not isinstance(block, dict):
        raise ValueError('pilot must be a JSON object')
    if int(block.get('updates', 0)) != 1000:
        raise ValueError('the registered pilot is 1000 updates')
    if list(block.get('pair') or []) != ['BC_ONLY', 'DISTILLED']:
        raise ValueError('the pilot is the same-architecture BC_ONLY/DISTILLED pair')
    seed = block.get('seed')
    if seed not in (training.get('seeds') or []):
        raise ValueError('the pilot seed must be one of the registered training seeds')
    if list(block.get('clearance_required_evidence') or []) != list(PILOT_EVIDENCE_ITEMS):
        raise ValueError('pilot.clearance_required_evidence must be the four registered '
                         'items, in order')
    if block.get('clearance_rule') != PILOT_CLEARANCE_RULE:
        raise ValueError('pilot.clearance_rule must register the four-item rule')
    if block.get('loss_descent_is_not_clearance') is not True:
        raise ValueError('pilot.loss_descent_is_not_clearance must be true: a falling loss '
                         'is not a scientific clearance')
    if block.get('second_seed_unlock') != 'only_after_pilot_clearance_receipt':
        raise ValueError('the second seed may only unlock after the clearance receipt')
    if not block.get('receipt') or not block.get('tool'):
        raise ValueError('pilot.receipt and pilot.tool are required')


def _validate_aligned_arm(doc, spec):
    """The aligned-KD arm must pin its weight, lane range and target file."""
    value = spec.get('lambda_kd')
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        raise ValueError('an aligned-KD arm must register a positive lambda_kd')
    executed = int(doc['information_contract']['executed_chunk_length'])
    if list(spec.get('kd_lane_range') or []) != [0, executed]:
        raise ValueError(f'an aligned-KD arm must restrict KD to lanes [0, {executed})')
    if spec.get('served_targets') != 'SERVED_TARGETS.npy':
        raise ValueError('an aligned-KD arm must consume the receipt-bound served targets')
    rationale = spec.get('lambda_rationale')
    if not isinstance(rationale, str) or 'pre-registered' not in rationale:
        raise ValueError('an aligned-KD arm must register a written pre-registration '
                         'rationale for lambda_kd; a bare coefficient is a tuned one')
    if 'alpha_teacher' in spec or 'alpha_expert' in spec:
        raise ValueError('the aligned arm is not a mixture: registering alpha weights '
                         'would silently re-create the old loss')


def _validate_serving_contract(contract, info):
    """The closed-loop serving contract, checked field by field.

    Exact strings here on purpose: the value of this block is that a drifted
    document cannot quietly re-describe how the student is executed.
    """
    if not isinstance(contract, dict):
        raise ValueError('serving_contract must be a JSON object')
    if contract.get('version') != SERVING_CONTRACT_VERSION:
        raise ValueError(f'serving_contract.version must be {SERVING_CONTRACT_VERSION}')
    history = contract.get('observation_history') or {}
    if history.get('update_rule') != SERVING_HISTORY_UPDATE_RULE:
        raise ValueError('serving_contract.observation_history.update_rule must register '
                         'the per-step history push')
    if history.get('window_rule') != SERVING_HISTORY_WINDOW_RULE:
        raise ValueError('serving_contract.observation_history.window_rule must register '
                         'the last-n_obs_steps window')
    if history.get('fill_rule') != SERVING_HISTORY_FILL_RULE:
        raise ValueError('serving_contract.observation_history.fill_rule must register '
                         'the served warm-up fill')
    if history.get('n_obs_steps') != info['n_obs_steps']:
        raise ValueError('serving_contract.observation_history.n_obs_steps must match '
                         'the information contract')
    execution = contract.get('action_execution') or {}
    if execution.get('mode') != SERVING_QUEUE_MODE:
        raise ValueError('serving_contract.action_execution.mode must be the action queue')
    if execution.get('generation_trigger') != SERVING_GENERATION_TRIGGER:
        raise ValueError('serving_contract.action_execution.generation_trigger must '
                         'generate only when the queue is empty')
    if execution.get('executed_chunk_length') != info['executed_chunk_length']:
        raise ValueError('serving_contract.action_execution.executed_chunk_length must '
                         'match the information contract')
    if execution.get('student_served_slice') != '[0, %d)' % info['executed_chunk_length']:
        raise ValueError('serving_contract.action_execution.student_served_slice must be '
                         'the leading executed_chunk_length lanes')
    if execution.get('teacher_served_slice') != '[%d, %d)' % (
            info['n_obs_steps'] - 1,
            info['n_obs_steps'] - 1 + info['executed_chunk_length']):
        raise ValueError('serving_contract.action_execution.teacher_served_slice must be '
                         'the LeRobot executed slice')
    if execution.get('teacher_slice_rule') != SERVING_TEACHER_SLICE_RULE:
        raise ValueError('serving_contract.action_execution.teacher_slice_rule must name '
                         'the LeRobot rule')
    origin = contract.get('time_origin') or {}
    if origin.get('teacher_raw_full_origin') != 'a[t-1]':
        raise ValueError('serving_contract.time_origin.teacher_raw_full_origin must be '
                         'the past lane')
    if origin.get('teacher_served_origin') != 'a[t]':
        raise ValueError('serving_contract.time_origin.teacher_served_origin must be the '
                         'current step')
    if origin.get('student_chunk_origin') != 'a[t]':
        raise ValueError('serving_contract.time_origin.student_chunk_origin must be the '
                         'current step')
    if origin.get('kd_target_rule') != SERVING_KD_TARGET_RULE:
        raise ValueError('serving_contract.time_origin.kd_target_rule must register the '
                         'aligned KD mapping')
    equivalence = contract.get('served_equivalence') or {}
    if equivalence.get('claim') != SERVED_EQUIVALENCE_CLAIM:
        raise ValueError('serving_contract.served_equivalence.claim must register the '
                         'aligned-vs-served equality')
    if equivalence.get('tolerance') != SERVED_EQUIVALENCE_TOLERANCE:
        raise ValueError('serving_contract.served_equivalence.tolerance must be the '
                         'registered bit-identical tolerance')
    if equivalence.get('max_abs_diff_m') != SERVED_EQUIVALENCE_MAX_ABS_DIFF_M:
        raise ValueError('serving_contract.served_equivalence.max_abs_diff_m must be the '
                         'registered tolerance, not a value chosen after the measurement')
    if equivalence.get('frozen_before') != SERVED_EQUIVALENCE_FROZEN_BEFORE:
        raise ValueError('the served-equivalence tolerance must be registered before the '
                         'check runs')
    if equivalence.get('on_mismatch') != SERVED_EQUIVALENCE_ON_MISMATCH:
        raise ValueError('serving_contract.served_equivalence.on_mismatch must forbid '
                         'widening the tolerance after the fact')
    proprio = contract.get('proprioception') or {}
    if proprio.get('images') != SERVING_PROPRIOCEPTION['images']:
        raise ValueError('serving_contract.proprioception.images must be two frame history')
    if proprio.get('state') != SERVING_PROPRIOCEPTION['state']:
        raise ValueError('serving_contract.proprioception.state must be current-frame only')
    if proprio.get('information_parity_with_teacher') is not False:
        raise ValueError('serving_contract must record that proprioception is not at '
                         'parity with the teacher')
    replay = contract.get('replay') or {}
    if replay.get('rule') != SERVING_REPLAY_RULE:
        raise ValueError('serving_contract.replay.rule must register the zero-retrain replay')
    labels = replay.get('labels') or {}
    if not labels or any(value != 'OLD_MISALIGNED_KD' for value in labels.values()):
        raise ValueError('every pre-repair DISTILLED checkpoint must stay labelled '
                         'OLD_MISALIGNED_KD')
    tests = contract.get('contract_tests') or {}
    for name in ('observation_history', 'action_execution', 'time_origin'):
        if tests.get(name) != SERVING_CONTRACT_TESTS[name]:
            raise ValueError(f'serving_contract.contract_tests.{name} must name the '
                             'registered test')
    return contract


def validate_protocol(doc):
    """Field-complete validation; a drifted document rejects outright."""
    if not isinstance(doc, dict):
        raise ValueError('protocol must be a JSON object')
    unknown = sorted(set(doc) - ALLOWED_TOP_LEVEL)
    if unknown:
        raise ValueError(f'unknown protocol fields: {unknown}')
    missing = sorted(REQUIRED_TOP_LEVEL - set(doc))
    if missing:
        raise ValueError(f'missing protocol fields: {missing}')
    if doc['schema'] != REPAIR_SCHEMA:
        raise ValueError(f"unexpected schema {doc['schema']!r}")
    if not doc['protocol_id'] or not doc['protocol_version']:
        raise ValueError('protocol_id and protocol_version are required')
    if doc['protocol_id'] == REPAIR_PROTOCOL_ID:
        if doc['protocol_version'] != REPAIR_PROTOCOL_VERSION:
            raise ValueError(f'{REPAIR_PROTOCOL_ID} must be protocol_version '
                             f'{REPAIR_PROTOCOL_VERSION}')
        if 'serving_contract' not in doc:
            raise ValueError(f'{REPAIR_PROTOCOL_ID} must register its serving contract')
    if doc['protocol_id'] == ALIGNED_PROTOCOL_ID:
        if doc['protocol_version'] != ALIGNED_PROTOCOL_VERSION:
            raise ValueError(f'{ALIGNED_PROTOCOL_ID} must be protocol_version '
                             f'{ALIGNED_PROTOCOL_VERSION}')
        if 'serving_contract' not in doc:
            raise ValueError(f'{ALIGNED_PROTOCOL_ID} must carry the repaired serving '
                             'contract forward')
        for key in ('served_cache', 'pilot'):
            if key not in doc:
                raise ValueError(f'{ALIGNED_PROTOCOL_ID} must register {key}')
        _validate_served_cache_block(doc['served_cache'], doc['information_contract'])
        _validate_pilot_block(doc['pilot'], doc['training'])
    if 'serving_contract' in doc:
        _validate_serving_contract(doc['serving_contract'], doc['information_contract'])

    task = doc['task']
    if task.get('name') != 'pusht_so100_mujoco' or \
            task.get('success_predicate', {}).get('max_dxy_m') != 0.015:
        raise ValueError('task must be the registered MuJoCo PushT predicate, unchanged')
    if task.get('max_steps') != 1000:
        raise ValueError('task.max_steps must be the registered 1000-step episode cap')

    if doc['objective'].get('mode') != 'PARAMETER_COMPRESSION':
        raise ValueError('G05 objective mode must be PARAMETER_COMPRESSION')
    if doc['objective'].get('arms') is None or \
            set(doc['objective']['arms']) != ARMS:
        raise ValueError('objective.arms must be exactly BC_ONLY and DISTILLED')
    if doc['objective'].get('primary_contrast') != 'DISTILLED_vs_BC_ONLY_same_architecture':
        raise ValueError('the primary contrast is fixed to the same-architecture pair')

    info = doc['information_contract']
    for key in ('n_obs_steps', 'n_cameras', 'state_dim', 'horizon',
                'executed_chunk_length'):
        if not isinstance(info.get(key), int) or info[key] < 1:
            raise ValueError(f'information_contract.{key} must be a positive integer')
    if info['n_obs_steps'] != 2:
        raise ValueError('the compact student must use the teacher 2-frame history; '
                         'a 1-frame student may not be compared against a 2-frame teacher')
    if info['n_cameras'] != 2 or info['state_dim'] != 5:
        raise ValueError('the registered PushT contract is two RGB cameras and a 5-D state')
    if info['horizon'] != 16 or info['executed_chunk_length'] != 6:
        raise ValueError('horizon/executed chunk must match the registered serving contract')
    teacher = doc['teacher']
    if teacher['n_obs_steps'] != info['n_obs_steps']:
        raise ValueError('the student may not use less observation history than the teacher')
    if teacher['n_cameras'] != info['n_cameras'] or teacher['state_dim'] != info['state_dim']:
        raise ValueError('student and teacher must share the camera and state contract')
    if teacher['horizon'] != info['horizon'] or \
            teacher['executed_chunk_length'] != info['executed_chunk_length']:
        raise ValueError('student and teacher must share the chunk contract')
    for key in ('weights_path', 'weights_sha256', 'model_id', 'policy_type',
                'scheduler', 'num_train_timesteps', 'prediction_type',
                'beta_schedule', 'sampler'):
        if teacher.get(key) in (None, ''):
            raise ValueError(f'teacher.{key} is required')
    if teacher['policy_type'] != 'diffusion' or teacher['num_train_timesteps'] != 100:
        raise ValueError('the registered G05 teacher is the 100-step DDPM diffusion policy')
    if teacher.get('requires_grad') is not False:
        raise ValueError('the teacher is frozen: requires_grad must be false')
    for key in ('preprocessor_json', 'preprocessor_state', 'postprocessor_json',
                'postprocessor_state'):
        entry = teacher.get(key)
        if not isinstance(entry, dict) or not entry.get('sha256'):
            raise ValueError(f'teacher.{key} must pin a sha256')
    if teacher.get('uses_ground_truth_features') is not False:
        raise ValueError('the teacher input must contain no object/target ground truth')

    normalization = doc['normalization']
    if normalization.get('source') != 'teacher_preprocessor':
        raise ValueError('the student inherits the teacher preprocessor normalization')
    if normalization.get('eps') != 1e-8:
        raise ValueError('normalization eps must equal the LeRobot normalizer eps 1e-8')
    modes = normalization.get('modes') or {}
    if modes != {'VISUAL': 'MEAN_STD', 'STATE': 'MIN_MAX', 'ACTION': 'MIN_MAX'}:
        raise ValueError('the frozen mapping is MEAN_STD vision with MIN_MAX state/action')
    stats = normalization.get('stats') or {}
    images = stats.get('images') or {}
    if set(images) != {'cam_top', 'cam_side'}:
        raise ValueError('normalization.stats.images must hold both cameras')
    for camera, entry in images.items():
        for key in ('mean', 'std'):
            values = entry.get(key)
            if not isinstance(values, list) or len(values) != 3:
                raise ValueError(f'image {camera}.{key} must be three per-channel values')
    for key, width in (('state', 5), ('action', 2)):
        entry = stats.get(key) or {}
        for sub in ('min', 'max'):
            values = entry.get(sub)
            if not isinstance(values, list) or len(values) != width:
                raise ValueError(f'normalization.stats.{key}.{sub} must have width {width}')
    if normalization.get('apply_once') is not True:
        raise ValueError('normalization.apply_once must be true')

    student = doc['student']
    if student.get('architecture') != 'CompactACT-2F':
        raise ValueError('the registered student architecture is CompactACT-2F')
    if student.get('vision_backbone') not in VISION_BACKBONES:
        raise ValueError('unregistered vision backbone')
    backbone = student.get('backbone_weights') or {}
    if backbone.get('file') != 'resnet18-f37072fd.pth' or \
            backbone.get('sha256') != \
            'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec':
        raise ValueError('the ImageNet backbone weights must be pinned by the registered '
                         'file name and sha256')
    if backbone.get('cache') is None or backbone.get('torchvision_enum') is None:
        raise ValueError('the backbone pin must record the cache directory and the '
                         'torchvision weights enum')
    if student.get('vision_shared_across_cameras') is not True:
        raise ValueError('the two cameras share one vision encoder')
    hidden = student.get('hidden_dim')
    if not isinstance(hidden, int) or not 64 <= hidden <= 1024:
        raise ValueError('student.hidden_dim out of range')
    if student.get('n_heads') != 8 or hidden % student['n_heads']:
        raise ValueError('student.n_heads must be 8 and divide hidden_dim')
    for key in ('encoder_layers', 'decoder_layers'):
        _positive_int(doc, f'student.{key}', student.get(key))
    ffn = student.get('ffn_dim')
    if not isinstance(ffn, int) or ffn < hidden:
        raise ValueError('student.ffn_dim must be at least hidden_dim')
    for key in ('horizon', 'executed_chunk_length', 'parameter_count_max',
                'weights_bytes_max', 'peak_vram_bytes_max',
                'latency_warmups', 'latency_measurements', 'latency_rounds',
                'batch_size'):
        _positive_int(doc, f'student.{key}', student.get(key), allow_zero=False)
    latency_budget = student.get('latency_p95_ms_max')
    if not isinstance(latency_budget, (int, float)) or isinstance(latency_budget, bool) \
            or latency_budget <= 0:
        raise ValueError('student.latency_p95_ms_max must be a positive number')
    if student['horizon'] != info['horizon'] or \
            student['executed_chunk_length'] != info['executed_chunk_length']:
        raise ValueError('student chunk contract differs from information_contract')
    if student['batch_size'] != 1:
        raise ValueError('the primary latency measurement is batch=1')
    if student['parameter_count_max'] > 60_000_000:
        raise ValueError('the registered parameter budget may not exceed 60M')
    if student['weights_bytes_max'] > 256 * 1024 * 1024:
        raise ValueError('the registered weight budget may not exceed 256 MiB')
    if student['latency_p95_ms_max'] > 50.0:
        raise ValueError('the registered p95 latency budget may not exceed 50 ms')
    if student['peak_vram_bytes_max'] > 1 * 1024 ** 3:
        raise ValueError('the registered peak-VRAM budget may not exceed 1 GiB')

    cache = doc['cache']
    if cache.get('mode') not in CACHE_MODES:
        raise ValueError('unregistered teacher-cache noise mode')
    _positive_int(doc, 'cache.max_windows', cache.get('max_windows'))
    if cache.get('train_split_only') is not True:
        raise ValueError('the teacher cache may only use the train split')
    if cache.get('targets_in_physical_action_space') is not True:
        raise ValueError('teacher targets are compared in physical action space')
    if cache.get('per_window_seed') != \
            'sha256(teacher_weight_hash, protocol_id, cache_version, window_id)':
        raise ValueError('cache.per_window_seed must be the registered derivation')
    if cache.get('padding_rule') != 'replicate_last_valid_action_and_mask_tail':
        raise ValueError('unregistered action padding rule')
    strat = cache.get('stratification') or {}
    if strat.get('levels') != ['cell', 'episode', 'temporal_quartile']:
        raise ValueError('cache stratification must freeze cell/episode/quartile')
    _positive_int(doc, 'cache.stratification.temporal_quartiles',
                  strat.get('temporal_quartiles'))
    _positive_int(doc, 'cache.stratification.max_per_episode_quartile',
                  strat.get('max_per_episode_quartile'))
    _positive_int(doc, 'cache.byte_cap', cache.get('byte_cap'))
    material = cache.get('data_material') or {}
    for key in ('dataset', 'dataset_sha256', 'bundle', 'cells', 'train_episodes',
                'train_frames', 'usable_windows'):
        if material.get(key) in (None, ''):
            raise ValueError(f'cache.data_material.{key} must record the frozen material')
    if len(material['cells']) != 5:
        raise ValueError('the teacher cache material is the five registered cells')
    if material['usable_windows'] > material['train_frames']:
        raise ValueError('usable windows cannot exceed the material frame count')

    training = doc['training']
    for arm in ('BC_ONLY', 'DISTILLED'):
        spec = training['arms'].get(arm)
        if not isinstance(spec, dict) or spec.get('loss') is None:
            raise ValueError(f'training.arms.{arm}.loss is required')
    if training['arms']['BC_ONLY']['loss'] != 'smooth_l1_masked_expert':
        raise ValueError('BC_ONLY trains on expert actions only')
    distilled = training['arms']['DISTILLED']
    if distilled['loss'] == ALIGNED_KD_LOSS:
        if doc['protocol_id'] != ALIGNED_PROTOCOL_ID:
            raise ValueError('only the aligned-KD identity may register the aligned loss; '
                             'the legacy mixture belongs to the historical arms')
        _validate_aligned_arm(doc, distilled)
    elif distilled['loss'] == LEGACY_KD_LOSS:
        alpha = distilled.get('alpha_teacher')
        if not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
            raise ValueError('alpha_teacher must be strictly inside (0, 1)')
        if abs(alpha - (1 - distilled.get('alpha_expert', -1))) > 1e-12:
            raise ValueError('the DISTILLED weights must sum to one')
    else:
        raise ValueError('DISTILLED must register either the legacy mixture loss or the '
                         'aligned executed-lane loss')
    for key in ('updates', 'microbatch', 'accumulate', 'warmup', 'checkpoint_every'):
        _positive_int(doc, f'training.{key}', training.get(key))
    if training['microbatch'] > 16 or training['accumulate'] > 32:
        raise ValueError('training microbatch/accumulate outside the registered envelope')
    if training.get('precision') not in ('float32', 'float32_only'):
        raise ValueError('float32-first is registered; AMP would be a new protocol identity')
    if training.get('amp') is not False:
        raise ValueError('training.amp must be false in this protocol version')
    if training.get('scheduler') != 'cosine':
        raise ValueError('the registered scheduler is cosine')
    if training.get('grad_clip') is None or training['grad_clip'] <= 0:
        raise ValueError('training.grad_clip must be positive')
    seeds = training.get('seeds')
    if not isinstance(seeds, list) or len(seeds) != 2 or len(set(seeds)) != 2:
        raise ValueError('exactly two pre-registered training seeds; no third seed')
    if any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds):
        raise ValueError('training seeds must be non-negative integers')
    if training.get('checkpoint_precision') != 'full_training_state':
        raise ValueError('checkpoints must carry the full training state')
    if training.get('no_extra_seed') is not True:
        raise ValueError('training.no_extra_seed must be true')

    evaluation = doc['evaluation']
    if set(evaluation['conditions']) != CONDITION_IDS:
        raise ValueError('evaluation conditions must be the five registered cells')
    _positive_int(doc, 'evaluation.shared_base_resets', evaluation.get('shared_base_resets'))
    if evaluation.get('attempts') != 'one_attempt_per_reset_per_model':
        raise ValueError('one attempt per reset per model; no retry-until-success')
    if evaluation.get('hidden_reset_reuse') is not False:
        raise ValueError('G05 evaluation resets are fresh and never reused')
    roles = evaluation.get('roles') or {}
    if roles.get('baseline') != 'teacher_ddpm100':
        raise ValueError('the paired baseline is the frozen teacher on the same resets')
    candidates = roles.get('candidates') or []
    expected = sorted(f'{arm}_seed{seed}' for arm in sorted(ARMS) for seed in seeds)
    if sorted(candidates) != expected:
        raise ValueError('evaluation must cover every registered arm/seed pair; '
                         'a best-student-only evaluation is not registered')
    if evaluation.get('require_all_candidates') is not True:
        raise ValueError('evaluation.require_all_candidates must be true')
    if evaluation.get('selection_rule') not in ('single_candidate_meets_gates',
                                                'best_by_gate_order'):
        raise ValueError('unregistered selection rule')
    resets = evaluation.get('reset_window') or {}
    if resets.get('env_reset_base') is None or resets.get('count') != \
            evaluation['shared_base_resets']:
        raise ValueError('evaluation.reset_window must register base and count')
    for other in (doc['seed_policy'].get('used_env_reset_bases') or []):
        window = range(resets['env_reset_base'], resets['env_reset_base'] + resets['count'])
        if set(window) & set(other.get('window') or []):
            raise ValueError(f"evaluation resets overlap {other.get('name')!r}")

    for key, block in (('budget', doc['budget']), ('admission', doc['admission'])):
        if not isinstance(block.get('cap_hours'), (int, float)) or block['cap_hours'] <= 0:
            raise ValueError(f'{key}.cap_hours must be positive')
        if block.get('execution_enabled') is not False:
            raise ValueError(f'{key}.execution_enabled must be false: this document '
                             'never self-authorizes')
    if doc['budget'].get('phases') is None or len(doc['budget']['phases']) < 1:
        raise ValueError('budget.phases must enumerate the staged caps')

    gates = doc['admission'].get('gates') or {}
    quality = gates.get('quality') or {}
    registered_quality = {'home_min': 0.75, 'shifted_macro_min': 0.65,
                          'min_condition_min': 0.50}
    for key, ceiling in registered_quality.items():
        value = quality.get(key)
        if not isinstance(value, (int, float)) or not 0 <= value <= ceiling:
            raise ValueError(f'quality gate {key} must be a rate in [0, {ceiling}]: a '
                             'version may not raise its own acceptance ceiling')
    for key in ('teacher_home_loss_max_pp', 'teacher_shifted_macro_loss_max_pp'):
        value = quality.get(key)
        if not isinstance(value, (int, float)) or not 0 <= value <= 5.0:
            raise ValueError(f'quality gate {key} must be a pp budget in [0, 5]: a '
                             'version may not widen its own loss allowance')
    registered_size = {'parameter_count_max': 60_000_000,
                       'weights_bytes_max': 256 * 1024 * 1024,
                       'latency_p95_ms_max': 50.0,
                       'peak_vram_bytes_max': 1024 ** 3}
    for key, ceiling in registered_size.items():
        value = (gates.get('size') or {}).get(key)
        if not isinstance(value, (int, float)) or value <= 0 or value > ceiling:
            raise ValueError(f'size gate {key} must be within the registered Lightweight-v1 '
                             f'ceiling {ceiling}')
    if gates.get('integrity', {}).get('require_source_closure_clean') is not True:
        raise ValueError('hash drift must fail closed')
    if gates['integrity'].get('coverage_complete') is not True:
        raise ValueError('gates.integrity.coverage_complete must be true')

    fresh = doc['freshness']
    if fresh.get('first_closed_loop_result_binds_gates') is not True:
        raise ValueError('freshness.first_closed_loop_result_binds_gates must be true')
    if fresh.get('gates_frozen_utc') is None:
        raise ValueError('freshness.gates_frozen_utc must record when the gates were frozen')

    policy = doc['claims']
    if policy.get('method_name') != 'teacher-action supervised policy distillation baseline':
        raise ValueError('the method name must not claim a OneDP reproduction')
    for key in ('is_onedp_reproduction', 'distribution_matching', 'uses_score_network',
                'uses_kl_gradient'):
        if policy.get(key) is not False:
            raise ValueError(f'claims.{key} must be false for this protocol version')
    if policy.get('cache_character') != 'fixed_target_distillation, not distribution preservation':
        raise ValueError('the cache must be described as fixed-target distillation')

    rules = doc['prohibitions']
    if rules.get('no_hot_edit_during_run') is not True:
        raise ValueError('prohibitions.no_hot_edit_during_run must be true')
    if rules.get('no_threshold_change_after_first_result') is not True:
        raise ValueError('prohibitions.no_threshold_change_after_first_result must be true')
    if rules.get('no_gate_or_lock_deletion') is not True:
        raise ValueError('prohibitions.no_gate_or_lock_deletion must be true')
    if rules.get('single_factor_versions') is not True:
        raise ValueError('prohibitions.single_factor_versions must be true')
    return doc


def protocol_digest(doc):
    return digest(doc)


def load_protocol(path):
    doc = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    return validate_protocol(doc)


# --------------------------------------------------------------- construction

DATASET_PATH = ROOT / 'runs/campaign_20260906_133552_3b44e6f2/expert_collection/dataset.json'
BUNDLE_PATH = ROOT / 'runs/g05_data_bundle/bundle.json'
CATALOG_PATH = ROOT / 'reports/deployment_direction_20261002/rev_002/MODEL_CATALOG.json'
REV_DIR = 'reports/deployment_direction_20261003'

REGISTERED_CELLS = ('home', 'target_x_m020', 'target_x_p020',
                    'target_y_m020', 'target_y_p020')


def _catalog_entry(catalog, model_id):
    for entry in catalog['entries']:
        if entry['model_id'] == model_id:
            return entry
    raise ValueError(f'catalog has no entry {model_id!r}')


def teacher_file_pins(weights_path):
    """Pin every file of the teacher checkpoint by name and sha256."""
    pins = {}
    for path in sorted(Path(weights_path).iterdir()):
        if path.is_file():
            pins[path.name] = {'sha256': sha256_file(path),
                               'bytes': path.stat().st_size}
    if not pins:
        raise ValueError(f'no files under {weights_path}')
    return pins


def read_normalizer_stats(state_path):
    """Read the exact min/max/mean/std the teacher preprocessor applies."""
    from safetensors.torch import load_file
    tensors = load_file(str(state_path))
    return {key: [float(v) for v in value.flatten().tolist()]
            for key, value in tensors.items()
            if key.startswith(('observation.images.', 'observation.state', 'action.'))
            and key.rsplit('.', 1)[-1] in ('mean', 'std', 'min', 'max')}


def build_g05_protocol(*, created_utc, env_reset_base=20261201, shared_base_resets=25,
                       max_windows=10000, seeds=(5101, 5102), gates_frozen_utc=None,
                       reset_window_cap=25, target_digest_prefix=None):
    """Deterministically construct the G05 protocol from verified inputs.

    Reads the model catalog (status must be REVERIFIED_OK), the teacher
    checkpoint directory, the teacher normalizer state and the expert dataset.
    Writes nothing itself except the optional digest prefix return.
    """
    catalog = json.loads(CATALOG_PATH.read_text(encoding='utf-8-sig'))
    if catalog.get('status') != 'REVERIFIED_OK':
        raise ValueError(f"catalog status {catalog.get('status')!r}; refusing to freeze")
    entry = _catalog_entry(catalog, 'hist_diffusion')
    weights_path = Path(entry['weights_path'])
    if not weights_path.is_dir():
        raise ValueError(f'teacher weights missing at {weights_path}')
    pins = teacher_file_pins(weights_path)
    if pins.get('model.safetensors', {}).get('sha256') != entry['weights_sha256']:
        raise ValueError('teacher weights drifted from the re-verified catalog')

    stats = read_normalizer_stats(weights_path / 'policy_preprocessor_step_3_normalizer_processor.safetensors')
    if stats.get('action.min') is None or stats.get('action.max') is None:
        raise ValueError('teacher normalizer state lacks action min/max')

    dataset = json.loads(DATASET_PATH.read_text(encoding='utf-8-sig'))
    rows = [r for r in dataset['episodes']
            if r['split'] == 'train' and r['cell'] in REGISTERED_CELLS]
    if not rows:
        raise ValueError('no registered train material in the frozen dataset')
    bundle_doc = json.loads(BUNDLE_PATH.read_text(encoding='utf-8-sig')) \
        if BUNDLE_PATH.is_file() else None
    if bundle_doc is None:
        raise ValueError(f'the G05 data bundle is not materialized at {BUNDLE_PATH}; '
                         'run research.deployment_efficiency.g05_data.build_bundle first')
    from research.deployment_efficiency.g05_data import usable_windows
    material = {
        'dataset': DATASET_PATH.relative_to(ROOT).as_posix(),
        'dataset_sha256': sha256_file(DATASET_PATH),
        'bundle': BUNDLE_PATH.relative_to(ROOT).as_posix(),
        'cells': list(REGISTERED_CELLS),
        'train_episodes': len(rows),
        'train_frames': sum(r['frames'] for r in rows),
        'usable_windows': int(usable_windows(bundle_doc)),
        'min_valid_lanes_per_window': 2,
        'note': 'the frozen student split registers these five cells; the teacher '
                'cache may not add material outside them. A window must carry at '
                'least two real action lanes, so the last frame of an episode is '
                'not a registered window',
    }

    doc = {
        'schema': 'g05-lightweight-compression-protocol-v1',
        'protocol_id': 'G05-LIGHTWEIGHT-PARAM-COMPRESSION-V1',
        'protocol_version': 1,
        'created_utc': created_utc,
        'task': {
            'name': 'pusht_so100_mujoco',
            'success_predicate': {'max_dxy_m': 0.015, 'max_yaw_error_deg': 5.0},
            'max_steps': 1000,
            'executor': 'existing MuJoCo PushT stack; this protocol registers no new benchmark',
        },
        'objective': {
            'mode': 'PARAMETER_COMPRESSION',
            'question': 'can the spatial robustness of the qualified diffusion teacher be '
                        'carried into a policy near historical-ACT size and latency, and is '
                        'teacher supervision itself necessary to do it?',
            'primary_contrast': 'DISTILLED_vs_BC_ONLY_same_architecture',
            'arms': ['BC_ONLY', 'DISTILLED'],
            'acceleration_only_is_a_side_branch': True,
        },
        'claims': {
            'method_name': 'teacher-action supervised policy distillation baseline',
            'is_onedp_reproduction': False,
            'distribution_matching': False,
            'uses_score_network': False,
            'uses_kl_gradient': False,
            'cache_character': 'fixed_target_distillation, not distribution preservation',
            'boundary': 'the distillation arm matches a frozen teacher on sampled action '
                        'chunks; it does not reproduce OneDP score/KL distillation and may '
                        'not be reported as one',
        },
        'information_contract': {
            'n_obs_steps': 2,
            'n_cameras': 2,
            'camera_keys': ['cam_top', 'cam_side'],
            'state_dim': 5,
            'horizon': 16,
            'executed_chunk_length': 6,
            'note': 'identical to the teacher for history, cameras, state width and chunk; '
                    'the student may not be handicapped in information and then blamed on size',
        },
        'teacher': {
            'model_id': 'hist_diffusion',
            'policy_type': 'diffusion',
            'weights_path': str(weights_path),
            'weights_sha256': entry['weights_sha256'],
            'files': pins,
            'n_obs_steps': 2,
            'n_cameras': 2,
            'state_dim': 5,
            'horizon': 16,
            'executed_chunk_length': 6,
            'scheduler': 'DDPM',
            'num_train_timesteps': 100,
            'prediction_type': 'epsilon',
            'beta_schedule': 'squaredcos_cap_v2',
            'sampler': 'teacher default; num_inference_steps unset so NFE equals '
                       'num_train_timesteps',
            'preprocessor_json': pins['policy_preprocessor.json'],
            'preprocessor_state': pins['policy_preprocessor_step_3_normalizer_processor.safetensors'],
            'postprocessor_json': pins['policy_postprocessor.json'],
            'postprocessor_state': pins['policy_postprocessor_step_0_unnormalizer_processor.safetensors'],
            'uses_ground_truth_features': False,
            'requires_grad': False,
        },
        'normalization': {
            'source': 'teacher_preprocessor',
            'eps': 1e-8,
            'modes': {'VISUAL': 'MEAN_STD', 'STATE': 'MIN_MAX', 'ACTION': 'MIN_MAX'},
            'apply_once': True,
            'stats': {
                'images': {
                    'cam_top': {'mean': stats['observation.images.cam_top.mean'],
                                'std': stats['observation.images.cam_top.std']},
                    'cam_side': {'mean': stats['observation.images.cam_side.mean'],
                                 'std': stats['observation.images.cam_side.std']},
                },
                'state': {'min': stats['observation.state.min'],
                          'max': stats['observation.state.max']},
                'action': {'min': stats['action.min'], 'max': stats['action.max']},
            },
            'parity_evidence': {
                'method': 'reproduce the teacher preprocessor on a fixed observation and '
                          'compare elementwise against NormalizerProcessorStep',
                'max_abs_diff_measured': 0.0,
                'probe': 'research/deployment_efficiency/_g05_norm_parity_probe.py',
            },
            'note': 'the student sees exactly the tensor the teacher preprocessor produces; '
                    'for a [0,1] image the whole-pipeline normalizer is identical to the '
                    'teacher graph, so the compact student is not fed rescaled inputs '
                    '(camera std is ~1e-3, i.e. all-black frames)',
        },
        'student': {
            'architecture': 'CompactACT-2F',
            'vision_backbone': 'resnet18_imagenet',
            'vision_shared_across_cameras': True,
            'vision_pretrained': 'ResNet18_Weights.IMAGENET1K_V1 from the verified local cache',
            'backbone_weights': {
                'file': 'resnet18-f37072fd.pth',
                'cache': '.runtime/cache/torch/hub/checkpoints',
                'torchvision_enum': 'ResNet18_Weights.IMAGENET1K_V1',
                'sha256': 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec',
                'bytes': 46830571,
                'note': 'the file hash equals the official torchvision checksum embedded in '
                        'the weights URL, so the ImageNet initialization is verifiable '
                        'offline and no download is required',
            },
            'hidden_dim': 256,
            'n_heads': 8,
            'encoder_layers': 4,
            'decoder_layers': 4,
            'ffn_dim': 1024,
            'dropout': 0.1,
            'horizon': 16,
            'executed_chunk_length': 6,
            'action_query_init': 'deterministic_truncated_normal(seed=0,std=0.02)',
            'parameter_count_max': 60000000,
            'weights_bytes_max': 268435456,
            'latency_p95_ms_max': 50.0,
            'peak_vram_bytes_max': 1073741824,
            'latency_warmups': 20,
            'latency_measurements': 100,
            'latency_rounds': 3,
            'batch_size': 1,
            'latency_scope': 'observation normalization + full-chunk forward + host copy, '
                             'CUDA synchronised on both sides; reported separately from the '
                             'teacher prefix number measured on the same device',
        },
        'cache': {
            'mode': 'seeded_stochastic',
            'cache_version': 1,
            'max_windows': int(max_windows),
            'train_split_only': True,
            'targets_in_physical_action_space': True,
            'per_window_seed': 'sha256(teacher_weight_hash, protocol_id, cache_version, window_id)',
            'padding_rule': 'replicate_last_valid_action_and_mask_tail',
            'stratification': {
                'levels': ['cell', 'episode', 'temporal_quartile'],
                'temporal_quartiles': 4,
                'max_per_episode_quartile': 500,
                'materialization_rule': 'for every (cell, episode, quartile) group draw '
                                        'min(available, max_per_episode_quartile) windows '
                                        'without replacement, deterministically seeded by '
                                        'sha256(protocol_id, cache_version, group_key); the '
                                        'realized count is min(cache.max_windows, '
                                        'material.usable_windows) and both numbers are '
                                        'recorded in the cache manifest',
            },
            'determinism_check': 'one window is sampled twice; both action chunks must be '
                                 'bit-identical or the cache refuses to commit',
            'byte_cap': 20 * 1024 ** 3,
            'data_material': material,
        },
        'training': {
            'arms': {
                'BC_ONLY': {'loss': 'smooth_l1_masked_expert', 'alpha_expert': 1.0,
                            'alpha_teacher': 0.0},
                'DISTILLED': {'loss': 'weighted_smooth_l1_masked_expert_and_teacher',
                              'alpha_expert': 0.5, 'alpha_teacher': 0.5},
            },
            'updates': 5000,
            'microbatch': 4,
            'accumulate': 4,
            'lr': 0.0001,
            'weight_decay': 0.000001,
            'grad_clip': 10.0,
            'warmup': 500,
            'scheduler': 'cosine',
            'checkpoint_every': 1000,
            'precision': 'float32_only',
            'amp': False,
            'seeds': list(seeds),
            'checkpoint_precision': 'full_training_state',
            'no_extra_seed': True,
            'oom_ladder': ['reduce microbatch and keep the effective batch',
                           'only then consider AMP, which becomes a new protocol identity'],
            'validation': 'two quantities that must never be conflated: (a) the '
                          'per-checkpoint diagnostic is expert-action masked smooth-L1 on a '
                          'fixed deterministic subset of the TRAINING pool and may never be '
                          'called held-out validation, used for model selection or used to '
                          'clear a pilot; (b) the held-out metric is the same functional over '
                          'the bundle validation episodes, isolated by episode identity, and '
                          'is measured by the pilot clearance tool',
        },
        'evaluation': {
            'conditions': list(CONDITION_ORDER),
            'shared_base_resets': int(shared_base_resets),
            'attempts': 'one_attempt_per_reset_per_model',
            'hidden_reset_reuse': False,
            'reset_window': {'env_reset_base': int(env_reset_base),
                             'count': int(shared_base_resets),
                             'rule': 'fresh registered collision-free non-degenerate base '
                                     'resets, materialized at evaluation time, never reused '
                                     'from G03/G04 or any earlier round'},
            'roles': {
                'baseline': 'teacher_ddpm100',
                'candidates': [f'{arm}_seed{seed}' for arm in sorted(ARMS) for seed in seeds],
            },
            'require_all_candidates': True,
            'selection_rule': 'best_by_gate_order',
            'metrics': ['per-condition success rate', 'home rate', 'shifted macro rate',
                        'worst single condition', 'coverage completeness',
                        'invalid initial-success accounting', 'paired win/loss against the '
                        'teacher on shared resets'],
            'isolation': 'every candidate is scored against the teacher measured on the same '
                         'resets; no candidate is scored on its own reset set',
        },
        'budget': {
            'cap_hours': 53.0,
            'execution_enabled': False,
            'phases': {
                'G05-A': {'cap_gpu_hours': 5.0, 'action': 'static-implementation-and-cpu-tests'},
                'G05-B': {'cap_gpu_hours': 6.0, 'action': 'structure-probe-and-engineering-prefix'},
                'G05-C': {'cap_gpu_hours': 6.0, 'action': 'teacher-target-cache'},
                'G05-D': {'cap_gpu_hours': 9.0, 'action': '1000-update-paired-pilot'},
                'G05-E': {'cap_gpu_hours': 21.0, 'action': 'four-instance-5000-update-training'},
                'G05-F': {'cap_gpu_hours': 11.0, 'action': 'development-evaluation-625-episodes'},
            },
            'note': 'phase caps are proposals inside one protocol identity; every phase needs '
                    'its own authorization bound to this digest, and the realized prefix is '
                    'what freezes the next cap',
            'revision_2026_10_03': {
                'change': 'user-authorized +5 GPU h on every phase cap; cap_hours 8.0 -> 53.0 '
                          'to stay consistent with the new phase total',
                'previous_phase_caps': {'G05-A': 0.0, 'G05-B': 1.0, 'G05-C': 1.0,
                                        'G05-D': 4.0, 'G05-E': 16.0, 'G05-F': 6.0},
                'motive': 'G05-C was costed from the recorded teacher chunk latency '
                          '(PORTFOLIO_RESULTS chunk_decision_ms p50 1650.72 ms) times the '
                          '3,378 usable windows at one serial call per window, about 1.55 '
                          'GPU h, which exceeds the registered 1.0 GPU h cap',
                'does_not_change': 'no gate, no threshold, no training hyperparameter, no '
                                   'data binding and no architecture field was touched; the '
                                   'acceptance decision is unchanged',
                'consequence': 'this changes the protocol digest, so runs already executed '
                               'under the previous digest are historical for registration '
                               'purposes even though their gates and training spec are '
                               'byte-identical',
            },
        },
        'admission': {
            'cap_hours': 2.0,
            'execution_enabled': False,
            'gates': {
                'quality': {
                    'home_min': 0.75,
                    'shifted_macro_min': 0.65,
                    'min_condition_min': 0.50,
                    'teacher_home_loss_max_pp': 5.0,
                    'teacher_shifted_macro_loss_max_pp': 5.0,
                    'worst_condition_min_pp_over_home': None,
                },
                'size': {
                    'parameter_count_max': 60000000,
                    'weights_bytes_max': 268435456,
                    'latency_p95_ms_max': 50.0,
                    'peak_vram_bytes_max': 1073741824,
                },
                'integrity': {
                    'coverage_complete': True,
                    'source_hashes_valid': True,
                    'teacher_frozen': True,
                    'evaluation_leakage': False,
                    'require_source_closure_clean': True,
                },
            },
            'verdicts': ['G05_ADMISSION_PASS', 'G05_ADMISSION_MISS', 'G05_ADMISSION_BLOCKED'],
            'pre_registered_decisions': {
                'BC_ONLY_meets_all_gates': 'deliver compact BC; close distillation',
                'only_DISTILLED_meets_gates_both_seeds_agree': 'advance distillation to G06',
                'both_light_both_below_quality': 'improve teacher/training information '
                                                 'contract; do not compress a student that '
                                                 'cannot learn',
                'distilled_better_but_below_absolute_gate': 'DEV_RESULT_NOT_PRODUCT_QUALIFIED',
                'quality_ok_size_or_latency_over': 'not compact; new structural-compression '
                                                   'version required',
                'hash_source_or_preprocessing_drift': 'engineering repair, no scientific '
                                                      'interpretation',
                'not_trainable_in_8GB': 'NOT_ADMISSIBLE_WITH_CURRENT_RESOURCES',
                'teacher_loses_quality_on_fresh_resets': 'return to teacher improvement',
            },
        },
        'freshness': {
            'gates_frozen_utc': gates_frozen_utc or created_utc,
            'first_closed_loop_result_binds_gates': True,
            'note': 'these thresholds are frozen before any compact-student closed-loop '
                    'result exists; they may be revised once before the first training run '
                    'as a new protocol version, never after a result is seen',
        },
        'seed_policy': {
            'training_seeds': list(seeds),
            'env_reset_base_current_round': int(env_reset_base),
            'reset_window_cap_used': int(reset_window_cap),
            'inference_seed_rule': 'inference_seed = 1000000 + reset_seed',
            'used_env_reset_bases': [
                {'name': 'RC0', 'window': list(range(152000, 152200))},
                {'name': 'G03-P-EVAL-V2', 'window': list(range(20261002, 20261052))},
                {'name': 'G04-FEWSTEP', 'window': list(range(20261101, 20261151))},
            ],
            'note': 'the G05 evaluation window must be disjoint from every earlier round; '
                    'the window is materialized at evaluation time and a substitution does '
                    'not change the registered base',
        },
        'prohibitions': {
            'no_hot_edit_during_run': True,
            'no_threshold_change_after_first_result': True,
            'no_gate_or_lock_deletion': True,
            'single_factor_versions': True,
            'no_new_expert_data': True,
            'no_robot_hardware': True,
            'no_third_seed': True,
            'no_confirmation_claim_from_development_round': True,
            'no_eval_reset_reuse': True,
        },
        'source_closure': source_closure(),
        'notes': [
            'G05 registers PARAMETER_COMPRESSION, not ACCELERATION_ONLY: a student that is '
            'still 266M parameters is DELIVERED_ACCELERATED_POLICY, not compact',
            'the distillation arm is teacher-action supervised policy distillation with a '
            'fixed target cache; it is not a OneDP reproduction and carries no score/KL claim',
            'historical student_train.py already trains an ACT behaviour-cloning student; it '
            'is not a distilled student and may not be cited as prior distillation',
            'the existing checkpoint machinery (atomic commit, full training state, resume '
            'equivalence) is reused for G05 rather than reimplemented',
            'teacher targets are cached offline; sampling 100 DP steps per minibatch inside '
            'the training loop is not registered',
            'G03/G04 evidence is hashed read-only in '
            'reports/deployment_direction_20261003/rev_000/EVIDENCE_CLOSURE.json before any '
            'G05 byte was written',
        ],
    }
    validate_protocol(doc)
    if target_digest_prefix:
        got = protocol_digest(doc)
        if not got.startswith(target_digest_prefix):
            raise ValueError(f'digest {got} does not start with {target_digest_prefix}')
    return doc


#: The reset window G05-F actually consumed. Re-scoring the frozen checkpoints on
#: exactly these resets is a debugging causal experiment (before/after), not an
#: estimate, so the window is registered as *used* and the repair round's own
#: development estimate runs on a fresh, disjoint window.
G05F_CONSUMED_RESET_WINDOW = ('G05-F-development-resets', 20261201, 25)
REPAIR_RESET_BASE = 20270101


def build_g05r_protocol(*, created_utc, env_reset_base=REPAIR_RESET_BASE,
                        shared_base_resets=25, max_windows=10000, seeds=(5101, 5102),
                        gates_frozen_utc=None, target_digest_prefix=None):
    """Construct the serving-repair protocol from the same verified inputs as G05.

    Identical teacher pins, normalization, student architecture, data binding,
    training spec and acceptance gates. What changes is registered, not implied:

    * the serving contract is written into the document and validated field by
      field, so the closed loop can no longer execute a different experiment than
      the one registered;
    * the information-contract note stops claiming full parity with the teacher,
      because the student's proprioception is current-frame only;
    * the frozen G05-F reset window is registered as *consumed*, and this round
      gets a fresh, disjoint development window;
    * the two DISTILLED checkpoints are labelled ``OLD_MISALIGNED_KD``: they were
      trained with lane-for-lane teacher alignment and cannot answer whether
      aligned teacher distillation helps.
    """
    doc = build_g05_protocol(created_utc=created_utc, env_reset_base=env_reset_base,
                             shared_base_resets=shared_base_resets,
                             max_windows=max_windows, seeds=seeds,
                             gates_frozen_utc=gates_frozen_utc)
    doc['protocol_id'] = REPAIR_PROTOCOL_ID
    doc['protocol_version'] = REPAIR_PROTOCOL_VERSION

    info = doc['information_contract']
    info['note'] = ('student and teacher share the two-frame visual history, the camera '
                    'set, the five width state vector and the 16/6 chunk contract; they do '
                    'NOT share proprioceptive history - the student sees the current frame '
                    'only. The G05 wording claimed full parity and is corrected here.')
    info['student_proprioception'] = 'current_frame_only'
    info['parity_scope'] = 'two_frame_visual_and_chunk_contract_only'

    doc['serving_contract'] = {
        'version': SERVING_CONTRACT_VERSION,
        'observation_history': {
            'n_obs_steps': int(info['n_obs_steps']),
            'update_rule': SERVING_HISTORY_UPDATE_RULE,
            'window_rule': SERVING_HISTORY_WINDOW_RULE,
            'fill_rule': SERVING_HISTORY_FILL_RULE,
            'note': 'the window handed to the policy at step k is the last n_obs_steps '
                    'observations the environment actually produced; the first window is '
                    'padded by replicating the oldest real frame',
        },
        'action_execution': {
            'mode': SERVING_QUEUE_MODE,
            'generation_trigger': SERVING_GENERATION_TRIGGER,
            'n_obs_steps': int(info['n_obs_steps']),
            'executed_chunk_length': int(info['executed_chunk_length']),
            'student_served_slice': '[0, %d)' % info['executed_chunk_length'],
            'teacher_served_slice': '[%d, %d)' % (
                info['n_obs_steps'] - 1,
                info['n_obs_steps'] - 1 + info['executed_chunk_length']),
            'teacher_slice_rule': SERVING_TEACHER_SLICE_RULE,
            'note': 'one chunk generation, then one environment step per queued action; '
                    'a new chunk is generated only when the queue is empty',
        },
        'time_origin': {
            'student_chunk_origin': 'a[t]',
            'teacher_raw_full_origin': 'a[t-1]',
            'teacher_served_origin': 'a[t]',
            'kd_target_rule': SERVING_KD_TARGET_RULE,
            'note': 'the teacher raw horizon carries one past lane because LeRobot '
                    'action_delta_indices starts at 1-n_obs_steps; the served slice drops '
                    'it. The student chunk has no such lead-in',
        },
        'proprioception': dict(SERVING_PROPRIOCEPTION),
        'served_equivalence': {
            'claim': SERVED_EQUIVALENCE_CLAIM,
            'tolerance': SERVED_EQUIVALENCE_TOLERANCE,
            'max_abs_diff_m': SERVED_EQUIVALENCE_MAX_ABS_DIFF_M,
            'frozen_before': SERVED_EQUIVALENCE_FROZEN_BEFORE,
            'on_mismatch': SERVED_EQUIVALENCE_ON_MISMATCH,
            'measured_by': 'research/deployment_efficiency/g05r_audit.py --with-served',
            'note': 'same per-window seed, same preprocessing, same sampling path: the '
                    'aligned slice must reproduce the served output exactly. A mismatch is '
                    'a finding to explain, not a number to relax',
        },
        'replay': {
            'rule': SERVING_REPLAY_RULE,
            'labels': {'DISTILLED_seed5101': 'OLD_MISALIGNED_KD',
                       'DISTILLED_seed5102': 'OLD_MISALIGNED_KD'},
            'forward_replay_of': list(G05F_CONSUMED_RESET_WINDOW),
            'note': 'the two DISTILLED checkpoints were trained with lane-for-lane '
                    'teacher alignment; whatever they score can never be reported as '
                    'evidence for or against aligned teacher distillation',
        },
        'contract_tests': dict(SERVING_CONTRACT_TESTS),
    }

    evaluation = doc['evaluation']
    evaluation['forensic_replay'] = {
        'window': list(G05F_CONSUMED_RESET_WINDOW),
        'purpose': 'before/after paired debug of the serving repair on the frozen '
                   'checkpoints; never an estimate and never a confirmation',
        'excluded_from': ['training', 'hyperparameter selection', 'gate thresholds'],
    }
    evaluation['reset_window']['rule'] = (
        'fresh registered collision-free non-degenerate base resets, materialized at '
        'evaluation time; disjoint from G03/G04 and from the consumed G05-F window')

    policy = doc['seed_policy']
    policy['used_env_reset_bases'] = list(policy['used_env_reset_bases']) + [
        {'name': G05F_CONSUMED_RESET_WINDOW[0],
         'window': list(range(G05F_CONSUMED_RESET_WINDOW[1],
                              G05F_CONSUMED_RESET_WINDOW[1] + G05F_CONSUMED_RESET_WINDOW[2]))}]
    policy['note'] = ('the repair round uses a window disjoint from every earlier round '
                      'including the consumed G05-F development resets')

    doc['budget']['cap_hours'] = 49.0
    doc['budget']['phases'] = {
        'G05R-A': {'cap_gpu_hours': 2.0,
                   'action': 'serving-contract-repair-and-cpu-contract-tests'},
        'G05R-B': {'cap_gpu_hours': 16.0,
                   'action': 'zero-retrain-forensic-replay-on-the-consumed-window-then-'
                             'fresh-disjoint-development-round'},
        'G05R-C': {'cap_gpu_hours': 1.0, 'action': 'teacher-target-alignment-audit'},
        'G05R-D': {'cap_gpu_hours': 9.0, 'action': 'aligned-kd-1000-update-paired-pilot'},
        'G05R-E': {'cap_gpu_hours': 21.0,
                   'action': 'two-seed-full-training-under-the-repaired-contract'},
    }
    doc['budget']['note'] = (
        'phase caps are proposals inside one protocol identity; every phase needs its own '
        'authorization bound to this digest; nothing here launches itself')

    rules = doc['prohibitions']
    rules.update({
        'no_third_seed_to_rescue_the_result': True,
        'no_loss_descent_as_pilot_scientific_clearance': True,
        'no_onedp_or_consistency_before_serving_and_alignment_are_fixed': True,
        'no_coverage_or_selection_claim_from_the_old_misaligned_kd_arms': True,
        'no_final_eval_reset_into_training_or_selection': True,
        'no_retraining_before_the_forensic_replay_is_reported': True,
    })

    doc['notes'] = list(doc['notes']) + [
        'G05R repairs the serving contract of G05-LIGHTWEIGHT-PARAM-COMPRESSION-V1: the '
        'closed loop now pushes every new observation into the two-frame history and '
        'executes the registered executed_chunk_length actions per generated chunk',
        'the historical G05 runs, receipts, reports and the 625-episode development round '
        'are preserved byte for byte; the four frozen checkpoints are re-scored, not '
        'retrained, and the two DISTILLED ones keep the OLD_MISALIGNED_KD label',
        'the KD targets are compared only on the executed lane range, mapped by '
        'serving_slice_teacher(); comparing raw lane k against raw lane k is the defect '
        'this identity exists to make impossible',
    ]
    validate_protocol(doc)
    if target_digest_prefix:
        got = protocol_digest(doc)
        if not got.startswith(target_digest_prefix):
            raise ValueError(f'digest {got} does not start with {target_digest_prefix}')
    return doc


#: The window the repair round's development estimate consumes. The aligned
#: identity may not evaluate on it, exactly as it may not reuse the G05-F window.
REPAIR_CONSUMED_RESET_WINDOW = ('G05R-repair-development-resets', REPAIR_RESET_BASE, 25)
ALIGNED_RESET_BASE = 20270201
ALIGNED_KD_LAMBDA_DEFAULT = 0.5
SERVED_CACHE_SOURCE = 'runs/g05_teacher_cache_da970844c304'


def build_g05r2_protocol(*, created_utc, env_reset_base=ALIGNED_RESET_BASE,
                         shared_base_resets=25, max_windows=10000, seeds=(5101, 5102),
                         gates_frozen_utc=None, lambda_kd=ALIGNED_KD_LAMBDA_DEFAULT,
                         pilot_updates=1000, target_digest_prefix=None):
    """Construct the aligned-KD identity on top of the repaired serving contract.

    The single method change against G05/G05R: the DISTILLED arm supervises only
    the lanes the closed loop actually executes, mapped onto the student's lane
    origin by the registered teacher slice.

    ``L = L_BC(a[t..t+15], expert) + lambda_kd * L_KD(a[t..t+5], teacher_served)``

    ``lambda_kd`` is a pre-registered scalar (default 0.5, the KD share the legacy
    mixture gave the same term). It is registered here so it cannot be tuned
    against results; changing it is a new identity. The BC arm keeps the identical
    architecture, data, recipe and loss, so the pair differs in exactly one factor.

    The identity also carries:
    * the executed-lane target cache ``SERVED_TARGETS.npy [N, executed, 2]`` derived
      offline from the frozen raw cache (same per-window seed, so slicing equals
      re-sampling then slicing - no teacher GPU time);
    * a 1000-update paired pilot that cannot be cleared by a falling loss: four
      measured evidence items are required before a second seed or the full budget.
    """
    doc = build_g05r_protocol(created_utc=created_utc, env_reset_base=env_reset_base,
                              shared_base_resets=shared_base_resets,
                              max_windows=max_windows, seeds=seeds,
                              gates_frozen_utc=gates_frozen_utc)
    doc['protocol_id'] = ALIGNED_PROTOCOL_ID
    doc['protocol_version'] = ALIGNED_PROTOCOL_VERSION

    executed = int(doc['information_contract']['executed_chunk_length'])
    doc['training']['arms']['DISTILLED'] = {
        'loss': ALIGNED_KD_LOSS,
        'lambda_kd': float(lambda_kd),
        'kd_lane_range': [0, executed],
        'served_targets': 'SERVED_TARGETS.npy',
        'lambda_rationale': (
            'pre-registered, not tuned: lambda_kd = the coefficient the legacy DISTILLED '
            'arm already gave its teacher term (0.5). Holding the teacher coefficient '
            'byte-identical means the single registered difference against G05/G05R is the '
            'lane range itself - aligned executed lanes versus the raw sixteen - which is '
            'what this identity exists to test. It is not a claim that 0.5 is optimal, and '
            'it may not be revisited after a result; a different value is a different '
            'identity'),
        'note': 'the KD term scores only the executed lanes, mapped by '
                'align_teacher_target; passing the raw horizon is refused by the loss',
    }

    doc['served_cache'] = {
        'file': 'SERVED_TARGETS.npy',
        'shape': SERVED_TARGETS_SHAPE_RULE,
        'executed_chunk_length': executed,
        'slice_rule': SERVING_TEACHER_SLICE_RULE,
        'derivation': 'offline slice of a raw full-horizon cache; the same per-window '
                      'seed, so no teacher re-sampling',
        'source_cache': SERVED_CACHE_SOURCE,
        'builder': 'runs/g05r2_dispatch.py --round served-cache',
        'must_be_receipt_bound': True,
        'window_pool': 'the aligned arm trains on the cache window list, so the target '
                       'rows and the training pool cannot drift apart',
    }

    doc['pilot'] = {
        'stage': 'G05R2-D aligned-KD 1000-update paired pilot',
        'updates': int(pilot_updates),
        'pair': ['BC_ONLY', 'DISTILLED'],
        'seed': int(seeds[0]),
        'clearance_required_evidence': list(PILOT_EVIDENCE_ITEMS),
        'clearance_rule': PILOT_CLEARANCE_RULE,
        'loss_descent_is_not_clearance': True,
        'second_seed_unlock': 'only_after_pilot_clearance_receipt',
        'tool': 'research/deployment_efficiency/g05r2_pilot.py',
        'receipt': 'runs/g05r2_pilot_<digest12>/PILOT_CLEARANCE.json',
        'closed_loop_prefix': 'a small registered development prefix on the repaired '
                              'serving contract; it needs a GPU and its own authorization',
    }

    policy = doc['seed_policy']
    policy['used_env_reset_bases'] = list(policy['used_env_reset_bases']) + [
        {'name': REPAIR_CONSUMED_RESET_WINDOW[0],
         'window': list(range(REPAIR_CONSUMED_RESET_WINDOW[1],
                              REPAIR_CONSUMED_RESET_WINDOW[1] + REPAIR_CONSUMED_RESET_WINDOW[2]))}]
    # The forensic before/after block belongs to the repair round, not to the
    # aligned identity: this round evaluates on its own fresh window.
    doc['evaluation'].pop('forensic_replay', None)
    doc['evaluation']['reset_window']['rule'] = (
        'fresh registered collision-free non-degenerate base resets, materialized at '
        'evaluation time; disjoint from G03/G04, from the consumed G05-F window and from '
        'the G05R repair window')

    doc['budget']['cap_hours'] = 26.0
    doc['budget']['phases'] = {
        'G05R2-A': {'cap_gpu_hours': 1.0,
                    'action': 'derive-the-executed-lane-target-cache-cpu-only'},
        'G05R2-D': {'cap_gpu_hours': 2.0, 'action': '1000-update-paired-pilot-both-arms'},
        'G05R2-C': {'cap_gpu_hours': 1.0,
                    'action': 'pilot-clearance-check-held-out-and-aligned-metrics'},
        'G05R2-E': {'cap_gpu_hours': 16.0, 'action': 'two-seed-full-training-both-arms'},
        'G05R2-F': {'cap_gpu_hours': 6.0, 'action': 'development-evaluation-625-episodes'},
    }
    doc['budget']['note'] = (
        'G05R2-A and G05R2-C are CPU-only; every phase still needs its own '
        'authorization bound to this digest, and G05R2-E refuses to start without the '
        'G05R2-D clearance receipt')

    rules = doc['prohibitions']
    rules.update({
        'no_lambda_tuning_against_results': True,
        'no_second_seed_before_pilot_clearance': True,
        'no_full_budget_before_pilot_clearance': True,
        'no_raw_horizon_kd_target': True,
    })

    doc['notes'] = list(doc['notes']) + [
        'G05R2 changes exactly one factor against the repaired contract: the KD target '
        'becomes the executed six lanes instead of the raw sixteen',
        'the executed-lane cache is derived offline from the frozen raw cache, so the KD '
        'supervision is auditable against the same numbers the alignment audit reported',
        'the pilot clearance refuses a falling loss: held-out episode prediction, the '
        'aligned executable-six metric, a closed-loop development prefix and the serving '
        'contract integration test are all required first',
    ]
    validate_protocol(doc)
    if target_digest_prefix:
        got = protocol_digest(doc)
        if not got.startswith(target_digest_prefix):
            raise ValueError(f'digest {got} does not start with {target_digest_prefix}')
    return doc
