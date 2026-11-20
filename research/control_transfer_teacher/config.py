"""Source-bound preparation for a distinct experiment; CPU/read-only validation."""
import hashlib
import json
from pathlib import Path
from research.skill_recovery import common

ROOT = common.ROOT
PLAN = ROOT / 'plans/20261015_control_transfer_teacher_reachability'
RUN = ROOT / 'runs/control_transfer_teacher_20261015'
REPORT = ROOT / 'reports/control_transfer_teacher_reachability_20261015'
DRAFT = PLAN / 'CONTRACT_DRAFT.json'
FROZEN = PLAN / 'CONTRACT_FROZEN.json'
BINDING = PLAN / 'SAVED_INPUT_BINDING.json'
CASES = [('6101|recovery|2161015004', 360), ('6102|recovery|2161015008', 300)]
CAPS = dict(controls=1340, queries=224, restores=6, backend_initializations=12)
SECONDS = 2700
LABEL = '新失败态教师可恢复性'
BAT_NAMES = [p + LABEL + s + '.bat' for p, s in
             [('发车', ''), ('暂停', ''), ('恢复', ''), ('监控', ''), ('查看', '状态'), ('检查', '准备')]]


def scoped(path):
    p = Path(path).resolve()
    p.relative_to(ROOT.resolve())
    return p


def digest(c):
    return hashlib.sha256(json.dumps(c, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def shape(c, authorized=False):
    if c.get('digest') != digest({k: v for k, v in c.items() if k != 'digest'}):
        raise ValueError('contract digest changed')
    expected = dict(schema='control-transfer-teacher-v1', run=RUN.relative_to(ROOT).as_posix(),
        cases=[dict(key=k, cut_step=s) for k, s in CASES], caps=CAPS, cap_seconds=SECONDS,
        scheduler='DDPM', nfe=100, raw_slice=[1, 7], end_step=1000,
        success_dxy_m=.015, success_yaw_deg=5., new_reset_ids=0, reset_calls=0,
        optimizer_updates=0, automatic_downstream=False, attempts_per_chunk=2)
    if any(c.get(k) != v for k, v in expected.items()):
        raise ValueError('fixed scientific/operational scope changed')
    if authorized and (c.get('status') != 'FROZEN_AUTHORIZED' or c.get('launch_authorized') is not True
                       or not c.get('authorization_source')):
        raise ValueError('specific human launch instruction and frozen contract required')
    return c


def build():
    from research.student_state636 import native_resources
    from research.student636_teacher import teacher_resources
    binding = common.read_json(BINDING)
    if binding['status'] != 'PASS_SAVED_INPUT_BINDING_ONLY':
        raise ValueError('saved input binding required')
    for n, h in binding['files'].items():
        if common.sha256_file(scoped(ROOT / n)) != h:
            raise ValueError('saved source/input drift: ' + n)
    old = common.read_json(ROOT / 'plans/20261015_control_induced_transfer/TRANSFER_CONTRACT_FROZEN.json')
    teacher, resources = teacher_resources()
    if resources != binding['teacher']['readonly_files']:
        raise ValueError('prepared teacher identity drift')
    names = set(old['sources'])
    names.update(p.relative_to(ROOT).as_posix() for p in Path(__file__).parent.glob('*.py'))
    names.update(BAT_NAMES)
    names.update(['operations/control_transfer_teacher/entry.ps1', 'research/p1_closeout/pipeline.py',
                  'research/student636_teacher.py', 'research/student_state636.py',
                  'research/skill_recovery/teacher_feature_bridge.py',
                  'research/deployment_efficiency/g05_teacher_cache.py'])
    inputs = dict(binding['files'])
    inputs[BINDING.relative_to(ROOT).as_posix()] = common.sha256_file(BINDING)
    sources = {n: common.sha256_file(scoped(ROOT / n)) for n in sorted(names)}
    c = dict(schema='control-transfer-teacher-v1', status='PREPARED_NOT_AUTHORIZED',
        launch_authorized=False, authorization_source=None, run=RUN.relative_to(ROOT).as_posix(),
        cases=[dict(key=k, cut_step=s) for k, s in CASES], caps=CAPS, cap_seconds=SECONDS,
        scheduler='DDPM', nfe=100, raw_slice=[1, 7], end_step=1000,
        success_dxy_m=.015, success_yaw_deg=5., new_reset_ids=0, reset_calls=0,
        optimizer_updates=0, automatic_downstream=False, attempts_per_chunk=2,
        teacher_weights_sha256=teacher['weights_sha256'], teacher_resources=resources,
        native_resources=native_resources(), inputs=inputs, sources=sources,
        camera_health=old['camera_health'], source_run=old['run'],
        seed_rule='SHA256(weights SHA|root ID|original cut|absolute query step), first8 little endian modulo(2^31-1)',
        pause_boundary='Committed query plus at most six controls and a complete native checkpoint; Q only closes monitor.',
        recovery_rule='Two alternating native checkpoints per case; incomplete physical chunk may replay cached identical query once, with every attempted control charged inside1340. Unknown query output refuses resampling. No extra control allowance.',
        time_rule='2700 cumulative worker seconds at query/chunk safe boundaries; at most one admitted query/chunk and persistence may finish after the boundary. Crash-to-reentry wall gap is conservatively charged; clean pause waiting is excluded.',
        scope='Two posthoc fixed failure states and one teacher sampling stream each; not student learning, independent confirmation, novelty or physical impossibility.')
    c['digest'] = digest(c)
    return shape(c)


def validate(c, authorized=False):
    shape(c, authorized)
    required = {p.relative_to(ROOT).as_posix() for p in Path(__file__).parent.glob('*.py')}
    required.update(BAT_NAMES + ['operations/control_transfer_teacher/entry.ps1', 'research/p1_closeout/pipeline.py'])
    if not required <= set(c['sources']):
        raise ValueError('runtime source closure incomplete')
    for n, h in {**c['sources'], **c['inputs']}.items():
        if common.sha256_file(scoped(ROOT / n)) != h:
            raise ValueError('bound source/input changed: ' + n)
    from research.student_state636 import native_resources
    from research.student636_teacher import teacher_resources
    if native_resources() != c['native_resources'] or teacher_resources()[1] != c['teacher_resources']:
        raise ValueError('read-only native/teacher resource changed')
    return c
