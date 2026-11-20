"""Bounded, offline P0/P1 evidence inspection; never constructs a model or environment."""
from pathlib import Path
import argparse
import ast
import datetime
import hashlib
import importlib.util
import json
import re
import time
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / 'plans/20261018_state_robust_visual_control'
OUT = ROOT / 'reports/state_robust_visual_control_20261018'
USER_PLAN = PLAN / 'L1_LONG_TERM_DIRECTION_AI_EXECUTION_20261018.md'
MANIFEST = ROOT / 'reports/fte_paper_act_baseline_20261017/ACT_DATA_MANIFEST.json'
SOURCE = Path('C:/Users/28389/Desktop/lerobot/so101-workspace')
XML = SOURCE / 'reference/pushT-so100/chernyadev mujoco_menagerie add-so-arm100 trs_so_arm100/human_env.xml'
ENV = SOURCE / 'work/pushT-so100/src/env_gym_ee.py'
NAMES = ['Rotation', 'Pitch', 'Elbow', 'Wrist_Pitch', 'Wrist_Roll']
ALIASES = {
    'reports/20261018_smolvla_small_adaptation_pilot/CONTRACT.json':
        'plans/20261018_smolvla_small_adaptation_pilot/CONTRACT.json',
    'reports/generalization_adapters_20260922/PILOT_DESIGN.json':
        'plans/20260922_long_term_generalization/PILOT_DESIGN.json',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(path):
    path = Path(path)
    before = path.stat()
    fingerprint = sha(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError('Input changed while hashing: ' + str(path))
    return dict(path=str(path), bytes=after.st_size, mtime_ns=after.st_mtime_ns,
                mtime=datetime.datetime.fromtimestamp(after.st_mtime,
                    datetime.timezone(datetime.timedelta(hours=8))).isoformat(), sha256=fingerprint)


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def source_audit():
    """Read every mandatory source and report, resolving two incorrect supplied paths explicitly."""
    started = time.monotonic()
    if (OUT / 'P0_INPUT_INVENTORY.json').exists():
        raise FileExistsError('Existing audit must be inspected, not overwritten')
    text = USER_PLAN.read_text(encoding='utf-8-sig')
    p0 = text.split('### 必读文件和目录', 1)[1].split('同时用递归索引', 1)[0]
    requested = re.findall(r'^- (.+)$', p0, re.M)
    if len(requested) != 26:
        raise ValueError('Mandatory source list changed; inspect the new user plan')
    files = []
    linked_runs = set()
    for name in requested:
        actual = ALIASES.get(name, name)
        path = ROOT / actual
        content = path.read_text(encoding='utf-8-sig')
        if path.suffix == '.py':
            ast.parse(content)
        elif path.suffix == '.json':
            json.loads(content)
        snippets = [v for v in content.splitlines()
                    if v.startswith(('#', '|')) or re.search(
                        r'FAIL|UNKNOWN|INCOMPLETE|STOP_|not.established|Registered reading', v)]
        files.append(dict(requested=name, resolved=actual, identity=identity(path),
                          excerpts=snippets[:35], excerpt_is_not_a_substitute_for_source=True))
        for candidate in re.findall(r'runs/[A-Za-z0-9_/.-]+', content):
            run = ROOT / '/'.join(candidate.rstrip('.').split('/')[:2])
            if run.is_dir():
                linked_runs.add(run)
    extras = [USER_PLAN, ENV, XML, XML.parent / 'so_arm100_leader.xml', MANIFEST,
              ROOT / 'research/short01_act_data_20261017.py',
              ROOT / 'research/short01_act_model_20261017.py',
              ROOT / 'research/short01_act_smoke_20261017.py',
              ROOT / 'research/short01_act_evaluation_20261017.py',
              ROOT / 'research/skill_recovery/teacher_rollouts.py',
              ROOT / 'research/skill_recovery/rollout.py', Path(__file__)]
    extra_identities = []
    for path in extras:
        content = path.read_text(encoding='utf-8-sig')
        if path.suffix == '.py':
            ast.parse(content)
        extra_identities.append(identity(path))
    roots = {ROOT / Path(v['resolved']).parent for v in files if v['resolved'].startswith('reports/')}
    roots |= linked_runs | {PLAN, ROOT / 'runs/rbc_teacher_rollouts_20261006',
                            ROOT / 'plans/20261017_short01_act_evaluation'}
    indexed = {}
    for folder in sorted(roots):
        for path in folder.rglob('*'):
            if path.is_file():
                stat = path.stat()
                indexed[path.relative_to(ROOT).as_posix()] = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    save('P0_RELATED_ARTIFACT_INDEX.json', dict(scope='Navigation only; no status or eligibility inference', files=indexed))
    save('P0_INPUT_INVENTORY.json', dict(mandatory_count=len(files), files=files,
        additional_sources=extra_identities, explicit_path_corrections=ALIASES,
        wall_seconds=time.monotonic() - started, no_model_or_environment=True))
    print(json.dumps(dict(stage='P0_INPUTS_READ', mandatory_count=len(files), indexed_files=len(indexed))))


def expanded_xml(path):
    node = ET.parse(path).getroot()
    for include in list(node.findall('include')):
        children = list(expanded_xml(path.parent / include.attrib['file']))
        at = list(node).index(include)
        node.remove(include)
        for i, child in enumerate(children):
            node.insert(at + i, child)
    return node


def data_audit():
    """Inspect saved arrays and real adapter output, with a 300-second wall bound and no policy calls."""
    started = time.monotonic()
    if (OUT / 'P1_DATA_AUDIT.json').exists():
        raise FileExistsError('Do not overwrite an existing data audit')
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    spec = importlib.util.spec_from_file_location('state_audit_source_adapter',
                        ROOT / 'research/short01_act_data_20261017.py')
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    xml = expanded_xml(XML)
    joint_names = []
    for world in xml.findall('worldbody'):
        joint_names.extend(v.attrib['name'] for v in world.iter()
                           if v.tag in ('joint', 'freejoint') and 'name' in v.attrib)
    actuators = [v.attrib for group in xml.findall('actuator') for v in group]
    if joint_names[:5] != NAMES or [v['name'] for v in actuators[:5]] != NAMES:
        raise ValueError('Actuator IDs are not the first five scalar joint qpos addresses')
    if [v['joint'] for v in actuators[:5]] != NAMES:
        raise ValueError('Actuator-to-joint transmission differs')
    source_hashes = []
    state_train = []
    records = []
    for row in manifest['rows']:
        if time.monotonic() - started > 300:
            raise TimeoutError('300-second offline data audit bound')
        folder = Path(row['folder'])
        folder.resolve().relative_to(ROOT)
        arrays = {}
        for name, expected in row['files_sha256'].items():
            p = folder / (name + '.npy')
            entry = identity(p)
            if entry['sha256'] != expected:
                raise ValueError('Bound ACT source hash drift: ' + str(p))
            source_hashes.append(entry)
            arrays[name] = np.load(p, mmap_mode='r', allow_pickle=False)
        steps = row['steps']
        for camera in ('cam_top', 'cam_side'):
            if arrays[camera].shape != (steps + 1, 224, 224, 3) or arrays[camera].dtype != np.uint8:
                raise ValueError('RGB shape/dtype mismatch')
        joints = arrays['joint_state']
        if joints.shape != (steps + 1, 5) or not np.isfinite(joints).all():
            raise ValueError('Saved state shape/value mismatch')
        with np.load(folder / 'episode.npz', allow_pickle=False) as native:
            equal = np.array_equal(native['qpos'][:, :5], joints)
        if not equal:
            raise ValueError('Saved state is not equal to first five native generalized positions')
        if row['split'] == 'train':
            state_train.append(np.asarray(joints[:steps], dtype=np.float64))
        records.append(dict(episode_id=row['episode_id'], split=row['split'], condition=row['condition'],
                            steps=steps, state_equals_saved_qpos_first5=True,
                            camera_shape=list(arrays['cam_top'].shape), terminal_excluded=True))
    values = np.concatenate(state_train)
    mean = values.mean(0)
    std = np.maximum(values.std(0), 1e-6)
    if not np.allclose(mean, manifest['stats']['state']['mean'], atol=1e-12, rtol=0):
        raise ValueError('Training-only mean mismatch')
    if not np.allclose(std, manifest['stats']['state']['std'], atol=1e-12, rtol=0):
        raise ValueError('Training-only std mismatch')
    batches = {}
    for split in ('train', 'validation'):
        ds = adapter.Dataset(manifest, split)
        indices = [(0, 0), (0, ds.rows[0]['steps'] - 1)]
        batch = ds.batch_numpy(indices)
        expected_keys = {'observation.images.cam_top', 'observation.images.cam_side',
                         'observation.state', 'action', 'action_is_pad'}
        if set(batch) != expected_keys or int(batch['action_is_pad'][1].sum()) != 15:
            raise ValueError('Learner field or terminal padding mismatch')
        raw = ds.arrays[0]
        inf = adapter.observation_numpy({k:raw[k][0] for k in ('cam_top','cam_side')},
                                         raw['joint_state'][0], manifest['stats'])
        identical = all(np.array_equal(batch[k][0], inf[k]) for k in inf)
        if not identical:
            raise ValueError('Training/backend observation preprocessing differs')
        batches[split] = dict(shapes={k:list(v.shape) for k,v in batch.items()},
            dtypes={k:str(v.dtype) for k,v in batch.items()},
            all_finite=all(bool(np.isfinite(v).all()) for v in batch.values()),
            tail_padding=15, training_backend_preprocessing_equal=identical)
    save('P1_DATA_AUDIT.json', dict(status='PASS_SAVED_DATA_AND_PREPROCESSING',
        source_manifest=identity(MANIFEST), state_fields=NAMES,
        state_semantics='Five measured hinge generalized positions in radians; not actuator command/force or task truth',
        qpos_addresses=list(range(5)), xml_joint_order=joint_names,
        actuators=actuators, episodes=records, arrays_verified=source_hashes,
        train_state=dict(count=len(values), mean=mean.tolist(), std=std.tolist(),
                         variance=values.var(0).tolist(), min=values.min(0).tolist(), max=values.max(0).tolist()),
        native_batches=batches, camera_rate_hz=10, observation_history_frames=1,
        predicted_action_chunk=16, executed_prefix=6,
        visual_sufficiency_status='PENDING_VISUAL_INSPECTION_NO_OBSERVABILITY_CLAIM',
        no_new_policy_model_physics_or_optimizer=True, wall_seconds=time.monotonic()-started))
    print(json.dumps(dict(stage='P1_SAVED_DATA_AUDITED', trajectories=len(records),
                          files_hashed=len(source_hashes), actual_batches=batches,
                          wall_seconds=time.monotonic()-started)))


def visual_sheet():
    from PIL import Image, ImageDraw
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    # Predefined examples: lexicographically first training episode in each of
    # home, x-minus, x-plus and y-minus; no performance-based selection.
    cells = ['home', 'target_x_m020', 'target_x_p020', 'target_y_m020']
    sheet = Image.new('RGB', (224 * 6, 256 * len(cells)), 'white')
    draw = ImageDraw.Draw(sheet)
    selected = []
    for i, cell in enumerate(cells):
        row = min((v for v in manifest['rows'] if v['split']=='train' and v['condition']==cell),
                  key=lambda v:v['episode_id'])
        folder = Path(row['folder'])
        times = [0, (row['steps']-1)//2, row['steps']-1]
        for j, t in enumerate(times):
            for k, camera in enumerate(('cam_top','cam_side')):
                array = np.load(folder / (camera+'.npy'),mmap_mode='r',allow_pickle=False)
                frame = np.asarray(array[t])
                sheet.paste(Image.fromarray(frame), ((j*2+k)*224,i*256+32))
                draw.text(((j*2+k)*224+3,i*256+3),f'{cell} t={t} {camera}',fill='black')
                selected.append(dict(episode_id=row['episode_id'],split='train',cell=cell,
                    anchor=t,camera=camera,sha256=hashlib.sha256(frame.tobytes()).hexdigest(),
                    shape=list(frame.shape),std=float(frame.std()),not_cropped=True))
    path = OUT/'P1_RGB_CONTACT_SHEET.png'
    if path.exists():raise FileExistsError(path)
    sheet.save(path)
    save('P1_VISUAL_SAMPLE_INDEX.json',dict(selection='First lexicographic training ID per fixed cell; first/middle/last executed anchors; both cameras',
        samples=selected,sheet=identity(path),scope='Saved RGB inspection only; no new render or environment'))
    print(json.dumps(dict(stage='P1_VISUAL_SHEET_SAVED',path=str(path),images=len(selected))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('sources','data','visual'))
    action = parser.parse_args().action
    {'sources':source_audit,'data':data_audit,'visual':visual_sheet}[action]()
