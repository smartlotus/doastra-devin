"""Outcome-free historical capture compatibility, only in a gated cloud process.

No native imports occur at module import. Exact equality is an observation,
never an executable-source attestation or physical-independence admission.
"""
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace


JOINTS = ('Rotation', 'Pitch', 'Elbow', 'Wrist_Pitch', 'Wrist_Roll')
CAMERAS = ('cam_top', 'cam_side')
CAPS = dict(model_compilations=1, data_allocations=1, renderer_allocations=1,
            resets=50, reset_keyframes=50, forwards=100, renders=200,
            scene_updates=200, name_lookups=32)


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def encode(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n').encode()


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.pending')
    with temporary.open('xb') as stream:
        stream.write(encode(value)); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def append(path, value):
    with Path(path).open('ab') as stream:
        stream.write(encode(value)); stream.flush(); os.fsync(stream.fileno())


class OperationLedger:
    """Reserve before invocation; an interrupted/failed call remains pending.

    Nested calls (env.reset -> mj_forward/render) have separate intent IDs.
    This is a single-use ledger, with no resume or automatic replay path.
    """
    def __init__(self, directory, run_id, binding, deadline, stopped, caps=None):
        self.directory = Path(directory)
        self.run_id, self.binding = run_id, binding
        self.deadline, self.stopped = deadline, stopped
        self.caps = dict(CAPS if caps is None else caps)
        self.reserved = dict.fromkeys(self.caps, 0)
        self.committed = dict.fromkeys(self.caps, 0)
        self.pending = {}; self.serial = 0; self.failed = False
        self.snapshot()

    def snapshot(self):
        save(self.directory/'OPERATION_LEDGER.json', dict(run_id=self.run_id,
             binding=self.binding, reserved=self.reserved, committed=self.committed,
             pending=self.pending, failed=self.failed, caps=self.caps,
             automatic_replay=False, physics_steps=0, policy_queries=0, optimizer_updates=0))

    def check(self):
        require(not self.failed, 'An earlier native operation failed; reconcile pending evidence')
        require(not self.stopped(), 'STOP blocks a new native operation')
        require(time.monotonic() < self.deadline, 'Native operation deadline exhausted')

    def call(self, kind, function, *args, **kwargs):
        self.check()
        require(kind in self.caps and self.reserved[kind] < self.caps[kind], 'Operation cap: '+kind)
        self.serial += 1; token = str(self.serial)
        self.reserved[kind] += 1
        self.pending[token] = dict(kind=kind, intent_monotonic=time.monotonic())
        self.snapshot()
        append(self.directory/'OPERATIONS.jsonl', dict(event='INTENT', id=token, **self.pending[token]))
        try:
            result = function(*args, **kwargs)
        except BaseException:
            self.failed = True; self.snapshot()
            raise
        self.committed[kind] += 1
        del self.pending[token]
        append(self.directory/'OPERATIONS.jsonl', dict(event='COMMIT', id=token, kind=kind,
               committed_monotonic=time.monotonic()))
        self.snapshot()
        return result


def compare_array(original, candidate):
    """Fixed descriptive metrics. No thresholds, fitting, or image selection."""
    import numpy as np
    original, candidate = np.asarray(original), np.asarray(candidate)
    same_layout = original.shape == candidate.shape and original.dtype == candidate.dtype
    row = dict(original_shape=list(original.shape), candidate_shape=list(candidate.shape),
               original_dtype=str(original.dtype), candidate_dtype=str(candidate.dtype),
               original_sha256=hashlib.sha256(original.tobytes(order='C')).hexdigest(),
               candidate_sha256=hashlib.sha256(candidate.tobytes(order='C')).hexdigest(),
               exact_byte_equal=bool(same_layout and original.tobytes(order='C') == candidate.tobytes(order='C')))
    require(original.shape == candidate.shape, 'Candidate observation shape differs')
    require(np.isfinite(original).all() and np.isfinite(candidate).all(), 'Nonfinite observation')
    error = candidate.astype(np.float64)-original.astype(np.float64)
    row.update(max_abs_error=float(np.abs(error).max()), mae=float(np.abs(error).mean()),
               rmse=float(np.sqrt(np.mean(error*error))))
    if original.ndim == 3:
        require(original.shape[-1] == 3, 'Expected RGB channels')
        row.update(per_channel_max_abs_error=np.abs(error).max(axis=(0, 1)).tolist(),
                   differing_pixel_fraction=float(np.any(original != candidate, axis=-1).mean()))
    else:
        require(original.shape == (), 'Expected scalar or RGB image')
        row.update(original_value=float(original), candidate_value=float(candidate),
                   exact_numeric_equal=bool(original == candidate))
    return row


def verify_file(path, pin):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Missing or linked pinned input: '+str(path))
    require(sha(path) == pin['sha256'], 'Input SHA differs: '+str(path))
    if 'bytes' in pin:
        require(path.stat().st_size == pin['bytes'], 'Input byte count differs')
    return dict(path=str(path.resolve()), bytes=path.stat().st_size, sha256=pin['sha256'])


def validate_manifest(cohorts):
    require(isinstance(cohorts, list) and [r['name'] for r in cohorts] == ['G03', 'G04'], 'Exact ordered G03/G04 cohorts required')
    seeds = []
    for cohort in cohorts:
        document = cohort['observation_manifest']['document']
        rows = document['manifest']
        require(document['count'] == 25 and len(rows) == 25, 'Exactly 25 original captures per cohort required')
        require(cohort['npz']['name'] == cohort['name']+'.npz', 'Exact flat NPZ name required')
        for row in rows:
            seed = row['reset_seed']
            require(type(seed) is int and row['observation_id'] == f'reset_{seed}_frame_0000', 'Original observation/seed binding differs')
            seeds.append(seed)
    require(len(set(seeds)) == 50, 'Distinct 50 original resets required')


def backend_reset(source):
    """Compile only the original undecorated method AST without transformation."""
    tree = ast.parse(source)
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RealBackend']
    require(len(classes) == 1, 'One original RealBackend required')
    functions = [n for n in classes[0].body if isinstance(n, ast.FunctionDef) and n.name == 'reset']
    require(len(functions) == 1 and not functions[0].decorator_list, 'One undecorated reset required')
    function = functions[0]
    scope = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), 'pinned_historical_backend_reset', 'exec'), scope)
    return scope['reset'], hashlib.sha256(ast.dump(function, include_attributes=False).encode()).hexdigest()


def native_proxy(mj, ledger):
    """Local environment namespace proxy; never patch the installed module."""
    allocated_renderers = []
    class Renderer:
        def __init__(self, *args, **kwargs):
            self.inner = ledger.call('renderer_allocations', mj.Renderer, *args, **kwargs)
            self.closed = False
            allocated_renderers.append(self)

        def update_scene(self, *args, **kwargs):
            return ledger.call('scene_updates', self.inner.update_scene, *args, **kwargs)

        def render(self, *args, **kwargs):
            return ledger.call('renders', self.inner.render, *args, **kwargs)

        def close(self):
            # Resource release must still run after STOP/deadline. No compute is resumed.
            if self.closed:
                return
            append(ledger.directory/'OPERATIONS.jsonl', dict(event='CLEANUP_INTENT', kind='renderer_close'))
            self.inner.close()
            self.closed = True
            append(ledger.directory/'OPERATIONS.jsonl', dict(event='CLEANUP_COMMIT', kind='renderer_close'))

    def blocked(*args, **kwargs):
        raise ValueError('Physics stepping and unknown native entry points are forbidden')

    return SimpleNamespace(MjModel=SimpleNamespace(from_xml_path=lambda *a, **k: ledger.call('model_compilations', mj.MjModel.from_xml_path, *a, **k)),
        MjData=lambda *a, **k: ledger.call('data_allocations', mj.MjData, *a, **k), Renderer=Renderer,
        mjtObj=mj.mjtObj,
        mj_name2id=lambda *a, **k: ledger.call('name_lookups', mj.mj_name2id, *a, **k),
        mj_forward=lambda *a, **k: ledger.call('forwards', mj.mj_forward, *a, **k),
        mj_resetDataKeyframe=lambda *a, **k: ledger.call('reset_keyframes', mj.mj_resetDataKeyframe, *a, **k),
        mj_step=blocked, mj_step1=blocked, mj_step2=blocked, allocated_renderers=allocated_renderers)


def stopped(spec, process_directory):
    for root in (Path(spec['stop_root']), Path(process_directory)):
        for name in ('STOP', 'STOP.json'):
            path = root/name
            if not path.exists():
                continue
            if name == 'STOP':
                return True
            value = json.loads(path.read_bytes())
            if value.get('run_id') in (None, spec['run_id']):
                return True
    return False


def execute(payload, process_directory):
    spec = payload['spec']
    require(Path.cwd().resolve() == Path('/kaggle/working').resolve(), 'Cloud /kaggle/working cwd required')
    require(spec['run_id'] and isinstance(spec['binding'], str) and len(spec['binding']) == 64, 'Bound run identity required')
    deadline = spec['deadline_monotonic']
    require(math.isfinite(deadline) and time.monotonic() < deadline, 'Expired finite deadline')
    require(not stopped(spec, process_directory), 'STOP blocks capture workload')
    validate_manifest(spec['cohorts'])
    source_root = Path(spec['source_root']).resolve()
    verified = []
    for relative, pin in spec['modules'].items():
        file = source_root/relative
        require(file.resolve().is_relative_to(source_root), 'Module outside source root')
        verified.append(verify_file(file, dict(sha256=pin) if isinstance(pin, str) else pin))
    backend_path = source_root/'historical_spatial_backend.py'
    verified.append(verify_file(backend_path, dict(sha256=spec['historical_backend_sha256'])))
    reset_method, reset_ast_sha = backend_reset(backend_path.read_text())
    env_source, scene = Path(spec['env_source']), Path(spec['scene'])
    verified.append(verify_file(env_source/'env_gym_ee.py', spec['runtime']['native_paths']['env']))
    verified.append(verify_file(scene, spec['runtime']['native_paths']['scene']))
    for pin in spec.get('environment_files', []):
        verified.append(verify_file(pin['path'], pin))
    observation_directory = Path(spec.get('observation_directory', payload.get('observation_directory', ''))).resolve()
    # Validate original manifest bytes separately from the parsed document. Never
    # hash a reserialized JSON document as a substitute for historical bytes.
    for cohort in spec['cohorts']:
        verified.append(verify_file(observation_directory/cohort['npz']['name'], cohort['npz']))
        pin = cohort['observation_manifest']
        manifest_name = pin.get('name', cohort['name']+'_OBSERVATION_MANIFEST.json')
        require(Path(manifest_name).name == manifest_name, 'Flat original manifest name required')
        manifest_path = observation_directory/manifest_name
        verified.append(verify_file(manifest_path, pin))
        require(json.loads(manifest_path.read_bytes()) == pin['document'], 'Parsed original manifest differs')
    # Native/runtime imports only after static source, input and manifest checks.
    import numpy as np
    import mujoco
    require(np.__version__ == '2.2.6' and mujoco.__version__ == '3.3.7', 'Pinned runtime version differs')
    require(os.environ.get('MUJOCO_GL') == 'egl', 'Pinned EGL renderer required')
    verified.append(verify_file(Path(mujoco.__file__).parent/'libmujoco.so.3.3.7', dict(sha256=spec['runtime']['mujoco_library_sha256'])))
    originals = {}
    for cohort in spec['cohorts']:
        expected = {r['observation_id']+'__'+key for r in cohort['observation_manifest']['document']['manifest'] for key in CAMERAS+JOINTS}
        with np.load(observation_directory/cohort['npz']['name'], allow_pickle=False) as archive:
            require(len(archive.files) == len(expected) and set(archive.files) == expected, 'Original NPZ key set differs')
            values = {key: archive[key] for key in sorted(expected)}
        for key, value in values.items():
            image = key.rsplit('__', 1)[1] in CAMERAS
            require(value.shape == ((224, 224, 3) if image else ()) and
                    value.dtype == np.dtype('uint8' if image else 'float64') and np.isfinite(value).all(), 'Original array layout differs')
        originals[cohort['name']] = values
    directory = Path(process_directory)/'capture_compatibility'
    directory.mkdir(exist_ok=False)
    (directory/'rows').mkdir()
    save(directory/'INPUT_VERIFICATION.json', dict(files=verified, backend_reset_ast_sha256=reset_ast_sha,
         cohorts=spec['cohorts'], native_side_effects_started=False))
    ledger = OperationLedger(directory, spec['run_id'], spec['binding'], deadline, lambda: stopped(spec, process_directory))
    env = None; proxy = None; failure = None; completed = 0; image_exact = scalar_exact = 0
    field_metrics = {cohort['name']: {key: dict(compared=0, exact_bytes=0, max_abs_error=0., sum_mae=0.)
                                     for key in CAMERAS+JOINTS} for cohort in spec['cohorts']}
    try:
        ledger.check()
        # Load an isolated source namespace, not an already cached env module.
        sys.path.insert(0, str(env_source))
        require('helper' not in sys.modules, 'Unexpected preimported helper namespace')
        module_spec = importlib.util.spec_from_file_location('capture_pinned_environment', env_source/'env_gym_ee.py')
        module = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(module)
        require(Path(sys.modules['helper'].__file__).resolve() == (env_source/'helper.py').resolve(), 'Imported helper path differs')
        proxy = native_proxy(mujoco, ledger)
        module.mujoco = proxy
        env = module.PushT(str(scene), max_steps=1000)
        from OpenGL.GL import GL_RENDERER, GL_VENDOR, GL_VERSION, glGetString
        env.renderer.inner._gl_context.make_current()
        render_identity = {name: (glGetString(token) or b'').decode() for name, token in
                           [('vendor', GL_VENDOR), ('renderer', GL_RENDERER), ('version', GL_VERSION)]}
        save(directory/'RENDERER.json', dict(render_identity, mujoco=mujoco.__version__, numpy=np.__version__,
             MUJOCO_GL=os.environ.get('MUJOCO_GL'), egl_vendor_file=os.environ.get('__EGL_VENDOR_LIBRARY_FILENAMES'),
             egl_vendor_file_sha256=(sha(os.environ['__EGL_VENDOR_LIBRARY_FILENAMES'])
                 if os.environ.get('__EGL_VENDOR_LIBRARY_FILENAMES') else None),
             python_executable=sys.executable, python_version=sys.version,
             render_width=int(env.width), render_height=int(env.height),
             original_capture_renderer_identity='UNKNOWN', source_attestation=False))
        require('NVIDIA' in render_identity['vendor'], 'Expected NVIDIA EGL vendor')
        model = env.model
        def native_list(name):
            return np.asarray(getattr(model, name)).tolist()
        cameras = {name: native_list(name) for name in
                   ('cam_pos', 'cam_quat', 'cam_fovy', 'cam_ipd', 'cam_mode', 'cam_bodyid', 'cam_targetbodyid',
                    'cam_resolution', 'cam_sensorsize', 'cam_intrinsic') if hasattr(model, name)}
        mappings = []
        require(tuple(env.act_names) == JOINTS, 'Exact historical named joint order required')
        for name, actuator in zip(env.act_names, env.act_ids):
            require(actuator >= 0, 'Historical actuator lookup missing')
            joint = int(model.actuator_trnid[actuator, 0]); address = int(model.jnt_qposadr[joint])
            require(0 <= joint < model.njnt and 0 <= actuator < model.nq, 'Historical actuator/joint mapping invalid')
            mappings.append(dict(name=name, actuator_id=int(actuator), actuator_trnid=model.actuator_trnid[actuator].tolist(),
                joint_id=joint, joint_name=model.joint(joint).name, jnt_qposadr=address,
                historical_qpos_index=int(actuator), joint_type=int(model.jnt_type[joint]),
                joint_limited=bool(model.jnt_limited[joint]), joint_range=model.jnt_range[joint].tolist(),
                units='radians for hinge; meters for slide; native MuJoCo qpos otherwise'))
        save(directory/'COMPILED_MODEL.json', dict(cameras=cameras,
             camera_names=[model.camera(index).name for index in range(model.ncam)],
             observation_cameras={'cam_top':'top_view','cam_side':'side_view'}, joints=mappings,
             dimensions={k:int(getattr(model,k)) for k in ('nq','nv','nu','ncam')},
             visual_global_fovy=float(model.vis.global_.fovy), visual_znear=float(model.vis.map.znear),
             visual_zfar=float(model.vis.map.zfar), statistic_extent=float(model.stat.extent),
             timestep=float(model.opt.timestep), source_files=verified))
        original_reset = env.reset
        env.reset = lambda *a, **k: ledger.call('resets', original_reset, *a, **k)
        standin = SimpleNamespace(env=env, np=np, mj=module.mujoco)
        for cohort in spec['cohorts']:
            for item in cohort['observation_manifest']['document']['manifest']:
                ledger.check()
                obs = reset_method(standin, dict(kind='home', delta=[0., 0.]), item['reset_seed'])
                require(set(obs) == set(CAMERAS+JOINTS), 'Candidate observation keys differ')
                fields = {}
                arrays = {}
                for key in CAMERAS+JOINTS:
                    candidate = np.asarray(obs[key]); original = originals[cohort['name']][item['observation_id']+'__'+key]
                    fields[key] = compare_array(original, candidate)
                    arrays['candidate__'+key] = candidate
                    if key not in CAMERAS:
                        mapping = mappings[JOINTS.index(key)]
                        fields[key].update(mapping=mapping, qpos_at_historical_selector=float(env.data.qpos[mapping['historical_qpos_index']]),
                            actual_named_joint_coordinate=float(env.data.qpos[mapping['jnt_qposadr']]))
                for name in ('qpos','qvel','act','ctrl','mocap_pos','mocap_quat','qacc_warmstart','xpos','xquat','cam_xpos','cam_xmat'):
                    arrays['native__'+name] = np.asarray(getattr(env.data, name)).copy()
                arrays.update(native__time=np.asarray(env.data.time), native__target_body_pos=model.body_pos[env.sign_body].copy(),
                              wrapper__step=np.asarray(env.current_step), reset__seed=np.asarray(item['reset_seed']))
                filename = f'{completed:03d}_{cohort["name"]}_{item["reset_seed"]}.npz'
                path = directory/'rows'/filename
                with path.open('xb') as stream:
                    np.savez_compressed(stream, **arrays); stream.flush(); os.fsync(stream.fileno())
                append(directory/'COMPARISONS.jsonl', dict(order=completed, cohort=cohort['name'], **item, fields=fields,
                     native_evidence=dict(path='rows/'+filename, bytes=path.stat().st_size, sha256=sha(path)),
                     mismatch_fields=[key for key, row in fields.items() if not row['exact_byte_equal']]))
                for key, comparison in fields.items():
                    metric = field_metrics[cohort['name']][key]
                    metric['compared'] += 1
                    metric['exact_bytes'] += comparison['exact_byte_equal']
                    metric['max_abs_error'] = max(metric['max_abs_error'], comparison['max_abs_error'])
                    metric['sum_mae'] += comparison['mae']
                image_exact += sum(fields[key]['exact_byte_equal'] for key in CAMERAS)
                scalar_exact += sum(fields[key]['exact_byte_equal'] for key in JOINTS)
                completed += 1
        require(ledger.committed == dict(CAPS, name_lookups=ledger.committed['name_lookups']) and not ledger.pending,
                'Full native operation counts differ')
    except Exception as error:
        failure = dict(type=type(error).__name__, message=str(error)[:800])
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as error:
                failure = failure or dict(type=type(error).__name__, message='Cleanup: '+str(error)[:700])
        if proxy is not None:
            for renderer in proxy.allocated_renderers:
                try:
                    renderer.close()
                except Exception as error:
                    failure = failure or dict(type=type(error).__name__, message='Renderer cleanup: '+str(error)[:650])
    summary = dict(status='CAPTURE_COMPATIBILITY_COMPUTED' if failure is None else 'CAPTURE_COMPATIBILITY_INCOMPLETE',
        run_id=spec['run_id'], binding=spec['binding'], completed_captures=completed,
        compared_images=completed*2, compared_scalars=completed*5,
        exact_image_matches=image_exact, exact_scalar_matches=scalar_exact,
        cohort_field_metrics=field_metrics,
        reserved=ledger.reserved, committed=ledger.committed, pending=ledger.pending, failure=failure,
        interpretation='Conditional compatibility with one pinned source/runtime candidate; no fitted tolerance or source-identity attestation',
        formal_A2_execution_enabled=False, physical_exclusions_admitted=False, source_attestation=False,
        new_Y_labels=0, policy_queries=0, optimizer_updates=0, physics_steps=0, automatic_replay=False)
    save(directory/'SUMMARY.json', summary)
    files = [dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path)) for path in sorted(directory.rglob('*')) if path.is_file()]
    result = dict(summary, artifacts=files)
    require(len(encode(result)) <= 65536, 'Compact return exceeds 64 KiB')
    return result
