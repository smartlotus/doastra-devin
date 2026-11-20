"""A small learnable endgame residual on top of the frozen ACT student, supervised from deploy-time signals only.

Why this exists: P04 proved the two remaining losses in `xy_only` are the student's OWN downward z command crossing
the workspace floor (-0.0835 mm and -0.655 mm) while the analytical corrector never touched those steps. This module
asks whether that endgame behaviour can live in student-side weights instead of a scripted helper. The success claim
is only ever about an *unassisted trained student*: when the residual is active the analytical corrector must be absent.

Privilege rule, enforced not asserted: the supervision target and every head feature are computed from the served
joint state, its forward kinematics, the known reset goal, the command stream and public workspace geometry. Object
pose, contacts, the recorded `ee_pose`, the success tracker, teacher/phase labels and any test payload are forbidden.
`audit_features` raises when such a name appears, and the committed head receipt stores the permitted list, so a
later edit cannot silently widen the contract.
"""
import hashlib

import numpy as np

from .attempt_capture import BOX_HIGH, BOX_LOW

VERSION = 'cubeplace-terminal-residual-v1'

#: The only channels the head and the supervisor may read. Anything else is privileged simulator truth.
PERMITTED_FEATURES = ('joint_state', 'ee_xyz_from_fk', 'known_goal_xy', 'integrated_command_target',
                      'candidate_command', 'queue_offset', 'carry_command_seen', 'opening_command_seen',
                      'public_workspace_floor_z')
FORBIDDEN_TOKENS = ('object', 'contact', 'success', 'tracker', 'lifted', 'teacher', 'label', 'phase',
                    'ee_pose', 'truth', 'test', 'reward')

DEFAULTS = {'hidden': 32, 'delta_max': 0.5, 'radius_m': 0.010, 'gain': 0.5, 'guard_z_m': 0.0005,
            'closed_min_steps': 3, 'commanded_lift_m': 0.030}


def validate(config):
    """Freeze the residual contract: this stage has no parameter-scan surface, exactly like the P02 helper."""
    if set(config) != {'version', *DEFAULTS} or config['version'] != VERSION:
        raise ValueError('Unknown terminal residual contract')
    if any(config[k] != v for k, v in DEFAULTS.items()):
        raise ValueError('P2 residual contract is fixed; no threshold/parameter scan')
    return dict(config)


def audit_features(names):
    """Refuse a privileged channel by name so training and deployment cannot diverge by reading more."""
    bad = sorted({str(n) for n in names if any(t in str(n).lower() for t in FORBIDDEN_TOKENS)})
    if bad:
        raise ValueError(f'Forbidden privileged feature(s) in residual contract: {bad}')
    return list(names)


def workspace_bounds():
    """The floor the residual guards is the environment's own rejection box, read back from its source.

    `TaskSpec` carries no workspace bounds, so the guard would otherwise be a copy of a literal inside
    `CubeEnv.step`. Refusing here is what ties the residual's geometry claim to the simulator's.
    """
    import inspect

    from .env import CubeEnv
    source = inspect.getsource(CubeEnv.step)
    if '[0.13, -0.12, 0.012]' not in source or '[0.32, 0.13, 0.21]' not in source:
        raise ValueError('CubeEnv.step no longer checks the workspace bounds the residual guard assumes')
    return np.asarray(BOX_LOW, dtype=float), np.asarray(BOX_HIGH, dtype=float)


class CommandMemory:
    """Episode memory of the commanded tool target and the endgame carry bit, from the command stream only.

    The update mirrors the P02 helper exactly (`> .5` closes, `<= 0` releases, lift measured against the run's
    minimum target z) but takes no observation beyond the executed commands, so the same object serves offline
    training frames and live deployment.
    """

    def __init__(self, *, start_target, max_delta, closed_min_steps=3, commanded_lift_m=0.030):
        self.target = np.asarray(start_target, dtype=float).copy()
        if self.target.shape != (3,) or not np.isfinite(self.target).all():
            raise ValueError('start_target must be a finite (3,) vector')
        self.max_delta = float(max_delta)
        if not np.isfinite(self.max_delta) or self.max_delta <= 0:
            raise ValueError('max_delta must be positive and finite')
        self.closed_min_steps = int(closed_min_steps)
        self.commanded_lift_m = float(commanded_lift_m)
        self.closed_steps = 0
        self.minimum_closed_z = None
        self.carry_seen = False

    def commit(self, command):
        command = np.asarray(command, dtype=float)
        if command.shape != (4,) or not np.isfinite(command).all():
            raise ValueError('command must be a finite (4,) vector')
        self.target = self.target + command[:3] * self.max_delta
        if command[3] > 0.5:
            self.closed_steps += 1
            self.minimum_closed_z = (self.target[2] if self.minimum_closed_z is None
                                     else min(self.minimum_closed_z, self.target[2]))
            self.carry_seen |= bool(self.closed_steps >= self.closed_min_steps and
                                    self.target[2] - self.minimum_closed_z >= self.commanded_lift_m - 1e-12)
        elif command[3] <= 0:
            self.closed_steps = 0
            self.minimum_closed_z = None
            self.carry_seen = False
        return self

    @property
    def target_xyz(self):
        return self.target.copy()

    @classmethod
    def from_stream(cls, commands, **kwargs):
        """Walk a whole command stream, returning the per-frame (target before each command, carry bit)."""
        commands = np.asarray(commands, dtype=float)
        if commands.ndim != 2 or commands.shape[1] != 4 or not len(commands):
            raise ValueError('commands must be a nonempty (T, 4) array')
        if not np.isfinite(commands).all() or (np.abs(commands) > 1).any():
            raise ValueError('command stream must be finite and bounded')
        memory = cls(**kwargs)
        targets, carry = [], []
        for row in commands:
            targets.append(memory.target_xyz)
            carry.append(memory.carry_seen)
            memory.commit(row)
        return np.asarray(targets), np.asarray(carry, dtype=bool)


FEATURE_NAMES = ('fk_x', 'fk_y', 'fk_z', 'goal_minus_fk_x', 'goal_minus_fk_y', 'target_x', 'target_y', 'target_z',
                 'target_minus_floor_z', 'command_x', 'command_y', 'command_z', 'command_gripper',
                 'queue_offset', 'carry_seen', 'floor_z')
audit_features(FEATURE_NAMES)


def features(*, joint_fk_xyz, goal_xy, target_xyz, command, queue_offset, carry_seen, floor_z):
    """The single feature builder used by BOTH training and deployment, so there is no train/eval skew."""
    expected = {'joint_fk_xyz': (joint_fk_xyz, (3,)), 'goal_xy': (goal_xy, (2,)),
                'target_xyz': (target_xyz, (3,)), 'command': (command, (4,))}
    values = {}
    for name, (value, shape) in expected.items():
        value = np.asarray(value, dtype=np.float32)
        if value.shape != shape:
            raise ValueError(f'Unexpected residual feature shape for {name}: {value.shape} != {shape}')
        values[name] = value
    fk, goal, target, command = (values['joint_fk_xyz'], values['goal_xy'], values['target_xyz'], values['command'])
    if not np.isfinite(np.concatenate([fk, goal, target, command])).all():
        raise ValueError('Non-finite residual feature')
    floor_z = float(floor_z)
    return np.concatenate([fk, goal - fk[:2], target,
                           np.array([target[2] - floor_z, *command, float(queue_offset),
                                      float(bool(carry_seen)), floor_z], dtype=np.float32)])


def supervise(*, goal_xy, ee_xyz, target_xyz, command, max_delta, floor_z, config):
    """The deploy-time target command: aim xy at the known goal inside the endgame window and never let the next
    commanded target cross the public workspace floor. Outside the window the target is the incoming command, so
    the head is trained to be transparent everywhere else. The gripper channel is never rewritten."""
    command = np.asarray(command, dtype=float).copy()
    if command.shape != (4,) or (np.abs(command) > 1 + 1e-9).any() or not np.isfinite(command).all():
        raise ValueError('supervise requires one finite bounded (4,) candidate command')
    ee_xyz = np.asarray(ee_xyz, dtype=float)
    goal_xy = np.asarray(goal_xy, dtype=float)
    target_xyz = np.asarray(target_xyz, dtype=float)
    if ee_xyz.shape != (3,) or goal_xy.shape != (2,) or target_xyz.shape != (3,):
        raise ValueError('supervise observation shapes')
    if not (np.isfinite(ee_xyz).all() and np.isfinite(goal_xy).all() and np.isfinite(target_xyz).all()):
        raise ValueError('supervise observations must be finite')
    opening = bool(command[3] <= 0)
    distance = float(np.linalg.norm(goal_xy - ee_xyz[:2]))
    window = bool(opening and distance > config['radius_m'])
    out = command.copy()
    if window:
        out[:2] = np.clip(config['gain'] * (goal_xy - ee_xyz[:2]) / float(max_delta), -1, 1)
    allowed_down = max((float(target_xyz[2]) - (float(floor_z) + config['guard_z_m'])) / float(max_delta), 0.0)
    guarded = max(out[2], -allowed_down)
    out[2] = guarded
    return np.clip(out, -1, 1), {'window_active': window, 'goal_distance_m': distance,
                                'floor_guard_applied': bool(guarded != command[2]),
                                'allowed_down_units': float(allowed_down)}


def build_head(spec, torch):
    """Zero-initialised tanh head: at step 0 the residual is exactly transparent, so a null result cannot be
    blamed on a random perturbation of the frozen student."""

    class TerminalResidual(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Sequential(torch.nn.Linear(len(FEATURE_NAMES), spec['hidden']), torch.nn.Tanh(),
                                           torch.nn.Linear(spec['hidden'], spec['hidden']), torch.nn.Tanh(),
                                           torch.nn.Linear(spec['hidden'], 3))
            torch.nn.init.zeros_(self.net[-1].weight)
            torch.nn.init.zeros_(self.net[-1].bias)
            self.bound = float(spec['delta_max'])

        def forward(self, x):
            return self.bound * torch.tanh(self.net(x))

    return TerminalResidual()


def apply_delta(command, delta, *, delta_max):
    """Add the residual to the kinematic channels only, then re-clip. The gripper channel is untouched."""
    command = np.asarray(command, dtype=float)
    delta = np.asarray(delta, dtype=float)
    if command.shape != (4,) or delta.shape != (3,) or not np.isfinite(delta).all():
        raise ValueError('Residual apply expects one (4,) command and one finite (3,) delta')
    if (np.abs(delta) > float(delta_max) + 1e-9).any():
        raise ValueError('Residual delta exceeds the frozen bound')
    out = command.copy()
    out[:3] = np.clip(out[:3] + delta, -1, 1)
    return out, (out - command)[:3]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_head(path, *, head, spec, base_checkpoint_sha256, training_identity, step, torch):
    from .storage import digest, inside, write_json
    path = inside(path)
    if path.exists():
        raise ValueError('Refusing to overwrite a committed residual checkpoint')
    staging = path.parent / f".pending-{path.name}"
    staging.mkdir(parents=True, exist_ok=False)
    torch.save({'head': head.state_dict(), 'spec': spec, 'base_checkpoint_sha256': base_checkpoint_sha256,
                'training_identity': training_identity, 'step': int(step)}, staging / 'head.pt')
    receipt = {'schema': VERSION, 'sha256': sha256(staging / 'head.pt'), 'step': int(step), 'spec': spec,
               'base_checkpoint_sha256': base_checkpoint_sha256, 'training_identity': training_identity,
               'permitted_features': list(PERMITTED_FEATURES), 'feature_names': list(FEATURE_NAMES),
               'contract_digest': digest(spec), 'zero_initialised_output': True}
    write_json(staging / 'head.json', receipt)
    staging.rename(path)
    return receipt


def load_head(path, *, expected_base_sha256=None, torch=None):
    """Checksum-and-contract verified load; a head trained against another base checkpoint is refused."""
    import torch as torch_module
    from .storage import inside, read_json
    torch = torch or torch_module
    path = inside(path)
    receipt = read_json(path / 'head.json')
    if sha256(path / 'head.pt') != receipt['sha256']:
        raise ValueError('Residual head checksum mismatch')
    if audit_features(receipt['feature_names']) != list(FEATURE_NAMES):
        raise ValueError('Residual head feature contract changed')
    if set(receipt['permitted_features']) != set(PERMITTED_FEATURES):
        raise ValueError('Residual head permitted-feature contract changed')
    if validate(receipt['spec']) != receipt['spec']:
        raise ValueError('Residual head contract does not match the frozen P2 specification')
    if expected_base_sha256 is not None and receipt['base_checkpoint_sha256'] != expected_base_sha256:
        raise ValueError('Residual head was trained against a different student checkpoint')
    payload = torch.load(path / 'head.pt', map_location='cpu', weights_only=False)
    if (payload['spec'] != receipt['spec'] or payload['base_checkpoint_sha256'] != receipt['base_checkpoint_sha256']
            or payload['step'] != receipt['step']):
        raise ValueError('Residual head payload disagrees with its receipt')
    head = build_head(receipt['spec'], torch)
    head.load_state_dict(payload['head'])
    head.eval()
    return head, receipt
