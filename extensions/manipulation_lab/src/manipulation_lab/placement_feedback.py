"""Bounded analytical placement assistance, using joints and the existing goal only.

This is a mechanism probe, not a learned student or a novelty claim. No object
pose, contact, expert phase or success tracker enters the controller interface.
"""
import numpy as np

MODES = ('baseline', 'hold', 'align', 'xy_only', 'height_only')
DEFAULTS = {'radius_m': .010, 'gain': .5, 'max_override_steps': 12,
            'closed_min_steps': 3, 'commanded_lift_m': .030}


def validate(config):
    if set(config) != {'mode', *DEFAULTS} or config['mode'] not in MODES:
        raise ValueError('Unknown placement feedback contract')
    if any(config[k] != v for k, v in DEFAULTS.items()):
        raise ValueError('P02 controller is fixed; no threshold/parameter scan')
    return dict(config)


class PlacementFeedback:
    def __init__(self, config, *, max_delta, fk):
        self.config = validate(config)
        self.max_delta, self.fk = float(max_delta), fk
        self.target = np.array([.22, -.04, .09], dtype=float)
        self.closed_steps = 0
        self.minimum_closed_z = None
        self.carry_command_seen = False
        self.overrides = 0
        self.last_closed_gripper = 1.

    def apply(self, proposed, joints, goal_xy):
        a = np.asarray(proposed, dtype=float).copy()
        goal = np.asarray(goal_xy, dtype=float)
        if a.shape != (4,) or goal.shape != (2,) or not np.isfinite(a).all() or (np.abs(a) > 1).any() or not np.isfinite(goal).all():
            raise ValueError('Invalid controller observations/action')
        ee = self.fk.site_xyz(joints)
        distance = float(np.linalg.norm(goal - ee[:2]))
        release_candidate = bool(self.carry_command_seen and a[3] <= 0)
        intervene = bool(release_candidate and distance > self.config['radius_m'] and
                         self.overrides < self.config['max_override_steps'] and self.config['mode'] != 'baseline')
        if intervene:
            a[3] = self.last_closed_gripper  # Delay opening without increasing the prior closure command.
            mode = self.config['mode']
            if mode in ('align', 'xy_only'):
                a[:2] = np.clip(self.config['gain'] * (goal - ee[:2]) / self.max_delta, -1, 1)
            if mode in ('align', 'height_only'):
                a[2] = 0.  # Keep the current commanded height during the bounded correction.
        return a, {'ee_xy': ee[:2].copy(), 'release_candidate': release_candidate,
                   'override': intervene, 'distance_m': distance, 'overrides_before': self.overrides}

    def commit(self, executed, info):
        # Called only after an accepted env.step. Rejected attempts do not advance memory.
        self.target += np.asarray(executed[:3]) * self.max_delta
        self.overrides += int(info['override'])
        if executed[3] > .5:
            self.last_closed_gripper = float(executed[3])
            self.closed_steps += 1
            self.minimum_closed_z = (self.target[2] if self.minimum_closed_z is None
                                     else min(self.minimum_closed_z, self.target[2]))
            self.carry_command_seen |= bool(self.closed_steps >= self.config['closed_min_steps'] and
                self.target[2] - self.minimum_closed_z >= self.config['commanded_lift_m'] - 1e-12)
        elif executed[3] <= 0:
            # A completed release disarms the feedback for the retreat.
            self.closed_steps = 0
            self.minimum_closed_z = None
            self.carry_command_seen = False


def verify_feedback_trace(blob, identity):
    from .ee_fk import EeSiteFK
    from .specs import TaskSpec
    controller = PlacementFeedback(identity['placement_feedback'], max_delta=identity['spec']['max_delta'],
                                   fk=EeSiteFK(TaskSpec(**identity['spec'])))
    goal = blob['goal_pose'][0, :2].astype(np.float32)  # Same existing reset goal precision as inference.
    for t, action in enumerate(blob['action']):
        expected, info = controller.apply(blob['proposed_action'][t], blob['observation.state'][t], goal)
        np.testing.assert_allclose(action, expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(blob['feedback_ee_xy'][t], info['ee_xy'], rtol=0, atol=1e-12)
        if bool(blob['feedback_override'][t]) != info['override'] or bool(blob['feedback_release_candidate'][t]) != info['release_candidate']:
            raise ValueError('Feedback trace state/trigger changed')
        controller.commit(action, info)
    return controller.overrides
