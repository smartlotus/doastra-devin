"""Fresh process per model; observe RGB/features and verify initial action parity."""
import hashlib
from pathlib import Path
import time
import numpy as np
from research.skill_recovery import common, rollout
from research.p1_closeout import long_term, evaluation
from research.p1_closeout.runtime import Budget, Paused, progress
from research.fte_followup.recovery_validation import ResetGuard
from research.g2_diagnostic import runner
from . import config


class InputInvalid(ValueError): pass


def image_stats(pixels, minimum_range=2):
    pixels = np.asarray(pixels)
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[-1] != 3:
        raise InputInvalid('camera must supply RGB uint8 pixels')
    span = int(pixels.max()) - int(pixels.min())
    if span < minimum_range: raise InputInvalid('flat/black camera frame; refuse to score a policy failure')
    return {'sha256': hashlib.sha256(pixels.tobytes()).hexdigest(), 'shape': list(pixels.shape),
            'mean': float(pixels.mean()), 'std': float(pixels.std()), 'range': span}


class ObservedServer:
    def __init__(self, server, minimum_range):
        self.server = server; self.minimum_range = minimum_range; self.events = []
        original = server.teacher.conditioning
        def conditioning(window):
            z = original(window)
            self.last_feature = z.copy()
            self.feature = {'sha256': hashlib.sha256(z.tobytes()).hexdigest(),
                            'norm': float(np.linalg.norm(z)), 'std': float(np.std(z))}
            return z
        server.teacher.conditioning = conditioning
    def synchronize(self): self.server.synchronize()
    def chunk(self, window):
        self.last_observation = window[-1]
        cameras = {name: image_stats(window[-1][name], self.minimum_range) for name in ('cam_top', 'cam_side')}
        value = self.server.chunk(window)
        self.events.append({'cameras': cameras, 'feature': self.feature})
        return value
    def close(self): evaluation.close(self.server)


def check_target(actual, expected, tolerance_mm):
    actual=np.asarray(actual);expected=np.asarray(expected)
    if actual.shape!=(2,) or expected.shape!=(2,) or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise InputInvalid('nonfinite/mis-shaped initial target')
    error = float(np.abs(actual - expected).max() * 1000)
    if error > tolerance_mm:
        raise InputInvalid(f'initial target differs from retained G2 reference by {error:.4f}mm (cap {tolerance_mm}mm)')
    return error


def execute(cfg, run, seed):
    from spatial.backend import RealBackend
    import random
    run = Path(run); child_cfg = config.model_cfg(cfg, seed)
    budget = Budget(run, child_cfg['diagnostic']['cap_hours'])
    backend = server = None; checks = []; original = rollout.trajectory
    check_file = run / f'INPUT_CHECK_{time.time_ns()}.json'
    try:
        budget.tick(); backend = RealBackend('cuda')
        server = ObservedServer(long_term.fte_server(cfg, seed), cfg['revalidation']['rgb_min_dynamic_range'])
        for index, entry in enumerate(cfg['diagnostic']['reset_payload']['resets']):
            budget.tick(); k = entry['seed']; inference = 1000000 + k
            random.seed(inference); np.random.seed(inference); backend.torch.manual_seed(inference)
            backend.torch.cuda.manual_seed_all(inference)
            obs = ResetGuard(backend, entry['initial_state_sha256']).reset(common.condition_for_cell('home'), k)
            if index < 2:
                common.atomic_npz(run / f'preflight_images_{k}.npz', cam_top=obs['cam_top'], cam_side=obs['cam_side'])
            chunk = server.chunk([obs, obs])
            check={'reset_seed':k,'initial_target':chunk[0].tolist(),
                   'expected_target':cfg['revalidation']['golden_actions'][str(seed)][str(k)],**server.events[-1]}
            checks.append(check)
            error = check_target(chunk[0], cfg['revalidation']['golden_actions'][str(seed)][str(k)],
                                 cfg['revalidation']['initial_action_tolerance_mm'])
            check['target_error_mm']=error
            progress(run, f'{seed} 相机与首动作核验', preflight_done=index+1, preflight_planned=20,
                     episodes_done=len(list((run/'units/diagnostic').glob('*.json'))), episodes_planned=120)
        common.write_json(check_file, {'status': 'PASS', 'checks': checks, 'seed': seed})
        common.write_json(run / 'INPUT_CHECK.json', {'status': 'PASS', 'file': str(check_file),
                          'sha256': common.sha256_file(check_file)})
        def observed_trajectory(*args, **kwargs):
            server.events = []
            row, arrays = original(*args, **kwargs)
            arrays['cam_top_sha256'] = np.asarray([e['cameras']['cam_top']['sha256'] for e in server.events])
            arrays['cam_side_sha256'] = np.asarray([e['cameras']['cam_side']['sha256'] for e in server.events])
            arrays['conditioning_sha256'] = np.asarray([e['feature']['sha256'] for e in server.events])
            arrays['conditioning_norm'] = np.asarray([e['feature']['norm'] for e in server.events])
            arrays['rgb_top_std'] = np.asarray([e['cameras']['cam_top']['std'] for e in server.events])
            arrays['rgb_side_std'] = np.asarray([e['cameras']['cam_side']['std'] for e in server.events])
            return row, arrays
        rollout.trajectory = observed_trajectory
        # Persist the final preflight work before the rollout runner opens the same cumulative ledger.
        budget.tick()
        # Preserve the same renderer for preflight and rollout; never close a second model in this process.
        result = runner.execute(child_cfg, run, backend_factory=lambda _: backend, server_factory=lambda *_: server)
        backend = server = None  # inherited runner closed both, including pause cleanup
        return result
    except InputInvalid as exc:
        observation=getattr(server,'last_observation',None)
        if observation is not None:
            common.atomic_npz(run/f'FAILED_INPUT_{time.time_ns()}.npz',cam_top=observation['cam_top'],
                              cam_side=observation['cam_side'],conditioning=getattr(server,'last_feature',np.zeros(0)))
        common.write_json(check_file, {'status': 'TECHNICAL_VALIDATION_FAILED', 'checks': checks, 'error': str(exc)})
        common.write_json(run / 'INPUT_CHECK.json', {'status': 'TECHNICAL_VALIDATION_FAILED',
                          'file': str(check_file), 'sha256': common.sha256_file(check_file)})
        result = {'status': 'TECHNICAL_VALIDATION_FAILED', 'seed': seed, 'error': str(exc),
                  'completed_episode_results_preserved': True, 'policy_failure_recorded': False,
                  'input_check_file': str(check_file), 'contract_digest': child_cfg['digest']}
        common.write_json(run / 'RESULT.json', result)
        return result
    except Paused:
        return None
    finally:
        rollout.trajectory = original
        if server is not None: server.close()
        if backend is not None: backend.close()
