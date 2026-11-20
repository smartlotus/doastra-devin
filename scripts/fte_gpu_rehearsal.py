"""Bounded real-weight rehearsal. Artifacts never enter scientific selection."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from research.skill_recovery import common, teacher_feature_bridge as bridge
from research.skill_recovery import cycle_control


def main():
    run = ROOT / 'runs/fte_gpu_rehearsal_20261008/bridge_v3'
    config = bridge._ensure_run(run, receipt_path=bridge.DEFAULT_RECEIPT,
                                validation_count=4, cap_hours=None, user_note=None)
    original = common.read_json(run / 'FTE_SPLIT.json')
    # Explicit rehearsal view: one real training episode and one validation
    # episode, preserving the formal split membership and the source bytes.
    split = dict(original, train=original['train'][:1], validation=original['validation'][:1],
                 scope='engineering rehearsal only; not the formal 24/4 experiment')
    common.write_json(run / 'FTE_SPLIT.json', split)
    with common.worker_session(run, stage='rehearsal-cache', device='cuda'):
        budget = common.StageBudget(run, 'cache', .1, config['config_digest'],
                                    'user-authorized-prelaunch-rehearsal-20261008', 'fte-cache-features')
        manifest = bridge.cache_features(run=run, budget=budget)
        assert len(manifest['episodes']) == 2 and manifest['feature_dim'] > 0
        # Pause during the updates, not before the worker starts.
        class PauseBudget:
            clock = budget.clock
            state = budget.state
            def exhausted(self):
                return budget.exhausted()
            def charge(self, label, seconds):
                budget.charge(label, seconds)
                if label.startswith('fte-train'):
                    cycle_control.request_pause(run, stage='train_pilot', note='bounded real pause rehearsal')
        partial = bridge.train_head(run=run, stage='pilot', device='cuda',
                                    budget=PauseBudget(), limit=3)
        assert partial['updates_done'] == 1
        assert common.read_json(run / 'HEAD_POINTER.json')['step'] == 1
    before = common.read_json(run / 'budget_ledger.json')['spent_seconds']
    cycle_control.resume(run, stage='train_pilot', note='authorized rehearsal resume')
    with common.worker_session(run, stage='rehearsal-resume', device='cuda'):
        budget = common.StageBudget(run, 'cache', .1, config['config_digest'],
                                    'user-authorized-prelaunch-rehearsal-20261008', 'fte-cache-features')
        continued = bridge.train_head(run=run, stage='pilot', device='cuda', limit=2, budget=budget)
        assert continued['updates_done'] == 3
        server = bridge.FTE6Server(config, bridge.selected_head_checkpoint(run),
                                   device='cuda', run_dir=run)
        arrays, _ = bridge.load_episode_arrays(bridge.DEFAULT_RECEIPT, split['train'][0])
        actions = server.chunk(bridge.window_observation(arrays, 0))
        assert actions.shape == (6, 2)
        import numpy as np
        assert np.isfinite(actions).all()
        resident = bridge.module_parameter_split(server.teacher.policy.diffusion)
        assert not any('unet' in name for name in resident)
        server.teacher.close()
        loop = bridge.closed_loop_training_initial_states(run=run, episodes=1,
                                                          max_steps=6, budget=budget)
        assert len(loop['episodes']) == 1 and loop['episodes'][0]['steps'] <= 6
        spent = budget.state['spent_seconds']
        again = bridge.closed_loop_training_initial_states(run=run, episodes=1,
                                                           max_steps=6, budget=budget)
        assert again['episodes'] == loop['episodes']
        assert budget.state['spent_seconds'] == spent
    common.write_json(ROOT / 'reports/fte_launch_audit_20261008/GPU_REHEARSAL.json', {
        'status': 'PASS', 'scope': 'real teacher encoder, atomic caches, head updates, pause/resume and serving; engineering only',
        'run': str(run), 'feature_dim': manifest['feature_dim'], 'cached_episodes': 2,
        'paused_step': 1, 'resumed_step': 3, 'action_shape': list(actions.shape),
        'resident_modules': resident, 'budget_spent_s_before_resume': before,
        'budget_spent_s_after_resume': common.read_json(run / 'budget_ledger.json')['spent_seconds'],
        'simulated_steps': loop['episodes'][0]['steps'],
        'episode_resume_skipped_committed_unit': True,
        'scientific_training_completed': False})
    print('GPU rehearsal PASS', flush=True)


if __name__ == '__main__':
    main()
