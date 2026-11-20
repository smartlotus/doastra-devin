"""Two unchanged FTE models, baseline repeats and antithetic development noise."""
from pathlib import Path
import numpy as np
from research.skill_recovery import common, rollout
from research.p1_closeout.long_term import fte_server, perturbations
from research.p1_closeout.runtime import Budget, Paused, bind, progress
from research.p1_closeout.evaluation import close
from research.fte_followup.recovery_validation import ResetGuard
from . import config


def draw_seed(stream, reset):
    return np.random.SeedSequence([int(stream), int(reset)])


class Probe:
    def __init__(self, server, backend, arm, spec, reset):
        self.server, self.backend, self.arm, self.spec = server, backend, arm, spec
        stream = spec['noise_streams']['a' if arm.endswith('a') else 'b']
        self.rng = np.random.default_rng(draw_seed(stream, reset))
        self.sign = -1 if arm.startswith('anti') else 1
        self.seen_contact = False
        self.events = []

    def synchronize(self):
        self.server.synchronize()

    def chunk(self, window):
        base = self.server.chunk(window)
        block = self.backend.env.model.body('T_block').id
        contact = any(rollout._contact_flags(self.backend, block, self.backend.ee))
        self.seen_contact |= bool(contact)
        # Counter consumption is independent of exposure, so arm/sign share a replan-index stream.
        proposed = perturbations('x', self.rng, self.spec['rms_mm'] / 1000) * self.sign
        applied = not self.arm.startswith('baseline') and not self.seen_contact
        noise = proposed if applied else np.zeros((6, 2), dtype='float32')
        self.events.append({'proposed': proposed, 'noise': noise, 'applied': applied,
                            'contact': bool(contact), 'dxy': float(self.backend.truth(window[-1])['dxy'])})
        return base + noise


def verified_unit(run, key, cfg):
    saved = common.episode_unit(run, 'diagnostic', key)
    if saved:
        row, _ = saved
        if row['contract_digest'] != cfg['digest']:
            raise ValueError('committed diagnostic identity changed')
    return saved


def execute(cfg, run, *, backend_factory=None, server_factory=None):
    from spatial.backend import RealBackend
    spec = cfg['diagnostic']; run = Path(run)
    bind(run, cfg, extra={'registered_diagnostic': spec})
    budget = Budget(run, spec['cap_hours'])
    backend = server = None
    rows = {}; done = 0
    try:
        # Replay arms are fixed and include a baseline after both noise streams.
        for seed in spec['train_seeds']:
            for arm in spec['arms']:
                name = f'{seed}|{arm}'; rows[name] = []
                for entry in spec['reset_payload']['resets']:
                    key = name + '|' + str(entry['seed'])
                    saved = verified_unit(run, key, cfg)
                    if saved:
                        rows[name].append(saved[0]); done += 1; continue
                    budget.tick()
                    if backend is None:
                        backend = (backend_factory or RealBackend)('cuda')
                    if server is None:
                        server = (server_factory or fte_server)(cfg, seed)
                    probe = Probe(server, backend, arm, spec, entry['seed'])
                    guard = ResetGuard(backend, entry['initial_state_sha256'])
                    def callback(event):
                        budget.tick()
                        progress(run, 'G2 diagnostic ' + name, episodes_done=done,
                                 episodes_planned=spec['episodes'], seed=entry['seed'], episode_step=event['step'])
                    row, arrays = rollout.trajectory(
                        guard, probe, condition=common.condition_for_cell('home'), reset_seed=entry['seed'],
                        inference_seed=1000000 + entry['seed'], mode='h6', horizon=6,
                        max_steps=1000, on_replan=callback)
                    events = probe.events
                    noise = np.asarray([e['noise'] for e in events])
                    proposed = np.asarray([e['proposed'] for e in events])
                    applied = np.asarray([e['applied'] for e in events], dtype=bool)
                    executed = noise.reshape(-1, 2)[:row['steps']]
                    arrays.update(noise_chunks=noise, proposed_noise_chunks=proposed,
                                  executed_noise_xy=executed, intervention_applied=applied,
                                  pre_action_contact=np.asarray([e['contact'] for e in events]),
                                  pre_action_dxy=np.asarray([e['dxy'] for e in events]))
                    row.update(contract_digest=cfg['digest'], train_seed=seed, arm=arm,
                               initial_state_sha256=entry['initial_state_sha256'],
                               applied_chunks=int(applied.sum()), total_chunks=len(events),
                               exposed_steps=int(np.repeat(applied, 6)[:row['steps']].sum()),
                               executed_noise_energy_mm2=float(np.square(executed).sum() * 1e6))
                    budget.tick()
                    common.episode_unit(run, 'diagnostic', key, row=row, arrays=arrays)
                    rows[name].append(row); done += 1
                    progress(run, 'G2 diagnostic ' + name, episodes_done=done,
                             episodes_planned=spec['episodes'], seed=entry['seed'], episode_step=row['steps'])
            if server is not None:
                close(server); server = None
        result = finish(cfg, run, rows)
        common.write_json(run / 'RESULT.json', result)
        return result
    except Paused:
        return None
    finally:
        if server is not None: close(server)
        if backend is not None: backend.close()


def clustered_effect(baseline_rows, candidate_rows):
    """Average all fixed draws within a physical reset before bootstrapping resets."""
    keys = {r['reset_seed'] for r in baseline_rows[0]}
    for rows in baseline_rows + candidate_rows:
        if len(rows) != len(keys) or {r['reset_seed'] for r in rows} != keys:
            raise ValueError('diagnostic pairing mismatch')
    def probabilities(groups):
        return {k: np.mean([next(r['success'] for r in rows if r['reset_seed'] == k) for rows in groups]) for k in keys}
    b, c = probabilities(baseline_rows), probabilities(candidate_rows)
    differences = np.asarray([c[k] - b[k] for k in sorted(keys)])
    rng = np.random.default_rng(7341)
    samples = differences[rng.integers(len(keys), size=(10000, len(keys)))].mean(1) * 100
    return {'difference_pp': float(differences.mean() * 100),
            'reset_cluster_bootstrap_95_pp': np.percentile(samples, [2.5, 97.5]).tolist(),
            'reset_clusters': len(keys), 'baseline_repeats': len(baseline_rows),
            'fixed_draw_sign_arms': len(candidate_rows)}


def finish(cfg, run, rows):
    from research.fte_followup.recovery_validation import paired_effect
    from research.p1_closeout.evaluation import summarize
    spec = cfg['diagnostic']; models = {}
    expected_keys = {e['seed'] for e in spec['reset_payload']['resets']}
    for seed in spec['train_seeds']:
        material = {}
        for arm in spec['arms']:
            name = f'{seed}|{arm}'; group = rows[name]
            if len(group) != spec['states'] or {r['reset_seed'] for r in group} != expected_keys:
                raise ValueError('diagnostic cell incomplete')
            material[arm] = {r['reset_seed']: r for r in group}
            for row in group:
                saved = verified_unit(run, name + '|' + str(row['reset_seed']), cfg)
                if not saved or saved[0] != row:
                    raise ValueError('diagnostic receipt/result mismatch')
                if row['initial_state_sha256'] != spec['registered_initial_hashes'][str(row['reset_seed'])]:
                    raise ValueError('diagnostic physical state drift')
        keys = sorted(expected_keys)
        mismatches = [k for k in keys if material['baseline_before'][k]['success'] != material['baseline_after'][k]['success']]
        numeric = {}
        for k in keys:
            before = verified_unit(run, f'{seed}|baseline_before|{k}', cfg)[1]
            after = verified_unit(run, f'{seed}|baseline_after|{k}', cfg)[1]
            numeric[str(k)] = {'same_steps': len(before['action_xy']) == len(after['action_xy']),
                              'action_arrays_identical': np.array_equal(before['action_xy'], after['action_xy']),
                              'block_arrays_identical': np.array_equal(before['block_xy'], after['block_xy']),
                              'max_action_difference_mm': float(np.abs(before['action_xy'] - after['action_xy']).max() * 1000)
                              if before['action_xy'].shape == after['action_xy'].shape else None,
                              'max_block_difference_mm': float(np.abs(before['block_xy'] - after['block_xy']).max() * 1000)
                              if before['block_xy'].shape == after['block_xy'].shape else None}
        models[str(seed)] = {
            'summary': {arm: summarize(rows[f'{seed}|{arm}']) for arm in spec['arms']},
            'baseline_outcome_disagreement_resets': mismatches, 'baseline_trajectory_replay': numeric,
            'each_draw_vs_baseline_before': {arm: paired_effect(rows[f'{seed}|baseline_before'], rows[f'{seed}|{arm}'])
                                           for arm in spec['arms'] if not arm.startswith('baseline')},
            'average_four_draw_signs_vs_two_baselines': clustered_effect(
                [rows[f'{seed}|baseline_before'], rows[f'{seed}|baseline_after']],
                [rows[f'{seed}|{arm}'] for arm in spec['arms'] if not arm.startswith('baseline')])}
    result = {'status': 'COMPLETE', 'contract_digest': cfg['digest'], 'total_episodes': spec['episodes'],
              'models': models, 'new_training_executed': False, 'independent_confirmation': False,
              'method_admitted': False,
              'next_step': 'interpret replay stability and draw/sign dependence; a future method needs a new explicit contract'}
    text = ['# G2 replay and antithetic diagnostic', '',
            'Development states were explicitly reused. Four noise arms are fixed draws, not independent reset samples. '
            'This diagnostic does not reverse the original G2 gate and launches no downstream training.', '',
            '| Model seed | Before/after baseline successes | Noise A / anti-A / B / anti-B | Baseline outcome mismatches |',
            '|---|---|---|---|']
    for seed, value in models.items():
        summary = value['summary']
        text.append(f"| {seed} | {summary['baseline_before']['successes']}/{summary['baseline_after']['successes']} | " +
                    '/'.join(str(summary[a]['successes']) for a in spec['arms'] if not a.startswith('baseline')) +
                    f" | {len(value['baseline_outcome_disagreement_resets'])} |")
    text += ['', 'Read RESULT.json for reset-cluster intervals and each predeclared draw. Do not choose the best sign/stream. '
             'Absence of Fixed_Jaw contact is not absence of robot contact. Whole-episode exposure varies.', '']
    (Path(run) / 'RESULT_REPORT.md').write_text('\n'.join(text), encoding='utf-8')
    return result
