"""Observable behavior diagnostics from committed raw trajectories."""
import numpy as np
from .specs import SuccessTracker, Truth


def trajectory_metrics(blob, spec):
    n = len(blob['action'])
    required = ['object_pose', 'goal_pose', 'ee_pose', *Truth.__dataclass_fields__]
    if any(len(blob[k]) != n + 1 for k in required):
        raise ValueError('Behavior trace alignment mismatch')
    tracker = SuccessTracker(spec)
    contact = lift = release = near = False
    release_distances = []
    previous_released = False
    for t in range(1, n + 1):
        truth = Truth(**{k: blob[k][t] for k in Truth.__dataclass_fields__})
        tracker.update(truth)
        contact |= bool(truth.fixed_contact and truth.moving_contact)
        lift |= tracker.lifted
        distance = float(np.linalg.norm(np.asarray(truth.object_pose[:2]) - truth.goal_pose[:2]))
        near |= bool(tracker.lifted and distance <= spec.place_tolerance)
        released = bool(tracker.lifted and truth.jaw_open and not truth.fixed_contact and not truth.moving_contact)
        if released and not previous_released:
            release_distances.append(distance * 1000)
        release |= released
        previous_released = released
    targets = np.vstack([np.zeros(3), np.cumsum(blob['action'][:, :3], axis=0)]) * spec.max_delta + [.22, -.04, .09]
    errors = np.linalg.norm(targets - blob['ee_pose'][:, :3], axis=1)
    return {'recorded_double_contact': bool(contact), 'effective_lift': bool(lift),
            'near_goal_after_lift': bool(near), 'released_after_lift': bool(release),
            'complete_success': bool(tracker.success), 'release_distances_mm': release_distances,
            'target_ee_gap_mm_median': float(np.median(errors) * 1000),
            'target_ee_gap_mm_max': float(errors.max() * 1000),
            'scope': 'contact sampled at recorded control steps; not continuous-contact proof'}


def aggregate_run(run):
    from .storage import inside, read_json
    from .evaluation import eval_report
    from .specs import TaskSpec
    run = inside(run)
    eval_report(run)
    manifest = read_json(run / 'manifest.json')
    rows = []
    for job in manifest['jobs']:
        path = run / 'episodes' / f"{job['index']:03d}"
        if not path.exists():
            continue
        receipt = read_json(path / 'episode.json')
        if receipt['termination'] == 'technical_failure':
            continue
        with np.load(path / 'trace.npz', allow_pickle=False) as blob:
            metrics = trajectory_metrics(blob, TaskSpec(**manifest['identity']['spec']))
        rows.append({'index': job['index'], 'seed': job['seed'], 'trace_path': str(path / 'trace.npz'),
                     'trace_sha256': receipt['trace_sha256'], 'termination': receipt['termination'], **metrics})
    fields = ('recorded_double_contact', 'effective_lift', 'near_goal_after_lift', 'released_after_lift', 'complete_success')
    return {'run': str(run), 'eligible': len(rows), 'stage_counts': {k: sum(r[k] for r in rows) for k in fields}, 'episodes': rows}


def write_behavior_figure(output, behavior):
    """Export a scientific stage-count figure and deterministic case index."""
    from .storage import inside, write_json
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = inside(output)
    output.mkdir(parents=True, exist_ok=True)
    fields = ('recorded_double_contact', 'effective_lift', 'near_goal_after_lift', 'released_after_lift', 'complete_success')
    labels = ('Double contact', 'Effective lift', 'Near goal', 'Released', 'Complete')
    fig, axes = plt.subplots(1, len(behavior), figsize=(3.3 * len(behavior), 3.6), sharey=True, squeeze=False)
    examples = {}
    for ax, (model, result) in zip(axes[0], sorted(behavior.items())):
        ax.bar(range(5), [result['stage_counts'][k] for k in fields], color='#405d73')
        ax.set_xticks(range(5), labels, rotation=45, ha='right')
        ax.set_title(f"{model}\nEligible n={result['eligible']}")
        ax.set_ylim(0, max(1, result['eligible']))
        selected = []
        categories = set()
        for row in result['episodes']:
            category = 'success' if row['complete_success'] else 'lifted_incomplete' if row['effective_lift'] else 'no_lift'
            if category not in categories:
                categories.add(category)
                selected.append({'index': row['index'], 'seed': row['seed'], 'category': category,
                                 'trace_path': row.get('trace_path'), 'trace_sha256': row.get('trace_sha256')})
        examples[model] = selected
    axes[0][0].set_ylabel('Recorded episodes reaching the indicated state')
    fig.tight_layout()
    fig.savefig(output / 'BEHAVIOR_STAGES.png', dpi=180)
    plt.close(fig)
    write_json(output / 'REPRESENTATIVE_CASES.json', {'selection': 'first committed episode per observed category in stable index order',
               'not_random_population_sample': True, 'cases': examples}, replace=True)
