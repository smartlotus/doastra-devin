"""Generate a bounded English evidence summary from verified comparison results."""
from .storage import inside, write_json, atomic_write


def write_report(output, result, *, confirmation=None):
    output = inside(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'DEVELOPMENT_RESULTS.json', result, replace=True)
    lines = ['# CubePlace control-memory comparison', '',
             '## Scope', '',
             'This comparison uses a fixed training pool, two optimizer seeds, identical network capacity, '
             'and a shared goal-position input. The intervention supplies a causal control target reconstructed '
             'from previously executed actions. It does not establish spatial generalization or cross-task method validity.', '',
             '## Development results', '',
             '| Model | Planned | Eligible | Successes | Policy failures | Technical missing | Budget partial | Not started |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for model, counts in sorted(result['counts'].items()):
        lines.append('| ' + model + ' | ' + ' | '.join(str(counts[k]) for k in
                     ('planned', 'eligible', 'successes', 'policy_failures', 'technical_missing', 'budget_partial', 'not_started')) + ' |')
    delta = result['equal_seed_mean_difference_pp']
    lines += ['', 'Model success-rate intervals (95% Wilson, eligible initial states only):', '']
    for model, counts in sorted(result['counts'].items()):
        lines.append(f"- {model}: {counts.get('wilson_interval_pp')} percentage points.")
    lines += ['', f'Equal-seed paired development difference (B minus A): {delta if delta is not None else "not estimable"} percentage points.',
              'Technical missing outcomes and unstarted episodes are not treated as policy failures.', '',
              '## Interpretation', '']
    gate = result.get('budget_gate', {}).get('eligible_for_conditional_budget', False)
    lines.append('The registered development screen was met. A separate authorization is required for the fixed confirmation window.'
                 if gate else 'The registered development screen was not met or could not be evaluated. No automatic expansion is admitted.')
    lines += ['', '## Confirmation', '']
    if confirmation is None:
        lines.append('The conditional confirmation window has not been executed. Development outcomes are not independent confirmation.')
    else:
        write_json(output / 'CONFIRMATION_RESULTS.json', confirmation, replace=True)
        lines.append(f"Equal-seed paired confirmation difference: {confirmation['equal_seed_mean_difference_pp']} percentage points.")
        lines.append(f"Initial-state group bootstrap interval: {confirmation['group_bootstrap_interval_pp']} percentage points.")
        lines.append('The interval describes initial-state uncertainty for the four fixed models, not optimizer-population uncertainty.')
    lines += ['', '## Evidence and limitations', '',
              '![Recorded behavior states](BEHAVIOR_STAGES.png)',
              '[Behavior trajectory metrics](BEHAVIOR_RESULTS.json) and [deterministic representative cases](REPRESENTATIVE_CASES.json) preserve the raw trace paths and checksums.',
              f"Frozen initial-state identity: `{result['initial_freeze_sha256']}`.",
              'Behavior-stage evidence must be taken from recorded trajectories. Success counts alone do not identify the failure mechanism.',
              'Historical S2 and RC1 observations remain separate from this new comparison. No historical outcome is pooled into the new denominator.']
    atomic_write(output / 'SUPPLEMENTARY_RESULTS.md', ('\n'.join(lines) + '\n').encode(), replace=True)
    return {'output': str(output), 'development_screen_met': gate, 'confirmation_executed': confirmation is not None}
