"""Recompute exact-source errors; no scientific aggregate from partial output."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from research.act_continuation_20261027.resume_science_20261028 import audit, assets


def accept(rows, terminal):
    plan_path = audit.OUT/'PLAN.json'
    if audit.sha(plan_path) != assets.PLAN_SHA:
        raise ValueError('Frozen plan changed')
    plan = audit.read(plan_path)
    if (terminal.get('status') != 'COMPLETE_FIXED_384'
            or terminal.get('persisted_rows') != 384
            or terminal.get('child_alive') is not False
            or terminal.get('child_exitcode') != 0
            or terminal.get('torn_row') is not False
            or terminal.get('plan_sha256') != assets.PLAN_SHA):
        raise ValueError('Complete original owner evidence required')
    if audit.sha(audit.DATA) != plan['data_manifest']['sha256']:
        raise ValueError('Original normalization changed')
    std = audit.read(audit.DATA)['stats']['action']['std']
    expected = [(m, q) for m in audit.MODELS for q in plan['queries']]
    if len(rows) != len(expected):
        raise ValueError('Complete fixed matrix required')
    observations = {}
    verified = []
    for row, (model, query) in zip(rows, expected):
        key = tuple(query[k] for k in ('root', 'quarter', 't'))
        if row.get('model') != model or tuple(row.get(k) for k in ('root','quarter','t')) != key:
            raise ValueError('Registered matrix order or identity differs')
        if (row.get('condition') != query['condition']
                or row.get('checkpoint_sha256') != plan['model_bindings'][model]['checkpoint']['sha256']):
            raise ValueError('Condition or checkpoint differs')
        observation = row.get('observation_sha256', '')
        if not re.fullmatch('[0-9a-f]{64}', observation):
            raise ValueError('Actual observation hash required')
        if key in observations and observations[key] != observation:
            raise ValueError('Models did not receive identical normalized observations')
        observations[key] = observation
        values = audit.metrics(row['predicted_absolute_xy_m'], query['labels_xy_m'], std)
        if set(row['metrics']) != set(values):
            raise ValueError('Metric groups differ')
        for group, scores in values.items():
            if set(row['metrics'][group]) != set(scores):
                raise ValueError('Metric fields differ')
            for name, value in scores.items():
                actual = row['metrics'][group][name]
                if value is None:
                    if actual is not None: raise ValueError('Missing label counted as a result')
                elif (type(actual) not in (int,float) or not np.isfinite(actual)
                      or not np.isclose(actual, value, rtol=1e-10, atol=1e-10)):
                    raise ValueError('Reported metric does not match raw prediction')
        verified.append((model, query, values))
    summaries = []
    for model in audit.MODELS:
        for condition in sorted({q['condition'] for q in plan['queries']}):
            selected = [(q, v) for m,q,v in verified if m == model and q['condition'] == condition]
            for group in audit.GROUPS:
                roots = sorted({q['root'] for q,v in selected})
                root_values = []
                for root in roots:
                    pairs = [(v[group]['mean_l2_mm'], q['repeat_current_expert_action'][group]['mean_l2_mm'])
                             for q,v in selected if q['root'] == root and v[group]['mean_l2_mm'] is not None]
                    root_values.append(dict(root=root, available_queries=len(pairs),
                        student_mean_l2_mm=float(np.mean([x for x,y in pairs])) if pairs else None,
                        oracle_current_action_mean_l2_mm=float(np.mean([y for x,y in pairs])) if pairs else None))
                valid = [r for r in root_values if r['available_queries']]
                summaries.append(dict(model=model, condition=condition, group=group,
                    total_queries=len(selected), available_queries=sum(r['available_queries'] for r in root_values),
                    available_vectors=sum(v[group]['valid_vectors'] for q,v in selected), roots=root_values,
                    equal_root_mean_l2_mm=float(np.mean([r['student_mean_l2_mm'] for r in valid])) if valid else None,
                    equal_root_oracle_current_action_l2_mm=float(np.mean([r['oracle_current_action_mean_l2_mm'] for r in valid])) if valid else None))
    return dict(status='COMPLETE_NUMERIC_READBACK_NOT_PROVIDER_ACCEPTANCE', rows=384,
                plan_sha256=assets.PLAN_SHA, summaries=summaries,
                limitations='Training-source diagnostic only; oracle current action is not deployable. No causal, closed-loop learning, provider identity or release claim.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--rows', required=True); parser.add_argument('--terminal', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.rows).read_text().splitlines()]
    result = accept(rows, audit.read(args.terminal))
    with Path(args.output).open('x', encoding='utf8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
