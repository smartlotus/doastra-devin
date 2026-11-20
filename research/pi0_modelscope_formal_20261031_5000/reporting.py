"""Run indexes and report skeletons built only from bytes already on disk."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time

from .gate import read_json, sha_path, write_json_replace


def _metric_records(run_root):
    path = Path(run_root) / 'training' / 'METRICS.jsonl'
    if not path.is_file():
        return [], 'MISSING'
    records = []
    for line in path.read_text(encoding='utf8').splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records, 'OK'


def _metric_summary(records):
    if not records:
        return dict(n=0, status='NO_METRICS')
    losses = [float(record['train_loss']) for record in records]
    norms = [float(record['grad_norm']) for record in records]
    lrs = [float(record['lr']) for record in records]
    seconds = [float(record['throughput']['seconds']) for record in records
               if isinstance(record.get('throughput'), dict)
               and isinstance(record['throughput'].get('seconds'), (int, float))]
    return dict(
        n=len(records), first_update=int(records[0]['update']),
        last_update=int(records[-1]['update']),
        first_train_loss=losses[0], last_train_loss=losses[-1],
        min_train_loss=min(losses), max_train_loss=max(losses),
        first_lr=lrs[0], last_lr=lrs[-1],
        min_grad_norm=min(norms), max_grad_norm=max(norms),
        mean_update_seconds=(sum(seconds) / len(seconds)) if seconds else 'UNAVAILABLE',
        last_error_count=int(records[-1].get('error_count', 0)))


def _checkpoint_rows(run_root):
    directory = Path(run_root) / 'checkpoints'
    rows = []
    for receipt_path in sorted(directory.glob('*.COMMITTED.json')) if directory.is_dir() else []:
        receipt = read_json(receipt_path)
        rows.append(dict(
            label=receipt.get('label'), step=receipt.get('step'), role=receipt.get('role'),
            scheduled=receipt.get('role') == 'scheduled',
            object=receipt.get('object'),
            path=receipt_path.with_name(receipt.get('object', '')).as_posix(),
            bytes=receipt.get('bytes'), sha256=receipt.get('sha256'),
            tier=receipt.get('provider', {}).get('tier'),
            status=receipt.get('status'),
            receipt=receipt_path.as_posix(),
            committed_epoch=receipt.get('provider', {}).get('observed_epoch')))
    return rows


def _evaluation_rows(run_root, schedule):
    rows = []
    for step in schedule:
        name = 'eval_step' + str(step).zfill(4)
        directory = Path(run_root) / name
        committed = directory / 'COMMITTED.json'
        result_path = directory / 'RESULT.json'
        if committed.is_file():
            result = read_json(committed).get('result', {})
            status = 'COMMITTED'
        elif result_path.is_file():
            result = read_json(result_path)
            status = 'UNCOMMITTED'
        else:
            result = {}
            status = 'NOT_RUN' if directory.is_dir() else 'ABSENT'
        detail = result.get('rows', [])
        statuses = Counter(str(row.get('status')) for row in detail)
        rows.append(dict(
            step=step, name=name, directory=directory.as_posix(), status=status,
            successes=sum(1 for row in detail if row.get('success') is True),
            denominator=len(detail) if detail else 0,
            statuses=dict(statuses),
            model_sha256=result.get('model_sha256', 'UNAVAILABLE'),
            config_sha256=result.get('config_sha256', 'UNAVAILABLE'),
            rows_file=(directory / 'EVAL_ROWS.jsonl').as_posix()
            if (directory / 'EVAL_ROWS.jsonl').is_file() else 'UNAVAILABLE',
            committed_sha256=(sha_path(committed) if committed.is_file() else 'UNAVAILABLE')))
    return rows


def _evaluation_records(run_root, schedule):
    """Per-checkpoint evaluation payloads, preferring the sealed COMMITTED copy."""
    records = []
    for step in schedule:
        name = 'eval_step' + str(step).zfill(4)
        directory = Path(run_root) / name
        committed = directory / 'COMMITTED.json'
        result_path = directory / 'RESULT.json'
        if committed.is_file():
            result, status, source = read_json(committed).get('result', {}), 'COMMITTED', committed
        elif result_path.is_file():
            result, status, source = read_json(result_path), 'UNCOMMITTED', result_path
        elif directory.is_dir():
            result, status, source = {}, 'INCOMPLETE_RETAINED', None
        else:
            result, status, source = {}, 'NOT_RUN', None
        rows = [row for row in result.get('rows', []) if isinstance(row, dict)] \
            if isinstance(result.get('rows'), list) else []
        records.append(dict(step=step, endpoint=name, eval_status=status, result=result,
                            rows=rows, source=source))
    return records


VALIDATION_CURVE_COLUMNS = (
    'step', 'endpoint', 'eval_status', 'episode_id', 'root', 'condition', 'status',
    'success', 'reason', 'final_dxy_m', 'final_yaw_deg', 'min_dxy_m', 'controls_completed',
    'queries', 'model_sha256', 'config_sha256', 'result_sha256')


def _curve_row(step, endpoint, eval_status, row):
    action_error = row.get('action_error') if isinstance(row.get('action_error'), dict) else {}

    def value(key):
        item = action_error.get(key, 'UNAVAILABLE')
        return item if item not in (None, '') else 'UNAVAILABLE'

    return dict(step=step, endpoint=endpoint, eval_status=eval_status,
                episode_id=row.get('episode_id', 'UNAVAILABLE'),
                root=row.get('root', 'UNAVAILABLE'),
                condition=row.get('condition', 'UNAVAILABLE'),
                status=row.get('status', 'UNAVAILABLE'),
                success=row.get('success') if isinstance(row.get('success'), bool) else 'UNAVAILABLE',
                reason=row.get('reason', None),
                final_dxy_m=value('final_dxy'), final_yaw_deg=value('final_yaw_deg'),
                min_dxy_m=value('min_dxy'), controls_completed=value('controls_completed'),
                queries=value('queries'),
                model_sha256=row.get('model_sha256', 'UNAVAILABLE'),
                config_sha256=row.get('config_sha256', 'UNAVAILABLE'),
                result_sha256=row.get('result_sha256', 'UNAVAILABLE'))


def write_validation_curve(run_root, schedule):
    """One row per evaluated episode plus a per-checkpoint summary; nothing imputed."""
    run_root = Path(run_root)
    points, csv_rows = [], []
    for record in _evaluation_records(run_root, schedule):
        rows = record['rows']
        statuses = Counter(str(row.get('status')) for row in rows)
        successes = sum(1 for row in rows if row.get('success') is True)
        points.append(dict(
            step=record['step'], endpoint=record['endpoint'], eval_status=record['eval_status'],
            denominator=len(rows), successes=successes, statuses=dict(statuses),
            model_sha256=record['result'].get('model_sha256', 'UNAVAILABLE'),
            config_sha256=record['result'].get('config_sha256', 'UNAVAILABLE'),
            paired_initial=record['result'].get('paired_initial', 'UNAVAILABLE'),
            source=(record['source'].as_posix() if record['source'] else 'UNAVAILABLE'),
            source_sha256=(sha_path(record['source']) if record['source'] else 'UNAVAILABLE'),
            rows=[_curve_row(record['step'], record['endpoint'], record['eval_status'], row)
                  for row in rows]))
        if rows:
            csv_rows.extend(_curve_row(record['step'], record['endpoint'], record['eval_status'], row)
                            for row in rows)
        else:
            csv_rows.append(dict(step=record['step'], endpoint=record['endpoint'],
                                 eval_status=record['eval_status']))
    record = dict(schema='pi0.modelscope.5000.validation_curve.v1',
                  generated_epoch=time.time(), run_root=run_root.as_posix(),
                  schedule=list(schedule), selection_rule='FINAL_5000_ONLY',
                  points=points,
                  note='Copied from sealed evaluation records. A scheduled point with no '
                       'episode rows stays NOT_RUN/INCOMPLETE_RETAINED and is never '
                       'interpolated, and no checkpoint is promoted from this curve.')
    json_path = write_json_replace(run_root / 'VALIDATION_CURVE.json', record)

    def cell(value):
        if value is None or value == '':
            return ''
        if isinstance(value, bool):
            return 'true' if value else 'false'
        return str(value)

    lines = [','.join(VALIDATION_CURVE_COLUMNS)]
    for row in csv_rows:
        lines.append(','.join(cell(row.get(column)) for column in VALIDATION_CURVE_COLUMNS))
    csv_path = run_root / 'VALIDATION_CURVE.csv'
    temp = csv_path.with_name(csv_path.name + '.pending')
    with temp.open('w', encoding='utf8', newline='') as stream:
        stream.write('\n'.join(lines) + '\n')
    temp.replace(csv_path)
    return json_path, csv_path


def write_checkpoint_index(run_root, schedule):
    run_root = Path(run_root)
    checkpoints = _checkpoint_rows(run_root)
    evaluations = _evaluation_rows(run_root, schedule)
    by_sha = {row['sha256']: row['step'] for row in checkpoints if row.get('sha256')}
    for evaluation in evaluations:
        evaluation['checkpoint_step'] = by_sha.get(evaluation['model_sha256'], 'UNAVAILABLE')
    record = dict(schema='pi0.modelscope.5000.checkpoint_index.v1',
                  generated_epoch=time.time(), run_root=run_root.as_posix(),
                  schedule=list(schedule), checkpoints=checkpoints, evaluations=evaluations)
    return write_json_replace(run_root / 'CHECKPOINT_INDEX.json', record)


def write_training_ledger(run_root, *, gate=None, identity=None, source_manifest=None,
                          engine=None):
    run_root = Path(run_root)
    training = run_root / 'training'
    result = read_json(training / 'RESULT.json') if (training / 'RESULT.json').is_file() else {}
    failed = read_json(training / 'FAILED.json') if (training / 'FAILED.json').is_file() else {}
    records, metrics_status = _metric_records(run_root)
    attempts = []
    calls = training / 'CALLS.jsonl'
    if calls.is_file():
        seen = {}
        for line in calls.read_text(encoding='utf8').splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            attempt = event.get('attempt', 'UNAVAILABLE')
            row = seen.setdefault(attempt, dict(attempt=attempt, events=0, first_epoch=None,
                                                last_epoch=None))
            row['events'] += 1
            row['last_epoch'] = event.get('epoch', row['last_epoch'])
    else:
        seen = {}
    attempts = list(seen.values())
    status = result.get('status') or failed.get('status') or 'INCOMPLETE'
    ledger = dict(
        schema='pi0.modelscope.5000.training_ledger.v1', generated_epoch=time.time(),
        run_root=run_root.as_posix(), status=status,
        updates=result.get('updates', gate.updates if gate else 'UNAVAILABLE'),
        step=result.get('step', failed.get('step', 'UNAVAILABLE')),
        schedule=result.get('schedule', list(gate.schedule) if gate else 'UNAVAILABLE'),
        identity=identity if identity is not None else result.get('identity', 'UNAVAILABLE'),
        contract=dict(path=str(gate.contract_path), sha256=gate.contract_sha,
                      bytes=gate.contract_path.stat().st_size) if gate else 'UNAVAILABLE',
        data_binding=dict(path=str(gate.data_binding_path), sha256=gate.data_binding_sha,
                          bytes=gate.data_binding_path.stat().st_size) if gate else 'UNAVAILABLE',
        source_manifest=dict(path=str(gate.source_manifest_path),
                             sha256=gate.source_manifest_sha,
                             canonical_sha256=gate.source_manifest_canonical_sha,
                             bytes=gate.source_manifest_path.stat().st_size)
        if gate else 'UNAVAILABLE',
        engine=engine if engine is not None else 'UNAVAILABLE',
        counts=dict(lineage_optimizer_updates=result.get('lineage_optimizer_updates', 'UNAVAILABLE'),
                    actual_optimizer_updates=result.get('actual_optimizer_updates', 'UNAVAILABLE'),
                    metrics_records=len(records), metrics_status=metrics_status),
        errors=dict(count=result.get('error_count', failed.get('error_count', 'UNAVAILABLE')),
                    recorded_entries=len((result.get('errors') or {}).get('entries', []))
                    if isinstance(result.get('errors'), dict) else 'UNAVAILABLE'),
        metrics_summary=_metric_summary(records),
        attempts=attempts,
        training_result=result if result else 'UNAVAILABLE',
        training_failed=failed if failed else 'UNAVAILABLE',
        resume_supported=True,
        note='Facts are copied from training/METRICS.jsonl, RESULT/FAILED and committed receipts; '
             'no conclusion is written here.')
    return write_json_replace(run_root / 'TRAINING_LEDGER.json', ledger)


def write_final_result_skeleton(run_root, schedule, *, ledger=None):
    run_root = Path(run_root)
    ledger = ledger or read_json(run_root / 'TRAINING_LEDGER.json')
    checkpoints = {row['step']: row for row in _checkpoint_rows(run_root)}
    evaluations = {row['step']: row for row in _evaluation_rows(run_root, schedule)}
    records, _ = _metric_records(run_root)
    by_step = {}
    for record in records:
        by_step[int(record['update'])] = record
    lines = [
        '# Pi0 5000-update result (skeleton)',
        '',
        'Status: `' + str(ledger.get('status')) + '`',
        '',
        'This file is generated from committed bytes. The conclusion fields stay `TBD`;',
        'only a real, reviewed run may fill them.',
        '',
        '## Frozen identity',
        '',
        '- contract: `' + str((ledger.get('contract') if isinstance(ledger.get('contract'), dict)
                                else {}).get('sha256', 'UNAVAILABLE')) + '`',
        '- data binding: `' + str((ledger.get('data_binding') if isinstance(ledger.get('data_binding'), dict)
                                    else {}).get('sha256', 'UNAVAILABLE')) + '`',
        '- source manifest: `' + str((ledger.get('source_manifest')
                                       if isinstance(ledger.get('source_manifest'), dict)
                                       else {}).get('sha256', 'UNAVAILABLE')) + '`',
        '- updates: ' + str(ledger.get('updates')),
        '- schedule: ' + ','.join(str(step) for step in schedule),
        '',
        '## Learning curve (facts only)',
        '',
        '| step | checkpoint sha256 | train_loss | grad_norm | eval success | eval status |',
        '| --- | --- | --- | --- | --- | --- |',
    ]
    for step in schedule:
        metric = by_step.get(step)
        checkpoint = checkpoints.get(step, {})
        evaluation = evaluations.get(step, {})
        lines.append('| ' + str(step)
                     + ' | `' + str(checkpoint.get('sha256', 'UNAVAILABLE')) + '`'
                     + ' | ' + (format(metric['train_loss'], '.10g') if metric else 'TBD')
                     + ' | ' + (format(metric['grad_norm'], '.10g') if metric else 'TBD')
                     + ' | ' + (str(evaluation['successes']) + '/' + str(evaluation['denominator'])
                                if evaluation.get('denominator') else 'TBD')
                     + ' | ' + str(evaluation.get('status', 'TBD')) + ' |')
    lines += [
        '',
        '## Conclusion (leave blank until the real run is reviewed)',
        '',
        '- Primary endpoint (final-5000 paired completion count): TBD',
        '- H1 dose (rise above the recorded 250 baseline): TBD',
        '- H0 flat (success flat while loss falls): TBD',
        '- Learning-curve shape and first movement: TBD',
        '- Envelope compliance and invalid/unknown episodes: TBD',
        '- Limitations and next budget: TBD',
        '',
        'Generated: ' + time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        '',
    ]
    path = run_root / 'FINAL_RESULT.md'
    temp = path.with_name(path.name + '.pending')
    temp.write_text('\n'.join(lines), encoding='utf8')
    temp.replace(path)
    return path


def write_output_index(run_root, output=None):
    run_root = Path(run_root).resolve()
    output = Path(output).resolve() if output else run_root / 'OUTPUT_INDEX.json'
    try:
        exclude = output.relative_to(run_root).as_posix()
    except ValueError:
        exclude = None
    entries = []
    for path in sorted(run_root.rglob('*')):
        if not path.is_file():
            continue
        relative = path.relative_to(run_root).as_posix()
        if relative == exclude:
            continue
        entries.append(dict(path=relative, bytes=path.stat().st_size, sha256=sha_path(path)))
    record = dict(schema='pi0.modelscope.5000.output_index.v1',
                  generated_epoch=time.time(), run_root=run_root.as_posix(),
                  count=len(entries), total_bytes=sum(row['bytes'] for row in entries),
                  entries=entries,
                  self_excluded=exclude,
                  self_excluded_reason='a file cannot contain its own post-write hash')
    write_json_replace(output, record)
    return output, record


def write_all(run_root, schedule, *, gate=None, identity=None, source_manifest=None,
              engine=None):
    run_root = Path(run_root)
    ledger_path = write_training_ledger(run_root, gate=gate, identity=identity,
                                        source_manifest=source_manifest, engine=engine)
    ledger = read_json(ledger_path)
    index_path = write_checkpoint_index(run_root, schedule)
    curve_json, curve_csv = write_validation_curve(run_root, schedule)
    final_path = write_final_result_skeleton(run_root, schedule, ledger=ledger)
    output_path, output = write_output_index(run_root)
    return dict(training_ledger=str(ledger_path), checkpoint_index=str(index_path),
                validation_curve_json=str(curve_json), validation_curve_csv=str(curve_csv),
                final_result=str(final_path), output_index=str(output_path),
                output_files=output['count'], output_bytes=output['total_bytes'])
